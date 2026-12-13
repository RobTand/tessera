"""Exercise the stock weight-conversion boundary and the served operation."""
from types import SimpleNamespace

import pytest
import torch


def test_entry_point_installs_stock_t2():
    import ast
    from pathlib import Path
    from tessera.serving import stock_nvfp4_t2

    source = Path(__file__).resolve().parents[1] / "src/tessera/serving/__init__.py"
    body = next(node.body for node in ast.parse(source.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == "register")
    # Both import and call must be unconditional.
    names = [a.asname or a.name for node in body if isinstance(node, ast.ImportFrom)
             and node.module == "stock_nvfp4_t2" for a in node.names if a.name == "install"]
    assert any(isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
               and getattr(node.value.func, "id", None) in names for node in body)
    assert callable(stock_nvfp4_t2.install)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None
                    or torch.cuda.get_device_capability() != (12, 1), reason="requires GB10 SM121 NVFP4 MMA")
@pytest.mark.parametrize("change", ["eligible", "tp", "ep", "activation", "swiglu", "router", "shared",
                                    "storage", "strides", "negative", "geometry", "globals", "arch"])
def test_stock_conversion_decision(change, monkeypatch):
    from tessera.serving import stock_nvfp4_t2 as adapter

    def plane(*shape, dtype):
        return torch.ones(shape, device="cuda", dtype=dtype)
    layer = SimpleNamespace(layer_name="experts", activation="silu", apply_router_weight_on_input=False,
                            expert_map_manager=SimpleNamespace(num_fused_shared_experts=0))
    for prefix, rows, width in (("w13", 128, 64), ("w2", 64, 64)):
        setattr(layer, prefix + "_weight_packed", plane(2, rows, width // 2, dtype=torch.uint8))
        setattr(layer, prefix + "_weight_scale", plane(2, rows, width // 16, dtype=torch.float8_e4m3fn))
    layer.w13_weight_global_scale = plane(2, 2, dtype=torch.float32)
    layer.w2_weight_global_scale = plane(2, dtype=torch.float32)
    moe = SimpleNamespace(in_dtype=torch.bfloat16, is_act_and_mul=True, tp_size=1, ep_size=1, dp_size=1,
                          pcp_size=1, sp_size=1, use_ep=False, has_bias=False, is_lora_enabled=False,
                          num_local_experts=2, num_logical_experts=2, num_experts=2, experts_per_token=2,
                          hidden_dim=64, intermediate_size_per_partition=64)
    method = SimpleNamespace(use_a16=False, group_size=16, moe=moe)
    runner = SimpleNamespace(routed_experts=layer, shared_experts=None)
    if change == "tp": moe.tp_size = 2
    if change == "ep": moe.ep_size = 2
    if change == "activation": layer.activation = "relu"
    if change == "swiglu": layer.swiglu_alpha = 1.5
    if change == "router": layer.apply_router_weight_on_input = True
    if change == "shared": runner.shared_experts = object()
    if change == "storage":
        layer.w2_weight_packed = plane(4097, dtype=torch.uint8)[1:].view(2, 64, 32)
    if change == "strides": layer.w13_weight_packed = layer.w13_weight_packed.transpose(0, 1)
    if change == "negative": layer.w2_weight_scale = torch._neg_view(layer.w2_weight_scale)
    if change == "geometry": moe.hidden_dim = 128
    if change == "globals": layer.w13_weight_global_scale[1, 1] = 2
    if change == "arch":
        from tessera.serving import stock_nvfp4_native

        monkeypatch.setattr(adapter, "probed_platform_token", lambda *_: "sm_120")
        monkeypatch.setattr(stock_nvfp4_native, "bind", lambda _: None)
    packed = layer.w13_weight_packed
    binding = adapter.prepare(method, layer, runner)
    assert layer.w13_weight_packed is packed
    if change == "eligible":
        assert binding.w13[0].data_ptr() == packed.data_ptr()
        assert binding.w13[1].data_ptr() == layer.w13_weight_scale.data_ptr()
        assert binding.launch_identity() == dict(symbol="tessera::stock_nvfp4_routed_moe_t2",
                                                  decoder="stock_nvfp4_multi_term_t2", num_terms=2,
                                                  activation_contract="e2m1_group16_ue4m3_dynamic_t2")
    else:
        assert binding is None


@pytest.fixture
def stock_interface(monkeypatch, tmp_path):
    import hashlib
    import sys
    from types import ModuleType
    from tessera.serving import stock_nvfp4_t2 as adapter

    path = tmp_path / "stock.py"
    path.write_bytes(b"inspected stock fixture")
    modules = tuple(ModuleType(name) for name in adapter._MODULES)
    for module in modules:
        module.__file__ = str(path)

    class Stock:
        is_monolithic = property(lambda self: True)

        def process_weights_after_loading(self, layer):
            layer.converted.append(layer.w13_weight_packed)
            return "converted"

        def get_fused_moe_quant_config(self, layer):
            return "stock"

        def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
            return "stock"

    Stock.process_weights_after_loading.__module__ = modules[0].__name__
    setattr(modules[0], adapter._METHOD, Stock)
    monkeypatch.setattr(adapter, "import_modules", lambda _: (modules, ""))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(adapter, "_IMAGE", adapter.InspectedInterface("fixture", (digest,) * len(modules)))
    layer = SimpleNamespace(layer_name="experts", w13_weight_packed=object(), converted=[])
    runner = SimpleNamespace(routed_experts=layer, shared_experts=object())
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={"experts": runner}))
    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(get_current_vllm_config=lambda: config))
    monkeypatch.setitem(sys.modules, "vllm.forward_context", SimpleNamespace(get_forward_context=lambda: None))

    class ShortConv:
        def forward_cuda(self, hidden_states, output):
            return hidden_states

    modules[3].ShortConv = ShortConv
    conv = ShortConv()
    config.compilation_config.static_forward_context["conv"] = conv
    from tessera.serving import short_conv_profile
    monkeypatch.setattr(short_conv_profile, "_DIGEST", digest)
    monkeypatch.setitem(sys.modules, modules[3].__name__, modules[3])
    return Stock, layer, conv, path


def test_zero_tessera_environment(stock_interface, monkeypatch):
    import os
    import sys
    from importlib import reload
    from types import ModuleType

    import tessera
    from tessera import serving
    from tessera.serving import flags

    for name in tuple(os.environ):
        if name.startswith("TESSERA_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(flags, "_LATCHED", {})
    reload(tessera)
    reload(serving)

    def stub(name, **attributes):
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    class LinearBase:
        def __init__(self, quant_config=None, prefix=""):
            self.quant_config = quant_config

    stock_quant = object()
    configs = {"compressed-tensors": stock_quant}

    def register_config(name):
        def add(config):
            if name in configs:
                raise ValueError(f"{name} already registered")
            configs[name] = config
        return add

    stub("vllm.model_executor.layers.quantization", register_quantization_config=register_config,
         get_quantization_config=configs.__getitem__)
    stub("vllm.model_executor.layers.quantization.base_config",
         QuantizationConfig=object, QuantizeMethodBase=object)
    stub("vllm.model_executor.layers.linear", LinearBase=LinearBase)
    monkeypatch.setattr(sys.modules["vllm.config"], "get_current_vllm_config_or_none",
                        lambda: SimpleNamespace(quant_config=stock_quant), raising=False)
    # Use the real Tessera config with the test's vLLM base class.
    config_module = "tessera.serving.config"
    monkeypatch.setitem(sys.modules, config_module, sys.modules.get(config_module))
    del sys.modules[config_module]
    monkeypatch.setattr(serving, "config", None, raising=False)
    monkeypatch.setitem(sys.modules, "tessera.serving.mla_sparse_sm120", None)

    serving.register()
    serving.register()
    assert flags._LATCHED == {"TESSERA_RESEARCH_MLA_MASK_SKIP": ""}
    config_type = configs["tessera"]
    assert configs == {"compressed-tensors": stock_quant,
                       **dict.fromkeys(tessera.SUPPORTED_QUANT_METHODS, config_type)}
    configs["tessera"] = object()
    with pytest.raises(ValueError, match="tessera already registered"):
        serving.register()

    Stock, layer, _, _ = stock_interface
    assert Stock.process_weights_after_loading._stock_nvfp4_t2
    method = Stock()
    method.moe = object()
    assert method.process_weights_after_loading(layer) == "converted"
    assert LinearBase(prefix="stock.proj").quant_config is None
    assert "TESSERA_SERVE_MODE" not in flags._LATCHED

    checkpoint = {"quant_method": "tessera", "config_groups": {"proj": {
        "targets": ["model.layers.0.mlp.down_proj"],
        "scheme": {"family": "TESSERA_FP8", "grid": "E4M3", "body": "WINDOW", "plane": "CHANNEL",
                   "q256": 1024, "rows": 1024, "columns": 2048, "wire_bytes": 262144,
                   "roles": [["down_proj", 1024]]},
    }}}
    with pytest.raises(ValueError, match="TESSERA_SERVE_MODE"):
        config_type.from_config(checkpoint)
    monkeypatch.setenv("TESSERA_SERVE_MODE", "resident")
    assert config_type.from_config(checkpoint)._mode == "resident"


def test_installed_method_runs_original_converter_once(stock_interface, monkeypatch, caplog):
    from tessera.serving import stock_nvfp4_t2 as adapter

    Stock, layer, conv, path = stock_interface
    assert adapter.install()
    installed = Stock.process_weights_after_loading
    assert adapter.install() and Stock.process_weights_after_loading is installed
    method = Stock()
    method.moe = object()
    assert method.process_weights_after_loading(layer) == "converted"
    assert layer.converted == [layer.w13_weight_packed]
    assert method.is_monolithic and method.get_fused_moe_quant_config(layer) == "stock"
    binding = object()
    with monkeypatch.context() as patch:
        patch.setattr(adapter, "prepare", lambda *_: binding)
        method.process_weights_after_loading(layer)
    assert type(method) is not Stock and method.stock_t2 is binding
    states, output = torch.ones(2), torch.full((2,), float("nan"))
    assert conv.forward_cuda(states, output) is states
    assert torch.equal(output, states)
    assert method.process_weights_after_loading(layer) == "converted"
    assert type(method) is Stock and not hasattr(method, "stock_t2")
    assert layer.converted == [layer.w13_weight_packed] * 2
    caplog.set_level("INFO", logger=adapter.__name__)
    path.write_bytes(b"replaced stock binary")
    assert not adapter.install()
    assert "no inspected interface matches" in caplog.text


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1),
    reason="requires GB10 SM121 NVFP4 MMA"))])
def test_stock_runtime_padding(stock_interface, monkeypatch, device):
    import sys
    from tessera.serving import stock_nvfp4_native as native, stock_nvfp4_t2 as adapter

    Stock, layer, _, _ = stock_interface
    mask = torch.ones(3, device=device, dtype=torch.bool)
    context = SimpleNamespace(is_padding=mask)
    envs = SimpleNamespace(VLLM_MOE_SKIP_PADDING=False)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(envs=envs))
    monkeypatch.setitem(sys.modules, "vllm.forward_context", SimpleNamespace(
        get_forward_context=lambda: context, is_forward_context_available=lambda: True))
    x = torch.ones(3, 64, device=device, dtype=torch.bfloat16)
    ids = torch.zeros(3, 1, device=device, dtype=torch.int32)
    weights = torch.ones_like(ids, dtype=torch.float32)

    def planes(rows):
        return (x.new_full((1, rows, 32), 0x22, dtype=torch.uint8),
                x.new_full((1, rows, 4), 0x38, dtype=torch.uint8),
                x.new_ones(1, dtype=torch.float32)[:, None].expand(1, rows))

    binding = adapter.Binding(planes(128), planes(64), mask[:0], ids.new_empty(0, dtype=torch.int64))
    monkeypatch.setattr(adapter, "prepare", lambda *_: binding)
    if device == "cuda":
        native.bind(x.device)
    else:
        # The CPU boundary returns the exact mask that would reach the CUDA kernel.
        monkeypatch.setattr(native, "run", lambda x, ids, weights, w13, w2, pad, calls, stages: pad)
    assert adapter.install()
    method = Stock()
    method.moe = SimpleNamespace(dp_size=1, pcp_size=1, is_sequence_parallel=False)
    method.process_weights_after_loading(layer)

    def serve():
        return method.apply(layer, x, weights, ids, None, None)

    if device == "cpu":
        assert serve() is binding.no_padding, "stock T2 passed stale is_padding to the kernel"
    else:
        expected = native.run(x, ids, weights, binding.w13, binding.w2, binding.no_padding, binding.calls, None)
        assert expected.isfinite().all() and expected.any(dim=1).all()
        served = serve()
        assert torch.equal(served, expected), "stock T2 zeroed active rows with VLLM_MOE_SKIP_PADDING=0"
    envs.VLLM_MOE_SKIP_PADDING = True
    mask[1] = False
    served = serve()
    if device == "cpu":
        assert torch.equal(served, mask)
    else:
        assert torch.equal(served[~mask], expected[~mask])
        assert served[mask].count_nonzero() == 0


@pytest.mark.parametrize("enabled, rows", [(False, 3), (True, 3), (True, 4)])
def test_expert_hook_t1_padding(stock_interface, monkeypatch, enabled, rows):
    import runpy
    import sys
    from tessera import multi_term_nvfp4
    from tessera.serving import stock_nvfp4_t2 as adapter

    Stock, layer, _, _ = stock_interface
    x = torch.ones(3, 64)
    mask = torch.ones(rows, dtype=torch.bool)
    if enabled:
        mask[1] = False
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(envs=SimpleNamespace(VLLM_MOE_SKIP_PADDING=enabled)))
    monkeypatch.setitem(sys.modules, "vllm.forward_context", SimpleNamespace(
        get_forward_context=lambda: SimpleNamespace(is_padding=mask), is_forward_context_available=lambda: True))
    monkeypatch.setitem(sys.modules, adapter._MODULES[0], SimpleNamespace(CompressedTensorsW4A4Nvfp4MoEMethod=Stock))
    monkeypatch.setattr(adapter, "prepare", lambda *_: SimpleNamespace(w13=(x,), w2=(x,)))
    monkeypatch.setattr(multi_term_nvfp4, "nvfp4_multi_term_routed_moe", lambda *args, is_padding, **kw: is_padding)
    monkeypatch.delenv("TESSERA_EXP_COUNTER_SOCK", raising=False)
    monkeypatch.delenv("TESSERA_EXP_COUNTER_FINAL", raising=False)
    runpy.run_module("experiments.fp4_reeval.vllm_worker.expert_hook")["install"](1)
    method = Stock()
    method.moe = SimpleNamespace(dp_size=1, pcp_size=1, is_sequence_parallel=False)
    method.process_weights_after_loading(layer)
    if rows != len(x):
        with pytest.raises(ValueError, match="is_padding"):
            method.apply(layer, x, None, None, None, None)
    else:
        served = method.apply(layer, x, None, None, None, None)
        if enabled:
            assert torch.equal(served, mask)
        else:
            assert served is None


def test_bound_declares_only_the_compact_reciprocals(stock_interface, monkeypatch):
    from tessera.serving import stock_nvfp4_t2 as adapter

    stock, layer, *_ = stock_interface
    assert adapter.install()
    scales = torch.tensor([2., 3.]), torch.tensor([4., 5.])
    binding = SimpleNamespace(w13=(None, None, scales[0][:, None].expand(2, 128)),
                              w2=(None, None, scales[1][:, None].expand(2, 64)), calls=torch.zeros(1))
    monkeypatch.setattr(adapter, "prepare", lambda *_: binding)
    method = stock()
    method.process_weights_after_loading(layer)
    tensors = [tensor for _, tensor in method.resident_tensors(layer)]
    assert len(tensors) == 2
    for actual, source in zip(tensors, scales):
        assert actual.data_ptr() == source.data_ptr() and torch.equal(actual, source)
