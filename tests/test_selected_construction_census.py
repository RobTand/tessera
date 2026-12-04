"""Observe a model that merges two Linears when their quant methods match."""
from contextlib import nullcontext
import json
import sys
from types import ModuleType, SimpleNamespace

from serving_dispatch_support import _config, _moe_scheme, _scheme
from serving_moe_dispatch_support import runtime_modules as runtime_modules
from tessera.serving.contract import classify_construction, load_serving_contract, validate_serving_contract
from tools import tessera_construction_census as census
from tools import tessera_update_construction_block as updater


def test_stock_and_selected_construction(runtime_modules, tmp_path, monkeypatch):
    import torch
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.linear import LinearBase
    from tessera.serving import config, moe_route
    from tessera.serving.scheme import TESSERA_MODE_ENV

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    monkeypatch.setattr(config, "build_tessera_method", lambda *a: object())
    monkeypatch.setattr(moe_route, "build_tessera_moe_method", lambda *a: RoutedExperts())
    monkeypatch.setattr(config, "declare_compile_identity", lambda **kw: None)
    engine_options = []
    hf = SimpleNamespace(architectures=["TestModel"], num_hidden_layers=1)
    class EngineArgs:
        def __init__(self, **kwargs):
            engine_options.append(kwargs)

        def create_engine_config(self):
            return SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16, hf_config=hf))

    class Linear(LinearBase):
        def named_parameters(self, recurse=False):
            return []

    def construct(vllm_config):
        quant = vllm_config.quant_config
        def linear(name, sizes):
            layer = Linear(2048, sum(sizes), quant_config=quant, prefix=name)
            layer.output_sizes = sizes
            layer.quant_method = quant.get_quant_method(layer, name)
            return layer
        qkv = linear("attention.qkv", [8192, 512, 512])
        indexer = linear("attention.indexer", [640])
        experts = RoutedExperts()
        experts.quant_method = quant.get_quant_method(experts, "mlp.experts")
        live = [("attention.qkv", qkv), ("mlp.experts", experts)]
        if type(qkv.quant_method) is type(indexer.quant_method):
            qkv.output_sizes.append(640)
            qkv.output_size += 640
        else:
            live.append(("attention.indexer", indexer))
        return SimpleNamespace(named_modules=lambda: iter(live))

    for name, attrs in {
        "vllm.engine.arg_utils": {"EngineArgs": EngineArgs},
        "vllm.model_executor.model_loader.utils": {"initialize_model": construct},
    }.items():
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys.modules["vllm.config"], "set_current_vllm_config",
                        lambda *a, **kw: nullcontext(), raising=False)
    for name in ("init_distributed_environment", "initialize_model_parallel"):
        monkeypatch.setattr(sys.modules["vllm.distributed"], name, lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(census, "_set_default_torch_dtype", lambda: lambda dtype: nullcontext())
    monkeypatch.setattr(census, "_free_port", lambda: 1)
    monkeypatch.setattr(sys.modules["vllm"], "__version__", "test", raising=False)
    from tessera.serving import runtime_image
    monkeypatch.setattr(runtime_image, "declared_reference", lambda image: {"image": image, "record": {"local_id": "test-id"}})
    path = tmp_path / "receipt.json"
    command = ["census", str(tmp_path), str(path), "--runtime-image", "test-image"]
    monkeypatch.setattr(sys, "argv", command)
    assert census.main() == 0
    stock = json.loads(path.read_text())
    assert engine_options[-1]["trust_remote_code"] is True
    assert not engine_options[-1].get("language_model_only")
    assert [r["prefix_pattern"] for r in stock["linears"]] == ["attention.qkv"]
    assert [r["prefix_pattern"] for r in stock["offered_non_linear"]] == ["mlp.experts"]
    assert stock["removed_quant_config_calls"] == [["attention.indexer", "Linear"]]

    selection = tmp_path / "selection.json"
    sizes = [8192, 512, 512]
    dense = _scheme(rows=sum(sizes), columns=2048, roles=list(zip("qkv", sizes)))
    selection.write_text(json.dumps(_config(dense, ["attention.qkv"], ["attention.indexer"],
        {"packed": {"targets": ["mlp.experts"], "scheme": _moe_scheme()}})))
    monkeypatch.setattr(sys, "argv", command + ["--selection-json", str(selection),
        "--no-trust-remote-code", "--language-model-only", "--vllm-commit", "upstream",
        "--kernel-build", "kernels", "--tessera-commit", "plugin", "--tokenizer", "/model/tokenizer-compat",
        "--tokenizer-mode", "hf", "--moe-backend", "triton", "--engram-config", '{"disk_offload":true}'])
    assert census.main() == 0
    assert engine_options[-1]["trust_remote_code"] is False
    assert engine_options[-1]["language_model_only"] is True
    selected = json.loads(path.read_text())
    expected = {"tokenizer": "/model/tokenizer-compat", "tokenizer_mode": "hf",
                "moe_backend": "triton", "engram_config": {"disk_offload": True}}
    assert {key: engine_options[-1][key] for key in expected} == selected["model"]["engine_options"] == expected
    assert selected["schema"] == "tessera.construction-census.v1"
    assert selected["view"] == "selected"
    assert not selected["weights_loaded"] and not selected["forward_executed"]
    assert set(selected["selection"]["targets"]) == {"attention.qkv", "mlp.experts"}
    assert selected["selection"]["missing_calls"] == []
    assert selected["removed_quant_config_calls"] == []
    expert, = selected["offered_non_linear"][0]["instances"]
    assert expert["prefix"] == expert["module_name"] == "mlp.experts"
    assert expert["quant_method_class"].endswith(".RoutedExperts")
    indexer, qkv = selected["linears"]
    assert (qkv["prefix_pattern"], qkv["output_sizes"]) == ("attention.qkv", sizes)
    assert (indexer["prefix_pattern"], indexer["quant_method"], indexer["output_sizes"],
            indexer["input_sizes"]) == ("attention.indexer", "UnquantizedLinearMethod", [640], [2048])
    monkeypatch.setattr(updater, "ROOT", tmp_path)
    contract = dict(load_serving_contract())
    contract["construction"] = updater.build_block({"construction": {"architectures": []}}, [path])
    validate_serving_contract(contract)
    entry, = contract["construction"]["architectures"]
    for key, value in {"vllm_commit": "upstream", "kernel_build": "kernels", "tessera_commit": "plugin"}.items():
        assert entry["runtime"][key] == selected["runtime"][key] == value
    # The indexer was offered, but selecting its method can change the live QKV partitions.
    for target in ("attention.qkv", "mlp.experts"):
        assert classify_construction(entry, target, selected_only=True) == ("offered", target)
    assert classify_construction(entry, "attention.indexer", selected_only=True) == ("unselected", "attention.indexer")
