"""Check stock plugin registration after the NoPE flag removal."""
import os
import sys
from importlib import reload

import pytest


@pytest.fixture
def mode_reads(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith("TESSERA_"):
            monkeypatch.delenv(name)
    mode_reads = []
    getitem = type(os.environ).__getitem__

    def read_env(env, key):
        if key == "TESSERA_SERVE_MODE":
            mode_reads.append(key)
        return getitem(env, key)

    monkeypatch.setattr(type(os.environ), "__getitem__", read_env)
    return mode_reads


def test_zero_tessera_environment_imports_without_torch(monkeypatch, mode_reads):
    monkeypatch.setitem(sys.modules, "torch", None)
    import tessera
    from tessera import serving

    reload(tessera)
    reload(serving)
    assert callable(serving.register)
    assert mode_reads == []


def test_zero_tessera_environment(monkeypatch, tmp_path, mode_reads):
    pytest.importorskip("torch")
    import hashlib
    from importlib.util import find_spec
    from types import ModuleType, SimpleNamespace
    from unittest.mock import Mock

    import tessera
    from tessera import serving
    from tessera.serving import flags, mhc_fusion

    monkeypatch.setattr(flags, "_LATCHED", {})

    def stub(name, **attributes):
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
        return module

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
    class UnquantizedLinearMethod:
        pass

    stub("vllm.model_executor.layers.linear", LinearBase=LinearBase,
         UnquantizedLinearMethod=UnquantizedLinearMethod)
    context = SimpleNamespace(
        quant_config=stock_quant, compilation_config=SimpleNamespace(static_forward_context={}))
    vllm_config = stub("vllm.config", get_current_vllm_config=lambda: context,
                       get_current_vllm_config_or_none=lambda: context)
    stub("vllm", config=vllm_config)

    from tessera.serving import stock_nvfp4_t2

    class Stock:
        is_monolithic = property(lambda self: True)

        def process_weights_after_loading(self, layer):
            return "converted"

        def get_fused_moe_quant_config(self, layer):
            return "stock"

        def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
            return "stock"

    stock_source = tmp_path / "stock.py"
    stock_source.write_text("inspected stock fixture")
    modules = [ModuleType(name) for name in stock_nvfp4_t2._MODULES]
    for module in modules:
        module.__file__ = str(stock_source)
    Stock.process_weights_after_loading.__module__ = modules[0].__name__
    setattr(modules[0], stock_nvfp4_t2._METHOD, Stock)
    monkeypatch.setattr(stock_nvfp4_t2, "import_modules", lambda _: (modules, ""))
    digest = hashlib.sha256(stock_source.read_bytes()).hexdigest()
    monkeypatch.setattr(stock_nvfp4_t2, "_IMAGE",
                        stock_nvfp4_t2.InspectedInterface("fixture", (digest,) * len(modules)))
    # Use the real Tessera config with the test's vLLM base class.
    config_module = "tessera.serving.config"
    monkeypatch.setitem(sys.modules, config_module, sys.modules.get(config_module))
    del sys.modules[config_module]
    monkeypatch.setattr(serving, "config", None, raising=False)
    mask_module = "tessera.serving.mla_sparse_sm120"
    stub(mask_module, __spec__=find_spec(mask_module),
         install=lambda: pytest.fail("stock registration installed the mask override"))

    serving.register()
    serving.register()
    override_reads = {name: value for name, value in flags._LATCHED.items()
                      if name.startswith(("TESSERA_RESEARCH_", "TESSERA_GLM53_"))}
    assert override_reads == {"TESSERA_RESEARCH_MLA_MASK_SKIP": ""}
    config_type = configs["tessera"]
    assert configs == {"compressed-tensors": stock_quant,
                       **dict.fromkeys(tessera.SUPPORTED_QUANT_METHODS, config_type)}
    configs["tessera"] = object()
    with pytest.raises(ValueError, match="tessera already registered"):
        serving.register()

    assert Stock.process_weights_after_loading._stock_nvfp4_t2
    method = Stock()
    method.moe = object()
    assert method.process_weights_after_loading(SimpleNamespace(layer_name="experts")) == "converted"
    assert LinearBase(prefix="stock.proj").quant_config is None
    assert mode_reads == []

    checkpoint = {"quant_method": "tessera", "ignore": ["stock.proj"], "config_groups": {"proj": {
        "targets": ["model.layers.0.mlp.down_proj"],
        "scheme": {"family": "TESSERA_FP8", "grid": "E4M3", "body": "WINDOW", "plane": "CHANNEL",
                   "q256": 1024, "rows": 1024, "columns": 2048, "wire_bytes": 262144,
                   "roles": [["down_proj", 1024]]},
    }}}
    with pytest.raises(ValueError, match="TESSERA_SERVE_MODE"):
        config_type.from_config(checkpoint)
    assert mode_reads == ["TESSERA_SERVE_MODE"]
    monkeypatch.setenv("TESSERA_SERVE_MODE", "resident")
    config = config_type.from_config(checkpoint)
    assert config._mode == "resident"

    context.quant_config = config
    install_mhc = Mock(wraps=mhc_fusion.install_mhc_fusion)
    monkeypatch.setattr(mhc_fusion, "install_mhc_fusion", install_mhc)
    assert isinstance(config.get_quant_method(LinearBase(), "stock.proj"), UnquantizedLinearMethod)
    install_mhc.assert_called_once_with(context)
