"""Check source quantization at export and at the vLLM registry boundary."""
import copy
import json
import sys
from functools import partial
from types import SimpleNamespace
from typing import Literal

import pytest

pytest.importorskip("torch")

from export_serving_support import mixed_dense_checkpoint
from serving_dispatch_support import (
    TARGET, TESSERA_MODE_ENV, _config, _layer, _moe_scheme,
    _the_platform_these_tests_are_about as _the_platform_these_tests_are_about,
    runtime_modules as runtime_modules,
)
from window_nvfp4_serving_support import install_moe_protocol
from tessera import SUPPORTED_QUANT_METHODS, export_serving as export
from tessera.serving import lane
from tessera.serving.weights_mapper import PrefixRename

KEY = "passthrough_quantization_config"
LINEAR, MOE = "model.proj", "model.experts"
MIXED = {"quant_method": "fp8", "weight_block_size": [32, 32], "scale_fmt": "ue8m0", "expert_dtype": "fp4"}
FP8 = {"quant_method": "fp8", "weight_block_size": [128, 128], "scale_fmt": "float32"}
MXFP4 = {"quant_method": "mxfp4", "ignored_layers": ["model.head"]}
INVALID = [[], {}, {"format": "fp8"}, *({"quant_method": method}
           for method in (None, 1, "", " ", *SUPPORTED_QUANT_METHODS))]


@pytest.fixture(autouse=True)
def mode(monkeypatch):
    lane.reset_for_tests()
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    yield
    lane.reset_for_tests()


def _plugin(source):
    from tessera.serving.config import TesseraConfig

    group = {"targets": ["wired.experts"], "scheme": _moe_scheme()}
    return TesseraConfig.from_config({**_config(ignore=(LINEAR, MOE), extra_groups={"moe": group}), KEY: source})


def test_bf16_omits_source_and_keeps_stock_methods(runtime_modules):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    groups = _config()["config_groups"]
    raw = export.serving_quantization_config(groups, [LINEAR, MOE], passthrough_quantization_config=None)
    assert KEY not in raw
    assert json.dumps(raw) == json.dumps(export.serving_quantization_config(groups, [LINEAR, MOE]))
    cfg = runtime_modules.from_config(raw)
    assert isinstance(cfg.get_quant_method(_layer(), LINEAR), UnquantizedLinearMethod)
    assert cfg.get_quant_method(RoutedExperts(), MOE) is None
    assert getattr(cfg, "weight_block_size", None) is None


@pytest.mark.parametrize("source", [MIXED, FP8, MXFP4])
def test_export_copies_nested_source_fields(source):
    payload = copy.deepcopy(source)
    raw = export.serving_quantization_config(_config()["config_groups"], [LINEAR], **{KEY: payload})
    next(v for v in payload.values() if isinstance(v, list)).clear()
    assert raw[KEY] == source


@pytest.mark.parametrize("source", INVALID)
@pytest.mark.parametrize("side", ["export", "plugin"])
def test_invalid_source_fails_at_parse(source, side):
    with pytest.raises(ValueError, match=KEY):
        if side == "export":
            export.serving_quantization_config({}, [], **{KEY: source})
        else:
            _plugin(source)


def test_padded_tessera_method_is_recursive():
    with pytest.raises(ValueError, match="cannot delegate to Tessera"):
        _plugin({"quant_method": " tessera "})


def test_export_writes_source_only_inside_a_tessera_checkpoint(tmp_path, monkeypatch):
    out, _, _ = mixed_dense_checkpoint(tmp_path, monkeypatch)
    src = tmp_path / "src"
    path = src / "config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "quantization_config": MIXED}))
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    with monkeypatch.context() as patch:
        passthrough = tmp_path / "copy"
        patch.setattr(sys, "argv", ["export", str(src), str(passthrough), "--layers", "0", "--device", "cpu"])
        export.main()
        assert json.loads((passthrough / "config.json").read_text())["quantization_config"] == MIXED
    export.main()
    written = json.loads((out / "config.json").read_text())["quantization_config"]
    assert written["quant_method"] in SUPPORTED_QUANT_METHODS
    assert written[KEY] == MIXED


@pytest.fixture
def registry(monkeypatch):
    from vllm.model_executor.layers import quantization
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    class Source(QuantizationConfig):
        _private = "hidden"

        @classmethod
        def from_config(cls, cfg):
            obj = cls()
            obj.weight_block_size = cfg.pop("weight_block_size", None)
            obj.ignored_layers = cfg.get("ignored_layers", [])
            obj.packed_modules_mapping = {}
            obj.mappers = []
            return obj

        @classmethod
        def override_quantization_method(cls, cfg, user_quant, hf_config=None):
            assert user_quant is None

        def apply_vllm_mapper(self, mapper):
            self.mappers.append(mapper)

        def get_quant_method(self, layer, prefix):
            return self.method, layer, prefix

    class Plain(Source):
        method = "fp8"

        def get_quant_method(self, layer, prefix):
            self.seen_mapping = self.packed_modules_mapping
            parent, _, name = prefix.rpartition(".")
            shards = self.seen_mapping.get(name)
            if shards and all(f"{parent}.{shard}" in self.ignored_layers for shard in shards):
                return UnquantizedLinearMethod()
            return super().get_quant_method(layer, prefix)

    class Legacy(Source):
        method = "mxfp4"

        @classmethod
        def override_quantization_method(cls, cfg, user_quant):
            assert user_quant is None

    class Mixed(Plain):
        @classmethod
        def override_quantization_method(cls, cfg, user_quant, hf_config=None):
            if cfg == MIXED and user_quant is None and getattr(hf_config, "model_type", None) == "mixed":
                return "mixed"

        def get_quant_method(self, layer, prefix):
            return ("mxfp4" if isinstance(layer, RoutedExperts) else "fp8"), layer, prefix

    classes = {"fp8": Plain, "mxfp4": Legacy, "mixed": Mixed}
    monkeypatch.setattr(quantization, "QuantizationMethods", Literal["fp8", "mxfp4"], raising=False)
    monkeypatch.setattr(quantization, "QUANTIZATION_METHODS", [*SUPPORTED_QUANT_METHODS, *classes], raising=False)
    monkeypatch.setattr(quantization, "get_quantization_config", classes.__getitem__, raising=False)
    return classes


@pytest.mark.parametrize("early", [True, False])
def test_packed_modules_mapping_controls_fused_skip(registry, monkeypatch, early):
    from vllm import config
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    cfg = _plugin({**FP8, "ignored_layers": ["model.left", "model.right"]})
    layer = _layer()
    if not early:
        assert cfg.get_quant_method(layer, LINEAR) == ("fp8", layer, LINEAR)
    cfg.packed_modules_mapping = {"proj": ["left", "right"]}
    assert isinstance(cfg.get_quant_method(layer, LINEAR), UnquantizedLinearMethod)
    assert cfg.seen_mapping is cfg.packed_modules_mapping
    previous = cfg.mappers
    cfg.packed_modules_mapping = {}
    assert cfg.get_quant_method(layer, LINEAR) == ("fp8", layer, LINEAR)
    assert cfg.seen_mapping is cfg.packed_modules_mapping
    cfg.packed_modules_mapping.update(proj=["left", "right"])
    assert isinstance(cfg.get_quant_method(layer, LINEAR), UnquantizedLinearMethod)
    assert cfg.mappers is previous
    current = SimpleNamespace(model_config=SimpleNamespace(hf_config=object()))
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: current)
    assert isinstance(cfg.get_quant_method(layer, LINEAR), UnquantizedLinearMethod)
    assert cfg.mappers is not previous
    assert cfg.seen_mapping is cfg.packed_modules_mapping


@pytest.mark.parametrize("source", [FP8, MXFP4])
def test_only_ignored_modules_use_the_source_method(registry, source, monkeypatch):
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    cfg = _plugin(source)
    linear, moe = _layer(), RoutedExperts()
    for layer, prefix in ((linear, LINEAR), (moe, MOE)):
        assert cfg.get_quant_method(layer, prefix) == (source["quant_method"], layer, prefix)
        with pytest.raises(ValueError, match="undeclared"):
            cfg.get_quant_method(layer, "undeclared")
    assert type(cfg.get_quant_method(linear, TARGET)).__name__ == "TesseraNvfp4LinearMethod"
    install_moe_protocol(monkeypatch)
    moe.moe_config = SimpleNamespace(is_act_and_mul=True, moe_parallel_config=SimpleNamespace(tp_rank=0, tp_size=1))
    assert type(cfg.get_quant_method(moe, "wired.experts")).__name__ == "TesseraMoEMethod"


@pytest.mark.parametrize("early", [True, False])
def test_model_override_and_body_mapper_survive_draft(registry, monkeypatch, early):
    from vllm import config
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    source = copy.deepcopy(MIXED)
    cfg = _plugin(source)
    source["weight_block_size"].clear()
    body, draft = PrefixRename("model.", "body."), PrefixRename("model.", "draft.")
    linear, moe = _layer(), RoutedExperts()
    if early:
        assert cfg.get_quant_method(moe, MOE) == ("fp8", moe, MOE)
    cfg.apply_vllm_mapper(body)
    cfg.apply_vllm_mapper(draft)
    previous_mappers = cfg.mappers
    assert previous_mappers == [body]
    assert cfg.weight_block_size == [32, 32]
    cfg.weight_block_size.clear()
    current = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="mixed")))
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: current)
    assert cfg.get_quant_method(moe, "body.experts") == ("mxfp4", moe, "body.experts")
    assert cfg.get_quant_method(linear, "body.proj") == ("fp8", linear, "body.proj")
    assert cfg.weight_block_size == [32, 32]
    assert cfg.mappers == [body]
    assert cfg.mappers is not previous_mappers
    resolved = cfg.mappers
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: None)
    assert cfg.get_quant_method(moe, "body.experts") == ("mxfp4", moe, "body.experts")
    assert cfg.mappers is resolved
    for name in ("unknown", "_private", "__missing__"):
        with pytest.raises(AttributeError):
            getattr(cfg, name)


def test_custom_override_precedes_builtin(registry, monkeypatch):
    from vllm import config
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    current = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="mixed")))
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: current)
    monkeypatch.setattr(registry["fp8"], "override_quantization_method", lambda *a, **kw: "fp8")
    moe = RoutedExperts()
    assert _plugin(MIXED).get_quant_method(moe, MOE) == ("mxfp4", moe, MOE)


def test_missing_method_and_empty_override_do_not_stop_probing(registry, monkeypatch):
    from vllm.model_executor.layers import quantization

    def lookup(name):
        if name == "mixed":
            raise ImportError(name)
        return registry[name]

    monkeypatch.setattr(quantization, "get_quantization_config", lookup)
    monkeypatch.setattr(registry["fp8"], "override_quantization_method", lambda *a, **kw: "")
    layer = _layer()
    assert _plugin(MXFP4).get_quant_method(layer, LINEAR) == ("mxfp4", layer, LINEAR)
    monkeypatch.setattr(registry["mxfp4"], "override_quantization_method", lambda *a: " tessera ")
    with pytest.raises(ValueError, match="cannot delegate to Tessera"):
        _plugin(MXFP4).get_quant_method(layer, LINEAR)


@pytest.mark.parametrize("method", [*SUPPORTED_QUANT_METHODS, "alias", "instance"])
def test_refuse_recursive_override(registry, method, monkeypatch, runtime_modules):
    nested = runtime_modules.from_config(_config())
    if method == "alias":
        monkeypatch.setattr(registry["mixed"], "from_config", lambda cfg: nested)
        method = "mixed"
    override = nested if method == "instance" else method
    monkeypatch.setattr(registry["mixed"], "override_quantization_method", lambda *a, **kw: override)
    with pytest.raises(ValueError, match="(?i)tessera"):
        _plugin(FP8).get_quant_method(_layer(), LINEAR)


def test_override_type_error_is_not_a_legacy_signature(registry, monkeypatch):
    def broken(cfg, user_quant, hf_config):
        raise TypeError("invalid override input")

    monkeypatch.setattr(registry["mixed"], "override_quantization_method", broken)
    with pytest.raises(TypeError, match="invalid override input"):
        _plugin(FP8).get_quant_method(_layer(), LINEAR)
