"""Check portable activation choices at plan, publication and worker boundaries."""
import json
import sys
from functools import partial
from types import SimpleNamespace

import pytest
torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file

from export_serving_support import activation_checkpoint, written_scheme
from serving_dispatch_support import (
    TARGET, TESSERA_MODE_ENV, _config, _moe_scheme, _scheme, runtime_modules as runtime_modules,
)
from serving_nvfp4_moe_route_support import _layer
from window_nvfp4_serving_support import install_moe_protocol
from tessera import activation_operators as ops, export_serving as export, metadata
from tessera.activation_operators import FP8_T2, NVFP4_ACTIVATION_CONTRACT as STATIC, NVFP4_T2
from tessera.metadata import TESSERA_NVFP4 as FAMILY, module_activation_contract
from tessera.serving import backend, lane, nvfp4_moe_route, nvfp4_route
from tessera.serving.scheme import validate_tessera_scheme
from tessera.serving_parts import merge_serving_parts, static_input_scale_bytes
from tessera.shared_alphabet import checkpoint_tables

PORTABLE = {"sm_121": NVFP4_T2, "gfx1201": STATIC}
DYNAMIC = {"sm_121": NVFP4_T2}
V1 = "tessera_activation_v1"


@pytest.fixture(autouse=True)
def resident(monkeypatch):
    lane.reset_for_tests()
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    monkeypatch.setattr(backend, "probed_platform_token", lambda *a, **kw: "sm_121")
    yield
    lane.reset_for_tests()


@pytest.mark.parametrize("fields,expected,price,method", [
    ({}, STATIC, 4, "tessera"), ({"activation_contract": STATIC}, STATIC, 4, "tessera"),
    ({"activation_contract": NVFP4_T2}, NVFP4_T2, 0, V1),
])
def test_legacy_singleton(fields, expected, price, method, runtime_modules):
    scheme = _scheme(**fields)
    raw = export.serving_quantization_config(_config(scheme)["config_groups"], [])
    assert raw["quant_method"] == method
    assert "activation_operators" not in raw["config_groups"]["tessera"]["scheme"]
    assert runtime_modules.from_config(raw).target_scheme[TARGET]["activation_contract"] == expected
    assert static_input_scale_bytes(FAMILY, fields.get("activation_contract")) == price
    for platform in (None, "sm_121", "gfx1201", "sm_120"):
        assert module_activation_contract(FAMILY, fields, TARGET, platform=platform) == expected
    assert ops.activation_quant_method_for_operators([expected]) == method


@pytest.mark.parametrize("raw", [None, {}, [], {"": STATIC}, {" ": STATIC}, {1: STATIC},
                                 {"*": STATIC}, {"default": STATIC}, {"sm_121 ": STATIC, **DYNAMIC},
                                 {"sm_121": None}, {"sm_121": "unknown"}, {"sm_121": FP8_T2}])
def test_invalid_map(raw):
    with pytest.raises(ValueError, match="activation_operators"):
        module_activation_contract(FAMILY, {"activation_operators": raw}, TARGET)


def test_closed_lookup_and_consistency():
    fields = {"activation_operators": PORTABLE, "activation_contract": STATIC}
    declared = metadata.module_activation_operators(FAMILY, fields, TARGET)
    assert list(declared) == ["gfx1201", "sm_121"]
    for platform, expected in PORTABLE.items():
        assert module_activation_contract(FAMILY, fields, TARGET, platform=platform) == expected
        assert validate_tessera_scheme(_scheme(**fields), TARGET, platform=platform)["activation_contract"] == expected
    with pytest.raises(ValueError, match="platform"):
        module_activation_contract(FAMILY, fields, TARGET)
    with pytest.raises(ops.UnsupportedPlatformOperatorError) as error:
        module_activation_contract(FAMILY, fields, TARGET, platform="sm_120")
    assert all(text in str(error.value) for text in (TARGET, "sm_120", str(sorted(PORTABLE))))
    same = dict.fromkeys(PORTABLE, STATIC)
    assert module_activation_contract(FAMILY, {"activation_operators": same}, TARGET) == STATIC
    with pytest.raises(ValueError, match="activation_contract"):
        metadata.module_activation_operators(FAMILY, dict(fields, activation_operators=DYNAMIC), TARGET)
    with pytest.raises(ValueError, match="w2"):
        metadata.module_activation_operators(FAMILY, dict(fields, groups={"w2": {"activation_operators": same}}), TARGET)
    with pytest.raises(ValueError, match="unknown"):
        ops.normalize_activation_operator_map({"sm_121": "unknown"}, allowed_operators=["unknown"], target=TARGET)


def test_routed_plan_checks_each_binding():
    stack = "model.layers.0.mlp.experts"
    shapes = {f"{stack}.0.{role}.weight": (256, 256) for role in export.EXPERT_PROJECTIONS}
    config = {"hidden_size": 256, "moe_intermediate_size": 256, "num_experts": 1}

    def plan(bindings, platform):
        spec = {"grid": "E2M1x2", "q256": 896, "activation_operators": bindings}
        return export.project_expert_plan(shapes, config, {stack: spec}, target_platform=platform)["stacks"][stack]

    for platform, operator in PORTABLE.items():
        record = plan(PORTABLE, platform)
        assert record["activation_contract"] == operator and record["activation_operators"] == PORTABLE
    for other in ("gfx1201", "gfx1151", "sm_120"):
        with pytest.raises((ValueError, SystemExit), match=other):
            plan({**DYNAMIC, other: NVFP4_T2}, "sm_121")
        with pytest.raises(SystemExit, match=other):
            export.check_recipe(export.grid_for("E2M1x2"), 896, activation_operators={other: NVFP4_T2},
                                allow_unserveable=True)
    with pytest.raises((ValueError, SystemExit), match="gfx1201"):
        plan(DYNAMIC, "gfx1201")


@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("bindings,platform", [(PORTABLE, "sm_121"), (PORTABLE, "gfx1201"), (DYNAMIC, "sm_121")])
def test_export_portable_scales(tmp_path, monkeypatch, routed, bindings, platform):
    source = tmp_path / "source"
    source.mkdir()
    module, out = activation_checkpoint(source, monkeypatch, "E2M1x2", 896, NVFP4_T2, routed, False)
    plan = source / "plan.json"
    target = module if routed else module + ".weight"
    plan.write_text(json.dumps({target: {"grid": "E2M1x2", "q256": 896, "activation_operators": bindings}}))
    donors = [module + ".0." + p for p in ("w1", "w2", "w3")] if routed else [module]
    scales = tmp_path / "scales.safetensors"
    save_file({name + ".input_global_scale": torch.tensor([2.]) for name in donors}, str(scales))
    for name in ("encode_linear_planes", "encode_linears_planes"):
        monkeypatch.setattr(export, name, partial(getattr(export, name), scale_refit=0))
    partition = platform == "gfx1201"
    extra = ["--partition", "0/1", "--partition-runtime-image", "test/image@sha256:" + "b" * 64] if partition else []
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--target-platform", platform, "--input-scales", str(scales),
                                      "--no-verify", "--fit-tp-size", "1", *extra])
    export.main()
    shard = "model.safetensors"
    if partition:
        merge_serving_parts([out], tmp_path / "merged", source)
        out = tmp_path / "merged"
        shard, = set(json.loads((out / "model.safetensors.index.json").read_text())["weight_map"].values())
    manifest = json.loads((out / export.WIRE_MANIFEST_NAME).read_text())
    assert json.loads((out / "config.json").read_text())["quantization_config"]["quant_method"] == V1
    for record in (written_scheme(out, module), manifest["modules"][module]):
        assert record["activation_operators"] == bindings and record["activation_contract"] == bindings[platform]
    tensors = load_file(str(out / shard))
    actual = {key: value.item() for key, value in tensors.items() if key.endswith("input_global_scale")}
    expected = {name + (".input_global_scale" if routed else ".trellis_input_global_scale"): 2. for name in donors}
    assert actual == (expected if bindings == PORTABLE else {})
    items = manifest["totals"]["per_rank"]["ranks"][0]["items"]
    assert items["dense_static_input_scale_bytes"] == 0
    if routed:
        priced = export.reprice_routed_tables(manifest, lambda key: tensors[key].numpy().tobytes(),
                                              shared_tables=checkpoint_tables(out))
        assert priced["modules"][module] == manifest["modules"][module]


def test_plugin_resolves_only_the_probed_platform(runtime_modules, monkeypatch):
    scheme = _scheme(activation_operators=PORTABLE, activation_contract=NVFP4_T2)
    monkeypatch.setenv("TESSERA_PLATFORM_TOKEN", "sm_121")
    monkeypatch.setattr(backend, "probed_platform_token", lambda *a, **kw: "gfx1201")
    with pytest.raises(ValueError, match=V1):
        runtime_modules.from_config(_config(scheme))
    raw = _config(scheme, quant_method=V1)
    resolved = runtime_modules.from_config(raw).target_scheme[TARGET]
    assert resolved["activation_contract"] == STATIC
    assert validate_tessera_scheme(resolved, TARGET)["activation_contract"] == STATIC
    static = _scheme(activation_operators={"gfx1201": STATIC})
    assert runtime_modules.from_config(_config(static)).target_scheme[TARGET]["activation_contract"] == STATIC
    with pytest.raises(ValueError, match="quant_method"):
        runtime_modules.from_config(_config(static, quant_method=V1))
    monkeypatch.setattr(backend, "probed_platform_token", lambda *a, **kw: "gfx1151")
    with pytest.raises(ops.UnsupportedPlatformOperatorError, match="gfx1151"):
        runtime_modules.from_config(raw)
    with pytest.raises(ops.UnsupportedPlatformOperatorError, match="gfx1151"):
        runtime_modules.from_config(_config(_scheme(activation_operators=DYNAMIC), quant_method=V1))


def test_worker_uses_its_device_when_config_was_copied(runtime_modules, monkeypatch):
    cfg = runtime_modules.from_config(_config(_scheme(activation_operators=PORTABLE), quant_method=V1))
    assert cfg.target_scheme[TARGET]["activation_contract"] == NVFP4_T2
    monkeypatch.setattr(backend, "probed_platform_token", lambda *a, **kw: "gfx1201")
    cfg._declare_once()
    assert cfg.target_scheme[TARGET]["activation_contract"] == STATIC


def test_rank_agreement():
    assert ops.require_rank_operator_agreement(TARGET, [STATIC, STATIC]) == STATIC
    assert ops.require_rank_operator_agreement(TARGET, {2: NVFP4_T2, 5: NVFP4_T2}) == NVFP4_T2
    with pytest.raises(ValueError, match="rank"):
        ops.require_rank_operator_agreement(TARGET, [])
    with pytest.raises(ValueError) as error:
        ops.require_rank_operator_agreement(TARGET, {2: STATIC, 5: NVFP4_T2})
    assert all(text in str(error.value) for text in (TARGET, "2", "5", STATIC, NVFP4_T2))


@pytest.mark.parametrize("group", ["tp", "ep"])
def test_worker_refuses_divergent_ranks(runtime_modules, monkeypatch, group):
    distributed = sys.modules["vllm.distributed"]
    scheme = _moe_scheme(hidden=512, inter=512, family=FAMILY, grid="E2M1x2", plane="LUT", activation_operators=PORTABLE)
    cfg = runtime_modules.from_config(_config(scheme, quant_method=V1))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    for kind in ("tp", "ep"):
        peers = SimpleNamespace(world_size=2 if kind == group else 1, cpu_group=kind)
        monkeypatch.setattr(distributed, f"get_{kind}_group", lambda g=peers: g, raising=False)

    def gather(results, local, group):
        assert local == {TARGET: NVFP4_T2}
        results[:] = [local, {TARGET: STATIC}]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(ValueError, match=STATIC):
        cfg._declare_once()


@pytest.mark.parametrize("routed", [False, True])
def test_t2_loads_only_portable_scales(runtime_modules, monkeypatch, routed):
    install_moe_protocol(monkeypatch)
    for bindings in (DYNAMIC, PORTABLE):
        if routed:
            raw = _moe_scheme(experts=2, hidden=512, inter=512, family=FAMILY, grid="E2M1x2", plane="LUT",
                              activation_operators=bindings)
            layer = _layer()
            scheme = runtime_modules.from_config(_config(raw, quant_method=V1)).target_scheme[TARGET]
            method = nvfp4_moe_route.build_tessera_nvfp4_moe_method(scheme, TARGET, "resident", layer)
            method.create_weights(layer, 2, 512, 512, torch.bfloat16)
            assert hasattr(layer, "w13_input_global_scale") == (bindings == PORTABLE)
            assert hasattr(layer, "w2_input_global_scale") == (bindings == PORTABLE)
            if bindings == PORTABLE:
                scale = layer.w13_input_global_scale
                with pytest.raises(ValueError, match="finite positive"):
                    scale.weight_loader(scale, torch.tensor([0.]), "input_global_scale", "w1", 0)
                scale.weight_loader(scale, torch.tensor([2.]), "input_global_scale", "w1", 0)
                assert scale[0, 0].item() == 2.
        else:
            raw = _scheme(activation_operators=bindings)
            layer = torch.nn.Module()
            layer.tp_size, layer.tp_rank = 1, 0
            scheme = runtime_modules.from_config(_config(raw, quant_method=V1)).target_scheme[TARGET]
            method = nvfp4_route.build_tessera_nvfp4_method(scheme, TARGET, "resident")
            method.create_weights(layer, 1024, [1024, 512, 512], 1024, 2048, torch.bfloat16)
            assert hasattr(layer, "trellis_input_global_scale") == (bindings == PORTABLE)
            if bindings == PORTABLE:
                with pytest.raises(ValueError, match="finite positive"):
                    method.process_weights_after_loading(layer)


@pytest.mark.parametrize("library", [metadata.REGDIRECT_LIBRARY, "e4m3mma"])
def test_fp8_routed_library_follows_the_operator(library):
    bindings = {"sm_121": FP8_T2, "gfx1201": ops.FP8_ACTIVATION_CONTRACT}
    raw = _moe_scheme(activation_operators=bindings, native_library=library)
    assert export.checkpoint_quant_method(_config(raw)["config_groups"]) == V1
    for platform, operator in bindings.items():
        declared = validate_tessera_scheme(raw, TARGET, platform=platform)
        assert declared["activation_contract"] == operator
        assert declared["native_library"] == (metadata.REGDIRECT_LIBRARY if operator == FP8_T2 else "e4m3mma")
    with pytest.raises(ValueError, match="native_library"):
        validate_tessera_scheme(dict(raw, native_library="value"), TARGET, platform="sm_121")
