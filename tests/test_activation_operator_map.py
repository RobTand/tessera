"""Check portable activation choices at plan, publication and worker boundaries."""
import json
import sys
from functools import partial
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from tessera import activation_operators as ops, metadata, serving_parts
from tessera.activation_operators import FP8_T2, NVFP4_ACTIVATION_CONTRACT as STATIC, NVFP4_T2
from tessera.metadata import TESSERA_NVFP4 as FAMILY, module_activation_contract
from tessera.serving import backend, lane
from tessera.serving.scheme import TESSERA_MODE_ENV, validate_tessera_scheme
from tessera.serving_parts import merge_serving_parts, static_input_scale_bytes

HAS_TORCH = find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="export and worker fixtures need torch")
if HAS_TORCH:
    import torch
    from safetensors.torch import load_file, save_file
    from _tied_vocab import CUDA_CONFIG, KEY, OWNER, source
    from export_serving_support import _write, activation_checkpoint, written_scheme
    from serving_dispatch_support import TARGET, _config, _moe_scheme, _scheme, runtime_modules as runtime_modules
    from serving_nvfp4_moe_route_support import SHARDS, _layer, _load_wires, _stack
    from window_nvfp4_serving_support import install_moe_protocol
    from tessera import embedding_export, export_serving as export, routed_fused_e2m1
    from tessera.serving import native_ops, nvfp4_moe_route, nvfp4_quant, nvfp4_route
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
@needs_torch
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
        module_activation_contract(FAMILY, {"activation_operators": raw}, "dense")


@needs_torch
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


@needs_torch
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


@pytest.mark.parametrize("rung", [512, 896])
@needs_torch
def test_head_checks_each_platform_before_encoding_and_at_merge(tmp_path, monkeypatch, rung):
    name = "lm_head.weight"
    src = _write(tmp_path, {name: torch.ones(256, 256, dtype=torch.bfloat16)},
                 dict(architectures=["Qwen4MoeForConditionalGeneration"], tie_word_embeddings=False,
                      text_config=dict(vocab_size=256, hidden_size=256, num_hidden_layers=1)))
    plan, part, scales = (tmp_path / p for p in ("plan.json", "part", "scales.safetensors"))
    plan.write_text(json.dumps({name: dict(grid="E2M1x2", q256=rung, activation_operators=PORTABLE)}))
    save_file({"lm_head.input_global_scale": torch.tensor([2.])}, scales)
    cell = export.attested_cells(export.PAYLOAD_FAMILY_BY_ROUTE[FAMILY], "dense",
                                 platforms={"sm_121"}, activation_contract=NVFP4_T2)[0]
    monkeypatch.setattr(sys, "argv", ["export", str(src), str(part), "--device", "cpu", "--no-verify",
                        "--plan-json", str(plan), "--input-scales", str(scales), "--fit-tp-size", "1",
                        "--target-platform", "sm_121", "--layers", "0", "--partition", "0/1",
                        "--partition-runtime-image", cell["runtime"]["image"]])
    if rung == 512:
        monkeypatch.setattr(export, "encode_dense_role", lambda *a, **kw: pytest.fail("encoded unqualified head"))
        with pytest.raises(SystemExit, match="no qualified dense cell on gfx1201.*q256=512"):
            export.main()
        assert not part.exists()
        return
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    export.main()
    manifest = merge_serving_parts([part], tmp_path / "merged", src)
    record, = manifest["modules"].values()
    assert record["activation_operators"] == PORTABLE and record["activation_contract"] == NVFP4_T2


def test_head_compares_full_selection_and_priced_operator():
    name, target = "lm_head.weight", "language_model.lm_head"
    choice = dict(grid="E2M1x2", q256=896, activation_operators=PORTABLE)
    scheme = dict(choice, family=FAMILY, activation_contract=NVFP4_T2)
    role = dict(tensor=name, grid="E2M1x2", q256=896, activation_contract=NVFP4_T2)
    config = dict(architectures=["Qwen4MoeForConditionalGeneration"], tie_word_embeddings=False)
    check = partial(serving_parts.require_part_runtime_names, config, [target + ".wire_bytes"],
                    source_keys=[name], plan={name: choice}, schemes={target: scheme},
                    modules={target: dict(family=FAMILY, roles=[role])})
    assert check() == {target: name}
    for record, field, value in ((choice, "activation_operators", DYNAMIC), (role, "activation_operators", DYNAMIC),
                                 (choice, "activation_contract", STATIC), (role, "activation_contract", STATIC),
                                 (scheme, "activation_contract", STATIC)):
        original = record.copy()
        record[field] = value
        with pytest.raises(ValueError, match="LM head scheme activation_contract"):
            check()
        record.clear()
        record.update(original)


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
@needs_torch
def test_embedding_plan_preserves_bindings(tmp_path, monkeypatch, runtime_modules, tied, mixed):
    config = CUDA_CONFIG if tied else dict(CUDA_CONFIG, architectures=["Qwen3ForCausalLM"], tie_word_embeddings=False)
    weight = source(tmp_path, config)
    tensors = {KEY: weight}
    if not tied:
        tensors["lm_head.weight"] = weight.flip(0)
        save_file(tensors, tmp_path / "model.safetensors")
    shards = {"model.safetensors": list(tensors)}
    other = ops.FP8_T1_UNFLOORED if tied else ops.FP8_ACTIVATION_CONTRACT
    bindings = {"sm_121": FP8_T2, "gfx1201": other if mixed else FP8_T2}
    spec = dict(grid="E4M3", q256=1024, activation_operators=bindings)
    priced = "gfx1201" if mixed else "sm_121"
    plan = export.plan_embedding(tmp_path, shards, config, spec, 2, platform=priced)
    monkeypatch.setattr(embedding_export, "encode_linear", partial(embedding_export.encode_linear, scale_refit=0))
    _, scheme, record, _ = export.encode_embedding(weight, plan, verify=False, fit_tp=2, stock_twin=False)
    raw = _config(scheme, [OWNER], quant_method=V1)
    export.validate_explicit_plan({KEY: spec}, {OWNER: record}, raw["config_groups"])
    for fields in (scheme, record):
        assert fields["activation_operators"] == bindings and fields["activation_contract"] == bindings[priced]
    copied = runtime_modules.from_config(raw)
    for platform, operator in bindings.items():
        monkeypatch.setattr(backend, "probed_platform_token", lambda *a, **kw: platform)
        bound = runtime_modules.from_config(raw).target_scheme[OWNER]
        assert bound["activation_contract"] == operator
        if tied:
            assert ("native_library" in bound) == (platform == "sm_121")
    copied._declare_once()
    assert copied.target_scheme[OWNER] == bound
    spec["activation_operators"] = {"sm_121": FP8_T2, "gfx1151": FP8_T2}
    with pytest.raises(ValueError, match="gfx1151"):
        export.plan_embedding(tmp_path, shards, config, spec, 2, platform="sm_121")


@pytest.mark.parametrize("fields", [dict(activation_operators=DYNAMIC), dict(activation_contract=NVFP4_T2)])
@needs_torch
def test_tied_plan_refuses_dynamic_nvfp4(tmp_path, fields):
    source(tmp_path, CUDA_CONFIG)
    spec = dict(grid="E2M1x2", q256=896, **fields)
    with pytest.raises(ValueError, match="tied_vocab"):
        export.plan_embedding(tmp_path, {"model.safetensors": [KEY]}, CUDA_CONFIG, spec, 2, platform="sm_121")


@pytest.mark.parametrize("missing", ["scheme", "manifest"])
def test_part_requires_priced_contract(missing):
    scheme = dict(family=FAMILY, activation_operators=PORTABLE, activation_contract=NVFP4_T2)
    module = dict(scheme)
    config = dict(quant_method=V1, config_groups={"group": dict(targets=["dense"], scheme=scheme)})
    args = config, {"dense": module}, 0, {"target_platform": "sm_121"}
    serving_parts._validate_part_schemes(*args)
    del (scheme if missing == "scheme" else module)["activation_contract"]
    with pytest.raises(ValueError, match="activation_contract.*sm_121"):
        serving_parts._validate_part_schemes(*args)


@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("bindings,platform", [(PORTABLE, "sm_121"), (PORTABLE, "gfx1201"), (DYNAMIC, "sm_121")])
@needs_torch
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


@needs_torch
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


@needs_torch
def test_worker_uses_its_device_when_config_was_copied(runtime_modules, monkeypatch):
    cfg = runtime_modules.from_config(_config(_scheme(activation_operators=PORTABLE), quant_method=V1))
    assert cfg.target_scheme[TARGET]["activation_contract"] == NVFP4_T2
    monkeypatch.setattr(backend, "probed_platform_token", lambda *a, **kw: "gfx1201")
    cfg._declare_once()
    assert cfg.target_scheme[TARGET]["activation_contract"] == STATIC


@needs_torch
def test_torch_without_vllm_parallel_state(runtime_modules, monkeypatch):
    cfg = runtime_modules.from_config(_config(_scheme(activation_operators=PORTABLE), quant_method=V1))
    distributed = sys.modules["vllm.distributed"]
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    state = SimpleNamespace(model_parallel_is_initialized=lambda: False)
    monkeypatch.setattr(distributed, "parallel_state", state, raising=False)
    monkeypatch.setattr(distributed, "get_tp_group", lambda: pytest.fail("TP group is not ready"), raising=False)
    cfg._declare_once()
    assert cfg._declared


def test_rank_agreement():
    assert ops.require_rank_operator_agreement("dense", [STATIC, STATIC]) == STATIC
    assert ops.require_rank_operator_agreement("dense", {2: NVFP4_T2, 5: NVFP4_T2}) == NVFP4_T2
    with pytest.raises(ValueError, match="rank"):
        ops.require_rank_operator_agreement("dense", [])
    with pytest.raises(ValueError) as error:
        ops.require_rank_operator_agreement("dense", {2: STATIC, 5: NVFP4_T2})
    assert all(text in str(error.value) for text in ("dense", "2", "5", STATIC, NVFP4_T2))


@pytest.mark.parametrize("group", ["tp", "ep"])
@needs_torch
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
@needs_torch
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


@needs_torch
def test_t2_releases_portable_scales_and_skips_remote_experts(runtime_modules, monkeypatch):
    install_moe_protocol(monkeypatch)
    monkeypatch.setattr(native_ops, "require_window_nvfp4_t2_device", lambda *_: None)
    monkeypatch.setattr(nvfp4_quant, "extension", lambda *_: None)
    monkeypatch.setattr(routed_fused_e2m1, "_ext", lambda: None)
    monkeypatch.setattr(routed_fused_e2m1, "fused_routed_e2m1_supported", lambda *_: None)
    wires, raw, _ = _stack()

    def bind(scheme):
        return runtime_modules.from_config(_config(dict(scheme, activation_operators=PORTABLE),
                                                   quant_method=V1)).target_scheme[TARGET]

    blob = wires[0, "w1"]
    dense = _layer()
    dense.tp_size, dense.tp_rank = 1, 0
    scheme = _scheme(rows=512, columns=512, roles=[["gate_proj", 512]], wire_bytes=len(blob))
    method = nvfp4_route.build_tessera_nvfp4_method(bind(scheme), TARGET, "resident")
    method.create_weights(dense, 512, [512], 512, 512, torch.bfloat16)
    dense.wire_bytes.data.copy_(torch.frombuffer(bytearray(blob), dtype=torch.uint8))
    dense.trellis_input_global_scale.data.fill_(2.)
    method.process_weights_after_loading(dense)
    assert not hasattr(dense, "trellis_input_global_scale")

    layer = _layer()
    vars(layer.moe_config.moe_parallel_config).update(use_ep=True, ep_size=2, ep_rank=1)
    method = nvfp4_moe_route.build_tessera_nvfp4_moe_method(bind(raw), "model.mlp.experts", "resident", layer)
    method.create_weights(layer, 1, 512, 512, torch.bfloat16)
    _load_wires(method, layer, wires)
    for shard in SHARDS:
        param = layer.w2_input_global_scale if shard == "w2" else layer.w13_input_global_scale
        for expert in (0, 1):
            assert param.weight_loader(param, torch.tensor([2.]), "input_global_scale", shard, expert,
                                       return_success=True) is (expert == 1)
    method.process_weights_after_loading(layer)
    assert not hasattr(layer, "w13_input_global_scale") and not hasattr(layer, "w2_input_global_scale")


@pytest.mark.parametrize("library", [metadata.REGDIRECT_LIBRARY, "e4m3mma"])
@needs_torch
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


@needs_torch
def test_nvfp4_closed_map_allows_rdna_bf16_without_static_scales():
    bindings = {"sm_121": STATIC, "gfx1201": ops.BF16_ACTIVATION_CONTRACT}
    for platform, expected in bindings.items():
        declared = validate_tessera_scheme(_scheme(activation_operators=bindings), TARGET, platform=platform)
        assert declared["activation_contract"] == expected
    assert static_input_scale_bytes(FAMILY, ops.BF16_ACTIVATION_CONTRACT) == 0
    with pytest.raises(ValueError, match="sm_121"):
        validate_tessera_scheme(_scheme(activation_operators={"sm_121": ops.BF16_ACTIVATION_CONTRACT}),
                                TARGET, platform="sm_121")


@needs_torch
@pytest.mark.parametrize("portable", (False, True))
def test_nvfp4_bf16_loads_dense_and_moe(runtime_modules, monkeypatch, portable):
    from tessera import rdna_quant, rdna_regdirect_a4
    from tessera.serving import rdna_target

    install_moe_protocol(monkeypatch)
    monkeypatch.setattr(backend, "probed_platform_token", lambda *a, **kw: "gfx1201")
    monkeypatch.setattr(rdna_target, "is_rdna_device", lambda *_: True)
    monkeypatch.setattr(rdna_target, "require_rdna_device", lambda *_: "gfx1201")
    monkeypatch.setattr(rdna_regdirect_a4, "_extension", lambda *_: None)
    monkeypatch.setattr(rdna_quant, "_extension", lambda *_: pytest.fail("quantizer warmup"))
    monkeypatch.setattr(native_ops, "require_native_fp4_quant", lambda *_: pytest.fail("CUDA quantizer"))
    wires, raw, _ = _stack()
    bindings = {"gfx1201": ops.BF16_ACTIVATION_CONTRACT}
    if portable:
        bindings["sm_121"] = STATIC

    def bind(scheme):
        return runtime_modules.from_config(_config(dict(scheme, activation_operators=bindings))).target_scheme[TARGET]

    blob = wires[0, "w1"]
    dense = _layer()
    dense.tp_size, dense.tp_rank = 1, 0
    scheme = bind(_scheme(rows=512, columns=512, roles=[["gate_proj", 512]], wire_bytes=len(blob)))
    method = nvfp4_route.build_tessera_nvfp4_method(scheme, TARGET, "resident")
    method.create_weights(dense, 512, [512], 512, 512, torch.bfloat16)
    dense.wire_bytes.data.copy_(torch.frombuffer(bytearray(blob), dtype=torch.uint8))
    assert hasattr(dense, "trellis_input_global_scale") == portable
    if portable:
        dense.trellis_input_global_scale.data.fill_(2.)
    method.process_weights_after_loading(dense)
    assert dense.tessera_symbol == "tessera::rdna_regdirect_dense_e2m1_bf16"
    assert not hasattr(dense, "trellis_input_global_scale")

    layer = _layer()
    method = nvfp4_moe_route.build_tessera_nvfp4_moe_method(bind(raw), "model.mlp.experts", "resident", layer)
    method.create_weights(layer, 2, 512, 512, torch.bfloat16)
    _load_wires(method, layer, wires)
    for name in ("w13_input_global_scale", "w2_input_global_scale"):
        assert hasattr(layer, name) == portable
        if portable:
            getattr(layer, name).data.fill_(2.)
    method.process_weights_after_loading(layer)
    assert layer.tessera_backend == "tessera::rdna_regdirect_routed_e2m1_bf16"
    assert not hasattr(layer, "w13_input_global_scale") and not hasattr(layer, "w2_input_global_scale")


@needs_torch
def test_nvfp4_bf16_dense_promotes_cpu_wire_when_cuda_available(runtime_modules, monkeypatch):
    from tessera.serving import rdna_target

    class _Promoted(RuntimeError):
        pass

    monkeypatch.setattr(backend, "probed_platform_token", lambda *a, **kw: "gfx1201")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(rdna_target, "is_rdna_device", lambda dev: dev.type == "cuda")
    seen = {}

    def record_parse(blob, scheme, prefix, *, device="cuda", shared_tables=None, rdna=False):
        seen["device"] = device
        seen["rdna"] = rdna
        raise _Promoted("reached parse on promoted CUDA device")

    monkeypatch.setattr(nvfp4_route, "parse_compact_blob_for_scheme", record_parse)
    monkeypatch.setattr(native_ops, "require_native_fp4_quant", lambda *_: pytest.fail("CUDA quantizer"))
    wires, _, _ = _stack()
    blob = wires[0, "w1"]
    dense = _layer()
    dense.tp_size, dense.tp_rank = 1, 0
    scheme = runtime_modules.from_config(_config(dict(
        _scheme(rows=512, columns=512, roles=[["gate_proj", 512]], wire_bytes=len(blob)),
        activation_operators={"gfx1201": ops.BF16_ACTIVATION_CONTRACT},
    ))).target_scheme[TARGET]
    method = nvfp4_route.build_tessera_nvfp4_method(scheme, TARGET, "resident")
    method.create_weights(dense, 512, [512], 512, 512, torch.bfloat16)
    dense.wire_bytes.data.copy_(torch.frombuffer(bytearray(blob), dtype=torch.uint8))
    assert dense.wire_bytes.device.type == "cpu"
    with pytest.raises(_Promoted):
        method.process_weights_after_loading(dense)
    assert seen == {"device": torch.device("cuda"), "rdna": True}
