"""CPU byte intake and loader protocol for the native fused W4A4 owner.

Only vLLM's abstract Python protocol is stubbed. Serialized data, metadata
validation, TP cuts, materializing reference packing and e2m1 resident axes
are real. CPU tests do not execute or impersonate a CUDA serving forward;
the integrated serving-owner harness covers native eager and graph numerics.
"""
from __future__ import annotations

import sys
import types

import pytest
import torch

from tessera import compact_prep
from tessera.unit_artifact import parse_compact_wire
from tessera.errors import GrammarError
from tessera.native_window_moe import WindowUnitAxis
from tessera.serving import nvfp4_moe_route as route
from tessera.serving.scheme import validate_tessera_moe_scheme

from _short_conv import assert_profile_output, short_conv
from window_lut_reference import prepare_reference, window_blob

from serving_nvfp4_moe_route_support import _classes, _layer, _load_wires, _stack, EXPERTS, HIDDEN, INTER, PARTS, SHARDS


@pytest.fixture(scope="module")
def stack():
    return _stack()


@pytest.fixture
def vllm_protocol(monkeypatch):
    """The abstract runtime interface only; never a quantized arithmetic spy."""
    names = ("vllm", "vllm.model_executor", "vllm.model_executor.layers",
             "vllm.model_executor.layers.fused_moe")
    modules = {name: types.ModuleType(name) for name in names}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    from window_nvfp4_serving_support import install_moe_protocol
    install_moe_protocol(monkeypatch)


@pytest.fixture
def runtime(vllm_protocol, monkeypatch):
    from tessera.serving import backend
    monkeypatch.setattr(backend, "require_platform_backs", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(compact_prep, "prepare_window_lut_compact", prepare_reference)


def _build(declared, layer, mode="resident"):
    return route.build_tessera_nvfp4_moe_method(declared, "model.mlp.experts", mode, layer)


def _load(method, layer, wires, *, omit=None):
    method.create_weights(layer, EXPERTS, HIDDEN, INTER // method._tp_size, torch.bfloat16)
    return _load_wires(method, layer, wires, omit)


@pytest.mark.parametrize("q256", [128 * rate for rate in range(1, 9)] + [448])
@pytest.mark.parametrize("rank", [0, 1])
def test_real_intake_keeps_rank_local_bytes_and_each_projection_global(q256, rank, monkeypatch):
    wires, raw_scheme, _ = _stack(q256)
    declared = validate_tessera_moe_scheme(raw_scheme, "real-intake")
    intake = route._ExpertIntake(declared, "real-intake", rank, 2)
    monkeypatch.setattr(compact_prep, "prepare_window_lut_compact", prepare_reference)
    axes = {"w13": WindowUnitAxis(EXPERTS, PARTS[:2], family="e2m1"),
            "w2": WindowUnitAxis(EXPERTS, PARTS[2:], family="e2m1")}
    for expert in reversed(range(EXPERTS)):
        for shard, part in zip(SHARDS, PARTS):
            group, index = ("w2", 0) if shard == "w2" else ("w13", SHARDS.index(shard))
            intake.take(group, index, expert, wires[expert, shard], "cpu", axes=axes)
    bundles = route._window_bundles(axes, EXPERTS, declared["expert_classes"])
    for part, bundle in zip(PARTS, (bundles.gate, bundles.up, bundles.down)):
        assert bundle.family == "e2m1"
        for expert in range(EXPERTS):
            assert float(bundle.global_all[expert]) == float(2 ** (expert * 3 + PARTS.index(part)))
            assert bundle.scale_lut_all[expert].numel() == 16
        assert bundle.rows == (512 if part == "down_proj" else 256)
        assert bundle.cols == (256 if part == "down_proj" else 512)
        if part != "down_proj" and rank == 1:
            assert bool(bundle.has_init.all()) and bool(bundle.init_all.any())
    assert not torch.equal(bundles.gate.global_all, bundles.up.global_all)
    with pytest.raises(GrammarError, match="gs13 and gs2"):
        bundles.adapter()


def test_axes_finish_keeps_allocations_and_drops_temporary_unit_storage(stack, runtime):
    wires, scheme, units = stack
    layer = _layer()
    method = _build(scheme, layer)
    axes = _load(method, layer, wires)
    axis_words = axes["w13"]._slots["gate_proj"]["words"]
    bundles = route._window_bundles(axes, EXPERTS, scheme["expert_classes"])
    assert bundles.gate.words_all is axis_words
    for expert in range(EXPERTS):
        original = units[expert, "gate_proj"]
        assert torch.equal(bundles.gate.words_all[expert], original.rep.words)
        assert bundles.gate.words_all.untyped_storage().data_ptr() != original.rep.words.untyped_storage().data_ptr()
        assert torch.equal(bundles.gate.scale_plane_all[expert], original.scale_plane)
    assert axes["w13"].resident_bytes() == 0


def test_static_input_global_preserves_existing_checkpoint_reduction():
    values = torch.tensor([[3.25, 9.0], [7.0, 2.75]], dtype=torch.float32)
    expected = (1.0 / (1.0 / values).max()).reshape(())
    assert torch.equal(route._static_input_global(values, "cpu"), expected)
    assert torch.equal(route._static_input_global(values[:, 0], "cpu"),
                       (1.0 / (1.0 / values[:, 0]).max()).reshape(()))


def test_unprepared_non_rdna_method_uses_runner_routing_and_shared_experts(stack, runtime):
    _wires, scheme, _ = stack
    layer = _layer()
    method = _build(scheme, layer)
    assert layer.prefix == "model.mlp.experts"
    assert not method.is_monolithic and method.moe_kernel is None
    assert method.topk_indices_dtype is None
    assert not method.mk_can_overlap_shared_experts and not method.supports_eplb
    assert not hasattr(method, "experts_cls")
    with pytest.raises(ValueError, match="external top-k"):
        method.apply_monolithic(layer, torch.empty(0, HIDDEN), torch.empty(0, EXPERTS))


@pytest.mark.parametrize("two_term", [False, True], ids=["T1", "T2"])
def test_routed_apply_checks_shapes_before_masking(stack, runtime, monkeypatch, two_term):
    from tessera.metadata import NVFP4_T2

    _, scheme, _ = stack
    layer = _layer()
    method = _build(dict(scheme, activation_contract=NVFP4_T2) if two_term else scheme, layer)
    method.moe.dp_size = method.moe.pcp_size = 1
    method.moe.is_sequence_parallel = False
    monkeypatch.setattr(sys.modules["vllm"], "envs", types.SimpleNamespace(VLLM_MOE_SKIP_PADDING=True),
                        raising=False)
    context = types.SimpleNamespace(is_padding=torch.tensor([False, True, False]))
    monkeypatch.setitem(sys.modules, "vllm.forward_context", types.SimpleNamespace(
        is_forward_context_available=lambda: True, get_forward_context=lambda: context))
    layer.tessera_routed_fused = lambda x, ids, weights, **kwargs: (x, ids, weights)
    x = torch.arange(3 * HIDDEN).reshape(3, HIDDEN).float()
    ids = torch.tensor([[1, 0], [-1, EXPERTS], [0, 1]])
    weights = torch.tensor([[.25, .75], [.5, .5], [.75, .25]])
    actual = method.apply(layer, x, weights, ids, None, None)
    for got, original in zip(actual, (x, ids, weights), strict=True):
        assert torch.equal(got[[0, 2]], original[[0, 2]])
        assert got[1].count_nonzero() == 0
    with pytest.raises(ValueError, match="routing_weights"):
        method.apply(layer, x, weights[:1], ids, None, None)


@pytest.mark.parametrize("kind", ["streamed", "ep", "nongated", "rank"])
def test_constructor_refuses_unsupported_runtime_protocol(stack, runtime, kind):
    _wires, scheme, _ = stack
    layer = _layer()
    mode = "resident"
    if kind == "streamed":
        mode = kind
    elif kind == "ep":
        layer.moe_config.moe_parallel_config.use_ep = True
    elif kind == "nongated":
        layer.moe_config.is_act_and_mul = False
    else:
        layer.moe_config.moe_parallel_config.tp_rank = 1
    with pytest.raises(ValueError):
        _build(scheme, layer, mode)


def test_wire_and_scale_loaders_refuse_real_bad_input_and_duplicates(stack, runtime):
    wires, scheme, _ = stack
    layer = _layer()
    method = _build(scheme, layer)
    method.create_weights(layer, EXPERTS, HIDDEN, INTER, torch.bfloat16)
    parameter = layer.w13_wire
    good = torch.frombuffer(bytearray(wires[0, "w1"]), dtype=torch.uint8)
    for wire, shard, expert, reason in ((good, "w9", 0, "shard_id"),
                                      (good, "w1", EXPERTS, "outside"),
                                      (good.float(), "w1", 0, "uint8"),
                                      (good[:0], "w1", 0, "wire_stride")):
        with pytest.raises(ValueError, match=reason):
            parameter.weight_loader(parameter, wire, "wire", shard, expert)
    parameter.weight_loader(parameter, good, "wire", "w1", 0)
    with pytest.raises(ValueError, match="already loaded"):
        parameter.weight_loader(parameter, good, "wire", "w1", 0)
    scale = layer.w13_input_global_scale
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite positive"):
            scale.weight_loader(scale, torch.tensor([bad]), "input_global_scale", "w1", 0)
    scale.weight_loader(scale, torch.tensor([4.0]), "input_global_scale", "w1", 0)
    with pytest.raises(ValueError, match="already loaded"):
        scale.weight_loader(scale, torch.tensor([4.0]), "input_global_scale", "w1", 0)
    with pytest.raises(ValueError, match="stock tensor"):
        layer.w13_weight.weight_loader(layer.w13_weight, torch.ones(1), "weight", "w1", 0)


@pytest.mark.parametrize("missing", ["wire", "scale"])
def test_finalization_refuses_incomplete_actual_intake(stack, runtime, missing):
    wires, scheme, _ = stack
    layer = _layer()
    method = _build(scheme, layer)
    _load(method, layer, wires, omit=(1, "w3") if missing == "wire" else None)
    with pytest.raises((ValueError, GrammarError), match="wire length|input_global_scale"):
        method.process_weights_after_loading(layer)


def test_cpu_is_not_misrepresented_as_native_serving(stack, runtime):
    wires, scheme, _ = stack
    layer = _layer()
    method = _build(scheme, layer)
    _load(method, layer, wires)
    for expert in range(EXPERTS):
        for shard in SHARDS:
            parameter = layer.w2_input_global_scale if shard == "w2" else layer.w13_input_global_scale
            parameter.weight_loader(parameter, torch.tensor([2.0]), "input_global_scale", shard, expert)
    with pytest.raises(GrammarError, match="CUDA"):
        method.process_weights_after_loading(layer)
    assert not hasattr(layer, "tessera_routed_fused")


@pytest.mark.parametrize("group", ["w13", "w2"])
def test_expert_rate_matrix_admits_strata_and_refuses_split_gate_up_before_intake(stack, group):
    """The sidecar serves either platform: RDNA reads each stratum's schedule, so expert strata
    validate (the CUDA lane refuses them at finalize); gate and up still share one tile stride."""
    import copy

    _wires, scheme, _units = stack
    strata = copy.deepcopy(scheme)
    strata["groups"][group]["q256"] = [[896, 896], [1024, 1024]] if group == "w13" else [[896], [1024]]

    def rungs(g, e):
        q256 = strata["groups"][g]["q256"]
        return list(q256[e]) if isinstance(q256, list) else [q256] * (2 if g == "w13" else 1)

    strata["expert_classes"] = [{"start": e, "end": e + 1, "q256": {g: rungs(g, e) for g in ("w13", "w2")}}
                                for e in range(2)]
    declared = validate_tessera_moe_scheme(strata, "mixed-stride")
    assert declared["groups"][group]["expert_role_q256"] == strata["groups"][group]["q256"]
    if group == "w13":
        strata["groups"]["w13"]["q256"] = [[896, 1024], [896, 1024]]
        with pytest.raises(ValueError, match="one tile stride"):
            validate_tessera_moe_scheme(strata, "split-gate-up")


def test_uniform_expert_rate_matrix_is_not_a_new_refusal(stack):
    import copy

    _wires, scheme, _units = stack
    uniform = copy.deepcopy(scheme)
    uniform["groups"]["w13"]["q256"] = [[896, 896], [896, 896]]
    uniform["groups"]["w2"]["q256"] = [[896], [896]]
    declared = validate_tessera_moe_scheme(uniform, "uniform-matrix")
    assert declared["groups"]["w13"]["role_q256"] == [896, 896]


def test_gate_and_up_refuse_different_tile_strides(stack):
    import copy

    _wires, scheme, _units = stack
    different = copy.deepcopy(scheme)
    different["groups"]["w13"]["q256"] = [896, 1024]
    with pytest.raises(ValueError, match="one tile stride for both"):
        validate_tessera_moe_scheme(different, "gate-up-stride")


def test_real_equal_rate_counts_keep_different_expert_permutations():
    from tessera.routed_fused import _run_stack_reason

    axes = {"w13": WindowUnitAxis(EXPERTS, PARTS[:2], family="e2m1"),
            "w2": WindowUnitAxis(EXPERTS, PARTS[2:], family="e2m1")}
    for expert in range(EXPERTS):
        for part in PARTS:
            blob = window_blob(448, reverse_rates=bool(expert), name=part)
            unit = prepare_reference(parse_compact_wire(blob, device="cpu"))
            axes["w2" if part == "down_proj" else "w13"].put(part, expert, unit)
    bundles = route._window_bundles(axes, EXPERTS, _classes(448))
    assert not torch.equal(bundles.gate.perm_all[0], bundles.gate.perm_all[1])
    for part in ("gate", "up", "down"):
        assert _run_stack_reason(part, getattr(bundles, part), EXPERTS) is None



def test_plan_rate_guard_keeps_down_rate_independent():
    from tessera.serving.scheme import e2m1_expert_rate_reason

    assert e2m1_expert_rate_reason([[896, 896, 512], [896, 896, 512]]) is None
    assert "one tile stride" in e2m1_expert_rate_reason([[896, 768, 512], [896, 768, 512]])
    assert "one schedule per stack" in e2m1_expert_rate_reason([[896, 896, 512], [896, 896, 896]])


@pytest.mark.parametrize("two_term", [False, True], ids=["T1", "T2"])
def test_load_short_conv(stack, runtime, monkeypatch, short_conv, two_term):
    from tessera.metadata import NVFP4_T2
    from tessera.routed_fused_e2m1 import FusedRoutedE2M1MoE
    from tessera.serving import native_ops

    monkeypatch.setattr(native_ops, "require_window_nvfp4_t2_device", lambda *_: None)
    monkeypatch.setattr(FusedRoutedE2M1MoE, "from_bundles",
                        lambda *a, **kw: types.SimpleNamespace(launch_pair=("symbol", "decoder")))
    wires, scheme, _ = stack
    layer = _layer()
    method = _build(dict(scheme, activation_contract=NVFP4_T2) if two_term else scheme, layer)
    _load(method, layer, wires)
    if not two_term:
        layer.w13_input_global_scale.data.fill_(1)
        layer.w2_input_global_scale.data.fill_(1)
    method.process_weights_after_loading(layer)
    assert_profile_output(short_conv, two_term)


def test_t2_routed_admission(stack, runtime):
    from tessera.metadata import NVFP4_T2
    from tessera.serving.scheme import experimental_launch_pairs

    wires, scheme, _ = stack
    for invalid in ("unknown", "e4m3_per_row_unfloored_t2"):
        with pytest.raises(ValueError, match=invalid):
            _build(dict(scheme, activation_contract=invalid), _layer())
    scheme = dict(scheme, activation_contract=NVFP4_T2)
    with pytest.raises(ValueError, match="full-logical-K TP collective") as caught:
        _build(scheme, _layer(tp_size=2))
    assert NVFP4_T2 in str(caught.value)
    with pytest.raises(ValueError, match="resident"):
        _build(scheme, _layer(), mode="streamed")
    layer = _layer()
    method = _build(scheme, layer)
    method.create_weights(layer, EXPERTS, HIDDEN, INTER, torch.bfloat16)
    assert not set(dict(layer.named_parameters())) & {"w13_input_global_scale", "w2_input_global_scale"}
    pair = ("tessera::routed_fused_window_e2m1_t2", "native_routed_fused_window_e2m1_t2")
    for regime in ("decode", "batch"):
        assert pair in experimental_launch_pairs(route.TESSERA_NVFP4, structure="routed_moe",
                                                  regime=regime, mode="resident")
    with pytest.raises(ValueError, match="sm_121") as caught:
        _load_wires(method, layer, wires)
    assert NVFP4_T2 in str(caught.value)


def test_census_records_both_routed_groups(stack, runtime):
    _, scheme, _ = stack
    layer = _layer()
    _build(scheme, layer).create_weights(layer, EXPERTS, HIDDEN, INTER, torch.bfloat16)
    assert layer.tessera_routed_groups == {
        "w13": {"rows": 2 * INTER, "columns": HIDDEN, "experts": EXPERTS, "members": ["gate_proj", "up_proj"]},
        "w2": {"rows": HIDDEN, "columns": INTER, "experts": EXPERTS, "members": ["down_proj"]}}
