"""Required class coordinates at the producer and serving boundary."""
import pytest

from tessera.serving.scheme import validate_tessera_moe_scheme


def _scheme():
    return {
        "family": "TESSERA_FP8", "structure": "routed_moe", "grid": "E4M3",
        "body": "WINDOW", "plane": "CHANNEL", "experts": 2,
        "groups": {
            "w13": {"q256": 1024, "rows": 64, "columns": 32,
                    "roles": [["gate_proj", 32], ["up_proj", 32]], "wire_stride": 512},
            "w2": {"q256": 1024, "rows": 32, "columns": 32,
                   "roles": [["down_proj", 32]], "wire_stride": 512},
        },
    }


@pytest.mark.parametrize("field", ["expert_ids", "expert_classes"])
def test_required_metadata_is_not_inferred(field):
    scheme = _scheme()
    scheme["expert_ids"] = [0, 1]
    scheme["expert_classes"] = [{"start": 0, "end": 2,
                                  "q256": {"w13": [1024, 1024], "w2": [1024]}}]
    del scheme[field]
    with pytest.raises(ValueError, match=field):
        validate_tessera_moe_scheme(scheme, "required metadata")


def test_producer_sorts_storage_without_renaming_sources():
    pytest.importorskip("torch")
    from tessera.export_serving import project_expert_plan

    stack = "model.layers.1.mlp.experts"
    shapes = {f"{stack}.{e}.{p}.weight": ([128, 512] if p == "down_proj" else [512, 128])
              for e in range(2) for p in ("gate_proj", "up_proj", "down_proj")}
    overrides = {f"{stack}.0.{p}": 1088 for p in ("gate_proj", "up_proj", "down_proj")}
    result = project_expert_plan(
        shapes, {"hidden_size": 128, "moe_intermediate_size": 512, "n_routed_experts": 2},
        {stack: {"grid": "E4M3", "q256": 1024, "unit_q256": overrides}})["stacks"][stack]
    assert result["expert_ids"] == [1, 0]
    assert [unit["expert"] for unit in result["units"]] == [0, 0, 0, 1, 1, 1]
    for unit in result["units"]:
        assert unit["source_tensor"] == unit["tensor"]
        assert unit["source_slice"]["expert"] == unit["expert"]
        assert unit["storage_expert"] == 1 - unit["expert"]
        assert unit["wire"] == f"{stack}.{unit['storage_expert']}.{unit['projection']}.wire"



def _metadata_scheme():
    scheme = _scheme()
    scheme["expert_ids"] = [0, 1]
    scheme["expert_classes"] = [{"start": 0, "end": 2,
                                  "q256": {"w13": [1024, 1024], "w2": [1024]}}]
    return scheme


@pytest.mark.parametrize("ids", [[], [0], [0, 0], [0, 2], [-1, 1], [False, 1], [0.0, 1], [1, 0]])
def test_malformed_bijections_and_within_class_order_refuse(ids):
    scheme = _metadata_scheme()
    scheme["expert_ids"] = ids
    with pytest.raises(ValueError):
        validate_tessera_moe_scheme(scheme, "bad map")


@pytest.mark.parametrize("classes", [
    [], [{"start": 0, "end": 0, "q256": {"w13": [1024, 1024], "w2": [1024]}}],
    [{"start": 1, "end": 2, "q256": {"w13": [1024, 1024], "w2": [1024]}}],
    [{"start": 0, "end": 1, "q256": {"w13": [1024, 1024], "w2": [1024]}}],
    [{"start": False, "end": 2, "q256": {"w13": [1024, 1024], "w2": [1024]}}],
    [{"start": 0, "end": 2, "q256": {"w13": [True, 1024], "w2": [1024]}}],
    [{"start": 0, "end": 2, "q256": {"w13": [1024], "w2": [1024]}}],
    [{"start": 0, "end": 2, "q256": {"w13": [1088, 1088], "w2": [1024]}}],
    [{"start": 0, "end": 2, "q256": {"w13": [1024, 1024], "w2": [1024]}},
     {"start": 1, "end": 2, "q256": {"w13": [1088, 1088], "w2": [1088]}}],
])
def test_malformed_partitions_and_class_rungs_refuse(classes):
    scheme = _metadata_scheme()
    scheme["expert_classes"] = classes
    with pytest.raises(ValueError):
        validate_tessera_moe_scheme(scheme, "bad classes")


@pytest.mark.parametrize("profiles", [
    [[1024, 1024, 1024], [1024, 1024, 1024]],
    [[1088, 1088, 1024], [1024, 1024, 1088], [1024, 1024, 1024]],
    [[1024, 1024, 1088], [1024, 1024, 1024], [1024, 1024, 1088], [1088, 1088, 1024]],
])
def test_full_profiles_sort_then_original_id_and_roundtrip(profiles):
    from tessera.expert_classes import build_expert_metadata, inverse_expert_ids, normalize_expert_metadata

    matrices = {"w13": [p[:2] for p in profiles], "w2": [p[2:] for p in profiles]}
    metadata = build_expert_metadata(matrices)
    expected = sorted(range(len(profiles)), key=lambda e: (profiles[e], e))
    assert metadata["expert_ids"] == expected
    inverse = inverse_expert_ids(expected)
    assert [inverse[e] for e in expected] == list(range(len(profiles)))
    stored = {group: [rows[e] for e in expected] for group, rows in matrices.items()}
    assert normalize_expert_metadata(**metadata, group_q256=stored) == metadata
    if all(p == profiles[0] for p in profiles):
        assert expected == list(range(len(profiles)))
        assert len(metadata["expert_classes"]) == 1


@pytest.mark.parametrize("profiles", [[1088, 1024], [1024, 1024]])
def test_duplicate_or_reversed_class_profiles_refuse(profiles):
    from tessera.expert_classes import normalize_expert_classes

    classes = [{"start": e, "end": e + 1, "q256": {"w13": [q, q], "w2": [q]}}
               for e, q in enumerate(profiles)]
    with pytest.raises(ValueError, match="strictly ordered"):
        normalize_expert_classes(classes, 2)


def test_gate_up_schedule_refuses_but_down_can_differ():
    scheme = _metadata_scheme()
    scheme["groups"]["w13"]["q256"] = [1024, 1088]
    scheme["expert_classes"][0]["q256"]["w13"] = [1024, 1088]
    with pytest.raises(ValueError, match="unservable_gate_up_schedule"):
        validate_tessera_moe_scheme(scheme, "gate/up")
    scheme["groups"]["w13"]["q256"] = 1024
    scheme["expert_classes"][0]["q256"]["w13"] = [1024, 1024]
    scheme["groups"]["w2"]["q256"] = 1088
    scheme["expert_classes"][0]["q256"]["w2"] = [1088]
    assert validate_tessera_moe_scheme(scheme, "down")["expert_classes"] == scheme["expert_classes"]


def test_original_plan_reconciliation_and_storage_mismatch():
    pytest.importorskip("torch")
    from copy import deepcopy
    from tessera.export_serving import project_expert_plan, expert_group_q256
    from tessera.serving_parts import validate_explicit_plan

    stack = "model.layers.1.mlp.experts"
    projections = ("gate_proj", "up_proj", "down_proj")
    shapes = {f"{stack}.{e}.{p}.weight": ([128, 512] if p == "down_proj" else [512, 128])
              for e in range(2) for p in projections}
    overrides = {f"{stack}.0.{p}": 1088 for p in projections}
    plan = {stack: {"grid": "E4M3", "q256": 1024, "unit_q256": overrides}}
    projected = project_expert_plan(shapes, {"hidden_size": 128, "moe_intermediate_size": 512,
                                           "n_routed_experts": 2}, plan)["stacks"][stack]
    scheme = _scheme()
    scheme.update({field: projected[field] for field in ("expert_ids", "expert_classes")})
    for group in scheme["groups"]:
        scheme["groups"][group].update({field: projected["groups"][group][field]
                                         for field in ("rows", "columns", "roles")})
        scheme["groups"][group]["q256"] = expert_group_q256(projected, group)
    roles = [dict(unit, role=unit["projection"], grid="E4M3",
                  q256=overrides.get(unit["tensor"].removesuffix(".weight"), 1024))
             for unit in projected["units"]]
    record = dict(projected, roles=roles, structure="routed_moe")
    groups = {"stack": {"targets": [stack], "scheme": scheme}}
    validate_explicit_plan(plan, {stack: record}, groups, source_tensors=set(shapes))
    bad_plan = deepcopy(plan)
    bad_plan[stack]["unit_q256"][f"{stack}.0.down_proj"] = 1024
    with pytest.raises(ValueError, match="rung differs from plan"):
        validate_explicit_plan(bad_plan, {stack: record}, groups)
    for field, value, error in [("storage_expert", 0, "storage_expert"),
                                ("wire", roles[0]["tensor"].replace(".weight", ".wire"), "wire"),
                                ("tensor", roles[0]["wire"].replace(".wire", ".weight"), "unknown projected")]:
        bad_record = deepcopy(record)
        bad_record["roles"][0][field] = value
        with pytest.raises(ValueError, match=error):
            validate_explicit_plan(plan, {stack: bad_record}, groups)



@pytest.mark.parametrize("q256", [128, 192, 272, 416, 608, 1024])
def test_e2m1_gate_up_schedule_reads_the_per_code_root(q256):
    """An E2M1x2 code is two weights: the schedule is ``2 * q256 / 256``'s (tessera#2906).
    Below q256 256 the per-weight root is under rate 1 and has no schedule at all."""
    from fractions import Fraction

    from tessera.errors import GrammarError
    from tessera.expert_classes import validate_gate_up_schedule
    from tessera.grammar import rate_set

    validate_gate_up_schedule(q256, q256, 512, arity=2)
    assert rate_set(Fraction(2 * q256, 256), cap=8)[0] >= 1
    if q256 < 256:
        with pytest.raises(GrammarError, match="rate 0"):
            validate_gate_up_schedule(q256, q256, 512)


@pytest.mark.parametrize("gate,up", [(272, 288), (128, 192), (1008, 1024)])
def test_e2m1_unequal_gate_up_refuses(gate, up):
    """Gate and up share one tile stride, so unequal per-code roots refuse by name."""
    from tessera.expert_classes import validate_gate_up_schedule

    with pytest.raises(ValueError, match="unservable_gate_up_schedule"):
        validate_gate_up_schedule(gate, up, 512, arity=2)


@pytest.mark.parametrize("arity", [0, -1, 2.0, True])
def test_gate_up_schedule_refuses_a_non_integer_arity_by_name(arity):
    from tessera.expert_classes import validate_gate_up_schedule

    with pytest.raises(ValueError, match="arity must be an integer >= 1"):
        validate_gate_up_schedule(512, 512, 512, arity=arity)


def test_per_class_scale_profiles_and_ep():
    from tessera.expert_classes import build_expert_metadata, normalize_expert_classes, normalize_expert_metadata
    from tessera.expert_parallel import ep_slice_expert_classes

    q = {"w13": [[512, 512]] * 4, "w2": [[512]] * 4}
    keys = {"w13": [["a" * 64] * 2] * 4, "w2": [["b" * 64]] * 4}
    scales = {"w13": [[256, 256], [16, 16], [16, 16], [256, 256]], "w2": [[32], [128], [64], [32]]}
    assert build_expert_metadata(q) == {
        "expert_ids": [0, 1, 2, 3],
        "expert_classes": [{"start": 0, "end": 4, "q256": {"w13": [512, 512], "w2": [512]}}]}
    data = build_expert_metadata(q, table_keys=keys, scale_group_k=scales)
    assert data["expert_ids"] == [2, 1, 0, 3]
    stored = {g: [rows[i] for i in data["expert_ids"]] for g, rows in scales.items()}
    assert normalize_expert_metadata(**data, group_q256=q, table_keys=keys, scale_group_k=stored) == data
    with pytest.raises(ValueError, match="scale_group_k"):
        normalize_expert_metadata(**data, group_q256=q, table_keys=keys, scale_group_k=scales)
    classes = data["expert_classes"]
    local, ids, inverse = ep_slice_expert_classes(classes, data["expert_ids"], {0: 0, 2: 1})
    assert local == [classes[0], dict(classes[2], start=1, end=2)]
    assert ids == inverse == [1, 0]
    for bad in (8, 512, True, 16., "16"):
        with pytest.raises(ValueError, match="scale_group_k"):
            build_expert_metadata(q, scale_group_k=dict(scales, w2=[[bad]] * 4))
    for bad in ({"w13": [16, 16]}, {"w13": [16], "w2": [16]}, {"w13": [16, 32], "w2": [16]}):
        with pytest.raises(ValueError, match=r"expert_classes\[0\].*scale_group_k"):
            normalize_expert_classes([dict(classes[0], scale_group_k=bad)], 1)
    classes[1].pop("scale_group_k")
    with pytest.raises(ValueError, match="scale_group_k.*every class"):
        normalize_expert_classes(classes, 4)
    scheme = _metadata_scheme()
    scheme["expert_classes"][0]["scale_group_k"] = {"w13": [16, 16], "w2": [16]}
    with pytest.raises(ValueError, match="scale_group_k.*NVFP4"):
        validate_tessera_moe_scheme(scheme, "FP8")


def test_mx_class_widths_and_platforms():
    from tessera.expert_classes import build_expert_metadata, class_scale_group_reason
    from tessera.expert_parallel import ep_slice_expert_classes
    from tessera.manifest import MX_SCALE_GROUP_KS

    widths = [256, 128, 32, 64]
    scales = {"w13": [[k, k] for k in widths], "w2": [[128]] * 4}
    q = {"w13": [[1024, 1024]] * 4, "w2": [[1024]] * 4}
    data = build_expert_metadata(q, scale_group_k=scales)
    classes = data["expert_classes"]
    assert data["expert_ids"] == [2, 3, 1, 0]
    assert class_scale_group_reason(classes, 256, 128, allowed=MX_SCALE_GROUP_KS) is None
    assert class_scale_group_reason(classes, 256, 64, allowed=MX_SCALE_GROUP_KS)
    local, _, _ = ep_slice_expert_classes(classes, data["expert_ids"], {0: 0, 1: 1})
    assert [c["scale_group_k"]["w13"] for c in local] == [[128, 128], [256, 256]]
    scheme = dict(_scheme(), experts=4, plane="MX", **data)
    scheme["groups"]["w13"].update(rows=512, columns=256, roles=[["gate_proj", 256], ["up_proj", 256]])
    scheme["groups"]["w2"].update(rows=256, columns=256, roles=[["down_proj", 256]])
    assert validate_tessera_moe_scheme(scheme, "s", platform="sm_121")["expert_classes"] == classes
    for k in (16, 32):
        classes[0]["scale_group_k"]["w13"] = [k, k]
        with pytest.raises(ValueError, match="scale_group_k"):
            validate_tessera_moe_scheme(scheme, "s", platform="sm_90")
    scheme.update(experts=2, expert_ids=[1, 0], expert_classes=local)
    assert validate_tessera_moe_scheme(scheme, "s", platform="sm_90")["plane"] == "MX"
    with pytest.raises(ValueError, match="RDNA"):
        validate_tessera_moe_scheme(scheme, "s", platform="gfx1201")
    scheme.update(expert_ids=[0, 1], expert_classes=[dict(local[0], end=2)])
    assert validate_tessera_moe_scheme(scheme, "s", platform="gfx1201")["plane"] == "MX"
    del scheme["expert_classes"][0]["scale_group_k"]
    with pytest.raises(ValueError, match="scale_group_k"):
        validate_tessera_moe_scheme(scheme, "s")
