"""The serving exporter must refuse bytes that the plugin cannot read.

These tests compare writer admission with the plugin's scheme validator.
The tests derive rate boundaries from encoder recipes and published reader ranges.
The served E2M1x2 recipe uses WINDOW L14 at every admitted rate.
Explicit research TCQ retains its own smaller payload cap.
"""
from __future__ import annotations

import importlib.util
from fractions import Fraction
from math import lcm
from pathlib import Path

import pytest
import torch

from glm_nightly_cells import NIGHTLY_IMAGE

from tessera.alphabet import PayloadGrid
from tessera.control import GRID_NAMES, grid_for_name
from tessera.errors import GrammarError
from tessera.export import (
    DEFAULT_GROUP, encode_linear_planes, recipe_table, rung_ceiling, served_recipe, tcq_cap_q256,
    wire_recipe)
from tessera.fused import pack_fused
from tessera.manifest import BodyKind
from tessera.serving.contract import format_entry, reader_accepts, reader_rate_grid, rung_allowable
from tessera.serving.scheme import (
    ROUTES, refuse_unserveable_wire, route_for_grid, validate_tessera_scheme)

ROOT = Path(__file__).resolve().parents[1]


def _exporter():
    """The serving exporter, loaded the way ``test_uniform_control`` loads it."""
    return importlib.import_module("tessera.export_serving")


EXPORT = _exporter()
GRIDS = {name: grid_for_name(name) for name in GRID_NAMES}


def _probes(grid: PayloadGrid) -> tuple[int, ...]:
    """Every rung boundary ``wire_recipe`` can emit on ``grid``, plus interiors.

    ``recipe_table`` collapses ``1..rung_ceiling`` into the contiguous ranges
    that share a recipe, so its endpoints are exactly the places the wire
    changes shape.  Both contract boundaries are added on top, so a range whose
    edge sits inside one recipe range is still probed on each side of it.
    """
    ceiling = rung_ceiling(grid)
    probes = set()
    for row in recipe_table(grid):
        probes.update({row.q256_lo, row.q256_hi, (row.q256_lo + row.q256_hi) // 2})
    found = reader_rate_grid(route_for_grid(grid.name) or "", grid.name)
    if found is not None:
        _family, low, high, _step = found
        probes.update({low - 1, low, low + 1, high - 1, high, high + 1})
    return tuple(sorted(q for q in probes if 1 <= q <= ceiling))


def _scheme_for(grid: PayloadGrid, q256: int, rows: int = 64, columns: int = 256) -> dict:
    """The sidecar scheme the exporter writes for one single-role module.

    Built from the exporter's own ``family_for`` and from ``served_recipe``,
    so it is the dict ``main`` puts in ``config_groups`` and not a paraphrase:
    Paired E2M1 serving has one WINDOW L14 recipe for both structures;
    independent research wire_recipe defaults remain untouched.
    """
    recipe = EXPORT.served_recipe(grid, q256)
    return {"family": EXPORT.family_for(grid), "structure": "dense", "grid": grid.name,
            "body": recipe.body.name, "plane": recipe.scale_plane.name, "q256": int(q256),
            "rows": rows, "columns": columns, "wire_bytes": 4096,
            "roles": [["down_proj", rows]]}


# --------------------------------------------------- the invariant, both ways


@pytest.mark.parametrize("name", GRID_NAMES)
def test_every_rung_the_exporter_accepts_is_one_the_loader_accepts(name):
    """Producer range subset consumer range, over every rung the wire can emit.

    The fail-before: on the pre-#41 tree ``check_recipe`` waved through
    ``E2M1`` (span-2 TCQ over LUT -- the body the NVFP4 route decodes, on a
    grid the contract publishes no range for) and ``BF16`` (window over
    CHANNEL, a family with no route at all), and the loader refused both.
    """
    grid = GRIDS[name]
    accepted = []
    for q256 in _probes(grid):
        try:
            EXPORT.check_recipe(grid, q256, where=f"{name}@q{q256}")
        except SystemExit:
            continue
        accepted.append(q256)
        # Accepted by the exporter, so the loader must accept it too.  Any
        # ValueError here is the #41 failure with the refusal moved back to
        # where it belongs -- which is to say, not fixed.
        validate_tessera_scheme(_scheme_for(grid, q256), target=f"{name}@q{q256}")
    published = reader_rate_grid(route_for_grid(name) or "", name)
    if published is None:
        assert accepted == [], (
            f"{name} has no published reader range, so the exporter must accept no rung on it; "
            f"it accepted {accepted}")
    else:
        _family, low, high, step = published
        assert accepted, f"{name} publishes [{low}, {high}] and the exporter accepted nothing"
        # Reader validity and the exporter's actual served recipe must agree.
        route = route_for_grid(grid.name)
        exp_body, exp_span = ROUTES[route]["body"], ROUTES[route]["span"]
        expected = []
        for q256 in _probes(grid):
            if not reader_accepts(q256, low, high, step):
                continue
            entry = format_entry(_family)
            if entry.get("allowable_rungs") is not None and not rung_allowable(entry, q256):
                continue
            served = EXPORT.served_recipe(grid, q256)
            if served.body.name == exp_body and served.span == exp_span:
                expected.append(q256)
        assert accepted == expected


def test_the_gate_accepts_the_two_rungs_the_contract_actually_publishes():
    """The positive arm, so the test above cannot pass by refusing everything."""
    assert EXPORT.check_recipe(grid_for_name("E2M1x2"), 896).body is BodyKind.WINDOW
    assert EXPORT.check_recipe(grid_for_name("E4M3"), 1024).body is BodyKind.WINDOW
    for name, q256 in (("E2M1x2", 896), ("E4M3", 1024)):
        declared = validate_tessera_scheme(_scheme_for(GRIDS[name], q256), target="positive")
        assert declared["q256"] == q256 and declared["grid"] == name


# ------------------------------------------------------- the defect, by name


def test_sub_cap_paired_window_is_readable_without_relabeling_tcq():
    grid = grid_for_name("E2M1x2")
    recipe = EXPORT.check_recipe(grid, 448, where="model.layers.0.mlp.down_proj")
    assert recipe.body is BodyKind.WINDOW and recipe.window_bits == 14
    validate_tessera_scheme(_scheme_for(grid, 448), target="paired-window")


def test_the_refusal_reads_the_contract_and_hardcodes_no_cap():
    """Principle 14: move the published range, and the gate moves with it.

    ``E4M3`` at 512 is accepted today because ``runtime_contract.json``
    publishes [256, 2048].  Hand the same gate a contract publishing the single
    point 1024 and it must refuse -- naming 1024, not a constant of its own.  A
    gate that hardcoded ``896``/``256``/``2048`` would be a producer asserting
    what a runtime does, which is the thing principle 14 forbids.

    The body is a SECOND bound and moves independently: widening the
    ``E2M1x2`` range without building a sub-cap decoder would still be refused
    by ``ROUTES["body"]``, because publishing a range is not the same act as
    growing a decoder.
    """
    from tessera.serving import contract as contract_module

    assert refuse_unserveable_wire(
        "E4M3", 512, "WINDOW", "CHANNEL", span=1, target="t") == "TESSERA_FP8"
    real = contract_module.reader_rate_grid
    try:
        contract_module.reader_rate_grid = (
            lambda route, grid, contract=None: ("TESSERA_E4M3_K1", 1024, 1024, 1))
        with pytest.raises(ValueError, match=r"publishes \[1024, 1024\]"):
            refuse_unserveable_wire("E4M3", 512, "WINDOW", "CHANNEL", span=1, target="t")
    finally:
        contract_module.reader_rate_grid = real
    # And back to the real file, unpatched: the accept is the file's, not a leak.
    assert refuse_unserveable_wire(
        "E4M3", 512, "WINDOW", "CHANNEL", span=1, target="t") == "TESSERA_FP8"


def test_the_encoder_keeps_its_full_range_under_the_gate():
    """The refusal is at the SERVING boundary and nowhere else.

    The whole rate-frontier body of work encodes sub-cap ``E2M1x2``; if this
    stops working the gate has been put in the wrong place.
    """
    grid = grid_for_name("E2M1x2")
    weight = torch.randn(64, 64, generator=torch.Generator().manual_seed(0))
    exported, _unit, _forests = encode_linear_planes(
        weight.float(), grid=grid, q256=512, name="research", verify=False)
    assert exported.rows == 64 and len(pack_fused([("r", 64, exported.blob)])) > 0


def test_the_override_is_explicit_and_lands_in_the_manifest_record():
    """Scalar E2M1 remains research-only; readable pairs need no override."""
    grid = grid_for_name("E2M1")
    with pytest.raises(SystemExit):
        EXPORT.check_recipe(grid, 768, where="e2m1.probe")
    stamped = []
    assert EXPORT.check_recipe(grid, 768, where="e2m1.probe",
                               allow_unserveable=True, overrides=stamped) is not None
    assert [(r["grid"], r["q256"], r["target"]) for r in stamped] == [("E2M1", 768, "e2m1.probe")]
    assert "holds the paired E2M1 grid" in stamped[0]["refusal"]
    assert "got 'E2M1'" in stamped[0]["refusal"]
    stamped = []
    assert EXPORT.check_recipe(GRIDS["E2M1x2"], 448, overrides=stamped) is not None
    assert stamped == []
    assert EXPORT.check_recipe(grid_for_name("BF16"), 1536, where="bf16.probe") is not None


# ------------------------------------- what the wire can emit, and what of it
#                                        the runtime can actually read


@pytest.mark.parametrize("name", GRID_NAMES)
def test_the_published_range_is_inside_what_the_encoder_can_build(name):
    """A published rung that does not encode would be a promise about nothing.

    Verified by encoding, not by arithmetic: the rate ceiling is the body's
    (``export._plan_for`` gives the window body the grid's whole payload width
    and the coset trellis one bit less), and a test that recomputed that rule
    would pass on the day the rule moved.
    """
    grid = GRIDS[name]
    found = reader_rate_grid(route_for_grid(name) or "", name)
    if found is None:
        pytest.skip(f"{name} publishes no reader range")
    _family, low, high, _step = found
    # Two DEFAULT_GROUP (32-weight) scale groups per row, even rows for paired
    # codes, and exact rate quotas. The wire accepts a final partial superblock.
    periods = (Fraction(q256 * grid.arity, 256).denominator for q256 in (low, high))
    weight = torch.randn(32, lcm(2 * DEFAULT_GROUP, *periods), generator=torch.Generator().manual_seed(1)).float()
    for q256 in {low, high}:
        recipe = served_recipe(grid, q256)
        exported, _unit, _forests = encode_linear_planes(
            weight, grid=grid, q256=q256, name=f"{name}@{q256}", verify=False,
            body=recipe.body, span=recipe.span, scale_plane=recipe.scale_plane,
            window_bits=recipe.window_bits, window_seed=recipe.window_seed,
            window_sigma=recipe.window_sigma, channel_sigma=recipe.channel_sigma)
        assert exported.rows == weight.shape[0]


def test_explicit_e2m1x2_tcq_above_the_native_payload_refuses():
    """Research TCQ cannot use the WINDOW reader's full-width rate."""
    grid = grid_for_name("E2M1x2")
    weight = torch.randn(64, 64, generator=torch.Generator().manual_seed(2)).float()
    with pytest.raises(GrammarError):
        encode_linear_planes(weight, grid=grid, q256=1024, name="above-tcq-cap",
                             body=BodyKind.TCQ, verify=False)


# --------------------------------------------------------------- #41 item 2


def test_scalar_e2m1_has_no_paired_native_serving_reader():
    assert route_for_grid("E2M1") is None
    assert reader_rate_grid("TESSERA_NVFP4", "E2M1") is None
    with pytest.raises(ValueError, match="no route"):
        refuse_unserveable_wire("E2M1", 512, "TCQ", "LUT", span=2, target="arity-1")


def test_the_route_table_names_the_body_its_own_loader_refuses_by_name():
    """The serving reader consumes WINDOW, never explicit research TCQ."""
    for grid, rung, plane in (("E2M1x2", 896, "LUT"), ("E4M3", 1024, "CHANNEL")):
        with pytest.raises(ValueError, match="span-1 WINDOW body"):
            refuse_unserveable_wire(grid, rung, "TCQ", plane, span=2, target="wrong-body")


# ------------------------------------- the bound is the STRUCTURE's, not the
#                                        format row's (#135)


def _contract_with_a_dense_only_rung(q256: int) -> dict:
    """The packaged contract, with ``q256`` attested by the DENSE E4M3 cells only.

    In the packaged contract the dense and routed-MoE E4M3 cells attest one rung
    each, and it is the same one, so the packaged table cannot show a rung
    one structure attests and the other does not.  This copy adds ``q256``
    to the format row and to every dense E4M3 cell, and leaves the two
    routed-MoE cells where they are: it is the shape of the table the day a
    second dense rung is measured.
    """
    import copy
    from tessera.serving.contract import load_serving_contract

    contract = copy.deepcopy(load_serving_contract())
    for row in contract["formats"]:
        if row["family"] == "TESSERA_E4M3_K1":
            row["attested_rungs_q256"] = sorted(set(row["attested_rungs_q256"]) | {q256})
            row["candidate_rungs_q256"] = list(row["attested_rungs_q256"])
    contract["lane_eligibility"]["cells"] = [
        cell for cell in contract["lane_eligibility"]["cells"]
        if not (cell["family"] == "TESSERA_E4M3_K1" and cell["structure"] == "routed_moe"
                and q256 in cell.get("rungs_q256", ()))
    ]
    for cell in contract["lane_eligibility"]["cells"]:
        if cell["family"] == "TESSERA_E4M3_K1" and cell["structure"] == "dense":
            cell["rungs_q256"] = sorted(set(cell["rungs_q256"]) | {q256})
    return contract


def test_a_routed_stack_is_gated_against_the_routed_moe_cells_not_the_dense_range():
    """#135: the rung bound a routed-MoE stack is held to is the routed_moe cells'.

    The format row's ``reader_rate_range_q256`` is the DENSE route's reader.
    A routed stack is served by ``moe_route`` through a different consuming
    kernel, and the contract attests it as its own structure, at its own
    rungs, in its own cells -- so a rung the dense cells attest and no
    routed_moe cell does must be refused for the stack, and the refusal
    must name the cells whose attestation it falls outside.
    """
    from tessera.serving.contract import load_serving_contract
    from tessera.serving.scheme import STRUCTURE_ROUTED_MOE, attested_cells

    recipe = wire_recipe(GRIDS["E4M3"], 1536)
    contract = _contract_with_a_dense_only_rung(1536)
    # The dense route reads it.
    assert refuse_unserveable_wire("E4M3", 1536, recipe.body.name, recipe.scale_plane.name,
                                   family="TESSERA_FP8", span=recipe.span,
                                   target="dense.probe", contract=contract) == "TESSERA_FP8"
    # The routed route does not, and says which cells it read.
    routed = attested_cells("TESSERA_E4M3_K1", STRUCTURE_ROUTED_MOE, contract)
    assert routed and all(1536 not in cell["rungs_q256"] for cell in routed)
    with pytest.raises(ValueError) as caught:
        refuse_unserveable_wire("E4M3", 1536, recipe.body.name, recipe.scale_plane.name,
                                family="TESSERA_FP8", span=recipe.span,
                                target="stack.probe", structure=STRUCTURE_ROUTED_MOE,
                                contract=contract)
    message = str(caught.value)
    for cell in routed:
        assert cell["id"] in message, message
        assert f"{cell['qualification']}, evidence.grade={cell['evidence']['grade']}" in message
    assert "route_only does not attest arithmetic" in message
    assert "routed_moe" in message and "[256, 2048]" not in message, message

    # The rung the routed cells DO attest passes on the same table, and on
    # the packaged one.
    for table in (contract, load_serving_contract()):
        for rung in sorted({r for cell in routed for r in cell["rungs_q256"]}):
            r = wire_recipe(GRIDS["E4M3"], rung)
            assert refuse_unserveable_wire(
                "E4M3", rung, r.body.name, r.scale_plane.name, family="TESSERA_FP8",
                span=r.span, target="stack.probe", structure=STRUCTURE_ROUTED_MOE,
                contract=table) == "TESSERA_FP8"


@pytest.mark.parametrize("q256", [128 * rate for rate in range(1, 9)])
def test_routed_paired_window_reader_support_is_not_a_serving_attestation(q256):
    from tessera.serving.scheme import STRUCTURE_ROUTED_MOE, attested_cells

    # v68 re-mints IDs from R896 scope receipts for static cells; v83 widens T2 cells across their measured ladder.
    cells = attested_cells("TESSERA_E2M1_K2", STRUCTURE_ROUTED_MOE)
    static_cells = [c for c in cells if c["activation_contract"] == "e2m1_group16_ue4m3_static"]
    t2_cells = [c for c in cells if c["activation_contract"] == "e2m1_group16_ue4m3_dynamic_t2"]
    assert static_cells and t2_cells and len(static_cells) + len(t2_cells) == len(cells)
    assert all(c["rungs_q256"] == [896] and c["runtime"]["execution_modes"] == ["eager"] for c in static_cells)
    assert all(c["runtime"]["execution_modes"] == ["eager"] for c in t2_cells)
    assert {tuple(c["rungs_q256"]) for c in t2_cells} == {tuple(range(start, 1025, 64)) for start in (128, 256)}
    stamped = []
    recipe = EXPORT.check_recipe(GRIDS["E2M1x2"], q256, where="stack.probe",
                                 structure=STRUCTURE_ROUTED_MOE, overrides=stamped)
    assert recipe.body is BodyKind.WINDOW and recipe.window_bits == 14
    assert stamped == []


def test_dense_and_routed_share_the_paired_window_served_recipe():
    grid = GRIDS["E2M1x2"]
    dense = EXPORT.check_recipe(grid, 768, where="dense.probe")
    routed = EXPORT.check_recipe(grid, 768, where="stack.probe", structure="routed_moe")
    assert dense == routed
    assert dense.body is BodyKind.WINDOW and dense.window_bits == 14


def test_a_structure_no_cell_attests_is_refused_by_name(monkeypatch):
    """Three refusals, in the order the facts are established.

    A route with no expert builder is refused for THAT reason, before any
    cell is consulted (a cell for it could never exist); a route with a
    builder and no cell for the structure is refused as unattested, by the
    structure's name; a structure the build does not dispatch is refused
    outright.  Every shipped family has an expert builder since tessera#609,
    so the builder-less route is made here by taking BF16's entry out.
    """
    import copy
    from tessera.serving import scheme as scheme_module
    from tessera.serving.contract import load_serving_contract
    from tessera.serving.scheme import STRUCTURE_ROUTED_MOE

    recipe = wire_recipe(GRIDS["BF16"], 1792)
    with monkeypatch.context() as patched:
        patched.delitem(scheme_module.MOE_BUILDERS, "TESSERA_BF16")
        with pytest.raises(ValueError) as caught:
            refuse_unserveable_wire("BF16", 1792, recipe.body.name, recipe.scale_plane.name,
                                    family="TESSERA_BF16", span=recipe.span,
                                    target="bf16.stack", structure=STRUCTURE_ROUTED_MOE)
    assert "MOE_BUILDERS" in str(caught.value), str(caught.value)
    without = copy.deepcopy(load_serving_contract())
    without["lane_eligibility"]["cells"] = [
        cell for cell in without["lane_eligibility"]["cells"]
        if cell["structure"] != STRUCTURE_ROUTED_MOE]
    recipe = wire_recipe(GRIDS["E4M3"], 1024)
    with pytest.raises(ValueError) as caught:
        refuse_unserveable_wire("E4M3", 1024, recipe.body.name, recipe.scale_plane.name,
                                family="TESSERA_FP8", span=recipe.span, target="fp8.stack",
                                structure=STRUCTURE_ROUTED_MOE, contract=without)
    assert "no lane_eligibility cell" in str(caught.value), str(caught.value)
    assert "routed_moe" in str(caught.value)

    with pytest.raises(ValueError, match="structure"):
        refuse_unserveable_wire("E4M3", 1024, recipe.body.name, recipe.scale_plane.name,
                                family="TESSERA_FP8", target="x", structure="moe")


def test_the_exporters_gate_carries_the_structure_into_the_override_record():
    """``check_recipe`` threads the structure through, and stamps it on the override."""
    from tessera.serving.scheme import STRUCTURE_ROUTED_MOE

    grid = GRIDS["BF16"]
    assert EXPORT.check_recipe(grid, 2304, where="dense.probe") is not None
    with pytest.raises(SystemExit) as caught:
        EXPORT.check_recipe(grid, 2304, where="stack.probe", structure=STRUCTURE_ROUTED_MOE)
    assert "tessera_bf16_k1_routed_moe_sm121" in str(caught.value)
    stamped: list = []
    assert EXPORT.check_recipe(grid, 2304, where="stack.probe", structure=STRUCTURE_ROUTED_MOE,
                               allow_unserveable=True, overrides=stamped) is not None
    assert [(r["target"], r["structure"], r["q256"]) for r in stamped] == \
        [("stack.probe", STRUCTURE_ROUTED_MOE, 2304)]
    assert "routed_moe" in stamped[0]["refusal"]


def _with_the_weaker_fact(contract: dict, *, structure: str) -> dict:
    """The table with every ``structure`` cell moved to the weaker fact.

    ``qualification: compile_only`` beside ``route_status: unbacked`` is the one
    combination the contract validator permits for a compile receipt (#456), so
    the result still validates: it is a legal document attesting a toolchain and
    no serve.
    """
    import copy

    doc = copy.deepcopy(contract)
    for cell in doc["lane_eligibility"]["cells"]:
        if cell["structure"] == structure:
            cell["qualification"] = "compile_only"
            cell["route_status"] = "unbacked"
    return doc


def _routed_cell_plan(cell: dict) -> tuple[str, int]:
    """``(grid, q256)`` a stack of this cell's family is planned on."""
    grid = {"TESSERA_E2M1_K2": "E2M1x2", "TESSERA_E4M3_K1": "E4M3",
            "TESSERA_BF16_K1": "BF16"}[cell["family"]]
    return grid, int(cell["rungs_q256"][0])


def test_a_compile_only_cell_is_not_a_serve_the_export_gate_can_read(monkeypatch):
    """#456's weaker fact must not be read as a serve by the gate that reads serves.

    ``validate_serving_contract`` permits a cell to say ``compile_only`` with
    ``route_status: unbacked`` -- a compile receipt proves a toolchain fact and
    a backed route needs a device -- and refuses ``compile_only`` beside a
    backed status.  What nothing stopped was a READER: a selector that keyed on
    ``(family, structure)`` alone read every one of those cells as a receipt,
    so downgrading the whole routed-MoE table left the export gate admitting
    rungs no device ever ran and writing those cell ids into ``attested_by``.

    The mutated document is legal on purpose: this is the shape a table has the
    day a route is compiled for a platform before anyone serves it there, and
    the gate has to refuse it on the strength of the fact the cell states, not
    on the strength of the document being malformed.
    E2M1 native WINDOW bytes have an independent reader gate. They remain readable
    after the downgrade, while attested_cells must return no device-qualified cell.
    """
    from tessera.serving import contract as contract_module
    from tessera.serving.contract import load_serving_contract, validate_serving_contract
    from tessera.serving.scheme import STRUCTURE_ROUTED_MOE, attested_cells

    packaged = load_serving_contract()
    routed = [cell for cell in packaged["lane_eligibility"]["cells"]
              if cell["structure"] == STRUCTURE_ROUTED_MOE]
    assert routed, "test premise: the packaged table publishes routed_moe cells"

    downgraded = _with_the_weaker_fact(packaged, structure=STRUCTURE_ROUTED_MOE)
    validate_serving_contract(downgraded)

    for cell in routed:
        platforms = frozenset([cell["platform"]])
        assert attested_cells(cell["family"], STRUCTURE_ROUTED_MOE, downgraded, platforms=platforms) == []
        grid_name, rung = _routed_cell_plan(cell)
        recipe = served_recipe(GRIDS[grid_name], rung, STRUCTURE_ROUTED_MOE)
        if cell["family"] == "TESSERA_E2M1_K2":
            # Native E2M1 reader support does not grant device qualification.
            assert refuse_unserveable_wire(
                grid_name, rung, recipe.body.name, recipe.scale_plane.name,
                family=route_for_grid(grid_name), span=recipe.span, target="stack.probe",
                structure=STRUCTURE_ROUTED_MOE, contract=downgraded, platforms=platforms) == "TESSERA_NVFP4"
            continue
        with pytest.raises(ValueError) as caught:
            refuse_unserveable_wire(grid_name, rung, recipe.body.name, recipe.scale_plane.name,
                                    family=route_for_grid(grid_name), span=recipe.span,
                                    target="stack.probe", structure=STRUCTURE_ROUTED_MOE,
                                    contract=downgraded, platforms=platforms)
        assert cell["id"] in str(caught.value), str(caught.value)
        assert "compile_only" in str(caught.value), str(caught.value)

    # The same table through the exporter's own entry point: ``check_recipe``
    # is what a producer runs, and it refuses before the first encode.
    monkeypatch.setattr(contract_module, "load_serving_contract", lambda: downgraded)
    with pytest.raises(SystemExit) as caught:
        EXPORT.check_recipe(GRIDS["E4M3"], 896, where="stack.probe",
                            structure=STRUCTURE_ROUTED_MOE)
    assert "compile_only" in str(caught.value), str(caught.value)


def test_only_the_device_backed_cells_rungs_admit_a_routed_stack():
    """A mixed table serves the rung a device ran and refuses the one it did not.

    The packaged table cannot show this: both E4M3 routed-MoE cells attest the
    same rungs and both are device receipts.  This copy gives the batch cell a
    second rung and the weaker fact, so one stack rung is served and the other
    is only compilable.  The admitted set is the device-backed cell's alone: the
    refusal names that cell and offers the only honest way to the other rung
    ("serve the rung and publish the cell"), which is what a compile receipt is
    not.
    """
    import copy

    from tessera.serving.contract import (derive_cell_executes, load_serving_contract,
                                          validate_serving_contract)
    from tessera.serving.scheme import STRUCTURE_ROUTED_MOE, TESSERA_FP8, attested_cells

    served_rung, compiled_rung = 896, 1792
    doc = copy.deepcopy(load_serving_contract())
    for row in doc["formats"]:
        if row["family"] == "TESSERA_E4M3_K1":
            row["attested_rungs_q256"] = sorted(set(row["attested_rungs_q256"]) | {compiled_rung})
            row["candidate_rungs_q256"] = list(row["attested_rungs_q256"])
            # ``attested_wire`` stamps every attested rung (#55), so an added
            # rung gets a copy of the shipped stamp.  This fixture is about which
            # CELL a reader counts, not about what a stamp transcribes: the
            # route's body, span and plane are the route's, and
            # ``tests/test_serving_attested_wire.py`` holds the shipped stamps to
            # the exporter's own output.  Since contract v53 the dense census
            # attests every q256 multiple of 128, this rung included, so the
            # family already stamps it; a second stamp would be a duplicate.
            stamped = {stamp["q256"] for stamp in row["attested_wire"]}
            row["attested_wire"] = [dict(stamp) for stamp in row["attested_wire"]] + (
                [] if compiled_rung in stamped
                else [{**row["attested_wire"][0], "q256": compiled_rung}])
    # Move only the historical CUDA pair to the synthetic rung.
    doc["lane_eligibility"]["cells"] = [
        cell for cell in doc["lane_eligibility"]["cells"]
        if not ((cell["family"], cell["structure"]) == ("TESSERA_E4M3_K1", STRUCTURE_ROUTED_MOE)
                and (cell["runtime"]["image"] == NIGHTLY_IMAGE or cell["runtime"].get("exact_image_only")))]
    moved = False
    for cell in doc["lane_eligibility"]["cells"]:
        if (cell["family"], cell["structure"], cell["platform"]) != ("TESSERA_E4M3_K1", STRUCTURE_ROUTED_MOE, "sm_121"):
            continue
        if cell["regime"] == "batch":
            cell["rungs_q256"] = [compiled_rung]
            # lane schema v11: a cell's run tables are derived from its census
            # rungs under the family's rule, so the moved rung's table follows it
            cell["run_tables"] = [[7]]
            cell["qualification"] = "compile_only"
            cell["route_status"] = "unbacked"
            # Which lanes reach the moved rung is the validator's derivation,
            # per rung and structure, and it refuses a cell that names a launch
            # its rung cannot make or omits one it makes.  The fixture reads
            # that derivation rather than restating it: the 16-bit fused lane's
            # routed-expert launch reaches rates 1..6 on the target
            # (lane.requires.column_rates_routed_moe), but the E4M3
            # instruction's lane reaches 1..8, so since contract v47 the moved
            # rung -- rate 7 -- makes that lane's pair too, and a hand-written
            # lane-free set went stale.
            formats_row = next(r for r in doc["formats"] if r["family"] == "TESSERA_E4M3_K1")
            cell["executes"] = [
                {"symbol": symbol, "decoder": decoder} for symbol, decoder in sorted(
                    derive_cell_executes(cell, TESSERA_FP8, formats_row, doc))]
            moved = True
    assert moved, "test premise: the packaged table publishes a batch routed cell"
    validate_serving_contract(doc)

    selected = attested_cells("TESSERA_E4M3_K1", STRUCTURE_ROUTED_MOE, doc)
    assert [cell["regime"] for cell in selected] == ["decode"], selected
    assert all(compiled_rung not in cell["rungs_q256"] for cell in selected)

    served = wire_recipe(GRIDS["E4M3"], served_rung)
    assert refuse_unserveable_wire(
        "E4M3", served_rung, served.body.name, served.scale_plane.name,
        family="TESSERA_FP8", span=served.span, target="stack.probe",
        structure=STRUCTURE_ROUTED_MOE, contract=doc) == "TESSERA_FP8"

    compiled = wire_recipe(GRIDS["E4M3"], compiled_rung)
    with pytest.raises(ValueError) as caught:
        refuse_unserveable_wire(
            "E4M3", compiled_rung, compiled.body.name, compiled.scale_plane.name,
            family="TESSERA_FP8", span=compiled.span, target="stack.probe",
            structure=STRUCTURE_ROUTED_MOE, contract=doc)
    message = str(caught.value)
    assert "tessera_e4m3_k1_routed_moe_sm121_decode_resident" in message, message
    assert str(selected[0]["rungs_q256"]) in message, message
    assert "tessera_e4m3_k1_routed_moe_sm121_batch_resident" not in message, message
    assert "serve the rung and publish the cell" in message, message


def test_the_packaged_table_still_admits_every_device_qualified_rung():
    """The guard against over-refusing: every packaged cell is a device receipt."""
    from tessera.serving.contract import load_serving_contract
    from tessera.serving.scheme import STRUCTURE_ROUTED_MOE, attested_cells

    packaged = load_serving_contract()
    routed = [cell for cell in packaged["lane_eligibility"]["cells"] if cell["structure"] == STRUCTURE_ROUTED_MOE]
    for family, platform in sorted({(cell["family"], cell["platform"]) for cell in routed}):
        declared = [cell for cell in routed if (cell["family"], cell["platform"]) == (family, platform)]
        platforms = frozenset([platform])
        assert declared and all(cell["qualification"] == "device_qualified"
                                for cell in declared), declared
        assert attested_cells(family, STRUCTURE_ROUTED_MOE, packaged, platforms=platforms) == declared, family
        for cell in declared:
            grid_name, rung = _routed_cell_plan(cell)
            served = EXPORT.served_recipe(GRIDS[grid_name], rung,
                                          structure=STRUCTURE_ROUTED_MOE)
            assert refuse_unserveable_wire(
                grid_name, rung, served.body.name, served.scale_plane.name,
                family=route_for_grid(grid_name), span=served.span, target="stack.probe",
                structure=STRUCTURE_ROUTED_MOE, contract=packaged, platforms=platforms) == \
                route_for_grid(grid_name)


def test_a_cell_whose_facts_cannot_be_read_is_refused_not_assumed(monkeypatch):
    """``cannot tell`` is not ``not backed``: the selector refuses the cell by name.

    A caller may hand the selector a table the validator has not seen (a test, a
    staged contract).  Answering False for a missing or unknown
    ``qualification``/``route_status`` would read as "compiled, not served" and
    make an unreadable document indistinguishable from a weaker receipt, so the
    selector refuses instead.
    """
    import copy

    from tessera.serving.contract import load_serving_contract
    from tessera.serving.scheme import STRUCTURE_ROUTED_MOE, attested_cells

    doc = copy.deepcopy(load_serving_contract())
    cell = next(c for c in doc["lane_eligibility"]["cells"]
                if c["structure"] == STRUCTURE_ROUTED_MOE)
    del cell["qualification"]
    with pytest.raises(ValueError, match="qualification"):
        attested_cells(cell["family"], STRUCTURE_ROUTED_MOE, doc)

    cell["qualification"] = "device_qualified_v2"
    with pytest.raises(ValueError, match="qualification"):
        attested_cells(cell["family"], STRUCTURE_ROUTED_MOE, doc)

    cell["qualification"] = "device_qualified"
    cell["route_status"] = "backed_with_serve_flag_v2"
    with pytest.raises(ValueError, match="route_status"):
        attested_cells(cell["family"], STRUCTURE_ROUTED_MOE, doc)


@pytest.mark.parametrize("name", ["BF16", "E4M3"])
def test_every_dense_rung_the_exporter_accepts_is_a_window_the_loader_instantiates(name):
    """The dense loader instantiates fixed window widths (``kernel_roster``); a rung whose
    served recipe widens the window past them is refused at export, by its allowable rule
    (tessera#2931).  BF16 R3600..R4096 encode at L15/L16 and the loader refuses them."""
    from tessera.kernel_roster import WINDOW_BITS_SUPPORTED

    grid = GRIDS[name]
    for q256 in range(256, rung_ceiling(grid) + 1, 16):
        try:
            EXPORT.check_recipe(grid, q256, where=f"{name}@q{q256}")
        except SystemExit as exc:
            if EXPORT.served_recipe(grid, q256).window_bits not in WINDOW_BITS_SUPPORTED:
                assert "allowable_rungs" in str(exc) or "outside the rungs" in str(exc), str(exc)
            continue
        assert EXPORT.served_recipe(grid, q256).window_bits in WINDOW_BITS_SUPPORTED, q256
    if name == "BF16":
        for q256 in (3600, 4096):
            assert EXPORT.served_recipe(grid, q256).window_bits > 14
            with pytest.raises(SystemExit, match="allowable_rungs"):
                EXPORT.check_recipe(grid, q256, where=f"BF16@q{q256}")
        EXPORT.check_recipe(grid, 3584, where="BF16@q3584")


def test_routed_e4m3_gate_isolates_t1_and_t2_activation_contracts():
    """#2940: routed E4M3 export admission filters lane_eligibility cells by
    activation_contract so T2 regdirect admits only {512, 768, 1024, 1280},
    T1 admits its own v88 full band (256..2048), and T1 never borrows T2 cells
    when a contract omits T1 cells at T2 rungs (512 / 1280)."""
    import copy
    from tessera.serving.contract import cell_activation_contract, load_serving_contract
    from tessera.serving.scheme import STRUCTURE_ROUTED_MOE, attested_cells

    t1 = "fp8_per_token_dynamic"
    t2 = "e4m3_per_row_unfloored_t2"

    t1_cells = attested_cells("TESSERA_E4M3_K1", STRUCTURE_ROUTED_MOE, activation_contract=t1)
    t2_cells = attested_cells("TESSERA_E4M3_K1", STRUCTURE_ROUTED_MOE, activation_contract=t2)
    assert t1_cells and all(cell_activation_contract(c) == t1 for c in t1_cells)
    assert t2_cells and all(cell_activation_contract(c) == t2 for c in t2_cells)

    # T2 admits strictly {512, 768, 1024, 1280} and refuses T1-only rungs (e.g. 256, 784, 896, 2048).
    for q in (512, 768, 1024, 1280):
        assert refuse_unserveable_wire(
            "E4M3", q, "WINDOW", "CHANNEL", family="TESSERA_FP8", span=1,
            target=f"t2@{q}", structure=STRUCTURE_ROUTED_MOE, activation_contract=t2,
        ) == "TESSERA_FP8"
    for q in (256, 784, 896, 1264, 2048):
        with pytest.raises(ValueError, match=t2):
            refuse_unserveable_wire(
                "E4M3", q, "WINDOW", "CHANNEL", family="TESSERA_FP8", span=1,
                target=f"t2@{q}", structure=STRUCTURE_ROUTED_MOE, activation_contract=t2,
            )
        with pytest.raises(SystemExit, match=t2):
            EXPORT.check_recipe(
                GRIDS["E4M3"], q, where=f"stack.t2@{q}",
                structure=STRUCTURE_ROUTED_MOE, activation_contract=t2,
            )

    # Contract v88 attests T1 routed E4M3 across the full 256..2048 band.
    for q in (256, 512, 768, 784, 1024, 1264, 1280, 1536, 2048):
        assert refuse_unserveable_wire(
            "E4M3", q, "WINDOW", "CHANNEL", family="TESSERA_FP8", span=1,
            target=f"t1@{q}", structure=STRUCTURE_ROUTED_MOE, activation_contract=t1,
        ) == "TESSERA_FP8"

    # Without T1 cells covering 512 / 1280, T1 must still refuse them and never borrow T2 cells.
    t1_without_wide = copy.deepcopy(load_serving_contract())
    t1_without_wide["lane_eligibility"]["cells"] = [
        c for c in t1_without_wide["lane_eligibility"]["cells"]
        if not (
            c.get("family") == "TESSERA_E4M3_K1"
            and c.get("structure") == STRUCTURE_ROUTED_MOE
            and cell_activation_contract(c) == t1
            and (512 in c.get("rungs_q256", ()) or 1280 in c.get("rungs_q256", ()))
        )
    ]
    for q in (512, 1280):
        with pytest.raises(ValueError, match=t1):
            refuse_unserveable_wire(
                "E4M3", q, "WINDOW", "CHANNEL", family="TESSERA_FP8", span=1,
                target=f"t1-isolated@{q}", structure=STRUCTURE_ROUTED_MOE,
                activation_contract=t1, contract=t1_without_wide,
            )

