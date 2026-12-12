"""The census and the contract must name the two problem shapes once.

``runtime_contract.json`` declares ``lane_eligibility.regimes = ["decode",
"batch"]`` and keys every cell by one of them.  ``tools/tessera_route_census.py``
drives the same two shapes and calls the many-row one ``prefill``, because its
receipt is keyed by the shape it drove and several served receipts quote those
keys.  Two vocabularies for one axis cost nothing while nothing reads the axis
-- and the moment something does (a per-``(family, regime)`` expectation, which
is what issues #10 and #47 need per the #42 decision) they cost either a
``KeyError`` in the per-module loop with two loaded models behind it, or a
guard that is vacuously true on half the matrix.

So the pair is written once, in ``contract.CENSUS_PHASE_REGIMES``, and these
tests are what make a divergence a test failure:

1. a regime declared in the contract that the census never drives is refused at
   contract load;
2. a rename on one side only is refused there too;
3. every phase the census drives joins to a real cell, for every family the
   contract publishes -- the join #10 and #47 are about to build;
4. the census resolves its phase names *through* the table rather than writing
   them a second time.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

from tessera.serving.census import cell_launch_agreement
from tessera.serving.contract import (
    CENSUS_PHASE_REGIMES,
    PAYLOAD_FAMILY_BY_ROUTE,
    contract_path,
    load_serving_contract,
    validate_serving_contract,
)

from withdrawn_cells import withdrawn_v39_cells

ROOT = Path(__file__).resolve().parent.parent
CENSUS = ROOT / "tools" / "tessera_route_census.py"


def _contract() -> dict:
    """The packaged contract, parsed but not yet validated."""
    return json.loads(contract_path().read_text(encoding="utf-8"))


def test_the_packaged_contract_declares_exactly_the_regimes_the_census_drives():
    regimes = set(load_serving_contract()["lane_eligibility"]["regimes"])
    assert regimes == set(CENSUS_PHASE_REGIMES.values())


def test_a_declared_regime_the_census_never_drives_is_refused():
    """The quiet failure: a cell no observation can ever join to."""
    contract = _contract()
    contract["lane_eligibility"]["regimes"].append("chunked_prefill")
    with pytest.raises(ValueError, match="regimes"):
        validate_serving_contract(contract)


def test_renaming_a_regime_on_the_contract_side_only_is_refused():
    """The loud failure, moved from the per-module loop to contract load."""
    contract = _contract()
    block = contract["lane_eligibility"]
    block["regimes"] = ["batched" if r == "batch" else r for r in block["regimes"]]
    for cell in block["cells"]:
        if cell["regime"] == "batch":
            cell["regime"] = "batched"
    with pytest.raises(ValueError, match="regimes"):
        validate_serving_contract(contract)





#: The two ranks' route traces from the two-rank GLM-5.3-Flash 4-layer stub
#: serve (#506), committed byte for byte from the serve's log directory.
TP2_STUB_TRACES = (ROOT / "experiments/results/glm53_a4_stub_tp2_route_trace_rank0.json",
                   ROOT / "experiments/results/glm53_a4_stub_tp2_route_trace_rank1.json")


def test_every_route_the_two_rank_stub_served_joins_to_a_cell():
    """The two-rank stub's records join the cells they were minted from.

    Since contract v39 its E2M1_K2 records, routed and dense, join only the
    WITHDRAWN cells (``tests/withdrawn_cells.withdrawn_v39_cells``): they name
    launches this build no longer makes.

    Each rank's ``tessera.route_trace/1`` entry is joined to the sm_121 cells
    by what it names -- family (through the route), structure (through the
    record kind), regime (through the forward's own M, one row for decode),
    residency, activation contract and the launch pair -- so a cell that stops
    matching what the serve executed fails here.  The routed launch carries
    the backend the runtime picked (``:FLASHINFER_CUTLASS``); the comparison
    removes it through ``scheme.moe_census_symbol_base``, as the census does.

    The runtime image is NOT part of this join.  The stub served every family
    on one image, and the dense cells name the vanilla vLLM pin their own
    receipts ran; a dense record here shows the route executed at a world of
    two, not that the dense cells cover this image.  The routed E2M1_K2 cells'
    image is tied to the receipt in ``tests/test_serving_contract.py``.
    """
    from tessera.serving.contract import cell_residency_modes
    from tessera.serving.scheme import moe_census_symbol_base

    cells = [cell for cell in load_serving_contract()["lane_eligibility"]["cells"]
             if cell["platform"] == "sm_121"]
    joined = set()
    per_rank = []
    for path in TP2_STUB_TRACES:
        trace = json.loads(path.read_text(encoding="utf-8"))
        assert trace["schema"] == "tessera.route_trace/1", path.name
        assert trace["entries"], f"{path.name} records no route"
        seen = set()
        for entry in trace["entries"]:
            route, _, mode = entry["policy"].partition(":")
            family = PAYLOAD_FAMILY_BY_ROUTE[route]
            structure = "routed_moe" if entry["kind"] == "moe" else "dense"
            rows = entry["shape"].split(":", 1)[0]
            regime = "decode" if rows == "M1" else "batch"
            symbol = (moe_census_symbol_base(entry["symbol"])
                      if structure == "routed_moe" else entry["symbol"])
            launch = {"symbol": symbol, "decoder": entry["decoder"]}
            matched = [cell["id"] for cell in cells
                       if cell["family"] == family and cell["structure"] == structure
                       and cell["regime"] == regime
                       and cell["activation_contract"] == entry["contract"]
                       and mode in cell_residency_modes(cell)
                       and launch in cell["executes"]]
            if family == "TESSERA_E2M1_K2":
                # Contract v39 withdrew the E2M1 cells these records were
                # minted from (tessera#604, second half): the routed ones name
                # the materialising launch nvfp4_moe_route no longer makes,
                # the dense ones the ``(torch._scaled_mm, native_span2)``
                # launch nvfp4_route no longer makes.  The records still join
                # the withdrawn cells, quoted outside the published document,
                # and join nothing the contract ships.
                assert entry["decoder"] == {"routed_moe": "torch_materialize_stock",
                                            "dense": "native_span2"}[structure], entry
                assert not matched, f"{path.name}: {entry} joins to {matched}"
                withdrawn = [cell["id"] for cell in withdrawn_v39_cells()
                             if cell["regime"] == regime and cell["structure"] == structure
                             and launch in cell["executes"]
                             and mode in cell_residency_modes(cell)
                             and cell["activation_contract"] == entry["contract"]]
                assert withdrawn, f"{path.name}: {entry} joins no withdrawn cell"
                seen.add((family, structure, regime))
                continue
            if structure == "dense" and family in ("TESSERA_E4M3_K1", "TESSERA_BF16_K1"):
                # Contract v31 withdrew these families' dense cells with the
                # dispatch they attested (tessera#538), so the stub's dense
                # records join to nothing.  Asserted rather than skipped: the
                # day a dense cell is published for either family, this branch
                # stops being the one that runs.
                assert not matched, f"{path.name}: {entry} joins to {matched}"
                continue
            assert matched, f"{path.name}: {entry} joins to no sm_121 cell"
            seen.add((family, structure, regime))
        per_rank.append(seen)
        joined |= seen
    assert per_rank[0] == per_rank[1], "the two ranks served different routes"
    assert {("TESSERA_E2M1_K2", structure, regime)
            for structure in ("dense", "routed_moe")
            for regime in ("decode", "batch")} <= joined, joined


def test_the_census_drives_every_regime_the_table_names():
    source = CENSUS.read_text()
    driven = re.search(r"^DRIVEN_REGIMES = \(([^)]*)\)", source, re.MULTILINE)
    assert driven, f"{CENSUS} no longer states which regimes it drives"
    names = set(re.findall(r'"([^"]+)"', driven.group(1)))
    undrivable = sorted(set(CENSUS_PHASE_REGIMES.values()) - names)
    assert not undrivable, (
        f"the table names the regime(s) {undrivable}, which the census drives no forward for"
    )


def test_the_census_writes_no_phase_name_of_its_own():
    """Anti-vacuity: one table, not a table plus a copy.

    A literal phase key in the tool is the second spelling this test exists to
    prevent -- it is what lets the contract's vocabulary move while the
    census's does not.  The phase names live in ``CENSUS_PHASE_REGIMES`` and
    the tool reads them from there; prose in a docstring or a message is free.
    """
    code = [
        line for line in CENSUS.read_text().splitlines()
        if not line.lstrip().startswith("#")
    ]
    literals = [
        line.strip() for line in code
        if re.search(r"phases\[\s*[\"']", line)
        or re.search(r"^\s*(?:batch_phase|decode_phase)\s*=\s*[\"']", line)
    ]
    assert not literals, (
        "the census keys a phase by a literal instead of through "
        f"contract.CENSUS_PHASE_REGIMES:\n  " + "\n  ".join(literals)
    )


# --- a phase attests the regime its forward RAN, not the one it is named (#207)
#
# The phase label is what the census asked for; the record's ``M`` is what the
# machine did.  ``cell_launch_agreement`` selected the cell from the label
# alone, so an eight-row forward recorded under the decode phase was counted as
# a covered, agreeing decode observation -- and resident FP8 publishes the same
# launch pair in both regimes, so nothing downstream could notice.  The census's
# own generic shape check could not catch it either: it asked only whether the
# two phases' shape strings differed in aggregate.  A decode attestation needs
# an M=1 observation; a multi-row forward is prefill evidence.

_MODULE = "model.layers.0.mlp.down_proj"


def _tool():
    """The census tool, loaded by path: its top level is stdlib-only by design."""
    spec = importlib.util.spec_from_file_location("tessera_route_census", CENSUS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(m, **over):
    """A current FP8 dense record isolates the shape and regime rules."""
    return dict({"kind": "dense", "policy": "TESSERA_FP8:resident",
                 "symbol": "tessera::window_gemm_dense", "decoder": "native_window_gemm",
                 "shape": f"M{m}:N64:K64", "state": "served",
                 "contract": "fp8_per_token_dynamic"}, **over)


def _records(batch_m, decode_m):
    phases = {regime: m for regime, m in (("batch", batch_m), ("decode", decode_m))}
    return {phase: {_MODULE: _record(phases[regime])}
            for phase, regime in CENSUS_PHASE_REGIMES.items()}


def _agreement(records):
    contract = load_serving_contract()
    return cell_launch_agreement(
        records, cells=contract["lane_eligibility"]["cells"],
        phase_regimes=CENSUS_PHASE_REGIMES, platform="sm_121",
        rungs_by_module={_MODULE: 1024}, families_by_route=PAYLOAD_FAMILY_BY_ROUTE,
        runtime_image=_dense_image(contract), execution_mode="eager")


def _dense_image(contract):
    return next(cell["runtime"]["image"] for cell in contract["lane_eligibility"]["cells"]
                if (cell["family"], cell["structure"], cell["regime"]) ==
                ("TESSERA_E4M3_K1", "dense", "batch") and "eager" in cell["runtime"]["execution_modes"])


def _decode_phase():
    return next(p for p, regime in CENSUS_PHASE_REGIMES.items() if regime == "decode")


def test_a_multi_row_forward_cannot_be_counted_as_a_decode_observation():
    """The shared cell matcher, which the generic census and ts111 replay share."""
    block, problems = _agreement(_records(64, 8))
    decode = block["phases"][_decode_phase()]
    assert problems and "M8" in problems[0], problems
    assert block["agrees"] is False
    assert decode["covered_by_cell"] == 0


def test_a_record_with_no_concrete_shape_attests_no_regime():
    records = _records(64, 1)
    records[_decode_phase()][_MODULE].pop("shape")
    block, problems = _agreement(records)
    assert problems and "shape" in problems[0], problems
    assert block["agrees"] is False
    assert block["phases"][_decode_phase()]["covered_by_cell"] == 0


def test_the_matched_shapes_are_the_control():
    block, problems = _agreement(_records(64, 1))
    assert problems == []
    assert block["agrees"] is True
    assert block["phases"][_decode_phase()]["covered_by_cell"] == 1


def test_the_generic_shape_check_reads_each_record_against_its_own_phase():
    """Not an aggregate difference: every counted record must exercise its regime."""
    tool = _tool()
    assert tool.phase_shape_problems(
        _records(64, 1), phase_regimes=CENSUS_PHASE_REGIMES) == []
    problems = tool.phase_shape_problems(_records(64, 8), phase_regimes=CENSUS_PHASE_REGIMES)
    assert problems and all(_MODULE in p for p in problems), problems
    # ...and the case the aggregate check could see is still refused.
    assert tool.phase_shape_problems(_records(64, 64), phase_regimes=CENSUS_PHASE_REGIMES)


def test_a_compiled_census_keeps_its_symbolic_records():
    """Eager M parsing is not imposed on a shape-polymorphic trace."""
    tool = _tool()
    records = {phase: {_MODULE: _record("*")} for phase in CENSUS_PHASE_REGIMES}
    assert tool.phase_shape_problems(
        records, phase_regimes=CENSUS_PHASE_REGIMES, compiled=True) == []


def test_a_compiled_census_refuses_concrete_capture_shapes():
    """Graph-only capture keeps M64 in both phases (issue #1062)."""
    tool = _tool()
    records = _records(64, 64)
    problems = tool.phase_shape_problems(
        records, phase_regimes=CENSUS_PHASE_REGIMES, compiled=True)
    assert problems and "shape-polymorphic" in problems[0], problems


@pytest.mark.parametrize("shared_child", [False, True], ids=["disjoint", "partial-overlap"])
@pytest.mark.parametrize("bad_phase", tuple(CENSUS_PHASE_REGIMES))
@pytest.mark.parametrize("bad_shape", ["M64:N64:K64", None], ids=["concrete", "missing"])
def test_compiled_shapes_check_phase_only_children(shared_child, bad_phase, bad_shape):
    """One owner can have different child names; every trace record still needs M*.

    These are synthetic shape-gate controls, not runtime or cell qualification.
    Partial overlap must not hide an unchecked child behind a valid shared one.
    """
    tool = _tool()
    records = {
        phase: {f"owner.child{index}": _record("*", kind="moe")}
        for index, phase in enumerate(CENSUS_PHASE_REGIMES)
    }
    if shared_child:
        for per_phase in records.values():
            per_phase["owner.common"] = _record("*", kind="moe")
    for per_phase in records.values():
        owners, problems = tool.join_records_to_declared(per_phase, {"owner": "TESSERA_FP8"})
        assert not problems and set(owners) == set(per_phase)
        assert set(owners.values()) == {"owner"}
    # Different child names are legitimate: do not fix the hole by requiring
    # identical per-phase names or rejecting valid symbolic records.
    assert tool.phase_shape_problems(
        records, phase_regimes=CENSUS_PHASE_REGIMES, compiled=True) == []
    child = next(name for name in records[bad_phase] if name != "owner.common")
    if bad_shape is None:
        records[bad_phase][child].pop("shape")
    else:
        records[bad_phase][child]["shape"] = bad_shape
    problems = tool.phase_shape_problems(
        records, phase_regimes=CENSUS_PHASE_REGIMES, compiled=True)
    assert "shape-polymorphic" in " ".join(problems), (
        f"compiled {bad_phase} record {child} escaped the M* gate: {problems}")


@pytest.mark.parametrize("bad_rank", [0, 1])
@pytest.mark.parametrize("bad_phase", tuple(CENSUS_PHASE_REGIMES))
def test_compiled_validator_checks_each_rank_and_phase_only_child(bad_rank, bad_phase):
    """The full validator cannot grant clean status to disjoint concrete children.

    Expectations come from the route owner, not the observations. Real current
    cells and declared rungs are supplied; their compiled status is unattested,
    never promoted to cell agreement by these synthetic controls.
    """
    pytest.importorskip("torch", reason="compiled route integration requires optional torch")
    from tessera.serving import moe_route
    from tessera.serving.scheme import (
        ROUTES, TESSERA_FAMILIES, TESSERA_FP8, moe_census_symbol_base)

    tool = _tool()
    family = TESSERA_FP8
    cells = load_serving_contract()["lane_eligibility"]["cells"]
    cell = next(c for c in cells if c["id"] ==
                "tessera_e4m3_k1_routed_moe_sm121_decode_resident")
    phases_by_rank = {
        phase: [{f"owner.child{index}": _record(
            "*", kind="moe", contract=moe_route.ACTIVATION_CONTRACT,
            symbol="tessera.routed_fused.FusedRoutedWindowMoE.__call__",
            decoder="native_routed_window_classes_e4m3mma")} for _ in range(2)]
        for index, phase in enumerate(CENSUS_PHASE_REGIMES)
    }

    def validate():
        return tool.validate_census_observations(
            phases_by_rank=phases_by_rank,
            identities=[{"rank": r, "world_size": 2, "platform_token": "sm_121",
                         "runtime_image": cell["runtime"]["image"]} for r in range(2)],
            refusals_by_rank=[{}, {}],
            declared={"owner": family}, declared_rungs={"owner": 768},
            phase_plan=tool.census_phase_plan(None), mode="resident", platform="sm_121",
            runtime_image=cell["runtime"]["image"],
            kernel_build=cell["runtime"]["kernel_build"],
            execution_mode="compiled", compiled=True, compilation_config={"mode": 3},
            cells=cells, contract_for={family: moe_route.ACTIVATION_CONTRACT},
            expected=lambda fam, regime, kind, op: tool.expected_pairs(
                fam, regime, kind, op, compiled=True, platform="sm_121"),
            symbol_for={fam: ROUTES[fam]["gemm_symbol"] for fam in TESSERA_FAMILIES},
            symbol_base=moe_census_symbol_base, families_by_route=PAYLOAD_FAMILY_BY_ROUTE,
            policy_prefixes=tuple(f"{fam}:" for fam in TESSERA_FAMILIES))

    control = validate()
    assert control["problems"] == [], control["problems"]
    assert control["cell_launch_agreement"]["agrees"] is None
    for phase in CENSUS_PHASE_REGIMES:
        owners = control["record_owner"][phase]
        assert owners and set(owners.values()) == {"owner"}
    per_rank = phases_by_rank[bad_phase][bad_rank]
    child = next(iter(per_rank))
    per_rank[child]["shape"] = "M64:N64:K64"
    problems = validate()["problems"]
    assert "shape-polymorphic" in " ".join(problems), (
        f"compiled rank {bad_rank} {bad_phase} {child} escaped the M* gate: {problems}")


def _witness_map(prefill_m, decode_m):
    """Concrete shapes per phase, mirroring the retained R768 eager/capture pair."""
    out = {}
    for phase, regime in CENSUS_PHASE_REGIMES.items():
        m = prefill_m if regime == "batch" else decode_m
        out[phase] = {_MODULE: {"shape": f"M{m}:N2048:K4096"}}
    return out


def _witness_receipt(maps, world=None):
    """Minimal receipt holding per-rank record maps under rank scope."""
    if world is None:
        world = len(maps)
    receipt = {"records": maps[0]}
    if world > 1 or len(maps) > 1:
        receipt["ranks"] = [{"rank": i, "world_size": world, "records": m}
                            for i, m in enumerate(maps)]
        receipt["topology"] = {"observed_world_size": world}
    return receipt


def _witness_pair(eager_sides, capture_sides, launches=7):
    """The witness over two TP2-style receipts and a replay count."""
    tool = _tool()
    return tool.graph_phase_witness(
        eager_receipt=_witness_receipt(eager_sides),
        capture_receipt=_witness_receipt(capture_sides),
        graph_launches=launches, phase_regimes=CENSUS_PHASE_REGIMES)


def test_graph_witness_states_eager_rows_and_withholds_graph_rows():
    """The retained R768 pair: eager M64/M1, capture M64/M64, seven replays."""
    (decode,) = {p for p, r in CENSUS_PHASE_REGIMES.items() if r == "decode"}
    (prefill,) = {p for p in CENSUS_PHASE_REGIMES if p != decode}
    block, problems = _witness_pair([_witness_map(64, 1)] * 2, [_witness_map(64, 64)] * 2)
    assert block["schema"] == "tessera.graph-phase-witness/2"
    assert (block["eager_world"], block["capture_world"]) == (2, 2)
    assert block["graph_launches"] == 7 and block["replay_observed"] is True
    assert block["phases"][prefill]["eager_rows_stated"] is True
    assert block["phases"][decode]["eager_rows_stated"] is True
    assert all(owner["graph_states_rows"] is False
               for phase in block["phases"].values() for owner in phase["owners"].values())
    assert all(name.startswith("rank") for phase in block["phases"].values() for name in phase["owners"])
    assert problems == [], problems


def test_graph_witness_withholds_graph_rows_on_equal_stale_shapes():
    """A fully matching capture still credits no graph row (issue #1062)."""
    block, problems = _witness_pair([_witness_map(64, 1)] * 2, [_witness_map(64, 1)] * 2)
    assert all(owner["graph_states_rows"] is False
               for phase in block["phases"].values() for owner in phase["owners"].values())
    assert all(phase["graph_rows_stated"] is False for phase in block["phases"].values())
    assert problems == [], problems


def test_graph_witness_yields_no_credit_without_replay():
    block, problems = _witness_pair([_witness_map(64, 1)] * 2, [_witness_map(64, 64)] * 2, launches=0)
    assert all(owner["eager_states_rows"] is False
               for phase in block["phases"].values() for owner in phase["owners"].values())
    assert all(phase["eager_rows_stated"] is False for phase in block["phases"].values())
    assert problems and "no graph replay observed" in problems[0], problems


def test_graph_witness_blocks_claims_on_missing_rank1():
    """A capture with world two but rank one only blocks every claim."""
    tool = _tool()
    eager = _witness_receipt([_witness_map(64, 1)] * 2)
    capture = _witness_receipt([_witness_map(64, 64)], world=2)
    block, problems = tool.graph_phase_witness(
        eager_receipt=eager, capture_receipt=capture,
        graph_launches=7, phase_regimes=CENSUS_PHASE_REGIMES)
    assert block["capture_world"] == 2
    assert all(phase["eager_rows_stated"] is False for phase in block["phases"].values())
    assert problems and "rank 1" in " ".join(problems), problems


def test_graph_witness_refuses_duplicate_real_rank_identity():
    eager = _witness_receipt([_witness_map(64, 1)] * 2)
    eager["ranks"][1]["rank"] = 0
    capture = _witness_receipt([_witness_map(64, 64)] * 2)
    block, problems = _tool().graph_phase_witness(
        eager_receipt=eager, capture_receipt=capture,
        graph_launches=7, phase_regimes=CENSUS_PHASE_REGIMES)
    assert problems
    assert all(not phase["eager_rows_stated"] for phase in block["phases"].values())
    assert all(not owner["eager_states_rows"]
               for phase in block["phases"].values() for owner in phase["owners"].values())


def test_graph_witness_joins_reversed_real_ranks_by_identity():
    eager = _witness_receipt([_witness_map(64, 1), _witness_map(128, 1)])
    eager["ranks"].reverse()
    capture = _witness_receipt([_witness_map(64, 64), _witness_map(128, 128)])
    capture["ranks"].reverse()
    block, problems = _tool().graph_phase_witness(
        eager_receipt=eager, capture_receipt=capture,
        graph_launches=7, phase_regimes=CENSUS_PHASE_REGIMES)
    assert problems == []
    prefill = next(phase for phase, regime in CENSUS_PHASE_REGIMES.items() if regime == "batch")
    owners = block["phases"][prefill]["owners"]
    assert owners[f"rank0/{_MODULE}"]["eager_shape"] == "M64:N2048:K4096"
    assert owners[f"rank1/{_MODULE}"]["eager_shape"] == "M128:N2048:K4096"


def test_graph_witness_reads_single_rank_top_level_records():
    block, problems = _tool().graph_phase_witness(
        eager_receipt={"records": _witness_map(64, 1)},
        capture_receipt={"records": _witness_map(64, 64)},
        graph_launches=7, phase_regimes=CENSUS_PHASE_REGIMES)
    assert problems == []
    assert (block["eager_world"], block["capture_world"]) == (1, 1)
    assert all(phase["eager_rows_stated"] for phase in block["phases"].values())
    assert all(not phase["graph_rows_stated"] for phase in block["phases"].values())


def test_rank_census_checks_both_routed_groups_against_the_checkpoint():
    pytest.importorskip("torch")
    from tessera.serving.census import routed_group_problems

    class Stack:
        _tessera_route_state = "served"
        tessera_routed_groups = {
            "w13": {"rows": 64, "columns": 128, "experts": 4, "members": ["gate_proj", "up_proj"]},
            "w2": {"rows": 128, "columns": 32, "experts": 4, "members": ["down_proj"]}}

        def named_modules(self):
            return [("stack", self)]

    record = _tool().census(Stack())["stack"]
    scheme = {"experts": 4, "structure": "routed_moe", "groups": {
        "w13": {"rows": 128, "columns": 128, "roles": [["gate_proj", 64], ["up_proj", 64]]},
        "w2": {"rows": 128, "columns": 64, "roles": [["down_proj", 128]]}}}
    assert routed_group_problems(record, scheme, 2) == []
    record["routed_groups"]["w2"]["columns"] = 64
    record["routed_groups"]["w13"]["members"].reverse()
    problems = routed_group_problems(record, scheme, 2)
    assert any("w2" in problem for problem in problems)
    assert any("w13" in problem for problem in problems)


def test_qwen4_tokenizer_and_engram_reach_the_engine(capsys):
    from tessera.serving.runtime_image import container_env, resolve

    image = "registry.test:5000/test/qwen4@sha256:" + "1" * 64
    env = container_env(resolve(image, inspector=lambda _: {
        "present": True, "local_id": "sha256:" + "2" * 64, "repo_digests": [image],
    }))
    census = _tool()
    argv = ["/model", "/out.json", "--runtime-image", image, "--tokenizer",
            "/model/tokenizer-compat", "--tokenizer-mode", "hf", "--engram-config"]
    args = census.parse_args([*argv, '{"disk_offload":true}'], env=env)
    assert census.engine_backend_kwargs(args) == {
        "tokenizer": "/model/tokenizer-compat", "tokenizer_mode": "hf",
        "engram_config": {"disk_offload": True},
    }
    for value, message in [("null", "must be a JSON object"), ("[]", "must be a JSON object"),
                           ("{", "not valid JSON")]:
        with pytest.raises(SystemExit) as error:
            census.parse_args([*argv, value], env=env)
        assert error.value.code == 2
        assert f"--engram-config: {message}" in capsys.readouterr().err


def test_census_uses_each_owners_declared_activation_and_launch():
    from tessera.regdirect_launch import REGDIRECT_T2_PAIR
    from tessera.serving.dispatch_spec import DENSE_WINDOW_FP8_T2
    from tessera.serving.scheme import moe_census_symbol_base

    tool = _tool()
    t1, t2 = "fp8_per_token_dynamic", "e4m3_per_row_unfloored_t2"
    t1_pair = ("tessera.routed_fused.FusedRoutedWindowMoE.__call__", "native_routed_window_classes_e4m3mma")
    schemes = {"one": {"structure": "routed_moe", "activation_contract": t1},
               "two": {"structure": "routed_moe", "activation_contract": t2},
               "linear": {"activation_contract": t2}}
    phases = {}
    for phase, regime in CENSUS_PHASE_REGIMES.items():
        m = 8 if regime == "batch" else 1
        phases[phase] = [{k + ".routed_experts": _record(
            m, kind="moe", symbol=pair[0], decoder=pair[1], contract=operator)
            for k, pair, operator in (("one", t1_pair, t1), ("two", REGDIRECT_T2_PAIR, t2))}]

        phases[phase][0]["linear"] = _record(
            m, symbol=DENSE_WINDOW_FP8_T2[0], decoder=DENSE_WINDOW_FP8_T2[1], contract=t2)

    def check(expected=lambda *_: {t1_pair, REGDIRECT_T2_PAIR, DENSE_WINDOW_FP8_T2}):
        return tool.validate_census_observations(
            phases_by_rank=phases,
            identities=[{"rank": 0, "world_size": 1, "platform_token": "sm_121",
                         "runtime_image": "example/qwen@sha256:" + "a" * 64}],
            refusals_by_rank=[{}],
            declared=dict.fromkeys(schemes, "TESSERA_FP8"), declared_rungs=dict.fromkeys(schemes, 1024),
            module_schemes=schemes, phase_plan=tool.census_phase_plan(), mode="resident", platform="sm_121",
            runtime_image="example/qwen@sha256:" + "a" * 64, execution_mode="eager", compiled=False,
            cells=[], contract_for={"TESSERA_FP8": t1},
            expected=expected,
            symbol_for={}, symbol_base=moe_census_symbol_base, families_by_route=PAYLOAD_FAMILY_BY_ROUTE,
            policy_prefixes=("TESSERA_FP8:",))["problems"]

    assert check() == []
    record = next(iter(phases.values()))[0]["two.routed_experts"]
    record["contract"] = t1
    assert any("contract=" in p and "two.routed_experts" in p for p in check())
    record.update(contract=t2, symbol=t1_pair[0], decoder=t1_pair[1])
    assert any("(symbol, decoder)" in p and "two.routed_experts" in p for p in check())

    record.update(symbol=REGDIRECT_T2_PAIR[0], decoder=REGDIRECT_T2_PAIR[1])
    schemes["linear"]["activation_contract"] = t1
    phases[_decode_phase()][0]["linear"] = _record(1)
    batch = next(phase for phase, regime in CENSUS_PHASE_REGIMES.items() if regime == "batch")
    once = ("tessera.serving.e4m3_prefill.prefill_apply", "native_window_decode_once_e4m3")
    prefill = phases[batch][0]["linear"] = _record(256, symbol=once[0], decoder=once[1])

    def available(*_):
        return {t1_pair, REGDIRECT_T2_PAIR, once, ("tessera::window_gemm_dense", "native_window_gemm")}

    for expected in (available, None):
        prefill["shape"] = "M256:N64:K64"
        assert check(expected) == []
        prefill["shape"] = "M255:N64:K64"
        assert any("linear (symbol, decoder)" in p for p in check(expected))


def test_eager_census_returns_problems_for_embedding_gather():
    from tessera.serving.dispatch_spec import launch_pairs
    from tessera.serving.scheme import ROUTES, TESSERA_FP8, moe_census_symbol_base

    tool = _tool()
    module = "model.embed_tokens"
    route = ROUTES[TESSERA_FP8]
    record = _record("", kind="embedding_gather", symbol="EmbeddingShard.forward",
                     decoder="packed_window_gather", contract="", shape="")
    phases = {phase: [{module: record}] for phase in CENSUS_PHASE_REGIMES}
    result = tool.validate_census_observations(
        phases_by_rank=phases, identities=[{"rank": 0, "world_size": 1, "platform_token": "sm_121"}],
        refusals_by_rank=[{}],
        declared={module: TESSERA_FP8}, declared_rungs={module: 1024},
        module_schemes={module: {"family": TESSERA_FP8, "structure": "embedding_gather"}},
        phase_plan=tool.census_phase_plan(), mode="resident", platform="sm_121",
        runtime_image=None, execution_mode="eager", compiled=False, cells=[],
        contract_for={TESSERA_FP8: route["activation_contract"]},
        expected=lambda family, regime, kind, op: launch_pairs(
            family, structure="dense", regime=regime, platform="sm_121", include_experimental=True),
        symbol_for={TESSERA_FP8: route["gemm_symbol"]}, symbol_base=moe_census_symbol_base,
        families_by_route=PAYLOAD_FAMILY_BY_ROUTE, policy_prefixes=(f"{TESSERA_FP8}:",))
    assert result["records"] == {phase: rows[0] for phase, rows in phases.items()}
    for phase in phases:
        assert any(problem.startswith(f"{phase}: {module} structure='embedding_gather' kind='embedding_gather'")
                   for problem in result["problems"])


@pytest.mark.parametrize(("structure", "kind"), [
    pytest.param("embedding_gather", "dense", id="embedding-declaration"),
    pytest.param("dense", "embedding_gather", id="embedding-record"),
])
def test_eager_census_refuses_dense_launch_with_embedding_structure(structure, kind):
    from tessera.serving.dispatch_spec import launch_pairs
    from tessera.serving.scheme import moe_census_symbol_base

    tool = _tool()
    family, operator = "TESSERA_BF16", "bf16_unquantized"
    symbol, decoder = "tessera::fused_window_dense", "native_fused_window_dense_bf16"
    cells = load_serving_contract()["lane_eligibility"]["cells"]
    image = next(c["runtime"]["image"] for c in cells if c["platform"] == "sm_121"
                 and c["family"] == PAYLOAD_FAMILY_BY_ROUTE[family] and c["structure"] == "dense"
                 and any(x["symbol"] == symbol for x in c["executes"]))

    def check(declared_structure, record_kind, *, fallback=False):
        phases = {phase: [{_MODULE: _record(
            1 if regime == "decode" else 8, kind=record_kind, policy=f"{family}:resident",
            symbol=symbol, decoder=decoder, contract=operator)}] for phase, regime in CENSUS_PHASE_REGIMES.items()}
        return tool.validate_census_observations(
            phases_by_rank=phases,
            identities=[{"rank": 0, "world_size": 1, "platform_token": "sm_121", "runtime_image": image}],
            refusals_by_rank=[{}],
            declared={_MODULE: family}, declared_rungs={_MODULE: 1024},
            module_schemes={_MODULE: {"structure": declared_structure}},
            phase_plan=tool.census_phase_plan(), mode="resident", platform="sm_121",
            runtime_image=image, execution_mode="eager", compiled=False, cells=cells,
            contract_for={family: operator}, expected=lambda route, regime, _, op: launch_pairs(
                route, structure="dense", regime=regime, platform="sm_121", include_experimental=True),
            allow_fallback_decoder=fallback, symbol_for={family: symbol}, symbol_base=moe_census_symbol_base,
            families_by_route=PAYLOAD_FAMILY_BY_ROUTE, policy_prefixes=(f"{family}:",))

    control = check("dense", "dense")
    assert (control["problems"], control["cell_launch_agreement"]["agrees"]) == ([], True)
    result = check(structure, kind, fallback=True)
    agreement = result["cell_launch_agreement"]
    problems, agrees = result["problems"], agreement["agrees"]
    assert problems and agrees is not True, (problems, agrees)
    for phase in CENSUS_PHASE_REGIMES:
        assert any(p.startswith(f"{phase}: {_MODULE} structure={structure!r} kind={kind!r}") for p in problems)
    assert all(p["covered_by_cell"] == 0 for block in agreement["structures"].values()
               for p in block["phases"].values())
