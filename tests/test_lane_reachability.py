"""A lane an artifact could never reach is refused where the PLAN is made (#104).

THE DEFECT THIS PINS.  ``prepare_fp8_gemv`` requires every column rate of a
unit to be in ``kernel_window_gemv.SUPPORTED_RATES`` -- and a rung is a ROOT
rate that ``grammar.bresenham_rate_schedule`` realises by mixing the two rates
bracketing it, so q256 1006 (root 3.93) is columns at rate 3 and columns at
rate 4.  Every unit of such a checkpoint therefore refuses the window-GEMV
lane at LOAD, one module at a time, and the streamed FP8 route catches the
refusal and serves the same bytes through the torch window decode -- a
substitution the module reports as ``state: served``.  All six allocated
checkpoints under ``/mnt/shared/tessera-runs/allocated`` carried a rate outside
the set, so no artifact we held could exercise the lane at all, while two
issues were trying to measure it.

THE INVARIANT.  Reachability is a function of the RUNG alone, so it is
decidable before a shape is read -- and it is refused there.  The bound comes
from the packaged contract, and the contract's copy IS the kernel's constant.

THE FAIL-BEFORE.  On the pre-#104 tree ``refuse_unreachable_lane`` and
``lane.requires`` do not exist and ``--require-lane`` is not an argument, so
every test below fails at import or at the missing refusal.
"""
from __future__ import annotations

import copy
import importlib.util
import json
from fractions import Fraction
from pathlib import Path

import pytest

from tessera import kernel_window_gemv as kg
from tessera.control import grid_for_name
from tessera.export import wire_recipe
from tessera.manifest import body_rate_cap
from tessera.grammar import bresenham_rate_schedule, rate_set, root_from_q256
from tessera.serving import ext
from tessera.serving.contract import (
    cell_runtime_id_suffix, extension_lane, lane_decoder, lane_requirements, load_serving_contract,
    validate_serving_contract)
from tessera.serving.scheme import lane_rate_report, refuse_unreachable_lane

ROOT = Path(__file__).resolve().parents[1]
LANE = ext.WINDOW_GEMV_MODULE_NAME
E4M3 = grid_for_name("E4M3")


def _exporter():
    return importlib.import_module("tessera.export_serving")


# --------------------------------------------------------------------------
# the contract's copy of the kernel's constants
# --------------------------------------------------------------------------

def test_the_published_lane_predicate_is_the_kernels_own_constants():
    """Not "agrees in prose": the same values, or this test is the failure.

    ``ext`` is read by a producer with no torch, so the numbers are literals
    there and ``kernel_window_gemv`` cannot be imported to build them.  That
    is exactly the drift ``loader_axes`` vs ``ROUTE_TP_AXES`` is tied against,
    and this is the same tie.
    """
    requires = lane_requirements(LANE)
    assert tuple(requires["column_rates"]) == tuple(kg.SUPPORTED_RATES)
    assert tuple(requires["window_bits"]) == tuple(kg.WINDOW_BITS_SUPPORTED)


def test_the_lane_decoder_is_a_decoder_the_telemetry_knows():
    from tessera.serving import telemetry

    assert lane_decoder(LANE) == telemetry.DECODER_WINDOW_GEMV
    for entry in ext.NATIVE_EXTENSIONS:
        assert entry["lane"]["decoder"] in telemetry.DECODERS


def test_the_packaged_json_publishes_the_lane_block():
    payload = json.loads(
        (ROOT / "src" / "tessera" / "serving" / "runtime_contract.json").read_text())
    assert payload["native_extensions"] == ext.NATIVE_EXTENSIONS
    assert int(payload["contract_version"]) >= 11


def _mutated_lane(monkeypatch, mutate):
    """A contract whose lane block is edited, with ``ext`` edited to match.

    The validator's FIRST check is authority -- the block must equal
    ``ext.NATIVE_EXTENSIONS`` -- so a bare mutation only ever exercises that
    check.  Patching ``ext`` to the same mutated list gets the payload past
    authority so the field checks below it are the ones under test.
    """
    payload = copy.deepcopy(load_serving_contract())
    entry = next(e for e in payload["native_extensions"]
                 if e["module_name_prefix"] == LANE)
    mutate(entry)
    monkeypatch.setattr(ext, "NATIVE_EXTENSIONS", payload["native_extensions"])
    return payload


def test_an_empty_requires_block_is_refused(monkeypatch):
    """"No constraint" and "nobody wrote the constraint down" must not read alike."""
    def _empty(entry):
        entry["lane"]["requires"] = {}

    payload = _mutated_lane(monkeypatch, _empty)
    with pytest.raises(ValueError, match="omits the block"):
        validate_serving_contract(payload)


def test_a_lane_predicate_a_gate_cannot_resolve_is_refused(monkeypatch):
    def _bad_body(entry):
        entry["lane"]["requires"]["body"] = "trellis"

    payload = _mutated_lane(monkeypatch, _bad_body)
    with pytest.raises(ValueError, match="not a body this package names"):
        validate_serving_contract(payload)


def test_the_authority_check_still_comes_first(monkeypatch):
    """Without the patch above, an edited block is refused as NOT WHAT THIS
    BUILD LOADS -- pinned so the helper is never mistaken for a loosening."""
    payload = copy.deepcopy(load_serving_contract())
    payload["native_extensions"][-1]["lane"]["requires"] = {}
    with pytest.raises(ValueError, match="not what this build loads"):
        validate_serving_contract(payload)


def test_an_unpublished_lane_raises_rather_than_reading_as_unconstrained():
    with pytest.raises(ValueError, match="publishes no native extension"):
        extension_lane("tessera_no_such_lane")


# --------------------------------------------------------------------------
# the rate set a rung implies
# --------------------------------------------------------------------------

@pytest.mark.parametrize("q256", [256, 300, 384, 512, 750, 768, 1006, 1024, 1044, 1262, 1792])
def test_rate_set_is_the_schedules_own_distinct_rates(q256):
    """``rate_set`` must be column-count-free AND right, or the gate is guessing."""
    root = root_from_q256(q256)
    want = rate_set(root, cap=15)
    for columns in (256, 512, 1024, 2048, 4096):
        try:
            schedule = bresenham_rate_schedule(root, columns, cap=15)
        except Exception:
            continue
        assert tuple(sorted(set(schedule))) == tuple(sorted(want)), (q256, columns)


def test_an_integral_root_is_one_rate_and_a_fractional_root_is_two():
    assert rate_set(Fraction(4), cap=7) == (4,)
    assert rate_set(Fraction(1006, 256), cap=7) == (3, 4)


# --------------------------------------------------------------------------
# the plan-time refusal
# --------------------------------------------------------------------------

def _refuse(q256):
    recipe = wire_recipe(E4M3, q256)
    return refuse_unreachable_lane(
        LANE, grid="E4M3", q256=q256, rate_cap=body_rate_cap(recipe.body, E4M3),
        body=recipe.body.name, plane=recipe.scale_plane.name,
        window_bits=int(recipe.window_bits), target=f"probe@q{q256}")


@pytest.mark.parametrize("q256,offending", [(750, 3), (1006, 3), (1262, 5), (768, 3)])
def test_the_rungs_every_allocated_checkpoint_carries_are_refused_by_name(q256, offending):
    """The four rungs of the #104 table, and the offending rate is NAMED.

    A refusal that does not say which rate is out of range leaves the producer
    to guess a rung, which is what "either widen the kernel or re-plan" turns
    into without it.
    """
    with pytest.raises(ValueError) as exc:
        _refuse(q256)
    message = str(exc.value)
    assert f"[{offending}]" in message
    assert "column_rates" in message and str(list(kg.SUPPORTED_RATES)) in message


@pytest.mark.parametrize("q256,rates", [(256, (1,)), (384, (1, 2)), (512, (2,)), (1024, (4,))])
def test_the_rungs_inside_the_lane_are_accepted(q256, rates):
    assert _refuse(q256) == rates


def test_the_refusal_is_a_property_of_the_rung_not_of_the_shape():
    """No column count anywhere in the call: that is what lets it run first."""
    import inspect

    assert "columns" not in inspect.signature(refuse_unreachable_lane).parameters


def test_a_window_the_lanes_table_cannot_hold_is_refused():
    with pytest.raises(ValueError, match="window_bits 16"):
        refuse_unreachable_lane(LANE, grid="BF16", q256=1024, rate_cap=15,
                                body="WINDOW", plane="CHANNEL", window_bits=16,
                                target="probe")


def test_a_body_the_lane_does_not_read_is_refused():
    with pytest.raises(ValueError, match="WINDOW body"):
        refuse_unreachable_lane(LANE, grid="E2M1x2", q256=896, rate_cap=7,
                                body="TCQ", plane="LUT", window_bits=0, target="probe")


def test_lane_rate_report_is_the_value_both_sides_read():
    ok = lane_rate_report(LANE, (4, 4, 4))
    assert ok["reachable"] and ok["offending"] == []
    bad = lane_rate_report(LANE, (3, 4))
    assert not bad["reachable"] and bad["offending"] == [3]
    assert bad["supported"] == list(kg.SUPPORTED_RATES)


# --------------------------------------------------------------------------
# the exporter refuses BEFORE the encode
# --------------------------------------------------------------------------

def test_the_exporter_refuses_the_plan_before_it_reads_a_shape(tmp_path, monkeypatch):
    """``--require-lane`` on an unreachable rung must exit at argument time.

    Proven by making the encode itself explode: ``quantizable`` is the first
    thing ``main`` calls after the gates, and it is monkeypatched to raise.  A
    refusal that arrives after that call is not a refusal; it is a bill.
    """
    export = _exporter()

    def _never(*a, **k):
        raise AssertionError("the exporter read the checkpoint before refusing the plan")

    monkeypatch.setattr(export, "quantizable", _never)
    monkeypatch.setattr(
        "sys.argv",
        ["export_tessera_serving.py", str(tmp_path / "src"), str(tmp_path / "out"),
         "--grid", "E4M3", "--q256", "1006", "--require-lane", LANE])
    with pytest.raises(SystemExit) as exc:
        export.main()
    message = str(exc.value)
    assert "[3]" in message and LANE in message
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


def test_the_exporter_accepts_the_plan_at_a_rung_the_lane_reads(tmp_path, monkeypatch):
    """The same call at q256 1024 must get PAST the gate -- else the test above
    would pass on a gate that refuses everything."""
    export = _exporter()
    reached = []

    def _mark(*a, **k):
        reached.append(True)
        raise SystemExit("reached the checkpoint read")

    monkeypatch.setattr(export, "quantizable", _mark)
    # A real (empty) config.json rather than a patched ``Path.read_text``: the
    # gate itself reads the packaged contract through that same method.
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "config.json").write_text("{}")
    monkeypatch.setattr(
        "sys.argv",
        ["export_tessera_serving.py", str(tmp_path / "src"), str(tmp_path / "out"),
         "--grid", "E4M3", "--q256", "1024", "--require-lane", LANE])
    with pytest.raises(SystemExit):
        export.main()
    assert reached, "the q256=1024 plan was refused, so the gate is not rung-specific"


def test_require_lane_is_stamped_into_the_artifact():
    """The requirement must travel with the BYTES, not with a shell history."""
    source = (ROOT / "src/tessera/export_serving.py").read_text()
    assert '"requires_lanes": required_lanes,' in source


# --------------------------------------------------------------------------
# the CELL that named the lane: RETIRED with the dispatch it asserted about
# --------------------------------------------------------------------------
#
# WHAT STOOD HERE, AND WHY IT IS GONE.  Seven tests tied the ``lane_eligibility``
# cells that named ``tessera_window_gemv::gemv`` to the kernel's own constants:
# a positive one reading the shipped GEMV cells, and six refusals broken at each
# link of the chain cell -> ``lane.requires`` -> ``kernel_window_gemv``.  They
# were #111's answer, and they were right for as long as a cell named the lane.
#
# ``1b767a207`` left ``fp8_route.apply`` and ``bf16_route.apply`` making one
# launch each -- ``tessera::window_gemm_dense``/``native_window_gemm`` -- so no
# cell can name the lane any more, and contract v31 withdrew the eight that
# still did (tessera#538).  ``scheme.ROUTE_LAUNCHES`` carries no lane-bearing
# launch either, so the refusals above cannot be driven: their premise was a
# lane launch in the table, and reconstituting one would be testing a fixture
# rather than this build.  The assertion is retired with the dispatch it
# asserted about, the same disposition tessera#543 took.
#
# WHAT SURVIVES, AND WHERE.  The chain's lower links are the rest of this file
# and are untouched: the published predicate is still the kernel's own
# constants, the rung refusals still bite, and the exporter and preflight gates
# still run.  What a cell may say about a launch is now checked in
# ``tests/test_serving_contract.py`` --
# ``test_the_dense_launch_table_is_the_launch_apply_makes`` ties the table to
# the live ``apply``, and
# ``test_a_cell_naming_a_launch_the_build_cannot_make_is_refused`` drives the
# document refusal -- and the served records those cells were minted from are
# replayed against the quoted v30 cells in
# ``tests/test_census_cell_agreement.py``.
#
# This is the point in the file where a returning lane lands: give it cells and
# these seven come back with it.


# --------------------------------------------------------------------------
# scope: the BF16 family's own attested rung
# --------------------------------------------------------------------------

def test_the_bf16_familys_own_attested_rung_cannot_reach_the_lane():
    """Scope, recorded rather than fixed: ``TESSERA_BF16_K1``'s attested rung is
    q256 1792 -- root 7 exactly -- so its streamed GEMV lane is as unreachable
    as the FP8 one was.  Pinned so the day someone attests a reachable BF16
    rung, this test says so."""
    rates = rate_set(root_from_q256(1792), cap=15)
    assert rates == (7,)
    assert not lane_rate_report(LANE, rates)["reachable"]



# --------------------------------------------------------------------------
# the same question asked of the BYTES: tools/tessera_lane_preflight.py (#206)
# --------------------------------------------------------------------------
#
# THE DEFECT THIS HALF PINS.  The preflight parses every unit and then throws
# the parse away except its RATES, so a unit whose rates are inside the lane
# and whose window width, body or plane is not was published as
# ``units_readable``, ``reachable: true``, ``READABLE`` -- and the CLI exited
# 0 on an artifact that falls back on every module at load.  The producer-side
# checker (``refuse_unreachable_lane``, above) has always read all four
# published requirements, so the offline wire checker was strictly WEAKER than
# the plan checker it exists to double-check on bytes somebody else built.
#
# The fixtures are real committed wire, not a shape invented here
# (``tests/data/legacy``, written at master da2b371 and pinned byte for byte
# by ``tests/test_ladder_wire.py``).  ``e2m1-256-c1-lut-512c`` is the exact
# trap: rate 1, which the lane reads, over a TCQ body on a LUT plane with no
# window at all, none of which it reads.
#
# The second vacuity in the same verdict: a directory with no ``.wire_bytes``
# tensor read ``READABLE 0/0`` and exited 0.  Zero units is not a lane an
# artifact reaches; it is an artifact with no Tessera wire in it.

PREFLIGHT = ROOT / "tools" / "tessera_lane_preflight.py"
LEGACY_WIRE = ROOT / "tests" / "data" / "legacy"
#: Rate 1 -- inside the lane -- and nothing else about it is.
UNREADABLE_WIRE = LEGACY_WIRE / "e2m1-256-c1-lut-512c.tessera"
#: The wire this lane is for: rate 4, window body, channel plane, L=14.
READABLE_WIRE = LEGACY_WIRE / "e4m3-1024-window-channel-256c.tessera"


def _preflight():
    spec = importlib.util.spec_from_file_location("tessera_lane_preflight", PREFLIGHT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _facts(path):
    from tessera.serving.scheme import wire_facts_of_parsed
    from tessera.unit_artifact import parse_unit_artifact

    return wire_facts_of_parsed(parse_unit_artifact(path.read_bytes(), device="cpu"))


def _wire_checkpoint(directory, blobs):
    """A checkpoint directory holding one shard of ``{module: fused blob}``."""
    import torch
    from safetensors.torch import save_file

    from tessera.fused import pack_fused

    directory.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for module, blob in blobs.items():
        packed = pack_fused([("unit", 16, blob)])
        tensors[f"{module}.wire_bytes"] = torch.frombuffer(
            bytearray(packed), dtype=torch.uint8).clone()
    if not tensors:
        tensors["model.layers.0.mlp.down_proj.weight"] = torch.zeros(4, 4)
    save_file(tensors, str(directory / "model.safetensors"))
    return directory


def test_the_unreadable_fixture_is_one_whose_rates_alone_would_pass():
    """Anti-vacuity: the rate check -- all the tool used to do -- says readable."""
    facts = _facts(UNREADABLE_WIRE)
    assert lane_rate_report(LANE, facts["rates"])["reachable"], facts
    requires = lane_requirements(LANE)
    assert facts["window_bits"] not in requires["window_bits"]
    assert facts["body"] != requires["body"].upper()


def test_the_byte_side_predicate_refuses_what_the_plan_side_refuses():
    """One set of facts, both sides of the seam: the offline checker must not
    be weaker than the gate it double-checks."""
    from tessera.serving.scheme import lane_wire_report

    facts = _facts(UNREADABLE_WIRE)
    report = lane_wire_report(LANE, facts)
    assert not report["readable"]
    assert any("window_bits" in refusal for refusal in report["refusals"]), report
    with pytest.raises(ValueError):
        refuse_unreachable_lane(
            LANE, grid="E2M1", q256=256, rate_cap=7, body=facts["body"],
            plane=facts["plane"], window_bits=facts["window_bits"], target="probe")


def test_the_wire_the_lane_is_for_is_readable():
    """The positive control, off committed bytes rather than off a fixture dict."""
    from tessera.serving.scheme import lane_wire_report

    report = lane_wire_report(LANE, _facts(READABLE_WIRE))
    assert report["readable"], report


def test_every_published_requirement_is_decided_and_named():
    """Each one, flipped in turn: a checker that reads three of four is #206."""
    from tessera.serving.scheme import lane_wire_report

    facts = _facts(READABLE_WIRE)
    for field, value in (("window_bits", 12), ("body", "TCQ"), ("plane", "LUT"),
                         ("rates", (3, 4))):
        report = lane_wire_report(LANE, dict(facts, **{field: value}))
        assert not report["readable"], field
        assert any(field in refusal for refusal in report["refusals"]), (field, report)


def test_a_fact_the_unit_did_not_carry_is_refused_rather_than_skipped():
    from tessera.serving.scheme import lane_wire_report

    facts = _facts(READABLE_WIRE)
    facts.pop("window_bits")
    report = lane_wire_report(LANE, facts)
    assert not report["readable"]
    assert any("window_bits" in refusal for refusal in report["refusals"]), report


def test_a_published_requirement_this_reader_cannot_decide_is_refused(monkeypatch):
    """Pin the rule, not the roster: a requirement the contract grows and this
    reader has not learned must refuse, never pass as readable."""
    from tessera.serving import contract as contract_module
    from tessera.serving import scheme

    monkeypatch.setattr(
        contract_module, "lane_requirements",
        lambda lane, contract=None: {"column_rates": [4], "sparsity": "2:4"})
    with pytest.raises(ValueError, match="sparsity"):
        scheme.lane_wire_report(LANE, {"rates": (4,)})


def test_the_cli_refuses_a_checkpoint_the_lane_cannot_read(tmp_path, monkeypatch, capsys):
    tool = _preflight()
    path = _wire_checkpoint(tmp_path / "ckpt",
                            {"model.layers.0.mlp.down_proj": UNREADABLE_WIRE.read_bytes()})
    monkeypatch.setattr("sys.argv", ["tessera_lane_preflight.py", str(path), "--lane", LANE])
    assert tool.main() == 1
    out = capsys.readouterr().out
    assert "UNREACHABLE" in out and "window_bits" in out


def test_the_cli_reads_the_wire_the_lane_is_for(tmp_path, monkeypatch, capsys):
    """The positive control at the CLI, so the refusal above is not a gate that
    refuses everything."""
    tool = _preflight()
    path = _wire_checkpoint(tmp_path / "ckpt",
                            {"model.layers.0.mlp.down_proj": READABLE_WIRE.read_bytes()})
    monkeypatch.setattr("sys.argv", ["tessera_lane_preflight.py", str(path), "--lane", LANE])
    assert tool.main() == 0
    assert "READABLE" in capsys.readouterr().out


def test_the_cli_refuses_a_directory_with_no_tessera_wire(tmp_path, monkeypatch, capsys):
    """``READABLE 0/0`` on an ordinary safetensors directory is a vacuous pass."""
    tool = _preflight()
    path = _wire_checkpoint(tmp_path / "plain", {})
    monkeypatch.setattr("sys.argv", ["tessera_lane_preflight.py", str(path), "--lane", LANE])
    assert tool.main() == 1
    assert "READABLE" not in capsys.readouterr().out


def test_the_cli_reads_declared_lanes_off_the_manifest(tmp_path, monkeypatch):
    """#703 P1: main() read the manifest through an import only units_of()
    could see, so every checkpoint carrying a manifest died with NameError
    before any lane was checked. A manifest plus --manifest-lanes must reach
    the wire check (here: the empty directory's refusal), not the NameError."""
    tool = _preflight()
    path = tmp_path / "ckpt"
    path.mkdir()
    (path / "tessera_serving_manifest.json").write_text(json.dumps(
        {"requires_lanes": ["tessera_window_gemv"]}))
    monkeypatch.setattr("sys.argv",
                        ["tessera_lane_preflight.py", str(path), "--manifest-lanes"])
    with pytest.raises(SystemExit, match="no .safetensors shard here"):
        tool.main()


# --------------------------------------------------------------------------
# the decision core: ONE home for every requirement class (#264)
# --------------------------------------------------------------------------
#
# THE DEFECT THIS HALF PINS.  The published predicate named four conditions
# while ``kernel_window_gemv.prepare_from_parsed`` refuses nine on the same
# bytes -- RELEASE overrides, diagonals, rotation, a TP shard's start state
# and the grid's arity were conditions no gate outside the loader could see.
# A TP row shard (``slicing.slice_unit`` stamps ``initial_state``) read
# READABLE, exit 0, at preflight, and every module fell back at load: an
# experiment built to measure the lane measured the fallback, which is #104
# and #206 one condition class over.
#
# The fix is one DECISION CORE (``scheme.decide_lane_requirements``): the
# byte-time report, the plan-time gate, the loader and the bf16 route's gate
# all decide a unit through it, over the requirements the contract publishes,
# so the predicate and the loader cannot drift.  These tests drive the core
# over the full requirement set explicitly; the published block itself is
# pinned to the same set where the contract grows it.

#: The window-GEMV lane's full predicate, spelled explicitly HERE so the core
#: can be tested against it independently of what the packaged contract
#: publishes.  ``test_the_published_predicate_is_the_full_requirement_set``
#: ties the two once the contract carries it.
FULL_REQUIRES = {
    "column_rates": [1, 2, 4],
    "window_bits": [14],
    "body": "window",
    "plane": "channel",
    "release_overrides": False,
    "diagonals": False,
    "rotation": ["none"],
    "start_state": False,
    "grid_arities": [1],
}

#: Facts of a unit the lane reads, in ``wire_facts_of_parsed``'s vocabulary.
READABLE_FACTS = {
    "rates": (4,), "window_bits": 14, "body": "WINDOW", "plane": "CHANNEL",
    "release_overrides": 0, "diagonals": False, "rotation": "NONE",
    "start_state": False, "grid_arity": 1,
}


def test_routed_e2m1_lane_admits_whole_tp1_window_unit():
    from tessera.serving.ext import ROUTED_FUSED_E2M1_LANE_REQUIRES
    from tessera.serving.scheme import decide_lane_requirements

    facts = dict(READABLE_FACTS, plane="LUT", grid_arity=2, start_state=False,
                 structure="routed_moe")
    assert decide_lane_requirements(
        "native_routed_fused_window_e2m1", ROUTED_FUSED_E2M1_LANE_REQUIRES, facts) == []
    assert "start_state" not in ROUTED_FUSED_E2M1_LANE_REQUIRES


def _shard_reparse():
    """A REAL TP row shard of the readable fixture, reparsed from its own bytes.

    ``slicing.slice_unit`` stamps ``initial_state`` -- the issue's live case --
    and the facts must come off the shard's serialized wire, not off the
    in-memory slice, because the preflight reads bytes somebody else built.
    """
    import torch  # noqa: F401  (parse needs it; the file already imports kg)

    from tessera.slicing import slice_unit
    from tessera.trellis import ConvCode
    from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact

    parsed = parse_unit_artifact(READABLE_WIRE.read_bytes(), device="cpu")
    rows = int(parsed.manifest.geometry.rows)
    shard = slice_unit(parsed, rows=(rows // 2, rows))
    manifest = parsed.manifest
    _m, _r, blob = build_unit_artifact(
        shard, "rank1", parsed.forests, int(manifest.branch.root_q256),
        parsed.code or ConvCode(),
        superblock=int(manifest.geometry.superblock_columns),
        container=manifest.branch.container)
    return parse_unit_artifact(blob, device="cpu"), blob


def test_routed_e2m1_lane_refuses_a_row_shard_without_its_start_state():
    from tessera.serving.scheme import decide_lane_requirements, wire_facts_of_parsed
    from tessera.slicing import slice_unit
    from tessera.unit_artifact import parse_unit_artifact
    from tests import window_lut_reference

    lane = ext.ROUTED_FUSED_E2M1_MODULE_NAME
    requires = lane_requirements(lane)
    parsed = parse_unit_artifact(
        window_lut_reference.window_blob(896, rows=32, cols=256), device="cpu")
    facts = dict(wire_facts_of_parsed(parsed), structure="routed_moe")
    assert facts["start_state"] is False
    assert decide_lane_requirements(lane, requires, facts) == []
    parent = parsed.unit
    shard = slice_unit(parsed, rows=(16, 32))
    parent_states = kg.reference_states(parent.body_bits, parent.rates, parent.window_bits)
    zero_states = kg.reference_states(shard.body_bits[:1], shard.rates, shard.window_bits)
    assert (parent_states[8] != zero_states[0]).any()

    parsed.unit = shard
    facts = dict(wire_facts_of_parsed(parsed), structure="routed_moe")
    assert facts["start_state"] is True
    assert decide_lane_requirements(lane, requires, facts) == []

    shard.initial_state = None
    facts = dict(wire_facts_of_parsed(parsed), structure="routed_moe")
    assert decide_lane_requirements(lane, requires, facts) == [
        "start_state: The row shard needs a start state."]


def test_the_core_reads_a_readable_unit_as_readable():
    from tessera.serving.scheme import decide_lane_requirements

    assert decide_lane_requirements(LANE, FULL_REQUIRES, READABLE_FACTS) == []


@pytest.mark.parametrize("field,value,named", [
    ("start_state", True, "start state"),
    ("rotation", "R_IN_ONLY", "rotation R_IN_ONLY"),
    ("diagonals", True, "diagonals"),
    ("release_overrides", 3, "3 RELEASE override"),
    ("grid_arity", 2, "grid_arities"),
])
def test_the_core_refuses_each_new_class_by_name(field, value, named):
    from tessera.serving.scheme import decide_lane_requirements

    refusals = decide_lane_requirements(
        LANE, FULL_REQUIRES, dict(READABLE_FACTS, **{field: value}))
    assert refusals, field
    assert any(named in refusal for refusal in refusals), (field, refusals)


def test_the_core_refuses_an_absent_new_fact_rather_than_skipping_it():
    """Absent evidence is not a pass, for the new classes exactly as for the
    four #206 taught the byte-side reader."""
    from tessera.serving.scheme import decide_lane_requirements

    for field in ("release_overrides", "rotation", "grid_arity"):
        facts = dict(READABLE_FACTS)
        facts[field] = None
        refusals = decide_lane_requirements(LANE, FULL_REQUIRES, facts)
        assert any(field in refusal and "not read" in refusal
                   for refusal in refusals), (field, refusals)


def test_wire_facts_carry_the_five_new_classes_off_real_bytes():
    """The facts travel: a whole readable unit reads pass values for all five,
    and a REAL row shard's serialized bytes read ``start_state`` True."""
    facts = _facts(READABLE_WIRE)
    assert facts["release_overrides"] == 0
    assert facts["diagonals"] is False
    assert facts["rotation"] == "NONE"
    assert facts["start_state"] is False
    assert facts["grid_arity"] == 1

    from tessera.serving.scheme import wire_facts_of_parsed

    reparsed, _blob = _shard_reparse()
    shard_facts = wire_facts_of_parsed(reparsed)
    assert shard_facts["start_state"] is True
    assert shard_facts["rates"] == facts["rates"]


def test_the_plan_gate_takes_the_plan_facts_and_refuses_them(monkeypatch):
    """A plan that says it will rotate, carry diagonals or slice into shards
    is refused BY NAME at plan time -- and the defaults, which state the
    exporter's own pinned plan, still pass."""
    from tessera.serving import contract as contract_module

    monkeypatch.setattr(contract_module, "lane_requirements",
                        lambda lane, contract=None: dict(FULL_REQUIRES))
    ok = dict(grid="E4M3", q256=1024, rate_cap=15, body="WINDOW",
              plane="CHANNEL", window_bits=14, target="probe")
    assert refuse_unreachable_lane(LANE, **ok) == (4,)
    with pytest.raises(ValueError, match="rotation R_IN_ONLY"):
        refuse_unreachable_lane(LANE, **ok, rotation="R_IN_ONLY")
    with pytest.raises(ValueError, match="start state"):
        refuse_unreachable_lane(LANE, **ok, start_state=True)
    with pytest.raises(ValueError, match="diagonals"):
        refuse_unreachable_lane(LANE, **ok, diagonals=True)
    with pytest.raises(ValueError, match="RELEASE override"):
        refuse_unreachable_lane(LANE, **ok, release_overrides=7)
    with pytest.raises(ValueError, match="grid_arities"):
        refuse_unreachable_lane(LANE, **ok, grid_arity=2)


def test_the_published_predicate_is_the_full_requirement_set():
    """The contract publishes EVERY class the loader refuses -- the roster IS
    the decision here (#264, decided and delegated), so it is pinned: four
    conditions published against nine refused is the defect itself.

    The one loader clause deliberately NOT here is ``prepare_from_parsed``'s
    scalar-256-native grid check: an entry-point fact of the E4M3 table
    build, not a lane fact -- the same extension reads BF16 window wire
    through ``prepare_value_unit``, whose grid is scalar with 65536 codes,
    so publishing size/native would call wire unreadable that the lane
    serves.  ``grid_arities`` is the lane-wide part (one code per
    position)."""
    assert lane_requirements(LANE) == FULL_REQUIRES


def test_the_live_case_a_tp_row_shard_is_refused_at_preflight(tmp_path, monkeypatch, capsys):
    """#264's live failure, end to end off serialized bytes: a TP row shard
    (``slicing.slice_unit`` stamps ``initial_state``) must be UNREACHABLE at
    preflight, exit 1, with the start state named.

    PRE-FIX (b4e5231): ``lane tessera_window_gemv (requires {'column_rates':
    [1, 2, 4], 'window_bits': [14], 'body': 'window', 'plane': 'channel'}):
    READABLE -- 1/1 units readable`` and exit 0, while
    ``prepare_from_parsed`` refuses the same bytes by name -- so an
    experiment built to measure the lane measured the fallback."""
    _reparsed, blob = _shard_reparse()
    tool = _preflight()
    path = _wire_checkpoint(tmp_path / "shard", {"model.layers.0.mlp.down_proj": blob})
    monkeypatch.setattr("sys.argv", ["tessera_lane_preflight.py", str(path), "--lane", LANE])
    assert tool.main() == 1
    out = capsys.readouterr().out
    assert "UNREACHABLE" in out and "READABLE" not in out.replace("UNREACHABLE", "")
    assert "start_state" in out and "shard start state" in out


def _rotated_blob():
    """Real rotated wire: the readable recipe, R_IN_ONLY, off the encoder."""
    import torch

    from tessera.alphabet import E4M3_GRID
    from tessera.export import encode_linear_planes
    from tessera.manifest import RotationState

    torch.manual_seed(0)
    weight = torch.randn(32, 128) * 0.02
    exported, _unit, _forests = encode_linear_planes(
        weight, grid=E4M3_GRID, q256=1024, name="unit", verify=False,
        rotation=RotationState.R_IN_ONLY)
    return exported.blob


def test_a_rotated_unit_is_refused_at_preflight(tmp_path, monkeypatch, capsys):
    """A second missing class end to end: rotated wire at a readable rung was
    READABLE, exit 0, pre-fix (b4e5231) while the loader refuses 'the unit is
    rotated; not read here'."""
    tool = _preflight()
    path = _wire_checkpoint(tmp_path / "rotated",
                            {"model.layers.0.mlp.down_proj": _rotated_blob()})
    monkeypatch.setattr("sys.argv", ["tessera_lane_preflight.py", str(path), "--lane", LANE])
    assert tool.main() == 1
    out = capsys.readouterr().out
    assert "UNREACHABLE" in out and "rotation R_IN_ONLY" in out


def test_every_published_requirement_has_a_violating_case():
    """Rule 3 on the grown roster: derive the classes from the PUBLISHED
    block, flip one fact per class, and require a refusal naming it -- so a
    requirement added to the contract without a violating case here fails
    this test rather than passing vacuously."""
    from tessera.serving.scheme import lane_wire_report

    violate = {
        "column_rates": ("rates", (3, 4)),
        "window_bits": ("window_bits", 12),
        "body": ("body", "TCQ"),
        "plane": ("plane", "LUT"),
        "release_overrides": ("release_overrides", 2),
        "diagonals": ("diagonals", True),
        "start_state": ("start_state", True),
        "rotation": ("rotation", "R_IN_ONLY"),
        "grid_arities": ("grid_arity", 2),
    }
    published = lane_requirements(LANE)
    missing = sorted(set(published) - set(violate))
    assert not missing, f"published requirement(s) {missing} have no violating case here"
    facts = _facts(READABLE_WIRE)
    for name in published:
        fact, value = violate[name]
        report = lane_wire_report(LANE, dict(facts, **{fact: value}))
        assert not report["readable"], name
        assert any(name in refusal for refusal in report["refusals"]), (name, report)


def test_a_lane_predicate_with_an_unknown_rotation_state_is_refused(monkeypatch):
    def _bad_rotation(entry):
        entry["lane"]["requires"]["rotation"] = ["widdershins"]

    payload = _mutated_lane(monkeypatch, _bad_rotation)
    with pytest.raises(ValueError, match="rotation"):
        validate_serving_contract(payload)


def test_a_lane_predicate_with_a_non_boolean_carry_is_refused(monkeypatch):
    def _bad_start_state(entry):
        entry["lane"]["requires"]["start_state"] = "no"

    payload = _mutated_lane(monkeypatch, _bad_start_state)
    with pytest.raises(ValueError, match="start_state"):
        validate_serving_contract(payload)


def _violated_parse(name):
    """The readable fixture's REAL parse, one published class violated.

    The map is keyed by the requirement's published name, and the drift test
    below derives its roster from the contract, so a requirement added to
    the block without a violation here fails the test rather than passing
    vacuously.
    """
    import torch
    from types import SimpleNamespace

    from tessera.manifest import BodyKind, RotationState, ScalePlaneKind
    from tessera.unit_artifact import parse_unit_artifact

    parsed = parse_unit_artifact(READABLE_WIRE.read_bytes(), device="cpu")
    unit = parsed.unit
    if name == "column_rates":
        unit.rates = (3,) * len(tuple(unit.rates))
    elif name == "window_bits":
        unit.window_bits = 12
    elif name == "body":
        unit.body = BodyKind.TCQ
    elif name == "plane":
        unit.scale_plane = ScalePlaneKind.LUT
    elif name == "release_overrides":
        unit.release_index = torch.arange(2)
    elif name == "diagonals":
        unit.diagonals = object()
    elif name == "start_state":
        unit.initial_state = torch.zeros(256, dtype=torch.int64)
    elif name == "rotation":
        unit.rotation = RotationState.R_IN_ONLY
    elif name == "grid_arities":
        parsed.grid = SimpleNamespace(arity=2, native=None, size=256, name="probe")
    else:
        raise AssertionError(
            f"published requirement {name!r} has no violating parse here; "
            "teach _violated_parse to build one")
    return parsed


def test_the_loader_and_the_predicate_refuse_together_class_by_class():
    """THE DRIFT PIN (#264): for EVERY class the contract publishes, the
    loader (``prepare_from_parsed``) and the byte-side predicate
    (``lane_wire_report``) refuse the same parse, naming the same class --
    and the readable parse passes the predicate.  The roster is derived from
    the published block, so a grown requirement lands here by itself.

    The loader delegates to ``scheme.decide_lane_requirements`` over the
    same block, so this pins the delegation rather than restating nine
    conditions a third time."""
    from tessera.errors import GrammarError
    from tessera.kernel_window_gemv import lane_refusal_for_parsed, prepare_from_parsed
    from tessera.serving.scheme import lane_wire_report, wire_facts_of_parsed
    from tessera.unit_artifact import parse_unit_artifact

    readable = parse_unit_artifact(READABLE_WIRE.read_bytes(), device="cpu")
    assert lane_refusal_for_parsed(readable) is None

    for name in sorted(lane_requirements(LANE)):
        parsed = _violated_parse(name)
        report = lane_wire_report(LANE, wire_facts_of_parsed(parsed))
        assert not report["readable"], name
        assert any(name in refusal for refusal in report["refusals"]), (name, report)
        with pytest.raises(GrammarError) as exc:
            prepare_from_parsed(parsed)
        assert name in str(exc.value), (name, str(exc.value))


def test_the_bf16_gate_is_the_same_decision():
    """``bf16_route.gemv_refusal_for_unit`` was the third partial spelling
    (rates, window, start state; 'everything else is refused upstream').  It
    now delegates: a rotated parse -- a class the old spelling could not see
    -- is refused with the class named."""
    from tessera.serving.bf16_route import gemv_eligible_for_unit, gemv_refusal_for_unit
    from tessera.unit_artifact import parse_unit_artifact

    readable = parse_unit_artifact(READABLE_WIRE.read_bytes(), device="cpu")
    assert gemv_refusal_for_unit(readable) is None and gemv_eligible_for_unit(readable)
    rotated = _violated_parse("rotation")
    refusal = gemv_refusal_for_unit(rotated)
    assert refusal is not None and "rotation R_IN_ONLY" in refusal
    shard, _blob = _shard_reparse()
    refusal = gemv_refusal_for_unit(shard)
    assert refusal is not None and "start_state" in refusal


def test_on_the_device_the_loader_loads_what_the_predicate_calls_readable():
    """The agreement, on real bytes on a real device: the fixture the
    predicate calls READABLE prepares and decodes; the shard the predicate
    refuses raises the same class the report names."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device: the positive arm builds the extension")

    from tessera.errors import GrammarError
    from tessera.kernel_window_gemv import decode_fp8, prepare_from_parsed
    from tessera.serving.scheme import lane_wire_report, wire_facts_of_parsed
    from tessera.unit_artifact import parse_unit_artifact

    readable = parse_unit_artifact(READABLE_WIRE.read_bytes(), device="cpu")
    assert lane_wire_report(LANE, wire_facts_of_parsed(readable))["readable"]
    unit = prepare_from_parsed(readable)
    got, _scale = decode_fp8(unit)
    assert got.shape == (unit.rows, unit.cols)

    shard, _blob = _shard_reparse()
    report = lane_wire_report(LANE, wire_facts_of_parsed(shard))
    assert not report["readable"]
    with pytest.raises(GrammarError, match="start_state"):
        prepare_from_parsed(shard)


def test_the_plan_gate_refuses_a_requirement_it_has_not_learned(monkeypatch):
    """#206's rule, applied to the PLAN side too: the old gate silently skipped
    requirements it did not know, so a contract that grew one would have been
    quietly ignored where the plan is made."""
    from tessera.serving import contract as contract_module

    monkeypatch.setattr(contract_module, "lane_requirements",
                        lambda lane, contract=None: {"column_rates": [4], "sparsity": "2:4"})
    with pytest.raises(ValueError, match="sparsity"):
        refuse_unreachable_lane(LANE, grid="E4M3", q256=1024, rate_cap=15,
                                body="WINDOW", plane="CHANNEL", window_bits=14,
                                target="probe")


# --------------------------------------------------------------------------
# the structure-scoped rate set (tessera#694): a fused window lane may read
# every rate of the wire while its routed-expert launch reaches fewer on the
# target, and the contract says which, decided against the plan's structure.
# Contracts v45-v48 published 1..6 on the 16-bit libraries (their gate/up
# launch held three word stages of slots up to 12 words); since the 16-word
# slot runs at two word stages every lane's routed set is every rate, so the
# mechanism is exercised on that v45-v48 set (``_narrowed``).
# --------------------------------------------------------------------------

FUSED_LANE = ext.ROUTED_FUSED_E4M3_MODULE_NAME
#: The routed set the 16-bit lanes published at contracts v45-v48.
V48_ROUTED = [1, 2, 3, 4, 5, 6]


def _narrowed(requires):
    """``requires`` with the routed-expert set narrowed to ``V48_ROUTED``."""
    return dict(requires, column_rates_routed_moe=list(V48_ROUTED))


def _narrow_fused_lane(monkeypatch):
    """Serve every gate (``contract.lane_requirements``) the packaged contract
    with ``FUSED_LANE``'s routed set narrowed to ``V48_ROUTED``: the v48 lane."""
    from tessera.serving import contract as contract_module

    real = contract_module.lane_requirements

    def lane_requirements_v48(module_name_prefix, contract=None):
        requires = real(module_name_prefix, contract)
        return _narrowed(requires) if module_name_prefix == FUSED_LANE else requires
    monkeypatch.setattr(contract_module, "lane_requirements", lane_requirements_v48)
#: Facts of a rate-7 window unit in ``wire_facts_of_parsed``'s vocabulary,
#: without a structure -- the byte-time reader's view.
RATE7_FACTS = {
    "rates": (7,), "window_bits": 14, "body": "WINDOW", "plane": "CHANNEL",
    "release_overrides": 0, "diagonals": False, "rotation": "NONE",
    "start_state": False, "grid_arity": 1,
}


def test_the_fused_lanes_publish_the_routed_launchs_rates_inside_the_wires():
    """Every fused lane publishes ``column_rates_routed_moe`` inside
    ``column_rates``, equal to the build's own derivation for its library:
    since the 16-bit gate/up launch runs the 16-word slot at two word stages,
    the routed launches read every rate 1..8 on all three libraries.
    ``column_rates`` is the library's dense launch's set, which is the same
    1..8 on the E4M3 libraries and 1..14 on the value library (tessera#750
    item 4).  The validator refuses a copy that names a rate the lane does not
    read."""
    from tessera import routed_fused as rf

    for lane, library in ((ext.ROUTED_FUSED_E4M3_MODULE_NAME, "e4m3"),
                          (ext.ROUTED_FUSED_VALUE_MODULE_NAME, "value"),
                          (ext.ROUTED_FUSED_MMA_E4M3_MODULE_NAME, "e4m3mma")):
        requires = lane_requirements(lane)
        family = "value" if library == "value" else "e4m3"
        assert requires["column_rates_routed_moe"] == list(rf.routed_lane_rates(library)) == list(rf.RATES)
        assert set(requires["column_rates_routed_moe"]) <= set(requires["column_rates"])
        assert requires["column_rates"] == list(rf.dense_rates(family))
    assert lane_requirements(ext.ROUTED_FUSED_E4M3_MODULE_NAME) == ext.ROUTED_FUSED_LANE_REQUIRES
    assert "column_rates_routed_moe" in ext.LANE_REQUIREMENT_FIELDS
    assert "column_rates_routed_moe" not in lane_requirements(LANE)   # the GEMV lane has one launch shape


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.__setitem__("column_rates_routed_moe", [1, 2, 3, 4, 5, 9]),
     "column_rates_routed_moe names \\[9\\]"),
    (lambda r: r.__delitem__("column_rates"), "narrows column_rates"),
    (lambda r: r.__setitem__("column_rates_routed_moe", [5, 1]), "ascending"),
])
def test_the_validator_holds_the_routed_set_inside_the_wires(monkeypatch, mutate, match):
    """A routed set naming a rate the lane does not read, one published without
    the wire predicate it narrows, or one out of order is refused; the build's
    own copy is patched alongside so the authority check is not what fires."""
    payload = copy.deepcopy(load_serving_contract())
    entry = next(e for e in payload["native_extensions"] if e["module_name_prefix"] == FUSED_LANE)
    mutate(entry["lane"]["requires"])
    monkeypatch.setattr(ext, "NATIVE_EXTENSIONS", payload["native_extensions"])
    with pytest.raises(ValueError, match=match):
        validate_serving_contract(payload)


def test_the_core_decides_the_routed_set_against_the_structure():
    """On a lane whose routed set stops at rate 6 (``V48_ROUTED``), a routed
    stack at rate 7 is refused by the structure-scoped set and a dense unit at
    rate 7 is not; a caller that did not state the structure is refused by
    name (absent evidence is not a pass), and so is a structure this build
    does not serve.  Rates 4 and 5 (q256 1088's pair) pass either way.  The
    published lane reaches rate 7 on both structures."""
    from tessera.serving.scheme import decide_lane_requirements
    from tessera.structure import STRUCTURE_DENSE, STRUCTURE_ROUTED_MOE

    published = lane_requirements(FUSED_LANE)
    for structure in (STRUCTURE_ROUTED_MOE, STRUCTURE_DENSE):
        assert decide_lane_requirements(FUSED_LANE, published, dict(RATE7_FACTS, structure=structure)) == []
    requires = _narrowed(published)
    routed6 = dict(RATE7_FACTS, structure=STRUCTURE_ROUTED_MOE)
    refusals = decide_lane_requirements(FUSED_LANE, requires, routed6)
    assert len(refusals) == 1 and refusals[0].startswith("column_rates_routed_moe [7]"), refusals
    assert "routed-expert launch" in refusals[0] and "compact adapter" in refusals[0]
    assert decide_lane_requirements(FUSED_LANE, requires, dict(RATE7_FACTS, structure=STRUCTURE_DENSE)) == []
    unstated = decide_lane_requirements(FUSED_LANE, requires, RATE7_FACTS)
    assert len(unstated) == 1 and "structure was not read" in unstated[0] \
        and "column_rates_routed_moe" in unstated[0], unstated
    odd = decide_lane_requirements(FUSED_LANE, requires, dict(RATE7_FACTS, structure="shared_expert"))
    assert len(odd) == 1 and "'shared_expert' is not one this build serves" in odd[0], odd
    for structure in (STRUCTURE_ROUTED_MOE, STRUCTURE_DENSE):
        assert decide_lane_requirements(
            FUSED_LANE, requires, dict(RATE7_FACTS, rates=(4, 5), structure=structure)) == []
    # the rates fact is still required once the structure binds
    absent = decide_lane_requirements(FUSED_LANE, requires, dict(routed6, rates=()))
    assert any("rates was not read" in r and "column_rates_routed_moe" in r for r in absent), absent


def test_the_plan_gate_reads_the_structure_and_has_no_passing_default(monkeypatch):
    """``refuse_unreachable_lane`` on a fused lane whose routed set stops at
    rate 6 (``V48_ROUTED``): an expert stack at q256 1792 (rate 7) is refused
    with the launch named and the dense re-plan offered; the same rung as a
    dense structure passes; a plan that did not state its structure is refused
    by name; q256 1280 (rate 5) and 1088 (4/5) pass as a stack.  The published
    lane plans the rate-7 stack."""
    from tessera.structure import STRUCTURE_DENSE, STRUCTURE_ROUTED_MOE

    def plan(q256, **kw):
        recipe = wire_recipe(E4M3, q256)
        return refuse_unreachable_lane(
            FUSED_LANE, grid="E4M3", q256=q256, rate_cap=body_rate_cap(recipe.body, E4M3),
            body=recipe.body.name, plane=recipe.scale_plane.name,
            window_bits=int(recipe.window_bits), target=f"stack@q{q256}", **kw)

    assert plan(1792, structure=STRUCTURE_ROUTED_MOE) == (7,)
    assert plan(2048, structure=STRUCTURE_ROUTED_MOE) == (8,)
    assert plan(1920, structure=STRUCTURE_ROUTED_MOE) == (7, 8)
    _narrow_fused_lane(monkeypatch)
    with pytest.raises(ValueError) as caught:
        plan(1792, structure=STRUCTURE_ROUTED_MOE)
    message = str(caught.value)
    assert "column_rates_routed_moe [7]" in message and "compact adapter" in message
    assert "plan it as a dense structure" in message
    assert plan(1792, structure=STRUCTURE_DENSE) == (7,)
    with pytest.raises(ValueError, match="structure was not read"):
        plan(1792)
    assert plan(1280, structure=STRUCTURE_ROUTED_MOE) == (5,)
    assert plan(1088, structure=STRUCTURE_ROUTED_MOE) == (4, 5)
    # the GEMV lane publishes no structure-scoped requirement and reads none
    assert _refuse(1024) == (4,)


def test_the_byte_time_report_cannot_decide_the_routed_set():
    """``lane_wire_report`` over ``wire_facts_of_parsed`` carries no structure
    -- bytes do not say what a unit is served as -- so the fused lane's
    structure-scoped requirement is reported undecidable there, by name, and
    the report is not readable.  The truth, not a pass."""
    from tessera.serving.scheme import lane_wire_report

    report = lane_wire_report(FUSED_LANE, dict(RATE7_FACTS, rates=(4,)))
    assert not report["readable"]
    assert [r for r in report["refusals"] if "column_rates_routed_moe" in r and "structure was not read" in r]
    assert report["requirements"]["column_rates_routed_moe"] == list(range(1, 9))
