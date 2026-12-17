"""Check the byte-proof matrix against the wire grammar and encoder.

The grid checks catch missing rows such as BF16. The mutation checks keep
the real weight and Hessian slice sensitive to the CHANNEL refit (issue #39).
The tests also check plane coverage, shard decode, and routed export bytes.
"""
from __future__ import annotations

import importlib.util
import inspect
import os
import types
from functools import cache
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from _tied_vocab import CHOICES, CONFIG, CUDA_CONFIG, KEY, TWO_RUN, cpu_repack, source

from tessera import embedding_export

import tessera.encode
import tessera.export as export_module
import tessera.scale_channel
from tessera import encoder_identity
from tessera.alphabet import SERIALISABLE_GRIDS
from tessera.errors import GrammarError
from tessera.export import DEFAULT_LDLQ_SIGMA, encode_linear, wire_recipe
from tessera.manifest import BodyKind, ScalePlaneKind

HARNESS = Path(__file__).resolve().parents[1] / "experiments" / "audit_byte_baseline.py"

#: The hold whose removal the value matrix has to notice.  Quoted from the
#: source rather than reimplemented: ``_scale_channel_at`` compiles the real
#: module text, so a rewrite of this line fails the test loudly instead of
#: leaving a stale copy of it silently passing.
CHANNEL_HOLD = "valid = (A > 0) & (B > 0)"

#: The all-zero-group rule of ``encode._pack_scales`` (tessera#2841), quoted
#: from the source for the same reason.
ZERO_GROUP_RULE = "amax_group = amax_group.clamp_min(quiet).clamp_min(1e-30)"


@cache
def _load():
    """Load the audit once and restore the session's CUDA device selection."""
    prior = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        spec = importlib.util.spec_from_file_location("audit_byte_baseline", HARNESS)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if prior is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prior


@cache
def _trellis():
    from export_moe_write_support import _cpu_trellis_memo
    return _cpu_trellis_memo()


@pytest.fixture(autouse=True)
def _shared_trellis(monkeypatch):
    """Every encode still runs and verifies; equal CPU trellis inputs share one exact solve."""
    monkeypatch.setattr(*_trellis())


def test_the_encode_matrix_covers_every_serialisable_grid():
    module = _load()
    covered = {grid.name for _label, grid, _q, _r, _c in module._cases()}
    expected = {grid.name for grid in SERIALISABLE_GRIDS.values()}
    missing = expected - covered
    assert not missing, (
        f"{sorted(missing)} can be decoded by a reader but is never encoded by "
        f"the byte-proof matrix, so a change to its recipe constants moves real "
        f"bytes while the harness reports '0 changed'. Add a case to _cases()."
    )


def test_every_case_names_a_grid_a_reader_would_accept():
    """The converse: a case on a grid no reader accepts proves nothing."""
    module = _load()
    accepted = {grid.name for grid in SERIALISABLE_GRIDS.values()}
    for label, grid, _q, _r, _c in module._cases():
        assert grid.name in accepted, (
            f"case {label!r} encodes grid {grid.name}, which is not in "
            f"SERIALISABLE_GRIDS -- its digest is not a byte anyone can decode"
        )



def _scale_channel_at(hold: str) -> types.ModuleType:
    """A second ``tessera.scale_channel`` with the CHANNEL refit's hold rewritten.

    Compiled from the installed module's own text, not hand-copied: a copy of a
    fifty-line numerical function is a copy that drifts, and a drifted copy
    would keep passing while testing something else.  Replacing the exact
    ``CHANNEL_HOLD`` line also means a rewrite of that line breaks this test
    rather than silently turning the mutation into a no-op.
    """
    source = Path(tessera.scale_channel.__file__).read_text()
    assert source.count(CHANNEL_HOLD) == 1, (
        f"{CHANNEL_HOLD!r} appears {source.count(CHANNEL_HOLD)} times in "
        f"scale_channel.py; this test mutates that one line and needs to know "
        f"which one it is"
    )
    module = types.ModuleType("tessera._scale_channel_under_test")
    module.__file__ = tessera.scale_channel.__file__
    module.__package__ = "tessera"          # the file's relative imports need it
    exec(compile(source.replace(CHANNEL_HOLD, hold), module.__file__, "exec"),
         module.__dict__)
    return module


def _channel_value_case(module):
    """The cheapest value case on the CHANNEL plane -- what the mutation moves."""
    for case in module._value_cases():
        if wire_recipe(case.grid, case.q256).scale_plane is ScalePlaneKind.CHANNEL:
            if "ldlq" not in case.label:    # LDLQ's block loop costs ~3x
                return case
    raise AssertionError("no CHANNEL-plane value case to mutate")


def test_one_group_matches_an_explicit_ldl_block_on_the_captured_slice():
    audit = _load()
    payload = audit.load_value_slice()
    case = audit.ValueCase("one-group", audit.E4M3_GRID, 640, {}, cols=16)
    control = case._replace(source={"ldlq_block": 16})
    assert audit.encode_value_case(control, payload) == audit.encode_value_case(case, payload)


def test_the_value_matrix_catches_the_channel_refit_mutation(monkeypatch):
    """Remove the ``B > 0`` hold; a value digest must move.

    Three arms, and each one carries its own weight.  The **kept** arm is the
    real function.  The **copy** arm is the recompiled source unchanged, and it
    must reproduce the kept digest exactly -- that is what makes the third arm
    trustworthy, because a copy that does not reproduce the original is not
    testing the original.  The **mutant** arm removes the hold, and its digest
    must differ: without that, the corpus is back to proving shape arithmetic
    only.
    """
    module = _load()
    payload = module.load_value_slice()
    case = _channel_value_case(module)

    kept = module.encode_value_case(case, payload)

    copy = _scale_channel_at(CHANNEL_HOLD)
    # Single and batched refits both apply the hold in _land_refit.
    monkeypatch.setattr(tessera.scale_channel, "_land_refit", copy._land_refit)
    assert module.encode_value_case(case, payload) == kept, (
        "the recompiled copy of scale_channel does not reproduce the real "
        "function's bytes, so the mutation arm below proves nothing"
    )

    mutant = _scale_channel_at("valid = (A > 0)")
    monkeypatch.setattr(tessera.scale_channel, "_land_refit", mutant._land_refit)
    assert module.encode_value_case(case, payload) != kept, (
        f"value case {case.label!r} encodes the same bytes with and without the "
        f"CHANNEL refit's {CHANNEL_HOLD!r} hold, so the byte proof would report "
        f"'0 changed' for a change that collapses a row's scale to 2^-14. The "
        f"case has stopped reaching the condition -- check the slice, the rung "
        f"and DEFAULT_REFIT_OBJECTIVE, not this test"
    )


def test_channel_refuses_to_write_a_tiny_nonzero_tensor():
    with pytest.raises(GrammarError, match="CHANNEL global scale.*denominator"):
        encode_linear(torch.full((8, 64), 2.0 ** -80), grid=_load().BF16_GRID, q256=1024)


def test_the_value_matrix_catches_the_initial_reach_floor(monkeypatch):
    """Removing #87's upward landing must move a baseline digest.

    The condition is selected from the recipe-owning data: a CHANNEL value
    case whose activation source enables LDLQ.  The mutation disables only the
    one-ulp correction after the ordinary round-to-nearest landing.  If the
    digest holds, the byte audit no longer exercises the change it is meant to
    price.
    """
    module = _load()
    payload = module.load_value_slice()
    case = next(
        c for c in module._value_cases()
        if wire_recipe(c.grid, c.q256).scale_plane is ScalePlaneKind.CHANNEL
        and c.source.get("ldlq_sigma", DEFAULT_LDLQ_SIGMA) is not None
    )
    kept = module.encode_value_case(case, payload)

    def no_bump(stored, effective, _floor, _global_scale, where=None):
        return stored, effective

    monkeypatch.setattr(
        tessera.scale_channel, "_bump_below_floor", no_bump, raising=False
    )
    assert module.encode_value_case(case, payload) != kept, (
        f"value case {case.label!r} keeps the same bytes when the initial "
        "reach floor is landed to nearest, so the byte audit no longer "
        "covers issue #87's condition"
    )


def test_the_shape_matrix_alone_is_blind_to_that_mutation(monkeypatch):
    """The measurement behind issue #39, kept in the tree rather than in prose.

    This is not a property anyone wants to preserve -- it is the reason the
    value matrix exists.  Pinning it keeps the claim honest: if a later change
    makes the ``randn`` cases reach the hold after all, this test fails and the
    docstrings that say they cannot must be rewritten.
    """
    module = _load()
    label, grid, q256, rows, cols = next(
        c for c in module._cases() if c[0] == "e4m3-1024-256c")   # a CHANNEL case
    kept = module.encode_shape_case(label, grid, q256, rows, cols, "scale")

    mutant = _scale_channel_at("valid = (A > 0)")
    monkeypatch.setattr(tessera.scale_channel, "_land_refit", mutant._land_refit)
    assert module.encode_shape_case(label, grid, q256, rows, cols, "scale") == kept, (
        "a randn shape case now moves under the CHANNEL hold mutation. That is "
        "better coverage, not a regression -- but the harness docstring and "
        "issue #39 both say it cannot, so fix the prose"
    )


def test_the_value_matrix_encodes_every_window_source_and_rate_schedule():
    """Each non-default window source and rate schedule has a value case that ships different bytes.

    The sets come from the encoder (issue 3173), so a new source or schedule is
    a missing row here, not a silent one.  ``encode_linear`` verifies each blob
    against the encoder's reconstruction.  A Student-t case must move the bytes
    of its Gaussian twin, the Bresenham case those of its importance twin, and
    an auto case must equal one of its candidates.
    """
    from types import MappingProxyType

    from tessera.linear_encoding import RATE_SCHEDULES

    module = _load()
    payload = module.load_value_slice()
    default = tessera.encode.WINDOW_SOURCE_GAUSSIAN
    sources = {*tessera.encode._WINDOW_SOURCES, tessera.encode.WINDOW_SOURCE_AUTO_STUDENT_T5} - {default}
    schedules = set(RATE_SCHEDULES) - {RATE_SCHEDULES[0]}
    cases = [c for c in module._value_cases()
             if c.encode.get("window_source", default) != default or "rate_schedule" in c.encode]
    covered = {c.encode.get("window_source", default) for c in cases}
    assert sources <= covered, "a window source has no value case"
    assert any(s.startswith("student_t:") and float(s[10:]) != 5 for s in covered)
    assert any(s.startswith("auto:") and len(tessera.encode.window_source_candidates(s)) > 2 for s in covered)
    assert schedules <= {c.encode.get("rate_schedule") for c in cases}, "a rate schedule has no value case"
    for case in cases:
        twin = module.encode_value_case(case._replace(encode=MappingProxyType({})), payload)
        digest = module.encode_value_case(case, payload)
        source = case.encode.get("window_source")
        if source and tessera.encode.is_auto_window_source(source):
            assert digest in {
                module.encode_value_case(case._replace(encode=MappingProxyType({"window_source": choice})), payload)
                for choice in tessera.encode.window_source_candidates(source)
            }, case.label
        else:
            assert digest != twin, case.label
        if source is not None:
            assert wire_recipe(case.grid, case.q256).scale_plane is ScalePlaneKind.CHANNEL, case.label
        else:
            assert (case.q256 * case.grid.arity) % 256 and case.source.get(
                "ldlq_sigma", DEFAULT_LDLQ_SIGMA) is not None, case.label


def test_the_value_matrix_reaches_every_condition_the_shape_matrix_cannot():
    """The cheap leg: the arms are still in the list, without encoding anything.

    Each entry is a condition the shape matrix leaves unreachable, and each was
    unreachable when the CHANNEL fixes were proved against ``0 changed of 36``.
    A case removed from ``_value_cases`` fails here in a second, rather than
    fifteen minutes later in the mutation test.
    """
    module = _load()
    cases = module._value_cases()
    planes = {c.label: wire_recipe(c.grid, c.q256).scale_plane for c in cases}

    channel_grids = {
        c.grid.name for c in cases if planes[c.label] is ScalePlaneKind.CHANNEL
    }
    # Both grids whose shipping recipe is the CHANNEL plane, so a digest that
    # moves on one and not the other says which half changed.
    assert {"E4M3", "BF16"} <= channel_grids, (
        f"the CHANNEL plane is encoded on {sorted(channel_grids)}; the exact "
        f"full-H refit is that plane's shipping objective and every grid that "
        f"ships it needs a case"
    )
    assert any(planes[c.label] is ScalePlaneKind.LUT for c in cases), (
        "no value case on the LUT plane -- its metric refit is a different "
        "function than CHANNEL's and takes a 1-D metric, not the full H"
    )
    # ``.get(..., DEFAULT_LDLQ_SIGMA)``: a case that names no ``ldlq_sigma`` is
    # taking the exporter's default, which is the arm worth having.  Reading the
    # constant rather than the literal keeps this honest if the default moves to
    # ``None`` -- then no case runs LDLQ and this must fail, not pass on a key
    # that happens to be absent.
    assert any(c.source.get("ldlq_sigma", DEFAULT_LDLQ_SIGMA) is not None
               for c in cases), (
        "no value case runs LDLQ, so a change to block_ldl or to the block "
        "schedule moves real exported bytes and this harness reports 0 changed"
    )
    assert any(
        c.source.get("ldlq_sigma", DEFAULT_LDLQ_SIGMA) is not None
        and (c.q256 * c.grid.arity) % 256 != 0
        for c in cases
    ), (
        "no calibrated fractional-rung value case runs LDLQ, so a change to "
        "2D Kronecker-Fisher H[j,j] * sum_i hout_diag[i] * W[i,j]^2 fractional "
        "column placement moves real exported bytes and this harness reports 0 changed"
    )
    assert any(c.source.get("refit_reach_floor") for c in cases), (
        "no value case sets refit_reach_floor, so the refit caller of "
        "land_at_least is uncovered"
    )
    assert any(c.encode.get("completion") for c in cases), (
        "no value case spends the completion axis, so the completion argmin "
        "has one descendant and cannot choose wrongly"
    )
    # tessera#2909: the output Fisher row weight moves only decisions rows
    # share, so it needs a case on each: every scale plane the matrix
    # encodes on, both bodies, and the LUT plane's plain refit as well as
    # its metric one.  Pre-fix: ``AttributeError: 'ValueCase' object has no
    # attribute 'hout'``.
    hout = [c for c in cases if c.hout]
    plain_lut = [c for c in hout if planes[c.label] is ScalePlaneKind.LUT
                 and c.source.get("refit_objective") == "plain"]
    assert {planes[c.label] for c in hout} == set(planes.values()), (
        "a scale plane the value matrix encodes has no hout_diag case")
    assert {wire_recipe(c.grid, c.q256).body for c in hout} == set(BodyKind), (
        "a trellis body has no hout_diag case")
    assert plain_lut and len(plain_lut) < len(
        [c for c in hout if planes[c.label] is ScalePlaneKind.LUT]), (
        "the LUT plane's plain and metric refits each need a hout_diag case")


def test_the_value_slice_refuses_rather_than_skipping(monkeypatch, tmp_path):
    """A missing fixture stops the run; it never shrinks the corpus quietly."""
    module = _load()
    monkeypatch.setattr(module, "VALUE_SLICE", tmp_path / "absent.pt")
    with pytest.raises(FileNotFoundError, match="make_audit_value_slice"):
        module.load_value_slice()



# ------------------------------------------------------------ plane coverage
#
# The third hole, and it is the first one again in another coordinate: the
# matrix covered every *grid*, but only the planes ``wire_recipe`` selects and
# only on whole units.  Three of the ten planes a reader will read were written
# by no row at all -- SCALE_BASE, DIAG_SU and INITIAL_STATE -- so a change to
# the S6b base packing, to ``diagonals.fit_diagonals``, or to anything schema
# minor 4 added for shards moved real bytes while the harness reported
# "0 changed" (issue #143).  Both guards derive their expected set from the
# module that owns it, so the next plane is noisy rather than silent.


def _effective_scale_plane(grid, q256, overrides):
    """The plane a case actually encodes on: its override, else its recipe."""
    from tessera.export import tcq_cap_q256

    if q256 is None:                      # the release rows spell the cap this way
        q256 = tcq_cap_q256(grid)
    override = overrides.get("scale_plane")
    # ``is None``, never ``or``: ``ScalePlaneKind.S6B`` is 0, and an ``or``
    # here would silently fall through to the recipe for the one plane this
    # guard exists to catch.
    return wire_recipe(grid, q256).scale_plane if override is None else override


def test_the_matrix_encodes_every_scale_plane_a_reader_accepts():
    """The grid guard's sibling on the other axis of the same blind spot.

    ``unit_codec._read_scale_planes`` dispatches on ``ScalePlaneKind``, so
    every member of that enum is a plane some artifact can carry and some
    reader will decode -- whether or not ``wire_recipe`` ever selects it.  S6b
    is exactly that case: ``encode_linear_planes(scale_plane=...)`` is a
    caller-facing override, ``_read_scale_planes`` accepts what it writes, and
    no row encoded one.
    """
    module = _load()
    covered = {
        _effective_scale_plane(grid, q256, {})
        for _label, grid, q256, _r, _c in module._cases()
    }
    covered |= {
        _effective_scale_plane(case.grid, case.q256, {})
        for case in module._value_cases()
    }
    covered |= {
        _effective_scale_plane(grid, q256, {})
        for _label, grid, q256, _r, _c, _rel, _cut in module._release_cases()
    }
    covered |= {
        _effective_scale_plane(case.grid, case.q256, case.encode)
        for case in module._layout_cases()
    }
    missing = set(ScalePlaneKind) - covered
    assert not missing, (
        f"{sorted(p.name for p in missing)} is a scale plane a reader decodes "
        f"-- _read_scale_planes dispatches on ScalePlaneKind -- and no case in "
        f"the byte-proof matrix encodes it, so a change to its packing or its "
        f"refit moves real bytes while the harness reports '0 changed'."
    )


@pytest.fixture(scope="module")
def layout_blobs():
    """Every layout case, encoded once for the two tests that read them."""
    module = _load()
    return module, {
        case.label: module.encode_layout_case(case)
        for case in module._layout_cases()
    }


def test_the_layout_matrix_writes_every_plane_the_others_cannot(layout_blobs):
    """Every ``PlaneKind`` on the wire is non-empty in some row's real bytes.

    The expected set is ``planes.SHARD_PLANE_ORDER`` -- the full wire order,
    the one with INITIAL_STATE in it -- read off the module that owns the order
    rather than restated here, so a plane a future schema minor adds fails this
    until a row writes it.

    Two planes are subtracted, and neither is a free pass: RELEASE belongs to
    the release matrix and COMPLETION to the value matrix's completion arm, and
    the subtraction is *conditional on those rows still existing*, asserted
    first.  Everything else the layout rows must write themselves.

    Occupancy is measured, not declared: ``written_planes`` reads each
    artifact's own ``plane_order`` against its terminal's ``plane_elements``,
    which is the pair every reader indexes.
    """
    module, blobs = layout_blobs
    from tessera.planes import PlaneKind, SHARD_PLANE_ORDER

    assert any(rel for *_head, rel, _cut in module._release_cases()), (
        "no release row releases a position, so the RELEASE plane is written "
        "by nothing and this test may not subtract it"
    )
    assert any(case.encode.get("completion") for case in module._value_cases()), (
        "no value case spends the completion axis, so the COMPLETION plane is "
        "written by nothing and this test may not subtract it"
    )
    elsewhere = {PlaneKind.RELEASE, PlaneKind.COMPLETION}

    written = {}                                   # plane -> the row that wrote it
    for label, parts in blobs.items():
        for key, payload in parts.items():
            if key == "state":                     # a raw tensor, not an artifact
                continue
            for kind in module.written_planes(payload):
                written.setdefault(kind, f"{label}/{key}")

    missing = [k for k in SHARD_PLANE_ORDER if k not in written and k not in elsewhere]
    assert not missing, (
        f"{[k.name for k in missing]} is written by no row of the byte-proof "
        f"matrix, so a change to how it is built or packed moves real bytes "
        f"and the harness reports '0 changed'. Written here: "
        f"{ {k.name: v for k, v in sorted(written.items())} }"
    )


def test_a_shard_row_decodes_to_its_parent_sliced(layout_blobs):
    """The served half of the shard rows: the bytes mean the parent's window.

    A digest proves a shard's bytes are stable, not that they are *right*.
    This is the claim schema minor 4 exists to make -- a rank's shard decodes
    bit for bit to its window of the artifact the exporter wrote -- and here it
    runs on CPU.  ``tests/test_slice_unit.py`` makes the same claim under
    ``skipif(not torch.cuda.is_available(), reason="the encoder is a CUDA
    path")`` (``:161-163``), and the encoder is not a CUDA path: this harness
    and ``encoder_identity``'s CPU-by-construction fixtures both encode with no
    device at all.
    """
    import torch
    from tessera.unit_artifact import read_unit_artifact

    module, blobs = layout_blobs
    cuts = {case.label: case.cut for case in module._layout_cases() if case.cut}
    assert cuts, "no layout case cuts a shard, so INITIAL_STATE is unwritten"
    for label, (rows, cols) in cuts.items():
        parts = blobs[label]
        whole = read_unit_artifact(parts["parent"])
        shard = read_unit_artifact(parts["bytes"])
        assert torch.equal(shard, whole[rows[0]:rows[1], cols[0]:cols[1]]), (
            f"layout row {label!r} decodes to something other than its parent's "
            f"rows {rows} x columns {cols}: its bytes are stable and wrong, "
            f"which is what a digest alone cannot tell you"
        )


def test_rank_span_rows_build_the_shard_the_cutter_writes():
    """Priced == written == served across ranks (tessera#2912).

    Every rank-span row's ``shard`` -- the unit a rank builds from the bytes
    ``tp_byte_slices`` names, written -- is the shard ``slice_unit`` writes
    from the whole blob, byte for byte.  The rows reach both axes, every world
    in ``RANK_SPAN_WORLDS`` and both bodies, read off ``BodyKind``.
    """
    from tessera.manifest import BodyKind
    from tessera.slicing import slice_unit
    from tessera.trellis import ConvCode
    from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact

    module = _load()
    reached, bodies = set(), set()
    for case in module._rank_span_cases():
        parts = module.encode_rank_span_case(case)
        parsed = parse_unit_artifact(parts["parent"])
        rows, cols = parsed.manifest.geometry.rows, parsed.manifest.geometry.columns
        for key, payload in parts.items():
            if not key.endswith("/shard") or isinstance(payload, str):
                continue
            axis, world, rank = key.split("/")[:3]
            tp, rank = int(world[2:]), int(rank[4:])
            extent = (rows if axis == "row" else cols) // tp
            cut = (rank * extent, (rank + 1) * extent)
            shard = slice_unit(parsed, **({"rows": cut} if axis == "row" else {"cols": cut}))
            want = build_unit_artifact(shard, f"{case.label}.{key[:-len('/shard')]}", parsed.forests,
                                       case.q256 * case.grid.arity, parsed.code or ConvCode(),
                                       fixture_id=None)[2]
            assert payload == want, f"{case.label} {key}: the rank built a different shard"
            reached.add((axis, tp))
            bodies.add(parsed.manifest.body)
    assert reached == {(axis, tp) for axis in ("row", "column") for tp in module.RANK_SPAN_WORLDS}
    assert bodies == set(BodyKind)


def test_shared_alphabet_rows_save_the_table_and_serve_the_same_weights_at_every_cut():
    """Priced == written == served for schema minor 9 (tessera#2934).

    One row per routed family (``dispatch_spec.MOE_BUILDERS``), each a WINDOW
    unit at its served recipe, written whole (``v1``) and with its table
    shared (``v2``).  ``v2`` saves exactly the table less the bytes its
    manifest grows by, restores ``v1`` byte for byte, and decodes bit-exact;
    at every rank of both axes, on an even and an odd world, the shard a rank
    builds from ``v2``'s spans and the one table is the shard ``slice_unit``
    cuts from ``v2`` and decodes to that rank's window of ``v1``'s weights.
    """
    import hashlib
    import struct

    from tessera.fused import pack_fused
    from tessera.serving.scheme import parse_compact_blob_for_scheme, parse_tessera_blob_for_scheme
    from tessera.manifest import BodyKind
    from tessera.serving.dispatch_spec import MOE_BUILDERS
    from tessera.serving_plan import family_for
    from tessera.shared_alphabet import hydrate_shared_alphabet
    from tessera.slicing import slice_unit
    from tessera.trellis import ConvCode
    from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact, read_unit_artifact
    from tessera.unit_codec import window_table_bytes

    module = _load()
    cases = module._shared_alphabet_cases()
    assert {family_for(case.grid) for case in cases} == set(MOE_BUILDERS)
    assert {tp % 2 for tp in module.SHARED_ALPHABET_WORLDS} == {0, 1}
    for case in cases:
        parts = module.encode_shared_alphabet_case(case)
        v1, v2, table = parts["v1"], parts["v2"], parts["table"]
        tables = {hashlib.sha256(table).hexdigest(): table}
        growth = struct.unpack_from("<I", v2, 16)[0] - struct.unpack_from("<I", v1, 16)[0]
        assert len(v1) - len(v2) == len(table) - growth and 0 < growth < len(table), case.label
        assert hydrate_shared_alphabet(v2, tables, window_table_bytes) == v1, case.label
        whole = read_unit_artifact(v1)
        assert torch.equal(read_unit_artifact(v2, shared_tables=tables), whole), case.label
        shared = parse_unit_artifact(v2, shared_tables=tables)
        assert shared.manifest.body is BodyKind.WINDOW
        rows, cols = shared.manifest.geometry.rows, shared.manifest.geometry.columns
        for structure, role in (("dense", "down_proj"), ("embedding_gather", "embed_tokens")):
            blob = pack_fused([(role, rows, v2)])
            scheme = dict(structure=structure, family=family_for(case.grid), grid=case.grid.name,
                          body="WINDOW", plane=shared.manifest.scale_plane.kind.name, q256=case.q256,
                          rows=rows, columns=cols, roles=[[role, rows]], wire_bytes=len(blob))
            for reader in (parse_compact_blob_for_scheme, parse_tessera_blob_for_scheme):
                (name, parsed), = reader(blob, scheme, role, device="cpu", shared_tables=tables)
                assert name == role and getattr(parsed, "metadata", parsed).manifest == shared.manifest
        reached = set()
        for key, payload in parts.items():
            if not key.endswith("/shard"):
                continue
            assert not isinstance(payload, str), f"{case.label} {key}: {payload}"
            axis, world, rank = key.split("/")[:3]
            tp, rank = int(world[2:]), int(rank[4:])
            extent = (rows if axis == "row" else cols) // tp
            cut = (rank * extent, (rank + 1) * extent)
            want = build_unit_artifact(
                slice_unit(shared, **({"rows": cut} if axis == "row" else {"cols": cut})),
                f"{case.label}.{key[:-len('/shard')]}", shared.forests,
                case.q256 * case.grid.arity, shared.code or ConvCode(), fixture_id=None)[2]
            assert payload == want, f"{case.label} {key}: the rank built a different shard"
            window = whole[cut[0]:cut[1]] if axis == "row" else whole[:, cut[0]:cut[1]]
            assert torch.equal(read_unit_artifact(payload), window), f"{case.label} {key}"
            reached.add((axis, tp))
        assert reached == {(axis, tp) for axis in ("row", "column")
                           for tp in module.SHARED_ALPHABET_WORLDS}, case.label


def test_minor10_identity_shared_spans_and_native_scales():
    """Check each K32 nibble against its source word and charge it once."""
    from tessera.compact_prep import prepare_window_lut_compact
    from tessera.container import parse
    from tessera.footprint import account_terminal
    from tessera.shared_alphabet import strip_shared_alphabet
    from tessera.tp_assemble import assemble_rank_unit_from_spans
    from tessera.tp_byte_slices import plan_tp_byte_slices
    from tessera.unit_artifact import build_unit_artifact
    from tessera.unit_codec import parse_compact_wire

    packed = torch.arange(512).to(torch.uint8).view(8, 64)
    scales = (torch.arange(32) % 12 + 116).to(torch.uint8).view(8, 4)
    blob = export_module.repack_mxfp4(packed, scales)
    shared, key, table = strip_shared_alphabet(blob)
    art = parse(shared)
    price = account_terminal(art.manifest, art.terminal, art.side_bytes, len(art.plane_region))
    assert price.recomputed_bytes == packed.numel() + scales.numel() // 2
    assert price.wire_bpp * 8 * 128 == 8 * len(shared)
    assert len(blob) - parse(blob).side_bytes == price.recomputed_bytes + len(table)
    wire = parse_compact_wire(shared, device="cpu", shared_tables={key: table})
    compact = prepare_window_lut_compact(wire, device="cpu")
    assert compact.half == 32 and compact.scale_plane.nbytes == scales.numel() // 2
    pairs = compact.scale_plane.view(4, 4).T
    slots = torch.stack((pairs >> 4, pairs & 15), 1).flatten(0, 1)
    decoded = compact.scale_lut[slots.long()].view(torch.float8_e4m3fn).float() * compact.global_scale
    assert torch.equal(decoded, torch.exp2(scales.float() - 127))
    for axis, dim in (("row", 0), ("column", 1)):
        for rank in range(2):
            cut = dict(axis=axis, tp_size=2, tp_rank=rank)
            spans = plan_tp_byte_slices(shared, **cut)
            assert all(s.plane != "alphabet" for s in spans)
            fetched = {s: shared[s.offset_bytes:s.offset_bytes + s.length_bytes] for s in spans}
            part = assemble_rank_unit_from_spans(shared, fetched, shared_tables={key: table}, **cut)
            _, _, shard = build_unit_artifact(part.unit, "rank", part.grid, 2048, fixture_id=None)
            got, words = export_module.unpack_mxfp4(shard)
            assert torch.equal(got, packed.chunk(2, dim)[rank])
            assert torch.equal(words, scales.chunk(2, dim)[rank])


def _pack_scales_at(real, rule: str):
    """``real`` (``encode._pack_scales``) recompiled from its own text with the rule rewritten."""
    source = inspect.getsource(real)
    assert source.count(ZERO_GROUP_RULE) == 1, (
        f"{ZERO_GROUP_RULE!r} appears {source.count(ZERO_GROUP_RULE)} times in "
        f"encode._pack_scales; this test rewrites that one line"
    )
    scope = dict(vars(tessera.encode))
    exec(source.replace(ZERO_GROUP_RULE, rule), scope)
    return scope["_pack_scales"]


def test_an_s6b_layout_row_catches_the_all_zero_group_rule(monkeypatch, layout_blobs):
    """Remove the all-zero-group rule of tessera#2841; an S6b row must move.

    The **kept** arm is the fixture's bytes.  The **mutant** arm gives an
    all-zero group its own ``1e-30`` amax again.  That moves the bytes, or
    refuses the encode, only for a row that holds an all-zero group beside a
    nonzero one, so this arm also proves that the row's weights hold one
    (tessera#2857).  The **copy** arm is the unchanged text, and it must
    reproduce the kept bytes, or the mutant arm tests another function.
    """
    module, blobs = layout_blobs
    real = tessera.encode._pack_scales      # read before an arm replaces it

    def encode_at(rule, case):
        monkeypatch.setattr(tessera.encode, "_pack_scales", _pack_scales_at(real, rule))
        try:
            return module.encode_layout_case(case)
        except GrammarError as refusal:
            return refusal

    s6b = [case for case in module._layout_cases()
           if case.encode.get("scale_plane") is ScalePlaneKind.S6B]
    caught = [case for case in s6b
              if encode_at("amax_group = amax_group.clamp_min(1e-30)", case) != blobs[case.label]]
    assert caught, (
        f"S6b layout rows {[case.label for case in s6b]} keep their bytes without "
        f"the all-zero-group rule {ZERO_GROUP_RULE!r}: no row holds an all-zero "
        f"32-weight group, so a change to that rule moves real bytes and the "
        f"harness reports '0 changed'"
    )
    assert encode_at(ZERO_GROUP_RULE, caught[0]) == blobs[caught[0].label], (
        "the recompiled copy of encode._pack_scales does not reproduce the real "
        "function's bytes, so the mutant arm above proves nothing"
    )


def test_resident_matrix_reaches_piece_major_and_pins_wire_and_bijection():
    module = _load()
    # A new resident layout cannot be proved by encoder-only digests.
    result = module.resident_hashes()
    assert result['r4-two-tiles/serialized_legacy'] == result['r4-two-tiles/serialized_piece_major']
    assert result['r4-two-tiles/original_words'] == result['r4-two-tiles/restored_words']
    assert result['r4-two-tiles/piece_major_words'] != result['r4-two-tiles/original_words']


def test_resident_fragment_matrix_preserves_served_bytes():
    module = _load()
    result = module.fragment_hashes()
    for group in ("gate_up", "down"):
        label = f"fragment-a4-{group}"
        assert result[label + "/rdna_a4_seed_tiles"] == 1
        assert result[label + "/rdna_a4_resident_bytes"] == result[label + "/rdna_a4_priced_bytes"]
        assert result[label + "/rdna_a4_decode"] == result[label + "/reference"]
        assert result[label + "/rdna_a4_restored_body"] == result[label + "/body"]
        for rate in module.FRAGMENT_RATES:
            label = f"fragment-{group}-r{rate}"
            assert result[label + "/decode"] == result[label + "/reference"]
            assert result[label + "/body"] == result[label + "/restored_body"]
            assert result[label + "/sm121_resident_bytes"] == result[label + "/sm121_priced_bytes"]
            assert result[label + "/sm86_resident_bytes"] == result[label + "/sm86_priced_bytes"]
            assert set(result[label + "/history_strides"]) == {rate * module.history_lanes(rate)}
            assert result[label + "/rdna_resident_bytes"] == result[label + "/rdna_priced_bytes"]
            assert result[label + "/rdna_decode"] == result[label + "/reference"]
            assert result[label + "/rdna_restored_body"] == result[label + "/body"]
        label = f"fragment-bf16-{group}"
        assert result[label + "/resident_bytes"] == result[label + "/priced_bytes"]
        assert result[label + "/decode"] == result[label + "/reference"]
        assert result[label + "/restored_body"] == result[label + "/body"]


def test_rdna_routed_stacks_hold_each_table_once_at_the_exporters_price():
    """Real encoded units: one shared table, or two when one down wire's table differs by one
    bit, and the bytes held are the bytes the exporter prices over its own table keys."""
    result = _load().rdna_routed_table_hashes()
    bank = "rdna-routed-e2m1-indexed/"
    assert result[bank + "w2_reads_w13"] and result[bank + "tables"] == [[2, 1, 1 << 14]] * 2
    assert result[bank + "indices"] == [[0, 1, 0], [1, 0, 1]]
    assert result[bank + "resident_bytes"] == result[bank + "priced_bytes"]
    for family in ("value", "e4m3", "e2m1"):
        shared, one_bit = (f"rdna-routed-{family}-{condition}/" for condition in ("shared", "one_bit"))
        for label in (shared, one_bit):
            assert result[label + "resident_bytes"] == result[label + "priced_bytes"]
        assert result[shared + "tables"] == [[1, 1, 1 << 14]] * 2 and result[shared + "w2_reads_w13"]
        assert result[one_bit + "tables"] == [[1, 1, 1 << 14], [2, 1, 1 << 14]]
        assert not result[one_bit + "w2_reads_w13"]
        assert result[one_bit + "resident_bytes"] - result[shared + "resident_bytes"] == (
            2 if family == "value" else 1) * 2 * (1 << 14)
        # Each down unit is read from a serialized wire: one wire twice, or two wires.
        assert len(set(result[shared + "down_wires"])) == 1 and len(set(result[one_bit + "down_wires"])) == 2


def test_the_batch_matrix_joins_the_exporter_shape():
    """Each batch row hashes the ordered blobs from one joined exporter call."""
    from collections.abc import Mapping, Sequence
    from hashlib import sha256

    module = _load()
    real = export_module.encode_linears_planes
    calls, returned, tables = [], [], []

    def spy(weights, **kwargs):
        if encoder_identity.building():
            return real(weights, **kwargs)
        size = len(weights)
        per_unit = kwargs.get("per_unit")
        mapped = (isinstance(per_unit, Sequence) and len(per_unit) == size
                  and all(isinstance(item, Mapping) for item in per_unit))
        has_ldl = mapped and any(item.get("ldl") is not None for item in per_unit)
        refits = kwargs.get("scale_refit", export_module.DEFAULT_SCALE_REFIT)
        calls.append((kwargs.get("grid"), kwargs.get("q256"), size, mapped, has_ldl, refits))
        encoded = real(weights, **kwargs)
        if kwargs.get("window_source") == tessera.encode.WINDOW_SOURCE_AUTO_STUDENT_T5:
            tables.append({tuple(unit.window_codes.tolist()) for _, unit, _ in encoded})
        returned.append(sha256(b"".join(unit.blob for unit, _, _ in encoded)).hexdigest())
        return encoded

    # The first batch must build its own fixture ID, even after another test warmed it.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(encoder_identity, "_MEMO", [])
        patch.setattr(export_module, "encode_linears_planes", spy)
        digests = module.batch_hashes()
    cases = module._batch_cases()
    assert digests and list(digests) == [label for label, _, _ in cases]
    assert len(calls) == len(digests), f"{len(digests)} batch rows but {len(calls)} joined calls"
    for (label, grid, q256), (actual_grid, actual_q256, size, mapped, _has_ldl, _refits) in zip(
        cases, calls, strict=True
    ):
        assert not digests[label].startswith("REFUSED"), f"{label}: {digests[label]}"
        assert (actual_grid, actual_q256) == (grid, q256), label
        assert size > 1 and mapped, f"{label} needs a mapping per weight in a joined batch"
    bodies = {wire_recipe(grid, q256).body for _, grid, q256 in cases}
    assert {BodyKind.WINDOW, BodyKind.TCQ} <= bodies, (
        f"batch matrix covers bodies {sorted(b.name for b in bodies)}; "
        "joined batches must cover both WINDOW and TCQ bodies"
    )
    assert any(
        wire_recipe(grid, q256).body is BodyKind.TCQ
        and wire_recipe(grid, q256).scale_plane is ScalePlaneKind.LUT
        and has_ldl
        and refits >= 2
        for (_, grid, q256), (_, _, _, _, has_ldl, refits) in zip(cases, calls, strict=True)
    ), "batch matrix must include a joined LUT+TCQ case with LDLQ and multiple refits"
    assert list(digests.values()) == returned, "batch rows must hash the returned blobs in order"
    # issue 3173: one joined auto_student_t5 call keeps a Gaussian and a Student-t unit.
    assert tables and all(len(kept) == 2 for kept in tables), (
        "batch matrix must include an auto_student_t5 row that keeps both tables")


@pytest.fixture(scope="module")
def roundtrip_source():
    import torch
    from export_moe_write_support import HIDDEN, MOE_INTER, STACK

    # The TP2 cut needs two superblocks in the down projection.
    projections = ("gate_proj", "up_proj", "down_proj")
    generator = torch.Generator().manual_seed(481)
    tensors = {f"{STACK}.{e}.{p}.weight": torch.randn(
        (HIDDEN, MOE_INTER) if p == "down_proj" else (MOE_INTER, HIDDEN), generator=generator) * 0.02
        for e in range(2) for p in projections}
    return tensors, {f"{STACK}.0.{p}": 1088 for p in projections}


# Routed storage ordering is a byte-proof matrix condition, not another encoder.
@pytest.mark.parametrize("mixed", [False, True])
def test_cpu_class_export_read_roundtrip_preserves_source_wire_bytes(tmp_path, monkeypatch, mixed, roundtrip_source):
    import json
    import safetensors.torch as safetensors_torch
    import tessera.export_serving as export
    from export_moe_write_support import STACK, _config, _export
    from tessera.fused import pack_fused
    from tessera.serving.scheme import (validate_tessera_moe_scheme, expert_role_declarations,
                                        parse_tessera_expert_blob)
    from tessera.serving_parts import validate_explicit_plan

    tensors, overrides = roundtrip_source
    config = _config()
    config["text_config"]["n_routed_experts"] = 2
    plan = {STACK: {"grid": "E4M3", "q256": 1024, "unit_q256": overrides if mixed else {}}}
    out = _export(tmp_path, monkeypatch, tensors, plan, "--device", "cpu",
                  "--fit-tp-size", "2", config=config)
    qconfig = json.loads((out / "config.json").read_text())["quantization_config"]
    scheme = next(g["scheme"] for g in qconfig["config_groups"].values() if g["targets"] == [STACK])
    declared = validate_tessera_moe_scheme(scheme, STACK)
    assert declared["expert_ids"] == ([1, 0] if mixed else [0, 1])
    assert len(declared["expert_classes"]) == (2 if mixed else 1)
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    assert manifest["totals"]["per_rank"]["tp_size"] == 2
    record = manifest["modules"][STACK]
    assert record["expert_ids"] == declared["expert_ids"]
    assert record["expert_classes"] == declared["expert_classes"]
    validate_explicit_plan(plan, manifest["modules"], qconfig["config_groups"], source_tensors=set(tensors))
    from tessera.shared_alphabet import checkpoint_tables, strip_shared_alphabet
    tables = checkpoint_tables(out)
    served, loaded = set(), {}
    with safetensors_torch.safe_open(str(out / "model.safetensors"), framework="pt") as handle:
        for role in record["roles"]:
            original, storage, projection = role["expert"], role["storage_expert"], role["role"]
            assert declared["expert_ids"][storage] == original
            assert role["tensor"] == role["source_tensor"] == f"{STACK}.{original}.{projection}.weight"
            assert role["source_slice"]["expert"] == original
            blob = handle.get_tensor(role["wire"]).numpy().tobytes()
            group = declared["groups"][role["group"]]
            declaration = next(d for d in expert_role_declarations(group, expert=storage)
                               if d["roles"][0][0] == projection)
            assert len(parse_tessera_expert_blob(blob, declaration, role["wire"], shared_tables=tables)) == 1
            from tessera.compact_prep import parse_compact_expert
            from tessera.routed_fused import fused_routed_unit_shape_refusal

            (wire,) = parse_compact_expert(blob, device="cpu", shared_tables=tables)
            meta = wire.metadata
            from tessera.unit_codec import served_table_sha256
            served.add(served_table_sha256(meta))
            loaded[role["group"], projection, storage] = wire
            layout = {"group": role["group"], "projection": projection, "rows": meta.rows,
                      "cols": meta.columns, "rates": tuple(meta.rates)}
            for rank in range(2):
                cut = export.routed_unit_rank_cut(layout, 2, rank)
                assert fused_routed_unit_shape_refusal(
                    "e4m3", projection.removesuffix("_proj"), rows=cut["rows"], cols=cut["cols"],
                    rates=cut["rates"], window_bits=int(meta.manifest.window_bits)) is None
            name = role["tensor"]
            reference = encode_linear(tensors[name].float().contiguous(), grid=export.grid_for("E4M3"),
                                      q256=role["q256"], name=name, verify=True)
            stripped, key, table = strip_shared_alphabet(reference.blob)
            assert tables[key] == table
            assert blob == pack_fused([(projection, reference.rows, stripped)])
            wrong = dict(declaration, q256=896, role_q256=[896])
            with pytest.raises(ValueError):
                parse_tessera_expert_blob(blob, wrong, "wrong storage rung", shared_tables=tables)
    # Every expert and projection serves one WINDOW table, at both rungs of the
    # mixed stack: the runtime holds it once and the manifest prices it once
    # (tessera#2560).
    assert len(served) == 1
    # Priced == served: the written wires, through the serving loader, build a
    # native owner whose retained bytes (with the stack's inverse map) are the
    # manifest's TP1 price.  Only the CUDA kernel build, admission and word
    # repack are replaced.
    from routed_window_classes_support import allow_cpu
    from tessera import kernel_window_gemv as kg
    from tessera.compact_prep import prepare_window_compact
    from tessera.expert_classes import inverse_expert_ids
    from tessera.native_window_moe import PackedWindowMoeBundles, WindowUnitAxis
    from tessera.serving.residency import resident_storage_bytes
    from tessera.serving.scheme import MOE_GROUP_PROJECTIONS
    from tessera.window_gemm_grouped import prepare_grouped_window_gemm_from_soa

    allow_cpu(monkeypatch)
    # The word repack is a CUDA kernel; its CPU stand-in leaves the destination
    # (same allocation, same size) as allocated, so every other plane and the
    # decode table come from the wires as the serving loader reads them.
    from tessera import kernel_wire
    monkeypatch.setattr(kernel_wire, "window_repack_stream_cuda", lambda plane, *, out, **_kw: out)
    experts = len(declared["expert_ids"])
    units = {key: prepare_window_compact(wire, device="cpu", plan=kg.Plan()) for key, wire in loaded.items()}
    axes = {group: WindowUnitAxis(experts, roles, family="e4m3", word_runs={
                role: [(units[group, role, e].rep.words.numel(), units[group, role, e].rep.runs.shape[0])
                       for e in range(experts)] for role in roles})
            for group, roles in MOE_GROUP_PROJECTIONS.items()}
    for (group, role, expert), unit in units.items():
        axes[group].put(role, expert, unit)
    soa = {group: axis.finish() for group, axis in axes.items()}

    def bundle(group, role):
        slot = soa[group][role]
        return prepare_grouped_window_gemm_from_soa(
            words_all=slot["words"], table_all=slot["table"], codes_all=slot["codes"],
            native_all=slot["native"], scale_all=slot["scale"], runs_all=slot["runs"],
            init_all=slot["init"], has_init=slot["has_init"], word_off=slot["word_off"],
            tile_words=slot["tile_words"], total_words=slot["total_words"], run_off=slot["run_off"],
            perm_all=slot["perm"], rows=slot["rows"], cols=slot["cols"], experts=experts,
            window_bits=slot["window_bits"], family="e4m3")

    owner = PackedWindowMoeBundles(
        gate=bundle("w13", "gate_proj"), up=bundle("w13", "up_proj"), down=bundle("w2", "down_proj"),
        family="e4m3", expert_classes=declared["expert_classes"],
        native_library=record["native_library"]).native_owner()
    inverse = torch.tensor(inverse_expert_ids(declared["expert_ids"]), dtype=torch.int32)
    assert resident_storage_bytes([*owner.named_tensors(), ("inverse", inverse)]) == \
        record["resident_bytes_resident_mode"]


def test_cuda_routed_indexed_bank_matches_exporters_price_and_reprice(tmp_path, monkeypatch):
    """Real BF16 wires (gate ABAB, up ABAB, down AAAA) hit the exporter's indexed
    bank planner (tessera#3212): 2 x 32,768 + 4 x 4 = 65,552 B instead of 163,840 B."""
    import copy
    import json
    import safetensors.torch as safetensors_torch
    import torch
    import export_moe_write_support as moe_write
    import tessera.export_serving as export
    from routed_window_classes_support import allow_cpu
    from tessera import kernel_window_gemv as kg, kernel_wire, routed_fused as rf
    from tessera.compact_prep import parse_compact_expert, prepare_window_compact
    from tessera.expert_classes import inverse_expert_ids
    from tessera.native_window_moe import PackedWindowMoeBundles, WindowUnitAxis
    from tessera.resident_pricing import lut_stack_resident_bytes
    from tessera.serving.residency import resident_storage_bytes
    from tessera.serving.scheme import MOE_GROUP_PROJECTIONS
    from tessera.shared_alphabet import checkpoint_tables
    from tessera.unit_codec import served_table_sha256
    from tessera.window_gemm_grouped import prepare_grouped_window_gemm_from_soa
    from tessera.window_geometry import TILE_ROWS

    stack = moe_write.STACK
    experts, hidden, inter = 4, 128, 128
    monkeypatch.setattr(moe_write, "HIDDEN", hidden)
    tensors = moe_write._checkpoint(experts=experts, inter=inter)
    gen = torch.Generator().manual_seed(3212)
    w_a = torch.randn(hidden, inter, generator=gen) * 0.02
    w_b = torch.randn(hidden, inter, generator=gen) * 0.02
    pattern = {"gate_proj": (0, 1, 0, 1), "up_proj": (0, 1, 0, 1), "down_proj": (0, 0, 0, 0)}
    for role, row in pattern.items():
        for e, tag in enumerate(row):
            tensors[f"{stack}.{e}.{role}.weight"] = (w_b if tag else w_a).clone()
    config = moe_write._config()
    config["text_config"].update(hidden_size=hidden, moe_intermediate_size=inter, n_routed_experts=experts)
    orig_encode = export.encode_linear_planes

    def encode_ab(*args, **kwargs):
        kw = dict(kwargs)
        name = kw.get("name", "")
        if name.startswith(stack + ".") and name.endswith(".weight"):
            parts = name.split(".")
            e, role = int(parts[-3]), parts[-2]
            kw["window_seed"] = 202 if pattern[role][e] else 101
        return orig_encode(*args, **kw)

    monkeypatch.setattr(export, "encode_linear_planes", encode_ab)
    monkeypatch.setattr(*moe_write._cpu_trellis_memo())
    plan = {k: "PASSTHROUGH" for k in tensors
            if k.endswith(".weight") and not k.startswith(stack + ".")
            and k not in ("lm_head.weight", "model.embed_tokens.weight", f"{moe_write.LAYER}.mlp.gate.weight")}
    plan[stack] = {"grid": "BF16", "q256": 1024}
    out = moe_write._export(tmp_path, monkeypatch, tensors, plan, "--device", "cpu",
                            "--fit-tp-size", "1", "--allow-unserveable", "--target-platform", "sm_121",
                            config=config)
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    record = manifest["modules"][stack]
    assert record["native_library"] == "value"
    assert [(c["start"], c["end"]) for c in record["expert_classes"]] == [(0, experts)]
    shared = checkpoint_tables(out)
    with safetensors_torch.safe_open(str(out / "model.safetensors"), framework="pt") as handle:
        wires = {key: handle.get_tensor(key).numpy().tobytes()
                 for key in handle.keys() if key.startswith(stack) and key.endswith(".wire")}
    parsed = {(r["group"], r["role"], r["storage_expert"]): parse_compact_expert(
                  wires[r["wire"]], device="cpu", shared_tables=shared)[0]
              for r in record["roles"]}
    by_role = {role: [served_table_sha256(parsed["w2" if role == "down_proj" else "w13", role, e].metadata)
                      for e in range(experts)] for role in pattern}
    key_a, key_b = by_role["gate_proj"][0], by_role["gate_proj"][1]
    assert key_a != key_b and {key_a, key_b} <= shared.keys()
    for role, row in pattern.items():
        assert by_role[role] == [key_b if tag else key_a for tag in row]

    allow_cpu(monkeypatch)
    monkeypatch.setattr(kernel_wire, "window_repack_stream_cuda", lambda plane, *, out, **_kw: out)
    units = {key: prepare_window_compact(wire, device="cpu", plan=kg.Plan()) for key, wire in parsed.items()}
    axes = {group: WindowUnitAxis(experts, roles, family="value", word_runs={
                role: [(units[group, role, e].rep.words.numel(), units[group, role, e].rep.runs.shape[0])
                       for e in range(experts)] for role in roles})
            for group, roles in MOE_GROUP_PROJECTIONS.items()}
    for (group, role, expert), unit in units.items():
        axes[group].put(role, expert, unit)
    soa = {group: axis.finish() for group, axis in axes.items()}

    def bundle(group, role):
        slot = soa[group][role]
        return prepare_grouped_window_gemm_from_soa(
            words_all=slot["words"], table_all=slot["table"], codes_all=slot["codes"],
            native_all=slot["native"], scale_all=slot["scale"], runs_all=slot["runs"],
            init_all=slot["init"], has_init=slot["has_init"], word_off=slot["word_off"],
            tile_words=slot["tile_words"], total_words=slot["total_words"], run_off=slot["run_off"],
            perm_all=slot["perm"], rows=slot["rows"], cols=slot["cols"], experts=experts,
            window_bits=slot["window_bits"], family="value")

    raw_gate, raw_up, raw_down = bundle("w13", "gate_proj"), bundle("w13", "up_proj"), bundle("w2", "down_proj")
    packed = PackedWindowMoeBundles(
        gate=raw_gate, up=raw_up, down=raw_down, family="value",
        expert_classes=record["expert_classes"], native_library=record["native_library"])
    adapter = packed.adapter()
    owner = packed.native_owner()
    (cls,) = adapter.classes
    assert adapter.table_gate is None and adapter.table_up is None and adapter.table_down is not None
    assert cls.table_gate is cls.table_up and tuple(cls.table_gate.shape) == (2, 1 << 14)
    assert cls.table_gate.untyped_storage().nbytes() == 2 * (2 << 14)
    assert tuple(cls.table_down.shape) == (1, 1 << 14) and cls.table_down is adapter.table_down
    assert cls.table_down.untyped_storage().data_ptr() == cls.table_gate.untyped_storage().data_ptr()
    assert cls.table_idx_gate is cls.table_idx_up and cls.table_idx_gate.dtype == torch.int32
    assert cls.table_idx_gate.tolist() == [0, 1, 0, 1] and cls.table_idx_down is None
    for role, raw in (("gate", raw_gate), ("up", raw_up), ("down", raw_down)):
        want = rf.compose_table(raw, adapter.library)
        bank, idx = getattr(cls, f"table_{role}"), getattr(cls, f"table_idx_{role}")
        for e in range(experts):
            assert torch.equal(bank[int(idx[e])] if idx is not None else bank[0], want[e])

    inverse = torch.tensor(inverse_expert_ids(record["expert_ids"]), dtype=torch.int32)
    table_bytes = resident_storage_bytes((n, t) for n, t in owner.named_tensors() if "table" in n.split(".")[-1])
    assert table_bytes == 65_552
    actual = resident_storage_bytes([*owner.named_tensors(), ("inverse", inverse)])
    assert record["resident_bytes_resident_mode"] == actual

    layouts = [{"group": g, "projection": role, "expert": e, "rows": int(w.metadata.rows),
                "cols": int(w.metadata.columns), "rates": tuple(int(r) for r in w.metadata.rates),
                "window_bits": int(w.metadata.manifest.window_bits),
                "table_sha256": served_table_sha256(w.metadata)}
               for (g, role, e), w in parsed.items()]
    legacy = sum(lut_stack_resident_bytes(
        "TESSERA_BF16", experts, layouts, tile_rows=TILE_ROWS, table_element_bytes=2,
        table_plan=rf.routed_table_plan, expert_classes=record["expert_classes"]))
    assert legacy - actual == 163_840 - 65_552 == 98_288

    stale = copy.deepcopy(manifest)
    stale["modules"][stack]["resident_bytes_resident_mode"] = legacy
    repriced = export.reprice_routed_tables(stale, wires.__getitem__, shared_tables=shared)
    assert repriced["modules"][stack]["resident_bytes_resident_mode"] == actual
    assert repriced == manifest


def test_host_pinned_embedding_prices_zero_vram_and_its_host_cut_at_tp_1_and_2(tmp_path, monkeypatch):
    """tessera#3169: a host_pinned input table is priced as 0 B of VRAM plus each rank's host cut.

    The written config routes the table written on disk through ``TesseraConfig`` to
    ``PinnedHostEmbeddingMethod`` on a discrete-GPU topology (mapped on the CPU here). Each
    rank keeps no parameter or buffer, holds exactly the priced host bytes, and gathers
    the source fixture's rows bit-exact.
    """
    import json
    import sys
    import types
    from types import SimpleNamespace
    from safetensors import safe_open
    from export_moe_write_support import EMBED, STACK, host_pinned_export
    from tessera.serving import lane, pinned_embedding as pe
    from tessera.serving.host_topology import HostMemoryTopology
    from tessera.serving.storage import resident_storage_bytes

    _src, out, tensors, _plan = host_pinned_export(tmp_path, monkeypatch)
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    qconfig = json.loads((out / "config.json").read_text())["quantization_config"]
    owner, table = EMBED.removesuffix(".weight"), tensors[EMBED]
    shard = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"][EMBED] \
        if (out / "model.safetensors.index.json").exists() else "model.safetensors"
    with safe_open(str(out / shard), framework="pt") as handle:
        written = handle.get_tensor(EMBED)
    record = manifest["host_pinned_modules"][owner]
    assert record == {"tensor": EMBED, "placement": "host_pinned", "dtype": "bfloat16", "rows": 130, "cols": 128,
                      "resident_bytes": 0, "resident_bytes_by_rank": [0, 0], "host_resident_bytes": table.nbytes,
                      "host_resident_bytes_by_rank": [96 * 128 * 2, 34 * 128 * 2]}
    totals = manifest["totals"]
    assert totals["passthrough_bytes"] == tensors["lm_head.weight"].nbytes
    assert totals["host_resident_bytes"] == record["host_resident_bytes"]
    assert [row.get("host_resident_bytes") for row in totals["per_rank"]["ranks"]] == \
        record["host_resident_bytes_by_rank"]
    assert qconfig["embed_placement"] == {owner: "host_pinned"} and owner in qconfig["ignore"]

    base = types.SimpleNamespace(QuantizationConfig=type("QuantizationConfig", (), {}),
                                 QuantizeMethodBase=type("QuantizeMethodBase", (), {}))
    vocab = types.ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    vocab.VocabParallelEmbedding = type("VocabParallelEmbedding", (torch.nn.Module,), {})
    vocab.ParallelLMHead = type("ParallelLMHead", (vocab.VocabParallelEmbedding,), {})
    text = SimpleNamespace(vocab_size=130, hidden_size=128, tie_word_embeddings=False)
    current = SimpleNamespace(model_config=SimpleNamespace(hf_config=text, hf_text_config=text),
                              device_config=SimpleNamespace(device="cpu"), speculative_config=None,
                              quant_config=None, additional_config={})
    stubs = {"vllm": {}, "vllm.config": {"get_current_vllm_config_or_none": lambda: current},
             "vllm.model_executor": {}, "vllm.model_executor.layers": {}, "vllm.model_executor.layers.quantization": {},
             "vllm.model_executor.layers.quantization.base_config": vars(base),
             "vllm.model_executor.layers.linear": {"LinearBase": type("LinearBase", (torch.nn.Module,), {}),
                                                   "UnquantizedLinearMethod": object}}
    for name, attributes in stubs.items():
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        vars(sys.modules[name]).update(attributes)
    monkeypatch.setitem(sys.modules, vocab.__name__, vocab)
    discrete = HostMemoryTopology(device="cuda:0", backend="cuda", is_integrated=False, can_map_host_memory=True,
                                  discrete_mapped_host=True, reason="verified discrete GPU")
    monkeypatch.setattr(pe, "detect_host_topology", lambda *a, **kw: discrete)
    monkeypatch.setenv("TESSERA_SERVE_MODE", "resident")
    lane.reset_for_tests()
    sys.modules.pop("tessera.serving.config", None)
    try:
        from tessera.serving.config import TesseraConfig

        config = TesseraConfig.from_config(qconfig)
        with pytest.raises(ValueError, match="declares quantized"):
            TesseraConfig.from_config(dict(qconfig, embed_placement={STACK: "device"}))
        ids = torch.tensor([0, 1, 95, 96, 97, 129, 64, 33])
        for tp, priced in ((1, [record["host_resident_bytes"]]), (2, record["host_resident_bytes_by_rank"])):
            gathered = torch.zeros(len(ids), 128, dtype=torch.bfloat16)
            for rank in range(tp):
                start, stop = pe.vocab_shard(130, rank, tp)
                layer = vocab.VocabParallelEmbedding()
                layer.org_vocab_size = layer.num_embeddings = 130
                layer.embedding_dim, layer.num_embeddings_padded = 128, 192
                layer.num_embeddings_per_partition = 192 // tp
                layer.shard_indices = SimpleNamespace(org_vocab_start_index=start, org_vocab_end_index=stop)
                method = config.get_quant_method(layer, owner)
                assert type(method).__name__ == "PinnedHostEmbeddingMethod"
                method.create_weights(layer, 128, [192 // tp], 128, 192, torch.bfloat16,
                                      lambda param, loaded: param.data[:stop - start].copy_(loaded[start:stop]))
                layer.weight.weight_loader(layer.weight, written)
                method.process_weights_after_loading(layer)
                assert list(layer.named_parameters()) == [] and list(layer.named_buffers()) == []
                assert resident_storage_bytes(method.resident_tensors(layer)) == 0
                assert record["resident_bytes_by_rank"][rank] == 0
                assert resident_storage_bytes(method.pinned_host_tensors(layer)) == priced[rank]
                inside = (ids >= start) & (ids < stop)
                gathered += method.embedding(layer, inside * (ids - start)).masked_fill(~inside.unsqueeze(-1), 0)
            assert torch.equal(gathered, table[ids])
    finally:
        sys.modules.pop("tessera.serving.config", None)
        lane.reset_for_tests()


def test_served_window_matrix_covers_both_structures_and_all_pure_classes():
    module = _load()
    from tessera.structure import STRUCTURES
    cases = module._served_window_cases()
    assert {(structure, q256) for _label, _grid, q256, structure in cases} == {
        (structure, q256) for structure in STRUCTURES for q256 in range(128, 1025, 128)}


def test_served_window_matrix_records_actual_bytes_and_detects_table_changes(monkeypatch):
    from dataclasses import replace
    from tessera import wire_recipes
    from tessera.container import parse, plane_ranges
    from tessera.planes import PlaneKind
    module = _load()
    case = next(c for c in module._served_window_cases() if c[2] == 1024)
    kept = module.encode_served_window_case(case)
    artifact = parse(kept["bytes"])
    assert artifact.manifest.window_bits == 14
    alphabet = next(content for d, _offset, content, _total in
                    plane_ranges(artifact.manifest, artifact.terminal) if d.kind is PlaneKind.ALPHABET)
    assert alphabet == 16384 and kept["decode"]
    monkeypatch.setattr(wire_recipes, "E2M1X2_SERVED_RECIPE",
                        replace(wire_recipes.E2M1X2_SERVED_RECIPE, window_bits=12))
    changed = module.encode_served_window_case(case)
    assert changed["bytes"] != kept["bytes"]
    # A different table width can preserve decoded values at the cap.
    # The byte audit must detect the table cost, not require a quality change.
    from served_e2m1_window_support import decode_window_bytes
    import torch
    decoded = torch.frombuffer(bytearray(changed["decode"]), dtype=torch.float32).reshape(32, 32)
    assert torch.equal(decode_window_bytes(changed["bytes"]), decoded)


def test_projection_matrix_reaches_padding_and_all_direct_buffer_dtypes(monkeypatch):
    module = _load()
    monkeypatch.setenv("TESSERA_FUSED_E4M3_MMA", "auto")
    cases = module._projection_cases()
    assert {case.condition for case in cases} == {"nope", "head", "mla"}
    assert {case.grid.name for case in cases} == {"E4M3", "BF16", "E2M1x2"}
    for case in cases:
        record = module.projection_record(case)
        if case.grid.name == "E4M3" and case.condition == "head":
            with monkeypatch.context() as patch:
                patch.setenv("TESSERA_FUSED_E4M3_MMA", "f16")
                wide = module.projection_record(case)
            assert wide["native_resident_bytes"] - record["native_resident_bytes"] == 1 << 14
        assert record["encoded_rows"] == record["source_rows"] + record["padding_rows"]
        assert record["container_bytes"] >= record["wire_accounted_bytes"]
        assert record["resident_bytes"] == record["native_resident_bytes"] + record["direct_buffer_bytes"]
        assert record["wire_and_direct_buffer_bytes"] == record["wire_accounted_bytes"] + record["direct_buffer_bytes"]
        if case.condition == "nope":
            assert record["padding_rows"] == 64 and record["direct_buffer_bytes"] == 0
        else:
            assert record["padding_rows"] == 0
            assert record["direct_buffer_bytes"] == (
                record["source_rows"] * record["source_cols"] * (4 if case.condition == "head" else 2))


def test_embedding_gather_reads_the_audited_paired_window():
    import torch
    from tessera.serving.embedding import EmbeddingShard
    from tessera.unit_artifact import parse_unit_metadata

    module = _load()
    case = next(c for c in module._served_window_cases() if c[2] == 896)
    row = module.encode_served_window_case(case)
    ref = torch.frombuffer(bytearray(row["decode"]), dtype=torch.float32).reshape(32, 32)
    ids = torch.tensor([0, 1, 5, 1, 22])
    shard = EmbeddingShard(parse_unit_metadata(row["bytes"]), 7, 30, "cpu", torch.bfloat16)
    assert torch.equal(shard(ids), ref[ids + 7].bfloat16())


def test_mixed_dense_partitions_preserve_source_wire_bytes(tmp_path, monkeypatch):
    from export_serving_support import mixed_dense_checkpoint, safetensors_torch, written_scheme
    from tessera import export_serving
    from tessera.fused import pack_fused
    from tessera.serving.scheme import parse_tessera_blob_for_scheme

    out, target, tensors = mixed_dense_checkpoint(tmp_path, monkeypatch)
    export_serving.main()
    scheme = written_scheme(out, target)
    with safetensors_torch.safe_open(out / "model.safetensors", framework="pt") as handle:
        blob = handle.get_tensor(target + ".wire_bytes").numpy().tobytes()
    from tessera.shared_alphabet import checkpoint_tables, strip_shared_alphabet
    tables = checkpoint_tables(out)
    parsed = parse_tessera_blob_for_scheme(blob, scheme, target, shared_tables=tables)
    expected = []
    for name, weight in tensors.items():
        leaf = name.split(".")[-2]
        for index, rows in enumerate(weight.split(32)):
            sliced = leaf == "gate_proj"
            role = f"{leaf}.{index}" if sliced else leaf
            unit_name = f"{name}[{32 * index}:{32 * (index + 1)}]" if sliced else name
            unit = encode_linear(rows, name=unit_name, grid=export_serving.grid_for("BF16"), q256=1024 if sliced else 896)
            stripped, key, table = strip_shared_alphabet(unit.blob)
            assert tables[key] == table
            expected.append((role, 32, stripped))
    assert [role for role, _ in parsed] == [role for role, _, _ in expected]
    assert blob == pack_fused(expected)


def w4a4_scale(choice):
    """The calibrated input global scale a W4A4 vocabulary is written with."""
    return {"input_global_scale": 1.0} if choice["grid"] == "E2M1x2" else {}


def _shared(params, group):
    """Keep params that encode equal bytes in one shard group, so one trellis memo serves them.

    The activation contract of CHOICES[1] and CHOICES[3] changes only the scheme record."""
    return [pytest.param(*p, marks=pytest.mark.xdist_group(name=name)) if (name := group(*p)) else p
            for p in params]


#: E4M3 MX tied vocabularies (#3147): one-term and two-term, at each tier's widths.
MX_CHOICES = [("sm_121", dict(CHOICES[3], scale_group_k=128)), ("gfx1201", dict(CHOICES[1], scale_group_k=256))]


@pytest.mark.parametrize("platform,choice", _shared(
    [(p, c) for p in ("gfx1201", "sm_121") for c in CHOICES] + [("sm_121", c) for c in TWO_RUN] + MX_CHOICES,
    lambda p, c: "tied-bf16" if c is CHOICES[0] else f"tied-e4m3-{p}" if c in (CHOICES[1], CHOICES[3]) else None))
def test_tied_vocab_written_and_resident_bytes(tmp_path, monkeypatch, choice, platform):
    from tessera.embedding_export import plan_embedding, encode_embedding
    from tessera.fused import parse_fused
    from tessera.serving.tied_vocab import prepare_tied_vocab
    from tessera.serving.residency import resident_storage_bytes
    from tessera.unit_artifact import parse_unit_metadata

    config = CONFIG if platform.startswith("gfx") and "scale_group_k" not in choice else CUDA_CONFIG
    weight = source(tmp_path, config)
    plan = plan_embedding(tmp_path, {"model.safetensors": [KEY]}, config, choice, 2, platform=platform)
    if "scale_group_k" in choice:
        # The exporter writes an MX tied vocabulary through its own encoder; it has no stock twin.
        from tessera import export_serving
        from tessera.unit_artifact import read_unit_artifact

        data, scheme, record, _ = export_serving._encode_mx_vocab(weight, plan, choice["scale_group_k"], fit_tp=2,
                                                                  verify=True, shared_tables=None)
        ref = read_unit_artifact(parse_fused(data.numpy().tobytes())[0].blob).bfloat16()
    else:
        data, scheme, record, ref = encode_embedding(weight, plan, verify=True, fit_tp=2, stock_twin=True,
                                                     **w4a4_scale(choice))
    assert (scheme.get("plane") == "MX") == ("scale_group_k" in choice)
    blob = data.numpy().tobytes()
    assert len(blob) == scheme["wire_bytes"] == record["container_bytes"]
    assert scheme["structure"] == record["structure"] == "tied_vocab"
    rates = parse_unit_metadata(parse_fused(blob)[0].blob).rates
    assert (choice in TWO_RUN) == (len(set(rates)) == 2)
    cpu_repack(monkeypatch, platform)
    for tp, rank in ((1, 0), (2, 0), (2, 1)):
        width = 128 // tp
        cut = (rank * width, (rank + 1) * width)
        prepared = prepare_tied_vocab(blob, scheme, cut, weight.device, 1.0 if choice["grid"] == "E2M1x2" else None)
        price = record["resident_bytes_resident_mode"] if tp == 1 else record["resident_bytes_by_rank"][rank]
        assert resident_storage_bytes(prepared.named_tensors()) == price
        rows = prepared.gather(torch.cat([torch.arange(width), torch.tensor([-1, width])]))
        assert torch.equal(rows[:width], ref[slice(*cut)])
        assert not rows[width:].view(torch.int16).any()


# The CUDA fused-window vocabulary gather (tessera#2434): metadata refusals and kernel parity.
NVIDIA = torch.cuda.is_available() and torch.version.hip is None
cuda = pytest.mark.skipif(not NVIDIA, reason="the gather is an NVIDIA CUDA kernel")
UNIQUE = CHOICES[:3] + TWO_RUN[1:]  # BF16, E4M3 and E2M1 planes; two-run E4M3 and E2M1 descriptors
#: 1152 rows cross a 512-row tile (BF16, E4M3) and a 512-tuple tile (E2M1) at TP1; the TP2 rank-1 cut
#: starts at row 576 from the wire's carried history.
LARGE = dict(CUDA_CONFIG, vocab_size=1152)
CUTS = [(1, 0), (2, 1)]


def device_platform(choice):
    """The live NVIDIA device's platform token; skip a family its fused library cannot build for."""
    from tessera.e4m3_operands import E2M1_MMA_PLATFORMS
    from tessera.serving.backend import probed_platform_token

    token = probed_platform_token(torch.device("cuda"), torch)
    if choice["grid"] == "E2M1x2" and token not in E2M1_MMA_PLATFORMS:
        pytest.skip(f"the E2M1 library needs {E2M1_MMA_PLATFORMS}, this device is {token}")
    return token


def encoded_vocab(tmp_path, monkeypatch, choice, config=CUDA_CONFIG, platform="sm_121"):
    """One CUDA tied vocabulary written for TP2: its container, scheme, record and stock twin."""
    from tessera.embedding_export import encode_embedding, plan_embedding

    weight = source(tmp_path, config)
    encode = embedding_export.encode_linear
    monkeypatch.setattr(embedding_export, "encode_linear", lambda *a, **kw: encode(*a, **dict(kw, scale_refit=0)))
    plan = plan_embedding(tmp_path, {"model.safetensors": [KEY]}, config, choice, 2, platform=platform)
    data, scheme, record, ref = encode_embedding(weight, plan, verify=False, fit_tp=2, stock_twin=True,
                                                 **w4a4_scale(choice))
    return data.numpy().tobytes(), scheme, record, ref


def prepared_cut(encoded, choice, device, monkeypatch, tp=1, rank=0):
    """One shard of ``encoded`` prepared on ``device``: the owner, its stock-twin rows and its price."""
    from tessera.serving.tied_vocab import prepare_tied_vocab

    blob, scheme, record, ref = encoded
    if device.type == "cpu":
        cpu_repack(monkeypatch, "sm_121")
    width = len(ref) // tp
    cut = (rank * width, (rank + 1) * width)
    prepared = prepare_tied_vocab(blob, scheme, cut, device, 1.0 if choice["grid"] == "E2M1x2" else None)
    price = record["resident_bytes_resident_mode"] if tp == 1 else record["resident_bytes_by_rank"][rank]
    return prepared, ref[slice(*cut)], price


def prepared_vocab(tmp_path, monkeypatch, choice, device):
    """One TP1 CUDA tied vocabulary prepared on ``device``."""
    platform = device_platform(choice) if device.type == "cuda" else "sm_121"
    return prepared_cut(encoded_vocab(tmp_path, monkeypatch, choice, platform=platform), choice, device, monkeypatch)


def boundary_ids(width):
    """Each row beside a 512-row and a 1024-row tile edge that the shard holds, and its ends."""
    return torch.tensor(sorted({i for i in (0, 1, 511, 512, 513, 1023, 1024, 1025, width - 1) if i < width}))


def operands(prepared):
    """The gather op and its arguments, read from the owner's own planes."""
    r = prepared.role
    if prepared.gather_pair[0].endswith("e2m1"):
        return torch.ops.tessera.fused_window_gather_e2m1, [
            r.words, r.codes, r.init, r.has_init, r.plane, r.lut, prepared.weight_global, r.runs, r.desc,
            r.rows, r.tile_words]
    return torch.ops.tessera.fused_window_gather, [
        r.words, r.table16, r.init, r.has_init, r.wscale, r.runs, r.bdesc, r.rows, r.tile_words, r.library]


def mutations(args):
    """Each operand broken in one way the kernel cannot read: the refusal names the operand."""
    runs = 5 if len(args) == 10 else 7
    for name, index, broken in (("words", 0, args[0][:, :8]), ("init", 2, args[2].long()),
                                ("has_init", 3, args[3].float()), ("runs", runs, args[runs][:, :4])):
        yield name, [*args[:index], broken, *args[index + 1:]]


@pytest.mark.parametrize("choice", UNIQUE)
def test_gather_refuses_bad_metadata_by_name_in_eager_empty_and_fake(tmp_path, monkeypatch, choice):
    prepared, ref, _ = prepared_vocab(tmp_path, monkeypatch, choice, torch.device("cpu"))
    op, args = operands(prepared)
    ids = torch.tensor([[3, -1], [127, 128]])
    assert torch.equal(op(ids, *args)[0, 0], ref[3]) and not op(ids, *args)[1, 1].view(torch.int16).any()
    with FakeTensorMode() as mode:
        fake = [mode.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in args]
        out = op(mode.from_tensor(ids), *fake)
        assert out.shape == (2, 2, 256) and out.dtype == torch.bfloat16
    empty = ids[:0]
    for name, bad in mutations(args):
        for call in (lambda: op(ids, *bad), lambda: op(empty, *bad)):
            with pytest.raises(ValueError, match=name):
                call()
        with FakeTensorMode() as mode, pytest.raises(ValueError, match=name):
            op(mode.from_tensor(empty), *(mode.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in bad))
    with pytest.raises(ValueError, match="token IDs"):
        op(ids.float(), *args)


@pytest.mark.parametrize("choice,library", _shared([(c, None) for c in UNIQUE] + [(CHOICES[3], "f16")],
                                                   lambda c, _: "gather-e4m3" if c in (CHOICES[1], CHOICES[3]) else None))
def test_cpu_gather_reads_tile_history_and_the_cut_start_state(tmp_path, monkeypatch, choice, library):
    from tessera.e4m3_operands import ENV_E4M3_MMA
    from tessera.serving.residency import resident_storage_bytes

    if library:
        monkeypatch.setenv(ENV_E4M3_MMA, library)
    encoded = encoded_vocab(tmp_path, monkeypatch, choice, LARGE)
    for tp, rank in CUTS:
        prepared, ref, price = prepared_cut(encoded, choice, torch.device("cpu"), monkeypatch, tp, rank)
        assert resident_storage_bytes(prepared.named_tensors()) == price
        assert library is None or prepared.role.library == "e4m3"
        ids = boundary_ids(len(ref))
        assert torch.equal(prepared.gather(ids).view(torch.int16), ref[ids].view(torch.int16))


@pytest.mark.xdist_group(name="tied-bf16")
def test_tied_vocab_refuses_cuda_shapes_and_the_other_platform_price(tmp_path, monkeypatch):
    from tessera.embedding_export import encode_embedding, plan_embedding
    from tessera.serving.tied_vocab import prepare_tied_vocab

    source(tmp_path)
    for choice in CHOICES:
        with pytest.raises(ValueError, match="CUDA tied_vocab cannot serve"):
            plan_embedding(tmp_path, {"model.safetensors": [KEY]}, CONFIG, choice, 1, platform="sm_121")
    source(tmp_path, CUDA_CONFIG)
    for platform in ("sm_89", "sm_90"):
        with pytest.raises(ValueError, match="E2M1 library"):
            plan_embedding(tmp_path, {"model.safetensors": [KEY]}, CUDA_CONFIG, CHOICES[2], 1, platform=platform)
    for priced, served in (("gfx1201", "sm_121"), ("sm_121", "gfx1201")):
        config = CONFIG if priced.startswith("gfx") else CUDA_CONFIG
        weight = source(tmp_path, config)
        plan = plan_embedding(tmp_path, {"model.safetensors": [KEY]}, config, CHOICES[0], 1, platform=priced)
        data, scheme, _, _ = encode_embedding(weight, plan, verify=False, fit_tp=1, stock_twin=False)
        with monkeypatch.context() as patch:
            cpu_repack(patch, served)
            with pytest.raises(ValueError, match="priced for"):
                prepare_tied_vocab(data.numpy().tobytes(), scheme, (0, 128), weight.device, None)


def test_one_term_e4m3_tied_role_needs_no_vllm_quantizer(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tessera import routed_fused as rf
    from tessera.serving import native_ops

    role = SimpleNamespace(family="e4m3", device=torch.device("cuda"), window_bits=rf.WINDOW_BITS, quantizer=None,
                           rows=3, cols=256)
    assert "native activation quantizer" in rf.fused_dense_window_supported(role)
    assert "3 rows" in rf.fused_dense_window_supported(role, prequantized=True)

    def absent(*args):
        raise RuntimeError("dynamic_per_token_scaled_fp8_quant is not registered")

    monkeypatch.setattr(native_ops, "require_native_fp8_quant", absent)
    prepared, ref, _ = prepared_vocab(tmp_path, monkeypatch, CHOICES[3], torch.device("cpu"))
    assert torch.equal(prepared.gather(torch.tensor([5])), ref[5:6])


@pytest.mark.parametrize("choice,entry", [(CHOICES[0], "dense_gather"), (CHOICES[2], "dense_gather_fp4")])
def test_tied_vocab_refuses_a_cached_library_without_its_gather(tmp_path, monkeypatch, choice, entry):
    from types import SimpleNamespace
    from tessera import routed_fused, routed_fused_e2m1
    from tessera.serving.tied_vocab import prepare_tied_vocab

    blob, scheme, _, _ = encoded_vocab(tmp_path, monkeypatch, choice)
    cpu_repack(monkeypatch, "sm_121")
    for module in (routed_fused, routed_fused_e2m1):
        monkeypatch.setattr(module, "_ext", lambda *args: SimpleNamespace())
    with pytest.raises(ValueError, match=f"no {entry};"):
        prepare_tied_vocab(blob, scheme, (0, 128), torch.device("cpu"), 1.0 if choice["grid"] == "E2M1x2" else None)


@cuda
@pytest.mark.parametrize("tp,rank", CUTS)
@pytest.mark.parametrize("choice,library", [(c, None) for c in CHOICES + TWO_RUN] + [(CHOICES[3], "f16")])
def test_cuda_gather_matches_the_stock_twin_and_the_reference_decode(tmp_path, monkeypatch, choice, library, tp, rank):
    from tessera.e4m3_operands import ENV_E4M3_MMA
    from tessera.serving.residency import resident_storage_bytes

    if library:
        monkeypatch.setenv(ENV_E4M3_MMA, library)
    encoded = encoded_vocab(tmp_path, monkeypatch, choice, LARGE, device_platform(choice))
    prepared, ref, price = prepared_cut(encoded, choice, torch.device("cuda"), monkeypatch, tp, rank)
    if library == "f16":
        assert prepared.role.library == "e4m3"
    assert resident_storage_bytes(prepared.named_tensors()) == price
    op, args = operands(prepared)
    width = len(ref)
    local = boundary_ids(width).cuda()
    for dtype in (torch.int32, torch.int64):
        far = 2**31 - 1 if dtype == torch.int32 else 2**40
        ids = torch.cat([local, torch.tensor([-1, width, far], device="cuda")]).to(dtype).reshape(-1, 1)
        rows = prepared.gather(ids)
        assert rows.shape == (len(ids), 1, 256)
        valid = ((ids >= 0) & (ids < width)).cpu()
        expected = torch.where(valid[..., None], ref[ids.cpu().clamp(0, width - 1)], torch.zeros(()).bfloat16())
        assert torch.equal(rows.cpu().view(torch.int16), expected.view(torch.int16))
        cpu = op(ids.cpu(), *(a.cpu() if isinstance(a, torch.Tensor) else a for a in args))
        assert torch.equal(rows.cpu().view(torch.int16), cpu.view(torch.int16))
    assert prepared.gather(torch.empty(0, dtype=torch.int64, device="cuda")).shape == (0, 256)


@cuda
@pytest.mark.parametrize("choice", UNIQUE)
def test_cuda_gather_replays_under_graph_capture(tmp_path, monkeypatch, choice):
    prepared, ref, _ = prepared_vocab(tmp_path, monkeypatch, choice, torch.device("cuda"))
    ids = torch.tensor([1, 2, 3], device="cuda")
    prepared.gather(ids)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rows = prepared.gather(ids)
    ids.copy_(torch.tensor([127, -5, 9]))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(rows[0].cpu(), ref[127]) and torch.equal(rows[2].cpu(), ref[9])
    assert not rows[1].view(torch.int16).any()


@cuda
@pytest.mark.parametrize("choice", UNIQUE)
def test_cuda_gather_refuses_misplaced_operands(tmp_path, monkeypatch, choice):
    prepared, _, _ = prepared_vocab(tmp_path, monkeypatch, choice, torch.device("cuda"))
    op, args = operands(prepared)
    ids = torch.tensor([0], device="cuda")
    with pytest.raises(ValueError, match="words"):
        op(ids, args[0].cpu(), *args[1:])
    with pytest.raises(ValueError, match="on cpu"):
        op(ids.cpu(), *args)


@pytest.mark.parametrize("case", [
    ("TESSERA_FP8", "E4M3", 1024, "fp8_per_token_dynamic", "e4m3mma", 16, 128, False, "fused", "cuda"),
    ("TESSERA_FP8", "E4M3", 1088, "e4m3_per_row_unfloored_t2", "e4m3mma", 16, 128, True, "fused", "cuda"),
    ("TESSERA_FP8", "E4M3", 1024, "fp8_per_token_dynamic", "e4m3", 16, 128, False, "fused", "cuda"),
    ("TESSERA_FP8", "E4M3", 1088, "e4m3_per_row_unfloored_t2", "e4m3", 16, 128, True, "fused", "cuda"),
    ("TESSERA_BF16", "BF16", 1024, "bf16_unquantized", "value", 16, 128, False, "fused", "cuda"),
    ("TESSERA_BF16", "BF16", 2304, "bf16_unquantized", "value", 16, 128, False, "fused", "cuda"),
    ("TESSERA_BF16", "BF16", 896, "bf16_unquantized", "value", 16, 128, False, "fused", "cuda"),
    # LANE_TRITON: ineligible column width (< 128) on CUDA
    ("TESSERA_FP8", "E4M3", 1024, "fp8_per_token_dynamic", None, 16, 64, False, "triton", "cuda"),
    ("TESSERA_BF16", "BF16", 1024, "bf16_unquantized", None, 16, 64, False, "triton", "cuda"),
    # LANE_TRITON: RDNA fallback on alternating-rate 16x128 wire (would be fused on CUDA)
    ("TESSERA_FP8", "E4M3", 896, "fp8_per_token_dynamic", None, 16, 128, False, "triton", "gfx1201"),
    ("TESSERA_BF16", "BF16", 896, "bf16_unquantized", None, 16, 128, False, "triton", "gfx1201"),
], ids=[
    "fp8-t1-e4m3mma", "fp8-t2-e4m3mma", "fp8-t1-e4m3", "fp8-t2-e4m3",
    "bf16-r4-value", "bf16-r9-value", "bf16-two-run-value",
    "fp8-triton-narrow", "bf16-triton-narrow",
    "fp8-rdna-triton-fallback", "bf16-rdna-triton-fallback",
])
def test_dense_fused_and_triton_written_and_resident_bytes(monkeypatch, case):
    """Core Principle 1 proof (#2257): real encoded dense wires prepared through
    prepare_dense_native_module retire Triton-only planes on LANE_FUSED and match
    serving_parts.dense_resident_bytes_resident_mode to 0 B across e4m3mma, e4m3,
    value (including rates > 8 and two-run), T1/T2, and LANE_TRITON fallbacks."""
    from tessera import compact_prep, routed_fused as rf
    from tessera.alphabet import BF16_GRID, E4M3_GRID
    from tessera.export import served_recipe
    from tessera.fused import pack_fused
    from tessera.planes import PlaneKind
    from tessera.serving import native_ops, rdna_target
    from tessera.serving.native_window import LANE_FUSED, LANE_TRITON, prepare_dense_native_module
    from tessera.serving.residency import resident_storage_bytes
    from tessera.serving.scheme import parse_compact_blob_for_scheme
    from tessera.serving.sharding import plan_shard
    from tessera.serving_parts import dense_resident_bytes_resident_mode
    from tessera.window_geometry import TILE_ROWS
    from window_pack_reference import pack_bitstream

    family, grid_name, q256, contract, library, rows, cols, two_term, expected_lane, backend = case
    grid = E4M3_GRID if grid_name == "E4M3" else BF16_GRID
    recipe = served_recipe(grid, q256, "dense")
    gen = torch.Generator().manual_seed(2257 + q256 + rows + cols)
    roles_spec = [("gate_proj", rows), ("up_proj", rows)]
    blobs = []
    for role_name, role_rows in roles_spec:
        w = torch.randn(role_rows, cols, generator=gen) * 0.02
        unit = encode_linear(
            w, grid=grid, q256=q256, name=role_name, verify=False,
            body=recipe.body, span=recipe.span, scale_plane=recipe.scale_plane,
            window_bits=recipe.window_bits, window_seed=recipe.window_seed,
            window_sigma=recipe.window_sigma, channel_sigma=recipe.channel_sigma,
        )
        blobs.append((role_name, role_rows, unit.blob))
    blob = pack_fused(blobs)
    scheme = {
        "family": family, "grid": grid.name, "body": recipe.body.name, "plane": recipe.scale_plane.name,
        "q256": q256, "rows": 2 * rows, "columns": cols, "wire_bytes": len(blob),
        "roles": [[n, r] for n, r in roles_spec], "activation_contract": contract,
    }

    def repack(meta, row_cut, col_cut, device, scratch=None, **kwargs):
        rate_bits = "".join(f"{b:08b}" for b in meta.chunks[PlaneKind.BODY])
        n = meta.rows // meta.grid.arity
        start, stop = (r // meta.grid.arity for r in row_cut)
        data, bit = [], 0
        for rate in meta.rates:
            data.append([int(rate_bits[bit + i * rate:bit + (i + 1) * rate], 2) for i in range(start, stop)])
            bit += n * rate
        return pack_bitstream(torch.tensor(data).T, meta.rates)

    on_rdna = backend.startswith("gfx")
    monkeypatch.setattr(compact_prep, "_repack_window_compact", repack)
    monkeypatch.setattr(native_ops, "require_native_fp8_quant", lambda *a: None)
    monkeypatch.setattr(rdna_target, "is_rdna_device", lambda *a: on_rdna)
    monkeypatch.setattr(rf, "_ext", lambda _lib: None)
    monkeypatch.setattr(rf, "smem_reason", lambda *a: None)
    monkeypatch.setenv(rf.ENV_E4M3_MMA, "f16" if library == "e4m3" else "auto")
    monkeypatch.setattr("tessera.serving.backend.probed_platform_token", lambda *a: "sm_121")
    real_supported = rf.fused_dense_window_supported

    def cpu_supported(bundle, **kw):
        # Exercise every real shape, rate, run-pair and table check on CPU; only bypass CUDA device check.
        proxy = types.SimpleNamespace(**vars(bundle), device=torch.device("cuda"))
        return real_supported(proxy, **kw)

    monkeypatch.setattr(rf, "fused_dense_window_supported", cpu_supported)
    monkeypatch.delenv(rf.ENV_TOGGLE_DENSE, raising=False)

    compact = parse_compact_blob_for_scheme(blob, scheme, "audit.dense", device="cpu")
    plan = plan_shard(
        "audit.dense", roles=roles_spec, columns=cols,
        out_partitions=[r for _, r in roles_spec], in_size=cols,
        tp_rank=0, tp_size=1, input_size=cols, output_size=2 * rows,
    )
    def prepare(**kw):
        return prepare_dense_native_module(compact, plan, family=family, device="cpu", two_term=two_term, **kw)

    prepared = prepare(native_library=library)
    assert prepared.lane == expected_lane

    named = dict(prepared.named_tensors())
    assert resident_storage_bytes(named.items()) == prepared.packed_bytes()
    retired = {"table", "codes", "native", "runs", "perm"}
    if expected_lane == LANE_FUSED:
        assert not any(k.split(".")[-1] in retired for k in named)
        assert all(f"roles.{i}.fused_table16" in named for i in range(len(roles_spec)))
    else:
        assert not any(k.split(".")[-1].startswith("fused_") for k in named)

    route_scale = prepared.row_scale()
    actual = resident_storage_bytes([*named.items(), ("route_scale", route_scale)])
    assert actual == prepared.packed_bytes() + route_scale.numel() * route_scale.element_size()
    layouts = [
        {"rows": rows, "cols": cols, "rates": facts.rates, "window_bits": 14, "tile_rows": TILE_ROWS}
        for facts in prepared.layout_facts()
    ]
    priced = dense_resident_bytes_resident_mode(
        family, 2 * rows, cols, native_roles=layouts, backend=backend,
        activation_contract=contract, native_library=library,
    )
    assert priced == actual

    # On fused-eligible one-term CUDA modules, also verify TESSERA_DENSE_FUSED=0 -> LANE_TRITON parity.
    if expected_lane == LANE_FUSED and not two_term:
        if family == "TESSERA_FP8":
            with monkeypatch.context() as patch:
                patch.setenv(rf.ENV_E4M3_MMA, "auto" if library == "e4m3" else "f16")
                with pytest.raises(ValueError, match="audit.dense.*native_library"):
                    prepare(native_library=library)
                assert prepare().lane == LANE_FUSED
        with monkeypatch.context() as patch:
            patch.setattr(rf, "smem_reason", lambda *a: "insufficient memory")
            with pytest.raises(ValueError, match="audit.dense.*native_library.*insufficient memory"):
                prepare(native_library=library)
        with monkeypatch.context() as patch:
            def unavailable(lib):
                raise RuntimeError("compiler failure")
            patch.setattr(rf, "_ext", unavailable)
            with pytest.raises(RuntimeError, match="audit.dense.*native_library.*compiler failure"):
                prepare(native_library=library)
            assert prepare().lane == LANE_TRITON
        monkeypatch.setenv(rf.ENV_TOGGLE_DENSE, "0")
        with pytest.raises(ValueError, match="audit.dense.*native_library.*TESSERA_DENSE_FUSED"):
            prepare(native_library=library)
        triton_mod = prepare()
        assert triton_mod.lane == LANE_TRITON
        triton_named = dict(triton_mod.named_tensors())
        assert not any(k.split(".")[-1].startswith("fused_") for k in triton_named)
        triton_actual = resident_storage_bytes([*triton_named.items(), ("route_scale", triton_mod.row_scale())])
        triton_priced = dense_resident_bytes_resident_mode(
            family, 2 * rows, cols, native_roles=layouts, backend="cuda",
            activation_contract=contract, lane="triton",
        )
        assert triton_priced == triton_actual


@pytest.mark.parametrize("backend,two_term,k", [
    ("sm_121", False, 32), ("sm_121", False, 128), ("sm_121", True, 256),
    ("gfx1201", False, 128), ("gfx1201", True, 256), ("gfx1201", False, 64)])
def test_dense_mx_written_and_resident_bytes(monkeypatch, backend, two_term, k):
    """Core Principle 1 for E4M3 MX dense modules (#3147): CUDA serves real MX wires on LANE_FUSED and
    gfx1201 on RDNA register-direct, each with the UE8M0 plane and no FP32 row scale, at the price
    ``serving_parts`` charges.  MX never keeps a Triton lane: every condition the fused or RDNA
    reader cannot serve refuses by name."""
    from tessera import routed_fused as rf
    from tessera.alphabet import E4M3_GRID
    from tessera.fused import pack_fused
    from tessera.rdna_regdirect_launch import LANE_RDNA_REGDIRECT
    from tessera.resident_pricing import RDNA_TILE_ROWS
    from tessera.serving import native_ops, native_window
    from tessera.serving.native_window import LANE_FUSED, prepare_dense_native_module
    from tessera.serving.residency import resident_storage_bytes
    from tessera.serving.scheme import parse_compact_blob_for_scheme
    from tessera.serving.sharding import plan_shard
    from tessera.serving_parts import dense_resident_bytes_resident_mode
    from tessera.window_geometry import TILE_ROWS

    rows, cols, rdna = 16, 512, backend.startswith("gfx")
    contract = "e4m3_per_row_unfloored_t2" if two_term else "fp8_per_token_dynamic"
    gen = torch.Generator().manual_seed(3147 + k)
    roles_spec = [("gate_proj", rows), ("up_proj", rows)]
    blob = pack_fused([(name, n, encode_linear(torch.randn(n, cols, generator=gen) * 0.02, name=name, grid=E4M3_GRID,
                                               q256=1024, scale_group_k=k, verify=False).blob)
                       for name, n in roles_spec])
    scheme = {"family": "TESSERA_FP8", "grid": "E4M3", "body": "WINDOW", "plane": "MX", "scale_group_k": k,
              "q256": 1024, "rows": 2 * rows, "columns": cols, "wire_bytes": len(blob),
              "roles": [[n, r] for n, r in roles_spec], "activation_contract": contract}
    real_supported = rf.fused_dense_window_supported
    cpu_repack(monkeypatch, backend)
    monkeypatch.setattr(native_window, "_warm_rdna_window_extensions", lambda *a: None)
    monkeypatch.setattr(native_ops, "require_native_fp8_quant", lambda *a: None)
    monkeypatch.setattr(rf, "smem_reason", lambda *a: None)
    monkeypatch.setattr("tessera.serving.backend.probed_platform_token", lambda *a, **kw: backend)
    monkeypatch.delenv(rf.ENV_TOGGLE_DENSE, raising=False)
    monkeypatch.setenv(rf.ENV_E4M3_MMA, "auto")

    class _Cuda:
        """A CUDA device the CPU planes compare equal to, so the real admission reads them."""
        type, index = "cuda", 0

        def __eq__(self, other):
            return True

        __hash__ = object.__hash__

    monkeypatch.setattr(rf, "fused_dense_window_supported",
                        lambda bundle, **kw: real_supported(types.SimpleNamespace(**vars(bundle), device=_Cuda()), **kw))
    compact = parse_compact_blob_for_scheme(blob, scheme, "audit.mx", device="cpu")
    plan = plan_shard("audit.mx", roles=roles_spec, columns=cols, out_partitions=[r for _, r in roles_spec],
                      in_size=cols, tp_rank=0, tp_size=1, input_size=cols, output_size=2 * rows)

    def prepare(**kw):
        return prepare_dense_native_module(compact, plan, family="TESSERA_FP8", device="cpu", two_term=two_term, **kw)

    if rdna and k not in (128, 256):
        with pytest.raises(ValueError, match="E4M3 MX refuses role 'gate_proj'.*128, 256"):
            prepare()
        return
    library = None if rdna else "e4m3mma"
    prepared = prepare(native_library=library)
    assert prepared.lane == (LANE_RDNA_REGDIRECT if rdna else LANE_FUSED) and prepared.is_mx
    with pytest.raises(GrammarError, match="MX"):
        prepared.row_scale()
    with pytest.raises(ValueError, match="decode-once"):
        prepared.attach_decoded(None)
    layouts = [{"rows": rows, "cols": cols, "rates": tuple(wire.metadata.rates), "window_bits": 14,
                "tile_rows": RDNA_TILE_ROWS if rdna else TILE_ROWS, "scale_group_k": k} for _, wire in compact]
    priced = dense_resident_bytes_resident_mode("TESSERA_FP8", 2 * rows, cols, native_roles=layouts,
                                                backend=backend if rdna else "cuda", activation_contract=contract,
                                                native_library=library)
    assert priced == resident_storage_bytes(prepared.named_tensors()) == prepared.packed_bytes()
    assert sum(t.numel() for name, t in prepared.named_tensors() if t.dtype == torch.uint8
               and name.endswith(("wscale", "scales"))) == 2 * rows * (cols // k)
    if rdna:
        return
    # Every condition the fused MX reader refuses is a refusal, never the Triton GEMM.
    who = "two-term dense FP8" if two_term else "audit.mx: E4M3 MX"
    with monkeypatch.context() as patch:
        patch.setenv(rf.ENV_TOGGLE_DENSE, "0")
        with pytest.raises(ValueError, match=f"{who} refuses.*TESSERA_DENSE_FUSED"):
            prepare()
    with monkeypatch.context() as patch:
        patch.setenv(rf.ENV_E4M3_MMA, "f16")
        with pytest.raises(ValueError, match=f"{who} refuses.*e4m3mma"):
            prepare()
    with monkeypatch.context() as patch:
        patch.setattr("tessera.serving.backend.probed_platform_token", lambda *a, **kw: "sm_90")
        if k < 128:
            with pytest.raises(ValueError, match=f"{who} refuses.*sm_90.*128.*256"):
                prepare()
        else:
            assert prepare().is_mx
    with monkeypatch.context() as patch:
        def unavailable(*_a):
            raise RuntimeError("compiler failure")
        patch.setattr(rf, "_ext", unavailable)
        with pytest.raises(RuntimeError, match=f"{who} refuses.*compiler failure"):
            prepare()


def test_window_completion_uses_one_zero_and_preserves_wire_bytes():
    from dataclasses import replace
    from tessera.alphabet import E4M3_GRID
    from tessera.trellis import ConvCode
    from tessera.unit_artifact import build_unit_artifact

    grid, q256 = E4M3_GRID, 1024
    recipe = wire_recipe(grid, q256)
    assert recipe.body is BodyKind.WINDOW
    weights = torch.randn(32, 64, generator=torch.Generator().manual_seed(2964))
    unit = tessera.encode.encode_unit(
        weights, grid, (4,) * 64, body=recipe.body, completion=0, scale_plane=recipe.scale_plane,
        window_bits=recipe.window_bits, window_sigma=recipe.window_sigma, window_seed=recipe.window_seed,
        channel_sigma=recipe.channel_sigma)
    bits = unit.completion_bits
    full = replace(unit, completion_bits=torch.zeros(weights.shape, dtype=torch.long))
    args = ("lm_head", grid, q256, ConvCode())
    assert build_unit_artifact(unit, *args)[2] == build_unit_artifact(full, *args)[2]
    assert torch.equal(bits, full.completion_bits)
    assert bits.stride() == (0, 0) and bits.untyped_storage().nbytes() == bits.element_size()


def test_initial_lut_preserves_price_and_served_values_after_transforms():
    from tessera.container import parse
    from tessera.footprint import account_terminal
    from tessera.unit_artifact import read_unit_artifact

    grid = next(g for g in SERIALISABLE_GRIDS.values() if g.name == "E2M1x2")
    weight = torch.randn(8, 64, generator=torch.Generator().manual_seed(3119))
    settings = dict(grid=grid, rotation=tessera.encode.RotationState.R_IN_ONLY, with_diagonals=True)
    scales, = export_module.prepare_initial_lut_scales([weight], **settings)
    for q in (384, 512):
        fresh = encode_linear(weight, q256=q, **settings)
        cached = encode_linear(weight, q256=q, initial_lut_scales=scales, **settings)
        assert fresh.blob == cached.blob
        art = parse(cached.blob)
        price = account_terminal(art.manifest, art.terminal, art.side_bytes, len(art.plane_region))
        assert price.payload_bpp == cached.bpp
        assert price.wire_bpp * cached.params == 8 * len(cached.blob)
        assert torch.equal(read_unit_artifact(cached.blob), read_unit_artifact(fresh.blob))


@pytest.mark.parametrize("half", (32, 64))
def test_a4_wide_scale_bytes_round_trip(half):
    result = _load().fragment_a4_hashes(half)
    for group in ("gate_up", "down"):
        label = f"fragment-a4-{group}/"
        assert result[label + "rdna_a4_resident_bytes"] == result[label + "rdna_a4_priced_bytes"]
        assert result[label + "rdna_a4_decode"] == result[label + "reference"]
        assert result[label + "rdna_a4_restored_body"] == result[label + "body"]


def test_per_class_scale_plane_storage():
    from dataclasses import replace

    from tessera.compact_prep import prepare_window_lut_compact
    from tessera.native_window_moe import WindowUnitAxis
    from tessera.routed_fused import grouped_class_view
    from tessera.routed_fused_e2m1 import TAIL_TUPLES, FusedRoutedE2M1MoE, fused_routed_e2m1_supported
    from tessera.serving.nvfp4_moe_route import _window_bundles
    from tessera.unit_codec import parse_compact_wire
    from tessera.window_gemm_grouped import prepare_grouped_window_gemm_from_soa
    from window_lut_reference import window_blob

    halves = (16, 64, 256)
    parts = {"w13": ("gate_proj", "up_proj"), "w2": ("down_proj",)}
    axes = {g: WindowUnitAxis(3, names, family="e2m1", scale_group_ks=dict.fromkeys(names, halves))
            for g, names in parts.items()}
    planes = []
    for i, k in enumerate(halves):
        wire = parse_compact_wire(window_blob(512, half=k, seed=i), device="cpu")
        unit = prepare_window_lut_compact(wire, device="cpu", tail=TAIL_TUPLES)
        planes.append(unit.scale_plane.flatten().clone())
        if not i:
            with pytest.raises(GrammarError, match="scale_group_k"):
                axes["w13"].put("gate_proj", 1, unit)
        for group, names in parts.items():
            for part in names:
                axes[group].put(part, i, unit)
    classes = [dict(start=i, end=i + 1, q256={"w13": [512, 512], "w2": [512]},
                    scale_group_k={"w13": [k, k], "w2": [k]}) for i, k in enumerate(halves)]
    stack = _window_bundles(axes, 3, classes)
    gate = stack.gate
    assert gate.expert_halves == halves
    assert torch.equal(gate.scale_plane_all, torch.cat(planes))
    for i, k in enumerate(halves):
        view = grouped_class_view(gate, i, i + 1)
        assert view.half == k and view.expert_halves is None
        assert torch.equal(view.scale_plane_all, planes[i][None])
    with pytest.raises(GrammarError, match="scale_group_k"):
        grouped_class_view(gate, 0, 2)
    for plane in (None, gate.scale_plane_all[:-1], gate.scale_plane_all[::2]):
        with pytest.raises(GrammarError, match="scale_group_k"):
            grouped_class_view(replace(gate, scale_plane_all=plane), 0, 1)
    for family, part in (("value", "gate"), ("e4m3", "gate"), ("e2m1", "unknown")):
        with pytest.raises(GrammarError, match="scale_group_ks"):
            WindowUnitAxis(3, ["gate"], family=family, scale_group_ks={part: halves})
    with pytest.raises(GrammarError, match="expert_halves"):
        prepare_grouped_window_gemm_from_soa(**dict(vars(gate), family="value"))
    assert "scale_group_k" in fused_routed_e2m1_supported(gate, stack.up, stack.down)
    with pytest.raises(GrammarError, match="scale_group_k"):
        FusedRoutedE2M1MoE.from_bundles(gate, stack.up, stack.down, two_term_act=True)
    classes[1]["scale_group_k"]["w2"] = [32]
    with pytest.raises(GrammarError, match="scale_group_k"):
        FusedRoutedE2M1MoE.from_bundles(gate, stack.up, stack.down, expert_classes=classes, two_term_act=True)
    for ks in ((16,), (16, 64, 256.), (16, True, 256), (16, 48, 256)):
        with pytest.raises(GrammarError):
            WindowUnitAxis(3, ["gate"], family="e2m1", scale_group_ks={"gate": ks})
        with pytest.raises(GrammarError):
            prepare_grouped_window_gemm_from_soa(**dict(vars(gate), expert_halves=ks))
    for bad in (gate.scale_plane_all[:-1], gate.scale_plane_all[None], gate.scale_plane_all.int()):
        with pytest.raises(GrammarError, match="scale_plane_all"):
            prepare_grouped_window_gemm_from_soa(**dict(vars(gate), scale_plane_all=bad))
    uniform = dict(vars(gate), expert_halves=(16,) * 3, scale_plane_all=planes[0].repeat(3, 1))
    assert prepare_grouped_window_gemm_from_soa(**uniform).expert_halves is None
    with pytest.raises(GrammarError, match="half"):
        prepare_grouped_window_gemm_from_soa(**dict(uniform, half=32))


def test_mx_widths_price_the_materialized_words():
    from tessera import calculator, container, decode, manifest
    from tessera.alphabet import E4M3_GRID
    from tessera.unit_codec import parse_unit_artifact

    w = torch.randn(4, 512, generator=torch.Generator().manual_seed(443))
    w[:, 256:] *= 64
    profiles = set()
    for k in (32, 64, 128, 256):
        blob = encode_linear(w, grid=E4M3_GRID, q256=1024, scale_group_k=k, window_bits=8).blob
        parsed = parse_unit_artifact(blob)
        m = parsed.manifest
        assert m.schema_minor == 8 and m.geometry.group_weights == k and m.geometry.half_weights == 16
        profiles.add(m.encoder_profile_id)
        price = calculator.terminal_rate(1024, 4, 512, cap=8, window_bits=8, group_weights=k)
        assert price == container.parse(blob).terminal.exact_bpp
        tile, scales = decode.materialize_mxfp8(parsed.unit, E4M3_GRID, None)
        assert scales.shape == (4, 512 // k) and scales.dtype == torch.uint8
        assert torch.equal(decode.mxfp8_dequantize(tile, scales),
                           decode.reconstruct_unit(parsed.unit, E4M3_GRID, None))
    assert len(profiles) == len(manifest.MX_SCALE_GROUP_KS)


def test_mx_dense_resident_plane_replaces_both_channel_scales():
    from tessera.serving_parts import dense_resident_bytes_resident_mode

    role = dict(rows=256, cols=512, rates=(4,) * 512, window_bits=14, tile_rows=512)
    for backend, lane, tied in (("cuda", "fused", False), ("cuda", "triton", False),
                                ("cuda", None, True), ("gfx1201", None, False), ("gfx1201", None, True)):
        def price(roles):
            return dense_resident_bytes_resident_mode("TESSERA_FP8", 256 * len(roles), 512,
                    native_roles=roles if backend == "cuda" else [dict(r, tile_rows=64) for r in roles],
                    backend=backend, tied_vocab=tied, native_library="e4m3mma" if backend == "cuda" else None, lane=lane)
        mx = dict(role, scale_group_k=256)
        assert price([mx]) == price([role]) - (1 if tied else 2) * 256 * 4 + 256 * 2
        if not tied:
            with pytest.raises(ValueError, match="scale_group_k"):
                price([mx, role])


#: MCW1 rows of the matrix: uniform and 2-band units of both kinds. 130 rows pad to 192, so TP2
#: holds 96 + 34 rows and TP4 48 + 48 + 34 + 0. The splits fall inside TP2 rank 0 (40), on the
#: TP2 cut (96) and inside TP2 rank 1 (110), with k_hot below and above k_cold.
MCW1_ENTRIES = {
    "kind0_k5": {"body": "MCW1", "kind": 0, "k": 5, "alpha": 1.0},
    "kind1_k3": {"body": "MCW1", "kind": 1, "k": 3, "alpha": 0.25},
    "kind1_split40": {"body": "MCW1", "kind": 1, "k_hot": 2, "k_cold": 6, "split_row": 40, "target_bpw": 8.0},
    "kind1_split96": {"body": "MCW1", "kind": 1, "k_hot": 7, "k_cold": 3, "split_row": 96, "alpha": 0.3},
    "kind0_split110": {"body": "MCW1", "kind": 0, "k_hot": 6, "k_cold": 2, "split_row": 110, "alpha": 0.75},
}


@pytest.mark.parametrize("entry", MCW1_ENTRIES.values(), ids=MCW1_ENTRIES)
def test_mcw1_vocab_rank_bytes_are_priced_written_and_served_at_tp_1_2_4(entry):
    """tessera#3175: each vLLM vocabulary rank's MCW1 price is the bytes of its ``O(1)`` row slice and
    the bytes its shard holds, and the shard gathers the unit's rows bit-exact, on CPU and on the GPU
    (eager and graph replay) when there is one."""
    from tessera.embedding_export import Mcw1EmbeddingPlan, pack_embedding
    from tessera.fused import parse_fused
    from tessera.mcw1 import decode_mcw1, encode_mcw1
    from tessera.mcw1_plan import mcw1_bands, normalize_mcw1_entry
    from tessera.mcw1_wire import mcw1_carry_payload_bytes, mcw1_slice_resident_bytes
    from tessera.resident_pricing import mcw1_rank_resident_bytes
    from tessera.serving.embedding import MCW1EmbeddingShard
    from tessera.serving.storage import resident_storage_bytes
    from tessera.vocab_geometry import embedding_partition

    rows, cols = 130, 64
    recipe = normalize_mcw1_entry(entry, "model.embed_tokens.weight")
    weight = torch.randn(rows, cols, generator=torch.Generator().manual_seed(3175)).bfloat16()
    scale = {key: recipe[key] for key in ("alpha", "target_bpw") if key in recipe}
    raw = encode_mcw1(weight, kind=recipe["kind"], **mcw1_bands(recipe), **scale)
    reference = decode_mcw1(raw)
    assert (mcw1_carry_payload_bytes(raw, 0, rows) > 0) == (recipe["kind"] == 1)
    bands = {key: recipe[key] for key in ("kind", "k_hot", "k_cold", "split_row")}
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for tp in (1, 2, 4):
        blob, scheme, record, twin = pack_embedding(raw, Mcw1EmbeddingPlan(recipe, rows, cols), fit_tp=tp,
                                                    stock_twin=True)
        member, = parse_fused(blob.numpy().tobytes())
        assert member.blob == raw and scheme["wire_bytes"] == blob.numel() and torch.equal(twin, reference)
        ranks = [embedding_partition(rows, tp, rank)[1:] for rank in range(tp)]
        carry = [mcw1_carry_payload_bytes(raw, start, stop) for start, stop in ranks]
        written = [mcw1_slice_resident_bytes(raw, start, stop) for start, stop in ranks]
        priced = mcw1_rank_resident_bytes(rows, cols, tp, **bands,
                                          carry_blob_bytes_by_rank=carry if recipe["kind"] else None)
        assert record["resident_bytes_by_rank"] == priced == written
        assert sum(carry) == mcw1_carry_payload_bytes(raw, 0, rows)
        assert record["resident_bytes_resident_mode"] == mcw1_slice_resident_bytes(raw, 0, rows)
        assert record.get("carry_blob_bytes_by_rank") == (carry if recipe["kind"] else None)
        assert (0 in written) == (tp == 4)  # the fourth TP4 rank holds no rows and no bytes
        for device in devices:
            for (start, stop), price in zip(ranks, priced):
                shard = MCW1EmbeddingShard(raw, start, stop, device, torch.bfloat16)
                assert resident_storage_bytes(shard.named_buffers()) == price
                ids = torch.tensor([[0, stop - start - 1], [(stop - start) // 2, 1]], device=device)
                local = torch.arange(stop - start, device=device)
                if stop == start:
                    assert shard(ids).shape == (2, 2, cols) and not shard(ids).any()
                    continue
                assert torch.equal(shard(local).cpu(), reference[start:stop])
                assert torch.equal(shard(ids).cpu(), reference[ids.cpu() + start])
                if device == "cuda":
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        captured = shard(ids)
                    ids.copy_(ids.flip([0]))
                    graph.replay()
                    assert torch.equal(captured.cpu(), reference[ids.cpu() + start])


#: Exported MCW1 rows: (plan entry, whether the unit carries). A large scale leaves a kind 1 unit with no carry.
MCW1_EXPORTS = {
    "kind0_k5": ({"body": "MCW1", "kind": 0, "k": 5, "alpha": 1.0}, False),
    "kind0_two_band": ({"body": "MCW1", "kind": 0, "k_hot": 2, "k_cold": 6, "split_row": 110, "alpha": 0.75}, False),
    "kind1_carries": ({"body": "MCW1", "kind": 1, "k": 3, "alpha": 0.25}, True),
    "kind1_no_carries": ({"body": "MCW1", "kind": 1, "k": 8, "alpha": 1.0}, False),
    "kind1_two_band": ({"body": "MCW1", "kind": 1, "k_hot": 7, "k_cold": 3, "split_row": 96, "alpha": 0.3}, True),
    "kind1_two_band_bpw": (
        {"body": "MCW1", "kind": 1, "k_hot": 7, "k_cold": 3, "split_row": 40, "target_bpw": 9.0}, True),
}


@pytest.mark.parametrize(("entry", "carries"), MCW1_EXPORTS.values(), ids=MCW1_EXPORTS)
def test_mcw1_exported_vocab_is_priced_written_and_served_through_the_plugin_at_tp_1_2_4_8(
        tmp_path, monkeypatch, entry, carries):
    """tessera#3175 (Codex R1 P1): an exported MCW1 vocabulary, read back from its safetensors shard and loaded
    through ``TesseraConfig`` at each TP cut, records its exact scheme and role metadata, keeps no parameter,
    no staged ``wire_bytes`` attribute and no buffer the method does not declare, holds exactly its manifest's
    and the pricing leaf's bytes on every rank (empty tail ranks included), refuses FP16 and projection, stamps
    its route decoder and symbol, and gathers the decode of the written unit bit-exact (eager and graph replay)."""
    import json

    from _mcw1_export import COLS, KEY, ROWS, TARGET, export_mcw1, tessera_config, unit_of, vocab_rank, written_wire
    from tessera.mcw1 import decode_mcw1
    from tessera.mcw1_wire import mcw1_carry_payload_bytes, parse_mcw1_header
    from tessera.resident_pricing import mcw1_rank_resident_bytes, vocab_rank_rows
    from tessera.serving import lane
    from tessera.serving.storage import resident_storage_bytes
    from tessera.serving.telemetry import DECODERS
    from tessera.serving_plan import normalize_mcw1_entry

    recipe = normalize_mcw1_entry(entry, KEY)
    bands = {key: recipe[key] for key in ("kind", "k_hot", "k_cold", "split_row")}
    scale = {key: recipe[key] for key in ("alpha", "target_bpw") if key in recipe}
    source = torch.tensor([129, 120, 119, 96, 95, 48, 47, 40, 39, 24, 1, 0])
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    try:
        for tp in (1, 2, 4, 8):
            _, out, weight = export_mcw1(tmp_path, monkeypatch, entry, fit_tp=tp, out=f"tp{tp}")
            wire, unit = written_wire(out), unit_of(out)
            header = parse_mcw1_header(unit)
            assert (header.N, header.D, header.kind, header.k_hot, header.k_cold, header.split_row) == (
                ROWS, COLS, *bands.values())
            reference = decode_mcw1(unit)
            assert not torch.equal(reference, weight)  # a lossy body, so the comparison is with its own decode
            carry = [mcw1_carry_payload_bytes(unit, start, stop) for start, stop in vocab_rank_rows(ROWS, tp)]
            assert (sum(carry) > 0) == carries
            priced = mcw1_rank_resident_bytes(ROWS, COLS, tp, **bands,
                                              carry_blob_bytes_by_rank=carry if recipe["kind"] else None)
            manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
            record = manifest["modules"][TARGET]
            assert record["resident_bytes_by_rank"] == priced
            assert ("carry_blob_bytes_by_rank" in record) == bool(recipe["kind"])
            assert record.get("carry_blob_bytes_by_rank") == (carry if recipe["kind"] else None)
            assert {key: record[key] for key in (*bands, *scale, "family", "body", "wire_bytes", "container_bytes")} == {
                **bands, **scale, "family": "TESSERA_MCW1", "body": "MCW1", "wire_bytes": len(unit),
                "container_bytes": wire.numel()}
            role, = record["roles"]
            assert (role["tensor"], role["role"], role["wire_bytes"], role["blob_bytes"]) == (
                KEY, "embed_tokens", len(unit), len(unit))
            assert role["wire_bpp"] == 8.0 * wire.numel() / (ROWS * COLS)
            assert [row["items"]["embedding_gather_bytes"] for row in manifest["totals"]["per_rank"]["ranks"]] == priced
            assert (0 in priced) == (tp >= 4)  # 130 rows leave the last TP4 rank and two TP8 ranks empty
            qconfig = json.loads((out / "config.json").read_text())["quantization_config"]
            group, = qconfig["config_groups"].values()
            assert group["targets"] == [TARGET] and qconfig["quant_method"] == "tessera"
            assert group["scheme"] == {"structure": "embedding_gather", "tp_axis": "column", "family": "TESSERA_MCW1",
                                       "body": "MCW1", **bands, "rows": ROWS, "columns": COLS,
                                       "roles": [["embed_tokens", ROWS]], "wire_bytes": wire.numel()}
            assert "grid" not in record and "q256" not in record and "grid" not in group["scheme"]
            assert "q256" not in group["scheme"]
            for device in devices:
                with monkeypatch.context() as patch:
                    config_type, vocab = tessera_config(patch, tp)
                    dispatch = config_type.from_config(qconfig)
                    ids = source.to(device)
                    layers, gathered = [], torch.zeros(len(ids), COLS, dtype=torch.bfloat16, device=device)
                    for rank in range(tp):
                        layer, width = vocab_rank(vocab, rank, tp)
                        method = layer.quant_method = dispatch.get_quant_method(layer, TARGET)
                        with pytest.raises(ValueError, match="bfloat16"):
                            method.create_weights(layer, COLS, [width], COLS, width * tp, torch.float16,
                                                  torch.Tensor.copy_)
                        method.create_weights(layer, COLS, [width], COLS, width * tp, torch.bfloat16,
                                              torch.Tensor.copy_)
                        layer.wire_bytes.weight_loader(layer.wire_bytes, wire)
                        layer.wire_bytes.data = layer.wire_bytes.data.to(device)
                        method.process_weights_after_loading(layer)
                        resident = list(method.resident_tensors(layer))
                        assert list(layer.named_parameters()) == [] and not hasattr(layer, "wire_bytes")
                        assert sorted((name.removeprefix("gather."), t.data_ptr()) for name, t in layer.named_buffers()) \
                            == sorted((name, t.data_ptr()) for name, t in resident)
                        assert sum(t.numel() * t.element_size() for _, t in resident) \
                            == resident_storage_bytes(resident) == record["resident_bytes_by_rank"][rank] == priced[rank]
                        assert all(t.device.type == device for _, t in resident)
                        gathered += layer(input_=ids)
                        if layer.gather.rows:
                            assert layer._tessera_route_decoder == layer.gather.decoder
                            assert layer.gather.decoder in DECODERS
                            assert layer._tessera_route_symbol == "MCW1Embedding.forward"
                        with pytest.raises(ValueError, match="cannot project"):
                            method.apply(layer, torch.zeros(1, COLS))
                        layers.append(layer)
                    assert torch.equal(gathered.cpu(), reference[source])
                    if device == "cuda":
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            captured = sum(layer(input_=ids) for layer in layers)
                        ids.copy_(source.flip([0]).to(device))
                        graph.replay()
                        assert torch.equal(captured.cpu(), reference[source.flip([0])])
    finally:
        lane.reset_for_tests()
