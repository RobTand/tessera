"""Rank-local byte spans build the shard ``slice_unit`` cuts (tessera#2912).

One blob serves TP=1, 2, 4 and 8.  Each rank reads only the spans
``tp_byte_slices`` plans and builds its unit with ``tp_assemble``.  The proof
is a POISON test: every byte of the backing store outside the rank's spans is
random, so a reader that touched one would build a different unit.  The
control poisons a byte inside a span and the result moves.

The units are encoded on CPU, so no case needs a device.  They cover both
bodies (WINDOW, TCQ span 2), all four scale planes (CHANNEL, LUT, S6B, MX),
the segment-2a diagonals, arity 2, mixed rate schedules, a halo clipped by
row 0 and a halo at full depth.
"""
from __future__ import annotations

import dataclasses
from importlib.util import find_spec
import os
import random
import subprocess
import sys

import pytest

from artifact_fixtures import make_artifact
from tessera.alphabet import E2M1_GRID, E4M3_GRID, tuple_grid
from tessera.container import parse_head
from tessera.errors import GrammarError, SchemaError
from tessera.manifest import BodyKind, RotationState, ScalePlaneKind
from tessera.shared_alphabet import strip_shared_alphabet
from tessera.trellis import ConvCode
from tessera.tp_byte_slices import (HALO_PLANE, SHARED_PLANES, halo_steps, plan_segments,
                                    plan_tp_byte_slices, rank_window)

HAS_TORCH = find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="encoding and assembly need torch")
if HAS_TORCH:
    import torch

    from tessera.decode import reconstruct_unit
    from tessera.export import encode_linear, tcq_cap_q256
    from tessera.serving.sharding import (AXIS_COLUMNS, AXIS_ROWS, ShardPlan, RoleShard,
                                          _shard_unit_for_rank, plan_shard, role_byte_spans,
                                          shard_parsed_roles, shard_role_from_spans)
    from tessera.slicing import can_shard, slice_unit
    from tessera.tp_assemble import assemble_rank_unit_from_spans
    from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact, read_unit_artifact
    from tessera.unit_codec import parse_compact_wire

TPS = (2, 4, 8)
AXES = ("row", "column")

#: ``label -> (grid, q256, rows, cols, encode keywords)``.  Mixed rates where
#: the q256 is fractional per code: 1088 (4.25), E2M1x2 448 (3.5), E2M1 320 (1.25).
CASES = {
    "e4m3-1088/window-channel": (E4M3_GRID, 1088, 64, 512, {}),
    "e2m1x2-448/window-lut": (tuple_grid(E2M1_GRID, 2), 448, 32, 512, {}),
    "e2m1-320/tcq-lut": (E2M1_GRID, 320, 64, 512, {}),
    "e2m1-256/tcq-s6b": (E2M1_GRID, 256, 64, 512, {"scale_plane": ScalePlaneKind.S6B}),
    "e4m3-1024/window-mx": (E4M3_GRID, 1024, 64, 512, {"scale_plane": ScalePlaneKind.MX}),
    "e2m1-256/tcq-diag": (E2M1_GRID, 256, 64, 512, {"with_diagonals": True}),
}


@pytest.fixture(scope="module")
def blobs():
    pytest.importorskip("torch")
    out = {}
    for label, (grid, q256, rows, cols, extra) in CASES.items():
        torch.manual_seed(sum(map(ord, label)))
        out[label] = encode_linear(torch.randn(rows, cols), grid=grid, q256=q256, scale_refit=0,
                                   trellis_weighting="scale", **extra).blob
    return out


def _cuts(blobs):
    for label, blob in blobs.items():
        parsed = parse_unit_artifact(blob)
        for axis in AXES:
            for tp in TPS:
                if can_shard(parsed, tp, axis):
                    yield label, blob, parsed, axis, tp


def _fetch(backing: bytes, spans):
    return {span: backing[span.offset_bytes:span.offset_bytes + span.length_bytes] for span in spans}


def _poisoned(blob: bytes, spans, seed: int) -> bytes:
    """``blob`` with every byte no span names replaced by a random byte."""
    keep = bytearray(len(blob))
    for span in spans:
        keep[span.offset_bytes:span.offset_bytes + span.length_bytes] = b"\x01" * span.length_bytes
    noise = random.Random(seed).randbytes(len(blob))
    return bytes(b if k else n for b, k, n in zip(blob, keep, noise))


def _same(got, want) -> "list[str]":
    """The ``SlicedUnit`` fields on which ``got`` and ``want`` differ."""
    bad = []
    for field in dataclasses.fields(want):
        a, b = getattr(got, field.name), getattr(want, field.name)
        if isinstance(b, torch.Tensor):
            same = isinstance(a, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
        elif dataclasses.is_dataclass(b):
            same = all(torch.equal(getattr(a, f.name), getattr(b, f.name))
                       for f in dataclasses.fields(b))
        else:
            same = a == b
        if not same:
            bad.append(field.name)
    return bad


def test_the_cases_cover_both_bodies_every_scale_plane_and_both_halo_depths(blobs):
    """Pin the rule: the expected sets come from the enums, not from a list."""
    heads = [parse_head(blob).manifest for blob in blobs.values()]
    assert {m.body for m in heads} == set(BodyKind)
    assert {m.scale_plane.kind for m in heads} == set(ScalePlaneKind)
    assert any(len(set(m.rates)) > 1 for m in heads)
    depths = set()
    for _label, _blob, parsed, axis, tp in _cuts(blobs):
        if axis != "row":
            continue
        manifest = parsed.manifest
        arity = parsed.grid.arity
        rows = manifest.geometry.rows
        for rank in range(1, tp):
            s0 = rank_window(rows, rank, tp)[0] // arity
            full = halo_steps(manifest, max(manifest.rates), rows)
            depths.add("clipped" if halo_steps(manifest, max(manifest.rates), s0) < full else "full")
    assert depths == {"clipped", "full"}


def test_each_rank_builds_the_cut_from_its_spans_alone(blobs):
    """The poison test, over every cut ``can_shard`` admits on every case."""
    count = 0
    for label, blob, parsed, axis, tp in _cuts(blobs):
        full = reconstruct_unit(parsed.unit, parsed.forests, parsed.code)
        for rank in range(tp):
            spans = plan_tp_byte_slices(blob, axis=axis, tp_rank=rank, tp_size=tp)
            backing = _poisoned(blob, spans, seed=rank * 31 + tp)
            got = assemble_rank_unit_from_spans(blob[:spans[0].length_bytes], _fetch(backing, spans),
                                                axis=axis, tp_rank=rank, tp_size=tp)
            lo, hi = rank_window(full.shape[0 if axis == "row" else 1], rank, tp)
            cut = {"rows": (lo, hi)} if axis == "row" else {"cols": (lo, hi)}
            want = slice_unit(parsed, **cut)
            where = f"{label} {axis} tp={tp} rank={rank}"
            assert not _same(got.unit, want), f"{where}: fields {_same(got.unit, want)} differ"
            window = full[lo:hi] if axis == "row" else full[:, lo:hi]
            assert torch.equal(reconstruct_unit(got.unit, got.forests, got.code), window), where
            written = [build_unit_artifact(unit, "shard", parsed.forests, parsed.manifest.branch.root_q256,
                                           parsed.code or ConvCode(), fixture_id=None)[2]
                       for unit in (got.unit, want)]
            assert written[0] == written[1], f"{where}: the written shard bytes differ"
            count += 1
    assert count >= len(CASES) * len(AXES)


def test_a_poisoned_byte_inside_a_span_moves_the_unit(blobs):
    """The control: the poison test can fail.  One flipped bit in the rank's
    own BODY span makes the built unit differ from the cut."""
    blob = blobs["e4m3-1088/window-channel"]
    parsed = parse_unit_artifact(blob)
    spans = plan_tp_byte_slices(blob, axis="row", tp_rank=1, tp_size=2)
    body = next(span for span in spans if span.plane == "body")
    fetched = _fetch(blob, spans)
    fetched[body] = bytes([fetched[body][0] ^ 0x80]) + fetched[body][1:]
    got = assemble_rank_unit_from_spans(blob, fetched, axis="row", tp_rank=1, tp_size=2)
    rows = parsed.manifest.geometry.rows
    assert "body_bits" in _same(got.unit, slice_unit(parsed, rows=(rows // 2, rows)))


def _bytes(segments, keep):
    """``{byte: partial}`` over the segments ``keep`` admits; ``partial`` when
    the segment's bits cover only part of the byte (a straddle byte)."""
    out = {}
    for segment in segments:
        if not keep(segment):
            continue
        first, start = segment.span.offset_bytes, segment.bit_skip
        end = start + segment.bit_len
        for byte in range(first, first + segment.span.length_bytes):
            low, high = 8 * (byte - first), 8 * (byte - first) + 8
            out[byte] = out.get(byte, False) or low < start or high > end
    return out


def test_a_rank_reads_another_ranks_bytes_only_in_its_halo(blobs):
    """Outside its halo, a rank shares with another rank only replicated spans
    and straddle bytes, and together the ranks read every byte of the blob.
    The halo reads only rows above the rank's own."""
    for label, blob, _parsed, axis, tp in _cuts(blobs):
        plans = [plan_segments(blob, axis=axis, tp_rank=rank, tp_size=tp) for rank in range(tp)]
        replicated = set.intersection(*({(s.span.plane, s.span.offset_bytes, s.span.length_bytes)
                                         for s in plan} for plan in plans))

        def own(s):
            return (s.span.plane != HALO_PLANE and
                    (s.span.plane, s.span.offset_bytes, s.span.length_bytes) not in replicated)

        cut = [_bytes(plan, own) for plan in plans]
        halo = [_bytes(plan, lambda s: s.span.plane == HALO_PLANE) for plan in plans]
        for rank in range(tp):
            for other in range(rank + 1, tp):
                shared = cut[rank].keys() & cut[other].keys()
                whole = {b for b in shared if not (cut[rank][b] and cut[other][b])}
                assert not whole, f"{label} {axis} tp={tp}: ranks {rank} and {other} both read {len(whole)} whole bytes"
            above = set().union(*(cut[j].keys() for j in range(rank + 1)))
            outside = halo[rank].keys() - above
            assert not outside, f"{label} {axis} tp={tp}: rank {rank}'s halo reads {len(outside)} bytes below its rows"
        read = set().union(*(plan_bytes.keys() for plan_bytes in cut + halo),
                           *(_bytes(plan, lambda s: not own(s)).keys() for plan in plans))
        assert read == set(range(len(blob))), f"{label} {axis} tp={tp}: {len(blob) - len(read)} bytes no rank reads"


def test_the_spans_tile_the_cut_planes_with_no_padding(blobs):
    """Rank spans of the cut planes add up to the plane bytes plus partial bytes.

    Every planned span is the exact bits of a plane rounded out to whole
    bytes, so the only bytes read beyond the bits are the partial bytes at
    the ends; no byte of the wire is added for alignment.
    """
    for label, blob, _parsed, axis, tp in _cuts(blobs):
        for rank in range(tp):
            for segment in plan_segments(blob, axis=axis, tp_rank=rank, tp_size=tp):
                rounding = 8 * segment.span.length_bytes - segment.bit_len
                assert 0 <= rounding < 16 and segment.bit_skip < 8, (label, axis, tp, segment)


def test_tp1_is_one_span_and_the_full_parse(blobs):
    blob = blobs["e2m1-320/tcq-lut"]
    (span,) = plan_tp_byte_slices(blob, axis="row", tp_rank=0, tp_size=1)
    assert (span.plane, span.offset_bytes, span.length_bytes) == ("whole", 0, len(blob))
    got = assemble_rank_unit_from_spans(blob, {span: blob}, axis="row", tp_rank=0, tp_size=1)
    parsed = parse_unit_artifact(blob)
    assert not _same(got.unit, parsed.unit)
    bad = bytearray(blob)
    bad[-1] ^= 1
    with pytest.raises(Exception, match="digest"):
        assemble_rank_unit_from_spans(blob, {span: bytes(bad)}, axis="row", tp_rank=0, tp_size=1)


def test_the_planner_admits_exactly_the_cuts_can_shard_admits(blobs):
    for label, blob in blobs.items():
        parsed = parse_unit_artifact(blob)
        for axis in AXES:
            for tp in (2, 3, 4, 5, 8, 16, 64):
                try:
                    plan_tp_byte_slices(blob, axis=axis, tp_rank=0, tp_size=tp)
                    planned = True
                except GrammarError:
                    planned = False
                assert planned == can_shard(parsed, tp, axis), (label, axis, tp)


@pytest.mark.parametrize("request_, message", [
    (dict(axis="row", tp_rank=2, tp_size=2), "not a rank"),
    (dict(axis="diagonal", tp_rank=0, tp_size=2), "axis is one of"),
    (dict(axis="whole", tp_rank=0, tp_size=2), "not 'whole'"),
    (dict(axis="row", tp_rank=0, tp_size=3), "granularity"),
])
def test_an_impossible_request_is_refused_by_name(blobs, request_, message):
    with pytest.raises(GrammarError, match=message):
        plan_tp_byte_slices(blobs["e4m3-1088/window-channel"], **request_)


@pytest.mark.parametrize("field,value", [
    *(("tp_rank", v) for v in (False, 0.9, "0", -1, 1)),
    *(("tp_size", v) for v in (True, 1.9, "1", -1, 0)),
    *(("base_offset", v) for v in (True, 1.9, "1", -1)),
])
def test_span_bounds_are_exact_integers(field, value):
    blob = make_artifact()[2]
    args = dict(axis="row", tp_rank=0, tp_size=1)
    args[field] = value
    with pytest.raises(GrammarError, match=field):
        plan_tp_byte_slices(blob, **args)
    if HAS_TORCH:
        with pytest.raises(GrammarError, match=field):
            assemble_rank_unit_from_spans(blob, {}, **args)


def test_rotated_unit_is_refused_without_torch():
    head = parse_head(make_artifact()[2])
    branch = dataclasses.replace(head.manifest.branch, rotation=RotationState.R_IN_ONLY)
    rotated = dataclasses.replace(head, manifest=dataclasses.replace(head.manifest, branch=branch))
    with pytest.raises(GrammarError, match="R_IN_ONLY rotation is a 32-column block"):
        plan_tp_byte_slices(rotated, axis="row", tp_rank=0, tp_size=2)


@pytest.mark.parametrize("case", ["extra", "nonmapping", "nonbuffer", "short"])
def test_fetched_is_exactly_the_planned_buffers(blobs, case):
    blob = blobs["e2m1-320/tcq-lut"]
    args = dict(axis="column", tp_rank=0, tp_size=2)
    spans = plan_tp_byte_slices(blob, **args)
    fetched = _fetch(blob, spans)
    span = spans[-1]
    if case == "extra":
        fetched[dataclasses.replace(span, unit_id="foreign")] = fetched[span]
        message = "unexpected.*foreign"
    elif case == "nonmapping":
        fetched = list(fetched.items())
        message = "fetched"
    elif case == "nonbuffer":
        fetched[span] = list(fetched[span])
        message = "bytes-like"
    else:
        fetched[span] = fetched[span][1:]
        message = "not fetched whole"
    with pytest.raises(GrammarError, match=message):
        assemble_rank_unit_from_spans(blob, fetched, **args)


@needs_torch
@pytest.mark.parametrize("tp", [3, 5])
@pytest.mark.parametrize("axis", AXES)
def test_full_rate_tcq_odd_world_matches_every_cut(axis, tp):
    weights = torch.randn(16 * tp, 32 * tp, generator=torch.Generator().manual_seed(tp))
    blob = encode_linear(weights, grid=E2M1_GRID, q256=tcq_cap_q256(E2M1_GRID),
                         scale_refit=0, trellis_weighting="scale").blob
    parsed = parse_unit_artifact(blob)
    assert parsed.manifest.body is BodyKind.TCQ and parsed.unit.completion_limit is None
    width = 16 if axis == "row" else 32
    for rank in range(tp):
        args = dict(axis=axis, tp_rank=rank, tp_size=tp)
        fetched = _fetch(memoryview(blob), plan_tp_byte_slices(blob, **args))
        got = assemble_rank_unit_from_spans(blob, fetched, **args).unit
        cut = (rank * width, (rank + 1) * width)
        want = slice_unit(parsed, **({"rows": cut} if axis == "row" else {"cols": cut}))
        assert got.completion_limit is want.completion_limit is None
        assert not _same(got, want), (rank, _same(got, want))


def test_a_shard_and_a_truncated_blob_and_a_missing_span_are_refused(blobs):
    blob = blobs["e2m1-256/tcq-s6b"]
    parsed = parse_unit_artifact(blob)
    shard = slice_unit(parsed, rows=(32, 64))
    shard_blob = build_unit_artifact(shard, "s", parsed.forests, parsed.manifest.branch.root_q256,
                                     parsed.code, fixture_id=None)[2]
    with pytest.raises(GrammarError, match="already a shard"):
        plan_tp_byte_slices(shard_blob, axis="row", tp_rank=0, tp_size=2)
    spans = plan_tp_byte_slices(blob, axis="column", tp_rank=1, tp_size=2)
    fetched = _fetch(blob, spans)
    fetched.pop(spans[-1])
    with pytest.raises(GrammarError, match="not fetched whole"):
        assemble_rank_unit_from_spans(blob, fetched, axis="column", tp_rank=1, tp_size=2)


@needs_torch
def test_a_released_unit_is_refused_by_name():
    from tessera.encode import encode_unit
    from tessera.export import _plan_for, wire_recipe
    from tessera.trellis import ConvCode

    torch.manual_seed(3)
    recipe = wire_recipe(E2M1_GRID, 256)
    rates, forests = _plan_for(E2M1_GRID, 256, 512, recipe.body, None)
    unit = encode_unit(torch.randn(32, 512) * 0.02, forests, rates, ConvCode(memory=6),
                       completion=0, released_positions=16, span=recipe.span,
                       scale_plane=recipe.scale_plane, body=recipe.body, scale_refit=0)
    blob = build_unit_artifact(unit, "rel", forests, 256, ConvCode(memory=6), fixture_id=None)[2]
    with pytest.raises(GrammarError, match="RELEASE holds"):
        plan_tp_byte_slices(blob, axis="column", tp_rank=0, tp_size=2)


def _plan(rows, cols, axis, rank, tp, shards=None):
    shards = tp if shards is None else shards
    extent = rows if axis == AXIS_ROWS else cols
    width = extent // shards
    index = rank // (tp // shards)
    role = RoleShard("weight", extent, index * width, (index + 1) * width, shards)
    return ShardPlan("m", rows, cols, rows if axis == AXIS_COLUMNS else width,
                     cols if axis == AXIS_ROWS else width, rank, tp, axis, (role,))


def test_the_serving_seam_builds_from_spans_what_it_cuts_from_the_whole_blob(blobs):
    """``shard_role_from_spans`` is ``shard_parsed_roles`` without the whole
    blob, and a replicated role (two ranks per shard) asks for the role's own
    shard index and count, never the process rank (#32)."""
    blob = blobs["e4m3-1088/window-channel"]
    parsed = parse_unit_artifact(blob)
    rows, cols = parsed.manifest.geometry.rows, parsed.manifest.geometry.columns
    for plan in (_plan(rows, cols, AXIS_ROWS, 3, 4), _plan(rows, cols, AXIS_ROWS, 3, 4, shards=2),
                 _plan(rows, cols, AXIS_COLUMNS, 1, 2)):
        role = plan.roles[0]
        spans = role_byte_spans(blob, plan, role)
        assert {span.tp_size for span in spans} == {role.shards}
        got = shard_role_from_spans(blob, _fetch(blob, spans), plan, role)
        (_name, want), = shard_parsed_roles([("weight", parsed)], plan)
        assert not _same(got.unit, want.unit)
        assert got.manifest.manifest_digest() == want.manifest.manifest_digest()


def test_rank_matmuls_equal_the_tp1_decode_sliced(blobs):
    """Served-matmul parity on CPU: each rank's ``x @ W_r.T`` equals the same
    product over the same slice of the TP=1 decode, bit for bit."""
    generator = torch.Generator().manual_seed(7)
    for label, blob, parsed, axis, tp in _cuts(blobs):
        full = reconstruct_unit(parsed.unit, parsed.forests, parsed.code).float()
        x = torch.randn(5, full.shape[1], generator=generator)
        for rank in range(tp):
            spans = plan_tp_byte_slices(blob, axis=axis, tp_rank=rank, tp_size=tp)
            got = assemble_rank_unit_from_spans(blob, _fetch(blob, spans), axis=axis,
                                                tp_rank=rank, tp_size=tp)
            weight = reconstruct_unit(got.unit, got.forests, got.code).float()
            lo, hi = rank_window(full.shape[0 if axis == "row" else 1], rank, tp)
            if axis == "row":
                assert torch.equal(x @ weight.T, x @ full[lo:hi].T), (label, axis, tp, rank)
            else:
                assert torch.equal(x[:, lo:hi] @ weight.T, x[:, lo:hi] @ full[:, lo:hi].T), (
                    label, axis, tp, rank)


@pytest.mark.skipif(not HAS_TORCH or not torch.cuda.is_available(), reason="the device arm needs a GPU")
def test_on_the_device_each_rank_builds_the_tp1_slice_and_its_matmul(blobs):
    """The same parity with the rank's unit built, decoded and multiplied on
    the device.  The reference slice is made contiguous so both products run
    one GEMM over identical layouts; the claim is bit equality, not closeness."""
    generator = torch.Generator().manual_seed(11)
    checked = 0
    for label, blob, _parsed, axis, tp in _cuts(blobs):
        parsed = parse_unit_artifact(blob, device="cuda")
        full = reconstruct_unit(parsed.unit, parsed.forests, parsed.code).float()
        x = torch.randn(5, full.shape[1], generator=generator).cuda()
        for rank in range(tp):
            spans = plan_tp_byte_slices(blob, axis=axis, tp_rank=rank, tp_size=tp)
            got = assemble_rank_unit_from_spans(blob, _fetch(blob, spans), axis=axis,
                                                tp_rank=rank, tp_size=tp, device="cuda")
            assert got.unit.body_bits.is_cuda
            weight = reconstruct_unit(got.unit, got.forests, got.code).float()
            lo, hi = rank_window(full.shape[0 if axis == "row" else 1], rank, tp)
            ref = (full[lo:hi] if axis == "row" else full[:, lo:hi]).contiguous()
            xs = x if axis == "row" else x[:, lo:hi].contiguous()
            where = f"{label} {axis} tp={tp} rank={rank}"
            assert torch.equal(weight, ref), where
            assert torch.equal(xs @ weight.T, xs @ ref.T), where
            checked += 1
    assert checked


def test_shared_planes_are_whole_and_named(blobs):
    blob = blobs["e2m1-320/tcq-lut"]
    head = parse_head(blob)
    for axis in AXES:
        spans = plan_tp_byte_slices(head, axis=axis, tp_rank=1, tp_size=2)
        shared = [span for span in spans if span.plane in SHARED_PLANES]
        assert {span.plane for span in shared} == SHARED_PLANES
        assert shared[0].offset_bytes == 0 and shared[0].length_bytes == head.region_offset


def test_a_bresenham_window_on_its_period_is_the_canonical_schedule():
    """The arithmetic ``shard_geometry.column_period`` rests on, by brute force:
    a window of the canonical schedule that starts and ends on multiples of the
    root's denominator is the canonical schedule of its own width."""
    from fractions import Fraction

    from tessera.grammar import bresenham_rate_schedule

    checked = 0
    for q256 in range(257, 2049, 13):        # rate 0 is below the shaped domain
        root = Fraction(q256, 256)
        if root.denominator == 1:
            continue
        for n in (256, 512, 768, 1536):
            if (root * n).denominator != 1:
                continue
            whole = bresenham_rate_schedule(root, n, cap=None)
            q = root.denominator
            for lo in range(0, n, q * max(1, n // (8 * q))):
                for width in range(q, n - lo + 1, q * max(1, (n - lo) // (4 * q))):
                    assert whole[lo:lo + width] == bresenham_rate_schedule(root, width, cap=None), (
                        q256, n, lo, width)
                    checked += 1
    assert checked > 1000


def test_a_mixed_unit_cuts_on_its_period_and_an_importance_placed_one_on_the_superblock(blobs):
    """A canonical mix cuts eight ways at 64 columns; the same columns placed
    by importance (a permutation inside each superblock) keep the superblock."""
    from fractions import Fraction

    from tessera.manifest import ArrangementMode
    from tessera.slicing import shard_granularity

    blob = blobs["e4m3-1088/window-channel"]
    parsed = parse_unit_artifact(blob)
    manifest = parsed.manifest
    period = Fraction(manifest.branch.root_q256, 256).denominator
    assert manifest.arrangement is ArrangementMode.BRESENHAM and period == 4
    assert shard_granularity(manifest) == shard_granularity(parsed) == (1, period)
    assert can_shard(parsed, 8, "column")

    cols = manifest.geometry.columns
    order = [base + 255 - j for base in range(0, cols, 256) for j in range(256)]
    unit = parsed.unit
    placed = dataclasses.replace(unit, rates=tuple(unit.rates[j] for j in order),
                                 body_bits=unit.body_bits[:, order].contiguous())
    stored = parse_unit_artifact(build_unit_artifact(placed, "placed", parsed.forests,
                                                     manifest.branch.root_q256, ConvCode(),
                                                     fixture_id=None)[2])
    assert stored.manifest.arrangement is ArrangementMode.STORED
    superblock = manifest.geometry.superblock_columns
    assert shard_granularity(stored.manifest) == shard_granularity(stored) == (1, superblock)
    assert can_shard(stored, cols // superblock, "column")
    assert not can_shard(stored, 8, "column")
    with pytest.raises(GrammarError, match="granularity 256"):
        plan_tp_byte_slices(build_unit_artifact(placed, "placed", parsed.forests,
                                                manifest.branch.root_q256, ConvCode(),
                                                fixture_id=None)[2],
                            axis="column", tp_rank=0, tp_size=8)


#: Plans every cut of a blob in a process where importing torch raises.
_NO_TORCH = """
import sys

class Block:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("torch is blocked")

sys.meta_path.insert(0, Block())
from tessera.tp_byte_slices import plan_tp_byte_slices

blob = open(sys.argv[1], "rb").read()
spans = sum(len(plan_tp_byte_slices(blob, axis=axis, tp_rank=rank, tp_size=tp))
            for axis in ("row", "column") for tp in (1, 2, 4, 8) for rank in range(tp))
assert "torch" not in sys.modules
print(spans)
"""


def test_the_planner_plans_in_a_process_without_torch(blobs, tmp_path):
    """A store plans spans with no torch: the import closure and the call path."""
    path = tmp_path / "unit.tessera"
    path.write_bytes(blobs["e4m3-1088/window-channel"])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    run = subprocess.run([sys.executable, "-c", _NO_TORCH, str(path)], capture_output=True,
                         text=True, env=env, timeout=300)
    assert run.returncode == 0, run.stderr
    assert int(run.stdout) > 0


@needs_torch
def test_a_rate9_window_halo_keeps_its_ninth_bit():
    """R2 #1: a BF16 window symbol is ``rate`` bits wide.  At R=9, L=18 the
    halo symbol's ninth bit is part of the start state, so a halo held in
    uint8 starts the shard from the wrong table index."""
    from tessera.alphabet import BF16_GRID

    torch.manual_seed(9)
    template = parse_unit_artifact(encode_linear(
        torch.randn(32, 64), grid=BF16_GRID, q256=1024, scale_refit=0,
        trellis_weighting="scale").blob)
    unit = template.unit
    generator = torch.Generator().manual_seed(9)
    table = unit.window_codes[torch.randint(0, unit.window_codes.numel(), (1 << 18,),
                                            generator=generator)]
    body = torch.randint(0, 1 << 9, tuple(unit.body_bits.shape), generator=generator,
                         dtype=torch.int32)
    wide = dataclasses.replace(unit, rates=(9,) * 64, window_bits=18, window_codes=table,
                               body_bits=body)
    blob = build_unit_artifact(wide, "r9", template.forests, 9 * 256, ConvCode(),
                               fixture_id=None)[2]
    parsed = parse_unit_artifact(blob)
    assert parsed.manifest.window_bits == 18 and set(parsed.manifest.rates) == {9}
    full = reconstruct_unit(parsed.unit, parsed.forests, parsed.code)
    for tp in (2, 4):
        for rank in range(1, tp):
            lo, hi = rank_window(32, rank, tp)
            assert bool((parsed.unit.body_bits[lo - 2:lo] >= 256).any()), "no ninth bit in the halo"
            spans = plan_tp_byte_slices(blob, axis="row", tp_rank=rank, tp_size=tp)
            got = assemble_rank_unit_from_spans(blob, _fetch(blob, spans), axis="row",
                                                tp_rank=rank, tp_size=tp)
            want = slice_unit(parsed, rows=(lo, hi))
            assert torch.equal(got.unit.initial_state, want.initial_state), (tp, rank)
            assert not _same(got.unit, want), (tp, rank, _same(got.unit, want))
            assert torch.equal(reconstruct_unit(got.unit, got.forests, got.code), full[lo:hi])


def _with_full_count(blob, kind, count):
    """``blob``'s head with the full terminal declaring ``count`` elements of ``kind``.

    A count of zero also zeroes every later plane: a terminal is a prefix of
    the wire order, and ``Manifest`` refuses a later plane after an empty one.
    """
    head = parse_head(blob)
    manifest = head.manifest
    full = max(manifest.terminals, key=lambda terminal: terminal.exact_bytes)
    counts = list(full.plane_elements)
    index = manifest.plane_order.index(kind)
    counts[index] = count
    if not count:
        counts[index:] = [0] * (len(counts) - index)
    terminals = tuple(dataclasses.replace(t, plane_elements=tuple(counts)) if t is full else t
                      for t in manifest.terminals)
    return dataclasses.replace(head, manifest=dataclasses.replace(manifest, terminals=terminals))


@pytest.mark.parametrize("label, kind, change, message", [
    ("e2m1-256/tcq-s6b", "SCALE_REFINE", lambda n: n // 2, "prefix terminal"),
    ("e4m3-1024/window-mx", "SCALE_BASE", lambda n: n - 4, "SCALE_BASE holds"),
    # R3: a required plane at count zero, and a diagonal without its pair.
    ("e2m1-256/tcq-s6b", "SCALE_BASE", lambda n: 0, "SCALE_BASE holds 0"),
    ("e4m3-1024/window-mx", "SCALE_BASE", lambda n: 0, "SCALE_BASE holds 0"),
    ("e2m1-320/tcq-lut", "SCALE_REFINE", lambda n: 0, "SCALE_REFINE holds 0"),
    ("e4m3-1088/window-channel", "DIAG_SV", lambda n: 0, "DIAG_SV holds 0"),
    ("e2m1-256/tcq-diag", "DIAG_SV", lambda n: 0, "DIAG_SV holds 0"),
])
def test_a_plane_that_is_not_whole_is_refused_before_a_span_is_planned(
        blobs, label, kind, change, message):
    """R2 #2: the spans index dense planes.  A short S6b refinement prefix or a
    malformed MX base count would make a later rank read past the plane's
    content, so both are refused before any span exists."""
    from tessera.planes import PlaneKind

    blob = blobs[label]
    plane = PlaneKind[kind]
    manifest = parse_head(blob).manifest
    full = max(manifest.terminals, key=lambda terminal: terminal.exact_bytes)
    count = full.plane_elements[manifest.plane_order.index(plane)]
    head = _with_full_count(blob, plane, change(count))
    for axis in AXES:
        with pytest.raises(GrammarError, match=message):
            plan_tp_byte_slices(head, axis=axis, tp_rank=1, tp_size=2)


def test_a_diagonal_sv_without_its_su_is_not_a_manifest(blobs):
    """R3: DIAG_SU precedes DIAG_SV on the wire, so a terminal with DIAG_SV and
    no DIAG_SU is not a prefix and ``Manifest`` refuses it before a planner sees
    it.  The planner's pairing check is the second refusal, for DIAG_SU without
    DIAG_SV, which a prefix can express (``DIAG_SV holds 0`` above)."""
    from tessera.errors import ManifestError
    from tessera.planes import PlaneKind

    head = parse_head(blobs["e2m1-256/tcq-diag"])
    manifest = head.manifest
    full = max(manifest.terminals, key=lambda terminal: terminal.exact_bytes)
    counts = list(full.plane_elements)
    counts[manifest.plane_order.index(PlaneKind.DIAG_SU)] = 0
    with pytest.raises(ManifestError, match="not a prefix: DIAG_SV"):
        dataclasses.replace(manifest, terminals=tuple(
            dataclasses.replace(t, plane_elements=tuple(counts)) if t is full else t
            for t in manifest.terminals))

def _twin(label, seed):
    grid, q256, rows, cols, extra = CASES[label]
    torch.manual_seed(seed)
    return encode_linear(torch.randn(rows, cols), grid=grid, q256=q256, scale_refit=0,
                         trellis_weighting="scale", **extra).blob


def test_bytes_of_another_artifact_are_refused_at_every_world(blobs):
    """R2 #3: an artifact of equal lengths is not this one.  Its header (TP>1)
    or its whole blob (TP=1) is refused, never read under the planned manifest."""
    label = "e4m3-1088/window-channel"
    blob, other = blobs[label], _twin(label, 1234)
    head, other_head = parse_head(blob), parse_head(other)
    assert len(blob) == len(other) and head.region_offset == other_head.region_offset
    assert head.manifest.manifest_digest() != other_head.manifest.manifest_digest()
    for axis in AXES:
        spans = plan_tp_byte_slices(head, axis=axis, tp_rank=1, tp_size=2)
        with pytest.raises(GrammarError, match="not the artifact the spans were planned on"):
            assemble_rank_unit_from_spans(head, _fetch(other, spans), axis=axis, tp_rank=1,
                                          tp_size=2)
    (whole,) = plan_tp_byte_slices(head, axis="row", tp_rank=0, tp_size=1)
    with pytest.raises(GrammarError, match="not the artifact the spans were planned on"):
        assemble_rank_unit_from_spans(head, {whole: other}, axis="row", tp_rank=0, tp_size=1)
    rows, cols = head.manifest.geometry.rows, head.manifest.geometry.columns
    plan = _plan(rows, cols, AXIS_ROWS, 0, 1)
    with pytest.raises(GrammarError, match="not the artifact the spans were planned on"):
        shard_role_from_spans(head, {whole: other}, plan, plan.roles[0])
    got = shard_role_from_spans(head, {whole: blob}, plan, plan.roles[0])
    assert got.manifest == head.manifest


def test_a_plan_for_another_extent_is_refused_on_the_span_path(blobs):
    """R2 #5: the span path checks the wire's extent against the role before it
    turns the role's range into a rank and a world, as the seam does.  A plan
    for columns [128, 256) of a 256-column role on a 512-column wire would
    otherwise read columns [256, 512)."""
    blob = blobs["e4m3-1088/window-channel"]
    head = parse_head(blob)
    rows, cols = head.manifest.geometry.rows, head.manifest.geometry.columns
    plan = _plan(rows, cols // 2, AXIS_COLUMNS, 1, 2)
    role = plan.roles[0]
    with pytest.raises(ValueError, match="on the wire but the plan was made for"):
        role_byte_spans(head, plan, role)
    with pytest.raises(ValueError, match="on the wire but the plan was made for"):
        shard_role_from_spans(head, {}, plan, role)


def test_a_role_held_whole_is_checked_against_the_wire_on_both_paths(blobs):
    """R3: at TP=4 under GQA the k role of 32 rows is held whole by every rank.
    The seam and the span path both check the wire's extent before they return
    the role whole: a 32-row wire serves, a 64-row wire is refused."""
    plan = plan_shard("qkv", roles=[("q_proj", 128), ("k_proj", 32), ("v_proj", 32)],
                      columns=512, out_partitions=[32, 32, 32], in_size=512, tp_rank=1,
                      tp_size=4, input_size=512, output_size=384, replicas=(1, 4, 4))
    role = plan.role("k_proj")
    assert role.is_whole and role.extent == 32
    narrow, wide = blobs["e2m1x2-448/window-lut"], blobs["e4m3-1088/window-channel"]
    assert parse_head(narrow).manifest.geometry.rows == 32
    assert parse_head(wide).manifest.geometry.rows == 64
    parsed = parse_unit_artifact(narrow)
    assert _shard_unit_for_rank(parsed, plan, role) is parsed
    (whole,) = role_byte_spans(narrow, plan, role)
    assert shard_role_from_spans(narrow, {whole: narrow}, plan, role).manifest == parsed.manifest
    with pytest.raises(ValueError, match="64 rows on the wire"):
        _shard_unit_for_rank(parse_unit_artifact(wide), plan, role)
    with pytest.raises(ValueError, match="64 rows on the wire"):
        role_byte_spans(wide, plan, role)
    with pytest.raises(ValueError, match="64 rows on the wire"):
        shard_role_from_spans(wide, {}, plan, role)


def test_planned_spans_carry_manifest_digest_and_assembler_refuses_unversioned_keys(blobs):
    """tessera#2933 (P0-2): every planned ShardByteSpan binds its parent
    manifest_digest, verified_unit_generation checks the full payload digest,
    and assemble_rank_unit_from_spans refuses unversioned or wrong-generation keys."""
    from tessera.errors import SchemaError
    from tessera.tp_byte_slices import verified_generations, verified_unit_generation

    label = "e4m3-1088/window-channel"
    fresh, stale = blobs[label], _twin(label, 2933)
    fresh_head, stale_head = parse_head(fresh), parse_head(stale)
    uid = fresh_head.manifest.branch.unit_id
    fresh_gen = verified_unit_generation(fresh)
    stale_gen = verified_unit_generation(stale)
    assert fresh_gen == fresh_head.manifest.manifest_digest()
    assert stale_gen == stale_head.manifest.manifest_digest() and fresh_gen != stale_gen
    assert verified_generations({uid: fresh}) == {uid: fresh_gen}

    tampered = fresh[:fresh_head.region_offset] + stale[stale_head.region_offset:]
    with pytest.raises(SchemaError, match="payload digest"):
        verified_unit_generation(tampered)

    # R1 P1: a legal prefix terminal accepted by container.parse must be refused by verified_unit_generation.
    import hashlib
    from fractions import Fraction
    from tessera.container import parse as container_parse, serialize
    from tessera.errors import TruncationError
    from tessera.planes import PlaneKind

    parsed_fresh = container_parse(fresh)
    manifest = parsed_fresh.manifest
    full_term = parsed_fresh.terminal
    region = parsed_fresh.plane_region
    diag_idx = manifest.plane_order.index(PlaneKind.DIAG_SV)
    assert full_term.plane_elements[diag_idx] > 0
    prefix_counts = list(full_term.plane_elements)
    prefix_counts[diag_idx:] = [0] * (len(prefix_counts) - diag_idx)
    prefix_bytes = sum(desc.byte_length(cnt) for desc, cnt in zip(manifest.planes, prefix_counts))
    assert 0 < prefix_bytes < full_term.exact_bytes
    prefix_term = dataclasses.replace(
        full_term,
        slot_id="prefix",
        plane_elements=tuple(prefix_counts),
        exact_bytes=prefix_bytes,
        exact_bpp=Fraction(8 * prefix_bytes, manifest.geometry.quantizable_params),
        payload_digest=hashlib.sha256(region[:prefix_bytes]).digest(),
    )
    two_term = dataclasses.replace(manifest, terminals=(prefix_term, full_term))
    full_two_blob = serialize(two_term, region)
    full_two_head = parse_head(full_two_blob)
    prefix_blob = full_two_blob[:full_two_head.region_offset + prefix_bytes]
    assert container_parse(prefix_blob).terminal == prefix_term
    assert verified_unit_generation(full_two_blob) == two_term.manifest_digest()
    with pytest.raises(TruncationError, match="expected complete"):
        verified_unit_generation(prefix_blob)
    with pytest.raises(TruncationError, match="expected complete"):
        verified_generations({uid: prefix_blob})

    spans = plan_tp_byte_slices(fresh_head, axis="column", tp_rank=0, tp_size=2)
    assert spans and all(span.generation == fresh_gen for span in spans)
    (whole_span,) = plan_tp_byte_slices(fresh_head, axis="whole", tp_rank=0, tp_size=1)
    assert whole_span.generation == fresh_gen

    fetched = _fetch(fresh, spans)
    unversioned = {dataclasses.replace(s, generation=None): b for s, b in fetched.items()}
    with pytest.raises(GrammarError, match="was not fetched whole: absent"):
        assemble_rank_unit_from_spans(fresh_head, unversioned, axis="column", tp_rank=0, tp_size=2)
    wrong_gen = {dataclasses.replace(s, generation=stale_gen): b for s, b in fetched.items()}
    with pytest.raises(GrammarError, match="was not fetched whole: absent"):
        assemble_rank_unit_from_spans(fresh_head, wrong_gen, axis="column", tp_rank=0, tp_size=2)


def _shared(blob: bytes):
    """``blob`` at schema minor 9 and the one table it no longer holds (tessera#2934)."""
    stripped, key, table = strip_shared_alphabet(blob)
    return stripped, {key: table}


@needs_torch
def test_a_shared_table_unit_reads_no_table_span_and_builds_every_cut(blobs):
    """tessera#2934, priced == written == served across ranks.

    A minor-9 unit plans no ``alphabet`` span.  Each rank builds, from its own
    spans and the one shared table, the cut the self-contained unit builds:
    only ``parent_digest`` moves, because it is the parent manifest's digest.
    Every byte outside the rank's spans is poisoned, and the cutter agrees.
    """
    count = 0
    for label, blob, parsed, axis, tp in _cuts(blobs):
        if parsed.manifest.body is not BodyKind.WINDOW:
            continue
        v2, tables = _shared(blob)
        (table,) = tables.values()
        shared = parse_unit_artifact(v2, shared_tables=tables)
        extent = parsed.manifest.geometry.rows if axis == "row" else parsed.manifest.geometry.columns
        for rank in range(tp):
            args = dict(axis=axis, tp_rank=rank, tp_size=tp)
            spans, own = plan_tp_byte_slices(blob, **args), plan_tp_byte_slices(v2, **args)
            assert "alphabet" not in {span.plane for span in own}
            assert sum(span.length_bytes for span in spans if span.plane == "alphabet") == len(table)
            got = assemble_rank_unit_from_spans(v2, _fetch(_poisoned(v2, own, seed=rank), own),
                                                shared_tables=tables, **args)
            want = assemble_rank_unit_from_spans(blob, _fetch(blob, spans), **args)
            where = f"{label} {axis} tp={tp} rank={rank}"
            assert _same(got.unit, want.unit) == ["parent_digest"], where
            lo, hi = rank_window(extent, rank, tp)
            assert not _same(got.unit, slice_unit(shared, **({"rows": (lo, hi)} if axis == "row"
                                                             else {"cols": (lo, hi)}))), where
            count += 1
    assert count


@needs_torch
@pytest.mark.parametrize("axis", AXES)
def test_a_shared_table_unit_cuts_an_odd_world(axis):
    weights = torch.randn(48, 96, generator=torch.Generator().manual_seed(3))
    blob = encode_linear(weights, grid=E4M3_GRID, q256=1024, scale_refit=0,
                         trellis_weighting="scale").blob
    v2, tables = _shared(blob)
    parsed = parse_unit_artifact(v2, shared_tables=tables)
    assert parsed.manifest.body is BodyKind.WINDOW
    whole = reconstruct_unit(parsed.unit, parsed.forests, parsed.code)
    assert torch.equal(whole, read_unit_artifact(blob))
    for rank in range(3):
        args = dict(axis=axis, tp_rank=rank, tp_size=3)
        spans = plan_tp_byte_slices(v2, **args)
        got = assemble_rank_unit_from_spans(v2, _fetch(v2, spans), shared_tables=tables, **args)
        lo, hi = rank_window(whole.shape[0 if axis == "row" else 1], rank, 3)
        window = whole[lo:hi] if axis == "row" else whole[:, lo:hi]
        assert torch.equal(reconstruct_unit(got.unit, got.forests, got.code), window), rank


@needs_torch
def test_a_shared_table_unit_is_refused_without_its_table_on_every_reader(blobs):
    blob = blobs["e4m3-1088/window-channel"]
    v2, tables = _shared(blob)
    ((key, table),) = tables.items()
    spans = plan_tp_byte_slices(v2, axis="row", tp_rank=1, tp_size=2)
    (whole,) = plan_tp_byte_slices(v2, axis="row", tp_rank=0, tp_size=1)
    readers = {
        "parse": lambda t: parse_unit_artifact(v2, shared_tables=t),
        "read": lambda t: read_unit_artifact(v2, shared_tables=t),
        "compact": lambda t: parse_compact_wire(v2, device="cpu", shared_tables=t),
        "rank": lambda t: assemble_rank_unit_from_spans(
            v2, _fetch(v2, spans), axis="row", tp_rank=1, tp_size=2, shared_tables=t),
        "whole": lambda t: assemble_rank_unit_from_spans(
            v2, {whole: v2}, axis="row", tp_rank=0, tp_size=1, shared_tables=t),
    }
    for name, read in readers.items():
        for bad in (None, {}, {key: bytes([table[0] ^ 1]) + table[1:]}):
            with pytest.raises(SchemaError, match="shared_alphabet_sha256"):
                read(bad)
    got = readers["whole"](tables)
    assert torch.equal(reconstruct_unit(got.unit, got.forests, got.code), read_unit_artifact(blob))
    # A self-contained unit reads its own table and ignores the ones it does not name.
    assert torch.equal(read_unit_artifact(blob, shared_tables={key: b""}), read_unit_artifact(blob))


@needs_torch
def test_a_shared_table_of_another_length_is_refused_by_its_digest_on_every_reader(blobs):
    """Codex R1 P1-5 on #3086: a digest binds bytes, not the unit's ``2^L`` states.

    A minor-9 unit that names the digest of a 1-byte table, read with that very
    table, is refused by ``shared_alphabet_sha256`` with both lengths, on every
    reader, before any state indexes the table; the length is the unit's own
    table (the bytes ``strip_shared_alphabet`` took off its self-contained twin).
    """
    import hashlib

    from tessera.container import parse, serialize

    blob = blobs["e4m3-1088/window-channel"]
    v2, tables = _shared(blob)
    ((_key, table),) = tables.items()
    art = parse(v2)
    forged = hashlib.sha256(b"x").digest()
    crafted = serialize(dataclasses.replace(art.manifest, shared_alphabet_sha256=forged),
                        bytes(art.plane_region))
    spans = plan_tp_byte_slices(crafted, axis="row", tp_rank=1, tp_size=2)
    (whole,) = plan_tp_byte_slices(crafted, axis="row", tp_rank=0, tp_size=1)
    readers = {
        "parse": lambda t: parse_unit_artifact(crafted, shared_tables=t),
        "read": lambda t: read_unit_artifact(crafted, shared_tables=t),
        "compact": lambda t: parse_compact_wire(crafted, device="cpu", shared_tables=t),
        "rank": lambda t: assemble_rank_unit_from_spans(
            crafted, _fetch(crafted, spans), axis="row", tp_rank=1, tp_size=2, shared_tables=t),
        "whole": lambda t: assemble_rank_unit_from_spans(
            crafted, {whole: crafted}, axis="row", tp_rank=0, tp_size=1, shared_tables=t),
    }
    for name, read in readers.items():
        with pytest.raises(SchemaError, match=f"shared_alphabet_sha256 {forged.hex()}: .* holds 1 bytes "
                                              f"and this unit's table is exactly {len(table)}"):
            read({forged.hex(): b"x"})
