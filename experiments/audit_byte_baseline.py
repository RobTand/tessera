"""Byte and decode baselines for the 2026-09-02 math-audit fix passes.

The harness records serialized bytes and decoded tensors before and after
a source change. A difference is a measured result, not an automatic
compatibility refusal. Preserve each baseline path while an active comparison
can read it.

    python experiments/audit_byte_baseline.py before.json     # at HEAD
    ...apply the fix...
    python experiments/audit_byte_baseline.py after.json
    python experiments/audit_byte_baseline.py --diff before.json after.json

``encode`` hashes the serialised unit for two matrices.  The **shape** matrix
(``_cases``) is a fixed grid of (grid, rung, shape, seed, weighting) on
``randn`` weights -- the recipes the exporter selects, plus the shapes that
exercise a partial trailing superblock.  The **value** matrix (``_value_cases``)
encodes a real weight slice against a real Hessian through ``ActivationSource``,
which is the only way the encoder's activation-aware arithmetic is reachable at
all. ``decode`` hashes the tensor each stored file decodes to. The diff
reports semantic changes explicitly. D46 permits a clean cutover after each
active baseline user ends.

**Why the second matrix exists** (issue #39).  The shape matrix alone reported
``0 changed of 36`` for the CHANNEL-refit collapse fix (merge ``2b8ffe9``), and
that zero was correct and meant nothing: every case ran with no refit metric, no
LDLQ factor and no completion, so the conditions the fix touched were
unreachable. The one-bit BF16 value case detects removal of the CHANNEL
``B > 0`` hold even with a regularised Hessian.

Two conditions the audit fixes also touched stay out of reach here, and this
harness does not claim them: the shared upward-landing helper's ``inf`` branch
needs a reach floor above fp16's range over the unit's global scale, which no
real slice produces, and ``shared_lut_global``'s subnormal range check lives in
the fused lane, which ``encode_linear`` never calls.  Both are pinned by unit
tests instead.

The BF16 substack condition also hashes raw values, FP32 row scales and a
one-hot epilogue reference. The reference must equal the canonical reader.
This condition covers the pair that a T16 dot consumes, not a derived
plain BF16 checkpoint.

``release`` is the third matrix, and it exists because the first two are blind
to the RELEASE plane: ``export.encode_linear`` has no ``released_positions``
keyword at all, so no ``encode`` row can carry a release and no artifact on this
box carries one either (issue #27, 2026-09-03 -- one of 642 ``.tessera`` files
has a RELEASE plane, at 512 columns).  A change to the release quota therefore
reported "0 changed" through a harness that could not see it.  These rows go
through ``encode_unit``/``build_unit_artifact`` directly, at both a complete and
a partial trailing superblock, and hash the placement as well as the bytes.

``layout`` is the fourth (issue #143), and it is the same failure one more
time.  The first three matrices encode only what ``wire_recipe`` selects and
only whole units, so three of the ten planes a reader will read were written by
no row at all: **SCALE_BASE** (the S6b plane, which ``export.py``'s
``scale_plane=`` override still writes and ``unit_codec._read_scale_planes``
still accepts, though no recipe selects it), **DIAG_SU**/**DIAG_SV as segment
2a** (``with_diagonals=``, refused under a CHANNEL plane and therefore reachable
only on a block plane), and **INITIAL_STATE** (the shard plane schema minor 4
added, together with ``planes.SHARD_PLANE_ORDER``, a tenth ``plane_elements``
entry and a ``PER_SUPERBLOCK`` RELEASE descriptor -- all layout, and all of it
proved by nothing here).  A shard row hashes the parent bytes, the shard bytes
and the start state separately, so a move localises to the encoder, the cutter
or the state replay.  ``tests/test_audit_byte_baseline.py`` derives the
coverage claim from ``planes.SHARD_PLANE_ORDER`` and ``ScalePlaneKind`` rather
than restating it, so the next plane is noisy rather than silent.

CPU only, by construction -- it runs while a GPU measurement is in flight.
That is not incidental for the shard rows: ``tests/test_slice_unit.py`` gates
the whole slicing surface on ``torch.cuda.is_available()`` ("the encoder is a
CUDA path", ``:161-163``), which these rows disprove by running.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import zlib
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

from tessera.alphabet import (
    BF16_GRID,
    E2M1_GRID,
    E4M3_GRID,
    PayloadGrid,
    tuple_grid,
)
from tessera.export import (
    HESSIAN_IDENTITY,
    ActivationSource,
    encode_linear,
    wire_recipe,
)
from tessera.fragment_wire import FRAGMENT_RATES, decode_fragment, history_lanes, repack_fragment
from tessera.manifest import ScalePlaneKind

ARTIFACT_GLOBS = (
    "/home/rob/tessera-runs/*/*/cache/wire/*.tessera",
    "/home/rob/tessera-runs/*/cache/wire/*.tessera",
)

#: The committed real (weight, H) pair the value matrix encodes.  Written by
#: ``experiments/make_audit_value_slice.py``, which records why it has to be
#: real: the ``B <= 0`` condition is a property of H's *off-diagonal*
#: structure, and no synthetic H tried reaches it.
VALUE_SLICE = Path(__file__).resolve().parents[1] / "tests" / "data" / "audit_value_slice.pt"

# (label, grid factory, q256, rows, cols).  Column counts 640 and 384 carry a
# partial trailing superblock on purpose -- that is the shape the granule
# arithmetic floors.
def _cases():
    g2 = tuple_grid(E2M1_GRID, 2)
    return [
        ("e2m1x2-cap-512c",   g2,         896, 64, 512),
        ("e2m1x2-cap-640c",   g2,         896, 64, 640),
        ("e2m1x2-cap-384c",   g2,         896, 32, 384),
        ("e2m1x2-sub-512c",   g2,         512, 64, 512),
        ("e2m1-256-512c",     E2M1_GRID,  256, 64, 512),
        ("e4m3-1024-256c",    E4M3_GRID, 1024, 32, 256),
        ("e4m3-1024-320c",    E4M3_GRID, 1024, 32, 320),
        # The fourth serialisable grid.  It was added after this matrix was
        # written, so until now a change to `BF16_WINDOW_BITS` or
        # `BF16_CHANNEL_SIGMA` -- exactly the two constants issue #18 asks
        # someone to search -- moved real bytes and this harness reported
        # "0 changed".  Same shapes as the E4M3 rows on purpose: the two
        # recipes differ only in the alphabet the window table snaps to, so a
        # digest that moves on one and not the other localises the change.
        ("bf16-1024-256c",    BF16_GRID, 1024, 32, 256),
        ("bf16-1024-320c",    BF16_GRID, 1024, 32, 320),
    ]


class ValueCase(NamedTuple):
    """One encode of the real slice under a named activation-aware recipe.

    ``source`` is the ``ActivationSource`` field set -- the exporter's own
    object, so what gets hashed is the recipe an export selects rather than a
    hand-assembled approximation of it; ``encode`` is the extra
    ``encode_linear`` keywords.  Sixteen rows of 128 columns, because each of
    these runs the trellis several times and the matrix has to stay runnable
    before *and* after every fix.
    """

    label: str
    grid: PayloadGrid
    q256: int
    source: dict
    # Read, never mutated -- and a NamedTuple default is shared by every case,
    # so it is spelled unwritable rather than trusted to stay that way.
    encode: "MappingProxyType" = MappingProxyType({})
    rows: int = 16
    cols: int = 128
    # tessera#2909: give the source a non-constant output Fisher ``hout_diag``
    # for the unit -- seeded, so the digest is a function of the code alone.
    hout: bool = False


# The value matrix.  Each case names a condition the shape matrix cannot
# reach; the text after the slash is the arm, the way ``/none`` and ``/scale``
# are the weighting arms above.
#
# An empty ``source`` is every ``ActivationSource`` default, named by naming
# nothing: a case that spelled ``ldlq_sigma=1.0`` would stop tracking
# ``DEFAULT_LDLQ_SIGMA`` the moment that default moved, and a moved default is
# exactly the byte change this harness exists to catch.  ``ldlq_sigma=None`` is
# LDLQ off. Weighted refits still use the regularised metric.
def _value_cases():
    g2 = tuple_grid(E2M1_GRID, 2)
    return [
        # Observe initial upward landing before later refits can replace the word.
        ValueCase("e4m3-1024-128c/initial+ldlq", E4M3_GRID, 1024,
                  dict(refit_objective="plain"), dict(scale_refit=0)),
        # CHANNEL plane, exact full-H quadratic (DEFAULT_REFIT_OBJECTIVE's
        # "channel": "hessian") plus LDLQ: the exporter's whole default recipe
        # for the E4M3 wire.
        ValueCase("e4m3-1024-128c/hessian+ldlq", E4M3_GRID, 1024, dict()),
        # Calibrated fractional rung (RobTand/tessera#2727, promoted to
        # diagonal-H Kronecker-Fisher in #2948): H[j,j] * ||W[:,j]||^2
        # importance-placed adjacent (r, r+1) column schedule under real H.
        ValueCase("e4m3-640-128c/hessian+ldlq", E4M3_GRID, 640, dict()),
        # Calibrated fractional rung with output Fisher (RobTand/tessera#2948):
        # H[j,j] * sum_i hout_diag[i] * W[i,j]^2 column placement.
        ValueCase("e4m3-640-128c/hessian+ldlq+hout", E4M3_GRID, 640, dict(), hout=True),
        # At one bit the captured rows still reach the CHANNEL B <= 0
        # hold after damping. Keep the four-bit case for grid comparison.
        ValueCase("bf16-256-128c/hessian", BF16_GRID, 256, dict(ldlq_sigma=None)),
        # The same plane on the other grid that ships it, at the same shape --
        # exactly as the shape matrix pairs E4M3 with BF16: a digest that moves
        # on one and not the other localises the change to the alphabet rather
        # than to the plane.
        ValueCase("bf16-1024-128c/hessian", BF16_GRID, 1024,
                  dict(ldlq_sigma=None)),
        # The refit's reach floor, which covers ``land_at_least`` separately
        # from the initial reach landing exercised by the LDLQ case above.
        ValueCase("e4m3-1024-128c/hessian+reach", E4M3_GRID, 1024,
                  dict(ldlq_sigma=None, refit_reach_floor=True)),
        # The LUT plane's own metric refit: a 1-D diagonal weight
        # ("lut16": "h^1.0"), through a different function than CHANNEL's.
        ValueCase("e2m1x2-sub-512-128c/h1", g2, 512,
                  dict(ldlq_sigma=None)),
        # The second rate axis.  A window body has no completion axis, so this
        # rides the TCQ body -- which is also the only body whose completion
        # argmin has more than one descendant to choose between.
        ValueCase("e2m1-256-128c/completion", E2M1_GRID, 256,
                  dict(ldlq_sigma=None), dict(completion=2)),
        # The output Fisher row weight (tessera#2909) on each decision rows
        # share: the CHANNEL binade under the window trellis with LDLQ, the
        # LUT table under its metric refit and under its plain refit, and the
        # TCQ trellis with its completion argmin.
        ValueCase("e4m3-1024-128c/hessian+ldlq+hout", E4M3_GRID, 1024, dict(), hout=True),
        ValueCase("e2m1x2-sub-512-128c/h1+hout", g2, 512,
                  dict(ldlq_sigma=None), hout=True),
        ValueCase("e2m1x2-sub-512-128c/plain+hout", g2, 512,
                  dict(ldlq_sigma=None, refit_objective="plain"), hout=True),
        ValueCase("e2m1-256-128c/completion+hout", E2M1_GRID, 256,
                  dict(ldlq_sigma=None), dict(completion=2), hout=True),
        # The Student-t WINDOW table (issue 3173) on both grids that ship the
        # CHANNEL plane: its ALPHABET values and its dense-shoulder initial
        # reach.  Then the per-unit choice between the two tables, and the
        # opt-in Bresenham placement on the calibrated fractional rung.
        ValueCase("e4m3-1024-128c/hessian+ldlq+student_t5", E4M3_GRID, 1024, dict(),
                  dict(window_source="student_t5")),
        ValueCase("bf16-1024-128c/hessian+student_t5", BF16_GRID, 1024, dict(ldlq_sigma=None),
                  dict(window_source="student_t5")),
        ValueCase("e4m3-1024-128c/hessian+ldlq+auto_student_t5", E4M3_GRID, 1024, dict(),
                  dict(window_source="auto_student_t5")),
        ValueCase("e4m3-640-128c/hessian+ldlq+bresenham", E4M3_GRID, 640, dict(),
                  dict(rate_schedule="bresenham")),
        *(ValueCase(f"e4m3-1024-128c/hessian+ldlq+{source}", E4M3_GRID, 1024, dict(),
                    dict(window_source=source))
          for source in ("laplace", "student_t:3", "auto:gaussian,student_t:3,laplace")),
    ]


def load_value_slice() -> dict:
    """The committed real weight and Hessian, or a refusal naming the recipe.

    Skipping the value matrix when the slice is absent would be the exact
    failure the matrix exists to close: a corpus that quietly shrinks back to
    the arm reaching nothing, while the harness still prints a total and reads
    like a proof.  A missing slice stops the run instead.
    """
    if not VALUE_SLICE.exists():
        raise FileNotFoundError(
            f"{VALUE_SLICE} is missing, so every value case would be skipped and "
            f"the encode total would silently shrink to the shape matrix -- which "
            f"reaches none of the encoder's activation-aware arithmetic. Cut it "
            f"again with `python experiments/make_audit_value_slice.py` on the box "
            f"that holds the source model and the H capture."
        )
    payload = torch.load(VALUE_SLICE, map_location="cpu", weights_only=False)
    absent = [f for f in HESSIAN_IDENTITY if payload.get(f) is None]
    if absent:
        raise ValueError(
            f"{VALUE_SLICE} carries no {absent}: a fixture that cannot say which "
            f"capture shaped its digests is not evidence about any capture"
        )
    return payload


def encode_value_case(case: ValueCase, slice_payload: dict) -> str:
    """The digest for one value case.  The CLI and the coverage test share it."""
    weight = slice_payload["weight"][: case.rows, : case.cols].float()
    # A principal submatrix of a second-moment matrix is the second-moment
    # matrix of those columns, so the sliced H is a real H for the sliced
    # weight and not a truncation of one.
    H = slice_payload["H"][: case.cols, : case.cols].float()
    unit = slice_payload["unit"]
    provenance = {f: slice_payload[f] for f in HESSIAN_IDENTITY}
    hout = None
    if case.hout:
        g = torch.Generator().manual_seed(zlib.crc32(case.label.encode()) & 0xFFFF)
        hout = {unit: (torch.randn(case.rows, generator=g) * 1.5).exp()}
    source = ActivationSource({unit: H}, provenance, hout_diags=hout, **case.source)
    # The plane comes from the resolved recipe and is never re-derived: an
    # objective chosen for a plane the encode is not on prices a different
    # artifact than it ships.
    plane = wire_recipe(case.grid, case.q256).scale_plane
    kwargs = source.for_unit(f"{unit}.weight", case.cols, scale_plane=plane)
    exported = encode_linear(
        weight, grid=case.grid, q256=case.q256,
        # The exporter's weighting, not ``encode_unit``'s signature default:
        # these cases exist to hash the recipe that ships.
        trellis_weighting="scale", **kwargs, **case.encode,
    )
    return hashlib.sha256(exported.blob).hexdigest()


def encode_shape_case(label, grid, q256, rows, cols, weighting) -> str:
    """The digest for one shape case.  The CLI and the coverage test share it."""
    # zlib, not hash(): PYTHONHASHSEED is randomised per process, so a
    # built-in hash would reseed the weights on every run and every digest
    # below would be noise.
    torch.manual_seed(zlib.crc32(f"{label}/{weighting}".encode()) & 0xFFFF)
    w = torch.randn(rows, cols)
    unit = encode_linear(w, grid=grid, q256=q256, trellis_weighting=weighting)
    return hashlib.sha256(unit.blob).hexdigest()


def encode_hashes() -> dict:
    out = {}
    for label, grid, q256, rows, cols in _cases():
        for weighting in ("none", "scale"):
            key = f"{label}/{weighting}"
            try:
                out[key] = encode_shape_case(label, grid, q256, rows, cols, weighting)
            except Exception as exc:            # a refusal is part of the baseline
                out[key] = f"REFUSED {type(exc).__name__}: {exc}"
    payload = load_value_slice()
    for case in _value_cases():
        try:
            out[case.label] = encode_value_case(case, payload)
        except Exception as exc:            # a refusal is part of the baseline
            out[case.label] = f"REFUSED {type(exc).__name__}: {exc}"
    return out


class LayoutCase(NamedTuple):
    """One encode whose *layout* is the condition, not its arithmetic.

    The shape and value matrices both encode what ``wire_recipe`` selects, on
    whole units.  That leaves three planes a reader accepts and this harness
    never wrote, and each is reached by one keyword or one cut rather than by a
    different rung:

    ``encode``
        extra ``encode_linear`` keywords.  ``scale_plane=S6B`` is the plane no
        recipe selects and every reader still decodes; ``with_diagonals=True``
        is segment 2a, which a CHANNEL plane refuses (its row scale *is* the
        DIAG_SV field), so it is spelled on a block-plane grid.
    ``cut``
        ``((r0, r1), (c0, c1))``: parse the encoded unit and cut a shard out of
        it with ``slicing.slice_unit``, the way a rank does at load.  A row cut
        is what puts the INITIAL_STATE plane on the wire, and the column cut
        alongside it makes the block scale planes restrict too.
    ``zero``
        ``((r0, r1), (c0, c1))``: the weights of this window are zero.  A
        window that covers one 32-weight scale group is the only source of an
        all-zero group: ``randn`` makes none.

    Columns are chosen to share ``_plan_for``'s memo with an existing row (512
    for the E2M1 rows, 256 for the E4M3 one), so the matrix grows by encodes
    and not by forest and window-table builds.
    """

    label: str
    grid: PayloadGrid
    q256: int
    rows: int
    cols: int
    # Read, never mutated -- see ValueCase.encode.
    encode: "MappingProxyType" = MappingProxyType({})
    cut: "tuple[tuple[int, int], tuple[int, int]] | None" = None
    zero: "tuple[tuple[int, int], tuple[int, int]] | None" = None


def _layout_cases():
    return [
        # SCALE_BASE.  ``export.encode_linear_planes``'s ``scale_plane``
        # override is caller-facing and ``_read_scale_planes`` accepts what it
        # writes, so an S6b artifact is a thing that exists; before this row a
        # change to ``encode._refit_scales`` or to the E8M0 base packing moved
        # its bytes and the harness reported "0 changed".
        LayoutCase("s6b-e2m1-256-512c", E2M1_GRID, 256, 32, 512,
                   MappingProxyType({"scale_plane": ScalePlaneKind.S6B})),
        # The same plane with one all-zero 32-weight group.  That group takes
        # the base of the quietest nonzero group (``encode._pack_scales``,
        # tessera#2841), and no other row reaches that rule (tessera#2857).
        LayoutCase("s6b-e2m1-256-512c/zero-group", E2M1_GRID, 256, 32, 512,
                   MappingProxyType({"scale_plane": ScalePlaneKind.S6B}),
                   zero=((5, 6), (64, 96))),
        # SCALE_BASE as the OCP MX plane (schema minor 8, tessera#443): one
        # E8M0 per 32 and no other scale plane, over the E4M3 window body.
        # Same caller-facing override as the S6b row, and the same reason:
        # ``_read_scale_planes`` accepts what it writes, and a change to the
        # po2 pack or refit moves its bytes.
        LayoutCase("mx-e4m3-1536-512c", E4M3_GRID, 1536, 32, 512,
                   MappingProxyType({"scale_plane": ScalePlaneKind.MX})),
        # DIAG_SU and DIAG_SV as segment 2a: the rank-1 channel diagonals, fitted
        # and packed.  The CHANNEL rows above fill DIAG_SV with a row scale,
        # which is a different producer of the same plane and does not cover
        # ``diagonals.fit_diagonals`` at all.
        LayoutCase("diag-e2m1-256-512c", E2M1_GRID, 256, 32, 512,
                   MappingProxyType({"with_diagonals": True})),
        # INITIAL_STATE under the TCQ body, where its width is the convolutional
        # code's memory; the column cut restricts the LUT block plane with it.
        LayoutCase("shard-e2m1-256-512c/tcq", E2M1_GRID, 256, 32, 512,
                   cut=((16, 32), (256, 512))),
        # INITIAL_STATE under the WINDOW body, where its width is ``window_bits``
        # instead -- a different element width in the same plane, and the wire
        # the shipping E4M3 recipe writes.
        LayoutCase("shard-e4m3-1024-256c/window", E4M3_GRID, 1024, 32, 256,
                   cut=((16, 32), (0, 256))),
    ]


def written_planes(blob: bytes) -> "frozenset":
    """The plane kinds this artifact actually carries, off its own manifest.

    Read from ``manifest.plane_order`` zipped against the terminal's
    ``plane_elements`` -- the pair every reader indexes -- so "the matrix writes
    this plane" is measured on the bytes rather than declared beside them.
    """
    from tessera.container import parse

    art = parse(blob)
    return frozenset(
        kind
        for kind, count in zip(art.manifest.plane_order, art.terminal.plane_elements)
        if count
    )


def encode_layout_case(case: LayoutCase) -> "dict[str, bytes]":
    """The byte strings one layout case pins.  The CLI and the tests share it.

    A whole-unit case pins its bytes.  A cut case pins three things, because a
    shard has three ways to move: ``parent`` (the encoder), ``bytes`` (the
    cutter and the shard's own layout) and ``state`` (the replay that produces
    the start state).  A digest that moves on ``bytes`` alone is not a digest
    that moves on all three.
    """
    from tessera.slicing import slice_unit
    from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact

    torch.manual_seed(zlib.crc32(case.label.encode()) & 0xFFFF)
    weight = torch.randn(case.rows, case.cols)
    if case.zero is not None:
        (r0, r1), (c0, c1) = case.zero
        weight[r0:r1, c0:c1] = 0.0
    parent = encode_linear(
        weight, grid=case.grid, q256=case.q256,
        trellis_weighting="scale", **case.encode,
    )
    if case.cut is None:
        return {"bytes": parent.blob}
    # From bytes alone, exactly as a rank loading the artifact does: the cut is
    # a property of the wire, not of the encoder object that happens to be in
    # this process.
    parsed = parse_unit_artifact(parent.blob)
    shard = slice_unit(parsed, rows=case.cut[0], cols=case.cut[1])
    _m, _r, blob = build_unit_artifact(
        shard, case.label, parsed.forests,
        case.q256 * case.grid.arity, parsed.code,
    )
    return {
        "parent": parent.blob,
        "bytes": blob,
        "state": shard.initial_state.cpu().numpy().tobytes(),
    }


def layout_hashes() -> dict:
    out = {}
    for case in _layout_cases():
        keys = ("parent", "bytes", "state") if case.cut else ("bytes",)
        try:
            for key, payload in encode_layout_case(case).items():
                out[f"{case.label}/{key}"] = hashlib.sha256(payload).hexdigest()
        except Exception as exc:        # a refusal is part of the baseline
            for key in keys:
                out[f"{case.label}/{key}"] = f"REFUSED {type(exc).__name__}: {exc}"
    return out


class RankSpanCase(NamedTuple):
    """One whole unit whose rank spans are the condition (tessera#2912).

    ``tp_byte_slices`` names the bytes of one shared blob each rank of
    TP=2, 4 and 8 reads, and ``tp_assemble`` builds the rank's shard from
    them.  A row pins, per axis, world and rank, the bytes the rank reads (its
    spans in plan order) and the shard it builds, written.  A move localises
    to the planner (``read``) or to the assembler (``shard``); the
    tests hold every ``shard`` to the one ``slice_unit`` writes from the whole
    blob, which is priced == written == served across ranks.
    """

    label: str
    grid: PayloadGrid
    q256: int
    rows: int
    cols: int
    # Read, never mutated -- see ValueCase.encode.
    encode: "MappingProxyType" = MappingProxyType({})


RANK_SPAN_WORLDS = (2, 4, 8)


def _rank_span_cases():
    g2 = tuple_grid(E2M1_GRID, 2)
    return [
        # The shipping FP8 wire at a Bresenham mix (root 17/4): WINDOW, CHANNEL.
        RankSpanCase("e4m3-1088-512c/window-channel", E4M3_GRID, 1088, 64, 512),
        # WINDOW over LUT at arity 2 and a mix: a halo clipped by row 0 at TP=8.
        RankSpanCase("e2m1x2-448-512c/window-lut", g2, 448, 32, 512),
        # TCQ span 2 over LUT with a mix.
        RankSpanCase("e2m1-320-512c/tcq-lut", E2M1_GRID, 320, 64, 512),
        # S6b, the plane no recipe selects and every reader decodes.
        RankSpanCase("e2m1-256-512c/tcq-s6b", E2M1_GRID, 256, 64, 512,
                     MappingProxyType({"scale_plane": ScalePlaneKind.S6B})),
    ]


def encode_rank_span_case(case: RankSpanCase) -> "dict[str, bytes | str]":
    """``parent``, then ``<axis>/tp<n>/rank<r>/read`` and ``.../shard`` per rank.

    A world the planner refuses is a ``REFUSED ...`` string, as everywhere in
    this harness: a refusal is part of the baseline.
    """
    from tessera.tp_assemble import assemble_rank_unit_from_spans
    from tessera.tp_byte_slices import plan_tp_byte_slices
    from tessera.trellis import ConvCode
    from tessera.unit_artifact import build_unit_artifact

    torch.manual_seed(zlib.crc32(case.label.encode()) & 0xFFFF)
    blob = encode_linear(torch.randn(case.rows, case.cols), grid=case.grid, q256=case.q256,
                         trellis_weighting="scale", scale_refit=0, **case.encode).blob
    out = {"parent": blob}
    for axis in ("row", "column"):
        for tp in RANK_SPAN_WORLDS:
            for rank in range(tp):
                key = f"{axis}/tp{tp}/rank{rank}"
                try:
                    spans = plan_tp_byte_slices(blob, axis=axis, tp_rank=rank, tp_size=tp)
                except Exception as exc:        # a refusal is part of the baseline
                    out[f"{key}/read"] = out[f"{key}/shard"] = f"REFUSED {type(exc).__name__}: {exc}"
                    continue
                fetched = {span: blob[span.offset_bytes:span.offset_bytes + span.length_bytes]
                           for span in spans}
                built = assemble_rank_unit_from_spans(blob, fetched, axis=axis, tp_rank=rank,
                                                      tp_size=tp)
                out[f"{key}/read"] = b"".join(fetched[span] for span in spans)
                out[f"{key}/shard"] = build_unit_artifact(
                    built.unit, f"{case.label}.{key}", built.forests, case.q256 * case.grid.arity,
                    built.code or ConvCode(), fixture_id=None)[2]
    return out


def rank_span_hashes() -> dict:
    out = {}
    for case in _rank_span_cases():
        for key, payload in encode_rank_span_case(case).items():
            out[f"{case.label}/{key}"] = (
                payload if isinstance(payload, str) else hashlib.sha256(payload).hexdigest())
    return out


class SharedAlphabetCase(NamedTuple):
    """One routed WINDOW unit at its served recipe, whole and with its table shared.

    Schema minor 9 (tessera#2934) moves a WINDOW unit's ``2^L`` table out of
    the unit into the checkpoint's one copy.  A row pins the self-contained
    unit (``v1``), the minor-9 unit (``v2``), the table, and per axis, world
    and rank the bytes the rank reads of ``v2`` and the shard it builds from
    them and the shared table.  The tests hold ``v2`` to ``v1``: the table
    less the manifest's growth saved, ``v1`` restored byte for byte, the
    weights and every rank's window bit-exact.
    """

    label: str
    grid: PayloadGrid
    q256: int
    rows: int
    cols: int


#: An even and an odd world: a rank cut is on both, and on both axes.
SHARED_ALPHABET_WORLDS = (2, 3)


def _shared_alphabet_cases():
    """Use 48 tuples per column so dense E2M1 has complete 32-row tiles at the module boundary."""
    return [SharedAlphabetCase(f"shared-{grid.name.lower()}-{q256}", grid, q256, 48 * grid.arity, 768)
            for grid, q256 in ((BF16_GRID, 1024), (E4M3_GRID, 1024), (tuple_grid(E2M1_GRID, 2), 896))]


def encode_shared_alphabet_case(case: SharedAlphabetCase) -> "dict[str, bytes | str]":
    """``v1``, ``v2`` and ``table``, then ``<axis>/tp<n>/rank<r>/read`` and ``.../shard``."""
    from tessera.export import served_recipe
    from tessera.shared_alphabet import strip_shared_alphabet
    from tessera.structure import STRUCTURE_ROUTED_MOE
    from tessera.tp_assemble import assemble_rank_unit_from_spans
    from tessera.tp_byte_slices import plan_tp_byte_slices
    from tessera.trellis import ConvCode
    from tessera.unit_artifact import build_unit_artifact

    recipe = served_recipe(case.grid, case.q256, STRUCTURE_ROUTED_MOE)
    torch.manual_seed(zlib.crc32(case.label.encode()) & 0xFFFF)
    v1 = encode_linear(torch.randn(case.rows, case.cols) * 0.02, grid=case.grid, q256=case.q256,
                       name=case.label, body=recipe.body, span=recipe.span,
                       scale_plane=recipe.scale_plane, window_bits=recipe.window_bits,
                       window_seed=recipe.window_seed, window_sigma=recipe.window_sigma,
                       channel_sigma=recipe.channel_sigma).blob
    v2, key, table = strip_shared_alphabet(v1)
    out = {"v1": v1, "v2": v2, "table": table}
    for axis in ("row", "column"):
        for tp in SHARED_ALPHABET_WORLDS:
            for rank in range(tp):
                row = f"{axis}/tp{tp}/rank{rank}"
                try:
                    spans = plan_tp_byte_slices(v2, axis=axis, tp_rank=rank, tp_size=tp)
                except Exception as exc:        # a refusal is part of the baseline
                    out[f"{row}/read"] = out[f"{row}/shard"] = f"REFUSED {type(exc).__name__}: {exc}"
                    continue
                fetched = {span: v2[span.offset_bytes:span.offset_bytes + span.length_bytes]
                           for span in spans}
                built = assemble_rank_unit_from_spans(v2, fetched, axis=axis, tp_rank=rank, tp_size=tp,
                                                      shared_tables={key: table})
                out[f"{row}/read"] = b"".join(fetched[span] for span in spans)
                out[f"{row}/shard"] = build_unit_artifact(
                    built.unit, f"{case.label}.{row}", built.forests, case.q256 * case.grid.arity,
                    built.code or ConvCode(), fixture_id=None)[2]
    return out


def shared_alphabet_hashes() -> dict:
    out = {}
    for case in _shared_alphabet_cases():
        for key, payload in encode_shared_alphabet_case(case).items():
            out[f"{case.label}/{key}"] = (
                payload if isinstance(payload, str) else hashlib.sha256(payload).hexdigest())
    return out


#: ``(label, grid factory, q256, rows, cols, released, cut)`` for the RELEASE
#: plane.  512 columns is a whole number of superblocks and 640 and 320 are not,
#: which is the only distinction the release quota draws.  ``cut`` is the shard
#: extent for the one row that is also cut: a released unit's shard is the only
#: artifact that carries a ``PER_SUPERBLOCK`` RELEASE descriptor, because its
#: counts are its parent's restricted and no quota reproduces them
#: (``unit_codec._release_placement``).
def _release_cases():
    return [
        ("e2m1-cap-512c-rel3000",  E2M1_GRID, None, 32, 512, 3000, None),
        ("e2m1-cap-640c-rel3000",  E2M1_GRID, None, 32, 640, 3000, None),
        ("e2m1-cap-320c-rel96",    E2M1_GRID, None, 32, 320,   96, None),
        ("e2m1-cap-640c-rel4000",  E2M1_GRID, None,  8, 640, 4000, None),
        # A released unit's shard: 256 columns is the superblock, and a release
        # forces the column granularity to it.
        ("e2m1-cap-512c-rel3000-shard", E2M1_GRID, None, 32, 512, 3000,
         ((16, 32), (256, 512))),
    ]


def release_hashes() -> dict:
    from tessera.encode import encode_unit
    from tessera.export import _plan_for, tcq_cap_q256, wire_recipe
    from tessera.manifest import ScalePlaneKind
    from tessera.trellis import ConvCode
    from tessera.unit_artifact import build_unit_artifact

    code = ConvCode(memory=6)
    out = {}
    for label, grid, q256, rows, cols, released, cut in _release_cases():
        keys = ["bytes", "placement"]
        if cut is not None:
            keys += ["shard-bytes", "shard-placement"]
        if q256 is None:
            q256 = tcq_cap_q256(grid)
        recipe = wire_recipe(grid, q256)
        torch.manual_seed(zlib.crc32(label.encode()) & 0xFFFF)
        weight = torch.randn(rows, cols) * 0.02
        sigma = (
            recipe.channel_sigma
            if recipe.scale_plane is ScalePlaneKind.CHANNEL
            else None
        )
        try:
            rates, forests = _plan_for(grid, q256, cols, recipe.body, sigma)
            unit = encode_unit(
                weight, forests, rates, code, completion=0,
                released_positions=released, span=recipe.span,
                scale_plane=recipe.scale_plane, body=recipe.body,
                window_bits=recipe.window_bits, window_seed=recipe.window_seed,
                window_sigma=recipe.window_sigma,
                channel_sigma=recipe.channel_sigma, scale_refit=2,
            )
            _m, _r, blob = build_unit_artifact(
                unit, label, forests, q256 * grid.arity, code
            )
            shard = None
            if cut is not None:
                shard = _release_shard(blob, label, cut, q256 * grid.arity)
        except Exception as exc:        # a refusal is part of the baseline
            for key in keys:
                out[f"{label}/{key}"] = f"REFUSED {type(exc).__name__}: {exc}"
            continue
        out[f"{label}/bytes"] = hashlib.sha256(blob).hexdigest()
        # The placement, hashed separately: the bytes would also move if the
        # codes moved, and this half localises the change to the quota.
        out[f"{label}/placement"] = hashlib.sha256(
            unit.release_index.cpu().numpy().tobytes()
        ).hexdigest()
        if shard is not None:
            for key, payload in shard.items():
                out[f"{label}/shard-{key}"] = hashlib.sha256(payload).hexdigest()
    return out


def _release_shard(blob: bytes, label: str, cut, q256: int) -> "dict[str, bytes]":
    """The shard of a released unit: the one artifact with per-superblock counts.

    A whole unit's released set is ``grammar.release_quota`` of its total and a
    reader regenerates it; a shard's is the restriction of its parent's, so the
    counts travel on the wire as the RELEASE descriptor's ``PER_SUPERBLOCK``
    counts (``unit_codec._release_placement``).  That descriptor is written
    by no other row in any matrix here.  The placement is hashed beside the
    bytes for the same reason the whole unit's is.
    """
    from tessera.slicing import slice_unit
    from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact

    parsed = parse_unit_artifact(blob)
    shard = slice_unit(parsed, rows=cut[0], cols=cut[1])
    _m, _r, shard_blob = build_unit_artifact(
        shard, f"{label}.shard", parsed.forests, q256, parsed.code
    )
    return {
        "bytes": shard_blob,
        "placement": shard.release_index.cpu().numpy().tobytes(),
    }



#: The joined fresh encode (``--encode-batch``).  ``encode_linears_planes``
#: at B>1 with the exporter's ``per_unit`` mappings is a condition neither the
#: shape matrix (``encode_linear``, one unit) nor the value matrix (also one
#: unit per case) reaches, so a change that moved only joined-call bytes --
#: the per-unit mapping split, the shared-schedule application, the batched
#: verification, or batched multi-refit plane allocation and LDLQ updates --
#: reported "0 changed" here.  Two window rungs match the routed census's fresh
#: branch (``per_unit=[{} ...]``); the third adds a joined E2M1x2 LUT+TCQ
#: batch with LDLQ and the default multi-refit schedule so compact block
#: scales, skipped intermediate plane writes, and final output-plane writes are
#: covered in the byte-audit matrix.
def _batch_cases():
    return [
        ("batch-e4m3-896-128c-b4", E4M3_GRID, 896),
        ("batch-bf16-1024-128c-b4", BF16_GRID, 1024),
        ("batch-e2m1x2-896-64c-b2-ldlq", tuple_grid(E2M1_GRID, 2), 896),
        # One Gaussian and one heavy-tailed unit in one auto_student_t5 call
        # (issue 3173): each keeps its own table, and verify reads both back.
        ("batch-e4m3-768-128c-b2-auto", E4M3_GRID, 768),
    ]


def batch_hashes() -> dict:
    """The digest for each joined call: every member blob, concatenated in order.

    The CLI and the coverage test share this function; the coverage test
    additionally proves each row is the digest of the blobs ONE
    ``encode_linears_planes`` call returned, so a row cannot quietly hash a
    path it did not run.
    """
    from tessera.compensate import block_ldl
    from tessera.export import encode_linears_planes

    out = {}
    for label, grid, q256 in _batch_cases():
        try:
            torch.manual_seed(zlib.crc32(label.encode()) & 0xFFFF)
            extra = {}
            if label.endswith("-auto"):
                gaussian = torch.randn(64, 128)
                # Student-t rows with 3 degrees of freedom.
                heavy = torch.randn(64, 128) / torch.randn(3, 64, 128).square().mean(0).sqrt()
                weights = [0.02 * gaussian, 0.02 * heavy]
                per_unit = [{} for _ in weights]
                extra = {"window_source": "auto_student_t5"}
            elif label.endswith("-ldlq"):
                weights = [torch.randn(16, 64) * 0.02 for _ in range(2)]
                a = torch.randn(64, 64)
                h = (a.T @ a) / 64.0 + 0.1 * torch.eye(64)
                ldl = block_ldl(h, block=32)
                per_unit = [{"ldl": ldl, "ldl_block": 32} for _ in weights]
            else:
                weights = [torch.randn(64, 128) * 0.02 for _ in range(4)]
                per_unit = [{} for _ in weights]
            encoded = encode_linears_planes(
                weights, grid=grid, q256=q256,
                names=[f"{label}/{i}" for i in range(len(weights))],
                per_unit=per_unit, **extra)
            out[label] = hashlib.sha256(
                b"".join(exported.blob for exported, _unit, _forests in encoded)).hexdigest()
        except Exception as exc:            # a refusal is part of the baseline
            out[label] = f"REFUSED {type(exc).__name__}: {exc}"
    return out


def substack_hashes() -> dict:
    """Pin per-unit rung selection through the exporter and the shared reader.

    Each projection container is unchanged from encoding its unit alone at
    the same rung. The new condition is the expert-major rate declaration,
    not a new body/plane: priced == framed == read is checked per unit.
    """
    from tessera.export import encode_linear_planes
    from tessera.export_serving import (project_expert_plan, expert_work_units,
                                       expert_group_q256)
    from tessera.fused import pack_fused
    from tessera.serving.scheme import (validate_tessera_moe_scheme,
        expert_role_declarations, parse_tessera_expert_blob)
    from tessera.unit_artifact import read_unit_artifact

    stack = "model.layers.2.mlp.experts"
    hidden, inter = 128, 128
    shapes = {f"{stack}.{e}.{p}.weight":
              ((hidden, inter) if p == "down_proj" else (inter, hidden))
              for e in range(2) for p in ("gate_proj", "up_proj", "down_proj")}
    config = {"num_experts": 2, "hidden_size": hidden, "moe_intermediate_size": inter}
    out = {}
    for grid in (E4M3_GRID, BF16_GRID):
        choice = {"grid": grid.name, "q256": 1024,
                  "unit_q256": {stack + ".0." + p: 1088 for p in ("gate_proj", "up_proj")}}
        record = project_expert_plan(shapes, config, {stack: choice})["stacks"][stack]
        work = expert_work_units(stack, record)
        encoded = []
        for i, unit in enumerate(work):
            weight = torch.randn(unit["rows"], unit["cols"], generator=torch.Generator().manual_seed(i))
            rung = unit.get("q256", record["q256"])
            exported, _unit, _forest = encode_linear_planes(weight, grid=grid, q256=rung)
            encoded.append((unit, exported, pack_fused([
                (unit["projection"], exported.rows, exported.blob)])))
        recipe = wire_recipe(grid, 1024)
        groups = {g: {"rows": record["groups"][g]["rows"],
                      "columns": record["groups"][g]["columns"],
                      "roles": record["groups"][g]["roles"],
                      "q256": expert_group_q256(record, g),
                      "wire_stride": max(len(blob) for unit, _, blob in encoded
                                         if unit["group"] == g)} for g in ("w13", "w2")}
        scheme = {
            "family": record["family"], "grid": grid.name, "body": recipe.body.name,
            "plane": recipe.scale_plane.name, "structure": "routed_moe",
            "source_layout": record["source_layout"], "experts": 2, "groups": groups,
            "expert_ids": record["expert_ids"], "expert_classes": record["expert_classes"]}
        declared = validate_tessera_moe_scheme(scheme, stack)
        out[f"substack-{grid.name}-1024-1088/sidecar"] = hashlib.sha256(
            json.dumps(scheme, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        for unit, exported, blob in encoded:
            group = declared["groups"][unit["group"]]
            roles = expert_role_declarations(group, expert=unit["storage_expert"])
            role = next(r for r in roles if r["roles"][0][0] == unit["projection"])
            parsed = parse_tessera_expert_blob(blob, role, unit["tensor"], device="cpu")
            expected = read_unit_artifact(exported.blob)
            from tessera.unit_artifact import reconstruct_unit
            parsed_unit = parsed[0][1]
            actual = reconstruct_unit(parsed_unit.unit, parsed_unit.forests, parsed_unit.code)
            if not torch.equal(actual, expected):
                raise AssertionError(f"{unit['tensor']}: mixed declaration changed decoded bits")
            label = f"substack-{grid.name}-1024-1088/{unit['expert']}/{unit['projection']}"
            out[label + "/bytes"] = hashlib.sha256(blob).hexdigest()
            out[label + "/decode"] = hashlib.sha256(
                actual.to(torch.float32).contiguous().numpy().tobytes()).hexdigest()
            if grid.name == BF16_GRID.name:
                from tessera.decode import materialize_bf16

                values, scale = materialize_bf16(
                    parsed_unit.unit, parsed_unit.forests, parsed_unit.code)
                one_hot = torch.eye(values.shape[1], dtype=torch.float32)
                epilogue = (one_hot @ values.float().t()) * scale[None, :]
                if not torch.equal(epilogue, expected.t()):
                    raise AssertionError(f"{unit['tensor']}: T16 pair changed the canonical product")
                for suffix, tensor in (("raw-values", values), ("row-scale", scale),
                                       ("epilogue-reference", epilogue)):
                    out[label + "/" + suffix] = hashlib.sha256(
                        tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    return out

def _served_window_cases():
    """Cover each pure paired class with both served recipe selections."""
    from tessera.structure import STRUCTURES
    grid = tuple_grid(E2M1_GRID, 2)
    return [(f"served-{structure}-e2m1x2-{q256}", grid, q256, structure)
            for structure in STRUCTURES for q256 in range(128, 1025, 128)]


def encode_served_window_case(case) -> dict[str, bytes]:
    """Return the actual unit bytes and decoded float values for one case."""
    from tessera.export import served_recipe
    from tessera.unit_artifact import read_unit_artifact
    label, grid, q256, structure = case
    recipe = served_recipe(grid, q256, structure)
    weight = torch.linspace(-0.25, 0.375, 32 * 32).reshape(32, 32)
    encoded = encode_linear(weight, grid=grid, q256=q256, name=label, verify=False,
        body=recipe.body, span=recipe.span, scale_plane=recipe.scale_plane,
        window_bits=recipe.window_bits, window_seed=recipe.window_seed,
        window_sigma=recipe.window_sigma, channel_sigma=recipe.channel_sigma)
    return {"bytes": encoded.blob,
            "decode": read_unit_artifact(encoded.blob).numpy().tobytes()}


def served_window_hashes() -> dict:
    out = {}
    for case in _served_window_cases():
        for kind, payload in encode_served_window_case(case).items():
            out[case[0] + "/" + kind] = hashlib.sha256(payload).hexdigest()
    return out


def resident_hashes() -> dict:
    """Reach the R4 resident relay on real encoded bytes, including a second tile."""
    from tessera.encode import encode_unit
    from tessera.export import _plan_for
    from tessera.kernel_window_gemv import repack_window_body, PIECES_PER_TILE, WORD_LAYOUT_PIECE_MAJOR
    from tessera.trellis import ConvCode
    from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact

    label = "r4-two-tiles"
    recipe = wire_recipe(E4M3_GRID, 1024)
    rates, forests = _plan_for(E4M3_GRID, 1024, 256, recipe.body, recipe.channel_sigma)
    if set(rates) != {4}:
        raise ValueError("resident byte corpus no longer reaches one-run R4")
    torch.manual_seed(zlib.crc32(label.encode()))
    unit = encode_unit(torch.randn(520, 256) * 0.02, forests, rates,
                       completion=0, span=recipe.span, scale_plane=recipe.scale_plane,
                       body=recipe.body, window_bits=recipe.window_bits,
                       window_seed=recipe.window_seed, window_sigma=recipe.window_sigma,
                       channel_sigma=recipe.channel_sigma, scale_refit=2)
    _m, _r, blob = build_unit_artifact(unit, label, forests, 1024, ConvCode())
    parsed = parse_unit_artifact(blob)
    rep = repack_window_body(parsed.unit.body_bits, tuple(parsed.unit.rates))
    pm = rep.with_word_layout(WORD_LAYOUT_PIECE_MAJOR)
    restored = pm.words.reshape(rep.n_tiles, PIECES_PER_TILE, rep.cols, 8).permute(0, 2, 1, 3).contiguous()
    if not torch.equal(restored.reshape(-1), rep.words):
        raise ValueError("resident relay does not preserve every encoded word")
    _m, _r, after = build_unit_artifact(parsed.unit, label, parsed.forests, 1024, parsed.code)
    payloads = {"serialized_legacy": blob, "serialized_piece_major": after,
                "original_words": rep.words.numpy().tobytes(),
                "piece_major_words": pm.words.numpy().tobytes(),
                "restored_words": restored.numpy().tobytes()}
    return {label + "/" + key: hashlib.sha256(value).hexdigest() for key, value in payloads.items()}


def _bf16_fragment_hashes() -> dict:
    from tessera import rdna_regdirect_bf16 as rd
    from tessera.bf16_route import window_table_values
    from tessera.container import plane_ranges
    from tessera.decode import materialize_bf16
    from tessera.encode import encode_unit
    from tessera.export import _plan_for
    from tessera.kernel_window_gemv import Plan, WindowGemvUnit, repack_window_body
    from tessera.planes import PlaneKind
    from tessera.rdna_fragment_wire import decode_rdna_fragment
    from tessera.trellis import ConvCode
    from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact
    from tessera.wire import pack_body

    rows, cols, q256 = 32, 64, 1024
    recipe = wire_recipe(BF16_GRID, q256)
    rates, grid = _plan_for(BF16_GRID, q256, cols, recipe.body, recipe.channel_sigma)
    generator = torch.Generator().manual_seed(1872)
    units, references, bodies = [], [], []
    for name in ("gate", "up"):
        encoded = encode_unit(torch.randn(rows, cols, generator=generator), grid, rates,
                              body=recipe.body, span=recipe.span, completion=0, scale_plane=recipe.scale_plane,
                              window_bits=recipe.window_bits, window_sigma=recipe.window_sigma,
                              window_seed=recipe.window_seed, channel_sigma=recipe.channel_sigma)
        manifest, region, blob = build_unit_artifact(encoded, name, grid, q256, ConvCode())
        parsed = parse_unit_artifact(blob)
        unit = parsed.unit
        tile, scale = materialize_bf16(unit, parsed.forests, parsed.code)
        references.append(tile)
        bodies.append(next(region[start:start + size] for plane, start, size, _ in
                           plane_ranges(manifest, manifest.terminals[0]) if plane.kind == PlaneKind.BODY))
        units.append(WindowGemvUnit(repack_window_body(unit.body_bits, unit.rates),
                     window_table_values(unit.window_codes), scale, unit.window_bits, Plan(), family="value"))

    result = {}
    # The low R bits of a window state reproduce the current column's BODY code.
    state_low = torch.arange(1 << recipe.window_bits).to(torch.uint8).view(1, 1, -1)
    masks = (1 << torch.tensor(rates)) - 1
    for group, count in (("gate_up", 2), ("down", 1)):
        label = f"fragment-bf16-{group}/"
        stack = rd.repack_bf16_stack([units[:count]], table_experts=1, tables_per_expert=1)
        result[label + "resident_bytes"] = rd.prepared_bytes(stack)
        result[label + "priced_bytes"] = rd.resident_bytes(rows, rates, projection_group=group,
                                window_bits=recipe.window_bits, table_experts=1, tables_per_expert=1)
        codes = decode_rdna_fragment(stack.wire, state_low)[0] & masks
        payloads = {"decode": rd.dump(stack)[0].view(torch.int16).numpy().tobytes(),
                    "reference": torch.stack(references[:count]).view(torch.int16).numpy().tobytes(),
                    "restored_body": b"".join(pack_body(plane, rates) for plane in codes),
                    "body": b"".join(bodies[:count])}
        result.update((label + key, hashlib.sha256(data).hexdigest()) for key, data in payloads.items())
    return result


def fragment_hashes() -> dict:
    """Preserve serialized BODY bytes and decoded E4M3 and BF16 words."""
    from tessera import sm86_regdirect
    from tessera.decode import replay_window
    from tessera.encode import encode_unit
    from tessera.export import _plan_for
    from tessera.rdna_fragment_wire import decode_rdna_fragment, repack_fragment as repack_rdna
    from tessera.rdna_regdirect import resident_bytes
    from tessera.regdirect_routed import FragmentStack, KSTEP, MODES, ZERO_PAGE_BYTES, fragment_stack
    from tessera.serving.residency import resident_storage_bytes
    from tessera.fragment_geometry import regdirect_unit_bytes
    from tessera.trellis import ConvCode
    from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact
    from tessera.wire import pack_body

    result = _bf16_fragment_hashes()
    for rate in FRAGMENT_RATES:
        recipe = wire_recipe(E4M3_GRID, rate * 256)
        rates, forests = _plan_for(E4M3_GRID, rate * 256, 256, recipe.body, recipe.channel_sigma)
        generator = torch.Generator().manual_seed(rate + 731)
        unit = encode_unit(torch.randn(256, 256, generator=generator) * 0.02, forests, rates,
                           completion=0, span=recipe.span, scale_plane=recipe.scale_plane,
                           body=recipe.body, window_bits=recipe.window_bits,
                           window_seed=recipe.window_seed, window_sigma=recipe.window_sigma,
                           channel_sigma=recipe.channel_sigma, scale_refit=2)
        _m, _r, blob = build_unit_artifact(unit, "fragment-audit", forests, rate * 256, ConvCode())
        parsed = parse_unit_artifact(blob)
        native = torch.tensor(E4M3_GRID.native, dtype=torch.uint8)
        table = native[parsed.unit.window_codes.long()]
        body = pack_body(parsed.unit.body_bits, rates)
        state = replay_window(parsed.unit.body_bits, 14, rate)
        for group, count in (("gate_up", 2), ("down", 1)):
            label = f"fragment-{group}-r{rate}"
            fragment = repack_fragment((body,) * count, rates, rows=256, cols=256,
                                       projection_group=group)
            decoded = decode_fragment(fragment, table.repeat(count, 1))
            expected = table[state].repeat(count, 1)
            # The low R state bits are exactly the current BODY code.
            identity = (torch.arange(1 << 14) & 255).to(torch.uint8).repeat(count, 1)
            restored = decode_fragment(fragment, identity) & ((1 << rate) - 1)
            restored_body = b"".join(pack_body(b, rates) for b in restored.reshape(count, 256, 256))
            steps = 8 if count == 2 else 4
            expected_words = steps * (history_lanes(rate) + 2 * 8 * 32) * rate
            if fragment.words.numel() != expected_words:
                raise AssertionError("fragment footprint differs from data plus compact history")
            boundaries = torch.cat((fragment.history_offsets, fragment.unit_offsets[0, 0, :1]))
            result[label + "/history_strides"] = boundaries.diff().tolist()
            payloads = {"body": body * count, "restored_body": restored_body,
                        "decode": decoded.numpy().tobytes(), "reference": expected.numpy().tobytes(),
                        "fragment_words": fragment.words.numpy().tobytes(),
                        "permutation": fragment.perm.numpy().tobytes()}
            rdna = repack_rdna((body,) * count, rates, rows=256, cols=256, projection_group=group, window_bits=14)
            scales = (parsed.unit.scale_rows.float() * parsed.unit.scale_global).repeat(1, count, 1)
            expert = (parsed.unit.body_bits.expand(count, -1, -1), rates, None, table.repeat(count, 1), scales[0])
            planes = fragment_stack(MODES[group], [expert])
            sm121 = FragmentStack(**planes)
            result[label + "/sm121_resident_bytes"] = resident_storage_bytes(enumerate(sm121.planes()))
            roles = ("gate_proj", "up_proj") if group == "gate_up" else ("down_proj",)
            result[label + "/sm121_priced_bytes"] = ZERO_PAGE_BYTES + sum(
                regdirect_unit_bytes(dict(group="w13" if count == 2 else "w2", projection=role,
                                          rows=256, cols=256, rates=rates, window_bits=14))
                for role in roles)
            weight = sm86_regdirect.prepare(**planes)
            result[label + "/sm86_resident_bytes"] = sm86_regdirect.resident_bytes(weight)
            result[label + "/sm86_priced_bytes"] = (4 * expected_words + 20 + 2 * (len(rates) // KSTEP)
                                                    + count * table.nbytes + scales.nbytes)
            actual = rdna.residency_bytes() + table.nbytes + scales.nbytes
            priced = resident_bytes(256, rates, projection_group=group, window_bits=14,
                                    table_experts=1, tables_per_expert=1)
            if actual != priced:
                raise AssertionError(f"{label} occupies {actual} RDNA bytes, priced {priced}")
            result[label + "/rdna_resident_bytes"] = actual
            result[label + "/rdna_priced_bytes"] = priced
            payloads["rdna_decode"] = decode_rdna_fragment(rdna, table).numpy().tobytes()
            codes = decode_rdna_fragment(rdna, identity[:1])[0] & ((1 << rate) - 1)
            payloads["rdna_restored_body"] = b"".join(pack_body(plane, rates) for plane in codes)
            for key, payload in payloads.items():
                result[label + "/" + key] = hashlib.sha256(payload).hexdigest()
    result.update(fragment_a4_hashes())
    return result


def fragment_a4_hashes(half=16) -> dict:
    """Compare RDNA E2M1 row pairs and scales to the serialized unit."""
    from dataclasses import replace
    from tessera.compact_prep import WindowLutUnit, parse_compact_wire, prepare_window_lut_compact
    from tessera.decode import decode_codes_mixed
    from tessera.encode import encode_unit
    from tessera.export import _plan_for
    from tessera.kernel_window_gemv import repack_window_body
    from tessera.lane_planes import lut_scale_bytes, pack_scale_nibbles
    from tessera.planes import PlaneKind
    from tessera.rdna_fragment_wire_a4 import decode_a4_fragment, prepared_bytes, repack_a4_stack, resident_bytes
    from tessera.stock import e2m1_nibbles
    from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact, parse_unit_metadata
    from tessera.wire import pack_body

    grid, q256, rows, cols = tuple_grid(E2M1_GRID, 2), 512, 128, 256
    recipe = wire_recipe(grid, q256)
    rates, _ = _plan_for(grid, q256, cols, recipe.body)
    units, references, bodies = [], [], []
    for seed in (41, 42):
        weight = torch.randn(rows, cols, generator=torch.Generator().manual_seed(seed)) * .02
        unit = encode_unit(weight, grid, rates, completion=0, body=recipe.body, span=recipe.span,
                           scale_plane=recipe.scale_plane, window_bits=recipe.window_bits,
                           window_seed=recipe.window_seed, window_sigma=recipe.window_sigma, scale_refit=2,
                           group=max(32, half), half=half)
        _, _, blob = build_unit_artifact(unit, "fragment-a4", grid, q256 * grid.arity)
        parsed = parse_unit_artifact(blob)
        u = parsed.unit
        bodies.append(parse_unit_metadata(blob).chunks[PlaneKind.BODY])
        units.append(WindowLutUnit(repack_window_body(u.body_bits, u.rates), u.window_codes.byte(),
                                   pack_scale_nibbles(u.scale_refine, rows, cols, u.half), lut_scale_bytes(u.scale_lut, "cpu"),
                                   u.scale_global, u.window_bits, rows, cols, grid.arity, u.half, None, 0))
        if half != 16:
            compact = prepare_window_lut_compact(parse_compact_wire(blob, "cpu"), device="cpu")
            if compact.half != half or not torch.equal(compact.scale_plane, units[-1].scale_plane):
                raise AssertionError("RDNA compact intake changed the scale groups")
            units[-1] = compact
        nibbles = e2m1_nibbles(decode_codes_mixed(u, parsed.forests, parsed.code), parsed.grid)
        scales = u.scale_lut[u.scale_refine.long()].reshape(rows, -1)
        references.append(torch.cat((nibbles, scales), dim=1).numpy().tobytes())

    result = {}
    for group, count in (("gate_up", 2), ("down", 1)):
        label = f"fragment-a4-{group}/"
        wire = repack_a4_stack([units[:count]], tables_per_expert=1)
        result[label + "rdna_a4_seed_tiles"] = wire.seeds.size(1)
        result[label + "rdna_a4_resident_bytes"] = prepared_bytes(wire)
        result[label + "rdna_a4_priced_bytes"] = resident_bytes(
            rows, rates, projection_group=group, window_bits=wire.window_bits, tables_per_expert=1, half=half)
        decoded = decode_a4_fragment(wire)[0]
        packed = wire.scale_plane[0].permute(1, 2, 0, 3).flatten(2)
        indices = torch.stack((packed >> 4, packed & 15), dim=-1).flatten(2)[:, :, :rows]
        scales = wire.scale_lut[0, torch.arange(count)[:, None, None], indices.long()]
        scales = scales.transpose(1, 2)
        identity = torch.arange(1 << wire.window_bits).byte().reshape(1, 1, -1)
        digits = decode_a4_fragment(replace(wire, tables=identity))[0]
        body_codes = ((digits[:, 0::2] << 4) | digits[:, 1::2]) & ((1 << torch.tensor(rates)) - 1)
        payloads = {"rdna_a4_decode": torch.cat((decoded, scales), dim=-1).numpy().tobytes(),
                    "reference": b"".join(references[:count]), "body": b"".join(bodies[:count]),
                    "rdna_a4_restored_body": b"".join(pack_body(b, rates) for b in body_codes)}
        result.update({label + key: hashlib.sha256(value).hexdigest() for key, value in payloads.items()})
    return result


def rdna_routed_table_hashes() -> dict:
    """RDNA routed stacks hold each decode table once, priced by the exporter's keys (tessera#2560).

    One real encoded unit per family serves the table ``served_table_sha256`` keys; a second
    real wire is the same unit with one bit of one window code flipped, serialized and parsed
    again.  The runtime table of each wire must hash to that wire's key.  A two-expert stack is
    packed by ``rdna_target.pack_routed_stacks`` and priced by ``rdna_routed_stack_resident_bytes``
    over the keys: ``shared`` reads the first wire for every unit and holds one table;
    ``one_bit`` reads the second wire for one down unit and holds two.
    """
    from dataclasses import replace
    from tessera import rdna_fragment_wire_a4, rdna_regdirect, rdna_regdirect_bf16
    from tessera.bf16_route import window_table_values
    from tessera.compact_prep import WindowLutUnit
    from tessera.container import parse
    from tessera.decode import materialize_bf16
    from tessera.export import served_recipe
    from tessera.kernel_window_gemv import Plan, WindowGemvUnit, repack_window_body
    from tessera.lane_planes import lut_scale_bytes, pack_scale_nibbles
    from tessera.resident_pricing import rdna_routed_stack_resident_bytes
    from tessera.serving.rdna_target import pack_routed_stacks
    from tessera.table_plan import rdna_routed_table_plan, rdna_table_bank_plan
    from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact, parse_unit_metadata
    from tessera.unit_codec import served_table_sha256

    rows = cols = 64

    def runtime_unit(family, grid, blob):
        """The unit the dispatcher packs from one wire, and that wire's table key."""
        parsed = parse_unit_artifact(blob)
        u, rep = parsed.unit, repack_window_body(parsed.unit.body_bits, parsed.unit.rates)
        if family == "value":
            unit = WindowGemvUnit(rep, window_table_values(u.window_codes),
                                  materialize_bf16(u, parsed.forests, parsed.code)[1], u.window_bits, Plan(),
                                  family="value")
            served = unit.table
        elif family == "e4m3":
            native = torch.zeros(256, dtype=torch.uint8)
            native[:grid.size] = torch.tensor(grid.native, dtype=torch.uint8)
            unit = WindowGemvUnit(rep, torch.zeros(1 << u.window_bits, dtype=torch.bfloat16),
                                  (u.scale_rows.float() * u.scale_global).contiguous(), u.window_bits, Plan(),
                                  codes_of_state=u.window_codes.byte(), native=native, family="e4m3")
            served = native[unit.codes_of_state.long()]
        else:
            unit = WindowLutUnit(rep, u.window_codes.byte(), pack_scale_nibbles(u.scale_refine, rows, cols),
                                 lut_scale_bytes(u.scale_lut, "cpu"), u.scale_global, u.window_bits, rows, cols,
                                 grid.arity, u.half, None, 0)
            served = unit.codes
        key = served_table_sha256(parse_unit_metadata(blob))
        if hashlib.sha256(served.contiguous().view(torch.uint8).numpy()).hexdigest() != key:
            raise AssertionError(f"{family}: the runtime table is not the bytes served_table_sha256 keys")
        return unit, key

    result = {}
    for family, grid, q256, module, repack, table in (
            ("value", BF16_GRID, 1024, rdna_regdirect_bf16, "repack_bf16_stack", lambda v: v.table),
            ("e4m3", E4M3_GRID, 1024, rdna_regdirect, "repack_e4m3_stack", rdna_regdirect.served_table),
            ("e2m1", tuple_grid(E2M1_GRID, 2), 512, rdna_fragment_wire_a4, "repack_a4_stack", lambda v: v.codes)):
        weight = torch.randn(rows, cols, generator=torch.Generator().manual_seed(2560)) * .02
        recipe = served_recipe(grid, q256, "routed_moe")
        blob = encode_linear(weight, name=f"rdna-routed-{family}", grid=grid, q256=q256, body=recipe.body,
                             span=recipe.span, scale_plane=recipe.scale_plane, window_bits=recipe.window_bits,
                             window_seed=recipe.window_seed, window_sigma=recipe.window_sigma,
                             channel_sigma=recipe.channel_sigma).blob
        parsed = parse_unit_artifact(blob)
        unit, key = runtime_unit(family, grid, blob)
        for bit in range(16):        # the lowest bit of the first window code that moves its served bytes
            codes = parsed.unit.window_codes.clone()
            codes[0] ^= 1 << bit
            if int(codes[0]) >= grid.size:
                continue
            other_blob = build_unit_artifact(replace(parsed.unit, window_codes=codes), f"rdna-routed-{family}-bit",
                                             parsed.forests, parse(blob).manifest.branch.root_q256, parsed.code,
                                             fixture_id=None)[2]
            other, other_key = runtime_unit(family, grid, other_blob)
            if other_key != key:
                break
        cases = [("shared", (unit, unit), (unit, unit)), ("one_bit", (unit, unit), (unit, other))]
        if family == "e2m1":
            cases.append(("indexed", (unit, other, unit), (other, unit, other)))
        for condition, gate, down in cases:
            wires = [other_blob if d is other else blob for d in down]
            label = f"rdna-routed-{family}-{condition}/"
            w13, w2 = pack_routed_stacks(gate, gate, down, table=table,
                                         repack=getattr(module, repack))
            layouts = [{"expert": e, "group": "w2" if role == "down_proj" else "w13", "projection": role,
                        "rows": rows, "cols": cols, "rates": tuple(int(r) for r in parsed.unit.rates),
                        "window_bits": parsed.unit.window_bits, "table_sha256": other_key if d is other else key}
                       for role, row in (("gate_proj", gate), ("up_proj", gate), ("down_proj", down))
                       for e, d in enumerate(row)]
            published = {"value": "TESSERA_BF16", "e4m3": "TESSERA_FP8", "e2m1": "TESSERA_NVFP4"}[family]
            priced = rdna_routed_stack_resident_bytes(published, len(gate), layouts, backend="gfx1201",
                                                      table_plan=rdna_table_bank_plan if family == "e2m1" else rdna_routed_table_plan)[0]
            if condition == "indexed":
                result[label + "indices"] = [wire.table_index.tolist() for wire in (w13, w2)]
            actual = module.prepared_bytes(w13, w2)
            if actual != priced:
                raise AssertionError(f"{label} holds {actual} RDNA bytes, priced {priced}")
            result.update({label + "resident_bytes": actual, label + "priced_bytes": priced,
                           label + "tables": [list(w13.tables.shape), list(w2.tables.shape)],
                           label + "w2_reads_w13": w2.tables is w13.tables,
                           label + "down_wires": [hashlib.sha256(wire).hexdigest() for wire in wires]})
    return result


class ProjectionCase(NamedTuple):
    label: str
    grid: PayloadGrid
    q256: int
    condition: str


def _projection_cases():
    return [ProjectionCase(f"projection-{grid.name}-{condition}", grid, rung, condition)
            for grid, rung in ((E4M3_GRID, 1024), (BF16_GRID, 1792), (tuple_grid(E2M1_GRID, 2), 896))
            for condition in ("nope", "head", "mla")]


_PROJECTION_ENCODES: dict = {}  # One source per grid: head and mla share an encode.


def projection_record(case: ProjectionCase) -> dict:
    """Audit padding and direct buffers with the existing wire and resident owners."""
    from tessera.export import encode_linear_planes, served_recipe
    from tessera.export_serving import dense_library_for, family_for
    from tessera.serving.dense_ownership import partition_members, source_padding_rows
    from tessera.metadata import direct_consumer_resident_bytes
    from tessera.projection import direct_consumer_weight
    from tessera.serving_parts import dense_resident_bytes_resident_mode
    from tessera.unit_artifact import parse_unit_artifact
    from tessera.window_geometry import TILE_ROWS

    prefix = "model.layers.0.self_attn."
    padding = 0
    if case.condition == "nope":
        owner = prefix + "fused_qkv_a_proj"
        members = [prefix + "q_a_proj.weight", prefix + "kv_a_proj_with_mqa.weight"]
        config = {"mla_use_nope": True, "qk_rope_head_dim": 64}
        pads = source_padding_rows(owner, members, config)
        parts = partition_members(owner, members, dict.fromkeys(members, 64), [64, 128], padding_rows=pads)
        padding = parts[1].padding_rows
        role = parts[1].role
    elif case.condition == "head":
        owner, role = prefix + "indexer.wk_weights_proj", "weights_proj"
    else:
        owner, role = prefix + "kv_b_proj", "kv_b_proj"
    key = (case.grid.name, case.q256, padding)
    if key not in _PROJECTION_ENCODES:
        source = torch.randn(64, 256, generator=torch.Generator().manual_seed(
            zlib.crc32(case.grid.name.encode()) & 0xFFFF)).bfloat16()
        original = source.clone()
        weight = torch.nn.functional.pad(source, (0, 0, 0, padding)) if padding else source
        recipe = served_recipe(case.grid, case.q256, "dense")
        _PROJECTION_ENCODES[key] = encode_linear_planes(
            weight.float(), grid=case.grid, q256=case.q256, name=key[0],
            body=recipe.body, span=recipe.span, scale_plane=recipe.scale_plane,
            window_bits=recipe.window_bits, window_seed=recipe.window_seed,
            window_sigma=recipe.window_sigma, channel_sigma=recipe.channel_sigma)[:2]
        if not torch.equal(source, original):
            raise AssertionError("the audit changed its source tensor")
    exported, unit = _PROJECTION_ENCODES[key]
    parsed = parse_unit_artifact(exported.blob)
    wire = int(parsed.manifest.terminals[0].exact_bytes)
    if wire != exported.exact_bytes:
        raise AssertionError("the wire accountant disagrees with the encoded region")
    family = family_for(case.grid)
    layout = {"rows": exported.rows, "cols": exported.columns, "rates": unit.rates,
              "window_bits": unit.window_bits, "tile_rows": TILE_ROWS}
    if family == "TESSERA_NVFP4":
        layout.update(arity=parsed.grid.arity, half=unit.half)
    native_library, lane = dense_library_for(family, [layout])
    native = dense_resident_bytes_resident_mode(family, exported.rows, exported.columns, native_roles=[layout],
                                               native_library=native_library, lane=lane)
    direct = 0
    if case.condition != "nope":
        costs = direct_consumer_resident_bytes(owner, family, exported.rows, exported.columns,
                                               [(role, exported.rows)])
        cache = direct_consumer_weight(exported.blob, owner, role, family)
        direct = cache.numel() * cache.element_size()
        if direct != costs["resident_bytes_resident_mode"] or direct != costs["resident_bytes_stock"]:
            raise AssertionError("the direct byte rule disagrees with the retained buffer")
    return {"source_rows": 64, "source_cols": 256,
            "padding_rows": padding, "encoded_rows": exported.rows,
            "wire_accounted_bytes": wire, "container_bytes": len(exported.blob),
            "native_resident_bytes": native, "direct_buffer_bytes": direct,
            "resident_bytes": native + direct, "wire_and_direct_buffer_bytes": wire + direct,
            "blob_sha256": hashlib.sha256(exported.blob).hexdigest()}


def projection_hashes() -> dict:
    return {case.label: projection_record(case) for case in _projection_cases()}



def decode_hashes() -> dict:
    from tessera.unit_artifact import read_unit_artifact  # late: keeps import cheap

    out = {}
    paths = sorted({p for g in ARTIFACT_GLOBS for p in glob.glob(g)})
    for path in paths:
        key = path.replace("/home/rob/tessera-runs/", "")
        try:
            blob = open(path, "rb").read()
            tensor = read_unit_artifact(blob)
            digest = hashlib.sha256(
                tensor.to(torch.float32).contiguous().numpy().tobytes()
            ).hexdigest()
        except Exception as exc:
            digest = f"FAILED {type(exc).__name__}: {exc}"
        out[key] = digest
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?")
    ap.add_argument("--diff", nargs=2, metavar=("BEFORE", "AFTER"))
    ap.add_argument("--encode-only", action="store_true")
    a = ap.parse_args()

    if a.diff:
        before = json.load(open(a.diff[0]))
        after = json.load(open(a.diff[1]))
        changed = 0
        # Over the sections the two files actually hold, never a roster of the
        # sections this file knew about when it was written: a matrix added
        # later and left out of such a roster is a matrix ``--diff`` silently
        # reports "0 changed" for, which is the failure the whole harness is
        # against.  ``layout`` (issue #143) would have been exactly that.
        for section in sorted(set(before) | set(after)):
            b, c = before.get(section, {}), after.get(section, {})
            for key in sorted(set(b) | set(c)):
                if b.get(key) != c.get(key):
                    changed += 1
                    print(f"{section} CHANGED {key}\n    before {b.get(key)}\n    after  {c.get(key)}")
        print(f"{changed} changed of "
              f"{sum(len(rows) for rows in before.values())}")
        return 1 if changed else 0

    report = {
        "encode": encode_hashes(),
        "layout": layout_hashes(),
        "release": release_hashes(),
        "rank_span": rank_span_hashes(),
        "shared_alphabet": shared_alphabet_hashes(),
        "resident": resident_hashes(),
        "fragment": fragment_hashes(),
        "batch": batch_hashes(),
        "substack": substack_hashes(),
        "served_window": served_window_hashes(),
        "projection": projection_hashes(),
        "rdna_routed": rdna_routed_table_hashes(),
    }
    if not a.encode_only:
        report["decode"] = decode_hashes()
    text = json.dumps(report, indent=2, sort_keys=True)
    if a.path:
        open(a.path, "w").write(text + "\n")
        value = len(_value_cases())
        # The split is printed, not just the total: a reader of a "0 changed"
        # needs to know how much of it was shape arithmetic, since that is the
        # half that answered zero to the CHANNEL fixes (issue #39), and how
        # much was the release rows, which the encode matrix structurally
        # cannot carry (issue #27), or the layout rows, which carry the three
        # planes neither of the first two writes (issue #143).
        print(f"wrote {a.path}: {len(report['encode'])} encodes "
              f"({len(report['encode']) - value} shape, {value} value), "
              f"{len(report['layout'])} layout rows, "
              f"{len(report['release'])} release rows, "
              f"{len(report['rank_span'])} rank-span rows, "
              f"{len(report['resident'])} resident rows, "
              f"{len(report.get('batch', {}))} batch rows, "
              f"{len(report['substack'])} sub-stack rows, "
              f"{len(report['served_window'])} served-window rows, "
              f"{len(report['projection'])} projection rows, "
              f"{len(report['rdna_routed'])} RDNA routed-table rows, "
              f"{len(report.get('decode', {}))} decodes")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
