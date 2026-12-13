"""Rank-local byte spans: the bytes of one shared unit blob a TP rank reads.

A Tessera unit is written once and every rank of any ``tensor_parallel_size``
cuts its own shard (``tessera.slicing``).  This module says which BYTES of
that one blob the cut reads, so a store (``TierStore``: pinned host RAM, an
RDMA RAM disk, NVMe) can give each rank its ``1/tp`` of the payload and no
more.  It reads only the header and the manifest (``container.parse_head``).
Planning and refusal both work without torch.
``tessera.tp_assemble`` builds the rank's unit from the
fetched spans, bit for bit the unit ``slicing.slice_unit`` cuts from the whole
blob.

No single contiguous ``1/tp`` span exists on either axis, and the wire is not
changed to make one.  BODY is column-major bit streams; the block scale planes
are row-major.  So:

* a **column** cut reads one BODY span and one span per output row of each
  block scale plane (DIAG_SU: one span; DIAG_SV, or a CHANNEL row scale: whole);
* a **row** cut reads one BODY span per column and one span of each block
  scale plane (DIAG_SV: one span; DIAG_SU: whole).

A row cut at ``r0 > 0`` also reads a **halo** per column (``body_halo``): the
rows just above ``r0`` that hold the trellis state the shard starts from.  A
whole unit stores no state at any row, and the decoder's state is a function
of the last rows of the stream (``slicing._initial_state``), so these bits
are the state.  The depth is the register's, not a round number: a WINDOW
column reads ``ceil(window_bits / rate)`` steps; a TCQ column reads ``memory +
1`` super-symbols, at the largest memory order a reader can resolve
(``trellis.replayable_codes``), because the manifest does not name the code.
A halo span is the only span on which a rank reads bytes that another rank
holds exclusively.  The other spans that every rank reads whole are the
``header`` (24-byte header and manifest), ``alphabet``, ``descendant`` and the
diagonal on the uncut axis.  A minor-9 unit's ALPHABET plane is empty, so its
plan has no ``alphabet`` span: the rank reads the shared table once per
distinct ``shared_alphabet_sha256``, not once per unit (``tp_assemble``).

Integrity: every digest on the wire covers a whole plane or region, so a rank
that holds part of a plane can verify none of them.  The store verifies the
blob once with ``container.parse`` when it stages it.  ``tp_assemble`` runs
the window-local checks (scale words, diagonals, rate quota) on what it holds.
At ``tp_size == 1`` the one span is the whole blob, and the reader is
``parse_unit_artifact`` with every digest.

Refused by name, never served by replicating the whole unit: a scale or
diagonal plane that is not whole (``manifest.check_scale_plane_shape``, or a
prefix terminal), a rotated unit or
a straddling scale block (``shard_geometry.unsliceable_reason``), a cut off the
granularity (``shard_geometry.manifest_granularity``), a column cut that
breaks the rate quota, RELEASE (its placement ranks a decode of the whole
superblock, all rows), a non-empty COMPLETION, a parent that is a shard, and a
blob that is not the full terminal.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate

from .container import ParsedHead, parse, parse_head, plane_ranges
from .errors import GrammarError, TruncationError
from .manifest import BodyKind, Manifest, ScalePlaneKind, check_scale_plane_shape
from .planes import PlaneKind
from .shard_geometry import _steps_of, manifest_block_columns, manifest_granularity, unsliceable_reason
from .trellis import replayable_codes

__all__ = [
    "AXES",
    "SHARED_PLANES",
    "HALO_PLANE",
    "ShardByteSpan",
    "plan_tp_byte_slices",
    "plan_segments",
    "verified_unit_generation",
    "verified_generations",
]

#: ``whole`` is the one span of a world of one; ``row``/``column`` are
#: ``slicing``'s axes.
AXES = ("whole", "row", "column")
#: Spans every rank reads whole: they carry no row and no column of the weight.
SHARED_PLANES = frozenset({"header", "alphabet", "descendant"})
#: The rows above a row cut that carry its start state.
HALO_PLANE = "body_halo"


@dataclass(frozen=True)
class ShardByteSpan:
    """One contiguous byte range of the shared blob that one rank reads.

    ``offset_bytes`` is absolute in the blob the store holds (the unit's own
    bytes start at the planner's ``base_offset``).  ``plane`` is a ``PlaneKind``
    name in lower case, or ``header``, ``body_halo`` or ``whole``.
    """

    unit_id: str
    axis: str
    tp_rank: int
    tp_size: int
    plane: str
    offset_bytes: int
    length_bytes: int
    generation: bytes | None = None


def verified_unit_generation(blob: bytes) -> bytes:
    """Verify a complete Tessera artifact once with ``container.parse`` and return its manifest digest.

    Refuses legal prefix terminals or truncated artifacts: only the full terminal
    matching the header's declared plane-region length verifies ``manifest.payload_digest``.
    """
    head = parse_head(blob)
    full = max(head.manifest.terminals, key=lambda terminal: terminal.exact_bytes)
    want_bytes = head.region_offset + full.exact_bytes
    if head.region_bytes != full.exact_bytes or len(blob) != want_bytes:
        raise TruncationError(
            f"{head.manifest.branch.unit_id}: expected complete {want_bytes}-byte artifact "
            f"(header declares {head.region_bytes} B, full terminal is {full.exact_bytes} B), "
            f"got {len(blob)} B")
    parsed = parse(blob)
    if parsed.terminal != full or len(parsed.plane_region) != head.region_bytes:
        raise TruncationError(
            f"{head.manifest.branch.unit_id}: artifact is not the full terminal "
            f"({len(parsed.plane_region)} of {full.exact_bytes} plane bytes)")
    return parsed.manifest.manifest_digest()


def verified_generations(units: Mapping[str, bytes]) -> dict[str, bytes]:
    """Verify every Tessera blob in ``units`` and map each ``unit_id`` to its manifest digest."""
    return {str(unit_id): verified_unit_generation(blob) for unit_id, blob in units.items()}


@dataclass(frozen=True)
class Segment:
    """A span and the bits of it the assembler reads: ``bit_skip`` bits into
    the span, ``bit_len`` bits long.  ``index`` is the column (BODY, halo) or
    output row (a block scale plane cut by column) the bits belong to."""

    span: ShardByteSpan
    bit_skip: int
    bit_len: int
    index: int = 0


def _head(head) -> ParsedHead:
    return head if isinstance(head, ParsedHead) else parse_head(head)


def plan_tp_byte_slices(head, *, unit_id: "str | None" = None, axis: str, tp_rank: int,
                        tp_size: int, base_offset: int = 0) -> "tuple[ShardByteSpan, ...]":
    """The byte spans rank ``tp_rank`` of ``tp_size`` reads for an ``axis`` cut.

    ``head`` is a ``container.ParsedHead`` or a byte prefix of the blob that
    holds the header and the manifest.  ``axis`` is ``row`` or ``column``
    (``whole`` only at ``tp_size == 1``, where any axis gives the one span of
    the whole blob).  ``unit_id`` defaults to the manifest's.
    """
    return tuple(segment.span for segment in plan_segments(
        head, unit_id=unit_id, axis=axis, tp_rank=tp_rank, tp_size=tp_size,
        base_offset=base_offset))


def rank_window(extent: int, tp_rank: int, tp_size: int) -> "tuple[int, int]":
    """``[lo, hi)``: the equal share of ``extent`` that rank ``tp_rank`` holds."""
    width = extent // tp_size
    return tp_rank * width, (tp_rank + 1) * width


def halo_steps(manifest: Manifest, rate: int, s0: int) -> int:
    """Trellis steps above step ``s0`` that hold the start state of a ``rate`` column."""
    if not rate:
        return 0                       # a zero-rate column stores no bits
    if manifest.body is BodyKind.WINDOW:
        return min(s0, -(-manifest.window_bits // rate))
    memory = max(code.memory for code in replayable_codes())
    return min(s0, (memory + 1) * manifest.span)


def plan_segments(head, *, unit_id: "str | None" = None, axis: str, tp_rank: int,
                  tp_size: int, base_offset: int = 0) -> "list[Segment]":
    """``plan_tp_byte_slices`` with the bit positions ``tp_assemble`` reads.

    One plan for the store and the assembler, so the two cannot disagree on
    which bytes hold which bits.
    """
    if type(tp_size) is not int or tp_size < 1:
        raise GrammarError(f"tp_size must be a positive integer, got {tp_size!r}")
    if type(tp_rank) is not int or not 0 <= tp_rank < tp_size:
        raise GrammarError(f"tp_rank {tp_rank!r} is not a rank of tp_size {tp_size}. "
                           f"Use an integer in [0, {tp_size}).")
    if type(base_offset) is not int or base_offset < 0:
        raise GrammarError(f"base_offset must be a non-negative integer, got {base_offset!r}")
    if axis not in AXES:
        raise GrammarError(f"axis is one of {AXES}, got {axis!r}")
    head = _head(head)
    manifest = head.manifest
    generation = manifest.manifest_digest()
    unit_id = manifest.branch.unit_id if unit_id is None else str(unit_id)
    if tp_size == 1:
        total = head.region_offset + head.region_bytes
        return [Segment(ShardByteSpan(unit_id, "whole", 0, 1, "whole", base_offset, total, generation),
                        0, 8 * total)]
    if axis == "whole":
        raise GrammarError(f"a world of {tp_size} ranks cuts a row or a column axis, not 'whole'")
    full = _require_cuttable(head, axis, tp_size)
    geometry = manifest.geometry
    rows, cols = geometry.rows, geometry.columns
    lo, hi = rank_window(rows if axis == "row" else cols, tp_rank, tp_size)
    region = 8 * (base_offset + head.region_offset)
    out = []
    planes = {descriptor.kind: (region + 8 * offset, descriptor.element_bits)
              for descriptor, offset, _content, _total in plane_ranges(manifest, full)}
    elements = dict(zip(manifest.plane_order, full.plane_elements))
    # Each plane's content bits: no span may leave the plane it reads.
    limits = {kind.name.lower(): (start, start + elements[kind] * width)
              for kind, (start, width) in planes.items()}
    limits["header"] = (8 * base_offset, 8 * (base_offset + head.region_offset))
    limits[HALO_PLANE] = limits["body"]

    def add(plane: str, bit: int, length: int, index: int = 0) -> None:
        if length <= 0:
            return
        low, high = limits[plane]
        if bit < low or bit + length > high:
            raise GrammarError(
                f"the {plane} span at bits [{bit}, {bit + length}) leaves the plane's "
                f"content [{low}, {high})")
        first, end = bit // 8, -(-(bit + length) // 8)
        out.append(Segment(ShardByteSpan(unit_id, axis, tp_rank, tp_size, plane, first, end - first, generation),
                           bit - 8 * first, length, index))

    add("header", 8 * base_offset, 8 * head.region_offset)
    for kind in (PlaneKind.ALPHABET, PlaneKind.DESCENDANT):
        start, width = planes[kind]
        add(kind.name.lower(), start, elements[kind] * width)
    _body(manifest, axis, lo, hi, planes[PlaneKind.BODY][0], add)
    for kind, block in ((PlaneKind.SCALE_BASE, geometry.group_weights),
                        (PlaneKind.SCALE_REFINE, geometry.half_weights)):
        if elements[kind]:
            start, width = planes[kind]
            per_row = cols // block
            if axis == "row":
                add(kind.name.lower(), start + lo * per_row * width, (hi - lo) * per_row * width)
            else:
                for row in range(rows):
                    add(kind.name.lower(), start + (row * per_row + lo // block) * width,
                        (hi - lo) // block * width, row)
    for kind, cut in ((PlaneKind.DIAG_SV, "row"), (PlaneKind.DIAG_SU, "column")):
        if elements[kind]:
            start, width = planes[kind]
            if axis == cut:
                add(kind.name.lower(), start + lo * width, (hi - lo) * width)
            else:
                add(kind.name.lower(), start, elements[kind] * width)
    return out


def _body(manifest: Manifest, axis: str, lo: int, hi: int, start: int, add) -> None:
    """The BODY spans: one column range, or one row range (and halo) per column."""
    span = manifest.span
    steps = _steps_of(manifest)
    arity = manifest.geometry.rows // steps
    # ``span * rate + span - 1`` bits per super-symbol (``trellis.body_bits``),
    # and a zero-rate column stores nothing (``wire._column_cursors``).
    per_super = [(span * rate + span - 1) if rate else 0 for rate in manifest.rates]
    first = [start + bits for bits in accumulate(
        (bits * (steps // span) for bits in per_super), initial=0)]
    if axis == "column":
        add("body", first[lo], first[hi] - first[lo])
        return
    s0, s1 = lo // arity, hi // arity
    for column, (rate, bits) in enumerate(zip(manifest.rates, per_super)):
        depth = halo_steps(manifest, rate, s0)
        add(HALO_PLANE, first[column] + (s0 - depth) // span * bits, depth // span * bits, column)
        add("body", first[column] + s0 // span * bits, (s1 - s0) // span * bits, column)


def _require_cuttable(head: ParsedHead, axis: str, tp_size: int):
    """The full terminal of a blob this planner can cut ``tp_size`` ways, or a refusal."""
    manifest = head.manifest
    geometry = manifest.geometry
    full = max(manifest.terminals, key=lambda terminal: terminal.exact_bytes)
    if head.region_bytes != full.exact_bytes:
        raise GrammarError(
            f"the header declares a {head.region_bytes}-byte plane region and the full "
            f"terminal is {full.exact_bytes} bytes: a truncated blob has no rank spans")
    if manifest.shard is not None:
        raise GrammarError(
            "this blob is already a shard; rank spans are planned on the whole artifact "
            "every rank cuts from")
    reason = unsliceable_reason(manifest.branch.rotation, manifest_block_columns(manifest),
                                geometry.columns)
    if reason is not None:
        raise GrammarError(reason)
    elements = dict(zip(manifest.plane_order, full.plane_elements))
    for kind, why in ((PlaneKind.RELEASE, "its placement ranks a decode of every row of a "
                       "superblock, which no rank holds"),
                      (PlaneKind.COMPLETION, "no rank-local reader of COMPLETION exists")):
        if elements.get(kind):
            raise GrammarError(
                f"{kind.name} holds {elements[kind]} elements: {why}. Cut this unit with "
                "slicing.slice_unit from the whole blob")
    # Every plane a rank reads is whole, checked before a byte is fetched: the
    # spans index a dense plane, so a short or malformed count would read past
    # the plane's content into the next one.
    # A plane this unit requires is whole even at count zero: the base of S6b
    # and MX, LUT's index plane, CHANNEL's row scale, and each diagonal when
    # the other is present (``unit_codec._read_diagonals`` reads them as a pair).
    kind_of = manifest.scale_plane.kind
    count = {kind: elements.get(kind, 0) for kind in PlaneKind}
    required = {
        PlaneKind.SCALE_BASE: kind_of in (ScalePlaneKind.S6B, ScalePlaneKind.MX),
        PlaneKind.SCALE_REFINE: kind_of is ScalePlaneKind.LUT,
        PlaneKind.DIAG_SV: kind_of is ScalePlaneKind.CHANNEL or bool(count[PlaneKind.DIAG_SU]),
        PlaneKind.DIAG_SU: kind_of is not ScalePlaneKind.CHANNEL and bool(count[PlaneKind.DIAG_SV]),
    }
    whole = {PlaneKind.DIAG_SV: geometry.rows, PlaneKind.DIAG_SU: geometry.columns,
             PlaneKind.SCALE_BASE: geometry.positions // geometry.group_weights,
             PlaneKind.SCALE_REFINE: geometry.positions // geometry.half_weights}
    for kind, want in whole.items():
        if (count[kind] or required[kind]) and count[kind] != want:
            raise GrammarError(
                f"{kind.name} holds {count[kind]} of the {want} elements a whole plane "
                f"carries on this {kind_of.name} unit: a rank reads its window of whole "
                "planes, so a prefix terminal or an unpaired diagonal is cut with "
                "slicing.slice_unit from the whole blob")
    check_scale_plane_shape(kind_of, count.get, geometry)
    extent = geometry.rows if axis == "row" else geometry.columns
    granularity = manifest_granularity(manifest)[0 if axis == "row" else 1]
    if extent % tp_size or (extent // tp_size) % granularity:
        raise GrammarError(
            f"{extent} {axis}s do not cut into {tp_size} equal shards on this unit's "
            f"{axis} granularity {granularity}")
    if axis == "column" and len(set(manifest.rates)) > 1:
        root = Fraction(sum(manifest.rates), len(manifest.rates))
        width = extent // tp_size
        for lo in range(0, extent, width):
            if sum(manifest.rates[lo:lo + width]) != root * width:
                raise GrammarError(
                    f"columns [{lo}, {lo + width}) do not keep the rate quota {root} per "
                    "column, so this cut is not a shard")
    return full
