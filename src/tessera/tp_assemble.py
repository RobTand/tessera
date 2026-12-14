"""One rank's shard, built from the byte spans ``tp_byte_slices`` planned.

The result is the unit ``slicing.slice_unit`` cuts from the whole blob, field
for field and bit for bit, built from the rank's spans alone: the planes go
through ``unit_codec._unit_fields`` (the whole-unit reader's own builder) and
the start state through ``slicing._initial_state`` (the cutter's own replay)
over the halo rows.  Nothing outside the spans is read: a byte the plan does
not name is never in ``fetched``.

At ``tp_size == 1`` the one span is the whole blob, read by
``parse_unit_artifact`` with every digest.  Above it the digests cannot be
checked (see ``tp_byte_slices``); the window-local checks run here.

A shared ALPHABET has no span. The table comes from ``shared_tables``
(sha256 hex -> bytes, fetched once per table, ``tier_store.fetch_shared_tables``)
and is held to the unit's table length and digest before any state indexes it.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from .alphabet import AnchorForest, PayloadGrid
from .container import ParsedHead, parse_head
from .diagonals import Diagonals
from .errors import GrammarError
from .grammar import completion_limit_from_elements, validate_rate_schedule
from .manifest import BodyKind, Manifest, lut_span
from .planes import PlaneKind
from .shared_alphabet import shared_chunks
from .slicing import _initial_state
from .tp_byte_slices import HALO_PLANE, halo_steps, plan_segments, rank_window
from .trellis import ConvCode
from .unit_codec import (
    ParsedMetadata, _read_diagonals, _read_forest_planes, _require_plane_grid,
    _require_scale_words, _resolve_tcq_profile, _resolve_window_grid, _unit_fields,
    parse_unit_artifact, window_table_bytes,
)
from .unit_types import SlicedUnit
from .wire import unpack_body

__all__ = ["RankUnit", "assemble_rank_unit_from_spans"]


@dataclass(frozen=True)
class RankUnit:
    """A rank's unit and the tables it decodes against.

    ``unit`` is the ``SlicedUnit`` (a whole ``EncodedUnit`` at ``tp_size ==
    1``).  ``manifest`` is the verified whole unit's at ``tp_size == 1`` and
    ``None`` for a shard, whose manifest exists only when it is written
    (``serving.sharding._reparse_shard``).
    """

    unit: object
    forests: "dict[int, AnchorForest] | PayloadGrid"
    code: "ConvCode | None"
    grid: PayloadGrid
    manifest: "Manifest | None" = None


def _bits(parts) -> bytes:
    """The concatenated bits of ``(data, skip, length)`` parts, packed MSB first."""
    if all(skip == 0 and length % 8 == 0 for _data, skip, length in parts):
        return b"".join(data[:length // 8] for data, _skip, length in parts)
    return np.packbits(np.concatenate([
        np.unpackbits(np.frombuffer(data, np.uint8))[skip:skip + length]
        for data, skip, length in parts])).tobytes()


def _fetched_planes(segments, fetched):
    if not isinstance(fetched, Mapping):
        raise GrammarError("fetched must map planned spans to bytes")
    planned = {segment.span for segment in segments}
    if planned != fetched.keys():
        missing, extra = planned - fetched.keys(), fetched.keys() - planned
        reason = f"span {next(iter(missing))} was not fetched whole: absent. " if missing else ""
        if extra:
            reason += f"unexpected fetched spans: {extra}"
        raise GrammarError(reason)
    planes = defaultdict(list)
    for segment in segments:
        span = segment.span
        data = fetched[span]
        try:
            if type(data) is not bytes:
                data = memoryview(data)
        except (TypeError, ValueError) as error:
            raise GrammarError(f"span {span} requires a bytes-like value") from error
        size = len(data) if type(data) is bytes else data.nbytes
        if size != span.length_bytes:
            raise GrammarError(f"span {span} was not fetched whole: {size} bytes")
        planes[span.plane].append((bytes(data), segment.bit_skip, segment.bit_len))
    return planes


def assemble_rank_unit_from_spans(head, fetched, *, axis: str, tp_rank: int, tp_size: int,
                                  unit_id: "str | None" = None, base_offset: int = 0,
                                  device="cpu", shared_tables=None) -> RankUnit:
    """Build rank ``tp_rank`` of ``tp_size``'s shard from ``fetched``.

    ``fetched`` must map exactly the planned spans to buffers of the planned byte lengths.
    """
    head = head if isinstance(head, ParsedHead) else parse_head(head)
    segments = plan_segments(head, unit_id=unit_id, axis=axis, tp_rank=tp_rank,
                             tp_size=tp_size, base_offset=base_offset)
    planes = _fetched_planes(segments, fetched)
    if tp_size == 1:
        parsed = parse_unit_artifact(planes["whole"][0][0], device=device,
                                     shared_tables=shared_tables)
        _require_planned(head, parsed.manifest, head.region_offset, head.region_bytes, "blob")
        return RankUnit(parsed.unit, parsed.forests, parsed.code, parsed.grid, parsed.manifest)
    fetched_head = parse_head(planes["header"][0][0])
    _require_planned(head, fetched_head.manifest, fetched_head.region_offset,
                     fetched_head.region_bytes, "header")
    manifest = head.manifest
    geometry = manifest.geometry
    rows, cols = geometry.rows, geometry.columns
    lo, hi = rank_window(rows if axis == "row" else cols, tp_rank, tp_size)
    (r0, r1), (c0, c1) = ((lo, hi), (0, cols)) if axis == "row" else ((0, rows), (lo, hi))
    width_rows, width_cols, rates = r1 - r0, c1 - c0, manifest.rates[c0:c1]
    chunks = shared_chunks(manifest, {kind: _bits(planes[kind.name.lower()]) for kind in PlaneKind},
                           shared_tables, window_table_bytes)
    full = max(manifest.terminals, key=lambda terminal: terminal.exact_bytes)
    present = {kind for kind, count in zip(manifest.plane_order, full.plane_elements) if count}
    blocks = {PlaneKind.SCALE_BASE: geometry.group_weights, PlaneKind.SCALE_REFINE: geometry.half_weights}
    counts = {kind: width_rows * width_cols // block for kind, block in blocks.items() if kind in present}

    plane = manifest.scale_plane
    if manifest.body is BodyKind.WINDOW:
        code, grid = None, _resolve_window_grid(manifest)
        forests, cap = grid, grid.payload_bits
    else:
        code, grid = _resolve_tcq_profile(manifest)
        forests, cap = _read_forest_planes(manifest.rates, chunks[PlaneKind.ALPHABET],
                                           chunks[PlaneKind.DESCENDANT], grid), grid.rate_cap
    _require_plane_grid(plane.kind, grid)
    validate_rate_schedule(manifest.rates, manifest.branch.root, cap)
    _require_scale_words(plane, chunks, geometry)
    if manifest.scale_grid and lut_span(plane.table, chunks[PlaneKind.SCALE_REFINE]) > manifest.max_span:
        raise GrammarError("rank SCALE_REFINE span exceeds the parent max_span")
    # The planner admits only empty COMPLETION planes. Recover the parent depth
    # from all its rates, even when this rank holds only a column window.
    limit = 0 if code is None else completion_limit_from_elements(
        0, manifest.rates, rows // grid.arity, cap)
    metadata = ParsedMetadata(
        manifest=manifest, terminal=full, body=manifest.body, code=code, grid=grid,
        chunks=chunks, completion_limit=limit, widths=(0,) * width_cols, n_released=0,
        release_counts=None, diagonals=None, forests=forests, shard_state=None)
    fields = _unit_fields(metadata, device, rows=width_rows, cols=width_cols, rates=rates,
                          widths=(0,) * width_cols, chunks=chunks,
                          elements=lambda kind: counts.get(kind, 0))
    pair = _read_diagonals(plane, chunks, width_rows, width_cols)
    fields["diagonals"] = None if pair is None else Diagonals(pair.sv.to(device), pair.su.to(device))
    state, state_bits = None, 0
    if r0:
        state = _start_state(manifest, planes[HALO_PLANE], rates, r0 // grid.arity, grid.arity,
                             code, device)
        state_bits = manifest.window_bits if code is None else code.memory
    unit = SlicedUnit(
        **fields, row_offset=r0, col_offset=c0, initial_state=state, parent_rows=rows,
        parent_columns=cols, parent_digest=manifest.manifest_digest(), release_counts=(),
        state_bits=state_bits)
    return RankUnit(unit, forests, code, grid)


def _require_planned(head: ParsedHead, manifest, region_offset: int, region_bytes: int,
                     what: str) -> None:
    """Refuse fetched bytes that are not the artifact the spans were planned on.

    The plan reads offsets off ``head``.  A fetched header or blob of another
    artifact can have the same lengths, and its planes would then be read
    under this manifest's geometry and attributed to this manifest's digest.
    """
    planned = (head.manifest.manifest_digest(), head.region_offset, head.region_bytes)
    got = (manifest.manifest_digest(), region_offset, region_bytes)
    if got != planned:
        raise GrammarError(
            f"the fetched {what} is not the artifact the spans were planned on: manifest "
            f"{got[0].hex()[:16]} with a {got[2]}-byte region at {got[1]}, planned "
            f"{planned[0].hex()[:16]} with a {planned[2]}-byte region at {planned[1]}")


def _start_state(manifest, halo, rates, s0: int, arity: int, code, device) -> torch.Tensor:
    """The state each column starts from at step ``s0``, from the halo rows alone.

    The halo parts arrive in column order, one per column with a nonzero
    depth.  They are unpacked per rate (one depth per rate) into a ``[depth,
    cols]`` tail, and the cutter's own replay reads the tail.
    """
    span = manifest.span
    depths = [halo_steps(manifest, rate, s0) for rate in rates]
    if code is not None and max(depths) < min(s0, (code.memory + 1) * span):
        raise GrammarError(
            f"a memory-{code.memory} code needs {code.memory + 1} super-symbols of halo; "
            f"the plan fetched {max(depths) // span}")
    # int32, never uint8: a window symbol is ``rate`` bits wide, and BF16 rates
    # reach the payload width (a rate-9 symbol's ninth bit is its table index).
    tail = torch.zeros(max(depths), len(rates), dtype=torch.int32, device=device)
    parts = iter(halo)
    by_rate = defaultdict(list)
    for column, depth in enumerate(depths):
        if depth:
            by_rate[rates[column]].append((column, next(parts)))
    for rate, members in by_rate.items():
        depth = depths[members[0][0]]
        columns = [column for column, _part in members]
        body = unpack_body(_bits([part for _column, part in members]), (rate,) * len(columns),
                           depth, device, span)
        tail[tail.shape[0] - depth:, columns] = body.to(tail.dtype)
    view = SimpleNamespace(body_bits=tail, rates=rates, span=span, body=manifest.body,
                           window_bits=manifest.window_bits)
    return _initial_state(view, tail.shape[0], arity, code, None)
