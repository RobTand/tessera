"""Bit packing: the seam between the encoder and the container.

Everything else in this package round-trips *tensors*.  That proves the code
is self-consistent and proves nothing about the artifact, because bit order,
per-superblock counts and sub-byte padding all live here and nowhere else.
Until an encoded bit has been packed, serialised, re-parsed and decoded from
bytes alone, build items 1a/1b and the encoder are two things that have never
met.  This module is where they meet.

**Bit order is MSB-first**, which is not a preference: ``verify_plane_region``
already refuses non-zero pad bits in the low bits of a final content byte
(review finding F4), and that check is only coherent if packing fills from the
top.  The two must agree or every odd-length plane fails to serialise.

**Order within a position-domain plane** is column-major: for each column in
schedule order, every row.  That is what makes ``sum over columns of R * rows``
the BODY element count -- a row-major order would still have the same total
but would interleave columns of different rates, and a mixed-rate schedule
would no longer be decodable without a per-position rate lookup.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import repeat
from operator import is_

import numpy as np
import torch

from . import native_wire
from .errors import GrammarError, ScaleCodecError
from .fp8 import E8M0_NAN_BYTE
from .grammar import require_span_rates
from .trellis import (
    body_bits_total as _body_bits_total,
    require_body_super_symbols,
)

__all__ = [
    "refuse_dirty_slack",
    "require_legal_scale_base",
    "pack_uniform",
    "unpack_uniform",
    "pack_body",
    "unpack_body",
    "pack_levels",
    "unpack_levels",
    "pack_fp16",
    "unpack_fp16",
    "scales_from_planes",
    "scales_from_lut",
    "nvfp4_scale_bytes",
    "mx_scales_from_plane",
    "nvfp4_scale_bytes_lut",
    "field_widths",
]


def field_widths(rate: int, span: int) -> "tuple[int, ...]":
    """Bits per position within one super-symbol of a span-L column.

    Position 0 stores ``[select | point]`` (``rate`` bits); positions 1..L-1
    store ``[label | point]`` (``rate + 1``).  At span 1 this is ``(rate,)``
    and the body is the per-position stream it always was.
    """
    if span < 1:
        raise GrammarError(f"span must be positive, got {span}")
    return (rate,) + (rate + 1,) * (span - 1)


def _refuse_out_of_range(values: np.ndarray, width: int) -> None:
    if values.size and (values.max() >= (1 << width) or values.min() < 0):
        raise GrammarError(
            f"value out of range for a {width}-bit field: "
            f"[{values.min()}, {values.max()}]"
        )


def _to_bits(values: np.ndarray, width: int) -> np.ndarray:
    """MSB-first bit expansion of an integer array."""
    if width < 0:
        raise GrammarError(f"negative field width: {width}")
    if width == 0:
        # A zero-width field holds exactly one value, and it is zero.  The
        # empty return dropped anything else in silence -- the hole the audit's
        # D5 found in ``BitWriter.write`` and fixed there, while the packer the
        # wire actually uses had it too.  ``BitWriter`` is gone (#23); the
        # property outlives it here, where a plane is really packed.
        if values.size and values.any():
            raise GrammarError(
                "value out of range for a zero-width field: a zero-width field "
                "holds exactly one value and it is 0"
            )
        return np.zeros(0, dtype=np.uint8)
    _refuse_out_of_range(values, width)
    shifts = np.arange(width - 1, -1, -1, dtype=np.int64)
    return ((values.astype(np.int64)[:, None] >> shifts) & 1).astype(np.uint8).ravel()


def refuse_dirty_slack(raw: np.ndarray, used: int, what: str) -> None:
    """Refuse a plane whose sub-byte slack is not zero.

    **This is the padding-canonicality authority on the read path**, and the
    schema names it (D4, S3c rule 3, S4 step 8).  ``bitio.check_padding_zero``
    used to declare the same rule for nobody: it had no callers, and the two
    could only ever disagree, so it is gone.  The other enforcement is
    ``container.verify_plane_region``, which checks a plane's declared extent
    inside ``parse(verify=True)``; there is no third.

    The slice ``raw[:used]`` threw the slack away, so ``ac80`` and ``acff``
    decoded to the same three values and the second was accepted in silence.
    Canonicality is a wire rule, not a courtesy: ``verify_plane_region``
    already refuses non-zero pad bits, but it runs only under
    ``parse(verify=True)``, so every ``verify=False`` reader and every direct
    caller of these two functions was unprotected.  The check belongs here
    too, at the one seam that turns bytes into values, and it costs at most
    seven bit comparisons.
    """
    if raw.size > used and raw[used:].any():
        _dirty_slack(what, used)


def _dirty_slack(what: str, used: int) -> None:
    raise GrammarError(
        f"{what}: non-zero pad bits after {used} content bits; the encoding "
        "must be canonical and slack is not a covert channel"
    )


def _refuse_packed_slack(packed: np.ndarray, used: int, what: str) -> None:
    """``refuse_dirty_slack``'s rule, read off the PACKED bytes.

    Same claim, same authority, same message: the slack after ``used`` content
    bits is every bit from there on -- the low bits of the last content byte
    plus every bit of any trailing byte.  The bit-domain spelling of the rule
    needs the plane expanded to one byte per bit to look at a handful of
    them; this spelling does not, which is what lets ``unpack_body`` reach its
    CUDA fast path without a host expansion and ``unpack_uniform`` turn packed
    fields into values without one.  ``tests/test_wire_slack.py`` holds the
    two spellings to each other on both sides of the boundary.
    """
    used_bytes, rem = divmod(used, 8)
    if rem and used_bytes < packed.size:
        if packed[used_bytes] & ((1 << (8 - rem)) - 1):
            _dirty_slack(what, used)
        used_bytes += 1
    if used_bytes < packed.size and packed[used_bytes:].any():
        _dirty_slack(what, used)


def _from_bits(bits: np.ndarray, width: int) -> np.ndarray:
    if width == 0:
        return np.zeros(0, dtype=np.int64)
    if 1 <= width <= 8:
        # These fields fit in one byte. Keep unpacked bits byte-sized rather
        # than allocating and reducing two rows-by-width int64 matrices.
        packed = np.packbits(bits.reshape(-1, width), axis=1, bitorder="big")[:, 0]
        return (packed >> (8 - width)).astype(np.int64)
    rows = bits.reshape(-1, width).astype(np.int64)
    shifts = np.arange(width - 1, -1, -1, dtype=np.int64)
    return (rows << shifts).sum(axis=1)


_CUDA_PACK_UNIFORM_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def pack_uniform(values: torch.Tensor, width: int) -> bytes:
    """Pack a flat integer tensor at a fixed bit width, MSB-first."""
    if values.is_cuda and width in (4, 8) and values.dtype in _CUDA_PACK_UNIFORM_DTYPES:
        flat_t = values.detach().resolve_neg().reshape(-1)
        if flat_t.numel() == 0:
            return b""
        if width == 8 and flat_t.dtype == torch.uint8:
            return flat_t.contiguous().cpu().numpy().tobytes()
        cap = 1 << width
        if width == 8 and flat_t.dtype == torch.int8:
            bad = (flat_t < 0).any()
        elif width == 4 and flat_t.dtype == torch.uint8:
            bad = (flat_t >= cap).any()
        else:
            bad = ((flat_t < 0) | (flat_t >= cap)).any()
        narrow_t = flat_t.to(torch.uint8)
        if width == 4:
            if narrow_t.numel() % 2:
                narrow_t = torch.cat((narrow_t, narrow_t.new_zeros(1)))
            packed_t = (narrow_t[0::2] << 4) | narrow_t[1::2]
        else:
            packed_t = narrow_t
        raw = torch.cat((packed_t, bad.to(torch.uint8).reshape(1))).cpu().numpy()
        if raw[-1]:
            _refuse_out_of_range(flat_t.cpu().numpy(), width)
        return raw[:-1].tobytes()
    flat = values.detach().cpu().numpy().ravel()
    # A width the byte already carries is packed as bytes, not through the
    # one-byte-per-bit expansion ``unpack_uniform`` also skips: the scale-refine
    # plane is 65 536 four-bit words per unit.  The range refusal is shared.
    if width in (4, 8):
        _refuse_out_of_range(flat, width)
        narrow = flat.astype(np.uint8)
        if width == 8:
            return narrow.tobytes()
        if narrow.size % 2:
            narrow = np.append(narrow, np.uint8(0))
        return ((narrow[0::2] << 4) | narrow[1::2]).tobytes()
    return np.packbits(_to_bits(flat, width), bitorder="big").tobytes()


def unpack_uniform(data: bytes, count: int, width: int, device=None) -> torch.Tensor:
    packed = np.frombuffer(data, dtype=np.uint8)
    total = count * width
    if packed.size * 8 < total:
        raise GrammarError(
            f"need {total} bits for {count} elements of {width} bits, "
            f"the plane holds {packed.size * 8}"
        )
    _refuse_packed_slack(packed, total, "plane")
    target = torch.device(device or "cpu")
    if target.type == "cuda" and width in (4, 8):
        if count == 0:
            return torch.empty(0, dtype=torch.int64, device=target)
        used_bytes = (total + 7) // 8
        p = torch.frombuffer(bytearray(packed[:used_bytes]), dtype=torch.uint8).to(target)
        if width == 8:
            return p[:count].to(torch.int64)
        return torch.stack((p >> 4, p & 0xF), dim=1).reshape(-1)[:count].to(torch.int64)
    # A width the packed byte already carries is read off that byte instead of
    # through an eight-bytes-per-bit expansion and back (the scale plane is
    # the largest such field on a routed load: 524 288 four-bit refinement
    # words per expert container).  Any other width still takes the bit path.
    if width == 8:
        values = packed[:count].astype(np.int64)
    elif width == 4:
        values = np.empty(packed.size * 2, dtype=np.int64)
        values[0::2] = packed >> 4
        values[1::2] = packed & 0xF
        values = values[:count]
    else:
        bits = np.unpackbits(packed, bitorder="big")[:total]
        values = _from_bits(bits, width)
    return torch.from_numpy(values).to(target)


def _column_to_bits(column: np.ndarray, rate: int, span: int) -> np.ndarray:
    """One column's positions -> its bit stream, super-symbol by super-symbol."""
    if span == 1:
        return _to_bits(column, rate)
    widths = field_widths(rate, span)
    fields = column.reshape(-1, span)
    return np.concatenate(
        [_to_bits(fields[:, i], widths[i]).reshape(fields.shape[0], widths[i])
         for i in range(span)],
        axis=1,
    ).ravel()


def _column_cursors(rates, rows: int, span: int) -> "tuple[np.ndarray, np.ndarray]":
    """``(rate_row, first)``: each BODY column's rate and the bit its stream
    starts at.  A column holds ``(span * rate + span - 1) * (rows / span)``
    bits, and a zero-rate column none."""
    if bool in map(type, rates):
        raise TypeError("a BODY rate is an integer, not a bool")
    rate_row = np.array(rates, dtype=np.int64).reshape(-1)
    size = np.where(rate_row == 0, 0, (span * rate_row + span - 1) * (rows // span))
    return rate_row, np.cumsum(size) - size


def _columns_from_packed(packed: np.ndarray, rate_row, first, span: int, out: np.ndarray) -> None:
    """Every BODY column's fields into ``out`` (``cols x rows``), all columns
    of one rate at once.

    A column is ``rows / span`` super-symbols of ``field_widths`` bits from
    its own cursor, and eight super-symbols fill ``per`` whole bytes.  Read
    from the byte its cursor falls in, shifted by the cursor's bit, a column
    is a ``(blocks, per)`` byte matrix in which each of a block's ``8 * span``
    fields sits at one fixed bit offset: a vector shift per field position,
    not a pass per column over one byte per bit.  The bytes past a column's
    last field decode to rows that are cut off.  A zero-rate column stores
    nothing, keeps its zeros and does not move the cursor.
    """
    rows = out.shape[1]
    blocks = -(-(rows // span) // 8)
    groups = [(rate, field_widths(rate, span)) for rate in np.unique(rate_row[rate_row != 0]).tolist()]
    padded = np.concatenate((packed, np.zeros(blocks * max((sum(w) for _, w in groups), default=0) + 1, np.uint8)))
    for rate, widths in groups:
        columns = np.flatnonzero(rate_row == rate)
        per, start = sum(widths), first[columns]
        if not (start & 7).any() and (np.diff(start) == 8 * blocks * per).all():
            # Byte-aligned columns spaced exactly ``blocks * per`` bytes apart:
            # the group reads in place as one contiguous slab of the plane.
            block = padded[start[0] >> 3:][:columns.size * blocks * per]
        else:
            pairs = (padded[:-1].astype(np.uint16) << 8) | padded[1:]
            index = (start >> 3)[:, None] + np.arange(blocks * per)
            block = (pairs[index] >> (8 - (start & 7))[:, None]).astype(np.uint8)
        block = block.reshape(-1, per)
        fields = np.empty((block.shape[0], 8 * span), out.dtype)
        bit = 0
        for slot in range(8 * span):
            width = widths[slot % span]
            end = -(-(bit + width) // 8)
            word = block[:, bit >> 3].astype(np.int64)
            for byte in range((bit >> 3) + 1, end):
                word = (word << 8) | block[:, byte]
            fields[:, slot] = (word >> (8 * end - bit - width)) & ((1 << width) - 1)
            bit += width
        out[columns] = fields.reshape(columns.size, -1)[:, :rows]


def pack_body(
    body_bits: torch.Tensor, rates: "tuple[int, ...]", span: int = 1
) -> bytes:
    """Pack the BODY plane: column-major, ``rates[j]`` bits per position.

    At ``span > 1`` a column is a sequence of super-symbols of ``span``
    positions with the widths ``field_widths`` gives; the stream order is
    still column-major, super-symbol by super-symbol, position by position.
    """
    rows, cols = body_bits.shape
    if len(rates) != cols:
        raise GrammarError(f"{len(rates)} rates for {cols} columns")
    require_body_super_symbols(rows, span)
    require_span_rates(rates, span)
    if rows * cols > 0 and body_bits.is_cuda and len(set(rates)) == 1:
        r0 = int(rates[0])
        if r0 < 0:
            raise GrammarError(f"negative field width: {r0}")
        if r0 > 0 and r0 + (1 if span > 1 else 0) <= 8:
            try:
                from .kernel_wire import pack_body_uniform_cuda
            except ModuleNotFoundError as exc:
                if exc.name != "triton":
                    raise
            else:
                packed_cuda = pack_body_uniform_cuda(body_bits, r0, span)
                if packed_cuda is not None:
                    return packed_cuda
    # One expression over the plane, on the device the plane lives on, not
    # one ``_column_to_bits`` per column on the host.  The per-column loop
    # cost the encode thread ~0.8 s per eight-unit census batch after the
    # last Viterbi chunk with the device idle behind it, and a whole-plane
    # numpy cube cost more (1.1 s: the same bytes through ten host passes
    # instead of two thousand cached ones -- measured 2026-09-11, both on
    # the pqteld recorder and the main-thread sampler).  ``_column_to_bits``
    # stays as the definition and the test holds this to it bit for bit:
    # per column, per position, the position's field width most
    # significant first, so a (cols, rows, max width) bit cube read in C
    # order through a mask that keeps the low ``width`` bits of every
    # position is that stream, column-major, in the same order; the only
    # host copy is the packed bytes.  The cube, the stream and the packing
    # are one byte per bit (the stream was four, with a second four-byte
    # product); a plane whose every position has one width needs no mask,
    # and its width is one number, not a ``(rows, cols)`` table uploaded.
    native = native_wire.pack_body(body_bits, rates, span)
    if native is not None:
        return native
    table = _field_table(rates, span)  # (cols, span) numpy
    values = body_bits.detach()
    if values.dtype != torch.int64:
        values = values.to(torch.int64)
    device = values.device
    top = int(table.max()) if rows * cols else 0
    uniform = not rows * cols or top == int(table.min())
    ones = torch.ones((), dtype=torch.int64, device=device)
    bad = None
    if values.numel() and span == 1:
        # One width per column: the range check is a per-column min and max
        # against one bound per column, not a plane-sized table.
        bound = torch.bitwise_left_shift(ones, torch.from_numpy(table[:, 0]).to(device))
        bad = (values.amin(0) < 0) | (values.amax(0) >= bound)
    elif values.numel():
        width = torch.from_numpy(table).to(device)[:, torch.arange(rows, device=device) % span].T
        bad = ((values < 0) | (values >= torch.bitwise_left_shift(ones, width))).any(dim=0)
    if bad is not None and bool(bad.any()):
        j = int(bad.nonzero()[0])
        column = values[:, j]
        raise GrammarError(
            f"value out of range for a {int(table[j].min())}-bit field "
            f"in column {j}: [{int(column.min())}, {int(column.max())}]"
        )
    if top == 0:
        return b""
    plane = values.to(torch.uint8 if top <= 8 else torch.int16 if top <= 15 else torch.int64).T.contiguous()
    weight = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=device)
    if uniform:
        if top == 8:
            return plane.reshape(-1).cpu().numpy().tobytes()
        if top == 4:
            flat = plane.reshape(-1)
            if flat.numel() % 2:
                flat = torch.cat([flat, flat.new_zeros(1)])
            return ((flat[0::2] << 4) | flat[1::2]).cpu().numpy().tobytes()
        bits = _bit_cube(plane, top).reshape(-1)
    elif span == 1 and rows % 8 == 0:
        # Every column carries ``rows * w`` bits, a whole number of bytes when
        # ``rows % 8 == 0``, so each distinct width group packs straight to
        # bytes and scatters into the output without a cols-way ``torch.cat``.
        col_widths = table[:, 0]
        col_bytes = (col_widths * rows) // 8
        total_bytes = int(col_bytes.sum())
        packed = torch.empty(total_bytes, dtype=torch.uint8, device=device)
        byte_offsets = np.cumsum(col_bytes) - col_bytes
        for w in sorted(set(col_widths.tolist()) - {0}):
            members = np.nonzero(col_widths == w)[0]
            group = plane[torch.from_numpy(members).to(device)]
            if w == 8:
                group_bytes = group.to(torch.uint8)
            elif w == 4:
                group_bytes = ((group[:, 0::2] << 4) | group[:, 1::2]).to(torch.uint8)
            else:
                group_bytes = (_bit_cube(group, w).reshape(-1, 8) * weight).sum(
                    dim=1, dtype=torch.uint8
                )
            stride = (rows * w) // 8
            starts = torch.from_numpy(byte_offsets[members]).to(device)
            idx = (starts[:, None] + torch.arange(stride, device=device)[None, :]).reshape(-1)
            packed.index_copy_(0, idx, group_bytes.reshape(-1))
        return packed.cpu().numpy().tobytes()
    elif span == 1:
        # Column-major with one width per column, so the stream is each
        # column's ``rows * width`` bits one after another: expand the columns
        # of each width together, then lay the column blocks end to end.
        blocks = [None] * cols
        for w in sorted(set(table[:, 0].tolist()) - {0}):
            members = np.nonzero(table[:, 0] == w)[0]
            cube = _bit_cube(plane[torch.from_numpy(members).to(device)], w)
            for slot, j in enumerate(members.tolist()):
                blocks[j] = cube[slot].reshape(-1)
        bits = torch.cat([block for block in blocks if block is not None])
    else:
        keep = torch.arange(top, device=device)[None, None, :] >= (top - width.T)[:, :, None]
        bits = _bit_cube(plane, top)[keep]  # the stream, one element per bit
    pad = (-bits.numel()) % 8
    if pad:
        bits = torch.cat([bits, bits.new_zeros(pad)])
    packed = (bits.view(-1, 8) * weight).sum(dim=1, dtype=torch.uint8)
    return packed.cpu().numpy().tobytes()


def pack_bodies(
    bodies, rates: "tuple[int, ...] | Sequence[tuple[int, ...]]", span: int = 1
) -> list[bytes]:
    """Pack a batch in column order. Each unit has its own trailing zero bits.

    ``rates`` is either one shared ``cols``-tuple or a sequence of ``len(bodies)``
    per-unit ``cols``-tuples (e.g. importance-placed schedules per unit).
    """
    if not bodies:
        return []
    rows, cols = bodies[0].shape
    count = len(bodies)
    if len(rates) == count and not isinstance(rates[0], (int, np.integer)):
        per_unit_rates = [tuple(r) for r in rates]
        if any(body.shape != (rows, cols) for body in bodies) or any(
            len(r) != cols for r in per_unit_rates
        ):
            raise GrammarError("batched BODY planes must share one shape and column count")
        combined_rates = tuple(r for unit_rates in per_unit_rates for r in unit_rates)
        bit_counts = [_body_bits_total(r, rows, span) for r in per_unit_rates]
    else:
        if any(body.shape != (rows, cols) for body in bodies) or len(rates) != cols:
            raise GrammarError("batched BODY planes must share one shape and rate schedule")
        shared = tuple(rates)
        combined_rates = shared * count
        bit_counts = [_body_bits_total(shared, rows, span)] * count
    packed = pack_body(torch.cat(bodies, dim=1), combined_rates, span)
    if len(set(bit_counts)) == 1:
        bits = bit_counts[0]
        if bits % 8 == 0:
            size = bits // 8
            return [packed[i * size : (i + 1) * size] for i in range(count)]
        stream = np.unpackbits(
            np.frombuffer(packed, dtype=np.uint8), count=bits * count, bitorder="big"
        )
        return [
            row.tobytes()
            for row in np.packbits(stream.reshape(count, bits), axis=1, bitorder="big")
        ]
    stream = np.unpackbits(
        np.frombuffer(packed, dtype=np.uint8), count=sum(bit_counts), bitorder="big"
    )
    out = []
    offset = 0
    for bits in bit_counts:
        out.append(np.packbits(stream[offset : offset + bits], bitorder="big").tobytes())
        offset += bits
    return out


def _bit_cube(plane: torch.Tensor, width: int) -> torch.Tensor:
    """``plane``'s values as ``width`` bits each, most significant first, one
    byte per bit: shape ``(*plane.shape, width)``."""
    cube = torch.empty((*plane.shape, width), dtype=torch.uint8, device=plane.device)
    for i in range(width):
        cube[..., i] = (plane >> (width - 1 - i)) & 1
    return cube


def _field_table(rates: "tuple[int, ...]", span: int) -> np.ndarray:
    """The ``(cols, span)`` field width of every position of a super-symbol:
    ``field_widths(rates[j], span)`` for column ``j``."""
    rate_row = np.asarray(rates, dtype=np.int64)
    if rate_row.size and rate_row.min() < 0:
        raise GrammarError(f"negative field width: {int(rate_row.min())}")
    if rate_row.size and len(set(rates)) == 1:
        row_w = np.asarray(field_widths(int(rates[0]), span), dtype=np.int64)
        return np.broadcast_to(row_w, (rate_row.size, span)).copy()
    return np.asarray(
        [field_widths(int(r), span) for r in rate_row.tolist()], dtype=np.int64
    ).reshape(rate_row.size, span)


def unpack_body(
    data: bytes, rates: "tuple[int, ...]", rows: int, device=None, span: int = 1
) -> torch.Tensor:
    require_body_super_symbols(rows, span)
    require_span_rates(rates, span)
    total = _body_bits_total(rates, rows, span)
    # The size and canonical-slack refusals read the PACKED plane, for both
    # paths: the CUDA kernel takes these bytes directly and expands them on
    # the device, so expanding them on the host first (``np.unpackbits`` made
    # one byte per bit of the largest plane, then threw it away) was a second
    # full pass over every routed expert container for a check the packed
    # bytes already answer.
    packed = np.frombuffer(data, dtype=np.uint8)
    if packed.size * 8 < total:
        raise GrammarError(f"BODY needs {total} bits, the plane holds {packed.size * 8}")
    _refuse_packed_slack(packed, total, "BODY")
    # uint8, not int64: a plane position carries at most 3 bits, and the replay
    # is a bandwidth-bound elementwise chain over the BODY plane.  Eight bytes
    # per three bits made every pass in the decoder read 8x what it needed.
    # Callers that *index* with the result must widen it first -- a uint8 index
    # tensor is a boolean mask in torch, which fails loudly here and would not
    # elsewhere.  A stored-label position carries ``rate + 1`` bits, which still
    # fits a byte at every serialisable grid's cap (7 + 1).
    exact_rates = (
        type(span) is int
        and (type(rates) is tuple or type(rates) is list)
        and all(map(is_, map(type, rates), repeat(int)))
    )
    if exact_rates:
        distinct = set(rates)
        widest = max((max(field_widths(rate, span)) for rate in distinct), default=0)
    else:
        widest = max((max(field_widths(rate, span)) for rate in rates), default=0)
    target = torch.device(device or "cpu")
    if exact_rates:
        can_cuda = (
            target.type == "cuda"
            and widest <= 8
            and (not distinct or min(distinct) >= 0)
            and (span == 1 or not distinct or min(distinct) > 0)
        )
    else:
        can_cuda = (
            target.type == "cuda"
            and widest <= 8
            and all(rate >= 0 for rate in rates)
            and (span == 1 or all(rate > 0 for rate in rates))
        )
    if can_cuda:
        try:
            from .kernel_wire import unpack_body_cuda
        except ModuleNotFoundError as exc:
            # The kernels extra is optional; plain torch readers remain valid.
            if exc.name != "triton":
                raise
        else:
            return unpack_body_cuda(data, rates, rows, target, span)
    # A zero-rate column decodes to zero.  At R=3, c = 3 - R = 0, so a
    # full-rate COMPLETION plane is *entirely* zero-width -- the commonest
    # case, not an edge case.
    rate_row, first = _column_cursors(rates, rows, span)
    narrow = widest <= 8
    native = native_wire.unpack_body(packed, rate_row, first, span, rows) if narrow else None
    if native is not None:
        return torch.from_numpy(native).to(device or "cpu")
    out = np.zeros((len(rates), rows), dtype=np.uint8 if narrow else np.int32)
    _columns_from_packed(packed, rate_row, first, span, out)
    return torch.from_numpy(out.T.copy()).to(device or "cpu")


def _level_columns(widths: np.ndarray, level: int) -> np.ndarray:
    """The columns whose completion word reaches ``level`` (1-based), in
    schedule order -- the columns a level-major level holds a bit for."""
    return np.nonzero(widths >= level)[0]


def _completion_word_out_of_range() -> GrammarError:
    return GrammarError(
        "a completion word is out of range for its column's width: the "
        "word holds exactly the bits the terminal declares for the column"
    )


def pack_levels(completion_bits: torch.Tensor, widths: "tuple[int, ...]") -> bytes:
    """Pack the COMPLETION plane level-major (schema minor 7).

    For each depth level ``l = 1..max(widths)``, for each column whose width
    reaches ``l`` (schedule order), every step: bit ``l`` of that position's
    completion word, counted from the most significant.  The descendant map
    is a tree read most-significant-bit first, so the first ``l`` levels of
    the plane are exactly the words a depth-``l`` reading needs
    (``decode.decode_codes_mixed`` shifts the low bits away) -- which is what
    makes a shallower rung a *byte prefix* of the plane rather than the top
    bits of every word.  ``pack_body`` (per-position words, column-major)
    packs the same bits in the order minors 0-6 wrote them.
    """
    steps, cols = completion_bits.shape
    if len(widths) != cols:
        raise GrammarError(f"{len(widths)} completion widths for {cols} columns")
    widths_host = np.asarray(widths, dtype=np.int64)
    if widths_host.size and widths_host.min() < 0:
        raise GrammarError(f"negative completion width in {widths}")
    top = int(widths_host.max()) if widths_host.size else 0
    if top == 0:
        # Every column is zero-width: the plane holds no bit, and a zero-bit
        # word can only be zero.  Every window body and every full-rate TCQ
        # unit writes this plane, and it used to cost a host copy of an int64
        # (steps, cols) plane and three passes over it to emit ``b""``
        # (tessera#504).  The bytes need nothing from the tensor, but the
        # refusal stays: a nonzero word here is an encoder emitting completion
        # bits the rate schedule gives no room for, and the writer fails
        # closed on it.  One read decides it -- a single element when every
        # position shares one word (the window reader's zero view,
        # tessera#502), otherwise one reduction on the plane's device.
        if completion_bits.numel():
            if all(stride == 0 for stride in completion_bits.stride()):
                nonzero = bool(completion_bits[(0,) * completion_bits.dim()] != 0)
            else:
                nonzero = bool(completion_bits.detach().any())
            if nonzero:
                raise _completion_word_out_of_range()
        return b""
    # On the device the plane lives on, as ``pack_body`` and
    # ``lane_planes.pack_window_planes`` pack: the only host copy is the
    # packed bytes.  ``tests/test_pack_levels_device.py`` holds this to the
    # numpy packer it replaced, bit for bit.  A (levels, cols, steps) bit
    # cube read through a (levels, cols) mask that keeps the columns whose
    # width reaches the level is the stream in its order: level-major, then
    # schedule order, then step.
    values = completion_bits.detach()
    if values.dtype != torch.int64:
        values = values.to(torch.int64)
    device = values.device
    width = torch.from_numpy(widths_host).to(device)
    if values.numel():
        bound = torch.bitwise_left_shift(
            torch.ones((), dtype=torch.int64, device=device), width)
        if bool(((values < 0) | (values >= bound)).any()):
            raise _completion_word_out_of_range()
    cube_dtype = torch.uint8 if top <= 8 else torch.int16 if top <= 15 else torch.int64
    level = torch.arange(1, top + 1, dtype=torch.int64, device=device)[:, None]
    keep = level <= width[None, :]  # (levels, cols)
    shift = (width[None, :] - level).clamp(min=0).to(cube_dtype)
    plane = values.T.to(cube_dtype)  # (cols, steps)
    cube = (plane[None, :, :] >> shift[:, :, None]) & 1  # (levels, cols, steps)
    bits = cube[keep].reshape(-1).to(torch.uint8)
    pad = (-bits.numel()) % 8
    if pad:
        bits = torch.cat([bits, bits.new_zeros(pad)])
    weights = 1 << torch.arange(7, -1, -1, dtype=torch.uint8, device=device)
    packed = (bits.reshape(-1, 8) * weights).sum(1, dtype=torch.uint8)
    return packed.cpu().numpy().tobytes()


def unpack_levels(
    data: bytes, widths: "tuple[int, ...]", steps: int, device=None
) -> torch.Tensor:
    """The inverse of :func:`pack_levels` at the widths a terminal declares.

    ``widths`` are the per-column widths of the reading -- the depth the
    terminal's COMPLETION count resolves to (``grammar.completion_widths`` at
    ``completion_limit_from_elements``), not the depth the unit was written
    at.  A terminal cut at level ``l`` holds exactly the first ``l`` levels,
    so the plane's content bits are ``sum(widths) * steps`` whichever depth
    was written, and the words come back ``widths[j]`` bits wide.
    """
    if steps < 0:
        raise GrammarError(f"negative step count: {steps}")
    width = np.asarray(widths, dtype=np.int64)
    if width.size and width.min() < 0:
        raise GrammarError(f"negative completion width in {widths}")
    total = int(width.sum()) * steps if width.size else 0
    packed = np.frombuffer(data, dtype=np.uint8)
    if packed.size * 8 < total:
        raise GrammarError(
            f"COMPLETION needs {total} bits, the plane holds {packed.size * 8}"
        )
    _refuse_packed_slack(packed, total, "COMPLETION")
    if total == 0:
        return torch.zeros((steps, len(widths)), dtype=torch.int64, device=device or "cpu")
    raw = np.unpackbits(packed, bitorder="big")
    bits = raw[:total]
    out = np.zeros((steps, len(widths)), dtype=np.int64)
    cursor = 0
    for level in range(1, int(width.max()) + 1 if width.size else 1):
        columns = _level_columns(width, level)
        take = steps * columns.size
        chunk = bits[cursor : cursor + take].reshape(columns.size, steps).T
        out[:, columns] = (out[:, columns] << 1) | chunk.astype(np.int64)
        cursor += take
    return torch.from_numpy(out).to(device or "cpu")


def pack_fp16(values: torch.Tensor) -> bytes:
    """The DIAG_SU/SV planes: one FP16 per channel, little-endian.

    ``<f2``, not ``np.float16``: the wire's byte order is a property of the
    format, not of whoever is writing it -- the same rule and the same
    spelling ``unit_artifact``'s window-table reader states for the code
    table.  ``tobytes()`` on a native-order array writes the host's order,
    which is correct on every machine this has ever run on and agrees with
    nothing but itself on a big-endian one.
    """
    array = values.detach().to(torch.float16).cpu().numpy()
    return array.astype("<f2", copy=False).tobytes()


def unpack_fp16(data: bytes, count: int, device=None) -> torch.Tensor:
    # ``<f2`` for the reason ``pack_fp16`` writes it, then back to the native
    # float16: torch cannot wrap an array whose byte order is not the host's.
    # The ``astype`` is also the copy the read-only buffer needs.
    array = np.frombuffer(data, dtype="<f2", count=count).astype(np.float16)
    return torch.from_numpy(array).to(device or "cpu")


def require_legal_scale_base(
    scale_base: torch.Tensor | bytes,
    where: str,
    scale_refine: torch.Tensor | bytes = b"",
    halves: int = 2,
) -> None:
    """§6b's reserved base word, refused on the packed and tensor paths.

    The scalar codec has always refused it -- ``fp8.e8m0_decode`` names 0xFF
    as E8M0's NaN, with no exponent and therefore no composed scale -- but
    SCALE_BASE travels as a tensor through ``pack_uniform``/``unpack_uniform``,
    which check width and nothing else, so the reserved word could reach the
    wire and come back off it while every hash agreed.  ``scales_from_planes``
    then reads 255 as ``2**128`` and the unit reconstructs nonfinite weights
    rather than an error (tessera#208).  The writer and the reader both call
    this, so the word is refused where the bytes are decided *and* where bytes
    already on disk are accepted; the legal domain is the scalar codec's, not
    a restatement of it.

    An S6b half composes the word ``E + d`` (``scales_from_planes``), so the
    rule reads that word: ``(0xFE, d=1)`` is the binade of 0xFF and also
    decodes to ``2**128`` (tessera#2840).  ``scale_refine`` is the unit's
    nibbles or the packed plane, ``halves`` per group; a half with no word (a
    refinement prefix, an MX plane) has ``d = 0``.
    """
    if isinstance(scale_base, bytes):
        if E8M0_NAN_BYTE not in scale_base and not (
            scale_refine and E8M0_NAN_BYTE - 1 in scale_base
        ):
            return
        scale_base = unpack_uniform(scale_base, len(scale_base), 8)
        scale_refine = unpack_uniform(scale_refine, 2 * len(scale_refine), 4)
    elif scale_base.numel() == 0:
        return
    word = scale_base.reshape(-1).to(torch.int16)
    if len(scale_refine):
        word = torch.repeat_interleave(word, halves)
        delta = (scale_refine.reshape(-1)[: word.numel()].to(word) >> 3) & 1
        word[: delta.numel()] += delta
    else:
        halves = 1
    reserved = (word >= E8M0_NAN_BYTE).reshape(-1, halves).any(dim=1)
    if bool(reserved.any()):
        raise ScaleCodecError(
            f"{where}: SCALE_BASE carries, or composes with a SCALE_REFINE "
            f"delta bit, the reserved E8M0 NaN word {E8M0_NAN_BYTE:#04x} at "
            f"{int(reserved.sum())} group(s), first at group "
            f"{int(reserved.nonzero()[0])}. E8M0's 0xFF has no "
            "exponent and no composed scale (fp8.e8m0_decode); "
            "scales_from_planes would read it as 2**128 and reconstruct "
            "nonfinite weights"
        )


def scales_from_planes(
    scale_base: torch.Tensor,
    scale_refine: torch.Tensor,
    group: int = 32,
    half: int = 16,
) -> torch.Tensor:
    """§6b: rebuild the per-half scale from the stored bytes alone.

    "Per 32-weight group: one E8M0 base byte -- stored-byte value 2^(E-127),
    bias 127 -- plus, per 16-weight half, a 4-bit refinement word: one
    exponent-delta bit d and three mantissa bits m, giving the half's E4M3
    scale as 2^(E-127+d) * (1 + m/8)."

    This is the decoder's only route to a scale.  Passing the encoder's float
    tensor across instead -- as the tensor-level round trip did -- leaves §6b
    untested, which is precisely why the spec calls T-nvfp4-class "conjectural
    until the §6b codec's round-trip tests land".
    """
    if scale_refine.numel() != scale_base.numel() * (group // half):
        raise GrammarError(
            f"{scale_refine.numel()} refinement words do not match "
            f"{scale_base.numel()} groups at {group // half} halves per group"
        )
    exponent = scale_base.to(torch.float32) - 127.0
    per_half = torch.repeat_interleave(exponent, group // half)
    delta = (scale_refine.to(torch.long) >> 3) & 1
    mantissa = scale_refine.to(torch.long) & 7
    return torch.exp2(per_half + delta.to(torch.float32)) * (
        1.0 + mantissa.to(torch.float32) / 8.0
    )


def mx_scales_from_plane(scale_base: torch.Tensor) -> torch.Tensor:
    """An MX plane's per-block scales, ``2^(E-127)`` exactly, as fp32.

    THE decoder's route to an MX scale (``manifest.ScalePlaneKind.MX``,
    tessera#443): one E8M0 byte per 32-weight block, no refinement, no global.
    Built from the exponent bits rather than through ``exp2`` so the value is
    the representable power of two by construction: biased exponent ``E >= 1``
    is the fp32 pattern ``E << 23`` (mantissa zero), and ``E == 0`` is
    ``2^-127``, which fp32 holds only as the subnormal pattern ``1 << 22``.
    Every legal byte therefore decodes to a finite, exact fp32 -- ``2^-127``
    through ``2^127`` -- and a served kernel that reads the byte as an
    exponent reads the same number.  The reserved word ``0xFF`` is refused by
    name (``require_legal_scale_base``) before it can become ``inf``.

    Returns ``[blocks]`` fp32 on the plane's device.  The caller lays it along
    the row (``decode.unit_scale_field``): block ``b`` scales positions
    ``32 b .. 32 b + 31`` of the flattened ``[rows, cols]`` weight, and blocks
    never straddle rows because every home refuses a width that is not a
    whole number of blocks (``grammar.require_scale_groups``).
    """
    require_legal_scale_base(scale_base, "MX SCALE_BASE plane")
    return _mx_scales_from_words(scale_base)


def _mx_scales_from_words(scale_base):
    exponent = scale_base.to(torch.int32)
    bits = torch.where(exponent == 0, torch.full_like(exponent, 1 << 22), exponent << 23)
    return bits.view(torch.float32)


def nvfp4_scale_bytes(
    scale_base: torch.Tensor,
    scale_refine: torch.Tensor,
    group: int = 32,
    half: int = 16,
) -> torch.Tensor:
    """The §6b refinement word *is* an E4M3.  Convert it, don't re-measure it.

    §6b gives a half's scale as ``2^(E-127+d) * (1 + m/8)`` with three mantissa
    bits, and E4M3 encodes ``2^(e-7) * (1 + m/8)`` with three mantissa bits.
    The two agree exactly at ``e = E - 120 + d``, with ``m`` carried across
    unchanged -- so materialising the NVFP4 scale plane is a *relabelling*, and
    the Tessera decode and the compressed-tensors artifact hold the identical
    number.

    ``materialize_nvfp4`` used to round-trip through a float and re-derive the
    exponent with ``round()`` where ``_pack_scales`` had used ``floor()``.  That
    is a silent divergence between the priced tensor and the served one, and it
    is the kind of thing principle 8 exists to catch: the surrogate, the KL
    validation and the exported bytes have to be the same rendering.

    Returns ``(e4m3_bytes, global_scale)``.  NVFP4 is a **two-level** scale --
    a per-16 E4M3 block scale and one FP32 tensor-level ``weight_scale_2`` --
    and §6b only ever described the block level.  Real weight magnitudes put
    the raw §6b exponent below E4M3's normal range (a Qwen MLP lands at
    ``e = 0..1``), so without the global level the block plane would silently
    go subnormal and lose its mantissa.  Choosing the global scale as a **power
    of two** is what keeps this a relabelling: it shifts every exponent by the
    same integer and touches no mantissa bit, so the exact-value claim above
    survives the second level.  A non-po2 global scale -- the usual
    ``amax/448`` -- would reintroduce rounding here and break it.
    """
    exponent = scale_base.to(torch.long) - 120
    per_half = torch.repeat_interleave(exponent, group // half)
    delta = (scale_refine.to(torch.long) >> 3) & 1
    mantissa = scale_refine.to(torch.long) & 7
    biased = per_half + delta

    # Shift into E4M3's normal range [1, 15] with a po2 global scale.
    shift = int(biased.min()) - 1
    biased = biased - shift
    span = int(biased.max())
    # ``e=15, m=7`` is E4M3FN's NaN, so a fifteen-binade span is legal only
    # when no half at the top binade carries mantissa 7.
    if span > 15 or bool(((biased == 15) & (mantissa == 7)).any()):
        raise GrammarError(
            f"the unit's scales span {span} E4M3 binades after the global "
            "power-of-two shift, which exceeds what one E4M3 plane holds. "
            "No single NVFP4 scale plane represents this unit exactly."
        )
    return ((biased << 3) | mantissa).to(torch.uint8), float(2.0 ** shift)


def scales_from_lut(
    scale_refine: torch.Tensor, table: torch.Tensor, global_scale: float
) -> torch.Tensor:
    """LUT plane: rebuild the per-half scale from the nibble, the table, the global.

    ``table`` is the manifest's E4M3FN bytes as a uint8 tensor.  The half's
    scale is ``e4m3(table[nibble]) * global`` -- one E4M3 behind an fp32
    global, which is the NVFP4 tile's own two-level scale, so materialising
    the served plane is a relabelling (``nvfp4_scale_bytes_lut``) exactly as it
    is for S6b.
    """
    index = scale_refine.to(torch.long)
    if index.numel() and int(index.max()) >= table.numel():
        raise GrammarError(
            f"a scale index {int(index.max())} addresses past the "
            f"{table.numel()}-entry LUT"
        )
    return _scales_from_lut_indices(index, table, global_scale)


def _scales_from_lut_indices(index, table, global_scale):
    # The table is the manifest's 16 bytes and lives wherever the caller keeps
    # the manifest; the index is a plane and lives wherever the unit was
    # parsed.  Indexing needs both on one device, so the table follows the
    # plane (a unit parsed onto CUDA keeps its host table, tessera#492).
    table = table.to(torch.uint8).to(index.device)
    values = table.view(torch.float8_e4m3fn).float() * global_scale
    return values[index]


def nvfp4_scale_bytes_lut(
    scale_refine: torch.Tensor, table: torch.Tensor, global_scale: float
) -> "tuple[torch.Tensor, float]":
    """The LUT plane materialised: ``(e4m3_bytes, global_scale)``, no rounding.

    The table entries *are* E4M3FN bytes and the global is the artifact's own,
    so the served plane holds the identical number the decoder holds.  Unlike
    the S6b path there is no exponent shift to check: the encoder chose the
    global and the table together, on the E4M3 grid behind that global.
    """
    index = scale_refine.to(torch.long)
    if index.numel() and int(index.max()) >= table.numel():
        raise GrammarError(
            f"a scale index {int(index.max())} addresses past the "
            f"{table.numel()}-entry LUT"
        )
    # As in ``scales_from_lut``: the 16-byte table follows the plane's device.
    return table.to(torch.uint8).to(index.device)[index], float(global_scale)
