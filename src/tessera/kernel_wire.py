"""CUDA field reconstruction at the existing wire unpacking seam.

Uses the window decoder's MSB-first word reader. Length and canonical padding
remain checked by wire.unpack_body before this module receives the plane.
"""
from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from .errors import GrammarError
from .tensor_storage import require_disjoint, require_physical, word_scratch
from .trellis import require_body_super_symbols
from .kernel_bits import _plane_words, _span_of, padded_word_count

#: Public name for the prepared word view a caller can compute once per plane
#: and hand to several packers (``_plane_words`` is the same function).
plane_words = _plane_words


@functools.lru_cache(maxsize=64)
def _unpack_schedule_entry(rates: tuple[int, ...], rows: int, span: int,
                           device_str: str) -> tuple[torch.Tensor, torch.cuda.Event]:
    """Cached ``([2, cols] schedule, ready_event)`` for CUDA BODY unpack."""
    device = torch.device(device_str)
    supers = rows // span
    with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(device):
        if rates and len(set(rates)) == 1:
            rate = rates[0]
            per_col = (span * rate + span - 1) * supers
            r = torch.full((len(rates),), rate, dtype=torch.int64, device=device)
            o = torch.arange(len(rates), dtype=torch.int64, device=device) * per_col
            schedule = torch.stack((r, o), dim=0).contiguous()
        else:
            offsets = []
            cursor = 0
            for rate in rates:
                offsets.append(cursor)
                cursor += (span * rate + span - 1) * supers
            schedule = torch.tensor((rates, tuple(offsets)), dtype=torch.int64, device=device)
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(device))
        return schedule, ready


def _unpack_schedule(rates: tuple[int, ...], rows: int, span: int,
                     device: torch.device) -> torch.Tensor:
    device_str = (f"cuda:{torch.cuda.current_device()}"
                  if device.type == "cuda" and device.index is None else str(device))
    schedule, ready = _unpack_schedule_entry(tuple(rates), rows, span, device_str)
    stream = torch.cuda.current_stream(device)
    if not ready.query():
        stream.wait_event(ready)
    schedule.record_stream(stream)
    return schedule


@triton.jit
def _pack_body_uniform_kernel(
    values_ptr, out_ptr, bad_ptr,
    cols, col_bits, total_bits, total_bytes,
    RATE: tl.constexpr, SPAN: tl.constexpr, BLOCK: tl.constexpr,
):
    """Pack a uniform-rate BODY plane directly to MSB-first wire bytes on CUDA.

    Each thread owns one output byte and validates every source field whose bits
    it reads.  Because ``RATE >= 1``, every ``(row, col)`` position contributes
    at least one bit inside ``[0, total_bits)`` and is therefore range-checked;
    out-of-range values set ``bad_ptr[0]`` atomically so the host can route into
    the exact per-column refusal path with one D2H transfer.
    """
    byte_idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    bmask = byte_idx < total_bytes
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    any_bad = tl.zeros([BLOCK], dtype=tl.int32)
    per: tl.constexpr = SPAN * RATE + SPAN - 1
    w0: tl.constexpr = RATE
    w1: tl.constexpr = RATE + 1
    lim0: tl.constexpr = 1 << RATE
    lim1: tl.constexpr = 1 << (RATE + 1)
    for k in tl.static_range(8):
        g = byte_idx * 8 + k
        gmask = bmask & (g < total_bits)
        col = g // col_bits
        rem = g - col * col_bits
        if SPAN == 1:
            row = rem // RATE
            bit_in = rem - row * RATE
            w = w0
            lim = lim0
        else:
            sup = rem // per
            in_sup = rem - sup * per
            is_first = in_sup < RATE
            off1 = tl.maximum(in_sup - RATE, 0)
            pos = tl.where(is_first, 0, 1 + off1 // w1)
            row = sup * SPAN + pos
            bit_in = tl.where(is_first, in_sup, off1 % w1)
            w = tl.where(is_first, w0, w1)
            lim = tl.where(is_first, lim0, lim1)
        val = tl.load(values_ptr + row * cols + col, mask=gmask, other=0).to(tl.int64)
        bad = gmask & ((val < 0) | (val >= lim))
        any_bad = any_bad | bad.to(tl.int32)
        bit = ((val >> (w - 1 - bit_in)) & 1).to(tl.int32)
        acc = acc | (tl.where(gmask, bit, 0) << (7 - k))
    tl.store(out_ptr + byte_idx, acc.to(tl.uint8), mask=bmask)
    if tl.sum(any_bad, axis=0) > 0:
        tl.atomic_or(bad_ptr, 1)


def pack_body_uniform_cuda(values: torch.Tensor, rate: int, span: int) -> "bytes | None":
    """Pack a uniform-rate CUDA BODY plane in one kernel and one D2H transfer.

    Returns ``None`` if any element is out of range so ``wire.pack_body`` can
    raise its exact per-column ``GrammarError``.
    """
    if not values.is_cuda:
        raise GrammarError(f"pack_body_uniform_cuda requires a CUDA tensor, got {values.device}")
    if values.dim() != 2:
        raise GrammarError(f"pack_body_uniform_cuda requires a 2D tensor, got shape {tuple(values.shape)}")
    rows, cols = values.shape
    supers = require_body_super_symbols(rows, span)
    if rate < 1 or rate + (1 if span > 1 else 0) > 8:
        raise GrammarError(
            f"pack_body_uniform_cuda requires 1 <= rate and max field width <= 8, got rate={rate} span={span}"
        )
    if rows == 0 or cols == 0:
        return b""
    per = span * rate + span - 1
    col_bits = supers * per
    total_bits = cols * col_bits
    total_bytes = (total_bits + 7) // 8
    device = values.device
    src = values.detach()
    if src.dtype not in (torch.uint8, torch.int64):
        src = src.to(torch.int64)
    src = src.resolve_neg().contiguous()
    aligned = (total_bytes + 3) & ~3
    buf = torch.empty(aligned + 4, dtype=torch.uint8, device=device)
    buf[aligned:].zero_()
    bad_view = buf[aligned:].view(torch.int32)
    with torch.cuda.device(device):
        _pack_body_uniform_kernel[(triton.cdiv(total_bytes, 256),)](
            src, buf, bad_view, cols, col_bits, total_bits, total_bytes,
            RATE=rate, SPAN=span, BLOCK=256,
        )
    host = buf.cpu().numpy()
    if host[aligned:].any():
        return None
    return host[:total_bytes].tobytes()


@triton.jit
def _unpack_body_kernel(words, schedule, out, ROWS: tl.constexpr,
                        COLS: tl.constexpr, SPAN: tl.constexpr,
                        BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = index < ROWS * COLS
    column = index % COLS
    row = index // COLS
    rate = tl.load(schedule + column, mask=mask, other=0)
    start = tl.load(schedule + COLS + column, mask=mask, other=0)
    position = row % SPAN
    width = rate + (position != 0)
    offset = start + (row // SPAN) * (SPAN * rate + SPAN - 1)
    offset += position * rate + tl.maximum(position - 1, 0)
    active = mask & (width > 0)
    packed = _span_of(words, offset // 8, active)
    # Width zero is masked to avoid LLVM's undefined shift by 64.
    shift = 64 - (offset % 8) - tl.maximum(width, 1)
    value = (packed >> shift) & ((1 << width) - 1)
    tl.store(out + index, value, mask=mask)


def unpack_body_cuda(data: bytes, rates: tuple[int, ...], rows: int,
                     device: torch.device, span: int,
                     scratch: "dict | None" = None) -> torch.Tensor:
    """Unpack byte-sized fields from a validated column-major plane."""
    cols = len(rates)
    out = torch.empty((rows, cols), dtype=torch.uint8, device=device)
    if not out.numel():
        word_scratch(scratch)
        return out
    schedule = _unpack_schedule(rates, rows, span, device)
    plane = (torch.frombuffer(bytearray(data), dtype=torch.uint8).to(device)
             if data else torch.empty(0, dtype=torch.uint8, device=device))
    words = _plane_words(plane, scratch)
    with torch.cuda.device(device):
        _unpack_body_kernel[(triton.cdiv(rows * cols, 256),)](
            words, schedule, out, rows, cols, span, 256)
    return out


# ---------------------------------------------------------------------------
# Compact packed-to-packed repacks: wire bits -> the kernel plane layouts,
# with no expanded one-byte-per-position intermediate.
#
# Every kernel here reads the *packed* plane through ``_span_of`` (two
# aligned int64 loads per byte) and writes the destination plane's bytes
# directly.  The source bit offsets are affine arithmetic on the output byte's
# index, so a thread owns one output byte and races with nobody; the widest
# window a byte reads is 127 bits, which the host admits by rate (<= 8) and
# refuses above, by name, rather than truncating silently.
# ---------------------------------------------------------------------------


def _plane_u8(data: bytes, device: torch.device) -> torch.Tensor:
    """The wire plane's bytes on the device, or one zero byte for an empty
    plane (a plane with no content has no caller)."""
    if not data:
        return torch.zeros(1, dtype=torch.uint8, device=device)
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).to(device)


@triton.jit
def _bit_window(words_ptr, byte, rel, mask):
    """Bit ``rel`` (0 = the MSB of ``byte``) of the 128-bit window that starts
    at byte ``byte``, as an int64 0/1.

    Two ``_span_of`` loads cover every geometry the host admits: a compact
    output byte reads at most 127 bits from its first source bit (the host
    refuses a rate above 8, whose span is 119 + 7), so the second load's
    window is the last one needed.  Both shifts are clamped: Triton evaluates
    both arms of the ``where``, and an LLVM shift of 64 or more is poison
    before the select ever runs.
    """
    w0 = _span_of(words_ptr, byte, mask)
    w1 = _span_of(words_ptr, byte + 8, mask)
    shift0 = tl.maximum(63 - rel, 0)
    shift1 = tl.minimum(tl.maximum(127 - rel, 0), 63)
    return tl.where(rel >= 64, (w1 >> shift1) & 1, (w0 >> shift0) & 1)


@triton.jit
def _span2_select_kernel(words, out, cols, groups_per_col, col0, col_bits,
                         pair0, per, out_bytes_per_col, BLOCK: tl.constexpr):
    """Packed span-2 BODY -> the select plane (one bit per super-symbol).

    Destination byte ``(column j, group k)`` carries the select bits of the
    eight super-symbols ``pair0 + 8k .. +8``, MSB-first, exactly as
    ``lane_planes._pack_columns(padded, 1)`` writes them; the pad byte that
    precedes each column's data is the caller's (the start state, or zero).
    """
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < cols * groups_per_col
    j = idx // groups_per_col
    k = idx % groups_per_col
    first = (col0 + j) * col_bits + (pair0 + k * 8) * per
    base = first // 8
    rel = first - base * 8
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    for i in tl.static_range(8):
        bit = _bit_window(words, base, rel + i * per, mask)
        acc = acc | (bit.to(tl.int32) << (7 - i))
    tl.store(out + j * out_bytes_per_col + 1 + k, acc.to(tl.uint8), mask=mask)


@triton.jit
def _span2_label_kernel(words, out, cols, groups_per_col, col0, col_bits,
                        pair0, per, label_off, out_bytes_per_col,
                        BLOCK: tl.constexpr):
    """Packed span-2 BODY -> the label plane (two bits per super-symbol).

    Destination byte ``(column j, group k)`` carries the stored labels of the
    four super-symbols ``pair0 + 4k .. +4``, two bits each, MSB-first, exactly
    as ``lane_planes._pack_columns(label, 2)`` writes them.
    """
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < cols * groups_per_col
    j = idx // groups_per_col
    k = idx % groups_per_col
    first = (col0 + j) * col_bits + (pair0 + k * 4) * per + label_off
    base = first // 8
    rel = first - base * 8
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    for i in tl.static_range(8):
        pair = i // 2
        which = i % 2
        bit = _bit_window(words, base, rel + pair * per + which, mask)
        acc = acc | (bit.to(tl.int32) << (7 - i))
    tl.store(out + j * out_bytes_per_col + k, acc.to(tl.uint8), mask=mask)


@triton.jit
def _span2_point_kernel(words, out, cols, groups_per_col, col0, col_bits,
                        step0, per, rate, wid, out_bytes_per_col,
                        BLOCK: tl.constexpr):
    """Packed span-2 BODY -> the point plane (``rate - 1`` bits per position).

    Destination byte ``(column j, group k)`` carries eight consecutive
    positions of the column's point stream (``wid`` bits each, MSB-first),
    exactly as ``lane_planes._pack_columns(point, wid)`` writes them.  Even
    steps read the first position's field (after the select bit, offset 1);
    odd steps read the second's (after the label, offset ``rate + 2``).
    """
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < cols * groups_per_col
    j = idx // groups_per_col
    k = idx % groups_per_col
    col_base = (col0 + j) * col_bits
    stream0 = k * 8
    q0 = stream0 // wid
    r0 = stream0 - q0 * wid
    step_a = step0 + q0
    first = (col_base + (step_a // 2) * per
             + tl.where(step_a % 2 == 0, 1, rate + 2) + r0)
    base = first // 8
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    for i in tl.static_range(8):
        stream = k * 8 + i
        q = stream // wid
        r = stream - q * wid
        step = step0 + q
        src = (col_base + (step // 2) * per
               + tl.where(step % 2 == 0, 1, rate + 2) + r)
        bit = _bit_window(words, base, src - base * 8, mask)
        acc = acc | (bit.to(tl.int32) << (7 - i))
    tl.store(out + j * out_bytes_per_col + k, acc.to(tl.uint8), mask=mask)


def require_destination(field, out, size, dtype, device, **inputs):
    require_physical(**{field: out})
    if out.numel() != size or out.dtype != dtype:
        raise GrammarError(f"{field}: destination is {out.numel()} x {out.dtype}, "
                           f"the packer writes {size} x {dtype}")
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    if out.device != target:
        raise GrammarError(f"{field}: destination must be on {target}")
    require_disjoint(field, out, **inputs)


def select_size(cols, groups_per_col):
    return cols * (groups_per_col + 1) + 8


def _pack_buffers(plane, scratch, words, out, out_factory, field, size, device, **indices):
    """Check original storage before preparing words or clearing the select pad."""
    if out is None and out_factory is not None:
        out = out_factory(field, size, torch.uint8)
    if out is not None:
        require_destination(field, out, size, torch.uint8, device, plane=plane, words=words,
                            **indices, **word_scratch(scratch))
    require_physical(**indices)
    if words is None:
        words = _plane_words(plane, scratch, **indices)
    else:
        need = padded_word_count(plane.numel())
        if words.dtype != torch.int64 or words.device != plane.device or words.numel() < need:
            raise GrammarError(f"words: expected at least {need} int64 words on {plane.device}")
        words = words.resolve_neg().contiguous()
    if out is None:
        out = torch.zeros(size, dtype=torch.uint8, device=device)
    elif field == "select":
        out.zero_()
    return words, out


def pack_span2_select_cuda(plane: torch.Tensor, *, cols: int, groups_per_col: int,
                           col0: int, col_bits: int, pair0: int, per: int,
                           device: torch.device,
                           scratch: "dict | None" = None,
                           words: "torch.Tensor | None" = None,
                           out: "torch.Tensor | None" = None,
                           out_factory=None) -> torch.Tensor:
    """The select plane of a span-2 unit (see ``_span2_select_kernel``).

    ``col_bits`` is the source BODY bits per column *of the plane being
    read*, ``pair0`` the first super-symbol of the cut, ``cols`` and
    ``groups_per_col`` the cut's shape.  Returns uint8
    ``[cols * groups_per_col + 8]`` -- the destination's own trailing slack.
    """
    size = select_size(cols, groups_per_col)
    words, out = _pack_buffers(plane, scratch, words, out, out_factory, "select", size, device)
    total = cols * groups_per_col
    if total:
        with torch.cuda.device(device):
            _span2_select_kernel[(triton.cdiv(total, 256),)](
                words, out, cols, groups_per_col, col0, col_bits, pair0, per,
                groups_per_col + 1, 256)
    return out


def pack_span2_label_cuda(plane: torch.Tensor, *, cols: int, groups_per_col: int,
                          col0: int, col_bits: int, pair0: int, per: int,
                          label_off: int, device: torch.device,
                          scratch: "dict | None" = None,
                           words: "torch.Tensor | None" = None,
                           out: "torch.Tensor | None" = None,
                           out_factory=None) -> torch.Tensor:
    """The label plane of a span-2 unit (see ``_span2_label_kernel``)."""
    size = cols * groups_per_col
    words, out = _pack_buffers(plane, scratch, words, out, out_factory, "label", size, device)
    total = cols * groups_per_col
    if total:
        with torch.cuda.device(device):
            _span2_label_kernel[(triton.cdiv(total, 256),)](
                words, out, cols, groups_per_col, col0, col_bits, pair0, per,
                label_off, groups_per_col, 256)
    return out


def pack_span2_point_cuda(plane: torch.Tensor, *, cols: int, groups_per_col: int,
                          col0: int, col_bits: int, step0: int, per: int,
                          rate: int, steps_per_col: int,
                          device: torch.device,
                          scratch: "dict | None" = None,
                           words: "torch.Tensor | None" = None,
                           out: "torch.Tensor | None" = None,
                           out_factory=None) -> torch.Tensor:
    """The point plane of a span-2 unit (see ``_span2_point_kernel``)."""
    wid = rate - 1
    size = cols * (steps_per_col * wid // 8)
    words, out = _pack_buffers(plane, scratch, words, out, out_factory, "point", size, device)
    total = cols * groups_per_col
    if total:
        with torch.cuda.device(device):
            _span2_point_kernel[(triton.cdiv(total, 256),)](
                words, out, cols, groups_per_col, col0, col_bits, step0, per,
                rate, wid, steps_per_col * wid // 8, 256)
    return out


@triton.jit
def _window_repack_kernel(words, out, col_starts, perm, row0, rows_local, rate,
                          tile_rows, tile_bytes, chunk_bytes, group_col0,
                          group_byte0, n_cols, bytes_per_col,
                          BLOCK: tl.constexpr):
    """Packed WINDOW body -> the repacked tile-word stream, byte for byte.

    The documented tile-word layout, for **any** integer rate: a column's
    512-code tile is ``512 * rate`` bits -- always ``16 * rate`` words --
    holding the codes MSB-first with the first stream bit as bit 31 of the
    column's first word (the 4-byte-flip spelling the int32 view reads back
    numerically).  A destination byte holds eight consecutive stream bits, so
    the transform is a bit-string copy; the rate enters only through where a
    column's bits start and the ``rate``-bit alignment of a code.  Codes at or
    past ``rows_local`` (the tail of the last tile) are zero.

    ``group_col0`` is the group's first column in the reference's permuted
    order (what ``rep.runs`` records); ``group_byte0`` is where the group's
    bytes start inside one tile row of the concatenation -- the two differ
    after the first group, because chunks of different rates are different
    widths.
    """
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_cols * bytes_per_col
    j = idx // bytes_per_col
    b = idx % bytes_per_col
    col = tl.load(perm + group_col0 + j, mask=mask, other=0)
    start = tl.load(col_starts + col, mask=mask, other=0)
    g = b // chunk_bytes
    within = b % chunk_bytes
    src0 = start + (row0 + g * tile_rows) * rate + within * 8
    base = src0 // 8
    rel = src0 - base * 8
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    for i in tl.static_range(8):
        code = g * tile_rows + (within * 8 + i) // rate
        bit = _bit_window(words, base, rel + i, mask & (code < rows_local))
        acc = acc | (bit.to(tl.int32) << (7 - i))
    word = within // 4
    sub = within % 4
    dest = g * tile_bytes + group_byte0 + j * chunk_bytes + word * 4 + (3 - sub)
    tl.store(out + dest, acc.to(tl.uint8), mask=mask)


def window_repack_stream_cuda(plane: torch.Tensor, *, col_starts: torch.Tensor,
                              perm: torch.Tensor, row0: int, rows_local: int,
                              rate: int, group_col0: int, group_byte0: int,
                              n_cols: int, n_tiles: int, chunk_bytes: int,
                              tile_bytes: int, device: torch.device,
                              tile_rows: int = 512,
                              scratch: "dict | None" = None,
                              out: "torch.Tensor | None" = None) -> torch.Tensor:
    """One rate group's repacked bytes, in the reference's flat order.

    Returns uint8 ``[n_tiles * tile_bytes]``: the group's ``n_cols`` columns,
    each ``n_tiles * chunk_bytes`` bytes of stream, per tile -- the operand of
    the int32 view ``Repacked.words`` is.

    The kernel writes exactly this group's bytes: in every tile, the
    ``n_cols * chunk_bytes`` bytes from ``group_byte0``.  Without ``out`` the
    rest of the buffer is zero, as before.  With ``out`` -- the whole unit's
    destination, shared by all its rate groups -- the other groups' bytes
    are left as they are, so each group writes its own slice in place and no
    per-group buffer or sum is allocated (tessera#724: under the loader's
    ``max_split_size_mb=20`` context each such fresh ~2 MB request could
    strand a 20 MiB allocator slab).
    """
    words, out = _pack_buffers(plane, scratch, None, out, None, "window", n_tiles * tile_bytes,
                               device, col_starts=col_starts, perm=perm)
    bytes_per_col = n_tiles * chunk_bytes
    total = n_cols * bytes_per_col
    if total:
        with torch.cuda.device(device):
            _window_repack_kernel[(triton.cdiv(total, 256),)](
                words, out, col_starts.contiguous(), perm.contiguous(), row0, rows_local, rate,
                tile_rows, tile_bytes, chunk_bytes, group_col0, group_byte0,
                n_cols, bytes_per_col, 256)
    return out
