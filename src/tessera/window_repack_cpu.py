"""The window BODY repack on the CPU: packed wire bits -> the tile-word layout.

The CPU/NumPy executor of the documented tile-word layout (tessera#2567),
paired with ``kernel_wire.window_repack_stream_cuda`` on CUDA.  A column's tile
is ``tile_rows * rate`` stream bits, so the transform is a bit-string copy:
every output byte is the eight stream bits that start ``8 * within`` bits into
the tile, the bits of codes at or past ``rows_local`` zeroed, and each
four-byte chunk is stored so that the host's int32 view of the buffer holds the
earliest bit at bit 31.

A leaf: standard library, NumPy and the grammar's error only -- no torch, no
Triton -- so it runs on any CPU host with NumPy.
"""
from __future__ import annotations

import operator

import numpy as np

from .errors import GrammarError

#: Columns per batch: the temporaries are ``COLS_PER_BATCH * chunk_bytes``
#: int64 words, under 1 MiB at the widest rate.
COLS_PER_BATCH = 128


def _array(name, value, dtype):
    if not (isinstance(value, np.ndarray) and value.dtype == dtype and value.ndim == 1
            and value.flags.c_contiguous):
        raise GrammarError(f"{name}: expected a 1-D C-contiguous {np.dtype(dtype).name} ndarray")
    return value


def _count(name, value):
    try:
        value = operator.index(value)
    except TypeError:
        raise GrammarError(f"{name}: expected an integer, got {type(value).__name__}") from None
    if value < 0:
        raise GrammarError(f"{name}: {value} is negative")
    return value


def repack_window_stream_cpu(plane: np.ndarray, *, col_starts: np.ndarray, perm: np.ndarray,
                             row0: int, rows_local: int, rate: int, group_col0: int,
                             group_byte0: int, n_cols: int, n_tiles: int, chunk_bytes: int,
                             tile_bytes: int, tile_rows: int = 512,
                             out: "np.ndarray | None" = None) -> np.ndarray:
    """One rate group's repacked bytes, in the reference's flat order.

    ``plane`` is the packed BODY stream, MSB-first; ``col_starts[c]`` is the
    bit where parent column ``c``'s stream starts and ``perm[group_col0 + j]``
    names the ``j``-th column of the group.  Returns uint8
    ``[n_tiles * tile_bytes]``; in every tile the group owns the
    ``n_cols * chunk_bytes`` bytes from ``group_byte0``.  Without ``out`` the
    rest of the buffer is zero; with ``out`` -- the whole unit's destination,
    shared by its rate groups -- the other groups' bytes are left as they are.

    Every operand is checked before the first byte is written, an empty cut
    included; the first violation is named.
    """
    _array("plane", plane, np.uint8)
    _array("col_starts", col_starts, np.int64)
    _array("perm", perm, np.int32)
    row0, rows_local, group_col0, group_byte0, n_cols, n_tiles, tile_bytes = (
        _count(name, value) for name, value in (
            ("row0", row0), ("rows_local", rows_local), ("group_col0", group_col0),
            ("group_byte0", group_byte0), ("n_cols", n_cols), ("n_tiles", n_tiles),
            ("tile_bytes", tile_bytes)))
    rate, tile_rows, chunk_bytes = (_count(name, value) for name, value in (
        ("rate", rate), ("tile_rows", tile_rows), ("chunk_bytes", chunk_bytes)))
    if rate < 1:
        raise GrammarError("rate: a column carries at least one bit per code")
    if tile_rows == 0 or tile_rows % 32:
        raise GrammarError(f"tile_rows: {tile_rows} is not a positive multiple of 32 (whole words)")
    if chunk_bytes != tile_rows // 8 * rate:
        raise GrammarError(f"chunk_bytes: {chunk_bytes} is not tile_rows // 8 * rate = {tile_rows // 8 * rate}")
    if group_col0 + n_cols > perm.size:
        raise GrammarError(f"perm: {perm.size} entries cannot name columns {group_col0}..{group_col0 + n_cols}")
    if group_byte0 % 4:
        raise GrammarError(f"group_byte0: {group_byte0} is not a multiple of 4 (whole words)")
    if group_byte0 + n_cols * chunk_bytes > tile_bytes:
        raise GrammarError(f"group_byte0: {group_byte0} + {n_cols} * {chunk_bytes} bytes exceed tile_bytes {tile_bytes}")
    if col_starts.size and int(col_starts.min()) < 0:
        raise GrammarError("col_starts: a column starts at a negative bit")
    if out is not None:
        _array("out", out, np.uint8)
        if out.size != n_tiles * tile_bytes:
            raise GrammarError(f"out: {out.size} bytes, expected n_tiles * tile_bytes = {n_tiles * tile_bytes}")
        if not out.flags.writeable or any(np.may_share_memory(a, out) for a in (plane, col_starts, perm)):
            raise GrammarError("out: must be writable and disjoint from plane, col_starts, and perm")
    group = perm[group_col0:group_col0 + n_cols]
    if n_cols:
        if int(group.min()) < 0 or int(group.max()) >= col_starts.size:
            raise GrammarError(f"perm: a column outside 0..{col_starts.size} is named")
        if n_tiles:
            if plane.size < 1:
                raise GrammarError("plane: an empty plane holds no column")
            last = (row0 + min(rows_local, n_tiles * tile_rows)) * rate
            if int(col_starts[group].max()) + last > 8 * plane.size:
                raise GrammarError(f"plane: a column's {last} stream bits run past the plane's {8 * plane.size}")
    if out is None:
        out = np.zeros(n_tiles * tile_bytes, np.uint8)
    if not (n_cols and n_tiles):
        return out
    rows_local = min(rows_local, n_tiles * tile_rows)
    tiles = out.reshape(n_tiles, tile_bytes)
    within = np.arange(chunk_bytes, dtype=np.int64)
    end = plane.size - 1
    for j0 in range(0, n_cols, COLS_PER_BATCH):
        j1 = min(n_cols, j0 + COLS_PER_BATCH)
        starts = col_starts[group[j0:j1]]
        for g in range(n_tiles):
            first = starts + (row0 + g * tile_rows) * rate
            rel = (first & 7).astype(np.uint16)[:, None]
            byte = (first >> 3)[:, None] + within
            window = (plane[np.minimum(byte, end)].astype(np.uint16) << 8) | plane[np.minimum(byte + 1, end)]
            live = np.clip((rows_local - g * tile_rows) * rate - 8 * within, 0, 8)
            kept = (0xFF << (8 - live)) & 0xFF
            stream = (((window >> (8 - rel)) & 0xFF) & kept).astype(np.uint8)
            # Big-endian words, then the host's order: the earliest byte lands
            # in the int32's most significant byte on any host.
            native = stream.view(">u4").astype(np.uint32).view(np.uint8)
            tiles[g, group_byte0 + j0 * chunk_bytes:group_byte0 + j1 * chunk_bytes] = native.reshape(-1)
    return out
