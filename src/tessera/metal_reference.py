"""The oracle for the Metal prepared planes (unattested, tessera#2567).

NumPy only.  It reads ``MetalPlanes.words`` bit by bit from the documented tile-word layout
(``window_layout``) and shares no arithmetic with ``decode``, ``compact_prep`` or the repack
that wrote them: ``metal_planes`` is held against ``decode.reconstruct_unit`` by tests, and a
Metal kernel is held against this.

A weight is ``value(table[state]) * scale``, in float32, exactly as ``decode.dequantize``
forms it.  ``A16`` math is ``x @ W.T`` accumulated in float64 and rounded once.  Note that
this CPU oracle preserves exact IEEE float32 subnormals, whereas Apple M5 Pro GPU math
flushes float32 subnormals to zero (FTZ/DAZ, tessera#2567 P0-4).
"""
from __future__ import annotations

import math
import operator

import numpy as np

from .errors import GrammarError
from .metal_planes import (
    MetalPlanes, MetalRoutedStack, MetalTableBank, validate_metal_planes,
    validate_metal_routed_stack,
)
from .window_layout import TILE_ROWS

_E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
_ROW_BITS = 64


def e4m3fn_to_float32(codes: np.ndarray) -> np.ndarray:
    """OCP E4M3FN bytes as float32 (0x7F and 0xFF are NaN, matching torch and Metal)."""
    codes = np.asarray(codes, np.uint8)
    sign = np.where(codes & 0x80, -1.0, 1.0).astype(np.float32)
    exp = ((codes >> 3) & 0xF).astype(np.int32)
    man = (codes & 0x7).astype(np.float32)
    normal = np.ldexp(np.float32(1) + man / 8, exp - 7)
    subnormal = np.ldexp(man / 8, -6)
    finite = (sign * np.where(exp == 0, subnormal, normal)).astype(np.float32)
    return np.where((codes & 0x7F) == 0x7F, np.float32(np.nan), finite).astype(np.float32)


def bf16_int16_to_float32(bits: np.ndarray) -> np.ndarray:
    bits = np.asarray(bits)
    return (bits.astype(np.uint16).astype(np.uint32) << 16).view(np.float32)


def e2m1_nibble_to_float32(nibbles: np.ndarray) -> np.ndarray:
    return _E2M1[np.asarray(nibbles, np.uint8) & 0xF]


def _table_values(planes: MetalPlanes, bank: MetalTableBank) -> np.ndarray:
    """float32 value(s) per state: ``[2^L]`` at arity 1, ``[2^L, 2]`` (first row, second) at arity 2."""
    table = bank.get(planes.table_key)
    if planes.grid_name == "BF16":
        return bf16_int16_to_float32(table)
    if planes.arity == 2:
        return np.stack([e2m1_nibble_to_float32(table >> 4), e2m1_nibble_to_float32(table)], axis=1)
    return e4m3fn_to_float32(table)


def _scales(planes: MetalPlanes, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """float32 scale of every ``(rows[:, None], cols[None, :])`` position."""
    if planes.row_scale is not None:
        return np.broadcast_to(planes.row_scale[rows][:, None], (rows.size, cols.size))
    index = (cols // planes.half)[None, :] * planes.rows + rows[:, None]
    byte = planes.scale_plane[index // 2]
    nibble = np.where(index % 2 == 0, byte >> 4, byte & 0xF)
    values = e4m3fn_to_float32(planes.scale_lut)[nibble] * np.float32(planes.global_scale)
    return values.astype(np.float32)


def _col_runs(planes: MetalPlanes):
    """``(rate, column-in-permuted-order, original column, first word)`` of every column."""
    for rate, col0, n, word0 in planes.runs.tolist():
        for j in range(n):
            yield rate, int(planes.perm[col0 + j]), word0 + j * (TILE_ROWS // 32) * rate


def _stream_bits(planes: MetalPlanes, base: int, rate: int, code: np.ndarray) -> np.ndarray:
    """``rate`` bits per entry of ``code`` (code row indices), MSB-first, from the column at ``base``.

    Tile ``t`` holds ``held = min(512, rows_p - 512 t)`` code rows (only the last can be cut), and
    its chunk of the column is ``held / 32 * rate`` words at ``t * tile_words + base * held / 512``;
    a code row's bits never leave its tile, so the index splits into a tile and a bit offset.
    """
    tile, within = code // TILE_ROWS, (code % TILE_ROWS) * rate
    held = np.minimum(TILE_ROWS, planes.rows_p - tile * TILE_ROWS)
    chunk = tile * planes.tile_words + base * held // TILE_ROWS
    first = (planes.words[chunk + (within >> 5)].astype(np.uint32)).astype(np.uint64)
    last_word = np.minimum((within + rate - 1) >> 5, held // 32 * rate - 1)
    second = planes.words[chunk + last_word].astype(np.uint32).astype(np.uint64)
    pair = (first << np.uint64(32)) | np.where(last_word > within >> 5, second, np.uint64(0))
    shift = (_ROW_BITS - (within & 31) - rate).astype(np.uint64)
    return ((pair >> shift) & np.uint64((1 << rate) - 1)).astype(np.int64)


def _unpack(planes: MetalPlanes, bank: MetalTableBank, states: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """float32 weights ``[rows.size, cols]`` of the given window states (code rows) and weight rows."""
    values = _table_values(planes, bank)[states]
    if planes.arity == 2:
        values = np.take_along_axis(values, (rows % 2)[:, None, None], axis=2)[:, :, 0]
    out = values * _scales(planes, rows, np.arange(planes.cols))
    return out.astype(np.float32)


def decode_metal_weights(planes: MetalPlanes, bank: MetalTableBank) -> np.ndarray:
    """Every weight, ``float32 [rows, cols]``, by replaying each column's window from its stream."""
    validate_metal_planes(planes, bank)
    mask = (1 << planes.window_bits) - 1
    steps = np.arange(planes.code_rows, dtype=np.int64)
    states = np.zeros((planes.code_rows, planes.cols), np.int64)
    for rate, col, base in _col_runs(planes):
        codes = _stream_bits(planes, base, rate, steps)
        state = int(planes.initial_state[col])
        for i, code in enumerate(codes.tolist()):
            state = ((state << rate) | code) & mask
            states[i, col] = state
    rows = np.arange(planes.rows)
    return _unpack(planes, bank, states[rows // planes.arity], rows)


def _row_ids(planes: MetalPlanes, ids) -> np.ndarray:
    ids = np.asarray(ids)
    if ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise GrammarError(f"ids: expected a 1-D integer array, got {ids.dtype} with {ids.ndim} dimension(s)")
    if ids.size and not 0 <= int(ids.min()) <= int(ids.max()) < planes.rows:
        raise GrammarError(f"ids: every id must be in 0..{planes.rows - 1}")
    return ids.astype(np.int64)


def gather_metal_rows(planes: MetalPlanes, bank: MetalTableBank, ids: np.ndarray) -> np.ndarray:
    """Weight rows ``ids`` only, ``float32 [len(ids), cols]``.

    A row's state depends on the last ``tau = ceil(L / R)`` codes of its column: they hold at
    least ``L`` bits, so older history is shifted out.  Those codes are read from their tiles
    (``tile - 1`` when the span crosses one); only before code row 0 does the cut's
    ``initial_state`` enter.  This is the algorithm a Metal ``gather_rows`` kernel runs.
    """
    validate_metal_planes(planes, bank)
    ids = _row_ids(planes, ids)
    code_row = ids // planes.arity
    mask = (1 << planes.window_bits) - 1
    states = np.zeros((ids.size, planes.cols), np.int64)
    for rate, col, base in _col_runs(planes):
        tau = -(-planes.window_bits // rate)
        state = np.where(code_row - tau + 1 <= 0, planes.initial_state[col], 0).astype(np.int64)
        for back in range(tau - 1, -1, -1):
            row = code_row - back
            live = row >= 0
            code = _stream_bits(planes, base, rate, np.where(live, row, 0))
            state = np.where(live, ((state << rate) | code) & mask, state)
        states[:, col] = state
    return _unpack(planes, bank, states, ids)


# ---------------------------------------------------------------------------
# A16 reference math
# ---------------------------------------------------------------------------


def _activation(x, cols: int) -> np.ndarray:
    x = np.asarray(x)
    if x.dtype.kind != "f" or x.ndim < 1 or x.shape[-1] != cols:
        raise GrammarError(f"x: expected a float array ending in {cols} columns, got {x.dtype} {x.shape}")
    return x.astype(np.float64)


def dense_a16_reference(x: np.ndarray, planes: MetalPlanes, bank: MetalTableBank) -> np.ndarray:
    """``x @ W.T`` in float64, rounded once to float32.  ``x`` is ``[..., cols]``."""
    x = _activation(x, planes.cols)
    return (x @ decode_metal_weights(planes, bank).astype(np.float64).T).astype(np.float32)


def higham_gemv_bound(x: np.ndarray, planes: MetalPlanes, bank: MetalTableBank, *,
                      k_splits: int = 1) -> np.ndarray:
    """The error bound ``gamma_n * (|x| @ |W|.T)`` a float32 GEMV with ``k_splits`` K-splits owes.

    ``n = ceil(K / (32 * k_splits)) + 5 + (k_splits - 1) + 1`` float32 roundings
    (``u = 2**-24``): per-lane accumulation, the 32-lane tree, the split merge and the cast.
    """
    k_splits = operator.index(k_splits)
    if k_splits < 1:
        raise GrammarError(f"k_splits: {k_splits} is below 1")
    x = _activation(x, planes.cols)
    u = 2.0 ** -24
    n = math.ceil(planes.cols / (32 * k_splits)) + 5 + (k_splits - 1) + 1
    if n * u >= 1.0:
        raise GrammarError(f"k_splits: Higham bound undefined (n * u = {n * u} >= 1)")
    gamma = n * u / (1 - n * u)
    return gamma * (np.abs(x) @ np.abs(decode_metal_weights(planes, bank).astype(np.float64)).T)


def routed_swiglu_a16_reference(x: np.ndarray, topk_ids: np.ndarray, stack: MetalRoutedStack,
                                bank: MetalTableBank) -> np.ndarray:
    """``down(silu(gate(x)) * up(x))`` for each token's experts, ``float32 [T, k, H]``; float64 inside."""
    validate_metal_routed_stack(stack, bank)
    gate, up, down = stack.projections
    n_experts, hidden = len(gate.experts), gate.experts[0].cols
    x = _activation(x, hidden)
    topk_ids = np.asarray(topk_ids)
    if x.ndim != 2 or topk_ids.ndim != 2 or topk_ids.shape[0] != x.shape[0] or topk_ids.dtype.kind not in "iu":
        raise GrammarError(f"topk_ids: expected an integer [T, k] array for x {x.shape}, got {topk_ids.dtype} {topk_ids.shape}")
    if topk_ids.size and not 0 <= int(topk_ids.min()) <= int(topk_ids.max()) < n_experts:
        raise GrammarError(f"topk_ids: every expert must be in 0..{n_experts - 1}")
    weights = {}
    out = np.zeros((*topk_ids.shape, hidden), np.float32)
    for t, row in enumerate(topk_ids.tolist()):
        for j, e in enumerate(row):
            if e not in weights:
                weights[e] = [decode_metal_weights(p.experts[e], bank).astype(np.float64) for p in (gate, up, down)]
            w_gate, w_up, w_down = weights[e]
            g = w_gate @ x[t]
            out[t, j] = (w_down @ (g / (1 + np.exp(-g)) * (w_up @ x[t]))).astype(np.float32)
    return out
