"""Valid synthetic ``MetalPlanes`` at any shape: random wire bits, the real layout (tessera#2567).

The planes pass ``validate_metal_planes``, and the oracle (``metal_reference``) reads them like any
encoder output.  Encoder-built units (``_metal_fixtures``) cover the wire's semantics.  These cover
what the encoder does not make: E4M3 NaN codes, chosen run tables, and bench-size shapes.
NumPy only.
"""
from __future__ import annotations

import dataclasses
import hashlib

import numpy as np

from tessera import metal_planes as mp
from tessera.table_plan import routed_table_plan
from tessera.window_layout import TILE_ROWS, window_column_runs


def arity(family: str) -> int:
    return mp.served_metal_formats()[family]["code_arity"]


def rates_for(family: str, cols: int, q256: int, rng) -> np.ndarray:
    """Per-column rates that average ``q256 / 256`` bits per weight: one rate, or two adjacent ones."""
    bits = q256 * arity(family) / 256
    lo = int(np.floor(bits))
    rates = np.full(cols, lo, np.int64)
    rates[rng.permutation(cols)[:int(round((bits - lo) * cols))]] = lo + 1
    return rates


def table(grid: str, window_bits: int, rng, *, nan_codes: bool = False) -> np.ndarray:
    n = 1 << window_bits
    if grid == "BF16":
        v = rng.standard_normal(n).astype(np.float32)
        v[rng.integers(0, n, 64)] = 0.0
        v[rng.integers(0, n, 64)] = -0.0
        return (v.view(np.uint32) >> 16).astype(np.uint16).view(np.int16)
    t = rng.integers(0, 256, n).astype(np.uint8)
    if grid == "E4M3":      # |value| <= 7.5 (exponent field <= 9), like a unit-scale codebook
        t = ((t & 0x87) | (np.minimum((t >> 3) & 0xF, 9) << 3)).astype(np.uint8)
        if nan_codes:       # the two NaN codes a served row never holds
            t[rng.integers(0, n, 32)] = 0x7F
            t[rng.integers(0, n, 32)] = 0xFF
    return t


def add_table(bank: mp.MetalTableBank, row: np.ndarray) -> str:
    """Hold ``row`` in ``bank`` under its sha256; the key."""
    row = mp._frozen(row)
    key = hashlib.sha256(row.tobytes()).hexdigest()
    bank._rows.setdefault(key, row)
    return key


def synth_planes(family: str, rows: int, cols: int, q256: int, seed: int = 0, *, rates=None,
                 initial_state: bool = True, nan_codes: bool = False, bank: "mp.MetalTableBank | None" = None,
                 table_seed: "int | None" = None, layout_seed: "int | None" = None, row_scale: float = 0.01,
                 cut: "bool | None" = None):
    """``(planes, bank)`` of a random ``rows x cols`` unit on the wire of ``family``.

    ``layout_seed`` fixes the column rates and permutation, so two units with one seed are in lockstep.
    ``cut``: the last tile cut (:func:`cut_tail`); by default as ``metal_planes`` prepares the family,
    an E2M1 unit cut and a CHANNEL unit whole.  The words are the same either way.
    """
    rng = np.random.default_rng(seed)
    lrng = np.random.default_rng(seed if layout_seed is None else layout_seed + 10 ** 6)
    fmt = mp.served_metal_formats()[family]
    ar = arity(family)
    code_rows = rows // ar
    rates = rates_for(family, cols, q256, lrng) if rates is None else np.asarray(rates)
    perm = lrng.permutation(cols).astype(np.int32)
    perm = perm[np.argsort(rates[perm], kind="stable")].astype(np.int32)
    runs, tile_words = window_column_runs(rates[perm].tolist())
    n_tiles = -(-code_rows // TILE_ROWS)
    words = rng.integers(0, 1 << 32, n_tiles * tile_words, dtype=np.uint64).astype(np.uint32).view(np.int32)
    wb = fmt["window_bits"]
    init = (rng.integers(0, 1 << wb, cols) if initial_state else np.zeros(cols)).astype(np.int32)
    bank = mp.MetalTableBank() if bank is None else bank
    key = add_table(bank, table(fmt["grid"], wb, np.random.default_rng(seed if table_seed is None else table_seed),
                                nan_codes=nan_codes))
    if ar == 1:
        scales = dict(row_scale=mp._frozen((row_scale * np.exp(rng.normal(0, 0.3, rows))).astype(np.float32)))
    else:
        half = 16
        scales = dict(scale_plane=mp._frozen(rng.integers(0, 256, cols // half * (rows // 2)).astype(np.uint8)),
                      scale_lut=mp._frozen(rng.integers(0x30, 0x44, 16).astype(np.uint8)),
                      global_scale=float(np.float32(0.004 * (1 + 0.01 * (seed % 7)))), half=half)
    planes = mp.MetalPlanes(
        family=family, grid_name=fmt["grid"], arity=ar, window_bits=wb, rows=rows, cols=cols,
        code_rows=code_rows, words=mp._frozen(words), tile_words=int(tile_words), n_tiles=n_tiles,
        rows_p=n_tiles * TILE_ROWS, perm=mp._frozen(perm), runs=mp._frozen(np.array(runs, np.int32)),
        initial_state=mp._frozen(init), row_offset=0, table_key=key, **scales)
    mp.validate_metal_planes(planes, bank)
    return (cut_tail(planes, bank) if (ar == 2 if cut is None else cut) else planes), bank


def with_words(planes, words: np.ndarray):
    return dataclasses.replace(planes, words=mp._frozen(words))


def cut_tail(planes, bank: mp.MetalTableBank):
    """``planes`` with the last tile cut to whole ``TAIL_ROWS // arity`` code rows: of each column's
    chunk in that tile, only the first ``held / 32 * rate`` words stay (tessera#2695)."""
    tail = mp.TAIL_ROWS // planes.arity
    rows_p = -(-planes.code_rows // tail) * tail
    held = rows_p - (planes.n_tiles - 1) * TILE_ROWS
    start = (planes.n_tiles - 1) * planes.tile_words
    last = planes.words[start:]
    chunks = [last[w0 + j * 16 * rate:][:held // 32 * rate] for rate, _, n, w0 in planes.runs.tolist() for j in range(n)]
    out = dataclasses.replace(planes, rows_p=rows_p, words=mp._frozen(np.concatenate([planes.words[:start], *chunks])))
    mp.validate_metal_planes(out, bank)
    return out


def synth_routed(family: str, n_experts: int, hidden: int, inter: int, q256, seed: int = 0, *,
                 per_expert_tables: bool = False, lockstep: bool = True, strata: "tuple | None" = None,
                 cut: "bool | None" = None):
    """``(stack, bank)``: a routed layer of random experts.

    ``q256``: one rung, or ``(gate, up, down)`` (w13 != w2).  ``strata``: one rung per expert (every
    projection).  ``lockstep``: gate and up share every expert's rates and permutation.  ``cut``: as
    :func:`synth_planes`.
    """
    q = (q256,) * 3 if isinstance(q256, int) else tuple(q256)
    bank = mp.MetalTableBank()
    shapes = ((inter, hidden), (inter, hidden), (hidden, inter))
    per_proj = []
    for p, (rows, cols) in enumerate(shapes):
        experts = []
        for e in range(n_experts):
            rung = strata[e] if strata else q[p]
            layout = seed * 7919 + e * 31 + (0 if lockstep else p) if p < 2 else None
            planes, _ = synth_planes(family, rows, cols, rung, seed=seed * 100003 + p * 1009 + e, bank=bank,
                                     table_seed=1000 * p + e + 1 if per_expert_tables else 0, layout_seed=layout,
                                     initial_state=False, cut=cut)
            experts.append(planes)
        per_proj.append(experts)
    keys = [[pl.table_key for pl in experts] for experts in per_proj]
    plan = routed_table_plan(keys)
    held = []
    for p, (n_rows, owner) in enumerate(plan):
        held.append(held[owner] if owner < p else tuple(keys[p][:1]) if n_rows == 1 else tuple(keys[p]))
    stack = mp.MetalRoutedStack(tuple(mp._projection(name, experts) for name, experts in
                                      zip(mp.ROUTED_PROJECTIONS, per_proj)), plan, tuple(held))
    mp.validate_metal_routed_stack(stack, bank)
    return stack, bank
