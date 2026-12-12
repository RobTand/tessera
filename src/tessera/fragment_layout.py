"""Pack and decode the register-direct fragment layout from tensor codes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from .errors import GrammarError
from .fragment_geometry import (
    KSTEP, TILE_ROWS as _TILE_ROWS, ordered_slots, rates_per_step,
    FRAGMENT_RATES,
    FRAGMENT_WINDOW as _WINDOW,
    history_lanes as _history_lanes,
)

__all__ = ["FRAGMENT_RATES", "history_lanes", "FragmentWire", "repack_codes", "decode_fragment"]

def history_lanes(rate: int) -> int:
    """Apply the fragment wire grammar error to unsupported rates."""
    try:
        return _history_lanes(rate)
    except ValueError as exc:
        raise GrammarError(str(exc)) from None


@dataclass(frozen=True)
class FragmentWire:
    """One expert and one projection group in a shared word address space.

    ``words`` contains this expert's words only, as native int32 bit patterns.
    ``expert_offsets`` contains its absolute start and end word offsets.
    ``history_offsets[s]`` and ``unit_offsets[T, s, w]`` use that same base.
    Gate/up uses ``perm[s]`` for its original 32-column group. Down uses
    ``perm[s * 2 + p]`` for group p of unit k-step s.
    ``rates[s]`` gives the shared rate of that unit k-step.

    A history unit stores the last ``h = history_lanes(rate)`` lanes
    at word ``i * h + L - (32 - h)``.
    A data unit stores all lanes, at word ``i * 32 + L``.
    """

    words: torch.Tensor
    perm: torch.Tensor
    rates: torch.Tensor
    history_offsets: torch.Tensor
    unit_offsets: torch.Tensor
    expert_offsets: torch.Tensor
    rows: int
    cols: int
    projection_group: Literal["gate_up", "down"]


def _unpack(words: np.ndarray, rate: int, lanes: int) -> np.ndarray:
    lane_words = words.reshape(rate, lanes).T.astype(">u4")
    bits = np.unpackbits(np.frombuffer(lane_words.tobytes(), dtype=np.uint8), bitorder="big")
    bits = bits.reshape(lanes, 16, 2, rate)
    weights = 1 << np.arange(rate - 1, -1, -1, dtype=np.uint16)
    fields = (bits * weights).sum(axis=3, dtype=np.uint16)
    return fields.reshape(lanes // 4, 4, 2, 8, 2).transpose(2, 0, 4, 1, 3).reshape(2, lanes // 2, 32)


def _start_state(state: torch.Tensor | None, projections: int, cols: int, device) -> torch.Tensor:
    if state is None:
        return torch.zeros((projections, cols), dtype=torch.int64, device=device)
    if state.dtype not in (torch.int16, torch.int32, torch.int64):
        raise GrammarError("start state needs an integer tensor")
    if state.shape != (projections, cols) and not (projections == 1 and state.shape == (cols,)):
        raise GrammarError(f"start state needs shape [{projections}, {cols}]")
    values = state.reshape(projections, cols).to(device=device, dtype=torch.int64)
    if bool((values < 0).any()) or bool((values >= 1 << _WINDOW).any()):
        raise GrammarError("start state does not fit the 14-bit window")
    return values


def _pack_lanes(fields, rate, out):
    """Pack 32 fields per lane into MSB-first words. Eight fields fill exactly rate bytes."""
    device = fields.device
    shifts = torch.arange(7, -1, -1, device=device) * rate
    groups = fields.reshape(*fields.shape[:-1], 4, 8).to(torch.int64)
    blocks = ((groups & ((1 << rate) - 1)) << shifts).sum(-1)
    octets = (blocks.unsqueeze(-1) >> (8 * torch.arange(rate - 1, -1, -1, device=device))) & 255
    octets = octets.reshape(*fields.shape[:-1], rate, 4).to(torch.int32)
    shifts = torch.arange(24, -1, -8, device=device, dtype=torch.int32)
    torch.sum(octets << shifts, dim=-1, dtype=torch.int32, out=out.transpose(-1, -2))


def repack_codes(
    codes: torch.Tensor,
    rates: tuple[int, ...],
    *,
    projection_group: Literal["gate_up", "down"],
    start_state: torch.Tensor | None = None,
    word_offset: int = 0,
) -> FragmentWire:
    """The fragment repack of ``codes`` ``[projections, rows, cols]`` (BODY codes, original column
    order), on the codes' device.  The disk adapter unpacks its BODY planes before this call."""
    if projection_group not in ("gate_up", "down"):
        raise GrammarError(f"projection_group {projection_group!r} is not gate_up or down")
    groups = 1 if projection_group == "gate_up" else 2
    projections = 2 if projection_group == "gate_up" else 1
    if codes.dim() != 3 or codes.shape[0] != projections:
        raise GrammarError(f"{projection_group} needs {projections} BODY planes")
    _, rows, cols = codes.shape
    if rows <= 0 or cols <= 0 or cols % (KSTEP * groups):
        raise GrammarError(f"fragment rows must be positive and cols must be a positive multiple of {32 * groups}")
    if cols // KSTEP > torch.iinfo(torch.int16).max + 1:
        raise GrammarError("k-step permutation does not fit int16")
    if word_offset < 0:
        raise GrammarError("word_offset must be nonnegative")
    permutation, sorted_rates = ordered_slots(rates, cols, groups)
    device = codes.device
    state = _start_state(start_state, projections, cols, device)
    originals = torch.tensor(permutation, dtype=torch.int64).reshape(-1, groups)
    n_tiles = (rows + _TILE_ROWS - 1) // _TILE_ROWS
    history_words = sum(history_lanes(r) * r for r in sorted_rates)
    tile_words = 8 * 32 * sum(sorted_rates)
    words = torch.empty(history_words + n_tiles * tile_words, dtype=torch.int32, device=device)
    tiles = words[history_words:].view(n_tiles, tile_words)
    units = torch.empty((n_tiles, len(sorted_rates), 8), dtype=torch.int64)
    tile_starts = word_offset + history_words + torch.arange(n_tiles)[:, None, None] * tile_words
    history_offsets = []
    lane = torch.arange(KSTEP, device=device)
    hcursor = tcursor = slot = 0
    for rate in sorted(set(sorted_rates)):
        n = sorted_rates.count(rate)
        seg = originals[slot:slot + n].to(device)
        cols_idx = (seg.unsqueeze(-1) * KSTEP + lane).reshape(-1)
        st = state[:, cols_idx].reshape(projections, n, groups, KSTEP).transpose(0, 1).reshape(n, 2, KSTEP)
        lanes = history_lanes(rate)
        shifts = torch.arange(lanes // 2 - 1, -1, -1, device=device) * rate
        tail = (st.unsqueeze(2) >> shifts[:, None]) & ((1 << rate) - 1)
        tail = tail.reshape(n, 2, lanes // 4, 2, 4, 8).permute(0, 2, 4, 1, 5, 3).reshape(n, lanes, 32)
        length = n * lanes * rate
        _pack_lanes(tail, rate, words[hcursor:hcursor + length].view(n, rate, lanes))
        history_offsets.extend(range(hcursor, hcursor + length, lanes * rate))
        hcursor += length

        length = n * 8 * rate * 32
        units[:, slot:slot + n] = tile_starts + tcursor + torch.arange(n * 8).view(n, 8) * rate * 32
        for tile, block in enumerate(codes.split(_TILE_ROWS, dim=1)):
            f = block.index_select(2, cols_idx)
            if f.size(1) < _TILE_ROWS:
                f = torch.nn.functional.pad(f, (0, 0, 0, _TILE_ROWS - f.size(1)))
            # The pair is gate/up for gate_up and two column groups for down.
            f = f.reshape(projections, 8, 8, 2, n, groups, 4, 8)
            fields = f.permute(4, 1, 2, 6, 0, 5, 7, 3).reshape(n, 8, 32, 32)
            _pack_lanes(fields, rate, tiles[tile, tcursor:tcursor + length].view(n, 8, rate, 32))
        tcursor += length
        slot += n
    return FragmentWire(
        words=words, perm=torch.tensor(permutation, dtype=torch.int16),
        rates=torch.tensor(sorted_rates, dtype=torch.int32),
        history_offsets=torch.tensor(history_offsets, dtype=torch.int64) + word_offset, unit_offsets=units,
        expert_offsets=torch.tensor([word_offset, word_offset + words.numel()], dtype=torch.int64),
        rows=rows, cols=cols, projection_group=projection_group,
    )


def decode_fragment(fragment: FragmentWire, tables: torch.Tensor) -> torch.Tensor:
    """Decode fragment words to E4M3 bytes in original column order.

    ``tables`` holds native E4M3 bytes indexed by the 14-bit window state.
    Its shape is [2, 16384] for gate/up or [1, 16384] for down.
    The output shape is [projections * rows, cols], with gate before up.
    The decode reads its start state from history words, not a separate tensor.
    Row scales belong to the kernel epilogue and do not change these bytes.
    """
    projections = 2 if fragment.projection_group == "gate_up" else 1
    if tables.device.type != "cpu" or tables.dtype != torch.uint8:
        raise GrammarError("fragment tables need CPU uint8 E4M3 bytes")
    if tables.shape != (projections, 1 << _WINDOW):
        raise GrammarError(f"fragment tables need shape [{projections}, {1 << _WINDOW}]")
    words = fragment.words.numpy()
    base = int(fragment.expert_offsets[0])
    output = np.empty((projections, fragment.rows, fragment.cols), dtype=np.uint8)
    table = tables.numpy()
    groups = 1 if projections == 2 else 2
    originals = fragment.perm.reshape(-1, groups).tolist()
    for slot, pair in enumerate(originals):
        rate = int(fragment.rates[slot])
        offset = int(fragment.history_offsets[slot]) - base
        lanes = history_lanes(rate)
        history = _unpack(words[offset:offset + lanes * rate], rate, lanes)
        state = np.zeros((2, 32), dtype=np.int64)
        for row in range(lanes // 2):
            state = (state << rate) | history[:, row]
        for tile in range(fragment.unit_offsets.shape[0]):
            for warp in range(fragment.unit_offsets.shape[2]):
                offset = int(fragment.unit_offsets[tile, slot, warp]) - base
                fields = _unpack(words[offset:offset + 32 * rate], rate, 32)
                first_row = tile * 128 + warp * 16
                for row in range(min(16, fragment.rows - first_row)):
                    state = ((state << rate) | fields[:, row]) & ((1 << _WINDOW) - 1)
                    for p in range(2):
                        projection = p if projections == 2 else 0
                        original = pair[0 if projections == 2 else p]
                        columns = slice(original * 32, (original + 1) * 32)
                        output[projection, first_row + row, columns] = table[projection, state[p]]
    return torch.from_numpy(output.reshape(projections * fragment.rows, fragment.cols))
