"""Load-time W4A8 fragment layout for RDNA Wave32. Disk BODY uses original column order.

A slot is 16 columns at one rate, and slots sort by rate. ``kperm`` names each
slot's original K=16 group, [E, K/16], when every group holds one rate; a
fractional rung mixes rates inside groups, so ``kperm`` names each slot
column's original column instead, [E, K] (``rdna_layout.rdna_slot_rates``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .errors import GrammarError
from .rdna_quant import _window
from .rdna_layout import RDNA_RATE_MAX, rdna_slot_rates
from .wire import unpack_body


@dataclass(frozen=True)
class RDNAFragmentWire:
    words: torch.Tensor           # int32, expert / tile / projection / sorted group / dword / lane
    seeds: torch.Tensor           # int16 [E, tiles, P, groups, 4 waves, 16 columns]
    kperm: torch.Tensor           # int32 [E, groups] original K/16 index, or [E, 16 * groups] original column
    rate_offsets: torch.Tensor    # int32 [E, groups + 1], prefix sums of sorted rates
    expert_offsets: torch.Tensor  # int64 [E + 1], dwords
    rows: int
    window_bits: int

    def planes(self):
        return self.words, self.seeds, self.kperm, self.rate_offsets, self.expert_offsets

    def residency_bytes(self) -> int:
        """Return the total bytes in the five resident fragment tensors."""
        return sum(x.nbytes for x in self.planes())

    def to(self, device) -> RDNAFragmentWire:
        return RDNAFragmentWire(*(x.to(device) for x in self.planes()), self.rows, self.window_bits)

    def tile_rows(self, tiles) -> RDNAFragmentWire:
        """Keep the given 64-row tiles of a one-expert wire, in order, as complete tiles."""
        index = torch.as_tensor(tiles, dtype=torch.long)
        t, p = self.seeds.shape[1:3]
        words = self.words[int(self.expert_offsets[0]):int(self.expert_offsets[1])].reshape(t, p, -1)[index]
        return RDNAFragmentWire(words.reshape(-1), self.seeds[:, index], self.kperm, self.rate_offsets,
                                torch.tensor([0, words.numel()]), 64 * len(index), self.window_bits)


def _projection_count(group):
    if group not in ("gate_up", "down"):
        raise GrammarError(f"projection_group must be gate_up or down, got {group!r}")
    return 2 if group == "gate_up" else 1


def _column_order(rates, cols, rate_max):
    """Each expert's columns stably sorted by rate, its sorted slot rates, and whether kperm is per column."""
    r = np.asarray(rates)
    try:
        _, by_column = rdna_slot_rates(r.tolist(), rate_max=rate_max, column_sort=True)
    except ValueError as exc:
        raise GrammarError(str(exc)) from None
    r = r.reshape(-1, r.shape[-1])
    if r.shape[1] != cols:
        raise GrammarError(f"RDNA rates need one entry per column, got {r.shape[1]} for {cols}")
    order = np.argsort(r, kind="stable", axis=1).astype(np.int32)
    return order, np.take_along_axis(r, order, 1)[:, ::16].astype(np.int32), by_column


def _unsigned_cpu(tensor, name):
    if (tensor.device.type != "cpu" or tensor.is_floating_point() or tensor.is_complex()
            or tensor.dtype == torch.bool or tensor.is_quantized):
        raise GrammarError(f"RDNA {name} needs an integer CPU tensor")
    return tensor.numpy()


def repack_codes(codes, rates, *, projection_group, window_bits, start_state=None, initial_state=None,
                 rate_max=RDNA_RATE_MAX):
    """Pack [E,P,N,K] or one expert's [P,N,K] codes. All inputs use original column order.

    A shared rate schedule has shape [K]. Per-expert schedules have shape [E,K].
    A TP cut supplies start_state in preference to initial_state. ``rate_max`` is the
    launch's bound: 14 for the BF16 dense and gather launches, 8 for every other.
    """
    size, p = _window(window_bits), _projection_count(projection_group)
    if codes.ndim == 2 and p == 1:
        codes = codes[None]
    if codes.ndim == 3:
        codes = codes[None]
    if codes.ndim != 4 or codes.shape[1] != p or min(codes.shape) <= 0:
        raise GrammarError(f"{projection_group} codes need [experts, {p}, rows, cols] with positive dimensions")
    e, _, n, k = codes.shape
    order, slot_rates, by_column = _column_order(rates, k, rate_max)
    if len(order) not in (1, e):
        raise GrammarError(f"rates need one schedule or {e} expert schedules")
    order, slot_rates = np.broadcast_to(order, (e, k)), np.broadcast_to(slot_rates, (e, k // 16))
    body = _unsigned_cpu(codes, "codes")
    state = start_state if start_state is not None else initial_state
    if state is None:
        state = np.zeros((e, p, k), dtype=np.int16)
    else:
        state = _unsigned_cpu(state, "start state")
        if e == 1 and (state.shape == (p, k) or (p == 1 and state.shape == (k,))):
            state = state.reshape(1, p, k)
        if state.shape != (e, p, k) or np.any((state < 0) | (state >= size)):
            raise GrammarError(f"start state needs shape [{e}, {p}, {k}] and values within the window")

    tiles, g = (n + 63) // 64, k // 16
    prefix = np.zeros((e, g + 1), dtype=np.int32)
    np.cumsum(slot_rates, axis=1, out=prefix[:, 1:])
    offsets = np.zeros(e + 1, dtype=np.int64)
    np.cumsum(prefix[:, -1].astype(np.int64) * (32 * tiles * p), out=offsets[1:])
    words = np.empty(int(offsets[-1]), dtype=np.int32)
    seeds = np.empty((e, tiles, p, g, 4, 16), dtype=np.int16)
    for expert in range(e):
        dest = words[offsets[expert]:offsets[expert + 1]].reshape(tiles, p, -1)
        for slot in range(g):
            rate = int(slot_rates[expert, slot])
            col = order[expert, 16 * slot:16 * (slot + 1)]
            data = body[expert][:, :, col]
            if np.any(data < 0) or np.any(data >= 1 << rate):
                raise GrammarError(f"BODY code exceeds rate {rate} in expert {expert}, columns {col.tolist()}")
            padded = np.zeros((p, tiles * 64, 16), dtype=np.uint8 if rate <= 8 else np.uint16)
            padded[:, :n] = data
            # A wave boundary needs at most ceil(L/R) preceding codes, all inside one block of 16.
            blocks = padded.reshape(p, tiles * 4, 16, 16)
            history = np.zeros((p, tiles * 4, 16), dtype=np.uint16)
            history[:, 0] = state[expert][:, col]
            for tap in range((window_bits + rate - 1) // rate):
                history[:, 1:] |= blocks[:, :-1, 15 - tap].astype(np.uint16) << (tap * rate)
            seeds[expert, :, :, slot] = (history & (size - 1)).reshape(p, tiles, 4, 16).transpose(1, 0, 2, 3)
            # [p,t,b,u,h,j] -> [t,p,h,u,b,j]. Field zero starts at bit zero of dword zero.
            lane = padded.reshape(p, tiles, 4, 16, 2, 8).transpose(1, 0, 4, 3, 2, 5).reshape(tiles, p, 32, 32)
            bits = ((lane[..., None] >> np.arange(rate, dtype=lane.dtype)) & 1).astype(np.uint8)
            packed = np.packbits(bits.reshape(tiles, p, 32, -1), axis=-1, bitorder="little")
            lo, hi = prefix[expert, slot:slot + 2] * 32
            dest[:, :, lo:hi] = packed.view("<i4").swapaxes(-1, -2).reshape(tiles, p, rate * 32)
    # A copy: one shared schedule broadcasts a read-only view across the experts.
    kperm = np.array(order) if by_column else order[:, ::16] // 16
    return RDNAFragmentWire(*(torch.from_numpy(np.ascontiguousarray(x)) for x in (words, seeds, kperm, prefix, offsets)),
                            n, window_bits)


def repack_fragment(body_planes, rates, *, rows, cols, projection_group, window_bits, initial_state=None, start_state=None):
    """Unpack one expert's disk BODY planes on the CPU and pack its Wave32 fields."""
    p = _projection_count(projection_group)
    _window(window_bits)
    _column_order(rates, cols, RDNA_RATE_MAX)
    planes = (body_planes,) if isinstance(body_planes, bytes) else body_planes
    if len(planes) != p or rows <= 0 or np.ndim(rates) != 1:
        raise GrammarError(f"{projection_group} needs {p} BODY planes, positive rows and one rate schedule")
    return repack_codes(torch.stack([unpack_body(b, rates, rows, device="cpu") for b in planes]), rates,
                        projection_group=projection_group, window_bits=window_bits,
                        initial_state=initial_state, start_state=start_state)


def table_view(tables, experts, projections, window_bits):
    """Expose physical [table experts, table projections, states]. Unit axes share a table."""
    if tables.ndim == 1:
        tables = tables[None, None]
    elif tables.ndim == 2:
        tables = tables[None]
    if (tables.ndim != 3 or tables.dtype != torch.uint8 or tables.shape[0] not in (1, experts)
            or tables.shape[1] not in (1, projections) or tables.shape[2] != _window(window_bits)):
        raise GrammarError("RDNA tables need uint8 [1 or E, 1 or P, 2**window_bits]")
    for axis in (0, 1):
        if tables.stride(axis) == 0:
            tables = tables.narrow(axis, 0, 1)
    if not tables.is_contiguous():
        raise GrammarError("RDNA table storage must be contiguous")
    return tables


def decode_rdna_fragment(wire, tables):
    """Decode each wave independently. Return CPU uint8 [E,P,N,K] in original column order."""
    e, tiles, p, g = wire.seeds.shape[:4]
    tab = table_view(tables, e, p, wire.window_bits)
    if wire.words.device.type != "cpu" or tab.device.type != "cpu":
        raise GrammarError("the RDNA reference decoder needs CPU words and tables")
    tab = tab.numpy()
    kperm = wire.kperm.numpy().reshape(e, -1)
    columns = kperm.reshape(e, g, 16) if kperm.shape[1] == 16 * g else 16 * kperm[..., None] + np.arange(16)
    out = np.empty((e, p, wire.rows, g * 16), dtype=np.uint8)
    mask = (1 << wire.window_bits) - 1
    for expert in range(e):
        lo, hi = wire.expert_offsets[expert:expert + 2].tolist()
        tiles_view = wire.words.numpy()[lo:hi].reshape(tiles, p, -1)
        for slot in range(g):
            first, last = wire.rate_offsets[expert, slot:slot + 2].tolist()
            r = last - first
            lane = tiles_view[:, :, 32 * first:32 * last].reshape(tiles, p, r, 32).swapaxes(-1, -2)
            octets = np.ascontiguousarray(lane, dtype="<i4").view(np.uint8)
            bits = np.unpackbits(octets, axis=-1, bitorder="little").reshape(tiles, p, 32, 32, r)
            codes = (bits.astype(np.uint16) << np.arange(r, dtype=np.uint16)).sum(-1, dtype=np.uint16)
            codes = codes.reshape(tiles, p, 2, 16, 4, 8).transpose(0, 1, 4, 3, 2, 5).reshape(tiles, p, 4, 16, 16)
            state = wire.seeds[expert, :, :, slot].numpy().astype(np.uint16)
            decoded = np.empty(codes.shape, dtype=np.uint8)
            for u in range(16):
                state = ((state.astype(np.uint32) << r) | codes[:, :, :, u]) & mask
                for proj in range(p):
                    decoded[:, proj, :, u] = tab[expert % len(tab), proj % tab.shape[1]][state[:, proj]]
            out[expert][:, :, columns[expert, slot]] = decoded.swapaxes(0, 1).reshape(p, -1, 16)[:, :wire.rows]
    return torch.from_numpy(out)
