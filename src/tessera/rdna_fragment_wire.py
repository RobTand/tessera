"""Load-time W4A8 and W4A16 layout for RDNA Wave32. Disk BODY uses original column order."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .errors import GrammarError
from .rdna_quant import _window
from .wire import unpack_body


@dataclass(frozen=True)
class RDNAFragmentWire:
    words: torch.Tensor           # int32, expert / tile / projection / sorted group / dword / lane
    seeds: torch.Tensor           # int16 [E, S, P, groups, W, 16], (S,W) = (1,1) or (tiles,4)
    kperm: torch.Tensor           # int32 [E, groups], original K/16 index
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
        e, t, p, g = window_shape(self.seeds, self.rows)
        index = torch.as_tensor(tiles, dtype=torch.long, device="cpu")
        if e != 1 or index.ndim != 1 or not len(index) or ((index < 0) | (index >= t)).any():
            raise GrammarError("RDNA tile_rows needs one expert and valid tile indices")
        source = self.words.reshape(t, p, -1)
        words = source[index]
        seeds = self.seeds
        if seeds.shape[4] == 4:
            seeds = seeds[:, index]
        elif index.tolist() != list(range(len(index))):
            # Only a selected tile and its predecessor can contain bits of its wave states.
            needed = torch.unique(torch.cat((index, (index - 1).clamp_min(0))))
            selected = torch.searchsorted(needed, index).numpy()
            packed = source[needed].cpu().numpy()
            initial = seeds[0, 0, :, :, 0].cpu().numpy()
            full = np.empty((1, len(index), p, g, 4, 16), dtype=np.int16)
            prefix = self.rate_offsets[0].tolist()
            for slot, (lo, hi) in enumerate(zip(prefix, prefix[1:])):
                codes = _slot_codes(packed, lo, hi)
                full[0, :, :, slot] = _wave_seeds(codes, initial[:, slot], self.window_bits, hi - lo)[selected]
            seeds = torch.from_numpy(full).to(seeds.device)
        return RDNAFragmentWire(words.reshape(-1), seeds, self.kperm, self.rate_offsets,
                                self.expert_offsets.new_tensor([0, words.numel()]), 64 * len(index), self.window_bits)


def window_shape(seeds, rows):
    """Return the word geometry. A one-tile wire can have one or four seed waves."""
    if seeds.ndim != 6 or rows <= 0:
        raise GrammarError("RDNA seeds need six dimensions and a positive row count")
    e, s, p, g, waves, cols = seeds.shape
    tiles = (rows + 63) // 64
    if e < 1 or p not in (1, 2) or g < 1 or cols != 16 or (s, waves) not in ((1, 1), (tiles, 4)):
        raise GrammarError(f"RDNA seeds need [E, 1, P, G, 1, 16] or [E, {tiles}, P, G, 4, 16], got {tuple(seeds.shape)}")
    return e, tiles, p, g


def _slot_codes(words, first, last):
    tiles, p, _ = words.shape
    r = last - first
    lane = words[:, :, 32 * first:32 * last].reshape(tiles, p, r, 32).swapaxes(-1, -2)
    octets = np.ascontiguousarray(lane, dtype="<i4").view(np.uint8)
    bits = np.unpackbits(octets, axis=-1, bitorder="little").reshape(tiles, p, 32, 32, r)
    codes = (bits << np.arange(r, dtype=np.uint8)).sum(-1, dtype=np.uint8)
    return codes.reshape(tiles, p, 2, 16, 4, 8).transpose(0, 1, 4, 3, 2, 5).reshape(tiles, p, 4, 16, 16)


def _wave_seeds(codes, initial, window, rate):
    """Each 16-row wave replaces all L bits of the incoming state."""
    tiles, p = codes.shape[:2]
    blocks = codes.swapaxes(1, 2).reshape(tiles * 4, p, 16, 16)
    history = np.zeros((tiles * 4, p, 16), dtype=np.uint16)
    history[0] = initial
    for tap in range((window + rate - 1) // rate):
        history[1:] |= blocks[:-1, :, 15 - tap].astype(np.uint16) << (tap * rate)
    history &= (1 << window) - 1
    return history.reshape(tiles, 4, p, 16).swapaxes(1, 2)


def _projection_count(group):
    if group not in ("gate_up", "down"):
        raise GrammarError(f"projection_group must be gate_up or down, got {group!r}")
    return 2 if group == "gate_up" else 1


def _group_rates(rates, cols=None):
    r = np.asarray(rates)
    if r.ndim == 1:
        r = r[None, :]
    if cols is None and r.ndim == 2:
        cols = r.shape[1]
    if r.ndim != 2 or not r.shape[0] or not cols or cols % 16 or r.shape[1] != cols:
        raise GrammarError("RDNA rates need one entry per column in complete K=16 groups")
    if r.dtype.kind not in "iu" or np.any((r < 1) | (r > 8)):
        raise GrammarError("RDNA rate must be an integer from 1 to 8")
    r = r.reshape(len(r), -1, 16)
    if np.any(r != r[:, :, :1]):
        raise GrammarError("rate changes inside an original K=16 group")
    return r[:, :, 0].astype(np.int32)


def _unsigned_cpu(tensor, name):
    if (tensor.device.type != "cpu" or tensor.is_floating_point() or tensor.is_complex()
            or tensor.dtype == torch.bool or tensor.is_quantized):
        raise GrammarError(f"RDNA {name} needs an integer CPU tensor")
    return tensor.numpy()


def repack_codes(codes, rates, *, projection_group, window_bits, start_state=None, initial_state=None):
    """Pack [E,P,N,K] or one expert's [P,N,K] codes. All inputs use original column order.

    A shared rate schedule has shape [K]. Per-expert schedules have shape [E,K].
    A TP cut supplies start_state in preference to initial_state.
    """
    size, p = _window(window_bits), _projection_count(projection_group)
    if codes.ndim == 2 and p == 1:
        codes = codes[None]
    if codes.ndim == 3:
        codes = codes[None]
    if codes.ndim != 4 or codes.shape[1] != p or min(codes.shape) <= 0:
        raise GrammarError(f"{projection_group} codes need [experts, {p}, rows, cols] with positive dimensions")
    e, _, n, k = codes.shape
    groups = _group_rates(rates, k)
    if len(groups) not in (1, e):
        raise GrammarError(f"rates need one schedule or {e} expert schedules")
    groups = np.broadcast_to(groups, (e, k // 16))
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
    perm = np.argsort(groups, kind="stable", axis=1).astype(np.int32)
    prefix = np.zeros((e, g + 1), dtype=np.int32)
    np.cumsum(np.take_along_axis(groups, perm, 1), axis=1, out=prefix[:, 1:])
    offsets = np.zeros(e + 1, dtype=np.int64)
    np.cumsum(prefix[:, -1].astype(np.int64) * (32 * tiles * p), out=offsets[1:])
    words = np.empty(int(offsets[-1]), dtype=np.int32)
    seeds = np.empty((e, 1, p, g, 1, 16), dtype=np.int16)
    for expert in range(e):
        dest = words[offsets[expert]:offsets[expert + 1]].reshape(tiles, p, -1)
        for slot, original in enumerate(perm[expert]):
            rate = int(groups[expert, original])
            col = slice(16 * original, 16 * (original + 1))
            data = body[expert, :, :, col]
            if np.any(data < 0) or np.any(data >= 1 << rate):
                raise GrammarError(f"BODY code exceeds rate {rate} in expert {expert}, group {original}")
            padded = np.zeros((p, tiles * 64, 16), dtype=np.uint8)
            padded[:, :n] = data
            seeds[expert, 0, :, slot, 0] = state[expert, :, col]
            # [p,t,b,u,h,j] -> [t,p,h,u,b,j]. Field zero starts at bit zero of dword zero.
            lane = padded.reshape(p, tiles, 4, 16, 2, 8).transpose(1, 0, 4, 3, 2, 5).reshape(tiles, p, 32, 32)
            bits = (lane[..., None] >> np.arange(rate, dtype=np.uint8)) & 1
            packed = np.packbits(bits.reshape(tiles, p, 32, -1), axis=-1, bitorder="little")
            lo, hi = prefix[expert, slot:slot + 2] * 32
            dest[:, :, lo:hi] = packed.view("<i4").swapaxes(-1, -2).reshape(tiles, p, rate * 32)
    return RDNAFragmentWire(*(torch.from_numpy(x) for x in (words, seeds, perm, prefix, offsets)), n, window_bits)


def repack_channel_stack(pairs, schedules, device):
    """Stage BF16 and E4M3 codes on the CPU before the single wire transfer."""
    from .kernel_window_gemv import unpack_tile_words

    first = pairs[0][0]
    p = len(pairs[0])
    codes = torch.empty((len(pairs), p, first.rows, first.cols), dtype=torch.uint8, device="cpu")
    for i, pair in enumerate(pairs):
        for j, unit in enumerate(pair):
            codes[i, j] = unpack_tile_words(unit.rep, device="cpu", dtype=torch.uint8)
    starts = torch.stack([torch.stack([u.initial_state.cpu() if u.initial_state is not None
                                       else torch.zeros(first.cols, dtype=torch.int32, device="cpu")
                                       for u in pair]) for pair in pairs])
    # Version-tracked index planes let each forward reuse the preparation checks.
    with torch.inference_mode(False):
        return repack_codes(codes, schedules, projection_group="down" if p == 1 else "gate_up",
                            window_bits=first.window_bits, start_state=starts).to(device)


def repack_fragment(body_planes, rates, *, rows, cols, projection_group, window_bits, initial_state=None, start_state=None):
    """Unpack one expert's disk BODY planes on the CPU and pack its Wave32 fields."""
    p = _projection_count(projection_group)
    _window(window_bits)
    _group_rates(rates, cols)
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
    """Return CPU uint8 [E,P,N,K] in original column order."""
    e, tiles, p, g = window_shape(wire.seeds, wire.rows)
    tab = table_view(tables, e, p, wire.window_bits)
    if wire.words.device.type != "cpu" or tab.device.type != "cpu":
        raise GrammarError("the RDNA reference decoder needs CPU words and tables")
    tab = tab.numpy()
    out = np.empty((e, p, wire.rows, g * 16), dtype=np.uint8)
    mask = (1 << wire.window_bits) - 1
    for expert in range(e):
        lo, hi = wire.expert_offsets[expert:expert + 2].tolist()
        tiles_view = wire.words.numpy()[lo:hi].reshape(tiles, p, -1)
        for slot, original in enumerate(wire.kperm[expert].tolist()):
            first, last = wire.rate_offsets[expert, slot:slot + 2].tolist()
            r = last - first
            codes = _slot_codes(tiles_view, first, last)
            state = wire.seeds[expert, :, :, slot].numpy().view(np.uint16)
            if wire.seeds.shape[4] == 1:
                state = _wave_seeds(codes, state[0, :, 0], wire.window_bits, r)
            decoded = np.empty_like(codes)
            for u in range(16):
                state = ((state << r) | codes[:, :, :, u]) & mask
                for proj in range(p):
                    decoded[:, proj, :, u] = tab[expert % len(tab), proj % tab.shape[1]][state[:, proj]]
            out[expert, :, :, original * 16:(original + 1) * 16] = decoded.swapaxes(0, 1).reshape(p, -1, 16)[:, :wire.rows]
    return torch.from_numpy(out)
