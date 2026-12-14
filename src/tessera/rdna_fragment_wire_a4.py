"""Resident Wave32 weight planes for E2M1 pairs."""
from __future__ import annotations

import weakref
from dataclasses import dataclass
from itertools import groupby
from math import isfinite
from numbers import Real
from operator import index
from struct import pack, unpack

from .errors import GrammarError
from .e2m1_scale_groups import E2M1_SCALE_GROUPS, scale_group_reason
from .table_plan import physical_table_counts as _physical_table_counts


def _integer(value, name):
    try:
        if isinstance(value, bool):
            raise TypeError
        return index(value)
    except TypeError:
        raise GrammarError(f"{name} must be an integer") from None


def _positive_fp32(value, name):
    try:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError
        number, = unpack("f", pack("f", value))
    except (ValueError, TypeError, OverflowError):
        number = 0.
    if not isfinite(number) or number <= 0:
        raise GrammarError(f"{name} must be finite and positive in FP32")
    return number


def _groups(rates):
    rates = tuple(_integer(r, "rate") for r in rates)
    if not rates or len(rates) % 16:
        raise GrammarError("rates need complete groups of 16 columns")
    groups = rates[::16]
    if any(not 1 <= r <= 8 for r in groups):
        raise GrammarError("rate must be in 1..8")
    if any(r != groups[k // 16] for k, r in enumerate(rates)):
        raise GrammarError("rate changes inside an original K=16 group")
    return groups


def scale_groups(cols, half):
    half = _integer(half, "half")
    if reason := scale_group_reason(cols, half):
        raise GrammarError(reason)
    return cols // half


def scale_shift(groups, plane):
    sg = plane.shape[3] if getattr(plane, "ndim", None) == 5 else 0
    if not sg or groups % sg or 16 * (groups // sg) not in E2M1_SCALE_GROUPS:
        raise GrammarError(f"scale_plane needs whole groups of {E2M1_SCALE_GROUPS} for G={groups}, got {sg}")
    return (groups // sg).bit_length() - 1


def _geometry(rows, window_bits):
    rows = _integer(rows, "rows")
    if rows <= 0 or rows % 2:
        raise GrammarError("rows must contain complete E2M1 row pairs")
    if not 10 <= _integer(window_bits, "window_bits") <= 14:
        raise GrammarError("window_bits must be in 10..14")
    return (rows + 63) // 64


def _same_table(a, b):
    return a is b or (a.equal(b.to(a.device)) if hasattr(a, "equal") else a == b)


_IDENTITY = {}


def _table_state(tables, window_bits):
    return tables.data_ptr(), tables.shape, tables.dtype, tables._version, window_bits


def _remember_identity(tables, state, result):
    key = id(tables)

    def evict(ref):
        if _IDENTITY.get(key, (None,))[0] is ref:
            del _IDENTITY[key]

    _IDENTITY[key] = weakref.ref(tables, evict), state, result


def _is_identity_table(tables, window_bits, *, prepare=False):
    """Check every physical bank. Only preparation may read an uncached device table."""
    import torch

    if (tables.ndim != 3 or not tables.numel() or tables.shape[-1] != 1 << window_bits
            or tables.dtype != torch.uint8 or tables.is_neg() or not tables.is_contiguous()):
        return False
    tracked = not tables.is_inference()
    if tracked:
        state = _table_state(tables, window_bits)
        entry = _IDENTITY.get(id(tables))
        if entry and entry[0]() is tables and entry[1] == state:
            return entry[2]
    if tables.is_cuda and (not prepare or torch.cuda.is_current_stream_capturing()):
        return False
    identity = torch.arange(1 << window_bits, device=tables.device).byte()
    result = torch.equal(tables, identity.expand_as(tables))
    if tracked:
        _remember_identity(tables, state, result)
    return result


def physical_table_counts(tables):
    """Return the smallest (Et, Pt) for a rectangular [expert][projection] table matrix."""
    return _physical_table_counts(tables, equal=_same_table)


def _table_axes(e, p, table_experts, tables_per_expert, bank_shape=None, *, external=False, indexed=False):
    axes = []
    for name, logical, count, axis in (("table_experts", e, table_experts, 0),
                                       ("tables_per_expert", p, tables_per_expert, 1)):
        default = logical if bank_shape is None else bank_shape[axis]
        n = default if count is None else _integer(count, name)
        if external and axis == 0 and n == 0:
            axes.append(0)
            continue
        valid = 1 <= n <= e if indexed and axis == 0 else n in (1, logical)
        if not valid or (bank_shape is not None and n != default):
            raise GrammarError(f"{name} disagrees with the physical table dimensions")
        axes.append(n)
    return tuple(axes)


def resident_bytes(rows, rates, *, projection_group, window_bits, experts=None,
                   table_experts=None, tables_per_expert=None, half=16, table_index=False):
    """Price E × P tables by default. Pass the packing counts, or table_experts=0 for an external bank."""
    t = _geometry(rows, window_bits)
    if type(table_index) is not bool:
        raise GrammarError("table_index must be a bool for pricing")
    if projection_group not in ("down", "gate_up"):
        raise GrammarError("projection_group must be down or gate_up")
    p = 2 if projection_group == "gate_up" else 1
    rates = tuple(rates)
    try:
        iter(rates[0]) if rates else iter(())
    except TypeError:
        rates = (rates,)
    groups = tuple(map(_groups, rates))
    e = len(groups) if experts is None else _integer(experts, "experts")
    if not groups or e <= 0 or len(groups) not in (1, e):
        raise GrammarError("rates need one schedule or one per expert")
    g = len(groups[0])
    if any(len(schedule) != g for schedule in groups):
        raise GrammarError("expert schedules must have the same number of groups")
    sg = scale_groups(g * 16, half)
    te, nt = _table_axes(e, p, table_experts, tables_per_expert, external=True, indexed=table_index)
    rate_sum = sum(map(sum, groups)) * (e // len(groups))
    return (64 * t * p * rate_sum + 32 * p * e * (g + t * sg) + 4 * e * (2 * g + 1 + table_index) + 8 * (e + 1)
            + te * nt * (1 << window_bits) + 20 * e * p)


@dataclass(frozen=True)
class A4Fragment:
    words: object          # int32 [expert][tile, projection, run, group, word, quartet, 4]
    seeds: object          # int16 [E,1,P,G,16], or [E,T,P,G,16] for independent tiles
    kperm: object          # int32 [E,G], original group
    rate_offsets: object   # int32 [E,G+1], sum of rates
    expert_offsets: object # int64 [E+1], dwords
    tables: object         # uint8 [U,Pt,2**L], even row high
    scale_plane: object    # uint8 [E,T,P,cols/half,32], original groups, even row high
    scale_lut: object      # uint8 [E,P,16]
    weight_global: object  # float32 [E,P]
    rows: int
    window_bits: int
    table_index: object = None  # int32 [E] when bank rows differ from logical experts

    @property
    def scale_shift(self):
        return scale_shift(self.seeds.size(3), self.scale_plane)

    @property
    def half(self):
        return 16 << self.scale_shift

    def __post_init__(self):
        import torch

        # Inference tensors can change without a version bump. Own a tracked
        # index plane before caching its bounds, including for direct construction.
        for name in ("expert_offsets", "rate_offsets", "kperm", "table_index"):
            plane = getattr(self, name)
            # Cloning can erase a bad stride or a lazy sign before the ABI check.
            if plane is not None and plane.is_inference() and plane.is_contiguous() and not plane.is_neg():
                with torch.inference_mode(False):
                    object.__setattr__(self, name, plane.clone())

    def planes(self):
        core = (self.words, self.seeds, self.kperm, self.rate_offsets, self.expert_offsets,
                self.tables, self.scale_plane, self.scale_lut, self.weight_global)
        return core if self.table_index is None else (*core, self.table_index)

    @classmethod
    def from_planes(cls, planes, rows, window_bits):
        if len(planes) not in (9, 10):
            raise GrammarError("A4Fragment needs nine planes and an optional table_index")
        return cls(*planes[:9], rows, window_bits, *planes[9:])

    def tile_count(self):
        t = _geometry(self.rows, self.window_bits)
        if self.seeds.ndim != 5 or self.seeds.size(1) not in (1, t) or self.seeds.size(4) != 16:
            raise GrammarError(f"seeds need [E, 1 or {t}, P, G, 16]")
        e, _, p, g, _ = self.seeds.shape
        if self.scale_plane.shape != (e, t, p, g >> self.scale_shift, 32):
            raise GrammarError("scale_plane needs [E, T, P, cols/half, 32]")
        return t

    def to(self, device):
        """Move each plane independently. For shared destination tables, pass device and tables to repack."""
        import torch

        with torch.inference_mode(False):
            planes = [t.to(device) for t in self.planes()]
        moved = A4Fragment.from_planes(planes, self.rows, self.window_bits)
        if moved.tables.is_cuda and self.tables.device.type == "cpu":
            _remember_identity(moved.tables, _table_state(moved.tables, self.window_bits),
                               _is_identity_table(self.tables, self.window_bits))
        else:
            _is_identity_table(moved.tables, self.window_bits, prepare=True)
        return moved

    def tile_rows(self, tiles):
        """Select complete tiles. A prefix can still read history from its own words."""
        import torch

        index = torch.as_tensor(tiles, dtype=torch.long, device="cpu")
        t, p = self.tile_count(), self.seeds.shape[2]
        if index.ndim != 1 or not len(index) or (index < 0).any() or (index >= t).any():
            raise GrammarError(f"tiles need indices in 0..{t - 1}")
        seeds = self.seeds
        restore = seeds.size(1) < t and index.tolist() != list(range(len(index)))
        if seeds.size(1) == t:
            seeds = seeds[:, index]
        elif restore:
            seeds = seeds.expand(-1, len(index), -1, -1, -1).clone()
            nonzero = index.nonzero().flatten()
            prev = (index[nonzero] - 1).to(self.words.device)
        words = []
        chunks = (self.words,) if len(seeds) == 1 else self.words.split(self.expert_offsets.diff().tolist())
        for i, chunk in enumerate(chunks):
            lines = chunk.view(t, p, -1, 16)
            words.append(lines[index].flatten())
            if restore:
                last = self.rate_offsets[i, 1:].long() - 1
                history = lines[prev[:, None], :, last].transpose(1, 2)
                seeds[i, nonzero] = (history & ((1 << self.window_bits) - 1)).short()
        return A4Fragment(words[0] if len(words) == 1 else torch.cat(words), seeds, self.kperm, self.rate_offsets,
                          self.expert_offsets // t * len(index), self.tables, self.scale_plane[:, index],
                          self.scale_lut, self.weight_global, 64 * len(index), self.window_bits, self.table_index)


def prepared_bytes(*wires):
    """Count each underlying storage once across all supplied stacks."""
    storages = { (t.device, t.untyped_storage().data_ptr()): t.untyped_storage().nbytes()
                 for wire in wires for t in wire.planes() }
    return sum(storages.values())


def _physical_tables(stack, tables, device, table_experts, tables_per_expert, table_index):
    import torch
    from .rdna_fragment_wire import table_view

    e, p = len(stack), len(stack[0])
    slots = None
    if table_index is not None:
        if isinstance(table_index, torch.Tensor):
            if (table_index.dtype != torch.int32 or table_index.shape != (e,)
                    or not table_index.is_contiguous() or table_index.is_neg()):
                raise GrammarError("table_index needs contiguous int32 [E]")
            table_index = table_index.tolist()
        slots = tuple(_integer(i, "table_index") for i in table_index)
        if len(slots) != e or min(slots) < 0 or max(slots) >= e:
            raise GrammarError("table_index needs one valid bank row per expert")
        if tables is None and table_experts is None:
            table_experts = max(slots) + 1
    if tables is not None:
        if tables.device != device:
            raise GrammarError(f"shared tables must already be on device {device}")
        if tables.is_neg():
            raise GrammarError("shared tables must not be a negative view")
        count = tables.shape[0] if slots is not None and tables.ndim == 3 else e
        tables = table_view(tables, count, p, stack[0][0].window_bits)
        if tables.untyped_storage().nbytes() != tables.nbytes:
            raise GrammarError("shared tables must occupy their full backing allocation")
    et, pt = _table_axes(e, p, table_experts, tables_per_expert,
                         None if tables is None else tables.shape[:2], indexed=slots is not None)
    if slots is not None and max(slots) >= et:
        raise GrammarError("table_index exceeds the physical bank")
    rows = [None] * et
    for i, expert in enumerate(stack):
        slot = i % et if slots is None else slots[i]
        if pt == 1 and p == 2 and not _same_table(expert[0].codes, expert[1].codes):
            raise GrammarError("tables_per_expert cannot share different WindowLutUnit.codes")
        row = [u.codes for u in expert[:pt]]
        if tables is not None:
            if any(not _same_table(tables[slot, j], t) for j, t in enumerate(row)):
                raise GrammarError("shared tables differ from WindowLutUnit.codes")
        elif rows[slot] is None:
            rows[slot] = row
        elif any(not _same_table(a, b) for a, b in zip(row, rows[slot])):
            raise GrammarError("table_experts or table_index cannot share different WindowLutUnit.codes")
    with torch.inference_mode(False):
        if tables is None:
            if None in rows:
                raise GrammarError("table_index leaves an unfilled bank row")
            source = "cpu" if all(t.device.type == "cpu" for row in rows for t in row) else device
            tables = torch.stack([torch.stack([t.to(source) for t in row]) for row in rows])
        index = None if slots is None else torch.tensor(slots, dtype=torch.int32, device="cpu")
    return tables, index


def _pack_unit(u, groups, order, dest, seeds, scale):
    import torch
    from .kernel_window_gemv import WORD_LAYOUT_LEGACY, WORD_LAYOUT_PIECE_MAJOR

    rep, n, k = u.rep, u.rows, u.cols
    t, sg = scale.shape[:2]
    source_tiles = (n + 1023) // 1024
    if (rep.rows != n // 2 or rep.cols != k or rep.n_tiles != source_tiles
            or rep.words.dtype != torch.int32 or rep.words.numel() != source_tiles * rep.tile_words):
        raise GrammarError("inconsistent Repacked words or dimensions")
    perm = rep.perm.cpu()
    if perm.dtype not in (torch.int32, torch.int64) or sorted(perm.tolist()) != list(range(k)):
        raise GrammarError("Repacked perm must cover each original column once")
    base = torch.empty(k, dtype=torch.long)
    cursor = count = 0
    for r, start, width, word in rep.runs.tolist():
        if start != count or width < 1 or start + width > k or word != cursor or not 1 <= r <= 8:
            raise GrammarError("invalid Repacked rate run")
        original = perm[start:start + width].long()
        if any(groups[c // 16] != r for c in original.tolist()):
            raise GrammarError("Repacked run rate disagrees with original column rates")
        base[original] = cursor + torch.arange(width) * (16 * r)
        count += width
        cursor += width * 16 * r
    if count != k or cursor != rep.tile_words:
        raise GrammarError("Repacked runs do not cover the words and columns")
    raw = rep.words.cpu().reshape(source_tiles, cursor)
    if rep.word_layout == WORD_LAYOUT_PIECE_MAJOR and len(rep.runs) == 1:
        raw = raw.reshape(source_tiles, 8, k, -1).transpose(1, 2).reshape(source_tiles, -1)
    elif rep.word_layout != WORD_LAYOUT_LEGACY:
        raise GrammarError(f"unsupported Repacked word_layout {rep.word_layout!r}")
    if u.initial_state is None:
        if u.row_offset != 0:
            raise GrammarError("initial_state is required for a nonzero row_offset")
        state = torch.zeros(k, dtype=torch.int32)
    else:
        state = u.initial_state.cpu()
    if (state.shape != (k,) or state.dtype not in (torch.int16, torch.int32, torch.int64)
            or torch.any((state < 0) | (state >= 1 << u.window_bits))):
        raise GrammarError("initial_state needs one valid window state per original column")
    if u.scale_plane.dtype != torch.uint8 or u.scale_plane.shape != (sg * (n // 2),):
        raise GrammarError("scale_plane needs one nibble per row and K group")
    packed = u.scale_plane.cpu().reshape(sg, n // 2)
    scale.transpose(0, 1).copy_(torch.nn.functional.pad(packed, (0, t * 32 - n // 2)).reshape(sg, t, 32))
    offset = slot = 0
    for rate, run in groupby(order, key=groups.__getitem__):
        ids = list(run)
        cols = (torch.tensor(ids)[:, None] * 16 + torch.arange(16)).flatten()
        # Each source column holds sixteen 32-pair tiles with exactly R dwords each.
        words = raw[:, base[cols, None] + torch.arange(16 * rate)].reshape(source_tiles, len(ids), 16, 16, rate)
        tile = words.permute(0, 3, 1, 2, 4).reshape(-1, len(ids), 16, rate)[:t]
        size = 16 * rate * len(ids)
        dest[:, offset:offset + size] = tile.transpose(-1, -2).reshape(t, size)
        seeds[0, slot:slot + len(ids)] = state[cols].reshape(-1, 16)
        offset += size
        slot += len(ids)


def repack_a4_stack(units, *, tables=None, device=None, table_experts=None, tables_per_expert=None, table_index=None):
    """Pack one table per expert and projection unless counts or a shared bank specify the axes."""
    import torch

    stack = [tuple(row) for row in units]
    if not stack or len(stack[0]) not in (1, 2):
        raise GrammarError("expected one or two projections per expert")
    first = stack[0][0]
    n, k, l = first.rows, first.cols, first.window_bits
    t, p, e = _geometry(n, l), len(stack[0]), len(stack)
    device = first.codes.device if device is None else torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    sg = scale_groups(k, first.half)
    schedules = []
    for expert in stack:
        if len(expert) != p:
            raise GrammarError("expert projection counts differ")
        for u in expert:
            if u.arity != 2 or _integer(u.half, "half") != first.half:
                raise GrammarError("E2M1 requires arity=2 and the same half for all experts and projections")
            if (u.rows, u.cols, u.window_bits) != (n, k, l) or len(u.rep.rates) != k:
                raise GrammarError("inconsistent rows, cols, rates or window_bits")
            if u.codes.dtype != torch.uint8 or u.codes.shape != (1 << l,):
                raise GrammarError("codes must be one byte per window state")
            if u.codes.is_neg():
                raise GrammarError("codes must not be a negative view")
            if (u.scale_lut.dtype != torch.uint8 or u.scale_lut.shape != (16,)
                    or bool((u.scale_lut > 126).any())):
                raise GrammarError("scale_lut needs 16 finite UE4M3 bytes")
            _positive_fp32(u.global_scale, "global_scale")
            if tuple(u.rep.rates) != tuple(expert[0].rep.rates):
                raise GrammarError("the projections of an expert need the same rates")
        schedules.append(_groups(expert[0].rep.rates))
    tables, index = _physical_tables(stack, tables, device, table_experts, tables_per_expert, table_index)
    g = k // 16
    with torch.device("cpu"):
        rates = torch.tensor(schedules, dtype=torch.int32)
        perm = rates.argsort(dim=1, stable=True)
        prefixes = torch.nn.functional.pad(rates.gather(1, perm).cumsum(1, dtype=torch.int32), (1, 0))
        offsets = torch.nn.functional.pad((prefixes[:, -1].long() * (t * p * 16)).cumsum(0), (1, 0))
        words = torch.empty(int(offsets[-1]), dtype=torch.int32)
        seeds = torch.empty((e, 1, p, g, 16), dtype=torch.int16)
        plane = torch.empty((e, t, p, sg, 32), dtype=torch.uint8)
        for i, expert in enumerate(stack):
            dst = words[offsets[i]:offsets[i + 1]].reshape(t, p, -1)
            for j, unit in enumerate(expert):
                _pack_unit(unit, schedules[i], perm[i].tolist(), dst[:, j], seeds[i, :, j], plane[i, :, j])
        lut = torch.stack([torch.stack([u.scale_lut.cpu() for u in row]) for row in stack])
        globals_ = torch.tensor([[u.global_scale for u in row] for row in stack], dtype=torch.float32)
    return A4Fragment(words, seeds, perm.int(), prefixes, offsets, tables,
                      plane, lut, globals_, n, l, index).to(device)


def repack_a4_unit(unit, **kwargs):
    return repack_a4_stack([(unit,)], **kwargs)


def decode_a4_fragment(wire):
    """Replay resident words on CPU. Return E2M1 nibbles [E,P,N,K] in original order."""
    import torch

    if wire.words.device.type != "cpu":
        raise GrammarError("reference decoder requires CPU weights")
    t = wire.tile_count()
    e, seed_tiles, p, g = wire.seeds.shape[:4]
    mask = (1 << wire.window_bits) - 1
    result = torch.empty(e, p, wire.rows, g * 16, dtype=torch.uint8)
    for i in range(e):
        flat = wire.words[wire.expert_offsets[i]:wire.expert_offsets[i+1]].reshape(t, p, -1)
        bank = i % len(wire.tables) if wire.table_index is None else int(wire.table_index[i])
        if not 0 <= bank < len(wire.tables):
            raise GrammarError("table_index exceeds the physical bank")
        table = wire.tables[bank]
        for slot, original in enumerate(wire.kperm[i].tolist()):
            lo, hi = wire.rate_offsets[i, slot:slot+2].tolist()
            r = hi - lo
            raw = flat[..., lo*16:hi*16].reshape(t, p, r, 16)
            words = raw.transpose(-1, -2)
            bits = ((words.long()[..., None] >> torch.arange(31, -1, -1)) & 1).reshape(t, p, 16, 32, r)
            codes = (bits << torch.arange(r-1, -1, -1)).sum(-1)
            state = wire.seeds[i, :, :, slot].long()
            if seed_tiles < t:
                state = torch.cat((state, raw[:-1, :, -1].long() & mask))
            for pair in range(32):
                state = ((state << r) | codes[..., pair]) & mask
                vals = table[torch.arange(p)[None, :, None] % len(table), state]
                for parity in (0, 1):
                    rows = result[i, :, 2*pair+parity::64, original*16:original*16+16]
                    nib = vals >> 4 if parity == 0 else vals & 15
                    rows.copy_(nib.transpose(0, 1)[:, :rows.size(1)])
    return result
