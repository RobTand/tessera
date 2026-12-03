"""Standalone Wave32 BF16 window projections. Pricing uses the standard library."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import inf
from operator import index
from typing import TYPE_CHECKING

from .errors import GrammarError

if TYPE_CHECKING:
    import torch
    from .rdna_fragment_wire import RDNAFragmentWire


def _count(value, name):
    try:
        if isinstance(value, bool):
            raise TypeError
        return index(value)
    except TypeError:
        raise GrammarError(f"{name} must be an integer") from None


def _size(window_bits):
    if _count(window_bits, "window_bits") not in range(10, 15):
        raise GrammarError("window_bits must be in 10..14")
    return 1 << int(window_bits)


def _rates(rates):
    # Lists, NumPy arrays and tensor schedules all expose the same integer values.
    if hasattr(rates, "tolist"):
        rates = rates.tolist()
    try:
        rows = list(rates)
        if rows and not hasattr(rows[0], "__iter__"):
            rows = [rows]
        rows = [tuple(_count(r, "rate") for r in schedule) for schedule in rows]
    except TypeError:
        raise GrammarError("rates require one schedule per expert") from None
    if not rows or not rows[0] or len(rows[0]) % 16 or any(len(r) != len(rows[0]) for r in rows):
        raise GrammarError("rates need one entry per column in complete 16-column groups")
    for r in rows:
        if any(not 1 <= rate <= 8 or rate != r[i//16*16] for i, rate in enumerate(r)):
            raise GrammarError("rates must be integers in 1..8 and agree within each 16-column group")
    return [r[::16] for r in rows]


def _same_words(a, b):
    if isinstance(a, bytes) and isinstance(b, bytes):
        return a == b
    import torch
    from .rdna_quant import _resolve_neg
    return torch.equal(_resolve_neg(a).view(torch.int16), _resolve_neg(b).to(a.device).view(torch.int16))


def physical_table_counts(tables):
    """Smallest (Et, Pt) for a rectangle of BF16 tables given as byte strings or tensors."""
    if not tables or len(tables[0]) not in (1, 2) or any(len(row) != len(tables[0]) for row in tables):
        raise GrammarError("provide one table or a gate/up table pair per expert")
    first = tables[0]
    et = 1 if all(_same_words(t, ref) for row in tables[1:] for t, ref in zip(row, first)) else len(tables)
    pt = 1 if all(_same_words(t, row[0]) for row in tables[:et] for t in row[1:]) else len(first)
    return et, pt


def _table_axes(e, p, table_experts, tables_per_expert):
    et = e if table_experts is None else _count(table_experts, "table_experts")
    pt = p if tables_per_expert is None else _count(tables_per_expert, "tables_per_expert")
    if et not in (0, 1, e):
        raise GrammarError("table_experts must be 0, 1 or the expert count")
    if pt not in (1, p):
        raise GrammarError("tables_per_expert must be 1 or the projection count")
    return et, pt


def resident_bytes(rows, rates, *, projection_group, window_bits, experts=None,
                   table_experts=None, tables_per_expert=None):
    """Price the five fragment planes, physical BF16 tables and FP32 row scales.

    Use table_experts=0 when another projection stack already owns the tables.
    Omitted counts price E by P physical tables. A single schedule can describe all experts.
    """
    groups = _rates(rates)
    n = _count(rows, "rows")
    e = len(groups) if experts is None else _count(experts, "experts")
    p = {"gate_up": 2, "down": 1}.get(projection_group)
    if p is None:
        raise GrammarError("projection_group must be gate_up or down")
    if n <= 0 or e <= 0 or len(groups) not in (1, e):
        raise GrammarError("invalid rows or expert schedules")
    et, pt = _table_axes(e, p, table_experts, tables_per_expert)
    tiles, g = (n + 63) // 64, len(groups[0])
    total = sum(map(sum, groups)) * (e // len(groups))
    return (128*tiles*p*(total + e*g) + 4*e*(2*g+1) + 8*(e+1)
            + 2*et*pt*_size(window_bits) + 4*e*p*n)


@dataclass(frozen=True)
class BF16Stack:
    wire: RDNAFragmentWire
    tables: torch.Tensor  # BF16 [physical experts, physical projections, 2**L]
    scales: torch.Tensor  # FP32 [experts, projections, rows]

    def named_tensors(self):
        for name, plane in zip(("words", "seeds", "kperm", "rate_offsets", "expert_offsets"), self.wire.planes()):
            yield name, plane
        yield "tables", self.tables
        yield "scales", self.scales


def prepared_bytes(*stacks):
    """Count each retained backing allocation once, including tables shared across stacks."""
    from .serving.residency import resident_storage_bytes

    return resident_storage_bytes(entry for stack in stacks for entry in stack.named_tensors())


def _pack_tables(experts, device, shared, table_experts, tables_per_expert):
    import torch
    from .rdna_quant import _resolve_neg

    tables = [[_resolve_neg(u.table).view(torch.bfloat16) for u in pair] for pair in experts]
    e, p = len(tables), len(tables[0])
    et, pt = _table_axes(e, p, table_experts, tables_per_expert)
    if shared is not None:
        size = tables[0][0].numel()
        if (shared.device != device or shared.ndim != 3 or shared.shape[0] not in (1, e)
                or shared.shape[1] not in (1, p) or shared.shape[2] != size or not shared.is_contiguous()
                or shared.is_neg() or shared.dtype != torch.bfloat16
                or shared.nbytes != shared.untyped_storage().nbytes()):
            raise GrammarError("shared tables require full contiguous BF16 storage [1 or E, 1 or P, 2**L] on the target device")
        if table_experts is not None and et not in (0, shared.shape[0]):
            raise GrammarError("table_experts disagrees with the shared bank")
        if tables_per_expert is not None and pt != shared.shape[1]:
            raise GrammarError("tables_per_expert disagrees with the shared bank")
        for i, pair in enumerate(tables):
            for j, source in enumerate(pair):
                target = shared[i % shared.shape[0], j % shared.shape[1]]
                if not _same_words(target, source):
                    raise GrammarError("shared table words differ from the source unit")
        return shared
    if et == 0:
        raise GrammarError("table_experts=0 requires a shared bank on the target device")
    if (et, pt) != (e, p):
        min_et, min_pt = physical_table_counts(tables)
        if et < min_et:
            raise GrammarError("table_experts=1 requires identical table words across experts")
        if pt < min_pt:
            raise GrammarError("tables_per_expert=1 requires identical table words across projections")
    return torch.stack([t.to(device) for pair in tables[:et] for t in pair[:pt]]).view(et, pt, -1)


def repack_bf16_stack(experts, *, device=None, tables=None, table_experts=None, tables_per_expert=None):
    """Pack E by P tables by default. Explicit shared axes require identical BF16 words."""
    import torch
    from .kernel_window_gemv import unpack_tile_words
    from .rdna_fragment_wire import repack_codes

    pairs = [tuple(item) if isinstance(item, (tuple, list)) else (item,) for item in experts]
    if not pairs or len(pairs[0]) not in (1, 2) or any(len(pair) != len(pairs[0]) for pair in pairs):
        raise GrammarError("provide one projection or a gate/up pair for each expert")
    first = pairs[0][0]
    n, k, window = first.rows, first.cols, first.window_bits
    size = _size(window)
    device = first.rep.words.device if device is None else torch.device(device)
    schedules = []
    for pair in pairs:
        schedule = tuple(pair[0].rep.rates)
        _rates(schedule)
        if n <= 0 or len(schedule) != k:
            raise GrammarError("invalid rows or column rates")
        schedules.append(schedule)
        for u in pair:
            if u.family != "value" or getattr(u, "arity", 1) != 1:
                raise GrammarError("BF16 requires family value and arity 1")
            if (u.rows, u.cols, u.window_bits) != (n, k, window) or tuple(u.rep.rates) != schedule:
                raise GrammarError("rows, columns and window_bits must match, with matching rates per pair")
            if (u.scale.shape != (n,) or u.scale.dtype != torch.float32 or not u.scale.is_contiguous()
                    or u.scale.device != u.rep.words.device):
                raise GrammarError("scale must be contiguous FP32 [rows] on the BODY device")
            if (u.table.shape != (size,) or u.table.dtype not in (torch.bfloat16, torch.uint16)
                    or not u.table.is_contiguous() or u.table.device != u.rep.words.device):
                raise GrammarError("table must be contiguous BF16 or uint16 [2**window_bits] on the BODY device")
            if u.row_offset and u.initial_state is None:
                raise GrammarError("a row cut requires initial_state")
    codes = torch.stack([torch.stack([unpack_tile_words(u.rep).to(device="cpu", dtype=torch.uint8)
                                      for u in pair]) for pair in pairs])
    starts = torch.stack([torch.stack([u.initial_state.cpu() if u.initial_state is not None
                                       else torch.zeros(k, dtype=torch.int32) for u in pair]) for pair in pairs])
    wire = repack_codes(codes, schedules, projection_group="down" if len(pairs[0]) == 1 else "gate_up",
                        window_bits=window, start_state=starts)
    scales = torch.stack([u.scale.to(device) for pair in pairs for u in pair]).view(len(pairs), -1, n)
    return BF16Stack(wire.to(device), _pack_tables(pairs, scales.device, tables, table_experts, tables_per_expert), scales)


def repack_bf16_unit(unit, *, device=None, tables=None, table_experts=None, tables_per_expert=None):
    return repack_bf16_stack([unit], device=device, tables=tables,
                             table_experts=table_experts, tables_per_expert=tables_per_expert)


def _extension(x):
    from . import rdna_quant

    return rdna_quant._extension(
        x, ("rdna_regdirect_bf16.cu", "rdna_regdirect_bf16.cuh", "rdna_regdirect_common.cuh"), ("-ffp-contract=off",))


def _weight_shape(weight):
    import torch

    w, tab, scale = weight.wire, weight.tables, weight.scales
    if w.seeds.ndim != 6 or w.rows <= 0:
        raise GrammarError("invalid fragment seed shape or row count")
    e, tiles, p, g, waves, cols = w.seeds.shape
    if e < 1 or p not in (1, 2) or g < 1 or (tiles, waves, cols) != ((w.rows+63)//64, 4, 16):
        raise GrammarError("invalid fragment seeds shape")
    for name, shape, dtype in (("words", (w.words.numel(),), torch.int32), ("seeds", w.seeds.shape, torch.int16),
                               ("kperm", (e, g), torch.int32), ("rate_offsets", (e, g+1), torch.int32),
                               ("expert_offsets", (e+1,), torch.int64)):
        t = getattr(w, name)
        if t.shape != shape or t.dtype != dtype or t.device != w.words.device or not t.is_contiguous():
            raise GrammarError(f"{name} requires contiguous {dtype} {tuple(shape)} on the BODY device")
    if (tab.ndim != 3 or tab.shape[0] not in (1, e) or tab.shape[1] not in (1, p)
            or tab.shape[2] != _size(w.window_bits) or tab.device != w.words.device
            or tab.dtype != torch.bfloat16 or not tab.is_contiguous()):
        raise GrammarError("invalid BF16 table shape, dtype or device")
    if (scale.shape != (e, p, w.rows) or scale.device != w.words.device
            or scale.dtype != torch.float32 or not scale.is_contiguous()):
        raise GrammarError("scale must be contiguous FP32 [experts, projections, rows] on the BODY device")
    return e, p, g


def dump(weight):
    """Return unscaled BF16 table values in original [E,P,N,K] order."""
    import torch
    from .rdna_fragment_wire import decode_rdna_fragment

    from .rdna_quant import _resolve_neg

    w, tab = weight.wire, weight.tables
    e, p, g = _weight_shape(weight)
    if w.words.device.type == "cpu":
        # Replay both bytes through the same Wave32 reference decoder.
        octets = _resolve_neg(tab).view(torch.uint8).reshape(*tab.shape, 2)
        parts = [decode_rdna_fragment(w, octets[..., i].contiguous()) for i in range(2)]
        return torch.stack(parts, -1).view(torch.bfloat16).squeeze(-1)
    ext = _extension(w.words)
    out = tab.new_empty((e, p, w.rows, 16*g))
    ext.run((*w.planes(), _resolve_neg(tab)), (), (), out, w.rows, w.window_bits, 1, 0, inf, 16)
    return out


def _route_index(expert_ids, routing_weights, experts, *, capture):
    import torch
    from .routed_class_dispatch import _item_off, _routing_tables

    # A sentinel bin keeps invalid indices out of the scatter operation.
    ids = expert_ids.masked_fill((expert_ids < 0) | (expert_ids >= experts), experts)
    index = _routing_tables(ids, routing_weights, experts + 1, ids.device, ())
    offsets = index.offsets[:-1]
    counts = offsets.diff()
    valid = offsets[-1] == index.routes
    message = "expert_ids must lie within the expert stack"
    if capture:
        torch._assert_async(valid, message)
        peak = (index.routes + experts - 1) // experts
    else:
        peak = int(torch.where(valid, counts.max(), -1).item())
        if peak < 0:
            raise GrammarError(message)
    if index.routes > 2**31 - 64:
        counts = counts.long()  # Leave room for the ceiling division in _item_off.
    prefixes = {bm: _item_off(counts, bm) for bm in (16, 32, 64) if bm == 16 or peak > bm // 2}
    return replace(index, offsets=offsets, prefixes=prefixes)


def route(expert_ids, routing_weights, experts):
    """Sort routes once and choose block widths for both projections."""
    import torch
    from .rdna_quant import SUPPORTED_RDNA_ARCHS, probed_platform_token

    e = _count(experts, "experts")
    if not 0 < e <= 2**31-1:
        raise GrammarError("experts must fit a positive int32")
    if (expert_ids.ndim != 2 or not expert_ids.shape[1] or expert_ids.numel() > 2**31-1
            or expert_ids.dtype not in (torch.int64, torch.int32)):
        raise GrammarError("expert_ids must be int32 or int64 [tokens, positive top_k] with at most INT32_MAX routes")
    if (routing_weights.dtype != torch.float32 or routing_weights.shape != expert_ids.shape
            or routing_weights.device != expert_ids.device):
        raise GrammarError("routing_weights must be FP32 with the expert_ids shape and device")
    if not expert_ids.is_cuda or not torch.version.hip:
        raise ValueError("route needs a ROCm device")
    if probed_platform_token(expert_ids.device, torch) not in SUPPORTED_RDNA_ARCHS:
        raise ValueError("route needs gfx1151 or gfx1201")
    with torch.cuda.device(expert_ids.device):
        return _route_index(expert_ids, routing_weights, e, capture=torch.cuda.is_current_stream_capturing())


def _project(x, weight, p, routing, mode, limit, mul_weight):
    import torch
    from .native_window_moe import checked_swiglu_limit

    limit = inf if limit == inf else checked_swiglu_limit(limit)
    if limit is None:
        raise GrammarError("swiglu_limit must be positive or +inf")
    w = weight.wire
    e, actual_p, g = _weight_shape(weight)
    scales, tables = weight.scales, weight.tables
    if p != actual_p or w.words.device != x.device:
        raise GrammarError("activation device and projection count must match the prepared stack")
    routes = []
    bm, top = 16, 1
    if routing is None:
        if e != 1 or x.ndim != 2:
            raise GrammarError("dense requires one expert and [M,K] activations")
        count = m = x.shape[0]
    else:
        count, top = routing.routes, routing.top_k
        m = count if mode else routing.tokens
        bm = 64 if p == 1 and 64 in routing.prefixes else 32 if 32 in routing.prefixes else 16
        routes = [routing.offsets, routing.flat_sorted, routing.superblocks(bm)]
        if mul_weight:
            routes.append(routing.rw_sorted)
        if not 0 < top <= 2**31-1 or routing.tokens < 0:
            raise GrammarError("route index requires positive top_k and nonnegative tokens")
        fields = (("offsets", e+1, torch.int32), ("flat_sorted", count, torch.int32),
                  ("superblocks", e+1, torch.int32), ("rw_sorted", count, torch.float32))
        for tensor, (name, length, dtype) in zip(routes, fields):
            if (tensor.shape != (length,) or tensor.dtype != dtype or tensor.device != x.device
                    or not tensor.is_contiguous()):
                raise GrammarError(f"{name} requires contiguous {dtype} [{length}] on the activation device")
    if count > 2**31-1 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.shape != (m, 16*g):
        raise GrammarError("activations must be contiguous BF16 [M,K] with matching rows and columns")
    from .rdna_quant import _resolve_neg
    if routing is not None and mul_weight:
        routes[-1] = _resolve_neg(routes[-1])
    ext = _extension(x)
    out = x.new_empty((count, w.rows))
    ext.run((*w.planes(), _resolve_neg(tables)), (_resolve_neg(x), _resolve_neg(scales)),
            routes, out, w.rows, w.window_bits, top, mode, limit, bm)
    return out


def dense(x, weight):
    return _project(x, weight, 1, None, 0, inf, False)


def dense_gate_up(x, weight, *, limit=inf):
    return _project(x, weight, 2, None, 0, limit, False)


def routed_gate_up(x, weight, routing, *, limit=inf):
    """Read token rows and write sorted SwiGLU rows."""
    return _project(x, weight, 2, routing, 0, limit, False)


def routed_down(x, weight, routing, *, sorted_input=True, mul_weight=True):
    """Read sorted or flat route rows and write flat output slots."""
    return _project(x, weight, 1, routing, 1 if sorted_input else 2, inf, mul_weight)


def token_sum(routed, top_k, *, shared=None):
    import torch

    top_k = _count(top_k, "top_k")
    if (routed.ndim != 2 or routed.dtype != torch.bfloat16 or not routed.is_contiguous()
            or not 0 < top_k <= 2**31-1 or routed.shape[0] % top_k):
        raise GrammarError("token_sum needs contiguous BF16 [tokens * top_k, width] and positive top_k")
    shape = (routed.shape[0] // top_k, routed.shape[1])
    if shared is not None and (shared.shape != shape or shared.dtype != routed.dtype
                               or shared.device != routed.device or not shared.is_contiguous()):
        raise GrammarError("shared must be contiguous BF16 [tokens, width] on the routed device")
    from .rdna_quant import _resolve_neg

    ext = _extension(routed)
    out = routed.new_empty(shape)
    ext.reduce(_resolve_neg(routed), () if shared is None else (_resolve_neg(shared),), out, top_k)
    return out


def token_sum_shared(routed, shared, top_k):
    return token_sum(routed, top_k, shared=shared)
