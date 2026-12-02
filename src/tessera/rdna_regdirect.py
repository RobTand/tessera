"""Standalone TESSERA_E4M3_K1 operations for gfx1151 and gfx1201."""
from math import inf
from operator import index

from .errors import GrammarError
from . import rdna_quant
from .rdna_quant import _window


def _count(value, field):
    try:
        return index(value)
    except TypeError:
        raise GrammarError(f"RDNA {field} must be an integer") from None


def lds_bytes(window_bits, tables_per_expert, *, arch, dump=False):
    """Return the dynamic LDS allocation for one workgroup."""
    tables_per_expert = _count(tables_per_expert, "tables_per_expert")
    if tables_per_expert not in (1, 2):
        raise GrammarError("RDNA LDS needs one or two tables per expert")
    if arch not in rdna_quant.SUPPORTED_RDNA_ARCHS:
        raise GrammarError(f"unsupported RDNA LDS architecture {arch}")
    size = tables_per_expert * _window(window_bits)
    if arch == "gfx1151" and not dump:
        size *= 2
        # Keep the activation table only when four blocks still fit per 64 KiB CU (eight per WGP).
        if size + 512 <= 65536 // 4:
            size += 512
    return size


def resident_bytes(rows, rates, *, projection_group, window_bits, experts=None, table_experts=None, tables_per_expert=None):
    """Price the packed projection stack, including tables and FP32 row scales.

    For E experts, P projections, G groups, and T=ceil(N/64), dwords take
    128*T*P*sum(R[e,g]) bytes. Seeds take 128*T*P*E*G bytes. Permutations and
    rate prefixes take 4*E*(2*G+1) bytes. Expert offsets take 8*(E+1) bytes.
    Add Et*Pt*2**L table bytes and 4*E*P*N scale bytes. Et=1 or Pt=1 shares
    the corresponding table axis. Et=0 charges a table already counted in another layer.
    """
    from .rdna_fragment_wire import _group_rates, _projection_count

    groups = _group_rates(rates)
    rows = _count(rows, "rows")
    e = len(groups) if experts is None else _count(experts, "experts")
    p = _projection_count(projection_group)
    te = e if table_experts is None else _count(table_experts, "table_experts")
    nt = p if tables_per_expert is None else _count(tables_per_expert, "tables_per_expert")
    if rows <= 0 or e <= 0 or len(groups) not in (1, e) or te not in (0, 1, e) or nt not in (1, p):
        raise GrammarError("invalid RDNA rows, expert schedules or physical table counts")
    g, tiles = groups.shape[1], (rows + 63) // 64
    rate_sum = int(groups.sum()) * (e // len(groups))
    return (128 * tiles * p * (rate_sum + e * g) + 4 * e * (2 * g + 1) + 8 * (e + 1)
            + te * nt * _window(window_bits) + 4 * e * p * rows)


def _extension(x):
    return rdna_quant._extension(
        x, ("rdna_regdirect.cu", "rdna_regdirect.cuh", "rdna_regdirect_common.cuh"), ("-ffp-contract=off",))


def _resolve_neg(t):
    if t is None or not t.is_neg():
        return t
    import torch

    if t.dtype == torch.float8_e4m3fn:
        # PyTorch has no FP8 negation op. Flip the sign bit in the physical bytes.
        return t._neg_view().view(torch.uint8).bitwise_xor(0x80).view(t.dtype)
    return t.resolve_neg()


def route(expert_ids, routing_weights, experts):
    """Choose tile widths from the largest live expert once per routing table."""
    from dataclasses import replace
    import torch
    from .routed_class_dispatch import _item_off, _routing_tables

    experts = _count(experts, "experts")
    if experts < 1:
        raise GrammarError("RDNA experts must be positive")
    # Count invalid IDs in a sentinel bin so out-of-range indices never reach
    # counts.scatter_add_ in routed_class_dispatch._routing_tables (which would abort the GPU context).
    # CPU and eager CUDA (>16 routes) raise a named GrammarError; captured and short CUDA
    # routes check the sentinel with _assert_async.
    safe = expert_ids
    if safe.dtype in (torch.int32, torch.int64):
        safe = safe.masked_fill((safe < 0) | (safe >= experts), experts)
    index = _routing_tables(safe, routing_weights, experts + 1, expert_ids.device, ())
    offsets = index.offsets[:-1]
    counts = offsets.diff()
    valid = offsets[-1] == index.routes
    msg = f"RDNA expert_ids must satisfy 0 <= expert_ids < {experts}"
    if expert_ids.is_cuda and (index.routes <= 16 or torch.cuda.is_current_stream_capturing()):
        torch._assert_async(valid, msg)
        # A captured launch must keep the same kernel when later batches change their IDs.
        peak = (index.routes + experts - 1) // experts
    else:
        peak = int(torch.where(valid, counts.max(), -1).item())
        if peak < 0:
            raise GrammarError(msg)
    prefixes = {bm: _item_off(counts, bm) for bm in (8, 16, 32, 64)
                if (peak <= 8 if bm == 8 else bm == 16 or peak > bm // 2)}
    return replace(index, offsets=offsets, prefixes=prefixes)


def _weights(wire, tables):
    from .rdna_fragment_wire import table_view

    e, _, p = wire.seeds.shape[:3]
    return (*wire.planes(), table_view(tables, e, p, wire.window_bits))


def dump(wire, tables):
    """Decode every expert to E4M3FN bytes in original [E,P,N,K] order."""
    import torch

    ext = _extension(wire.words)
    e, _, p, g = wire.seeds.shape[:4]
    out = torch.empty((e, p, wire.rows, 16 * g), device=wire.words.device, dtype=torch.uint8)
    ext.run(_weights(wire, tables), (), (), out, wire.rows, wire.window_bits, 1, 0, inf)
    return out


def _routed_bm(routing, projections, *, paired=False):
    prefixes = getattr(routing, "prefixes", {})
    if paired:
        if 8 in prefixes:
            return 8
        return 32 if projections == 1 and 32 in prefixes else 16
    return 64 if projections == 1 and 64 in prefixes else 32 if 32 in prefixes else 16


def forward(wire, tables, w_scale, x, a_scale, *, routing=None, a_row_mode=None, mul_weight=None, limit=inf,
            x_lo=None, a_scale_lo=None):
    """Compute gate/up (P=2) or down (P=1). Dense calls use E=1 and omit routing.

    Supply contiguous E4M3FN activation bytes and FP32 scales. Gate/up writes sorted routes.
    Down writes flat routes and by default multiplies their sorted route weights.
    Activation row modes 0, 1 and 2 read token, sorted-route and flat-route rows respectively.
    Set x_lo and a_scale_lo together to use two E4M3FN terms for every route.
    Each WMMA subtile uses rows 0 through 7 for x and rows 8 through 15 for x_lo.
    The number of routes per tile is eight times the number of subtiles.
    """
    import torch
    from .native_window_moe import checked_swiglu_limit

    limit = checked_swiglu_limit(None if limit == inf else limit)
    if x.ndim != 2 or x.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise GrammarError("RDNA x needs E4M3FN [rows, K] activations or their uint8 bytes")
    if (x_lo is None) != (a_scale_lo is None):
        raise GrammarError("RDNA x_lo and a_scale_lo must be supplied together")
    if x_lo is not None:
        if (not isinstance(x_lo, torch.Tensor) or x_lo.shape != x.shape or x_lo.dtype != x.dtype
                or x_lo.device != x.device or not x_lo.is_contiguous()):
            raise GrammarError("RDNA x_lo must be contiguous and match the shape, dtype and device of x")
        if (not isinstance(a_scale_lo, torch.Tensor) or not isinstance(a_scale, torch.Tensor)
                or a_scale_lo.shape != a_scale.shape or a_scale.shape not in ((x.shape[0],), (x.shape[0], 1))
                or a_scale_lo.dtype != torch.float32 or a_scale.dtype != torch.float32
                or a_scale_lo.device != x.device or a_scale.device != x.device
                or not a_scale_lo.is_contiguous() or not a_scale.is_contiguous()):
            raise GrammarError("RDNA a_scale_lo must match a_scale with FP32 [rows] or [rows, 1] on x.device and be contiguous")
    for name, scale in (("a_scale", a_scale), ("w_scale", w_scale)):
        if not isinstance(scale, torch.Tensor) or scale.dtype != torch.float32:
            raise GrammarError(f"RDNA {name} needs float32")
    weights = _weights(wire, tables)
    p = wire.seeds.shape[2]
    bm = 16
    if routing is None:
        routes, top, route_index = x.shape[0], 1, []
    else:
        routes, top = routing.routes, routing.top_k
        bm = _routed_bm(routing, p, paired=x_lo is not None)
        route_index = [routing.offsets, routing.flat_sorted, routing.superblocks(bm)]
    if a_row_mode is None:
        a_row_mode = int(routing is not None and p == 1)
    if mul_weight is None:
        mul_weight = routing is not None and p == 1
    if mul_weight:
        if routing is None or p != 1:
            raise GrammarError("route weights require routed down")
        route_index.append(_resolve_neg(routing.rw_sorted))
    if x.dtype == torch.float8_e4m3fn:
        x, x_lo = _resolve_neg(x), _resolve_neg(x_lo)
    residual = () if x_lo is None else (x_lo.view(torch.uint8), _resolve_neg(a_scale_lo))
    ext = _extension(x)
    out = torch.empty((routes, wire.rows), device=x.device, dtype=torch.bfloat16)
    ext.run(weights, (x.view(torch.uint8), _resolve_neg(a_scale), _resolve_neg(w_scale), *residual), route_index, out,
            wire.rows, wire.window_bits, top, a_row_mode, inf if limit is None else limit, bm)
    return out


def token_sum(routed, top_k, *, shared=None):
    """Sum flat BF16 routes in top-k order. Round the routed sum before a shared BF16 add."""
    import torch

    if routed.ndim != 2 or top_k < 1 or routed.shape[0] % top_k:
        raise GrammarError("routed needs [tokens * top_k, width] and a positive top_k")
    if routed.dtype != torch.bfloat16:
        raise GrammarError("RDNA routed needs bfloat16")
    if shared is not None and shared.dtype != torch.bfloat16:
        raise GrammarError("RDNA shared needs bfloat16")
    ext = _extension(routed)
    out = routed.new_empty((routed.shape[0] // top_k, routed.shape[1]))
    ext.reduce(_resolve_neg(routed), () if shared is None else (_resolve_neg(shared),), out, top_k)
    return out


def token_sum_shared(routed, shared, top_k):
    return token_sum(routed, top_k, shared=shared)
