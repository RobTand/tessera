"""Standalone TESSERA_E4M3_K1 operations for gfx1151 and gfx1201."""
from dataclasses import dataclass
from math import inf
from operator import index

from .errors import GrammarError
from .rdna_index_check import check_rdna_indices
from .table_plan import physical_table_counts as _physical_table_counts
from . import rdna_quant
from .lazy_neg import resolve_neg_float as _resolve_neg
from .rdna_quant import _window


def _count(value, field):
    try:
        if isinstance(value, bool):
            raise TypeError
        return index(value)
    except TypeError:
        raise GrammarError(f"RDNA {field} must be an integer") from None


@dataclass(frozen=True)
class E4M3Stack:
    wire: object    # RDNAFragmentWire
    tables: object  # uint8 [physical experts, physical projections, 2**L]
    scales: object  # FP32 [experts, projections, rows]

    def named_tensors(self):
        for name, plane in zip(("words", "seeds", "kperm", "rate_offsets", "expert_offsets"), self.wire.planes()):
            yield name, plane
        yield "tables", self.tables
        yield "scales", self.scales


def prepared_bytes(*stacks):
    """Count each retained backing allocation once, including tables shared across stacks."""
    from .serving.residency import resident_storage_bytes

    return resident_storage_bytes(entry for stack in stacks for entry in stack.named_tensors())


def _same_bytes(a, b):
    if isinstance(a, bytes) and isinstance(b, bytes):
        return a == b
    import torch
    return torch.equal(a, b.to(a.device))


def physical_table_counts(tables):
    """Smallest (Et, Pt) for a rectangle of E4M3 byte tables."""
    return _physical_table_counts(tables, equal=_same_bytes)


def _table_axes(e, p, table_experts, tables_per_expert):
    et = e if table_experts is None else _count(table_experts, "table_experts")
    pt = p if tables_per_expert is None else _count(tables_per_expert, "tables_per_expert")
    if et not in (0, 1, e):
        raise GrammarError("table_experts must be 0, 1 or the expert count")
    if pt not in (1, p):
        raise GrammarError("tables_per_expert must be 1 or the projection count")
    return et, pt


def served_table(unit):
    """The E4M3 bytes ``native[codes_of_state]`` a unit's launch reads, one per window state."""
    import torch

    size = _window(unit.window_bits)
    codes = getattr(unit, "codes_of_state", None)
    native = getattr(unit, "native", None)
    if (not isinstance(codes, torch.Tensor) or codes.shape != (size,) or codes.dtype != torch.uint8
            or not codes.is_contiguous() or codes.device != unit.rep.words.device):
        raise GrammarError("codes_of_state must be contiguous uint8 [2**window_bits] on the BODY device")
    if (not isinstance(native, torch.Tensor) or native.shape != (256,) or native.dtype != torch.uint8
            or not native.is_contiguous() or native.device != unit.rep.words.device):
        raise GrammarError("native must be contiguous uint8 [256] on the BODY device")
    return native[codes.long()].contiguous()


def _pack_e4m3_tables(tables, device, shared, table_experts, tables_per_expert):
    import torch

    e, p = len(tables), len(tables[0])
    et, pt = _table_axes(e, p, table_experts, tables_per_expert)
    if shared is not None:
        size = tables[0][0].numel()
        if (shared.device != device or shared.ndim != 3 or shared.shape[0] not in (1, e)
                or shared.shape[1] not in (1, p) or shared.shape[2] != size or not shared.is_contiguous()
                or shared.dtype != torch.uint8 or shared.nbytes != shared.untyped_storage().nbytes()):
            raise GrammarError("shared tables require full contiguous uint8 storage [1 or E, 1 or P, 2**L] on the target device")
        if table_experts is not None and et not in (0, shared.shape[0]):
            raise GrammarError("table_experts disagrees with the shared bank")
        if tables_per_expert is not None and pt != shared.shape[1]:
            raise GrammarError("tables_per_expert disagrees with the shared bank")
        for i, pair in enumerate(tables):
            for j, source in enumerate(pair):
                target = shared[i % shared.shape[0], j % shared.shape[1]]
                if not _same_bytes(target, source):
                    raise GrammarError("shared table bytes differ from the source unit")
        return shared
    if et == 0:
        raise GrammarError("table_experts=0 requires a shared bank on the target device")
    if (et, pt) != (e, p):
        min_et, min_pt = physical_table_counts(tables)
        if et < min_et:
            raise GrammarError("table_experts=1 requires identical table bytes across experts")
        if pt < min_pt:
            raise GrammarError("tables_per_expert=1 requires identical table bytes across projections")
    return torch.stack([t.to(device) for pair in tables[:et] for t in pair[:pt]]).view(et, pt, -1)


def repack_e4m3_stack(experts, *, device=None, tables=None, table_experts=None, tables_per_expert=None):
    """Pack E by P E4M3 WindowGemvUnits into resident Wave32 fragment planes."""
    import torch
    from .kernel_window_gemv import unpack_tile_words
    from .rdna_fragment_wire import _group_rates, repack_codes

    pairs = [tuple(item) if isinstance(item, (tuple, list)) else (item,) for item in experts]
    if not pairs or len(pairs[0]) not in (1, 2) or any(len(pair) != len(pairs[0]) for pair in pairs):
        raise GrammarError("provide one projection or a gate/up pair for each expert")
    first = pairs[0][0]
    n, k, window = first.rows, first.cols, first.window_bits
    size = _window(window)
    device = first.rep.words.device if device is None else torch.device(device)
    schedules = []
    byte_tables = []
    for pair in pairs:
        schedule = tuple(pair[0].rep.rates)
        _group_rates(schedule, k)
        if n <= 0 or len(schedule) != k:
            raise GrammarError("invalid rows or column rates")
        schedules.append(schedule)
        row_tables = []
        for u in pair:
            if u.family != "e4m3" or getattr(u, "arity", 1) != 1:
                raise GrammarError("E4M3 requires family e4m3 and arity 1")
            if (u.rows, u.cols, u.window_bits) != (n, k, window) or tuple(u.rep.rates) != schedule:
                raise GrammarError("rows, columns and window_bits must match, with matching rates per pair")
            if (u.scale.shape != (n,) or u.scale.dtype != torch.float32 or not u.scale.is_contiguous()
                    or u.scale.device != u.rep.words.device):
                raise GrammarError("scale must be contiguous FP32 [rows] on the BODY device")
            if u.row_offset and u.initial_state is None:
                raise GrammarError("a row cut requires initial_state")
            row_tables.append(served_table(u))
        byte_tables.append(row_tables)
    codes = torch.stack([torch.stack([unpack_tile_words(u.rep, device="cpu", dtype=torch.uint8)
                                      for u in pair]) for pair in pairs])
    starts = torch.stack([torch.stack([u.initial_state.cpu() if u.initial_state is not None
                                       else torch.zeros(k, dtype=torch.int32) for u in pair]) for pair in pairs])
    # Version-tracked index planes let every later forward reuse the bounds check made here.
    with torch.inference_mode(False):
        wire = repack_codes(codes, schedules, projection_group="down" if len(pairs[0]) == 1 else "gate_up",
                            window_bits=window, start_state=starts).to(device)
    scales = torch.stack([u.scale.to(device) for pair in pairs for u in pair]).view(len(pairs), -1, n)
    stack = E4M3Stack(wire, _pack_e4m3_tables(byte_tables, scales.device, tables, table_experts, tables_per_expert), scales)
    _weights(stack.wire, stack.tables)
    return stack


def repack_e4m3_unit(unit, *, device=None, tables=None, table_experts=None, tables_per_expert=None):
    return repack_e4m3_stack([unit], device=device, tables=tables,
                             table_experts=table_experts, tables_per_expert=tables_per_expert)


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


def route(expert_ids, routing_weights, experts, expert_inverse=None):
    """Sort routes once and choose tile widths from the largest live expert."""
    from .routed_class_dispatch import rdna_route

    experts = _count(experts, "experts")
    if experts < 1:
        raise GrammarError("RDNA experts must be positive")
    return rdna_route(expert_ids, routing_weights, experts, (8, 16, 32, 64), _extension, expert_inverse=expert_inverse)


def topk_route(router_logits, **options):
    """Pick each token's top_k experts and sort the routes; see rdna_topk_route for options."""
    from .routed_class_dispatch import rdna_topk_route

    return rdna_topk_route(router_logits, (8, 16, 32, 64), load=_extension, **options)


def _weights(wire, tables):
    from .rdna_fragment_wire import table_view

    if wire.seeds.ndim != 6:
        raise GrammarError("RDNA seeds need [experts, tiles, projections, groups, 4, 16]")
    e, tiles, p, g = wire.seeds.shape[:4]
    if wire.rows <= 0 or tiles != (wire.rows + 63) // 64:
        raise GrammarError(f"RDNA seeds hold {tiles} tiles; rows {wire.rows} need a positive row count in that many tiles")
    check_rdna_indices(wire, experts=e, tiles=tiles, projections=p, groups=g, words_per_slot_rate=32)
    return (*wire.planes(), table_view(tables, e, p, wire.window_bits))


def dump(wire, tables):
    """Decode every expert to E4M3FN bytes in original [E,P,N,K] order."""
    import torch

    ext = _extension(wire.words)
    e, _, p, g = wire.seeds.shape[:4]
    out = torch.empty((e, p, wire.rows, 16 * g), device=wire.words.device, dtype=torch.uint8)
    ext.run(_weights(wire, tables), (), (), out, wire.rows, wire.window_bits, 1, 0, inf)
    return out


def gather(ids, wire, tables, w_scale):
    """Return BF16 rows ``ids`` of a dense one-projection stack, each E4M3FN value times its row scale."""
    import torch
    from .rdna_fragment_wire import decode_rdna_fragment
    from .vocab_gather import gather_rows, validate_gather_indices, validate_window_gather_metadata

    tiles, g = validate_window_gather_metadata(
        ids, *wire.planes(), tables, w_scale, wire.rows, wire.window_bits, table_dtype=torch.uint8,
    )
    w_scale = _resolve_neg(w_scale)
    if wire.words.device.type == "cpu":
        validate_gather_indices(wire.words, wire.kperm, wire.rate_offsets, wire.expert_offsets,
                                tiles, g, words_per_slot_rate=32)

    def native(flat, out):
        _extension(flat).gather((*wire.planes(), tables), w_scale, flat, out, wire.rows, wire.window_bits)

    def reference(tile_list, rows):
        codes = decode_rdna_fragment(wire.tile_rows(tile_list), tables)[0, 0]
        return codes.view(torch.float8_e4m3fn).float() * w_scale[0, 0, rows, None]

    return gather_rows(ids, wire.rows, 16 * g, native, reference)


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
    from .moe_activation import checked_swiglu_limit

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
        x_bytes = x.view(torch.uint8)
        x_lo_bytes = None if x_lo is None else x_lo.view(torch.uint8)
    else:
        x_bytes, x_lo_bytes = x, x_lo
    residual = () if x_lo_bytes is None else (x_lo_bytes, _resolve_neg(a_scale_lo))
    ext = _extension(x)
    out = torch.empty((routes, wire.rows), device=x.device, dtype=torch.bfloat16)
    ext.run(weights, (x_bytes, _resolve_neg(a_scale), _resolve_neg(w_scale), *residual), route_index, out,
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
