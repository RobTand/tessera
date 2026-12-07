"""Standalone folded-FP16 Wave32 projections for quantized E2M1 activations."""
from collections.abc import Mapping
from math import inf
import weakref

from .errors import GrammarError
from .rdna_fragment_wire_a4 import (
    _geometry, _integer, _positive_fp32, decode_a4_fragment, physical_table_counts, prepared_bytes, repack_a4_stack,
    repack_a4_unit, resident_bytes,
)
from .lazy_neg import resolve_neg_float as _resolve_neg
from .tensor_storage import views_overlap

__all__ = ["decode_a4_fragment", "dense", "dense_gate_up", "dense_gate_up_quant", "dump", "gather", "physical_table_counts",
           "prepared_bytes", "repack_a4_stack", "repack_a4_unit", "resident_bytes", "route", "routed_down",
           "routed_down_sum", "routed_gate_up", "routed_gate_up_quant", "token_sum", "token_sum_shared"]


def _overlaps(out, t):
    """Walk the views only when the backing allocations meet: disjoint storage is an O(1) answer."""
    a, b = out.untyped_storage(), t.untyped_storage()
    return (a.data_ptr() < b.data_ptr() + b.nbytes() and b.data_ptr() < a.data_ptr() + a.nbytes()
            and views_overlap(out, t))


def _extension(x):
    from .rdna_quant import _extension as load_rdna_extension
    return load_rdna_extension(
        x, ("rdna_regdirect_a4.cu", "rdna_regdirect_a4.cuh", "rdna_regdirect_common.cuh", "rdna_quant.cuh"),
        ("-ffp-contract=off",))


def _tensor(x, shape, dtype, device, name):
    if x.shape != shape or x.dtype != dtype or x.device != device or not x.is_contiguous():
        raise GrammarError(f"{name} needs contiguous {dtype} {shape} on {device}")


def _resolve_all(tensors):
    return tuple(_resolve_neg(t) for t in tensors)


_CHECKED_INDICES = {}


def _evict_checked(ref, key):
    entry = _CHECKED_INDICES.get(key)
    if entry is not None and entry[0] is ref:
        _CHECKED_INDICES.pop(key, None)


def _check_indices(w, tiles, projections, groups):
    indices = (w.expert_offsets, w.rate_offsets, w.kperm)
    versions = (tiles, projections, w.words.numel(), *(t._version for t in indices))
    if versions == getattr(w, "_checked_indices", None):
        return
    key = id(w.expert_offsets)
    cached = _CHECKED_INDICES.get(key)
    if (cached is not None and cached[0]() is w.expert_offsets
            and cached[1]() is w.rate_offsets and cached[2]() is w.kperm
            and cached[3] == versions):
        object.__setattr__(w, "_checked_indices", versions)
        return
    ends, offsets, permutations = (t.tolist() for t in indices)
    if ends[0] != 0 or ends[-1] != w.words.numel():
        raise GrammarError("expert_offsets must cover the complete words plane")
    original = list(range(groups))
    for i, (prefix, perm) in enumerate(zip(offsets, permutations)):
        rates = [hi - lo for lo, hi in zip(prefix, prefix[1:])]
        if prefix[0] or rates != sorted(rates) or not 1 <= rates[0] <= rates[-1] <= 8:
            raise GrammarError("rate_offsets must start at zero and contain sorted rates in 1..8")
        if ends[i+1] - ends[i] != 16 * tiles * projections * prefix[-1]:
            raise GrammarError("expert_offsets and rate_offsets disagree on the number of words")
        if sorted(perm) != original:
            raise GrammarError("kperm must contain every original K group once")
    object.__setattr__(w, "_checked_indices", versions)
    try:
        ref = weakref.ref(w.expert_offsets, lambda r, k=key: _evict_checked(r, k))
        _CHECKED_INDICES[key] = (ref, weakref.ref(w.rate_offsets), weakref.ref(w.kperm), versions)
    except TypeError:
        pass


def _wire(w):
    import torch

    t = _geometry(w.rows, w.window_bits)
    if w.seeds.ndim != 5 or w.tables.ndim != 3:
        raise GrammarError("invalid seed or code table dimensions")
    e, _, p, g, _ = w.seeds.shape
    te, nt = w.tables.shape[:2]
    if min(e, g) <= 0 or p not in (1, 2) or te not in (1, e) or nt not in (1, p):
        raise GrammarError("invalid expert, group, projection or table dimensions")
    device = w.words.device
    for name, shape, dtype in (
        ("words", (w.words.numel(),), torch.int32), ("seeds", (e, t, p, g, 16), torch.int16),
        ("kperm", (e, g), torch.int32), ("rate_offsets", (e, g+1), torch.int32),
        ("expert_offsets", (e+1,), torch.int64), ("tables", (te, nt, 1 << w.window_bits), torch.uint8),
        ("scale_plane", (e, t, p, g, 32), torch.uint8), ("scale_lut", (e, p, 16), torch.uint8),
        ("weight_global", (e, p), torch.float32),
    ):
        _tensor(getattr(w, name), shape, dtype, device, name)
    if w.words.data_ptr() % 16:
        raise GrammarError("words must be 16-byte aligned")
    _check_indices(w, t, p, g)
    return e, p, g


def route(expert_ids, routing_weights, experts, expert_inverse=None):
    """Sort routes and choose tile widths from the eager peak or the capture shape."""
    from .routed_class_dispatch import rdna_route

    experts = _integer(experts, "experts")
    if experts < 1:
        raise GrammarError("route requires positive experts")
    return rdna_route(expert_ids, routing_weights, experts, (16, 32, 64), _extension, expert_inverse=expert_inverse)


def topk_route(router_logits, **options):
    """Pick each token's top_k experts and sort the routes; see rdna_topk_route for options."""
    from .routed_class_dispatch import rdna_topk_route

    return rdna_topk_route(router_logits, (16, 32, 64), load=_extension, **options)


def dump(wire):
    """Return each E2M1 nibble in original [expert, projection, row, column] order."""
    import torch

    e, p, g = _wire(wire)
    out = wire.words.new_empty((e, p, wire.rows, 16*g), dtype=torch.uint8)
    _extension(wire.words).run(_resolve_all(wire.planes()), (), (), out, wire.rows, wire.window_bits, 1, inf, 1., 0)
    return out


def gather(ids, wire):
    """Return BF16 rows ``ids`` of a dense one-projection stack.

    Each value is E2M1 times (UE4M3 group scale times weight_global), as ``scales_from_lut`` reads
    the scale, rounded once to BF16.
    """
    import torch
    from .alphabet import E2M1_VALUES
    from .vocab_gather import gather_rows, validate_a4_gather_metadata, validate_gather_indices

    tiles, g = validate_a4_gather_metadata(ids, *wire.planes(), wire.rows, wire.window_bits)
    if wire.words.device.type == "cpu":
        validate_gather_indices(wire.words, wire.kperm, wire.rate_offsets, wire.expert_offsets,
                                tiles, g, words_per_slot_rate=16)

    def native(flat, out):
        _extension(flat).gather(_resolve_all(wire.planes()), flat, out, wire.rows, wire.window_bits)

    def reference(tile_list, rows):
        sub = wire.tile_rows(tile_list)
        values = torch.tensor(E2M1_VALUES)[decode_a4_fragment(sub)[0, 0].long()]
        # scale_plane holds one nibble per row pair and sorted slot: even row high.
        local = torch.arange(len(rows))
        nibbles = sub.scale_plane[0, local // 64, 0, :, local % 64 // 2].long()
        nibbles = torch.where((rows % 2 == 0)[:, None], nibbles >> 4, nibbles & 15)
        scale = wire.scale_lut[0, 0].view(torch.float8_e4m3fn).float() * _resolve_neg(wire.weight_global)[0, 0]
        slot = torch.empty(g, dtype=torch.long)
        slot[wire.kperm[0].long()] = torch.arange(g)
        return (values.reshape(len(rows), g, 16) * scale[nibbles][:, slot, None]).reshape(len(rows), -1)

    return gather_rows(ids, wire.rows, 16 * g, native, reference)


def _forward(wire, a_codes, a_scales, projections, routing, input_global, limit, *,
             output_global=None, sum_tokens=False, shared=None, out=None):
    import torch

    gs = _positive_fp32(input_global, "input_global")
    if limit is not None:
        limit = _positive_fp32(limit, "swiglu_limit")
    e, p, g = _wire(wire)
    if p != projections or (routing is None and e != 1):
        raise GrammarError("projection or expert count differs from this operation")
    if output_global is not None and wire.rows % 16:
        raise GrammarError("rows must be a positive multiple of 16 for quantized SwiGLU")
    if a_codes.ndim != 2:
        raise GrammarError("activations need [rows, K/2] packed E2M1 bytes")
    rows, device = a_codes.size(0), wire.words.device
    _tensor(a_codes, (rows, 8*g), torch.uint8, device, "activation codes")
    _tensor(a_scales, (rows, g), torch.float8_e4m3fn if a_scales.dtype == torch.float8_e4m3fn else torch.uint8,
            device, "activation scales")
    top, routes, bm, args = 1, rows, 0, []
    if routing is not None:
        top, routes = routing.top_k, routing.routes
        if top < 1 or rows != (routing.tokens if p == 2 else routes):
            raise GrammarError("activation rows differ from route index")
        widths = (16, 32, 64)
        prefixes = getattr(routing, "prefixes", None)
        supported = widths if p == 1 else widths[:2]
        if isinstance(prefixes, Mapping) and prefixes.keys() <= set(widths):
            bm = next((width for width in reversed(supported) if width in prefixes), 0)
        if not bm or not isinstance(prefixes[bm], torch.Tensor):
            raise GrammarError(f"routing.prefixes needs a tensor for a supported width from {supported}")
        args = [routing.offsets, routing.flat_sorted, prefixes[bm]]
        for a, size, field in zip(args, (e+1, routes, e+1), ("route offsets", "sorted routes", "routing.prefixes")):
            _tensor(a, (size,), torch.int32, device, field)
        if p == 1:
            _tensor(routing.rw_sorted, (routes,), torch.float32, device, "route weights")
            args.append(routing.rw_sorted)
    if sum_tokens and routing is None:
        raise GrammarError("routed_down_sum requires a route index")
    scales = None
    if output_global is not None:
        out = a_codes.new_empty((routes, wire.rows // 2))
        scales = a_codes.new_empty((routes, wire.rows // 16))
    else:
        shape = (routes // top if sum_tokens else routes, wire.rows)
        if shared is not None:
            _tensor(shared, shape, torch.bfloat16, device, "shared")
            shared = _resolve_neg(shared)
        if out is None:
            out = a_codes.new_empty(shape, dtype=torch.bfloat16)
        elif out.shape != shape or out.dtype != torch.bfloat16 or out.device != device or out.stride(-1) != 1:
            raise GrammarError("out must be BF16 [M, rows] with unit column stride on the activation device")
        elif any(_overlaps(out, t) for t in (a_codes, a_scales, *wire.planes())):
            raise GrammarError("out overlaps the activations or a weight plane")
    if a_scales.dtype == torch.float8_e4m3fn:  # only after the overlap check, which reads the caller's own view
        a_scales = _resolve_neg(a_scales).view(torch.uint8)
    _extension(a_codes).run(_resolve_all(wire.planes()), _resolve_all((a_codes, a_scales)), _resolve_all(args),
                            out, wire.rows, wire.window_bits, top, inf if limit is None else limit, gs, bm, scales,
                            1. if output_global is None else output_global, sum_tokens, shared)
    return out if scales is None else (out, scales)


def dense(wire, a_codes, a_scales, *, input_global=1., out=None):
    """Write into out when given: a [M, rows] view whose rows may sit in a wider output."""
    return _forward(wire, a_codes, a_scales, 1, None, input_global, None, out=out)


def dense_gate_up(wire, a_codes, a_scales, *, input_global=1., limit=None):
    return _forward(wire, a_codes, a_scales, 2, None, input_global, limit)


def routed_gate_up(wire, a_codes, a_scales, routing, *, input_global=1., limit=None):
    """Read token-order activations and write SwiGLU in sorted route order."""
    return _forward(wire, a_codes, a_scales, 2, routing, input_global, limit)


def dense_gate_up_quant(wire, a_codes, a_scales, *, input_global=1., output_global=1., limit=None):
    """Quantize each BF16 SwiGLU group of 16 to packed E2M1 and one UE4M3 scale byte."""
    return _forward(wire, a_codes, a_scales, 2, None, input_global, limit,
                    output_global=_positive_fp32(output_global, "output_global"))


def routed_gate_up_quant(wire, a_codes, a_scales, routing, *, input_global=1., output_global=1., limit=None):
    """Return packed SwiGLU codes and scale bytes in sorted route order."""
    if routing is None:
        raise GrammarError("routed_gate_up_quant requires a route index")
    return _forward(wire, a_codes, a_scales, 2, routing, input_global, limit,
                    output_global=_positive_fp32(output_global, "output_global"))


def routed_down(wire, a_codes, a_scales, routing, *, input_global=1.):
    """Read sorted-route activations and scatter weighted outputs to flat route order."""
    return _forward(wire, a_codes, a_scales, 1, routing, input_global, None)


def routed_down_sum(wire, a_codes, a_scales, routing, *, input_global=1., shared=None):
    """Sum weighted BF16 routes in top-k order, then add the optional shared BF16 row."""
    return _forward(wire, a_codes, a_scales, 1, routing, input_global, None, sum_tokens=True, shared=shared)


def token_sum(routed, top_k, *, shared=None):
    import torch

    top_k = _integer(top_k, "top_k")
    if routed.ndim != 2 or top_k <= 0 or routed.size(0) % top_k:
        raise GrammarError("routed needs [tokens * top_k, width] and positive top_k")
    _tensor(routed, routed.shape, torch.bfloat16, routed.device, "routed")
    shape = (routed.size(0) // top_k, routed.size(1))
    if shared is not None:
        _tensor(shared, shape, torch.bfloat16, routed.device, "shared")
    out = routed.new_empty(shape)
    _extension(routed).reduce(_resolve_neg(routed), () if shared is None else (_resolve_neg(shared),), out, top_k)
    return out


def token_sum_shared(routed, shared, top_k):
    return token_sum(routed, top_k, shared=shared)
