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

__all__ = ["decode_a4_fragment", "dense", "dense_gate_up", "dense_gate_up_quant", "dump", "physical_table_counts",
           "prepared_bytes", "repack_a4_stack", "repack_a4_unit", "resident_bytes", "route", "routed_down",
           "routed_down_sum", "routed_gate_up", "routed_gate_up_quant", "token_sum", "token_sum_shared"]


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


def _check_indices(w, tiles, projections, groups):
    indices = (w.expert_offsets, w.rate_offsets, w.kperm)
    versions = (tiles, projections, w.words.numel(), *(t._version for t in indices))
    if versions == getattr(w, "_checked_indices", None):
        return
    cached = getattr(w.expert_offsets, "_tessera_a4_checked", None)
    if (cached is not None and cached[0]() is w.rate_offsets
            and cached[1]() is w.kperm and cached[2] == versions):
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
        w.expert_offsets._tessera_a4_checked = (
            weakref.ref(w.rate_offsets), weakref.ref(w.kperm), versions,
        )
    except (AttributeError, TypeError):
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


def route(expert_ids, routing_weights, experts):
    """Sort routes and choose tile widths from the eager peak or the capture shape."""
    from dataclasses import replace
    import torch
    from .routed_class_dispatch import _item_off, _routing_tables

    if _integer(experts, "experts") < 1 or expert_ids.ndim != 2 or expert_ids.size(1) < 1:
        raise GrammarError("route requires positive experts and [tokens, top_k] expert_ids")
    if not routing_weights.is_floating_point():
        raise GrammarError("routing_weights must be floating point")
    ids = expert_ids
    if ids.dtype in (torch.int32, torch.int64):
        ids = ids.masked_fill((ids < 0) | (ids >= experts), experts)
    index = _routing_tables(ids, routing_weights, experts + 1, ids.device, ())
    offsets = index.offsets[:-1]
    counts = offsets.diff()
    valid = offsets[-1] == index.routes
    message = "expert_ids must be in [0, experts)"
    if ids.is_cuda and torch.cuda.is_current_stream_capturing():
        torch._assert_async(valid, message)
        peak = (index.routes + experts - 1) // experts
    else:
        peak = int(torch.where(valid, counts.max(), -1).item())
        if peak < 0:
            raise GrammarError(message)
    prefixes = {bm: _item_off(counts, bm) for bm in (16, 32, 64) if bm == 16 or peak > bm // 2}
    return replace(index, offsets=offsets, prefixes=prefixes)


def dump(wire):
    """Return each E2M1 nibble in original [expert, projection, row, column] order."""
    import torch

    e, p, g = _wire(wire)
    out = wire.words.new_empty((e, p, wire.rows, 16*g), dtype=torch.uint8)
    _extension(wire.words).run(_resolve_all(wire.planes()), (), (), out, wire.rows, wire.window_bits, 1, inf, 1., 0)
    return out


def _forward(wire, a_codes, a_scales, projections, routing, input_global, limit, *,
             output_global=None, sum_tokens=False, shared=None):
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
    if a_scales.dtype == torch.float8_e4m3fn:
        _tensor(a_scales, (rows, g), torch.float8_e4m3fn, device, "activation scales")
        a_scales = _resolve_neg(a_scales).view(torch.uint8)
    _tensor(a_scales, (rows, g), torch.uint8, device, "activation scales")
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
        out = a_codes.new_empty(shape, dtype=torch.bfloat16)
    _extension(a_codes).run(_resolve_all(wire.planes()), _resolve_all((a_codes, a_scales)), _resolve_all(args),
                            out, wire.rows, wire.window_bits, top, inf if limit is None else limit, gs, bm, scales,
                            1. if output_global is None else output_global, sum_tokens, shared)
    return out if scales is None else (out, scales)


def dense(wire, a_codes, a_scales, *, input_global=1.):
    return _forward(wire, a_codes, a_scales, 1, None, input_global, None)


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
