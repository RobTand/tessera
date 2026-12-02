"""Bind register-direct weight planes and activations to the class dispatcher."""
from __future__ import annotations

import torch

from .errors import GrammarError
from .regdirect_routed import (
    PAYLOAD_FIELDS, FragmentStack, Geometry, forward, geometry, layer_stacks, payload_rows_ks,
    scratch, with_zero_row,
)


class RegDirectClassKernel:
    """The ``routed_class_dispatch.RoutedClassKernel`` binding of this kernel.

    ``parameters["regdirect"]`` maps mode (0 gate/up, 2 down) to one :data:`PAYLOAD_FIELDS`
    tensor payload holding every expert of the layer in storage order, so a span's absolute
    ``start``/``end`` index it directly. Each launch owns its split-K scratch. The claim counter
    is unused: work units are striped over a fixed grid. Set ``two_term_act=True`` (default
    ``False``) to use two E4M3 terms per active route in decode and prefill.
    """

    def __init__(self, experts: int, top_k: int, device, *, two_term_act: bool = False):
        self.two_term_act = two_term_act
        self.experts, self.top_k = experts, top_k
        self.sms = torch.cuda.get_device_properties(torch.device(device)).multi_processor_count

    def geometry(self, mode: int, tokens: int, payload) -> Geometry:
        _, rows, ks = payload_rows_ks(mode, payload)
        return geometry(mode, tokens, self.top_k, rows, self.experts, ks, self.sms, two_term_act=self.two_term_act)

    def work_shape(self, mode, tokens, index, parameters):
        g = self.geometry(mode, tokens, parameters["regdirect"][mode])
        return g.superblock, g.units_per_item

    def prepare_input(self, x, a_scale, rows, family, device):
        from .routed_fused import quantized_routed_input
        if family == "value":
            raise GrammarError("the register-direct kernel takes E4M3 activations, not the value family")
        if self.two_term_act:
            if x.dtype != torch.bfloat16 or a_scale is not None:
                raise GrammarError("two-term E4M3 requires BF16 input without an activation scale")
            from . import two_term_fp8_cuda
            if two_term_fp8_cuda.supports(x, pad_zero_row=True):
                return two_term_fp8_cuda.quantize_e4m3_two_term_packed(x.contiguous(), pad_zero_row=True)
            from .two_term_fp8 import quantize_e4m3_two_term
            hi, sh, lo, sl = quantize_e4m3_two_term(x)
            # The dispatcher tracks the lifetime of these two buffers across class streams.
            codes = hi.new_empty((2, hi.shape[0] + 1, hi.shape[1]))
            codes[0, :-1].copy_(hi)
            codes[1, :-1].copy_(lo)
            codes[:, -1].zero_()
            return codes, torch.stack((sh, sl))
        if x.is_neg() or (a_scale is not None and a_scale.is_neg()):
            raise GrammarError("single-term x and a_scale cannot be lazy negative views")
        xq, scale = quantized_routed_input(x, a_scale, rows, family, device)
        return with_zero_row(xq), scale

    def launch(self, mode, x, a_scale, *, index, start, end, prefix, counter, routing, parameters, bm,
               work_units, empty_scale, a_row_mode, mul_weight, limit, out):
        payload = parameters["regdirect"][mode]
        g = self.geometry(mode, routing.tokens, payload)
        if (g.superblock, g.units_per_item) != (bm, work_units):
            raise GrammarError(f"launch shape ({bm}, {work_units}) differs from work_shape "
                               f"({g.superblock}, {g.units_per_item})")
        planes = tuple(payload[:len(PAYLOAD_FIELDS)])
        workspace = scratch(g, self.experts, routing.routes, x.device)
        x_lo = a_scale_lo = None
        if self.two_term_act:
            x, x_lo = x.unbind()
            a_scale, a_scale_lo = a_scale.unbind()
        forward(mode, planes + workspace, g, x, a_scale, routing.offsets, routing.flat_sorted,
                routing.rw_sorted if mul_weight else None, prefix, start, end, out, top_k=routing.top_k,
                a_row_mode=a_row_mode, mul_weight=mul_weight, limit=limit, x_lo=x_lo, a_scale_lo=a_scale_lo)


def _field(c, name):
    return c[name] if isinstance(c, dict) else getattr(c, name)


def build_layer(gate, up, down, classes, device, *, top_k: int, max_tokens: int | None = None, two_term_act: bool = False):
    """``(parameters, kernel)`` for ``routed_class_dispatch``: ``parameters["regdirect"]`` maps
    modes 0 and 2 to read-only planes. Each launch sizes its scratch from the current routes.
    The layer builder accepts ``max_tokens`` for compatibility.

    ``gate``/``up``/``down`` are the full storage-ordered construction bundles before retirement
    (TP cut applied); ``classes`` give ``start``, ``end`` and ``q256`` (``w13``: gate, up;
    ``w2``: down), and every expert's actual rates must spend exactly its class's rung.
    ``two_term_act`` (default ``False``) forwards to :class:`RegDirectClassKernel`."""
    from .routed_fused import compose_table8
    n = int(down.experts)
    spans = sorted((int(_field(c, "start")), int(_field(c, "end")), _field(c, "q256")) for c in classes)
    if [s[0] for s in spans] != [0] + [s[1] for s in spans[:-1]] or spans[-1][1] != n:
        raise GrammarError(f"classes {[(a, b) for a, b, _ in spans]} do not tile the {n} experts in order")
    rungs = {}
    for a, b, q in spans:
        for e in range(a, b):
            rungs[e] = (int(q["w13"][0]), int(q["w13"][1]), int(q["w2"][0]))
    tables = tuple(compose_table8(b).to(device) for b in (gate, up, down))
    stacks = {mode: FragmentStack(**planes) for mode, planes in layer_stacks(gate, up, down, tables, rungs).items()}
    kernel = RegDirectClassKernel(n, top_k, device, two_term_act=two_term_act)
    return {"regdirect": {mode: st.planes() for mode, st in stacks.items()}}, kernel
