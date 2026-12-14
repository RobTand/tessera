"""Opaque register-direct MoE operation and resident FP8 serving binding."""
from __future__ import annotations

from typing import List, Optional

import torch

#: The ``routed_fused`` library whose ``token_sum`` adds each token's routes (no weights).
TOKEN_SUM_LIBRARY = "e4m3mma"


@torch.library.custom_op("tessera::routed_regdirect_classes", mutates_args=())
def routed_regdirect_classes(
    x: torch.Tensor, expert_ids: torch.Tensor, routing_weights: torch.Tensor, shared: Optional[torch.Tensor],
    gate_up_planes: List[torch.Tensor], down_planes: List[torch.Tensor],
    gate_up_scratch: List[torch.Tensor], down_scratch: List[torch.Tensor],
    starts: List[int], ends: List[int], issue_order: List[int],
    resource_key: str, input_weight: bool, swiglu_limit: float,
) -> torch.Tensor:
    """One routed MoE forward on the register-direct kernel.

    ``*_planes``: wire, expert_word0, hist, expert_hist0, rate, kperm, table, wscale, zeros.
    ``*_scratch``: accepted for callers that supply the original argument list.
    """
    from . import regdirect_routed as rr
    from . import routed_class_dispatch
    from . import routed_fused as rf
    from .errors import GrammarError

    if expert_ids.dim() != 2 or routing_weights.shape != expert_ids.shape:
        raise GrammarError("expert_ids and routing_weights must share [T, top_k]")
    if input_weight and expert_ids.shape[1] != 1:
        raise GrammarError("apply_router_weight_on_input is only implemented for topk=1")
    tokens = expert_ids.shape[0]
    resources = routed_class_dispatch.resolve_dispatch_resources(resource_key)
    kernel = resources.kernel
    parameters = {"regdirect": {0: gate_up_planes, 2: down_planes}}
    hidden = int(down_planes[rr.PAYLOAD_FIELDS.index("wscale")].shape[2])
    inter = int(gate_up_planes[rr.PAYLOAD_FIELDS.index("wscale")].shape[2])
    if input_weight:
        x = x * routing_weights.reshape(-1, 1).to(x.dtype)
    widths = routed_class_dispatch.declared_route_widths(kernel, tokens, issue_order, parameters)
    routing = routed_class_dispatch._routing_tables(
        expert_ids, routing_weights, ends[-1], x.device, widths,
        lambda: rf.load_for_device(x.device, rf._ext, TOKEN_SUM_LIBRARY))
    args = dict(parameters=parameters, starts=starts, ends=ends, issue_order=issue_order, counters=None,
                resources=resources)
    xq, a1 = kernel.prepare_input(x, None, tokens, "e4m3", x.device)
    act = torch.empty((routing.routes, inter), dtype=torch.bfloat16, device=x.device)
    routed_class_dispatch.dispatch_class_projection(0, xq, a1, routing, **args, a_row_mode=0, mul_weight=False,
                                                    limit=swiglu_limit, out=act)
    aq, a2 = kernel.prepare_input(act, None, routing.routes, "e4m3", x.device)
    routed = torch.empty((routing.routes, hidden), dtype=torch.bfloat16, device=x.device)
    routed_class_dispatch.dispatch_class_projection(2, aq, a2, routing, **args, a_row_mode=1,
                                                    mul_weight=not input_weight, limit=float("inf"), out=routed)
    out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=x.device)
    lib = rf.load_for_device(out.device, rf._ext, TOKEN_SUM_LIBRARY)
    rf._token_sum(lib, routed, shared, out, expert_ids.shape[1])
    return out


@routed_regdirect_classes.register_fake
def _routed_regdirect_classes_fake(x, expert_ids, routing_weights, shared, gate_up_planes, down_planes,
                                   gate_up_scratch, down_scratch, starts, ends, issue_order, resource_key,
                                   input_weight, swiglu_limit):
    from . import regdirect_routed as rr
    hidden = down_planes[rr.PAYLOAD_FIELDS.index("wscale")].shape[2]
    return torch.empty((x.shape[0], hidden), dtype=torch.bfloat16, device=x.device)


def bind(parameters: dict, kernel, device) -> tuple:
    """The operation's argument groups for one layer from :func:`regdirect_binding.build_layer`:
    ``(gate_up_planes, down_planes, gate_up_scratch, down_scratch, resources, resource_key)``.
    Validates each mode's planes once at bind time.
    The caller keeps ``resources`` alive (the registry holds it weakly) for the layer's life."""
    from . import regdirect_routed as rr
    from . import routed_class_dispatch
    payload = parameters["regdirect"]
    n = len(rr.PAYLOAD_FIELDS)
    for mode in (0, 2):
        rr.validate_planes(mode, payload[mode][:n])
    resources = routed_class_dispatch._make_dispatch_resources(torch.device(device), kernel)
    return (list(payload[0][:n]), list(payload[2][:n]), [], [],
            resources, routed_class_dispatch._retain_dispatch_resources(resources))


class ResidentRegDirect:
    """Retain the fragment planes and dispatch resources for one routed T2 stack."""

    def __init__(self, prepared, top_k, compact_routes=False):
        from . import regdirect_binding, routed_class_dispatch
        from .regdirect_launch import REGDIRECT_T2_PAIR

        self.launch_pair = REGDIRECT_T2_PAIR
        self.PROFILER_LABEL = self.launch_pair[0]
        self.device = prepared.device
        self.top_k = top_k
        classes = prepared.expert_classes
        self.starts = [c["start"] for c in classes]
        self.ends = [c["end"] for c in classes]
        self.order = list(range(len(classes)))
        parameters, kernel = regdirect_binding.build_layer(
            prepared.gate, prepared.up, prepared.down, classes, self.device,
            top_k=top_k, two_term_act=True)
        self.gate_up, self.down, _, _, self.resources, self.key = bind(parameters, kernel, self.device)
        self.compact_key = None
        if compact_routes and top_k != 1:
            compact = regdirect_binding.RegDirectClassKernel(kernel.experts, 1, self.device, two_term_act=True)
            self.compact = routed_class_dispatch._make_dispatch_resources(self.device, compact)
            self.compact_key = routed_class_dispatch._retain_dispatch_resources(self.compact)
        self._warm()

    def _warm(self):
        from . import regdirect_routed, routed_fused, two_term_fp8_cuda

        with torch.cuda.device(self.device):
            regdirect_routed._ext()
            two_term_fp8_cuda._ext()
            routed_fused._ext(TOKEN_SUM_LIBRARY)

    def named_tensors(self):
        from .regdirect_routed import PAYLOAD_FIELDS

        for group, planes in (("gate_up", self.gate_up), ("down", self.down)):
            for name, tensor in zip(PAYLOAD_FIELDS, planes, strict=True):
                yield f"{group}.{name}", tensor

    def __call__(self, x, expert_ids, weights, *, apply_router_weight_on_input, swiglu_limit):
        key = self.key
        if expert_ids.shape[1] == 1 and self.compact_key is not None:
            key = self.compact_key
        elif expert_ids.shape[1] != self.top_k:
            raise ValueError(f"register-direct expects top_k={self.top_k}, got {expert_ids.shape[1]}")
        return routed_regdirect_classes(
            x, expert_ids, weights, None, self.gate_up, self.down, [], [],
            self.starts, self.ends, self.order, key, apply_router_weight_on_input,
            float("inf") if swiglu_limit is None else swiglu_limit)
