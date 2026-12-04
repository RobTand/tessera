"""Routing policy and projection dispatch for resident RDNA experts."""
from __future__ import annotations

from math import inf
from numbers import Real
from typing import List, Optional
from weakref import ref

import torch

from ..moe_activation import checked_swiglu_limit
from ..routed_class_dispatch import RDNA_ROUTE_MAX_TOP_K, RDNA_ROUTE_SCORES


def routing_model_config():
    """Read the active model config while vLLM constructs the quantization method."""
    try:
        from vllm.config import get_current_vllm_config_or_none
        config = get_current_vllm_config_or_none() if callable(get_current_vllm_config_or_none) else None
    except (ImportError, AssertionError, RuntimeError):
        return None
    return getattr(config, "model_config", None)


class RdnaRoutingMethod:
    """Bind the policy only after the loader has prepared the resident owner."""

    _routing_layer = None

    def _bind_routing(self, layer, owner):
        if isinstance(owner, ResidentRdnaMoE):
            self._rdna_owner = owner
            self._routing_layer = ref(layer)

    def _routing_options(self):
        layer = self._routing_layer() if self._routing_layer is not None else None
        if layer is None or getattr(self._routing_model, "enable_return_routed_experts", None) is not False:
            return None
        moe, experts = self.moe, self._rdna_owner.experts
        parallel = moe.moe_parallel_config
        if (getattr(layer, "expert_map", None) is not None or getattr(layer, "use_ep", False)
                or getattr(parallel, "use_ep", False) or getattr(parallel, "enable_eplb", False)
                or getattr(moe, "is_lora_enabled", False) or getattr(layer, "custom_routing_function", None) is not None
                or getattr(layer, "apply_router_weight_on_input", False)):
            return None
        grouped = getattr(layer, "use_grouped_topk", False)
        if grouped and (
                getattr(layer, "num_expert_group", None) not in (None, 1)
                or getattr(layer, "topk_group", None) not in (None, 1)):
            return None
        method = getattr(moe, "routing_method", None)
        if method is not None and getattr(method, "name", method) not in (
                "Default", "RenormalizeNaive", "Sigmoid", "SigmoidRenorm", "DeepSeekV3", "MiniMax2", "Unspecified"):
            return None
        scoring = getattr(layer, "scoring_func", None)
        renormalize = getattr(layer, "renormalize", None)
        top_k = getattr(layer, "top_k", None)
        # One int32 cursor per expert plus a sentinel must fit 64 KiB of LDS.
        configured_k = getattr(moe, "experts_per_token", None)
        if (experts > 65536 // 4 - 1 or type(top_k) is not int or type(configured_k) is not int
                or top_k != configured_k or not 1 <= top_k <= min(experts, RDNA_ROUTE_MAX_TOP_K)
                or not isinstance(scoring, str) or scoring not in RDNA_ROUTE_SCORES or type(renormalize) is not bool):
            return None
        scale = getattr(layer, "routed_scaling_factor", None)
        fp32_max = torch.finfo(torch.float32).max
        if scale is not None and (isinstance(scale, bool) or not isinstance(scale, Real)
                                  or not -fp32_max <= scale <= fp32_max):
            return None
        bias = getattr(layer, "e_score_correction_bias", None)
        if bias is not None and (not isinstance(bias, torch.Tensor) or bias.dtype != torch.float32
                                 or bias.shape != (experts,) or bias.device != self._rdna_owner.device):
            return None
        # vLLM passes the scale only to its grouped and biased routers.
        effective_scale = float(scale) if scale is not None and (grouped or bias is not None) else 1.0
        return dict(top_k=top_k, scoring_func=scoring, renormalize=renormalize,
                    routed_scaling_factor=effective_scale, bias=bias)

    @property
    def is_monolithic(self):
        return self._routing_options() is not None

    def _require_routing(self, layer):
        options = self._routing_options()
        if options is None or layer is not self._routing_layer():
            raise ValueError("this routed layer requires external top-k routing")
        return options


def monolithic_op(symbol, backend, project):
    """Register a logits entry point for the same rank-local projections as the modular op."""
    @torch.library.custom_op(symbol + "_monolithic", mutates_args=())
    def run(x: torch.Tensor, router_logits: torch.Tensor,
            w13_planes: List[torch.Tensor], w2_planes: List[torch.Tensor], inter: int, hidden: int,
            w13_window_bits: int, w2_window_bits: int, input_globals: List[float], swiglu_limit: float,
            top_k: int, scoring_func: str, renormalize: bool, routed_scaling_factor: float,
            bias: Optional[torch.Tensor], expert_inverse: Optional[torch.Tensor], trusted_inverse: bool) -> torch.Tensor:
        _check_inputs(x, router_logits, w13_planes[1].shape[0], hidden, w13_planes[1].device)
        if x.shape[0] == 0:
            return x.new_empty((0, hidden), dtype=torch.bfloat16)
        rt = backend.topk_route(router_logits, top_k=top_k, scoring_func=scoring_func, renormalize=renormalize,
                                routed_scaling_factor=routed_scaling_factor, bias=bias,
                                expert_inverse=expert_inverse, trusted_inverse=trusted_inverse)
        return project(x.contiguous(), rt, None, w13_planes, w2_planes, inter, hidden,
                       w13_window_bits, w2_window_bits, *input_globals, False, swiglu_limit)

    @run.register_fake
    def fake(x, router_logits, w13_planes, w2_planes, inter, hidden, *args, **kwargs):
        return x.new_empty((x.shape[0], hidden), dtype=torch.bfloat16)

    return run


def _check_inputs(x, logits, experts, hidden, device):
    if x.ndim != 2 or x.shape[1] != hidden or x.device != device or x.dtype != torch.bfloat16:
        raise ValueError(f"RDNA MoE input must be BF16 [tokens, {hidden}] on the weight device")
    if (not isinstance(logits, torch.Tensor) or logits.shape != (x.shape[0], experts) or logits.device != x.device
            or logits.dtype not in (torch.float32, torch.float16, torch.bfloat16)):
        raise ValueError(f"router_logits must be FP32, FP16 or BF16 [tokens, {experts}] on the input device")


class ResidentRdnaMoE:
    supports_shared_fold = False
    _input_globals = ()

    def _projection_args(self):
        return (*self._planes(), self.inter, self.hidden, self.w13_window_bits, self.w2_window_bits)

    def check_inputs(self, x, router_logits):
        _check_inputs(x, router_logits, self.experts, self.hidden, self.device)

    def apply_monolithic(self, x, router_logits, *, swiglu_limit=None, expert_inverse=None, trusted_inverse=False, **options):
        self.check_inputs(x, router_logits)
        if x.shape[0] == 0:
            return x.new_empty((0, self.hidden), dtype=torch.bfloat16)
        limit = checked_swiglu_limit(swiglu_limit)
        return self._ops()[1](x, router_logits, *self._projection_args(), list(self._input_globals),
                              inf if limit is None else limit, expert_inverse=expert_inverse, trusted_inverse=trusted_inverse, **options)

    def __call__(self, x, expert_ids, routing_weights, *, shared=None, apply_router_weight_on_input=False,
                 swiglu_limit=None):
        if x.ndim != 2 or x.shape[1] != self.hidden:
            raise ValueError(f"RDNA MoE input must be [tokens, {self.hidden}], got {tuple(x.shape)}")
        if (expert_ids.ndim != 2 or routing_weights.shape != expert_ids.shape or expert_ids.shape[0] != x.shape[0]):
            raise ValueError("expert_ids and routing_weights must share [tokens, top_k]")
        if apply_router_weight_on_input and expert_ids.shape[1] != 1:
            raise ValueError("apply_router_weight_on_input requires top_k == 1")
        limit = checked_swiglu_limit(None if swiglu_limit == inf else swiglu_limit)
        if x.shape[0] == 0:
            return x.new_empty((0, self.hidden), dtype=torch.bfloat16)
        shared = None if shared is None else shared.contiguous()
        return self._ops()[0](x.contiguous(), expert_ids, routing_weights, shared, *self._projection_args(),
                              *self._input_globals, bool(apply_router_weight_on_input),
                              inf if limit is None else limit)
