"""Routing policy and projection dispatch for resident RDNA experts."""
from __future__ import annotations

from math import inf
from numbers import Real
from weakref import ref

import torch

from ..errors import GrammarError
from ..moe_activation import checked_swiglu_limit
from ..routed_class_dispatch import RDNA_ROUTE_MAX_TOP_K, RDNA_ROUTE_SCORES, validate_rdna_topk_args


def routing_model_config():
    """Keep the active configuration while vLLM builds the layer and registers its runner."""
    try:
        from vllm.config import get_current_vllm_config_or_none
        return get_current_vllm_config_or_none() if callable(get_current_vllm_config_or_none) else None
    except (ImportError, AssertionError, RuntimeError):
        return None


def _registered_router(config, layer):
    model = getattr(config, "model_config", None)
    if layer is None or getattr(model, "enable_return_routed_experts", None) is not False:
        return None
    compilation = getattr(config, "compilation_config", None)
    context = getattr(compilation, "static_forward_context", None)
    runner = context.get(getattr(layer, "layer_name", None)) if context is not None else None
    if getattr(runner, "routed_experts", None) is not layer:
        return None
    router = getattr(runner, "router", None)
    if (any(getattr(router, field, None) is not None for field in
            ("_hash_indices_table", "hash_indices_table", "bias_vl", "_routing_replay_out", "capture_fn", "eplb_state"))
            or getattr(router, "image_sentinel_lo", 0) != 0 or getattr(router, "num_fused_shared_experts", 0) != 0):
        return None
    try:
        from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import GroupedTopKRouter
        if type(router) is GroupedTopKRouter:
            return router, True, False
        from vllm import envs
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter
        from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import FusedTopKBiasRouter
    except ImportError:
        return None
    if getattr(envs, "VLLM_MOE_SKIP_PADDING", None) is False:
        if type(router) is FusedTopKRouter:
            return router, False, True
        if type(router) is FusedTopKBiasRouter:
            return router, False, False
    return None


class RdnaRoutingMethod:
    """Bind the policy only after the loader has prepared the resident owner."""

    _routing_layer = None
    _routing_config = None

    def _bind_routing(self, layer, owner):
        if isinstance(owner, ResidentRdnaMoE):
            self._rdna_owner = owner
            self._routing_layer = ref(layer)

    def _routing_options(self):
        layer = self._routing_layer() if self._routing_layer is not None else None
        registered = _registered_router(self._routing_config, layer)
        if registered is None:
            return None
        router, grouped_router, plain_router = registered
        moe, experts = self.moe, self._rdna_owner.experts
        parallel = moe.moe_parallel_config
        if (getattr(layer, "expert_map", None) is not None or getattr(layer, "use_ep", False)
                or getattr(parallel, "use_ep", False) or getattr(parallel, "enable_eplb", False)
                or getattr(moe, "is_lora_enabled", False) or getattr(layer, "custom_routing_function", None) is not None
                or getattr(layer, "apply_router_weight_on_input", False)):
            return None
        grouped = getattr(layer, "use_grouped_topk", False)
        if grouped and (experts < 2 or getattr(layer, "num_expert_group", None) != 1
                        or getattr(layer, "topk_group", None) != 1):
            return None
        if grouped_router and (not grouped or getattr(router, "num_expert_group", None) != 1
                               or getattr(router, "topk_group", None) != 1):
            return None
        method = getattr(moe, "routing_method", None)
        if method is not None and getattr(method, "name", method) not in (
                "Default", "RenormalizeNaive", "Sigmoid", "SigmoidRenorm", "DeepSeekV3", "MiniMax2", "Unspecified"):
            return None
        scoring = getattr(layer, "scoring_func", None)
        renormalize = getattr(layer, "renormalize", None)
        top_k = getattr(layer, "top_k", None)
        if (getattr(router, "scoring_func", None) != scoring or getattr(router, "renormalize", None) is not renormalize
                or getattr(router, "top_k", None) != top_k):
            return None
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
        effective_scale = float(scale) if scale is not None and not plain_router else 1.0
        if plain_router and bias is not None:
            return None
        if (getattr(router, "routed_scaling_factor", 1.0) != effective_scale
                or getattr(router, "e_score_correction_bias", None) is not bias):
            return None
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


INDEX_PLANES = ("kperm", "rate_offsets", "expert_offsets")


def declare_plane(name, tensor):
    """The tensor an owner's named_tensors() declares for the plane ``name``.

    An index plane is declared as an empty view of its storage. Storage accounting charges the same
    allocation, but the view carries none of the checked values, so it cannot be passed to an op in
    their place or changed through. Resizing the view or reading its storage handle still reaches the
    backing values: only a device-side check in the kernels would close that path (#2623).
    """
    return tensor.view(-1)[:0] if name in INDEX_PLANES else tensor


def check_dense_roles(op, role_rows, names, *per_role):
    """Refuse, by name, per-role lists whose lengths differ from role_rows; zip would drop roles silently."""
    wrong = "".join(f", {name} has {len(values)}" for name, values in zip(names, per_role, strict=True)
                    if len(values) != len(role_rows))
    if not role_rows or wrong:
        raise ValueError(f"{op} needs one entry per role in every per-role list: role_rows has {len(role_rows)}"
                         f"{wrong}")


def modular_dtypes(family: str, two_term: bool = False):
    if family == "value":
        return (torch.bfloat16,)
    return (torch.bfloat16, torch.float16, torch.float32) if two_term else (torch.bfloat16, torch.float16)


def _check_modular_inputs(x, expert_ids, routing_weights, hidden, device, input_weight, dtypes,
                          *, input_weight_error=GrammarError):
    if x.ndim != 2 or x.shape[1] != hidden or x.device != device or x.dtype not in dtypes:
        names = ", ".join(str(dt).split(".")[-1] for dt in dtypes)
        raise ValueError(f"RDNA MoE input must be [{names}] [tokens, {hidden}] on the weight device")
    if (expert_ids.ndim != 2 or routing_weights.shape != expert_ids.shape or expert_ids.shape[0] != x.shape[0]
            or expert_ids.shape[1] < 1 or expert_ids.shape[0] * expert_ids.shape[1] > 2**31 - 1):
        raise ValueError("expert_ids and routing_weights must share [tokens, top_k]")
    if expert_ids.dtype not in (torch.int32, torch.int64) or not routing_weights.is_floating_point():
        raise ValueError("expert_ids must be int32 or int64 and routing_weights must be floating point")
    if expert_ids.device != device or routing_weights.device != device:
        raise ValueError("expert_ids and routing_weights must share the weight device")
    if input_weight and expert_ids.shape[1] != 1:
        raise input_weight_error("apply_router_weight_on_input requires top_k == 1")


def _check_routing_inputs(x, expert_ids, routing_weights, router_logits, w13_planes, w2_planes, hidden, input_weight,
                          top_k, scoring_func, renormalize, routed_scaling_factor, bias, expert_inverse, dtypes, planes):
    if len(w13_planes) != planes or len(w2_planes) != planes:
        raise ValueError(f"RDNA routed MoE needs {planes} planes in w13_planes and in w2_planes, "
                         f"got {len(w13_planes)} and {len(w2_planes)}")
    if router_logits is None:
        if expert_ids is None or routing_weights is None:
            raise ValueError("expert_ids and routing_weights are required without router_logits")
        if (top_k != 0 or scoring_func != "sigmoid" or renormalize is not True
                or routed_scaling_factor != 1.0 or bias is not None or expert_inverse is not None):
            raise ValueError("monolithic routing options require router_logits")
        _check_modular_inputs(x, expert_ids, routing_weights, hidden, w13_planes[1].device, input_weight, dtypes)
    else:
        if expert_ids is not None or routing_weights is not None:
            raise ValueError("expert_ids and routing_weights must be absent with router_logits")
        if input_weight:
            raise ValueError("router_logits cannot apply router weight on input")
        _check_inputs(x, router_logits, w13_planes[1].shape[0], hidden, w13_planes[1].device)
        validate_rdna_topk_args(router_logits, top_k=top_k, scoring_func=scoring_func, renormalize=renormalize,
                                routed_scaling_factor=routed_scaling_factor, bias=bias, expert_inverse=expert_inverse)


def run_routed(backend, project, x, expert_ids, routing_weights, shared, w13_planes, w2_planes,
               inter, hidden, w13_window_bits, w2_window_bits, input_globals, input_weight, swiglu_limit,
               router_logits, top_k, scoring_func, renormalize, routed_scaling_factor, bias, expert_inverse,
               dtypes=(torch.bfloat16,), planes=7):
    _check_routing_inputs(x, expert_ids, routing_weights, router_logits, w13_planes, w2_planes, hidden, input_weight,
                          top_k, scoring_func, renormalize, routed_scaling_factor, bias, expert_inverse, dtypes, planes)
    if x.shape[0] == 0:
        rt = None  # project checks the planes and launches nothing
    elif router_logits is None:
        if input_weight:
            x = x * routing_weights.float().reshape(-1, 1).to(x.dtype)
            if input_globals:  # The A4 down projection always applies the route weights.
                routing_weights = torch.ones_like(routing_weights)
        rt = backend.route(expert_ids, routing_weights, w13_planes[1].shape[0])
    else:
        rt = backend.topk_route(router_logits, top_k=top_k, scoring_func=scoring_func, renormalize=renormalize,
                                routed_scaling_factor=routed_scaling_factor, bias=bias,
                                expert_inverse=expert_inverse)
    return project(x.contiguous(), rt, shared, w13_planes, w2_planes, inter, hidden,
                   w13_window_bits, w2_window_bits, *input_globals, input_weight, swiglu_limit)


def routed_fake(x, expert_ids, routing_weights, shared, w13_planes, w2_planes, inter, hidden,
                w13_window_bits, w2_window_bits, input_weight, swiglu_limit, router_logits=None,
                top_k=0, scoring_func="sigmoid", renormalize=True, routed_scaling_factor=1.0, bias=None,
                expert_inverse=None, *, dtypes=(torch.bfloat16,), planes=7):
    _check_routing_inputs(x, expert_ids, routing_weights, router_logits, w13_planes, w2_planes, hidden, input_weight,
                          top_k, scoring_func, renormalize, routed_scaling_factor, bias, expert_inverse, dtypes, planes)
    return x.new_empty((x.shape[0], hidden), dtype=torch.bfloat16)


def _check_inputs(x, logits, experts, hidden, device):
    if x.ndim != 2 or x.shape[1] != hidden or x.device != device or x.dtype != torch.bfloat16:
        raise ValueError(f"RDNA MoE input must be BF16 [tokens, {hidden}] on the weight device")
    if (not isinstance(logits, torch.Tensor) or logits.shape != (x.shape[0], experts) or logits.device != x.device
            or logits.dtype not in (torch.float32, torch.float16, torch.bfloat16)):
        raise ValueError(f"router_logits must be FP32, FP16 or BF16 [tokens, {experts}] on the input device")


class ResidentRdnaMoE:
    supports_shared_fold = False
    _input_globals = ()

    def __setstate__(self, state):
        """Unpickled index planes are new tensors: copy and check them once, as construction does."""
        state = dict(state)
        for name in ("w13", "w2"):  # a pickle from before the checked stacks moved to _w13 and _w2
            if "_" + name not in state and name in state:
                state["_" + name] = state.pop(name)
        self.__dict__.update(state)
        self._w13, self._w2 = self._adopt(self._w13), self._adopt(self._w2)

    @property
    def _op(self):
        namespace, name = self.launch_pair[0].split("::")
        return getattr(getattr(torch.ops, namespace), name)

    def _projection_args(self):
        return (*self._planes(), self.inter, self.hidden, self.w13_window_bits, self.w2_window_bits)

    def check_inputs(self, x, router_logits):
        _check_inputs(x, router_logits, self.experts, self.hidden, self.device)

    def apply_monolithic(self, x, router_logits, *, swiglu_limit=None, expert_inverse=None, **options):
        self.check_inputs(x, router_logits)
        limit = checked_swiglu_limit(swiglu_limit)
        validate_rdna_topk_args(router_logits, expert_inverse=expert_inverse, **options)
        if x.shape[0] == 0:
            return x.new_empty((0, self.hidden), dtype=torch.bfloat16)
        return self._op(x, None, None, None, *self._projection_args(), *self._input_globals, False,
                        inf if limit is None else limit, router_logits=router_logits, expert_inverse=expert_inverse, **options)

    def __call__(self, x, expert_ids, routing_weights, *, shared=None, apply_router_weight_on_input=False,
                 swiglu_limit=None):
        _check_modular_inputs(x, expert_ids, routing_weights, self.hidden, self.device,
                              bool(apply_router_weight_on_input), modular_dtypes(self.family, self.two_term),
                              input_weight_error=ValueError)
        limit = checked_swiglu_limit(None if swiglu_limit == inf else swiglu_limit)
        if x.shape[0] == 0:
            return x.new_empty((0, self.hidden), dtype=torch.bfloat16)
        shared = None if shared is None else shared.contiguous()
        return self._op(x.contiguous(), expert_ids, routing_weights, shared, *self._projection_args(),
                        *self._input_globals, bool(apply_router_weight_on_input),
                        inf if limit is None else limit)
