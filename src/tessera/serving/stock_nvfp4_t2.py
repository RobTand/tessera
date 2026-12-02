"""Bind the inspected stock NVFP4 expert method before vLLM shuffles its weights."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import wraps

from .backend import probed_platform_token
from .ext import STOCK_NVFP4_T2, STOCK_NVFP4_T2_OP
from .stock_interface import InspectedInterface, import_modules, match_modules, signature_parameters

_LOG = logging.getLogger(__name__)
_RUNTIME = STOCK_NVFP4_T2["qualified_runtime"]
_METHOD = STOCK_NVFP4_T2["overrides"]["method"]
_MODULES = tuple(_RUNTIME["source_digests"])
_IMAGE = InspectedInterface(_RUNTIME["runtime_image"], tuple(_RUNTIME["source_digests"].values()))


def _decline(reason):
    _LOG.info("Stock NVFP4 T2 declined: %s", reason)


@dataclass
class Binding:
    w13: tuple
    w2: tuple
    no_padding: torch.Tensor
    calls: torch.Tensor
    stages: torch.Tensor | None = None

    def enable_attestation(self):
        """Call before CUDA graph capture. Snapshots can read both tensors after replay."""
        if self.stages is None:
            self.calls = self.calls.new_zeros(4)
            self.stages = self.calls.new_zeros(4)

    @staticmethod
    def launch_identity():
        return dict(symbol=STOCK_NVFP4_T2_OP, decoder="stock_nvfp4_multi_term_t2",
                    activation_contract=STOCK_NVFP4_T2["activation_operator"], num_terms=2)


def _plane(tensor, shape, dtype, device):
    import torch

    return (isinstance(tensor, torch.Tensor) and tensor.shape == shape and tensor.dtype == dtype
            and tensor.device == device and tensor.is_contiguous() and not tensor.is_neg()
            and tensor.data_ptr() % 16 == 0)


def prepare(method, layer, runner):
    """Return the binding, or leave all stock parameters available for stock conversion."""
    import torch

    m = method.moe
    if (runner is None or runner.routed_experts is not layer or runner.shared_experts is not None
            or method.use_a16 or method.group_size != 16 or m.in_dtype != torch.bfloat16
            or not m.is_act_and_mul or m.has_bias or m.is_lora_enabled or m.use_ep
            or (m.tp_size, m.ep_size, m.dp_size, m.pcp_size, m.sp_size) != (1, 1, 1, 1, 1)
            or layer.expert_map_manager.num_fused_shared_experts or layer.apply_router_weight_on_input
            or getattr(layer.activation, "value", layer.activation) != "silu"
            or any(getattr(layer, key, None) is not None for key in
                   ("swiglu_limit", "swiglu_alpha", "swiglu_beta"))):
        return _decline("runner, parallelism or activation is unsupported")
    e, k, n = m.num_experts, m.hidden_dim, m.intermediate_size_per_partition
    if (not 1 <= m.experts_per_token <= e <= 4096 or m.num_logical_experts != e
            or m.num_local_experts != e or min(k, n) <= 0 or k % 64 or n % 64):
        return _decline("expert counts or projection widths are unsupported")
    q13 = getattr(layer, "w13_weight_packed", None)
    if q13 is None or not q13.is_cuda:
        return _decline("w13_weight_packed requires CUDA storage")
    dev = q13.device
    platform = probed_platform_token(dev, torch)
    if platform != _RUNTIME["platform"]:
        return _decline(f"platform {platform} is outside the measured scope")
    # The generic quantizer needs one FP32 residual per column and one warp-sum array.
    if 4 * max(k, n) + 32 > torch.cuda.get_device_properties(dev).shared_memory_per_block:
        return _decline("projection width exceeds block shared memory")
    weights = []
    for name, rows, width, gshape in (("w13", 2*n, k, (e, 2)), ("w2", k, n, (e,))):
        q = getattr(layer, name + "_weight_packed", None)
        s = getattr(layer, name + "_weight_scale", None)
        g = getattr(layer, name + "_weight_global_scale", None)
        if (not _plane(q, (e, rows, width//2), torch.uint8, dev)
                or not _plane(s, (e, rows, width//16), torch.float8_e4m3fn, dev)
                or not _plane(g, gshape, torch.float32, dev)):
            return _decline(f"{name} packed weights, scales or global scales have an unsupported layout")
        if name == "w13":
            if not torch.equal(g[:, 0], g[:, 1]):
                return _decline("gate and up global scales differ")
            g = g[:, 0]
        inverse = g.reciprocal()
        if not torch.all(torch.isfinite(inverse) & (inverse > 0)):
            return _decline(f"{name} reciprocal global scales must be finite and positive")
        weights.append((q, s.view(torch.uint8), inverse[:, None].expand(e, rows)))
    from .stock_nvfp4_native import bind

    from .telemetry import record_platform

    try:
        bind(dev)
    except (ImportError, OSError, RuntimeError) as exc:
        _LOG.warning("Stock NVFP4 T2 library unavailable: %s", exc)
        return None
    record_platform()
    return Binding(*weights, torch.empty(0, dtype=torch.bool, device=dev),
                   torch.empty(0, dtype=torch.int64, device=dev))


def _profile_output(original):
    # During profiling, IMG-N ShortConv returns finite states without filling output.
    # The custom op consumes output. Copy the states so active rows reach the finiteness check.
    @wraps(original)
    def forward(hidden_states, output):
        result = original(hidden_states=hidden_states, output=output)
        if result is not None:
            output.copy_(result)
        return result
    return forward


def install():
    modules, reason = import_modules(_MODULES)
    if modules is not None:
        _, reason = match_modules(modules, _MODULES, (_IMAGE,))
    if reason:
        _decline(reason)
        return False
    cls = getattr(modules[0], _METHOD)
    original = cls.process_weights_after_loading
    if getattr(original, "_stock_nvfp4_t2", False):
        return True
    if (original.__module__ != modules[0].__name__
            or signature_parameters(cls, "process_weights_after_loading") != ("self", "layer")
            or signature_parameters(cls, "get_fused_moe_quant_config") != ("self", "layer")
            or signature_parameters(cls, "apply") !=
               ("self", "layer", "x", "topk_weights", "topk_ids", "shared_experts", "shared_experts_input")
            or not isinstance(cls.is_monolithic, property)):
        _decline("stock method signatures differ from the inspected interface")
        return False
    from .telemetry import emit_route
    from .stock_nvfp4_native import run
    from vllm.config import get_current_vllm_config
    from vllm.forward_context import get_forward_context

    class Bound(cls):
        is_monolithic = False

        def get_fused_moe_quant_config(self, layer):
            return None

        def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
            if shared_experts is not None:
                raise ValueError("stock NVFP4 T2 cannot execute shared experts")
            b = self.stock_t2
            pad = get_forward_context().is_padding
            output = run(x, topk_ids, topk_weights, b.w13, b.w2,
                          b.no_padding if pad is None else pad[:x.shape[0]], b.calls, b.stages)
            launch = b.launch_identity()
            emit_route(layer, kind="routed_moe", policy="stock_nvfp4", symbol=launch["symbol"],
                       decoder=launch["decoder"], contract=launch["activation_contract"],
                       shape=str(tuple(x.shape)))
            return output

    @wraps(original)
    def loaded(self, layer):
        context = get_current_vllm_config().compilation_config.static_forward_context
        runner = context.get(layer.layer_name)
        binding = prepare(self, layer, runner) if type(self) in (cls, Bound) else None
        if binding is None:
            if type(self) is Bound:
                self.__class__ = cls
                del self.stock_t2
            return original(self, layer)
        for conv in context.values():
            if type(conv) is modules[3].ShortConv and "forward_cuda" not in vars(conv):
                conv.forward_cuda = _profile_output(conv.forward_cuda)
        self.stock_t2 = binding
        self.__class__ = Bound

    loaded._stock_nvfp4_t2 = True
    cls.process_weights_after_loading = loaded
    return True
