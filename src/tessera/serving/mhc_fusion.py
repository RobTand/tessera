"""One-pass mHC post + pre for GLM-5.3 prefill (#783): build, eligibility, install.

Stock vLLM runs each mHC site of a prefill chunk as three passes over the
residual stream (``mhc_post_tilelang_kernel``, DeepGEMM's
``sm120_tf32_hc_prenorm_gemm_impl`` at the split ``compute_num_split`` picks,
``mhc_pre_big_fuse_with_norm_tilelang_kernel``): 144 KiB per token per site
in the stock byte model, against an 80 KiB theoretical external-memory floor.
``csrc/mhc_fused.cu`` runs all three per token tile in one kernel. The design
assumes the GEMM and pre rereads hit L2; their cache locality and actual DRAM
traffic have not been measured.

**Identity.**  Every output -- residual, post mix, comb mix, layer input -- is
required to be bitwise equal to the stock sequence at the same split.  The
kernel restates the stock arithmetic (see its header and
``docs/design/mhc-fusion-783.md``); the gate is the GPU comparison in
``tests/test_mhc_fusion_cuda.py`` and ``experiments/mhc/mhc_fused_probe.py``.
The split is read at call time from ``tilelang_kernels.compute_num_split``,
as the stock sequence reads it.

**Install.**  ``TESSERA_GLM53_MHC_FUSED``: unset or ``0`` (default, stock) or
``1``.  The packaged contract must publish the override
(``stock_kernel_overrides``, kind ``model_method``) under that flag, naming
this loader and library, or the install refuses. On a Glm5Next serve with a
compatible method and dispatch interface,
:func:`install_mhc_fusion` rebinds ``Glm5NextDecoderLayer.hc_fused_post_pre``
to a wrapper that takes the fused kernel when :func:`decline_reason` is ``None``
and calls the stock method otherwise.  A shape the stock op sends to its
small-batch fused kernel (``mhc_fused_post_pre_split_config`` not ``None``),
any other dtype, layout or constant, or a missing DeepGEMM declines to stock
for that call. It never changes which split a call runs at. Historical
source and predicted build-path identities stamp in development mode under
D32; actual interface, shape, launch and safety checks remain active.
"""
from __future__ import annotations

import ctypes
import hashlib
import logging
import os
from pathlib import Path
import subprocess
import threading
from typing import Any, Callable

from tessera.dev_mode import NOT_COMPUTED, dev_mode_enabled, seal_check
from .stock_interface import (InspectedInterface, import_modules, match_modules,
                              signature_parameters, stock_attribute)

_log = logging.getLogger(__name__)

HC_MULT = 4
HIDDEN = 4096
NMIX = HC_MULT * 2 + HC_MULT * HC_MULT
#: Token tiles are whole m16 MMA tiles, at most ``TM_MAX`` (``csrc/mhc_fused.cu``) tokens.
TILE_QUANTUM = 16
TILE_MAX = 64

MODULE_PREFIX = "tessera_mhc_fused_"
SOURCE = "mhc_fused.cu"
#: TileLang compiles the stock post/pre with ``-O3`` and no fast math (pass config
#: ``tl.enable_fast_math`` defaults off); the stock SASS has IEEE division and full
#: ``expf``. Matching that is part of the arithmetic contract; no fast math here.
def build_flags(token: str) -> tuple[str, ...]:
    from .backend import offload_flags

    if not token.startswith("sm_") or int(token[3:]) < 80:
        raise ValueError(f"mHC TF32 MMA and cp.async require sm_80 or later, got {token}")
    # Keep the original GB10 flags so its build ID and cache key stay identical.
    return ("-O3", "-std=c++17", "--threads", "1",
            *offload_flags(token, joined=True, arch_specific=token == "sm_121"))


#: The vLLM modules the rebind reads or replaces, in digest order.
MODULES = (
    "vllm.models.glm5next.common.model",
    "vllm.model_executor.layers.mhc",
    "vllm.model_executor.kernels.mhc.tilelang",
    "vllm.model_executor.kernels.mhc.tilelang_kernels",
    "vllm.utils.deep_gemm",
)

#: sha256 of each module in MODULES order, read inside
#: localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a
#: (vLLM 0.30.1rc1.dev336+gaf5b4857e, nightly-20260929).
_INTERFACES = (
    InspectedInterface("nightly-20260929", (
        "9ad4952e048bdec4991327e2877fae8d1385743a371bf69a2de90610d4d3b68e",
        "433d750a4d669ad468679b1faf0a3f1e846410198fb4a1eeee2d14cfe55e6a55",
        "204e19209db5b19eb3dd25ea6ae10c84425dee02ef5bc896eca3f83da6149a8e",
        "61a384a091344d8207a04b2b7c74d30a81626eec4c068cf1dd034699cbfc34b5",
        "3c6652c4fcf2a6aa2e8c95d52056c2d86355a057d1234715b2d4b14c052dfc61",
    )),
)


FLAG = "TESSERA_GLM53_MHC_FUSED"
#: What the override replaces, as the contract's ``model_method`` kind names it.
STOCK_OBJECT = {
    "method": "vllm.models.glm5next.common.model.Glm5NextDecoderLayer.hc_fused_post_pre",
    "kernels": "mhc_post_tilelang_kernel+sm120_tf32_hc_prenorm_gemm_impl+"
               "mhc_pre_big_fuse_with_norm_tilelang_kernel",
}


def enabled() -> bool:
    from . import flags

    return flags.latched_bool(FLAG, meaning="the fused mHC post/pre kernel (#783)")


# ------------------------------------------------------------------ build and load


_INPUT_NAMES = ("x", "residual", "post", "comb", "fn", "scale", "base", "norm_w")


class _Params(ctypes.Structure):
    """``tessera_mhc::Params`` field for field."""

    _fields_ = [(name, ctypes.c_void_p) for name in (
        *_INPUT_NAMES,
        "residual_out", "post_mix", "comb_mix", "layer_input", "part", "sqrsum")] + [
        ("tokens", ctypes.c_int), ("splits", ctypes.c_int),
        ("rms_eps", ctypes.c_float), ("pre_eps", ctypes.c_float), ("sinkhorn_eps", ctypes.c_float),
        ("post_mult", ctypes.c_float), ("norm_eps", ctypes.c_float), ("sinkhorn_repeat", ctypes.c_int),
        ("clocks", ctypes.c_void_p), ("tm", ctypes.c_int)]


def source_path() -> Path:
    from . import ext

    return Path(ext.csrc_dir()) / SOURCE


class MhcFusedLibrary:
    """The JIT-built kernel, identified by its source, flags and compiler."""

    def __init__(self, build_directory: str | None = None):
        from . import ext

        ext.refuse_build("tessera_mhc_fused")
        import torch
        from torch.utils.cpp_extension import load

        from .backend import probed_platform_token

        nvcc = ext._nvcc_for_build()
        if not nvcc or not ext.toolchain_report(torch)["complete"]:
            raise RuntimeError("mHC fusion build requires the complete resolved CUDA/ninja toolchain")
        self.flags = build_flags(probed_platform_token(None, torch))
        self.nvcc_version = subprocess.check_output([nvcc, "--version"], text=True)
        source = source_path()
        self.source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
        self.build_id = hashlib.sha256(
            (self.source_sha256 + repr(self.flags) + self.nvcc_version).encode()).hexdigest()
        self.name = f"{MODULE_PREFIX}{self.build_id[:16]}"
        cache_name = ext.guarded_build_name("tessera_mhc_fused")
        if build_directory is None:
            from torch.utils.cpp_extension import _get_build_directory

            base_dir = _get_build_directory(cache_name, verbose=False)
        else:
            base_dir = Path(build_directory) / cache_name
        with ext.jit_build_directory(base_dir) as workspace:
            predicted_path = Path(workspace) / f"{self.name}.so"
            built = load(name=self.name, sources=[str(source)], build_directory=workspace,
                         extra_cuda_cflags=list(self.flags), extra_cflags=["-O3"],
                         is_python_module=False, verbose=False)
        seal_check("predicted mHC library path", predicted_path.resolve(), Path(built).resolve(),
                   where=__name__,
                   refusal=lambda: RuntimeError(f"JIT returned {built}, not the declared {predicted_path}"))
        self.library_path = Path(built)
        self.path = str(self.library_path)
        lib = ctypes.CDLL(str(built))
        self._launch = lib.tessera_mhc_fused_post_pre
        self._launch.argtypes = [ctypes.POINTER(_Params), ctypes.c_int, ctypes.c_void_p]
        self._launch.restype = ctypes.c_int

    def launch(self, params: _Params, grid: int, stream: int) -> None:
        err = self._launch(ctypes.byref(params), int(grid), ctypes.c_void_p(stream))
        if err:
            raise RuntimeError(f"tessera mHC fused kernel launch failed: cudaError {err}")


_LIBRARY: MhcFusedLibrary | None = None
_LIBRARY_LOCK = threading.Lock()


def library() -> MhcFusedLibrary:
    global _LIBRARY
    with _LIBRARY_LOCK:
        if _LIBRARY is None:
            _LIBRARY = MhcFusedLibrary()
        return _LIBRARY


def default_grid(torch: Any, device: Any) -> int:
    """One persistent CTA per SM: the kernel's register use admits one 256-thread CTA per SM.

    ``TESSERA_MHC_FUSED_CTAS`` overrides it for measurement only.
    """
    override = os.environ.get("TESSERA_MHC_FUSED_CTAS")
    if override:
        return max(1, int(override))
    return torch.cuda.get_device_properties(device).multi_processor_count


def tile_tokens(tokens: int, ctas: int) -> int:
    """Tokens per tile: 32 when that, and not 16, covers the site in one wave of CTAs; else 16.

    Measured on GB10 (PB ``286a7d3b``, attn and ffn): a tile's GEMM costs
    143 us at 16 rows, 173 at 32, 315-391 at 48 and 548 at 64 -- beyond two
    m16 tiles per CTA the TF32 chains stop overlapping -- and a site pays its
    post, GEMM and pre once per wave.  So a second m16 tile is worth it only
    when it removes a wave: at 1024 tokens on 48 SMs, 32-row tiles run 0.583 /
    0.579 ms/site against 0.681 / 0.680 at 16 (stock 0.605 / 0.615).  When a
    site takes several waves anyway, CTAs drift apart and one's GEMM overlaps
    another's DRAM stream, and 16-row tiles win (2048 tokens: 1.206 ms at 16,
    1.303 at 32; 8192: 4.557 at 16, 5.128 at 32).
    """
    quantum_waves = -(-tokens // (TILE_QUANTUM * max(1, ctas)))
    pair_waves = -(-tokens // (2 * TILE_QUANTUM * max(1, ctas)))
    return 2 * TILE_QUANTUM if quantum_waves > 1 and pair_waves == 1 else TILE_QUANTUM


# ------------------------------------------------------------------ the call


def _negative_view_reason(inputs) -> str | None:
    for name, tensor in zip(_INPUT_NAMES, inputs, strict=True):
        if tensor.is_neg():
            return f"{name} is a negative view"
    return None


def decline_reason(x: Any, residual: Any, post_layer_mix: Any, comb_res_mix: Any, fn: Any,
                   hc_scale: Any, hc_base: Any, sinkhorn_repeat: int, norm_weight: Any,
                   kernels: Any, deep_gemm: Any) -> str | None:
    """Why this call must run the stock op; ``None`` when the fused kernel computes it exactly."""
    import torch

    if norm_weight is None:
        return "no fused norm"
    if residual.dim() < 2 or tuple(residual.shape[-2:]) != (HC_MULT, HIDDEN):
        return f"residual streams {tuple(residual.shape[-2:])}, kernel is ({HC_MULT}, {HIDDEN})"
    tokens = residual.numel() // (HC_MULT * HIDDEN)
    if tokens == 0:
        return "no tokens"
    if kernels.mhc_fused_post_pre_split_config(tokens, HIDDEN, HC_MULT) is not None:
        return "stock small-batch fused kernel"
    if not deep_gemm.is_deep_gemm_supported():
        return "stock pre-norm GEMM is not DeepGEMM's"
    # The kernel runs a call's splits one after another in each chain, which
    # stock runs as parallel CTAs: at split 6 it measured 1.5-2x slower than
    # stock (256@512 0.220 vs 0.102 ms, 512 0.343 vs 0.222; PB 286a7d3b), at
    # split 1 faster.  Exact, but not worth taking; read at call time, so an
    # exact-SP shard is judged at the full batch's split.
    if kernels.compute_num_split(64, HC_MULT * HIDDEN, -(-tokens // 64)) != 1:
        return "stock split > 1 (its splits run in parallel there)"
    if sinkhorn_repeat < 1:
        return "sinkhorn_repeat < 1"
    expect = ((x, torch.bfloat16, tokens * HIDDEN), (residual, torch.bfloat16, tokens * HC_MULT * HIDDEN),
              (post_layer_mix, torch.float32, tokens * HC_MULT),
              (comb_res_mix, torch.float32, tokens * HC_MULT * HC_MULT),
              (fn, torch.float32, NMIX * HC_MULT * HIDDEN), (hc_scale, torch.float32, 3),
              (hc_base, torch.float32, NMIX), (norm_weight, torch.bfloat16, HIDDEN))
    for tensor, dtype, numel in expect:
        if not tensor.is_cuda or tensor.dtype != dtype or tensor.numel() != numel \
                or not tensor.is_contiguous() or tensor.device != residual.device:
            return "dtype, device, layout or size is not the kernel's"
    for name, tensor in (("x", x), ("residual", residual), ("fn", fn), ("norm_weight", norm_weight)):
        if tensor.data_ptr() % 16:
            return f"{name} requires 16-byte alignment"
    return _negative_view_reason(tensor for tensor, _, _ in expect)


def fused_post_pre(lib: MhcFusedLibrary, kernels: Any, x: Any, residual: Any, post_layer_mix: Any,
                   comb_res_mix: Any, fn: Any, hc_scale: Any, hc_base: Any, rms_eps: float,
                   hc_pre_eps: float, hc_sinkhorn_eps: float, hc_post_mult_value: float,
                   sinkhorn_repeat: int, norm_weight: Any, norm_eps: float,
                   grid: int | None = None, clocks: Any = None,
                   tile: int | None = None) -> tuple[Any, Any, Any, Any]:
    """``mhc_fused_post_pre_tilelang``'s outputs from one kernel (caller has checked eligibility).

    ``clocks`` (diagnostic): an int64 CUDA tensor of ``tiles * 5`` that receives each
    tile's phase-boundary ``%globaltimer`` stamps.  ``grid`` and ``tile`` override
    the CTA count and tile height for measurement; neither changes any output bit.
    """
    import torch

    inputs = (x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base, norm_weight)
    reason = _negative_view_reason(inputs)
    if reason:
        raise ValueError(reason)
    outer = residual.shape[:-2]
    tokens = residual.numel() // (HC_MULT * HIDDEN)
    # The stock rule, read now.
    splits = kernels.compute_num_split(64, HC_MULT * HIDDEN, -(-tokens // 64))
    dev = residual.device
    residual_cur = torch.empty((tokens, HC_MULT, HIDDEN), dtype=torch.bfloat16, device=dev)
    post_mix = torch.empty((tokens, HC_MULT), dtype=torch.float32, device=dev)
    comb_mix = torch.empty((tokens, HC_MULT * HC_MULT), dtype=torch.float32, device=dev)
    layer_input = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
    part = torch.empty((splits, tokens, NMIX), dtype=torch.float32, device=dev)
    sqrsum = torch.empty((splits, tokens), dtype=torch.float32, device=dev)
    params = _Params(
        *(tensor.data_ptr() for tensor in inputs),
        residual_cur.data_ptr(), post_mix.data_ptr(), comb_mix.data_ptr(), layer_input.data_ptr(),
        part.data_ptr(), sqrsum.data_ptr(), tokens, int(splits),
        rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, norm_eps, int(sinkhorn_repeat),
        None, 0)
    ctas = grid if grid is not None else default_grid(torch, dev)
    params.tm = tile if tile is not None else tile_tokens(tokens, ctas)
    tiles = -(-tokens // params.tm)
    if clocks is not None:
        if (not isinstance(clocks, torch.Tensor) or not clocks.is_cuda or clocks.device != dev
                or clocks.dtype != torch.int64 or not clocks.is_contiguous()
                or clocks.numel() < tiles * 5 or clocks.data_ptr() % 8):
            raise ValueError(f"clocks requires at least {tiles * 5} contiguous int64 elements "
                             f"on {dev} with 8-byte alignment")
        if clocks.is_neg():
            raise ValueError("clocks is a negative view")
        params.clocks = clocks.data_ptr()
    with torch.cuda.device(dev):
        lib.launch(params, min(tiles, ctas), torch.cuda.current_stream(dev).cuda_stream)
    return (residual_cur.view(*outer, HC_MULT, HIDDEN), post_mix.view(*outer, HC_MULT, 1),
            comb_mix.view(*outer, HC_MULT, HC_MULT), layer_input.view(*outer, HIDDEN))


def make_hc_fused_post_pre(stock: Callable, op_cls: Any, lib_getter: Callable[[], MhcFusedLibrary],
                           kernels: Any, deep_gemm: Any) -> Callable:
    """The rebound ``Glm5NextDecoderLayer.hc_fused_post_pre``: fused when exact, else stock.

    The layer method is the hook, not ``MHCFusedPostPreOp.forward_cuda``: a
    ``CustomOp`` binds its forward when it is constructed, while the layer
    method is looked up on every call (by the stock forward and the SP one
    alike).  A layer whose op does not dispatch to the stock ``forward_cuda``
    (a disabled custom op, another platform) keeps the stock method.
    """

    def hc_fused_post_pre(self, x, residual, post, comb, hc_fn, hc_scale, hc_base,
                          norm_weight=None, norm_eps=0.0):
        op = self.mhc_fused_post_pre_op
        bound = getattr(op, "_forward_method", None)
        why = None if getattr(bound, "__func__", None) is op_cls.forward_cuda else "op not on forward_cuda"
        if why is None:
            why = decline_reason(x, residual, post, comb, hc_fn, hc_scale, hc_base,
                                 self.mhc_sinkhorn_iterations, norm_weight, kernels, deep_gemm)
        if why is not None:
            return stock(self, x, residual, post, comb, hc_fn, hc_scale, hc_base,
                         norm_weight=norm_weight, norm_eps=norm_eps)
        return fused_post_pre(lib_getter(), kernels, x, residual, post, comb, hc_fn, hc_scale, hc_base,
                              self.rms_norm_eps, self.hc_eps, self.hc_eps, self.mhc_post_mult_value,
                              self.mhc_sinkhorn_iterations, norm_weight, norm_eps)

    hc_fused_post_pre._tessera_mhc_fused = True  # type: ignore[attr-defined]
    return hc_fused_post_pre


_DECIDED: dict = {}


def install_mhc_fusion(config: Any) -> bool:
    """Rebind ``Glm5NextDecoderLayer.hc_fused_post_pre`` on an inspected serve; True when active."""
    if not enabled():
        return False
    from . import contract

    refusal = contract.stock_kernel_override_refusal(FLAG, kind="model_method", overrides=STOCK_OBJECT,
                                                     loaded_by=__name__, library_prefix=MODULE_PREFIX)
    if refusal:
        raise RuntimeError(refusal)
    from .glm53_interface import cached_install

    return cached_install(_DECIDED, id(config), config, _install_mhc_fusion)


def _install_mhc_fusion(config: Any) -> bool:
    from .glm53_interface import is_glm5next

    reasons = [] if config is not None and is_glm5next(config) else ["not a Glm5Next model"]
    modules = None
    if not reasons:
        modules, why = import_modules(MODULES)
        if modules is None:
            reasons = [why]
        else:
            if dev_mode_enabled():
                seal_check("recorded stock mHC source", tuple(i.digests for i in _INTERFACES),
                           NOT_COMPUTED, where=__name__)
                interface_name = "development mode; source identity not checked"
            else:
                interface, why = match_modules(modules, MODULES, _INTERFACES)
                if interface is None:
                    reasons = [why]
                else:
                    interface_name = interface.name
            if not reasons:
                model, layers, _tilelang, kernels, deep_gemm = modules
                cls = stock_attribute(model, "Glm5NextDecoderLayer")
                op = stock_attribute(layers, "MHCFusedPostPreOp")
                method = stock_attribute(cls, "hc_fused_post_pre")
                if not getattr(method, "_tessera_mhc_fused", False) and signature_parameters(
                        cls, "hc_fused_post_pre") != (
                        "self", "x", "residual", "post", "comb",
                        "hc_fn", "hc_scale", "hc_base", "norm_weight", "norm_eps"):
                    reasons = ["stock mHC method signature differs"]
                elif not callable(stock_attribute(op, "forward_cuda")) or any(
                        not callable(stock_attribute(owner, name)) for owner, name in (
                            (kernels, "compute_num_split"), (kernels, "mhc_fused_post_pre_split_config"),
                            (deep_gemm, "is_deep_gemm_supported"))):
                    reasons = ["stock mHC dispatch interface unavailable"]
    if reasons:
        _log.warning("tessera.mhc_fusion: declined, stock mHC: %s", "; ".join(reasons))
        return False
    model, layers, _tilelang, kernels, deep_gemm = modules
    cls = model.Glm5NextDecoderLayer
    if not getattr(cls.hc_fused_post_pre, "_tessera_mhc_fused", False):
        cls.hc_fused_post_pre = make_hc_fused_post_pre(cls.hc_fused_post_pre, layers.MHCFusedPostPreOp,
                                                       library, kernels, deep_gemm)
    _log.warning("tessera.mhc_fusion: installed (interface %s): split-k mHC sites run one fused "
                 "post/GEMM/pre kernel, bitwise to stock at the stock split", interface_name)
    return True
