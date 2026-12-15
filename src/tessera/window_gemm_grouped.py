"""The grouped window GEMM: many experts, one launch, device-side routing.

WHAT IT SERVES.  A stack of window units (BF16 value family or FP8 E4M3
family) with per-expert tables, rate runs and row-cut history, computed
against one activation batch under a token->expert routing.  Every expert's
weight tile is decoded inside the kernel from its own packed planes and kept
in registers/SMEM; no decoded expert weight ever reaches global memory.

DEVICE-SIDE ROUTING.  ``__call__`` builds the token->expert CSR with device
operations only: a fixed-size ``scatter_add_`` histogram (never ``bincount``,
whose CUDA output size is data-dependent and synchronises), a stable
``argsort`` of the flat route ids, and a cumsum over the fixed ``[E]``
histogram.  One grid over ``(expert, N block, M block)`` follows; a block
whose token range is empty returns before decoding anything, and every
program gathers its tokens by index.  There is no CPU loop over tokens or
experts and no synchronisation in the forward.

MODES (matching vLLM's ``TopKWeightAndReduce`` semantics).

* ``preserve=True`` -- route-preserving first projection: fp32 accumulation,
  one bf16 output per route, shape ``[T, top_k, rows]``.  With
  ``apply_router_weight_on_input=True`` the route weight multiplies this
  projection's fp32 accumulator -- vLLM's gemm1 ``MUL_ROUTED_WEIGHT``
  placement, which is the input-weight semantics up to rounding; otherwise
  the weight belongs to the reduction stage.
* ``preserve=False`` (default) -- reduction: fp32 accumulation, the route
  weight applied to the fp32 accumulator unless ``apply_router_weight_on_input``
  (the input then already carries it), summed into ``[T, rows]`` with atomics
  and cast once to bf16.  ``route_input=True`` indexes ``x`` by route instead
  of by token, so the down projection of a two-stage MoE consumes the
  per-route activations directly and still reduces over ``top_k``.
  ``round_routes=True`` rounds each route's down output to bf16 *before* the
  atomic reduction, which is the stock runtime boundary (vLLM's bf16 cache13
  plus ``moe_sum``); without it the whole reduction stays fp32 and rounds
  once, a different arithmetic for the same weights.
* Both modes apply the family epilogues on the fp32 accumulator: the BF16
  row scale multiplies it once per output; FP8 computes
  ``y = acc * a_scale[t] * w_scale[e, n]``
  under vLLM's native per-token quantizer.  The dense
  ``window_gemm`` runs the same epilogue, which is what the BF16 route
  serves for both its dense and its routed modules (tessera#614).

``preserve`` + a per-route activation + ``reduce`` is the two-stage MoE shape
(gate/up -> activation -> down); the module itself never assumes that a sum
of linears can stand in for the activation.  The placement follows vLLM's own
fused path rather than an algebraic equivalent: in
``model_executor/layers/fused_moe/fused_moe.py`` gemm1 is dispatched with
``apply_router_weight_on_input`` and each kernel multiplies the fp32
accumulator by the route weight when ``MUL_ROUTED_WEIGHT`` is set -- before
the nonlinear activation and before the next A-side quant -- while gemm2 is
dispatched with ``not apply_router_weight_on_input``; and
``topk_weight_and_reduce.py`` weights the per-route outputs only when the
input did not already carry the weights, then sums.  A combination this
module does not serve fails closed (``preserve`` with ``route_input`` is two
different stages) rather than silently changing the placement.

VALIDATION BOUNDARY.  Constants are validated once in
``prepare_grouped_window_gemm``; the forward checks cheap metadata only
(rank, width, dtype, device, contiguity, ``T`` agreement) and never reads a
tensor back to the host.  Routing ids are per-forward: ``routing_ids_ok`` is
a device predicate the caller inspects on its own schedule; a bad id is not
silently dropped (``scatter_add_`` refuses it on device).
"""
from __future__ import annotations

import dataclasses
from typing import Sequence

import torch
import triton
import triton.language as tl

from .errors import GrammarError
from .manifest import require_mx_scale_group_k
from .kernel_buffers import require_kernel_buffers
from .kernel_window_gemv import WindowGemvUnit
from .e2m1_scale_groups import scale_group_reason, scale_plane_offsets
from .window_geometry import TILE_ROWS, require_block_sizes, require_window_geometry
from .window_gemm import (
    _decode_e4m3_bytes,
    _load_activation_tile,
    e4m3_fp16_lut,
    prepare_window_gemm,
    require_runs_and_perm,
    uses_fp16_e4m3_operands,
)

__all__ = ["prepare_grouped_window_gemm", "PreparedGroupedWindowGemm", "routing_ids_ok"]


@triton.jit
def _grouped_window_gemm_kernel(
    words_all, table_all, codes_all, native_all, x_ptr, out_ptr,
    scale_all, a_scale_ptr, rw_ptr, flat_ptr, offset_ptr,
    runs_all, init_all, has_init_ptr,
    word_off_ptr, tile_words_ptr, total_words_ptr, run_off_ptr, perm_ptr,
    rows, cols, E, P, top_k,
    e4m3_lut_ptr,
    L: tl.constexpr, TILE: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    FP8: tl.constexpr, FP8_AS_F16: tl.constexpr, PRESERVE: tl.constexpr,
    MUL_WEIGHT: tl.constexpr, ROUTE_INPUT: tl.constexpr,
    ROUND_ROUTES: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    pid_m = tl.program_id(2).to(tl.int64)

    start = tl.load(offset_ptr + e)
    end = tl.load(offset_ptr + e + 1)

    if pid_m * BM < end - start:
        pos = start + pid_m * BM + tl.arange(0, BM)
        live_tok = pos < end
        safe_pos = tl.minimum(pos, P - 1)
        flat = tl.load(flat_ptr + safe_pos, mask=live_tok, other=0).to(tl.int64)
        tok = flat // top_k
        rw = tl.load(rw_ptr + safe_pos, mask=live_tok, other=0.0)

        n0 = pid_n * BN
        g = n0 // TILE
        t = (n0 % TILE).to(tl.int32)
        offs_n = n0 + tl.arange(0, BN)
        live_n = offs_n < rows

        word_off = tl.load(word_off_ptr + e).to(tl.int64)
        tile_words = tl.load(tile_words_ptr + e)
        total_words = tl.load(total_words_ptr + e)
        run_off = tl.load(run_off_ptr + e).to(tl.int64)
        n_runs = tl.load(run_off_ptr + e + 1) - run_off
        has_init = tl.load(has_init_ptr + e)
        words = words_all + word_off

        rows_v = tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)

        for r in range(n_runs):
            run = runs_all + (run_off + r) * 4
            rate = tl.load(run)
            col0 = tl.load(run + 1)
            ncols = tl.load(run + 2).to(tl.int64)
            word0 = tl.load(run + 3)
            CHUNK = 16 * rate
            tile_base = g * tile_words + word0

            for c0 in range(0, ncols, BK):
                offs_k = c0 + tl.arange(0, BK)
                live_k = offs_k < ncols
                live_k2 = live_k[:, None]
                kglob = col0 + offs_k
                base = tile_base + offs_k * CHUNK

                qq = (t + 1 + rows_v) * rate
                length = tl.where((has_init != 0) | (g > 0), L, tl.minimum(qq, L))
                qb = qq - L
                neg = qb < 0
                wi = tl.where(neg, -1, qb >> 5)
                d1 = wi + 1
                shift = 64 - qq + 32 * wi

                prev_off = -tile_words + CHUNK - 1
                idx_prev = base[:, None] + prev_off
                idx_norm = base[:, None] + wi[None, :]
                idx1 = base[:, None] + d1[None, :]
                live_prev = live_k2 & (g > 0) & (idx_prev >= 0) & (idx_prev < total_words)
                live_norm = live_k2 & (idx_norm >= 0) & (idx_norm < total_words)
                live1 = live_k2 & (idx1 >= 0) & (idx1 < total_words)
                w0_prev = tl.load(words + idx_prev, mask=live_prev, other=0).to(tl.int64) & 0xFFFFFFFF
                w0_norm = tl.load(words + idx_norm, mask=live_norm, other=0).to(tl.int64) & 0xFFFFFFFF
                w0_init = tl.load(init_all + e * cols + kglob, mask=live_k, other=0).to(tl.int64) & 0xFFFFFFFF
                w0 = tl.where(neg[None, :] & (g == 0), w0_init[:, None],
                              tl.where(neg[None, :], w0_prev, w0_norm))
                w1 = tl.load(words + idx1, mask=live1, other=0).to(tl.int64) & 0xFFFFFFFF

                combined = (w0 << 32) | w1
                state = (combined >> shift[None, :]) & ((1 << length) - 1)[None, :]

                if FP8:
                    code = tl.load(codes_all + e * (1 << L) + state, mask=live_k2, other=0)
                    byte = tl.load(native_all + e * 256 + code.to(tl.int32), mask=live_k2, other=0)
                    val = _decode_e4m3_bytes(byte, e4m3_lut_ptr, live_k2, FP8_AS_F16)
                else:
                    val = tl.load(table_all + e * (1 << L) + state, mask=live_k2, other=0.0)

                kcol = tl.load(perm_ptr + e * cols + kglob, mask=live_k, other=0)
                if ROUTE_INPUT:
                    xrow = flat
                else:
                    xrow = tok
                xk = _load_activation_tile(
                    x_ptr, e4m3_lut_ptr, xrow[:, None] * cols + kcol[None, :],
                    live_tok[:, None] & live_k[None, :], FP8_AS_F16,
                )
                acc += tl.dot(xk, val, out_dtype=tl.float32)

        wscale = tl.load(scale_all + e * rows + offs_n, mask=live_n, other=0.0)
        contrib = acc * wscale[None, :]
        if FP8:
            if ROUTE_INPUT:
                a_s = tl.load(a_scale_ptr + flat, mask=live_tok, other=0.0)
            else:
                a_s = tl.load(a_scale_ptr + tok, mask=live_tok, other=0.0)
            # Stock's Triton kernel computes ``accumulator * a_scale * b_scale``
            # left to right (fused_moe.py); keep the same fp32 operation order.
            contrib = (acc * a_s[:, None]) * wscale[None, :]
        if MUL_WEIGHT:
            contrib = contrib * rw[:, None]      # vLLM multiplies the fp32 accumulator
        if PRESERVE:
            tl.store(
                out_ptr + flat[:, None] * rows + offs_n[None, :],
                contrib.to(tl.bfloat16), mask=live_tok[:, None] & live_n[None, :],
            )
        else:
            if ROUND_ROUTES:
                # the stock runtime boundary: each route's down output is
                # rounded to the compute dtype before the reduction, exactly
                # what vLLM's cache13 (bf16) + moe_sum performs
                contrib = contrib.to(tl.bfloat16).to(tl.float32)
            tl.atomic_add(
                out_ptr + tok[:, None] * rows + offs_n[None, :],
                contrib, mask=live_tok[:, None] & live_n[None, :],
            )

@dataclasses.dataclass(frozen=True)
class PreparedGroupedWindowGemm:
    """The frozen stack: SoA planes, per-expert headers, geometry."""

    words_all: torch.Tensor
    table_all: torch.Tensor | None
    codes_all: torch.Tensor | None
    native_all: torch.Tensor | None
    scale_all: torch.Tensor
    runs_all: torch.Tensor | None
    init_all: torch.Tensor
    has_init: torch.Tensor
    word_off: torch.Tensor | None
    tile_words: torch.Tensor | None
    total_words: torch.Tensor | None
    run_off: torch.Tensor | None
    perm_all: torch.Tensor | None
    rows: int
    cols: int
    experts: int
    window_bits: int
    family: str
    block_m: int
    block_n: int
    block_k: int
    quantizer: str | None = "native"
    #: The resident word order of ``words_all`` (``kernel_window_gemv``
    #: ``WORD_LAYOUT_*``).  The compact Triton kernel reads the legacy
    #: ``[column][chunk]`` order only; a stack in any other order is refused
    #: at ``__call__`` rather than mis-read.
    word_layout: str = "legacy"
    #: The ``e2m1`` family's scale (E2M1x2 window body over LUT16): per expert,
    #: the nibble plane (uint8 ``[E, rows * cols / (2 * half)]``), the
    #: 16-entry UE4M3 table (uint8 ``[E, 16]``) and the fp32 global.  ``None``
    #: on the other two families, whose scale is ``scale_all``.
    scale_plane_all: "torch.Tensor | None" = None
    scale_lut_all: "torch.Tensor | None" = None
    global_all: "torch.Tensor | None" = None
    half: int = 16
    # Mixed widths use one flat scale plane. Only Python holds the widths.
    expert_halves: tuple[int, ...] | None = None
    mx_scale_all: torch.Tensor | None = None
    scale_group_k: int | None = None
    expert_scale_group_ks: tuple[int, ...] | None = None

    def __post_init__(self):
        require_block_sizes(self.block_m, self.block_n, self.block_k)

    @property
    def device(self) -> torch.device:
        return self.words_all.device

    def __call__(self, x: torch.Tensor,
                 expert_ids: torch.Tensor,
                 routing_weights: torch.Tensor,
                 a_scale: torch.Tensor | None = None,
                 out: torch.Tensor | None = None,
                 *,
                 preserve: bool = False,
                 apply_router_weight_on_input: bool = False,
                 route_input: bool = False,
                 round_routes: bool = False) -> torch.Tensor:
        if self.mx_scale_all is not None:
            raise GrammarError("the grouped Triton GEMM cannot execute E4M3 MX")
        if self.perm_all is None:
            raise GrammarError(
                "this native projection retired its compact planes; "
                "only its already-prepared fused owner can execute it")
        if self.family == "e2m1":
            raise GrammarError(
                "the e2m1 family has no grouped Triton GEMM; its stacks are served by the "
                "fused routed window lane (tessera.routed_fused) only")
        from .kernel_window_gemv import require_legacy_word_layout
        require_legacy_word_layout(self.word_layout, "the compact Triton grouped GEMM")
        if x.dim() != 2 or x.shape[1] != self.cols or x.device != self.device:
            raise GrammarError(
                f"x must be a [T, {self.cols}] tensor on {self.device}, got "
                f"{tuple(x.shape)} on {x.device}"
            )
        if not x.is_contiguous():
            raise GrammarError("x must be contiguous; the kernel indexes it with one stride")
        if expert_ids.dim() != 2 or routing_weights.shape != expert_ids.shape:
            raise GrammarError("expert_ids and routing_weights must share [T, top_k]")
        if expert_ids.device != self.device or routing_weights.device != self.device:
            raise GrammarError("routing tensors must live on the compute device")
        t_tokens, top_k = expert_ids.shape
        if preserve and route_input:
            raise GrammarError(
                "preserve mode and route_input describe two different stages: a "
                "route-preserving projection takes token-indexed input"
            )
        expected_rows = t_tokens * top_k if route_input else t_tokens
        if x.shape[0] != expected_rows:
            raise GrammarError(
                f"x has {x.shape[0]} rows, the routing calls for {expected_rows} "
                f"({'route' if route_input else 'token'}-indexed input)"
            )
        require_kernel_buffers(vars(self) | dict(x=x, a_scale=a_scale, expert_ids=expert_ids,
                                                 routing_weights=routing_weights), out=out)
        if t_tokens == 0:
            shape = (0, top_k, self.rows) if preserve else (0, self.rows)
            return torch.empty(shape, dtype=torch.bfloat16, device=self.device)

        if self.family == "value":
            if x.dtype != torch.bfloat16 or a_scale is not None:
                raise GrammarError("the value family takes a bf16 x and no activation scale")
            xq = x
            fp8 = False
        else:
            if x.dtype == torch.float8_e4m3fn:
                if a_scale is None:
                    raise GrammarError(
                        "an fp8 x must carry its per-token activation scale; a bare fp8 "
                        "or bf16 activation would change the contract"
                    )
                a_scale = a_scale.reshape(-1)
                if a_scale.numel() != expected_rows or a_scale.dtype != torch.float32 \
                        or a_scale.device != self.device:
                    raise GrammarError(
                        f"a_scale must be fp32 [{expected_rows}] on {self.device} "
                        f"({'route' if route_input else 'token'}-indexed input)"
                    )
                if not a_scale.is_contiguous():
                    raise GrammarError(
                        "a_scale must be contiguous after flattening; the kernel reads it "
                        "with one stride"
                    )
                xq = x
            else:
                if x.dtype != torch.bfloat16:
                    raise GrammarError(f"the E4M3 family takes bf16 or fp8 x, got {x.dtype}")
                if a_scale is not None:
                    raise GrammarError("a_scale belongs with a prequantized fp8 x")
                if self.quantizer != "native":
                    raise GrammarError(
                        "this bundle was prepared without a quantizer; pass the "
                        "prequantized fp8 activation together with its per-token scale"
                    )
                from .serving.native_ops import native_fp8_quant
                xq, s = native_fp8_quant(x)
                a_scale = s.reshape(-1)
            fp8 = True

        ids = expert_ids.reshape(-1)
        if ids.dtype not in (torch.int32, torch.int64):
            raise GrammarError("expert_ids must be int32 or int64")
        ids = ids.to(torch.int64)
        p = int(ids.numel())
        shape = (t_tokens, top_k, self.rows) if preserve else (t_tokens, self.rows)
        dtype = torch.bfloat16 if preserve else torch.float32
        result = torch.empty(shape, dtype=dtype, device=self.device) if out is None else out
        fp8_as_f16 = fp8 and uses_fp16_e4m3_operands(self.device)
        e4m3_lut = e4m3_fp16_lut(self.device) if fp8_as_f16 else self.scale_all
        if out is not None:
            if out.shape != shape or out.dtype != dtype or out.device != self.device:
                raise GrammarError(f"out must be {dtype} {shape} on {self.device}")
            if not out.is_contiguous():
                raise GrammarError("out must be contiguous for row-major output")
            require_kernel_buffers(dict(xq=xq, activation_scale=a_scale, e4m3_lut=e4m3_lut), out=out)

        order = torch.argsort(ids, stable=True)
        rw_sorted = routing_weights.float().reshape(-1)[order].contiguous()
        if not preserve:
            result.zero_()
        if p:
            counts = torch.zeros(self.experts, dtype=torch.int32, device=self.device)
            counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
            offsets = torch.zeros(self.experts + 1, dtype=torch.int32, device=self.device)
            offsets[1:] = torch.cumsum(counts, 0)
            flat_sorted = order.to(torch.int32).contiguous()
            xq_in = xq.view(torch.uint8) if fp8_as_f16 else xq
            grid = (self.experts, triton.cdiv(self.rows, self.block_n),
                    triton.cdiv(p, self.block_m))
            _grouped_window_gemm_kernel[grid](
                self.words_all, self.table_all, self.codes_all, self.native_all, xq_in, result,
                self.scale_all,
                a_scale if a_scale is not None else self.scale_all.new_zeros(1),
                rw_sorted, flat_sorted, offsets,
                self.runs_all, self.init_all, self.has_init,
                self.word_off, self.tile_words, self.total_words, self.run_off, self.perm_all,
                self.rows, self.cols, self.experts, p, top_k,
                e4m3_lut,
                L=self.window_bits, TILE=TILE_ROWS,
                BM=self.block_m, BN=self.block_n, BK=self.block_k,
                FP8=fp8, FP8_AS_F16=fp8_as_f16, PRESERVE=preserve,
                MUL_WEIGHT=(apply_router_weight_on_input == preserve),
                ROUTE_INPUT=route_input,
                ROUND_ROUTES=round_routes,
                num_warps=8,
            )
        return result if preserve else result.to(torch.bfloat16)


def mx_plane_size(rows, cols, k):
    require_mx_scale_group_k(k)
    if rows <= 0 or cols <= 0 or cols % k:
        raise GrammarError(f"MX scale_group_k={k} must divide {cols} columns with positive rows")
    return rows * (cols // k)


def prepare_grouped_window_gemm_from_soa(
    *,
    words_all: torch.Tensor,
    table_all: torch.Tensor,
    codes_all: torch.Tensor,
    native_all: torch.Tensor,
    scale_all: torch.Tensor,
    runs_all: torch.Tensor,
    init_all: torch.Tensor,
    has_init: torch.Tensor,
    word_off: torch.Tensor,
    tile_words: torch.Tensor,
    total_words: torch.Tensor,
    run_off: torch.Tensor,
    perm_all: torch.Tensor,
    rows: int,
    cols: int,
    experts: int,
    window_bits: int,
    family: str,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 64,
    quantizer: str | None = "native",
    scale_plane_all: "torch.Tensor | None" = None,
    scale_lut_all: "torch.Tensor | None" = None,
    global_all: "torch.Tensor | None" = None,
    half: int = 16,
    expert_halves: Sequence[int] | None = None,
    mx_scale_all: torch.Tensor | None = None,
    scale_group_k: int | None = None,
    expert_scale_group_ks: tuple[int, ...] | None = None,
    word_layout: str = "legacy",
) -> PreparedGroupedWindowGemm:
    """A prebuilt SoA stack -- what a loader fills incrementally -- validated
    once and wrapped.  Shapes, dtypes and the per-expert offsets must already
    be the kernel's contract; anything else refuses by name.  ``words_all`` is
    the uniform ``[E, W]`` rectangle or, for a mixed per-unit stack (#967), the
    flat int32 stream each expert's ``word_off`` bounds exactly.

    ``family="e2m1"`` is the E2M1x2 window body over the LUT16 plane: its
    ``codes_all`` holds tuple code bytes, its ``rows`` are weight rows (two
    per code), and its scale is ``scale_plane_all``/``scale_lut_all``/
    ``global_all`` instead of ``scale_all``.  Such a bundle is data for the
    fused routed lane; calling it refuses."""
    if family not in ("value", "e4m3", "e2m1"):
        raise GrammarError(
            f"window_gemm_grouped serves the value, e4m3 and e2m1 families, got {family!r}")
    e2m1 = family == "e2m1"
    if expert_halves is not None:
        if (not e2m1 or not isinstance(expert_halves, Sequence) or len(expert_halves) != experts
                or not expert_halves or any(type(k) is not int for k in expert_halves)):
            raise GrammarError("expert_halves requires one integer scale_group_k per e2m1 expert")
        expert_halves = tuple(expert_halves)
        widths = set(expert_halves)
        if len(widths) == 1:
            if half != expert_halves[0]:
                raise GrammarError("half must match uniform expert_halves")
            expert_halves = None
        else:
            for k in widths:
                if reason := scale_group_reason(cols, k):
                    raise GrammarError(f"expert_halves: {reason}")
            half = expert_halves[0]
    if e2m1 != (scale_plane_all is not None) or e2m1 != (scale_lut_all is not None) \
            or e2m1 != (global_all is not None):
        raise GrammarError(
            "the scale plane, table and global are the e2m1 family's scale and only its: "
            f"family {family!r} got plane={scale_plane_all is not None}, "
            f"table={scale_lut_all is not None}, global={global_all is not None}")
    if experts <= 0:
        raise GrammarError("a grouped stack needs at least one expert")
    require_window_geometry(window_bits, ())
    if e2m1 and (rows % 2 or cols % 16):
        raise GrammarError(f"e2m1 requires even rows and whole 16-column scale groups, got {rows} x {cols}")

    def plane(name, tensor, dtypes, shape=None):
        if (not isinstance(tensor, torch.Tensor) or tensor.device != words_all.device
                or tensor.dtype not in dtypes or not tensor.is_contiguous()):
            raise GrammarError(f"{name} must be contiguous on {words_all.device} with dtype in {dtypes}")
        if shape is not None and tensor.shape != shape:
            raise GrammarError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")

    i32 = (torch.int32,)
    offsets = (torch.int32, torch.int64)
    u8 = (torch.uint8,)
    plane("words_all", words_all, i32)
    plane("runs_all", runs_all, i32)
    plane("word_off", word_off, offsets, (experts,))
    plane("run_off", run_off, offsets, (experts + 1,))
    plane("tile_words", tile_words, i32, (experts,))
    plane("total_words", total_words, i32, (experts,))
    plane("has_init", has_init, i32, (experts,))
    plane("init_all", init_all, i32, (experts, cols))
    plane("perm_all", perm_all, i32, (experts, cols))
    states = (experts, 1 << window_bits)
    # Some E4M3 callers pass an empty byte tensor for the unused value table.
    table_types = (torch.bfloat16,) if family == "value" else (torch.bfloat16, torch.uint8)
    plane("table_all", table_all, table_types, states if family == "value" else None)
    plane("codes_all", codes_all, u8, None if family == "value" else states)
    plane("native_all", native_all, u8, (experts, 256) if family == "e4m3" else None)
    if mx_scale_all is None:
        if scale_group_k is not None or expert_scale_group_ks is not None:
            raise GrammarError("scale_group_k requires mx_scale_all")
        plane("scale_all", scale_all, (torch.float32,), None if e2m1 else (experts, rows))
    else:
        if family != "e4m3":
            raise GrammarError("mx_scale_all requires e4m3")
        plane("scale_all", scale_all, (torch.float32,), (0,))
        shape = (experts, mx_plane_size(rows, cols, scale_group_k))
        if expert_scale_group_ks is not None:
            ks = expert_scale_group_ks
            if not isinstance(ks, tuple) or len(ks) != experts or ks[0] != scale_group_k:
                raise GrammarError("expert_scale_group_ks must start at scale_group_k and cover all experts")
            size = sum(mx_plane_size(rows, cols, k) for k in ks)
            if len(set(ks)) == 1:
                expert_scale_group_ks = None
            else:
                shape = (size,)
        plane("mx_scale_all", mx_scale_all, u8, shape)
        if mx_scale_all.is_neg():
            raise GrammarError("mx_scale_all cannot be a negative view")
    if e2m1:
        if reason := scale_group_reason(cols, half):
            raise GrammarError(reason)
        shape = ((scale_plane_offsets(rows, cols, expert_halves)[-1],) if expert_halves
                 else (experts, rows * (cols // half) // 2))
        plane("scale_plane_all", scale_plane_all, u8, shape)
        plane("scale_lut_all", scale_lut_all, u8, (experts, 16))
        plane("global_all", global_all, (torch.float32,), (experts,))

    if bool((total_words < 0).any()):
        raise GrammarError("total_words must be non-negative for every expert")
    # An E2M1 stack's last tile can be cut (tessera#2694), so it can hold fewer
    # words than one whole tile; its lane reads the extent from total_words.
    least = torch.ones_like(tile_words) if e2m1 else tile_words
    if bool(((tile_words <= 0) | (least > total_words)).any()):
        raise GrammarError("tile_words must be positive and " + ("total_words positive" if e2m1 else
                           "fit within total_words") + " for every expert")
    if words_all.ndim == 1:
        # Compare boundaries with a 64-bit prefix sum, including the final end.
        ends = total_words.cumsum(0, dtype=torch.int64)
        if int(word_off[0]) or not torch.equal(word_off[1:], ends[:-1]) or int(ends[-1]) != words_all.numel():
            raise GrammarError("word_off must partition the flat words_all stream by total_words")
    else:
        if words_all.ndim != 2 or words_all.shape[0] != experts:
            raise GrammarError("words_all must be flat or have shape [experts, word_width]")
        width = words_all.shape[1]
        if bool((total_words > width).any()):
            raise GrammarError("total_words exceeds the words_all width for an expert")
        expected = torch.arange(experts, dtype=torch.int64, device=words_all.device) * width
        if not torch.equal(word_off, expected):
            raise GrammarError("word_off must be the uniform per-expert word stride")

    if runs_all.ndim not in (2, 3) or runs_all.shape[-1] != 4:
        raise GrammarError("runs_all must have shape [R, 4] or [experts, R, 4]")
    if runs_all.ndim == 3 and runs_all.shape[0] != experts:
        raise GrammarError("runs_all must have one rectangular run table per expert")
    if int(run_off[0]) or int(run_off[-1]) != runs_all.numel() // 4:
        raise GrammarError("run_off must bound the full runs_all table")
    if not bool((run_off[1:] > run_off[:-1]).all()):
        raise GrammarError("run_off must give every expert a positive, ordered run range")
    if runs_all.ndim == 3 and not bool((run_off.diff() == runs_all.shape[1]).all()):
        raise GrammarError("run_off must match the runs_all stride between experts")
    run_tile_words = torch.repeat_interleave(tile_words.to(torch.int64), run_off.diff().to(torch.int64))
    require_runs_and_perm(
        runs_all, perm_all, cols, window_bits, run_tile_words,
        runs_name="runs_all", perm_name="perm_all",
    )

    if family == "e4m3" and uses_fp16_e4m3_operands(words_all.device):
        e4m3_fp16_lut(words_all.device)
    return PreparedGroupedWindowGemm(
        words_all=words_all, table_all=table_all, codes_all=codes_all, native_all=native_all,
        scale_all=scale_all, runs_all=runs_all, init_all=init_all, has_init=has_init,
        word_off=word_off, tile_words=tile_words, total_words=total_words, run_off=run_off,
        perm_all=perm_all, rows=rows, cols=cols, experts=experts, window_bits=window_bits,
        family=family, block_m=block_m, block_n=block_n, block_k=block_k,
        quantizer=quantizer if family == "e4m3" else "native",
        scale_plane_all=scale_plane_all, scale_lut_all=scale_lut_all, global_all=global_all, half=half, expert_halves=expert_halves,
        mx_scale_all=mx_scale_all, scale_group_k=scale_group_k, expert_scale_group_ks=expert_scale_group_ks,
        word_layout=str(word_layout),
    )


def routing_ids_ok(expert_ids: torch.Tensor, experts: int) -> torch.Tensor:
    """A device predicate: every id in ``[0, experts)``.  No synchronisation;
    the caller reads it when it chooses (never on the hot path)."""
    return ((expert_ids >= 0) & (expert_ids < experts)).all()


def prepare_grouped_window_gemm(
    units: Sequence[WindowGemvUnit],
    *,
    initial_state: torch.Tensor | None = None,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 64,
    quantizer: str | None = "native",
) -> PreparedGroupedWindowGemm:
    """Validate every unit once and freeze the SoA stack.

    ``initial_state`` may be ``[E, cols]`` int32 in original column order (one
    row per expert); a unit's own ``initial_state`` field is used where the
    stack does not carry a row.  Families, ``cols``, ``rows`` and
    ``window_bits`` must agree across the stack, and so must the block sizes.

    The row scale multiplies the fp32 accumulator after the dot on both
    families; the FP8 family keeps its per-token A quant beside it.  An E4M3
    MX stack keeps each expert's UE8M0 plane instead: one ``[E, N * K_blocks]``
    plane at one width, or one flat plane when the widths differ.  Only the
    fused routed lane reads it; calling the bundle refuses.
    """
    units = list(units)
    if not units:
        raise GrammarError("a grouped stack needs at least one expert")
    prepared = []
    for e, unit in enumerate(units):
        row = None if initial_state is None else initial_state[e]
        prepared.append(prepare_window_gemm(
            unit, initial_state=row, block_m=block_m, block_n=block_n, block_k=block_k,
            quantizer=quantizer,
        ))
    first = prepared[0]
    for e, p in enumerate(prepared[1:], start=1):
        for name in ("family", "cols", "rows", "window_bits"):
            if getattr(p, name) != getattr(first, name):
                raise GrammarError(
                    f"expert {e}: {name}={getattr(p, name)} differs from expert 0's "
                    f"{getattr(first, name)}; a grouped stack is homogeneous"
                )
        if str(getattr(p, "word_layout", "legacy")) != str(getattr(first, "word_layout", "legacy")):
            raise GrammarError(
                f"expert {e}: word_layout {getattr(p, 'word_layout', 'legacy')!r} differs from "
                f"expert 0's {getattr(first, 'word_layout', 'legacy')!r}; one grouped stack "
                "needs one resident word order")
    device = first.device
    run_lengths = torch.tensor([p.runs.numel() // 4 for p in prepared], dtype=torch.int32)
    run_off = torch.cat([torch.zeros(1, dtype=torch.int32), torch.cumsum(run_lengths, 0)])
    word_sizes = [p.total_words for p in prepared]
    if max(word_sizes) > torch.iinfo(torch.int32).max:
        raise GrammarError("total_words exceeds the int32 word count for one expert")
    word_off = torch.tensor([0, *word_sizes[:-1]], dtype=torch.int64).cumsum(0)
    if len({p.mx_scale is None for p in prepared}) > 1:
        raise GrammarError("a grouped stack cannot mix CHANNEL and E4M3 MX experts")
    mx, ks = None, None
    if first.mx_scale is not None:
        ks = tuple(p.scale_group_k for p in prepared)
        planes = [p.mx_scale.reshape(-1) for p in prepared]
        mx = torch.stack(planes) if len(set(ks)) == 1 else torch.cat(planes)
    return prepare_grouped_window_gemm_from_soa(
        words_all=torch.cat([p.words for p in prepared]).contiguous(),
        table_all=torch.stack([p.table for p in prepared]).contiguous(),
        codes_all=torch.stack([p.codes for p in prepared]).contiguous(),
        native_all=torch.stack([p.native for p in prepared]).contiguous(),
        scale_all=(torch.stack([p.scale for p in prepared]).contiguous() if mx is None
                   else torch.zeros(0, dtype=torch.float32, device=device)),
        mx_scale_all=mx, scale_group_k=None if ks is None else ks[0], expert_scale_group_ks=ks,
        runs_all=torch.cat([p.runs for p in prepared]).contiguous(),
        init_all=torch.stack([p.init_perm for p in prepared]).contiguous(),
        has_init=torch.tensor([1 if p.has_init else 0 for p in prepared],
                              dtype=torch.int32, device=device),
        word_off=word_off.to(device),
        tile_words=torch.tensor([p.tile_words for p in prepared], dtype=torch.int32, device=device),
        total_words=torch.tensor(word_sizes, dtype=torch.int32, device=device),
        run_off=run_off.to(device),
        perm_all=torch.stack([p.perm for p in prepared]).contiguous(),
        rows=first.rows,
        cols=first.cols,
        experts=len(prepared),
        window_bits=first.window_bits,
        family=first.family,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        quantizer=quantizer if first.family == "e4m3" else "native",
        word_layout=str(getattr(first, "word_layout", "legacy")),
    )
