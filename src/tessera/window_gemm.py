"""The window body's prefill GEMM: the ~4 bits/weight wire read directly,
decoded into registers, and fed to a hardware ``tl.dot``.

WHAT IT SERVES.  ``WindowGemvUnit`` in either window family:

* ``family == "value"`` (BF16) -- the table holds bf16 values and the
  per-row fp32 ``scale`` multiplies the fp32 accumulator once per output,
  after ``tl.dot`` on the raw table values. The dense BF16 route serves
  this contract (tessera#614).
* ``family == "e4m3"`` (FP8) -- the wire decodes to E4M3 bytes through the
  unit's own ``codes_of_state`` ([2^L] grid codes) and ``native`` ([256]
  code -> byte) tables, the activation is quantized per token by **vLLM's
  native CUDA quantizer** (``serving.native_ops.native_fp8_quant``, the
  ``fp8_per_token_dynamic`` contract), and the epilogue is
  ``y = a_scale[m] * w_scale[n] * acc``.  A bare bf16 activation multiplied
  without that quantizer would be a different contract and is not offered.
  On NVIDIA CUDA devices below ``sm_89`` (such as Ampere ``sm_80``/``sm_86``),
  where Triton does not support ``fp8e4nv``, both E4M3FN operands widen
  losslessly to ``float16`` via a shared 256-entry lookup table before
  ``tl.dot(..., out_dtype=tl.float32)``; ``sm_89+`` keeps native
  ``tl.float8e4nv``.

PREPARED ONCE, CALLED HOT.  ``prepare_window_gemm`` performs every
tensor-content validation (family fields, table exactness, ``initial_state``
bounds) and freezes the constants -- table/codes/native, permuted
``initial_state``, row scale, geometry.  ``PreparedWindowGemm.__call__`` only
checks cheap metadata (rank, width, dtype, device) and launches: no
GPU-to-host synchronisation, no dtype casts, no reallocation of the constant
bundles, so the call is capturable in a CUDA graph.  ``window_gemm`` remains
a one-shot convenience that prepares and calls; serving holds the prepared
object instead.

THE DECODE.  ``reference_states`` defines the state of a column at position
``q`` as the **last ``L`` bits of the MSB-first code stream that end at
``q = (row + 1) * rate``**, zero-padded before the stream starts.  So no
sequential walk is needed: the state of row ``n`` is a windowed bit gather,
and the whole ``[BLOCK_K, BLOCK_N]`` tile is read straight from the repacked
words.  The first tile's sub-L-bit rows take their high bits from the zero
pad, or from ``initial_state`` when a TP row cut carries one.

RATE RUNS.  ``rep.runs`` fixes the layout: rate runs are contiguous in
permuted column order, so the K loop walks runs and cuts each into ``BLOCK_K``
segments; a short segment is masked, never reordered.  ``rep.perm`` maps the
permuted columns back to ``x``'s original ones.

The grouped MoE kernel and its loader interface live in ``window_gemm_grouped``.
"""
from __future__ import annotations

import dataclasses

import torch
import triton
import triton.language as tl

from .errors import GrammarError
from .kernel_buffers import require_kernel_buffers
from .kernel_window_gemv import WindowGemvUnit
from .window_geometry import MIN_BLOCK, TILE_ROWS, require_block_sizes

__all__ = [
    "window_gemm",
    "prepare_window_gemm",
    "PreparedWindowGemm",
    "MIN_BLOCK",
    "FP8_NATIVE_MIN_CAPABILITY",
    "uses_fp16_e4m3_operands",
    "e4m3_to_fp16_table",
    "e4m3_fp16_lut",
    "require_runs_and_perm",
]

from .serving.backend import E4M3_MMA_MIN_CAPABILITY as FP8_NATIVE_MIN_CAPABILITY

_E4M3_FP16_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def uses_fp16_e4m3_operands(device: "torch.device | str | None") -> bool:
    """Whether E4M3 Triton window kernels widen E4M3FN operands to FP16 on ``device``.

    Returns ``True`` only on NVIDIA CUDA devices with compute capability below
    ``(8, 9)`` (such as Ampere ``sm_80`` / ``sm_86``), where Triton rejects
    ``tl.float8e4nv``.  Returns ``False`` on ``sm_89+`` (Ada, Hopper, Blackwell),
    on ROCm/HIP (never queries ``get_device_capability`` on HIP, whose tuple
    collides with NVIDIA), and on non-CUDA devices (``cpu``, ``meta``).
    """
    if device is None:
        return False
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda":
        return False
    from .serving.backend import backend

    if backend(torch) != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(dev)
    return (int(major), int(minor)) < FP8_NATIVE_MIN_CAPABILITY


def e4m3_to_fp16_table(device: "torch.device | str | None" = None) -> torch.Tensor:
    """Return a fresh 256-entry float16 table decoding every float8_e4m3fn byte.

    Every finite E4M3FN value (signed zeros, all 14 subnormals down to
    ``2^-9``, and normals up to ``+-448``) is exact in float16.  Both E4M3FN
    NaN encodings (``0x7F`` and ``0xFF``) decode to float16 NaN.
    """
    table = (
        torch.arange(256, dtype=torch.uint8)
        .view(torch.float8_e4m3fn)
        .to(torch.float16)
        .contiguous()
    )
    if device is not None:
        table = table.to(device=device)
    return table


def e4m3_fp16_lut(device: "torch.device | str") -> torch.Tensor:
    """Return the process-cached 256-entry E4M3FN->FP16 LUT on ``device``; do not mutate in place."""
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type == "cuda":
        dev = torch.device("cuda", torch.cuda.current_device() if dev.index is None else dev.index)
    lut = _E4M3_FP16_LUT_CACHE.get(dev)
    if lut is None:
        lut = e4m3_to_fp16_table(dev)
        _E4M3_FP16_LUT_CACHE[dev] = lut
    return lut


@triton.jit
def _decode_e4m3_bytes(byte, e4m3_lut_ptr, mask, FP8_AS_F16: tl.constexpr):
    if FP8_AS_F16:
        return tl.load(e4m3_lut_ptr + byte.to(tl.int32), mask=mask, other=0.0)
    else:
        return byte.to(tl.float8e4nv, bitcast=True)


@triton.jit
def _load_activation_tile(x_ptr, e4m3_lut_ptr, offsets, mask, FP8_AS_F16: tl.constexpr):
    if FP8_AS_F16:
        byte = tl.load(x_ptr + offsets, mask=mask, other=0)
        return _decode_e4m3_bytes(byte, e4m3_lut_ptr, mask, FP8_AS_F16)
    else:
        return tl.load(x_ptr + offsets, mask=mask, other=0.0)


@triton.jit
def _window_gemm_kernel(
    words_ptr, table_ptr, codes_ptr, native_ptr, x_ptr, out_ptr,
    scale_ptr, a_scale_ptr, runs_ptr, init_ptr,
    n_runs, tile_words, total_words, M, rows, cols,
    e4m3_lut_ptr,
    L: tl.constexpr, TILE: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    HAS_INIT: tl.constexpr, FP8: tl.constexpr, FP8_AS_F16: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    n0 = pid_n * BN
    g = n0 // TILE                     # BN divides TILE: one block is one tile
    t = (n0 % TILE).to(tl.int32)       # local first row inside the tile

    offs_n = n0 + tl.arange(0, BN)
    offs_m = pid_m * BM + tl.arange(0, BM)
    live_n = offs_n < rows
    live_m = offs_m < M

    rows_v = tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for r in range(n_runs):
        run = runs_ptr + r.to(tl.int64) * 4
        rate = tl.load(run)
        col0 = tl.load(run + 1)
        ncols = tl.load(run + 2).to(tl.int64)
        word0 = tl.load(run + 3)
        CHUNK = 16 * rate              # words per column chunk (512 rows)
        tile_base = g * tile_words + word0

        for c0 in range(0, ncols, BK):
            offs_k = c0 + tl.arange(0, BK)
            live_k = offs_k < ncols
            live_k2 = live_k[:, None]
            kglob = col0 + offs_k                        # permuted column index [BK]
            base = tile_base + offs_k * CHUNK            # [BK]

            qq = (t + 1 + rows_v) * rate                 # [BN], ends of the windows
            if HAS_INIT:
                # history above row 0 keeps every window full
                length = tl.full((BN,), L, tl.int32)
            else:
                # the first tile's opening is zero-padded; later tiles are not
                length = tl.where(g == 0, tl.minimum(qq, L), L)
            qb = qq - L
            neg = qb < 0
            # stream word holding the first field bit, relative to `base`:
            # -1 means the previous tile's last word of the same run, which is
            # the 32 bits immediately before this tile's first word
            wi = tl.where(neg, -1, qb >> 5)
            d1 = wi + 1                                  # current chunk's first word when neg
            # combined bit of the field's last bit (bit 64-b.L of the pair)
            shift = 64 - qq + 32 * wi

            prev_off = -tile_words + CHUNK - 1
            idx_prev = base[:, None] + prev_off
            idx_norm = base[:, None] + wi[None, :]
            idx1 = base[:, None] + d1[None, :]
            live_prev = live_k2 & (g > 0) & (idx_prev >= 0) & (idx_prev < total_words)
            live_norm = live_k2 & (idx_norm >= 0) & (idx_norm < total_words)
            live1 = live_k2 & (idx1 >= 0) & (idx1 < total_words)
            w0_prev = tl.load(words_ptr + idx_prev, mask=live_prev, other=0).to(tl.int64) & 0xFFFFFFFF
            w0_norm = tl.load(words_ptr + idx_norm, mask=live_norm, other=0).to(tl.int64) & 0xFFFFFFFF
            if HAS_INIT:
                w0_init = tl.load(init_ptr + kglob, mask=live_k, other=0).to(tl.int64) & 0xFFFFFFFF
                w0 = tl.where(neg[None, :] & (g == 0), w0_init[:, None],
                              tl.where(neg[None, :], w0_prev, w0_norm))
            else:
                w0 = tl.where(neg[None, :], w0_prev, w0_norm)
            w1 = tl.load(words_ptr + idx1, mask=live1, other=0).to(tl.int64) & 0xFFFFFFFF

            combined = (w0 << 32) | w1
            state = (combined >> shift[None, :]) & ((1 << length) - 1)[None, :]

            if FP8:
                code = tl.load(codes_ptr + state, mask=live_k2, other=0)
                byte = tl.load(native_ptr + code.to(tl.int32), mask=live_k2, other=0)
                val = _decode_e4m3_bytes(byte, e4m3_lut_ptr, live_k2, FP8_AS_F16)
            else:
                val = tl.load(table_ptr + state, mask=live_k2, other=0.0)

            xk = _load_activation_tile(
                x_ptr, e4m3_lut_ptr, offs_m[:, None] * cols + kglob[None, :],
                live_m[:, None] & live_k[None, :], FP8_AS_F16,
            )
            acc += tl.dot(xk, val, out_dtype=tl.float32)

    # The row scale multiplies the fp32 accumulator once per output, after
    # the dot: the value family's contract, and the E4M3 family's beside its
    # per-token A scale.
    scale = tl.load(scale_ptr + offs_n, mask=live_n, other=0.0)
    if FP8:
        a_scale = tl.load(a_scale_ptr + offs_m, mask=live_m, other=0.0)
        y = (acc * a_scale[:, None]) * scale[None, :]
    else:
        y = acc * scale[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * rows + offs_n[None, :],
        y.to(tl.bfloat16), mask=live_m[:, None] & live_n[None, :],
    )


@dataclasses.dataclass(frozen=True)
class PreparedWindowGemm:
    """The frozen bundle: constants, geometry, default launch shape.  For
    ``1 <= M <= MIN_BLOCK`` (16), ``__call__`` overrides the stored blocks to
    ``BM=MIN_BLOCK`` and ``BN=min(block_n, 32)`` while keeping ``block_k``.
    ``__call__`` is the hot path and performs no tensor-content validation."""

    words: torch.Tensor
    table: torch.Tensor
    codes: torch.Tensor
    native: torch.Tensor
    scale: torch.Tensor
    runs: torch.Tensor
    init_perm: torch.Tensor
    perm: torch.Tensor
    tile_words: int
    total_words: int
    rows: int
    cols: int
    window_bits: int
    family: str
    has_init: bool
    block_m: int
    block_n: int
    block_k: int
    quantizer: str = "native"
    #: The resident word order of ``words`` (``kernel_window_gemv``
    #: ``WORD_LAYOUT_*``), carried from the unit's own repack so a single-unit
    #: bundle never silently strips a re-laid body to the legacy default.
    word_layout: str = "legacy"

    @property
    def device(self) -> torch.device:
        return self.words.device

    def __call__(self, x: torch.Tensor, a_scale: "torch.Tensor | None" = None,
                 out: "torch.Tensor | None" = None) -> torch.Tensor:
        from .kernel_window_gemv import require_legacy_word_layout
        require_legacy_word_layout(self.word_layout, "the compact Triton dense GEMM")
        if x.dim() != 2 or x.shape[1] != self.cols or x.device != self.device:
            raise GrammarError(
                f"x must be a [M, {self.cols}] tensor on {self.device}, got "
                f"{tuple(x.shape)} on {x.device}"
            )
        m = int(x.shape[0])
        require_kernel_buffers(vars(self) | dict(x=x, a_scale=a_scale), out=out)
        if m == 0:
            return torch.empty(0, self.rows, dtype=torch.bfloat16, device=self.device)
        if self.family == "value":
            if x.dtype != torch.bfloat16 or a_scale is not None:
                raise GrammarError(
                    "the value family takes a bf16 x and no activation scale; the E4M3 "
                    "family is the one with a per-token FP8 activation"
                )
            x_perm = x.index_select(1, self.perm).contiguous()
            dtype = torch.bfloat16
            a = self.scale.new_zeros(1)
            fp8 = False
        else:
            if x.dtype == torch.float8_e4m3fn:
                if a_scale is None:
                    raise GrammarError(
                        "an fp8 x must carry its per-token activation scale; a bare "
                        "fp8 or bf16 activation would change the contract"
                    )
                a = a_scale.reshape(-1)
                if a.numel() != m or a.dtype != torch.float32 or a.device != self.device:
                    raise GrammarError(
                        f"a_scale must be fp32 [{m}] on {self.device}"
                    )
                if not a.is_contiguous():
                    raise GrammarError(
                        "a_scale must be contiguous after flattening; the kernel reads it "
                        "with one stride"
                    )
                x_perm_u8 = (
                    x.view(torch.uint8)
                    .index_select(1, self.perm)
                    .contiguous()
                )
            else:
                if x.dtype != torch.bfloat16:
                    raise GrammarError(f"the E4M3 family takes bf16 or fp8 x, got {x.dtype}")
                if self.quantizer != "native":
                    raise GrammarError(
                        "this bundle was prepared without a quantizer; pass the "
                        "prequantized fp8 activation together with its per-token scale"
                    )
                from .serving.native_ops import native_fp8_quant
                x_perm_raw = x.index_select(1, self.perm).contiguous()
                x_perm_fp8, s = native_fp8_quant(x_perm_raw)
                x_perm_u8 = x_perm_fp8.view(torch.uint8)
                a = s.reshape(-1)
            dtype = torch.float8_e4m3fn
            fp8 = True
        y = (torch.empty(m, self.rows, dtype=torch.bfloat16, device=self.device)
             if out is None else out)
        if y.shape != (m, self.rows) or y.dtype != torch.bfloat16 or y.device != self.device:
            raise GrammarError(f"out must be bf16 [{m}, {self.rows}] on {self.device}")
        if not y.is_contiguous():
            raise GrammarError("out must be contiguous; the kernel writes row-major")
        bm, bn = self.block_m, self.block_n
        if m <= MIN_BLOCK:
            bm, bn = MIN_BLOCK, min(bn, 32)
        fp8_as_f16 = fp8 and uses_fp16_e4m3_operands(self.device)
        if fp8:
            x_in = x_perm_u8 if fp8_as_f16 else x_perm_u8.view(torch.float8_e4m3fn)
        else:
            x_in = x_perm
        e4m3_lut = e4m3_fp16_lut(self.device) if fp8_as_f16 else self.scale
        if out is not None:
            require_kernel_buffers(dict(xq=x_in, activation_scale=a, e4m3_lut=e4m3_lut), out=out)
        grid = (triton.cdiv(self.rows, bn), triton.cdiv(m, bm))
        _window_gemm_kernel[grid](
            self.words, self.table, self.codes, self.native, x_in, y,
            self.scale, a, self.runs, self.init_perm,
            int(self.runs.shape[0]), self.tile_words, self.total_words,
            m, self.rows, self.cols,
            e4m3_lut,
            L=self.window_bits, TILE=TILE_ROWS,
            BM=bm, BN=bn, BK=self.block_k,
            HAS_INIT=self.has_init, FP8=fp8, FP8_AS_F16=fp8_as_f16,
            num_warps=8,
        )
        return y


def _resolve_initial_state(unit: WindowGemvUnit,
                           initial_state: "torch.Tensor | None") -> "torch.Tensor | None":
    if initial_state is None:
        initial_state = getattr(unit, "initial_state", None)
    if initial_state is None:
        initial_state = getattr(unit.rep, "initial_state", None)
    return initial_state


def require_runs_and_perm(
    runs: torch.Tensor,
    perm: torch.Tensor,
    cols: int,
    window_bits: int,
    tile_words: "int | torch.Tensor",
    *,
    runs_name: str = "runs",
    perm_name: str = "perm",
) -> None:
    """Refuse out-of-range run records or column permutation entries.

    Every run record ``(rate, col0, ncols, word0)`` must keep its column range
    within ``[0, cols]``, its rate within ``1..window_bits``, and its word span
    within ``[0, tile_words]`` for its expert; every ``perm`` entry must lie in
    ``[0, cols)``.  Bounds checks widen to ``int64`` and avoid sum overflow.
    """
    flat_runs = runs.reshape(-1, 4)
    rate = flat_runs[:, 0].to(torch.int64)
    col0 = flat_runs[:, 1].to(torch.int64)
    ncols = flat_runs[:, 2].to(torch.int64)
    word0 = flat_runs[:, 3].to(torch.int64)
    if bool(((col0 < 0) | (ncols < 0) | (ncols > cols - col0)).any()):
        raise GrammarError(
            f"{runs_name} column ranges must satisfy 0 <= col0, 0 <= ncols, "
            f"and col0 + ncols <= {cols}"
        )
    wb = int(window_bits)
    if bool(((rate < 1) | (rate > wb)).any()):
        raise GrammarError(f"{runs_name} rates must lie in 1..{wb}")
    chunk_words = 16 * rate
    tile_limit = tile_words.to(torch.int64) if isinstance(tile_words, torch.Tensor) else int(tile_words)
    if bool(((word0 < 0) | (ncols * chunk_words > tile_limit - word0)).any()):
        raise GrammarError(f"{runs_name} word ranges must fit within tile_words")
    perm64 = perm.to(torch.int64)
    if bool(((perm64 < 0) | (perm64 >= cols)).any()):
        raise GrammarError(f"{perm_name} entries must lie in [0, {cols})")


def prepare_window_gemm(
    unit: WindowGemvUnit,
    *,
    initial_state: "torch.Tensor | None" = None,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 64,
    quantizer: "str | None" = "native",
) -> PreparedWindowGemm:
    """Validate the unit once and freeze every constant the call needs.

    Every tensor-content check (table exactness, family tables, the
    ``initial_state`` bounds) happens here; the returned object's ``__call__``
    may not synchronise.  For the E4M3 family, ``quantizer="native"`` attests
    vLLM's per-token FP8 quantizer once, here; ``quantizer=None`` prepares a
    compute-only bundle that takes prequantized activations.
    """
    if unit.family not in ("value", "e4m3"):
        raise GrammarError(f"window_gemm serves the value and e4m3 families, got {unit.family!r}")
    require_block_sizes(block_m, block_n, block_k)
    device = unit.rep.words.device
    scale = unit.scale
    if scale.numel() != unit.rows:
        raise GrammarError(f"the unit's scale has {scale.numel()} entries for {unit.rows} rows")
    # constants are frozen contiguous here so the hot path never re-strides
    scale = scale.to(torch.float32).contiguous()
    words = unit.rep.words.contiguous()
    runs = unit.rep.runs.contiguous()
    perm = unit.rep.perm.contiguous()
    if perm.shape != (int(unit.cols),):
        raise GrammarError(f"perm must have shape ({int(unit.cols)},), got {tuple(perm.shape)}")
    require_runs_and_perm(runs, perm, int(unit.cols), int(unit.window_bits), int(unit.rep.tile_words))

    table = unit.table
    codes = unit.codes_of_state
    native = unit.native
    if unit.family == "value":
        if table is None:
            raise GrammarError("the value family needs its table")
        if table.dtype == torch.float32:
            rounded = table.to(torch.bfloat16)
            if not torch.equal(rounded.float(), table):
                raise GrammarError(
                    "the value family's table must be exactly representable in bf16; "
                    "an fp32 table with rounded bits would silently change the values"
                )
            table = rounded
        elif table.dtype != torch.bfloat16:
            raise GrammarError(f"the value family reads a bf16 table; got {table.dtype}")
        table = table.contiguous()
        codes = native = torch.zeros(0, dtype=torch.uint8, device=device)
    else:
        if codes is None or native is None:
            raise GrammarError(
                "the E4M3 family needs its codes_of_state and native byte tables; "
                "a unit without them has no E4M3 bytes to decode"
            )
        if codes.dtype != torch.uint8 or codes.numel() != 1 << int(unit.window_bits):
            raise GrammarError(
                f"codes_of_state must be uint8 [{1 << int(unit.window_bits)}], got "
                f"{codes.dtype} [{codes.numel()}]"
            )
        if native.dtype != torch.uint8 or native.numel() != 256:
            raise GrammarError(f"native must be uint8 [256], got {native.dtype} [{native.numel()}]")
        codes = codes.contiguous()
        native = native.contiguous()
        table = torch.zeros(0, dtype=torch.bfloat16, device=device)
        if quantizer == "native":
            from .serving.native_ops import require_native_fp8_quant
            require_native_fp8_quant("window_gemm: per-token FP8 quantizer")
        elif quantizer is not None:
            raise GrammarError(f"unknown quantizer {quantizer!r}; use 'native' or None")
        if uses_fp16_e4m3_operands(device):
            e4m3_fp16_lut(device)

    resolved = _resolve_initial_state(unit, initial_state)
    limit = 1 << int(unit.window_bits)
    if resolved is None:
        init_perm = torch.zeros(unit.cols, dtype=torch.int32, device=device)
        has_init = False
    else:
        if resolved.numel() != unit.cols:
            raise GrammarError(
                f"initial_state has {resolved.numel()} columns, the unit {unit.cols}"
            )
        bad = (resolved < 0) | (resolved >= limit)
        if bool(bad.any()):
            raise GrammarError(
                f"initial_state must hold {unit.window_bits}-bit window states "
                f"in [0, {limit})"
            )
        init_perm = resolved.to(device=device, dtype=torch.int32)
        init_perm = init_perm.index_select(0, perm.long()).contiguous()
        has_init = True

    return PreparedWindowGemm(
        words=words,
        table=table,
        codes=codes,
        native=native,
        scale=scale,
        runs=runs,
        init_perm=init_perm,
        perm=perm,
        tile_words=int(unit.rep.tile_words),
        total_words=int(unit.rep.words.numel()),
        rows=int(unit.rows),
        cols=int(unit.cols),
        window_bits=int(unit.window_bits),
        family=unit.family,
        has_init=has_init,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        quantizer=quantizer if unit.family == "e4m3" else "native",
        word_layout=str(getattr(unit.rep, "word_layout", "legacy")),
    )


def window_gemm(
    unit: WindowGemvUnit,
    x: torch.Tensor,
    *,
    initial_state: "torch.Tensor | None" = None,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 64,
    out: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """One-shot ``prepare_window_gemm`` + call.  Convenience for tests and
    single uses; a serving path prepares once and holds the object."""
    prepared = prepare_window_gemm(
        unit, initial_state=initial_state,
        block_m=block_m, block_n=block_n, block_k=block_k,
    )
    return prepared(x, out=out)
