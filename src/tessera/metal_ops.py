"""MLX dispatch for the Tessera Metal kernels (unattested, tessera#2567).

Uploads ``metal_planes`` objects as ``mx.array`` planes and launches ``metal_kernels``.  The upload
checks every boundary invariant once: exact dtypes, C-contiguity, 16-byte alignment, pad words
and the FTZ scope.  So a launch checks only the activations and the ids.  A dense unit is a
projection of one expert: one upload, one GEMV body and one NAX body serve dense and routed units.

FTZ scope.  The GPU flushes FP32 subnormals to zero; ``metal_reference`` keeps them.  The upload
refuses a ``row_scale`` in ``(0, 2^-126)`` and an E2M1 block scale ``fl32(e4m3 * global_scale)``
in ``(0, 2^-125)``, so every E2M1 weight is normal or zero.  A BF16 or E4M3 weight ``value *
row_scale`` below ``2^-126``, or a product ``w * x`` below it, still flushes.  So the exact-weight
claims (``gather_rows`` in float32) hold for weights that are normal or zero, and the GEMV bound
assumes no product underflows.

Layering: ``metal_kernels`` (mlx only) <- this <- ``metal_modules``.
"""
from __future__ import annotations

import dataclasses
import functools
from fractions import Fraction

import mlx.core as mx
import numpy as np

from . import metal_kernels as mk
from .errors import GrammarError
from .metal_planes import (
    TAIL_ROWS, MetalPlanes, MetalRoutedStack, MetalTableBank, validate_metal_planes, validate_metal_routed_stack,
)
from .metal_reference import bf16_int16_to_float32, e4m3fn_to_float32
from .window_layout import TILE_ROWS

ALIGN = 16
FP32_TINY = float(np.finfo(np.float32).tiny)
FP16_MAX = float(np.finfo(np.float16).max)
#: dense dispatch (in-hold AC A/B, docs/measurements/2026-12-07-metal-m5pro-perf.md): the GEMV serves M <= MT_MAX
#: (and K off the NAX grain), P2 the M below P1_M_MIN, P1 the rest.  P1_M_MIN is the least measured M from which P1
#: is no slower than P2 on the six units timed (512, 2048, 7168, 8192 and 128000 x 2048; 2048 x 7168), including
#: the one-eval-per-pass checks on the first four units and 2048 x 7168 E4M3; E2M1 at 24 lost 3.6 % on 512 x 2048
LANE_ACC, MT_MAX, RB_MAX = 64, 4, 32
GEMV_M_MAX, P1_M_MIN = MT_MAX, {mk.FAM_BF16: 24, mk.FAM_E4M3: 24, mk.FAM_E2M1: 32}
#: routed crossover: grouped NAX serves a call whose expected pairs per expert ``T k / E`` pass the family's value,
#: the decode path the rest (NAX tm 16 up to M_e = ceil(T k / E) = 16, tm 32 above).  In-hold A/B on Qwen4 and
#: LFM2.5, both arm orders, 4 and all calls per eval (docs/measurements/2026-12-09-metal-routed-crossover.md): E4M3
#: NAX wins every cell from T k / E = 7/4 (Qwen4 -13 to -21 %, LFM2.5 -5 to -16 %) and loses LFM2.5 at 3/2 (+0 to
#: +8 %).  E2M1 above 3/2 wins Qwen4 but loses LFM2.5 at all calls per eval (+3 to +10 %), and BF16 splits by calls
#: per eval above 2 (2026-12-07 receipt), so both keep 2, which is the integer M_e >= 3 of before
NAX_ABOVE = {mk.FAM_BF16: Fraction(2), mk.FAM_E4M3: Fraction(3, 2), mk.FAM_E2M1: Fraction(2)}
NAX_TM_SMALL_MAX = 16
#: the routed gate/up GEMV: (weight rows a lane holds over two accumulator sets, s, g).  Same receipt, T = 1 and
#: M_e = 2 on Qwen4 and LFM2.5: E4M3 s 2, g 4 cuts LFM2.5 T = 1 by 13.7 % (sweep -12.7 %), T = 8 by 6.5 %, Qwen4
#: T = 32 by 6.1 % (T = 1 -0.6 %, sweep +0.5 %), and M_e = 2 by 10.4-15.0 %; E2M1's gains 8.7 % on LFM2.5 T = 1
#: but loses 4.9 % on Qwen4, so E2M1 keeps s 4, g 2
GATE_UP = {mk.FAM_BF16: (32, 4, 2), mk.FAM_E4M3: (16, 2, 4), mk.FAM_E2M1: (16, 4, 2)}
#: P1 chunk bytes by B element size (uncommitted prototype ``ab_prefill``: one bfloat chunk per
#: 8192 x 2048 unit, 4 MiB of fp8 bytes)
CHUNK_BYTES = {1: 4 << 20, 2: 64 << 20}


def family_code(grid_name: str, arity: int) -> int:
    """The table kind ``metal_reference._table_values`` reads: BF16 bits, E2M1 pairs, else E4M3."""
    if grid_name == "BF16":
        return mk.FAM_BF16
    return mk.FAM_E2M1 if arity == 2 else mk.FAM_E4M3


def _upload(name: str, arr, dtype) -> mx.array:
    """``arr`` as a GPU array whose storage starts on a 16-byte boundary (refused by name otherwise)."""
    out = mx.array(np.ascontiguousarray(arr, dtype))
    mx.eval(out)
    addr = np.asarray(memoryview(out)).ctypes.data
    if addr % ALIGN:
        raise GrammarError(f"{name}: uploaded storage is not {ALIGN}-byte aligned (address % {ALIGN} = {addr % ALIGN})")
    return out


# ---------------------------------------------------------------------------
# tables: one mx.array per distinct (bank rows, read)
# ---------------------------------------------------------------------------


def _kernel_table(fam: int, rows: np.ndarray, byte: bool) -> np.ndarray:
    """The rows as a kernel reads them: E4M3 widened to exact half bits (NaN codes stay NaN), unless
    ``byte`` (the fp8 NAX operand); BF16 bits as uint16; E2M1 bytes."""
    if fam == mk.FAM_E4M3 and not byte:
        return e4m3fn_to_float32(rows).astype(np.float16).view(np.uint16)
    return rows.view(np.uint16) if fam == mk.FAM_BF16 else rows.astype(np.uint8)


class MetalTables:
    """The bank's rows on the GPU, each uploaded once per way a kernel reads it.

    Keyed by the row keys a projection holds: projections and units that read the same rows the
    same way hold the same ``mx.array`` object.
    """

    def __init__(self, bank: MetalTableBank):
        self.bank = bank
        self._held: "dict[tuple, mx.array]" = {}

    def get(self, keys: "tuple[str, ...]", fam: int, byte: bool = False) -> mx.array:
        """``[len(keys), 2^L]``: one row, or one per expert."""
        if (keys, fam, byte) not in self._held:
            rows = np.stack([self.bank.get(k) for k in keys])
            self._held[keys, fam, byte] = _upload(f"table {keys[0][:12]}", _kernel_table(fam, rows, byte),
                                                  _kernel_table(fam, rows[:1], byte).dtype)
        return self._held[keys, fam, byte]

    def __len__(self) -> int:
        return len(self._held)


def upload_metal_table_bank(bank: MetalTableBank) -> MetalTables:
    return MetalTables(bank)


# ---------------------------------------------------------------------------
# a projection's planes: E >= 1 experts, every word in one buffer
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class MetalArrays:
    """One projection on the GPU (a dense unit is one expert).  Every array is 16-byte aligned."""

    fam: int
    arity: int
    window_bits: int
    rate_max: int            # the widest rate any expert carries: the kernels' rate cases
    rows: int
    cols: int
    code_rows: int
    rows_p: int              # the code rows the words hold (a cut last tile ends below the next 512)
    n_experts: int
    words: mx.array          # uint32, every expert (+ mk.PAD_WORDS zero words)
    emeta: mx.array          # uint64 [E, 2]: first word, tile_words
    cmeta: mx.array          # uint32 [E, cols, 2]: (base << 4 | rate, perm) by permuted column
    pinit: mx.array          # uint32 [E, cols]: initial_state[perm]
    lut: mx.array            # [1 | E, 2^L]: BF16 bits, E4M3 as exact half bits, or E2M1 bytes
    lut_byte: "mx.array | None"   # E4M3 bytes as they are (the fp8 NAX operand)
    tstride: int             # 0: one table for every expert; else 2^L
    max_abs_weight: float    # host bound of |weight| (the float16 gather guard)
    rs: "mx.array | None" = None       # CHANNEL float32 [E, rows]
    splane: "mx.array | None" = None   # LUT uint8 [E * splane_n + TILE_ROWS]
    splane_n: int = 0
    s16g: "mx.array | None" = None     # LUT float32 [E, 16]: fl32(e4m3(scale_lut) * global_scale)
    s16r: "mx.array | None" = None     # LUT float32 [E, 16]: e4m3(scale_lut)
    gsc: "mx.array | None" = None      # LUT float32 [E]: global_scale
    half: int = 1

    def bind(self, P: str = "") -> dict:
        names = dict(words=self.words, emeta=self.emeta, cmeta=self.cmeta, pinit=self.pinit, lut=self.lut,
                     lutb=self.lut_byte, rs=self.rs, splane=self.splane, s16g=self.s16g, s16r=self.s16r,
                     gsc=self.gsc)
        return {P + n: v for n, v in names.items() if v is not None}

    def dims(self, P: str = "") -> dict:
        return {f"{P}tstride": self.tstride, f"{P}splane_n": self.splane_n, f"{P}hc": self.half}

    def require_item(self, item: int, what: str) -> None:
        """A kernel that reads ``item`` code rows at a time reads none past the rows the words hold."""
        if -(-self.code_rows // item) * item > self.rows_p:
            raise GrammarError(f"{what}: items of {item} code rows over {self.code_rows} rows pass the "
                               f"{self.rows_p} rows the words hold")

    @property
    def perm(self) -> mx.array:
        return self.cmeta[0, :, 1]


def _cmeta(planes: MetalPlanes) -> np.ndarray:
    """``(base << 4 | rate, perm)`` of each permuted column."""
    if planes.tile_words >= 1 << (32 - mk.RATE_BITS):
        raise GrammarError(f"tile_words {planes.tile_words} does not fit the {32 - mk.RATE_BITS}-bit cmeta base")
    meta = np.zeros(planes.cols, np.uint64)
    for rate, col0, n, word0 in planes.runs.tolist():
        meta[col0:col0 + n] = ((word0 + np.arange(n, dtype=np.uint64) * (TILE_ROWS // 32) * rate) << mk.RATE_BITS) | rate
    return np.stack([meta.astype(np.uint32), planes.perm.astype(np.uint32)], axis=1)


def _refuse_subnormal(name: str, values: np.ndarray, floor: float) -> None:
    small = (values != 0) & (np.abs(values) < floor)
    if small.any():
        raise GrammarError(f"{name}: {int(small.sum())} value(s) in (0, {floor:g}); the GPU flushes them to zero (FTZ)")


def _scale_arrays(experts: "tuple[MetalPlanes, ...]", table_max: float) -> dict:
    first = experts[0]
    if first.row_scale is not None:
        rs = np.stack([p.row_scale for p in experts])
        _refuse_subnormal("row_scale", rs, FP32_TINY)
        return dict(rs=_upload("row_scale", rs, np.float32), max_abs_weight=table_max * float(np.abs(rs).max()))
    if any(p.half != first.half or p.scale_plane.size != first.scale_plane.size for p in experts):
        raise GrammarError("E2M1 experts must share one block width and scale-plane size")
    s16r = np.stack([e4m3fn_to_float32(p.scale_lut) for p in experts])
    gsc = np.array([p.global_scale for p in experts], np.float32)
    s16g = (s16r * gsc[:, None]).astype(np.float32)
    # the smallest non-zero E2M1 value is 0.5, so a block scale of 2 * tiny keeps every weight normal
    _refuse_subnormal("E2M1 block scale fl32(e4m3 * global_scale)", s16g, 2 * FP32_TINY)
    return dict(splane=_upload("scale_plane", np.concatenate([p.scale_plane for p in experts]
                                                             + [np.zeros(TILE_ROWS, np.uint8)]), np.uint8),
                splane_n=first.scale_plane.size, half=int(first.half), s16g=_upload("s16g", s16g, np.float32),
                s16r=_upload("s16r", s16r, np.float32), gsc=_upload("global_scale", gsc, np.float32),
                max_abs_weight=6.0 * float(np.nanmax(np.abs(s16g))))


def _table_max(fam: int, rows: np.ndarray) -> float:
    if fam == mk.FAM_E2M1:
        return 1.0
    values = bf16_int16_to_float32(rows) if fam == mk.FAM_BF16 else e4m3fn_to_float32(rows)
    return float(np.nanmax(np.abs(values)))


def _arrays(experts: "tuple[MetalPlanes, ...]", words: np.ndarray, offsets: np.ndarray, keys: "tuple[str, ...]",
            tables: MetalTables) -> MetalArrays:
    first = experts[0]
    fam = family_code(first.grid_name, first.arity)
    rate_max = max(int(p.runs[-1, 0]) for p in experts)
    if rate_max >= 1 << mk.RATE_BITS:
        raise GrammarError(f"rate {rate_max} does not fit the {mk.RATE_BITS}-bit cmeta rate field")
    rows = np.stack([tables.bank.get(k) for k in keys])
    return MetalArrays(
        fam=fam, arity=first.arity, window_bits=first.window_bits, rate_max=rate_max, rows=first.rows,
        cols=first.cols, code_rows=first.code_rows, rows_p=first.rows_p, n_experts=len(experts),
        words=_upload("words", np.concatenate([words.view(np.uint32), np.zeros(mk.PAD_WORDS, np.uint32)]), np.uint32),
        emeta=_upload("emeta", np.stack([offsets[:-1], [p.tile_words for p in experts]], axis=1), np.uint64),
        cmeta=_upload("cmeta", np.stack([_cmeta(p) for p in experts]), np.uint32),
        pinit=_upload("initial_state", np.stack([p.initial_state[p.perm] for p in experts]), np.uint32),
        lut=tables.get(keys, fam), lut_byte=tables.get(keys, fam, byte=True) if fam == mk.FAM_E4M3 else None,
        tstride=0 if len(keys) == 1 else 1 << first.window_bits,
        **_scale_arrays(experts, _table_max(fam, rows)))


def upload_metal_planes(planes: MetalPlanes, tables: MetalTables) -> MetalArrays:
    """One dense unit (or a tied vocabulary) on the GPU."""
    validate_metal_planes(planes, tables.bank)
    return _arrays((planes,), planes.words, np.array([0, planes.words.size], np.int64), (planes.table_key,), tables)


@dataclasses.dataclass(frozen=True, eq=False)
class MetalRoutedArrays:
    """A routed layer on the GPU.  ``lockstep``: gate and up share (perm, runs) in every expert."""

    gate: MetalArrays
    up: MetalArrays
    down: MetalArrays
    lockstep: bool
    n_experts: int


def upload_metal_routed_stack(stack: MetalRoutedStack, tables: MetalTables) -> MetalRoutedArrays:
    """The stack on the GPU, its tables by ``stack.table_keys``: a projection whose experts share a table
    holds one row (stride 0), and projections that hold the same keys hold the same object."""
    validate_metal_routed_stack(stack, tables.bank)
    gate, up, down = (_arrays(proj.experts, proj.words, proj.word_offsets, keys, tables)
                      for proj, keys in zip(stack.projections, stack.table_keys))
    if gate.arity != up.arity:
        raise GrammarError(f"gate_proj (arity {gate.arity}) and up_proj (arity {up.arity}): h rows would not pair up")
    return MetalRoutedArrays(gate, up, down, stack.gate_up_lockstep, gate.n_experts)


# ---------------------------------------------------------------------------
# activations, ids and the kernels' scalars
# ---------------------------------------------------------------------------


def _activation(x, cols: int) -> mx.array:
    if not isinstance(x, mx.array) or x.dtype not in mk.ACT:
        raise GrammarError(f"x: expected an mx.array of {[str(d) for d in mk.ACT]}, got {getattr(x, 'dtype', type(x))}")
    if x.ndim < 1 or x.shape[-1] != cols:
        raise GrammarError(f"x: expected [..., {cols}], got {tuple(x.shape)}")
    return mx.contiguous(x.reshape(-1, cols))


def _device_ids(ids: mx.array) -> mx.array:
    """The ids, flat, at their own integer dtype: the kernels compare each as a 64-bit value and write NaN
    for one outside the range.  No host sync and no conversion launch."""
    return mx.contiguous(ids.reshape(-1))


@functools.lru_cache(maxsize=4096)
def _dims_array(values: "tuple[int, ...]") -> mx.array:
    return _upload("dims", np.array(values, np.int32), np.int32)


def _dims(**named) -> mx.array:
    """The kernels' scalars (``metal_kernels.DIMS``), one constant array per distinct value set."""
    return _dims_array(tuple(int(named.get(n, 0)) for n in mk.DIMS))


def _pow2(n: int) -> int:
    return 1 << max(0, n - 1).bit_length()


# ---------------------------------------------------------------------------
# gather_rows
# ---------------------------------------------------------------------------

_GATHER_TG = 256


def require_gather_dtype(arrs: MetalArrays, out_dtype) -> None:
    """A float16 gather of a unit whose weights can pass 65504 is refused: the rows would hold inf."""
    if out_dtype not in mk.ACT:
        raise GrammarError(f"out_dtype: expected one of {[str(d) for d in mk.ACT]}, got {out_dtype}")
    if out_dtype == mx.float16 and not arrs.max_abs_weight <= FP16_MAX:
        raise GrammarError(f"out_dtype float16: |weight| can reach {arrs.max_abs_weight:g} > {FP16_MAX:g}; "
                           "serve these rows as bfloat16 or float32")


def metal_gather_rows(arrs: MetalArrays, ids, out_dtype=mx.float32) -> mx.array:
    """Weight rows ``ids`` as ``out_dtype [len(ids), cols]``; float32 is bit-exact with the oracle.

    Host ids (a sequence or ``np.ndarray``) are checked on the host and refused by name.  An
    ``mx.array`` is never read back (no sync, so ``mlx-lm`` keeps its async decode pipeline): an id
    outside ``0..rows-1`` gives a NaN row and reads no plane.
    """
    if arrs.n_experts != 1:
        raise GrammarError(f"gather_rows reads one unit; these arrays hold {arrs.n_experts} experts")
    require_gather_dtype(arrs, out_dtype)
    if isinstance(ids, mx.array):
        if ids.ndim != 1 or not mx.issubdtype(ids.dtype, mx.integer):
            raise GrammarError(f"ids: expected a 1-D integer mx.array, got {ids.dtype} {tuple(ids.shape)}")
        dev = _device_ids(ids)
    else:
        host = np.asarray(ids)
        if host.ndim != 1 or (host.size and host.dtype.kind not in "iu"):
            raise GrammarError(f"ids: expected a 1-D integer array, got {host.dtype} with {host.ndim} dimension(s)")
        if host.size and not 0 <= int(host.min()) <= int(host.max()) < arrs.rows:
            raise GrammarError(f"ids: every id must be in 0..{arrs.rows - 1}")
        dev = mx.array(host.astype(np.int32))
    n = dev.shape[0]
    if n == 0:
        return mx.zeros((0, arrs.cols), out_dtype)
    kern = mk.gather_kernel(arrs.fam, arrs.window_bits, TILE_ROWS, arrs.arity)
    return kern({"ids": dev, **arrs.bind(), "dims": _dims(K=arrs.cols, rows=arrs.rows, rows_p=arrs.rows_p,
                                                         **arrs.dims())},
                template=[("OT", out_dtype)], grid=(-(-arrs.cols // _GATHER_TG) * _GATHER_TG, n, 1),
                threadgroup=(_GATHER_TG, 1, 1), output_shapes=[(n, arrs.cols)], output_dtypes=[out_dtype])[0]


# ---------------------------------------------------------------------------
# dense: the GEMV for M <= GEMV_M_MAX, P2 (NAX from threadgroup memory) below P1_M_MIN, P1 at and above
# ---------------------------------------------------------------------------


def gemv_cfg(arity: int, m: int) -> mk.DecodeCfg:
    """The activation tile grows to MT_MAX rows; a lane holds LANE_ACC accumulators and at most RB_MAX weight rows.

    Chosen from uncommitted dev A/B probes on M5 Pro (8192 x 2048): 64 accumulators at M = 2 and 4,
    32 weight rows for E2M1 at M = 1, and s 1, g 4 at the widest tile (s 2, g 2 below it).
    """
    mt = min(_pow2(m), MT_MAX)
    s, g = (1, 4) if mt == MT_MAX else (2, 2)
    return mk.DecodeCfg(rb=max(4, min(RB_MAX // arity, LANE_ACC // (arity * mt))), mt=mt, s=s, g=g)


def dense_path(arrs: MetalArrays, m: int) -> str:
    """``gemv`` for M <= GEMV_M_MAX (or K off the NAX grain), ``p2`` below the family's P1_M_MIN, else ``p1``."""
    if m <= GEMV_M_MAX or arrs.cols % mk.KT:
        return "gemv"
    return "p2" if m < P1_M_MIN[arrs.fam] else "p1"


def _decode(kind: str, item: str, projs, cfg: mk.DecodeCfg, x2: mx.array, routing: dict, n_items: int,
            n_out: int, out_dtype, lockstep: bool = False, **dims) -> mx.array:
    first = projs[0]
    first.require_item(cfg.rb, f"decode {cfg.tag()}")
    prefixes = ("g_", "u_") if kind == "gate_up" else ("",)
    kern = mk.decode_kernel(kind, item, tuple(p.fam for p in projs), cfg, first.window_bits, TILE_ROWS,
                            first.arity, max(p.rate_max for p in projs), lockstep)
    n_rb = -(-first.code_rows // (cfg.g * cfg.rb))
    bound = {"x": x2, **routing}
    named = dict(K=first.cols, rows=first.rows, code_rows=first.code_rows, rows_p=first.rows_p, n_rb=n_rb, **dims)
    for P, p in zip(prefixes, projs):
        bound.update(p.bind(P))
        named.update(p.dims(P))
    bound["dims"] = _dims(**named)
    template = {"template": [("OT", out_dtype)]} if kind == "linear" else {}
    return kern(bound, **template, grid=(n_rb * n_items * cfg.threads, 1, 1), threadgroup=(cfg.threads, 1, 1),
                output_shapes=[(n_out, first.rows)], output_dtypes=[out_dtype])[0]


def metal_dense_gemv(arrs: MetalArrays, x2: mx.array, out_dtype, cfg: "mk.DecodeCfg | None" = None) -> mx.array:
    m = x2.shape[0]
    cfg = cfg or gemv_cfg(arrs.arity, m)
    return _decode("linear", "dense", (arrs,), cfg, x2, {}, -(-m // cfg.mt), m, out_dtype, M=m)


def _nax(kind: str, item: str, projs, x2: mx.array, routing: dict, n_items: int, n_out: int, out_dtype,
         tm: int, tn: int, lockstep: bool = False, **dims) -> mx.array:
    first = projs[0]
    if first.cols % mk.KT:
        raise GrammarError(f"NAX reads K in steps of {mk.KT}; K = {first.cols}")
    first.require_item(tn // first.arity, f"NAX tn {tn}")
    prefixes = ("g_", "u_") if kind == "gate_up" else ("",)
    kern = mk.nax_kernel(kind, item, tuple(p.fam for p in projs), mk.ACT[x2.dtype], tm, tn, first.window_bits,
                         TILE_ROWS, first.arity, max(p.rate_max for p in projs), lockstep)
    bound = {"x": x2, **routing}
    named = dict(K=first.cols, rows=first.rows, code_rows=first.code_rows, rows_p=first.rows_p, **dims)
    for P, p in zip(prefixes, projs):
        bound.update(p.bind(P))
        named.update(p.dims(P))
    bound["dims"] = _dims(**named)
    template = {"template": [("OT", out_dtype)]} if kind == "linear" else {}
    return kern(bound, **template, grid=(-(-first.rows // tn) * 128, n_items, 1), threadgroup=(128, 1, 1),
                output_shapes=[(n_out, first.rows)], output_dtypes=[out_dtype])[0]


def p2_tm(m: int) -> int:
    return min(64, max(16, _pow2(m)))


def metal_dense_fused(arrs: MetalArrays, x2: mx.array, out_dtype, tm: "int | None" = None,
                      tn: int = TAIL_ROWS) -> mx.array:
    """Path P2: per K step, decode B and gather A into threadgroup memory, then matmul2d; nothing decoded leaves the core."""
    m = x2.shape[0]
    tm = tm or p2_tm(m)
    return _nax("linear", "dense", (arrs,), x2, {}, -(-m // tm), m, out_dtype, tm, tn, M=m)


def metal_dense_prefill(arrs: MetalArrays, x2: mx.array, out_dtype, chunk_bytes: "int | None" = None) -> mx.array:
    """Path P1: decode tiles into a ``[K, n]`` device chunk, matmul2d it, scale, store; chunk by chunk."""
    m, k = x2.shape
    if k % mk.KT:
        raise GrammarError(f"P1 reads K in steps of {mk.KT}; K = {k}")
    a_ct = mk.ACT[x2.dtype]
    bt = mk.b_type((arrs.fam,), a_ct)
    elem = 1 if bt == "fp8" else 2
    tile_rows = TILE_ROWS * arrs.arity
    n_tiles_all = -(-arrs.code_rows // TILE_ROWS)
    tiles = max(1, (chunk_bytes or CHUNK_BYTES[elem]) // (k * elem * tile_rows))
    tm, tn = (32 if m <= 32 else 64), TAIL_ROWS
    arrs.require_item(tn // arrs.arity, f"P1 tn {tn}")
    xp = mx.take(x2, arrs.perm, axis=1)
    xp = mx.contiguous(mx.pad(xp, [(0, -m % tm), (0, 0)]) if m % tm else xp)
    decode = mk.chunk_decode_kernel(arrs.fam, bt, arrs.window_bits, TILE_ROWS, arrs.arity, arrs.rate_max)
    nax = mk.chunk_nax_kernel(arrs.fam, a_ct, bt, tm, tn)
    dims = _dims(K=k, rows=arrs.rows, code_rows=arrs.code_rows, rows_p=arrs.rows_p, **arrs.dims())
    b_dtype = {"fp8": mx.uint8, "half": mx.float16, "bfloat": mx.bfloat16}[bt]
    outs = []
    for t0 in range(0, n_tiles_all, tiles):
        n_code = min(tiles * TILE_ROWS, arrs.rows_p - t0 * TILE_ROWS)
        n_rows, row0 = n_code * arrs.arity, t0 * tile_rows
        bc = decode({**arrs.bind(), "code0": t0 * TILE_ROWS, "n_rows": n_rows, "dims": dims},
                    grid=(-(-n_code // (32 * mk.CHUNK_RB)) * 32 * mk.CHUNK_KS, -(-k // mk.CHUNK_KS), 1),
                    threadgroup=(32 * mk.CHUNK_KS, 1, 1), output_shapes=[(k, n_rows)], output_dtypes=[b_dtype])[0]
        n_out = min(n_rows, arrs.rows - row0)
        outs.append(nax({"xp": xp, "Bc": bc, **arrs.bind(), "M": m, "Mp": xp.shape[0], "K": k, "n_rows": n_rows,
                         "row0": row0, "n_out": n_out},
                        template=[("OT", out_dtype)], grid=(-(-n_out // tn) * 128, -(-m // tm), 1),
                        threadgroup=(128, 1, 1), output_shapes=[(m, n_out)], output_dtypes=[out_dtype])[0])
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)


def metal_dense(arrs: MetalArrays, x: mx.array, out_dtype=None) -> mx.array:
    """``x @ W.T`` as ``[..., rows]``: FP32 accumulation and epilogue, ``out_dtype`` (default: x's)."""
    if arrs.n_experts != 1:
        raise GrammarError(f"a dense unit is one expert; these arrays hold {arrs.n_experts}")
    lead = x.shape[:-1] if isinstance(x, mx.array) else ()
    x2 = _activation(x, arrs.cols)
    out_dtype = out_dtype or x.dtype
    m = x2.shape[0]
    if m == 0:
        return mx.zeros((*lead, arrs.rows), out_dtype)
    path = dense_path(arrs, m)
    run = {"gemv": metal_dense_gemv, "p2": metal_dense_fused, "p1": metal_dense_prefill}[path]
    return run(arrs, x2, out_dtype).reshape(*lead, arrs.rows)


# ---------------------------------------------------------------------------
# routed experts: gate/up SwiGLU into h (FP32), then down into [T * k, H]
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RoutedPlan:
    """How one call is served: the decode path (two GEMV schedules) or grouped NAX (one M x N tile)."""

    path: str
    gate_up: "mk.DecodeCfg | None" = None
    down: "mk.DecodeCfg | None" = None
    tm: int = 0
    tn: int = TAIL_ROWS


def routed_plan(ra: MetalRoutedArrays, t: int, k: int) -> RoutedPlan:
    """NAX once the expected pairs per expert ``T k / E`` pass ``NAX_ABOVE`` for the family, else decode.

    Decode: ``M_e = ceil(T k / E)`` pairs per work item, gate/up by ``GATE_UP`` (weight rows per lane, s, g), down
    ``s 1, g 4`` holding 32.
    """
    m_e = 1 if t == 1 else -(-t * k // ra.n_experts)
    if t * k > NAX_ABOVE[ra.gate.fam] * ra.n_experts and not (ra.gate.cols % mk.KT or ra.down.cols % mk.KT):
        return RoutedPlan("nax", tm=16 if m_e <= NAX_TM_SMALL_MAX else 32)
    mt, ar = min(_pow2(m_e), MT_MAX), ra.gate.arity
    rows, s, g = GATE_UP[ra.gate.fam]
    return RoutedPlan("decode", gate_up=mk.DecodeCfg(max(4, rows // (ar * mt)), mt, s, g),
                      down=mk.DecodeCfg(max(4, RB_MAX // (ra.down.arity * mt)), mt, s=1, g=4))


def n_items_bound(n_pairs: int, n_experts: int, mt: int) -> int:
    """Work items any routing of ``n_pairs`` pairs can need: the sum of ceil(count / mt) over E + 1 buckets."""
    return -(-n_pairs // mt) + min(n_experts + 1, n_pairs)


def metal_routed_swiglu(ra: MetalRoutedArrays, x: mx.array, inds: mx.array, out_dtype=None,
                        plan: "RoutedPlan | None" = None) -> mx.array:
    """``down(silu(gate(x)) * up(x))`` per (token, slot): ``[..., k, H]``.  ``h`` stays FP32 in between.

    No host sync.  ``T == 1`` on the decode path keeps router order (a slot per work item); otherwise
    the route kernel buckets the pairs by expert on the GPU.  An expert id outside ``0..E-1`` is never
    read: its rows come back NaN.
    """
    hidden = ra.gate.cols
    lead = x.shape[:-1] if isinstance(x, mx.array) else ()
    x2 = _activation(x, hidden)
    if (not isinstance(inds, mx.array) or not mx.issubdtype(inds.dtype, mx.integer) or inds.ndim < 1
            or inds.shape[:-1] != lead):
        raise GrammarError(f"indices: expected an integer mx.array [..., k] matching x {tuple(lead)}, got "
                           f"{getattr(inds, 'dtype', type(inds))} {tuple(getattr(inds, 'shape', ()))}")
    t, k = x2.shape[0], inds.shape[-1]
    n_pairs = t * k
    out_dtype = out_dtype or x.dtype
    if n_pairs == 0:
        return mx.zeros((*lead, k, ra.down.rows), out_dtype)
    flat = _device_ids(inds)
    plan = plan or routed_plan(ra, t, k)
    dims = dict(n_experts=ra.n_experts, k_slots=k)
    if plan.path == "decode":
        gu, dn = plan.gate_up, plan.down
        if t == 1 and gu.mt == 1 and dn.mt == 1:
            item, r_gu, r_dn, n_gu, n_dn = "direct", {"inds": flat}, {"inds": flat}, k, k
        else:
            seg, tiles, order = _route(flat, ra.n_experts, (gu.mt, dn.mt))
            item = "sorted"
            r_gu, r_dn = ({"tile_off": tiles[c.mt], "seg_off": seg, "order": order} for c in (gu, dn))
            n_gu, n_dn = (n_items_bound(n_pairs, ra.n_experts, c.mt) for c in (gu, dn))
        h = _decode("gate_up", item, (ra.gate, ra.up), gu, x2, r_gu, n_gu, n_pairs, mx.float32, ra.lockstep, **dims)
        y = _decode("linear", item, (ra.down,), dn, h, r_dn, n_dn, n_pairs, out_dtype, **dims)
    else:
        seg, tiles, order = _route(flat, ra.n_experts, (plan.tm,))
        routing = {"tile_off": tiles[plan.tm], "seg_off": seg, "order": order}
        n_items = n_items_bound(n_pairs, ra.n_experts, plan.tm)
        h = _nax("gate_up", "sorted", (ra.gate, ra.up), x2, routing, n_items, n_pairs, mx.float32, plan.tm, plan.tn,
                 ra.lockstep, **dims)
        y = _nax("linear", "sorted", (ra.down,), h, routing, n_items, n_pairs, out_dtype, plan.tm, plan.tn, **dims)
    return y.reshape(*lead, k, ra.down.rows)


def _route(flat: mx.array, n_experts: int, mts: "tuple[int, ...]"):
    """``(seg_off, {mt: tile_off}, order)`` on the GPU."""
    mts = tuple(sorted(set(mts)))
    outs = mk.route_kernel(n_experts, mts)(
        {"inds": flat}, grid=(mk.ROUTE_TG, 1, 1), threadgroup=(mk.ROUTE_TG, 1, 1),
        output_shapes=[(n_experts + 2,)] * (1 + len(mts)) + [(flat.size,)], output_dtypes=[mx.int32] * (2 + len(mts)))
    return outs[0], dict(zip(mts, outs[1:-1])), outs[-1]
