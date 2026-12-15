"""The fused window kernel's E2M1 family (tessera#690, tessera#750).

A fourth library of ``serving/csrc/routed_fused_window.cu``,
``tessera_routed_fused_e2m1`` (``-DTESSERA_ROUTED_FUSED_FP4=1``, built for the
architecture-specific target ``sm_120a`` or ``sm_121a``), serves the Tessera-4 wire -- the
E2M1x2 window body over the LUT16 scale plane -- on the block-scaled FP4
tensor-core instruction
``mma.sync.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.e2m1.e2m1.f32.ue4m3``.

What it computes.  The weight is ``e2m1(code) * ue4m3(lut[nibble]) *
global``: the producers decode each 64-column chunk's tuple codes from the
window stream into a packed E2M1 B tile and its LUT16 nibbles into the
instruction's UE4M3 group scales. When ``two_term_act=False`` (T1), the static
activation uses the NVFP4 route's ``scaled_fp4_quant`` at the layer's static
global ``gs`` (E2M1 codes and UE4M3 group-16 scales;
``kernel_a4.a4_quantize_activation``). Both modes chain K64 MMAs in hardware FP32.
T1 multiplies the result in FP32 by the per-expert ratio ``global / gs``
before the bf16 boundary -- the activation contract ``e2m1_group16_ue4m3_static``
the NVFP4 routes execute. When ``two_term_act=True`` (T2), the activation
contract is ``e2m1_group16_ue4m3_dynamic_t2``.
The epilogue multiplies each dot by the role's or expert's weight global and
the reciprocal of its row multiplier in FP64, adds the two terms, and rounds
the sum once to bf16; in gate/up mode 0, SwiGLU then reads those bf16 values
and rounds its output to bf16.  The launches are the other families': gate/up with the
SwiGLU epilogue (mode 0) or route-preserved (mode 1), the down projection
into route-sorted rows reduced per token in fixed order (mode 2), and the
dense identity (E = 1) with an optional K split.

Geometry.  A chunk is one instruction's K (64 columns); an item is 256
output rows (gate/up: 128 gate rows and the same 128 up rows). A superblock
holds 64 static routes or 32 dynamic two-term routes. Columns must be a multiple of 64
and at least 256, the intermediate size a multiple of 128 and the hidden size of 256; a dense
projection's rows a multiple of 32 (the last block is decoded whole from the
wire's padded tile and written only below its rows).  Every
column rate 1..8 and every adjacent two-run table is instantiated at three
word stages; the largest launch (gate/up, rate 8) needs 93,648 B of shared
memory.

The production NVFP4 routes load this native WINDOW owner for dense and routed units.
The serving contract publishes its extension and launch identities.
Old TCQ receipts do not attest this body or owner.
Full arithmetic qualification remains separate from exact fixtures and conditional random checks.
"""

from __future__ import annotations

import dataclasses
import os

import torch

from .e2m1_scale_groups import E2M1_SCALE_GROUPS, scale_group_reason
from .e2m1_scales import require_positive_scale, static_global_ratio
from .errors import GrammarError
from .fp8 import POSITIVE_FINITE_E4M3FN
from .routed_class_dispatch import _Routing
from .window_layout import TILE_ROWS, tiled_rows
from .routed_fused import (
    MODULE_NAME_VALUE,
    RATE_MAX,
    RATE_MIN,
    SLOT_WORDS_MAX,
    TABLE_ENTRIES,
    require_shared_table_layout,
    class_table_banks,
    shared_tables,
    WINDOW_BITS,
    BM,
    _cflags,
    _routing_tables,
    _run_stack_reason,
    _sm_count,
    build_library,
    device_cache,
    load_for_device,
    dense_k_split_bandwidth,
    pair_tile_words,
    perm_reason,
    run_pair,
    slot_words_for_pair,
    words_by_expert,
)

__all__ = [
    "BK",
    "BN",
    "DENSE_ROWS",
    "HALF_ROWS",
    "MIN_COLS",
    "MODULE_NAME",
    "FusedRoutedE2M1MoE",
    "chunk_desc",
    "DenseE2M1Role",
    "DenseE2M1RoleT2",
    "dense_forward",
    "dense_forward_quantized",
    "dense_forward_t2",
    "dense_forward_quantized_t2",
    "quantize_t2",
    "prepare_dense_role_t2",
    "dense_role_reason",
    "dense_k_split",
    "dense_split_max",
    "e2m1_tail",
    "fused_routed_e2m1_supported",
    "held_rows",
    "prepare_dense_role",
    "prepare_dense_roles",
    "projection_tables",
    "resident_rows",
    "smem_bytes",
]

MODULE_NAME = "tessera_routed_fused_e2m1"
# Standalone E2M1 window experiment; not the serving WINDOW class selector.
ENV_TOGGLE_E2M1 = "TESSERA_ROUTED_FUSED"
#: The family's geometry (``fp4`` in the kernel source), checked against the
#: built library's attributes by :func:`_ext`.
BM_T2 = BM // 2
BN = 256
HALF_ROWS = 128
BK = 64
MIN_COLS = 4 * BK
DESC_WORDS = 4
WORD_STAGES = 3
#: A dense projection's rows are a multiple of this: one 16-byte part of the
#: LUT16 plane's row run (two rows per byte).
DENSE_ROWS = 32
#: The last tile of a routed stack or dense role holds whole items of this
#: many tuples (``fp4::TAIL_TUPLES``, tessera#2694): one item of ``BN`` rows, and an
#: even 64-tuple piece count, so each column of the cut tile starts 16-byte
#: aligned for the kernel's copies.
TAIL_TUPLES = BN // 2
#: Fixed dynamic shared memory per launch mode: the code tables (16 KB each),
#: two 8 KB B stages and their scales, four A slots, the descriptor and
#: scale-plane rings.
SMEM_FIXED = {0: 62_160, 1: 62_160, 2: 45_712}


def smem_bytes(mode: int, slot_words: int, *, shared: bool = False) -> int:
    """Dynamic shared memory the launch of ``mode`` needs at
    ``slot_words``-word slots (``fp4::smem_bytes``): three word stages of
    ``2 * 4`` 16-column groups, ``16 * (slot_words + 4) + 8`` words each.
    ``shared``: gate and up read one code table, so the 16 KB second table
    is omitted (tessera#2560)."""
    group_ints = 16 * (int(slot_words) + 4) + 8
    second = TABLE_ENTRIES if shared and int(mode) != 2 else 0
    return SMEM_FIXED[int(mode)] + WORD_STAGES * 2 * (BK // 16) * group_ints * 4 - second


def dense_split_max(cols: int) -> int:
    """The largest K split the dense launch takes at ``cols`` columns.

    The producers write item ``i + 2``'s descriptor into item ``i``'s slot
    once item ``i + 1``'s last chunk has waited for the chunk two before it
    to be consumed; the consumers read item ``i``'s slot before they release
    its first chunk.  Items ``i`` and ``i + 1`` of three chunks or more
    between them order the two, so every split item keeps two chunks:
    ``floor(nk / S) >= 2``.  The library refuses a larger split by name.
    """
    return int(cols) // BK // 2


def dense_k_split(m: int, role) -> int:
    """The K split the dense launch of ``role`` runs at ``m`` rows.

    The launch sums a split with the reduce kernel, so this is
    :func:`tessera.routed_fused.dense_k_split_bandwidth` on this launch's
    geometry: ``BN``-row blocks, :func:`dense_split_max`, and ``tile_words``
    per tile of ``TILE_ROWS`` tuples, which is ``2 * TILE_ROWS`` weight rows.
    At decode a role of a few blocks unsplit runs on a few SMs (tessera#2749).
    """
    device = role.words.device
    sms = _sm_count(device.index if device.index is not None else torch.cuda.current_device())
    return dense_k_split_bandwidth(m, role.rows, role.cols, sms, tile_words=role.tile_words,
                                   two_term=isinstance(role, DenseE2M1RoleT2), block_rows=BN,
                                   split_max=dense_split_max(role.cols), tile_rows=2 * TILE_ROWS)


PREFETCH_ENV = "TESSERA_ROUTED_FUSED_FP4_A_PREFETCH"


def activation_prefetch() -> int:
    """Default-off #875 experiment; invalid arms fail before compilation."""
    value = os.environ.get(PREFETCH_ENV, "0")
    if value not in ("0", "4"):
        raise GrammarError(f"{PREFETCH_ENV} must be 0 (baseline) or 4 (experimental)")
    return int(value)


def library_abi(prefetch: int) -> "tuple[tuple[str, object], ...]":
    """The attributes a loaded library must publish, with the values this module expects.
    ``ROUTED_PDL``: the routed launch takes the programmatic-dependent-launch flag (tessera#2734)."""
    return (("BM", BM), ("BM_T2", BM_T2), ("BN", BN), ("HALF_ROWS", HALF_ROWS), ("BK", BK),
            ("TAIL_TUPLES", TAIL_TUPLES), ("ROUTED_PDL", True),
            ("MAX_SCALE_SHIFT", max(E2M1_SCALE_GROUPS).bit_length() - 5),
            ("RATE_MIN", RATE_MIN), ("RATE_MAX", RATE_MAX), ("SLOT_WORDS_MAX", SLOT_WORDS_MAX),
            ("WORD_STAGES", WORD_STAGES), ("DESC_WORDS", DESC_WORDS),
            ("WINDOW_BITS", WINDOW_BITS), ("SMEM_FIXED_GATE_UP", SMEM_FIXED[0]),
            ("SMEM_FIXED_DOWN", SMEM_FIXED[2]), ("FAMILY_FP8", False),
            ("FAMILY_MMA8", False), ("FAMILY_FP4", True), ("A_PREFETCH", prefetch))


def _check_library(lib, prefetch: int) -> None:
    """The producer owner's single ABI rule, checked when the library loads."""
    require_shared_table_layout(lib, MODULE_NAME)
    for name, want in library_abi(prefetch):
        got = getattr(lib, name, None)
        if got != want:
            raise GrammarError(
                f"{MODULE_NAME} was built with {name}={got!r}; this module expects {want!r}. "
                "Rebuild the library from this source (a TESSERA_LOAD_BUILT library predates it)")


def _ext(*, device=None):
    """Freeze the prefetch setting while keeping a separate build per device."""
    global _LIB_PREFETCH
    prefetch = activation_prefetch()
    if _LIB_PREFETCH is not None and prefetch != _LIB_PREFETCH:
        raise GrammarError(f"{PREFETCH_ENV} changed after the E2M1 library was loaded")
    if _LIB is not None:  # The qualification harness supplies an exact retained GB10 library.
        return _LIB
    lib = _load(prefetch, device=device)
    _LIB_PREFETCH = prefetch
    return lib


@device_cache
def _load(prefetch, *, device=None):
    from torch.utils.cpp_extension import load

    def compile_fn(src, build, token, verbose):
        flags = _cflags(token, False, False, True)
        if prefetch:
            flags.append(f"-DTESSERA_ROUTED_FUSED_FP4_A_PREFETCH={prefetch}")
            return load(
                name="tessera_routed_fused_e2m1_apf4",
                sources=[src], build_directory=build,
                extra_cuda_cflags=flags, verbose=verbose)
        return load(
            name="tessera_routed_fused_e2m1",   # literal: a scanner reads it
            sources=[src], build_directory=build,
            extra_cuda_cflags=flags, verbose=verbose)

    module = MODULE_NAME + ("_apf4" if prefetch else "")
    lib = load_for_device(device, build_library, module, MODULE_NAME_VALUE, compile_fn)
    _check_library(lib, prefetch)
    return lib


_LIB = None
_LIB_PREFETCH = None


def smem_reason(mode: int, slot_words: int, device: torch.device) -> "str | None":
    """Why the device cannot hold the launch of ``mode`` at ``slot_words``,
    or ``None``."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    need = smem_bytes(mode, slot_words)
    have = int(load_for_device(device, _ext).max_dynamic_smem_bytes(index))
    if need <= have:
        return None
    return (f"the E2M1 launch of mode {mode} needs {need} B of shared memory at {slot_words}-word "
            f"slots; this device gives a block {have} B")


def chunk_desc(perm: torch.Tensor, n_lo: int, cols: int) -> torch.Tensor:
    """The E2M1 family's per-64-column chunk descriptors.

    int32 ``[E, cols / 64, 4]``: words 0 and 1 are the chunk's high-rate mask
    (bit ``c`` of word ``c >> 5`` set when original column ``64 kc + c`` is in
    the high-rate run), word 2 the number of low-rate columns in the chunks
    before, word 3 zero.  The kernel keeps the chunk in ORIGINAL column order
    (a producer decodes 16 consecutive columns per instruction slot) and recovers
    each column's rank within its run by counting mask bits (``col_map4``).
    A one-run unit's map is computed, not read, but its descriptors are built
    all the same so every launch takes one tensor shape.
    """
    p = perm.reshape(-1, cols).to(torch.int64)
    e = int(p.shape[0])
    nk = cols // BK
    device = p.device
    is_hi_pos = (torch.arange(cols, device=device) >= n_lo).to(torch.int64)
    is_hi_col = torch.zeros(e, cols, dtype=torch.int64, device=device)
    is_hi_col.scatter_(1, p, is_hi_pos.expand(e, cols))
    chunk = is_hi_col.reshape(e, nk, 2, 32)
    masks = (chunk << torch.arange(32, dtype=torch.int64, device=device)).sum(dim=3)    # [E, nk, 2]
    cnt_lo = BK - chunk.sum(dim=(2, 3))
    desc = torch.zeros(e, nk, DESC_WORDS, dtype=torch.int64, device=device)
    desc[..., :2] = masks
    desc[..., 2] = torch.cumsum(cnt_lo, dim=1) - cnt_lo
    # the masks are 32-bit patterns: reinterpret the high bit as int32's sign
    desc = torch.where(desc >= 1 << 31, desc - (1 << 32), desc)
    return desc.to(torch.int32).contiguous()


def lut_bytes_reason(lut: torch.Tensor) -> "str | None":
    """``lane_planes.lut_bytes_reason``, restated here because importing
    ``lane_planes`` would widen this module's reach (graph impact)."""
    top = int(lut.view(torch.uint8).max()) if lut.numel() else 0
    return None if top <= POSITIVE_FINITE_E4M3FN[-1] else (
        f"LUT scale byte {top:#04x} is outside the finite nonnegative UE4M3 bytes "
        f"0..{POSITIVE_FINITE_E4M3FN[-1]}, the only bytes on which signed E4M3 and UE4M3 agree")


def fused_routed_e2m1_supported(gate, up, down) -> "str | None":
    """Why the E2M1 library refuses a stack, or ``None`` when it serves it.

    The wire checks of :func:`fused_routed_window_supported` (window bits 14,
    one run table per stack that is the kernel's run pair, the packer's column
    order, one tile stride for gate and up), on the E2M1 family's bundles:
    each carries its code table, LUT16 scale plane, UE4M3 table and global
    (``window_gemm_grouped``'s e2m1 fields).  The geometry is the family's:
    columns a multiple of 64 (one FP4 instruction's K) and at least 256, the
    intermediate size a multiple of 128 rows and the hidden size of 256.
    """
    from .kernel_window_gemv import require_legacy_word_layout
    try:
        for b in (gate, up, down):
            require_legacy_word_layout(getattr(b, "word_layout", "legacy"),
                                       "the E2M1 routed window reader")
    except GrammarError as exc:
        return str(exc)
    if os.environ.get(ENV_TOGGLE_E2M1, "1") == "0":
        return f"disabled by {ENV_TOGGLE_E2M1}=0"
    bundles = {"gate": gate, "up": up, "down": down}
    if any(getattr(b, "expert_halves", None) is not None for b in bundles.values()):
        return "mixed scale_group_k requires expert_classes and a uniform class view"
    e = int(down.experts)
    for name, b in bundles.items():
        if b.family != "e2m1":
            return f"{name} family {b.family!r}; this library serves the e2m1 family"
        if b.device.type != "cuda":
            return f"{name} lives on {b.device}; the lane is CUDA"
        if b.window_bits != WINDOW_BITS:
            return f"{name} window_bits {b.window_bits} != {WINDOW_BITS}"
        if int(b.experts) != e:
            return f"{name} has {b.experts} experts, down has {e}"
        from .serving.scheme import e2m1_shape_reason
        why = e2m1_shape_reason(b.rows, b.cols, structure="routed_moe",
                                projection={"gate": "gate_proj", "up": "up_proj",
                                            "down": "down_proj"}[name])
        if why is not None:
            return why
        if reason := scale_group_reason(b.cols, b.half):
            return f"{name} {reason}"
        why = _run_stack_reason(name, b, e, tail=TAIL_TUPLES) or resident_rows(b)[1]
        if why is not None:
            return why
        if b.device != down.device:
            return f"{name} lives on {b.device}, down on {down.device}"
        # One code table every expert reads (tessera#2560), or one per expert.
        tables = 1 if b.codes_all is not None and b.codes_all.shape[:1] == (1,) else e
        for field, shape, dtype in (("codes_all", (tables, TABLE_ENTRIES), torch.uint8),
                                    ("scale_plane_all", (e, b.rows * (b.cols // b.half) // 2), torch.uint8),
                                    ("scale_lut_all", (e, 16), torch.uint8),
                                    ("global_all", (e,), torch.float32)):
            t = getattr(b, field)
            if t is None or tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous():
                return f"{name} {field} must be a contiguous {dtype} {list(shape)}"
        if why := lut_bytes_reason(b.scale_lut_all):
            return f"{name} {why}"
    if gate.rows != up.rows or gate.rows != down.cols:
        return f"gate rows {gate.rows}, up rows {up.rows} and down cols {down.cols} disagree"
    if gate.half != up.half:
        return f"gate half {gate.half} != up half {up.half}"
    if gate.cols != up.cols:
        return f"gate cols {gate.cols} != up cols {up.cols}"
    if gate.cols != down.rows:
        return f"gate cols {gate.cols} != down rows {down.rows}"
    if int(gate.tile_words[0]) != int(up.tile_words[0]):
        return (f"gate tile_words {int(gate.tile_words[0])} != up tile_words {int(up.tile_words[0])}; "
                "the gate/up launch reads one tile stride for both")
    if resident_rows(gate)[0] != resident_rows(up)[0]:
        return (f"gate holds {resident_rows(gate)[0]} tuples and up {resident_rows(up)[0]}; "
                "the gate/up launch reads one word layout for both")
    for mode, bs in ((0, (gate, up)), (2, (down,))):
        slot = max(slot_words_for_pair(run_pair(b.runs_all.reshape(e, -1, 4)[0], b.cols)[0]) for b in bs)
        why = smem_reason(mode, slot, down.device)
        if why is not None:
            return why
    return None


def e2m1_tail(rdna: bool) -> int:
    """The ``tail`` of an E2M1 unit that an NVFP4 intake prepares
    (``compact_prep``): the RDNA repack reads whole tiles, and the CUDA dense
    and routed launches read a last tile cut to whole items (tessera#2694)."""
    return TILE_ROWS if rdna else TAIL_TUPLES


def resident_rows(bundle) -> "tuple[int | None, str | None]":
    """:func:`held_rows` of a routed stack: the tuples each expert's words hold."""
    return held_rows(bundle.total_words.reshape(-1).tolist(), int(bundle.tile_words.reshape(-1)[0]),
                     int(bundle.rows) // 2)


def held_rows(totals, tile_words: int, code_rows: int) -> "tuple[int | None, str | None]":
    """``(rows_p, None)``: the tuples that one word count in ``totals`` holds
    -- whole ``TILE_ROWS``-tuple tiles, then whole ``TAIL_TUPLES`` items up to
    the last of ``code_rows`` tuples, at most a whole tile (tessera#2694) --
    or ``(None, reason)``."""
    totals = sorted({int(t) for t in totals})
    rows_p, rem = divmod(totals[0] * TILE_ROWS, tile_words)
    if (len(totals) != 1 or rem or rows_p % TAIL_TUPLES
            or not tiled_rows(code_rows, TAIL_TUPLES) <= rows_p <= tiled_rows(code_rows)):
        return None, (f"{totals} words each: the launch reads one count of whole "
                      f"{TAIL_TUPLES}-tuple items at {tile_words} words per {TILE_ROWS} tuples, "
                      f"holding the {code_rows} tuples within their last tile")
    return rows_p, None


def projection_tables(bundle) -> "tuple[torch.Tensor, torch.Tensor, int, int]":
    """``(runs, desc, tile_words, slot_words)`` of one E2M1 projection: the
    stack's run pair broadcast to int32 ``[E, 8]``, the chunk descriptors
    (:func:`chunk_desc`), the wire's words per 512-tuple tile and the
    word-stage slot the pair needs (the caller has admitted the stack)."""
    e = int(bundle.experts)
    pair, why = run_pair(bundle.runs_all.reshape(e, -1, 4)[0], bundle.cols)
    if pair is None:
        raise GrammarError(f"the fused E2M1 lane refuses this projection: {why}")
    return (pair.reshape(1, 8).expand(e, 8).contiguous(),
            chunk_desc(bundle.perm_all, int(pair[2]), int(bundle.cols)),
            pair_tile_words(pair), slot_words_for_pair(pair))


def _require_static_global_present(what: str, value) -> None:
    if value is None:
        raise GrammarError(f"{what} is required when two_term_act=False")


def _static_global(value, device: torch.device, what: str) -> torch.Tensor:
    _require_static_global_present(what, value)
    g = torch.as_tensor(value, dtype=torch.float32, device=device).detach().clone()
    if g.numel() != 1:
        raise GrammarError(f"{what} is one static scalar per GEMM input; got {g.numel()} values")
    return require_positive_scale(g.reshape(()), what)


def _refuse_t2_static_global(field: str, value) -> None:
    if value is not None:
        raise GrammarError(f"two_term_act uses dynamic activation scales and refuses static {field}")


@dataclasses.dataclass(frozen=True)
class _E2M1Operands:
    """One projection of one class: views of the stack's planes, and its launch tables."""
    words: torch.Tensor
    codes: torch.Tensor
    init: torch.Tensor
    has_init: torch.Tensor
    plane: torch.Tensor
    lut: torch.Tensor
    scale: torch.Tensor       # T1: the FP32 epilogue ratio; T2: the weight global
    runs: torch.Tensor
    desc: torch.Tensor


@dataclasses.dataclass(frozen=True)
class _E2M1Class:
    """One contiguous storage class ``[start, end)``: its own rates, strides and cut tail."""
    start: int
    end: int
    gate: _E2M1Operands
    up: _E2M1Operands
    down: _E2M1Operands
    tile_words_gate_up: int
    tile_words_down: int
    slot_words_gate_up: int
    slot_words_down: int
    rows_p_gate_up: int
    rows_p_down: int
    scale_shift_gate_up: int = 0
    scale_shift_down: int = 0

    def named_tensors(self):
        """The run and chunk tables this class owns; its other operands view tensors the
        owner declares (bundle planes, shared codes, ratios), so they are not named twice."""
        for part in ("gate", "up", "down"):
            for field in ("runs", "desc"):
                yield f"{part}.{field}", getattr(getattr(self, part), field)


def _class_operands(full, view, start, end, scale, codes) -> "tuple[_E2M1Operands, int, int]":
    """Views of the full stack's planes over one class, the class's own run and chunk tables,
    and its tile and slot words."""
    runs, desc, tile_words, slot_words = projection_tables(view)
    return (_E2M1Operands(words_by_expert(view), codes, full.init_all[start:end], full.has_init[start:end],
                          view.scale_plane_all, full.scale_lut_all[start:end], scale[start:end],
                          runs, desc), tile_words, slot_words)


@dataclasses.dataclass(frozen=True)
class _E2M1ClassKernel:
    """The routed class dispatcher's binding: one native launch per class, absolute work units."""
    two_term_act: bool
    inter: int
    hidden: int

    def work_shape(self, mode, tokens, index, parameters):
        return (BM_T2 if self.two_term_act else BM,
                self.hidden // BN if mode == 2 else self.inter // HALF_ROWS)

    def prepare_input(self, x, a_scale, rows, family, device):
        raise GrammarError("the E2M1 owner quantizes its own activations")

    def launch(self, mode, x, a_scale, *, index, start, end, prefix, counter, routing, parameters,
               bm, work_units, empty_scale, a_row_mode, mul_weight, limit, out):
        _launch_class(mode, parameters["classes"][index], self.hidden if mode == 2 else self.inter, x, a_scale,
                      routing.offsets[start:end + 1], prefix[start:end + 1], counter, routing,
                      two_term_act=self.two_term_act, pdl=index != parameters["lead"],
                      a_row_mode=a_row_mode, mul_weight=mul_weight, limit=limit, out=out,
                      globals_=parameters["globals"], counters=parameters["executed"])


def _require_writes(planes, out, counters, **inputs):
    from .kernel_window_gemv import require_kernel_buffers

    if out is None and counters is None:
        return
    # The quantizer resolves negative views. Check their original byte ranges.
    fields = dict(planes)
    fields.update((name, t._neg_view() if t.is_neg() else t) for name, t in inputs.items())
    require_kernel_buffers(fields, out=out, counters=counters)


def _launch_class(mode, c: _E2M1Class, rows: int, xq, sfa, offsets, prefix, counter, routing, *, two_term_act,
                  a_row_mode, mul_weight, limit, out, globals_, counters, pdl=False) -> None:
    """One native launch over class ``c``'s experts on the caller's stream; ``rows`` is the projection's N.

    ``pdl``: launch as a programmatic dependent of the previous class launch, so
    it starts on the SMs that launch leaves idle (tessera#2734). Class launches
    read only inputs written before the first one and write disjoint route rows."""
    lib = load_for_device(out.device, _ext)
    if mode == 2:
        p0 = p1 = c.down
        scale_shift = c.scale_shift_down
        tile_words, slot_words, rows_p = c.tile_words_down, c.slot_words_down, c.rows_p_down
    else:
        p0, p1 = c.gate, c.up
        scale_shift = c.scale_shift_gate_up
        tile_words, slot_words, rows_p = c.tile_words_gate_up, c.slot_words_gate_up, c.rows_p_gate_up
    device = out.device
    index = device.index if device.index is not None else torch.cuda.current_device()
    if two_term_act:
        launch, extra = lib.routed_fused_forward_fp4_t2, (globals_, counters)
        q0, q1 = p0.scale, p1.scale   # resolved once at construction: no kernel inside the class chain
    else:
        launch, extra, q0, q1 = lib.routed_fused_forward_fp4, (), p0.scale, p1.scale
    launch(
        int(mode), xq, sfa, p0.words, p1.words, p0.codes, p1.codes,
        p0.init, p1.init, p0.has_init, p1.has_init, p0.plane, p1.plane, p0.lut, p1.lut,
        q0, q1, p0.runs, p1.runs, p0.desc, p1.desc,
        int(rows), int(tile_words), int(slot_words), int(rows_p),
        offsets, routing.flat_sorted, routing.rw_sorted, prefix, counter,
        int(routing.top_k), int(a_row_mode), bool(mul_weight), float(limit),
        out, _sm_count(index), bool(pdl), *extra, scale_shift)


@dataclasses.dataclass(frozen=True)
class FusedRoutedE2M1MoE:
    """The fused routed lane of the E2M1 family (``tessera_routed_fused_e2m1``).

    ``gate``/``up``/``down`` are the loader's e2m1 bundles in STORAGE expert
    order; the caller maps router IDs to storage IDs. ``classes`` holds one
    entry per contiguous storage class (``expert_classes``): each class reads
    its own rates, tile stride and cut tail through views of the stack's
    planes. One class launches as one native call per projection; more than
    one launch through ``routed_class_dispatch`` on the caller's stream, each
    over its class's slice of the route prefix with absolute work units, so a
    captured graph replays them with no host read (tessera#2726).

    When ``two_term_act=False`` (T1), ``gs13`` and ``gs2`` are the layer's static
    A-side globals (``scaled_fp4_quant``'s capacity-over-amax, one per GEMM
    input, as the NVFP4 routed route reduces them), ``ratio_*`` are the
    per-expert epilogues ``weight global / A-side global`` in fp32 (frozen at
    construction so a forward reads no host scalar), and the activation
    contract is ``e2m1_group16_ue4m3_static``: the kernel multiplies E2M1
    activations with their UE4M3 group scales by the E2M1 weights with theirs
    on the block-scaled FP4 instruction, with hardware FP32 accumulation and one FP32
    multiply by the ratio before the bf16 boundary. When ``two_term_act=True``
    (T2), the activation contract is ``e2m1_group16_ue4m3_dynamic_t2``: both
    partners use per-row dynamic multipliers and gate, up, and down use the
    weight globals from their bundles (``gs13``, ``gs2``, and ``ratio_*`` are
    ``None``).
    """
    PROFILER_LABEL = "tessera_routed_fused_window"

    gate: object
    up: object
    down: object
    classes: tuple
    gs13: "torch.Tensor | None"
    gs2: "torch.Tensor | None"
    ratio_gate: "torch.Tensor | None"
    ratio_up: "torch.Tensor | None"
    ratio_down: "torch.Tensor | None"
    activation: str = "silu"
    library: str = "e2m1"
    family: str = "e2m1"
    two_term_act: bool = False
    dispatch: "object | None" = None

    @classmethod
    def from_bundles(cls, gate, up, down, *, expert_classes=None, gs13=None, gs2=None,
                     activation: str = "silu", two_term_act: bool = False) -> "FusedRoutedE2M1MoE":
        """``expert_classes``: the scheme's storage classes; ``None`` is one class of every expert."""
        from .expert_classes import normalize_expert_classes, validate_gate_up_schedule
        from .routed_fused import _profile_schedule, grouped_class_view

        if activation != "silu":
            raise GrammarError(f"activation {activation!r} is not served; the fused lane computes silu")
        e = int(down.experts)
        if any(b.codes_all is None for b in (gate, up, down)):
            raise GrammarError("codes_all is unavailable outside its classes. Use the prepared E2M1 owner.")
        if expert_classes is None:
            views = [(0, e, gate, up, down)]
        else:
            if any(int(b.experts) != e for b in (gate, up)):
                raise GrammarError("gate/up/down expert counts disagree")
            views = []
            descriptors = normalize_expert_classes(expert_classes, e)
            for desc in descriptors:
                start, end = desc["start"], desc["end"]
                g, u, d = (grouped_class_view(b, start, end) for b in (gate, up, down))
                ks = desc.get("scale_group_k")
                if ks and (g.half, u.half, d.half) != (*ks["w13"], *ks["w2"]):
                    raise GrammarError(f"class [{start}, {end}) planes disagree with declared scale_group_k {ks}")
                validate_gate_up_schedule(*desc["q256"]["w13"], int(g.cols), arity=2,
                                          target=f"class [{start}, {end})")
                for role, b, q in (("gate", g, desc["q256"]["w13"][0]), ("up", u, desc["q256"]["w13"][1]),
                                   ("down", d, desc["q256"]["w2"][0])):
                    _profile_schedule(b, q, role)
                views.append((start, end, g, u, d))
        for start, end, g, u, d in views:
            reason = fused_routed_e2m1_supported(g, u, d)
            if reason is not None:
                where = "" if len(views) == 1 else f" class [{start}, {end})"
                raise GrammarError(f"the fused E2M1 lane refuses this stack{where}: {reason}")
        load_for_device(down.device, _ext)
        # Hold equal code tables once (tessera#2560): the kernel reads a
        # [1, 16384] table once per CTA and one table for gate and up. Resolve
        # a lazily negated weight global here, once: a launch inside the class
        # chain must find no resolve kernel before it (tessera#2734).
        raw = [b.codes_all for b in (gate, up, down)]
        if len(views) == 1:
            tables = shared_tables(raw, e)
            by_class = [tables]
        else:
            tables, by_class = class_table_banks(raw, e, descriptors)
        gate, up, down = (dataclasses.replace(b, codes_all=c, global_all=b.global_all.resolve_neg())
                          for b, c in zip((gate, up, down), tables))
        device = down.device
        if two_term_act:
            for field, value in (("gs13", gs13), ("gs2", gs2)):
                _refuse_t2_static_global(field, value)
            for part, bundle in (("gate", gate), ("up", up), ("down", down)):
                require_positive_scale(bundle.global_all, f"{part} global_all")
            g13 = g2 = ratios = None
            scales = (gate.global_all, up.global_all, down.global_all)
        else:
            g13 = _static_global(gs13, device, "gs13")
            g2 = _static_global(gs2, device, "gs2")
            ratios = scales = (static_global_ratio(gate.global_all, g13, "gate"),
                               static_global_ratio(up.global_all, g13, "up"),
                               static_global_ratio(down.global_all, g2, "down"))
        classes = []
        for (start, end, g, u, d), codes in zip(views, by_class):
            (og, tw_gate, sw_gate), (ou, _tw_up, sw_up), (od, tw_down, sw_down) = (
                _class_operands(full, view, start, end, scale, table)
                for full, view, scale, table in zip((gate, up, down), (g, u, d), scales, codes))
            classes.append(_E2M1Class(start, end, og, ou, od, tw_gate, tw_down, max(sw_gate, sw_up), sw_down,
                                      resident_rows(g)[0], resident_rows(d)[0],
                                      g.half.bit_length() - 5, d.half.bit_length() - 5))
        dispatch = None
        if len(classes) > 1:
            from .routed_class_dispatch import _make_dispatch_resources

            dispatch = _make_dispatch_resources(device, _E2M1ClassKernel(two_term_act, int(gate.rows), int(down.rows)))
        return cls(gate=gate, up=up, down=down, classes=tuple(classes), gs13=g13, gs2=g2,
                   ratio_gate=None if ratios is None else ratios[0],
                   ratio_up=None if ratios is None else ratios[1],
                   ratio_down=None if ratios is None else ratios[2],
                   activation=activation, two_term_act=two_term_act, dispatch=dispatch)

    @property
    def experts(self) -> int:
        return int(self.down.experts)

    @property
    def device(self) -> torch.device:
        return self.down.device

    @property
    def launch_pair(self) -> "tuple[str, str]":
        from .serving.dispatch_spec import ROUTED_FUSED_WINDOW_E2M1_SYMBOL, ROUTED_WINDOW_NVFP4_T2
        from .serving.telemetry import DECODER_NATIVE_ROUTED_FUSED_WINDOW_E2M1

        if self.two_term_act:
            return ROUTED_WINDOW_NVFP4_T2
        return ROUTED_FUSED_WINDOW_E2M1_SYMBOL, DECODER_NATIVE_ROUTED_FUSED_WINDOW_E2M1

    def named_tensors(self):
        """The retained native inputs, each class's launch tables, and the static activation scales."""
        for part in ("gate", "up", "down"):
            bundle = getattr(self, part)
            for field in dataclasses.fields(bundle):
                value = getattr(bundle, field.name)
                if isinstance(value, torch.Tensor):
                    yield f"{part}.{field.name}", value
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if isinstance(value, torch.Tensor):
                yield field.name, value
        yield from self._class_tables("classes.")

    def _class_tables(self, prefix):
        for i, c in enumerate(self.classes):
            for name, tensor in c.named_tensors():
                yield f"{prefix}{i}.{name}", tensor
            for part in ("gate", "up", "down"):
                if len(self.classes) > 1 and getattr(self, part).codes_all is None:
                    yield f"{prefix}{i}.{part}.codes", getattr(c, part).codes

    def named_tables(self):
        """The tensors this lane holds beyond the bundles' own planes."""
        yield from self._class_tables("routed_fused.class_")
        if not self.two_term_act:
            for part in ("gate", "up", "down"):
                yield f"routed_fused.ratio_{part}", getattr(self, f"ratio_{part}")
            yield "routed_fused.gs13", self.gs13
            yield "routed_fused.gs2", self.gs2

    def resident_bytes(self) -> int:
        from .serving.residency import resident_storage_bytes

        return resident_storage_bytes(self.named_tensors())

    def _check_counters(self, x, expert_ids, routing_weights, counters):
        if counters is None:
            return
        if not self.two_term_act:
            raise GrammarError("executed-term counters require two_term_act")
        planes = ((f"class.{i}.{part}.{name}", tensor) for i, c in enumerate(self.classes)
                  for part in ("gate", "up", "down") for name, tensor in vars(getattr(c, part)).items())
        xs = x if isinstance(x, tuple) else (x,)
        _require_writes(planes, None, counters, expert_ids=expert_ids, routing_weights=routing_weights,
                        **{f"x.{i}": t for i, t in enumerate(xs)})

    def _routing(self, expert_ids: torch.Tensor, routing_weights: torch.Tensor) -> _Routing:
        if self.two_term_act:
            if routing_weights.dtype != torch.float32 or not routing_weights.is_contiguous():
                raise GrammarError("routing_weights must be contiguous fp32")
            if not expert_ids.is_contiguous():
                raise GrammarError("expert_ids must be contiguous")
            expert_ids, routing_weights = expert_ids.resolve_neg(), routing_weights.resolve_neg()
        return _routing_tables(expert_ids, routing_weights, self.experts, self.device,
                               (BM_T2 if self.two_term_act else BM,), lambda: load_for_device(self.device, _ext))

    def _quantized(self, x: torch.Tensor, gs: torch.Tensor):
        from .kernel_a4 import a4_quantize_activation

        if x.dtype != torch.bfloat16:
            raise GrammarError(f"the E2M1 lane takes a bf16 x, got {x.dtype}")
        codes, scales = a4_quantize_activation(x, gs)
        return codes.contiguous(), scales.view(torch.uint8).contiguous()

    def _launch(self, mode: int, xq: torch.Tensor, sfa: torch.Tensor, routing: _Routing, *,
                a_row_mode: int, mul_weight: bool, limit: float, out: torch.Tensor,
                globals_=None, counters=None) -> None:
        bm = BM_T2 if self.two_term_act else BM
        options = dict(two_term_act=self.two_term_act, a_row_mode=a_row_mode, mul_weight=mul_weight,
                       limit=limit, out=out, globals_=globals_, counters=counters)
        if self.dispatch is None:
            slot = torch.zeros(1, dtype=torch.int32, device=self.device)
            _launch_class(mode, self.classes[0], (self.down if mode == 2 else self.gate).rows, xq, sfa,
                          routing.offsets, routing.superblocks(bm), slot, routing, **options)
            return
        from .routed_class_dispatch import dispatch_class_projection

        order = range(len(self.classes))
        dispatch_class_projection(mode, xq, sfa, routing,
            parameters={"classes": self.classes, "globals": globals_, "executed": counters, "lead": order[0]},
            starts=[c.start for c in self.classes], ends=[c.end for c in self.classes], issue_order=order,
            counters=torch.empty((len(self.classes), 2), dtype=torch.int32, device=self.device),
            resources=self.dispatch, mul_weight=mul_weight, limit=limit, a_row_mode=a_row_mode, out=out)

    def _project(self, mode, x, routing, out, row_mode, weighted, limit, counters):
        """Use the caller's T2 terms or quantize the BF16 columns on this rank.

        No route projects nothing: a quantizer given zero rows may leave a
        sticky CUDA error on its empty grid (tessera#2639)."""
        if not routing.routes:
            return
        if self.two_term_act:
            q, sf, globals_ = x if isinstance(x, tuple) else quantize_t2(x)
        else:
            q, sf = self._quantized(x, self.gs2 if mode == 2 else self.gs13)
            globals_ = None
        self._launch(mode, q, sf, routing, a_row_mode=row_mode, mul_weight=weighted, limit=limit,
                     out=out, globals_=globals_, counters=counters)

    def _swiglu(self, x, routing, limit, counters):
        act = torch.empty((routing.routes, self.down.cols), dtype=torch.bfloat16, device=self.device)
        self._project(0, x, routing, act, 0, False, limit, counters)
        return act

    def swiglu(self, x, expert_ids, routing_weights, *, limit=None, counters=None):
        """Return BF16 SwiGLU rows in expert-sorted order."""
        from .native_window_moe import checked_swiglu_limit

        limit = checked_swiglu_limit(limit)
        self._check_counters(x, expert_ids, routing_weights, counters)
        routing = self._routing(expert_ids, routing_weights)
        return self._swiglu(self._check_x(x, routing.tokens, self.gate.cols), routing,
                            float("inf") if limit is None else limit, counters)

    def _check_x(self, x: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        if x.dim() != 2 or tuple(x.shape) != (rows, cols) or x.device != self.device:
            raise GrammarError(f"x must be [{rows}, {cols}] on {self.device}, got {tuple(x.shape)} on {x.device}")
        if self.two_term_act and (not x.is_contiguous() or x.dtype != torch.bfloat16):
            raise GrammarError("x must be contiguous bf16")
        return x if x.is_contiguous() else x.contiguous()

    def __call__(self, x: torch.Tensor, expert_ids: torch.Tensor, routing_weights: torch.Tensor,
                 *, apply_router_weight_on_input: bool = False,
                 swiglu_limit: "float | None" = None, counters=None) -> torch.Tensor:
        """The routed forward: bf16 ``[T, H]``."""
        from .native_window_moe import SUPPORTED_ACTIVATIONS, checked_swiglu_limit

        limit = checked_swiglu_limit(swiglu_limit)
        if self.activation not in SUPPORTED_ACTIVATIONS:
            raise GrammarError(f"activation {self.activation!r} has no exact implementation here")
        if expert_ids.dim() != 2:
            raise GrammarError("expert_ids must be [T, top_k]")
        self._check_counters(x, expert_ids, routing_weights, counters)
        tokens = int(expert_ids.shape[0])
        x = self._check_x(x, tokens, self.gate.cols)
        if apply_router_weight_on_input:
            if int(expert_ids.shape[1]) != 1:
                raise GrammarError(
                    "apply_router_weight_on_input is only implemented for topk=1 (vLLM's own "
                    f"prepare asserts this); got topk={int(expert_ids.shape[1])}")
            x = x * routing_weights.reshape(-1, 1).to(x.dtype)
        hidden = self.down.rows
        if tokens == 0:
            return torch.empty((0, hidden), dtype=torch.bfloat16, device=self.device)
        routing = self._routing(expert_ids, routing_weights)
        act = self._swiglu(x, routing, limit if limit is not None else float("inf"), counters)
        routed = torch.empty((routing.routes, hidden), dtype=torch.bfloat16, device=self.device)
        self._project(2, act, routing, routed, 1, not apply_router_weight_on_input, float("inf"), counters)
        out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=self.device)
        load_for_device(self.device, _ext).token_sum(routed, out, int(routing.top_k))
        return out

    def gate_up(self, x: torch.Tensor, expert_ids: torch.Tensor, routing_weights: torch.Tensor,
                *, counters=None) -> torch.Tensor:
        """Both projections, route-preserved: bf16 ``[T, top_k, 2I]`` (gate | up)."""
        self._check_counters(x, expert_ids, routing_weights, counters)
        routing = self._routing(expert_ids, routing_weights)
        x = self._check_x(x, routing.tokens, self.gate.cols)
        inter = self.down.cols
        out = torch.empty((routing.tokens, routing.top_k, 2 * inter), dtype=torch.bfloat16, device=self.device)
        self._project(1, x, routing, out, 0, False, float("inf"), counters)
        return out

    def down_routes(self, x: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                    expert_ids: torch.Tensor, routing_weights: torch.Tensor,
                    *, counters=None) -> torch.Tensor:
        """Project route-indexed inputs and return the weighted BF16 token sums.

        T2 accepts BF16 rows or the (codes, scales, row multipliers) from quantize_t2.
        For a TP column shard, slice the full-K codes and group scales and retain both row multipliers.
        """
        self._check_counters(x, expert_ids, routing_weights, counters)
        routing = self._routing(expert_ids, routing_weights)
        hidden, inter = self.down.rows, self.down.cols
        if isinstance(x, tuple):
            if not self.two_term_act or len(x) != 3:
                raise GrammarError("packed down_routes input requires three tensors and two_term_act")
            x = _t2_operands(*x, inter, self.device)
            if x[0].size(1) != routing.routes:
                raise GrammarError("packed down_routes input must have one row per route")
        else:
            x = self._check_x(x, routing.routes, inter)
        out = torch.empty((routing.tokens, hidden), dtype=torch.bfloat16, device=self.device)
        routed = torch.empty((routing.routes, hidden), dtype=torch.bfloat16, device=self.device)
        self._project(2, x, routing, routed, 2, True, float("inf"), counters)
        load_for_device(self.device, _ext).token_sum(routed, out, int(routing.top_k))
        return out



@dataclasses.dataclass(frozen=True)
class _DenseWeights:
    """Packed WINDOW operands shared by both activation contracts."""
    rows: int
    cols: int
    words: torch.Tensor       # int32 [1, W]
    codes: torch.Tensor       # uint8 [1, 2^L]
    init: torch.Tensor        # int32 [1, K]
    has_init: torch.Tensor    # int32 [1]
    plane: torch.Tensor       # uint8 [1, rows * (cols / half) / 2]
    lut: torch.Tensor         # uint8 [1, 16]
    half: int = dataclasses.field(default=16, kw_only=True)

    def __post_init__(self):
        if reason := scale_group_reason(self.cols, self.half):
            raise GrammarError(reason)
        size = self.rows * (self.cols // self.half) // 2
        if self.plane.shape != (1, size) or self.plane.dtype != torch.uint8:
            raise GrammarError(f"plane must be uint8 [1, {size}] for half={self.half}")

    def named_tensors(self):
        """The tensors that this projection retains."""
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if isinstance(value, torch.Tensor):
                yield field.name, value


@dataclasses.dataclass(frozen=True)
class DenseE2M1Role(_DenseWeights):
    """Static activation global and FP32 epilogue ratio."""
    gs: torch.Tensor
    ratio: torch.Tensor
    runs: torch.Tensor        # int32 [1, 8]
    desc: torch.Tensor        # int32 [1, K / 64, 4]
    tile_words: int
    slot_words: int


@dataclasses.dataclass(frozen=True)
class DenseE2M1RoleT2(_DenseWeights):
    """Dynamic activation terms use the original weight global."""
    weight_global: torch.Tensor
    runs: torch.Tensor        # int32 [1, 8]
    desc: torch.Tensor        # int32 [1, K / 64, 4]
    tile_words: int
    slot_words: int


def dense_role_reason(unit) -> "str | None":
    """Why the dense launch refuses a ``compact_prep.WindowLutUnit``, or ``None``.

    The rows must be a multiple of 32 (``DENSE_ROWS``, one 16-byte part of
    the scale plane); they need not fill the last 256-row block, so GLM-5.3's
    DSA indexer ``wk`` (128 rows) and ``weights_proj`` (32) and a vocab-parallel
    ``lm_head`` (77,440 rows per rank at TP2) are in.  The rows, the columns
    and a tile's words must fit int32, as the native launch indexes them."""
    from .kernel_window_gemv import require_legacy_word_layout
    try:
        require_legacy_word_layout(getattr(unit.rep, "word_layout", "legacy"),
                                   "the E2M1 dense window reader")
    except GrammarError as exc:
        return str(exc)
    if unit.window_bits != WINDOW_BITS:
        return f"window_bits {unit.window_bits} != {WINDOW_BITS}"
    if unit.arity != 2:
        return f"code arity {unit.arity}; the E2M1 launch reads E2M1x2 tuples"
    if reason := scale_group_reason(unit.cols, unit.half):
        return reason
    from .serving.scheme import e2m1_shape_reason
    why = e2m1_shape_reason(unit.rows, unit.cols)
    if why is not None:
        return why
    if max(int(unit.rows), int(unit.cols), int(unit.rep.tile_words)) > torch.iinfo(torch.int32).max:
        return (f"{unit.rows} rows, {unit.cols} columns and {unit.rep.tile_words} words per tile: "
                "the native E2M1 launch indexes each in int32")
    pair, why = run_pair(unit.rep.runs, unit.cols)
    if pair is None:
        return why
    if unit.rep.perm.numel() != unit.cols:
        return f"perm must have {unit.cols} columns"
    size = unit.rows * (unit.cols // unit.half) // 2
    if unit.scale_plane.dtype != torch.uint8 or unit.scale_plane.numel() != size:
        return f"scale_plane must have {size} uint8 entries for half={unit.half}"
    return (perm_reason(unit.rep.perm, int(pair[2]), unit.cols)
            or held_rows((unit.rep.words.numel(),), pair_tile_words(pair), unit.rows // 2)[1]
            or lut_bytes_reason(unit.scale_lut))


def prepare_dense_role(unit, gs) -> DenseE2M1Role:
    """Freeze a standalone projection and its activation global."""
    return prepare_dense_roles((unit,), gs)[0]


def prepare_dense_role_t2(unit) -> DenseE2M1RoleT2:
    """Prepare the weight global and WINDOW tables for dynamic T2."""
    return prepare_dense_roles((unit,), None, two_term_act=True)[0]


def prepare_dense_roles(units, gs=None, *, two_term_act=False) -> list[DenseE2M1Role | DenseE2M1RoleT2]:
    """Prepare the projections. Only T1 shares an FP32 activation global."""
    if two_term_act:
        _refuse_t2_static_global("gs", gs)
    else:
        _require_static_global_present("gs", gs)
    roles = []
    for unit in units:
        reason = dense_role_reason(unit)
        if reason is not None:
            raise GrammarError(f"the fused E2M1 dense launch refuses this unit: {reason}")
        device = unit.codes.device
        if not roles:
            load_for_device(device, _ext)
            gs = None if two_term_act else _static_global(gs, device, "gs")
        elif device != roles[0].words.device:
            raise GrammarError("dense roles must share one device")
        roles.append(_dense_role(unit, gs))
    return roles


def _dense_role(unit, g: "torch.Tensor | None") -> DenseE2M1Role | DenseE2M1RoleT2:
    device = unit.codes.device
    weight = torch.tensor([unit.global_scale], device=device, dtype=torch.float32)
    pair, _ = run_pair(unit.rep.runs, unit.cols)
    init = unit.permuted_start_state()
    cols = int(unit.cols)
    operands = dict(
        rows=int(unit.rows), cols=cols, half=unit.half,
        words=unit.rep.words.reshape(1, -1).to(torch.int32).contiguous(),
        codes=unit.codes.reshape(1, -1).contiguous(),
        init=(init.to(torch.int32) if init is not None
              else torch.zeros(cols, dtype=torch.int32, device=device)).reshape(1, cols).contiguous(),
        has_init=torch.tensor([0 if init is None else 1], dtype=torch.int32, device=device),
        plane=unit.scale_plane.reshape(1, -1).contiguous(),
        lut=unit.scale_lut.reshape(1, 16).contiguous(),
        runs=pair.reshape(1, 8).to(device=device, dtype=torch.int32).contiguous(),
        desc=chunk_desc(unit.rep.perm.reshape(1, -1), int(pair[2]), cols).to(device),
        tile_words=pair_tile_words(pair), slot_words=slot_words_for_pair(pair))
    if g is None:
        return DenseE2M1RoleT2(**operands, weight_global=require_positive_scale(weight, "weight_global"))
    return DenseE2M1Role(**operands, gs=g, ratio=static_global_ratio(weight, g, "dense"))


def _checked_dense_split(role: _DenseWeights, k_split: int) -> int:
    split = int(k_split)
    maximum = dense_split_max(role.cols)
    if not 1 <= split <= maximum:
        raise GrammarError(f"k_split {k_split} is outside [1, {maximum}] at "
                           f"{role.cols} columns: every split item keeps two K chunks")
    return split


def _dense_output(role, m, device, split, out):
    if out is None:
        return torch.empty((m, role.rows), dtype=torch.bfloat16, device=device)
    if (out.dtype != torch.bfloat16 or tuple(out.shape) != (m, role.rows)
            or out.device != device or out.stride(1) != 1 or out.stride(0) < role.rows
            or out.stride(0) % (4 if split > 1 else 2)):
        raise GrammarError(
            f"out must be bf16 [{m}, {role.rows}] on {device} with unit column stride "
            "and an even row stride (multiple of 4 for split-K)")
    return out


def dense_forward_quantized(role: DenseE2M1Role, packed: torch.Tensor, scales: torch.Tensor,
                            *, k_split: int = 1,
                            out: "torch.Tensor | None" = None) -> torch.Tensor:
    """Apply one role to the unchanged scaled_fp4_quant output.

    ``packed`` is uint8 [M, K/2]. ``scales`` is UE4M3 [M, K/16], as
    uint8 bytes or a float8_e4m3fn view. No activation conversion occurs here.
    Each role applies its FP32 ratio before its BF16 output boundary.
    """
    _require_writes(role.named_tensors(), out, None, packed=packed, scales=scales)
    return _dense_forward_quantized(role, packed, scales, k_split=k_split, out=out)


def _dense_forward_quantized(role, packed, scales, *, k_split, out):
    if packed.dtype != torch.uint8 or packed.dim() != 2 or int(packed.shape[1]) != role.cols // 2:
        raise GrammarError(
            f"packed must be uint8 [M, {role.cols // 2}], got {packed.dtype} {tuple(packed.shape)}")
    m = int(packed.shape[0])
    if (scales.dtype not in (torch.uint8, torch.float8_e4m3fn)
            or tuple(scales.shape) != (m, role.cols // 16)):
        raise GrammarError(
            f"scales must be UE4M3 [{m}, {role.cols // 16}], got {scales.dtype} {tuple(scales.shape)}")
    device = packed.device
    if device != role.gs.device or scales.device != device:
        raise GrammarError("packed activations, scales and the dense role must share one device")
    split = _checked_dense_split(role, k_split)
    out = _dense_output(role, m, device, split, out)
    if m == 0:
        return out
    if device.type != "cuda":
        raise GrammarError("the native E2M1 dense launch requires CUDA")
    counter = torch.zeros(1, dtype=torch.int32, device=device)
    partial = torch.empty(split * m * role.rows if split > 1 else 0, dtype=torch.float32, device=device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    load_for_device(device, _ext).dense_forward_fp4(packed.contiguous(), scales.view(torch.uint8).contiguous(),
                             role.words, role.codes, role.init, role.has_init, role.plane, role.lut,
                             role.ratio, role.runs, role.desc, role.rows, int(role.tile_words),
                             int(role.slot_words), counter, split, partial, out, _sm_count(index),
                             role.half.bit_length() - 5)
    return out


def dense_forward(role: DenseE2M1Role, x: torch.Tensor, *, k_split: int = 1,
                  out: "torch.Tensor | None" = None) -> torch.Tensor:
    """Quantize BF16 [M, K], then call dense_forward_quantized for one role."""
    from .kernel_a4 import a4_quantize_activation

    if x.dtype != torch.bfloat16 or x.dim() != 2 or int(x.shape[1]) != role.cols:
        raise GrammarError(f"x must be bf16 [M, {role.cols}], got {x.dtype} {tuple(x.shape)}")
    if x.device != role.gs.device:
        raise GrammarError("x and the dense role must share one device")
    split = _checked_dense_split(role, k_split)
    _require_writes(role.named_tensors(), out, None, x=x)
    if int(x.shape[0]) == 0:
        return _dense_output(role, 0, x.device, split, out)
    codes, scales = a4_quantize_activation(x.contiguous(), role.gs)
    return dense_forward_quantized(role, codes, scales, k_split=split, out=out)


def quantize_t2(x: torch.Tensor):
    """Return contiguous term-major codes, UE4M3 bytes, and FP32 row multipliers."""
    return load_for_device(x.device, _ext).quantize_t2(x)


def _t2_operands(packed, scales, globals_, cols, device):
    if (packed.ndim != 3 or packed.shape[0] != 2 or packed.shape[2] != cols // 2
            or packed.dtype != torch.uint8 or not packed.is_contiguous()):
        raise GrammarError(f"packed must be contiguous uint8 [2, M, {cols // 2}]")
    m = packed.size(1)
    if (scales.dtype not in (torch.uint8, torch.float8_e4m3fn) or not scales.is_contiguous()
            or scales.shape != (2, m, cols // 16)):
        raise GrammarError(f"scales must be contiguous UE4M3 [2, M, {cols // 16}]")
    if globals_.dtype != torch.float32 or globals_.shape != (2, m) or not globals_.is_contiguous():
        raise GrammarError("globals must be contiguous fp32 [2, M]")
    if not packed.is_cuda or any(t.device != device for t in (packed, scales, globals_)):
        raise GrammarError("packed, scales, globals and the role must share a CUDA device")
    return packed.resolve_neg(), scales.resolve_neg().view(torch.uint8), globals_.resolve_neg()


def dense_forward_quantized_t2(role, packed, scales, globals_, *, k_split=1, out=None, counters=None):
    """Apply the caller's two terms. A TP column slice retains the full input's row multipliers."""
    if not isinstance(role, DenseE2M1RoleT2):
        raise GrammarError("dense_forward_t2 requires a T2 role with its weight_global")
    _require_writes(role.named_tensors(), out, counters, packed=packed, scales=scales, globals_=globals_)
    return _dense_forward_quantized_t2(role, packed, scales, globals_, k_split=k_split, out=out, counters=counters)


def _dense_forward_quantized_t2(role, packed, scales, globals_, *, k_split, out, counters=None):
    device = role.words.device
    packed, scales, globals_ = _t2_operands(packed, scales, globals_, role.cols, device)
    if type(k_split) is not int:
        raise GrammarError("k_split must be an integer")
    split = _checked_dense_split(role, k_split)
    m = packed.size(1)
    out = _dense_output(role, m, device, split, out)
    slot = torch.zeros(1, dtype=torch.int32, device=device)
    partial = torch.empty(split * m * role.rows * 2 if split > 1 else 0, device=device, dtype=torch.float32)
    load_for_device(device, _ext).dense_forward_fp4_t2(packed, scales,
                                role.words, role.codes, role.init, role.has_init, role.plane, role.lut,
                                role.weight_global, role.runs, role.desc, role.rows, role.tile_words,
                                role.slot_words, slot, split, partial, out, _sm_count(device.index),
                                globals_, counters, role.half.bit_length() - 5)
    return out


def dense_forward_t2(role, x, *, k_split=1, out=None, counters=None):
    """Quantize each BF16 row over this rank's columns before splitting the local dot."""
    if (x.ndim != 2 or x.shape[1] != role.cols or x.dtype != torch.bfloat16 or not x.is_contiguous()
            or x.device != role.words.device):
        raise GrammarError(f"x must be contiguous bf16 [M, {role.cols}] on {role.words.device}")
    _require_writes(role.named_tensors(), out, counters, x=x)
    return dense_forward_quantized_t2(role, *quantize_t2(x), k_split=k_split, out=out, counters=counters)
