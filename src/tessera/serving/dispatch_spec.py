"""Dispatch capabilities used by the scheme reader and contract validator."""
from __future__ import annotations

import re
from typing import Any

from ..e4m3_operands import DENSE_F16_DECODER, decoder_matches_platform
from ..rdna_regdirect_launch import (
    RDNA_DENSE_A4_BF16_PAIR, RDNA_ROUTED_A4_BF16_PAIR,
    is_rdna_regdirect_decoder, RDNA_DENSE_A4_PAIR, RDNA_DENSE_BF16_PAIR, RDNA_DENSE_FP8_PAIR, RDNA_DENSE_FP8_T2_PAIR,
    RDNA_REGDIRECT_A4_MODULE_PREFIX, RDNA_REGDIRECT_BF16_MODULE_PREFIX,
    RDNA_REGDIRECT_E4M3_MODULE_PREFIX, RDNA_ROUTED_A4_PAIR,
    RDNA_ROUTED_BF16_PAIR, RDNA_ROUTED_FP8_PAIR, RDNA_ROUTED_FP8_T2_PAIR,
    rdna_shape_reason,
)
from ..regdirect_launch import REGDIRECT_T2_PAIR
from ..routed_window_launch import ROUTED_WINDOW_CLASS_DECODERS
from ..metadata import (
    BF16_ACTIVATION_CONTRACT, FP8_ACTIVATION_CONTRACT, FP8_T2, NVFP4_ACTIVATION_CONTRACT,
    NVFP4_T2, ROUTES as PRODUCER_ROUTES, TESSERA_BF16, TESSERA_FP8, TESSERA_NVFP4,
)


ROUTES = PRODUCER_ROUTES
for family, builder, symbol in (
    (TESSERA_NVFP4, ("tessera.serving.nvfp4_route", "build_tessera_nvfp4_method"),
     "tessera.routed_fused_e2m1.dense_forward_quantized"),
    (TESSERA_FP8, ("tessera.serving.fp8_route", "build_tessera_fp8_method"), "torch._scaled_mm"),
    (TESSERA_BF16, ("tessera.serving.bf16_route", "build_tessera_bf16_method"), "torch.mm"),
):
    ROUTES[family].update(builder=builder, gemm_symbol=symbol)

#: The residency a serve declares (``lane.serve_mode``). Here, not in ``lane``,
#: because the routes and the contract read it and ``lane`` dispatches to them.
TESSERA_MODE_ENV = "TESSERA_SERVE_MODE"
MODE_RESIDENT = "resident"
MODE_STREAMED = "streamed"
MODES = (MODE_RESIDENT, MODE_STREAMED)

#: A scheme with ``family`` in ``TESSERA_FAMILIES`` is ours.
TESSERA_SCHEME_KEY = "family"

#: What kind of vLLM layer a scheme's target is.  ``dense`` is one blob per
#: ``LinearBase``; ``routed_moe`` is one blob per expert PROJECTION on a
#: ``RoutedExperts`` stack.  ``STRUCTURES`` is what this build DISPATCHES, and
#: a structure outside it is refused by name rather than served through a
#: method that would read the wrong tensor rank.
#: The names live in the core ``tessera.structure`` module, which ``export`` and
#: ``cached_unit`` read without importing this plugin layer.
#: The expert groups live there too: ``expert_classes`` reads them below this layer.
from ..structure import (  # noqa: E402,F401
    MOE_GROUP_ROLES, MOE_GROUP_SHARDS, MOE_GROUPS, STRUCTURE_DENSE, STRUCTURE_ROUTED_MOE, STRUCTURES)

#: The canonical wire role for each runtime shard. Source checkpoints may
#: spell their tensors with either vocabulary, but wire roles are descriptive.
#: The exporter and sidecar reader share this table so a self-consistent pair
#: of sidecar and blobs cannot reinterpret the runtime's gate/up row order.
MOE_SHARD_PROJECTIONS = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
MOE_GROUP_PROJECTIONS = {
    group: tuple(MOE_SHARD_PROJECTIONS[shard] for shard in shards)
    for group, shards in MOE_GROUP_SHARDS.items()
}

#: The checkpoint layouts the exporter proves it interpreted. Source selectors
#: remain original-global; the required expert map and classes describe storage.
#: The canonical per-expert source layout is the grammar default.
MOE_SOURCE_UNPACKED = "unpacked_per_expert"
MOE_SOURCE_OUT_FIRST_CHUNKED = "out_first_chunked"
MOE_SOURCE_IN_FIRST_INTERLEAVED = "in_first_interleaved"
MOE_SOURCE_LAYOUTS = (
    MOE_SOURCE_UNPACKED,
    MOE_SOURCE_OUT_FIRST_CHUNKED,
    MOE_SOURCE_IN_FIRST_INTERLEAVED,
)

#: WHICH FAMILIES HAVE AN EXPERT ROUTE, and the one home for that rule.
#: FAMILY = ROUTE holds on the expert stack exactly as it does on a Linear,
#: so this is ``ROUTES``' shape again -- a builder per family -- and a family
#: absent from it is refused by name rather than served through another
#: family's decode.
#:
#: FP8 E4M3 and BF16 WINDOW wires share one native expert-class dispatcher.
#: The reader retains compressed rank-local planes; no stock-tile fallback is
#: selected by format, metadata, research mode or a feature flag.
#: The NVFP4 builder reads paired WINDOW L14 and LUT16 scales.
#: FusedRoutedE2M1MoE executes native W4A4. No stock substitute exists.
#: A builder is a dispatch fact, not a served qualification: which
#: ``(family, structure)`` cells the packaged contract attests is
#: ``lane_eligibility``'s to say, and ``attested_cells`` reads it.
#: ``TESSERA_BF16`` (tessera#609) is the compressed BF16-alphabet wire with a
#: per-row scale, served by the same native WINDOW builder as FP8.
#: Raw BF16 values remain separate from FP32 row scales through the dot.
#: The row scale applies to the FP32 accumulator before its BF16 output.
#: The actual native class launch stamps its decoder variant.
#: A published builder is not a served qualification.
#: Plain source BF16 passthrough is a different thing and uses ``ignore``.
MOE_BUILDERS: dict[str, tuple[str, str]] = {
    TESSERA_FP8: ("tessera.serving.moe_route", "build_tessera_moe_method"),
    TESSERA_NVFP4: ("tessera.serving.nvfp4_moe_route", "build_tessera_nvfp4_moe_method"),
    TESSERA_BF16: ("tessera.serving.moe_route", "build_tessera_moe_method"),
}


# The fused WINDOW kernel reads 32 columns per K block and needs four blocks.
# The dense epilogue stores up to four output rows at a time.
FUSED_WINDOW_K_BLOCK = 32
FUSED_WINDOW_MIN_COLUMNS = 4 * FUSED_WINDOW_K_BLOCK
FUSED_DENSE_ROW_QUANTUM = 4


def fused_dense_shape_reason(rows: int, columns: int) -> str | None:
    if columns % FUSED_WINDOW_K_BLOCK or columns < FUSED_WINDOW_MIN_COLUMNS:
        return (f"{columns} columns; the kernel needs a multiple of "
                f"{FUSED_WINDOW_K_BLOCK} and at least {FUSED_WINDOW_MIN_COLUMNS}")
    if rows % FUSED_DENSE_ROW_QUANTUM:
        return f"{rows} rows; the dense identity needs a multiple of {FUSED_DENSE_ROW_QUANTUM}"
    return None


def e2m1_shape_reason(rows: int, columns: int, *, structure: str = STRUCTURE_DENSE,
                       projection: "str | None" = None) -> "str | None":
    """Metadata-only native FP4 shape rule, shared by writer and reader."""
    rows, columns = int(rows), int(columns)
    column_multiple = ROUTES[TESSERA_NVFP4]["columns_multiple"]
    if columns < 256 or columns % column_multiple:
        return (f"{columns} columns; the native E2M1 launch needs a multiple of "
                f"{column_multiple} and at least 256")
    if structure == STRUCTURE_DENSE:
        multiple = 32
    elif structure == STRUCTURE_ROUTED_MOE and projection in ("gate_proj", "up_proj", "down_proj"):
        multiple = 256 if projection == "down_proj" else 128
    else:
        return f"no native E2M1 geometry for structure {structure!r}, projection {projection!r}"
    if rows <= 0 or rows % multiple:
        return f"{rows} rows; the native E2M1 {projection or structure} launch needs a positive multiple of {multiple}"
    return None


def e2m1_rank_shape_reason(hidden: int, intermediate: int, tp_size: int) -> "str | None":
    """The native FP4 shape rule on one TP rank of a routed stack: gate/up
    hold ``intermediate // tp`` rows, down that many input columns.  The
    loader and the export fit both ask it, so a fit the loader refuses is
    refused at export (tessera#2906 audit)."""
    local = int(intermediate) // int(tp_size)
    for projection, rows, columns in (("gate_proj", local, hidden), ("down_proj", hidden, local)):
        reason = e2m1_shape_reason(rows, columns, structure=STRUCTURE_ROUTED_MOE,
                                   projection=projection)
        if reason is not None:
            return f"{projection}: {reason}"
    return None


def mainloop_column_reason(family: str, columns: int) -> str | None:
    multiple = ROUTES[family]["columns_multiple"]
    if columns % multiple:
        return f"the {family} mainloop needs K % {multiple} == 0, got {columns}"
    return None


def dense_rank_shape_reason(family: str, rows: int, columns: int, *, activation_contract: str | None = None,
                            platform: str | None = None) -> str | None:
    """The native launch geometry one rank's dense tile must meet.

    A route with a lane-free launch (the Triton WINDOW GEMM) serves any tile its
    lanes refuse, so it asks nothing. A native-only route (E2M1, two-term FP8)
    asks every launch it has on ``platform``; with no platform the CUDA fused
    rule is one of them, as at load (``native_window._decide_lane``).
    """
    launches = route_launches(family, platform=platform, activation_contract=activation_contract,
                              include_experimental=True)
    if any(launch["lane"] is None for launch in launches):
        return None
    return next(filter(None, (dense_lane_shape_reason(launch["symbol"], rows, columns) for launch in launches)), None)


def e2m1_expert_rate_reason(rungs) -> "str | None":
    """The native stride rule for a normalized [experts][roles] rate matrix.

    The caller validates dimensions and positive rungs first.
    A row holds down, gate/up, or gate/up/down in that order.
    Experts may differ: equal rows form one storage class, and each class
    launches with its own schedule (tessera#2726).
    Column permutations remain each projection and expert's own data.
    """
    if any(len(row) >= MOE_GROUP_ROLES["w13"] and row[0] != row[1] for row in rungs):
        return "the gate/up launch reads one tile stride for both; gate and up need the same q256"
    return None

#: THE LAUNCHES EACH ROUTE MAKES, and the conditions under which it makes one.
#:
#: ``ROUTES[...]["gemm_symbol"]`` answers "which GEMM does this route call",
#: which was the whole answer while a route had exactly one launch. The dense
#: FP8 and BF16 routes have three (issue #111): the materialised tile under the
#: stock GEMM, the same GEMM over a tile the window-GEMV lane's kernel decoded,
#: and -- where the lane prepared -- the lane's own ``gemv`` op.  Which one runs
#: is a function of the token count M and of the RESIDENCY (``fp8_route`` and
#: ``bf16_route`` both set ``layer.tessera_gemv = None`` in ``resident`` mode,
#: so the lane exists in ``streamed`` alone).  The residency is an axis a
#: ``lane_eligibility`` cell carries directly; M reaches a cell through its
#: REGIME, and the two words for a regime are the whole of what this table has
#: to get right (see :func:`regime_of_m`).  So the table is here, torch-free,
#: and it is read by three sides that must not disagree about one runtime:
#:
#: * the ROUTES themselves -- the dense and expert ``census_expected`` sets
#:   are derived from it, and ``GEMV_SYMBOL`` is
#:   read from it rather than spelled a third time beside the two dispatches;
#: * the CONTRACT -- ``contract.validate_serving_contract`` refuses a
#:   ``lane_eligibility`` cell whose ``executes`` list is not exactly the
#:   launches this table admits for that cell's regime and residency, which is
#:   what makes the published value derived rather than asserted (principle 14);
#: * the CENSUS -- ``census.cell_launch_agreement`` joins a served record to
#:   the cell that covers it.
#:
#: ``structures`` separates a dense Linear from a routed-expert stack even
#: when both serve the same payload family. The expert FP8 route materialises
#: once at load and calls the runtime's modular fused-MoE kernel in resident
#: mode; it never takes a dense GEMM or a window-GEMV lane. This table states
#: dispatch capability, not attestation: it does not create a served cell.
#:
#: ``lane`` names the ``ext.NATIVE_EXTENSIONS`` entry a launch needs, or is
#: ``None`` for a launch the route makes with no extension at all.  A lane
#: launch is reachable only at a rung the lane reads -- the predicate the
#: extension publishes at ``lane.requires`` -- and the contract validator ties
#: the cell's rungs to it, so a GEMV cell cannot outlive the kernel's constants.
LAUNCH_FIELDS = ("symbol", "decoder", "activation_contract", "regimes", "modes", "structures", "lane",
                 "when_lane_absent")


#: TWO VOCABULARIES SAY "DECODE", AND THIS IS THE ONE THE TABLE ABOVE SPEAKS.
#:
#: The KERNEL's decode is ``M <= kernel_window_gemv.GEMV_MAX_M`` -- what
#: ``fp8_gemv.decode_is_gemv`` decides, and it spans eight token counts.  The
#: CONTRACT's decode is the ONE-ROW forward: ``contract.CENSUS_PHASE_REGIMES``
#: maps the census's one-row phase to ``decode`` and its many-row phase to
#: ``batch``, and says so in its own words -- "a regime is a *problem shape*
#: and the batch cell covers every M > 1 forward, not only a first prefill".
#:
#: A ``lane_eligibility`` cell is keyed by the CONTRACT's regime, and so is
#: every census record (the tool stamps ``CENSUS_PHASE_REGIMES[phase]``), so
#: that is the word this table is written in.  Reading the kernel's word into
#: a cell is how the first version of this table came to say that the batch
#: regime never launches the GEMV: true of the census's 64-row prefill, false
#: of the 2-to-8-row forwards the same regime covers, on which the lane serves
#: the GEMV exactly as it does at one row.  That is the defect #111 was filed
#: about, one regime over.
def regime_of_m(m: int) -> str:
    """The contract's regime for a forward of ``m`` tokens."""
    if int(m) < 1:
        raise ValueError(f"M={m} is not a forward; a regime is a shape a route was called on")
    return "decode" if int(m) == 1 else "batch"


#: ``telemetry.route_shape``'s canonical concrete spelling.  Eager only: a
#: compiled forward is shape-polymorphic and stamps ``M*`` on purpose, so a
#: parser that accepted it would be reading a graph as a forward.
_EAGER_SHAPE = re.compile(r"M([1-9][0-9]*):N([1-9][0-9]*):K([1-9][0-9]*)")


def parse_eager_shape(value: Any) -> "tuple[int, int, int]":
    """Read ``telemetry.route_shape``'s canonical concrete ``M:N:K`` spelling."""
    match = _EAGER_SHAPE.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise ValueError(f"eager shape must be canonical M<n>:N<n>:K<n>, got {value!r}")
    return tuple(int(dimension) for dimension in match.groups())


def eager_regime_problem(shape: Any, regime: Any) -> "str | None":
    """Why an eager record does not exercise ``regime`` -- or ``None`` if it does.

    THE PHASE LABEL IS THE REQUEST; ``M`` IS WHAT RAN.  A census names its
    phases and a cell is keyed by the regime that phase maps to, so a gate
    reading the label alone attests the forward it asked for rather than the
    one the machine took: an eight-row observation filed under the decode
    phase was counted as a covered decode launch, and resident FP8 publishes
    the same pair in both regimes, so nothing downstream could see it (#207).

    One home for the rule (``regime_of_m`` above owns the M -> regime map),
    called by the shared cell matcher (``census.cell_launch_agreement``) and by
    the census's own shape check, so the two cannot drift.  Absent or
    unparseable evidence is a problem, not a pass: an attestation with no shape
    behind it is the thing this check exists to refuse.
    """
    try:
        m, _, _ = parse_eager_shape(shape)
    except ValueError as exc:
        return str(exc)
    if regime is None:
        return f"shape M{m} names no regime to be checked against"
    observed = regime_of_m(m)
    if observed != regime:
        return (f"shape M{m} is a {observed}-regime forward and does not exercise the "
                f"declared regime {regime}")
    return None

#: The op the window-GEMV lane dispatches through, in the spelling
#: ``kernel_window_gemv`` registers it under.  It lives HERE, torch-free,
#: because a producer reading the contract has to be able to resolve a cell's
#: ``executes`` entry without importing the kernel -- the same reason
#: ``gemm_symbol`` is a ``ROUTES`` field and not a literal in the route module.
WINDOW_GEMV_SYMBOL = "tessera_window_gemv::gemv"
#: The dense native window GEMM: the functional custom op the compact
#: loader's ``WindowGemvUnit`` is served through (``tessera.window_gemm``
#: behind ``serving.native_window``).  Same spelling rule as the GEMV's:
#: the census compares the route record against this table.
WINDOW_GEMM_SYMBOL = "tessera::window_gemm_dense"

#: The native lanes' own spellings, in the module that executes them, so a
#: route owner reports the same string the code does.  The window MoE adapter
#: left ``EXPERIMENTAL_LAUNCHES`` at contract v38 and the two A4 pairs below at
#: contract v39 (tessera#604), each when a served census earned it cells.
#: A4 (E2M1/span-2) dense: ``tessera.kernel_a4.a4_span2_gemm``.
A4_DENSE_GEMM_SYMBOL = "tessera.kernel_a4.a4_span2_gemm"
#: A4 routed experts: ``tessera.kernel_a4.a4_span2_grouped_gemm``.
A4_GROUPED_GEMM_SYMBOL = "tessera.kernel_a4.a4_span2_grouped_gemm"
#: Window routed experts: ``tessera.native_window_moe``'s adapter call, the
#: compact MoE lane for both window families.  Both families run the
#: epilogue arithmetic and stamp their own family decoder, so one
#: symbol never stands for two families.
WINDOW_MOE_COMPACT_SYMBOL = "tessera.native_window_moe.NativeWindowMoE.__call__"
#: The fused warp-specialised routed window MoE (``tessera.routed_fused``,
#: tessera#640): gate/up + SwiGLU in one persistent kernel, the down
#: projection in a second launch of the same kernel with a fixed-order
#: per-token reduction.  A NEW identity, not the compact adapter under a new
#: name: it decodes each weight once per tile and reuses it across routes,
#: schedules by route count on the device, and its down reduction is
#: deterministic where the compact adapter's is an fp32 atomic.  One
#: epilogue arithmetic, one decoder per family, its own symbol set.
ROUTED_FUSED_WINDOW_SYMBOL = "tessera.routed_fused.FusedRoutedWindowMoE.__call__"
#: Native paired WINDOW W4A4 identities; no stock or TCQ serving substitute.
FUSED_WINDOW_DENSE_E2M1_SYMBOL = "tessera.routed_fused_e2m1.dense_forward_quantized"
ROUTED_FUSED_WINDOW_E2M1_SYMBOL = "tessera.routed_fused_e2m1.FusedRoutedE2M1MoE.__call__"
#: The same kernel's DENSE identity (contract v43): the functional custom op
#: ``serving.native_window`` registers, which launches ``routed_fused_kernel``'s
#: E = 1 case once per role of a dense Linear into the role's column slice of
#: one output, splitting K at decode shapes behind a fixed-order reduce.  A
#: different launch than ``WINDOW_GEMM_SYMBOL`` over the same function of the
#: wire (its MMA accumulation order differs), so its own symbol and decoders.
FUSED_WINDOW_DENSE_SYMBOL = "tessera::fused_window_dense"
#: The E4M3 family's decode-once dense prefill lane (tessera#931): the
#: module's weights decoded once at load (``serving.e4m3_prefill``) and
#: served by ``torch._scaled_mm`` row-wise for M at or above
#: ``e4m3_prefill.MIN_M``.  Below that M the module's window lane runs.
DECODE_ONCE_DENSE_SYMBOL = "tessera.serving.e4m3_prefill.prefill_apply"
#: The entry point the expert route calls. Its recorded backend suffix is
#: selected by vLLM at runtime and remains in the census receipt.
MOE_GEMM_SYMBOL = "vllm.fused_moe.modular_kernel"

#: The decoder each launch stamps.  Strings rather than an import of
#: ``telemetry``, which imports torch; ``tests/test_serving_contract.py`` ties
#: every one of them to ``telemetry.DECODERS`` where torch is installed.
_DECODER_NATIVE_SPAN2 = "native_span2"
_DECODER_TORCH_STOCK = "torch_materialize_stock"
_DECODER_NATIVE_WINDOW_GEMM = "native_window_gemm"
DENSE_WINDOW_FP8_F16 = (WINDOW_GEMM_SYMBOL, DENSE_F16_DECODER)
#: The same dense GEMM on the BF16 family: raw bf16 table values with
#: the fp32 row scale on the accumulator epilogue.  Its own string
#: because it serves a distinct family of the same wire.
_DECODER_NATIVE_WINDOW_GEMM_BF16 = "native_window_gemm_bf16"
#: The native A4 lanes: the span-2 GEMM decodes the packed planes in-kernel
#: (dense) and the grouped form does it per selected expert.  Distinct from
#: ``native_span2`` (the load-time span-2 DECODE) and from ``torch_window``.
_DECODER_NATIVE_SPAN2_GEMM = "native_span2_gemm"
_DECODER_NATIVE_SPAN2_GROUPED = "native_span2_grouped"
#: The compact window MoE adapter: routed experts served from the loader's
#: packed ``WindowGemvUnit``s with no decoded tile.  The FP8 family keeps the
#: per-token native A quant and the row scale on the fp32 accumulator; the
#: BF16 family keeps raw bf16 values with the row scale on the same
#: epilogue and stamps its own decoder, because a cell must name
#: which family it attests.
_DECODER_NATIVE_WINDOW_MOE_COMPACT = "native_window_moe_compact"
_DECODER_NATIVE_WINDOW_MOE_COMPACT_BF16 = "native_window_moe_compact_bf16"
#: The fused routed window MoE lane (tessera#640), one epilogue arithmetic
#: and one decoder per family.  Its own strings for the reason the
#: compact pair has two: a census must be able to say which kernel
#: and which family served a stack, and the fused lane's deterministic
#: reduction is a different numerical function of the same wire than
#: the compact adapter's atomic one.
_DECODER_NATIVE_ROUTED_FUSED_WINDOW = "native_routed_fused_window"
_DECODER_NATIVE_ROUTED_FUSED_WINDOW_BF16 = "native_routed_fused_window_bf16"
#: The fused kernel's dense identity (contract v43), one decoder per family.
_DECODER_NATIVE_FUSED_WINDOW_DENSE = "native_fused_window_dense"
_DECODER_NATIVE_FUSED_WINDOW_DENSE_BF16 = "native_fused_window_dense_bf16"
#: The E4M3 family's fused identities on its own instruction
#: (``tessera_routed_fused_mma_e4m3``, ``mma.sync.m16n8k32.e4m3``): the same
#: exact products as the two E4M3 pairs above in another fp32 accumulation
#: order, so their own strings.
_DECODER_NATIVE_ROUTED_FUSED_WINDOW_E4M3MMA = "native_routed_fused_window_e4m3mma"
_DECODER_NATIVE_FUSED_WINDOW_DENSE_E4M3MMA = "native_fused_window_dense_e4m3mma"
_DECODER_NATIVE_FUSED_WINDOW_DENSE_E2M1 = "native_fused_window_dense_e2m1"
_DECODER_NATIVE_ROUTED_FUSED_WINDOW_E2M1 = "native_routed_fused_window_e2m1"
_DECODER_NATIVE_WINDOW_DECODE_ONCE_E4M3 = "native_window_decode_once_e4m3"

FUSED_WINDOW_DENSE_T2_SYMBOL = "tessera::fused_window_dense_t2"
_DECODER_NATIVE_FUSED_WINDOW_DENSE_T2 = "native_fused_window_dense_t2"
_DECODER_NATIVE_FUSED_WINDOW_DENSE_E4M3MMA_T2 = "native_fused_window_dense_e4m3mma_t2"
DENSE_WINDOW_FP8_T2 = (FUSED_WINDOW_DENSE_T2_SYMBOL, _DECODER_NATIVE_FUSED_WINDOW_DENSE_T2)
DENSE_WINDOW_FP8_E4M3MMA_T2 = (FUSED_WINDOW_DENSE_T2_SYMBOL, _DECODER_NATIVE_FUSED_WINDOW_DENSE_E4M3MMA_T2)
DENSE_WINDOW_NVFP4_T2 = ("tessera::fused_window_dense_e2m1_t2", "native_fused_window_dense_e2m1_t2")
ROUTED_WINDOW_NVFP4_T2 = ("tessera::routed_fused_window_e2m1_t2", "native_routed_fused_window_e2m1_t2")


def dense_lane_shape_reason(symbol: str, rows: int, columns: int) -> str | None:
    """Check the rank-local dimensions for a dense native launch."""
    if symbol in (FUSED_WINDOW_DENSE_SYMBOL, FUSED_WINDOW_DENSE_T2_SYMBOL):
        return fused_dense_shape_reason(rows, columns)
    if symbol in (FUSED_WINDOW_DENSE_E2M1_SYMBOL, DENSE_WINDOW_NVFP4_T2[0]):
        return e2m1_shape_reason(rows, columns)
    if symbol in (RDNA_DENSE_A4_PAIR[0], RDNA_DENSE_A4_BF16_PAIR[0]):
        return rdna_shape_reason(rows, columns, paired=True)
    if symbol in (RDNA_DENSE_BF16_PAIR[0], RDNA_DENSE_FP8_PAIR[0], RDNA_DENSE_FP8_T2_PAIR[0]):
        return rdna_shape_reason(rows, columns)
    return f"no dense geometry rule for {symbol!r}"


_ALL_REGIMES = ("batch", "decode")
_ALL_MODES = ("resident", "streamed")
#: A lane row names the extension that its kernel needs.
#: Both current execution and historical qualification use the same lane filter.


def _dense_native_window_launch(contract: str, decoder: str, fused_decoder: str, lane: str, *other_decoders: str) -> tuple[dict, ...]:
    """The compact loader's native window GEMM, the dense half of both routes.

    ``serving.native_window`` prepares each dense role from the verified wire
    (``tessera.compact_prep.prepare_window_compact``) and runs a packed
    bitstream GEMM through one functional custom op; it serves every M in both
    residencies.  An E4M3 unit is the fp8 family; a BF16 unit is the
    value family.  Both serve the epilogue arithmetic.  The decoder
    names the family, so a cell attesting one cannot be read as
    attesting the other.

    TWO LAUNCHES since contract v43.  The Triton GEMM (``WINDOW_GEMM_SYMBOL``)
    needs no extension lane, carries no ``lane`` and is not a
    ``when_lane_absent`` fallback: it still runs beside the fused identity,
    for every module ``routed_fused.fused_dense_window_supported`` refuses
    (more than two rates, rows not a multiple of 4, a permuted column order), for a
    box whose toolchain cannot build the library, and for
    ``TESSERA_DENSE_FUSED=0``.  The fused window kernel's dense identity
    (``FUSED_WINDOW_DENSE_SYMBOL``) is the dispatch for every module the
    predicate admits -- the q256 1024 GLM dense MLPs and shared experts -- and
    names its extension ``lane``, so a cell derives it only at a rung the
    extension's own ``lane.requires`` admits (``contract._lanes_a_rung_reaches``).
    ``native_window.prepare_dense_native_module`` decides the lane once per
    module and ``apply`` stamps that module's pair.
    """
    return (
        *({"symbol": WINDOW_GEMM_SYMBOL, "decoder": name, "activation_contract": contract,
         "regimes": _ALL_REGIMES, "modes": _ALL_MODES, "lane": None,
         "structures": (STRUCTURE_DENSE,),
         "when_lane_absent": False} for name in (decoder, *other_decoders)),
        {"symbol": FUSED_WINDOW_DENSE_SYMBOL, "decoder": fused_decoder, "activation_contract": contract,
         "regimes": _ALL_REGIMES, "modes": _ALL_MODES, "lane": lane,
         "structures": (STRUCTURE_DENSE,),
         "when_lane_absent": False},
    )


# Historical WINDOW receipts retain their original execution identities.
# These rows validate qualification records; no current dispatcher selects them.
HISTORICAL_QUALIFIED_LAUNCHES: dict[str, tuple[dict, ...]] = {
    TESSERA_FP8: (
        {"symbol": WINDOW_MOE_COMPACT_SYMBOL, "decoder": _DECODER_NATIVE_WINDOW_MOE_COMPACT,
         "regimes": _ALL_REGIMES, "modes": ("resident",), "lane": None,
         "structures": (STRUCTURE_ROUTED_MOE,), "when_lane_absent": False},
        {"symbol": ROUTED_FUSED_WINDOW_SYMBOL, "decoder": _DECODER_NATIVE_ROUTED_FUSED_WINDOW,
         "regimes": _ALL_REGIMES, "modes": ("resident",), "lane": "tessera_routed_fused_e4m3",
         "structures": (STRUCTURE_ROUTED_MOE,), "when_lane_absent": False},
        {"symbol": ROUTED_FUSED_WINDOW_SYMBOL, "decoder": _DECODER_NATIVE_ROUTED_FUSED_WINDOW_E4M3MMA,
         "regimes": _ALL_REGIMES, "modes": ("resident",), "lane": "tessera_routed_fused_mma_e4m3",
         "structures": (STRUCTURE_ROUTED_MOE,), "when_lane_absent": False},
    ),
}


def _window_class_launch(contract, decoder, lane):
    return {"symbol": "tessera::routed_window_classes", "decoder": decoder, "activation_contract": contract,
            "regimes": _ALL_REGIMES, "modes": ("resident",), "lane": lane,
            "structures": (STRUCTURE_ROUTED_MOE,), "when_lane_absent": False}


WINDOW_CLASS_LAUNCHES = {
    library: _window_class_launch(contract, ROUTED_WINDOW_CLASS_DECODERS[library], lane)
    for library, contract, lane in (("e4m3", FP8_ACTIVATION_CONTRACT, None),
                                    ("e4m3mma", FP8_ACTIVATION_CONTRACT, "tessera_routed_fused_mma_e4m3"),
                                    ("value", BF16_ACTIVATION_CONTRACT, None))
}


_REGDIRECT_T2_LAUNCH = dict(_window_class_launch(FP8_T2, REGDIRECT_T2_PAIR[1], "tessera_regdirect_routed"),
                            symbol=REGDIRECT_T2_PAIR[0])


WINDOW_UNIFORM_LAUNCHES = {library: dict(launch, symbol=ROUTED_FUSED_WINDOW_SYMBOL)
                          for library, launch in WINDOW_CLASS_LAUNCHES.items()}


def routed_class_launch_pair(library: str, *, uniform: bool = False) -> tuple[str, str]:
    """Return the actual native entry without a qualification claim."""
    launch = (WINDOW_UNIFORM_LAUNCHES if uniform else WINDOW_CLASS_LAUNCHES)[library]
    return launch["symbol"], launch["decoder"]


def _rdna_launch(pair, contract, structure, modes, lane):
    return {"symbol": pair[0], "decoder": pair[1], "activation_contract": contract,
            "regimes": _ALL_REGIMES, "modes": modes,
            "lane": lane, "structures": (structure,), "when_lane_absent": False}


ROUTE_LAUNCHES: dict[str, tuple[dict, ...]] = {
    # Launch support is not qualification. Historical TCQ cells are withdrawn;
    # a real serving receipt must earn new WINDOW lane_eligibility cells.
    TESSERA_NVFP4: tuple(
        {"symbol": symbol, "decoder": decoder, "activation_contract": contract,
         "regimes": _ALL_REGIMES, "modes": modes, "lane": "tessera_routed_fused_e2m1",
         "structures": (structure,), "when_lane_absent": False}
        for (symbol, decoder), contract, structure, modes in (
            ((FUSED_WINDOW_DENSE_E2M1_SYMBOL, _DECODER_NATIVE_FUSED_WINDOW_DENSE_E2M1),
             NVFP4_ACTIVATION_CONTRACT, STRUCTURE_DENSE, _ALL_MODES),
            ((ROUTED_FUSED_WINDOW_E2M1_SYMBOL, _DECODER_NATIVE_ROUTED_FUSED_WINDOW_E2M1),
             NVFP4_ACTIVATION_CONTRACT, STRUCTURE_ROUTED_MOE, ("resident",)),
            (DENSE_WINDOW_NVFP4_T2, NVFP4_T2, STRUCTURE_DENSE, ("resident",)),
            (ROUTED_WINDOW_NVFP4_T2, NVFP4_T2, STRUCTURE_ROUTED_MOE, ("resident",)),
        )
    ) + (
        _rdna_launch(RDNA_DENSE_A4_PAIR, NVFP4_ACTIVATION_CONTRACT, STRUCTURE_DENSE, _ALL_MODES,
                     RDNA_REGDIRECT_A4_MODULE_PREFIX),
        _rdna_launch(RDNA_ROUTED_A4_PAIR, NVFP4_ACTIVATION_CONTRACT, STRUCTURE_ROUTED_MOE, ("resident",),
                     RDNA_REGDIRECT_A4_MODULE_PREFIX),
        _rdna_launch(RDNA_DENSE_A4_BF16_PAIR, BF16_ACTIVATION_CONTRACT, STRUCTURE_DENSE, _ALL_MODES,
                     RDNA_REGDIRECT_A4_MODULE_PREFIX),
        _rdna_launch(RDNA_ROUTED_A4_BF16_PAIR, BF16_ACTIVATION_CONTRACT, STRUCTURE_ROUTED_MOE, ("resident",),
                     RDNA_REGDIRECT_A4_MODULE_PREFIX),
    ),
    # The dense half is TWO launches since contract v43: ``fp8_route.apply``
    # runs the prepared module's packed native window GEMM -- the Triton op,
    # or the fused window kernel's dense identity where the module's roles
    # admit it -- for every M and both residencies and raises rather than fall
    # back, so the route's own ``DENSE_LAUNCHES`` is this set and
    # ``tests/test_serving_contract.py`` asserts the equality.  The window-GEMV
    # lane's three launches stood here until #538 and were retired from the
    # dispatch by ``1b767a207``; a table that outlived its dispatch is what let
    # the published ``lane_eligibility`` cells go on naming them.
    TESSERA_FP8: _dense_native_window_launch(
        FP8_ACTIVATION_CONTRACT, _DECODER_NATIVE_WINDOW_GEMM, _DECODER_NATIVE_FUSED_WINDOW_DENSE,
        "tessera_routed_fused_e4m3", DENSE_WINDOW_FP8_F16[1]) + (
        # The dense identity on the E4M3 instruction (``TESSERA_FUSED_E4M3_
        # MMA=e4m3``): the same kernel, launch symbol and admission predicate
        # as the row above, built as ``tessera_routed_fused_mma_e4m3``.
        # Attested since contract v47 (see ``EXPERIMENTAL_LAUNCHES``).
        {"symbol": FUSED_WINDOW_DENSE_SYMBOL, "decoder": _DECODER_NATIVE_FUSED_WINDOW_DENSE_E4M3MMA,
         "activation_contract": FP8_ACTIVATION_CONTRACT,
         "regimes": _ALL_REGIMES, "modes": _ALL_MODES, "lane": "tessera_routed_fused_mma_e4m3",
         "structures": (STRUCTURE_DENSE,), "when_lane_absent": False},
        # The decode-once prefill lane (tessera#931, contract v56): default-off
        # (``TESSERA_E4M3_DECODE_ONCE=1``), resident only -- the route attaches
        # the decoded copy only to a resident module -- and taken for M at or
        # above ``e4m3_prefill.MIN_M`` in whichever phase M occurs; eager-only
        # (the route refuses the flag at load under a compiled forward).  No
        # extension lane: the decode runs the module's own Triton decoder and
        # the GEMM is torch's.  Experimental until a served census earns it a
        # cell (``EXPERIMENTAL_LAUNCHES``).
        {"symbol": DECODE_ONCE_DENSE_SYMBOL, "decoder": _DECODER_NATIVE_WINDOW_DECODE_ONCE_E4M3,
         "activation_contract": FP8_ACTIVATION_CONTRACT,
         "regimes": ("batch",), "modes": ("resident",), "lane": None,
         "structures": (STRUCTURE_DENSE,), "when_lane_absent": False},
    ) + tuple(
        {"symbol": symbol, "decoder": decoder, "activation_contract": FP8_T2,
         "regimes": _ALL_REGIMES, "modes": ("resident",),
         "lane": lane, "structures": (STRUCTURE_DENSE,), "when_lane_absent": False}
        for (symbol, decoder), lane in ((DENSE_WINDOW_FP8_T2, "tessera_routed_fused_e4m3"),
                                        (DENSE_WINDOW_FP8_E4M3MMA_T2, "tessera_routed_fused_mma_e4m3"))
    ) + (
        _REGDIRECT_T2_LAUNCH,
        WINDOW_CLASS_LAUNCHES["e4m3"], WINDOW_CLASS_LAUNCHES["e4m3mma"],
        WINDOW_UNIFORM_LAUNCHES["e4m3"], WINDOW_UNIFORM_LAUNCHES["e4m3mma"],
        _rdna_launch(RDNA_DENSE_FP8_PAIR, FP8_ACTIVATION_CONTRACT, STRUCTURE_DENSE, _ALL_MODES,
                     RDNA_REGDIRECT_E4M3_MODULE_PREFIX),
        _rdna_launch(RDNA_DENSE_FP8_T2_PAIR, FP8_T2, STRUCTURE_DENSE, ("resident",),
                     RDNA_REGDIRECT_E4M3_MODULE_PREFIX),
        _rdna_launch(RDNA_ROUTED_FP8_PAIR, FP8_ACTIVATION_CONTRACT, STRUCTURE_ROUTED_MOE, ("resident",),
                     RDNA_REGDIRECT_E4M3_MODULE_PREFIX),
        _rdna_launch(RDNA_ROUTED_FP8_T2_PAIR, FP8_T2, STRUCTURE_ROUTED_MOE, ("resident",),
                     RDNA_REGDIRECT_E4M3_MODULE_PREFIX),
    ),
    # Both WINDOW families share the class owner and keep distinct arithmetic.
    TESSERA_BF16: _dense_native_window_launch(
        BF16_ACTIVATION_CONTRACT, _DECODER_NATIVE_WINDOW_GEMM_BF16, _DECODER_NATIVE_FUSED_WINDOW_DENSE_BF16,
        "tessera_routed_fused_value") + (
        WINDOW_CLASS_LAUNCHES["value"], WINDOW_UNIFORM_LAUNCHES["value"],
        _rdna_launch(RDNA_DENSE_BF16_PAIR, BF16_ACTIVATION_CONTRACT, STRUCTURE_DENSE, _ALL_MODES,
                     RDNA_REGDIRECT_BF16_MODULE_PREFIX),
        _rdna_launch(RDNA_ROUTED_BF16_PAIR, BF16_ACTIVATION_CONTRACT, STRUCTURE_ROUTED_MOE, ("resident",),
                     RDNA_REGDIRECT_BF16_MODULE_PREFIX),
    ),
}


#: Launches the DISPATCH can make that the packaged runtime contract does not
#: attest.  A launch here serves, and the routes' census expectation must know
#: it, but no ``lane_eligibility`` cell names it and no contract version was
#: promoted for it. The default execution query excludes experimental operations.
#: A census uses include_experimental=True to describe the current build.
#: Historical receipt validation uses qualification_launch_pairs separately.
#: A pair leaves this set only after its own receipt earns qualification.
#:
#: ``(WINDOW_GEMM_SYMBOL, _DECODER_NATIVE_WINDOW_GEMM)`` LEFT at contract v34
#: (#545): four censuses on the platform's own serve image recorded 112 of 112
#: dense modules on that pair in both regimes, both residencies, for
#: TESSERA_E4M3_K1 uses q256=1024. TESSERA_BF16_K1 uses q256=1792.
#: The four dense cells name that pair. Their removal and replacement stay one change.
#: The cell validator uses qualification_launch_pairs with the same axis rules.
#: That query excludes experimental pairs and preserves historical receipt identities.
#: A new operation cannot borrow those historical qualifications.
#:
#: What stayed at v34, and why.  The two A4 pairs are deferred with the NVFP4
#: lane (#575) -- no dense or routed A4 census exists -- and the compact window
#: MoE adapter had no served receipt at all, in either arithmetic, until v38.
#:
#: ``(WINDOW_GEMM_SYMBOL, _DECODER_NATIVE_WINDOW_GEMM_FOLDED)`` ENTERED at
#: contract v37 (tessera#614).  The dense BF16 route moved from the epilogue
#: arithmetic to the folded one, so ``bf16_route.apply`` now makes a launch no
#: receipt covers: the v34 BF16 dense cells census'd the epilogue kernel.
#: Those two cells are withdrawn in the same change, for the reason the v34
#: note above gives in reverse -- ``_validate_cell_executes`` would otherwise
#: refuse them.  The epilogue pair stays attested for the E4M3 family, whose
#: arithmetic did not move.  A served census of the folded dense GEMM is what
#: earns the BF16 dense scope its cells back.
#:
#: THREE PAIRS LEFT at contract v38 (tessera#604): ``(WINDOW_GEMM_SYMBOL,
#: _DECODER_NATIVE_WINDOW_GEMM_FOLDED)``, ``(WINDOW_MOE_COMPACT_SYMBOL,
#: _DECODER_NATIVE_WINDOW_MOE_COMPACT)`` and ``(WINDOW_MOE_COMPACT_SYMBOL,
#: _DECODER_NATIVE_WINDOW_MOE_COMPACT_FOLDED)``.  One served route census of a
#: GLM-5.3-Flash stub (one dense and three MoE layers) on the GLM serving
#: image recorded all nine declared Tessera modules on their family's pair in
#: both regimes, eager, resident, ``problems: []``
#: (docs/measurements/tessera-glm-x-census-2026-09-26.md): dense E4M3 at
#: q256 832/1024/1088 on the epilogue GEMM, dense BF16 at 832/1024/1088 on the
#: folded GEMM, routed E4M3 at 896 on the compact adapter and routed BF16 at
#: 1024 on its folded form.  The eight ``*_sm121_{decode,batch}_resident``
#: cells on that image name them, in the same change, for the v34 reason.
#:
#: BOTH A4 PAIRS LEFT at contract v39 (tessera#604, second half):
#: ``(A4_DENSE_GEMM_SYMBOL, _DECODER_NATIVE_SPAN2_GEMM)`` and
#: ``(A4_GROUPED_GEMM_SYMBOL, _DECODER_NATIVE_SPAN2_GROUPED)``.  A served route
#: census of an eight-layer GLM-5.3-Flash stub with every Linear the plan
#: encodes on ``TESSERA_E2M1_K2`` at q256 896, on the GLM serving image, eager,
#: resident, recorded all sixteen dense modules (three dense MLPs and five
#: shared-expert blocks) on the span-2 GEMM and all five routed stacks on the
#: grouped form, in both regimes, ``problems: []``
#: (docs/measurements/tessera-glm-u1-census-2026-09-26.md).  The four
#: ``tessera_e2m1_k2_{dense,routed_moe}_sm121_{decode,batch}_resident`` cells
#: on that image name them, in the same change, for the v34 reason.  Nothing
#: was experimental after v39; the set stayed so the next unattested launch
#: would have a place to stand.
#:
#: TWO PAIRS PASSED THROUGH at contract v42 (tessera#640): ``(ROUTED_FUSED_
#: WINDOW_SYMBOL, _DECODER_NATIVE_ROUTED_FUSED_WINDOW)`` and ``(ROUTED_FUSED_
#: WINDOW_SYMBOL, _DECODER_NATIVE_ROUTED_FUSED_WINDOW_FOLDED)``.  The fused
#: warp-specialised routed kernel is a new launch identity the dispatch makes
#: by default for every rate-4 window-14 expert stack, so the routes'
#: ``census_expected`` had to admit it before any cell could name it, and the
#: two pairs stood here while the lane was built.  A served route census of
#: the rate-4 u1 stub B on the GLM serving image recorded both -- the E4M3
#: pair on its q256=1024 stack and the folded pair on its BF16 stack, both
#: regimes, ``problems: []`` (docs/measurements/2026-09-28-routed-fused-640.md)
#: -- and the four ``tessera_{e4m3,bf16}_k1_routed_moe_sm121_{decode,batch}_
#: resident`` cells name them in the same change, for the v34 reason.  The
#: compact pairs stay attested beside them: they serve every stack the lane
#: refuses and the ``TESSERA_ROUTED_FUSED=0`` opt-out.  The set is empty
#: again, kept so the next unattested launch has a place to stand.
#:
#: TWO MORE PAIRS PASSED THROUGH at contract v43 (the dense follow-up to
#: tessera#640): ``(FUSED_WINDOW_DENSE_SYMBOL, _DECODER_NATIVE_FUSED_WINDOW_
#: DENSE)`` and ``(FUSED_WINDOW_DENSE_SYMBOL, _DECODER_NATIVE_FUSED_WINDOW_
#: DENSE_FOLDED)``.  The fused window kernel's dense identity is the dispatch's
#: default for every rate-4 window-14 dense module whose rows are a multiple
#: of 128, so the routes' ``census_expected`` had to admit it before a cell
#: could name it.  A served route census of the rate-4 u1 stub B on the GLM
#: serving image recorded both -- the E4M3 pair on its q256=1024 shared-expert
#: modules and the folded pair on its q256=1024 BF16 shared gate/up module,
#: both regimes, ``problems: []``
#: (docs/measurements/2026-09-28-dense-fused-window.md) -- and the four
#: ``tessera_{e4m3,bf16}_k1_dense_sm121_{decode,batch}_resident`` cells name
#: them in the same change, for the v34 reason; the Triton pair stays attested
#: beside them (it serves every dense module the lane refuses and the
#: ``TESSERA_DENSE_FUSED=0`` opt-out).  The two ``tessera_e4m3_k1_dense_sm121_
#: {decode,batch}`` cells on the platform's pinned serve image, whose only
#: rung (1024) reaches the lane, name it on their OWN receipts: the v34 census
#: of ``qwen3-0.6b-uniform-R1024`` (112 modules, every one q256 1024) was run
#: again on that image with the lane as the dispatch, once per residency the
#: cells attest, and every module recorded the E4M3 pair in both regimes
#: (``tests/test_dense_fused_census_cells.py``).  Withdrawing them instead
#: would have moved ``versions.default_serve_image`` onto a build no registry
#: serves, for a lane that was never measured to be missing there.
#:
#: TWO PAIRS PASSED THROUGH at contract v47: the E4M3 family's fused
#: identities on its own tensor-core instruction, ``(ROUTED_FUSED_WINDOW_
#: SYMBOL, _DECODER_NATIVE_ROUTED_FUSED_WINDOW_E4M3MMA)`` and ``(FUSED_WINDOW_
#: DENSE_SYMBOL, _DECODER_NATIVE_FUSED_WINDOW_DENSE_E4M3MMA)`` (library
#: ``tessera_routed_fused_mma_e4m3``, ``mma.sync.m16n8k32.e4m3.e4m3.f32``),
#: which entered here at v46 and became the default dispatch on sm_89 and later
#: for E4M3.  Leaving this set is per
#: pair and ``contract._validate_cell_executes`` has no image axis, so the
#: library's lane (``column_rates`` and ``column_rates_routed_moe`` 1..8)
#: puts both pairs in all six E4M3 cells at once, and each cell's image had
#: to be censused on the instruction: the v43 census of
#: ``qwen3-0.6b-uniform-R1024`` again on the platform's pinned serve image,
#: once per residency, every module on the E4M3-instruction dense pair in
#: both regimes, for the two ``tessera_e4m3_k1_dense_sm121_{decode,batch}``
#: cells (``tests/test_dense_fused_census_cells.py``); and the v45 census of
#: the u1 stub B again on the GLM serving image, every E4M3 module on its
#: family's E4M3-instruction pair in both regimes, for the four
#: ``tessera_e4m3_k1_{dense,routed_moe}_sm121_{decode,batch}_resident`` cells
#: (``tests/test_glm_u1_census_cells.py``).  The 16-bit library's pairs stay
#: attested beside them: ``TESSERA_FUSED_E4M3_MMA=f16`` still selects it.  The
#: set was empty again, kept so the next unattested launch has a place to stand.
#:
#: ONE PAIR ENTERED at contract v56: the E4M3 family's decode-once dense
#: prefill lane, ``(DECODE_ONCE_DENSE_SYMBOL, _DECODER_NATIVE_WINDOW_DECODE_ONCE_E4M3)``
#: (tessera#931), default-off, restored by tessera#1736. It leaves when a served census of a T-8
#: projection artifact with ``TESSERA_E4M3_DECODE_ONCE=1`` records it.
#:
#: EIGHT PAIRS LEFT at contract v82: the RDNA register-direct launches
#: (``RDNA_REGDIRECT_PAIRS``), which entered at v79. Four eager served censuses of
#: LFM2.5-8B-A1B on gfx1201 recorded every pair in both regimes, and the sixteen
#: ``tessera_*_gfx1201_*_resident`` cells name them in the same change
#: (``tests/test_gfx1201_v82_census.py``, tessera#2422). Leaving is per pair with
#: no platform axis, so the default query lists them on gfx1151 too; the scoped
#: receipts match on platform, so a gfx1151 cell naming one is still refused.
#:
# v68 scopes BF16 dense and class receipts to TP1, IMG-N and the named rungs.
# RDNA A4 W4A16 pairs (tessera#3131) stay experimental until a served census adds contract cells.
EXPERIMENTAL_LAUNCHES: frozenset = frozenset({
    DENSE_WINDOW_NVFP4_T2, ROUTED_WINDOW_NVFP4_T2, DENSE_WINDOW_FP8_T2, DENSE_WINDOW_FP8_E4M3MMA_T2,
    REGDIRECT_T2_PAIR, DENSE_WINDOW_FP8_F16,
    RDNA_DENSE_A4_BF16_PAIR, RDNA_ROUTED_A4_BF16_PAIR,
    (DECODE_ONCE_DENSE_SYMBOL, _DECODER_NATIVE_WINDOW_DECODE_ONCE_E4M3),
    (WINDOW_GEMM_SYMBOL, _DECODER_NATIVE_WINDOW_GEMM_BF16),
    (FUSED_WINDOW_DENSE_SYMBOL, _DECODER_NATIVE_FUSED_WINDOW_DENSE_BF16),
    *((launch["symbol"], launch["decoder"])
      for launch in (*WINDOW_CLASS_LAUNCHES.values(), *WINDOW_UNIFORM_LAUNCHES.values())),
})

#: Launches a compiled (``torch.compile``) forward cannot make: their owner
#: refuses them at load when vLLM's compilation mode is not NONE.  A census of a compiled serve therefore does
#: not expect them (``fp8_gemv.census_expected(compiled=True)``).  Since
#: contract v56: the decode-once dense prefill lane, whose M branch is host
#: Python (``native_window.PreparedDenseNativeModule.apply``).
EAGER_ONLY_LAUNCHES: frozenset = frozenset({
    (DECODE_ONCE_DENSE_SYMBOL, _DECODER_NATIVE_WINDOW_DECODE_ONCE_E4M3),
})


def route_launches(route: str, *, structure: str = STRUCTURE_DENSE,
                   regime: str | None = None, mode: str | None = None,
                   lanes: "tuple[str, ...] | None" = None, platform: str | None = None,
                   activation_contract: str | None = None, include_experimental: bool = False) -> tuple[dict, ...]:
    """Return current launches with optional structure, regime, residency and lane filters.

    The default view excludes unqualified operations. A census includes experimental operations.
    Use qualification_launch_pairs to validate historical receipts.
    This query does not return retired WINDOW launches.
    Rates select kernel preparation, not route alternatives.
    """
    if route not in ROUTE_LAUNCHES:
        raise ValueError(
            f"{route!r} is not a route this package serves ({sorted(ROUTE_LAUNCHES)}); a "
            "launch set for an unknown route would read as 'this route launches nothing'")
    if structure not in STRUCTURES:
        raise ValueError(
            f"{structure!r} is not a structure this package serves ({list(STRUCTURES)})")
    launches = (row for row in ROUTE_LAUNCHES[route]
                if row["activation_contract"] == activation_contract or activation_contract is None)
    return _narrow_launches(launches, structure=structure, regime=regime,
                            mode=mode, lanes=lanes, platform=platform, include_experimental=include_experimental)


def _narrow_launches(launches, *, structure=STRUCTURE_DENSE, regime=None, mode=None,
                     lanes=None, platform=None, include_experimental=False):
    """Apply the same axis rules to execution and historical qualification rows."""
    kept = []
    for launch in launches:
        if (not include_experimental
                and ((launch["symbol"], launch["decoder"]) in EXPERIMENTAL_LAUNCHES
                     or (platform and platform.startswith("gfx")
                         and not is_rdna_regdirect_decoder(launch["decoder"])))):
            continue
        if structure not in launch["structures"] or not decoder_matches_platform(launch["decoder"], platform):
            continue
        if regime is not None and regime not in launch["regimes"]:
            continue
        if mode is not None and mode not in launch["modes"]:
            continue
        if lanes is not None and launch["lane"] is not None and launch["lane"] not in lanes:
            continue
        kept.append(launch)
    # The fallback is a fallback: where the caller SAID which lanes are
    # prepared and a lane launch survives every filter above, the launch that
    # runs only in its absence does not.  ``lanes=None`` is "not narrowed", so
    # it keeps both -- which is the admissive set a census compares against,
    # where a rate-1 unit and a box with no toolchain both legitimately fall
    # back inside a regime the lane otherwise owns.
    if lanes is not None and any(l["lane"] is not None for l in kept):
        kept = [l for l in kept if not l["when_lane_absent"]]
    return tuple(kept)


def launch_pairs(route: str, **narrow) -> set:
    """``{(symbol, decoder)}`` for :func:`route_launches` -- the census's shape."""
    return {(l["symbol"], l["decoder"]) for l in route_launches(route, **narrow)}


def qualification_launch_pairs(route: str, *, structure=STRUCTURE_DENSE, regime=None,
                               mode=None, lanes=None, platform=None) -> set:
    """Validate existing receipts without treating historical launches as current execution."""
    narrow = dict(structure=structure, regime=regime, mode=mode, lanes=lanes, platform=platform)
    current = launch_pairs(route, **narrow)
    historical = _narrow_launches(HISTORICAL_QUALIFIED_LAUNCHES.get(route, ()), **narrow)
    return current | {(row["symbol"], row["decoder"]) for row in historical}


def experimental_launch_pairs(route: str, **narrow) -> set:
    """The pairs a route can report that no contract cell attests.

    How a native-lane owner reports its actual candidate: add these to the
    route's ``census_expected`` (or call ``launch_pairs(...,
    include_experimental=True)`` there) and a census accepts the candidate
    pair, while ``launch_pairs``' default view keeps the cell validator on the
    attested dispatch.  Empty for a route with no experimental lane.
    """
    return (launch_pairs(route, include_experimental=True, **narrow)
            - launch_pairs(route, **narrow))


def moe_census_symbol_base(symbol: str) -> str:
    """Remove only the modular vLLM operation's runtime backend suffix.

    Qualified Torch operation names contain ``::`` and compare exactly.
    Keep exact symbols in receipts; this normalization is for comparison.
    """
    name = str(symbol)
    prefix = MOE_GEMM_SYMBOL + ":"
    return MOE_GEMM_SYMBOL if name.startswith(prefix) and ":" not in name[len(prefix):] else name


_BODIES = ("TCQ", "WINDOW")
_REQUIRED = ("family", "grid", "body", "plane", "q256", "rows", "columns", "wire_bytes", "roles")
GROUP_SIZE = 16

#: WHAT A FUSED MODULE'S MEMBERS MUST SHARE, AND WHAT IS FREE PER MEMBER (#37).
#:
#: vLLM merges q/k/v and gate/up into one Linear and builds ONE quant method per
#: module, so everything that selects a method or a tile -- the family, and with
#: it the grid, body and scale plane the route decodes, plus the input width the
#: mainloop reads -- is a module fact.  The RATE is not one of them.  Every
#: decoder here is fed from each member's OWN parsed manifest: the FP8 and BF16
#: routes call ``prepare_window(unit.body_bits, unit.rates, unit.window_bits,
#: unit.window_codes, ...)`` per role and concatenate, and the NVFP4 route packs
#: each role's own ``rate``/``arity``/``memory``/``half`` scalars and decodes
#: into that role's row slice.  A module of three roles at three rungs decodes
#: element-for-element to what the three roles decode alone
#: (``experiments/fused_member_rung_identity.py`` on a real Qwen3-0.6B q/k/v,
#: ``tests/test_fused_member_rungs.py``).
#:
#: This dict is the value ``runtime_contract.json``'s ``fused_module.fields``
#: block is checked against, exactly as ``ROUTE_TP_AXES`` is what
#: ``tensor_parallel.units[].loader_axes`` is checked against: a producer's
#: group allocator learns the constraint from the table this runtime publishes
#: instead of carrying a local ban, and the table cannot drift from the code.
#:
#: ``grid`` is listed shared and not per-member on purpose.  A route may hold
#: more than one grid (``TESSERA_NVFP4`` holds ``E2M1`` and ``E2M1x2``), and
#: nothing has ever decoded a module that mixed them; the sidecar carries one
#: grid per module and ``parse_tessera_blob_for_scheme`` refuses a member that
#: disagrees with it.  Unattested is not "probably fine".
FUSED_MODULE_FIELDS: dict[str, str] = {
    "family": "shared",
    "structure": "shared",
    "grid": "shared",
    "body": "shared",
    "plane": "shared",
    "columns": "shared",
    "activation_contract": "shared",
    "q256": "per_member",
    "rows": "per_member",
}
FUSED_MODULE_SCHEMA = "tessera.fused-module.v1"
#: How a mixed-rung module is SPELLED in the sidecar.  ``q256`` is the module's
#: rung when every role carries it -- the spelling of every checkpoint written
#: before #37, unchanged -- or a list of one rung per role in ``roles`` order
#: when they differ.  One field, one fact: a second field beside it could
#: disagree with it, and a reader would then have two answers about one module.
#: A plugin build older than this one refuses the list form on sight
#: (``q256 must be an integer``), which is the fail-closed direction.
FUSED_Q256_SPELLING = "int_or_per_role_list"
#: The container framing the module's blob is (``tessera.fused``).
FUSED_CONTAINER = "TSRFUSE1"


#: The output axis: ColumnParallel and its merged/QKV forms give a rank its own
#: rows.  The SPELLING is ``tessera.slicing``'s, not this module's -- these
#: strings are passed straight to ``slicing.can_shard(unit, tp, axis)``, and a
#: near-miss ("rows" for "row") would be a GrammarError at load on the one
#: configuration nobody serves yet.  One vocabulary for one concept.
AXIS_ROWS = "row"
#: The input axis: RowParallel gives a rank its own columns.
AXIS_COLUMNS = "column"
#: Both, in the order the contract's ``loader_axes`` writes them.
AXES = (AXIS_ROWS, AXIS_COLUMNS)

#: The loader cuts this axis and the route serves the shard.
TP_SHARDED = "sharded"
#: The loader refuses this axis by name, on every rank.
TP_REFUSED = "refused"
TP_STATUSES = (TP_SHARDED, TP_REFUSED)

#: WHAT THE LOADER DOES WITH EACH AXIS, PER ROUTE.  This table is the one
#: source: the routes gate on it at ``create_weights`` and
#: ``runtime_contract.json``'s ``tensor_parallel.units[].loader_axes`` is
#: checked against it (``contract.validate_serving_contract``), so the document
#: and the code cannot drift the way two spec files once did about one runtime.
#:
#: It is a machine-readable STATUS, and it is a statement about this build's
#: DECODERS, not an attestation: ``max_world_size`` in the same block is the
#: measured claim for that family. Historical TCQ receipts do not attest the
#: replacement E2M1x2 WINDOW route. A producer that asks whether a cut can
#: load reads this table; one that asks whether it has been measured reads
#: ``max_world_size``.
#:
#: A row cut's incoming WINDOW state is a property of the body, not the
#: output dtype. The compact readers retain it in the rank-local packed
#: inputs and the native consumers read it before the first surviving row.
#: It is keyed by ROUTE because family, body and route are one-to-one today
#: (``tessera.export_serving.check_recipe`` enforces it); a fourth family with
#: a different body brings its own row.
ROUTE_TP_AXES: dict[str, dict[str, str]] = {
    TESSERA_NVFP4: {AXIS_ROWS: TP_SHARDED, AXIS_COLUMNS: TP_SHARDED},
    TESSERA_FP8: {AXIS_ROWS: TP_SHARDED, AXIS_COLUMNS: TP_SHARDED},
    # The third family, and the docstring above said what to do with one: it
    # brings its own row.  BF16 gets FP8's answer for FP8's reason and not by
    # analogy -- the axis answer is a property of the BODY, both routes ship
    # the window body over the CHANNEL plane, and both threaded the start
    # state the same way before this table existed (``bf16_route`` and
    # ``fp8_route`` each pass ``initial_state=getattr(unit, "initial_state",
    # None)`` into the same decoder).  What differs between them is the tile
    # the decode lands in, which the shard never touches.
    TESSERA_BF16: {AXIS_ROWS: TP_SHARDED, AXIS_COLUMNS: TP_SHARDED},
}

#: The attribute ``QKVParallelLinear`` publishes its KV replication under, and
#: its ``weight_loader`` reads (``shard_rank = self.tp_rank //
#: self.num_kv_head_replicas`` for the k and v shards).  One name, vLLM's.
KV_REPLICAS_ATTRIBUTE = "num_kv_head_replicas"
