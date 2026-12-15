"""The native window MoE adapter: two grouped window GEMMs around the
activation, for the FP8 and BF16 routed-expert families.

WHAT IT IS.  ``PreparedGroupedWindowGemm`` (``window_gemm_grouped``) computes
one projection under a token->expert routing.  A routed MoE layer is two of
them -- gate/up, then down -- with the activation between, and that is what
this module owns:

* ``gate/up`` runs in ``preserve=True`` mode: per-route outputs
  ``[T, top_k, 2I]`` (or two ``[T, top_k, I]`` stacks if gate and up are
  separate).  The routing weight multiplies this projection's fp32
  accumulator iff ``apply_router_weight_on_input``, which is the legacy
  ``fused_moe.py`` placement.  The MODULAR path that serves instead applies the
  weight in ``prepare`` -- to the hidden states, BEFORE the activation
  quantization (``prepare_finalize/no_dp_ep.py``) -- and that is what this
  adapter now reproduces, so both are named here rather than conflated.
* the activation is applied per route.  ``silu`` is served, with the model's
  SwiGLU clamp (``swiglu_limit`` / vLLM's ``gemm1_clamp_limit``) reproduced by
  clamping both branches in fp32 before the activation -- the gate saturates at
  ``+limit`` and the up branch at ``+-limit``, the arithmetic vLLM's own
  ``silu_and_mul``/``apply_moe_activation`` performs.  ``swiglu_alpha``,
  ``swiglu_beta`` and another activation **fail closed** until an
  implementation reproduces vLLM's exact arithmetic -- no silent
  substitution.
* ``down`` runs with ``route_input=True``: it consumes the per-route
  activations, and weights each route's fp32 accumulator iff the input did
  not already carry the weights (vLLM's gemm2 / ``topk_weight_and_reduce``
  placement), summing over ``top_k``.

ARITHMETIC.  The weight-side contract is the grouped bundle's: raw table
values through the dot, the fp32 row scale applied on the fp32 accumulator
after it -- for the value family beside no activation scale, for the FP8
family as ``acc * a_scale * w_scale``.  No selector names another form.

WHAT REMAINS THE OWNER'S.  Routing (top-k ids and weights), shared experts,
the TP all-reduce and the final scale/dtype presentation are the serving
layer's; this adapter returns the routed-expert result ``[T, rows]`` bf16.
"""
from __future__ import annotations

import dataclasses
from itertools import accumulate
from typing import Sequence

import torch

from .e2m1_scale_groups import E2M1_SCALE_GROUPS, scale_group_reason, scale_plane_offsets
from .errors import GrammarError
from .manifest import MX_SCALE_GROUP_KS
from .moe_activation import checked_swiglu_limit
from .kernel_window_gemv import WindowGemvUnit
from .window_gemm_grouped import PreparedGroupedWindowGemm, mx_plane_size, prepare_grouped_window_gemm

__all__ = ["NativeWindowMoE", "prepare_native_window_moe", "PackedWindowUnits",
           "SUPPORTED_ACTIVATIONS", "checked_swiglu_limit"]


#: The activations this adapter reproduces exactly.  Everything else refuses.
SUPPORTED_ACTIVATIONS = ("silu",)


@dataclasses.dataclass(frozen=True)
class PackedWindowUnits:
    """Rank-local per-expert units in GLOBAL expert order, one entry per
    expert: what a loader hands the adapter without a second weight walk."""

    gate: tuple
    up: tuple
    down: tuple
    family: str

    @property
    def experts(self) -> int:
        return len(self.down)

    def resident_bytes(self) -> int:
        total = 0
        for unit in (*self.gate, *self.up, *self.down):
            rep = unit.rep
            total += rep.words.numel() * rep.words.element_size()
            for t in (unit.table, unit.scale, unit.mx_scale, unit.initial_state, unit.codes_of_state, unit.native):
                if t is not None:
                    total += t.numel() * t.element_size()
        return total

    def prepare(self, *, block_m: int = 64, block_n: int = 64, block_k: int = 64,
                activation: str = "silu",
                quantizer: "str | None" = "native") -> "NativeWindowMoE":
        """Build the adapter.  The kernel owns the families' arithmetic, so
        this takes no arithmetic argument."""
        up = list(self.up) if self.up else None
        return prepare_native_window_moe(
            list(self.gate), list(self.down), up=up,
            block_m=block_m, block_n=block_n, block_k=block_k,
            quantizer=quantizer, activation=activation)


@dataclasses.dataclass(frozen=True)
class NativeWindowMoE:
    """Two grouped projections around the activation.  ``gate_up`` is the
    fused ``[2I]`` stack; ``gate``/``up`` are the separate-stack spelling."""

    gate_up: "PreparedGroupedWindowGemm | None"
    gate: "PreparedGroupedWindowGemm | None"
    up: "PreparedGroupedWindowGemm | None"
    down: PreparedGroupedWindowGemm
    activation: str = "silu"

    @property
    def launch_pair(self) -> "tuple[str, str]":
        """``(symbol, decoder)`` this adapter's forward is recorded under.

        The compact lane's symbol with the family's decoder
        (``scheme.ROUTE_LAUNCHES``); the route reads it off the adapter so a
        different adapter behind the same attribute (``tessera.routed_fused``)
        is recorded as itself, never under this name.
        """
        from .serving.backend import uses_fp16_e4m3_operands
        from .serving.scheme import WINDOW_MOE_COMPACT_SYMBOL
        from .serving.telemetry import (DECODER_NATIVE_WINDOW_MOE_COMPACT,
                                        DECODER_NATIVE_WINDOW_MOE_COMPACT_BF16, DECODER_NATIVE_WINDOW_MOE_COMPACT_F16)

        if self.down.family == "e4m3" and uses_fp16_e4m3_operands(self.down.device):
            return WINDOW_MOE_COMPACT_SYMBOL, DECODER_NATIVE_WINDOW_MOE_COMPACT_F16
        decoder = (DECODER_NATIVE_WINDOW_MOE_COMPACT_BF16 if self.down.family == "value"
                   else DECODER_NATIVE_WINDOW_MOE_COMPACT)
        return WINDOW_MOE_COMPACT_SYMBOL, decoder

    def __call__(self, x: torch.Tensor,
                 expert_ids: torch.Tensor,
                 routing_weights: torch.Tensor,
                 *,
                 apply_router_weight_on_input: bool = False,
                 swiglu_limit: "float | None" = None) -> torch.Tensor:
        limit = checked_swiglu_limit(swiglu_limit)
        if self.activation not in SUPPORTED_ACTIVATIONS:
            raise GrammarError(
                f"the native window MoE serves {SUPPORTED_ACTIVATIONS}; "
                f"activation {self.activation!r} has no exact implementation here "
                "and refusing beats approximating vLLM's arithmetic"
            )
        # ``apply_router_weight_on_input`` is the MODULAR kernel's prepare-time
        # placement, and that is a different operation from the legacy
        # monolithic one.  ``prepare_finalize/no_dp_ep.py`` multiplies the
        # HIDDEN STATES by ``topk_weights`` and only THEN calls
        # ``_quantize_input``: the route weight is applied to x BEFORE the
        # per-token FP8 activation quantization, so the activation scale is
        # computed from the SCALED magnitudes.  A lane that quantizes the
        # unscaled x and scales the gemm1 accumulator afterwards is quantizing
        # different numbers, which is a different function, not a rounding
        # difference.  Legacy ``fused_moe.py`` scales the accumulator; the
        # modular path is what serves, and this lane follows the modular one.
        #
        # vLLM's prepare asserts the placement is only implemented for topk=1;
        # refuse rather than silently serving something else.
        inter = self.down.cols
        if apply_router_weight_on_input:
            if int(expert_ids.shape[1]) != 1:
                raise GrammarError(
                    f"apply_router_weight_on_input is only implemented for topk=1 "
                    f"(vLLM's own prepare asserts this); got topk="
                    f"{int(expert_ids.shape[1])}"
                )
            # BEFORE the activation quantization, as the modular prepare does:
            # ``no_dp_ep.py`` computes ``a1 = a1 * topk_weights.to(a1.dtype)``
            # and only then quantizes.  The weight is narrowed to the ACTIVATION
            # dtype first (not left fp32 to promote the product) and the product
            # keeps that dtype, so the per-token scale is computed from exactly
            # the magnitudes the stock prepare feeds its quantizer.
            weights_in = routing_weights.reshape(-1, 1).to(x.dtype)
            x = x * weights_in
        # gemm1 consumes the ALREADY-SCALED activations: the weight is in x,
        # so neither gemm1 nor gemm2 may apply it again.
        if self.gate_up is not None:
            route = self.gate_up(x, expert_ids, routing_weights, preserve=True,
                                 apply_router_weight_on_input=False)
            if route.shape[-1] != 2 * inter:
                raise GrammarError(
                    f"the fused gate/up stack produces {route.shape[-1]} rows, "
                    f"the down stack consumes {inter} per half"
                )
            gate, up = route[..., :inter], route[..., inter:]
        else:
            gate = self.gate(x, expert_ids, routing_weights, preserve=True,
                             apply_router_weight_on_input=False)
            up = self.up(x, expert_ids, routing_weights, preserve=True,
                         apply_router_weight_on_input=False)
        act = _silu_and_mul(gate, up, clamp_limit=limit)
        t_tokens, top_k, _ = act.shape
        # The down stage's weight application is decided by
        # ``MUL_WEIGHT=(apply_router_weight_on_input == preserve)``
        # (``window_gemm_grouped.py``) with ``preserve=False`` here, so the flag
        # must be FORWARDED unchanged: True suppresses the second
        # multiplication once x already carries the routes, False lets the down
        # stage weight them when nothing upstream did.  Passing False
        # unconditionally would multiply by the routes a second time.
        return self.down(act.reshape(t_tokens * top_k, inter), expert_ids, routing_weights,
                         route_input=True,
                         apply_router_weight_on_input=apply_router_weight_on_input,
                         round_routes=True)


def _silu_and_mul(gate: torch.Tensor, up: torch.Tensor, *,
                  clamp_limit: "float | None" = None) -> torch.Tensor:
    """``silu(gate) * up`` with one bf16 rounding, the same arithmetic vLLM's
    ``SiluAndMul`` performs on the gemm output (fp32 activation, cast once).

    ``clamp_limit`` is vLLM's SwiGLU clamp: the gate saturates at ``+limit``
    (no lower clamp), the up branch at ``+-limit``.

    DTYPE.  In the production adapter these branches are the ``preserve=True``
    grouped outputs, which ``window_gemm_grouped`` allocates as **bfloat16**
    (``result = torch.empty(..., dtype=torch.bfloat16)``), so the clamp
    saturates a bf16 tile -- NOT an fp32 accumulator.  The saturation points are
    identical in fp32 (that is the stock op's arithmetic) and the cast below
    keeps the product in fp32, so the result is the single bf16 rounding of
    ``silu(clamp(gate)) * clamp(up)`` either way; what must not be claimed is
    that the clamp sees fp32 accumulators on this path.

    The stock stage this lane replaces:
    ``vllm/model_executor/layers/fused_moe/activation.py``
    ``silu_and_mul_with_clamp`` (SILU + a clamp resolves to
    ``torch.ops._C.silu_and_mul_with_clamp``), whose XPU branch spells the
    directions out as ``clamp(gate, max=limit)`` / ``clamp(up, -limit, limit)``.
    The quantised-activation Triton kernel
    ``.../layers/quantization/utils/fp8_utils.py`` saturates identically before
    narrowing.  This adapter widens the bf16 gemm output to fp32 for the
    clamp and activation, then rounds the product once to bf16; it does not
    clamp an unrounded GEMM accumulator."""
    if gate.shape != up.shape:
        raise GrammarError(f"gate {tuple(gate.shape)} and up {tuple(up.shape)} must match")
    limit = checked_swiglu_limit(clamp_limit)
    if limit is not None:
        gate = torch.clamp(gate.float(), max=limit)
        up = torch.clamp(up.float(), min=-limit, max=limit)
    act = torch.nn.functional.silu(gate.float()) * up.float()
    return act.to(torch.bfloat16)


class WindowUnitAxis:
    """One group's preallocated per-expert SoA, filled callback by callback.

    The first ``put`` for a projection allocates every stacked tensor ONCE
    from that unit's layout and fills slot 0; later experts verify the layout
    and fill their own slot; the temporary ``WindowGemvUnit`` is dropped as
    soon as its slot is written, so finalization copies nothing and the
    model's packed weights are never held twice (the intake's memory rule).
    Layouts that differ between experts are refused by name rather than
    silently re-strided.

    Three families.  ``value`` (BF16) and ``e4m3`` take a
    ``kernel_window_gemv.WindowGemvUnit``: one fp32 scale per row and the
    family's state table.  ``e2m1`` takes a ``compact_prep.WindowLutUnit``
    (the E2M1x2 window body over the LUT16 plane): its ``2^L`` table holds
    tuple CODE bytes, and its scale is the unit's group-16 nibble plane,
    16-entry UE4M3 table and fp32 global, per expert, in place of the row
    scale.  The body words are the same tile-word layout over tuples, so
    ``words``/``runs``/``perm``/``init`` mean what they mean for the other
    two families and the fused lane's column map reads them unchanged.
    """

    FAMILIES = ("value", "e4m3", "e2m1")

    def __init__(self, experts: int, parts: Sequence[str], *, family: str,
                 word_runs: "dict | None" = None, scale_group_ks: "dict | None" = None):
        if family not in self.FAMILIES:
            raise GrammarError(f"window unit axis families are {self.FAMILIES}, got {family!r}")
        self.experts = int(experts)
        self.parts = tuple(str(p) for p in parts)
        self.family = family
        self._slots: dict = {}
        self._layout: dict = {}
        self._filled: dict = {}
        self._meta: dict = {}
        self._word_layout: dict = {}
        # Widths and word counts can vary independently. Allocate each plane
        # once at the first put. Uniform parts keep their rectangular layout.
        self._scale_group_ks = {}
        self._scale_offsets = {}
        if scale_group_ks is not None:
            if family == "value" or not isinstance(scale_group_ks, dict):
                raise GrammarError("scale_group_ks requires an e2m1 or e4m3 projection map")
            allowed = E2M1_SCALE_GROUPS if family == "e2m1" else MX_SCALE_GROUP_KS
            for part, ks in scale_group_ks.items():
                if (part not in self.parts or not isinstance(ks, Sequence) or len(ks) != self.experts
                        or any(type(k) is not int or k not in allowed for k in ks)):
                    raise GrammarError(f"scale_group_ks[{part!r}] requires one valid width per expert of {self.parts}")
                self._scale_group_ks[part] = tuple(ks)
        self._sizes: dict = {}
        self._flat: dict = {}
        self._offsets: dict = {}
        for part, entries in (word_runs or {}).items():
            part = str(part)
            if part not in self.parts:
                raise GrammarError(f"word_runs names {part!r}; the axis holds {self.parts}")
            if len(entries) != self.experts:
                raise GrammarError(
                    f"{part!r}: word_runs carries {len(entries)} size(s) for "
                    f"{self.experts} experts")
            sizes = []
            for words, runs in entries:
                if int(words) <= 0 or int(runs) <= 0:
                    raise GrammarError(
                        f"{part!r}: predeclared word/run sizes must be positive, got "
                        f"({words}, {runs})")
                sizes.append((int(words), int(runs)))
            self._sizes[part] = sizes

    def _signature(self, part: str, unit) -> tuple:
        """What one grouped stack needs every expert of a part to share.

        Without predeclared sizes the per-unit extents (word count, run count,
        rate table, tile stride) are part of the shared layout, exactly as
        before #967.  With them, those extents are each expert's own data --
        checked against its declared size at ``put`` -- and the shared layout
        is everything the grouped stack indexes uniformly.
        """
        rep = unit.rep
        if self.family == "e2m1":
            state = ((int(unit.codes.numel()), int(unit.arity)) if part in self._scale_group_ks else
                     (int(unit.codes.numel()), int(unit.scale_plane.numel()), int(unit.arity), int(unit.half)))
        else:
            state = (int(unit.table.numel()), int(unit.scale.numel()),
                     None if part in self._scale_group_ks else unit.scale_group_k)
        shared = (self.family, int(unit.rows), int(unit.cols), int(unit.window_bits),
                  *state, int(rep.n_tiles), str(getattr(rep, "word_layout", "legacy")))
        if self._sizes.get(str(part)):
            return shared
        schedule = tuple((rate, rep.rates.count(rate)) for rate in sorted(set(rep.rates)))
        return shared + (int(rep.words.numel()), int(rep.runs.shape[0]),
                         schedule, int(rep.tile_words))

    def _alloc(self, part: str, unit) -> dict:
        e = self.experts
        rep = unit.rep
        words = rep.words
        runs = rep.runs
        rows, cols, L = int(unit.rows), int(unit.cols), int(unit.window_bits)
        device = words.device
        e2m1 = self.family == "e2m1"
        ks = self._scale_group_ks.get(part)
        mixed = ks is not None and len(set(ks)) > 1
        mx = not e2m1 and unit.mx_scale is not None
        if mixed and mx:
            self._scale_offsets[part] = tuple(accumulate((mx_plane_size(rows, cols, k) for k in ks), initial=0))
        elif mixed:
            for k in set(ks):
                if reason := scale_group_reason(cols, k):
                    raise GrammarError(f"{part} scale_group_k: {reason}")
            self._scale_offsets[part] = scale_plane_offsets(rows, cols, ks)
        sizes = self._sizes.get(part)
        flat = bool(sizes and len(set(sizes)) != 1)
        if flat:
            word_off, run_off = [0], [0]
            for width, count in sizes:
                word_off.append(word_off[-1] + width)
                run_off.append(run_off[-1] + count)
            last_start, max_width = word_off[-2], max(w for w, _ in sizes)
            word_shape, run_shape = (word_off[-1],), (run_off[-1], 4)
        else:
            max_width = words.numel()
            last_start = (e - 1) * max_width
            word_shape, run_shape = (e, max_width), (e, runs.shape[0], 4)
        for field, value in (("word_off", last_start), ("total_words", max_width)):
            if value > torch.iinfo(torch.int32).max:
                raise GrammarError(f"{part} {field} {value} exceeds int32")
        if flat:
            self._offsets[part] = (word_off, run_off)
        self._flat[part] = flat
        slot = {
            "words": torch.empty(word_shape, dtype=torch.int32, device=device),
            "runs": torch.empty(run_shape, dtype=torch.int32, device=device),
            "scale": (torch.zeros(0, dtype=torch.float32, device=device) if e2m1 or mx
                      else torch.empty((e, rows), dtype=torch.float32, device=device)),
            "perm": torch.empty((e, cols), dtype=torch.int32, device=device),
            "init": torch.empty((e, cols), dtype=torch.int32, device=device),
        }
        empty_u8 = torch.zeros(0, dtype=torch.uint8, device=device)
        if self.family == "value":
            slot["table"] = torch.empty((e, unit.table.numel()), dtype=torch.bfloat16, device=device)
            slot["codes"] = empty_u8
            slot["native"] = empty_u8
        elif self.family == "e4m3":
            slot["table"] = torch.zeros(0, dtype=torch.bfloat16, device=device)
            if mx:
                shape = (self._scale_offsets[part][-1],) if mixed else (e, unit.mx_scale.numel())
                slot.update(mx_scale=torch.empty(shape, dtype=torch.uint8, device=device),
                            scale_group_k=ks[0] if mixed else unit.scale_group_k,
                            expert_scale_group_ks=ks if mixed else None)
            slot["codes"] = torch.empty((e, unit.codes_of_state.numel()), dtype=torch.uint8,
                                        device=device)
            slot["native"] = torch.empty((e, unit.native.numel()), dtype=torch.uint8,
                                         device=device)
        else:
            slot["table"] = torch.zeros(0, dtype=torch.bfloat16, device=device)
            slot["codes"] = torch.empty((e, unit.codes.numel()), dtype=torch.uint8, device=device)
            slot["native"] = empty_u8
            shape = (self._scale_offsets[part][-1],) if mixed else (e, unit.scale_plane.numel())
            slot["half"] = ks[0] if mixed else int(unit.half)
            slot["expert_halves"] = ks if mixed else None
            slot["scale_plane"] = torch.empty(shape, dtype=torch.uint8, device=device)
            slot["scale_lut"] = torch.empty((e, 16), dtype=torch.uint8, device=device)
            slot["global_scale"] = torch.empty(e, dtype=torch.float32, device=device)
        slot["tile_words"] = torch.empty(e, dtype=torch.int32, device=device)
        slot["total_words"] = torch.empty(e, dtype=torch.int32, device=device)
        slot["has_init"] = torch.empty(e, dtype=torch.int32, device=device)
        self._slots[part] = slot
        self._layout[part] = self._signature(part, unit)
        self._filled[part] = set()
        self._meta[part] = (rows, cols, L)
        self._word_layout[part] = str(getattr(rep, "word_layout", "legacy"))
        return slot

    def put(self, part: str, expert: int, unit) -> None:
        """Place ``unit`` (a ``WindowGemvUnit``, or a ``WindowLutUnit`` on the
        ``e2m1`` family) in ``expert``'s slot of ``part``."""
        part = str(part)
        expert = int(expert)
        if not 0 <= expert < self.experts:
            raise GrammarError(f"expert {expert} outside the axis of {self.experts}")
        if part in self._slots and expert in self._filled[part]:
            raise GrammarError(f"expert {expert} of {part!r} already placed; a second put "
                               "would overwrite packed weights")
        lut_unit = hasattr(unit, "scale_plane")
        if lut_unit != (self.family == "e2m1"):
            raise GrammarError(
                f"{part!r} expert {expert}: the {self.family} axis takes "
                f"{'a LUT-plane window unit' if self.family == 'e2m1' else 'a window GEMV unit'}, "
                f"got {type(unit).__name__}")
        if not lut_unit:
            if unit.family != self.family:
                raise GrammarError(f"{part} requires a {self.family} unit")
            if any(("mx_scale" in slot) != (unit.mx_scale is not None) for slot in self._slots.values()):
                raise GrammarError("a window axis cannot mix CHANNEL and MX")
        if ks := self._scale_group_ks.get(part):
            k = ks[expert]
            if lut_unit:
                mismatch = (unit.half != k or scale_group_reason(unit.cols, unit.half)
                            or unit.scale_plane.numel() != unit.rows * (unit.cols // k) // 2)
            else:
                mismatch = unit.scale_group_k != k
            if mismatch:
                raise GrammarError(f"{part} expert {expert}: scale plane disagrees with scale_group_k={k}")
        slot = self._slots.get(part) or self._alloc(part, unit)
        rep = unit.rep
        if self._signature(part, unit) != self._layout[part]:
            if self._sizes.get(part):
                raise GrammarError(
                    f"{part!r} expert {expert}: packed layout differs from the first expert's; "
                    "one grouped stack needs one layout per projection")
            raise GrammarError(
                f"{part!r} expert {expert}: the unit's packed layout (word count, run table, "
                "rates) differs from the first expert's, and this part carries no predeclared "
                "per-unit word/run sizes (word_runs) to allocate exact flat storage from. A "
                "mixed per-unit stack declares its sizes (moe_route._mixed_axis_word_runs); "
                "this axis refuses rather than pad to a common size or retain per-unit "
                "weights until finish.")
        sizes = self._sizes.get(part)
        if sizes:
            want = sizes[expert]
            got = (int(rep.words.numel()), int(rep.runs.shape[0]))
            if got != want:
                raise GrammarError(
                    f"{part!r} expert {expert}: the unit packs {got[0]} word(s) in {got[1]} "
                    f"run(s), its declared size is {want[0]} word(s) in {want[1]} run(s) -- "
                    "refusing rather than writing a unit off its predeclared place")
        if self._flat.get(part):
            word_off, run_off = self._offsets[part]
            w0, r0 = word_off[expert], run_off[expert]
            slot["words"][w0:w0 + int(rep.words.numel())] = rep.words.reshape(-1)
            slot["runs"][r0:r0 + int(rep.runs.shape[0])] = rep.runs
        else:
            slot["words"][expert] = rep.words
            slot["runs"][expert] = rep.runs
        offsets = self._scale_offsets.get(part)
        index = slice(offsets[expert], offsets[expert + 1]) if offsets else expert
        if lut_unit:
            slot["scale_plane"][index] = unit.scale_plane.reshape(-1)
            slot["scale_lut"][expert] = unit.scale_lut.reshape(-1).view(torch.uint8)
            slot["global_scale"][expert] = float(unit.global_scale)
        elif unit.mx_scale is not None:
            slot["mx_scale"][index] = unit.mx_scale.reshape(-1)
        else:
            slot["scale"][expert] = unit.scale
        slot["perm"][expert] = rep.perm
        # Both kernels read the start state at the REPACKED column (the fused
        # lane's ``init[p]``, the grouped GEMM's ``init_all[e, kglob]``), as
        # ``prepare_window_gemm``'s ``init_perm`` holds it; the unit keeps it in
        # original order.  On a mixed-rate stack the repack permutes columns,
        # so storing the original order hands every TP row cut's first rows
        # another column's state (tessera#729).
        init = unit.permuted_start_state()
        if init is None:
            slot["init"][expert] = 0
            slot["has_init"][expert] = 0
        else:
            slot["init"][expert] = init.to(torch.int32)
            slot["has_init"][expert] = 1
        if self.family == "value":
            slot["table"][expert] = unit.table.to(torch.bfloat16)
        elif self.family == "e4m3":
            slot["codes"][expert] = unit.codes_of_state
            slot["native"][expert] = unit.native
        else:
            slot["codes"][expert] = unit.codes
        slot["tile_words"][expert] = int(rep.tile_words)
        slot["total_words"][expert] = int(rep.words.numel())
        self._filled[part].add(expert)

    def finish(self) -> dict:
        """The finished SoA per part; no copying, and incomplete slots refuse."""
        out = {}
        for part, slot in self._slots.items():
            missing = [e for e in range(self.experts) if e not in self._filled[part]]
            if missing:
                raise GrammarError(f"{part!r} is missing experts {missing} at finish")
            meta = {
                "rows": self._meta[part][0],
                "cols": self._meta[part][1],
                "window_bits": self._meta[part][2],
                "word_layout": self._word_layout.get(part, "legacy"),
            }
            if self._flat.get(part):
                # The mixed part's offsets are its own declared places: int32
                # word starts (the priced per-unit scalar) and the int64 run
                # bounds the grouped kernel reads per expert.
                word_off, run_off = self._offsets[part]
                out[part] = {
                    **slot, **meta,
                    "word_off": torch.tensor(word_off[:-1], dtype=torch.int32,
                                             device=slot["words"].device),
                    "run_off": torch.tensor(run_off, dtype=torch.int64,
                                            device=slot["runs"].device),
                }
                continue
            word_width = slot["words"].shape[1]
            out[part] = {
                **slot, **meta,
                "word_off": (torch.arange(self.experts, dtype=torch.int32, device=slot["words"].device)
                             * word_width),
                "run_off": torch.cat([
                    torch.zeros(1, dtype=torch.int32, device=slot["runs"].device),
                    torch.cumsum(torch.full((self.experts,), int(slot["runs"].shape[1]),
                                            dtype=torch.int32, device=slot["runs"].device), 0)]),
            }
        self._slots = {}
        self._filled = {}
        return out

    def filled(self) -> int:
        """How many (part, expert) slots have been placed."""
        return sum(len(s) for s in self._filled.values())

    def named_tensors(self):
        """Declare each tensor in the current axis slots by reference."""
        for part, slot in self._slots.items():
            for field, value in slot.items():
                if isinstance(value, torch.Tensor):
                    yield f"{part}.{field}", value

    def resident_bytes(self) -> int:
        """Bytes the allocated slots hold (packed constants only)."""
        return sum(t.numel() * t.element_size()
                   for slot in self._slots.values() for t in slot.values()
                   if isinstance(t, torch.Tensor))


@dataclasses.dataclass(frozen=True)
class PackedWindowMoeBundles:
    """A loader-filled grouped stack: gate/up/down SoA bundles plus the
    adapter they build.  ``resident_bytes`` counts the packed constants."""

    gate: PreparedGroupedWindowGemm
    up: PreparedGroupedWindowGemm
    down: PreparedGroupedWindowGemm
    family: str
    expert_classes: list
    native_library: str | None = None
    target: str | None = None

    def __post_init__(self):
        from .expert_classes import normalize_expert_classes

        object.__setattr__(self, "expert_classes",
            normalize_expert_classes(self.expert_classes, self.experts))

    @property
    def experts(self) -> int:
        return self.down.experts

    @property
    def device(self) -> torch.device:
        return self.down.device

    @property
    def word_layout(self) -> str:
        """The resident word order every bundle shares (see WORD_LAYOUT_*).

        The three bundles must AGREE; a mixed stack refuses here rather than
        letting ``gate`` speak for ``up``/``down``.
        """
        tags = {role: str(getattr(getattr(self, role), "word_layout", "legacy"))
                for role in ("gate", "up", "down")}
        distinct = set(tags.values())
        if len(distinct) != 1:
            raise GrammarError(
                f"the gate/up/down bundles disagree on their resident word layout: {tags}")
        return distinct.pop()

    def resident_bytes(self) -> int:
        from .serving.residency import resident_storage_bytes

        return resident_storage_bytes(self.named_tensors())

    def named_tensors(self):
        """The exact retained grouped kernel tensors, for ownership observers.

        Includes the selected lane's composed lookup tables, run pairs,
        descriptors and counters once :meth:`adapter` has built it. Aliased
        table views are declared by reference; :meth:`resident_bytes` charges
        their backing allocation once.
        """
        for role in ("gate", "up", "down"):
            bundle = getattr(self, role)
            for field in dataclasses.fields(bundle):
                value = getattr(bundle, field.name)
                if isinstance(value, torch.Tensor):
                    yield f"{role}.{field.name}", value
        adapter = self.__dict__.get("_adapter")
        if adapter is not None:
            yield from adapter.named_tables()

    def native_owner(self):
        """Retain native aliases only; caller-held load planes remain untouched."""
        selected = self.adapter()
        if self.gate is selected.gate and self.up is selected.up and self.down is selected.down:
            return self
        owner = dataclasses.replace(self, gate=selected.gate, up=selected.up, down=selected.down)
        object.__setattr__(owner, "_adapter", selected)
        return owner

    def adapter(self):
        """Build the sole class dispatcher once, with no feature switch or substitute."""
        if self.family == "e2m1":
            raise GrammarError(
                "e2m1 bundles require FusedRoutedE2M1MoE.from_bundles with checkpoint "
                "gs13 and gs2; the FP8/BF16 class dispatcher is not a W4A4 substitute")
        if self.gate.mx_scale_all is not None:
            raise GrammarError("the routed WINDOW launcher cannot execute E4M3 MX")
        cached = self.__dict__.get("_adapter")
        if cached is not None:
            return cached
        from .routed_fused import FusedRoutedWindowMoE

        built = FusedRoutedWindowMoE.from_bundles(self.gate, self.up, self.down,
            expert_classes=self.expert_classes, native_library=self.native_library, target=self.target)
        object.__setattr__(self, "_adapter", built)
        return built


def native_window_moe_from_bundles(
    down: PreparedGroupedWindowGemm,
    *,
    gate_up: "PreparedGroupedWindowGemm | None" = None,
    gate: "PreparedGroupedWindowGemm | None" = None,
    up: "PreparedGroupedWindowGemm | None" = None,
    activation: str = "silu",
) -> NativeWindowMoE:
    """The adapter from already-prepared grouped stacks (the loader path).

    ``gate_up`` is the fused ``[2I]`` stack; ``gate``/``up`` are the separate
    spelling.  Families and expert counts must agree; the kernel owns the
    weight contract.
    """
    if activation not in SUPPORTED_ACTIVATIONS:
        raise GrammarError(f"activation {activation!r} is not served")
    if gate_up is not None and (gate is not None or up is not None):
        raise GrammarError("the fused gate_up stack cannot be combined with gate/up stacks")
    if gate_up is None and (gate is None or up is None):
        raise GrammarError("the adapter needs either one fused gate/up stack or both gate and up")
    for name, bundle in (("gate_up", gate_up), ("gate", gate), ("up", up), ("down", down)):
        if bundle is None:
            continue
        if bundle.family != down.family:
            raise GrammarError(f"{name} family {bundle.family!r} differs from down's {down.family!r}")
        if bundle.experts != down.experts:
            raise GrammarError(f"{name} has {bundle.experts} experts, down has {down.experts}")
    if gate_up is not None and gate_up.rows != 2 * down.cols:
        raise GrammarError(
            f"the fused gate/up stack has {gate_up.rows} rows for {down.cols} intermediate columns")
    return NativeWindowMoE(gate_up=gate_up, gate=gate, up=up, down=down, activation=activation)


def prepare_native_window_moe(
    gate: Sequence[WindowGemvUnit],
    down: Sequence[WindowGemvUnit],
    *,
    up: "Sequence[WindowGemvUnit] | None" = None,
    initial_state: "torch.Tensor | None" = None,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 64,
    quantizer: "str | None" = "native",
    activation: str = "silu",
) -> NativeWindowMoE:
    """Prepare both stages once.

    ``gate`` is the fused gate/up stack (``rows == 2 * down.cols``) unless
    ``up`` is given, in which case ``gate`` and ``up`` are separate stacks of
    ``down.cols`` rows each.  The kernel owns the weight-side contract, so
    there is no arithmetic argument.  ``activation`` must be in
    :data:`SUPPORTED_ACTIVATIONS`.
    """
    if activation not in SUPPORTED_ACTIVATIONS:
        raise GrammarError(
            f"activation {activation!r} is not served; supported: {SUPPORTED_ACTIVATIONS}"
        )
    if up is None:
        gate_up = prepare_grouped_window_gemm(
            gate, initial_state=initial_state, block_m=block_m, block_n=block_n,
            block_k=block_k, quantizer=quantizer)
        gate_bundle = up_bundle = None
    else:
        gate_up = None
        gate_bundle = prepare_grouped_window_gemm(
            gate, initial_state=initial_state, block_m=block_m, block_n=block_n,
            block_k=block_k, quantizer=quantizer)
        up_bundle = prepare_grouped_window_gemm(
            up, initial_state=initial_state, block_m=block_m, block_n=block_n,
            block_k=block_k, quantizer=quantizer)
    down_bundle = prepare_grouped_window_gemm(
        down, initial_state=initial_state, block_m=block_m, block_n=block_n,
        block_k=block_k, quantizer=quantizer)
    first = gate_up or gate_bundle
    if first.family != down_bundle.family:
        raise GrammarError(
            f"gate/up family {first.family!r} and down family {down_bundle.family!r} "
            "must agree; a mixed-family MoE has no single weight contract"
        )
    if first.experts != down_bundle.experts:
        raise GrammarError(
            f"gate/up has {first.experts} experts, down has {down_bundle.experts}"
        )
    for bundle in (gate_bundle, up_bundle):
        if bundle is not None and bundle.experts != down_bundle.experts:
            raise GrammarError(
                f"a gate/up stack has {bundle.experts} experts, down has "
                f"{down_bundle.experts}"
            )
    return NativeWindowMoE(gate_up=gate_up, gate=gate_bundle, up=up_bundle,
                           down=down_bundle, activation=activation)
