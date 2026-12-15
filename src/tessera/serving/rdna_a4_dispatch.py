"""RDNA register-direct serving dispatch for W4A4 and W4A16 (E2M1x2 LUT16)."""
from __future__ import annotations

from functools import partial
from math import inf
from typing import List, Optional, Sequence

import torch

from .. import rdna_regdirect_a4
from ..rdna_regdirect_launch import (
    LANE_RDNA_REGDIRECT,
    RDNA_DENSE_A4_PAIR, RDNA_DENSE_A4_BF16_PAIR,
    RDNA_ROUTED_A4_PAIR, RDNA_ROUTED_A4_BF16_PAIR,
)
from . import rdna_target as _target
from .residency import resident_storage_bytes
from .rdna_routing import ResidentRdnaMoE, modular_dtypes, routed_fake, run_routed

__all__ = [
    "PreparedRdnaA4DenseModule",
    "ResidentRdnaA4MoE",
    "_rdna_dense_e2m1",
    "_rdna_dense_e2m1_bf16",
    "_rdna_gather_e2m1",
    "_rdna_routed_e2m1",
    "_rdna_routed_e2m1_bf16",
    "prepare_rdna_a4_dense",
    "prepare_rdna_a4_moe_from_packed",
    "prepare_rdna_a4_moe_from_units",
]

_A4_PLANE_NAMES = (
    "words", "seeds", "kperm", "rate_offsets", "expert_offsets",
    "tables", "scale_plane", "scale_lut", "weight_global", "table_index",
)


def _warm_a4_extensions(device: torch.device, w4a16: bool) -> None:
    probe = torch.empty(1, device=device, dtype=torch.bfloat16)
    if not w4a16:
        from .. import rdna_quant
        rdna_quant._extension(probe)
    rdna_regdirect_a4._extension(probe)


@torch.library.custom_op(RDNA_DENSE_A4_PAIR[0], mutates_args=())
def _rdna_dense_e2m1(
    x: torch.Tensor,
    words: List[torch.Tensor],
    seeds: List[torch.Tensor],
    kperm: List[torch.Tensor],
    rate_offsets: List[torch.Tensor],
    expert_offsets: List[torch.Tensor],
    tables: List[torch.Tensor],
    scale_plane: List[torch.Tensor],
    scale_lut: List[torch.Tensor],
    weight_global: List[torch.Tensor],
    role_rows: List[int],
    window_bits: List[int],
    input_global: float,
) -> torch.Tensor:
    return _dense_roles(x, (words, seeds, kperm, rate_offsets, expert_offsets, tables, scale_plane, scale_lut,
                            weight_global), role_rows, window_bits, input_global)


@torch.library.custom_op(RDNA_DENSE_A4_BF16_PAIR[0], mutates_args=())
def _rdna_dense_e2m1_bf16(
    x: torch.Tensor, words: List[torch.Tensor], seeds: List[torch.Tensor], kperm: List[torch.Tensor],
    rate_offsets: List[torch.Tensor], expert_offsets: List[torch.Tensor], tables: List[torch.Tensor],
    scale_plane: List[torch.Tensor], scale_lut: List[torch.Tensor], weight_global: List[torch.Tensor],
    role_rows: List[int], window_bits: List[int],
) -> torch.Tensor:
    return _dense_roles(x, (words, seeds, kperm, rate_offsets, expert_offsets, tables, scale_plane, scale_lut,
                            weight_global), role_rows, window_bits, None)


def _dense_roles(x, planes, role_rows, window_bits, input_global):
    from ..rdna_fragment_wire_a4 import A4Fragment

    words, seeds = planes[:2]

    total = int(sum(role_rows))
    cols = 16 * int(seeds[0].shape[3])
    if x.ndim != 2 or int(x.shape[1]) != cols or x.dtype != torch.bfloat16 or x.device != words[0].device:
        raise ValueError(
            f"RDNA E2M1 dense expects BF16 [M, {cols}] on {words[0].device}, "
            f"got {x.dtype} {tuple(x.shape)} on {x.device}"
        )
    fragments = (A4Fragment(*parts) for parts in zip(*planes, role_rows, window_bits, strict=True))
    if int(x.shape[0]) == 0:
        for frag in fragments:
            rdna_regdirect_a4._wire(frag)
        return torch.empty((0, total), dtype=torch.bfloat16, device=x.device)
    if input_global is None:
        project = partial(rdna_regdirect_a4.dense_bf16, x=x.contiguous())
    else:
        from .. import rdna_quant
        ac, asc = rdna_quant.e2m1_group16_ue4m3_static(x.contiguous(), float(input_global))
        project = partial(rdna_regdirect_a4.dense, a_codes=ac, a_scales=asc, input_global=float(input_global))
    # One role returns its own output. Several roles write their columns of one output: no concatenation.
    out = None if len(role_rows) == 1 else torch.empty((x.shape[0], total), dtype=torch.bfloat16, device=x.device)
    col = 0
    for frag in fragments:
        part = project(frag, out=None if out is None else out[:, col:col + frag.rows])
        col += frag.rows
    return part if out is None else out


@_rdna_dense_e2m1_bf16.register_fake
@_rdna_dense_e2m1.register_fake
def _rdna_dense_e2m1_fake(
    x, words, seeds, kperm, rate_offsets, expert_offsets, tables, scale_plane, scale_lut, weight_global,
    role_rows, window_bits, input_global=None,
):
    return torch.empty((x.shape[0], int(sum(role_rows))), dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op("tessera::rdna_regdirect_gather_e2m1", mutates_args=())
def _rdna_gather_e2m1(
    ids: torch.Tensor,
    words: torch.Tensor,
    seeds: torch.Tensor,
    kperm: torch.Tensor,
    rate_offsets: torch.Tensor,
    expert_offsets: torch.Tensor,
    tables: torch.Tensor,
    scale_plane: torch.Tensor,
    scale_lut: torch.Tensor,
    weight_global: torch.Tensor,
    rows: int,
    window_bits: int,
) -> torch.Tensor:
    from ..rdna_fragment_wire_a4 import A4Fragment
    from ..rdna_regdirect_a4 import gather

    return gather(ids, A4Fragment(words, seeds, kperm, rate_offsets, expert_offsets, tables, scale_plane,
                                  scale_lut, weight_global, int(rows), int(window_bits)))


@_rdna_gather_e2m1.register_fake
def _rdna_gather_e2m1_fake(ids, words, seeds, kperm, rate_offsets, expert_offsets, tables, scale_plane, scale_lut,
                           weight_global, rows, window_bits):
    from ..rdna_fragment_wire_a4 import scale_shift
    from ..vocab_gather import validate_a4_gather_metadata

    _, groups = validate_a4_gather_metadata(
        ids, words, seeds, kperm, rate_offsets, expert_offsets, tables, scale_plane, scale_lut, weight_global,
        rows, window_bits, scale_shift=scale_shift,
    )
    return ids.new_empty((*ids.shape, 16 * groups), dtype=torch.bfloat16)


@torch.library.custom_op(RDNA_ROUTED_A4_PAIR[0], mutates_args=())
def _rdna_routed_e2m1(
    x: torch.Tensor, expert_ids: Optional[torch.Tensor], routing_weights: Optional[torch.Tensor],
    shared: Optional[torch.Tensor], w13_planes: List[torch.Tensor], w2_planes: List[torch.Tensor],
    inter: int, hidden: int, w13_window_bits: int, w2_window_bits: int,
    gs13: float, gs2: float, input_weight: bool, swiglu_limit: float,
    router_logits: Optional[torch.Tensor] = None, top_k: int = 0, scoring_func: str = "sigmoid",
    renormalize: bool = True, routed_scaling_factor: float = 1.0, bias: Optional[torch.Tensor] = None,
    expert_inverse: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return run_routed(rdna_regdirect_a4, _project_e2m1, x, expert_ids, routing_weights, shared, w13_planes, w2_planes,
                      inter, hidden, w13_window_bits, w2_window_bits, (gs13, gs2), input_weight, swiglu_limit,
                      router_logits, top_k, scoring_func, renormalize, routed_scaling_factor, bias, expert_inverse,
                      modular_dtypes("e2m1"), weighted_down=True)


@_rdna_routed_e2m1.register_fake
def _rdna_routed_e2m1_fake(x, expert_ids, routing_weights, shared, w13_planes, w2_planes, inter, hidden,
                           w13_window_bits, w2_window_bits, gs13, gs2, input_weight, swiglu_limit,
                           router_logits=None, top_k=0, scoring_func="sigmoid", renormalize=True,
                           routed_scaling_factor=1.0, bias=None, expert_inverse=None):
    return routed_fake(x, expert_ids, routing_weights, shared, w13_planes, w2_planes, inter, hidden,
                       w13_window_bits, w2_window_bits, input_weight, swiglu_limit, router_logits,
                       top_k, scoring_func, renormalize, routed_scaling_factor, bias, expert_inverse,
                       dtypes=modular_dtypes("e2m1"))


@torch.library.custom_op(RDNA_ROUTED_A4_BF16_PAIR[0], mutates_args=())
def _rdna_routed_e2m1_bf16(
    x: torch.Tensor, expert_ids: Optional[torch.Tensor], routing_weights: Optional[torch.Tensor],
    shared: Optional[torch.Tensor], w13_planes: List[torch.Tensor], w2_planes: List[torch.Tensor],
    inter: int, hidden: int, w13_window_bits: int, w2_window_bits: int,
    input_weight: bool, swiglu_limit: float,
    router_logits: Optional[torch.Tensor] = None, top_k: int = 0, scoring_func: str = "sigmoid",
    renormalize: bool = True, routed_scaling_factor: float = 1.0, bias: Optional[torch.Tensor] = None,
    expert_inverse: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return run_routed(rdna_regdirect_a4, _project_e2m1_bf16, x, expert_ids, routing_weights, shared,
                      w13_planes, w2_planes, inter, hidden, w13_window_bits, w2_window_bits, (),
                      input_weight, swiglu_limit, router_logits, top_k, scoring_func, renormalize,
                      routed_scaling_factor, bias, expert_inverse, weighted_down=True)


_rdna_routed_e2m1_bf16.register_fake(routed_fake)


def _project_e2m1_bf16(x_in, rt, shared, w13_planes, w2_planes, inter, hidden,
                       w13_window_bits, w2_window_bits, input_weight, swiglu_limit):
    from ..rdna_fragment_wire_a4 import A4Fragment

    w13 = A4Fragment.from_planes(w13_planes, inter, w13_window_bits)
    w2 = A4Fragment.from_planes(w2_planes, hidden, w2_window_bits)
    h = rdna_regdirect_a4.routed_gate_up_bf16(w13, x_in, rt, limit=None if swiglu_limit == inf else swiglu_limit)
    return rdna_regdirect_a4.routed_down_sum_bf16(w2, h, rt, shared=shared)


def _project_e2m1(x_in, rt, shared, w13_planes, w2_planes, inter, hidden,
                  w13_window_bits, w2_window_bits, gs13, gs2, input_weight, swiglu_limit):
    from .. import rdna_quant
    from ..rdna_fragment_wire_a4 import A4Fragment

    w13 = A4Fragment.from_planes(w13_planes, inter, w13_window_bits)
    w2 = A4Fragment.from_planes(w2_planes, hidden, w2_window_bits)
    ac, asc = rdna_quant.e2m1_group16_ue4m3_static(x_in, float(gs13))
    lim = None if float(swiglu_limit) == inf else float(swiglu_limit)
    hc, hsc = rdna_regdirect_a4.routed_gate_up_quant(
        w13, ac, asc, rt, input_global=float(gs13), output_global=float(gs2), limit=lim,
    )
    return rdna_regdirect_a4.routed_down_sum(w2, hc, hsc, rt, input_global=float(gs2), shared=shared)


class PreparedRdnaA4DenseModule:
    """Resident E2M1 dense module packed into Wave32 RDNA A4 fragment planes."""

    __slots__ = (
        "__role_names", "__stacks", "__role_rows", "__window_bits",
        "__rows", "__columns", "__device", "__input_global", "__launch_pair",
    )

    def __init__(
        self,
        role_names: Sequence[str],
        stacks: Sequence,
        *,
        role_rows: Sequence[int],
        window_bits: Sequence[int],
        columns: int,
        device: torch.device,
        input_global: float | None = None,
        w4a16: bool = False,
    ):
        self.__role_names = tuple(str(name) for name in role_names)
        if len(stacks) == 1:
            from ..rdna_fragment_wire_a4 import A4Fragment
            s = stacks[0]
            if isinstance(s, A4Fragment):
                # Isolate private, non-inference, version-tracked index planes for the owner's lifetime,
                # and validate the final owned planes so the first apply() inside HIP graph capture
                # performs zero .tolist() host syncs.
                with torch.inference_mode(False), torch.no_grad():
                    owned = A4Fragment(
                        s.words, s.seeds, s.kperm.clone(), s.rate_offsets.clone(),
                        s.expert_offsets.clone(), s.tables, s.scale_plane, s.scale_lut,
                        s.weight_global, s.rows, s.window_bits,
                        None if s.table_index is None else s.table_index.clone(),
                    )
                    rdna_regdirect_a4._wire(owned)
                self.__stacks = (owned,)
            else:
                self.__stacks = tuple(stacks)
        else:
            self.__stacks = tuple(stacks)
        self.__role_rows = tuple(int(r) for r in role_rows)
        self.__window_bits = tuple(int(w) for w in window_bits)
        self.__rows = sum(self.__role_rows)
        self.__columns = int(columns)
        self.__device = torch.device(device)
        self.__input_global = None if w4a16 else float(input_global)
        self.__launch_pair = _target.rdna_launch_pair("e2m1", structure="dense", w4a16=w4a16)

    @property
    def rows(self) -> int:
        return self.__rows

    @property
    def columns(self) -> int:
        return self.__columns

    @property
    def device(self) -> torch.device:
        return self.__device

    @property
    def family(self) -> str:
        return "e2m1"

    @property
    def lane(self) -> str:
        return LANE_RDNA_REGDIRECT

    @property
    def lane_reason(self) -> None:
        return None

    @property
    def symbol(self) -> str:
        return self.__launch_pair[0]

    @property
    def decoder(self) -> str:
        return self.__launch_pair[1]

    @property
    def launch_pair(self) -> tuple[str, str]:
        return self.__launch_pair

    @property
    def decoded(self) -> None:
        return None

    @property
    def role_names(self) -> tuple[str, ...]:
        return self.__role_names

    def launch_pair_for(self, m: int) -> tuple[str, str]:
        del m
        return self.__launch_pair

    def apply(self, x: torch.Tensor, a_scale: Optional[torch.Tensor] = None) -> torch.Tensor:
        if a_scale is not None:
            raise ValueError("RDNA e2m1 dense dispatch does not accept a_scale")
        planes = tuple([getattr(s, name) for s in self.__stacks] for name in _A4_PLANE_NAMES[:9])
        args = (x, *planes, list(self.__role_rows), list(self.__window_bits))
        if self.__input_global is None:
            return _rdna_dense_e2m1_bf16(*args)
        return _rdna_dense_e2m1(*args, self.__input_global)

    def gather(self, ids: torch.Tensor) -> torch.Tensor:
        """Return BF16 rows ``ids`` of a one-role vocabulary from the planes that ``apply`` reads."""
        if len(self.__stacks) != 1:
            raise ValueError(f"RDNA gather needs a one-role module, got roles {self.__role_names}")
        return _rdna_gather_e2m1(ids, *self.__stacks[0].planes()[:9], self.__rows, self.__window_bits[0])

    def named_tensors(self):
        for index, stack in enumerate(self.__stacks):
            for name, tensor in zip(_A4_PLANE_NAMES, stack.planes()):
                yield f"roles.{index}.{name}", tensor

    def packed_bytes(self) -> int:
        return resident_storage_bytes(self.named_tensors())

    def fingerprints(self):
        return tuple((t.data_ptr(), t._version, tuple(t.shape), t.dtype) for _, t in self.named_tensors())


def prepare_rdna_a4_dense(
    role_units: Sequence[tuple[str, object]],
    *,
    device="cuda",
    input_global: float | None = None,
    w4a16: bool = False,
    context: str = "RDNA dense E2M1",
    warm=None,
) -> PreparedRdnaA4DenseModule:
    """Pack compact per-role LUT units into a resident RDNA E2M1 dense module."""

    dev = _target.canonical_device(device)
    _target.require_rdna_device(dev, context)
    gs = None if w4a16 else _target.require_positive_global(input_global, f"{context}: input_global")
    if not role_units:
        raise ValueError(f"{context}: at least one role is required")

    names, role_rows, wbits = [], [], []
    columns = None
    for name, unit in role_units:
        reason = _target.rdna_unit_refusal(unit, family="e2m1")
        if reason is not None:
            raise ValueError(f"{context}: role {name!r}: {reason}")
        if columns is None:
            columns = int(unit.cols)
        elif int(unit.cols) != columns:
            raise ValueError(f"{context}: role {name!r} has {unit.cols} columns, expected {columns}")
        names.append(str(name))
        role_rows.append(int(unit.rows))
        wbits.append(int(unit.window_bits))

    if warm is None:
        _warm_a4_extensions(dev, w4a16)
    else:
        warm(dev)
    stacks = [rdna_regdirect_a4.repack_a4_unit(unit, device=dev) for _name, unit in role_units]
    if len(stacks) > 1:
        for frag in stacks:
            rdna_regdirect_a4._wire(frag)
    return PreparedRdnaA4DenseModule(
        names, stacks, role_rows=role_rows, window_bits=wbits,
        columns=columns, device=dev, input_global=gs, w4a16=w4a16,
    )


class ResidentRdnaA4MoE(ResidentRdnaMoE):
    """Resident routed MoE owner over Wave32 RDNA A4 fragment planes."""

    def __init__(
        self,
        w13,
        w2,
        *,
        device: torch.device,
        experts: int,
        hidden: int,
        inter: int,
        w13_window_bits: int,
        w2_window_bits: int,
        gs13: float | None = None,
        gs2: float | None = None,
        w4a16: bool = False,
    ):
        self.w13 = w13
        self.w2 = w2
        self.family = "e2m1"
        self.device = torch.device(device)
        self.experts = int(experts)
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.w13_window_bits = int(w13_window_bits)
        self.w2_window_bits = int(w2_window_bits)
        self.two_term = False
        self.w4a16 = w4a16
        self.gs13 = None if w4a16 else float(gs13)
        self.gs2 = None if w4a16 else float(gs2)
        self.launch_pair = _target.rdna_launch_pair("e2m1", structure="routed_moe", w4a16=w4a16)
        self.PROFILER_LABEL = self.launch_pair[0]

    def named_tensors(self):
        for prefix, frag in (("w13", self.w13), ("w2", self.w2)):
            for name, tensor in zip(_A4_PLANE_NAMES, frag.planes()):
                yield f"{prefix}.{name}", tensor

    def resident_bytes(self) -> int:
        return resident_storage_bytes(self.named_tensors())

    @property
    def _input_globals(self):
        return () if self.w4a16 else (self.gs13, self.gs2)

    def _planes(self):
        return list(self.w13.planes()), list(self.w2.planes())


def prepare_rdna_a4_moe_from_units(
    gate_units: Sequence,
    up_units: Sequence,
    down_units: Sequence,
    *,
    device="cuda",
    gs13: float | None = None,
    gs2: float | None = None,
    w4a16: bool = False,
    context: str = "RDNA routed E2M1 MoE",
    warm=None,
) -> ResidentRdnaA4MoE:
    """Pack per-expert gate/up/down LUT units into a resident RDNA E2M1 MoE owner."""

    dev = _target.canonical_device(device)
    _target.require_rdna_device(dev, context)
    gs13_val = None if w4a16 else _target.require_positive_global(gs13, f"{context}: gs13")
    gs2_val = None if w4a16 else _target.require_positive_global(gs2, f"{context}: gs2")
    experts = len(gate_units)
    if experts == 0 or len(up_units) != experts or len(down_units) != experts:
        raise ValueError(f"{context}: gate, up and down must carry one positive count of experts")

    inter = int(gate_units[0].rows)
    hidden = int(gate_units[0].cols)
    w13_wb = int(gate_units[0].window_bits)
    w2_wb = int(down_units[0].window_bits)
    for e, (g, u, d) in enumerate(zip(gate_units, up_units, down_units)):
        for role_name, unit, exp_r, exp_c, exp_wb in (
            ("gate_proj", g, inter, hidden, w13_wb),
            ("up_proj", u, inter, hidden, w13_wb),
            ("down_proj", d, hidden, inter, w2_wb),
        ):
            reason = _target.rdna_unit_refusal(unit, family="e2m1")
            if reason is not None:
                raise ValueError(f"{context} expert {e} {role_name}: {reason}")
            expected_half = down_units[0].half if role_name == "down_proj" else gate_units[0].half
            if unit.half != expected_half:
                raise ValueError(f"{context} expert {e} {role_name}: RDNA requires scale_group_k={expected_half}")
            if (int(unit.rows), int(unit.cols), int(unit.window_bits)) != (exp_r, exp_c, exp_wb):
                raise ValueError(
                    f"{context} expert {e} {role_name}: shape/window {(unit.rows, unit.cols, unit.window_bits)} "
                    f"disagrees with {(exp_r, exp_c, exp_wb)}"
                )
        if tuple(g.rep.rates) != tuple(u.rep.rates):
            raise ValueError(f"{context} expert {e}: gate_proj and up_proj must share one rate schedule")

    if warm is None:
        _warm_a4_extensions(dev, w4a16)
    else:
        warm(dev)
    w13, w2 = _target.pack_routed_stacks(gate_units, up_units, down_units, table=lambda unit: unit.codes,
                                         repack=partial(rdna_regdirect_a4.repack_a4_stack, device=dev))
    rdna_regdirect_a4._wire(w13)
    rdna_regdirect_a4._wire(w2)
    return ResidentRdnaA4MoE(
        w13, w2, device=dev, experts=experts,
        hidden=hidden, inter=inter, w13_window_bits=w13_wb, w2_window_bits=w2_wb,
        gs13=gs13_val, gs2=gs2_val, w4a16=w4a16,
    )


def prepare_rdna_a4_moe_from_packed(
    bundles,
    *,
    gs13: float | None = None,
    gs2: float | None = None,
    w4a16: bool = False,
    context: str = "RDNA routed E2M1 MoE",
    warm=None,
) -> ResidentRdnaA4MoE:
    """Convert E2M1 ``PackedWindowMoeBundles`` into a resident RDNA E2M1 MoE owner."""
    device = bundles.device
    _target.require_rdna_device(device, context)
    gate_units = _target.units_from_grouped_bundle(bundles.gate, f"{context} gate")
    up_units = _target.units_from_grouped_bundle(bundles.up, f"{context} up")
    down_units = _target.units_from_grouped_bundle(bundles.down, f"{context} down")
    return prepare_rdna_a4_moe_from_units(
        gate_units, up_units, down_units,
        device=device, gs13=gs13, gs2=gs2, w4a16=w4a16, context=context, warm=warm,
    )
