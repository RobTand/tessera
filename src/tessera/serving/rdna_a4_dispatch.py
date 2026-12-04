"""RDNA register-direct serving dispatch for W4A4 (E2M1x2 LUT16)."""
from __future__ import annotations

from math import inf
from typing import List, Optional, Sequence

import torch

from ..errors import GrammarError
from ..rdna_regdirect_launch import (
    LANE_RDNA_REGDIRECT,
    RDNA_DENSE_A4_PAIR,
    RDNA_ROUTED_A4_PAIR,
)
from . import rdna_target as _target
from .residency import resident_storage_bytes

__all__ = [
    "PreparedRdnaA4DenseModule",
    "ResidentRdnaA4MoE",
    "_rdna_dense_e2m1",
    "_rdna_routed_e2m1",
    "prepare_rdna_a4_dense",
    "prepare_rdna_a4_moe_from_packed",
    "prepare_rdna_a4_moe_from_units",
]

_A4_PLANE_NAMES = (
    "words", "seeds", "kperm", "rate_offsets", "expert_offsets",
    "tables", "scale_plane", "scale_lut", "weight_global",
)


def _warm_a4_extensions(device: torch.device) -> None:
    from .. import rdna_quant, rdna_regdirect_a4

    probe = torch.empty(1, device=device, dtype=torch.bfloat16)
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
    from .. import rdna_quant, rdna_regdirect_a4
    from ..rdna_fragment_wire_a4 import A4Fragment

    total = int(sum(role_rows))
    if int(x.shape[0]) == 0:
        return torch.empty((0, total), dtype=torch.bfloat16, device=x.device)
    ac, asc = rdna_quant.e2m1_group16_ue4m3_static(x.contiguous(), float(input_global))
    parts = []
    for i, rows in enumerate(role_rows):
        frag = A4Fragment(
            words[i], seeds[i], kperm[i], rate_offsets[i], expert_offsets[i],
            tables[i], scale_plane[i], scale_lut[i], weight_global[i],
            int(rows), int(window_bits[i]),
        )
        parts.append(rdna_regdirect_a4.dense(frag, ac, asc, input_global=float(input_global)))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


@_rdna_dense_e2m1.register_fake
def _rdna_dense_e2m1_fake(
    x, words, seeds, kperm, rate_offsets, expert_offsets, tables, scale_plane, scale_lut, weight_global,
    role_rows, window_bits, input_global,
):
    return torch.empty((x.shape[0], int(sum(role_rows))), dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op(RDNA_ROUTED_A4_PAIR[0], mutates_args=())
def _rdna_routed_e2m1(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    routing_weights: torch.Tensor,
    shared: Optional[torch.Tensor],
    w13_planes: List[torch.Tensor],
    w2_planes: List[torch.Tensor],
    inter: int,
    hidden: int,
    w13_window_bits: int,
    w2_window_bits: int,
    gs13: float,
    gs2: float,
    input_weight: bool,
    swiglu_limit: float,
) -> torch.Tensor:
    from .. import rdna_quant, rdna_regdirect_a4
    from ..rdna_fragment_wire_a4 import A4Fragment

    if int(x.shape[0]) == 0:
        return torch.empty((0, int(hidden)), dtype=torch.bfloat16, device=x.device)
    if input_weight and int(expert_ids.shape[1]) != 1:
        raise GrammarError("apply_router_weight_on_input requires top_k == 1")
    w13 = A4Fragment(*w13_planes, int(inter), int(w13_window_bits))
    w2 = A4Fragment(*w2_planes, int(hidden), int(w2_window_bits))
    experts = int(w13.seeds.shape[0])
    rw = routing_weights.to(torch.float32).contiguous()
    x_in = (x * rw.reshape(-1, 1).to(x.dtype)).contiguous() if input_weight else x.contiguous()
    rw_eff = torch.ones_like(rw) if input_weight else rw
    rt = rdna_regdirect_a4.route(expert_ids, rw_eff, experts)
    ac, asc = rdna_quant.e2m1_group16_ue4m3_static(x_in, float(gs13))
    lim = None if float(swiglu_limit) == inf else float(swiglu_limit)
    if int(inter) % 16 == 0:
        hc, hsc = rdna_regdirect_a4.routed_gate_up_quant(
            w13, ac, asc, rt, input_global=float(gs13), output_global=float(gs2), limit=lim,
        )
    else:
        h = rdna_regdirect_a4.routed_gate_up(w13, ac, asc, rt, input_global=float(gs13), limit=lim)
        hc, hsc = rdna_quant.e2m1_group16_ue4m3_static(h, float(gs2))
    return rdna_regdirect_a4.routed_down_sum(w2, hc, hsc, rt, input_global=float(gs2), shared=shared)


@_rdna_routed_e2m1.register_fake
def _rdna_routed_e2m1_fake(
    x, expert_ids, routing_weights, shared, w13_planes, w2_planes,
    inter, hidden, w13_window_bits, w2_window_bits, gs13, gs2, input_weight, swiglu_limit,
):
    return torch.empty((x.shape[0], int(hidden)), dtype=torch.bfloat16, device=x.device)


class PreparedRdnaA4DenseModule:
    """Resident W4A4 dense module packed into Wave32 RDNA A4 fragment planes."""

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
        input_global: float,
    ):
        self.__role_names = tuple(str(name) for name in role_names)
        self.__stacks = tuple(stacks)
        self.__role_rows = tuple(int(r) for r in role_rows)
        self.__window_bits = tuple(int(w) for w in window_bits)
        self.__rows = sum(self.__role_rows)
        self.__columns = int(columns)
        self.__device = torch.device(device)
        self.__input_global = float(input_global)
        self.__launch_pair = _target.rdna_launch_pair("e2m1", structure="dense")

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
            raise ValueError("RDNA e2m1 dense dispatch quantizes BF16 x internally and does not accept a_scale")
        planes = tuple([getattr(s, name) for s in self.__stacks] for name in _A4_PLANE_NAMES)
        return _rdna_dense_e2m1(
            x, *planes, list(self.__role_rows), list(self.__window_bits), float(self.__input_global),
        )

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
    context: str = "RDNA dense W4A4",
    warm=None,
) -> PreparedRdnaA4DenseModule:
    """Pack compact per-role LUT units into a resident RDNA W4A4 dense module."""
    from .. import rdna_regdirect_a4

    dev = torch.device("cuda" if device is None else device)
    _target.require_rdna_device(dev, context)
    gs = _target.require_positive_global(input_global, f"{context}: input_global")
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

    (_warm_a4_extensions if warm is None else warm)(dev)
    stacks = []
    for _name, unit in role_units:
        frag = rdna_regdirect_a4.repack_a4_unit(unit, device=dev)
        rdna_regdirect_a4._wire(frag)
        stacks.append(frag)
    return PreparedRdnaA4DenseModule(
        names, stacks, role_rows=role_rows, window_bits=wbits,
        columns=columns, device=dev, input_global=gs,
    )


class ResidentRdnaA4MoE:
    """Resident routed MoE owner over Wave32 RDNA A4 fragment planes."""

    supports_shared_fold = False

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
        gs13: float,
        gs2: float,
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
        self.gs13 = float(gs13)
        self.gs2 = float(gs2)
        self.launch_pair = _target.rdna_launch_pair("e2m1", structure="routed_moe")
        self.PROFILER_LABEL = self.launch_pair[0]

    def named_tensors(self):
        for prefix, frag in (("w13", self.w13), ("w2", self.w2)):
            for name, tensor in zip(_A4_PLANE_NAMES, frag.planes()):
                yield f"{prefix}.{name}", tensor

    def resident_bytes(self) -> int:
        return resident_storage_bytes(self.named_tensors())

    def __call__(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        routing_weights: torch.Tensor,
        *,
        shared: Optional[torch.Tensor] = None,
        apply_router_weight_on_input: bool = False,
        swiglu_limit: float | None = None,
    ) -> torch.Tensor:
        from ..moe_activation import checked_swiglu_limit

        if x.ndim != 2 or int(x.shape[1]) != self.hidden:
            raise ValueError(f"RDNA MoE input must be [tokens, {self.hidden}], got {tuple(x.shape)}")
        if (expert_ids.ndim != 2 or tuple(routing_weights.shape) != tuple(expert_ids.shape)
                or int(expert_ids.shape[0]) != int(x.shape[0])):
            raise ValueError("expert_ids and routing_weights must share [tokens, top_k]")
        if apply_router_weight_on_input and int(expert_ids.shape[1]) != 1:
            raise ValueError("apply_router_weight_on_input requires top_k == 1")
        limit = checked_swiglu_limit(None if swiglu_limit == inf else swiglu_limit)
        lim = inf if limit is None else float(limit)
        if int(x.shape[0]) == 0:
            return torch.empty((0, self.hidden), dtype=torch.bfloat16, device=x.device)
        sh = None if shared is None else shared.contiguous()
        return _rdna_routed_e2m1(
            x.contiguous(), expert_ids, routing_weights, sh,
            list(self.w13.planes()), list(self.w2.planes()),
            self.inter, self.hidden, self.w13_window_bits, self.w2_window_bits,
            float(self.gs13), float(self.gs2), bool(apply_router_weight_on_input), lim,
        )


def prepare_rdna_a4_moe_from_units(
    gate_units: Sequence,
    up_units: Sequence,
    down_units: Sequence,
    *,
    device="cuda",
    gs13: float | None = None,
    gs2: float | None = None,
    context: str = "RDNA routed W4A4 MoE",
    warm=None,
) -> ResidentRdnaA4MoE:
    """Pack per-expert gate/up/down LUT units into a resident RDNA W4A4 MoE owner."""
    from .. import rdna_regdirect_a4

    dev = torch.device("cuda" if device is None else device)
    _target.require_rdna_device(dev, context)
    gs13_val = _target.require_positive_global(gs13, f"{context}: gs13")
    gs2_val = _target.require_positive_global(gs2, f"{context}: gs2")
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
            if (int(unit.rows), int(unit.cols), int(unit.window_bits)) != (exp_r, exp_c, exp_wb):
                raise ValueError(
                    f"{context} expert {e} {role_name}: shape/window {(unit.rows, unit.cols, unit.window_bits)} "
                    f"disagrees with {(exp_r, exp_c, exp_wb)}"
                )
        if tuple(g.rep.rates) != tuple(u.rep.rates):
            raise ValueError(f"{context} expert {e}: gate_proj and up_proj must share one rate schedule")

    (_warm_a4_extensions if warm is None else warm)(dev)
    w13 = rdna_regdirect_a4.repack_a4_stack(list(zip(gate_units, up_units)), device=dev)
    w2 = rdna_regdirect_a4.repack_a4_stack([(u,) for u in down_units], device=dev)
    rdna_regdirect_a4._wire(w13)
    rdna_regdirect_a4._wire(w2)
    return ResidentRdnaA4MoE(
        w13, w2, device=dev, experts=experts,
        hidden=hidden, inter=inter, w13_window_bits=w13_wb, w2_window_bits=w2_wb,
        gs13=gs13_val, gs2=gs2_val,
    )


def prepare_rdna_a4_moe_from_packed(
    bundles,
    *,
    gs13: float | None = None,
    gs2: float | None = None,
    context: str = "RDNA routed W4A4 MoE",
    warm=None,
) -> ResidentRdnaA4MoE:
    """Convert E2M1 ``PackedWindowMoeBundles`` into a resident RDNA W4A4 MoE owner."""
    device = bundles.device
    _target.require_rdna_device(device, context)
    gate_units = _target.units_from_grouped_bundle(bundles.gate, f"{context} gate")
    up_units = _target.units_from_grouped_bundle(bundles.up, f"{context} up")
    down_units = _target.units_from_grouped_bundle(bundles.down, f"{context} down")
    return prepare_rdna_a4_moe_from_units(
        gate_units, up_units, down_units,
        device=device, gs13=gs13, gs2=gs2, context=context, warm=warm,
    )
