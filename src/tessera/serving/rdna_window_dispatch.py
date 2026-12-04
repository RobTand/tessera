"""RDNA register-direct serving dispatch for W4A16 (BF16) and W4A8 (FP8 T1/T2)."""
from __future__ import annotations

from math import inf
from typing import List, Optional, Sequence

import torch

from ..errors import GrammarError
from ..rdna_regdirect_launch import (
    LANE_RDNA_REGDIRECT,
    RDNA_DENSE_BF16_PAIR,
    RDNA_DENSE_FP8_PAIR,
    RDNA_DENSE_FP8_T2_PAIR,
    RDNA_ROUTED_BF16_PAIR,
    RDNA_ROUTED_FP8_PAIR,
    RDNA_ROUTED_FP8_T2_PAIR,
)
from . import rdna_target as _target
from .residency import resident_storage_bytes

__all__ = [
    "PreparedRdnaWindowDenseModule",
    "ResidentRdnaWindowMoE",
    "_rdna_dense_bf16",
    "_rdna_dense_e4m3",
    "_rdna_dense_e4m3_t2",
    "_rdna_routed_bf16",
    "_rdna_routed_e4m3",
    "_rdna_routed_e4m3_t2",
    "prepare_rdna_window_dense",
    "prepare_rdna_window_moe_from_packed",
    "prepare_rdna_window_moe_from_units",
]


def _warm_window_extensions(device: torch.device, family: str) -> None:
    from .. import rdna_quant, rdna_regdirect, rdna_regdirect_bf16

    probe = torch.empty(1, device=device, dtype=torch.bfloat16)
    if family == "value":
        rdna_regdirect_bf16._extension(probe)
    elif family == "e4m3":
        rdna_quant._extension(probe)
        rdna_regdirect._extension(probe)
    else:
        raise ValueError(f"unsupported RDNA window family {family!r}")


@torch.library.custom_op(RDNA_DENSE_BF16_PAIR[0], mutates_args=())
def _rdna_dense_bf16(
    x: torch.Tensor,
    words: List[torch.Tensor],
    seeds: List[torch.Tensor],
    kperm: List[torch.Tensor],
    rate_offsets: List[torch.Tensor],
    expert_offsets: List[torch.Tensor],
    tables: List[torch.Tensor],
    scales: List[torch.Tensor],
    role_rows: List[int],
    window_bits: List[int],
) -> torch.Tensor:
    from ..rdna_fragment_wire import RDNAFragmentWire
    from ..rdna_regdirect_bf16 import BF16Stack, dense

    total = int(sum(role_rows))
    if int(x.shape[0]) == 0:
        return torch.empty((0, total), dtype=torch.bfloat16, device=x.device)
    xc = x.contiguous()
    parts = []
    for i, rows in enumerate(role_rows):
        wire = RDNAFragmentWire(
            words[i], seeds[i], kperm[i], rate_offsets[i], expert_offsets[i],
            int(rows), int(window_bits[i]),
        )
        parts.append(dense(xc, BF16Stack(wire, tables[i], scales[i])))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


@_rdna_dense_bf16.register_fake
def _rdna_dense_bf16_fake(
    x, words, seeds, kperm, rate_offsets, expert_offsets, tables, scales, role_rows, window_bits,
):
    return torch.empty((x.shape[0], int(sum(role_rows))), dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op(RDNA_DENSE_FP8_PAIR[0], mutates_args=())
def _rdna_dense_e4m3(
    x: torch.Tensor,
    a_scale: Optional[torch.Tensor],
    words: List[torch.Tensor],
    seeds: List[torch.Tensor],
    kperm: List[torch.Tensor],
    rate_offsets: List[torch.Tensor],
    expert_offsets: List[torch.Tensor],
    tables: List[torch.Tensor],
    scales: List[torch.Tensor],
    role_rows: List[int],
    window_bits: List[int],
) -> torch.Tensor:
    from .. import rdna_quant, rdna_regdirect
    from ..rdna_fragment_wire import RDNAFragmentWire

    total = int(sum(role_rows))
    if int(x.shape[0]) == 0:
        return torch.empty((0, total), dtype=torch.bfloat16, device=x.device)
    if a_scale is None:
        xq, a_s = rdna_quant.fp8_per_token_dynamic(x.contiguous())
    else:
        xq, a_s = x.contiguous(), a_scale.contiguous()
    parts = []
    for i, rows in enumerate(role_rows):
        wire = RDNAFragmentWire(
            words[i], seeds[i], kperm[i], rate_offsets[i], expert_offsets[i],
            int(rows), int(window_bits[i]),
        )
        parts.append(rdna_regdirect.forward(wire, tables[i], scales[i], xq, a_s))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


@_rdna_dense_e4m3.register_fake
def _rdna_dense_e4m3_fake(
    x, a_scale, words, seeds, kperm, rate_offsets, expert_offsets, tables, scales, role_rows, window_bits,
):
    return torch.empty((x.shape[0], int(sum(role_rows))), dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op(RDNA_DENSE_FP8_T2_PAIR[0], mutates_args=())
def _rdna_dense_e4m3_t2(
    x: torch.Tensor,
    words: List[torch.Tensor],
    seeds: List[torch.Tensor],
    kperm: List[torch.Tensor],
    rate_offsets: List[torch.Tensor],
    expert_offsets: List[torch.Tensor],
    tables: List[torch.Tensor],
    scales: List[torch.Tensor],
    role_rows: List[int],
    window_bits: List[int],
) -> torch.Tensor:
    from .. import rdna_quant, rdna_regdirect
    from ..rdna_fragment_wire import RDNAFragmentWire

    total = int(sum(role_rows))
    if int(x.shape[0]) == 0:
        return torch.empty((0, total), dtype=torch.bfloat16, device=x.device)
    xh, sh, xl, sl = rdna_quant.e4m3_per_row_unfloored_t2(x.contiguous())
    parts = []
    for i, rows in enumerate(role_rows):
        wire = RDNAFragmentWire(
            words[i], seeds[i], kperm[i], rate_offsets[i], expert_offsets[i],
            int(rows), int(window_bits[i]),
        )
        parts.append(rdna_regdirect.forward(
            wire, tables[i], scales[i], xh, sh, x_lo=xl, a_scale_lo=sl,
        ))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


@_rdna_dense_e4m3_t2.register_fake
def _rdna_dense_e4m3_t2_fake(
    x, words, seeds, kperm, rate_offsets, expert_offsets, tables, scales, role_rows, window_bits,
):
    return torch.empty((x.shape[0], int(sum(role_rows))), dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op(RDNA_ROUTED_BF16_PAIR[0], mutates_args=())
def _rdna_routed_bf16(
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
    input_weight: bool,
    swiglu_limit: float,
) -> torch.Tensor:
    from .. import rdna_regdirect_bf16
    from ..rdna_fragment_wire import RDNAFragmentWire

    if int(x.shape[0]) == 0:
        return torch.empty((0, int(hidden)), dtype=torch.bfloat16, device=x.device)
    if input_weight and int(expert_ids.shape[1]) != 1:
        raise GrammarError("apply_router_weight_on_input requires top_k == 1")
    w13 = rdna_regdirect_bf16.BF16Stack(
        RDNAFragmentWire(*w13_planes[:5], int(inter), int(w13_window_bits)), w13_planes[5], w13_planes[6],
    )
    w2 = rdna_regdirect_bf16.BF16Stack(
        RDNAFragmentWire(*w2_planes[:5], int(hidden), int(w2_window_bits)), w2_planes[5], w2_planes[6],
    )
    experts = int(w13.wire.seeds.shape[0])
    rw = routing_weights.to(torch.float32).contiguous()
    x_in = (x * rw.reshape(-1, 1).to(x.dtype)).contiguous() if input_weight else x.contiguous()
    rt = rdna_regdirect_bf16.route(expert_ids, rw, experts)
    h = rdna_regdirect_bf16.routed_gate_up(x_in, w13, rt, limit=float(swiglu_limit))
    r = rdna_regdirect_bf16.routed_down(h, w2, rt, sorted_input=True, mul_weight=not input_weight)
    return rdna_regdirect_bf16.token_sum(r, int(expert_ids.shape[1]), shared=shared)


@_rdna_routed_bf16.register_fake
def _rdna_routed_bf16_fake(
    x, expert_ids, routing_weights, shared, w13_planes, w2_planes,
    inter, hidden, w13_window_bits, w2_window_bits, input_weight, swiglu_limit,
):
    return torch.empty((x.shape[0], int(hidden)), dtype=torch.bfloat16, device=x.device)


def _run_routed_e4m3(
    x, expert_ids, routing_weights, shared, w13_planes, w2_planes,
    inter, hidden, w13_window_bits, w2_window_bits, input_weight, swiglu_limit, *, two_term: bool,
):
    from .. import rdna_quant, rdna_regdirect
    from ..rdna_fragment_wire import RDNAFragmentWire

    if int(x.shape[0]) == 0:
        return torch.empty((0, int(hidden)), dtype=torch.bfloat16, device=x.device)
    if input_weight and int(expert_ids.shape[1]) != 1:
        raise GrammarError("apply_router_weight_on_input requires top_k == 1")
    w13_wire = RDNAFragmentWire(*w13_planes[:5], int(inter), int(w13_window_bits))
    w13_tables, w13_scales = w13_planes[5], w13_planes[6]
    w2_wire = RDNAFragmentWire(*w2_planes[:5], int(hidden), int(w2_window_bits))
    w2_tables, w2_scales = w2_planes[5], w2_planes[6]
    experts = int(w13_wire.seeds.shape[0])
    rw = routing_weights.to(torch.float32).contiguous()
    x_in = (x * rw.reshape(-1, 1).to(x.dtype)).contiguous() if input_weight else x.contiguous()
    rt = rdna_regdirect.route(expert_ids, rw, experts)
    if two_term:
        xh, s1h, xl, s1l = rdna_quant.e4m3_per_row_unfloored_t2(x_in)
        h = rdna_regdirect.forward(
            w13_wire, w13_tables, w13_scales, xh, s1h, x_lo=xl, a_scale_lo=s1l,
            routing=rt, a_row_mode=0, mul_weight=False, limit=float(swiglu_limit),
        )
        hh, s2h, hl, s2l = rdna_quant.e4m3_per_row_unfloored_t2(h)
        r = rdna_regdirect.forward(
            w2_wire, w2_tables, w2_scales, hh, s2h, x_lo=hl, a_scale_lo=s2l,
            routing=rt, a_row_mode=1, mul_weight=not input_weight,
        )
    else:
        xq, a1 = rdna_quant.fp8_per_token_dynamic(x_in)
        h = rdna_regdirect.forward(
            w13_wire, w13_tables, w13_scales, xq, a1,
            routing=rt, a_row_mode=0, mul_weight=False, limit=float(swiglu_limit),
        )
        hq, a2 = rdna_quant.fp8_per_token_dynamic(h)
        r = rdna_regdirect.forward(
            w2_wire, w2_tables, w2_scales, hq, a2,
            routing=rt, a_row_mode=1, mul_weight=not input_weight,
        )
    return rdna_regdirect.token_sum(r, int(expert_ids.shape[1]), shared=shared)


@torch.library.custom_op(RDNA_ROUTED_FP8_PAIR[0], mutates_args=())
def _rdna_routed_e4m3(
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
    input_weight: bool,
    swiglu_limit: float,
) -> torch.Tensor:
    return _run_routed_e4m3(
        x, expert_ids, routing_weights, shared, w13_planes, w2_planes,
        inter, hidden, w13_window_bits, w2_window_bits, input_weight, swiglu_limit, two_term=False,
    )


@_rdna_routed_e4m3.register_fake
def _rdna_routed_e4m3_fake(
    x, expert_ids, routing_weights, shared, w13_planes, w2_planes,
    inter, hidden, w13_window_bits, w2_window_bits, input_weight, swiglu_limit,
):
    return torch.empty((x.shape[0], int(hidden)), dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op(RDNA_ROUTED_FP8_T2_PAIR[0], mutates_args=())
def _rdna_routed_e4m3_t2(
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
    input_weight: bool,
    swiglu_limit: float,
) -> torch.Tensor:
    return _run_routed_e4m3(
        x, expert_ids, routing_weights, shared, w13_planes, w2_planes,
        inter, hidden, w13_window_bits, w2_window_bits, input_weight, swiglu_limit, two_term=True,
    )


@_rdna_routed_e4m3_t2.register_fake
def _rdna_routed_e4m3_t2_fake(
    x, expert_ids, routing_weights, shared, w13_planes, w2_planes,
    inter, hidden, w13_window_bits, w2_window_bits, input_weight, swiglu_limit,
):
    return torch.empty((x.shape[0], int(hidden)), dtype=torch.bfloat16, device=x.device)


class PreparedRdnaWindowDenseModule:
    """Resident W4A16 or W4A8 dense module packed into Wave32 RDNA fragment stacks."""

    __slots__ = (
        "__role_names", "__stacks", "__role_rows", "__window_bits",
        "__rows", "__columns", "__device", "__family", "__two_term", "__launch_pair",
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
        family: str,
        two_term: bool = False,
    ):
        self.__role_names = tuple(str(name) for name in role_names)
        self.__stacks = tuple(stacks)
        self.__role_rows = tuple(int(r) for r in role_rows)
        self.__window_bits = tuple(int(w) for w in window_bits)
        self.__rows = sum(self.__role_rows)
        self.__columns = int(columns)
        self.__device = torch.device(device)
        self.__family = str(family)
        self.__two_term = bool(two_term)
        self.__launch_pair = _target.rdna_launch_pair(family, structure="dense", two_term=two_term)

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
        return self.__family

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

    def attach_decoded(self, decoded) -> None:
        raise ValueError("RDNA register-direct dense modules serve packed weights only and cannot attach a decode-once copy")

    def launch_pair_for(self, m: int) -> tuple[str, str]:
        del m
        return self.__launch_pair

    def row_scale(self) -> torch.Tensor:
        return torch.cat([stack.scales.reshape(-1) for stack in self.__stacks]).contiguous()

    def apply(self, x: torch.Tensor, a_scale: Optional[torch.Tensor] = None) -> torch.Tensor:
        planes = ([s.wire.words for s in self.__stacks],
                  [s.wire.seeds for s in self.__stacks],
                  [s.wire.kperm for s in self.__stacks],
                  [s.wire.rate_offsets for s in self.__stacks],
                  [s.wire.expert_offsets for s in self.__stacks],
                  [s.tables for s in self.__stacks],
                  [s.scales for s in self.__stacks])
        role_rows = list(self.__role_rows)
        window_bits = list(self.__window_bits)
        if self.__family == "value":
            if a_scale is not None:
                raise ValueError("RDNA BF16 dense dispatch does not accept a_scale")
            return _rdna_dense_bf16(x, *planes, role_rows, window_bits)
        if self.__two_term:
            if a_scale is not None:
                raise ValueError("two-term dense FP8 takes BF16 x without a_scale")
            return _rdna_dense_e4m3_t2(x, *planes, role_rows, window_bits)
        return _rdna_dense_e4m3(x, a_scale, *planes, role_rows, window_bits)

    def named_tensors(self):
        for index, stack in enumerate(self.__stacks):
            for name, tensor in stack.named_tensors():
                yield f"roles.{index}.{name}", tensor

    def packed_bytes(self) -> int:
        return resident_storage_bytes(self.named_tensors())

    def fingerprints(self):
        return tuple((t.data_ptr(), t._version, tuple(t.shape), t.dtype) for _, t in self.named_tensors())


def prepare_rdna_window_dense(
    role_units: Sequence[tuple[str, object]],
    *,
    family: str,
    device="cuda",
    two_term: bool = False,
    context: str = "RDNA dense",
    warm=None,
) -> PreparedRdnaWindowDenseModule:
    """Pack compact per-role BF16/FP8 units into a resident RDNA dense module."""
    from .. import rdna_regdirect, rdna_regdirect_bf16

    dev = torch.device("cuda" if device is None else device)
    _target.require_rdna_device(dev, context)
    if family not in ("value", "e4m3"):
        raise ValueError(f"{context}: unsupported RDNA window family {family!r}")
    if two_term and family != "e4m3":
        raise ValueError(f"{context}: two-term activations are supported for e4m3 only, got {family!r}")
    if not role_units:
        raise ValueError(f"{context}: at least one role is required")

    names, role_rows, wbits = [], [], []
    columns = None
    for name, unit in role_units:
        reason = _target.rdna_unit_refusal(unit, family=family)
        if reason is not None:
            raise ValueError(f"{context}: role {name!r}: {reason}")
        if columns is None:
            columns = int(unit.cols)
        elif int(unit.cols) != columns:
            raise ValueError(f"{context}: role {name!r} has {unit.cols} columns, expected {columns}")
        names.append(str(name))
        role_rows.append(int(unit.rows))
        wbits.append(int(unit.window_bits))

    (_warm_window_extensions if warm is None else warm)(dev, family)
    repack = rdna_regdirect_bf16.repack_bf16_unit if family == "value" else rdna_regdirect.repack_e4m3_unit
    stacks = [repack(unit, device=dev) for _name, unit in role_units]
    return PreparedRdnaWindowDenseModule(
        names, stacks, role_rows=role_rows, window_bits=wbits,
        columns=columns, device=dev, family=family, two_term=two_term,
    )


class ResidentRdnaWindowMoE:
    """Resident routed MoE owner over Wave32 RDNA W4A16/W4A8 fragment stacks."""

    supports_shared_fold = False

    def __init__(
        self,
        w13,
        w2,
        *,
        family: str,
        device: torch.device,
        experts: int,
        hidden: int,
        inter: int,
        w13_window_bits: int,
        w2_window_bits: int,
        two_term: bool = False,
    ):
        self.w13 = w13
        self.w2 = w2
        self.family = str(family)
        self.device = torch.device(device)
        self.experts = int(experts)
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.w13_window_bits = int(w13_window_bits)
        self.w2_window_bits = int(w2_window_bits)
        self.two_term = bool(two_term)
        self.launch_pair = _target.rdna_launch_pair(family, structure="routed_moe", two_term=two_term)
        self.PROFILER_LABEL = self.launch_pair[0]

    def named_tensors(self):
        for prefix, stack in (("w13", self.w13), ("w2", self.w2)):
            for name, tensor in stack.named_tensors():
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
        w13_planes = [*self.w13.wire.planes(), self.w13.tables, self.w13.scales]
        w2_planes = [*self.w2.wire.planes(), self.w2.tables, self.w2.scales]
        args = (
            x.contiguous(), expert_ids, routing_weights, sh,
            w13_planes, w2_planes,
            self.inter, self.hidden, self.w13_window_bits, self.w2_window_bits,
            bool(apply_router_weight_on_input), lim,
        )
        if self.family == "value":
            return _rdna_routed_bf16(*args)
        if self.two_term:
            return _rdna_routed_e4m3_t2(*args)
        return _rdna_routed_e4m3(*args)


def prepare_rdna_window_moe_from_units(
    gate_units: Sequence,
    up_units: Sequence,
    down_units: Sequence,
    *,
    family: str,
    device="cuda",
    two_term: bool = False,
    context: str = "RDNA routed MoE",
    warm=None,
) -> ResidentRdnaWindowMoE:
    """Pack per-expert gate/up/down BF16/FP8 units into a resident RDNA MoE owner."""
    from .. import rdna_regdirect, rdna_regdirect_bf16

    dev = torch.device("cuda" if device is None else device)
    _target.require_rdna_device(dev, context)
    if family not in ("value", "e4m3"):
        raise ValueError(f"{context}: unsupported RDNA window family {family!r}")
    if two_term and family != "e4m3":
        raise ValueError(f"{context}: two-term activations are supported for e4m3 only, got {family!r}")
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
            reason = _target.rdna_unit_refusal(unit, family=family)
            if reason is not None:
                raise ValueError(f"{context} expert {e} {role_name}: {reason}")
            if (int(unit.rows), int(unit.cols), int(unit.window_bits)) != (exp_r, exp_c, exp_wb):
                raise ValueError(
                    f"{context} expert {e} {role_name}: shape/window {(unit.rows, unit.cols, unit.window_bits)} "
                    f"disagrees with {(exp_r, exp_c, exp_wb)}"
                )
        if tuple(g.rep.rates) != tuple(u.rep.rates):
            raise ValueError(f"{context} expert {e}: gate_proj and up_proj must share one rate schedule")

    (_warm_window_extensions if warm is None else warm)(dev, family)
    pairs = list(zip(gate_units, up_units))
    if family == "value":
        w13 = rdna_regdirect_bf16.repack_bf16_stack(pairs, device=dev)
        w2 = rdna_regdirect_bf16.repack_bf16_stack(list(down_units), device=dev)
    else:
        w13 = rdna_regdirect.repack_e4m3_stack(pairs, device=dev)
        w2 = rdna_regdirect.repack_e4m3_stack(list(down_units), device=dev)
    return ResidentRdnaWindowMoE(
        w13, w2, family=family, device=dev, experts=experts,
        hidden=hidden, inter=inter, w13_window_bits=w13_wb, w2_window_bits=w2_wb,
        two_term=two_term,
    )


def prepare_rdna_window_moe_from_packed(
    bundles,
    *,
    two_term: bool = False,
    context: str = "RDNA routed MoE",
    warm=None,
) -> ResidentRdnaWindowMoE:
    """Convert BF16/FP8 ``PackedWindowMoeBundles`` into a resident RDNA MoE owner."""
    device = bundles.device
    _target.require_rdna_device(device, context)
    gate_units = _target.units_from_grouped_bundle(bundles.gate, f"{context} gate")
    up_units = _target.units_from_grouped_bundle(bundles.up, f"{context} up")
    down_units = _target.units_from_grouped_bundle(bundles.down, f"{context} down")
    return prepare_rdna_window_moe_from_units(
        gate_units, up_units, down_units,
        family=str(bundles.family), device=device, two_term=two_term, context=context, warm=warm,
    )
