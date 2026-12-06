"""RDNA register-direct serving dispatch for W4A16 (BF16) and W4A8 (FP8 T1/T2)."""
from __future__ import annotations

from functools import partial
from typing import List, Optional, Sequence

import torch

from .. import rdna_regdirect, rdna_regdirect_bf16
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
from .rdna_routing import (
    ResidentRdnaMoE, check_dense_roles, declare_plane, modular_dtypes, routed_fake, run_routed,
)

__all__ = [
    "PreparedRdnaWindowDenseModule",
    "ResidentRdnaWindowMoE",
    "_rdna_dense_bf16",
    "_rdna_dense_e4m3",
    "_rdna_dense_e4m3_t2",
    "_rdna_gather_bf16",
    "_rdna_gather_e4m3",
    "_rdna_routed_bf16",
    "_rdna_routed_e4m3",
    "_rdna_routed_e4m3_t2",
    "prepare_rdna_window_dense",
    "prepare_rdna_window_moe_from_packed",
    "prepare_rdna_window_moe_from_units",
]


def _warm_window_extensions(device: torch.device, family: str) -> None:
    from .. import rdna_quant

    probe = torch.empty(1, device=device, dtype=torch.bfloat16)
    if family == "value":
        rdna_regdirect_bf16._extension(probe)
    elif family == "e4m3":
        rdna_quant._extension(probe)
        rdna_regdirect._extension(probe)
    else:
        raise ValueError(f"unsupported RDNA window family {family!r}")


def _wires(words, seeds, kperm, rate_offsets, expert_offsets, role_rows, window_bits):
    from ..rdna_fragment_wire import RDNAFragmentWire

    return [RDNAFragmentWire(*planes, int(rows), int(bits))
            for *planes, rows, bits in zip(words, seeds, kperm, rate_offsets, expert_offsets, role_rows, window_bits,
                                           strict=True)]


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
    from ..rdna_regdirect_bf16 import BF16Stack, _weight_shape, dense

    check_dense_roles("RDNA BF16 dense", role_rows, words, seeds, kperm, rate_offsets, expert_offsets, tables, scales,
                      window_bits)
    total = int(sum(role_rows))
    cols = 16 * int(seeds[0].shape[3])
    if x.ndim != 2 or int(x.shape[1]) != cols or x.dtype != torch.bfloat16 or x.device != words[0].device:
        raise ValueError(
            f"RDNA BF16 dense expects BF16 [M, {cols}] on {words[0].device}, "
            f"got {x.dtype} {tuple(x.shape)} on {x.device}"
        )
    stacks = [BF16Stack(wire, table, scale) for wire, table, scale in zip(
        _wires(words, seeds, kperm, rate_offsets, expert_offsets, role_rows, window_bits), tables, scales, strict=True)]
    if int(x.shape[0]) == 0:  # nothing launches, but malformed planes still fail closed
        for stack in stacks:
            _weight_shape(stack)
        return torch.empty((0, total), dtype=torch.bfloat16, device=x.device)
    xc = x.contiguous()
    parts = [dense(xc, stack) for stack in stacks]
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


@_rdna_dense_bf16.register_fake
def _rdna_dense_bf16_fake(
    x, words, seeds, kperm, rate_offsets, expert_offsets, tables, scales, role_rows, window_bits,
):
    check_dense_roles("RDNA BF16 dense", role_rows, words, seeds, kperm, rate_offsets, expert_offsets, tables, scales,
                      window_bits)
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
    from .. import rdna_quant

    check_dense_roles("RDNA FP8 dense", role_rows, words, seeds, kperm, rate_offsets, expert_offsets, tables, scales,
                      window_bits)
    total = int(sum(role_rows))
    cols = 16 * int(seeds[0].shape[3])
    if x.ndim != 2 or int(x.shape[1]) != cols or x.device != words[0].device:
        raise ValueError(
            f"RDNA FP8 dense expects [M, {cols}] on {words[0].device}, got {tuple(x.shape)} on {x.device}"
        )
    if a_scale is None:
        if x.dtype != torch.bfloat16:
            raise ValueError(f"RDNA FP8 dense without a_scale expects BF16 x, got {x.dtype}")
    else:
        if (x.dtype != torch.float8_e4m3fn or a_scale.dtype != torch.float32
                or a_scale.device != x.device or a_scale.shape not in ((x.shape[0],), (x.shape[0], 1))):
            raise ValueError(
                f"RDNA FP8 dense with a_scale expects E4M3FN x and FP32 [M] or [M, 1] a_scale on {x.device}"
            )
    wires = _wires(words, seeds, kperm, rate_offsets, expert_offsets, role_rows, window_bits)
    if int(x.shape[0]) == 0:  # nothing launches, but malformed planes still fail closed
        for wire, table in zip(wires, tables, strict=True):
            rdna_regdirect._weights(wire, table)
        return torch.empty((0, total), dtype=torch.bfloat16, device=x.device)
    if a_scale is None:
        xq, a_s = rdna_quant.fp8_per_token_dynamic(x.contiguous())
    else:
        xq, a_s = x.contiguous(), a_scale.contiguous()
    parts = [rdna_regdirect.forward(wire, table, scale, xq, a_s)
             for wire, table, scale in zip(wires, tables, scales, strict=True)]
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


@_rdna_dense_e4m3.register_fake
def _rdna_dense_e4m3_fake(
    x, a_scale, words, seeds, kperm, rate_offsets, expert_offsets, tables, scales, role_rows, window_bits,
):
    check_dense_roles("RDNA FP8 dense", role_rows, words, seeds, kperm, rate_offsets, expert_offsets, tables, scales,
                      window_bits)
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
    from .. import rdna_quant

    check_dense_roles("RDNA two-term FP8 dense", role_rows, words, seeds, kperm, rate_offsets, expert_offsets, tables,
                      scales, window_bits)
    total = int(sum(role_rows))
    cols = 16 * int(seeds[0].shape[3])
    if x.ndim != 2 or int(x.shape[1]) != cols or x.dtype != torch.bfloat16 or x.device != words[0].device:
        raise ValueError(
            f"RDNA two-term FP8 dense expects BF16 [M, {cols}] on {words[0].device}, "
            f"got {x.dtype} {tuple(x.shape)} on {x.device}"
        )
    wires = _wires(words, seeds, kperm, rate_offsets, expert_offsets, role_rows, window_bits)
    if int(x.shape[0]) == 0:  # nothing launches, but malformed planes still fail closed
        for wire, table in zip(wires, tables, strict=True):
            rdna_regdirect._weights(wire, table)
        return torch.empty((0, total), dtype=torch.bfloat16, device=x.device)
    xh, sh, xl, sl = rdna_quant.e4m3_per_row_unfloored_t2(x.contiguous())
    parts = [rdna_regdirect.forward(wire, table, scale, xh, sh, x_lo=xl, a_scale_lo=sl)
             for wire, table, scale in zip(wires, tables, scales, strict=True)]
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


@_rdna_dense_e4m3_t2.register_fake
def _rdna_dense_e4m3_t2_fake(
    x, words, seeds, kperm, rate_offsets, expert_offsets, tables, scales, role_rows, window_bits,
):
    check_dense_roles("RDNA two-term FP8 dense", role_rows, words, seeds, kperm, rate_offsets, expert_offsets, tables,
                      scales, window_bits)
    return torch.empty((x.shape[0], int(sum(role_rows))), dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op("tessera::rdna_regdirect_gather_bf16", mutates_args=())
def _rdna_gather_bf16(
    ids: torch.Tensor,
    words: torch.Tensor,
    seeds: torch.Tensor,
    kperm: torch.Tensor,
    rate_offsets: torch.Tensor,
    expert_offsets: torch.Tensor,
    tables: torch.Tensor,
    scales: torch.Tensor,
    rows: int,
    window_bits: int,
) -> torch.Tensor:
    from ..rdna_fragment_wire import RDNAFragmentWire
    from ..rdna_regdirect_bf16 import BF16Stack, gather

    wire = RDNAFragmentWire(words, seeds, kperm, rate_offsets, expert_offsets, int(rows), int(window_bits))
    return gather(ids, BF16Stack(wire, tables, scales))


@_rdna_gather_bf16.register_fake
def _rdna_gather_bf16_fake(ids, words, seeds, kperm, rate_offsets, expert_offsets, tables, scales, rows, window_bits):
    from ..vocab_gather import validate_window_gather_metadata

    _, groups = validate_window_gather_metadata(
        ids, words, seeds, kperm, rate_offsets, expert_offsets, tables, scales, rows, window_bits,
        table_dtype=torch.bfloat16,
    )
    return ids.new_empty((*ids.shape, 16 * groups), dtype=torch.bfloat16)


@torch.library.custom_op("tessera::rdna_regdirect_gather_e4m3", mutates_args=())
def _rdna_gather_e4m3(
    ids: torch.Tensor,
    words: torch.Tensor,
    seeds: torch.Tensor,
    kperm: torch.Tensor,
    rate_offsets: torch.Tensor,
    expert_offsets: torch.Tensor,
    tables: torch.Tensor,
    scales: torch.Tensor,
    rows: int,
    window_bits: int,
) -> torch.Tensor:
    from ..rdna_fragment_wire import RDNAFragmentWire
    from ..rdna_regdirect import gather

    wire = RDNAFragmentWire(words, seeds, kperm, rate_offsets, expert_offsets, int(rows), int(window_bits))
    return gather(ids, wire, tables, scales)


@_rdna_gather_e4m3.register_fake
def _rdna_gather_e4m3_fake(ids, words, seeds, kperm, rate_offsets, expert_offsets, tables, scales, rows, window_bits):
    from ..vocab_gather import validate_window_gather_metadata

    _, groups = validate_window_gather_metadata(
        ids, words, seeds, kperm, rate_offsets, expert_offsets, tables, scales, rows, window_bits,
        table_dtype=torch.uint8,
    )
    return ids.new_empty((*ids.shape, 16 * groups), dtype=torch.bfloat16)


def _project_bf16(x_in, rt, shared, w13_planes, w2_planes, inter, hidden,
                  w13_window_bits, w2_window_bits, input_weight, swiglu_limit):
    from ..rdna_fragment_wire import RDNAFragmentWire

    w13 = rdna_regdirect_bf16.BF16Stack(
        RDNAFragmentWire(*w13_planes[:5], int(inter), int(w13_window_bits)), w13_planes[5], w13_planes[6],
    )
    w2 = rdna_regdirect_bf16.BF16Stack(
        RDNAFragmentWire(*w2_planes[:5], int(hidden), int(w2_window_bits)), w2_planes[5], w2_planes[6],
    )
    if rt is None:  # zero tokens: nothing launches, but malformed planes still fail closed
        for stack in (w13, w2):
            rdna_regdirect_bf16._weight_shape(stack)
        return x_in.new_empty((0, int(hidden)), dtype=torch.bfloat16)
    h = rdna_regdirect_bf16.routed_gate_up(x_in, w13, rt, limit=float(swiglu_limit))
    r = rdna_regdirect_bf16.routed_down(h, w2, rt, sorted_input=True, mul_weight=not input_weight)
    return rdna_regdirect_bf16.token_sum(r, rt.top_k, shared=shared)


def _project_e4m3(x_in, rt, shared, w13_planes, w2_planes, inter, hidden,
                  w13_window_bits, w2_window_bits, input_weight, swiglu_limit, *, two_term):
    from .. import rdna_quant
    from ..rdna_fragment_wire import RDNAFragmentWire

    w13_wire = RDNAFragmentWire(*w13_planes[:5], int(inter), int(w13_window_bits))
    w13_tables, w13_scales = w13_planes[5], w13_planes[6]
    w2_wire = RDNAFragmentWire(*w2_planes[:5], int(hidden), int(w2_window_bits))
    w2_tables, w2_scales = w2_planes[5], w2_planes[6]
    if rt is None:  # zero tokens: nothing launches, but malformed planes still fail closed
        rdna_regdirect._weights(w13_wire, w13_tables)
        rdna_regdirect._weights(w2_wire, w2_tables)
        return x_in.new_empty((0, int(hidden)), dtype=torch.bfloat16)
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
    return rdna_regdirect.token_sum(r, rt.top_k, shared=shared)


def _window_routed_op(symbol, backend, project, dtypes):
    @torch.library.custom_op(symbol, mutates_args=())
    def op(
        x: torch.Tensor, expert_ids: Optional[torch.Tensor], routing_weights: Optional[torch.Tensor],
        shared: Optional[torch.Tensor], w13_planes: List[torch.Tensor], w2_planes: List[torch.Tensor],
        inter: int, hidden: int, w13_window_bits: int, w2_window_bits: int,
        input_weight: bool, swiglu_limit: float,
        router_logits: Optional[torch.Tensor] = None, top_k: int = 0, scoring_func: str = "sigmoid",
        renormalize: bool = True, routed_scaling_factor: float = 1.0, bias: Optional[torch.Tensor] = None,
        expert_inverse: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return run_routed(backend, project, x, expert_ids, routing_weights, shared, w13_planes, w2_planes,
                          inter, hidden, w13_window_bits, w2_window_bits, (), input_weight, swiglu_limit,
                          router_logits, top_k, scoring_func, renormalize, routed_scaling_factor, bias,
                          expert_inverse, dtypes)

    @op.register_fake
    def fake(x, expert_ids, routing_weights, shared, w13_planes, w2_planes, inter, hidden,
             w13_window_bits, w2_window_bits, input_weight, swiglu_limit, router_logits=None,
             top_k=0, scoring_func="sigmoid", renormalize=True, routed_scaling_factor=1.0, bias=None,
             expert_inverse=None):
        return routed_fake(x, expert_ids, routing_weights, shared, w13_planes, w2_planes, inter, hidden,
                           w13_window_bits, w2_window_bits, input_weight, swiglu_limit, router_logits,
                           top_k, scoring_func, renormalize, routed_scaling_factor, bias, expert_inverse,
                           dtypes=dtypes)

    return op


_rdna_routed_bf16 = _window_routed_op(RDNA_ROUTED_BF16_PAIR[0], rdna_regdirect_bf16, _project_bf16, modular_dtypes("value"))
_rdna_routed_e4m3 = _window_routed_op(RDNA_ROUTED_FP8_PAIR[0], rdna_regdirect, partial(_project_e4m3, two_term=False), modular_dtypes("e4m3", False))
_rdna_routed_e4m3_t2 = _window_routed_op(RDNA_ROUTED_FP8_T2_PAIR[0], rdna_regdirect, partial(_project_e4m3, two_term=True), modular_dtypes("e4m3", True))


def _copy_indices(stack):
    """The stack with copies of its index planes: changing the copies cannot change the original."""
    from dataclasses import replace
    from ..rdna_fragment_wire import RDNAFragmentWire

    w = getattr(stack, "wire", None)
    if not isinstance(w, RDNAFragmentWire):
        return stack
    with torch.inference_mode(False), torch.no_grad():
        return replace(stack, wire=replace(w, kperm=w.kperm.clone(), rate_offsets=w.rate_offsets.clone(),
                                           expert_offsets=w.expert_offsets.clone()))


def _own(stack, family):
    """Copy the index planes into tensors only this owner holds, and check the copies once."""
    owned = _copy_indices(stack)
    if owned is not stack and family == "value":
        rdna_regdirect_bf16._weight_shape(owned, own=True)
    elif owned is not stack:
        rdna_regdirect._weights(owned.wire, owned.tables, own=True)
    return owned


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
        self.__stacks = tuple(_own(s, family) for s in stacks)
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

    def gather(self, ids: torch.Tensor) -> torch.Tensor:
        """Return BF16 rows ``ids`` of a one-role vocabulary from the planes that ``apply`` reads."""
        if len(self.__stacks) != 1:
            raise ValueError(f"RDNA gather needs a one-role module, got roles {self.__role_names}")
        s = self.__stacks[0]
        op = _rdna_gather_bf16 if self.__family == "value" else _rdna_gather_e4m3
        return op(ids, *s.wire.planes(), s.tables, s.scales, self.__rows, self.__window_bits[0])

    def named_tensors(self):
        for index, stack in enumerate(self.__stacks):
            for name, tensor in stack.named_tensors():
                yield f"roles.{index}.{name}", declare_plane(name, tensor)

    def __setstate__(self, state):
        """Unpickled index planes are new tensors: copy and check them once, as construction does."""
        for name, value in state[1].items():
            object.__setattr__(self, name, value)
        self.__stacks = tuple(_own(s, self.__family) for s in self.__stacks)

    def packed_bytes(self) -> int:
        return resident_storage_bytes(self.named_tensors())

    def fingerprints(self):
        return tuple((t.data_ptr(), t._version, tuple(t.shape), t.dtype)
                     for stack in self.__stacks for _, t in stack.named_tensors())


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

    dev = _target.canonical_device(device)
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


class ResidentRdnaWindowMoE(ResidentRdnaMoE):
    """Resident routed MoE owner over Wave32 RDNA W4A16/W4A8 fragment stacks."""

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
        self._w13 = _own(w13, family)
        self._w2 = _own(w2, family)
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

    @property
    def w13(self):
        """The gate/up stack with copies of its index planes."""
        return _copy_indices(self._w13)

    @property
    def w2(self):
        """The down stack with copies of its index planes."""
        return _copy_indices(self._w2)

    def named_tensors(self):
        for prefix, stack in (("w13", self._w13), ("w2", self._w2)):
            for name, tensor in stack.named_tensors():
                yield f"{prefix}.{name}", declare_plane(name, tensor)

    def __setstate__(self, state):
        """Unpickled index planes are new tensors: copy and check them once, as construction does."""
        self.__dict__.update(state)
        self._w13, self._w2 = _own(self._w13, self.family), _own(self._w2, self.family)

    def resident_bytes(self) -> int:
        return resident_storage_bytes(self.named_tensors())

    def _planes(self):
        return ([*stack.wire.planes(), stack.tables, stack.scales] for stack in (self._w13, self._w2))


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

    dev = _target.canonical_device(device)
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
