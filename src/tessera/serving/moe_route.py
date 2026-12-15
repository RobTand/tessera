"""The routed WINDOW class plugin for E4M3 and raw BF16 epilogue math.

Every routed scheme declares storage-to-global expert IDs and a contiguous class
partition. Load callbacks place storage-named projection wires directly into the
local packed axes. The plugin maps global router IDs to local storage.
The runtime owns the expert map. The native class adapter owns quantization,
SwiGLU and the token sum for each batch it receives.

There is one routed WINDOW execution path, not a materializing compatibility
reader. Standalone CPU materialization helpers remain reference/measurement
utilities and are not selected by this serving method. Execution telemetry names
the actual class operation; it does not qualify an artifact or promote a cell.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import torch

from ..activation_operators import FP8_T2, require_full_activation_k
from ..errors import GrammarError
from ..expert_classes import inverse_expert_ids
from ..expert_parallel import ep_declared_slots, ep_map_from_layer, ep_slice_expert_classes, require_ep_rank
from ..moe_execution import ResearchSelectedMoeConfig
from ..moe_layout import W13_PROJECTIONS, validate_moe_wire_lengths
from .padding_mask import local_routed_inputs, require_routing_shape, storage_expert_ids
from .rdna_routing import RdnaRoutingMethod, ResidentRdnaMoE, routing_model_config
from .residency import named_resident_tensors
from .scheme import (MODE_RESIDENT, MODES, MOE_GROUP_SHARDS, MOE_GROUPS, ROUTES, TESSERA_BF16, TESSERA_FP8,
                     moe_census_symbol_base as census_symbol_base,
                     checkpoint_shared_tables, expert_rungs_mixed, expert_role_declarations,
                     stack_effective_rungs,
                     parse_tessera_expert_blob,
                     require_activation_execution, require_mx_classes, validate_tessera_moe_scheme)
from .telemetry import emit_route, route_shape

#: Default on for an eligible uniform R4 stack with the E4M3 MMA reader.
#: Every other stack keeps legacy words. Explicit mixed-stack requests refuse.
ENV_PIECE_MAJOR = "TESSERA_ROUTED_PIECE_MAJOR"


def _dispatch_table_dtype(native, family):
    table = getattr(native, "table_gate", None)
    if table is None and getattr(native, "classes", None):
        table = getattr(native.classes[0], "table_gate", None)
    if table is not None:
        return table.dtype
    return torch.bfloat16 if family == TESSERA_BF16 else torch.uint8


def _piece_major_requested() -> bool:
    """An explicit request, separate from the eligibility-scoped default."""
    from .flags import latched_bool

    return latched_bool(ENV_PIECE_MAJOR, meaning="the routed piece-major layout")


__all__ = [
    "ACTIVATION_CONTRACT",
    "SHARD_TO_GROUP",
    "PreparedTesseraMoeExperts",
    "PreparedTesseraPackedMoeExperts",
    "PreparedTesseraPackedBf16MoeExperts",
    "ResearchSelectedMoeConfig",
    "census_expected",
    "census_symbol_base",
    "prepare_tessera_moe_experts",
    "prepare_tessera_packed_moe_experts",
    "prepare_tessera_packed_bf16_moe_experts",
    "build_tessera_moe_method",
]

ACTIVATION_CONTRACT = ROUTES[TESSERA_FP8]["activation_contract"]




#: The payload family each window expert route's census expectation is read
#: under, keyed by route: the contract's ``executes`` table and
#: ``contract.platform_expectation`` speak payload families.
_CENSUS_PAYLOAD_FAMILY = {TESSERA_FP8: "TESSERA_E4M3_K1", TESSERA_BF16: "TESSERA_BF16_K1"}


def native_decoder(family: str, token: str | None = None) -> str:
    """The actual class decoder selected for this routed window family."""
    from ..routed_fused import library_for
    from .scheme import routed_class_launch_pair

    if family not in _CENSUS_PAYLOAD_FAMILY:
        raise KeyError(f"{family!r} has no native WINDOW expert route")
    library = library_for("value" if family == TESSERA_BF16 else "e4m3", token=token)
    return routed_class_launch_pair(library)[1]


def _profiler_label(adapter) -> str:
    """Use the class operation's own profiler identity."""
    return adapter.PROFILER_LABEL


def census_expected(*, compiled: bool = False, platform=None,
                    family: str = TESSERA_FP8) -> dict:
    """Expected actual execution pair, not a serving-cell qualification."""
    from .scheme import launch_pairs, route_launches
    from .contract import platform_expectation

    del compiled
    if family not in _CENSUS_PAYLOAD_FAMILY:
        raise KeyError(f"{family!r} has no expert stack on this window route")
    launches = route_launches(family, structure="routed_moe", mode="resident", include_experimental=True)
    regimes = {regime for launch in launches for regime in launch["regimes"]}
    pairs = {regime: launch_pairs(family, structure="routed_moe", regime=regime,
                                 mode="resident", include_experimental=True) for regime in regimes}
    return platform_expectation(_CENSUS_PAYLOAD_FAMILY[family], platform, pairs)


#: The runtime's shard name -> (group, row block).  DERIVED from
#: ``MOE_GROUP_SHARDS``, so the loader's dispatch and the sidecar's group
#: vocabulary are one table: ``w1`` is block 0 of ``w13`` because ``w1`` is
#: first in that group's shard tuple, which is the order
#: ``RoutedExperts._load_w13`` narrows to.
SHARD_TO_GROUP: dict[str, tuple[str, int]] = {
    shard: (group, index)
    for group, shards in MOE_GROUP_SHARDS.items()
    for index, shard in enumerate(shards)
}


class PreparedTesseraMoeExperts:
    """The four stock tensors an expert stack's wires decode to."""

    __slots__ = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")

    def __init__(self, w13_weight, w2_weight, w13_weight_scale, w2_weight_scale):
        self.w13_weight = w13_weight
        self.w2_weight = w2_weight
        self.w13_weight_scale = w13_weight_scale
        self.w2_weight_scale = w2_weight_scale

    @property
    def experts(self) -> int:
        return int(self.w13_weight.shape[0])


class PreparedTesseraPackedMoeExperts:
    """The shared FP8/window owners for both groups, without decoded weights."""

    def __init__(self, first, second):
        self.__first, self.__second = first, second
        self.experts, self.device = first.experts, first.device

    def resident_bytes(self) -> int:
        return self.__first.resident_bytes() + self.__second.resident_bytes()

    def decode(self, expert_ids, *, max_experts_per_chunk, backend="torch") -> PreparedTesseraMoeExperts:
        return PreparedTesseraMoeExperts(
            self.__first.decode(expert_ids, max_experts_per_chunk=max_experts_per_chunk, backend=backend).view(torch.float8_e4m3fn),
            self.__second.decode(expert_ids, max_experts_per_chunk=max_experts_per_chunk, backend=backend).view(torch.float8_e4m3fn),
            self.__first.row_scale(expert_ids).unsqueeze(-1),
            self.__second.row_scale(expert_ids).unsqueeze(-1))


class PreparedTesseraSelectedBf16MoeExperts:
    """Selected raw BF16 tiles with their separate fp32 row scales.

    ``w13_weight [S, 2N, K]`` and ``w2_weight [S, K, N]`` are the reference
    pair's raw bf16 values (``materialize_bf16``'s tile); ``w13_weight_scale``
    and ``w2_weight_scale`` are the matching fp32 row scales with a trailing
    singleton dimension.  Nothing is folded: the served arithmetic multiplies
    each row scale on the fp32 accumulator after its dot.
    """

    __slots__ = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")

    def __init__(self, w13_weight, w2_weight, w13_weight_scale, w2_weight_scale):
        self.w13_weight = w13_weight
        self.w2_weight = w2_weight
        self.w13_weight_scale = w13_weight_scale
        self.w2_weight_scale = w2_weight_scale

    @property
    def experts(self) -> int:
        return int(self.w13_weight.shape[0])


class PreparedTesseraPackedBf16MoeExperts:
    """Two selected compressed BF16 groups; no resident decoded expert pool."""

    def __init__(self, first, second):
        self.__first, self.__second = first, second
        self.experts, self.device = first.experts, first.device

    def resident_bytes(self) -> int:
        return self.__first.resident_bytes() + self.__second.resident_bytes()

    def decode(self, expert_ids, *, max_experts_per_chunk, backend="torch"):
        """Selected raw tiles plus their fp32 row scales, in global-ID order.

        ``expert_ids`` selects whole experts; the caller maps its routing ids
        to these slots.  Chunked like the FP8 ``decode`` so a whole-selection
        float copy never dominates TP2 prefill memory.
        """
        return PreparedTesseraSelectedBf16MoeExperts(
            self.__first.decode(expert_ids, max_experts_per_chunk=max_experts_per_chunk,
                                backend=backend),
            self.__second.decode(expert_ids, max_experts_per_chunk=max_experts_per_chunk,
                                 backend=backend),
            self.__first.row_scale(expert_ids).unsqueeze(-1),
            self.__second.row_scale(expert_ids).unsqueeze(-1))


def _parsed_experts(blobs, declared, group, target, device):
    """One parsing/role-validation seam for resident and research owners."""
    tables = checkpoint_shared_tables()
    for expert, expert_blobs in enumerate(blobs):
        role_declarations = expert_role_declarations(
            declared["groups"][group], expert=expert, logical=declared["expert_ids"][expert],
            stack=declared["source_target"])
        if len(expert_blobs) != len(role_declarations):
            raise ValueError(
                f"{target} expert {expert}: {len(expert_blobs)} container(s) for "
                f"{len(role_declarations)} declared projection(s) "
                f"{[r['roles'][0][0] for r in role_declarations]}")
        roles = []
        for blob, role in zip(expert_blobs, role_declarations):
            roles.extend(parse_tessera_expert_blob(blob, role, f"{target} expert {expert}",
                                                   device=device, shared_tables=tables))
        yield roles


def _decode_group(blobs: Sequence[Sequence[bytes]], declared: Mapping, group: str, target: str,
                  device) -> "tuple[torch.Tensor, torch.Tensor]":
    """One group's E x P containers -> ``([E, rows, cols] uint8, [E, rows, 1] fp32)``.

    ``blobs[e]`` is that expert's containers in the group's ROW order -- gate
    then up for ``w13``, down alone for ``w2`` -- which is the order
    ``RoutedExperts._load_w13`` narrows to, so the stack lands where the
    kernel reads it.

    The reference decoder (``tessera.decode.materialize_fp8``) is what produces
    the served bytes here, so -- unlike the dense route, whose forward runs a
    second, packed-window decoder and must therefore cross-check the two --
    there is no second decoder to disagree with.  What guards the bytes is the
    reader: ``parse_unit_artifact`` verifies the manifest and the payload
    digest from the blob alone before anything is decoded.
    """
    from tessera.decode import materialize_fp8

    declared_group = declared["groups"][group]
    rows, columns = int(declared_group["rows"]), int(declared_group["columns"])
    weights, scales = [], []
    for expert, roles in enumerate(_parsed_experts(blobs, declared, group, target, device)):
        role_w, role_s = [], []
        for _name, parsed in roles:
            tile, scale = materialize_fp8(parsed.unit, parsed.forests, parsed.code)
            role_w.append(tile.to(device))
            role_s.append(scale.to(device, torch.float32).reshape(-1))
        weight = torch.cat(role_w, 0) if len(role_w) > 1 else role_w[0]
        scale = torch.cat(role_s, 0) if len(role_s) > 1 else role_s[0]
        if tuple(weight.shape) != (rows, columns):
            raise ValueError(
                f"{target} expert {expert}: the group's roles decode to {tuple(weight.shape)}, "
                f"the sidecar declares ({rows}, {columns})")
        weights.append(weight)
        scales.append(scale)
    return torch.stack(weights, 0), torch.stack(scales, 0).unsqueeze(-1)


def _require_expert_groups(blobs, declared, target):
    experts = int(declared["experts"])
    for group in MOE_GROUPS:
        if len(blobs[group]) != experts:
            raise ValueError(
                f"{target}: group {group!r} carries {len(blobs[group])} expert row(s) for "
                f"{experts} experts; every expert must have its own row of projection containers")


def routed_group_record(declared, hidden, local_intermediate, experts):
    """Record the rank's projection shapes and the loader's declared member order."""
    return {name: {"rows": rows, "columns": columns, "experts": experts,
                   "members": [role for role, _ in declared["groups"][name]["roles"]]}
            for name, rows, columns in (("w13", 2 * local_intermediate, hidden), ("w2", hidden, local_intermediate))}


def _packed_group_shard_plan(declared, group, target, tp_rank, tp_size):
    from .sharding import plan_shard

    hidden, inter = int(declared['hidden_size']), int(declared['intermediate_size'])
    local_inter = inter // tp_size
    declaration = declared['groups'][group]
    first = group == 'w13'
    return plan_shard(f"{target}.{group}", roles=declaration['roles'],
            columns=int(declaration['columns']),
            out_partitions=[local_inter, local_inter] if first else [hidden],
            in_size=hidden if first else local_inter, tp_rank=tp_rank, tp_size=tp_size,
            input_size=hidden if first else inter, output_size=2 * inter if first else hidden)


def prepare_tessera_packed_moe_experts(blobs, declared, target, device=None, *, tp_rank=0, tp_size=1):
    """Research load: validate original containers into existing packed owners.

    Each expert is placed on its group's expert axis as soon as it is
    prepared, and the axis checks layout compatibility as ``stack`` does.
    Per-expert bodies/scales/alphabets may differ; heterogeneous gather
    layouts refuse. TP2 validates each original full container before the
    existing dense shard planner/slicer derives rank-local roles. Global
    expert IDs are unchanged. Only a transient per-role FP8 reference is
    materialized during preparation.
    """
    from .fp8_route import PreparedTesseraFp8Module, prepare_tessera_fp8_module
    from .sharding import shard_parsed_roles

    if type(tp_size) is not int or tp_size not in (1, 2):
        raise ValueError(f"{target}: research packed experts cover TP1 or TP2 only")
    if type(tp_rank) is not int or not 0 <= tp_rank < tp_size:
        raise ValueError(f"{target}: invalid research tensor-parallel rank")
    inter = int(declared["intermediate_size"])
    if inter % tp_size:
        raise ValueError(f"{target}: intermediate size must divide the tensor-parallel size")
    device = torch.device("cuda" if device is None else device)
    _require_expert_groups(blobs, declared, target)
    prepared = {}
    for group in MOE_GROUPS:
        declaration = declared['groups'][group]
        plan = _packed_group_shard_plan(declared, group, target, tp_rank, tp_size)
        axis = PreparedTesseraFp8Module.axis(len(blobs[group]),
                                           heterogeneous=expert_rungs_mixed(declaration))
        for expert, roles in enumerate(_parsed_experts(blobs[group], declared, group, target, device)):
            axis.put(expert, prepare_tessera_fp8_module(shard_parsed_roles(roles, plan),
                                                        device=device))
        prepared[group] = axis.finish()
    return PreparedTesseraPackedMoeExperts(prepared['w13'], prepared['w2'])


def prepare_tessera_packed_bf16_moe_experts(blobs, declared, target, device=None,
                                            *, tp_rank=0, tp_size=1):
    """Research-only selected BF16 owner over original verified expert wires.

    The selected ``decode`` returns raw bf16 tiles with separate fp32 row
    scales -- the same pair the dense BF16 route serves, scale applied after
    the dot.  The joint screen's folded PWC render lives only in
    ``stock.materialize_stock``'s derived plain BF16 cast; no serving path
    computes it.
    """
    from .bf16_route import PreparedTesseraBf16Module, prepare_tessera_bf16_module
    from .sharding import shard_parsed_roles

    if type(tp_size) is not int or tp_size not in (1, 2):
        raise ValueError(f"{target}: research packed BF16 experts cover TP1 or TP2 only")
    if type(tp_rank) is not int or not 0 <= tp_rank < tp_size:
        raise ValueError(f"{target}: invalid research tensor-parallel rank")
    inter = int(declared["intermediate_size"])
    if inter % tp_size:
        raise ValueError(f"{target}: intermediate size must divide the tensor-parallel size")
    device = torch.device("cuda" if device is None else device)
    _require_expert_groups(blobs, declared, target)
    prepared = {}
    for group in MOE_GROUPS:
        declaration = declared['groups'][group]
        plan = _packed_group_shard_plan(declared, group, target, tp_rank, tp_size)
        axis = PreparedTesseraBf16Module.axis(len(blobs[group]),
                                            heterogeneous=expert_rungs_mixed(declaration))
        for expert, roles in enumerate(_parsed_experts(blobs[group], declared, group, target, device)):
            axis.put(expert, prepare_tessera_bf16_module(shard_parsed_roles(roles, plan),
                                                         device=device))
        prepared[group] = axis.finish()
    return PreparedTesseraPackedBf16MoeExperts(prepared['w13'], prepared['w2'])


def _compact_role_units(blob, declared_role, target, device, shared_tables=None):
    """Read one projection through the grammar-owned compressed reader."""
    from .scheme import parse_compact_tessera_expert_blob

    return parse_compact_tessera_expert_blob(blob, declared_role, target, device=device,
                                             shared_tables=shared_tables)


def _compact_expert_units(blob, declared_role, plan, target, *, device, family,
                          scratch=None, shared_tables=None):
    """ONE projection container -> this rank's ``(role, WindowGemvUnit)``.

    Each load callback carries one projection, so the boundary must return
    exactly one role and it must be the declared member; the plan's own cut
    is applied through ``prepare_window_compact`` (via the dense lane's
    ``_role_cut``, one home for the plan-to-cut mapping), which validates it
    with ``slicing``'s predicates. Wire validation belongs to the shared reader.
    """
    from ..compact_prep import prepare_window_compact
    from .native_window import _role_cut

    roles = _compact_role_units(blob, declared_role, target, device, shared_tables)
    declared = declared_role["roles"][0][0]
    if len(roles) != 1 or roles[0][0] != declared:
        raise ValueError(
            f"{target}: the projection container carries "
            f"{[name for name, _ in roles]} roles; this callback declared the "
            f"single projection {declared!r}")
    name, wire = roles[0]
    return name, prepare_window_compact(
        wire, device=device, family=family, scratch=scratch,
        **_role_cut(plan, name))



def _mixed_axis_word_runs(declared, plans, *, tail=None, slots=None):
    """Exact flat word/run sizes per (group, part, expert) for a mixed stack.

    The sizes are the wire's own arithmetic, read off the DECLARED rungs and
    this rank's shard plan -- and ``WindowUnitAxis.put`` re-validates every
    unit's words and runs against them, so a declared size is a binding check,
    never a tolerated guess.  Per unit: the grammar's canonical schedule over
    the unit's SOURCE columns (``grammar.bresenham_rate_schedule`` of the
    per-code root, capped at the routed window lane's own rate bound), cut to
    the rank's column range where the plan cuts one.  A slice aligned to whole
    quota superblocks is exact for every legal placement -- the manifest
    enforces exactly ``grammar.superblock_quota_ok`` on the wire -- and any
    other slice carries the writer's canonical placement, which the put-time
    check makes binding; the exporter independently refuses a non-aligned
    importance placement whose sizes would differ, before the shard write.
    ``w13`` is row-cut only and keeps the whole schedule; code rows pad to
    whole 512-row tiles, the last cut to whole ``tail`` rows
    (``window_layout.tiled_rows``), so words = ``tiled_rows * sum(local
    rates) / 32`` and runs are one per distinct local rate.

    Returns ``{group: {part: [(words, runs) per expert]}}``, or ``None`` when
    no group is mixed -- a uniform stack predeclares nothing and keeps the
    legacy rectangular allocation.
    """
    if not any(expert_rungs_mixed(declared["groups"][g]) for g in MOE_GROUPS):
        return None
    from fractions import Fraction

    from ..alphabet import grid_for_name
    from ..compact_prep import WINDOW_GEMM_RATE_MAX
    from ..grammar import bresenham_rate_schedule
    from ..window_layout import TILE_ROWS, tiled_rows
    from .sharding import AXIS_COLUMNS, AXIS_ROWS

    sizes = {}
    for group in MOE_GROUPS:
        group_decl = declared["groups"][group]
        matrix = group_decl.get("expert_role_q256")
        if matrix is None:
            continue
        arity = int(grid_for_name(group_decl["grid"]).arity)
        columns = int(group_decl["columns"])
        plan = plans[group]
        out = {}
        for index, (name, role_rows) in enumerate(group_decl["roles"]):
            name = str(name)
            if plan.axis is None:
                rows_local, c0, c1 = int(role_rows), 0, columns
            elif plan.axis == AXIS_ROWS:
                shard = plan.role(name)
                rows_local, c0, c1 = shard.hi - shard.lo, 0, columns
            else:
                if plan.axis != AXIS_COLUMNS:
                    raise ValueError(
                        f"the {group} plan cuts axis {plan.axis!r}; a routed group cuts rows "
                        "(w13) or columns (w2) only")
                shard = plan.role(name)
                rows_local, c0, c1 = int(role_rows), shard.lo, shard.hi
            if rows_local % arity:
                raise ValueError(
                    f"{group} role {name!r}: this rank's {rows_local} row(s) do not divide "
                    f"into whole {arity}-row codes; the cut is not one the wire can start from")
            held = tiled_rows(rows_local // arity, TILE_ROWS if tail is None else tail)
            per_expert = []
            for e in range(len(matrix)) if slots is None else slots:
                root = Fraction(int(matrix[e][index]) * arity, 256)
                local = bresenham_rate_schedule(root, columns,
                                                cap=WINDOW_GEMM_RATE_MAX)[c0:c1]
                per_expert.append((held * sum(local) // 32, len(set(local))))
            out[name] = per_expert
        sizes[group] = out
    return sizes


def _require_cuda_load(device, target):
    if device.type != "cuda":
        raise ValueError(f"{target}: the routed class lane requires a CUDA load device; got {device}")


class _RankLocalPackedIntake:
    """Load storage-ordered expert projections into one exact packed axis."""

    def __init__(self, declared, target, device, tp_rank, tp_size, *, slots=None, classes=None):
        from ..native_window_moe import WindowUnitAxis
        from .flags import latched_bool

        self.declared, self.target, self.device = declared, target, device
        self.experts = declared["experts"] if slots is None else len(slots)
        self.classes = declared["expert_classes"] if classes is None else classes
        family = declared['family']
        if family not in (TESSERA_FP8, TESSERA_BF16):
            raise ValueError(f"{target}: packed routed intake has no {family} decoder")
        self.native_library = declared["native_library"]
        self.routed_family = "value" if family == TESSERA_BF16 else "e4m3"
        self.plans = {g: _packed_group_shard_plan(declared, g, target, tp_rank, tp_size)
                      for g in MOE_GROUPS}
        self.roles = {g: expert_role_declarations(declared['groups'][g]) for g in MOE_GROUPS}
        self._has_loaded = False
        self._scratch = {}
        rungs = stack_effective_rungs(declared)
        self._non_uniform = len(rungs) > 1
        mx = declared.get("plane") == "MX"
        requested = _piece_major_requested()
        if (self._non_uniform or mx) and requested:
            raise ValueError(
                f"{target}: {ENV_PIECE_MAJOR} supports one-run rate-4 CHANNEL stacks only; "
                "a non-uniform class stack or E4M3 MX must use the common packed word layout")
        # Only the native E4M3 MMA reader accepts piece-major words, and its MX entry reads legacy words.
        # The first wire load supplies the device that selects the reader.
        self._piece_major = (declared.get("activation_contract") != FP8_T2 and rungs == [1024]
                             and family == TESSERA_FP8 and not mx and
                             latched_bool(ENV_PIECE_MAJOR, default=True, meaning="the routed piece-major layout"))
        if len(self.roles['w13']) != 2:
            raise ValueError(f"{target}: routed w13 must carry gate and up")
        word_runs = _mixed_axis_word_runs(declared, self.plans, slots=slots)
        widths = {}
        if declared.get("plane") == "MX":
            require_mx_classes(declared["expert_classes"], declared["hidden_size"],
                               declared["intermediate_size"] // tp_size, target, None)
            self._scales = [c["scale_group_k"] for c in declared["expert_classes"]
                            for _ in range(c["start"], c["end"])]
            for group, roles in self.roles.items():
                widths[group] = {role["roles"][0][0]: [c["scale_group_k"][group][i] for c in self.classes
                                                        for _ in range(c["start"], c["end"])]
                                 for i, role in enumerate(roles)}
        self.axis = {g: WindowUnitAxis(
            self.experts, tuple(str(role['roles'][0][0]) for role in self.roles[g]),
            family=self.routed_family, scale_group_ks=widths.get(g),
            word_runs=None if word_runs is None else word_runs.get(g)) for g in MOE_GROUPS}

    def placed_projections(self) -> int:
        return sum(axis.filled() for axis in self.axis.values())

    def resident_bytes(self) -> int:
        return sum(axis.resident_bytes() for axis in self.axis.values())

    def load(self, group, index, expert, wire, *, device, slot=None):
        device = torch.device(device)
        if self._has_loaded and device != self.device:
            raise ValueError(f'{self.target}: packed intake cannot change device after loading starts')
        self.device = device
        logical_expert = self.declared['expert_ids'][expert]
        width = dict(scale_group_k=self._scales[expert][group]) if self.declared.get("plane") == "MX" else {}
        target = f'{self.target} {group} expert {logical_expert} (storage {expert})'
        _require_cuda_load(device, target)
        if not self._has_loaded:
            from . import rdna_target as rd_target

            if width and device.type == "cuda":
                from .backend import probed_platform_token

                require_mx_classes(self.declared["expert_classes"], self.declared["hidden_size"],
                                   self.declared["intermediate_size"], target, probed_platform_token(device))
            if rd_target.is_rdna_device(device):
                # Option 2 (architecture-portable checkpoint wires): RDNA intake
                # re-packs cleanly from the portable wire without rejecting NVIDIA
                # routed_native_library tokens; per-platform RDNA resident pricing
                # lives in tessera.resident_pricing.
                if _piece_major_requested():
                    raise ValueError(
                        f"{self.target}: {ENV_PIECE_MAJOR} is not supported with RDNA register-direct"
                    )
                rd_target.require_rdna_device(device, self.target)
                self._piece_major = False
            elif self.declared["activation_contract"] == FP8_T2:
                _require_regdirect_device(device, self.target)
            else:
                from ..routed_fused import library_for_device, library_mma8
                library = library_for_device(self.routed_family, device, native_library=self.native_library, target=self.target)
                self._piece_major = self._piece_major and library_mma8(library)
        blob = wire.detach().cpu().contiguous().numpy().tobytes()
        name, unit = _compact_expert_units(
            blob, expert_role_declarations(self.declared['groups'][group], expert=expert,
                                           logical=logical_expert, stack=self.declared['source_target'], **width)[index],
            self.plans[group], target, device=device,
            family=self.routed_family, scratch=self._scratch,
            shared_tables=checkpoint_shared_tables())
        from ..kernel_window_gemv import WORD_LAYOUT_PIECE_MAJOR, piece_major_eligible
        if self._piece_major and piece_major_eligible(unit.rep):
            unit = replace(unit, rep=unit.rep.with_word_layout(WORD_LAYOUT_PIECE_MAJOR))
        self.axis[group].put(name, expert if slot is None else slot, unit)
        self._has_loaded = True

    def finish(self, w13_lengths, w2_lengths):
        from ..native_window_moe import PackedWindowMoeBundles
        from ..window_gemm_grouped import prepare_grouped_window_gemm_from_soa

        validate_moe_wire_lengths(w13_lengths, w2_lengths,
            experts=self.experts, partial_stack=self.experts < self.declared['experts'],
            stride13=self.declared['groups']['w13']['wire_stride'],
            stride2=self.declared['groups']['w2']['wire_stride'])
        soa = {g: self.axis[g].finish() for g in MOE_GROUPS}
        self._scratch.clear()
        names = {g: [str(role['roles'][0][0]) for role in self.roles[g]] for g in MOE_GROUPS}

        def bundle(group, part):
            slot = soa[group][part]
            return prepare_grouped_window_gemm_from_soa(
                words_all=slot["words"], table_all=slot["table"],
                codes_all=slot["codes"], native_all=slot["native"],
                scale_all=slot["scale"], runs_all=slot["runs"], mx_scale_all=slot.get("mx_scale"),
                scale_group_k=slot.get("scale_group_k"), expert_scale_group_ks=slot.get("expert_scale_group_ks"),
                init_all=slot["init"], has_init=slot["has_init"],
                word_off=slot["word_off"], tile_words=slot["tile_words"],
                total_words=slot["total_words"], run_off=slot["run_off"],
                perm_all=slot["perm"], rows=slot["rows"], cols=slot["cols"],
                experts=self.experts, window_bits=slot["window_bits"],
                family=self.routed_family, word_layout=str(slot.get("word_layout", "legacy")))

        self.axis = {}
        return PackedWindowMoeBundles(
            gate=bundle('w13', names['w13'][0]), up=bundle('w13', names['w13'][1]),
            down=bundle('w2', names['w2'][0]), family=self.routed_family,
            expert_classes=self.classes, native_library=self.native_library, target=self.target)


def prepare_tessera_moe_experts(blobs: Mapping[str, Sequence[Sequence[bytes]]],
                                declared: Mapping, target: str,
                                device=None) -> PreparedTesseraMoeExperts:
    """``{"w13": [[gate, up]]*E, "w2": [[down]]*E}`` -> the stock per-channel FP8 stack.

    ``declared`` is ``validate_tessera_moe_scheme``'s output.  Every blob is
    parsed against its group's declaration (grid, body, plane, span, roles,
    per-role rung, geometry) before a byte is decoded, so a container that is
    not what the sidecar promised is a refusal rather than a wrong tile.
    """
    device = torch.device("cuda" if device is None else device)
    _require_expert_groups(blobs, declared, target)
    w13, w13_scale = _decode_group(blobs["w13"], declared, "w13", target, device)
    w2, w2_scale = _decode_group(blobs["w2"], declared, "w2", target, device)
    return PreparedTesseraMoeExperts(
        w13_weight=w13.view(torch.float8_e4m3fn), w2_weight=w2.view(torch.float8_e4m3fn),
        w13_weight_scale=w13_scale, w2_weight_scale=w2_scale)


def _bind_module_prefix(layer, prefix: str) -> bool:
    """Give the routed experts layer the module identity its trace needs.

    The route trace names a module by ``layer.prefix`` (``telemetry.py``,
    ``_RouteTrace.count``), and this layer arrives WITHOUT one: vLLM's fused
    MoE takes ``prefix`` as a constructor argument and stores no attribute, so
    every routed dispatch was counted UNNAMED -- ``module_names: []``,
    ``unnamed_modules: 1``, per entry.  That is a missing module identity, not
    an observed collapse: in the one traced fixture the two routed layers carry
    DIFFERENT policies (``TESSERA_FP8`` on L3, ``TESSERA_BF16`` on L4), so the
    entry key separated them by accident.  Nothing guarantees it.  Entries are
    keyed by policy, shape, symbol, decoder and contract, so two routed modules
    of the SAME policy and shape share ONE ENTRY -- and that entry's identity is
    then names-only.  The count does NOT collapse: unnamed objects are still
    counted per distinct private ``id`` (``telemetry.py``), so two live unnamed
    modules read ``modules=2`` with ``unnamed_modules=2`` and an empty
    ``module_names``.  What is lost is which module each was, not how many ran;
    per-module qualification fails because the names are missing, and a lane
    policy is not a substitute for them.

    The builder is handed the module's real name and already prints it in every
    refusal here, so that is the identity it binds -- and ONLY where the layer
    has no name of its own.  A legitimate ``layer.prefix`` that vLLM set (the
    dense ``LinearBase`` path does set one) is somebody else's fact: it is
    preserved, never overwritten, and never merged with ours.

    Returns True when this call wrote the name.
    """
    if not isinstance(prefix, str) or not prefix:
        return False
    existing = getattr(layer, "prefix", None)
    if existing not in (None, ""):
        return False
    try:
        layer.prefix = prefix
    except (AttributeError, TypeError):  # a slotted/immutable layer: no name
        return False
    return True




def _require_eager_selected_context(config, prefix):
    """Keep model and explicit standalone operator eager evidence distinct."""
    model=getattr(config,"model_config",None)
    if model is not None:
        if getattr(model,"enforce_eager",None) is not True:
            raise ValueError(f"{prefix}: research selected experts require enforce_eager")
        return
    # The native whole-operator factory has no ModelConfig: it never loads a
    # model. Its real CompilationConfig explicitly disables both compilation
    # and graph capture. Do not invent a ModelConfig merely to pass this gate.
    from vllm.config.compilation import CompilationMode, CUDAGraphMode
    compilation=getattr(config,"compilation_config",None)
    if (compilation is None or getattr(compilation,"mode",None) is not CompilationMode.NONE
            or getattr(compilation,"cudagraph_mode",None) is not CUDAGraphMode.NONE):
        raise ValueError(f"{prefix}: standalone research selected experts require explicit eager compilation and no CUDA graphs")


def _selected_bf16_apply(x, selected, weights, ids, expert_map, *, layer, prefix):
    """Torch grouped MoE over raw BF16 tiles with separate fp32 row scales.

    ``selected`` is ``PreparedTesseraSelectedBf16MoeExperts``: raw bf16
    ``w13_weight [S, 2N, K]`` / ``w2_weight [S, K, N]`` with fp32
    ``w13_weight_scale [S, 2N, 1]`` / ``w2_weight_scale [S, K, 1]``.  Each
    dot runs over the exact bf16 values (the bf16->fp32 upcast is exact) and
    accumulates in fp32; each row scale multiplies its row of the fp32
    accumulator BEFORE the SwiGLU boundary (w13) or the output (w2).  The
    stock unquantized kernel carries no per-row weight scale, so this route
    owns its dot rather than calling it.  Pure torch: runs on CPU and GPU.

    The runner owns the shared-expert output. This method returns only
    the routed output and does not call the shared-expert coordinator.
    """
    from ..native_window_moe import checked_swiglu_limit

    for field in ('swiglu_alpha', 'swiglu_beta'):
        if getattr(layer, field, None) is not None:
            raise ValueError(
                f"{prefix}: {field} is set; the selected BF16 torch path refuses to "
                "approximate it")
    try:
        limit = checked_swiglu_limit(getattr(layer, 'swiglu_limit', None), where=f"{prefix}: ")
    except GrammarError as exc:
        raise ValueError(str(exc)) from exc
    on_input = bool(getattr(layer, 'apply_router_weight_on_input', False))
    slots = expert_map[ids.long()]
    x2 = x.reshape(-1, x.shape[-1])
    wf = weights.reshape(-1, weights.shape[-1]).float()
    routed = torch.empty((x2.shape[0], wf.shape[1], selected.w2_weight.shape[1]),
                         dtype=torch.bfloat16, device=x.device)
    for s in range(selected.experts):
        rows, routes = torch.where(slots == s)
        if rows.numel() == 0:
            continue
        xs = x2[rows]
        rw = wf[rows, routes].unsqueeze(-1)
        if on_input:
            xs = (xs.float() * rw).to(torch.bfloat16)
        h = (xs.float() @ selected.w13_weight[s].float().t()) * selected.w13_weight_scale[s].t()
        gate, up = h.to(torch.bfloat16).float().chunk(2, dim=-1)
        if limit is not None:
            gate = torch.clamp(gate, max=limit)
            up = torch.clamp(up, min=-limit, max=limit)
        act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
        y = (act.float() @ selected.w2_weight[s].float().t()) * selected.w2_weight_scale[s].t()
        if not on_input:
            y = y * rw
        routed[rows, routes] = y.to(torch.bfloat16)
    out = torch.zeros((x2.shape[0], selected.w2_weight.shape[1]),
                      dtype=torch.float32, device=x.device)
    for route in range(wf.shape[1]):
        out += routed[:, route].float()
    return out.to(x.dtype)


def _require_regdirect_device(device, prefix):
    from ..rdna_regdirect_launch import RDNA_REGDIRECT_PLATFORMS
    from ..regdirect_launch import REGDIRECT_T2_PLATFORM
    from ..routed_fused import regdirect_library_for
    from .backend import backend, probed_platform_token
    from .rdna_target import require_rdna_device

    if backend(torch) == "hip":
        if device is None:
            idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
            device = torch.device("cuda", idx)
        try:
            require_rdna_device(device, f"{prefix}: {FP8_T2}")
        except (RuntimeError, AssertionError) as exc:
            allowed = ", ".join(sorted(RDNA_REGDIRECT_PLATFORMS))
            raise ValueError(f"{prefix}: {FP8_T2} requires ROCm {{{allowed}}}, got {device}") from exc
        return
    try:
        token = probed_platform_token(device)
    except (RuntimeError, AssertionError, ValueError) as exc:
        raise ValueError(f"{prefix}: {FP8_T2} requires NVIDIA {REGDIRECT_T2_PLATFORM}, got {device}") from exc
    regdirect_library_for(token, prefix)


def _require_rdna_routed_t2_stack(hidden, intermediate, classes):
    from fractions import Fraction
    from ..grammar import bresenham_rate_schedule

    if hidden <= 0 or intermediate <= 0 or hidden % 16 or intermediate % 16:
        raise GrammarError(
            f"RDNA routed FP8 T2 requires positive multiples of 16 for hidden ({hidden}) "
            f"and intermediate ({intermediate})"
        )
    for span in classes:
        gate, up = span["q256"]["w13"]
        if gate != up:
            raise GrammarError("register-direct gate and up must share one rate schedule")
        for group, cols in (("w13", hidden), ("w2", intermediate)):
            rung = int(span["q256"][group][0])
            schedule = bresenham_rate_schedule(Fraction(rung, 256), cols, cap=None)
            for start in range(0, cols, 16):
                r0 = schedule[start]
                if not 1 <= r0 <= 8 or any(r != r0 for r in schedule[start:start + 16]):
                    raise GrammarError(
                        f"RDNA register-direct {group} q256={rung}: rate outside 1..8 or changes inside a 16-column group"
                    )


def _routed_owner(prepared, *, two_term, top_k, prefix):
    """``(native, packed)`` owners of a loaded stack: RDNA register-direct, resident CUDA
    two-term or the CUDA class dispatcher.  E4M3 MX serves on RDNA and on the class dispatcher."""
    from . import rdna_target as rd_target

    if rd_target.is_rdna_device(prepared.device):
        from . import rdna_window_dispatch as rd_win

        def warm(device, fam):
            from .. import rdna_quant, rdna_regdirect, rdna_regdirect_bf16

            probe = torch.empty(1, device=device, dtype=torch.bfloat16)
            if fam == "value":
                rdna_regdirect_bf16._extension(probe)
            else:
                rdna_quant._extension(probe)
                rdna_regdirect._extension(probe)

        owner = rd_win.prepare_rdna_window_moe_from_packed(prepared, two_term=two_term, context=prefix, warm=warm)
    elif two_term:
        if any(getattr(getattr(prepared, role, None), "mx_scale_all", None) is not None
               for role in ("gate", "up", "down")):
            raise GrammarError(f"{prefix}: the resident CUDA two-term routed launcher cannot execute E4M3 MX")
        from ..regdirect_op import ResidentRegDirect

        owner = ResidentRegDirect(prepared, top_k)
    else:
        return prepared.adapter(), prepared.native_owner()
    if two_term:
        from .short_conv_profile import install_short_conv_profile_output
        install_short_conv_profile_output()
    return owner, owner


def _require_regdirect_stack(declared, prefix, mode, moe, research_selected):
    from ..fragment_geometry import require_routed_stack
    from .backend import backend

    if mode != MODE_RESIDENT or research_selected is not None:
        raise ValueError(f"{prefix}: {FP8_T2} requires resident routed weights")
    _require_regdirect_device(getattr(moe, "device", None), prefix)
    if _piece_major_requested():
        raise ValueError(f"{prefix}: {FP8_T2} cannot retain {ENV_PIECE_MAJOR} weights")
    parallel = moe.moe_parallel_config
    require_full_activation_k(prefix, FP8_T2, parallel.tp_size > 1)
    check = _require_rdna_routed_t2_stack if backend(torch) == "hip" else require_routed_stack
    check(declared["hidden_size"], declared["intermediate_size"], declared["expert_classes"])


class _RoutedMethod(RdnaRoutingMethod):
    """Share rank ownership, storage order and external top-k dispatch."""

    def _init_experts(self, declared):
        parallel = self.moe.moe_parallel_config
        self._ep_size = int(getattr(parallel, "ep_size", 1))
        rank = getattr(parallel, "ep_rank", None)
        self._ep_rank = 0 if rank is None and self._ep_size == 1 else rank
        require_ep_rank(self._ep_size, self._ep_rank, getattr(parallel, "enable_eplb", False))
        self._use_ep = self._ep_size > 1
        if bool(getattr(parallel, "use_ep", self._use_ep)) != self._use_ep:
            raise ValueError(f"use_ep disagrees with ep_size={self._ep_size}")
        self._routing_config = None if self._use_ep else routing_model_config()
        self._global_experts = self._local_experts = declared["experts"]
        self._local_classes = declared["expert_classes"]
        self._inverse = None
        if not self._use_ep and (len(self._local_classes) > 1 or declared["family"] in (TESSERA_FP8, TESSERA_BF16)):
            self._inverse = inverse_expert_ids(declared["expert_ids"])
        self._expert_inverse = None

    @property
    def supports_eplb(self):
        return False

    @property
    def topk_indices_dtype(self):
        return None

    @property
    def mk_can_overlap_shared_experts(self):
        return False

    def _partition_experts(self, layer, declared, num_experts, extra):
        sources = dict(extra=extra.get("global_num_experts"),
                       layer=getattr(layer, "global_num_experts", None),
                       moe=getattr(self.moe, "num_experts", None))
        counts = [value for value in sources.values() if value is not None]
        if any(type(value) is not int for value in counts):
            raise ValueError(f"global_num_experts must be an integer, got {sources}")
        if len(set(counts)) > 1:
            raise ValueError(f"global_num_experts sources disagree: {sources}")
        global_experts = counts[0] if counts else int(num_experts)
        if global_experts != self._global_experts:
            raise ValueError(f"global_num_experts={global_experts}, sidecar declares {self._global_experts}")
        self._local_experts = int(num_experts)
        self._global_to_local, self._owned_global_ids = ep_map_from_layer(
            getattr(layer, "expert_map", None), global_experts, self._local_experts, self._ep_rank, self._ep_size)
        # The exporter names wire and scale callbacks by global storage slot.
        ids = declared["expert_ids"]
        self._slots = ep_declared_slots(ids, self._global_to_local)
        if self._use_ep:
            self._local_classes, _, self._inverse = ep_slice_expert_classes(
                declared["expert_classes"], ids, self._global_to_local)
        return self._local_experts

    def _local_slot(self, expert_id):
        if type(expert_id) is not int or not 0 <= expert_id < self._global_experts:
            raise ValueError(f"expert id {expert_id!r} is outside the {self._global_experts} declared experts")
        return self._slots.get(expert_id)

    def _finish_experts(self, device):
        self._identity_inverse = self._inverse is None or self._inverse == list(range(self._local_experts))
        if self._inverse is not None:
            self._expert_inverse = torch.tensor(self._inverse, dtype=torch.int32, device=device)

    def _check_expert_ids(self, ids, mapping):
        """Check the original IDs before padding and the entire map before lookup."""
        invalid = ((ids < -1) | (ids >= self._global_experts)).any()
        if mapping is not None:
            if (not isinstance(mapping, torch.Tensor) or mapping.shape != (self._global_experts,)
                    or mapping.dtype not in (torch.int32, torch.int64) or mapping.device != ids.device):
                raise ValueError(f"expert_map must be an int32 or int64 vector of length {self._global_experts} "
                                 f"on {ids.device}")
            invalid |= ((mapping < -1) | (mapping >= self._local_experts)).any()
        if ids.is_cuda:
            torch._assert_async(~invalid, "invalid expert_map or expert IDs")
        elif bool(invalid):
            raise ValueError(f"invalid expert_map or expert IDs outside [-1, {self._global_experts})")

    def _local_routes(self, ids, weights, mapping):
        """Keep each token's slots in order. Zero-weight slots reuse its lowest local ID."""
        if not self._use_ep:
            # The EP1 inverse already maps global IDs to storage.
            local = ids
        elif mapping is None:
            local = ids - self._owned_global_ids[0]
        else:
            safe = ids.clamp(0, self._global_experts - 1)
            local = torch.where(ids >= 0, mapping[safe], -1)
        valid = (local >= 0) & (local < self._local_experts)
        has_local = valid.any(dim=1, keepdim=True)
        remote = ~valid
        donor = local.masked_fill(remote, self._local_experts).amin(dim=1, keepdim=True)
        donor = torch.where(has_local, donor, torch.zeros_like(donor))
        safe_local = torch.where(valid, local, donor).to(ids.dtype).contiguous()
        return safe_local, weights.masked_fill(remote, 0).contiguous(), has_local

    def _run_experts(self, owner, layer, x, ids, weights, limit):
        """Pass only valid storage IDs to native kernels. A negative ID traps on CUDA."""
        mapping = getattr(layer, "expert_map", None)
        mapped = self._use_ep or mapping is not None
        input_weight = bool(getattr(layer, "apply_router_weight_on_input", False))
        if mapped:
            if ids.dtype not in (torch.int32, torch.int64) or not weights.is_floating_point():
                raise ValueError("expert IDs must be int32 or int64 and routing weights must be floating point")
            if ids.device != x.device or weights.device != x.device:
                raise ValueError("expert IDs, routing weights and inputs must share a device")
            if input_weight and ids.shape[1] != 1:
                raise ValueError("apply_router_weight_on_input requires topk=1")
            self._check_expert_ids(ids, mapping)
        x, ids, weights = local_routed_inputs(self.moe, x, ids, weights)
        if mapped:
            ids, weights, has_local = self._local_routes(ids, weights, mapping)
        if self._expert_inverse is not None and not (isinstance(owner, ResidentRdnaMoE) and self._identity_inverse):
            ids = storage_expert_ids(self._expert_inverse, ids)
        out = owner(x, ids, weights, swiglu_limit=limit, apply_router_weight_on_input=input_weight)
        return out.masked_fill(~has_local, 0) if mapped else out


def build_tessera_moe_method(scheme: Mapping, prefix: str, mode: str, layer, *,
                             research_selected: ResearchSelectedMoeConfig | None = None):
    """Construct the one native routed class method over storage-ordered wires."""
    if mode not in MODES:
        raise ValueError(f"unknown residency mode {mode!r}")
    if research_selected is not None and not isinstance(research_selected, ResearchSelectedMoeConfig):
        raise ValueError("research_selected requires an explicit ResearchSelectedMoeConfig")
    declared = validate_tessera_moe_scheme(scheme, prefix)
    two_term = declared["activation_contract"] == FP8_T2
    if two_term:
        _require_regdirect_stack(declared, prefix, mode, layer.moe_config, research_selected)
    else:
        require_activation_execution(declared, prefix)
    family = declared["family"]
    from .scheme import refuse_a_family_with_no_expert_route
    refuse_a_family_with_no_expert_route(family, prefix)
    if family not in (TESSERA_FP8, TESSERA_BF16):
        raise ValueError(f"{prefix}: the routed class method has no {family} window decoder")
    if getattr(layer.moe_config, 'has_bias', False):
        raise ValueError(f"{prefix}: native WINDOW classes do not execute expert bias")
    _bind_module_prefix(layer, prefix)
    from .backend import require_platform_backs
    from .contract import PAYLOAD_FAMILY_BY_ROUTE
    from .telemetry import record_platform

    require_platform_backs(PAYLOAD_FAMILY_BY_ROUTE[family], f"tessera target {prefix!r}")
    record_platform()
    if mode != MODE_RESIDENT:
        raise ValueError(f"{prefix}: routed class weights require {MODE_RESIDENT!r} residency")
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
    from vllm.model_executor.utils import set_weight_attrs

    groups = declared["groups"]

    class TesseraMoEMethod(_RoutedMethod, FusedMoEMethodBase):
        note_dispatch = None

        def __init__(self, moe):
            super().__init__(moe)
            self._mode = mode if research_selected is None else 'research_selected'
            self._research_phase = 'new'
            self._packed = self._native = self._rank_local_intake = None
            self.fp8_backend = self.bf16_backend = self.experts_cls = None
            self._tp_size = (int(moe.moe_parallel_config.tp_size) if research_selected is None
                             else research_selected.expected_tensor_parallel_size)
            if not moe.is_act_and_mul:
                raise ValueError(f"{prefix}: routed class execution requires gated gate/up experts")
            if research_selected is not None:
                from vllm.config import get_current_vllm_config
                _require_eager_selected_context(get_current_vllm_config(), prefix)
                self._require_research_parallel_contract()
            self._tp_rank = int(moe.moe_parallel_config.tp_rank)
            self._init_experts(declared)

        def _require_research_parallel_contract(self):
            parallel = self.moe.moe_parallel_config
            expected_tp = research_selected.expected_tensor_parallel_size
            if (type(parallel.tp_size) is not int or parallel.tp_size != expected_tp
                    or any(type(getattr(parallel, field, None)) is not int
                           or getattr(parallel, field) != 1
                           for field in ('ep_size', 'dp_size', 'pcp_size', 'sp_size'))
                    or type(getattr(parallel, 'tp_rank', None)) is not int
                    or not 0 <= parallel.tp_rank < expected_tp
                    or getattr(parallel, 'use_ep', None) is not False
                    or getattr(parallel, 'enable_eplb', None) is not False):
                raise ValueError(f"{prefix}: research selected classes require explicit "
                                 f"TP{expected_tp}/EP1/DP1/PCP1/SP1 and no EP/EPLB")
            if getattr(self.moe, 'defer_moe_finalize', False):
                raise ValueError(f"{prefix}: research selected classes refuse deferred finalize")
            if expected_tp > 1 and getattr(self.moe, 'skip_final_all_reduce', False):
                raise ValueError(f"{prefix}: selected TP2 requires the stock final all-reduce")

        def create_weights(self, layer, num_experts, hidden_size,
                           intermediate_size_per_partition, params_dtype, **extra):
            if self._research_phase != 'new':
                raise RuntimeError(f"{prefix}: routed class owner is already constructed")
            experts = self._partition_experts(layer, declared, num_experts, extra)
            if int(hidden_size) != int(declared["hidden_size"]):
                raise ValueError(f"{prefix}: hidden_size disagrees with the routed scheme")
            full_intermediate = int(declared["intermediate_size"])
            if (full_intermediate % self._tp_size
                    or int(intermediate_size_per_partition) != full_intermediate // self._tp_size):
                raise ValueError(f"{prefix}: intermediate_size_per_partition disagrees with "
                                 f"the scheme at TP{self._tp_size}")
            n_cols = full_intermediate // self._tp_size
            w13_wire = torch.nn.Parameter(torch.empty(0, dtype=torch.uint8), requires_grad=False)
            w2_wire = torch.nn.Parameter(torch.empty(0, dtype=torch.uint8), requires_grad=False)
            self._rank_local_intake = _RankLocalPackedIntake(
                declared, prefix, w13_wire.device, self._tp_rank, self._tp_size,
                slots=self._slots, classes=self._local_classes)
            layer.register_parameter("w13_wire", w13_wire)
            layer.register_parameter("w2_wire", w2_wire)
            set_weight_attrs(w13_wire, {"weight_loader": self._load_wire})
            set_weight_attrs(w2_wire, {"weight_loader": self._load_wire})
            layer.tessera_w13_wire_len = torch.zeros(experts, W13_PROJECTIONS, dtype=torch.long)
            layer.tessera_w2_wire_len = torch.zeros(experts, dtype=torch.long)
            self._w13_len, self._w2_len = layer.tessera_w13_wire_len, layer.tessera_w2_wire_len
            self._wire_ids = {'w13': id(w13_wire), 'w2': id(w2_wire)}
            layer.w13_input_scale = layer.w2_input_scale = None
            layer.tessera_mode, layer.tessera_family = self._mode, family
            layer.tessera_structure = declared["structure"]
            layer.tessera_activation_contract = declared["activation_contract"]
            layer.tessera_rows, layer.tessera_columns = 2 * n_cols, int(hidden_size)
            layer.tessera_routed_groups = routed_group_record(declared, int(hidden_size), n_cols, experts)
            self._research_phase = 'loading'

        def _load_wire(self, param, loaded_weight, weight_name, shard_id, expert_id,
                       return_success=False):
            group, index = SHARD_TO_GROUP.get(str(shard_id), (None, None))
            if group is None:
                raise ValueError(f"{prefix}: shard_id {shard_id!r} does not name an expert projection")
            if self._research_phase != 'loading':
                raise RuntimeError(f"{prefix}: routed class owner is not loading")
            slot = self._local_slot(expert_id)
            if slot is None:
                return False if return_success else None
            if id(param) != self._wire_ids[group]:
                raise ValueError(f"{prefix}: wire parameter does not belong to group {group}")
            previous = self._w13_len[slot, index] if group == 'w13' else self._w2_len[slot]
            if int(previous) != 0:
                raise ValueError(f"{prefix}: storage expert {expert_id} shard {shard_id} already loaded")
            blob = loaded_weight.reshape(-1)
            if blob.dtype != torch.uint8:
                raise ValueError(f"{prefix}: expert wire must be uint8, got {blob.dtype}")
            length, stride = int(blob.numel()), int(groups[group]["wire_stride"])
            if length == 0 or length > stride:
                raise ValueError(f"{prefix}: {length}-byte expert wire does not fit wire_stride={stride}")
            try:
                device = param.device
                if device.type != 'cuda' and torch.cuda.is_available():
                    device = torch.device('cuda', torch.cuda.current_device())
                self._rank_local_intake.load(group, index, expert_id, blob, device=device, slot=slot)
            except Exception:
                self._research_phase = 'failed'
                self._rank_local_intake = None
                raise
            previous.fill_(length)
            return True if return_success else None

        def process_weights_after_loading(self, layer):
            if self._research_phase != 'loading':
                raise RuntimeError(f"{prefix}: routed class owner is not loading")
            self._research_phase = 'failed'
            intake, self._rank_local_intake = self._rank_local_intake, None
            prepared = intake.finish(self._w13_len, self._w2_len)
            self._native, self._packed = _routed_owner(prepared, two_term=two_term,
                                                       top_k=self.moe.experts_per_token, prefix=prefix)
            self._finish_experts(self._packed.device)
            del layer.w13_wire, layer.w2_wire
            layer.tessera_w13_wire_len = layer.tessera_w2_wire_len = None
            self._w13_len = self._w2_len = self._wire_ids = None
            layer.tessera_decoder = self._native.launch_pair[1]
            layer.tessera_backend = 'native'
            self._research_phase = 'ready'
            self._bind_routing(layer, self._native)
            if self.note_dispatch:
                dtype = _dispatch_table_dtype(self._native, family)
                self.note_dispatch(prefix, *self._native.launch_pair, record_platform(), dtype)

        def get_fused_moe_quant_config(self, layer):
            return None

        def resident_tensors(self, layer):
            if self._packed is not None:
                for name, tensor in named_resident_tensors(self._packed, 'tessera_packed'):
                    if tensor.numel() or name not in ("tessera_packed.dispatch.empty",
                                                      "tessera_packed.routed_classes.empty_scale"):
                        yield name, tensor
            if self._expert_inverse is not None:
                yield 'tessera_expert_inverse', self._expert_inverse

        def research_resident_bytes(self):
            if research_selected is None or self._research_phase != 'ready':
                raise RuntimeError(f"{prefix}: research class owner is not ready")
            return self._packed.resident_bytes() + self._expert_inverse.untyped_storage().nbytes()

        def apply(self, layer, x, topk_weights, topk_ids, shared_experts,
                  shared_experts_input):
            if self._research_phase != 'ready':
                raise RuntimeError(f"{prefix}: routed class weights have not finished loading")
            if x.ndim != 2 or x.shape[1] != int(declared['hidden_size']):
                raise ValueError(f"{prefix}: native input must be [tokens, {declared['hidden_size']}]")
            if topk_ids.dtype not in (torch.int32, torch.int64) or not topk_weights.is_floating_point():
                raise ValueError(f"{prefix}: native routing needs integer IDs and floating weights")
            if any(t.device != self._packed.device for t in (x, topk_ids, topk_weights)):
                raise ValueError(f"{prefix}: routing and packed classes must share one device")
            limit = self._forward_limit(layer)
            require_routing_shape(self.moe, x, topk_ids, topk_weights)
            if x.shape[0] == 0:
                return x.new_empty((0, int(declared['hidden_size'])))
            with torch.profiler.record_function(_profiler_label(self._native)):
                out = self._run_experts(self._native, layer, x.contiguous(), topk_ids, topk_weights, limit)
            self._record(layer, x)
            return out

        def apply_monolithic(self, layer, x, router_logits, input_ids=None):
            options = self._require_routing(layer)
            limit = self._forward_limit(layer)
            inverse = None if self._identity_inverse else self._expert_inverse
            with torch.profiler.record_function(_profiler_label(self._native)):
                out = self._native.apply_monolithic(x, router_logits, swiglu_limit=limit,
                                                    expert_inverse=inverse, **options)
            if x.shape[0]:
                self._record(layer, x)
            return out

        def _forward_limit(self, layer):
            from ..native_window_moe import checked_swiglu_limit

            if research_selected is not None:
                self._require_research_parallel_contract()
                if self.moe.moe_parallel_config.tp_rank != self._tp_rank:
                    raise ValueError(f"{prefix}: research rank changed after construction")
            activation = getattr(layer, 'activation', 'silu')
            if str(getattr(activation, 'value', activation)).lower() != 'silu':
                raise ValueError(f"{prefix}: routed classes serve silu only")
            for field in ('swiglu_alpha', 'swiglu_beta'):
                if getattr(layer, field, None) is not None:
                    raise ValueError(f"{prefix}: {field} is not served by the routed class kernel")
            try:
                return checked_swiglu_limit(getattr(layer, 'swiglu_limit', None), where=f"{prefix}: ")
            except GrammarError as exc:
                raise ValueError(str(exc)) from exc

        def _record(self, layer, x):
            try:
                symbol, decoder = self._native.launch_pair
                emit_route(layer, kind="moe", policy=f"{family}:{layer.tessera_mode}",
                           symbol=symbol, tile_m=0,
                           shape=route_shape(x, layer.tessera_rows, layer.tessera_columns),
                           contract=layer.tessera_activation_contract, state="served", reason=None,
                           decoder=decoder, kernel_schedule=symbol)
            except Exception:  # telemetry must not break a request
                pass

    return TesseraMoEMethod(layer.moe_config)
