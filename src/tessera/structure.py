"""The unit structure: a dense Linear or a routed MoE projection, and its expert groups.

Both structures use the same served E2M1x2 recipe. These core names let
``export`` and ``cached_unit`` select the recipe without a serving import.
Historical producer packages keep that import boundary.
"""
from __future__ import annotations

from .source_descriptor import DEFAULT_LAYOUT

STRUCTURE_DENSE = "dense"
STRUCTURE_ROUTED_MOE = "routed_moe"
STRUCTURES = (STRUCTURE_DENSE, STRUCTURE_ROUTED_MOE)
STRUCTURE_EMBEDDING = "embedding_gather"

#: THE TWO EXPERT GROUPS, AND WHY THERE ARE EXACTLY TWO.  vLLM's
#: ``RoutedExperts`` holds an expert's gate and up in ONE ``w13`` matrix
#: (gate at rows ``[0:N]``, up at ``[N:2N]`` -- ``RoutedExperts._load_w13``
#: narrows on ``shard_id``) and its down alone in ``w2``.  A Tessera MoE
#: checkpoint therefore writes one fused container per projection per expert.
#: The group's containers stack into the tile the kernel reads, with the same
#: members in the same order.  ``MOE_GROUP_SHARDS`` is the runtime's own
#: shard vocabulary for each group, in the row order the group stacks; a
#: producer reads the order off this table instead of restating it.
MOE_GROUPS = ("w13", "w2")
MOE_TP_AXES = {"w13": "column", "w2": "row"}
MOE_GROUP_SHARDS: dict[str, tuple[str, ...]] = {"w13": ("w1", "w3"), "w2": ("w2",)}
#: How many projection containers each group holds. DERIVED from the shard table,
#: never a second literal: the members of a group are exactly the shards the
#: runtime loads into it.
MOE_GROUP_ROLES: dict[str, int] = {g: len(s) for g, s in MOE_GROUP_SHARDS.items()}

#: The canonical wire role for each runtime shard. Source checkpoints may
#: spell their tensors with either vocabulary, but wire roles are descriptive.
#: The exporter and sidecar reader share this table so a self-consistent pair
#: of sidecar and blobs cannot reinterpret the runtime's gate/up row order.
MOE_SHARD_PROJECTIONS = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}

ROUTED_UNIT_ASSIGNMENT = {
    "schema": "tessera.routed-unit-assignment.v1",
    "plannable_unit": "expert_projection",
    "plan_field": "unit_q256",
    "q256_spelling": "int_or_per_role_or_expert_role_matrix",
    "production_admission": "requires_lane_qualification",
}

STRUCTURE_TIED_VOCAB = "tied_vocab"
EMBEDDING_WEIGHTS = DEFAULT_LAYOUT.embedding_weights
EMBEDDING_OWNERS = tuple(name.removesuffix(".weight") for name in EMBEDDING_WEIGHTS)
VOCAB_OWNER = EMBEDDING_OWNERS[0]
#: Where a passthrough input embedding table is served: mapped pinned host memory, or device memory.
EMBED_PLACEMENTS = ("host_pinned", "device")


# Column-parallel layers cut output rows. Row-parallel layers cut input columns.
TP_AXES = ("column", "row", "none")


def declared_tp_axis(record, target, *, group=None, vocab=False):
    """Return the declared axis. Older checkpoints can omit it."""
    if "tp_axis" not in record:
        return None
    axis = record["tp_axis"]
    if type(axis) is not str or axis not in TP_AXES:
        raise ValueError(f"{target}: tp_axis {axis!r} is not one of {TP_AXES}")
    if group is not None:
        if axis != MOE_TP_AXES[group]:
            raise ValueError(f"{target} group {group}: tp_axis must be {MOE_TP_AXES[group]!r}, got {axis!r}")
    elif (vocab or record.get("structure") in (STRUCTURE_EMBEDDING, STRUCTURE_TIED_VOCAB)
          or target.split(".")[-1] == "lm_head") and axis != "column":
        raise ValueError(f"{target}: a vocab-parallel owner cuts its vocabulary rows, so its tp_axis "
                         f"is 'column', not {axis!r}")
    return axis


def is_embedding_weight(name: str) -> bool:
    return name in EMBEDDING_WEIGHTS


def embedding_owner(name: str) -> str:
    if not is_embedding_weight(name):
        raise ValueError(f"{name}: expected an input embedding weight in {EMBEDDING_WEIGHTS}")
    return name.removesuffix(".weight")
