"""Translate global storage, router IDs and rank-local expert slots."""

from .expert_classes import inverse_expert_ids, normalize_expert_classes


def require_ep_rank(ep_size: int, ep_rank: int, enable_eplb: bool = False) -> None:
    if enable_eplb:
        raise ValueError("enable_eplb requires redundant physical experts, which Tessera cannot serve")
    if type(ep_size) is not int or ep_size < 1:
        raise ValueError(f"ep_size must be a positive integer, got {ep_size!r}")
    if type(ep_rank) is not int or not 0 <= ep_rank < ep_size:
        raise ValueError(f"ep_rank {ep_rank!r} is outside [0, ep_size={ep_size})")


def validate_ep_topology(global_experts: int, ep_size: int, ep_rank: int, *,
                         local_experts: int | None = None, enable_eplb: bool = False) -> tuple[int, int]:
    """Return the contiguous global interval when the runtime supplies no map."""
    require_ep_rank(ep_size, ep_rank, enable_eplb)
    if type(global_experts) is not int or global_experts <= 0 or global_experts % ep_size:
        raise ValueError(f"global_experts={global_experts!r} must be positive and divisible by ep_size={ep_size}")
    count = global_experts // ep_size
    if local_experts is not None and (type(local_experts) is not int or local_experts != count):
        raise ValueError(f"local_experts={local_experts!r} disagrees with {global_experts} experts at EP{ep_size}")
    return ep_rank * count, (ep_rank + 1) * count


def ep_map_from_layer(expert_map, global_experts: int, local_experts: int, ep_rank: int,
                      ep_size: int) -> tuple[dict[int, int], tuple[int, ...]]:
    """Return ownership in both directions. A map can distribute a remainder."""
    if expert_map is None:
        start, end = validate_ep_topology(global_experts, ep_size, ep_rank, local_experts=local_experts)
        ids = tuple(range(start, end))
        return {eid: local for local, eid in enumerate(ids)}, ids

    import torch

    require_ep_rank(ep_size, ep_rank)
    if (type(global_experts) is not int or global_experts < ep_size
            or type(local_experts) is not int or not 0 < local_experts <= global_experts):
        raise ValueError("invalid global_experts or local_experts for expert_map")
    count, remainder = divmod(global_experts, ep_size)
    if local_experts not in (count, count + bool(remainder)):
        raise ValueError(f"local_experts={local_experts} disagrees with {global_experts} experts at EP{ep_size}")
    if (not isinstance(expert_map, torch.Tensor) or expert_map.shape != (global_experts,)
            or expert_map.dtype not in (torch.int32, torch.int64)):
        raise ValueError(f"expert_map must be an int32 or int64 vector of length {global_experts}")
    owned = {eid: local for eid, local in enumerate(expert_map.tolist()) if local != -1}
    if sorted(owned.values()) != list(range(local_experts)):
        raise ValueError("expert_map must contain each local ID exactly once and -1 for every remote expert")
    return owned, tuple(sorted(owned, key=owned.get))


def ep_declared_slots(expert_ids, owned) -> dict[int, int]:
    """Map each owned checkpoint slot to its position in the local packed axes."""
    slots = (s for s, eid in enumerate(expert_ids) if eid in owned)
    return {slot: local for local, slot in enumerate(slots)}


def ep_slice_expert_classes(declared_classes, declared_expert_ids, owned_global_to_local
                            ) -> tuple[list[dict], list[int], list[int] | None]:
    """Keep class order. Both permutations use rank-local coordinates."""
    inverse_expert_ids(declared_expert_ids)
    classes = normalize_expert_classes(declared_classes, len(declared_expert_ids))
    local, storage = [], []
    for span in classes:
        start = len(storage)
        storage.extend(owned_global_to_local[e] for e in declared_expert_ids[span["start"]:span["end"]]
                       if e in owned_global_to_local)
        if len(storage) > start:
            local.append(dict(span, start=start, end=len(storage)))
    if len(storage) != len(owned_global_to_local):
        raise ValueError("expert_map contains an undeclared global expert")
    inverse = inverse_expert_ids(storage)
    if len(local) == 1 and inverse == list(range(len(storage))):
        inverse = None
    return local, storage, inverse


def ep_filter_layouts(layouts, ep_size: int, ep_rank: int, global_experts: int, *,
                      expert_ids=None, expert_map=None) -> tuple[list[dict], dict[int, int]]:
    """Relabel checkpoint storage slots after selecting by global router ID."""
    if expert_map is None:
        start, end = validate_ep_topology(global_experts, ep_size, ep_rank)
        count = end - start
    else:
        count = int((expert_map >= 0).sum())
    owned, _ = ep_map_from_layer(expert_map, global_experts, count, ep_rank, ep_size)
    ids = list(range(global_experts)) if expert_ids is None else expert_ids
    if len(inverse_expert_ids(ids)) != global_experts:
        raise ValueError("expert_ids must cover global_experts")
    slots = ep_declared_slots(ids, owned)
    result = []
    for layout in layouts:
        slot = layout["expert"]
        if type(slot) is not int or not 0 <= slot < global_experts:
            raise ValueError(f"layout expert {slot!r} is outside the global stack")
        if slot in slots:
            result.append(dict(layout, expert=slots[slot]))
    return result, owned


def ep_stack(layouts, experts, classes, ep_size, ep_rank, expert_ids, expert_map):
    """Select the local units, storage classes and inverse for resident pricing."""
    ids = list(range(experts)) if expert_ids is None else expert_ids
    cuts, owned = ep_filter_layouts(layouts, ep_size, ep_rank, experts, expert_ids=ids, expert_map=expert_map)
    local, _, inverse = ep_slice_expert_classes(classes, ids, owned)
    return cuts, len(owned), local, inverse
