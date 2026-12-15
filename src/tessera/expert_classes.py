"""CPU owner of routed expert class coordinates and schedule validation.

Maps index storage slots; source and plan identities always use global ids.
Class profiles follow the schema's w13 (gate, up), w2 (down) projection order.
"""
from __future__ import annotations

import re
from collections.abc import Mapping

from .e2m1_scale_groups import E2M1_SCALE_GROUPS
from .manifest import MX_SCALE_GROUP_KS
from .structure import MOE_GROUP_ROLES

_CLASS_WIDTHS = tuple(sorted(set(E2M1_SCALE_GROUPS).union(MX_SCALE_GROUP_KS)))

_OPTIONAL_PROFILES = ("table_keys", "scale_group_k")


def _integer(value, name, target, *, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{target}: {name} must be an integer >= {minimum}, got {value!r}")
    return value


def inverse_expert_ids(expert_ids) -> list[int]:
    """Validate a strict storage-to-global bijection and invert it once."""
    if not isinstance(expert_ids, (list, tuple)) or not expert_ids:
        raise ValueError("expert_ids must be a nonempty integer bijection")
    inverse = [-1] * len(expert_ids)
    for storage, original in enumerate(expert_ids):
        _integer(original, f"expert_ids[{storage}]", "expert_ids")
        if original >= len(inverse) or inverse[original] != -1:
            raise ValueError("expert_ids must be a bijection over [0, experts): duplicate or out-of-range id")
        inverse[original] = storage
    return inverse


def _profile(values, field, target):
    if not isinstance(values, Mapping) or set(values) != set(MOE_GROUP_ROLES):
        raise ValueError(f"{target}: class {field} must declare exactly w13 and w2")
    result = {}
    for group, arity in MOE_GROUP_ROLES.items():
        row = values[group]
        if not isinstance(row, (list, tuple)) or len(row) != arity:
            raise ValueError(f"{target}: class {field} {group} must have {arity} projection(s)")
        if field == "table_keys":
            if any(type(k) is not str or not re.fullmatch("[0-9a-f]{64}", k) for k in row):
                raise ValueError(f"{target}: table_keys.{group} requires lowercase SHA-256 hex digests")
            result[group] = list(row)
        elif field == "scale_group_k":
            if any(type(k) is not int or k not in _CLASS_WIDTHS for k in row):
                raise ValueError(f"{target}: scale_group_k.{group} requires integers in {_CLASS_WIDTHS}")
            if group == "w13" and row[0] != row[1]:
                raise ValueError(f"{target}: scale_group_k.w13 must match for gate and up, got {row}")
            result[group] = list(row)
        else:
            result[group] = [_integer(r, f"q256.{group}[{j}]", target, minimum=1) for j, r in enumerate(row)]
    return result


def class_scale_group_reason(classes, hidden, intermediate, *, allowed=E2M1_SCALE_GROUPS):
    """Check the columns of the whole stack or one TP rank."""
    for desc in classes:
        for group, widths in desc.get("scale_group_k", {}).items():
            cols = hidden if group == "w13" else intermediate
            for k in widths:
                if type(k) is not int or k not in allowed or cols <= 0 or cols % k:
                    return (f"class [{desc['start']}, {desc['end']}) scale_group_k.{group} "
                            f"must be in {allowed} and divide {cols} columns, got {k!r}")


def _profile_key(q256, table_keys=None, scale_group_k=None):
    return tuple(x for matrix in (q256, table_keys, scale_group_k) if matrix is not None
                 for group in MOE_GROUP_ROLES for x in matrix[group])


def _profiles(group_q256, table_keys, scale_group_k, target):
    matrices = {"q256": group_q256}
    if table_keys is not None:
        matrices["table_keys"] = table_keys
    if scale_group_k is not None:
        matrices["scale_group_k"] = scale_group_k
    lengths = set()
    for field, matrix in matrices.items():
        if not isinstance(matrix, Mapping) or set(matrix) != set(MOE_GROUP_ROLES):
            raise ValueError(f"{target}: {field} matrices must declare exactly w13 and w2")
        for rows in matrix.values():
            if not isinstance(rows, (list, tuple)) or not rows:
                raise ValueError(f"{target}: {field} matrices must be nonempty expert-major lists")
            lengths.add(len(rows))
        if len(lengths) != 1:
            raise ValueError(f"{target}: {field} matrices must cover the same expert population")
    return [{field: _profile({g: rows[e] for g, rows in matrix.items()}, field, f"{target} expert {e}")
             for field, matrix in matrices.items()} for e in range(lengths.pop())]


def normalize_expert_classes(expert_classes, experts: int, *, target="expert classes") -> list[dict]:
    """Validate ordered nonempty contiguous classes covering the population."""
    _integer(experts, "experts", target, minimum=1)
    if not isinstance(expert_classes, (list, tuple)) or not expert_classes:
        raise ValueError(f"{target}: expert_classes is required and must be nonempty")
    result, covered, previous = [], 0, None
    for index, descriptor in enumerate(expert_classes):
        where = f"{target} expert_classes[{index}]"
        if not isinstance(descriptor, Mapping) or set(descriptor).difference(_OPTIONAL_PROFILES) != {"start", "end", "q256"}:
            raise ValueError(f"{where}: descriptor requires start, end, q256 and optional table_keys, scale_group_k")
        for field in _OPTIONAL_PROFILES:
            if result and (field in descriptor) != (field in result[0]):
                raise ValueError(f"{where}: declare {field} for every class or none")
        start = _integer(descriptor["start"], "start", where)
        end = _integer(descriptor["end"], "end", where)
        if start != covered or not start < end <= experts:
            raise ValueError(f"{where}: classes must be nonempty contiguous partitions without holes or overlaps")
        profile = {field: _profile(descriptor[field], field, where)
                   for field in ("q256", *_OPTIONAL_PROFILES) if field in descriptor}
        key = _profile_key(**profile)
        if previous is not None and key <= previous:
            raise ValueError(f"{where}: class profiles must be strictly ordered; equal profiles form one class")
        result.append({"start": start, "end": end, **profile})
        covered, previous = end, key
    if covered != experts:
        raise ValueError(f"{target}: expert_classes must cover [0, experts) exactly")
    return result


def normalize_expert_metadata(expert_ids, expert_classes, group_q256, *, table_keys=None, scale_group_k=None,
                              target="expert metadata") -> dict:
    """Validate the map, classes and STORAGE-ordered rung matrices together."""
    profiles = _profiles(group_q256, table_keys, scale_group_k, target)
    if expert_ids is None:
        raise ValueError(f"{target}: expert_ids is required")
    inverse_expert_ids(expert_ids)
    if len(expert_ids) != len(profiles):
        raise ValueError(f"{target}: expert_ids must cover the declared experts")
    classes = normalize_expert_classes(expert_classes, len(profiles), target=target)
    for descriptor in classes:
        start, end = descriptor["start"], descriptor["end"]
        for field in profiles[0]:
            if any(profiles[e][field] != descriptor.get(field) for e in range(start, end)):
                raise ValueError(f"{target}: class {field} disagrees with storage-ordered group rungs or class metadata")
        ids = expert_ids[start:end]
        if list(ids) != sorted(ids):
            raise ValueError(f"{target}: original expert ids must be ordered within each class")
    return {"expert_ids": list(expert_ids), "expert_classes": classes}


def build_expert_metadata(group_q256, *, table_keys=None, scale_group_k=None, target="expert_classes") -> dict:
    """Sort ORIGINAL-ordered profiles by complete profile then global id."""
    profiles = _profiles(group_q256, table_keys, scale_group_k, target)
    keys = [_profile_key(**profile) for profile in profiles]
    ids = sorted(range(len(profiles)), key=keys.__getitem__)
    classes = []
    for storage, original in enumerate(ids):
        profile = profiles[original]
        if storage and keys[ids[storage - 1]] == keys[original]:
            classes[-1]["end"] = storage + 1
        else:
            classes.append({"start": storage, "end": storage + 1, **profile})
    return {"expert_ids": ids, "expert_classes": classes}


def validate_gate_up_schedule(gate_q: int, up_q: int, columns: int, *, arity: int = 1,
                              target="expert schedule") -> None:
    """The native fused entry shares one gate/up schedule and tile stride.

    No allowed-rate menu is introduced: the existing grammar supplies every
    one- or two-run schedule. Down has its own independent schedule.
    ``q256`` is per weight and a code spans ``arity`` weights (2 on E2M1x2),
    so the column schedule is the per-code root's, as ``_profile_schedule`` reads it.
    """
    from tessera.grammar import bresenham_rate_schedule, root_from_q256

    _integer(columns, "columns", target, minimum=1)
    _integer(arity, "arity", target, minimum=1)
    gate = bresenham_rate_schedule(root_from_q256(gate_q * arity), columns, cap=None)
    up = bresenham_rate_schedule(root_from_q256(up_q * arity), columns, cap=None)
    if gate != up:
        raise ValueError(f"{target}: unservable_gate_up_schedule: gate and up must share schedule and tile stride")
