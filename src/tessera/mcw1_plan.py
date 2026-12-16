"""The MCW1 entry of ``tessera.serving_plan.v1``: its fields, its refusals and its canonical recipe.

An MCW1 entry selects the E8-ModCarry row gather (``tessera.mcw1_wire``) for
one input embedding table. It is the third entry shape beside a passthrough
and a ``{"grid", "q256"}`` trellis entry, and it shares no field with them::

    {"body": "MCW1", "kind": 0 | 1,
     "k": 1..8  |  "k_hot": 1..8, "k_cold": 1..8, "split_row": n,
     "target_bpw": x  |  "alpha": a,
     "tp_axis": "column", "producer_annotations": {...}}

``k`` names a uniform unit. ``k_hot``, ``k_cold`` and ``split_row > 0`` with
``k_hot != k_cold`` name a 2-band unit; ``split_row == 0`` with
``k_hot == k_cold`` is the canonical spelling of a uniform one. kind 1 takes
exactly one of ``target_bpw`` (the encoder fits the scale to the rate) and
``alpha`` (scale = alpha * row RMS). kind 0 bytes do not depend on the scale,
so it takes ``alpha`` alone. Standard library only, with no first-party import,
so the cached-unit identity can read the recipe without the plan validator or
the wire. ``tests/test_mcw1_serving.py`` pins the restated wire constants equal
to ``mcw1_wire``'s.
"""
from __future__ import annotations

import math

MCW1_BODY = "MCW1"
#: Restated from ``mcw1_wire``: the unit's first four bytes and its rate range.
MCW1_MAGIC = b"MCW1"
MCW1_K_MIN = 1
MCW1_K_MAX = 8
_FIELDS = frozenset({"body", "kind", "k", "k_hot", "k_cold", "split_row", "target_bpw", "alpha", "tp_axis",
                     "producer_annotations"})


def is_mcw1_entry(spec) -> bool:
    return isinstance(spec, dict) and spec.get("body") == MCW1_BODY


def _rate(spec, field, name):
    value = spec.get(field)
    if type(value) is not int or not MCW1_K_MIN <= value <= MCW1_K_MAX:
        raise ValueError(f"{name!r}: MCW1 {field} is {value!r}; it must be an integer in {MCW1_K_MIN}..{MCW1_K_MAX}")
    return value


def normalize_mcw1_entry(spec, name) -> dict:
    """The canonical recipe of an MCW1 entry: body, kind, k_hot, k_cold, split_row and its one scale parameter."""
    if not is_mcw1_entry(spec):
        raise ValueError(f"{name!r}: an MCW1 entry is an object with body {MCW1_BODY!r}, got {spec!r}")
    unknown = sorted(set(spec) - _FIELDS)
    if unknown:
        raise ValueError(f"{name!r}: field(s) {unknown} are not in an MCW1 entry, which carries {sorted(_FIELDS)}")
    if isinstance(name, str) and name.endswith(".experts"):
        raise ValueError(f"{name!r}: MCW1 is an input embedding row gather; a routed expert stack cannot take it")
    kind = spec["kind"] if "kind" in spec else None
    if type(kind) is not int or kind not in (0, 1):
        raise ValueError(f"{name!r}: MCW1 kind is {kind!r}; it must be 0 (no carries) or 1 (mask carries)")
    if "k" in spec:
        if {"k_hot", "k_cold", "split_row"} & set(spec):
            raise ValueError(f"{name!r}: an MCW1 entry names k, or k_hot, k_cold and split_row, not both")
        k_hot = k_cold = _rate(spec, "k", name)
        split_row = 0
    else:
        if not {"k_hot", "k_cold", "split_row"} <= set(spec):
            raise ValueError(f"{name!r}: an MCW1 entry names k, or all of k_hot, k_cold and split_row")
        k_hot, k_cold, split_row = _rate(spec, "k_hot", name), _rate(spec, "k_cold", name), spec["split_row"]
        if type(split_row) is not int or split_row < 0 or (split_row == 0) != (k_hot == k_cold):
            raise ValueError(f"{name!r}: MCW1 split_row is {split_row!r} with k_hot {k_hot} and k_cold {k_cold}; "
                             "two bands need split_row > 0 and two rates, one band split_row 0 and one rate")
    given = [field for field in ("target_bpw", "alpha") if field in spec]
    allowed = ("alpha",) if kind == 0 else ("target_bpw", "alpha")
    if len(given) != 1 or given[0] not in allowed:
        raise ValueError(f"{name!r}: MCW1 kind {kind} takes exactly one of {list(allowed)}, got {given}")
    field, = given
    value = spec[field]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name!r}: MCW1 {field} is {value!r}; it must be finite and positive")
    if spec.get("tp_axis", "column") != "column":
        raise ValueError(f"{name!r}: a vocab-parallel owner cuts its vocabulary rows, so its tp_axis "
                         f"is 'column', not {spec['tp_axis']!r}")
    return {"body": MCW1_BODY, "kind": kind, "k_hot": k_hot, "k_cold": k_cold, "split_row": split_row,
            field: float(value)}


def mcw1_bands(recipe) -> dict:
    """The band arguments of ``encode_mcw1`` and ``mcw1_header`` for a canonical recipe."""
    if recipe["split_row"]:
        return dict(split_row=recipe["split_row"], k_hot=recipe["k_hot"], k_cold=recipe["k_cold"])
    return dict(k=recipe["k_hot"])
