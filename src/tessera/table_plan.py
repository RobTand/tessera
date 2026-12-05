"""The one rule for which physical tables a routed stack holds (tessera#2560, #2567).

Pure stdlib: the runtime, the exporter and every kernel wire price their tables by it.
"""
from __future__ import annotations

from .errors import GrammarError


def routed_table_plan(keys) -> "tuple[tuple[int, int], ...]":
    """The physical tables of one routed stack (tessera#2560).

    ``keys[p][e]`` is an equality key of the table that projection ``p`` of
    expert ``e`` reads: equal keys are equal bytes.  A projection whose experts
    all carry one key holds one row; any other holds one row per expert.  A
    projection whose held rows equal an earlier projection's reads that
    projection's table.  Return ``(rows, owner)`` per projection, ``owner``
    being the index of the projection whose table it reads.  The runtime holds
    its tables by this plan (``routed_fused.shared_tables``) and the exporter prices
    them by it (``resident_pricing.lut_stack_resident_bytes``).
    """
    held = [row[:1] if len(set(row)) == 1 else row for row in map(tuple, keys)]
    if not held or not all(held):
        raise GrammarError("a routed table plan needs one key per expert of every projection")
    return tuple((len(rows), held.index(rows)) for rows in held)


def physical_table_counts(tables, *, equal) -> "tuple[int, int]":
    """Smallest ``(Et, Pt)`` for a rectangular ``[expert][projection]`` table matrix.

    ``equal(a, b)`` says two tables hold the same bytes.
    """
    if not tables or len(tables[0]) not in (1, 2) or any(len(row) != len(tables[0]) for row in tables):
        raise GrammarError("provide one table or a gate/up table pair per expert")
    first = tables[0]
    et = 1 if all(equal(t, ref) for row in tables[1:] for t, ref in zip(row, first)) else len(tables)
    pt = 1 if all(equal(t, row[0]) for row in tables[:et] for t in row[1:]) else len(first)
    return et, pt
