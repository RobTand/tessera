"""The one rule for which physical tables a routed stack holds (tessera#2560, #2567).

Pure stdlib: the runtime, the exporter and every kernel wire price their tables by it.
"""
from __future__ import annotations

from typing import NamedTuple

from .errors import GrammarError


def routed_table_plan(keys, *, expert_classes=None) -> "tuple[tuple[int, int], ...]":
    """The physical tables of one routed stack (tessera#2560).

    ``keys[p][e]`` is an equality key of the table that projection ``p`` of
    expert ``e`` reads: equal keys are equal bytes.  A projection whose experts
    all carry one key holds one row; any other holds one row per expert.  A
    projection whose held rows equal an earlier projection's reads that
    projection's table. With classes, apply the rule to each storage range
    and share equal results across ranges. Return ``(rows, owner)`` in class
    then projection order. The owner is the first equal entry. The E2M1 runtime holds
    its tables by this plan (``routed_fused.shared_tables``) and the exporter prices
    them by it (``resident_pricing.lut_stack_resident_bytes``).
    """
    keys = tuple(map(tuple, keys))
    if not keys or not all(keys):
        raise GrammarError("a routed table plan needs one key per expert of every projection")
    if expert_classes is not None:
        keys = _class_rows(keys, expert_classes)
    owners = {}
    result = []
    for row in keys:
        held = row[:1] if len(set(row)) == 1 else row
        result.append((len(held), owners.setdefault(held, len(result))))
    return tuple(result)


class RoutedTableBankEntry(NamedTuple):
    """How one projection (of one class) reads the stack's bank: ``rows`` rows from ``offset``,
    or, with an ``index``, the bank row ``index[e]``; ``index_owner`` is the first entry with an
    equal index, which holds it."""
    offset: int
    rows: int
    index: "tuple[int, ...] | None"
    index_owner: "int | None"

    def slot(self, expert: int) -> int:
        """The bank row the entry's ``expert`` (counted from its class start) reads."""
        if self.index is not None:
            return self.index[expert]
        return self.offset + (expert if self.rows > 1 else 0)


class RoutedTableBankPlan(NamedTuple):
    bank_rows: int
    entries: "tuple[RoutedTableBankEntry, ...]"
    index_ints: int


def routed_table_bank_plan(keys, *, expert_classes=None) -> RoutedTableBankPlan:
    """One bank of the stack's distinct tables, in order of first use by projection, then expert (tessera#3212).

    ``keys`` and ``expert_classes`` are as for :func:`routed_table_plan`; a projection whose
    experts all read new tables thus holds them in expert order across its classes.  An entry
    whose experts read one row, or consecutive rows in expert order, reads the bank directly;
    any other reads it through an int32 index per expert, and equal indices are held once.
    ``index_ints`` counts the held index entries.  The CUDA LUT runtime holds its tables
    by this plan (``routed_fused.indexed_table_banks``) and the exporter prices them by it.
    """
    keys = tuple(map(tuple, keys))
    if not keys or not all(keys):
        raise GrammarError("a routed table plan needs one key per expert of every projection")
    rows = tuple(_class_rows(keys, expert_classes)) if expert_classes is not None else keys
    slots = {key: i for i, key in enumerate(dict.fromkeys(k for row in keys for k in row))}
    owners, entries = {}, []
    for row in rows:
        mapped = tuple(map(slots.__getitem__, row))
        if len(set(mapped)) == 1:
            entry = RoutedTableBankEntry(mapped[0], 1, None, None)
        elif mapped == tuple(range(mapped[0], mapped[0] + len(mapped))):
            entry = RoutedTableBankEntry(mapped[0], len(mapped), None, None)
        else:
            entry = RoutedTableBankEntry(0, len(slots), mapped, owners.setdefault(mapped, len(entries)))
        entries.append(entry)
    index_ints = sum(len(e.index) for i, e in enumerate(entries) if e.index_owner == i)
    return RoutedTableBankPlan(len(slots), tuple(entries), index_ints)


def _class_rows(keys, classes):
    """Only storage ranges affect placement. Check coverage before slicing the rows."""
    end = 0
    for c in classes:
        start, stop = c["start"], c["end"]
        if type(start) is not int or type(stop) is not int or start != end or stop <= start:
            raise ValueError("expert classes must form contiguous nonempty ranges")
        yield from (row[start:stop] for row in keys)
        end = stop
    if any(len(row) != end for row in keys):
        raise ValueError("expert classes must cover each projection exactly")


def rdna_routed_table_plan(keys) -> "tuple[int, int, int, bool]":
    """The banks of one routed RDNA stack: ``(w13 experts, w13 tables per expert, w2 experts, shared)``.

    ``keys`` is ``(gate, up, down)``, one key per expert each, as for :func:`routed_table_plan`.
    The ``w13`` bank is the smallest rectangle of ``(gate, up)`` pairs: one row when every
    expert serves one pair, else one per expert, and one table per row when gate and up agree
    on every held row, else two.  ``w2`` holds one row when every expert serves one table,
    else one per expert.  ``shared``: ``w2`` reads the ``w13`` tensor, which needs that tensor
    to be exactly the down rows -- one table per row (a gate/up pair bank holds no ``[Et, 1]``
    tensor of its own) and the same held rows.  The packers refuse a view into a larger
    allocation, so no bank is ever part of another.
    """
    keys = [tuple(row) for row in keys]
    if len(keys) != 3 or not keys[0] or len({len(row) for row in keys}) != 1:
        raise GrammarError("an RDNA routed table plan needs gate, up and down keys for one positive count of experts")
    (gate, _), (up, up_owner), (down, down_owner) = routed_table_plan(keys)
    return max(gate, up), 1 if up_owner == 0 else 2, down, up_owner == down_owner == 0


def rdna_table_bank_plan(keys):
    """Return (U13, Pt13, U2, shared, index13, index2) for paired E2M1 tables."""
    keys = tuple(map(tuple, keys))
    if len(keys) != 3 or not keys[0] or len({len(row) for row in keys}) != 1:
        raise GrammarError("an RDNA table bank needs gate, up and down keys for one positive count of experts")
    gate, up, down = keys
    pairs = tuple(zip(gate, up))
    slots = {key: i for i, key in enumerate(dict.fromkeys(pairs))}
    pt = 1 if all(g == u for g, u in slots) else 2
    single = {g: i for (g, _), i in slots.items()} if pt == 1 else {}
    shared = all(key in single for key in down)
    down_slots = single if shared else {key: i for i, key in enumerate(dict.fromkeys(down))}

    def index(bank, row):
        if len(bank) == 1:
            return None
        mapping = tuple(map(bank.__getitem__, row))
        return None if mapping == tuple(range(len(row))) else mapping

    return len(slots), pt, len(down_slots), shared, index(slots, pairs), index(down_slots, down)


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
