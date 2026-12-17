"""tessera.table_plan: the one table-sharing rule, pure stdlib (tessera#2567).

Runs in both the torch lane and the no-torch ``.bytes`` lane (which installs no
torch or numpy, proving the leaf's pure-stdlib import closure at import time).
"""
import itertools
import operator

import pytest

from tessera.errors import GrammarError
from tessera.table_plan import physical_table_counts, routed_table_plan

SAME, ONE_OFF = ("t",) * 4, ("t", "t", "u", "t")


def test_routed_table_plan_shares_what_is_equal():
    assert routed_table_plan([SAME, SAME, SAME]) == ((1, 0), (1, 0), (1, 0))
    assert routed_table_plan([SAME, ("u",) * 4, SAME]) == ((1, 0), (1, 1), (1, 0))
    assert routed_table_plan([ONE_OFF, SAME, ONE_OFF]) == ((4, 0), (1, 1), (4, 0))
    assert routed_table_plan([SAME, ONE_OFF, ("t", "u", "t", "t")]) == ((1, 0), (4, 1), (4, 2))


@pytest.mark.parametrize("keys", [[], [()], [SAME, ()]])
def test_routed_table_plan_refuses_a_projection_without_experts(keys):
    with pytest.raises(GrammarError, match="one key per expert"):
        routed_table_plan(keys)


@pytest.mark.parametrize("tables, counts", [
    ([(b"a",)] * 3, (1, 1)),
    ([(b"a", b"a")] * 3, (1, 1)),
    ([(b"a", b"b")] * 3, (1, 2)),
    ([(b"a",), (b"b",), (b"a",)], (3, 1)),
    ([(b"a", b"a"), (b"b", b"b")], (2, 1)),
    ([(b"a", b"b"), (b"c", b"d")], (2, 2)),
])
def test_physical_table_counts(tables, counts):
    assert physical_table_counts(tables, equal=operator.eq) == counts


def test_physical_table_counts_asks_the_given_comparator():
    tables = [(1, -1), (1, -1)]
    assert physical_table_counts(tables, equal=lambda a, b: a == b) == (1, 2)
    assert physical_table_counts(tables, equal=lambda a, b: abs(a) == abs(b)) == (1, 1)
    assert physical_table_counts([(1,), (-1,)], equal=lambda a, b: abs(a) == abs(b)) == (1, 1)


@pytest.mark.parametrize("tables", [[], [()], [(1, 2, 3)], [(1,), (1, 2)]])
def test_physical_table_counts_refuses_a_bad_rectangle(tables):
    with pytest.raises(GrammarError, match="one table or a gate/up table pair"):
        physical_table_counts(tables, equal=operator.eq)


def _literal_rdna_plan(gate, up, down):
    """The RDNA plan as stated in words: a w13 bank holds the smallest (Et, Pt) rectangle of
    (gate, up) pairs, w2 holds one row or one per expert, and w2 reads the w13 bank only when
    that bank is exactly the down rows."""
    experts = len(gate)
    et13 = 1 if all((g, u) == (gate[0], up[0]) for g, u in zip(gate, up)) else experts
    pt13 = 1 if all(gate[e] == up[e] for e in range(et13)) else 2
    et2 = 1 if len(set(down)) == 1 else experts
    return et13, pt13, et2, pt13 == 1 and et2 == et13 and down[:et2] == gate[:et13]


def test_rdna_routed_table_plan_is_the_stated_rule_over_every_small_stack():
    from tessera.table_plan import rdna_routed_table_plan

    for experts in (1, 2, 3):
        rows = list(itertools.product("abc", repeat=experts))
        for keys in itertools.product(rows, repeat=3):
            assert rdna_routed_table_plan(keys) == _literal_rdna_plan(*keys), keys


@pytest.mark.parametrize("keys", [[], [SAME, SAME], [SAME, SAME, SAME, SAME], [SAME, SAME, ("t",) * 3],
                                  [(), (), ()]])
def test_rdna_routed_table_plan_refuses_anything_but_gate_up_and_down_of_one_expert_count(keys):
    from tessera.table_plan import rdna_routed_table_plan

    with pytest.raises(GrammarError, match="gate, up and down"):
        rdna_routed_table_plan(keys)


@pytest.mark.parametrize("keys, expected", [
    (("aaa", "aaa", "aaa"), (1, 1, 1, True, None, None)),
    (("abc", "abc", "abc"), (3, 1, 3, True, None, None)),
    (("abc", "abc", "cab"), (3, 1, 3, True, None, (2, 0, 1))),
    (("aba", "aba", "bbb"), (2, 1, 2, True, (0, 1, 0), (1, 1, 1))),
    (("bab", "aba", "aab"), (2, 2, 2, False, (0, 1, 0), (0, 0, 1))),
    (("aaa", "aba", "abc"), (2, 2, 3, False, (0, 1, 0), None)),
])
def test_rdna_bank_first_occurrence_and_shared_order(keys, expected):
    from tessera.table_plan import rdna_table_bank_plan

    assert rdna_table_bank_plan(keys) == expected
    for bad in (keys[:2], ("", "", ""), (*keys[:2], "a")):
        with pytest.raises(GrammarError, match="gate, up and down"):
            rdna_table_bank_plan(bad)


def _bank_reads(plan, keys, classes):
    """Each (entry, expert) read as the kernel reads it: the bank row ``slot`` names."""
    spans = [(c["start"], c["end"]) for c in classes for _ in keys]
    rows = [row[start:end] for (start, end), row in zip(spans, keys * len(classes))]
    return [[(entry.slot(e), key) for e, key in enumerate(row)] for entry, row in zip(plan.entries, rows)]


def test_routed_table_bank_plan_serves_every_key_from_one_minimal_first_occurrence_bank():
    """Over every small stack and class split: each expert reads its own key, every distinct
    key is one bank row, numbered by first use over the projections in expert order, an entry
    is indexed only when it reads neither one row nor consecutive rows, and equal indices are
    held once (tessera#3212)."""
    from tessera.table_plan import routed_table_bank_plan

    for experts, alphabet in ((1, "abc"), (2, "abc"), (3, "abc"), (4, "ab")):
        splits = [[dict(start=0, end=experts)]] + [
            [dict(start=0, end=cut), dict(start=cut, end=experts)] for cut in range(1, experts)]
        for keys in itertools.product(itertools.product(alphabet, repeat=experts), repeat=3):
            for classes in splits:
                plan = routed_table_bank_plan(keys, expert_classes=None if len(classes) == 1 else classes)
                reads = _bank_reads(plan, keys, classes)
                bank = dict(pair for row in reads for pair in row)
                assert all(bank[slot] == key for row in reads for slot, key in row), keys
                assert [bank[s] for s in range(plan.bank_rows)] == list(dict.fromkeys(k for row in keys for k in row))
                owners = {}
                for i, (entry, row) in enumerate(zip(plan.entries, reads)):
                    slots = tuple(slot for slot, _ in row)
                    direct = len(set(slots)) == 1 or slots == tuple(range(slots[0], slots[0] + len(slots)))
                    assert (entry.index is None) == direct, (keys, entry)
                    if entry.index is not None:
                        assert entry[:2] == (0, plan.bank_rows) and entry.index == slots
                        assert entry.index_owner == owners.setdefault(slots, i)
                    else:
                        assert entry.index_owner is None and entry.rows in (1, len(slots))
                assert plan.index_ints == sum(map(len, owners))


def test_routed_table_bank_plan_holds_the_v91_stack_in_two_rows():
    """256 experts reading two tables: one bank of two rows; a mixed projection reads it by
    index, a uniform one reads one row, and gate and up with one mapping share one index."""
    from tessera.table_plan import RoutedTableBankEntry as Entry, routed_table_bank_plan

    mixed = tuple("ab"[e % 7 == 3] for e in range(256))
    other = tuple("ab"[e % 5 == 0] for e in range(256))
    index = tuple((k == "b") * 1 for k in mixed)
    assert routed_table_bank_plan([mixed, mixed, ("a",) * 256]) == (
        2, (Entry(0, 2, index, 0), Entry(0, 2, index, 0), Entry(0, 1, None, None)), 256)
    plan = routed_table_bank_plan([mixed, other, ("b",) * 256])
    assert plan.bank_rows == 2 and plan.index_ints == 512 and plan.entries[2] == Entry(1, 1, None, None)
    assert routed_table_bank_plan([tuple("abcd"), tuple("abcd"), tuple("efgh")]).entries == (
        Entry(0, 4, None, None), Entry(0, 4, None, None), Entry(4, 4, None, None))
    # Classes share one bank, so the stack holds more rows than any class has experts.
    two = routed_table_bank_plan([tuple("abba"), tuple("cdcd"), tuple("eeff")],
                                 expert_classes=[dict(start=0, end=2), dict(start=2, end=4)])
    assert (two.bank_rows, two.index_ints) == (6, 2) and two.entries[3:] == (
        Entry(0, 6, (1, 0), 3), Entry(2, 2, None, None), Entry(5, 1, None, None))


@pytest.mark.parametrize("keys", [[], [()], [SAME, ()]])
def test_routed_table_bank_plan_refuses_what_routed_table_plan_refuses(keys):
    from tessera.table_plan import routed_table_bank_plan

    with pytest.raises(GrammarError, match="one key per expert"):
        routed_table_bank_plan(keys)
    for classes in ([], [dict(start=0, end=3)], [dict(start=0, end=2), dict(start=3, end=4)]):
        with pytest.raises(ValueError, match="class"):
            routed_table_bank_plan([SAME] * 3, expert_classes=classes)
