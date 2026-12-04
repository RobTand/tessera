"""``encode_linears_planes`` frames, hashes and parses units off the calling thread.

Packing reads tensors and stays on the caller; the bytes-only half runs on a
pool sized by the CPUs the process may run on, results in unit order, the
first failing unit's error first.  The trellises are CUDA, so the pool's
contract is held here at its one seam, ``_in_order``, and the split of
``serialize_unit`` at ``prepare_unit``; the byte-identity of the whole is the
batched-encode and byte-baseline audits' to prove.
"""
import threading

import pytest

from tessera import linear_encoding
from tessera.linear_encoding import _in_order


def _cpus(monkeypatch, count):
    monkeypatch.setattr(linear_encoding.os, "sched_getaffinity", lambda _pid: set(range(count)))


def test_units_run_off_the_calling_thread_and_come_back_in_order(monkeypatch):
    _cpus(monkeypatch, 8)
    me = threading.get_ident()
    # Unit 0 cannot finish until unit 1 has: they overlap, and the result
    # order is still the unit order.
    second_done = threading.Event()

    def work(item):
        if item == 0:
            assert second_done.wait(timeout=60), "unit 1 never ran beside unit 0"
        elif item == 1:
            second_done.set()
        return item, threading.get_ident()

    results = list(_in_order(work, [0, 1, 2]))
    assert [item for item, _ in results] == [0, 1, 2]
    assert all(ident != me for _, ident in results)


@pytest.mark.parametrize("cpus,items", [(1, 3), (8, 1), (8, 0)])
def test_one_thread_of_work_runs_inline(monkeypatch, cpus, items):
    _cpus(monkeypatch, cpus)
    me = threading.get_ident()
    assert list(_in_order(lambda i: threading.get_ident(), range(items))) == [me] * items


def test_the_pool_is_bounded_by_the_cpus_and_the_cap(monkeypatch):
    seen = []
    real = linear_encoding.ThreadPoolExecutor

    def recording(workers):
        seen.append(workers)
        return real(workers)

    monkeypatch.setattr(linear_encoding, "ThreadPoolExecutor", recording)
    for cpus, items in ((2, 9), (64, 9), (64, 3)):
        _cpus(monkeypatch, cpus)
        list(_in_order(lambda i: i, range(items)))
    assert seen == [2, linear_encoding._FRAMING_WORKERS, 3]


def test_the_first_failing_unit_is_the_one_reported(monkeypatch):
    _cpus(monkeypatch, 8)

    def work(item):
        if item == 2:
            raise ValueError("unit 2")
        if item == 1:
            raise KeyError("unit 1")
        return item

    seen = []
    with pytest.raises(KeyError, match="unit 1"):
        for value in _in_order(work, [0, 1, 2]):
            seen.append(value)
    assert seen == [0]
