"""``encode_linears_planes`` frames, hashes and parses units on a bounded pool.

Packing reads tensors on the calling thread and snapshots every mutable unit
field into immutable values before handing the framing closure to the pool.
Results and preparation errors surface strictly in unit order so unit 0's
verify error always beats unit 1's preparation error.
"""
import threading

import pytest
import torch

from tessera import linear_encoding, unit_codec
from tessera.alphabet import E4M3_GRID
from tessera.errors import GrammarError
from tessera.linear_encoding import _pipeline, encode_linears_planes
from tessera.manifest import RotationState


def _cpus(monkeypatch, count):
    monkeypatch.setattr(linear_encoding.os, "sched_getaffinity", lambda _pid: set(range(count)))


def test_units_run_off_the_calling_thread_and_come_back_in_order(monkeypatch):
    _cpus(monkeypatch, 8)
    me = threading.get_ident()
    # Unit 0 cannot finish until unit 1 has: they overlap, and the result
    # order is still the unit order.
    second_done = threading.Event()
    prep_threads = []

    def prepare(item):
        prep_threads.append(threading.get_ident())
        return item

    def finish(item):
        if item == 0:
            assert second_done.wait(timeout=60), "unit 1 never ran beside unit 0"
        elif item == 1:
            second_done.set()
        return item, threading.get_ident()

    results = list(_pipeline(prepare, finish, [0, 1, 2]))
    assert prep_threads == [me, me, me]
    assert [item for item, _ in results] == [0, 1, 2]
    assert all(ident != me for _, (_, ident) in results)


@pytest.mark.parametrize("cpus,items", [(1, 3), (8, 1), (8, 0)])
def test_one_thread_of_work_runs_inline(monkeypatch, cpus, items):
    _cpus(monkeypatch, cpus)
    me = threading.get_ident()
    seen = [ident for _, ident in _pipeline(lambda i: i, lambda _i: threading.get_ident(), range(items))]
    assert seen == [me] * items


def test_the_pool_is_bounded_by_the_cpus_and_the_cap(monkeypatch):
    seen = []
    real = linear_encoding.ThreadPoolExecutor

    def recording(workers):
        seen.append(workers)
        return real(workers)

    monkeypatch.setattr(linear_encoding, "ThreadPoolExecutor", recording)
    for cpus, items in ((2, 9), (64, 9), (64, 3)):
        _cpus(monkeypatch, cpus)
        list(_pipeline(lambda i: i, lambda i: i, range(items)))
    assert seen == [2, linear_encoding._FRAMING_WORKERS, 3]


def test_the_first_failing_unit_is_the_one_reported(monkeypatch):
    _cpus(monkeypatch, 8)

    def finish(item):
        if item == 2:
            raise ValueError("unit 2")
        if item == 1:
            raise KeyError("unit 1")
        return item

    seen = []
    with pytest.raises(KeyError, match="unit 1"):
        for item, value in _pipeline(lambda i: i, finish, [0, 1, 2]):
            seen.append((item, value))
    assert seen == [(0, 0)]


def test_earlier_verify_error_beats_later_prepare_error_end_to_end(monkeypatch):
    """If unit 0 fails decode verification and unit 1 fails ``prepare_unit``,
    unit 0's error must be the one raised by ``encode_linears_planes``."""
    _cpus(monkeypatch, 4)
    g = torch.Generator().manual_seed(17)
    w0 = torch.randn(32, 32, generator=g) * 0.05
    w1 = torch.randn(32, 32, generator=g) * 0.05
    real_prepare = linear_encoding.prepare_unit
    real_decode = linear_encoding._read_container_artifact

    def failing_prepare(unit, unit_id, *args, **kwargs):
        if unit_id == "u1":
            raise RuntimeError("unit 1 prepare boom")
        return real_prepare(unit, unit_id, *args, **kwargs)

    def corrupted_decode(art, device="cpu"):
        return real_decode(art, device=device) + 1.0

    monkeypatch.setattr(linear_encoding, "prepare_unit", failing_prepare)
    monkeypatch.setattr(linear_encoding, "_read_container_artifact", corrupted_decode)

    with pytest.raises(GrammarError, match="u0: the bytes do not decode"):
        encode_linears_planes(
            [w0, w1], stamp=lambda: None, grid=E4M3_GRID, q256=1024,
            names=["u0", "u1"], verify=True, scale_refit=0,
        )


def test_prepare_unit_snapshots_mutable_fields_and_defers_stamp(monkeypatch):
    """Mutating ``unit`` after ``prepare_unit`` must not change ``frame()``, and
    a validation failure inside ``frame()`` must not consume ``stamp()``."""
    g = torch.Generator().manual_seed(23)
    w = torch.randn(32, 32, generator=g) * 0.05
    [(exported, unit, forests)] = encode_linears_planes(
        [w], stamp=lambda: None, grid=E4M3_GRID, q256=1024,
        names=["snap"], verify=False, scale_refit=0,
    )
    frame = unit_codec.prepare_unit(
        unit, "snap", forests, 1024 * E4M3_GRID.arity,
        linear_encoding.DEFAULT_CODE, stamp=lambda: None,
    )
    # Mutate live unit fields after prepare_unit has returned.
    unit.rotation = RotationState.HADAMARD_64
    unit.release_index = torch.tensor([0, 1, 2], dtype=torch.int64)
    manifest, _, blob = frame()
    assert manifest.branch.rotation is RotationState.NONE
    assert manifest.terminals[0].released_positions == 0
    assert blob == exported.blob

    # An error during layout/terminal validation inside frame() must not call stamp().
    stamp_calls = 0

    def counting_stamp():
        nonlocal stamp_calls
        stamp_calls += 1
        return None

    frame_bad = unit_codec.prepare_unit(
        unit, "snap", forests, 1024 * E4M3_GRID.arity,
        linear_encoding.DEFAULT_CODE, stamp=counting_stamp,
    )
    monkeypatch.setattr(
        unit_codec, "build_terminal",
        lambda *a, **kw: (_ for _ in ()).throw(GrammarError("terminal invalid")),
    )
    with pytest.raises(GrammarError, match="terminal invalid"):
        frame_bad()
    assert stamp_calls == 0
