"""A default window Viterbi chunk keeps its scratch in a byte budget (tessera#2566).

A weights-only export gives ``viterbi_window`` all columns of a tensor in one
call. At ``lm_head [248320, 2048]`` the old default of 512 columns asked for a
65.1 GB traceback. ``chunk=None`` is now ``window_cost.window_chunk``: 512
columns, or the most columns whose scratch on the path that runs fits
``window_chunk_bytes(device)`` -- ``WINDOW_CHUNK_BYTES`` off CUDA, a quarter of
the memory a CUDA device reports free (tessera#2957). The code uses an explicit
``chunk`` as given.

The CPU tests read the chunk where each entry point gives it to its trellis,
and run the real chunk policy. A column's scratch, counted from the allocation
sites, is its traceback (``steps * low`` predecessors: R bits in the CUDA C++
kernels to R = 2 and a nibble to R = 4, one byte to R = 8, then two bytes in
CUDA C++ or four in torch and Triton), its int64 state column and one fp32 cost
front of ``2^L``. The CUDA tests run only on a GPU box.
"""
from __future__ import annotations

import contextlib
from contextlib import nullcontext

import pytest
import torch

from tessera import encode, window_cost
from tessera import window_viterbi as wv
from tessera.errors import GrammarError, NonFiniteWindowCost

LM_HEAD_ROWS = 248320
BUDGET = 1 << 32
L = 14


class _Stop(Exception):
    pass


def _native_row(low, rate):
    """CUDA C++ traceback bytes per step: R bits to R = 2, a nibble to R = 4, a byte, then int16."""
    return low * (rate if rate <= 2 else 4 if rate <= 4 else 8 if rate <= 8 else 16) // 8


def _column_bytes(steps, window_bits, rate, native=False):
    low = 1 << (window_bits - rate)
    back = _native_row(low, rate) if native else low * (1 if rate <= 8 else 4)
    return steps * back + steps * 8 + 4 * (1 << window_bits)


def _chunk_of(entry, monkeypatch, targets, vectors, rate, kind=None, **kwargs):
    """The chunk ``entry`` hands its trellis; ``kind`` is the fused kernel. The trellis does not run."""
    seen = []

    def stop(chunk):
        seen.append(chunk)
        raise _Stop

    if entry == "encode":
        monkeypatch.setattr(encode, "_viterbi_window_cpu",
                            lambda *args, **kw: stop(args[6]))
        call = lambda: encode.viterbi_window(targets, vectors, L, rate, **kwargs)
    else:
        monkeypatch.setattr(wv, "_select_cuda_kind", lambda *args: kind)
        monkeypatch.setattr(wv, "_plan_for_call", lambda **kw: stop(kw["chunk"]))
        call = lambda: wv.viterbi_window_fused(targets, vectors, L, rate, **kwargs)
    with pytest.raises(_Stop):
        call()
    return seen[0]


# (arity, rate, chunk) for a byte traceback at every L = 14 rate the issue names.
# For example A = 1, R = 5: a column is 248320 * (512 + 8) + 4 * 16384 =
# 129,191,936 bytes, and 2^32 // 129,191,936 = 33.
LM_HEAD_CHUNKS = [
    (1, 3, 8), (1, 4, 16), (1, 5, 33), (1, 6, 65), (1, 7, 126), (1, 8, 239),
    (2, 4, 33), (2, 5, 66), (2, 6, 130), (2, 7, 253), (2, 8, 476),
]
# (entry, fused kernel, arity, rate, chunk): the reference and Triton store a
# byte; the CUDA C++ kernels pack R <= 4 in nibbles, so at a1 R = 4 a column is
# 248320 * (512 + 8) + 4 * 16384 bytes (chunk 33) and at a2_u8 R = 4 a column is
# 124160 * (512 + 8) + 4 * 16384 bytes (chunk 66). They pack R = 1 and 2 in R
# bits, 1024 bytes a step: an a1 column is 248320 * (1024 + 8) + 4 * 16384 bytes
# (chunk 16, against 2 on the reference's 8192-byte R = 1 rows) and an a2_u8
# column is 124160 * (1024 + 8) + 4 * 16384 bytes (chunk 33).
PATHS = ([("encode", None, *case) for case in LM_HEAD_CHUNKS]
         + [("fused", None, *case) for case in LM_HEAD_CHUNKS]
         + [("fused", "a1", 1, 1, 16), ("fused", "a1", 1, 2, 16),
            ("fused", "a2_u8", 2, 1, 33), ("fused", "a2_u8", 2, 2, 33),
            ("fused", "a1", 1, 3, 16), ("fused", "a1", 1, 4, 33),
            ("fused", "a1", 1, 5, 33), ("fused", "a2_u8", 2, 4, 66),
            ("fused", "a2_u8", 2, 7, 253),
            ("fused", "a1", 1, 9, 239), ("fused", "a1", 1, 10, 429)])


@pytest.mark.parametrize("entry,kind,arity,rate,expected", PATHS)
def test_a_default_lm_head_call_keeps_its_scratch_in_the_budget(monkeypatch, entry, kind,
                                                               arity, rate, expected):
    targets = torch.zeros(LM_HEAD_ROWS, 2)
    vectors = torch.zeros(1 << L, arity)
    chunk = _chunk_of(entry, monkeypatch, targets, vectors, rate, kind, want_sse=False)
    column = _column_bytes(LM_HEAD_ROWS // arity, L, rate, kind is not None)
    assert chunk * column <= BUDGET < (chunk + 1) * column
    assert chunk == expected


@pytest.mark.parametrize("entry", ["encode", "fused"])
def test_an_explicit_chunk_is_used_as_given(monkeypatch, entry):
    tall = torch.zeros(LM_HEAD_ROWS, 2)
    small = torch.zeros(64, 40)
    vectors = torch.zeros(1 << L, 1)
    assert _chunk_of(entry, monkeypatch, small, vectors, 4) == 512
    assert _chunk_of(entry, monkeypatch, small, vectors, 4, chunk=7) == 7
    assert _chunk_of(entry, monkeypatch, tall, vectors, 5, chunk=512) == 512
    assert _chunk_of(entry, monkeypatch, tall, vectors, 5, chunk=None) == 33


GIB = 1 << 30


@pytest.mark.parametrize("free,total,blocks", [
    (112 * GIB, 120 * GIB, 1),    # unified memory: one 32-column LDLQ block in one chunk
    (15 * GIB, 16 * GIB, 3),      # a 16 GB card: 15 columns, under the 4 GiB constant's 16
    (7 * GIB, 8 * GIB, 5),        # an 8 GB card: 7 columns
    (6 * GIB, 8 * GIB, 6),        # tighter free memory: 6 columns
])
def test_a_cuda_budget_is_a_quarter_of_the_memory_its_device_reports_free(monkeypatch, free,
                                                                           total, blocks):
    """The CUDA chunk budget reads live free memory, never a platform name or stale snapshot.

    ``blocks`` is the number of chunks a 32-column ``lm_head`` block takes on the
    a1 R = 1 kernel (1024-byte rows).
    """
    dev = torch.device("cuda", 0)
    current = [free]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (current[0], total))
    budget = window_cost.window_chunk_bytes(dev)
    chunk = window_cost.window_chunk(LM_HEAD_ROWS, 1 << L, 1024, dev)
    assert budget == free // 4
    column = _column_bytes(LM_HEAD_ROWS, L, 1, native=True)
    assert chunk * column <= budget < (chunk + 1) * column
    assert -(-32 // chunk) == blocks
    # Later memory pressure shrinks the live default chunk rather than reusing a stale sample.
    current[0] = 6 * GIB
    assert window_cost.window_chunk_bytes(dev) == (6 * GIB) // 4
    assert window_cost.window_chunk(LM_HEAD_ROWS, 1 << L, 1024, dev) == 6
    for off_cuda in (None, torch.device("cpu"), torch.device("meta")):
        assert window_cost.window_chunk_bytes(off_cuda) == window_cost.WINDOW_CHUNK_BYTES


def test_r1_codex_regressions_default_dtype_bind_growth_and_concurrent_budget(monkeypatch):
    """Regression coverage for #2957 Codex R1 P0-1, P0-2, P1-3 and P1-4 on CPU."""
    from types import SimpleNamespace
    import threading
    import weakref

    # P0-1: float64 default dtype must route impl="auto" to reference and fail closed on fused.
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        targets = torch.tensor([[4096.0], [1.0]], dtype=torch.float32)
        table = torch.zeros(1 << 4, 1, dtype=torch.float32)
        table[2, 0] = 1.0
        st, _ = encode.viterbi_window(targets, table, 4, 1, impl="auto")
        assert st.squeeze(1).tolist() == [1, 2]
        with pytest.raises(GrammarError, match="float32"):
            wv.viterbi_window_fused(targets, table, 4, 1)
    finally:
        torch.set_default_dtype(prev_dtype)

    # P0-2 & P1-3: bind pre-validates shapes before copying, records completion on error,
    # and plan growth releases old plan buffers BEFORE allocating the successor.
    class Ext:
        def viterbi_a1_fused(self, tuples, wrows, table, ctl, back, states, final, rate, width, bc):
            goff, loff, m = ctl.tolist()
            states[:, loff:loff + m] = 0
            final[loff:loff + m] = 0.0

    done_calls = []
    monkeypatch.setenv(wv._GRAPH_ENV, "1")
    monkeypatch.delenv(wv._BEST_TILE_ENV, raising=False)
    monkeypatch.delenv(wv._SCAN_UNROLL_ENV, raising=False)
    monkeypatch.setattr(wv, "_cuda_ext", lambda device: Ext())
    monkeypatch.setattr(wv, "_L2_BUDGET", 4 << 20)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(multi_processor_count=48))
    monkeypatch.setattr(wv._WindowPlan, "capture", lambda plan, *m: None)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())  # replay binds a CUDA device
    monkeypatch.setattr(wv._WindowPlan, "record_done", lambda plan: done_calls.append(id(plan)))
    monkeypatch.setattr(wv._WindowPlan, "drain", lambda plan: None)
    wv.window_plan_cache_clear()
    try:
        vectors = torch.zeros(1 << L, 1)
        wv.viterbi_window_fused(torch.ones(4, 16), vectors, L, 2, weights=torch.ones(4, 16), chunk=32)
        plan, = wv._window_maps()[0].values()
        plan.tuples.fill_(7.0)
        before_done = len(done_calls)
        with pytest.raises(RuntimeError):
            wv.viterbi_window_fused(torch.full((4, 8), 3.0), vectors, L, 2,
                                    weights=torch.ones(3, 8), chunk=32)
        assert torch.equal(plan.tuples, torch.full_like(plan.tuples, 7.0)), \
            "failed bind must not queue a target copy before validating weights"
        assert len(done_calls) == before_done + 1, \
            "persistent plan must record completion even when bind raises"

        # P1-3: old traceback buffer must be dead BEFORE successor allocates via torch.empty.
        old_ref = weakref.ref(plan.back)
        del plan
        real_empty = torch.empty
        saw_dead_before_alloc = []

        def checked_empty(*args, **kwargs):
            saw_dead_before_alloc.append(old_ref() is None)
            return real_empty(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(torch, "empty", checked_empty)
            wv.viterbi_window_fused(torch.ones(4, 17), vectors, L, 2,
                                    weights=torch.ones(4, 17), chunk=32)
        assert saw_dead_before_alloc and saw_dead_before_alloc[0], \
            "old plan must be released before allocating its wider successor"
    finally:
        wv.window_plan_cache_clear()

    # P1-4: default-chunk cache hit stays stable when live free memory dips slightly,
    # and cross-thread reservations subtract from another thread's available default budget.
    wv.window_plan_cache_clear()
    dev = torch.device("cpu")
    try:
        column = _column_bytes(4, L, 2, native=True)
        # First thread caches a persistent plan sized to 32 columns, recording its retained bytes.
        with monkeypatch.context() as patch:
            patch.setattr(window_cost, "WINDOW_CHUNK_BYTES", 32 * column)
            plan_t1, _ = wv._plan_for_call(
                device=dev, rows=4, cols=16, arity=1, size=1 << L, rate=2,
                chunk=32, has_weights=False, cuda_kind="a1", default_chunk=True)
        assert plan_t1.chunk == 32 and wv._retained_bytes(dev) == plan_t1.buffer_bytes
        # A second call with default_chunk=True under tighter transient memory still hits plan_t1.
        with monkeypatch.context() as patch:
            patch.setattr(window_cost, "WINDOW_CHUNK_BYTES", 6 * column)
            plan_hit, _ = wv._plan_for_call(
                device=dev, rows=4, cols=12, arity=1, size=1 << L, rate=2,
                chunk=6, has_weights=False, cuda_kind="a1", default_chunk=True)
        assert plan_hit is plan_t1 and plan_hit.chunk == 32
        # A concurrent second thread sees thread 1's retained bytes against the shared device cap.
        other_chunks = []

        def worker():
            wv.window_plan_cache_clear()
            plans_t2, _ = wv._window_maps()
            other_ret = max(0, wv._retained_bytes(dev)
                            - wv._thread_retained_bytes(plans_t2, dev))
            assert other_ret == plan_t1.buffer_bytes
            budget = max(0, (plan_t1.buffer_bytes + 3 * column) - other_ret)
            other_chunks.append(window_cost.window_chunk(4, 1 << L, 1024,
                                                         dev, budget_bytes=budget))

        t = threading.Thread(target=worker)
        t.start()
        t.join(timeout=10)
        assert not t.is_alive() and other_chunks == [3]
    finally:
        wv.window_plan_cache_clear()
        assert wv._retained_bytes(dev) == 0


def test_r2_codex_regressions_warm_join_worker_exit_and_concurrent_first_plan(monkeypatch):
    """Regression coverage for #2957 Codex R2 P0-2 warm join and P1-4 exit/in-flight reservation."""
    import gc
    from types import SimpleNamespace
    import threading

    class Ext:
        def viterbi_a1_fused(self, tuples, wrows, table, ctl, back, states, final, rate, width, bc):
            pass

    monkeypatch.setenv(wv._GRAPH_ENV, "1")
    monkeypatch.delenv(wv._BEST_TILE_ENV, raising=False)
    monkeypatch.delenv(wv._SCAN_UNROLL_ENV, raising=False)
    monkeypatch.setattr(wv, "_cuda_ext", lambda device: Ext())
    monkeypatch.setattr(wv, "_L2_BUDGET", 4 << 20)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(multi_processor_count=48))
    wv.window_plan_cache_clear()
    dev = torch.device("cpu")

    # 1. P0-2: warm-up failure inside capture() must still join warm onto current stream.
    events = []

    class FakeStream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            events.append(f"{self.name}.wait({other.name})")

    current = FakeStream("current")
    warm = FakeStream("warm")
    plan = wv._WindowPlan(
        device=dev, rows=4, cols=8, arity=1, size=1 << L, rate=2, chunk=8,
        has_weights=False, owns_input=True, cuda_kind="a1")

    def fail_mid_warm():
        events.append("step_queued")
        raise RuntimeError("final launch failed")

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "device", lambda d: nullcontext())
        patch.setattr(torch.cuda, "current_stream", lambda d: current)
        patch.setattr(torch.cuda, "Stream", lambda device=None: warm)
        patch.setattr(torch.cuda, "stream", lambda s: nullcontext())
        patch.setattr(wv._WindowPlan, "one_batch", lambda self: fail_mid_warm())
        with pytest.raises(RuntimeError, match="final launch failed"):
            plan.capture(8)
    assert events == ["warm.wait(current)", "step_queued", "current.wait(warm)"]
    del plan

    # 2. P1-4: worker exiting without cache clear must not deadlock scan and must drop retained bytes.
    def exit_without_clear():
        wv._plan_for_call(
            device=dev, rows=4, cols=16, arity=1, size=1 << L, rate=2,
            chunk=16, has_weights=False, cuda_kind="a1", default_chunk=False)

    t_exit = threading.Thread(target=exit_without_clear)
    t_exit.start()
    t_exit.join(timeout=10)
    assert not t_exit.is_alive()
    gc.collect()
    assert wv._retained_bytes(dev) == 0

    # 3. P1-4: two concurrent first-time workers reserve bytes before allocation so worker 2 shrinks,
    # and a failed allocation releases its in-flight reservation cleanly.
    column = _column_bytes(64, L, 2, native=True)
    shared_budget = 7 * column
    monkeypatch.setattr(window_cost, "WINDOW_CHUNK_BYTES", shared_budget)
    monkeypatch.setattr(wv._WindowPlan, "drain", lambda p: None)

    t1_in_alloc = threading.Event()
    release_t1 = threading.Event()
    t1_tid = []
    results = {}
    real_empty = torch.empty

    def gated_empty(*args, **kwargs):
        if t1_tid and threading.get_ident() == t1_tid[0] and not t1_in_alloc.is_set():
            t1_in_alloc.set()
            assert release_t1.wait(timeout=10)
        return real_empty(*args, **kwargs)

    def run_worker(tag, hold_alloc=False):
        try:
            if hold_alloc:
                t1_tid.append(threading.get_ident())
            p, _ = wv._plan_for_call(
                device=dev, rows=64, cols=16, arity=1, size=1 << L, rate=2,
                chunk=7, has_weights=False, cuda_kind="a1", default_chunk=True)
            results[tag] = (p.chunk, p.buffer_bytes)
        finally:
            wv.window_plan_cache_clear()

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", gated_empty)
        t1 = threading.Thread(target=run_worker, args=("t1", True))
        t1.start()
        assert t1_in_alloc.wait(timeout=10)
        # While T1 holds its in-flight reservation before publishing, T2 allocates a competing plan.
        t2 = threading.Thread(target=run_worker, args=("t2", False))
        t2.start()
        t2.join(timeout=10)
        release_t1.set()
        t1.join(timeout=10)
    assert not t1.is_alive() and not t2.is_alive()
    assert results["t1"][0] == 7
    expected_t2_chunk = max(1, (shared_budget - results["t1"][1]) // column)
    assert results["t2"][0] == expected_t2_chunk < results["t1"][0]
    assert results["t1"][1] + results["t2"][1] <= shared_budget
    assert wv._retained_bytes(dev) == 0

    # Failed allocation releases its in-flight reservation cleanly.
    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("oom")))
        with pytest.raises(RuntimeError, match="oom"):
            wv._plan_for_call(
                device=dev, rows=64, cols=16, arity=1, size=1 << L, rate=2,
                chunk=7, has_weights=False, cuda_kind="a1", default_chunk=True)
    assert wv._retained_bytes(dev) == 0


def _a1_meta_plans(monkeypatch, budget):
    """``_plan_for_call`` for persistent a1 plans on ``meta`` under ``budget``: real admission, no kernel."""
    from types import SimpleNamespace

    monkeypatch.setenv(wv._GRAPH_ENV, "1")
    monkeypatch.delenv(wv._BEST_TILE_ENV, raising=False)
    monkeypatch.delenv(wv._SCAN_UNROLL_ENV, raising=False)
    monkeypatch.setattr(wv, "_cuda_ext", lambda device: None)
    monkeypatch.setattr(wv, "_L2_BUDGET", 4 << 20)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(multi_processor_count=48))
    monkeypatch.setattr(wv._WindowPlan, "drain", lambda plan: None)
    monkeypatch.setattr(window_cost, "WINDOW_CHUNK_BYTES", budget)

    def call(cols, chunk, has_weights, default_chunk, rows=1024, rate=2):
        return wv._plan_for_call(device=torch.device("meta"), rows=rows, cols=cols, arity=1,
                                 size=1 << L, rate=rate, chunk=chunk, has_weights=has_weights,
                                 cuda_kind="a1", default_chunk=default_chunk)[0]
    return call


@pytest.mark.parametrize("holder,expected", [("another thread", (3, 450)), ("this thread", (4, 448))])
def test_a_wide_default_plan_keeps_its_owned_inputs_in_the_shared_budget(monkeypatch, holder, expected):
    """``window_chunk`` prices a column's traceback, state and front. A persistent plan
    also owns its targets and weight rows over ``_plan_cols`` columns, so a 448-column
    default call priced at the scratch chunk overspent a tight shared budget (tessera#2957).
    This thread's plans leave first; then the chunk narrows until the plan fits beside
    what other threads retain, and a plan that does not fit even at one column runs alone.

    The sizes are counted from ``_plan_buffers``' allocations: an a1 R = 2 column of
    1024 steps is 1024 * (1024 + 8) state and traceback bytes plus a 4-byte cost, and
    the weighted targets of a 448-column plan (450 at a chunk of 3, 5 or 6) are
    2 * 1024 * 4 bytes a column. The budget is eight columns at ``window_chunk``'s price,
    8 * (1024 * 1032 + 4 * 2**14) = 8,978,432 bytes. The held plan (one column, no
    weights) is 1,126,428 bytes. A chunk of 4 is 7,963,996 bytes and 5 is 9,036,888, so
    alone the call fits 4. Beside the held plan the call has 7,852,004 bytes, which fits a
    chunk of 3 (6,924,064 bytes) and not 4. Before, the chunk was 8 alone and 6 beside it.
    """
    import threading

    meta = torch.device("meta")
    budget = 8 * _column_bytes(1024, L, 2, native=True)
    call = _a1_meta_plans(monkeypatch, budget)

    def wide():
        plan = call(448, 8, True, True)
        seen.append((wv._retained_bytes(meta), plan.chunk, plan.cols, plan.buffer_bytes))

    def hold():
        held.append(call(1, 1, False, False))
        ready.set()
        assert done.wait(timeout=60)
        wv.window_plan_cache_clear()

    seen, held, ready, done = [], [], threading.Event(), threading.Event()
    wv.window_plan_cache_clear()
    try:
        if holder == "another thread":
            holder_thread = threading.Thread(target=hold)
            holder_thread.start()
            assert ready.wait(timeout=60)
            assert held[0].buffer_bytes == 1_126_428
            wide()
            done.set()
            holder_thread.join(timeout=60)
            assert not holder_thread.is_alive()
        else:
            held.append(call(1, 1, False, False))
            wide()
            assert all(plan is not held[0] for plan in wv._window_maps()[0].values())
        retained, chunk, cols, nbytes = seen[0]
        assert retained <= budget, f"retained {retained} bytes over a {budget}-byte budget"
        assert (chunk, cols) == expected
        # One column does not fit a quarter-column budget: it runs alone, as before.
        monkeypatch.setattr(window_cost, "WINDOW_CHUNK_BYTES", budget // 32)
        wv.window_plan_cache_clear()
        seen.clear()
        wide()
        assert seen[0][1:3] == (1, 448) and seen[0][0] == seen[0][3] > budget // 32
    finally:
        done.set()
        wv.window_plan_cache_clear()


@pytest.mark.parametrize("cols,rows,rate,weights,allowance,chunk,nbytes", [
    (32768, 16, 2, False, 2_324_000, 5, 2_323_928),
    (448, 80, 14, True, 357_000, 4, 356_828),
    (32768, 16, 2, False, 2_300_000, 5, 2_323_928),
])
def test_a_default_plan_takes_the_widest_chunk_that_fits(monkeypatch, cols, rows, rate, weights,
                                                        allowance, chunk, nbytes):
    """A plan's bytes are not monotone in its chunk: ``_plan_cols`` rounds its columns up to
    whole chunks, and a narrower chunk adds descriptors (tessera#2957). So every chunk from
    ``window_chunk``'s down is priced: the call takes the widest that fits, and when none
    fits, the smallest plan.

    Plan bytes by chunk, counted from ``_plan_buffers`` (a1, L = 14, 4 MiB L2). 32,768
    columns of 16 rows at R = 2, no weights: 1 is 2,572,432, 2 is 2,392,340, 3 is 2,343,324,
    4 is 2,327,068, 5 is 2,323,928, 6 is 2,327,340, 7 is 2,334,496 and 8 is 2,343,980, and
    ``window_chunk`` starts at 2,324,000 // (16 * (1024 + 8) + 65536) = 28. A bisection
    went 28, 14, 7, 4, 2, 1 and admitted 1, 248,432 bytes over; 5 fits. Under 2,300,000
    bytes nothing fits and 5 is the smallest plan. 448 weighted columns of 80 rows at
    R = 14: 1 is 358,448, 2 is 356,564, 3 is 357,760, 4 is 356,828 and 5 is 358,648, so a
    bisection from 5 settled on 2 and 4 fits.
    """
    call = _a1_meta_plans(monkeypatch, allowance)
    wv.window_plan_cache_clear()
    try:
        plan = call(cols, 1, weights, True, rows=rows, rate=rate)
        assert (plan.chunk, plan.buffer_bytes) == (chunk, nbytes)
    finally:
        wv.window_plan_cache_clear()


def test_a_worker_that_exits_during_a_budget_scan_does_not_deadlock_it(monkeypatch):
    """The shared budget registers each thread's plan map by a weak reference, so an
    exited worker's plans stop counting (tessera#2957). A scan holds each live map
    while it reads it: a worker that exits mid-scan leaves the scan the map's last
    reference, and the map dies inside the scan, under the budget lock. A weakref
    callback that took that lock deadlocked the scan (#2957 Codex R2 P2)."""
    from types import SimpleNamespace
    import threading
    import weakref

    meta, probe = torch.device("meta"), object()
    wv.window_plan_cache_clear()
    base = wv._retained_bytes(meta)
    made, leave = threading.Event(), threading.Event()
    maps, witness, totals = [], [], []

    def worker():
        plans, _ = wv._window_maps()
        plans["probe"] = SimpleNamespace(device=probe, buffer_bytes=5)
        maps.append(weakref.ref(plans))
        made.set()
        assert leave.wait(timeout=30)

    real_key = wv._device_key

    def key(device):
        if device is not probe:
            return real_key(device)
        leave.set()                  # the worker exits while the scan holds its map
        exiting.join(timeout=30)
        witness.append(not exiting.is_alive() and maps[0]() is not None)
        return meta

    exiting = threading.Thread(target=worker, daemon=True)
    scan = threading.Thread(target=lambda: totals.append(wv._retained_bytes(meta)), daemon=True)
    try:
        exiting.start()
        assert made.wait(timeout=30)
        monkeypatch.setattr(wv, "_device_key", key)
        scan.start()
        scan.join(timeout=30)
        assert not scan.is_alive(), "the scan deadlocked when the exited worker's map died inside it"
    finally:
        leave.set()
        if scan.is_alive():
            # A deadlocked scan holds the budget lock, and interpreter exit would wait on it.
            # A plain lock is released from any thread; the reentrant one refuses.
            with contextlib.suppress(RuntimeError):
                wv._PLAN_BUDGET_LOCK.release()
    assert witness == [True] and totals == [base + 5] and maps[0]() is None
    assert wv._retained_bytes(meta) == base


@pytest.mark.parametrize("entry", ["encode", "fused"])
def test_both_entry_points_budget_the_targets_device(monkeypatch, entry):
    """The default chunk is sized from the budget of the device the targets are on."""
    asked = []

    def budget(device):
        asked.append(device)
        return 3 * _column_bytes(LM_HEAD_ROWS, L, 5)

    monkeypatch.setattr(window_cost, "window_chunk_bytes", budget)
    targets = torch.zeros(LM_HEAD_ROWS, 2)
    assert _chunk_of(entry, monkeypatch, targets, torch.zeros(1 << L, 1), 5) == 3
    assert asked == [targets.device]


@pytest.mark.parametrize("entry,kind,arity,rate,expected",
                         [path for path in PATHS if path[0] == "fused"])
def test_every_fused_plan_layout_of_lm_head_fits_the_budget(monkeypatch, entry, kind,
                                                           arity, rate, expected):
    """``_WindowPlan`` sizes its buffers from ``_layout``'s ``nmax``."""
    monkeypatch.setattr(wv, "_L2_BUDGET", 4 << 20)   # GB10: a sixth of 24 MB
    steps, cols, low = LM_HEAD_ROWS // arity, 2048, 1 << (L - rate)
    chunk = window_cost.window_chunk(steps, 1 << L, wv._back_row_bytes(kind, 1 << rate, low))
    nmax, width, descs = wv._layout(torch.device("cpu"), low, cols, chunk)
    assert nmax == chunk == expected and 1 <= width <= nmax
    covered = 0
    for goff, loff, m in descs:
        assert goff == covered and 1 <= m <= width
        assert goff - loff == goff // chunk * chunk and loff + m <= nmax
        covered += m
    assert covered == cols
    if kind is None:                                  # Triton: back + front_all
        assert nmax * steps * low + nmax * 4 * (1 << L) <= BUDGET
    else:                                             # CUDA: back + states_buf
        assert nmax * steps * _native_row(low, rate) + nmax * steps * 8 <= BUDGET


#: (arity, bytes of one column at L = 8, R = 3 over 24 rows): 24 * (32 + 8) + 4 * 256
#: at arity 1, and 12 * (32 + 8) + 4 * 256 at arity 2.
SMALL = [(1, 1984), (2, 1504)]


def _small(arity, seed):
    g = torch.Generator().manual_seed(seed)
    targets = torch.randn(24, 11, generator=g)
    vectors = torch.randn(256, arity, generator=g)
    weights = torch.rand(24, 11, generator=g) + 0.5
    return targets, vectors, weights


@pytest.fixture(params=["cpu", "chain"])
def path(request):
    """``cpu`` is ``_viterbi_window_cpu``; ``chain`` is the torch reference chain."""
    previous = torch.get_default_dtype()
    if request.param == "chain":
        torch.set_default_dtype(torch.float64)
    yield request.param
    torch.set_default_dtype(previous)


def _spy_encode_chunks(monkeypatch):
    seen, real = [], encode.window_chunk

    def tracked(*args, **kw):
        value = real(*args, **kw)
        seen.append(value)
        return value

    monkeypatch.setattr(encode, "window_chunk", tracked)
    return seen


@pytest.mark.parametrize("arity,column", SMALL)
def test_a_capped_default_chunk_returns_the_same_states(monkeypatch, path, arity, column):
    monkeypatch.setattr(window_cost, "WINDOW_CHUNK_BYTES", 4 * column - 1)   # three columns
    targets, vectors, weights = _small(arity, 2566 + arity)
    whole, _ = encode.viterbi_window(targets, vectors, 8, 3, weights, chunk=11)
    seen = _spy_encode_chunks(monkeypatch)
    states, sse = encode.viterbi_window(targets, vectors, 8, 3, weights)
    threes, sse3 = encode.viterbi_window(targets, vectors, 8, 3, weights, chunk=3)
    assert seen == [3]
    assert torch.equal(states, whole) and torch.equal(states, threes)
    assert sse.hex() == sse3.hex()
    costs = [encode.viterbi_window(x, vectors, 8, 3, w)[1]
             for x, w in zip(targets.split(1, 1), weights.split(1, 1))]
    expected = sum(float(part.sum()) for part in torch.tensor(costs).split(3))
    assert sse.hex() == expected.hex()
    quiet, none = encode.viterbi_window(targets, vectors, 8, 3, weights, want_sse=False)
    assert seen[-1] == 3
    assert torch.equal(quiet, whole) and none is None


@pytest.mark.parametrize("arity,column", SMALL)
def test_a_non_finite_column_stays_invalid_across_capped_chunks(monkeypatch, path,
                                                                 arity, column):
    monkeypatch.setattr(window_cost, "WINDOW_CHUNK_BYTES", 4 * column - 1)   # three columns
    targets, vectors, weights = _small(arity, 2566 + arity)
    clean, _ = encode.viterbi_window(targets, vectors, 8, 3, weights, chunk=11)
    targets[2, 0] = float("nan")       # the first chunk
    weights[5, 7] = float("inf")       # the third chunk
    seen = _spy_encode_chunks(monkeypatch)
    with pytest.raises(NonFiniteWindowCost):
        encode.viterbi_window(targets, vectors, 8, 3, weights)
    flag = torch.zeros((), dtype=torch.bool)
    states, sse = encode.viterbi_window(targets, vectors, 8, 3, weights,
                                        want_sse=False, nonfinite=flag)
    assert seen == [3, 3]
    clean[:, [0, 7]] = -1
    assert torch.equal(states, clean) and sse is None and bool(flag)


@pytest.mark.parametrize("bad_chunk", [0, -1, False, 1.5])
@pytest.mark.parametrize("entry", ["encode", "fused"])
def test_non_positive_explicit_chunk_is_refused(entry, bad_chunk):
    targets = torch.zeros(16, 4)
    vectors = torch.zeros(1 << 8, 1)
    fn = encode.viterbi_window if entry == "encode" else wv.viterbi_window_fused
    with pytest.raises(GrammarError, match="chunk must be a positive int"):
        fn(targets, vectors, 8, 3, chunk=bad_chunk)


def _cuda_ext():
    if not wv.fused_available():
        pytest.skip("the fused window Viterbi is a CUDA path")
    status, payload = wv._cuda_ext_status(torch.device("cuda"))
    if status == "no_toolchain":
        pytest.skip(f"CUDA C++ window_viterbi toolchain unavailable: {payload}")
    assert status == "loaded", payload


def _record_chunks(monkeypatch):
    """Record each fused call's chunk; the real ``_plan_for_call`` still runs."""
    seen, real = [], wv._plan_for_call
    monkeypatch.setattr(wv, "_plan_for_call", lambda **kw: (seen.append(kw["chunk"]), real(**kw))[1])
    return seen


#: (arity, rate, bytes of a reference column at L = 14 over 64 rows, the fused
#: chunk under a budget of three reference columns, CUDA kind). The CUDA C++
#: kernels pack R <= 4 in nibbles: at a1 R = 4 a column is 64 * (512 + 8) +
#: 65536 = 98,816 bytes and (4 * 131,584 - 1) // 98,816 = 5; at a2_u8 R = 4 a
#: column is 32 * (512 + 8) + 65536 = 82,176 bytes and (4 * 98,560 - 1) //
#: 82,176 = 4. They pack R = 2 in 2 bits: at a1 R = 2 a column is 64 * (1024 +
#: 8) + 65536 = 131,584 bytes and (4 * 328,192 - 1) // 131,584 = 9; at a2_u8
#: R = 2 a column is 32 * (1024 + 8) + 65536 = 98,560 bytes and
#: (4 * 196,864 - 1) // 98,560 = 7.
CUDA = [
    (1, 2, 64 * (4096 + 8) + 65536, 9, "a1"),
    (2, 2, 32 * (4096 + 8) + 65536, 7, "a2_u8"),
    (1, 4, 64 * (1024 + 8) + 65536, 5, "a1"),
    (1, 5, 64 * (512 + 8) + 65536, 3, "a1"),
    (1, 6, 64 * (256 + 8) + 65536, 3, "a1"),
    (2, 4, 32 * (1024 + 8) + 65536, 4, "a2_u8"),
    (2, 6, 32 * (256 + 8) + 65536, 3, None),          # Triton (dense arity-2 table)
    (2, 7, 32 * (128 + 8) + 65536, 3, "a2_u8"),
]


@pytest.mark.parametrize("graph", ["0", "1"])
@pytest.mark.parametrize("arity,rate,column,fused_chunk,kind", CUDA)
def test_cuda_capped_default_chunk_is_the_reference_bit_for_bit(monkeypatch, graph, arity, rate,
                                                                 column, fused_chunk, kind):
    _cuda_ext()
    monkeypatch.delenv(wv._BEST_TILE_ENV, raising=False)
    monkeypatch.delenv(wv._SCAN_UNROLL_ENV, raising=False)
    monkeypatch.setenv(wv._GRAPH_ENV, graph)
    monkeypatch.setattr(window_cost, "_cuda_chunk_bytes", lambda device: 4 * column - 1)   # three columns
    wv.window_plan_cache_clear()
    g = torch.Generator().manual_seed(2566 + rate)
    targets = torch.randn(64, 11, generator=g).cuda()
    weights = (torch.rand(64, 11, generator=g) + 0.5).cuda()
    if kind == "a2_u8":
        vectors = wv.IndexedWindowTable.from_codes(
            torch.randint(0, 256, (1 << L,), generator=g, dtype=torch.uint8).cuda(),
            torch.randn(256, 2, generator=g).cuda())
    else:
        vectors = torch.randn(1 << L, arity, generator=g).cuda()
    assert wv._select_cuda_kind(targets.device, L, rate, arity, kind == "a2_u8") == kind
    # A persistent plan also owns its inputs. The Triton plan's dense arity-2 table is
    # 131,072 bytes, so at a chunk of 3 the plan is 364,604 bytes, over the 295,935-byte
    # budget, and it runs at 2 (288,852 bytes); its SSE sums in chunks of 2 (tessera#2957).
    sse_chunk = 2 if graph == "1" and kind is None else fused_chunk
    ref, _ = encode.viterbi_window(targets, vectors, L, rate, weights, impl="reference")
    _, ref_sse = encode.viterbi_window(targets, vectors, L, rate, weights, chunk=sse_chunk,
                                       impl="reference")
    whole, _ = encode.viterbi_window(targets, vectors, L, rate, weights, chunk=11, impl="fused")
    seen = _record_chunks(monkeypatch)
    for _ in range(2):                              # the second call may replay a graph
        got, sse = encode.viterbi_window(targets, vectors, L, rate, weights, impl="fused")
        assert torch.equal(got, ref) and torch.equal(got, whole)
        assert sse.hex() == ref_sse.hex()
    assert seen == [fused_chunk, fused_chunk]
    wv.window_plan_cache_clear()


@pytest.mark.parametrize("rate,chunk", [(1, 16), (2, 16), (3, 16), (4, 33), (5, 33)])
def test_cuda_a_tall_default_call_allocates_inside_the_budget(monkeypatch, rate, chunk):
    """The issue's rows at 40 columns: the old default took all 40 at 127-254 MB each."""
    _cuda_ext()
    monkeypatch.delenv(wv._BEST_TILE_ENV, raising=False)
    monkeypatch.delenv(wv._SCAN_UNROLL_ENV, raising=False)
    monkeypatch.setenv(wv._GRAPH_ENV, "0")
    monkeypatch.setattr(window_cost, "_cuda_chunk_bytes", lambda device: BUDGET)
    wv.window_plan_cache_clear()
    try:
        g = torch.Generator().manual_seed(rate)
        targets = torch.randn(LM_HEAD_ROWS, 40, generator=g).cuda()
        vectors = torch.randn(1 << L, 1, generator=g).cuda()
        assert wv._select_cuda_kind(targets.device, L, rate, 1, False) == "a1"
        seen = _record_chunks(monkeypatch)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        states, _ = encode.viterbi_window(targets, vectors, L, rate, want_sse=False)
        torch.cuda.synchronize()
        out = states.numel() * states.element_size()
        assert torch.cuda.max_memory_allocated() - base <= BUDGET + out + (16 << 20)
        assert seen == [chunk]                          # the a1 kernel's 1-, 2-, 4- or 8-bit traceback
        whole, _ = encode.viterbi_window(targets, vectors, L, rate, chunk=40, want_sse=False)
        assert torch.equal(states, whole) and (states >= 0).all()
    finally:
        wv.window_plan_cache_clear()


def test_a_persistent_plan_holds_every_narrower_call_of_its_shape(monkeypatch):
    """A fractional rate gives one LDLQ block's columns to two rates in widths that vary
    by block (tessera#2957). The plan key holds no width: a persistent plan holds the
    next power of two of columns (or whole chunks), every narrower call of its shape runs
    on it, and a wider call builds its successor. Each call runs exactly the batches
    ``_layout`` gives its own width, reads only its own columns -- the columns past them
    are NaN here -- and gets its own states and SSE back.
    """
    from types import SimpleNamespace

    launches, captured = [], []

    class Ext:
        """The native kernel's ABI: each column's states are its index, its cost its first target."""

        def viterbi_a1_fused(self, tuples, wrows, table, ctl, back, states, final, rate, width, bc):
            goff, loff, m = ctl.tolist()
            launches.append((goff, loff, m))
            assert tuples[:, :, goff:goff + m].isfinite().all()
            states[:, loff:loff + m] = torch.arange(goff, goff + m)
            final[loff:loff + m] = tuples[0, 0, goff:goff + m]

    low = 1 << (L - 2)
    monkeypatch.setenv(wv._GRAPH_ENV, "1")
    monkeypatch.delenv(wv._BEST_TILE_ENV, raising=False)
    monkeypatch.delenv(wv._SCAN_UNROLL_ENV, raising=False)
    monkeypatch.setattr(wv, "_cuda_ext", lambda device: Ext())
    monkeypatch.setattr(wv, "_L2_BUDGET", 2 * low * 4 * 4)           # four columns a batch
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(multi_processor_count=48))
    monkeypatch.setattr(wv._WindowPlan, "capture", lambda plan, *m: captured.append((plan, m)))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())  # replay binds a CUDA device
    monkeypatch.setattr(wv._WindowPlan, "record_done", lambda plan: None)
    vectors = torch.zeros(1 << L, 1)
    g = torch.Generator().manual_seed(2957)
    rows, chunk, widths, ran_on = 3, 6, (13, 9, 16, 3, 1, 17, 11, 6), []
    wv.window_plan_cache_clear()
    try:
        for cols in widths:
            targets = torch.randn(rows, cols, generator=g)
            launches.clear()
            states, sse = wv.viterbi_window_fused(targets, vectors, L, 2, chunk=chunk)
            assert launches == wv._layout(torch.device("cpu"), low, cols, chunk)[2], cols
            assert torch.equal(states, torch.arange(cols).expand(rows, cols))
            expected = sum(float(part.sum()) for part in targets[0].split(chunk))
            assert sse.hex() == expected.hex()
            plan, = wv._window_maps()[0].values()
            ran_on.append(plan)
            plan.tuples[:, :, cols:] = float("nan")
        # 13 builds a 16-column plan and 17 an 18-column one (three whole chunks).
        assert [p.cols for p in ran_on] == [16] * 5 + [18] * 3
        assert len(set(map(id, ran_on))) == 2
        # The stub keeps no graph, so every call warms: on its own first batch.
        assert [m for _, m in captured] == [(min(4, cols),) for cols in widths]
    finally:
        wv.window_plan_cache_clear()


@pytest.mark.parametrize("columns", [32, 512])
def test_moe_plan_residency_and_lru(monkeypatch, columns):
    """Allocate the native plans on meta. Drive reuse, capacity eviction and clear."""
    from types import SimpleNamespace

    wv.window_plan_cache_clear()
    monkeypatch.setenv(wv._GRAPH_ENV, "1")
    monkeypatch.setattr(wv, "_L2_BUDGET", 4 << 20)
    monkeypatch.setattr(wv, "_cuda_ext", lambda device: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(multi_processor_count=48))
    drained = []
    monkeypatch.setattr(wv._WindowPlan, "drain", lambda p: drained.append(p))

    def plan(rows, arity, rate, cols):
        kind = "a1" if arity == 1 else "a2_u8"
        chunk = window_cost.window_chunk(rows // arity, 1 << L,
                                         wv._back_row_bytes(kind, 1 << rate, 1 << (L - rate)))
        return wv._plan_for_call(device=torch.device("meta"), rows=rows, cols=cols,
                                 arity=arity, size=1 << L, rate=rate, chunk=chunk,
                                 has_weights=True, cuda_kind=kind,
                                 gvec_rows=256 if arity == 2 else 0)[0]

    keys = [(rows, arity, rate, columns)
            for rows in (512, 2048)
            for arity, rates in ((1, range(2, 9)), (2, range(3, 9)))
            for rate in rates]
    try:
        made = [plan(*key) for key in keys]
        plans, seen = wv._window_maps()
        sizes = {p: sum(t.nbytes for field in p.__slots__
                        if isinstance(t := getattr(p, field), torch.Tensor)) for p in made}
        if columns == 32:
            assert len(drained) == 0
            assert [plan(*key) for key in keys] == made
            # The rungs that run R = 2..5 at half width replay the full-width plan.
            assert all(plan(rows, 1, rate, columns // 2) is plan(rows, 1, rate, columns)
                       for rows in (512, 2048) for rate in range(2, 6))
            assert [plan(*key) for key in keys] == made
            assert len(plans) == len(made) == 26
            for rows in range(1, 65 - len(keys)):
                plan(rows, 1, 8, 1)
            assert plan(*keys[0]) is made[0]
            plan(65, 1, 8, 1)
            assert drained == [made[1]]
        else:
            # Retain the longest LRU suffix whose real tensors fit the budget.
            remaining = list(made)
            while sum(sizes[p] for p in remaining) > window_cost.WINDOW_CHUNK_BYTES:
                remaining.pop(0)
            assert len(plans) == len(remaining)
            assert list(plans.values()) == remaining
            assert drained == made[:len(made) - len(remaining)]
            # Its two input copies alone exceed the budget.
            empty = torch.empty
            with monkeypatch.context() as patch:
                def allocate(*args, **kwargs):
                    assert not plans, "drain old plans before allocating an oversized plan"
                    return empty(*args, **kwargs)

                patch.setattr(torch, "empty", allocate)
                large = plan(2048, 1, 2, 1 << 19)
            assert list(plans.values()) == [large]
        assert all(p.buffer_bytes == size for p, size in sizes.items())
        retained = list(plans.values())
        before = len(drained)
        wv.window_plan_cache_clear()
        assert drained[before:] == retained
        assert not plans and not seen
    finally:
        wv.window_plan_cache_clear()
