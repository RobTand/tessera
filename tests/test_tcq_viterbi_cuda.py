"""The CUDA C++ TCQ trellis returns the reference's bytes (tessera#2472).

``csrc/tcq_viterbi.cu`` is ``tcq_fused.viterbi_columns_fused``'s default on
CUDA.  The contract is the one ``tests/test_tcq_fused.py`` holds the Triton
path to: identical anchors, identical body field and the identical ``sse``
float, against ``impl="reference"`` and against the Triton path.  Every
comparison here counts the extension's calls, so a build failure or a routing
predicate that says "unsupported" cannot pass these tests through Triton.
"""
from __future__ import annotations

import gc
import shutil
import subprocess

import pytest
import torch

from tessera import tcq_fused
from tessera.alphabet import SERIALISABLE_GRIDS
from tessera.encode import build_forest, viterbi_columns
from tessera.trellis import ConvCode

pytestmark = pytest.mark.skipif(
    not tcq_fused.fused_available(), reason="the fused TCQ trellis is a CUDA path")

CODE = ConvCode()


def _ext():
    status, payload = tcq_fused._cuda_ext_status(torch.device("cuda"))
    if status == "no_toolchain":
        pytest.skip(f"CUDA C++ tcq_viterbi toolchain unavailable: {payload}")
    assert status == "loaded", f"CUDA C++ tcq_viterbi extension failed to build: {payload!r}"
    return payload


class _Counted:
    """The extension, counting the calls that reach it."""

    def __init__(self, ext):
        self.ext, self.calls = ext, 0

    def prepare_tcq_tables(self, *args):
        return self.ext.prepare_tcq_tables(*args)

    def tcq_viterbi_fused(self, *args):
        self.calls += 1
        return self.ext.tcq_viterbi_fused(*args)


@pytest.fixture
def spy(monkeypatch):
    counted = _Counted(_ext())
    monkeypatch.setattr(tcq_fused, "_cuda_ext", lambda device: counted)
    return counted


def grid(name):
    return [g for g in SERIALISABLE_GRIDS.values() if g.name == name][0]


def forest_for(name, rate):
    return build_forest(rate, grid=grid(name))


def assert_identical(ref, got, what=""):
    (a0, b0, s0), (a1, b1, s1) = ref, got
    assert a1.dtype == torch.long and b1.dtype == torch.long, what
    assert a1.shape == a0.shape and b1.shape == b0.shape, what
    assert torch.equal(a0, a1), f"{what}: anchors differ at {int((a0 != a1).sum())} positions"
    assert torch.equal(b0, b1), f"{what}: body field differs at {int((b0 != b1).sum())} positions"
    assert type(s1) is type(s0), what
    assert s0 == s1, f"{what}: sse {s0!r} != {s1!r}"


def check(spy, monkeypatch, targets, forest, completion, span, weights=None, code=CODE,
          want_sse=True, ref_targets=None, ref_weights=None, what=""):
    """CUDA against the reference and against Triton, and proof the CUDA path ran."""
    ref_t = targets if ref_targets is None else ref_targets
    ref_w = weights if ref_weights is None else ref_weights
    ref = viterbi_columns(ref_t, forest, code, completion, span=span, weights=ref_w,
                          impl="reference", want_sse=want_sse)
    calls = spy.calls
    got = tcq_fused.viterbi_columns_fused(targets, weights, forest, code, completion, span,
                                          want_sse=want_sse)
    assert spy.calls == calls + 1, f"{what}: the CUDA C++ kernel did not run"
    with monkeypatch.context() as m:
        m.setattr(tcq_fused, "_cuda_ext", lambda device: None)
        triton = tcq_fused.viterbi_columns_fused(targets, weights, forest, code, completion,
                                                 span, want_sse=want_sse)
    assert spy.calls == calls + 1, f"{what}: the Triton arm reached the CUDA kernel"
    assert_identical(ref, got, f"{what} vs reference")
    assert_identical(triton, got, f"{what} vs Triton")
    return got


def test_cuda_ext_sass_has_zero_ffma_and_zero_spills():
    ext = _ext()
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not shutil.which(cuobjdump):
        pytest.skip("cuobjdump not available")
    out = subprocess.check_output([cuobjdump, "--dump-sass", ext.__file__], text=True)
    counts: dict[str, dict[str, int]] = {}
    fn = None
    for line in out.splitlines():
        if line.strip().startswith("Function :"):
            fn = line.split(":", 1)[1].strip()
            counts.setdefault(fn, dict(parsed=0, FFMA=0, LDL=0, STL=0))
            continue
        if fn is None or "/*" not in line:
            continue
        parts = line.split("*/", 1)[1].strip().split(None, 2)
        op = parts[1] if (parts and parts[0].startswith("@") and len(parts) > 1) else (
            parts[0] if parts else "")
        if not op:
            continue
        counts[fn]["parsed"] += 1
        for kind in ("FFMA", "LDL", "STL"):
            counts[fn][kind] += op.startswith(kind)
    for kernel in ("tcq_viterbi_hot_minima_kernel", "tcq_viterbi_hot_kernel",
                   "tcq_viterbi_general_kernel"):
        assert any(kernel in name for name in counts), f"missing {kernel}"
    assert sum(c["parsed"] for c in counts.values()) > 1000, "unexpectedly small SASS dump"
    offenders = {name: c for name, c in counts.items() if c["FFMA"] or c["LDL"] or c["STL"]}
    assert not offenders, f"SASS regression (FFMA/LDL/STL per function): {offenders}"


@pytest.mark.parametrize("weighted", [False, True], ids=["plain", "weighted"])
@pytest.mark.parametrize("cols", [1, 37, 512])
@pytest.mark.parametrize("steps", [256, 1024])
def test_hot_shape_matches_reference_and_triton(spy, monkeypatch, steps, cols, weighted):
    """E2M1x2@896 at span 2: the (512, 512) shape and the ``moe_up`` shape."""
    forest = forest_for("E2M1x2", 7)
    g = torch.Generator().manual_seed(steps + cols)
    targets = (torch.randn(2 * steps, cols, generator=g) * 2.0).cuda()
    weights = (torch.rand(2 * steps, cols, generator=g) + 0.5).cuda() if weighted else None
    check(spy, monkeypatch, targets, forest, 0, 2, weights, what=f"hot {steps}x{cols}")


def _matrix():
    """Every (grid, rate, completion) of the E2M1 family, as ``test_tcq_fused`` takes it."""
    cases = []
    for name, cap in (("E2M1", 3), ("E2M1x2", 7)):
        for rate in range(1, cap + 1):
            for completion in sorted({0, cap - rate, (cap - rate) // 2}):
                cases.append((name, rate, completion))
    return cases


@pytest.mark.parametrize("weighted", [False, True], ids=["plain", "weighted"])
@pytest.mark.parametrize("span", [1, 2, 3])
@pytest.mark.parametrize("name,rate,completion", _matrix())
def test_every_rate_span_and_completion(spy, monkeypatch, name, rate, completion, span, weighted):
    forest = forest_for(name, rate)
    arity = grid(name).arity
    g = torch.Generator().manual_seed(rate * 1000 + completion * 10 + span)
    targets = (torch.randn(36 * arity, 37, generator=g) * 2.0).cuda()
    weights = (torch.rand(36 * arity, 37, generator=g) + 0.5).cuda() if weighted else None
    check(spy, monkeypatch, targets, forest, completion, span, weights,
          what=f"{name} R{rate} c{completion} L{span} w={weighted}")


@pytest.mark.parametrize("memory", [4, 6, 8])
@pytest.mark.parametrize("name,rate,span,completion", [
    ("E2M1x2", 7, 2, 0), ("E2M1x2", 5, 3, 2), ("E2M1", 2, 1, 1),
])
def test_every_state_count(spy, monkeypatch, memory, name, rate, span, completion):
    """S = 16, 64 and 256: the ballot with fewer states than a warp, and with eight words."""
    forest = forest_for(name, rate)
    arity = grid(name).arity
    g = torch.Generator().manual_seed(memory)
    targets = (torch.randn(48 * arity, 41, generator=g) * 2.0).cuda()
    weights = (torch.rand(48 * arity, 41, generator=g) + 0.5).cuda()
    check(spy, monkeypatch, targets, forest, completion, span, weights,
          code=ConvCode(memory=memory), what=f"S={1 << memory} {name} R{rate} L{span}")


@pytest.mark.parametrize("wdtype", [None, torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tdtype", [torch.float32, torch.float16, torch.bfloat16])
def test_every_admitted_dtype(spy, monkeypatch, tdtype, wdtype):
    forest = forest_for("E2M1x2", 7)
    g = torch.Generator().manual_seed(17)
    targets = (torch.randn(72, 29, generator=g) * 2.0).to(tdtype).cuda()
    weights = (None if wdtype is None else
               (torch.rand(72, 29, generator=g) + 0.5).to(wdtype).cuda())
    check(spy, monkeypatch, targets, forest, 0, 2, weights, what=f"{tdtype} / {wdtype}")


def test_non_contiguous_and_negated_inputs(spy, monkeypatch):
    forest = forest_for("E2M1x2", 7)
    g = torch.Generator().manual_seed(23)
    targets = (torch.randn(64, 33, generator=g) * 2.0).cuda()
    weights = (torch.rand(64, 33, generator=g) + 0.5).cuda()
    strided_t = targets.t().contiguous().t()
    negated_w = torch._neg_view(-weights)
    assert not strided_t.is_contiguous() and negated_w.is_neg()
    check(spy, monkeypatch, strided_t, forest, 0, 2, negated_w,
          ref_targets=targets, ref_weights=weights, what="strided targets, negated weights")


def _tie_targets(rows, cols, seed):
    """E2M1 values, their exact midpoints and a zero band: exact equal costs everywhere.

    The same construction as ``tests/test_tcq_fused.py``'s tie test, which
    counts the point, fold and branch ties these inputs produce.
    """
    values = sorted({abs(v) for v in grid("E2M1").values})
    levels = sorted({s * (a + b) / 2 for a in values for b in values for s in (1, -1)})
    g = torch.Generator().manual_seed(seed)
    targets = torch.tensor(levels)[torch.randint(0, len(levels), (rows, cols), generator=g)]
    targets[:, : max(1, cols // 8)] = 0.0
    return targets.cuda()


@pytest.mark.parametrize("weighted", [False, True], ids=["plain", "weighted"])
@pytest.mark.parametrize("name,rate,span,completion", [
    ("E2M1x2", 7, 2, 0), ("E2M1x2", 5, 3, 2), ("E2M1x2", 3, 1, 4),
    ("E2M1", 3, 1, 0), ("E2M1", 2, 2, 1),
])
def test_exact_ties_break_to_the_first_index(spy, monkeypatch, name, rate, span, completion,
                                             weighted):
    forest = forest_for(name, rate)
    rows = 48 * grid(name).arity
    targets = _tie_targets(rows, 64, seed=rate + span)
    # A power-of-two weight keeps every product exact, so the ties survive.
    weights = torch.full((rows, 64), 4.0, device="cuda") if weighted else None
    check(spy, monkeypatch, targets, forest, completion, span, weights,
          what=f"ties {name} R{rate} L{span}")


@pytest.mark.parametrize("steps", [512, 514, 1024, 1026, 4096, 4098])
def test_hot_shape_at_every_choice_regime_edge(spy, monkeypatch, steps):
    """The hot forward kernel keeps 8 bytes of branch bits a super-step and column in 32 KiB.

    16 columns a CTA take 512 steps, 8 columns take 514 to 1024, and 1026 up
    put them in global scratch, with an even and an odd super-step count.
    """
    forest = forest_for("E2M1x2", 7)
    g = torch.Generator().manual_seed(steps)
    targets = (torch.randn(2 * steps, 37, generator=g) * 2.0).cuda()
    weights = (torch.rand(2 * steps, 37, generator=g) + 0.5).cuda()
    check(spy, monkeypatch, targets, forest, 0, 2, weights, what=f"hot {steps} steps")


def test_general_kernel_global_scratch(spy, monkeypatch):
    """S = 256 at span 1 is 36 bytes a step, so 1200 steps take global scratch."""
    forest = forest_for("E2M1", 2)
    g = torch.Generator().manual_seed(1200)
    targets = (torch.randn(1200, 8, generator=g) * 2.0).cuda()
    check(spy, monkeypatch, targets, forest, 1, 1, code=ConvCode(memory=8),
          what="general, global scratch")


def test_want_sse_false_returns_none(spy, monkeypatch):
    forest = forest_for("E2M1x2", 7)
    targets = torch.randn(64, 16, device="cuda")
    got = check(spy, monkeypatch, targets, forest, 0, 2, want_sse=False, what="want_sse=False")
    assert got[2] is None


def test_inference_mode_and_grad_bearing_inputs(spy, monkeypatch):
    forest = forest_for("E2M1x2", 6)
    g = torch.Generator().manual_seed(29)
    targets = (torch.randn(64, 24, generator=g) * 2.0).cuda()
    weights = (torch.rand(64, 24, generator=g) + 0.5).cuda()
    ref = viterbi_columns(targets, forest, CODE, 0, span=2, weights=weights, impl="reference")
    tcq_fused._tables.cache_clear()
    with torch.inference_mode():
        inferred = tcq_fused.viterbi_columns_fused(targets, weights, forest, CODE, 0, 2)
    assert_identical(ref, inferred, "inference_mode")
    # The tables built under inference mode serve an ordinary call.
    grad_t = targets.clone().requires_grad_(True)
    grad_w = weights.clone().requires_grad_(True)
    assert_identical(ref, tcq_fused.viterbi_columns_fused(grad_t, grad_w, forest, CODE, 0, 2),
                     "grad-bearing")
    assert spy.calls == 2


def test_cuda_graph_capture_and_replay(spy):
    ext = _ext()
    forest = forest_for("E2M1x2", 7)
    g = torch.Generator().manual_seed(31)
    first = torch.randn(128, 40, generator=g).cuda()
    second = torch.randn(128, 40, generator=g).cuda()
    weights = (torch.rand(128, 40, generator=g) + 0.5).cuda()
    targets = first.clone()
    dev = targets.device
    tcq_fused._tables.cache_clear()
    side = torch.cuda.Stream(device=dev)
    side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side):                       # build the ext and tables
        tcq_fused.viterbi_columns_fused(targets, weights, forest, CODE, 0, 2, want_sse=False)
    torch.cuda.current_stream(dev).wait_stream(side)
    tabs_ref = tcq_fused._tables(forest, 0, CODE, dev)
    shapes = [(t.shape, t.dtype) for t in (tabs_ref.dsub, tabs_ref.anchor, tabs_ref.prev, tabs_ref.subset)]
    del tabs_ref
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        anchors, bits, sse = tcq_fused.viterbi_columns_fused(
            targets, weights, forest, CODE, 0, 2, want_sse=False)
    assert sse is None
    # Run an eager call on a distinct stream so CUDACachingAllocator::recordStream
    # marks the TcqTables blocks as used across streams before cache eviction
    # leaves the graph as the sole remaining owner.
    other = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(other):
        tcq_fused.viterbi_columns_fused(second, weights, forest, CODE, 0, 2, want_sse=False)
    other.synchronize()
    # Evict the Python table cache and allocate matching-size CUDA buffers to
    # overwrite any freed allocator blocks; the graph's retained user object
    # must keep its private TcqTables storage alive across replays.
    tcq_fused._tables.cache_clear()
    gc.collect()
    clobber = [
        (torch.full(sh, -777.0 if dt.is_floating_point else 999999, dtype=dt, device=dev)
         for _ in range(4))
        for sh, dt in shapes
    ]
    clobber = [t for grp in clobber for t in grp]
    torch.cuda.synchronize()
    for source in (first, second):
        targets.copy_(source)
        graph.replay()
        ref = viterbi_columns(source, forest, CODE, 0, span=2, weights=weights, impl="reference",
                              want_sse=False)
        assert_identical(ref, (anchors, bits, None), "graph replay after cache eviction")
    assert spy.calls == 3
    ext.drain_retired_tcq_tables()
    del clobber, graph
    gc.collect()
    # Wait for CUDA's asynchronous destroy callback to publish the retired node
    # onto the lock-free stack before checking drain counts (bounded poll).
    _wait_retired_pending(ext)
    # Destroying the graph must defer tensor teardown off CUDA's callback thread
    # onto the lock-free retirement stack; draining on the host thread reclaims
    # it cleanly with no CUDA callback violation.
    assert ext.drain_retired_tcq_tables() >= 1
    assert not ext.retired_tcq_tables_pending()
    torch.cuda.synchronize()
    # A subsequent non-capturing call must also drain retired handles automatically.
    graph2 = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side):
        tcq_fused.viterbi_columns_fused(targets, weights, forest, CODE, 0, 2, want_sse=False)
    torch.cuda.current_stream(dev).wait_stream(side)
    with torch.cuda.graph(graph2):
        tcq_fused.viterbi_columns_fused(targets, weights, forest, CODE, 0, 2, want_sse=False)
    tcq_fused._tables.cache_clear()
    # Repopulate the cache BEFORE destroying graph2 so the eager call below hits
    # the cached TcqTables fast path (skipping prepare_tcq_tables) and proves
    # tcq_viterbi_fused itself drains retired handles.
    tcq_fused.viterbi_columns_fused(first, weights, forest, CODE, 0, 2, want_sse=False)
    del graph2
    gc.collect()
    _wait_retired_pending(ext)
    tcq_fused.viterbi_columns_fused(first, weights, forest, CODE, 0, 2, want_sse=False)
    assert not ext.retired_tcq_tables_pending()
    assert ext.drain_retired_tcq_tables() == 0
    torch.cuda.synchronize()


def _wait_retired_pending(ext, timeout_s: float = 5.0) -> None:
    import time

    deadline = time.monotonic() + timeout_s
    while not ext.retired_tcq_tables_pending():
        if time.monotonic() >= deadline:
            pytest.fail(
                f"timed out after {timeout_s:.1f}s waiting for CUDA graph teardown "
                "callback to publish retired TcqTables"
            )
        time.sleep(0.001)


@pytest.mark.parametrize("capture_error_mode", ["global", "thread_local"])
def test_triton_graph_capture_with_pending_tables_event(monkeypatch, capture_error_mode):
    """Cross-stream Triton CUDA graph capture must wait on a pending _tables
    readiness event (without invalidating capture) and retain the table
    storage across _tables cache eviction."""
    forest = forest_for("E2M1x2", 7)
    g = torch.Generator().manual_seed(91)
    first = torch.randn(32, 16, generator=g).cuda()
    second = torch.randn(32, 16, generator=g).cuda()
    targets = first.clone()
    weights = (torch.rand(32, 16, generator=g) + 0.5).cuda()
    dev = targets.device
    monkeypatch.setattr(tcq_fused, "_cuda_ext", lambda device: None)
    # Warm Triton kernels so capture records launches without JIT compilation.
    tcq_fused.viterbi_columns_fused(targets, weights, forest, CODE, 0, 2, want_sse=False)
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()

    pool = torch.cuda.graph_pool_handle()
    s1 = torch.cuda.Stream(device=dev)
    s2 = torch.cuda.Stream(device=dev)
    # Build _tables on s1, poison dsub, sleep on s1, then restore dsub and
    # re-record tabs.ready. While s1 sleeps, tabs.dsub holds poisoned values,
    # so replaying the graph on s2 before s1 completes can match reference
    # ONLY if capture recorded an external wait on tabs.ready.
    tcq_fused._tables.cache_clear()
    with torch.cuda.stream(s1):
        tabs = tcq_fused._tables(forest, 0, CODE, dev)
        assert tabs.ready is not None and tabs.ready_external
        dsub_good = tabs.dsub.clone()
        dsub_shape, dsub_dtype = tabs.dsub.shape, tabs.dsub.dtype
        anchor_shape, anchor_dtype = tabs.anchor.shape, tabs.anchor.dtype
        prev_shape, prev_dtype = tabs.prev.shape, tabs.prev.dtype
        tabs.dsub.fill_(1e6)
        torch.cuda._sleep(500_000_000)
        tabs.dsub.copy_(dsub_good)
        tabs.ready.record(s1)
    assert not tabs.ready.query(), "readiness event must still be pending when capture starts"

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s2):
        graph.capture_begin(pool=pool, capture_error_mode=capture_error_mode)
        try:
            anchors, bits, sse = tcq_fused.viterbi_columns_fused(
                targets, weights, forest, CODE, 0, 2, want_sse=False)
        finally:
            graph.capture_end()
    assert sse is None
    assert not tabs.ready.query(), "readiness event must still be pending when replay 1 launches"

    # Launch replay 1 on s2 BEFORE s1 completes; copy and replay share s2.
    with torch.cuda.stream(s2):
        targets.copy_(first)
        graph.replay()
    s2.synchronize()
    s1.synchronize()
    ref1 = viterbi_columns(first, forest, CODE, 0, span=2, weights=weights,
                           impl="reference", want_sse=False)
    assert_identical(ref1, (anchors, bits, None),
                     f"Triton graph replay 1 ({capture_error_mode}) after pending _tables")

    # Drop local table refs, evict _tables cache, rebuild tables for a second
    # Triton capture, and churn the allocator with poisoned same-shaped tensors.
    # Keying retention by a retained object (id(tabs.dsub)) guarantees that
    # graph 2 cannot reuse graph 1's key and release graph 1's tables/event
    # even when CPython reuses id(tabs) for the rebuilt _Tables instance.
    third = torch.randn(32, 16, generator=g).cuda()
    targets2 = torch.zeros_like(third)
    retained_after_g1 = len(tcq_fused._CAPTURED_TRITON_REFS)
    old_tabs_id = id(tabs)
    assert old_tabs_id not in tcq_fused._CAPTURED_TRITON_REFS or any(
        old_tabs_id == id(obj) for obj in tcq_fused._CAPTURED_TRITON_REFS[old_tabs_id]
    ), "retention map keyed by id(tabs) without retaining tabs can drop graph 1's tables on ID reuse"
    del tabs, dsub_good
    tabs2 = None
    for _ in range(32):
        tabs2 = None
        tcq_fused._tables.cache_clear()
        gc.collect()
        with torch.cuda.stream(s1):
            tabs2 = tcq_fused._tables(forest, 0, CODE, dev)
        if id(tabs2) == old_tabs_id:
            break
    graph2 = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s2):
        graph2.capture_begin(capture_error_mode=capture_error_mode)
        try:
            anchors2, bits2, sse2 = tcq_fused.viterbi_columns_fused(
                targets2, weights, forest, CODE, 0, 2, want_sse=False)
        finally:
            graph2.capture_end()
    assert sse2 is None
    assert len(tcq_fused._CAPTURED_TRITON_REFS) == retained_after_g1 + 1, (
        "second Triton capture after cache clear must not overwrite graph 1's retained tables"
    )
    del tabs2
    tcq_fused._tables.cache_clear()
    gc.collect()
    churn = (
        [torch.full(dsub_shape, 1e6, dtype=dsub_dtype, device=dev) for _ in range(16)]
        + [torch.full(anchor_shape, 999999, dtype=anchor_dtype, device=dev) for _ in range(16)]
        + [torch.full(prev_shape, 999999, dtype=prev_dtype, device=dev) for _ in range(16)]
    )
    torch.cuda.synchronize()
    del churn

    with torch.cuda.stream(s2):
        targets.copy_(second)
        graph.replay()
        targets2.copy_(third)
        graph2.replay()
    s2.synchronize()
    ref2 = viterbi_columns(second, forest, CODE, 0, span=2, weights=weights,
                           impl="reference", want_sse=False)
    ref3 = viterbi_columns(third, forest, CODE, 0, span=2, weights=weights,
                           impl="reference", want_sse=False)
    assert_identical(ref2, (anchors, bits, None),
                     f"Triton graph 1 replay 2 ({capture_error_mode}) after cache clear + graph 2")
    assert_identical(ref3, (anchors2, bits2, None),
                     f"Triton graph 2 replay ({capture_error_mode}) after cache clear")


def test_tables_fallback_when_event_rejects_external(monkeypatch):
    """Builds without torch.cuda.Event(external=...): table creation completes
    synchronously outside capture so immediate cross-stream capture and eager
    calls succeed, a pending non-external upload fails closed during capture,
    and one eager call outside capture deterministically invokes
    ``ready.synchronize()`` to complete the stated recovery."""
    forest = forest_for("E2M1x2", 7)
    g = torch.Generator().manual_seed(93)
    targets = torch.randn(32, 16, generator=g).cuda()
    weights = (torch.rand(32, 16, generator=g) + 0.5).cuda()
    dev = targets.device
    # Warm Triton kernels before simulating a build without Event(external=...).
    with monkeypatch.context() as m:
        m.setattr(tcq_fused, "_cuda_ext", lambda device: None)
        tcq_fused.viterbi_columns_fused(targets, weights, forest, CODE, 0, 2, want_sse=False)
    torch.cuda.synchronize()
    ref = viterbi_columns(targets, forest, CODE, 0, span=2, weights=weights, impl="reference")

    orig_event = torch.cuda.Event
    event_state: dict = {"sync_calls": 0}

    class _ControlledLegacyEvent(orig_event):
        """Real non-external CUDA event with deterministic query/sync tracking."""

        def __init__(self, *args, **kwargs):
            if "external" in kwargs:
                raise TypeError("Event.__init__() got an unexpected keyword argument 'external'")
            super().__init__(*args, **kwargs)
            self._synced = False

        def record(self, stream=None):
            self._synced = False
            return super().record(stream) if stream is not None else super().record()

        def query(self):
            return bool(self._synced) and bool(super().query())

        def synchronize(self):
            super().synchronize()
            self._synced = True
            event_state["sync_calls"] += 1

    monkeypatch.setattr(torch.cuda, "Event", _ControlledLegacyEvent)
    tcq_fused._tables.cache_clear()
    s1 = torch.cuda.Stream(device=dev)
    s2 = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s1):
        tabs = tcq_fused._tables(forest, 0, CODE, dev)
    assert tabs.ready is not None and tabs.ready_external is False
    assert tabs.ready_done[0] is True
    assert event_state["sync_calls"] == 1

    # Capture directly after table creation (before any eager call or manual sync).
    with monkeypatch.context() as m:
        m.setattr(tcq_fused, "_cuda_ext", lambda device: None)
        graph_init = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s2):
            graph_init.capture_begin(capture_error_mode="thread_local")
            try:
                ia, ib, isse = tcq_fused.viterbi_columns_fused(
                    targets, weights, forest, CODE, 0, 2, want_sse=False)
            finally:
                graph_init.capture_end()
        assert isse is None
        with torch.cuda.stream(s2):
            graph_init.replay()
        s2.synchronize()
    assert_identical((ref[0], ref[1], None), (ia, ib, None),
                     "Legacy event fallback immediate cross-stream capture")

    # Eager cross-stream CUDA C++ and Triton calls also succeed bit-exact.
    with torch.cuda.stream(s2):
        out_cuda = tcq_fused.viterbi_columns_fused(targets, weights, forest, CODE, 0, 2)
    with monkeypatch.context() as m:
        m.setattr(tcq_fused, "_cuda_ext", lambda device: None)
        with torch.cuda.stream(s2):
            out_triton = tcq_fused.viterbi_columns_fused(targets, weights, forest, CODE, 0, 2)
    torch.cuda.synchronize()
    assert_identical(ref, out_cuda, "Legacy event fallback CUDA eager")
    assert_identical(ref, out_triton, "Legacy event fallback Triton eager")

    # Drive a pending non-external upload deterministically through capture
    # refusal and the single-eager-call recovery path (no GPU sleep race).
    with torch.cuda.stream(s1):
        tabs.ready.record(s1)
    tabs.ready_done[0] = False
    sync_before = event_state["sync_calls"]
    assert not tabs.ready.query()
    with monkeypatch.context() as m:
        m.setattr(tcq_fused, "_cuda_ext", lambda device: None)
        graph_bad = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s2):
            graph_bad.capture_begin(capture_error_mode="thread_local")
            try:
                with pytest.raises(RuntimeError, match="external=True"):
                    tcq_fused.viterbi_columns_fused(
                        targets, weights, forest, CODE, 0, 2, want_sse=False)
            finally:
                graph_bad.capture_end()
        assert not tabs.ready.query(), "event must stay pending right before recovery eager call"
        # Stated recovery: one eager call outside capture must invoke synchronize().
        with torch.cuda.stream(s2):
            tcq_fused.viterbi_columns_fused(targets, weights, forest, CODE, 0, 2, want_sse=False)
        assert event_state["sync_calls"] == sync_before + 1, (
            "recovery eager call must invoke ready.synchronize() on pending non-external event"
        )
        assert tabs.ready_done[0] is True
        graph_ok = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s2):
            graph_ok.capture_begin(capture_error_mode="thread_local")
            try:
                ca, cb, csse = tcq_fused.viterbi_columns_fused(
                    targets, weights, forest, CODE, 0, 2, want_sse=False)
            finally:
                graph_ok.capture_end()
        assert csse is None
        with torch.cuda.stream(s2):
            graph_ok.replay()
        s2.synchronize()
    assert_identical((ref[0], ref[1], None), (ca, cb, None),
                     "Legacy event fallback recovered cross-stream capture")


def test_tables_cross_stream_ordering_and_lifetime(monkeypatch):
    """Cross-stream CUDA and Triton consumers must wait on _tables's event and record_stream."""
    ext = _ext()
    forest = forest_for("E2M1x2", 7)
    g = torch.Generator().manual_seed(77)
    targets = torch.randn(32, 16, generator=g).cuda()
    weights = (torch.rand(32, 16, generator=g) + 0.5).cuda()
    dev = targets.device
    tcq_fused._tables.cache_clear()

    s1 = torch.cuda.Stream(device=dev)
    s2 = torch.cuda.Stream(device=dev)
    s3 = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s1):
        tabs = tcq_fused._tables(forest, 0, CODE, dev)
    assert isinstance(tabs.ready, torch.cuda.Event)
    expected_ptrs = {t.data_ptr() for t in (tabs.dsub, tabs.anchor, tabs.prev, tabs.subset)}

    waited: list[tuple[int, int]] = []
    recorded: list[tuple[int, int]] = []
    prepare_saw_wait: list[bool] = []
    prepare_saw_record: list[bool] = []
    orig_wait = torch.cuda.Stream.wait_event
    orig_record = torch.Tensor.record_stream
    orig_prepare = ext.prepare_tcq_tables

    def spy_wait(self, event):
        waited.append((self.cuda_stream, id(event)))
        return orig_wait(self, event)

    def spy_record(self, stream):
        recorded.append((self.data_ptr(), stream.cuda_stream))
        return orig_record(self, stream)

    def spy_prepare(*args, **kwargs):
        cur_sid = torch.cuda.current_stream(dev).cuda_stream
        prepare_saw_wait.append((cur_sid, id(tabs.ready)) in waited)
        rec_now = {ptr for ptr, sid in recorded if sid == cur_sid}
        prepare_saw_record.append(expected_ptrs <= rec_now)
        return orig_prepare(*args, **kwargs)

    # Drive Event.query() -> False deterministically so both consumers must wait.
    monkeypatch.setattr(torch.cuda.Event, "query", lambda self: False)
    monkeypatch.setattr(torch.cuda.Stream, "wait_event", spy_wait)
    monkeypatch.setattr(torch.Tensor, "record_stream", spy_record)

    class _ProxyExt:
        def __getattr__(self, name):
            return spy_prepare if name == "prepare_tcq_tables" else getattr(ext, name)

    proxy = _ProxyExt()
    with monkeypatch.context() as m:
        m.setattr(tcq_fused, "_cuda_ext", lambda device: proxy)
        with torch.cuda.stream(s2):
            out_cuda = tcq_fused.viterbi_columns_fused(targets, weights, forest, CODE, 0, 2)
    with monkeypatch.context() as m:
        m.setattr(tcq_fused, "_cuda_ext", lambda device: None)
        with torch.cuda.stream(s3):
            out_triton = tcq_fused.viterbi_columns_fused(targets, weights, forest, CODE, 0, 2)
    torch.cuda.synchronize()

    assert prepare_saw_wait == [True], "prepare_tcq_tables cloned before wait_event on s2"
    assert prepare_saw_record == [True], "prepare_tcq_tables cloned before record_stream on s2"
    assert (s2.cuda_stream, id(tabs.ready)) in waited, "missing wait_event on s2 (CUDA path)"
    assert (s3.cuda_stream, id(tabs.ready)) in waited, "missing wait_event on s3 (Triton path)"
    recorded_s2 = {ptr for ptr, sid in recorded if sid == s2.cuda_stream}
    recorded_s3 = {ptr for ptr, sid in recorded if sid == s3.cuda_stream}
    assert expected_ptrs <= recorded_s2, f"missing record_stream on s2: {expected_ptrs - recorded_s2}"
    assert expected_ptrs <= recorded_s3, f"missing record_stream on s3: {expected_ptrs - recorded_s3}"
    ref = viterbi_columns(targets, forest, CODE, 0, span=2, weights=weights, impl="reference")
    assert_identical(ref, out_cuda, "cross-stream CUDA first prepare")
    assert_identical(ref, out_triton, "cross-stream Triton read")


def _direct_args(ext, steps=8, cols=4):
    tabs = tcq_fused._tables(forest_for("E2M1x2", 7), 0, CODE, torch.device("cuda"))
    ctabs = ext.prepare_tcq_tables(tabs.dsub, tabs.anchor, tabs.prev, tabs.subset)
    return dict(
        x=torch.randn(2 * steps, cols, device="cuda"), w=None, tables=ctabs,
        anchors=torch.empty(steps, cols, dtype=torch.long, device="cuda"),
        bits=torch.empty(steps, cols, dtype=torch.long, device="cuda"),
        final_cost=torch.empty(cols, device="cuda"), span=2)


def _call(ext, args):
    keys = ("x", "w", "tables", "anchors", "bits", "final_cost", "span")
    ext.tcq_viterbi_fused(*(args[k] for k in keys))


def test_prepare_tcq_tables_refuses_out_of_range_indices_and_isolates_storage():
    ext = _ext()
    tabs = tcq_fused._tables(forest_for("E2M1x2", 7), 0, CODE, torch.device("cuda"))
    S = CODE.states
    # Positive control + storage isolation: mutating caller tensors after
    # prepare_tcq_tables cannot corrupt the prepared handle.
    prev_mut = tabs.prev.clone()
    sub_mut = tabs.subset.clone()
    prepared = ext.prepare_tcq_tables(tabs.dsub, tabs.anchor, prev_mut, sub_mut)
    prev_mut.fill_(999999)
    sub_mut.fill_(999999)
    x = torch.randn(16, 4, device="cuda")
    anchors = torch.empty(8, 4, dtype=torch.long, device="cuda")
    bits = torch.empty_like(anchors)
    final_cost = torch.empty(4, device="cuda")
    ext.tcq_viterbi_fused(x, None, prepared, anchors, bits, final_cost, 2)
    torch.cuda.synchronize()
    ref = viterbi_columns(x, forest_for("E2M1x2", 7), CODE, 0, span=2, impl="reference")
    assert_identical(ref, (anchors, bits, float(final_cost.sum())), "isolated prepared tables")

    # Direct native boundary refusals BEFORE any kernel launch (no device __trap).
    for bad_val in (-1, S):
        bad_prev = tabs.prev.clone()
        bad_prev[3] = bad_val
        with pytest.raises(RuntimeError, match="prev_tab"):
            ext.prepare_tcq_tables(tabs.dsub, tabs.anchor, bad_prev, tabs.subset)
    for bad_val in (-1, 4):
        bad_sub = tabs.subset.clone()
        bad_sub[5] = bad_val
        with pytest.raises(RuntimeError, match="sub_tab"):
            ext.prepare_tcq_tables(tabs.dsub, tabs.anchor, tabs.prev, bad_sub)
    with pytest.raises(RuntimeError, match="int32"):
        ext.prepare_tcq_tables(tabs.dsub, tabs.anchor, tabs.prev.long(), tabs.subset)
    with pytest.raises(RuntimeError, match="CUDA"):
        ext.prepare_tcq_tables(tabs.dsub.cpu(), tabs.anchor, tabs.prev, tabs.subset)
    with pytest.raises(RuntimeError, match="power of two"):
        ext.prepare_tcq_tables(tabs.dsub[:12], tabs.anchor[:12], tabs.prev, tabs.subset)
    with pytest.raises(RuntimeError, match="power of two"):
        ext.prepare_tcq_tables(tabs.dsub, tabs.anchor, tabs.prev[:12], tabs.subset[:12])


@pytest.mark.parametrize("change,match", [
    (lambda a: a.update(bits=a["anchors"]), "overlap"),
    (lambda a: a.update(final_cost=a["x"].view(-1)[: a["final_cost"].numel()]), "overlap"),
    (lambda a: a.update(x=a["x"].double()), "float32"),
    (lambda a: a.update(w=a["x"].half()), "float32"),
    (lambda a: a.update(anchors=a["anchors"].int()), "int64"),
    (lambda a: a.update(x=a["x"][:-2]), r"steps \* arity"),
    (lambda a: a.update(final_cost=a["final_cost"][:-1]), r"float32\[cols\]"),
    (lambda a: a.update(x=a["x"].t().contiguous().t()), "contiguous"),
    (lambda a: a.update(x=torch._neg_view(a["x"])), "non-negated"),
    (lambda a: a.update(span=4), "span"),
    (lambda a: a.update(span=3), "multiple of span"),
    (lambda a: a.update(x=a["x"].cpu()), "CUDA"),
], ids=["outputs-overlap", "output-overlaps-input", "x-float64", "w-float16",
        "anchors-int32", "x-shape", "final-cost-shape", "x-strided", "x-negated", "span-4",
        "steps-not-multiple", "x-cpu"])
def test_malformed_inputs_are_refused_by_name(change, match):
    ext = _ext()
    args = _direct_args(ext)
    _call(ext, args)                                     # the positive control runs
    torch.cuda.synchronize()
    change(args)
    with pytest.raises(RuntimeError, match=match):
        _call(ext, args)


def test_a_nan_column_keeps_a_real_point_and_sets_the_flag(spy, monkeypatch):
    """tessera#2878: the general kernel at ``J = 1`` with every metric of a column NaN.

    The lane seed was ``(+inf, INT_MAX)`` and a NaN never wins, so the kernel
    stored point 255 and the traceback read past the anchor table.  Each
    path now leaves a real anchor, sets ``nonfinite`` and keeps the finite
    columns of the reference.
    """
    forest = forest_for("E2M1", 3)
    g = torch.Generator().manual_seed(2878)
    targets = (torch.randn(64, 5, generator=g) * 2.0).cuda()
    targets[:, 2] = float("nan")
    keep = [0, 1, 3, 4]
    ref = viterbi_columns(targets[:, keep].contiguous(), forest, CODE, 0, impl="reference")
    table = tcq_fused._tables(forest, 0, CODE, targets.device).anchor.long()
    for arm, ext in (("cuda", spy), ("triton", None)):
        flag = torch.zeros((), dtype=torch.bool, device="cuda")
        with monkeypatch.context() as m:
            if ext is None:
                m.setattr(tcq_fused, "_cuda_ext", lambda device: None)
            anchors, bits, _ = tcq_fused.viterbi_columns_fused(
                targets, None, forest, CODE, 0, 1, want_sse=False, nonfinite=flag)
        assert bool(flag), arm
        assert bool(torch.isin(anchors[:, 2], table).all()), arm
        assert torch.equal(anchors[:, keep], ref[0]) and torch.equal(bits[:, keep], ref[1]), arm
