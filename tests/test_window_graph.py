"""The persistent window plan returns the reference's bytes, not merely its answer.

``window_viterbi.viterbi_window_fused`` is the machine behind the WINDOW body,
which is the default E4M3 wire -- the shipping per-channel recipe.  Its batch is
two Triton launches at fixed pointers with a three-integer descriptor on the
device, so one capture replays for every batch.

LDLQ makes the calls narrow instead of few.  ``ldl_block`` columns is ONE batch,
so the same tensor, the same table and the same rate ran captured when it was
encoded in one call and eager when it was encoded in ``cols / ldl_block`` of
them -- hundreds of times a pass (issue #94).  A plan kept per shape fixes that
by paying the capture once.

The contract between the two spellings is *identity*, not tolerance.  A trellis
is a chain of decisions, so a last-ulp difference in one branch cost flips a
state, and every state after it, and changes the bytes an artifact ships.  These
tests hold that line on the axes that can break it: rate, window width, arity,
the weighted branch metric, odd column counts, a plan reused across calls with
different data, and the whole encoder under an LDLQ schedule.
"""
import pytest
import torch

from tessera.encode import viterbi_window
from tessera.window_viterbi import (_window_maps, fused_available,
                                    window_plan_cache_clear)

pytestmark = pytest.mark.skipif(
    not fused_available(),
    reason="the fused window Viterbi is a CUDA path and needs triton")


def _case(L, R, arity, rows, cols, weighted, seed):
    g = torch.Generator().manual_seed(seed)
    targets = torch.randn(rows, cols, generator=g).cuda()
    vectors = torch.randn(1 << L, arity, generator=g).cuda()
    weights = (torch.rand(rows, cols, generator=g).cuda() + 0.5) if weighted else None
    return targets, vectors, weights


@pytest.mark.parametrize("L,R,arity,rows,cols,weighted", [
    (14, 4, 1, 128, 16, False),    # the shipping E4M3 wire's L and rung
    (14, 4, 1, 128, 16, True),     # ... under the CHANNEL plane's (s/s.max)^2
    (14, 5, 1, 128, 30, True),     # the odd width a Bresenham schedule leaves
    (12, 4, 1, 64, 3, False),      # the two-or-three column remainder call
    (10, 2, 2, 64, 16, True),      # arity 2
    (10, 8, 1, 64, 16, False),     # the wide fan the runtime scan exists for
])
def test_the_persistent_plan_is_the_reference(L, R, arity, rows, cols, weighted):
    """Every call on a repeated shape returns the reference's states and its
    ``sse`` float -- the first, which is eager, and the ones after, which
    replay a captured graph."""
    targets, vectors, weights = _case(L, R, arity, rows, cols, weighted, seed=L * 31 + R)
    ref, sse_ref = viterbi_window(targets, vectors, L, R, weights=weights,
                                  impl="reference")
    window_plan_cache_clear()
    for _ in range(3):
        got, sse = viterbi_window(targets, vectors, L, R, weights=weights,
                                  impl="fused")
        assert torch.equal(got, ref)
        assert sse == sse_ref


@pytest.mark.parametrize("lever", ["0", "1", None])
def test_every_capture_lever_returns_one_answer(lever, monkeypatch):
    """``0`` is the eager loop, ``1`` captures on first sight, unset lets the
    rules decide.  The knob picks the machine and never the answer."""
    if lever is None:
        monkeypatch.delenv("TESSERA_WINDOW_GRAPH", raising=False)
    else:
        monkeypatch.setenv("TESSERA_WINDOW_GRAPH", lever)
    targets, vectors, weights = _case(14, 4, 1, 128, 16, True, seed=101)
    ref, sse_ref = viterbi_window(targets, vectors, 14, 4, weights=weights,
                                  impl="reference")
    window_plan_cache_clear()
    for _ in range(3):
        got, sse = viterbi_window(targets, vectors, 14, 4, weights=weights,
                                  impl="fused")
        assert torch.equal(got, ref) and sse == sse_ref


def test_a_reused_plan_does_not_leak_the_previous_call():
    """A plan owns its fronts and its traceback, so a second call must not read
    the first's: different targets through one plan give the reference's bytes
    for THEM, and coming back to the first gives the first's again."""
    first, vectors, _ = _case(14, 4, 1, 128, 16, False, seed=5)
    second, _, _ = _case(14, 4, 1, 128, 16, False, seed=6)
    want_first = viterbi_window(first, vectors, 14, 4, impl="reference")
    want_second = viterbi_window(second, vectors, 14, 4, impl="reference")
    window_plan_cache_clear()
    order = [first, second, first, second, first]
    wants = [want_first, want_second, want_first, want_second, want_first]
    for targets, want in zip(order, wants):
        got, sse = viterbi_window(targets, vectors, 14, 4, impl="fused")
        assert torch.equal(got, want[0]) and sse == want[1]


def test_a_reused_plan_reads_this_call_s_table():
    """The reconstruction table is bound per call, not baked into the plan: two
    tables through one shape must give each table's own answer."""
    targets, table_a, _ = _case(12, 4, 1, 64, 16, False, seed=21)
    _, table_b, _ = _case(12, 4, 1, 64, 16, False, seed=22)
    want_a = viterbi_window(targets, table_a, 12, 4, impl="reference")
    want_b = viterbi_window(targets, table_b, 12, 4, impl="reference")
    assert not torch.equal(want_a[0], want_b[0]), "the two tables must differ"
    window_plan_cache_clear()
    for table, want in ((table_a, want_a), (table_b, want_b),
                        (table_a, want_a), (table_b, want_b)):
        got, sse = viterbi_window(targets, table, 12, 4, impl="fused")
        assert torch.equal(got, want[0]) and sse == want[1]


def test_auto_keeps_a_plan_only_on_a_repeat(monkeypatch):
    """A shape seen once must not buy a capture it never replays; a shape seen
    twice must."""
    monkeypatch.delenv("TESSERA_WINDOW_GRAPH", raising=False)
    targets, vectors, _ = _case(12, 4, 1, 64, 16, False, seed=31)
    window_plan_cache_clear()
    viterbi_window(targets, vectors, 12, 4, impl="fused")
    assert not _window_maps()[0], "one call should not have kept a plan"
    viterbi_window(targets, vectors, 12, 4, impl="fused")
    assert _window_maps()[0], "the repeat should have kept a plan"


def test_env_zero_keeps_no_plan(monkeypatch):
    monkeypatch.setenv("TESSERA_WINDOW_GRAPH", "0")
    targets, vectors, _ = _case(12, 4, 1, 64, 16, False, seed=41)
    window_plan_cache_clear()
    for _ in range(3):
        viterbi_window(targets, vectors, 12, 4, impl="fused")
    assert not _window_maps()[0]


def test_a_wide_call_keeps_a_plan_on_a_repeat(monkeypatch):
    """A wide call used to capture inside itself and keep nothing, on the
    reasoning that it amortised its own capture.  A batched LDLQ
    (tessera#385) makes hundreds of wide calls at one shape a pass, so the
    wide shape earns a persistent plan exactly as a narrow one does -- and
    returns the reference's bytes from it."""
    monkeypatch.delenv("TESSERA_WINDOW_GRAPH", raising=False)
    from tessera import window_viterbi as wv

    targets, vectors, _ = _case(14, 4, 1, 64, 512, False, seed=51)
    low = 1 << (14 - 4)
    monkeypatch.setattr(wv, "_L2_BUDGET", 64 * 2 * low * torch.float32.itemsize)
    assert len(wv._layout(targets.device, low, 512, 512)[2]) == 8
    window_plan_cache_clear()
    ref, sse_ref = viterbi_window(targets, vectors, 14, 4, impl="reference")
    got, sse = viterbi_window(targets, vectors, 14, 4, impl="fused")
    assert torch.equal(got, ref) and sse == sse_ref
    assert not _window_maps()[0], "one call should not have kept a plan"
    for _ in range(2):
        got, sse = viterbi_window(targets, vectors, 14, 4, impl="fused")
        assert torch.equal(got, ref) and sse == sse_ref
    plans = _window_maps()[0]
    assert len(plans) == 1, "the repeat should have kept exactly one plan"
    assert next(iter(plans.values())).graph is not None


def test_an_unparseable_lever_is_refused(monkeypatch):
    monkeypatch.setenv("TESSERA_WINDOW_GRAPH", "yes")
    targets, vectors, _ = _case(12, 4, 1, 64, 16, False, seed=61)
    with pytest.raises(ValueError):
        viterbi_window(targets, vectors, 12, 4, impl="fused")


def test_a_cache_hit_on_a_second_stream_orders_behind_the_first_calls_traceback():
    """A persistent plan's traceback is launched AFTER the call's last host
    sync, so it is still reading ``plan.back`` when the call returns.  A
    cache hit from the same thread under a different CUDA stream must not
    overwrite that scratch mid-read (issue #244).

    The interleaving is FORCED, not raced: the first racing call's traceback
    is preceded on its stream by a spin kernel holding a device flag, and the
    flag is released only after the second call has been issued -- pre-fix,
    after its replay has fully overwritten ``plan.back`` (its own epilogue
    sync proves that before the release line is reached).  Stream-level
    coordination only; no device-wide synchronize hides the race until both
    calls' results are already determined.
    """
    import threading

    import triton
    import triton.language as tl

    import tessera.window_viterbi as wv

    first, vectors, _ = _case(12, 4, 1, 64, 16, False, seed=81)
    second, _, _ = _case(12, 4, 1, 64, 16, False, seed=82)
    want_first = viterbi_window(first, vectors, 12, 4, impl="reference")
    want_second = viterbi_window(second, vectors, 12, 4, impl="reference")
    assert not torch.equal(want_first[0], want_second[0])

    window_plan_cache_clear()
    for _ in range(3):                      # cache (2nd call) and capture the plan
        got = viterbi_window(first, vectors, 12, 4, impl="fused")
        assert torch.equal(got[0], want_first[0])
    assert len(_window_maps()[0]) == 1, "the racing calls must hit one plan"

    @triton.jit
    def _spin(flag):
        while tl.atomic_add(flag, 0) == 0:
            pass

    flag = torch.ones(1, dtype=torch.int32, device="cuda")
    _spin[(1,)](flag, num_warps=1)          # compile + warm; flag=1 exits at once
    torch.cuda.synchronize()
    flag.zero_()
    torch.cuda.synchronize()

    real = wv._kernels()

    class _HeldTraceback:
        """The first traceback launch waits on the flag; later ones run bare."""

        def __init__(self):
            self.calls = 0

        def __getitem__(self, grid):
            launcher = real.traceback[grid]

            def run(*args, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    _spin[(1,)](flag, num_warps=1)   # on the caller's stream
                return launcher(*args, **kwargs)

            return run

    released = threading.Event()
    s1, s2, s3 = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()

    def watchdog():
        # Pre-fix the second call returns in milliseconds and ``released``
        # fires; post-fix it blocks behind the plan's fence, and the timeout
        # releases the spin so the ordered work can drain.
        released.wait(timeout=4.0)
        with torch.cuda.stream(s3):
            flag.fill_(1)

    keeper = threading.Thread(target=watchdog)
    wv._CACHE["k"] = real._replace(traceback=_HeldTraceback())
    keeper.start()
    try:
        with torch.cuda.stream(s1):
            got_first = viterbi_window(first, vectors, 12, 4, impl="fused")
        with torch.cuda.stream(s2):
            got_second = viterbi_window(second, vectors, 12, 4, impl="fused")
    finally:
        released.set()
        keeper.join()
        torch.cuda.synchronize()
        wv._CACHE["k"] = real
        window_plan_cache_clear()

    assert torch.equal(got_second[0], want_second[0]) and got_second[1] == want_second[1]
    assert torch.equal(got_first[0], want_first[0]) and got_first[1] == want_first[1], (
        "the second stream's replay overwrote plan.back under the first "
        "stream's traceback")


def test_plans_do_not_cross_threads():
    """A plan owns the tensors its Viterbi writes and PrismaBuild's workers
    encode units concurrently in one process, so two threads must not share
    one."""
    import threading

    a, vectors, _ = _case(12, 4, 1, 64, 16, False, seed=71)
    b, _, _ = _case(12, 4, 1, 64, 16, False, seed=72)
    want_a = viterbi_window(a, vectors, 12, 4, impl="reference")
    want_b = viterbi_window(b, vectors, 12, 4, impl="reference")
    got, maps = {}, {}

    def work(tag, targets):
        window_plan_cache_clear()
        for _ in range(3):
            got[tag] = viterbi_window(targets, vectors, 12, 4, impl="fused")
        maps[tag] = id(_window_maps()[0])

    threads = [threading.Thread(target=work, args=("a", a)),
               threading.Thread(target=work, args=("b", b))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert maps["a"] != maps["b"], "the two threads shared one plan map"
    for want, tag in ((want_a, "a"), (want_b, "b")):
        assert torch.equal(want[0], got[tag][0]) and want[1] == got[tag][1]


# ------------------------------------------------- through the real encoder


@pytest.mark.parametrize("lever", ["0", "1", None])
def test_an_ldlq_encode_ships_the_same_bytes_under_every_lever(lever, monkeypatch):
    """The shape issue #94 is about, end to end.

    ``ldl_block`` columns at a time is one batch a call, so this is the
    schedule that never captured; the bytes it writes must not depend on
    whether it captures now.  The reference arm pins ``impl="reference"``, so
    the comparison is against the torch chain that defines the trellis and not
    merely against another run of the same kernels.
    """
    import tessera.encode as encode_mod
    from tessera.alphabet import E4M3_GRID
    from tessera.compensate import block_ldl, regularize_hessian
    from tessera.encode import encode_unit
    from tessera.export import build_unit_artifact
    from tessera.manifest import BodyKind, ScalePlaneKind
    from tessera.trellis import ConvCode

    rows, cols, block, rate, window = 128, 64, 16, 4, 10
    g = torch.Generator().manual_seed(19)
    w = torch.randn(rows, cols, generator=g).cuda()
    x = torch.randn(512, cols, generator=g).cuda()
    hessian = (x.t() @ x).float()
    ldl = block_ldl(regularize_hessian(hessian, sigma_reg=1.0), block)
    metric = (hessian.diagonal() / hessian.diagonal().mean()).clone()
    code = ConvCode(memory=6)
    rates = tuple([rate] * cols)

    def run(impl):
        original = encode_mod.viterbi_window

        def pinned(*args, **kwargs):
            kwargs["impl"] = impl
            return original(*args, **kwargs)

        window_plan_cache_clear()
        monkeypatch.setattr(encode_mod, "viterbi_window", pinned)
        try:
            unit = encode_unit(w, E4M3_GRID, rates, code, body=BodyKind.WINDOW,
                               window_bits=window, scale_plane=ScalePlaneKind.CHANNEL,
                               scale_refit=2, completion=0, ldl=ldl,
                               ldl_block=block, refit_metric=metric)
        finally:
            monkeypatch.setattr(encode_mod, "viterbi_window", original)
        return build_unit_artifact(unit, "unit0", E4M3_GRID, rate * 256, code)[2]

    monkeypatch.delenv("TESSERA_WINDOW_GRAPH", raising=False)
    reference = run("reference")
    if lever is None:
        monkeypatch.delenv("TESSERA_WINDOW_GRAPH", raising=False)
    else:
        monkeypatch.setenv("TESSERA_WINDOW_GRAPH", lever)
    assert run("fused") == reference


def test_a_call_that_discards_the_cost_returns_the_same_states_and_no_float():
    """``want_sse=False`` is the encoder's spelling: identical states, ``None``
    for the cost, and (see ``test_encode_host_sync_contract``) no host round
    trip.  The float a caller does read is still the reference's, summed on
    the device in the reference's order and read once."""
    targets, vectors, weights = _case(14, 4, 1, 128, 1100, True, seed=7)   # 3 chunks
    ref, sse_ref = viterbi_window(targets, vectors, 14, 4, weights=weights,
                                  impl="reference")
    window_plan_cache_clear()
    for _ in range(3):
        got, sse = viterbi_window(targets, vectors, 14, 4, weights=weights,
                                  impl="fused", want_sse=False)
        assert torch.equal(got, ref) and sse is None
    got, sse = viterbi_window(targets, vectors, 14, 4, weights=weights, impl="fused")
    assert torch.equal(got, ref) and sse == sse_ref
    _, none = viterbi_window(targets, vectors, 14, 4, weights=weights,
                             impl="reference", want_sse=False)
    assert none is None


def test_persistent_plan_survives_inference_mode_transition(monkeypatch):
    """A cached plan and shared window table caches populated inside
    ``torch.inference_mode()`` must remain reusable outside it (and vice versa),
    and grad-bearing inputs must not attach autograd history to cached buffers (#2509)."""
    from tessera.alphabet import E4M3_GRID
    from tessera.encode import (
        _window_points_cached,
        _window_points_cpu,
        _window_table_and_reach_cached,
        _window_table_cpu,
    )

    monkeypatch.delenv("TESSERA_WINDOW_GRAPH", raising=False)
    first, vectors, weights = _case(12, 4, 1, 64, 32, True, seed=91)
    second, _, weights2 = _case(12, 4, 1, 64, 32, True, seed=92)
    want_first = viterbi_window(first, vectors, 12, 4, weights=weights, impl="reference")
    want_second = viterbi_window(second, vectors, 12, 4, weights=weights2, impl="reference")

    # Direction 1: populate shared CPU table caches and persistent plan cold inside inference_mode.
    window_plan_cache_clear()
    _window_points_cached.cache_clear()
    _window_table_and_reach_cached.cache_clear()
    with torch.inference_mode():
        _ = _window_points_cpu(E4M3_GRID, 6, None, 0, 16)
        _ = _window_table_cpu(E4M3_GRID, 6, None, 0, 16)
        inf_first = first.clone()
        inf_weights = weights.clone()
        inf_vectors = vectors.clone()
        for _ in range(2):
            got = viterbi_window(inf_first, inf_vectors, 12, 4, weights=inf_weights, impl="fused")
            assert torch.equal(got[0], want_first[0]) and got[1] == want_first[1]
    assert not _window_points_cpu(E4M3_GRID, 6, None, 0, 16).is_inference()
    assert not _window_table_cpu(E4M3_GRID, 6, None, 0, 16).is_inference()
    assert len(_window_maps()[0]) == 1
    plan = next(iter(_window_maps()[0].values()))
    assert plan.graph is not None and not plan.tuples.is_inference()
    got = viterbi_window(second, vectors, 12, 4, weights=weights2, impl="fused")
    assert torch.equal(got[0], want_second[0]) and got[1] == want_second[1]
    assert next(iter(_window_maps()[0].values())) is plan

    # Grad-bearing inputs on both cache miss and cache hit must not attach grad_fn.
    grad_t = second.clone().requires_grad_(True)
    grad_w = weights2.clone().requires_grad_(True)
    grad_v = vectors.clone().requires_grad_(True)
    got = viterbi_window(grad_t, grad_v, 12, 4, weights=grad_w, impl="fused")
    assert torch.equal(got[0], want_second[0]) and got[1] == want_second[1]
    assert plan.tuples.grad_fn is None and plan.wrows.grad_fn is None and plan.table.grad_fn is None

    # Direction 2: populate persistent cache outside inference_mode (grad-bearing on both
    # the temporary miss and the first persistent bind/capture), then hit inside inference_mode.
    window_plan_cache_clear()
    for _ in range(2):
        src = first.clone().requires_grad_(True)
        got = viterbi_window(src, vectors.clone().requires_grad_(True), 12, 4,
                             weights=weights.clone().requires_grad_(True), impl="fused")
        assert torch.equal(got[0], want_first[0]) and got[1] == want_first[1]
    assert len(_window_maps()[0]) == 1
    plan2 = next(iter(_window_maps()[0].values()))
    assert (plan2.graph is not None and plan2.tuples.grad_fn is None
            and plan2.wrows.grad_fn is None and plan2.table.grad_fn is None)
    with torch.inference_mode():
        got = viterbi_window(second.clone(), vectors.clone(), 12, 4, weights=weights2.clone(), impl="fused")
        assert torch.equal(got[0], want_second[0]) and got[1] == want_second[1]
    assert next(iter(_window_maps()[0].values())) is plan2
    window_plan_cache_clear()


def test_persistent_native_a1_and_r7_plans_survive_inference_mode_and_grad(monkeypatch):
    """Persistent native CUDA ``a1`` (L=14, R=4) and ``a2_u8`` (L=14, R=7, arity=2)
    plans allocated inside ``torch.inference_mode()`` stay reusable outside it
    and detach grad-bearing staging (#2509)."""
    from tessera.window_viterbi import (
        IndexedWindowTable,
        _BEST_TILE_ENV,
        _SCAN_UNROLL_ENV,
        _WindowPlan,
        _cuda_ext_status,
    )

    monkeypatch.delenv(_BEST_TILE_ENV, raising=False)
    monkeypatch.delenv(_SCAN_UNROLL_ENV, raising=False)
    monkeypatch.delenv("TESSERA_WINDOW_GRAPH", raising=False)
    ext_loaded = _cuda_ext_status(torch.device("cuda"))[0] == "loaded"

    # Native a1 path (L=14, R=4, arity=1).
    a1_t1, a1_vec, a1_w1 = _case(14, 4, 1, 16, 16, True, seed=95)
    a1_t2, _, a1_w2 = _case(14, 4, 1, 16, 16, True, seed=96)
    a1_want1 = viterbi_window(a1_t1, a1_vec, 14, 4, weights=a1_w1, impl="reference")
    a1_want2 = viterbi_window(a1_t2, a1_vec, 14, 4, weights=a1_w2, impl="reference")

    window_plan_cache_clear()
    with torch.inference_mode():
        for _ in range(2):
            got = viterbi_window(a1_t1.clone(), a1_vec.clone(), 14, 4, weights=a1_w1.clone(), impl="fused")
            assert torch.equal(got[0], a1_want1[0]) and got[1] == a1_want1[1]
    assert len(_window_maps()[0]) == 1
    plan_a1 = next(iter(_window_maps()[0].values()))
    if ext_loaded:
        assert plan_a1.cuda_kind == "a1"
    assert plan_a1.graph is not None and not plan_a1.tuples.is_inference() and not plan_a1.table.is_inference()
    got = viterbi_window(
        a1_t2.clone().requires_grad_(True), a1_vec.clone().requires_grad_(True),
        14, 4, weights=a1_w2.clone().requires_grad_(True), impl="fused",
    )
    assert torch.equal(got[0], a1_want2[0]) and got[1] == a1_want2[1]
    assert next(iter(_window_maps()[0].values())) is plan_a1
    assert plan_a1.tuples.grad_fn is None and plan_a1.wrows.grad_fn is None and plan_a1.table.grad_fn is None

    # Native a2_u8 path (L=14, R=7, arity=2, IndexedWindowTable).
    g = torch.Generator().manual_seed(97)
    first = torch.randn(32, 16, generator=g).cuda()
    second = torch.randn(32, 16, generator=g).cuda()
    weights1 = (torch.rand(32, 16, generator=g) + 0.5).cuda()
    weights2 = (torch.rand(32, 16, generator=g) + 0.5).cuda()
    wcodes = torch.randint(0, 256, (1 << 14,), generator=g, dtype=torch.uint8).cuda()
    gvecs = torch.randn(256, 2, generator=g).cuda()
    table = IndexedWindowTable.from_codes(wcodes, gvecs)
    want1 = viterbi_window(first, table, 14, 7, weights=weights1, impl="reference")
    want2 = viterbi_window(second, table, 14, 7, weights=weights2, impl="reference")

    window_plan_cache_clear()
    with torch.inference_mode():
        inf_table = IndexedWindowTable.from_codes(wcodes.clone(), gvecs.clone())
        for _ in range(2):
            got = viterbi_window(first.clone(), inf_table, 14, 7, weights=weights1.clone(), impl="fused")
            assert torch.equal(got[0], want1[0]) and got[1] == want1[1]
    assert len(_window_maps()[0]) == 1
    plan = next(iter(_window_maps()[0].values()))
    if ext_loaded:
        assert plan.cuda_kind == "a2_u8"
    assert plan.graph is not None and not plan.tuples.is_inference()
    if plan.cuda_kind == "a2_u8":
        assert not plan.wcodes.is_inference() and not plan.gvecs.is_inference()
    got = viterbi_window(
        second.clone().requires_grad_(True), table,
        14, 7, weights=weights2.clone().requires_grad_(True), impl="fused",
    )
    assert torch.equal(got[0], want2[0]) and got[1] == want2[1]
    assert next(iter(_window_maps()[0].values())) is plan
    assert plan.tuples.grad_fn is None and plan.wrows.grad_fn is None
    if plan.cuda_kind == "a2_u8":
        # Exercise bind()'s own grad detach directly on a borrowing plan
        # (owns_input=False) with aligned contiguous CUDA FP32 inputs so
        # omitting .detach() would leave requires_grad=True on staged tensors.
        grad_gvecs = gvecs.clone().requires_grad_(True)
        assert (
            grad_gvecs.is_cuda
            and grad_gvecs.dtype == torch.float32
            and grad_gvecs.is_contiguous()
            and grad_gvecs.data_ptr() % 8 == 0
        )
        borrow = _WindowPlan(
            device=first.device, rows=32, cols=16, arity=2, size=1 << 14,
            rate=7, chunk=512, has_weights=True, owns_input=False,
            cuda_kind="a2_u8", gvec_rows=256,
        )
        borrow.bind(
            second.clone().requires_grad_(True), None, weights2.clone().requires_grad_(True),
            window_codes=wcodes, grid_vectors=grad_gvecs,
        )
        assert not borrow.gvecs.requires_grad and borrow.gvecs.grad_fn is None
        assert not borrow.tuples.requires_grad and borrow.tuples.grad_fn is None
        assert not borrow.wrows.requires_grad and borrow.wrows.grad_fn is None
    window_plan_cache_clear()
