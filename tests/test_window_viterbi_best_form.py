"""Compare the fused class-minimum recurrence to the torch reference on CUDA."""
from __future__ import annotations

import pytest
import torch

from tessera import window_viterbi as wv
from tessera.encode import GrammarError, viterbi_window

pytestmark = pytest.mark.skipif(not wv.fused_available(),
                                reason="the best-form step is a CUDA path")

# (window_bits, rate, arity, rows, cols)
SHAPES = [
    (10, 2, 1, 64, 96),
    (10, 3, 2, 64, 96),
    (12, 3, 1, 128, 64),
    (12, 4, 2, 64, 130),     # partial column tiles
    (14, 3, 1, 64, 48),      # the production rate
    (14, 4, 1, 64, 48),      # the other production rate
    (14, 5, 1, 64, 48),      # E4-R1088's other rate at the production width
    (14, 7, 2, 32, 33),      # E2M1x2 production rate (LOW_LE_FAN=True, ARITY=2, BF=8)
    (8, 5, 1, 32, 33),       # R > L - R: the shift is not a class stride
]


def _inputs(window_bits, rate, arity, rows, cols, seed):
    g = torch.Generator().manual_seed(seed)
    size = 1 << window_bits
    targets = torch.randn(rows, cols, generator=g).cuda()
    vectors = torch.randn(size, arity, generator=g).cuda()
    weights = (torch.rand(rows, cols, generator=g) + 0.5).cuda()
    return targets, vectors, weights


def _run(monkeypatch, targets, vectors, window_bits, rate, weights, chunk, graph):
    monkeypatch.setenv(wv._GRAPH_ENV, "1" if graph else "0")
    wv.window_plan_cache_clear()
    return viterbi_window(targets, vectors, window_bits, rate,
                          weights=weights, chunk=chunk, impl="fused")


@pytest.mark.parametrize("window_bits,rate,arity,rows,cols", SHAPES)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("graph", [False, True])
def test_the_best_form_returns_the_reference_bytes(monkeypatch, window_bits, rate,
                                                   arity, rows, cols, weighted, graph):
    targets, vectors, weights = _inputs(window_bits, rate, arity, rows, cols,
                                        seed=window_bits * 10 + rate)
    w = weights if weighted else None
    want_states, want_sse = viterbi_window(targets, vectors, window_bits, rate,
                                           weights=w, chunk=512, impl="reference")
    got_states, got_sse = _run(monkeypatch, targets, vectors, window_bits, rate, w, 512, graph)
    assert torch.equal(got_states, want_states)
    assert got_sse.hex() == want_sse.hex()


def test_default_encode_carries_only_class_minima(monkeypatch):
    """Check the scratch used by a real encode and compare its bytes to torch."""
    monkeypatch.setenv(wv._GRAPH_ENV, "1")
    wv.window_plan_cache_clear()
    window_bits, rate = 10, 3
    targets, vectors, weights = _inputs(window_bits, rate, 2, 64, 96, seed=483)
    args = targets, vectors, window_bits, rate
    states, sse = viterbi_window(*args, weights=weights)
    reference, reference_sse = viterbi_window(*args, weights=weights, impl="reference")
    assert torch.equal(states, reference)
    assert sse.hex() == reference_sse.hex()
    plan, = wv._window_maps()[0].values()
    for scratch in (plan.cur, plan.nxt):
        assert scratch.shape == (plan.width, 1 << (window_bits - rate))


def _tied_inputs(window_bits, rate, arity, rows, cols, seed):
    """Tables built so predecessors really do arrive carrying the same float.

    Two ways for a tie to appear, and the tie rule -- first minimal index --
    has to survive both.  Duplicated rows make two predecessors carry the
    *identical* cost by construction.  A coarse table makes distinct rows
    produce sums that ROUND to the same float, which is the case a reviewer
    cannot enumerate and the case a reordered scan would break silently.
    """
    g = torch.Generator().manual_seed(seed)
    size = 1 << window_bits
    targets = (torch.randn(rows, cols, generator=g) * 0.5).round() * 0.5
    half = torch.randn(size // 2, arity, generator=g)
    vectors = (half.repeat(2, 1) * 2.0).round() * 0.5
    weights = torch.ones(rows, cols)
    return targets.cuda(), vectors.cuda(), weights.cuda()


@pytest.mark.parametrize("window_bits,rate,arity,rows,cols", SHAPES)
@pytest.mark.parametrize("weighted", [False, True])
def test_the_best_form_breaks_ties_where_the_reference_breaks_them(
        monkeypatch, window_bits, rate, arity, rows, cols, weighted):
    targets, vectors, weights = _tied_inputs(window_bits, rate, arity, rows,
                                             cols, seed=7 + window_bits)
    w = weights if weighted else None
    got_states, got_sse = _run(monkeypatch, targets, vectors,
                               window_bits, rate, w, 512, False)
    ref_states, ref_sse = viterbi_window(targets, vectors, window_bits, rate,
                                         weights=w, chunk=512, impl="reference")
    assert torch.equal(got_states, ref_states)
    assert got_sse.hex() == ref_sse.hex()


@pytest.mark.parametrize("window_bits,rate,arity,rows,cols", SHAPES)
def test_the_tied_tables_really_do_tie(window_bits, rate, arity, rows, cols):
    """A tie family that stopped tying would pass the test above and mean nothing."""
    targets, vectors, _ = _tied_inputs(window_bits, rate, arity, rows, cols,
                                       seed=7 + window_bits)
    size = 1 << window_bits
    low = size >> rate
    fan = 1 << rate
    # The first step's costs, class by class: the same shape the scan reduces.
    d = targets[0][:, None, None] - vectors[None, :, :]
    cost = (d * d).sum(-1)                                   # [cols, size]
    tiles = cost.view(cols, fan, low)
    assert bool((tiles.min(dim=1).values[:, None, :] == tiles).sum(1).gt(1).any())


@pytest.mark.parametrize("chunk", [40, 96, 130])
def test_the_best_form_holds_on_a_batch_the_chunk_does_not_divide(monkeypatch,
                                                                  chunk):
    """Partial column tiles: ``m`` is read from ``ctl``, so the tail is a mask.

    ``cols % chunk`` and ``m % BC`` are different edges and both are here --
    a captured plan replays one graph for every batch, so a tail batch that
    read a stale width would show up as bytes, not as a crash.
    """
    window_bits, rate, arity, rows, cols = 12, 3, 2, 64, 205
    targets, vectors, weights = _inputs(window_bits, rate, arity, rows, cols,
                                        seed=chunk)
    want_states, want_sse = viterbi_window(targets, vectors, window_bits, rate,
                                           weights=weights, chunk=chunk,
                                           impl="reference")
    got_states, got_sse = _run(monkeypatch, targets, vectors,
                               window_bits, rate, weights, chunk, True)
    assert torch.equal(got_states, want_states)
    assert got_sse.hex() == want_sse.hex()


@pytest.mark.parametrize("graph", [False, True])
def test_short_last_batch_keeps_its_column_offset(monkeypatch, graph):
    window_bits, rate = 12, 3
    targets, table, weights = _inputs(window_bits, rate, 2, 64, 130, seed=483)
    low = 1 << (window_bits - rate)
    monkeypatch.setattr(wv, "_L2_BUDGET", 48 * 2 * low * 4)
    observed = []
    load = wv._WindowPlan.load_ctl

    def record_batches(plan, b, m):
        observed.append((*plan.descs[b][:2], m))
        load(plan, b, m)

    # The batches the call launches. A captured plan may hold more columns than the call
    # (tessera#2957); its warm launch runs the call's first batch first.
    monkeypatch.setattr(wv._WindowPlan, "load_ctl", record_batches)
    states, sse = _run(monkeypatch, targets, table, window_bits, rate, weights, 113, graph)
    assert observed == [(0, 0, 48)] * graph + [(0, 0, 48), (48, 48, 48), (96, 96, 17), (113, 0, 17)]
    ref, ref_sse = viterbi_window(targets, table, window_bits, rate, weights,
                                  chunk=113, impl="reference")
    assert torch.equal(states, ref)
    assert sse.hex() == ref_sse.hex()


@pytest.mark.parametrize("rows,cols", [(0, 8), (0, 513), (64, 0), (0, 0)])
@pytest.mark.parametrize("graph", [False, True])
def test_an_empty_problem_answers_like_the_reference_without_launching(
    monkeypatch, rows, cols, graph
):
    """Zero rows with positive columns is legal input, and it faulted.

    ``encode.viterbi_window`` accepts it -- ``rows % arity`` is 0 and the
    reference's loops are simply empty -- so it reached the fused machine,
    where ``_run_best`` (formerly ``_init_best``) would store back step 0 into
    a back of shape ``[nmax, 0, LOW]`` and ``_final_best`` would read step -1.  That is
    an illegal access, not a wrong number: it takes the CUDA context down
    for the process.

    ``cols == 0`` is here for the same reason from the other side: the batch
    descriptor list is empty, so a forced-graph call had nothing to replay.
    """
    targets = torch.zeros(rows, cols).cuda()
    vectors = torch.randn(1 << 12, 1, generator=torch.Generator()
                          .manual_seed(0)).cuda()
    weights = torch.ones(rows, cols).cuda()

    ref_states, ref_sse = viterbi_window(targets, vectors, 12, 3,
                                         weights=weights, impl="reference")
    states, sse = _run(monkeypatch, targets, vectors, 12, 3,
                       weights, 512, graph)

    assert states.shape == ref_states.shape == (rows, cols)
    assert states.dtype == ref_states.dtype
    assert states.device == ref_states.device
    assert sse == ref_sse == 0.0
    assert torch.equal(states, ref_states)


@pytest.mark.parametrize("impl", ["reference", "fused", "direct"])
@pytest.mark.parametrize("want_sse", [False, True])
@pytest.mark.parametrize("graph", ["0", "1"])
@pytest.mark.parametrize("unroll", ["0", "32"])
def test_later_non_finite_branch_refused(monkeypatch, impl, want_sse, graph, unroll):
    monkeypatch.setenv(wv._GRAPH_ENV, graph)
    monkeypatch.setenv(wv._SCAN_UNROLL_ENV, unroll)
    targets = torch.zeros(4, 1, device="cuda")
    table = torch.arange(4., device="cuda")[:, None]
    weights = torch.ones_like(targets)
    weights[0] = 0

    def run():
        args = targets, table, 2, 1, weights
        if impl == "direct":
            return wv.viterbi_window_fused(*args, want_sse=want_sse)
        return viterbi_window(*args, impl=impl, want_sse=want_sse)

    for value in (2., 1e20, 2.):
        table[2] = value
        if value == 2.:
            states, sse = run()
            assert states.flatten().tolist() == [0, 0, 0, 0]
            assert sse == (0. if want_sse else None)
        elif want_sse:
            with pytest.raises(GrammarError, match="non-finite") as error:
                states, sse = run()
                pytest.fail(f"{impl} returned {states.flatten().tolist()}, SSE {sse}")
            assert type(error.value).__name__ == "NonFiniteWindowCost"
        else:
            states, sse = run()
            assert states.flatten().tolist() == [-1] * 4
            assert sse is None


@pytest.mark.parametrize("case", [
    "square", "product", "arity-sum", "last-step", "cumulative", "negative-cumulative",
    "nan-target", "inf-target", "-inf-target", "nan-table", "inf-table", "-inf-table",
    "nan-weight", "inf-weight", "-inf-weight",
])
@pytest.mark.parametrize("want_sse", [False, True])
def test_non_finite_cost_in_one_chunk(case, want_sse):
    # A valid last column must not erase an error in the first chunk.
    targets = torch.zeros(8, 3, device="cuda")
    table = torch.zeros(4, 2, device="cuda")
    weights = torch.ones_like(targets)
    if case == "square":
        targets = targets[:2]
        weights = weights[:2]
        table[2, 0] = 1e20
    elif case == "last-step":
        targets[-1, 0] = 1e20
    elif case == "product":
        targets[0, 0], weights[0, 0] = 1e19, -4.
    elif case == "arity-sum":
        targets[:2, 0] = 1.4e19
    elif case.endswith("cumulative"):
        targets[::2, 0] = 1e19
        if case == "negative-cumulative":
            weights.neg_()
    else:
        value, field = case.rsplit("-", 1)
        {"target": targets, "weight": weights, "table": table}[field][2, 0] = float(value)
    for impl in ("reference", "fused"):
        args = targets, table, 2, 1, weights
        if want_sse:
            with pytest.raises(GrammarError, match="non-finite"):
                viterbi_window(*args, chunk=2, impl=impl)
        else:
            states, sse = viterbi_window(*args, chunk=2, impl=impl, want_sse=False)
            assert sse is None
            bad_columns = 3 if case == "square" or case.endswith("table") else 1
            assert (states[:, :bad_columns] == -1).all()
            assert (states[:, bad_columns:] == 0).all()


@pytest.mark.parametrize("impl", ["reference", "fused", "direct"])
def test_deferred_window_cost_preserves_other_columns(impl):
    targets, table, weights = _inputs(6, 2, 1, 8, 5, 2150)
    expected, _ = viterbi_window(targets, table, 6, 2, weights, impl="reference")
    flag = torch.zeros((), device="cuda", dtype=torch.bool)
    def run():
        args = targets, table, 6, 2, weights
        kwargs = dict(chunk=3, want_sse=False, nonfinite=flag)
        if impl == "direct":
            return wv.viterbi_window_fused(*args, **kwargs)
        return viterbi_window(*args, impl=impl, **kwargs)

    states, sse = run()
    assert torch.equal(states, expected) and sse is None
    assert not flag.item()
    targets[-1, 1] = 1e20
    expected[:, 1] = -1
    states, sse = run()
    assert torch.equal(states, expected) and sse is None
    assert flag.item()


def test_signed_weights_match_on_all_three_paths():
    targets, table, weights = _inputs(6, 2, 2, 24, 7, 317)
    weights -= 1
    weights[::4] = -0.
    weights[1::4] = 0.
    cpu_table = table.cpu()
    columns = [viterbi_window(x.cpu(), cpu_table, 6, 2, w.cpu())
               for x, w in zip(targets.split(1, 1), weights.split(1, 1))]
    expected = torch.cat([states for states, _ in columns], dim=1)
    costs = [cost for _, cost in columns]
    for device, impl in (("cpu", "reference"), ("cuda", "reference"), ("cuda", "fused")):
        for chunk in (1, 3):
            # Torch can reduce three fp32 columns in a different order on each device.
            parts = torch.tensor(costs, device=device).split(chunk)
            expected_sse = sum(float(part.sum()) for part in parts)
            states, sse = viterbi_window(targets.to(device), table.to(device), 6, 2,
                                          weights.to(device), chunk=chunk, impl=impl)
            assert torch.equal(states.cpu(), expected)
            assert sse.hex() == expected_sse.hex()
