"""Compare the fused class-minimum recurrence to the torch reference on CUDA."""
from __future__ import annotations

import pytest
import torch

from tessera import window_viterbi as wv
from tessera.encode import viterbi_window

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
    layout = wv._layout

    def record_batches(*args):
        nmax, width, batches = layout(*args)
        observed.extend(batches)
        return nmax, width, batches

    monkeypatch.setattr(wv, "_layout", record_batches)
    states, sse = _run(monkeypatch, targets, table, window_bits, rate, weights, 113, graph)
    assert observed == [(0, 0, 48), (48, 48, 48), (96, 96, 17), (113, 0, 17)]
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
    where ``_init_best`` stored back step 0 into a back of shape
    ``[nmax, 0, LOW]`` and ``_final_best`` would have read step -1.  That is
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


@pytest.mark.parametrize("unroll", ["0", "32"])
@pytest.mark.parametrize("third_code", [2.0, 1e20], ids=["all_nan", "finite_successor"])
def test_first_nan_predecessor_keeps_state_zero(monkeypatch, unroll, third_code):
    monkeypatch.setenv(wv._SCAN_UNROLL_ENV, unroll)
    targets = torch.tensor([0., 1e20, 0., 0.], device="cuda")[:, None]
    weights = torch.tensor([1., 0., 1., 1.], device="cuda")[:, None]
    table = torch.tensor([0., 1., third_code, 3.], device="cuda")[:, None]
    args = targets, table, 2, 1, weights
    reference, ref_sse = viterbi_window(*args, impl="reference")
    assert reference.flatten().tolist() == [0, 0, 0, 0]
    states, sse = viterbi_window(*args, impl="fused")
    assert states.flatten().tolist() == [0, 0, 0, 0]
    assert sse.hex() == ref_sse.hex() == "nan"
