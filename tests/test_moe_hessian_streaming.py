"""Routing-weighted per-expert Hessians, streamed (tessera#2910).

Every expectation is computed here, by a different route from the module: one
dense float64 contraction over the concatenated tokens, never the module's
batch-by-batch accumulation.
"""
import builtins
import os

import pytest
import torch

import tessera.moe_hessian_streaming as streaming
from tessera.errors import GrammarError
from tessera.moe_hessian_streaming import (DEFAULT_EPS, _finalize, convex_eps, stream_layer,
                                           stream_layers)

F32 = torch.finfo(torch.float32).eps
D, E, N = 16, 5, 240


def _tokens(seed=0, *, zero_expert=None, uniform=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, D, generator=g, dtype=torch.float64) * torch.rand(D, generator=g, dtype=torch.float64)
    if uniform:
        p = torch.full((N, E), 0.25, dtype=torch.float64)
    else:
        p = torch.zeros(N, E, dtype=torch.float64)
        top = torch.topk(torch.rand(N, E, generator=g, dtype=torch.float64), 2, dim=1)
        p.scatter_(1, top.indices, torch.softmax(3 * top.values, dim=1))
    if zero_expert is not None:
        p[:, zero_expert] = 0
    return x.float(), p.float()


def _batches(x, p, size=70):
    return lambda: ((x[i:i + size], p[i:i + size]) for i in range(0, x.shape[0], size))


def _run(x, p, **kw):
    out = {}
    receipt = stream_layer(_batches(x, p), width=D, experts=E,
                           sink=lambda e, H: out.__setitem__(e, H), **kw)
    return out, receipt


def _dense(x, p, e):
    """(H_shared, H_routed_e) by one dense contraction."""
    x, w = x.double(), p[:, e].double()
    return x.T @ x / x.shape[0], (x * w[:, None]).T @ x / w.sum()


def _bound(reference):
    """One float32 rounding of the largest entry: the only error left after float64 sums."""
    return F32 * float(reference.abs().max())


def test_eps_one_is_the_shared_hessian_exactly():
    x, p = _tokens()
    out, _ = _run(x, p, eps=1.0)
    for e in range(E):
        shared, _ = _dense(x, p, e)
        assert torch.allclose(out[e], shared.float(), rtol=0, atol=_bound(shared))
        assert torch.equal(out[e], out[0])             # one object for every expert


def test_eps_zero_is_the_routed_hessian():
    x, p = _tokens()
    out, _ = _run(x, p, eps=0.0)
    for e in range(E):
        shared, routed = _dense(x, p, e)
        assert torch.allclose(out[e], routed.float(), rtol=0, atol=_bound(routed))
        assert not torch.allclose(out[e], shared.float(), rtol=0, atol=_bound(shared))


def test_default_is_the_convex_blend():
    assert DEFAULT_EPS == 0.01
    x, p = _tokens()
    out, _ = _run(x, p)
    for e in range(E):
        shared, routed = _dense(x, p, e)
        blend = (1 - DEFAULT_EPS) * routed + DEFAULT_EPS * shared
        assert torch.allclose(out[e], blend.float(), rtol=0, atol=_bound(blend))


@pytest.mark.parametrize("token_eps", [0.01, 0.25, 3.0])
def test_exllama_token_weights_are_the_blend(token_eps):
    """sum_t (a + p_te / mean_t p_te) x x^T, normalised, is the blend at a/(1+a)."""
    x, p = _tokens(seed=3)
    out, _ = _run(x, p, eps=convex_eps(token_eps))
    xd = x.double()
    for e in range(E):
        mean_p = p[:, e].double().mean()
        w = token_eps + p[:, e].double() / mean_p
        brute = (xd * w[:, None]).T @ xd / w.sum()
        assert torch.allclose(out[e], brute.float(), rtol=0, atol=_bound(brute))


def test_zero_routed_expert_is_the_shared_hessian_not_a_rank_collapse():
    x, p = _tokens(zero_expert=2)
    for eps in (0.0, DEFAULT_EPS, 0.5):
        out, receipt = _run(x, p, eps=eps)
        shared, _ = _dense(x, p, 2)
        assert torch.allclose(out[2], shared.float(), rtol=0, atol=_bound(shared))
        assert receipt.zero_mass_experts == (2,)
        assert receipt.routed_tokens[2] == 0
        assert torch.linalg.matrix_rank(out[2].double()) == D


def test_uniform_routing_makes_every_expert_the_shared_hessian():
    x, p = _tokens(uniform=True)
    out, _ = _run(x, p, eps=0.0)
    for e in range(E):
        shared, _ = _dense(x, p, e)
        assert torch.allclose(out[e], shared.float(), rtol=0, atol=_bound(shared))


def test_output_is_float32_exactly_symmetric_and_psd():
    x, p = _tokens()
    out, _ = _run(x, p)
    for H in out.values():
        assert H.dtype == torch.float32 and H.shape == (D, D)
        assert torch.equal(H, H.T)
        eigs = torch.linalg.eigvalsh(H.double())
        assert float(eigs.min()) >= -D * F32 * float(eigs.max())


def test_finalize_symmetrises_an_accumulator_that_is_not_symmetric():
    """BLAS hands back a symmetric ``x.T @ x`` bit for bit, so the stream above cannot
    show the symmetrisation; an asymmetric accumulator fed to the step itself can."""
    g = torch.Generator().manual_seed(2)
    shared = torch.randn(D, D, generator=g, dtype=torch.float64)
    routed = torch.randn(D, D, generator=g, dtype=torch.float64)
    mass, eps = 3.0, 0.25
    blend = (1 - eps) * routed / mass + eps * shared
    out = _finalize(shared, routed, mass, eps)
    assert torch.equal(out, out.T)
    assert torch.allclose(out, 0.5 * (blend + blend.T), rtol=0, atol=8 * torch.finfo(torch.float64).eps)


def test_a_specialised_expert_keeps_its_mass_in_its_own_subspace():
    """Expert e routed only tokens living in coordinates [4e, 4e+4): at eps=0 its
    Hessian is zero outside them, and the shared Hessian is not."""
    g = torch.Generator().manual_seed(1)
    x = torch.randn(N, D, generator=g)
    owner = torch.arange(N) % 4
    p = torch.zeros(N, 4)
    p[torch.arange(N), owner] = 1.0
    x = x * (torch.arange(D) // 4 == owner[:, None]).float()      # token t lives in owner block
    out = {}
    stream_layer(_batches(x, p), width=D, experts=4, eps=0.0,
                 sink=lambda e, H: out.__setitem__(e, H))
    for e in range(4):
        outside = torch.arange(D) // 4 != e
        assert float(out[e][outside][:, outside].abs().max()) == 0.0
        assert float(out[e][~outside][:, ~outside].diagonal().min()) > 0.0


@pytest.mark.parametrize("bad, field", [
    ("nan_x", "inputs"), ("inf_x", "inputs"), ("nan_p", "routing_weights"),
    ("inf_p", "routing_weights"), ("neg_p", "routing_weights")])
def test_nonfinite_or_negative_values_are_refused_by_field(bad, field):
    x, p = _tokens()
    {"nan_x": lambda: x.__setitem__((3, 4), float("nan")),
     "inf_x": lambda: x.__setitem__((3, 4), float("inf")),
     "nan_p": lambda: p.__setitem__((3, 1), float("nan")),
     "inf_p": lambda: p.__setitem__((3, 1), float("inf")),
     "neg_p": lambda: p.__setitem__((3, 1), -1e-3)}[bad]()
    with pytest.raises(GrammarError, match=field):
        _run(x, p)


@pytest.mark.parametrize("eps", [-0.1, 1.1, float("nan"), float("inf"), True, "0.01", None])
def test_eps_outside_the_unit_interval_is_refused(eps):
    x, p = _tokens()
    with pytest.raises(GrammarError, match="eps"):
        _run(x, p, eps=eps)


def test_shapes_and_empty_input_are_refused():
    x, p = _tokens()
    with pytest.raises(GrammarError, match="routing_weights"):
        stream_layer(_batches(x, p[:, :3]), width=D, experts=E, sink=lambda *a: None)
    with pytest.raises(GrammarError, match="no calibration tokens"):
        stream_layer(lambda: iter(()), width=D, experts=E, sink=lambda *a: None)
    with pytest.raises(GrammarError, match="width"):
        stream_layer(_batches(x, p), width=0, experts=E, sink=lambda *a: None)


def test_a_budget_chunks_the_experts_and_changes_no_bit():
    x, p = _tokens()
    whole, one = _run(x, p)
    square = 8 * D * D
    budget = 3 * square + 4 * D * D + 2 * square        # fixed bytes + two experts
    chunked, many = _run(x, p, budget_bytes=budget)
    assert (one.passes, one.chunk) == (1, E)
    assert (many.passes, many.chunk) == (3, 2)           # ceil(5 / 2)
    assert many.peak_bytes <= budget < one.peak_bytes
    for e in range(E):
        assert torch.equal(whole[e], chunked[e])
    assert many.routed_mass == one.routed_mass


def test_a_budget_that_holds_no_expert_is_refused_by_name():
    minimum = 4 * D * D + 4 * 8
    for budget in (4 * D * D, minimum - 1):
        with pytest.raises(GrammarError, match=rf"budget_bytes.*width {D}.*{minimum} bytes"):
            stream_layer(lambda: pytest.fail("read before admission"), width=D, experts=E,
                         sink=lambda *_: None, budget_bytes=budget)


@pytest.mark.parametrize("width,mode", [(7168, "resident"), (8192, "both")])
def test_wide_layer_plans_without_allocating_the_grams(width, mode):
    area = width ** 2
    minimum = 4 * area + 32
    for budget, expected in ((36 * area, "chunk"), (1 << 30, mode),
                             (1 << 29, "both"), (minimum, "both")):
        plan = streaming._plan_layer(width, E, budget)
        assert (plan.mode, plan.chunk) == (expected, 1)
        assert minimum <= plan.peak_bytes <= budget
        if budget != minimum:
            passes = sum(1 for _ in streaming._tiles(width, plan.cells))
            assert passes == (area + plan.cells - 1) // plan.cells
        if expected == "chunk":
            assert plan.peak_bytes == 36 * area
    with pytest.raises(GrammarError, match=rf"budget_bytes.*width {width}.*{minimum} bytes"):
        streaming._plan_layer(width, E, minimum - 1)


@pytest.mark.parametrize("width", [29, 32, 7168, 8192])
def test_more_memory_never_increases_tile_passes(width):
    area = width ** 2
    budgets = (range(4 * area + 32, 40 * area + 1) if width <= 32 else
               sorted((12 * area, 12 * area + 16, 13 * area, 1 << 30, 20 * area, 36 * area)))
    previous = (area + 1) // 2
    cells = None
    for budget in budgets:
        plan = streaming._plan_layer(width, E, budget)
        if plan.cells == cells:
            continue
        cells = plan.cells
        for passes, _ in enumerate(streaming._tiles(width, plan.cells), 1):
            assert passes <= previous, (width, budget, plan.cells)
        if budget == 4 * area + 32:
            assert passes == (area + 1) // 2
        if width >= 7168 and budget in (12 * area, 12 * area + 16, 13 * area):
            assert passes == 2
        previous = passes


def test_untiled_gram_rounds_each_batch_product_before_addition(monkeypatch):
    def refuse_fusion(*args, **kwargs):
        pytest.fail("untiled addmm_ can fuse the batch product with the previous sum")

    monkeypatch.setattr(torch.Tensor, "addmm_", refuse_fusion)
    delta = 2.0 ** -27
    x = torch.tensor([[1., -1.], [1. + delta, 1. - delta]], dtype=torch.float64)
    p = torch.tensor([[1., 0.], [1., 0.]])
    outputs = []
    stream_layer(_batches(x, p, 1), width=2, experts=2, eps=0.,
                 sink=lambda e, H: outputs.append(H))
    # The second product rounds to 1 in FP64. A fused add retains -delta².
    assert [H[0, 1].item() for H in outputs] == [0., 0.]


@pytest.mark.parametrize("width", [16, 29, 32])
@pytest.mark.parametrize("eps", [0.0, DEFAULT_EPS, 1.0])
@pytest.mark.parametrize("factor", [21, 16, 8, 4])
def test_tiled_grams_preserve_the_layer(width, eps, factor):
    g = torch.Generator().manual_seed(17)
    x = torch.randn(2 * width, width, generator=g, requires_grad=True)
    p = torch.rand(2 * width, 3, generator=g)
    p[::2, 0] = 0
    p[:, 1] = 0
    source = _batches(x, p, width + 1)
    expected, actual = [], []

    def run(budget, outputs):
        def sink(e, H):
            assert e == len(outputs)
            outputs.append(H)
        return stream_layer(source, width=width, experts=3, eps=eps, budget_bytes=budget, sink=sink)

    budget = factor * width ** 2 + (32 if factor == 4 else 0)
    whole = run(None, expected)
    tiled = run(budget, actual)
    plan = streaming._plan_layer(width, 3, budget)
    assert tiled.chunk == 1 and tiled.peak_bytes == plan.peak_bytes <= budget
    assert tiled.peak_batch_bytes == 8 * (width + 1) * (3 * width + 1)
    assert tiled.tokens == whole.tokens == len(x)
    assert tiled.routed_mass == whole.routed_mass
    assert tiled.routed_tokens == whole.routed_tokens
    assert tiled.zero_mass_experts == whole.zero_mass_experts == (1,)
    assert tiled.calibration_sha256 == whole.calibration_sha256
    assert len(actual) == tiled.experts == 3
    if factor == 21:
        assert tiled.passes == 3
    if factor == 16 and width % 2 == 0:
        assert tiled.passes == 6
    for e, H in enumerate(actual):
        assert H.dtype == torch.float32 and torch.equal(H, H.T)
        assert not H.requires_grad and H.grad_fn is None
        eigs = torch.linalg.eigvalsh(H.double())
        assert eigs.min() >= -width * F32 * eigs.max()
        shared, routed = _dense(x.detach(), p, e)
        ref = shared if e == 1 else (1 - eps) * routed + eps * shared
        assert torch.allclose(H, ref.float(), rtol=0, atol=_bound(ref))
        assert torch.allclose(H, expected[e], rtol=0, atol=_bound(expected[e]))
        if factor == 21:
            assert torch.equal(H, expected[e])
        if eps == 1:
            assert torch.equal(H, actual[0])
    assert torch.linalg.matrix_rank(actual[1].double()) == width


@pytest.mark.parametrize("factor", [16, 8])
def test_replay_checks_later_tiles_before_the_first_sink(factor):
    x, p = _tokens()
    passes = iter(((x, p), (x.flip(0), p)))
    with pytest.raises(GrammarError, match="not replayable"):
        stream_layer(lambda: [next(passes)], width=D, experts=E, budget_bytes=factor * D * D,
                     sink=lambda *_: pytest.fail("published a partial expert"))


@pytest.mark.parametrize("factor", [21, 16, 8])
def test_tiled_overflow_never_reaches_the_sink(factor):
    x, p = _tokens()
    for inputs, weights, field in ((torch.full_like(x, 2.0 ** 64), p, "H_e: expert 0"),
                                   (x, torch.full_like(p.double(), 1e307), "routing_weights")):
        with pytest.raises(GrammarError, match=field):
            stream_layer(_batches(inputs, weights), width=D, experts=E, budget_bytes=factor * D * D,
                         sink=lambda *_: pytest.fail("published a non-finite Hessian"))


def test_a_one_shot_iterator_cannot_feed_a_second_pass():
    x, p = _tokens()
    stream = iter(list(_batches(x, p)()))
    with pytest.raises(GrammarError, match="not replayable"):
        stream_layer(lambda: stream, width=D, experts=E, sink=lambda *a: None,
                     budget_bytes=3 * 8 * D * D + 4 * D * D + 8 * D * D)


@pytest.mark.parametrize("change", ["dtype", "boundaries", "order", "stride"])
def test_replay_binds_batch_metadata_and_order_but_ignores_storage(change):
    x = torch.arange(8.0).reshape(4, 2)[:, ::2]
    p = torch.ones(4, 4)[:, ::2]
    first = list(_batches(x, p, 2)())
    second = {"dtype": _batches(x, p.double(), 2)(), "boundaries": _batches(x, p, 3)(),
              "order": reversed(first), "stride": _batches(x.contiguous(), p.contiguous(), 2)()}
    passes = iter((first, second[change]))

    def run():
        return stream_layer(lambda: next(passes), width=1, experts=2, budget_bytes=36,
                            sink=lambda *_: None)

    if change == "stride":
        assert len(bytes.fromhex(run().calibration_sha256)) == 32
    else:
        with pytest.raises(GrammarError, match="not replayable"):
            run()


def test_experts_reach_the_sink_in_ascending_order_each_exactly_once():
    x, p = _tokens()
    seen = []
    stream_layer(_batches(x, p), width=D, experts=E, sink=lambda e, H: seen.append(e),
                 budget_bytes=3 * 8 * D * D + 4 * D * D + 3 * 8 * D * D)
    assert seen == list(range(E))


def test_layers_stream_one_at_a_time_and_peak_is_one_layers_not_the_sum():
    x, p = _tokens()
    order, live = [], []

    def layers():
        for name in ("l0", "l1", "l2"):
            live.append(len(order))
            yield name, _batches(x, p)

    receipts = stream_layers(layers(), width=D, experts=E,
                             sink=lambda name, e, H: order.append((name, e)))
    assert [name for name, _ in order] == sorted(n for n, _ in order)       # layer-major
    assert live == [0, E, 2 * E]                      # layer l+1's inputs asked for after l is consumed
    single = stream_layer(_batches(x, p), width=D, experts=E, sink=lambda *a: None)
    assert {r.peak_bytes for r in receipts.values()} == {single.peak_bytes}


def test_streaming_writes_nothing_to_disk(monkeypatch):
    x, p = _tokens()
    attempts = []
    real_open, real_os_open = builtins.open, os.open

    def spy_open(file, mode="r", *a, **k):
        if set(str(mode)) & set("wax+"):
            attempts.append(("open", file))
        return real_open(file, mode, *a, **k)

    def spy_os_open(path, flags, *a, **k):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            attempts.append(("os.open", path))
        return real_os_open(path, flags, *a, **k)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(os, "open", spy_os_open)
    monkeypatch.setattr(torch, "save", lambda *a, **k: attempts.append(("save", a)))
    stream_layers([("l0", _batches(x, p)), ("l1", _batches(x, p))], width=D, experts=E,
                  sink=lambda *a: None, budget_bytes=3 * 8 * D * D + 4 * D * D + 8 * D * D)
    for factor in (21, 16, 8):
        _run(x, p, budget_bytes=factor * D * D)
    assert attempts == []


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128, torch.bool, torch.int64])
@pytest.mark.parametrize("field", ["inputs", "routing_weights"])
def test_a_dtype_that_is_not_real_floating_is_refused_before_any_cast(dtype, field):
    """A float64 cast would drop a complex tensor's imaginary part and turn ints into numbers."""
    x, p = _tokens()
    x, p = (x.to(dtype), p) if field == "inputs" else (x, p.to(dtype))
    with pytest.raises(GrammarError, match=f"{field}: dtype"):
        _run(x, p)


def test_a_hessian_that_overflows_float32_never_reaches_the_sink():
    x, p = _tokens()
    x = torch.full_like(x, 2.0 ** 64)          # finite, but x^2 = 2^128 is past float32's range
    seen = []
    with pytest.raises(GrammarError, match=r"H_e: expert 0"):
        stream_layer(_batches(x, p), width=D, experts=E, sink=lambda e, H: seen.append(H))
    assert seen == []


def test_the_stream_builds_no_autograd_graph():
    x, p = _tokens()
    x.requires_grad_(True)
    out, _ = _run(x, p)
    assert all(not H.requires_grad and H.grad_fn is None for H in out.values())


def test_a_chunk_pass_casts_only_its_own_routing_columns():
    """Per batch the float64 copies are x [n, D] and the chunk's p [n, chunk], not p [n, E]."""
    x, p = _tokens()
    chunk = 1
    budget = 3 * 8 * D * D + 4 * D * D + chunk * 8 * D * D
    _, receipt = _run(x, p, budget_bytes=budget)
    assert receipt.chunk == chunk
    expected = 0
    for i in range(0, N, 70):
        xb, pb = x[i:i + 70], p[i:i + 70]
        for e in range(E):
            hits = int((pb[:, e] > 0).sum())
            expected = max(expected, 8 * xb.shape[0] * (D + chunk) + 16 * D * hits)
    assert receipt.peak_batch_bytes == expected


def test_a_routed_mass_that_overflows_float64_is_refused_by_field():
    x, p = _tokens()
    p = torch.full((N, E), 1e307, dtype=torch.float64)     # each finite; their sum is not
    with pytest.raises(GrammarError, match="routing_weights: the routed mass"):
        _run(x, p)


@pytest.mark.parametrize("changed", ["inputs", "routing_weights"])
def test_equal_token_counts_do_not_prove_replay(changed):
    def batches():
        x, p = torch.ones(1, 2)[:, ::2], torch.full((1, 2), 0.5)
        if next(replay):
            (x if changed == "inputs" else p)[0, 0] = 3
        yield x, p

    replay = iter((False, True))
    with pytest.raises(GrammarError, match="not replayable"):
        stream_layer(batches, width=1, experts=2, budget_bytes=36, sink=lambda *_: None)
