"""The LUT table fit, solved exactly -- issue #50.

``_fit_lut`` minimises ``sum_b w_b (s_b - nearest(table, s_b))^2`` over sixteen
E4M3 values by greedy backward elimination plus swap passes.  That objective is
a one-dimensional weighted k-median over a sorted finite candidate set, which
has an exact dynamic program, so the greedy is a heuristic where an explicit
exists.  These tests pin the explicit against brute force on instances small
enough to enumerate, and against the greedy on instances that are not.

Issue #79: the swap refinement's stop test comes from the cost dtype, not a
literal.  Below one ulp of the running cost, in the dtype the cost is
accumulated in, an "improvement" is rounding noise rather than a descent step,
so the threshold is ``torch.finfo(cost.dtype).eps`` scaled by the current
cost.  The #79 tests drive the real ``_fit_lut`` swap loop with a scripted
cost, so the accept/reject decision is exact instead of data-dependent: a
sub-ulp improvement must leave the table exactly as the no-refinement run left
it, while a multi-ulp one must move it -- in float32 *and* float64, which pins
the threshold to the dtype rather than to any one constant.  The old ``1e-9``
literal sits between the two epsilons, so each dtype discriminates it from a
different side.
"""
from __future__ import annotations

import itertools

import pytest
import torch

import tessera.encode as encode
from tessera.encode import (
    E4M3_NORMAL_BYTES,
    _fit_lut,
    _fit_lut_exact,
    _lut_cost,
    e4m3_positive_values,
)


def _cost64(targets, weights, table):
    """``_lut_cost`` in float64 -- the fit's objective, evaluated exactly.

    The comparisons below are between two tables whose costs differ in the
    fourth or fifth digit, and float32 leaves that below its own noise.
    """
    t = targets.double()
    return float(_lut_cost(t, weights.double(), table.double()))


def _brute(targets, weights, candidates, entries):
    """The optimum by enumeration.  Only tractable for tiny ``candidates``."""
    best, arg = float("inf"), None
    for combo in itertools.combinations(range(candidates.numel()), entries):
        table = candidates[list(combo)]
        c = _cost64(targets, weights, table)
        if c < best:
            best, arg = c, combo
    return best, arg


@pytest.mark.parametrize("seed", range(8))
def test_exact_matches_brute_force_on_a_small_instance(seed):
    """Three entries out of a seven-value bracket, enumerated: the DP is optimal.

    ``_fit_lut_exact`` picks its candidates from the same bracket ``_fit_lut``
    does -- the grid values that straddle the targets -- so the brute force is
    run over exactly that bracket and the two answers must agree in cost.
    """
    g = torch.Generator().manual_seed(seed)
    grid = e4m3_positive_values()
    # A bracket of seven consecutive E4M3 values, and targets strictly inside
    # it so the fit's own bracketing picks the same seven.
    first = 40 + seed
    bracket = grid[first:first + 7]
    lo, hi = float(bracket[1]), float(bracket[5])
    targets = lo + (hi - lo) * torch.rand(64, generator=g)
    weights = torch.rand(64, generator=g) + 0.05

    bytes_, table = _fit_lut_exact(targets, weights, 1.0, entries=3)
    got = _cost64(targets, weights, table)
    best, _ = _brute(targets, weights, bracket, 3)
    assert got <= best * (1 + 1e-12), (got, best)
    # And it is a legal table: strictly ascending distinct E4M3 bytes.
    assert bytes_.numel() == 3
    assert torch.equal(bytes_.sort().values, bytes_)
    assert bytes_.unique().numel() == 3
    assert torch.allclose(
        bytes_.view(torch.float8_e4m3fn).float(), table, rtol=0, atol=0)


@pytest.mark.parametrize("seed", range(6))
def test_exact_is_never_worse_than_the_greedy(seed):
    """On sixteen entries the DP is optimal, so it cannot lose to the greedy.

    This is the claim issue #50's arm rests on: any gap between the two is the
    greedy's, and the DP's number is the best a sixteen-entry table can do.
    """
    g = torch.Generator().manual_seed(1000 + seed)
    n = 4096
    # Log-uniform over three binades: the shape a per-block amax field has.
    targets = torch.exp(torch.rand(n, generator=g) * 3.0 * 0.6931 - 4.0)
    weights = torch.rand(n, generator=g).pow(2) + 1e-3

    gb, gt = _fit_lut(targets, weights, 1.0)
    eb, et = _fit_lut_exact(targets, weights, 1.0)
    greedy, exact = _cost64(targets, weights, gt), _cost64(targets, weights, et)
    assert exact <= greedy * (1 + 1e-12), (exact, greedy)
    assert eb.numel() == gb.numel() == 16
    assert torch.equal(eb.sort().values, eb)
    assert eb.unique().numel() == 16


def test_dispatch_and_the_all_dead_unit():
    """``exact=True`` routes to the DP; a unit with no live weight is legal."""
    g = torch.Generator().manual_seed(7)
    targets = torch.rand(256, generator=g) + 0.5
    weights = torch.rand(256, generator=g)
    a = _fit_lut(targets, weights, 1.0, exact=True)
    b = _fit_lut_exact(targets, weights, 1.0)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])

    dead = torch.zeros(32)
    bytes_, table = _fit_lut_exact(torch.ones(32), dead, 1.0)
    assert bytes_.numel() == 16
    assert int(bytes_[0]) == E4M3_NORMAL_BYTES[0]

    empty_b, empty_t = _fit_lut(torch.empty(0), torch.empty(0), 1.0)
    assert empty_b.numel() == 16 and empty_t.numel() == 16
    assert int(empty_b[0]) == E4M3_NORMAL_BYTES[0]


def test_a_degenerate_bracket_still_returns_sixteen_entries():
    """Targets spanning less than the table's width: the bracket widens.

    ``_fit_lut``'s bracket is one grid step wider than the targets on each
    side, which can hold fewer than sixteen values; both fits widen it until
    it holds sixteen, and the DP must return sixteen distinct ascending bytes
    either way.
    """
    grid = e4m3_positive_values()
    lo = float(grid[60])
    targets = torch.full((128,), lo) + torch.linspace(0, float(grid[61]) - lo, 128)
    weights = torch.ones(128)
    bytes_, table = _fit_lut_exact(targets, weights, 1.0)
    assert bytes_.numel() == 16
    assert bytes_.unique().numel() == 16
    assert torch.equal(bytes_.sort().values, bytes_)
    greedy = _fit_lut(targets, weights, 1.0)
    assert _cost64(targets, weights, table) <= _cost64(targets, weights, greedy[1]) * (1 + 1e-12)


def _witness():
    gen = torch.Generator().manual_seed(3)
    targets = torch.exp(torch.randn(256, generator=gen) + 0.5).clamp(0.02, 7.0)
    weights = torch.exp(torch.randn(256, generator=gen) * 1.5)
    return targets, weights, float(2.0 ** -6)


def _scripted_cost(monkeypatch, base, trial, dtype):
    """Serve ``base`` once, ``trial`` once, then a strictly worse cost forever.

    The first ``_lut_cost`` call of a swap pass reads the running cost; the
    next call is the first candidate swap, which is the decision under test.
    Everything after that is worse, so at most one swap is ever taken and the
    run ends on the pass after it.
    """
    worse = base + abs(base)
    values = itertools.chain([base, trial], itertools.repeat(worse))
    monkeypatch.setattr(
        encode, "_lut_cost", lambda *args: torch.tensor(next(values), dtype=dtype)
    )


def _tables(targets, weights, global_scale, monkeypatch, base, trial, dtype):
    _scripted_cost(monkeypatch, base, trial, dtype)
    _, refined = _fit_lut(targets, weights, global_scale, 16, swaps=32)
    _, unrefined = _fit_lut(targets, weights, global_scale, 16, swaps=0)
    return refined, unrefined


def test_sub_ulp_improvement_is_not_a_step_float32(monkeypatch):
    """Half an ulp of a float32 running cost must not move the table."""
    targets, weights, global_scale = _witness()
    eps = torch.finfo(torch.float32).eps
    refined, unrefined = _tables(
        targets, weights, global_scale, monkeypatch,
        base=100.0, trial=100.0 * (1.0 - eps / 2.0), dtype=torch.float32,
    )
    assert torch.equal(refined, unrefined)


def test_two_ulp_improvement_is_a_step_float64(monkeypatch):
    """Two ulps of a float64 running cost must move the table.

    Two ulps in float64 is ~4e-14 relative -- four orders below any constant a
    float32-calibrated literal would accept -- so only a dtype-derived
    threshold takes this swap.
    """
    targets, weights, global_scale = _witness()
    eps = torch.finfo(torch.float64).eps
    refined, unrefined = _tables(
        targets, weights, global_scale, monkeypatch,
        base=100.0, trial=100.0 * (1.0 - 2.0 * eps), dtype=torch.float64,
    )
    assert not torch.equal(refined, unrefined)


def test_clear_improvement_is_still_taken_float32(monkeypatch):
    """Ten ulps of a float32 running cost must move the table (both regimes)."""
    targets, weights, global_scale = _witness()
    eps = torch.finfo(torch.float32).eps
    refined, unrefined = _tables(
        targets, weights, global_scale, monkeypatch,
        base=100.0, trial=100.0 * (1.0 - 10.0 * eps), dtype=torch.float32,
    )
    assert not torch.equal(refined, unrefined)
