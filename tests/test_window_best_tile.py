"""The screened tile is a machine knob: it moves launches, never bytes.

``TESSERA_WINDOW_BEST_TILE`` overrides ``_tile_best``'s ``(BL, BC, WARPS)``
so the default can be measured rather than assumed.  That makes two claims a
test has to hold it to.

The first is about bytes.  ``_run_best`` masks both axes (``li < low``,
``ci < m``), so every legal tile writes the identical states and the identical
``sse`` float -- and a screen whose arms do not agree on bytes has measured
something other than the tile.  Compared here against the reference AND
against the tile the default picks, at the production rates.

The second is about refusal.  Triton rejects a non-power-of-two block size and
warp count late and obscurely, from inside a launch, where the name of the
setting is long gone.  The parse refuses first, and says which field.

The knob is also in the plan-cache key: a plan built under one tile would
replay the wrong graph for another, and the screen puts several tiles on one
tensor seconds apart in one process.  That is what
``test_the_cache_key_separates_tiles`` pins, and it does not need a board.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tessera import window_viterbi as wv
from tessera.encode import viterbi_window

GB10 = SimpleNamespace(multi_processor_count=48, warp_size=32)
# The largest override extends past the class boundary on the 12-bit input.
TILES = [(128, 2, 4), (128, 8, 4), (256, 4, 8), (64, 4, 2), (1024, 4, 8)]


def test_an_unset_knob_is_the_derived_tile():
    for low, n in ((2048, 192), (1024, 64), (256, 8)):
        assert wv._resolve_tile_best(low, n, GB10) == wv._tile_best(low, n, GB10)


def test_an_empty_knob_is_the_derived_tile(monkeypatch):
    monkeypatch.setenv(wv._BEST_TILE_ENV, "")
    assert wv._resolve_tile_best(2048, 192, GB10) == wv._tile_best(2048, 192, GB10)


def test_a_set_knob_is_taken_verbatim(monkeypatch):
    monkeypatch.setenv(wv._BEST_TILE_ENV, "256,4,8")
    assert wv._resolve_tile_best(2048, 192, GB10) == (256, 4, 8)
    # Not clamped to the problem.  The kernel masks, and clamping would
    # silently collapse two arms of a screen onto one point.
    monkeypatch.setenv(wv._BEST_TILE_ENV, "4096,16,8")
    assert wv._resolve_tile_best(2048, 192, GB10) == (4096, 16, 8)


@pytest.mark.parametrize("raw,says", [
    ("128,4", "BL,BC,WARPS"),
    ("128,4,8,2", "BL,BC,WARPS"),
    ("128,x,8", "three integers"),
    ("96,4,8", "BL=96"),
    ("128,3,8", "BC=3"),
    ("128,4,5", "WARPS=5"),
    ("128,4,64", "WARPS=64"),
    ("0,4,8", "BL=0"),
    ("-128,4,8", "BL=-128"),
])
def test_a_bad_knob_is_refused_by_name(monkeypatch, raw, says):
    monkeypatch.setenv(wv._BEST_TILE_ENV, raw)
    with pytest.raises(ValueError) as exc:
        wv._resolve_tile_best(2048, 192, GB10)
    assert wv._BEST_TILE_ENV in str(exc.value)
    assert says in str(exc.value)


def test_the_cache_key_separates_tiles(monkeypatch):
    """Two tiles must not share a plan: the graph is captured per tile."""
    import inspect

    src = inspect.getsource(wv._plan_for_call)
    # After the key is opened, so a mention in the docstring above it does not
    # pass for the key carrying it.
    assert "_BEST_TILE_ENV" in src[src.index("    key = ("):], src


cuda = pytest.mark.skipif(not torch.cuda.is_available(),
                          reason="the best-form step is a CUDA path")


@cuda
def test_column_budget_holds_two_buffers_of_class_minima(monkeypatch):
    size, rate, columns = 1024, 3, 17
    budget = 2 * (size >> rate) * columns * torch.float32.itemsize
    monkeypatch.setattr(wv, "_L2_BUDGET", budget)
    monkeypatch.setenv(wv._GRAPH_ENV, "0")
    plan, _ = wv._plan_for_call(device=torch.device("cuda"), rows=2, cols=32,
                                arity=1, size=size, rate=rate, chunk=32, has_weights=False)
    assert plan.width == columns


def _inputs(window_bits, rate, rows, cols, seed):
    g = torch.Generator().manual_seed(seed)
    targets = torch.randn(rows, cols, generator=g).cuda()
    vectors = torch.randn(1 << window_bits, 1, generator=g).cuda()
    weights = (torch.rand(rows, cols, generator=g) + 0.5).cuda()
    return targets, vectors, weights


@cuda
@pytest.mark.parametrize("window_bits,rate,rows,cols", [
    (14, 3, 64, 192),        # the production rate, at the screened width
    (14, 4, 64, 64),         # the other production rate
    (12, 3, 64, 130),        # partial tiles at the column boundary
])
@pytest.mark.parametrize("graph", ["0", "1"])
def test_every_tile_returns_the_same_bytes(monkeypatch, window_bits, rate,
                                           rows, cols, graph):
    targets, vectors, weights = _inputs(window_bits, rate, rows, cols, seed=7)
    monkeypatch.setenv(wv._GRAPH_ENV, graph)
    wv.window_plan_cache_clear()
    ref_states, ref_sse = viterbi_window(targets, vectors, window_bits, rate,
                                         weights=weights, impl="reference")
    seen = {}
    for tile in TILES:
        monkeypatch.setenv(wv._BEST_TILE_ENV, ",".join(str(x) for x in tile))
        states, sse = viterbi_window(targets, vectors, window_bits, rate,
                                     weights=weights, impl="fused")
        assert torch.equal(states, ref_states), tile
        # sse as the identical float, not a tolerance: a tile that changes the
        # summation order has changed the thing the screen is comparing.
        assert sse == ref_sse, (tile, sse.hex(), ref_sse.hex())
        seen[tile] = sse.hex()
    # The derived tile must also match the reference.
    monkeypatch.delenv(wv._BEST_TILE_ENV, raising=False)
    states, sse = viterbi_window(targets, vectors, window_bits, rate,
                                 weights=weights, impl="fused")
    assert torch.equal(states, ref_states)
    assert sse == ref_sse, (sse.hex(), ref_sse.hex())
    assert len(set(seen.values())) == 1, seen


def test_the_derived_tile_spreads_a_column_s_classes_over_busy_lanes():
    """A program carries whole columns through every step, so its lanes are
    what parallelism a column has.  The tile takes all of a column's classes,
    a thousand at a time, and gives each lane one or two of them; columns are
    packed only to fill one warp at a narrow class count."""
    lanes = GB10.warp_size
    for low in (1 << k for k in range(15)):
        for n in (1, 3, 32, 128, 512, 2048):
            bl, bc, warps = wv._tile_best(low, n, GB10)
            assert all(v & (v - 1) == 0 for v in (bl, bc, warps)), (low, n)
            assert bl == min(low, 1024), (low, n, bl)
            assert bc == 1 or (bc <= n * 2 and bc * low <= lanes), (low, n, bc)
            assert warps == 1 or warps * lanes <= bl * bc <= 2 * warps * lanes, (low, n, warps)


def test_fan_tile_fills_warps_at_narrow_classes_and_yields_to_override(monkeypatch):
    """At L=14 R=5..8, _fan_tile splits FAN across warps so BL*BF == 1024; R<=4 stays BF=1."""
    monkeypatch.delenv(wv._BEST_TILE_ENV, raising=False)
    for rate in range(1, 9):
        low = 1 << (14 - rate)
        fan = 1 << rate
        bl, bc, warps = wv._tile_best(low, 128, GB10)
        bf, fwarps = wv._fan_tile(fan, low, bl, bc, warps, GB10)
        if rate <= 4:
            assert (bf, fwarps) == (1, warps)
        else:
            assert bf == min(fan, 1024 // bl)
            assert bl * bf == 1024
            assert fwarps == 16
    monkeypatch.setenv(wv._BEST_TILE_ENV, "128,1,2")
    assert wv._fan_tile(128, 128, 128, 1, 2, GB10) == (1, 2)
    monkeypatch.delenv(wv._BEST_TILE_ENV, raising=False)
    assert wv._fan_tile(128, 128, 128, 1, 2, GB10, scan_unroll=0) == (1, 2)


@cuda
@pytest.mark.parametrize("rate", [4, 5, 7, 8])
def test_the_grid_is_the_columns(monkeypatch, rate):
    """Each program owns whole columns: one program per column group."""
    monkeypatch.setenv(wv._GRAPH_ENV, "1")
    wv.window_plan_cache_clear()
    targets, table, weights = _inputs(14, rate, 8, 32, seed=483)
    args = targets, table, 14, rate, weights
    states, sse = viterbi_window(*args)
    ref, ref_sse = viterbi_window(*args, impl="reference")
    assert torch.equal(states, ref)
    assert sse.hex() == ref_sse.hex()
    plan, = wv._window_maps()[0].values()
    assert plan.bgrid == (32 // plan.bbc,)
