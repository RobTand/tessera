"""Routed outputs do not depend on the claim schedule (tessera#2412).

The routed kernel claims items in runs of ceil(N / grid). Each item is decoded
by one CTA and writes only its own output rows, so the bits must not move with
the grid. Grid 1 is the serial schedule: one CTA takes every item in order,
under the old one-item claim and under the run claim alike. Every other grid
must give its bits exactly, at the LFM2.5-8B-A1B and Qwen4-35B-A3B routed
geometries, gate/up and down, at decode batches 1 to 64.
"""
from __future__ import annotations

import functools
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tessera import routed_fused as rf                    # noqa: E402
from routed_fused_window_support import (                   # noqa: E402
    LIBRARY_IDS, _bundles, _fused, _routes, _stacks, cuda, family)

assert family  # the indirect fixture

# (hidden, expert width, experts, top_k) from each model's config.json.
GEOMETRIES = {"lfm2.5-8b-a1b": (2048, 1792, 32, 4), "qwen4-35b-a3b": (2048, 512, 256, 8)}


@functools.lru_cache(maxsize=None)
def _model(family, geometry):
    hidden, inter, experts, _ = GEOMETRIES[geometry]
    return _fused(_bundles(family, _stacks(family, hidden=hidden, inter=inter, experts=experts)))


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
@pytest.mark.parametrize("geometry", sorted(GEOMETRIES))
def test_routed_bits_do_not_depend_on_the_grid(family, geometry, monkeypatch):
    hidden, _, experts, top_k = GEOMETRIES[geometry]
    fused = _model(family, geometry)
    sms = rf._sm_count(torch.cuda.current_device())
    for t in (1, 4, 8, 16, 32, 64):
        x = torch.randn(t, hidden, generator=torch.Generator().manual_seed(t)).bfloat16().cuda()
        ids, rw = _routes(t, top_k, 2412 + t, experts)
        results = {}
        for grid in (1, 3, sms, 2 * sms):
            monkeypatch.setattr(rf, "_sm_count", lambda index, grid=grid: grid)
            results[grid] = [r.view(torch.int16) for r in (fused.gate_up(x, ids, rw), fused(x, ids, rw))]
        for grid, (gate_up, out) in results.items():
            assert torch.equal(gate_up, results[1][0]), (geometry, t, grid, "gate/up")
            assert torch.equal(out, results[1][1]), (geometry, t, grid, "forward")
