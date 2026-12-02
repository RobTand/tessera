"""Trellis tables and LUT costs shared by the reference and fused encoders."""
from __future__ import annotations

import functools

import torch

from .alphabet import AnchorForest
from .errors import GrammarError
from .trellis import ConvCode, TCQ

E4M3_NORMAL_BYTES = (0x08, 0x7E)   # inclusive: 2^-6 .. 448


def _lut_cost(targets: torch.Tensor, weights: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """``sum_h A_h (s_h - nearest(table, s_h))^2`` -- the plane's weighted error."""
    gap = (targets[:, None] - table[None, :]).abs().amin(dim=1)
    return (weights * gap * gap).sum()


@functools.lru_cache(maxsize=32)
def _transition_tables(code: ConvCode, device):
    """Return the two predecessor states and their output subsets for each next state.

    Cache device tensors so each column reuses the same storage during CUDA graph capture.
    """
    states = code.states
    prev = torch.zeros(2, states, dtype=torch.long, device=device)
    subset = torch.zeros(2, states, dtype=torch.long, device=device)
    filled = [0] * states
    for state in range(states):
        for bit in (0, 1):
            nxt, sub = code.step(state, bit)
            slot = filled[nxt]
            if slot > 1:
                raise GrammarError(
                    f"state {nxt} has more than two predecessors; the code is "
                    "not rate-1/2"
                )
            prev[slot, nxt] = state
            subset[slot, nxt] = sub
            filled[nxt] = slot + 1
    if any(count != 2 for count in filled):
        raise GrammarError("the trellis is not regular: some state has != 2 branches")
    return prev, subset


@functools.lru_cache(maxsize=32)
def _descendant_values(forest: AnchorForest, completion: int, device):
    """Return the [anchor, descendant, coordinate] reconstruction values at this completion level."""
    grid = forest.grid
    table = [
        [grid.vector(code) for code in forest.reachable(anchor, completion)]
        for anchor in range(len(forest.blocks))
    ]
    return torch.tensor(table, device=device, dtype=torch.float32)


@functools.lru_cache(maxsize=32)
def _subset_table(tcq: TCQ, device):
    """Return the [4, 2^(R-1)] anchor indices grouped by subset."""
    return torch.tensor(tcq.subsets, device=device, dtype=torch.long)
