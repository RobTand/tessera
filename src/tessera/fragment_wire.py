"""CPU fragment-order BODY repack for routed T-8 units.

The disk BODY remains a per-column MSB-first stream. This module does not
select a kernel, change a rate schedule, or apply row scales.
"""
from __future__ import annotations

from typing import Literal

import torch

from .errors import GrammarError
from .fragment_layout import (
    FRAGMENT_RATES, KSTEP, FragmentWire, decode_fragment, history_lanes, rates_per_step, repack_codes,
)
from .wire import unpack_body

__all__ = ["FRAGMENT_RATES", "history_lanes", "FragmentWire", "repack_codes", "repack_fragment", "decode_fragment"]


def repack_fragment(
    body_planes: tuple[bytes, ...] | bytes,
    rates: tuple[int, ...],
    *,
    rows: int,
    cols: int,
    projection_group: Literal["gate_up", "down"],
    initial_state: torch.Tensor | None = None,
    start_state: torch.Tensor | None = None,
    word_offset: int = 0,
) -> FragmentWire:
    """Repack disk BODY planes for one expert and one projection group.

    ``rows`` is the row count of each projection. Gate and up use two planes,
    in that order, with the same per-column ``rates``. Down uses one plane.
    Each 32-column group must have one rate from ``FRAGMENT_RATES``.
    The permutation sorts groups by rate and keeps their order within a rate.
    Down pairs successive sorted groups of the same rate. Each rate must
    therefore have an even group count. Down has cols / 64 unit k-steps.

    ``initial_state`` gives each column's state before local row zero.
    ``start_state`` takes precedence when the caller supplies a TP-cut state.
    Both use original column order and shape [projections, cols].
    The caller must cut the BODY planes before this call.

    Each 128-row tile has eight units per k-step. A down unit holds the same
    16 rows of two 32-column groups. Gate/up holds the same 16 rows of two
    projections. Final tile padding contains zero codes. History precedes tile 0.
    ``word_offset`` is the expert's absolute base in a shared word buffer.
    """
    if projection_group not in ("gate_up", "down"):
        raise GrammarError(f"projection_group {projection_group!r} is not gate_up or down")
    groups = 1 if projection_group == "gate_up" else 2
    if rows <= 0 or cols <= 0 or cols % (KSTEP * groups):
        raise GrammarError(f"fragment rows must be positive and cols must be a positive multiple of {32 * groups}")
    rates_per_step(rates, cols)
    projections = 2 if projection_group == "gate_up" else 1
    planes = (body_planes,) if isinstance(body_planes, bytes) else body_planes
    if len(planes) != projections:
        raise GrammarError(f"{projection_group} needs {projections} BODY planes")
    codes = torch.stack([unpack_body(plane, rates, rows, device="cpu") for plane in planes])
    return repack_codes(codes, rates, projection_group=projection_group,
                        start_state=start_state if start_state is not None else initial_state,
                        word_offset=word_offset)
