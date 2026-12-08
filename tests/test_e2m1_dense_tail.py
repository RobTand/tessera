"""The CUDA dense E2M1 role's extent (tessera#2696).

The routed stack's rule from tessera#2694 (``test_e2m1_routed_tail.py``), for
the dense roles of ``nvfp4_route``.  Held here on the CPU: the dense launch
reads a role's extent from its word count, and refuses at load a count it
cannot read.
"""
from __future__ import annotations

import pytest

from tessera import routed_fused_e2m1 as fe
from tessera.compact_prep import prepare_window_lut_compact
from tessera.unit_artifact import parse_compact_wire
from tessera.window_layout import TILE_ROWS

from window_lut_reference import window_blob

#: The fused launch's item in tuples: BN weight rows, two per tuple.
ITEM = fe.BN // 2


def _tiled(code_rows, tail):
    return -(-code_rows // tail) * tail


def _unit(rows, tail, q256=448, cols=256):
    wire = parse_compact_wire(window_blob(q256, rows=rows, cols=cols, seed=rows + tail), device="cpu")
    return prepare_window_lut_compact(wire, device="cpu", tail=tail)


@pytest.mark.parametrize("rows, tail", [
    (512, TILE_ROWS),     # 256 tuples in one whole tile
    (512, ITEM),          # cut to two items
    (2560, ITEM),         # two whole tiles and a 256-tuple tail
    (64, ITEM),           # 32 tuples in one item
])
def test_the_dense_launch_admits_whole_tiles_or_whole_items(rows, tail):
    unit = _unit(rows, tail)
    assert unit.rep.rows_p == _tiled(rows // 2, tail)
    assert fe.dense_role_reason(unit) is None


@pytest.mark.parametrize("rows, tail", [
    (128, 64),            # 64 tuples: half an item
    (320, 32),            # 160 tuples: not whole items
])
def test_the_dense_launch_refuses_a_word_count_it_cannot_read(rows, tail):
    """The launch's pieces are whole 128-tuple items: a unit made with a finer
    ``tail`` is refused at load, by name, and never reaches the launch."""
    why = fe.dense_role_reason(_unit(rows, tail))
    assert why is not None and f"whole {ITEM}-tuple items" in why
