"""What a TP rank reads of one shared blob, on the Qwen4 census shapes (tessera#2912).

The shapes are the dense and per-expert roles of
``docs/measurements/census/qwen4-35b-a3b-v87``; the recipes are the served
wires there (E4M3 CHANNEL at q256 1024 and 1088, the served E2M1x2 WINDOW
L14 LUT at 896, BF16 CHANNEL at 1024).  A full-size unit is built by tiling a
CPU-encoded 32x256 unit, which is valid by construction: a window body decodes
any in-range bits, the scales repeat per row, and the canonical rate schedule
repeats on every 256 columns.

Two different numbers, and the table prints both:

* **wire padding** -- bytes the TP alignment adds to the blob.  Zero: the blob
  is the one the exporter writes, and no field moves.
* **rank read amplification** -- what rank ``r`` reads over ``blob / tp``:
  the shared tables every rank reads whole, the halo above a row cut, and the
  partial bytes at span ends.  This is a measured cost, not padding.

The table goes to the test log past pytest's capture (``--test_output=all``).
"""
from __future__ import annotations

import dataclasses

import pytest
import torch

from tessera.alphabet import BF16_GRID, E2M1_GRID, E4M3_GRID, tuple_grid
from tessera.container import parse_head
from tessera.export import encode_linear
from tessera.tp_byte_slices import HALO_PLANE, SHARED_PLANES, plan_segments
from tessera.trellis import ConvCode
from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact
from tessera.wire_recipes import served_recipe

#: ``(role, rows, columns, axis)``: the census roles and the axis vLLM cuts
#: (ColumnParallel splits rows, RowParallel splits columns).
SHAPES = (
    ("in_proj_qkvz", 12288, 2048, "row"),
    ("ple_kv_proj", 10240, 2048, "row"),
    ("self_attn_qkv", 9216, 2048, "row"),
    ("o_proj/out_proj", 2048, 4096, "column"),
    ("expert_gate_up", 1024, 2048, "row"),
    ("expert_down", 2048, 512, "column"),
    ("in_proj_ba", 64, 2048, "row"),
)
TPS = (2, 4, 8)
TILE_ROWS, TILE_COLS = 32, 256


def _recipes():
    g2 = tuple_grid(E2M1_GRID, 2)
    return (("FP8 q1024", E4M3_GRID, 1024), ("FP8 q1088", E4M3_GRID, 1088),
            ("NVFP4 q896", g2, 896), ("BF16 q1024", BF16_GRID, 1024))


def _tile(parsed, rows: int, cols: int):
    unit = parsed.unit
    rt, ct = rows // TILE_ROWS, cols // TILE_COLS
    steps = unit.body_bits.shape[0] * rt
    zeros = torch.zeros((), dtype=torch.long).expand(steps, cols)
    fields = dict(rates=tuple(unit.rates) * ct, body_bits=unit.body_bits.repeat(rt, ct),
                  anchors=zeros, codes=zeros, completion_bits=zeros)
    if unit.scale_rows is not None and unit.scale_rows.numel():
        fields["scale_rows"] = unit.scale_rows.repeat(rt)
    for name, block in (("scale_base", unit.group), ("scale_refine", unit.half)):
        plane = getattr(unit, name)
        if plane is not None and plane.numel():
            fields[name] = plane.view(TILE_ROWS, TILE_COLS // block).repeat(rt, ct).reshape(-1)
    return dataclasses.replace(unit, **fields)


@pytest.fixture(scope="module")
def tiles():
    out = {}
    for name, grid, q256 in _recipes():
        recipe = served_recipe(grid, q256)
        torch.manual_seed(5)
        blob = encode_linear(torch.randn(TILE_ROWS, TILE_COLS), grid=grid, q256=q256, scale_refit=0,
                             trellis_weighting="scale", body=recipe.body,
                             scale_plane=recipe.scale_plane, span=recipe.span,
                             window_bits=recipe.window_bits).blob
        out[name] = (parse_unit_artifact(blob), q256 * grid.arity)
    return out


def test_rank_reads_on_the_census_shapes(tiles, capsys):
    lines = [f"{'recipe':<11} {'role':<16} {'shape':>11} {'axis':<6} {'tp':>2} {'blob B':>10} "
             f"{'max rank B':>11} {'blob/tp B':>10} {'shared B':>9} "
             f"{'halo B':>7} {'ends B':>6} {'read amp':>8}"]
    worst = 0.0
    for name, (parsed, root_q256) in tiles.items():
        for role, rows, cols, axis in SHAPES:
            unit = _tile(parsed, rows, cols)
            blob = build_unit_artifact(unit, role, parsed.forests, root_q256, ConvCode(),
                                       fixture_id=None)[2]
            head = parse_head(blob)
            assert head.region_offset + head.region_bytes == len(blob)
            for tp in TPS:
                ranks = []
                for rank in range(tp):
                    segments = plan_segments(head, axis=axis, tp_rank=rank, tp_size=tp)
                    total = sum(s.span.length_bytes for s in segments)
                    shared = sum(s.span.length_bytes for s in segments if s.span.plane in SHARED_PLANES)
                    halo = sum(s.span.length_bytes for s in segments if s.span.plane == HALO_PLANE)
                    ends = sum(8 * s.span.length_bytes - s.bit_len for s in segments) / 8
                    ranks.append((total, shared, halo, ends))
                total, shared, halo, ends = max(ranks)
                amplification = total / (len(blob) / tp) - 1
                worst = max(worst, amplification)
                lines.append(
                    f"{name:<11} {role:<16} {rows:>5}x{cols:<5} {axis:<6} {tp:>2} {len(blob):>10} "
                    f"{total:>11} {len(blob) // tp:>10} {shared:>9} {halo:>7} {ends:>6.1f} "
                    f"{100 * amplification:>7.2f}%")
    with capsys.disabled():                 # the table is the receipt: past the capture
        print("\n" + "\n".join(lines))
        print(f"worst rank read amplification {100 * worst:.2f}%. The blob is the exporter's own: "
              "TP alignment adds no wire byte.")
