"""The CUDA routed E2M1 stack cuts its last tile to whole items (tessera#2694).

The 512-tuple tile is a load-time layout, not the wire.  A projection whose
tuples do not fill its last tile (Qwen4's 512-row gate and up: 256 tuples)
held that tile whole, so half of its words were zero.  The routed intake now
cuts the last tile to whole ``BN // 2``-tuple items of the fused launch.  Held
here on the CPU (the CUDA repack runs the same per-segment calls):

* the production repack's cut layout is the whole tiles, then each column's
  prefix of the last whole tile, against an independent bitstream packer;
* the CUDA intake writes it, and an RDNA intake keeps whole tiles;
* the routed E2M1 price charges the cut layout's words;
* ``resident_rows`` reads the extent back from the word count, and refuses
  an extent the launch cannot read.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tessera import resident_pricing
from tessera import routed_fused_e2m1 as fe
from tessera.compact_prep import prepare_window_lut_compact
from tessera.errors import GrammarError
from tessera.native_window_moe import WindowUnitAxis
from tessera.serving import nvfp4_moe_route as route
from tessera.serving import rdna_target
from tessera.serving.scheme import validate_tessera_moe_scheme
from tessera.unit_artifact import parse_compact_wire
from tessera.window_layout import TILE_ROWS

from serving_nvfp4_moe_route_support import EXPERTS, PARTS, SHARDS, _stack
from window_lut_reference import prepare_reference, window_blob

#: The fused launch's item in tuples: BN weight rows, two per tuple.
ITEM = fe.BN // 2


def _tiled(code_rows, tail):
    return -(-code_rows // tail) * tail


@pytest.mark.parametrize("rows, cols, q256, cut", [
    (512, 512, 448, None),            # Qwen4 gate/up: 256 tuples, two runs
    (1280, 256, 960, None),           # one whole tile and a 128-tuple tail, rates 7/8
    (1280, 256, 512, (640, 1280)),    # a TP2 rank's 320 tuples, entered mid-stream
    (2048, 256, 1024, None),          # whole tiles only: nothing to cut
    (64, 256, 128, None),             # 32 tuples in one item
])
def test_the_cut_tile_is_each_columns_prefix_of_the_whole_tile(rows, cols, q256, cut):
    wire = parse_compact_wire(window_blob(q256, rows=rows, cols=cols, seed=rows + q256), device="cpu")
    extent = {} if cut is None else {"rows": cut}
    code_rows = (rows if cut is None else cut[1] - cut[0]) // 2
    for tail in (ITEM, TILE_ROWS):
        got = prepare_window_lut_compact(wire, device="cpu", tail=tail, **extent).rep
        want = prepare_reference(wire, tail=tail, **extent).rep
        assert got.rows_p == want.rows_p == _tiled(code_rows, tail)
        assert got.n_tiles == want.n_tiles == -(-code_rows // TILE_ROWS)
        assert got.words.numel() == got.rows_p * got.tile_words // TILE_ROWS
        assert torch.equal(got.words, want.words), f"tail {tail}"
        assert torch.equal(got.runs, want.runs) and torch.equal(got.perm, want.perm)


def _intake_bundles(monkeypatch, rdna):
    wires, raw, _ = _stack(448)
    declared = validate_tessera_moe_scheme(raw, "model.mlp.experts")
    intake = route._ExpertIntake(declared, "model.mlp.experts", 0, 1)
    monkeypatch.setattr(rdna_target, "is_rdna_device", lambda device: rdna)
    axes = {"w13": WindowUnitAxis(EXPERTS, PARTS[:2], family="e2m1"),
            "w2": WindowUnitAxis(EXPERTS, PARTS[2:], family="e2m1")}
    for expert in range(EXPERTS):
        for shard, part in zip(SHARDS, PARTS):
            group, index = ("w2", 0) if shard == "w2" else ("w13", SHARDS.index(shard))
            intake.take(group, index, expert, wires[expert, shard], "cpu", axes=axes)
    bundles = route._window_bundles(axes, EXPERTS, declared["expert_classes"])
    return bundles.gate, bundles.up, bundles.down


@pytest.mark.parametrize("rdna", [False, True])
def test_the_cuda_intake_cuts_the_last_tile_and_an_rdna_intake_keeps_it(monkeypatch, rdna):
    """512-row projections: 256 tuples, half of one whole tile.  The RDNA
    repack (``rdna_target.units_from_grouped_bundle``) reads whole tiles."""
    for bundle in _intake_bundles(monkeypatch, rdna):
        code_rows = int(bundle.rows) // 2
        held = _tiled(code_rows, TILE_ROWS if rdna else ITEM)
        assert code_rows == 256 and int(bundle.words_all.shape[1]) * TILE_ROWS == held * int(bundle.tile_words[0])
        assert {int(t) for t in bundle.total_words.tolist()} == {int(bundle.words_all.shape[1])}


def test_the_rdna_repack_refuses_a_cut_stack_by_name(monkeypatch):
    """The RDNA repack reads whole tiles: a cut stack is refused, never misread."""
    gate, _up, _down = _intake_bundles(monkeypatch, rdna=False)
    with pytest.raises(GrammarError, match="RDNA repacking reads 1 whole 512-row tiles"):
        rdna_target.units_from_grouped_bundle(gate, "cut")
    gate, _up, _down = _intake_bundles(monkeypatch, rdna=True)
    assert len(rdna_target.units_from_grouped_bundle(gate, "whole")) == EXPERTS


@pytest.mark.parametrize("rows", [512, 384, 1280, 1408, 2048])
def test_the_routed_e2m1_price_charges_the_cut_tiles_words(rows):
    """One more bit in every column adds the words of one bit per held tuple:
    ``rows_p * cols / 8`` bytes, at the cut extent."""
    cols = 256

    def price(rate):
        return resident_pricing.routed_window_unit_resident_bytes(
            "TESSERA_NVFP4", rows, cols, (rate,) * cols, window_bits=14, tile_rows=TILE_ROWS)

    assert price(5) - price(4) == _tiled(rows // 2, ITEM) * cols // 8


def test_the_pricing_leaf_restates_the_launch_item():
    assert resident_pricing.E2M1_TAIL_TUPLES == fe.TAIL_TUPLES == ITEM


TILE_WORDS = 16 * 4 * 256      # 256 columns at rate 4


def _layout(tuples_per_expert, rows=1280):
    """A stack of two experts holding ``tuples_per_expert`` tuples' words each."""
    totals = [t * TILE_WORDS // TILE_ROWS for t in tuples_per_expert]
    return SimpleNamespace(total_words=torch.tensor(totals), tile_words=torch.tensor([TILE_WORDS] * 2), rows=rows)


@pytest.mark.parametrize("tuples", [ITEM * 5, TILE_ROWS * 2])
def test_resident_rows_reads_a_cut_or_a_whole_layout(tuples):
    """1280 rows: 640 tuples, cut to five items or held in two whole tiles."""
    assert fe.resident_rows(_layout([tuples, tuples])) == (tuples, None)


@pytest.mark.parametrize("tuples", [
    [ITEM * 4, ITEM * 4],                  # 512 tuples cannot hold 640
    [TILE_ROWS * 3, TILE_ROWS * 3],        # more than whole tiles
    [ITEM * 5 + 64, ITEM * 5 + 64],        # not whole items
    [ITEM * 5, TILE_ROWS * 2],             # the experts disagree
])
def test_resident_rows_refuses_a_layout_the_launch_cannot_read(tuples):
    rows_p, why = fe.resident_rows(_layout(tuples))
    assert rows_p is None and f"whole {ITEM}-tuple items" in why


@pytest.mark.parametrize("byte, refused", [(0, False), (126, False), (127, True), (128, True), (255, True)])
def test_the_routed_launch_reads_lut_bytes_0_to_126_only(monkeypatch, byte, refused):
    """The routed gather reads a LUT byte as signed E4M3 and the MMA reads it
    as UE4M3: the two agree on bytes 0..126 only (tessera#2842).  The stack
    is admitted on CUDA metadata over CPU tensors; a byte past 126 in one
    expert's table is refused by name."""
    gate, up, down = (SimpleNamespace(**vars(b), device=torch.device("cuda"))
                      for b in _intake_bundles(monkeypatch, rdna=False))
    monkeypatch.setattr(fe, "smem_reason", lambda *args: None)
    up.scale_lut_all = up.scale_lut_all.clone()
    up.scale_lut_all[EXPERTS - 1, 3] = byte
    why = fe.fused_routed_e2m1_supported(gate, up, down)
    assert (why is not None) is refused, why
    assert not refused or (why.startswith("up ") and "0..126" in why), why


@pytest.mark.parametrize("q256", [272, 448, 1024])
def test_the_reference_unpacker_reads_a_cut_last_tile(q256):
    """``unpack_tile_words`` reads the CUDA intake's cut last tile (each column's
    first ``tail * rate / 32`` words) as the codes of the whole-tile repack and of
    the decoded unit.  It reshaped the cut words to a whole tile and failed
    (Tier 2 audit, E2M1 R272: 4,352 words against 17,408)."""
    from tessera.compact_prep import _repack_window_compact
    from tessera.kernel_window_gemv import unpack_tile_words
    from tessera.unit_codec import parse_unit_artifact, parse_unit_metadata

    blob = window_blob(q256, rows=512, cols=512, seed=q256)
    meta = parse_unit_metadata(blob)
    whole = _repack_window_compact(meta, (0, 512), (0, 512), "cpu")      # weight rows
    cut = _repack_window_compact(meta, (0, 512), (0, 512), "cpu", tail=fe.TAIL_TUPLES)
    assert cut.words.numel() < whole.words.numel() and cut.rows_p < cut.n_tiles * TILE_ROWS
    body = parse_unit_artifact(blob).unit.body_bits.to(torch.int32)
    assert torch.equal(unpack_tile_words(whole), body)
    assert torch.equal(unpack_tile_words(cut), body)
