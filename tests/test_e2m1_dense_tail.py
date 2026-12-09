"""The CUDA dense E2M1 role cuts its last tile to whole items (tessera#2696).

The routed stack's rule from tessera#2694 (``test_e2m1_routed_tail.py``), for
the dense roles of ``nvfp4_route``.  Held here on the CPU:

* the dense launch reads a role's extent from its word count, and refuses at
  load a count it cannot read, or a role it cannot index in int32;
* a CUDA intake cuts the last tile, and an RDNA intake keeps it whole;
* the RDNA repack refuses a cut unit by name;
* the dense E2M1 price charges the cut layout's words, and a tied
  vocabulary (whose gather reads whole tiles, #2752) keeps whole tiles.

The launch reads the cut tile on GB10 only:
``test_routed_fused_e2m1.py::test_a_cut_dense_role_serves_bitwise_as_the_whole_role``.
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
import torch

from tessera import routed_fused_e2m1 as fe
from tessera.compact_prep import prepare_window_lut_compact
from tessera.errors import GrammarError
from tessera import lane_planes
from tessera.lane_planes import lut_scale_bytes
from tessera.serving import rdna_target
from tessera.serving_parts import dense_resident_bytes_resident_mode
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


@pytest.mark.parametrize("rate, refused", [(8, True), (7, False)])
def test_the_dense_launch_refuses_a_role_it_cannot_index_in_int32(rate, refused):
    """The native launch indexes rows, columns and a tile's words in int32
    (``CLAIM_MAX``).  2^24 columns at rate 8 hold 2^31 words per tile: the
    role is refused at load, by name, from its metadata alone.  At rate 7 the
    words fit, and the next check (the column order) gives the reason."""
    cols = 1 << 24
    rep = SimpleNamespace(word_layout="legacy", tile_words=16 * rate * cols, runs=torch.tensor([[rate, 0, cols, 0]]),
                          perm=torch.empty(0, dtype=torch.int32), words=torch.empty(0, dtype=torch.int32))
    unit = SimpleNamespace(rep=rep, rows=32, cols=cols, window_bits=fe.WINDOW_BITS, arity=2, half=16)
    why = fe.dense_role_reason(unit)
    assert why is not None and ("int32" in why) is refused


def test_a_cuda_intake_cuts_the_last_tile_and_an_rdna_intake_keeps_it():
    """The one rule both NVFP4 intakes (dense and routed) pass as ``tail``."""
    assert (fe.e2m1_tail(rdna=False), fe.e2m1_tail(rdna=True)) == (ITEM, TILE_ROWS)


def test_the_rdna_repack_refuses_a_cut_unit_by_name():
    """The RDNA repack reads whole tiles: a cut unit is refused, never misread."""
    whole, cut = (_unit(512, tail, q256=512) for tail in (TILE_ROWS, ITEM))
    assert rdna_target.rdna_unit_refusal(whole, family="e2m1") is None
    assert "RDNA repacking reads whole 512-tuple tiles" in rdna_target.rdna_unit_refusal(cut, family="e2m1")


def _price(rows, cols, rate, *, tied_vocab=False):
    role = {"rows": rows, "cols": cols, "rates": (rate,) * cols, "arity": 2, "half": 16,
            "window_bits": 14, "tile_rows": TILE_ROWS}
    return dense_resident_bytes_resident_mode("TESSERA_NVFP4", rows, cols, native_roles=[role],
                                              activation_contract="e2m1_group16_ue4m3_dynamic_t2",
                                              tied_vocab=tied_vocab)


@pytest.mark.parametrize("rows", [32, 288, 512, 1280, 2048, 2560])
def test_the_dense_e2m1_price_charges_the_cut_tiles_words(rows):
    """One more bit in every column adds the words of one bit per held tuple:
    ``rows_p * cols / 8`` bytes, at the cut extent for a dense role and at
    whole tiles for a tied vocabulary."""
    cols = 256
    assert _price(rows, cols, 5) - _price(rows, cols, 4) == _tiled(rows // 2, ITEM) * cols // 8
    assert (_price(rows, cols, 5, tied_vocab=True) - _price(rows, cols, 4, tied_vocab=True)
            == _tiled(rows // 2, TILE_ROWS) * cols // 8)


@pytest.mark.parametrize("rows", [512, 2560])
def test_the_dense_price_is_the_words_the_intake_writes(rows):
    """At rate 4 (q256 512) the price's word term, four bits per held tuple
    and column, is the bytes of the words the CUDA intake writes."""
    cols = 256
    unit = _unit(rows, fe.e2m1_tail(rdna=False), q256=512)
    assert set(unit.rep.rates) == {4}
    assert 4 * (_price(rows, cols, 5) - _price(rows, cols, 4)) == unit.rep.words.numel() * 4


def _bomb(*args, **kwargs):
    raise AssertionError("the E2M1 library was built before the LUT refusal")


@pytest.mark.parametrize("byte, refused", [(0, False), (126, False), (127, True), (128, True), (255, True)])
def test_the_dense_launch_reads_lut_bytes_0_to_126_only(monkeypatch, byte, refused):
    """The CUDA gather reads a LUT byte as signed E4M3 and the MMA reads it
    as UE4M3: the two agree on the finite nonnegative bytes 0..126 only
    (tessera#2842).  A byte past them is refused at load, by name."""
    lut = torch.arange(16, dtype=torch.uint8)
    lut[3] = byte
    unit = dataclasses.replace(_unit(512, ITEM), scale_lut=lut)
    why = fe.dense_role_reason(unit)
    if not refused:
        assert why is None
        return
    assert why is not None and "0..126" in why
    monkeypatch.setattr(fe, "_ext", _bomb)
    with pytest.raises(GrammarError, match="0..126"):
        fe.prepare_dense_role(unit, 1.0)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float8_e4m3fn])
@pytest.mark.parametrize("byte, refused", [(0, False), (126, False), (127, True), (128, True), (255, True)])
def test_lut_scale_bytes_reads_bytes_0_to_126_only(dtype, byte, refused):
    """Every ``compact_prep`` intake reads its LUT through this one function;
    the bound is on the stored byte, whatever dtype views it."""
    lut = torch.tensor([0x38, byte], dtype=torch.uint8).view(dtype)
    if not refused:
        assert lut_scale_bytes(lut, "cpu").tolist() == [0x38, byte] + [0] * 14
        return
    with pytest.raises(GrammarError, match="0..126"):
        lut_scale_bytes(lut, "cpu")


def test_the_two_statements_of_the_lut_bound_agree():
    """``routed_fused_e2m1`` restates ``lane_planes``' LUT byte check (an
    import between them widens graph impact): the two agree on every byte."""
    for byte in range(256):
        lut = torch.tensor([byte], dtype=torch.uint8)
        assert fe.lut_bytes_reason(lut) == lane_planes.lut_bytes_reason(lut), byte
