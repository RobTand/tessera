"""Every RDNA register-direct family refuses index planes that point outside its words (#2517)."""
from dataclasses import replace
from itertools import accumulate

import pytest

from tessera.errors import GrammarError

torch = pytest.importorskip("torch")

ROWS, BITS, RATES = 64, 10, (1, 2)  # one tile, two sorted K groups
FAMILIES = ("W4A16", "W4A8", "W4A4")


def _stack(family, inference=False, *, rows=ROWS):
    """Return a valid one-expert, one-projection wire and a call of the family's own validator."""
    from tessera import rdna_regdirect, rdna_regdirect_a4, rdna_regdirect_bf16
    from tessera.rdna_fragment_wire import RDNAFragmentWire
    from tessera.rdna_fragment_wire_a4 import A4Fragment

    words_per_slot_rate = 16 if family == "W4A4" else 32
    prefix = [0, *accumulate(RATES)]
    with torch.inference_mode(inference):
        index = (torch.tensor([[0, 1]], dtype=torch.int32), torch.tensor([prefix], dtype=torch.int32),
                 torch.tensor([0, words_per_slot_rate * prefix[-1]], dtype=torch.int64))
    words = torch.zeros(int(index[2][-1]), dtype=torch.int32)
    g = len(RATES)
    if family == "W4A4":
        wire = A4Fragment(words, torch.zeros(1, 1, 1, g, 16, dtype=torch.int16), *index,
                          torch.zeros(1, 1, 1 << BITS, dtype=torch.uint8), torch.zeros(1, 1, 1, g, 32, dtype=torch.uint8),
                          torch.zeros(1, 1, 16, dtype=torch.uint8), torch.ones(1, 1), ROWS, BITS)
        return wire, lambda planes=wire: rdna_regdirect_a4._wire(planes)
    tiles = (rows + 63) // 64
    if tiles > 1:
        words = words.repeat(tiles)
        index[2][1] = words.numel()
    wire = RDNAFragmentWire(words, torch.zeros(1, tiles, 1, g, 4, 16, dtype=torch.int16), *index, rows, BITS)
    if family == "W4A8":
        return wire, lambda planes=wire: rdna_regdirect._weights(planes, torch.zeros(1 << BITS, dtype=torch.uint8))
    tables = torch.zeros(1, 1, 1 << BITS, dtype=torch.bfloat16)
    scales = torch.ones(1, 1, rows)
    return wire, lambda planes=wire: rdna_regdirect_bf16._weight_shape(rdna_regdirect_bf16.BF16Stack(planes, tables, scales))


def test_w4a4_seed_tiles_do_not_set_the_scale_or_word_extent():
    from tessera import rdna_regdirect_a4 as rd

    base, validate = _stack("W4A4")
    wire = replace(base, rows=3 * ROWS, words=base.words.repeat(3), expert_offsets=base.expert_offsets * 3,
                   scale_plane=base.scale_plane.repeat(1, 3, 1, 1, 1))
    ids = torch.tensor([128, 0])
    for count in (1, 3, 2):
        frag = replace(wire, seeds=wire.seeds.repeat(1, count, 1, 1, 1))
        for check in (validate, rd.decode_a4_fragment, lambda w: rd.gather(ids, w), lambda w: w.tile_rows([1])):
            if count == 2:
                with pytest.raises((GrammarError, ValueError), match="seed"):
                    check(frag)
            else:
                check(frag)
    with pytest.raises(GrammarError, match="scale_plane"):
        validate(replace(wire, scale_plane=base.scale_plane))
    with pytest.raises(GrammarError, match="expert_offsets"):
        validate(replace(wire, words=base.words))


@pytest.fixture
def host_reads(monkeypatch):
    """Count each host read of a tensor's values."""
    reads = []
    tolist = torch.Tensor.tolist
    monkeypatch.setattr(torch.Tensor, "tolist", lambda t: reads.append(t) or tolist(t))
    return reads


MUTATIONS = {
    "kperm above groups": ("kperm", (0, 1), 2),
    "kperm below zero": ("kperm", (0, 0), -1),
    "kperm repeated": ("kperm", (0, 1), 0),
    "rate_offsets start": ("rate_offsets", (0, 0), 1),
    "rate_offsets unsorted": ("rate_offsets", (0, 1), 2),
    "rate_offsets rate 0": ("rate_offsets", (0, 1), 0),
    "rate_offsets rate 9": ("rate_offsets", (0, 2), 10),
    "rate_offsets span": ("rate_offsets", (0, 2), 2),
    "expert_offsets start": ("expert_offsets", (0,), 1),
    "expert_offsets end": ("expert_offsets", (1,), 2**40),
}


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("mutation", sorted(MUTATIONS))
def test_out_of_range_index_planes_are_refused_by_name(family, mutation):
    plane, slot, value = MUTATIONS[mutation]
    wire, validate = _stack(family)
    validate()  # positive control; also warms the version cache
    getattr(wire, plane)[slot] = value  # an in-place write moves the plane's version
    with pytest.raises(GrammarError, match=plane):
        validate()


@pytest.mark.parametrize("family", ("W4A8",))
@pytest.mark.parametrize("plane,shape", [("kperm", (2, 1)), ("rate_offsets", (1, 4)), ("expert_offsets", (3,))])
def test_index_plane_shapes_are_refused_before_a_read(family, plane, shape, host_reads):
    wire, validate = _stack(family)
    bad = torch.zeros(shape, dtype=getattr(wire, plane).dtype)
    with pytest.raises(GrammarError, match="index planes need"):
        validate(replace(wire, **{plane: bad}))
    assert not host_reads


@pytest.mark.parametrize("family", ("W4A8", "W4A16"))
def test_window_seed_shapes(family):
    from tessera.rdna_fragment_wire import decode_rdna_fragment

    tables = torch.arange(1 << BITS).byte()
    for rows in (ROWS, 2 * ROWS):
        wire, validate = _stack(family, rows=rows)
        wire.seeds[0, 0, 0, 0, 1, 0] = 1
        compact = replace(wire, seeds=wire.seeds[:, :1, :, :, :1].contiguous())
        validate()
        validate(compact)
        assert decode_rdna_fragment(wire, tables)[0, 0, 16, 0] == 2
        assert decode_rdna_fragment(compact, tables)[0, 0, 16, 0] == 0
    for tiles, waves, cols in ((1, 4, 16), (2, 1, 16), (1, 2, 16), (1, 1, 8)):
        seeds = wire.seeds.new_zeros((1, tiles, 1, len(RATES), waves, cols))
        bad = replace(wire, seeds=seeds)
        with pytest.raises(GrammarError, match="seeds"):
            validate(bad)
        with pytest.raises(GrammarError, match="seeds"):
            decode_rdna_fragment(bad, tables)


@pytest.mark.parametrize("change", [{"seeds": (2, 1)}, {"seeds": (1, 2)}, {"rows": 0}, {"rows": -64}])
def test_w4a8_seed_geometry_must_match_the_index_planes(change, host_reads):
    from tessera import rdna_regdirect

    wire, _ = _stack("W4A8")
    seeds = wire.seeds.new_zeros(change.get("seeds", (1, 1)) + wire.seeds.shape[2:])
    with pytest.raises(GrammarError):
        rdna_regdirect._weights(replace(wire, seeds=seeds, rows=change.get("rows", ROWS)), torch.zeros(1 << BITS, dtype=torch.uint8))
    assert not host_reads


@pytest.mark.parametrize("family", FAMILIES)
def test_rebuilt_wire_on_the_same_planes_reads_no_index_on_the_host(family, host_reads):
    wire, validate = _stack(family)
    validate()
    assert len(host_reads) == 3
    # The custom ops rebuild the wire from the same resident tensors on every call.
    validate(replace(wire))
    validate(replace(wire))
    assert len(host_reads) == 3


@pytest.mark.parametrize("family", ("W4A16", "W4A8"))
def test_inference_index_planes_are_read_on_every_call(family):
    wire, validate = _stack(family, inference=True)
    assert wire.kperm.is_inference()
    validate()
    with torch.inference_mode():
        wire.kperm[0, 1] = 0  # no version counter records this write
    with pytest.raises(GrammarError, match="kperm"):
        validate()


@pytest.mark.parametrize("family", ("W4A16", "W4A8"))
def test_repack_inside_inference_mode_leaves_tracked_checked_planes(family, host_reads):
    from tessera import rdna_regdirect, rdna_regdirect_bf16
    from tessera.kernel_window_gemv import Plan, WindowGemvUnit
    from window_pack_reference import pack_bitstream

    schedule = tuple(rate for rate in RATES for _ in range(16))
    with torch.inference_mode():
        rep = pack_bitstream(torch.zeros(ROWS, len(schedule), dtype=torch.uint8), schedule)
        codes = torch.zeros(1 << BITS, dtype=torch.uint8)
        unit = WindowGemvUnit(rep, codes.bfloat16(), torch.ones(ROWS), BITS, Plan(), codes_of_state=codes,
                              native=torch.zeros(256, dtype=torch.uint8), family="value" if family == "W4A16" else "e4m3")
        if family == "W4A16":
            stack = rdna_regdirect_bf16.repack_bf16_unit(unit)
        else:
            stack = rdna_regdirect.repack_e4m3_unit(unit)
    assert not any(t.is_inference() for t in stack.wire.planes()[2:])
    # The serving owners pass these planes to every forward; repack already checked them.
    del host_reads[:]
    if family == "W4A16":
        rdna_regdirect_bf16._weight_shape(stack)
    else:
        rdna_regdirect._weights(stack.wire, stack.tables)
    assert not host_reads


def test_a4_bank_bounds_follow_index_version_and_table_count(host_reads):
    base, validate = _stack("W4A4")
    with torch.inference_mode():
        wire = replace(base, table_index=torch.zeros(1, dtype=torch.int32))
    assert not wire.table_index.is_inference()
    validate(wire)
    assert len(host_reads) == 4
    validate(replace(wire))
    assert len(host_reads) == 4
    for bad in (-1, 1):
        wire.table_index[0] = bad
        with pytest.raises(GrammarError, match="table_index"):
            validate(wire)
    for bad in (torch.zeros(1), torch.zeros(2, dtype=torch.int32)):
        with pytest.raises(GrammarError, match="table_index"):
            validate(replace(wire, table_index=bad))
    for sg in (0, 3, 4):
        with pytest.raises(GrammarError, match="scale_plane"):
            validate(replace(base, scale_plane=base.scale_plane.new_empty((1, 1, 1, sg, 32))))
