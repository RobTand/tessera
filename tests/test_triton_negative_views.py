"""Logical signs at the Triton tensor boundary."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tessera.errors import GrammarError

cuda = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None,
                          reason="requires NVIDIA CUDA and Triton")


@cuda
def test_nvfp4_negative_activation():
    from tessera.kernel import nvfp4_gemv

    x = torch.ones(16, device="cuda")
    packed = torch.full((8,), 0x22, dtype=torch.uint8, device=x.device)
    scales = torch.full((1,), 0x38, dtype=torch.uint8, device=x.device)

    def dot(v):
        return nvfp4_gemv(v, packed, scales, 1., 1, 16, split_k=1).item()

    assert dot(x) == 16
    assert dot(-x) == -16
    assert dot(x._neg_view()) == -16


@cuda
def test_selected_window_reads_logical_expert_ids():
    from tessera.kernel_window import decode_selected_windows

    zero = torch.zeros(1, dtype=torch.int32, device="cuda")
    group = SimpleNamespace(plane=zero.byte().expand(2, 1, 4).contiguous(),
                            gather=zero.repeat(4), which=zero, shift=zero)
    table = torch.tensor([[3., 3.], [7., 7.]], device="cuda")
    ids = torch.tensor([-1, 0], device="cuda")
    result = decode_selected_windows([group], table, ids._neg_view(), 1, 1, 1, 2)
    assert result.flatten().tolist() == [7., 3.]


@cuda
@pytest.mark.parametrize("groups", [0, 1])
@pytest.mark.parametrize("via_factory", [False, True])
def test_select_checks_negative_destination_before_clear(groups, via_factory):
    from tessera.kernel_wire import pack_span2_select_cuda

    plane = torch.zeros(4, dtype=torch.uint8, device="cuda")
    backing = plane.new_full((9 + groups,), 73)
    out = backing._neg_view()
    destination = {"out_factory": lambda *_: out} if via_factory else {"out": out}
    with pytest.raises(GrammarError, match="select.*neg"):
        pack_span2_select_cuda(plane, cols=1, groups_per_col=groups, col0=0,
                               col_bits=24, pair0=0, per=3, device=plane.device, **destination)
    assert backing.tolist() == [73] * backing.numel()


@cuda
def test_select_checks_original_words_before_resolution():
    from tessera.kernel_wire import pack_span2_select_cuda

    backing = torch.full((32,), 37, dtype=torch.uint8, device="cuda")
    words = backing.view(torch.int64)._neg_view()
    plane = torch.zeros_like(backing)
    kwargs = dict(cols=1, groups_per_col=1, col0=0, col_bits=24,
                  pair0=0, per=3, device=plane.device)
    with pytest.raises(GrammarError, match="select.*overlap.*words"):
        pack_span2_select_cuda(plane, words=words, out=backing[8:18], **kwargs)
    assert backing.tolist() == [37] * 32


@cuda
@pytest.mark.parametrize("member", [0, 1])
def test_reused_word_scratch_refuses_negative_buffers_before_writing(member):
    from tessera.kernel_bits import _plane_words

    plane = torch.ones(8, dtype=torch.uint8, device="cuda")
    scratch = {}
    _plane_words(plane, scratch)
    src, dst, rev = scratch["plane_words"]
    src.fill_(11)
    dst.fill_(17)
    scratch["plane_words"] = (src._neg_view() if member == 0 else src,
                              dst._neg_view() if member == 1 else dst, rev)
    with pytest.raises(GrammarError, match=("src" if member == 0 else "dst") + ".*neg"):
        _plane_words(plane, scratch)
    assert src.tolist() == [11] * src.numel()
    assert dst.tolist() == [17] * dst.numel()


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int32, torch.float8_e4m3fn])
def test_a4_packed_activation_checks_sign_before_reinterpretation(dtype):
    from tessera.kernel_a4 import _unit_dtype

    value = torch.zeros(4, dtype=dtype)
    with pytest.raises(GrammarError, match="activation codes.*neg"):
        _unit_dtype(value._neg_view(), "activation codes")


def test_a4_wire_checks_shared_starts_at_preparation():
    from tessera.kernel_a4_wire import A4WireUnit, PreparedA4Wire

    byte = torch.zeros(16, dtype=torch.uint8)
    index = torch.zeros(16, dtype=torch.int32)
    unit = A4WireUnit(byte, index, index, index, byte, byte, byte, byte, byte,
                      2, 16, 0, 1, "window", 1., {})
    scale = torch.ones(1)
    assert PreparedA4Wire([unit], scale).epilogue.item() == 1
    with pytest.raises(GrammarError, match="starts.*neg"):
        PreparedA4Wire([replace(unit, starts=index._neg_view())], scale)


@cuda
@pytest.mark.parametrize("field", ["targets", "weights", "table", "values"])
def test_lut_cost_uses_logical_values(field):
    from tessera.lut_fused import position_costs

    inputs = dict(targets=torch.ones(128, device="cuda"), weights=torch.ones(128, device="cuda"),
                  table=torch.tensor([2., 9.], device="cuda"), values=torch.tensor([1., 5.], device="cuda"))
    inputs[field] = (-inputs[field])._neg_view()
    assert position_costs(**inputs, position=1).tolist() == [0., 128.]


@cuda
@pytest.mark.parametrize("field", ["targets", "weights", "vectors"])
def test_borrowed_window_plan_reads_logical_values(monkeypatch, field):
    from tessera.window_viterbi import viterbi_window_fused

    monkeypatch.setenv("TESSERA_WINDOW_GRAPH", "0")
    inputs = dict(targets=torch.tensor([[1.], [2.]], device="cuda"),
                  weights=torch.ones(2, 1, device="cuda"),
                  vectors=torch.arange(4., device="cuda").view(-1, 1))
    inputs[field] = (-inputs[field])._neg_view()
    states, cost = viterbi_window_fused(**inputs, window_bits=2, rate=1)
    assert states.flatten().tolist() == [1, 2]
    assert cost == 0.


@cuda
@pytest.mark.parametrize("field", ["targets", "weights"])
def test_tcq_uses_logical_branch_costs(field):
    from tessera.alphabet import build_forest
    from tessera.encode import viterbi_columns
    from tessera.trellis import ConvCode

    inputs = dict(targets=torch.full((16, 2), 1.25, device="cuda"),
                  weights=torch.ones(16, 2, device="cuda"))
    args = dict(forest=build_forest(3), code=ConvCode(), completion=0, span=2)
    expected = viterbi_columns(**inputs, **args, impl="reference")
    inputs[field] = (-inputs[field])._neg_view()
    actual = viterbi_columns(**inputs, **args, impl="fused")
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])
    assert actual[2] == expected[2]


@cuda
def test_wire_words_use_the_logical_bits():
    from tessera.kernel_wire import pack_span2_select_cuda

    # With a set bit at each source position, all eight select bits are one.
    plane = torch.zeros(3, dtype=torch.uint8, device="cuda")
    words = torch.ones(3, dtype=torch.int64, device=plane.device)._neg_view()
    result = pack_span2_select_cuda(plane, words=words, cols=1, groups_per_col=1,
                                    col0=0, col_bits=24, pair0=0, per=3, device=plane.device)
    assert result.tolist() == [0, 255] + [0] * 8


@cuda
@pytest.mark.parametrize("field", ["window", "perm", "col_starts"])
def test_empty_repack_checks_destination_and_original_index_views(field):
    from tessera.kernel_wire import window_repack_stream_cuda

    backing = torch.full((32,), 37, dtype=torch.uint8, device="cuda")
    plane = torch.zeros_like(backing)
    index = torch.zeros(1, dtype=torch.int32, device=plane.device)
    out = backing[16:24]
    # The second strided index starts at byte 16, inside the output.
    alias = backing.view(torch.int32)[::4]._neg_view()
    indices = dict(col_starts=index, perm=index)
    if field == "window":
        out = out._neg_view()
        message = "window.*neg"
    else:
        indices[field] = alias
        message = f"window.*overlap.*{field}"
    with pytest.raises(GrammarError, match=message):
        window_repack_stream_cuda(plane, **indices, row0=0, rows_local=0, rate=1,
                                  group_col0=0, group_byte0=0, n_cols=0, n_tiles=1,
                                  chunk_bytes=4, tile_bytes=8, device=plane.device, out=out)
    assert backing.tolist() == [37] * 32


@cuda
def test_wire_dump_checks_packed_fields():
    from tessera.kernel_a4_wire import A4WireUnit, decode_wire_codes

    byte = torch.zeros(16, dtype=torch.uint8, device="cuda")
    index = byte.int()
    codes = torch.full_like(byte, 0x21)
    unit = A4WireUnit(byte, index, index, index, codes, byte, byte, byte, byte,
                      2, 16, 0, 1, "window", 1., {})
    assert decode_wire_codes(unit)[0].tolist() == [[0x11] * 8, [0x22] * 8]
    with pytest.raises(GrammarError, match="codes.*neg"):
        decode_wire_codes(replace(unit, codes=codes._neg_view()))


@cuda
def test_swap_reads_logical_grid_values():
    from tessera.encode import E4M3_NORMAL_BYTES
    from tessera.lut_fused import swap_passes_fused

    targets = torch.full((128,), 3., device="cuda")
    grid = torch.tensor([1., 2., 3.], device="cuda")
    first = E4M3_NORMAL_BYTES[0]
    candidate = torch.tensor([first], device="cuda")
    result = swap_passes_fused(targets, torch.ones_like(targets), grid[:1], candidate,
                               (-grid)._neg_view(), 0, 3, 2)
    assert result is not None
    assert result[0].item() == 3.
    assert result[1].item() == first + 2
