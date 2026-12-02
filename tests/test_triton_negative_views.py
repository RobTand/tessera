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
@pytest.mark.parametrize("one_shot", [False, True])
def test_selected_window_reads_logical_expert_ids(monkeypatch, one_shot):
    from tessera.kernel_window import decode_selected_windows

    zero = torch.zeros(1, dtype=torch.int32, device="cuda")
    group = SimpleNamespace(plane=zero.byte().expand(2, 1, 4).contiguous(),
                            gather=zero.repeat(4), which=zero, shift=zero)
    table = torch.tensor([[3., 3.], [7., 7.]], device="cuda")
    ids = torch.tensor([-1, 0], device="cuda")
    groups = iter([group]) if one_shot else [group]
    monkeypatch.setattr(torch.Tensor, "new_empty", lambda t, shape: t.new_full(shape, float("nan")))
    result = decode_selected_windows(groups, table, ids._neg_view(), 1, 1, 1, 1)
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


@cuda
@pytest.mark.parametrize(("op", "bad_field", "wide"), [
    ("decode_fp8_tile", "code_table", False), ("decode_value_tile", "plane_words", False),
    ("window_gemv", "plane_words", False), ("window_linear", "code_table", False),
    ("window_value_linear", "plane_words", False),
    pytest.param("window_linear", "code_table", True, id="wide-fp8"),
    pytest.param("window_value_linear", "plane_words", True, id="wide-value"),
])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "fullgraph"])
def test_window_dispatch_checks_packed_views(op, bad_field, wide, compiled):
    from tessera import kernel_window as kw

    rows, cols, tokens = (32, 32, 16) if wide else (8, 1, 1)
    unit = kw.prepare_window_values(torch.ones((rows, cols), device="cuda", dtype=torch.uint8),
                                    (1,) * cols, 1, torch.ones(2), torch.ones(rows))
    args = {name: getattr(unit, name) for name in
            ("plane_words", "offsets", "rates", "initial", "rows", "cols", "window_bits", "max_rate")}
    if op in ("decode_fp8_tile", "window_linear"):
        args["code_table"] = torch.full((2,), 0x38, device="cuda", dtype=torch.uint8)
    if op != "decode_fp8_tile":
        args["value_table"] = unit.value_table
    if op.startswith("window_"):
        x = torch.zeros(tokens, cols, device="cuda")
        x[:, 0] = 1
        args.update(x=x, row_scale=unit.row_scale)
    if wide:
        args["gemv_max"] = 0

    public_op = getattr(torch.ops.tessera_window, op)
    if compiled:
        torch.compiler.reset()
        public_op = torch.compile(public_op, fullgraph=True, dynamic=False)
    shape = (rows, cols) if op.startswith("decode_") else (tokens, rows)
    expected = torch.full(shape, 0x38 if op == "decode_fp8_tile" else 1., device="cuda")
    assert torch.equal(public_op(**args), expected)
    for field in ("value_table", "x", "row_scale"):
        if field in args:
            flagged = dict(args, **{field: args[field]._neg_view()})
            # The wide FP8 branch reads the code table. Only its narrow branch uses the value table.
            want = expected if wide and op == "window_linear" and field == "value_table" else -expected
            assert torch.equal(public_op(**flagged), want), field
    for field in ("value_table", "x", "row_scale"):
        if field in args:
            args[field] = (-args[field])._neg_view()
    assert torch.equal(public_op(**args), expected)
    args[bad_field] = args[bad_field]._neg_view()
    with pytest.raises(GrammarError, match=bad_field + ".*neg"):
        public_op(**args)


@cuda
@pytest.mark.parametrize("field", ["perm", "col_starts"])
def test_window_packer_reads_strided_indices(field):
    from tessera.kernel_wire import window_repack_stream_cuda

    plane = torch.tensor([11, 12, 13, 14, 21, 22, 23, 24], device="cuda", dtype=torch.uint8)
    indices = dict(perm=torch.tensor([0, 1], device="cuda"),
                   col_starts=torch.tensor([0, 32], device="cuda"))
    backing = plane.new_zeros(4, dtype=torch.int64)
    backing[::2] = indices[field]
    indices[field] = backing[::2]
    result = window_repack_stream_cuda(plane, **indices, row0=0, rows_local=32, rate=1,
                                       group_col0=0, group_byte0=0, n_cols=2, n_tiles=1,
                                       chunk_bytes=4, tile_bytes=8, device=plane.device)
    assert result.tolist() == [14, 13, 12, 11, 24, 23, 22, 21]


@cuda
def test_select_packer_reads_strided_words():
    from tessera.kernel_wire import pack_span2_select_cuda

    plane = torch.zeros(16, device="cuda", dtype=torch.uint8)
    words = torch.tensor([0, 0, -1, 0, 0, 0, 0, 0], device="cuda")[::2]
    assert words.numel() == plane.nbytes // words.element_size() + 2
    result = pack_span2_select_cuda(plane, words=words, cols=1, groups_per_col=1,
                                    col0=1, col_bits=64, pair0=0, per=3, device=plane.device)
    assert result.tolist() == [0, 255] + [0] * 8


@cuda
def test_select_can_write_a_gap_between_input_bytes():
    from tessera.kernel_wire import pack_span2_select_cuda

    backing = torch.full((48,), 37, device="cuda", dtype=torch.uint8)
    plane = backing[::16]
    plane.fill_(255)
    kwargs = dict(cols=1, groups_per_col=1, col0=0, col_bits=24, pair0=0, per=3, device=plane.device)
    with pytest.raises(GrammarError, match="select overlaps plane"):
        pack_span2_select_cuda(plane, out=backing[7:17], **kwargs)
    assert backing[7:16].tolist() == [37] * 9
    pack_span2_select_cuda(plane, out=backing[1:11], **kwargs)
    assert backing[1:11].tolist() == [0, 255] + [0] * 8
    assert plane.tolist() == [255] * 3


def _a4_unit():
    from tessera.kernel_a4 import A4Unit

    b = torch.ones(4, dtype=torch.uint8)
    return A4Unit(b, b, b, b, b.view(torch.float8_e4m3fn), b.int(), b.repeat(16), b,
                  16, 16, 4, 2, 6, 16, 1.)


def test_a4_stack_checks_each_unit_before_stacking():
    from tessera.kernel_a4 import A4UnitStack

    unit = _a4_unit()
    assert A4UnitStack.stack([unit, unit]).code_nibbles.tolist() == [[1] * 4] * 2
    for field in ("select", "label", "point", "nibbles", "lut_bytes", "label_lut", "code_nibbles"):
        flagged = replace(unit, **{field: getattr(unit, field)._neg_view()})
        with pytest.raises(GrammarError, match=field + ".*neg"):
            A4UnitStack.stack([unit, flagged])


@cuda
def test_direct_fp8_decode_checks_code_bytes():
    from tessera.kernel_window import _decode_impl, prepare_window_values

    unit = prepare_window_values(torch.ones((8, 1), device="cuda", dtype=torch.uint8),
                                 (1,), 1, torch.ones(2), torch.ones(8))
    args = unit.plane_words, unit.offsets, unit.rates, unit.initial
    codes = torch.ones(2, dtype=torch.uint8, device="cuda")
    assert _decode_impl(*args, codes, 8, 1, 1, 1).flatten().tolist() == [1] * 8
    with pytest.raises(GrammarError, match="code_table.*neg"):
        _decode_impl(*args, codes._neg_view(), 8, 1, 1, 1)


def test_a4_preparation_checks_label_lut_before_dtype_conversion():
    from tessera.kernel_a4 import A4Unit

    prepared = vars(_a4_unit()).copy()
    labels = prepared["label_lut"].long()
    assert A4Unit.from_prepared(dict(prepared, label_lut=labels)).label_lut.tolist() == [1] * 4
    with pytest.raises(GrammarError, match="label_lut.*neg"):
        A4Unit.from_prepared(dict(prepared, label_lut=labels._neg_view()))


@cuda
def test_a4_transfer_checks_planes_before_device_copy():
    unit = _a4_unit()
    assert unit.to("cuda").code_nibbles.tolist() == [1] * 4
    with pytest.raises(GrammarError, match="code_nibbles.*neg"):
        replace(unit, code_nibbles=unit.code_nibbles._neg_view()).to("cuda")
