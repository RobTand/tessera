"""The window-body prefill GEMM (``window_gemm``): the direct packed decode
against the state definition, both families, M tails, rate runs, the tile
lookback, the TP row-cut initial state, the prepared bundle and its graph
compatibility.

The oracle uses ``reference_states`` and the raw value or E4M3 byte table.
Every family applies its row scale once to the FP32 accumulator.
The FP8 family also applies the per-token scale from the native quantizer.

The units here are built straight from ``repack_window_body`` (and, for one
rate case the official roster excludes, from the documented tile-word recipe),
so the tests do not depend on the CUDA extension building.
"""

import dataclasses
import inspect
import re
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tessera import kernel_window_gemv as kg    # noqa: E402
from tessera import window_gemm as wg           # noqa: E402
from tessera.errors import GrammarError         # noqa: E402
from tessera.window_geometry import TILE_ROWS   # noqa: E402

import window_pack_reference as wpr             # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the lane is a CUDA kernel")

L = 14


def _body(rows, cols, rates, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    rate = torch.tensor(rates, dtype=torch.int64)
    return (torch.randint(0, 1 << 16, (rows, cols), generator=g) & ((1 << rate) - 1)).to(torch.uint8)


def _make(rows, cols, rates, *, seed=0, device="cuda"):
    body = _body(rows, cols, rates, seed)
    values = (torch.randn(1 << L, generator=torch.Generator().manual_seed(seed + 1))
              * 0.03).bfloat16()
    scale = (torch.rand(rows, generator=torch.Generator().manual_seed(seed + 2)) * 2 + 0.25).to(device)
    rep = kg.repack_window_body(body.to(device), tuple(rates))
    unit = kg.WindowGemvUnit(
        rep=rep, table=values.to(device), scale=scale, window_bits=L,
        plan=kg.default_plan(rows, cols, 1), family="value",
    )
    return unit, body, values


def _make_fp8(rows, cols, rates, *, seed=0):
    unit, body, _ = _make(rows, cols, rates, seed=seed)
    g = torch.Generator().manual_seed(seed + 7)
    codes = torch.randint(0, 256, (1 << L,), generator=g).to(torch.uint8).cuda()
    native = torch.arange(256, dtype=torch.uint8)
    native[0x7F] = 0          # E4M3FN NaN bytes are not weights
    native[0xFF] = 0
    unit = dataclasses.replace(unit, family="e4m3", codes_of_state=codes,
                               native=native.cuda())
    return unit, body, codes, native.cuda()


def _states(body, rates, L, init=None):
    mask = (1 << L) - 1
    rate = torch.tensor(rates, dtype=torch.int64)
    bits = body.to(torch.int64)
    rows, cols = body.shape
    states = torch.empty(rows, cols, dtype=torch.int64)
    state = torch.zeros(cols, dtype=torch.int64) if init is None else init.to(torch.int64).clone()
    for t in range(rows):
        state = ((state << rate) | bits[t]) & mask
        states[t] = state
    return states


def _reference(body, values, rates, scale, x, init=None):
    raw = values.float().cuda()[_states(body, rates, L, init)]
    acc = raw @ x.float().t()                               # fp32 [rows, M]
    return (scale[:, None] * acc).t().bfloat16()            # [M, rows]




def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def _reference_fp8(body, codes, native, rates, scale, x, init=None):
    from tessera.serving.native_ops import native_fp8_quant, require_native_fp8_quant
    require_native_fp8_quant("window_gemm test reference")
    states = _states(body, rates, L, init)
    byte = native[codes[states].long()]                       # [rows, cols] u8
    w = byte.view(torch.float8_e4m3fn).float()
    xq, a = native_fp8_quant(x)                              # [M,K] fp8, [M,1] fp32
    acc = xq.float() @ w.t()                                 # fp32 [M, rows]
    return ((acc * a) * scale[None, :]).bfloat16()


def _tol(ref):
    return 5e-3 + 1e-2 * float(ref.float().abs().max())


def _mixed_rates(cols):
    return tuple(1 if c % 5 == 0 else (2 if c % 3 else 4) for c in range(cols))


@pytest.mark.parametrize("m,blocks,expected,grid", [
    (1, (64, 64, 64), (16, 32, 64), (5, 1)),
    (8, (32, 16, 32), (16, 16, 32), (9, 1)),
    (16, (64, 128, 32), (16, 32, 32), (5, 1)),
    (17, (64, 64, 64), (64, 64, 64), (3, 1)),
    (65, (32, 128, 32), (32, 128, 32), (2, 3)),
])
def test_fallback_launch(m, blocks, expected, grid):
    unit, _, _ = _make(129, 33, (4,) * 33, device="cpu")
    bm, bn, bk = blocks
    prepared = wg.prepare_window_gemm(unit, block_m=bm, block_n=bn, block_k=bk)
    with patch.object(wg._window_gemm_kernel, "run") as launch:
        prepared(torch.zeros(m, 33, dtype=torch.bfloat16))
    launch.assert_called_once()
    meta = launch.call_args.kwargs
    assert (meta["BM"], meta["BN"], meta["BK"]) == expected
    assert meta["grid"] == grid


@pytest.mark.parametrize("field,value", [
    ("block_m", float(wg.MIN_BLOCK * 2)),
    ("block_n", wg.TILE_ROWS * 2),
])
def test_window_gemm_and_grouped_share_block_size_contract(field, value):
    from tessera import window_gemm_grouped as wgg

    unit, _, _ = _make(64, 32, (4,) * 32, device="cpu")
    grouped_args = dict(vars(wgg.prepare_grouped_window_gemm([unit])))
    errors = []
    for call in (
        lambda: wg.prepare_window_gemm(unit, **{field: value}),
        lambda: wgg.prepare_grouped_window_gemm([unit], **{field: value}),
        lambda: wgg.prepare_grouped_window_gemm_from_soa(**(grouped_args | {field: value})),
        lambda: wgg.PreparedGroupedWindowGemm(**(grouped_args | {field: value})),
    ):
        with pytest.raises(GrammarError) as exc_info:
            call()
        errors.append(str(exc_info.value))
    assert len(set(errors)) == 1, f"divergent GrammarError messages: {errors}"


@pytest.mark.parametrize("field,row_idx,col_idx,val_fn,expected", [
    ("runs", 0, 1, lambda c: -1, "column ranges"),
    ("runs", 0, 2, lambda c: c + 1, "column ranges"),
    ("runs", 0, 0, lambda c: 0, "rates"),
    ("runs", 0, 3, lambda c: 1, "word ranges"),
    ("perm", None, 0, lambda c: -1, "entries must lie"),
    ("perm", None, -1, lambda c: c, "entries must lie"),
], ids=["col0-neg", "col-overflow", "rate-zero", "word-overflow", "perm-neg", "perm-oob"])
def test_window_gemm_and_grouped_share_runs_and_perm_contract(field, row_idx, col_idx, val_fn, expected):
    from tessera import window_gemm_grouped as wgg

    cols = 32
    unit, _, _ = _make(64, cols, (4,) * cols, device="cpu")
    grouped = wgg.prepare_grouped_window_gemm([unit])
    grouped_args = dict(vars(grouped))
    assert wg.prepare_window_gemm(unit).cols == cols
    assert wgg.prepare_grouped_window_gemm_from_soa(**grouped_args).cols == cols

    val = val_fn(cols)
    bad_val = getattr(unit.rep, field).clone()
    soa_field = f"{field}_all"
    bad_soa = grouped_args[soa_field].clone()
    if field == "runs":
        bad_val[row_idx, col_idx] = val
        bad_soa[row_idx, col_idx] = val
    else:
        bad_val[col_idx] = val
        bad_soa[0, col_idx] = val

    bad_unit = dataclasses.replace(unit, rep=dataclasses.replace(unit.rep, **{field: bad_val}))
    suffixes = []
    for name, call in (
        (field, lambda: wg.prepare_window_gemm(bad_unit)),
        (field, lambda: wgg.prepare_grouped_window_gemm([bad_unit])),
        (soa_field, lambda: wgg.prepare_grouped_window_gemm_from_soa(**(grouped_args | {soa_field: bad_soa}))),
    ):
        with pytest.raises(GrammarError, match=expected) as exc_info:
            call()
        msg = str(exc_info.value)
        assert msg.startswith(f"{name} "), f"expected message prefixed with {name!r}, got {msg!r}"
        suffixes.append(msg.removeprefix(name))
    assert len(set(suffixes)) == 1, f"divergent GrammarError messages: {suffixes}"


def test_prepare_window_gemm_refuses_short_perm():
    cols = 32
    unit, _, _ = _make(64, cols, (4,) * cols, device="cpu")
    assert wg.prepare_window_gemm(unit).cols == cols
    bad_unit = dataclasses.replace(unit, rep=dataclasses.replace(unit.rep, perm=unit.rep.perm[:-1].clone()))
    with pytest.raises(GrammarError, match=r"perm must have shape"):
        wg.prepare_window_gemm(bad_unit)


def _expected_e4m3_to_fp16_bits(byte: int) -> int:
    """Independent OCP FP8 E4M3FN -> IEEE-754 binary16 bit conversion."""
    sign = (byte >> 7) & 1
    exp = (byte >> 3) & 0xF
    mant = byte & 0x7
    if exp == 0:
        if mant == 0:
            return sign << 15
        lead = mant.bit_length() - 1
        f16_exp = 6 + lead
        f16_mant = (mant - (1 << lead)) << (10 - lead)
        return (sign << 15) | (f16_exp << 10) | f16_mant
    if exp == 0xF and mant == 0x7:
        return 0x7E00
    return (sign << 15) | ((exp + 8) << 10) | (mant << 7)


def test_e4m3_to_fp16_table_exact_across_all_256_bytes():
    table = wg.e4m3_to_fp16_table()
    assert table.shape == (256,)
    assert table.dtype == torch.float16
    assert table.device.type == "cpu"
    assert table.is_contiguous()

    bits = table.view(torch.uint16).tolist()
    ref_fp64 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).double()
    for b in range(256):
        if b in (0x7F, 0xFF):
            assert torch.isnan(table[b]), f"byte {b:#04x} must decode to NaN"
            assert (bits[b] & 0x7C00) == 0x7C00 and (bits[b] & 0x03FF) != 0
        else:
            expected = _expected_e4m3_to_fp16_bits(b)
            assert bits[b] == expected, f"byte {b:#04x}: got {bits[b]:#06x}, expected {expected:#06x}"
            assert float(table[b].double()) == float(ref_fp64[b])
    assert bits[0x00] == 0x0000 and bits[0x80] == 0x8000
    assert float(table[0x01]) == 2.0 ** -9 and float(table[0x81]) == -(2.0 ** -9)
    assert float(table[0x7E]) == 448.0 and float(table[0xFE]) == -448.0

    # Public builder returns a fresh tensor; mutating it must not poison future calls.
    table[0] = 1.0
    fresh = wg.e4m3_to_fp16_table()
    assert fresh.view(torch.uint16)[0].item() == 0x0000


def test_e4m3_fp16_lut_public_accessor_caches_per_device(monkeypatch):
    assert "e4m3_fp16_lut" in wg.__all__
    monkeypatch.setattr(wg, "_E4M3_FP16_LUT_CACHE", {})

    lut_str = wg.e4m3_fp16_lut("cpu")
    lut_dev = wg.e4m3_fp16_lut(torch.device("cpu"))
    assert lut_str is lut_dev
    assert lut_str.dtype == torch.float16 and lut_str.shape == (256,)

    built = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(
        wg,
        "e4m3_to_fp16_table",
        lambda dev=None: (built.append(dev), torch.empty(256, dtype=torch.float16))[1],
    )
    cuda_default = wg.e4m3_fp16_lut("cuda")
    cuda_explicit = wg.e4m3_fp16_lut(torch.device("cuda", 1))
    assert cuda_default is cuda_explicit
    assert built == [torch.device("cuda", 1)]


def test_uses_fp16_e4m3_operands_dispatch(monkeypatch):
    from tessera.serving import backend as serving_backend

    def _forbidden_cap(*_args, **_kwargs):
        raise AssertionError("get_device_capability must not be queried on non-CUDA or HIP")

    monkeypatch.setattr(torch.cuda, "get_device_capability", _forbidden_cap)
    for dev in (None, "cpu", torch.device("cpu"), torch.device("meta")):
        assert wg.uses_fp16_e4m3_operands(dev) is False

    monkeypatch.setattr(serving_backend, "backend", lambda _t=None: "hip")
    assert wg.uses_fp16_e4m3_operands(torch.device("cuda", 0)) is False

    seen = []
    monkeypatch.setattr(serving_backend, "backend", lambda _t=None: "cuda")
    for cap, expected in (
        ((7, 5), True),
        ((8, 0), True),
        ((8, 6), True),
        ((8, 7), True),
        ((8, 9), False),
        ((9, 0), False),
        ((10, 0), False),
        ((12, 0), False),
        ((12, 1), False),
    ):
        seen.clear()
        monkeypatch.setattr(
            torch.cuda,
            "get_device_capability",
            lambda dev=None, _cap=cap: (seen.append(dev), _cap)[1],
        )
        assert wg.uses_fp16_e4m3_operands("cuda:1") is expected, cap
        assert seen == [torch.device("cuda", 1)]


def test_window_gemm_e4m3_launch_dispatch_fp16_vs_native(monkeypatch):
    monkeypatch.setattr(wg, "_E4M3_FP16_LUT_CACHE", {})
    unit, _, _ = _make(64, 32, (4,) * 32, device="cpu")
    codes = (torch.arange(1 << L, dtype=torch.int64) & 0xFF).to(torch.uint8)
    native = torch.arange(256, dtype=torch.uint8)
    native[0x7F] = 0
    native[0xFF] = 0
    e4m3_unit = dataclasses.replace(unit, family="e4m3", codes_of_state=codes, native=native)
    prepared = wg.prepare_window_gemm(e4m3_unit, quantizer=None)
    raw_x = (torch.arange(16 * 32, dtype=torch.int64) % 254).to(torch.uint8).reshape(16, 32)
    xq = raw_x.view(torch.float8_e4m3fn)
    a_scale = torch.ones(16, dtype=torch.float32)
    params = list(inspect.signature(wg._window_gemm_kernel.fn).parameters)

    monkeypatch.setattr(wg, "uses_fp16_e4m3_operands", lambda _dev: True)
    with patch.object(wg._window_gemm_kernel, "run") as launch:
        prepared(xq, a_scale=a_scale)
    launch.assert_called_once()
    bound = dict(zip(params, launch.call_args.args))
    meta = launch.call_args.kwargs
    assert meta["FP8"] is True and meta["FP8_AS_F16"] is True
    assert not any(
        isinstance(a, torch.Tensor) and a.dtype == torch.float8_e4m3fn
        for a in launch.call_args.args
    )
    assert bound["x_ptr"].dtype == torch.uint8
    assert torch.equal(bound["x_ptr"], raw_x.index_select(1, prepared.perm.long()))
    assert bound["e4m3_lut_ptr"].dtype == torch.float16
    assert bound["e4m3_lut_ptr"].shape == (256,)
    assert torch.equal(
        bound["e4m3_lut_ptr"].view(torch.uint16),
        wg.e4m3_to_fp16_table().view(torch.uint16),
    )
    assert bound["e4m3_lut_ptr"] is wg.e4m3_fp16_lut(prepared.device)

    monkeypatch.setattr(wg, "uses_fp16_e4m3_operands", lambda _dev: False)
    with patch.object(wg._window_gemm_kernel, "run") as launch:
        prepared(xq, a_scale=a_scale)
    launch.assert_called_once()
    bound = dict(zip(params, launch.call_args.args))
    meta = launch.call_args.kwargs
    assert meta["FP8"] is True and meta["FP8_AS_F16"] is False
    assert bound["x_ptr"].dtype == torch.float8_e4m3fn
    assert bound["e4m3_lut_ptr"] is prepared.scale

    val_prepared = wg.prepare_window_gemm(unit)
    monkeypatch.setattr(
        wg, "uses_fp16_e4m3_operands", lambda _dev: (_ for _ in ()).throw(AssertionError("value family"))
    )
    with patch.object(wg._window_gemm_kernel, "run") as launch:
        val_prepared(torch.zeros(16, 32, dtype=torch.bfloat16))
    meta = launch.call_args.kwargs
    assert meta["FP8"] is False and meta["FP8_AS_F16"] is False


@pytest.mark.parametrize("operand", ["x", "table", "a_scale"])
def test_dense_refuses_overlapping_out(operand):
    unit = _make(16, 16, (4,) * 16, device="cpu")[0]
    prepared = wg.prepare_window_gemm(unit)
    x = torch.ones(1, 16, dtype=torch.bfloat16)
    scale = None
    if operand == "a_scale":
        prepared = dataclasses.replace(prepared, family="e4m3")
        x = x.to(torch.float8_e4m3fn)
        scale = torch.ones(1)
    plane = {"x": x, "table": prepared.table, "a_scale": scale}[operand]
    backing = torch.ones(plane.nbytes + 32, dtype=torch.uint8)
    view = backing[4:4 + plane.nbytes].view(plane.dtype).view_as(plane).copy_(plane)
    if operand == "table":
        prepared = dataclasses.replace(prepared, table=view)
    elif operand == "x":
        x = view
    else:
        scale = view
    out = backing[:32].view(torch.bfloat16).reshape(1, 16)
    before = backing.clone()
    with patch.object(wg._window_gemm_kernel, "run") as launch:
        with pytest.raises(GrammarError, match=f"out overlaps {operand}"):
            prepared(x, a_scale=scale, out=out)
    launch.assert_not_called()
    assert torch.equal(backing, before)


@pytest.mark.parametrize("mode", ["dense", "preserve", "reduce", "route_input"])
def test_window_row_products_fit_int64(mode):
    """Check the compiled products for row 32768 at stride 65536."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from tessera import window_gemm_grouped as wgg

    const = dict(L=L, TILE=wg.TILE_ROWS, BM=16, BN=16, BK=16, FP8=False, FP8_AS_F16=False)
    if mode == "dense":
        kernel = wg._window_gemm_kernel
        types = "*i32 *bf16 *u8 *u8 *bf16 *bf16 *fp32 *fp32 *i32 *i32"
        const.update(HAS_INIT=False)
    else:
        kernel = wgg._grouped_window_gemm_kernel
        out_type = "*bf16" if mode == "preserve" else "*fp32"
        types = (f"*i32 *bf16 *u8 *u8 *bf16 {out_type} *fp32 *fp32 *fp32 *i32 *i32 "
                 "*i32 *i32 *i32 *i64 *i32 *i32 *i64 *i32")
        const.update(PRESERVE=mode == "preserve", ROUTE_INPUT=mode == "route_input",
                     MUL_WEIGHT=True, ROUND_ROUTES=False)
    signature = dict(zip(kernel.arg_names, types.split()))
    signature.update({k: "i32" for k in kernel.arg_names if k not in signature})
    signature.update(e4m3_lut_ptr="*fp16", **dict.fromkeys(const, "constexpr"))
    # Keep rows and cols as independent int32 arguments, as in the live launch.
    target = None if torch.cuda.is_available() else GPUTarget("cuda", 120, 32)
    ir = triton.compile(ASTSource(kernel, signature, const), target=target).asm["ttir"]
    header = ir.split("tt.func public", 1)[1].splitlines()[0]
    args = re.findall(r"(%[\w.-]+): ", header)
    widths = {}
    for stride in ("rows", "cols"):
        values = {args[kernel.arg_names.index(stride)]}
        products = []
        for line in ir.splitlines():
            op = re.search(r"(%[\w.]+) = ([\w.]+) (.*?) : (\S+)", line)
            if op and values.intersection(re.findall(r"%[\w.]+", op[3])):
                if op[2] in {"tt.splat", "arith.extsi", "arith.extui", "tt.broadcast"}:
                    values.add(op[1])
                elif op[2] == "arith.muli":
                    products.append(op[4])
        widths[stride] = products
    assert all(ts and all(t.rstrip(">").endswith("i64") for t in ts) for ts in widths.values()), (
        f"{mode} stride products at 2^31: {widths}")


@cuda
@pytest.mark.parametrize("rows,cols", [(12288, 4096), (4096, 16384), (2048, 4096), (517, 67)])
@pytest.mark.parametrize("family", ["value", "e4m3"])
@pytest.mark.parametrize("m", [1, 8, 16])
def test_fallback_bitwise_parity(rows, cols, family, m):
    tail = rows == 517
    rates = _mixed_rates(cols) if tail else (4,) * cols
    make = _make if family == "value" else _make_fp8
    unit = make(rows, cols, rates, seed=37)[0]
    g = torch.Generator().manual_seed(m)
    init = torch.randint(1 << L, (cols,), generator=g, dtype=torch.int32) if tail else None
    prepared = wg.prepare_window_gemm(unit, initial_state=init, quantizer=None)
    x = torch.randn(m, cols, generator=g).bfloat16().cuda()
    a = None
    if family == "e4m3":
        x = x.to(torch.float8_e4m3fn)
        a = torch.rand(m, generator=g).cuda()
    actual = prepared(x, a_scale=a)

    # Replay the previous launch with the same M, operands and epilogue.
    run = wg._window_gemm_kernel.run

    def previous_launch(*args, grid, BM, BN, **kwargs):
        assert (BM, BN) == (16, 32)
        assert grid == ((rows + 31) // 32, 1)
        return run(*args, grid=((rows + 63) // 64, 1), BM=64, BN=64, **kwargs)

    with patch.object(wg._window_gemm_kernel, "run", previous_launch):
        previous = prepared(x, a_scale=a)
    actual_bits, previous_bits = actual.view(torch.int16), previous.view(torch.int16)
    assert torch.equal(actual_bits, previous_bits), f"{(actual_bits != previous_bits).sum().item()} mismatched elements"


# --- BF16 (value family) -------------------------------------------------------


@cuda
def test_window_gemm_matches_the_state_definition_m128():
    rows, cols = 1024, 256
    rates = _mixed_rates(cols)
    unit, body, values = _make(rows, cols, rates, seed=3)
    x = torch.randn(128, cols, device="cuda").bfloat16()
    y = wg.window_gemm(unit, x, block_m=64, block_n=64, block_k=64)
    assert y.shape == (128, rows) and y.dtype == torch.bfloat16
    ref = _reference(body, values, rates, unit.scale, x)
    assert float((y.float() - ref.float()).abs().max()) < _tol(ref)


@cuda
def test_window_gemm_m32_crosses_the_tile_lookback():
    """rows 768: the second tile's N blocks start at local row 0, where the
    window crosses the previous tile -- the lookback the CUDA lane 0 performs."""
    rows, cols = 768, 192
    rates = tuple(2 if c % 4 == 0 else 4 for c in range(cols))
    unit, body, values = _make(rows, cols, rates, seed=7)
    x = torch.randn(32, cols, device="cuda").bfloat16()
    y = wg.window_gemm(unit, x, block_m=32, block_n=64, block_k=64)
    ref = _reference(body, values, rates, unit.scale, x)
    diff = (y.float() - ref.float()).abs()
    assert float(diff.max()) < _tol(ref)
    assert float(diff[:, 8 * 64:].max()) < _tol(ref)     # the cross-tile blocks


@cuda
def test_window_gemm_m_tails_are_masked_not_refused():
    """M = 0, 1, 8, 9, 15, 17: tails are masked, no multiple-of-16 rule."""
    rows, cols = 768, 192
    rates = tuple(2 if c % 4 == 0 else 4 for c in range(cols))
    unit, body, values = _make(rows, cols, rates, seed=17)
    for m in (1, 8, 9, 15, 17):
        x = torch.randn(m, cols, device="cuda").bfloat16()
        y = wg.window_gemm(unit, x, block_m=16 if m <= 16 else 32,
                           block_n=64, block_k=64)
        assert y.shape == (m, rows)
        ref = _reference(body, values, rates, unit.scale, x)
        assert float((y.float() - ref.float()).abs().max()) < _tol(ref), f"M={m}"
    empty = torch.randn(0, cols, device="cuda").bfloat16()
    y = wg.window_gemm(unit, empty, block_m=16, block_n=64, block_k=64)
    assert y.shape == (0, rows)


@cuda
def test_window_gemm_tp_row_cut_consumes_initial_state():
    """A row cut's history seeds the windows from local row 0 on: the same
    body with the parent's state before row 0 must decode as the seeded
    definition, not as a zero start."""
    rows, cols = 768, 192
    rates = tuple(4 if c % 3 else 2 for c in range(cols))
    unit, body, values = _make(rows, cols, rates, seed=23)
    init = torch.randint(0, 1 << L, (cols,), generator=torch.Generator().manual_seed(99),
                         dtype=torch.int32)
    x = torch.randn(32, cols, device="cuda").bfloat16()
    y = wg.window_gemm(unit, x, initial_state=init, block_m=32, block_n=64, block_k=64)
    ref = _reference(body, values, rates, unit.scale, x, init=init)
    assert float((y.float() - ref.float()).abs().max()) < _tol(ref)
    # and the same unit through the bundle's own field
    unit.rep.initial_state = init
    y2 = wg.window_gemm(unit, x, block_m=32, block_n=64, block_k=64)
    assert torch.equal(y2, y)
    # a zero start is NOT this answer
    zero = wg.window_gemm(unit, x, initial_state=torch.zeros(cols, dtype=torch.int32),
                          block_m=32, block_n=64, block_k=64)
    assert not torch.equal(zero, y)


@cuda
def test_window_gemm_one_hot_is_exact_at_every_position():
    rows, cols = 1024, 256
    rates = _mixed_rates(cols)
    unit, body, values = _make(rows, cols, rates, seed=11)
    raw = values.float().cuda()[_states(body, rates, L)]
    for j in (0, cols // 2, cols - 1):
        onehot = torch.zeros(32, cols, device="cuda", dtype=torch.bfloat16)
        onehot[:, j] = 1
        y = wg.window_gemm(unit, onehot, block_m=32, block_n=64, block_k=64)
        ref = (raw[:, j] * unit.scale).bfloat16()
        assert torch.equal(y, ref.unsqueeze(0).expand(32, rows).contiguous()), f"column {j}"


@cuda
def test_window_gemm_mixed_rate_columns_use_their_own_activations():
    """Regression: a later rate run must read its own x columns and its own
    history, not the first run's (the run-relative index was passed to both)."""
    rows, cols = 600, 32
    rates = tuple(1 if c % 5 == 0 else (2 if c % 3 else 4) for c in range(cols))
    body = _body(rows, cols, rates, seed=41)
    rep = kg.repack_window_body(body.cuda(), rates)
    values = (torch.arange(1 << L) & 127).to(torch.bfloat16).cuda()
    unit = kg.WindowGemvUnit(rep=rep, table=values, scale=torch.ones(rows, device="cuda"),
                             window_bits=L, plan=kg.default_plan(rows, cols, 1), family="value")
    x = torch.eye(cols, device="cuda").bfloat16()
    y = wg.window_gemm(unit, x, block_m=16, block_n=64, block_k=64)
    assert torch.equal(y.long().t(), (_states(body, rates, L) & 127).cuda())


# --- FP8 (e4m3 family) ---------------------------------------------------------


# --- BF16 epilogue arithmetic -------------------------------------------------





@cuda
def test_dense_is_bit_identical_to_a_one_expert_grouped_stack():
    """Dense and grouped projections must keep the same product and scale order."""
    from tessera import window_gemm_grouped as wgg

    rows, cols = 768, 192
    unit, _body_, _values = _make(rows, cols, _mixed_rates(cols), seed=71)
    dense = wg.prepare_window_gemm(unit, block_m=64, block_n=64, block_k=64)
    grouped = wgg.prepare_grouped_window_gemm([unit], block_m=64, block_n=64, block_k=64)
    t = 48
    x = torch.randn(t, cols, device="cuda").bfloat16()
    ids = torch.zeros(t, 1, dtype=torch.int32, device="cuda")
    rw = torch.ones(t, 1, device="cuda")
    route = grouped(x, ids, rw, preserve=True)
    assert torch.equal(route.reshape(t, rows), dense(x))




@cuda
def test_window_gemm_fp8_matches_scaled_reference_m128():
    rows, cols = 1024, 256
    rates = _mixed_rates(cols)
    unit, body, codes, native = _make_fp8(rows, cols, rates, seed=3)
    x = torch.randn(128, cols, device="cuda").bfloat16()
    y = wg.window_gemm(unit, x, block_m=64, block_n=64, block_k=64)
    assert y.shape == (128, rows) and y.dtype == torch.bfloat16
    ref = _reference_fp8(body, codes, native, rates, unit.scale, x)
    assert float((y.float() - ref.float()).abs().max()) < _tol(ref)


@cuda
def test_window_gemm_fp8_m_tails_and_rates():
    rows, cols = 768, 192
    rates = tuple(1 if c % 7 == 0 else (2 if c % 4 else 4) for c in range(cols))
    unit, body, codes, native = _make_fp8(rows, cols, rates, seed=19)
    for m in (0, 1, 8, 9, 15, 16, 17, 32):
        x = torch.randn(m, cols, device="cuda").bfloat16()
        y = wg.window_gemm(unit, x, block_m=16 if m <= 16 else 32,
                           block_n=64, block_k=64)
        assert y.shape == (m, rows)
        if m == 0:
            continue
        ref = _reference_fp8(body, codes, native, rates, unit.scale, x)
        assert float((y.float() - ref.float()).abs().max()) < _tol(ref), f"M={m}"


@cuda
def test_window_gemm_fp8_tp_row_cut_initial_state():
    rows, cols = 768, 192
    rates = tuple(4 if c % 3 else 2 for c in range(cols))
    unit, body, codes, native = _make_fp8(rows, cols, rates, seed=29)
    init = torch.randint(0, 1 << L, (cols,), generator=torch.Generator().manual_seed(7),
                         dtype=torch.int32)
    x = torch.randn(32, cols, device="cuda").bfloat16()
    y = wg.window_gemm(unit, x, initial_state=init, block_m=32, block_n=64, block_k=64)
    ref = _reference_fp8(body, codes, native, rates, unit.scale, x, init=init)
    assert float((y.float() - ref.float()).abs().max()) < _tol(ref)


@cuda
def test_prepared_fp8_accepts_prequantized_activations():
    """The same answer from the already-quantized operands: the contract is
    the quantizer's, and a bare fp8 tensor without its scale is refused."""
    from tessera.serving.native_ops import native_fp8_quant
    rows, cols = 768, 192
    unit, body, codes, native = _make_fp8(rows, cols, (4,) * cols, seed=31)
    prepared = wg.prepare_window_gemm(unit, block_m=32, block_n=64, block_k=64)
    x = torch.randn(32, cols, device="cuda").bfloat16()
    y = prepared(x)
    xq, a = native_fp8_quant(x)
    y2 = prepared(xq, a_scale=a)
    assert torch.equal(y, y2)
    xq_perm = xq.index_select(1, unit.rep.perm.long()).contiguous()
    with pytest.raises(GrammarError, match="activation scale"):
        prepared(xq_perm, a_scale=None)
    compute_only = wg.prepare_window_gemm(unit, block_m=32, block_n=64, block_k=64,
                                          quantizer=None)
    assert torch.equal(compute_only(xq, a_scale=a), y)
    with pytest.raises(GrammarError, match="without a quantizer"):
        compute_only(x)


@cuda
@pytest.mark.parametrize("force_fp16", [False, True], ids=["default", "forced-fp16"])
@pytest.mark.parametrize("include_nan", [False, True])
def test_window_gemm_fp8_all_256_bytes_exact_parity(monkeypatch, force_fp16, include_nan):
    """Exercise all 256 E4M3FN byte patterns (+/-0, 14 subnormals, normals up
    to +-448, and 0x7F/0xFF NaNs) as both weights and activations in both the
    default path and forced FP16-operand mode (including M <= MIN_BLOCK and
    CUDA graph capture on both PreparedWindowGemm and a per-call rebuilt
    PreparedWindowGemm mirroring tessera::window_gemm_dense)."""
    if force_fp16:
        monkeypatch.setattr(wg, "uses_fp16_e4m3_operands", lambda _dev: True)
    rows, cols = 256, 67
    rates = tuple(1 if c % 5 == 0 else (2 if c % 3 else 4) for c in range(cols))
    body = _body(rows, cols, rates, seed=1922)
    rep = kg.repack_window_body(body.cuda(), rates)
    scale = (torch.rand(rows, generator=torch.Generator().manual_seed(1923)) * 1.5 + 0.25).cuda()
    states = _states(body, rates, L)
    # Cover every code 0..255 across the decoded states.
    codes = (torch.arange(1 << L, dtype=torch.int64) & 0xFF).to(torch.uint8).cuda()
    native = torch.arange(256, dtype=torch.uint8)
    if not include_nan:
        native[0x7F] = 0x7E
        native[0xFF] = 0xFE
    native_cuda = native.cuda()
    decoded_bytes = native[codes.cpu()[states].long()]
    if include_nan:
        assert int((decoded_bytes == 0x7F).sum()) > 0 and int((decoded_bytes == 0xFF).sum()) > 0
    else:
        assert int(decoded_bytes.unique().numel()) == 254

    unit = kg.WindowGemvUnit(
        rep=rep, table=torch.zeros(0, dtype=torch.bfloat16, device="cuda"),
        scale=scale, window_bits=L, plan=kg.default_plan(rows, cols, 1),
        family="e4m3", codes_of_state=codes, native=native_cuda,
    )
    prepared = wg.prepare_window_gemm(unit, block_m=32, block_n=64, block_k=64, quantizer=None)

    # 1) One-hot activation rows select every weight column cleanly (exact single product).
    x_onehot = torch.eye(cols, dtype=torch.float16, device="cuda").to(torch.float8_e4m3fn)
    a_one = torch.ones(cols, dtype=torch.float32, device="cuda")
    y_w = prepared(x_onehot, a_scale=a_one)
    w64 = decoded_bytes.view(torch.float8_e4m3fn).double().cuda()
    ref_w = (((x_onehot.double() @ w64.t()).float() * a_one[:, None]) * scale[None, :]).bfloat16()
    torch.testing.assert_close(y_w, ref_w, rtol=0, atol=0, equal_nan=True)

    # 2) Small M <= MIN_BLOCK (16) launch geometry (BM=16, BN<=32) and CUDA graph capture
    #    both on the prepared bundle and on a validation-free PreparedWindowGemm rebuilt
    #    inside the capture (mirroring tessera::window_gemm_dense).
    if not include_nan:
        x_small = x_onehot[:7]
        a_small = a_one[:7]
        y_small = prepared(x_small, a_scale=a_small)
        torch.testing.assert_close(y_small, ref_w[:7], rtol=0, atol=0)
        def _rebuilt_call(out_buf):
            rebuilt = wg.PreparedWindowGemm(
                words=prepared.words, table=prepared.table, codes=prepared.codes,
                native=prepared.native, scale=prepared.scale, runs=prepared.runs,
                init_perm=prepared.init_perm, perm=prepared.perm,
                tile_words=prepared.tile_words, total_words=prepared.total_words,
                rows=prepared.rows, cols=prepared.cols, window_bits=prepared.window_bits,
                family=prepared.family, has_init=prepared.has_init,
                block_m=prepared.block_m, block_n=prepared.block_n, block_k=prepared.block_k,
                quantizer="native",
            )
            return rebuilt(x_small, a_scale=a_small, out=out_buf)
        out_g = torch.empty_like(y_small)
        out_rebuilt_g = torch.empty_like(y_small)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                prepared(x_small, a_scale=a_small, out=out_g)
                _rebuilt_call(out_rebuilt_g)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prepared(x_small, a_scale=a_small, out=out_g)
            _rebuilt_call(out_rebuilt_g)
        graph.replay()
        assert torch.equal(out_g, y_small)
        assert torch.equal(out_rebuilt_g, y_small)

    # 3) All 256 activation byte patterns in column 0, paired with unit-weight row 0
    #    (and finite/NaN activations across the full 256-row batch).
    unit_eye = dataclasses.replace(
        unit,
        codes_of_state=torch.zeros(1 << L, dtype=torch.uint8, device="cuda"),
        native=torch.full((256,), int(torch.tensor(1.0, dtype=torch.float8_e4m3fn).view(torch.uint8).item()),
                          dtype=torch.uint8, device="cuda"),
    )
    prep_eye = wg.prepare_window_gemm(unit_eye, block_m=32, block_n=64, block_k=64, quantizer=None)
    act_bytes = torch.zeros((256, cols), dtype=torch.uint8, device="cuda")
    act_col = torch.arange(256, dtype=torch.uint8, device="cuda")
    if not include_nan:
        act_col[0x7F] = 0x7E
        act_col[0xFF] = 0xFE
    act_bytes[:, 0] = act_col
    xq_all = act_bytes.view(torch.float8_e4m3fn)
    a_256 = (torch.rand(256, generator=torch.Generator().manual_seed(1924)) + 0.5).cuda()
    y_a = prep_eye(xq_all, a_scale=a_256)
    ref_a = ((xq_all.float()[:, 0:1] * a_256[:, None]) * scale[None, :]).bfloat16()
    torch.testing.assert_close(y_a, ref_a, rtol=0, atol=0, equal_nan=True)


# --- prepared bundle: constants, graph capture, boundaries --------------------


@cuda
def test_prepared_call_reuses_constants_and_captures_in_a_graph():
    """The hot call must not rebuild the constant bundle, and must be
    capturable: no tensor-content validation, no host sync in the call."""
    rows, cols = 768, 192
    rates = tuple(2 if c % 4 == 0 else 4 for c in range(cols))
    unit, _, _ = _make(rows, cols, rates, seed=43)
    prepared = wg.prepare_window_gemm(unit, block_m=32, block_n=64, block_k=64)
    before = (prepared.table.data_ptr(), prepared.scale.data_ptr(),
              prepared.words.data_ptr(), prepared.init_perm.data_ptr(),
              prepared.runs.data_ptr())
    x = torch.randn(32, cols, device="cuda").bfloat16()
    y = prepared(x)
    after = (prepared.table.data_ptr(), prepared.scale.data_ptr(),
             prepared.words.data_ptr(), prepared.init_perm.data_ptr(),
             prepared.runs.data_ptr())
    assert before == after, "the constants were rebuilt across calls"

    graph = torch.cuda.CUDAGraph()
    out = torch.empty_like(y)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            prepared(x)
    torch.cuda.current_stream().wait_stream(side)
    with torch.cuda.graph(graph):
        prepared(x, out=out)
    graph.replay()
    assert torch.equal(out, y)


@cuda
def test_prepared_fp8_prequantized_call_captures_in_a_graph():
    from tessera.serving.native_ops import native_fp8_quant
    rows, cols = 768, 192
    unit, _, _, _ = _make_fp8(rows, cols, (4,) * cols, seed=47)
    prepared = wg.prepare_window_gemm(unit, block_m=32, block_n=64, block_k=64)
    x = torch.randn(32, cols, device="cuda").bfloat16()
    xq, a = native_fp8_quant(x)
    xq = xq.index_select(1, unit.rep.perm.long()).contiguous()
    y = prepared(xq, a_scale=a)
    graph = torch.cuda.CUDAGraph()
    out = torch.empty_like(y)
    with torch.cuda.graph(graph):
        prepared(xq, a_scale=a, out=out)
    graph.replay()
    assert torch.equal(out, y)


@cuda
def test_prepare_refusals_are_at_the_boundary():
    rows, cols = 512, 128
    unit, _, _ = _make(rows, cols, (4,) * cols, seed=13)
    x = torch.randn(16, cols, device="cuda").bfloat16()

    with pytest.raises(GrammarError, match="power of two"):
        wg.prepare_window_gemm(unit, block_n=48)
    with pytest.raises(GrammarError, match="divide"):
        wg.prepare_window_gemm(unit, block_n=1024)
    with pytest.raises(GrammarError, match="window states"):
        wg.prepare_window_gemm(unit, initial_state=torch.full((cols,), 1 << L, dtype=torch.int32))
    with pytest.raises(GrammarError, match="initial_state has"):
        wg.prepare_window_gemm(unit, initial_state=torch.zeros(cols - 1, dtype=torch.int32))
    lossy = dataclasses.replace(unit, table=torch.rand(1 << L, device="cuda"))
    with pytest.raises(GrammarError, match="bf16"):
        wg.prepare_window_gemm(lossy)

    prepared = wg.prepare_window_gemm(unit, block_m=16)
    with pytest.raises(GrammarError, match="bf16"):
        prepared(torch.randn(32, cols, device="cuda"))
    with pytest.raises(GrammarError, match="tensor on"):
        prepared(torch.randn(32, cols + 16, device="cuda").bfloat16())
    e4m3 = dataclasses.replace(
        unit, family="e4m3",
        codes_of_state=torch.zeros(1 << L, dtype=torch.uint8, device="cuda"),
        native=torch.zeros(256, dtype=torch.uint8, device="cuda"))
    with pytest.raises(GrammarError, match="activation scale"):
        wg.prepare_window_gemm(e4m3)(torch.zeros(32, cols, device="cuda").to(torch.float8_e4m3fn))


@cuda
def test_prepared_refuses_noncontiguous_out_and_scale():
    """The hot path assumes contiguous operands; a strided out or activation
    scale is refused at the API boundary, not misaddressed."""
    rows, cols = 512, 128
    unit, _, _ = _make(rows, cols, (4,) * cols, seed=57)
    prepared = wg.prepare_window_gemm(unit, block_m=16)
    x = torch.randn(16, cols, device="cuda").bfloat16()
    wide = torch.empty(16, rows * 2, dtype=torch.bfloat16, device="cuda")[:, ::2]
    assert not wide.is_contiguous()
    with pytest.raises(GrammarError, match="contiguous"):
        prepared(x, out=wide)

    e4m3 = dataclasses.replace(
        unit, family="e4m3",
        codes_of_state=torch.zeros(1 << L, dtype=torch.uint8, device="cuda"),
        native=torch.zeros(256, dtype=torch.uint8, device="cuda"))
    p8 = wg.prepare_window_gemm(e4m3, block_m=16)
    xq = torch.zeros(16, cols, device="cuda").to(torch.float8_e4m3fn)
    a_wide = torch.rand(16 * 2, device="cuda")[::2]
    assert not a_wide.is_contiguous()
    with pytest.raises(GrammarError, match="contiguous"):
        p8(xq, a_scale=a_wide)


@cuda
def test_prepare_freezes_strided_constants_contiguously():
    """The constants may arrive as strided views (they do not normally, but
    the API does not say so); preparation freezes contiguous copies and the
    result is bit-identical to the contiguous unit's."""
    rows, cols = 768, 192
    unit, _, _ = _make(rows, cols, (4,) * cols, seed=59)
    wide_scale = torch.empty(rows * 2, device="cuda")
    wide_scale[::2] = unit.scale
    wide_scale[1::2] = 0.0
    strided_scale = wide_scale[::2]
    assert not strided_scale.is_contiguous()
    wide_words = torch.empty(unit.rep.words.numel() * 2, dtype=torch.int32, device="cuda")
    wide_words[::2] = unit.rep.words
    wide_words[1::2] = 0
    strided_words = wide_words[::2]
    assert not strided_words.is_contiguous()
    rep = dataclasses.replace(unit.rep, words=strided_words)
    unit2 = dataclasses.replace(unit, rep=rep, scale=strided_scale)

    prepared = wg.prepare_window_gemm(unit2, block_m=32, block_n=64, block_k=64)
    assert prepared.words.is_contiguous() and prepared.scale.is_contiguous()
    x = torch.randn(32, cols, device="cuda").bfloat16()
    ref = wg.window_gemm(unit, x, block_m=32, block_n=64, block_k=64)
    assert torch.equal(prepared(x), ref)


# --- rate roster boundary ------------------------------------------------------


@cuda
def test_window_gemm_decodes_every_rate_through_the_bitstream_layout():
    """The layout is bit-exact for every rate 1..8 (512*R bits is always whole
    words); only the legacy ``repack_window_body`` byte step is restricted.
    The independent bitstream packer agrees with it wherever it can run, and
    the kernel decodes every rate exactly against the definition."""
    body = _body(600, 32, (4,) * 32, seed=53)
    values = (torch.arange(1 << L) & 127).to(torch.bfloat16).cuda()
    x = torch.eye(32, device="cuda").bfloat16()

    official = kg.repack_window_body(body.cuda(), (4,) * 32)
    reference4 = wpr.pack_bitstream(body, (4,) * 32)
    assert torch.equal(reference4.words, official.words.cpu())
    assert torch.equal(reference4.runs, official.runs.cpu())
    assert torch.equal(reference4.perm, official.perm.cpu())

    for bad in (3, 5, 6, 7):
        # the LEGACY implementation cannot pack these (its 8//rate byte step);
        # the layout itself is fine, so the test packs them independently
        with pytest.raises(GrammarError, match="no lane"):
            kg.repack_window_body(body.cuda(), (bad,) * 32)
    for rate in range(1, 9):
        rates = (rate,) * 32
        body_r = _body(600, 32, rates, seed=53)
        rep = wpr.pack_bitstream(body_r, rates)
        rep = dataclasses.replace(rep, runs=rep.runs.cuda(), words=rep.words.cuda(),
                                  perm=rep.perm.cuda())
        unit = kg.WindowGemvUnit(rep=rep, table=values, scale=torch.ones(600, device="cuda"),
                                 window_bits=L, plan=kg.default_plan(600, 32, 1),
                                 family="value")
        y = wg.window_gemm(unit, x, block_m=16, block_n=64, block_k=64)
        assert torch.equal(y.long().t(), (_states(body_r, rates, L) & 127).cuda()), f"rate {rate}"


@pytest.mark.parametrize("field", ["table", "out", "x"])
@pytest.mark.parametrize("m", [0, 1])
def test_dense_negative_view(field, m):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    unit, _, _ = _make(16, 16, (4,) * 16, device=device)
    p = wg.prepare_window_gemm(unit)
    x = torch.ones(m, p.cols, dtype=torch.bfloat16, device=device)
    out = torch.ones(m, p.rows, dtype=torch.bfloat16, device=device)
    if field == "table":
        p = dataclasses.replace(p, table=p.table._neg_view())
    with pytest.raises(GrammarError, match=rf"^{field} .*negative view"):
        p(x._neg_view() if field == "x" else x, out=out._neg_view() if field == "out" else out)
    assert torch.all(out == 1)


# The documented state recipe behind ``window_gemm``'s in-kernel decode,
# checked on CPU against the definition -- a test like any other, run through
# PB (CPU pool), not a local screen.
#
# ``window_gemm`` decodes a state as a windowed bit gather: the last ``L`` bits
# of the MSB-first code stream ending at ``q = (row + 1) * rate``, where the
# first tile's opening is zero-padded and later tiles read the previous tile's
# last word of the same run.  This file is that recipe transcribed for torch
# int64 and held against ``reference_states`` -- the defined state machine --
# for the rates the pinned packer admits and across the 512-row tile boundary.
# It does not import the Triton module: the GPU tests own the kernel itself.

TILE = TILE_ROWS


def extract(rep, rows, cols):
    """The kernel's recipe, one step at a time, in int64."""
    states = torch.zeros(rows, cols, dtype=torch.int64)
    words = rep.words.to(torch.int64) & 0xFFFFFFFF
    total = words.numel()
    for rate, col0, ncols, word0 in rep.runs.tolist():
        rate, col0, ncols, word0 = int(rate), int(col0), int(ncols), int(word0)
        chunk = 16 * rate
        base = torch.arange(ncols, dtype=torch.int64) * chunk + word0
        for g in range(rep.n_tiles):
            t = torch.arange(TILE, dtype=torch.int64)
            q = (t + 1) * rate
            length = torch.minimum(q + g * TILE * rate, torch.tensor(L, dtype=torch.int64))
            qb = q - L
            neg = qb < 0
            wi = torch.where(neg, torch.full_like(qb, -1), qb >> 5)
            d0 = torch.where(neg, -rep.tile_words + chunk - 1, wi)
            d1 = wi + 1
            shift = 64 - q + 32 * wi
            tb = g * rep.tile_words + base
            idx0 = tb[:, None] + d0[None, :]           # [ncols, TILE]
            idx1 = tb[:, None] + d1[None, :]
            zero = torch.zeros((), dtype=torch.int64)
            ok0 = (idx0 >= 0) & (idx0 < total)
            ok1 = (idx1 >= 0) & (idx1 < total)
            w0 = torch.where(ok0, words[idx0.clamp(0, total - 1)], zero)
            w1 = torch.where(ok1, words[idx1.clamp(0, total - 1)], zero)
            combined = (w0 << 32) | w1
            st = (combined >> shift[None, :]) & ((1 << length) - 1)[None, :]
            rows_g = min(TILE, rows - g * TILE)
            orig = rep.perm[col0:col0 + ncols].to(torch.int64)
            states[g * TILE:g * TILE + rows_g][:, orig] = st[:, :rows_g].t()
    return states


def _check(rows, cols, rates, seed):
    body = _body(rows, cols, rates, seed)
    ref = kg.reference_states(body, rates, L)
    rep = kg.repack_window_body(body, rates)
    got = extract(rep, rows, cols)
    assert torch.equal(ref, got), f"rows={rows} rates={sorted(set(rates))} seed={seed}"


def test_recipe_matches_the_definition_single_rate():
    for rate in (1, 2, 4):
        _check(600, 24, (rate,) * 24, seed=10 + rate)


def test_recipe_matches_the_definition_mixed_rates():
    rates = tuple(1 if c % 5 == 0 else (2 if c % 3 else 4) for c in range(32))
    _check(1024, 32, rates, seed=5)


def test_recipe_crosses_the_tile_lookback():
    """Rows past 512 read the previous tile's last word of the same run."""
    rates = tuple(2 if c % 4 == 0 else 4 for c in range(16))
    _check(768, 16, rates, seed=7)
    _check(1536, 16, rates, seed=8)


# ``kernel_window_gemv.unpack_tile_words`` is the exact inverse of the tile-order repack.
#
# A consumer that holds only the resident words (the routed class build's bundles) reads the
# codes back in original column order: through the documented layout for every rate 1..14,
# through ``repack_window_body`` and through the piece-major regrouping.

def _column_body(rows, rates, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randint(0, 1 << r, (rows,), generator=g) for r in rates], 1)


@pytest.mark.parametrize("rows", [512, 700, 1024])
@pytest.mark.parametrize("rates", [(3,) * 8, (4, 3) * 6, tuple(range(1, 15)) * 2, (7, 5, 6, 3, 14)])
def test_unpack_inverts_the_documented_layout(rows, rates):
    body = _column_body(rows, rates, rows + len(rates))
    rep = wpr.pack_bitstream(body, rates)
    assert torch.equal(kg.unpack_tile_words(rep), body.to(torch.int32))


def test_uint8_refuses_a_nine_bit_run_with_an_empty_schedule():
    rep = wpr.pack_bitstream(torch.tensor([[511]]), (9,))
    rep.rates = ()
    assert kg.unpack_tile_words(rep, dtype=torch.int32).item() == 511
    with pytest.raises(kg.GrammarError, match="uint8 for rates up to 8"):
        kg.unpack_tile_words(rep, dtype=torch.uint8)


def test_unpack_inverts_repack_window_body_and_piece_major():
    rates = (4,) * 64
    body = _column_body(1024, rates, 9)
    rep = kg.repack_window_body(body, rates)
    assert torch.equal(kg.unpack_tile_words(rep), body.to(torch.int32))
    relaid = rep.with_word_layout(kg.WORD_LAYOUT_PIECE_MAJOR)
    assert not torch.equal(relaid.words, rep.words)
    assert torch.equal(kg.unpack_tile_words(relaid), body.to(torch.int32))
    mixed = (1, 2, 4) * 8
    body = _column_body(512, mixed, 10)
    assert torch.equal(kg.unpack_tile_words(kg.repack_window_body(body, mixed)), body.to(torch.int32))


@pytest.mark.parametrize("rates,layout", [
    ((4,) * 256, kg.WORD_LAYOUT_PIECE_MAJOR),
    ((5,) * 256, kg.WORD_LAYOUT_LEGACY),
    ((6, 4, 5, 6) * 64, kg.WORD_LAYOUT_LEGACY),
])
def test_unpack_bounds_temporary_storage(rates, layout):
    from torch.utils._python_dispatch import TorchDispatchMode

    body = _column_body(8193, rates, 2538)
    rep = wpr.pack_bitstream(body, rates).with_word_layout(layout)

    class AllocationSize(TorchDispatchMode):
        largest = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor):
                self.largest = max(self.largest, result.untyped_storage().nbytes())
            return result

    with AllocationSize() as storage:
        actual = kg.unpack_tile_words(rep)
    assert torch.equal(actual, body.int())
    assert storage.largest <= 32 * 1024**2
    compact = kg.unpack_tile_words(rep, device="cpu", dtype=torch.uint8)
    assert compact.dtype == torch.uint8
    assert torch.equal(compact, body.byte())
