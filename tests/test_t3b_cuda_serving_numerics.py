"""T-3B counterexamples. Check source contracts on CPU and exact results on GB10."""
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tessera import kernel_window_gemv as gemv
from tessera import multi_term_nvfp4 as nv
from tessera import routed_fused as fp8
from tessera import routed_fused_e2m1 as fp4
from tessera.serving import mhc_fusion, mla_prefill, tied_vocab

CSRC = Path(__file__).resolve().parents[1] / "src/tessera/serving/csrc"
NV = (CSRC / "multi_term_nvfp4.cu").read_text()
QUANT = (CSRC / "nvfp4_quant.cuh").read_text()
FUSED = (CSRC / "routed_fused_window.cu").read_text()
GEMV = (CSRC / "window_gemv.cu").read_text()
DIRECT = ((CSRC / "regdirect_routed.cu").read_text(), (CSRC / "sm86_regdirect.cu").read_text())
GB10 = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1),
                          reason="requires GB10 SM121 CUDA serving kernels")
pytestmark = pytest.mark.parametrize("live", [pytest.param(False, id="contract"),
                                               pytest.param(True, marks=GB10, id="gb10")])


def test_k64_cancellation(live):
    # One exact product per K64. The incoming FP32 accumulator loses the middle term (#3107).
    x = torch.zeros(2, 192, dtype=torch.bfloat16)
    x[:, ::64] = torch.tensor([[21 / 8, 3 / 32768, -21 / 8], [21 / 8, 0, 0]])
    q, s, a = nv.quantize_nvfp4_multi_term(x[:1].abs(), 1)
    w = q[0], s[0], a[0].reciprocal()
    expected = sum((x.float() * x[:1].abs()).T[::64]).bfloat16()
    if live:
        for terms in (1, 2):
            y = nv.nvfp4_multi_term_gemm(nv.quantize_nvfp4_multi_term_cuda(x.cuda(), terms), tuple(t.cuda() for t in w))
            assert torch.equal(y[:, 0].cpu(), expected)
    else:
        assert expected.tolist() == [0, 6.875]
        assert nv.nvfp4_multi_term_oracle(nv.quantize_nvfp4_multi_term(x, 2), w)[0].item() == 9 * 2**-30
        assert "add_k64(double" not in NV and '"+f"(d[0])' in NV
        assert NV.count("float d[GW][NPW][4] = {}") == NV.count("NW = 2, NPW = 4;") == 2
        assert "use_grouped ? n / 64 : (n + 7) / 8" in NV
        for epilogue in ("epilogue_t1_exact", "epilogue_t2_exact", "epilogue_t2_interval"):
            assert f"= {epilogue}(" in NV


@pytest.mark.parametrize("terms", [3, 4])
def test_term_order(live, terms):
    q = torch.zeros(terms, 1, 32, dtype=torch.uint8)
    q[:3, 0, 0] = torch.tensor([2, 10, 2])
    sf = torch.full((terms, 1, 4), 0x38, dtype=torch.uint8)
    a = torch.ones(terms, 1)
    a[2] = 2.**54
    w = q[0], sf[0], a[0]
    if live:
        assert nv.nvfp4_multi_term_gemm(tuple(t.cuda() for t in (q, sf, a)), tuple(t.cuda() for t in w)).item() == 2**-54
    else:
        assert nv.nvfp4_multi_term_oracle((q, sf, a), w).item() == 2**-54
        assert NV.count("ordered_terms<T>(") == 2
        assert "(even + odd) + next_even" in NV


def _window(k, code, device="cuda"):
    words = torch.zeros(1, k * 64, device=device, dtype=torch.int32)
    table = torch.full((1, 16384), code, device=device, dtype=torch.uint8)
    runs = words.new_tensor([[4, 0, k, 0, 0, 0, 0, 0]])
    return words, table, words.new_zeros((1, k)), words.new_zeros(1), runs


def test_split_terms(live):
    if not live:
        partial = torch.tensor([2**20, 2**-10, -(2**20)])
        assert sum(partial) == 0
        assert sum(partial.double()) == 2**-10
        # GB10 sums the two FP32 partials in split order before scaling (#3107).
        reduce = FUSED.split("void dense_reduce_t2(Params p)")[1].split("paired_bits")[0]
        assert "float2 acc = make_float2(0, 0)" in reduce and "s = 0; s < p.k_split; ++s" in reduce
        assert "acc.x += v.x" in reduce and "acc.y += v.y" in reduce
        assert "paired_bits(float hi, float lo" in FUSED and "scaled_term(float dot" in FUSED
        return
    _window_dot(3, 2, 8)


def test_window_k64_cancellation(live):
    if not live:
        chunks = torch.tensor([2**20, 2**-10, -(2**20)])
        assert sum(chunks) == 0 and sum(chunks.double()) == 2**-10
        kernel = FUSED.split("void __launch_bounds__(THREADS, 1) routed_fused_fp4_kernel(")[1]
        assert "constexpr int WROWS = BM / 2;" in kernel and "constexpr int BM = 64;" in FUSED
        assert "pass_rows" not in kernel and "float acc[MI][8][4] = {}" in kernel
        assert "void mma_fp4(float (&d)[4]" in FUSED
        return
    for terms in (1, 2):
        for split in (1, 2):
            _window_dot(split, terms, 4)


def _window_dot(split, terms, step):
    # One nonzero product per K64. Step 8 puts the three products in separate splits.
    words, codes, init, has, runs = _window(384, 0x66)
    plane = codes.new_zeros((1, 24, 16))
    plane[:, step] = 0x11
    lut = codes.new_full((1, 16), 0x78)  # 256
    lut[:, 1] = 0x08  # 2^-6
    rows = 65
    x = codes.new_zeros((2, rows, 192))
    x[0, :, :24 * step:8 * step] = codes.new_tensor([6, 2, 14])
    x[0, 1::2, 8 * step] = 10
    sf = codes.new_full((2, rows, 24), 0x78)
    sf[:, :, step] = 0x08
    sf[:, -1, step] = 0x78  # The last row keeps a nonzero middle product.
    if split == 3:
        x[1, 1::2] = x[0, 1::2]  # Exercise the second accumulator on odd rows.
        x[0, 1::2] = 0
    y = torch.empty(rows, 32, device="cuda", dtype=torch.bfloat16)
    args = (words, codes, init, has, plane.flatten(1), lut, torch.ones(1, device="cuda"), runs,
            words.new_zeros((1, 6, 4)), 32, words.numel(), 8, words.new_zeros(1), split,
            torch.empty(y.numel() * split * terms if split > 1 else 0, device="cuda"), y, 1)
    if terms == 1:
        fp4._ext().dense_forward_fp4(x[0], sf[0], *args)
    else:
        fp4._ext().dense_forward_fp4_t2(x, sf, *args, torch.ones(2, rows, device="cuda"), None)
    peak = torch.tensor(2.**20, dtype=torch.float32)
    if split == 3:
        # FP32 split additions round to nearest, unlike the K64 MMA.
        middle = torch.full((rows,), 2**-10, dtype=torch.float32)
        middle[1::2] *= -1
        expected = (peak + middle) - peak
    else:
        # The K64 MMA rounds toward zero. Subtracting 2^-10 selects the predecessor of 2^20.
        expected = torch.zeros(rows, dtype=torch.float32)
        expected[1::2] = torch.nextafter(peak, torch.zeros_like(peak)) - peak
    expected[-1] = 16
    assert torch.equal(y.cpu(), expected.bfloat16()[:, None].expand_as(y))


@pytest.mark.parametrize("values,table,scale,width", [
    ([2**-64] * 2, 2**-63, 2.**126, 1),
    ([2.**25, 1, -2.**25], 1., 1., 3),
    ([2.**25, 1, -2.**25], 1., 1., 1),
])
def test_gemv_partial_order(live, values, table, scale, width):
    # Each column owns one warp or one split. Both reductions visit columns in order.
    products = torch.tensor(values, dtype=torch.float32) * table
    expected = sum(products) * scale
    if not live:
        assert math.fsum(v * table for v in values) * scale == 1
        assert expected == (1 if len(values) == 2 else 0)
        assert "atomicAdd(" not in GEMV and "float* __restrict__ partial" in GEMV
        assert GEMV.count("float sum = 0.f") == 2 and "double sum" not in GEMV
        assert "group < batch * MT * halves" in GEMV
        assert "w = h; w < nwarps; w += halves" in GEMV and "i = 0; i < p.splits; ++i" in GEMV
        return
    for rpl, m, warps in ((16, 1, 8), (16, 1, 16), (16, 2, 10), (8, 4, 8), (8, 8, 16)):
        x = torch.tensor([values] * m, device="cuda", dtype=torch.bfloat16)
        unit = gemv.prepare_value_unit(
            x.new_zeros((513, len(values)), dtype=torch.uint8), (4,) * len(values), 14,
            x.new_full((16384,), table), scale=torch.full((513,), scale, device="cuda"),
            plan=gemv.Plan(cols_per_item=width, balanced=False, rpl=rpl, warps=warps, blocks=2))
        for _ in range(3):
            y = gemv.window_gemv(unit, x)
            assert torch.all(y.view(torch.int32) == expected.view(torch.int32).item())


def _moe(m, experts, terms, tail=False, padded=False, device="cuda"):
    x = torch.zeros(m, 64, device=device, dtype=torch.bfloat16)
    x[:, 0] = 1
    ids = torch.arange(experts, device=device, dtype=torch.int32).repeat(m, 1)

    def weight(rows):
        return (x.new_zeros((experts, rows, 32), dtype=torch.uint8),
                x.new_full((experts, rows, 4), 0x38, dtype=torch.uint8),
                torch.ones(experts, rows, device=device))

    gate, down = weight(128), weight(64)
    gate[0][:, 0, 0], gate[0][:, 64, 0] = (10 if tail else 2), 2
    gate[2][:, 0], gate[2][:, 64] = (90, 2.**120) if tail else (32, 1)
    down[0][:, :, 0] = 2
    run = nv.nvfp4_multi_term_routed_moe if device == "cuda" else nv.nvfp4_multi_term_routed_moe_reference
    return run(
        x, ids, torch.full(ids.shape, 1 / experts, device=device), gate, down, terms,
        is_padding=torch.full((m,), padded, device=device))


def test_route_grid(live):
    m = 32765
    if live:
        assert torch.all(_moe(m, 8, 3) == 32)
        assert torch.all(_moe(m, 8, 3, padded=True) == 0)
    else:
        assert 8 * math.ceil(m / 4) == 65536
        assert "gridDim.z * blockIdx.y" in NV and "max_groups <= 65535" not in NV
        assert NV.count("const int grp = route_group()") == 3


def test_decode_grid(live):
    rows = 65535 * 512 + 1
    if not live:
        assert math.ceil(rows / 512) == 65536
        assert "tile += gridDim.y" in GEMV and "std::min(n_tiles, 65535)" in GEMV
        return
    out = torch.zeros(rows, 1, device="cuda", dtype=torch.uint8)
    words = out.new_zeros((65536 * 16,), dtype=torch.int32)
    gemv._ext().window_decode(words, 16, 65536, torch.tensor([[1, 0, 1, 0]], dtype=torch.int32),
                              words.new_zeros(1), out.new_ones(16384), 14, out)
    assert torch.all(out == 1)


def test_quantizer_capacity(live):
    width = 2**32 + 64
    if not live:
        assert width % 2**32 == 64
        assert "checked_width(int64_t" in QUANT and "k <= INT_MAX" in QUANT
        assert NV.index("checked_width(x.size(1)") < NV.index("auto q = at::empty")
        row = QUANT.split("void quantize_row(")[1].split("\n}")[0]
        assert row.count("for (int64_t i =") == 3
        assert "auto load = [&](int64_t i)" in row and "int64_t(2) * k" in row
        assert NV.index("2 * n <= INT_MAX") < NV.index("auto qx = at::empty")
        return
    x = torch.empty(1, width, device="cuda", dtype=torch.bfloat16)
    x[:, :64], x[:, -1] = 0, 1
    with pytest.raises(RuntimeError, match="K must fit positive int32"):
        nv.quantize_nvfp4_multi_term_cuda(x, 1)


@pytest.mark.parametrize("split", [1, 2])
def test_fp8_scale(live, split):
    if not live:
        assert torch.isinf(torch.tensor(2.**126) * 4)
        assert (4 * 2.**126 - 4 * 2.**125) * .25 == 2.**125
        for source in (FUSED, *DIRECT):
            assert "(double(hi) * a + double(lo) * b) * w * route" in source
        return
    words, table, init, has, runs = _window(128, 0x48)
    y = torch.empty(1, 128, device="cuda", dtype=torch.bfloat16)
    x = torch.zeros_like(y)
    x[0, 0] = 1
    lib = fp8._ext("e4m3mma")
    planes = (words, table, init, has, torch.full((1, 128), .25, device="cuda"),
              runs, words.new_zeros((1, 4, 12)))
    lib.dense_forward(True, x.to(torch.float8_e4m3fn), torch.tensor([2.**126], device="cuda"),
                      *planes, words.numel(), 8, words.new_zeros(1), split,
                      torch.empty(256 if split > 1 else 0, device="cuda"), y, 1, 64)
    assert torch.all(y == 2.**126)
    lib.dense_forward_roles_t2(
        torch.stack((x, -x)).to(torch.float8_e4m3fn), torch.tensor([[2.**126], [2.**125]], device="cuda"),
        *([plane] for plane in planes), words.numel(), 8, words.new_zeros(1), split,
        torch.empty(split, 1, 128, 2, device="cuda"), y, 1, 64, None, True)
    assert torch.all(y == 2.**125)


def test_embedding_scale(live):
    if not live:
        assert torch.isinf(torch.tensor(2.**127) * 2)
        assert (torch.tensor([.5, 0.]) * 2 * 2.**127).bfloat16().tolist() == [2.**127, 0.]
        assert "__fmul_rn(value, group)" in FUSED
        words, codes, init, has, runs = _window(64, 0x10, "cpu")
        y = tied_vocab._fused_gather_e2m1(words.new_tensor([0, 1]), words, codes, init, has,
                                         codes.new_zeros((1, 4)), codes.new_full((1, 16), 0x40),
                                         torch.tensor([2.**127]), runs, words.new_zeros((1, 1, 4)), 2, words.numel())
        assert torch.all(y[0] == 2.**127) and torch.all(y[1] == 0)
        return
    words, codes, init, has, runs = _window(64, 0x10)
    y = torch.empty(2, 64, device="cuda", dtype=torch.bfloat16)
    fp4._ext().dense_gather_fp4(words.new_tensor([0, 1]), y, words, codes, init, has, codes.new_zeros((1, 4)),
                                codes.new_full((1, 16), 0x40), torch.tensor([2.**127], device="cuda"),
                                runs, words.new_zeros((1, 1, 4)), 2, words.numel())
    assert torch.all(y[0] == 2.**127) and torch.all(y[1] == 0)


def test_swiglu_tail(live):
    expected = -0.09814453125
    if live:
        assert torch.all(_moe(1, 1, 1, tail=True) == expected)
    else:
        assert torch.tensor(-90 * 2**120 / (1 + math.exp(90)), dtype=torch.bfloat16) == expected
        assert torch.all(_moe(1, 1, 1, tail=True, device="cpu") == expected)
        tails = {source.split("swiglu_bf16(float g, float u) {")[1].split("\n}")[0]
                 for source in (QUANT, FUSED, *DIRECT)}
        assert len(tails) == 1
        tail = tails.pop()
        assert "expf(__fmul_rn(g, 0.25f))" in tail and "exp(double(g))" in tail
        assert "ap >= 0x1p-126f && abs(low16 - 0x8000) > 128" in tail


def test_mla_mask(live):
    if not live:
        assert -(2**106) * math.log2(math.e) < -1e30
        source = (CSRC / "mla_prefill_mg.cu").read_text()
        assert "-1e30f" not in source and "nm == -INFINITY" in source
        return
    q = torch.zeros(1, 32, 512, device="cuda", dtype=torch.bfloat16)
    q[:, :, 0] = 16
    kv = q.new_zeros((1, 64, 656), dtype=torch.uint8)
    kv[0, 0, 0] = 0xf8
    kv[:, :, 512:528].view(torch.float32).fill_(2.**98)
    ids = q.new_full((1, 64), -1, dtype=torch.int32)
    y, lse = torch.empty_like(q), q.new_empty((1, 32), dtype=torch.float32)
    lib = mla_prefill.MlaPrefillLibrary(None)
    for masked in (True, False):
        ids[0, 0] = -1 if masked else 0
        lib.call(1, q, kv, ids, y, lse)
        if masked:
            assert torch.all(y == 0) and torch.isneginf(lse).all()
        else:
            assert torch.all(y[..., 0] == -2.**106) and torch.isfinite(lse).all()


def test_mhc_rms(live):
    if not live:
        mixed = torch.tensor(2.**66) * (.5 + 1e-6)
        assert torch.isinf(mixed.square())
        assert (mixed.bfloat16() / math.sqrt(float(mixed)**2 / 4096 + 1e-5)).item() == 64
        assert (CSRC / "mhc_fused.cu").read_text().count("scaled_rms(") >= 3
        return
    x = torch.zeros(1, 4096, device="cuda", dtype=torch.bfloat16)
    res = x.new_zeros((1, 4, 4096))
    res[0, 0, 0] = 2.**66

    def zeros(*shape):
        return torch.zeros(*shape, device="cuda")

    coeff = zeros(24, 16384)
    coeff[4, 0] = 1 / 128
    _, post, _, y = mhc_fusion.fused_post_pre(
        mhc_fusion.library(), SimpleNamespace(compute_num_split=lambda *_: 1), x, res, zeros(1, 4, 1),
        torch.eye(4, device="cuda")[None], coeff, x.new_tensor([0., 1., 0.], dtype=torch.float32),
        zeros(24), 1e-5, 1e-6, 1e-6, 2., 20, x.new_ones(4096), 1e-5, tile=16)
    assert post[0, 0, 0].item() == pytest.approx(2 / (1 + math.exp(-1)))
    assert y[0, 0] == 64 and torch.count_nonzero(y) == 1
