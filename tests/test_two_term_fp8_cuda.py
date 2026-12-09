"""Check the fused activation bytes and scales against the eager FP32 rule,
and the eager rule itself on CPU."""
import subprocess
import sys

import pytest
import torch

from tessera.two_term_fp8 import quantize_e4m3_two_term


cuda = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None,
                          reason="requires an NVIDIA CUDA device")
dtypes = (torch.bfloat16, torch.float16, torch.float32)


@pytest.mark.parametrize(("x", "reason"), [
    (torch.ones(2, 3), "CUDA"),
    (torch.ones(3), "2-D"),
    (torch.ones(0, 3), "rows"),
    (torch.ones(3, 0), "columns"),
    (torch.ones(2, 3, dtype=torch.float64), "dtype"),
    (torch.ones(2, 3).T, "contiguous"),
])
def test_invalid_input(x, reason):
    from tessera.two_term_fp8_cuda import quantize_e4m3_two_term_cuda, supports

    assert not supports(x)
    with pytest.raises(ValueError, match=reason):
        quantize_e4m3_two_term_cuda(x)


@cuda
@pytest.mark.parametrize(("view", "reason"), [
    (lambda x: x.expand(2**31 - 1, 1), "padded rows exceed the CUDA grid limit"),
    (lambda x: x.to_sparse(), "expected a strided activation"),
], ids=("padded-row-limit", "sparse"))
def test_cuda_refuses_unsupported_layout_or_rows(view, reason):
    from tessera import two_term_fp8_cuda

    x = view(torch.ones(1, 1, device="cuda"))
    with pytest.raises(ValueError, match=reason):
        two_term_fp8_cuda.quantize_e4m3_two_term_packed(x, pad_zero_row=True)
    assert two_term_fp8_cuda.supports(x, pad_zero_row=True) is False


def check_bytes(result, x, pad):
    expected = quantize_e4m3_two_term(x)
    for actual, ref in zip(result, expected, strict=True):
        assert actual.device == x.device and actual.dtype == ref.dtype and actual.is_contiguous()
        if ref.ndim == 2 and pad:
            assert actual.shape == (len(x) + 1, x.shape[1])
            assert actual[-1].view(torch.uint8).count_nonzero() == 0
            actual = actual[:-1]
        assert actual.shape == ref.shape
        assert torch.equal(actual.view(torch.uint8), ref.view(torch.uint8))


@cuda
@pytest.mark.parametrize("m", (1, 2, 4, 8, 16, 64, 256))
@pytest.mark.parametrize("k", (16, 127, 128, 1024, 4096, 8192, 12448, 12449))
@pytest.mark.parametrize("dtype", dtypes)
def test_parity(m, k, dtype):
    from tessera.two_term_fp8_cuda import quantize_e4m3_two_term_cuda

    gen = torch.Generator(device="cuda").manual_seed(20261201)
    x = torch.randn(m, k, device="cuda", dtype=dtype, generator=gen)
    for pad in (False, True):
        check_bytes(quantize_e4m3_two_term_cuda(x, pad_zero_row=pad), x, pad)


@cuda
@pytest.mark.parametrize("dtype", dtypes)
def test_edge_rows(dtype):
    from tessera.two_term_fp8_cuda import quantize_e4m3_two_term_cuda

    # Offset one element in an otherwise vector-sized contiguous row.
    x = torch.empty(7 * 8 + 1, device="cuda", dtype=dtype)[1:].view(7, 8)
    smallest = {torch.bfloat16: 2.**-133, torch.float16: 2.**-24, torch.float32: 2.**-149}[dtype]
    x.copy_(torch.tensor([
        [0., -0.] * 4,
        [448., -448., 1., -1., 0.5, 2.**-9, -2.**-9, -0.],
        [smallest, -smallest] * 4,
        [-1., -0.25, -2.3, -0.75, -7.5, -33., -100., -448.],
        [448., 1.0625, 1.1875, -1.0625, -1.1875, 2.**-10, -2.**-10, -0.],
        [31.75, 23.5, -17.5, 18., -14.25, 1.25, -0., 0.],
        [torch.finfo(dtype).tiny, -smallest] * 4,
    ], dtype=dtype))
    for pad in (False, True):
        check_bytes(quantize_e4m3_two_term_cuda(x, pad_zero_row=pad), x, pad)


@cuda
@pytest.mark.parametrize("k", (127, 4096, 12448))
def test_negative_view(k):
    from tessera.two_term_fp8_cuda import quantize_e4m3_two_term_cuda

    x = torch.arange(k, device="cuda", dtype=torch.float32)._neg_view()
    x = x.view(1, k)
    assert x.is_neg() and x.is_contiguous()
    check_bytes(quantize_e4m3_two_term_cuda(x), x, False)


@cuda
def test_graph_replays_new_input_without_allocation():
    from tessera.two_term_fp8_cuda import quantize_e4m3_two_term_cuda

    x = torch.zeros(4, 127, device="cuda")
    quantize_e4m3_two_term_cuda(x, pad_zero_row=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = quantize_e4m3_two_term_cuda(x, pad_zero_row=True)
    for seed in (11, 23):
        x.normal_(generator=torch.Generator(device="cuda").manual_seed(seed))
        allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations
        check_bytes(result, x, True)


@cuda
@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_nonfinite_input_fails_on_device(value):
    from tessera.two_term_fp8_cuda import _ext

    _ext()  # Build before the subprocess timeout starts.
    # A device assertion invalidates the CUDA context. Give each case its own process.
    script = """
import sys, torch
from tessera.two_term_fp8_cuda import quantize_e4m3_two_term_cuda
x = torch.tensor([[1., float(sys.argv[1])]], device="cuda")
quantize_e4m3_two_term_cuda(x)
torch.cuda.synchronize()
"""
    proc = subprocess.run([sys.executable, "-c", script, value], capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0 and "expected finite" in proc.stderr, proc.stderr


# Exact dynamic E4M3 scales and residuals on CPU.

def test_two_term_bf16_reconstruction():
    from tessera.two_term_fp8 import quantize_e4m3_two_term

    gen = torch.Generator().manual_seed(116)
    x = torch.randn(257, 12, generator=gen).T.to(torch.bfloat16)
    x[0].zero_()
    x[1] = -x[1].abs()
    x[2] *= 2.0 ** -40
    x[3, 0] = 2.0 ** 24
    x[4] = 1.5
    x[4, :3] = torch.tensor([448., -2.0 ** -9, 0.], dtype=x.dtype)
    assert not x.is_contiguous()
    hi, sh, lo, sl = quantize_e4m3_two_term(x)
    residual = x.float()
    for codes, scale in ((hi, sh), (lo, sl)):
        assert codes.is_contiguous() and codes.shape == x.shape and codes.dtype == torch.float8_e4m3fn
        assert scale.is_contiguous() and scale.shape == (len(x),) and scale.dtype == torch.float32
        expected = (residual.double().abs().amax(1) / 448).float()
        assert torch.equal(scale, expected)
        normalized = residual.double() / torch.where(scale == 0, 1., scale).double()[:, None]
        assert torch.equal(codes.view(torch.uint8), normalized.float().clamp(-448, 448).to(codes.dtype).view(torch.uint8))
        residual = residual - codes.float() * scale[:, None]
        if codes is hi:
            single = residual.double().norm(dim=1)
    assert sh[0] == sl[0] == sl[4] == 0
    assert residual[[0, 4]].count_nonzero() == 0
    assert (residual.double().norm(dim=1) * 10 <= single).all()


@pytest.mark.parametrize("x", [torch.ones(4), torch.ones(1, 4, dtype=torch.int32),
                               torch.tensor([[float("nan")]]), torch.tensor([[float("inf")]])])
def test_quantizer_refuses_invalid_input(x):
    from tessera.two_term_fp8 import quantize_e4m3_two_term

    with pytest.raises((ValueError, RuntimeError), match="2-D|floating|finite"):
        quantize_e4m3_two_term(x)


def test_smallest_bf16_residual_rounds_to_zero_scale():
    from tessera.two_term_fp8 import quantize_e4m3_two_term

    x = torch.tensor([[2.0 ** -133, -2.0 ** -133]], dtype=torch.bfloat16)
    hi, sh, lo, sl = quantize_e4m3_two_term(x)
    assert torch.equal(hi.float(), torch.tensor([[448., -448.]]))
    assert sh.item() == (x.double().abs().max() / 448).float().item()
    residual = x.float() - hi.float() * sh
    assert (residual != 0).all() and (residual.double().abs().max() / 448).float() == 0
    assert sl.item() == 0 and lo.float().count_nonzero() == 0


def test_dequantize_separate_rows_in_fp32():
    from tessera.two_term_fp8 import dequantize_e4m3_two_term, quantize_e4m3_two_term

    hi = torch.tensor([[1., -2.], [3., 4.]]).to(torch.float8_e4m3fn)
    lo = torch.tensor([[-1., 1.], [1., -1.]]).to(hi.dtype)
    got = dequantize_e4m3_two_term(hi, torch.tensor([2., 0.5]), lo, torch.tensor([0.001, 0.25]))
    torch.testing.assert_close(got, torch.tensor([[1.999, -3.999], [1.75, 1.75]]), rtol=0, atol=0)
    x = torch.tensor([[448., 1.0625]], dtype=torch.bfloat16)
    torch.testing.assert_close(dequantize_e4m3_two_term(*quantize_e4m3_two_term(x)), x.float(),
                               rtol=0, atol=0)
