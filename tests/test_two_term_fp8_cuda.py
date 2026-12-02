"""Check the fused activation bytes and scales against the eager FP32 rule."""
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
