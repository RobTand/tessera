import pytest
import torch

from tessera.multi_term_nvfp4 import (
    nvfp4_multi_term_gemm, nvfp4_multi_term_oracle,
    quantize_nvfp4_multi_term, quantize_nvfp4_multi_term_cuda, round_fp64_to_bf16,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1),
                                reason="requires GB10 SM121 NVFP4 MMA")


@pytest.mark.parametrize('k', [256, 1024, 4096])
@pytest.mark.parametrize('m', [1, 2, 4, 5, 8, 16])
@pytest.mark.parametrize('terms', [1, 2, 3, 4])
def test_packed_gemm(m, k, terms):
    rng = torch.Generator().manual_seed(m * k)
    x = torch.randn(m, k, generator=rng).bfloat16()
    cpu = quantize_nvfp4_multi_term(x, terms)
    gpu = quantize_nvfp4_multi_term_cuda(x.cuda(), terms)
    for actual, expected in zip(gpu, cpu):
        assert torch.equal(actual.cpu(), expected)
    w = torch.randn(13, k, generator=rng).bfloat16()
    wq, ws, wa = quantize_nvfp4_multi_term(w, 1)
    weight = wq[0], ws[0], wa[0].reciprocal()
    actual = nvfp4_multi_term_gemm(gpu, tuple(p.cuda() for p in weight)).cpu()
    term_slots = 1 << (terms-1).bit_length()
    used = terms if m*term_slots <= 16 else 1
    active = tuple(p[:used] for p in cpu)
    expected = nvfp4_multi_term_oracle(active, weight)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, round_fp64_to_bf16(expected))

    # An impulse selects one component exactly at every requested geometry.
    edge = torch.zeros(m, k, dtype=torch.bfloat16)
    edge[:, :8] = torch.tensor([.25, -.75, 1.25, -1.75, 2.5, -3.5, 5., -6.])
    edge[:, 16] = 2688
    edge[1::2].neg_()
    selector = torch.zeros(8, k//2, dtype=torch.uint8)
    j = torch.arange(8)
    selector[j, j//2] = (2 << (4*(j%2))).byte()
    weights = selector, torch.full((8, k//16), 0x38, dtype=torch.uint8), torch.tensor(1.)
    packed = quantize_nvfp4_multi_term_cuda(edge.cuda(), terms)
    expected = nvfp4_multi_term_oracle(quantize_nvfp4_multi_term(edge, terms), weights)
    assert torch.equal(nvfp4_multi_term_gemm(packed, tuple(p.cuda() for p in weights)).cpu(),
                       round_fp64_to_bf16(expected))


@pytest.mark.parametrize('terms', [1, 2, 3, 4])
@pytest.mark.parametrize("k", [256, 1024, 4096])
def test_batched_edges(terms, k):
    x = torch.zeros(8, k, dtype=torch.bfloat16)
    x[0, 1] = -0.0
    x[0, 0] = 2**-133
    x[1, :16] = torch.tensor([.25, .75, 1.25, 1.75] * 4)
    x[1, 14:17] = torch.tensor([6., -0., 2688.])
    x[1, 18] = -0.0
    x[2:7] = torch.arange(5)[:, None] + 1
    a = quantize_nvfp4_multi_term_cuda(x.cuda(), terms)
    cpu = quantize_nvfp4_multi_term(x, terms)
    assert all(torch.equal(p.cpu(), ref) for p, ref in zip(a, cpu))
    codes = a[0][0, 1].cpu()
    assert codes[:2].tolist() == [0x20, 0x42]
    assert codes[7:9].tolist() == [0x87, 0x07]
    assert codes[9].item() == 0x08
    assert a[2][0, 7].item() == 1
    # Exact dyadic weight selects one input. Experts select different columns and signs.
    w = torch.eye(16, k).repeat(2, 1, 1)
    w[1] = -w[1].roll(16, dims=1)
    q, s, g = quantize_nvfp4_multi_term(w.view(32, k), 1)
    weight = q.reshape(2, 16, -1), s.reshape(2, 16, -1), g.reciprocal().reshape(2, 16)
    expected = round_fp64_to_bf16(nvfp4_multi_term_oracle(cpu, weight))
    weight = tuple(v.cuda() for v in weight)
    actual = nvfp4_multi_term_gemm(a, weight)
    assert torch.equal(actual.cpu(), expected)


def test_subnormal_epilogue_scale():
    # With a subnormal quotient, rounding w_global/a_global first loses the whole dot.
    x = torch.full((1, 64), 2.0**-90, dtype=torch.bfloat16)
    a = quantize_nvfp4_multi_term_cuda(x.cuda(), 1)
    weight = (torch.full((1, 32), 0x77, dtype=torch.uint8),
              torch.full((1, 4), 0x7e, dtype=torch.uint8), torch.tensor(2.0**-60))
    actual = nvfp4_multi_term_gemm(a, tuple(p.cuda() for p in weight)).cpu()
    # Use an independently known exact power-of-two product above the minimum BF16 subnormal.
    expected = torch.tensor([[64 * 2688 * 2.0**-150]], dtype=torch.bfloat16)
    assert torch.equal(actual, expected)


def test_aligned_fragment_loads_and_offset_views():
    import re
    import shutil
    import subprocess
    from pathlib import Path

    from torch.utils.cpp_extension import CUDA_HOME
    from tessera.multi_term_nvfp4 import _extension

    rng = torch.Generator().manual_seed(8)
    def offset(tensor, shift):
        data = torch.empty(tensor.numel()+shift, dtype=tensor.dtype, device="cuda")
        return data[shift:].view(tensor.shape).copy_(tensor)

    for k in (960, 1024, 1088, 4032, 4096, 4160):
        x = torch.randn(8, k, generator=rng).bfloat16()
        w = torch.randn(8*13, k, generator=rng).bfloat16()
        wq, ws, wa = quantize_nvfp4_multi_term(w, 1)
        weight = wq.view(8, 13, -1), ws.view(8, 13, -1), wa.view(8, 13).reciprocal()
        for t in range(1, 5):
            cpu = quantize_nvfp4_multi_term(x, t)
            expected = round_fp64_to_bf16(nvfp4_multi_term_oracle(cpu, weight))
            for shift in (0, 1, 4):
                packed = quantize_nvfp4_multi_term_cuda(offset(x, shift), t)
                assert all(torch.equal(a.cpu(), b) for a, b in zip(packed, cpu))
                planes = tuple(offset(p, shift) for p in packed)
                actual = nvfp4_multi_term_gemm(planes, tuple(offset(p, shift) for p in weight))
                assert torch.equal(actual.cpu(), expected)

    dump = shutil.which("cuobjdump") or str(Path(CUDA_HOME) / "bin/cuobjdump")
    sass = subprocess.check_output([dump, "-sass", _extension().__file__], text=True)
    kernels = [s for s in sass.split("Function : ")[1:]
               if "projectionI" in s.splitlines()[0]]
    assert kernels
    for kernel in kernels:
        assert not re.search(r"\b(?:LDL|STL)\b", kernel), "GEMM stores fragment addresses in local memory"
        assert "OMMA.SF.16864" in kernel
        assert not re.search(r"\bLDG\.E\.U8\b", kernel), "aligned GEMM compiled byte loads for packed words"


@pytest.mark.parametrize("field", ["q", "sf", "a", "wq", "ws", "wg", "num_terms"])
def test_extension_names_invalid_field(field):
    from tessera.multi_term_nvfp4 import _extension

    q, sf, a = quantize_nvfp4_multi_term_cuda(torch.ones(1, 64, device="cuda", dtype=torch.bfloat16), 1)
    arguments = dict(q=q, sf=sf, a=a, wq=q[0], ws=sf[0], wg=a[0], num_terms=1)
    arguments[field] = 0 if field == "num_terms" else arguments[field].double()
    with pytest.raises(RuntimeError, match=r"^q must" if field == "q" else rf"\b{field}\b"):
        _extension().gemm(*arguments.values())


def test_extension_names_unsupported_arch(monkeypatch):
    from tessera.multi_term_nvfp4 import _extension

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    with pytest.raises(ValueError, match="sm_90.*sm_120a.*sm_121a"):
        _extension()


@pytest.mark.parametrize("terms", [2, 3, 4])
def test_sum_above_bf16_midpoint(terms):
    q = torch.zeros(terms, 1, 32, dtype=torch.uint8, device="cuda")
    q[:2, 0, 0] = 2
    sf = torch.full((terms, 1, 4), 0x38, dtype=torch.uint8, device="cuda")
    a = torch.ones(terms, 1, device="cuda")
    a[1] = torch.nextafter(torch.tensor(256.), torch.tensor(0.)).item()
    weight = q[0], sf[0], a[0]
    y = nvfp4_multi_term_gemm((q, sf, a), weight)
    # 1 + 1/nextafter(256, 0) exceeds the midpoint 1 + 1/256.
    assert y.item() == 1 + 1/128


@pytest.mark.parametrize("k", [1024, 4096])
@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
@pytest.mark.parametrize("index", [0, 1], ids=["even", "odd"])
def test_pairs_reject_nonfinite(k, value, index):
    import subprocess
    import sys

    script = """
import sys
import torch
from tessera.multi_term_nvfp4 import quantize_nvfp4_multi_term_cuda
x = torch.ones(1, int(sys.argv[1]), dtype=torch.bfloat16, device="cuda")
x[0, int(sys.argv[3])] = float(sys.argv[2])
quantize_nvfp4_multi_term_cuda(x, 2)
torch.cuda.synchronize()
"""
    run = subprocess.run([sys.executable, "-c", script, str(k), value, str(index)],
                         capture_output=True, text=True, timeout=120)
    assert run.returncode != 0
    assert any("quantize_pairs" in line and "x must be finite" in line
               for line in run.stderr.splitlines()), run.stderr
