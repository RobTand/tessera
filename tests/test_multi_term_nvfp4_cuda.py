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


@pytest.mark.parametrize("terms", [1, 2, 3, 4])
@pytest.mark.parametrize("k", [8192, 32768, 65536])
def test_row_quantizer_wide_k(terms, k):
    """tessera#3092: a row wider than opt-in shared memory recomputes its residual and keeps the reference bits."""
    x = torch.randn(3, k, generator=torch.Generator().manual_seed(k)).bfloat16()
    gpu = quantize_nvfp4_multi_term_cuda(x.cuda(), terms)
    assert all(torch.equal(p.cpu(), ref) for p, ref in zip(gpu, quantize_nvfp4_multi_term(x, terms)))


@pytest.mark.parametrize('terms', [1, 2, 3, 4])
@pytest.mark.parametrize("k", [256, 1024, 1792, 2048, 4096, 7168])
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


@pytest.mark.parametrize("k", [1024, 1792, 2048, 4096, 7168])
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


def _make_routed_weights(experts, k, n, rng, *, per_expert_scale=True):
    w13_raw = torch.randn(experts * 2 * n, k, generator=rng).bfloat16()
    w13_q, w13_s, w13_a = quantize_nvfp4_multi_term(w13_raw, 1)
    if per_expert_scale:
        w13_g = (1.0 / (2688.0 / w13_raw.view(experts, -1).abs().amax(-1).float().clamp_min(1e-6)))
    else:
        w13_g = w13_a[0].view(experts, 2 * n).reciprocal()
    w13 = (w13_q[0].view(experts, 2 * n, -1).cuda(),
           w13_s[0].view(experts, 2 * n, -1).cuda(),
           w13_g.cuda())

    w2_raw = torch.randn(experts * k, n, generator=rng).bfloat16()
    w2_q, w2_s, w2_a = quantize_nvfp4_multi_term(w2_raw, 1)
    if per_expert_scale:
        w2_g = (1.0 / (2688.0 / w2_raw.view(experts, -1).abs().amax(-1).float().clamp_min(1e-6)))
    else:
        w2_g = w2_a[0].view(experts, k).reciprocal()
    w2 = (w2_q[0].view(experts, k, -1).cuda(),
          w2_s[0].view(experts, k, -1).cuda(),
          w2_g.cuda())
    return w13, w2


@pytest.mark.parametrize("m,k,n,experts,top_k", [
    (1, 2048, 1792, 8, 4),
    (4, 2048, 1792, 8, 4),
    (8, 2048, 1792, 8, 4),
    (17, 256, 256, 2, 2),
    (5, 1024, 1024, 4, 2),
    (1, 4096, 1024, 4, 4),
])
@pytest.mark.parametrize("terms", [1, 2, 3, 4])
def test_routed_moe_exact_parity(m, k, n, experts, top_k, terms):
    from tessera.multi_term_nvfp4 import (
        nvfp4_multi_term_routed_moe, nvfp4_multi_term_routed_moe_reference,
    )

    rng = torch.Generator().manual_seed(m * 1000 + k + n + terms)
    x = torch.randn(m, k, generator=rng).bfloat16().cuda()
    if m == 17:
        # Force multi-chunk splitting (>16 routes to expert 0).
        topk_ids = torch.zeros((m, top_k), dtype=torch.int32, device="cuda")
        topk_ids[1::3, 1] = 1
    elif m == 1 and k == 4096:
        # Duplicate expert within a single token and int64/bf16 routing inputs.
        topk_ids = torch.tensor([[1, 1, 3, 0]], dtype=torch.int64, device="cuda")
    else:
        topk_ids = torch.randint(0, experts, (m, top_k), generator=rng, dtype=torch.int32).cuda()
    w_dtype = torch.bfloat16 if (m == 1 and k == 4096) else torch.float32
    topk_weights = torch.softmax(torch.randn(m, top_k, generator=rng), dim=-1).to(w_dtype).cuda()
    w13, w2 = _make_routed_weights(experts, k, n, rng, per_expert_scale=(m != 5))

    actual = nvfp4_multi_term_routed_moe(x, topk_ids, topk_weights, w13, w2, terms)
    expected = nvfp4_multi_term_routed_moe_reference(x, topk_ids, topk_weights, w13, w2, terms)
    assert actual.shape == (m, k) and actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("terms", [1, 2])
def test_routed_moe_lfm_m64_parity(terms):
    from tessera.multi_term_nvfp4 import (
        nvfp4_multi_term_routed_moe, nvfp4_multi_term_routed_moe_reference,
    )

    rng = torch.Generator().manual_seed(6400 + terms)
    m, k, n, experts, top_k = 64, 2048, 1792, 32, 4
    x = torch.randn(m, k, generator=rng).bfloat16().cuda()
    topk_ids = torch.randint(0, experts, (m, top_k), generator=rng, dtype=torch.int32).cuda()
    topk_weights = torch.softmax(torch.randn(m, top_k, generator=rng), dim=-1).cuda()
    w13, w2 = _make_routed_weights(experts, k, n, rng)

    actual = nvfp4_multi_term_routed_moe(x, topk_ids, topk_weights, w13, w2, terms)
    expected = nvfp4_multi_term_routed_moe_reference(x, topk_ids, topk_weights, w13, w2, terms)
    assert actual.shape == (m, k) and actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("m", [1, 4, 8])
@pytest.mark.parametrize("terms", [1, 2])
def test_routed_moe_padding_mask_and_active_nonfinite(m, terms):
    import subprocess
    import sys
    from tessera.multi_term_nvfp4 import (
        nvfp4_multi_term_routed_moe, nvfp4_multi_term_routed_moe_reference,
    )

    rng = torch.Generator().manual_seed(300 + m * 10 + terms)
    k, n, experts, top_k = 2048, 1792, 6, 4
    x = torch.randn(m, k, generator=rng).bfloat16().cuda()
    topk_ids = torch.randint(0, experts, (m, top_k), generator=rng, dtype=torch.int32).cuda()
    topk_weights = torch.softmax(torch.randn(m, top_k, generator=rng), dim=-1).cuda()
    w13, w2 = _make_routed_weights(experts, k, n, rng)

    # All-padded capture buffer with NaN/Inf must succeed and output exact zeros.
    x_all_nan = torch.full_like(x, float("nan"))
    w_all_nan = torch.full_like(topk_weights, float("nan"))
    all_pad = torch.ones(m, dtype=torch.bool, device="cuda")
    out_all = nvfp4_multi_term_routed_moe(x_all_nan, topk_ids, w_all_nan, w13, w2, terms, is_padding=all_pad)
    assert torch.equal(out_all, torch.zeros_like(x))

    if m > 1:
        # Partially padded replay: active rows match FP64 reference bit-for-bit, padded rows are zero.
        part_pad = torch.zeros(m, dtype=torch.bool, device="cuda")
        part_pad[m // 2:] = True
        x_mix = x.clone()
        x_mix[m // 2:] = float("inf")
        w_mix = topk_weights.clone()
        w_mix[m // 2:] = float("nan")
        out_mix = nvfp4_multi_term_routed_moe(x_mix, topk_ids, w_mix, w13, w2, terms, is_padding=part_pad)
        expected = nvfp4_multi_term_routed_moe_reference(x_mix, topk_ids, w_mix, w13, w2, terms, is_padding=part_pad)
        assert torch.equal(out_mix, expected)
        assert torch.equal(out_mix[m // 2:], torch.zeros_like(out_mix[m // 2:]))

    if m == 4 and terms == 2:
        # Active row (is_padding=False) with NaN MUST still abort fail-closed.
        script = """
import torch
from tessera.multi_term_nvfp4 import nvfp4_multi_term_routed_moe, quantize_nvfp4_multi_term
x = torch.ones(4, 2048, dtype=torch.bfloat16, device="cuda")
x[1, 17] = float("nan")
pad = torch.tensor([False, False, True, True], dtype=torch.bool, device="cuda")
ids = torch.zeros(4, 4, dtype=torch.int32, device="cuda")
weights = torch.full((4, 4), 0.25, dtype=torch.float32, device="cuda")
wq13 = torch.zeros(2, 128, 1024, dtype=torch.uint8, device="cuda")
ws13 = torch.zeros(2, 128, 128, dtype=torch.uint8, device="cuda")
wg13 = torch.ones(2, dtype=torch.float32, device="cuda")
wq2 = torch.zeros(2, 2048, 32, dtype=torch.uint8, device="cuda")
ws2 = torch.zeros(2, 2048, 4, dtype=torch.uint8, device="cuda")
wg2 = torch.ones(2, dtype=torch.float32, device="cuda")
nvfp4_multi_term_routed_moe(x, ids, weights, (wq13, ws13, wg13), (wq2, ws2, wg2), 2, is_padding=pad)
torch.cuda.synchronize()
"""
        run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
        assert run.returncode != 0
        assert "x must be finite" in run.stderr, run.stderr


@pytest.mark.parametrize("m", [1, 4, 8])
@pytest.mark.parametrize("terms", [1, 2])
def test_routed_moe_cudagraph_capture_and_replay(m, terms):
    from tessera.multi_term_nvfp4 import nvfp4_multi_term_routed_moe

    rng = torch.Generator().manual_seed(700 + m * 10 + terms)
    k, n, experts, top_k = 2048, 1792, 8, 4
    w13, w2 = _make_routed_weights(experts, k, n, rng)

    x_buf = torch.full((m, k), float("nan"), dtype=torch.bfloat16, device="cuda")
    ids_buf = torch.zeros((m, top_k), dtype=torch.int32, device="cuda")
    w_buf = torch.full((m, top_k), float("nan"), dtype=torch.float32, device="cuda")
    pad_buf = torch.ones(m, dtype=torch.bool, device="cuda")

    # Warmup on side stream before capture, matching vLLM capture protocol with all-padded NaN buffers.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _ = nvfp4_multi_term_routed_moe(x_buf, ids_buf, w_buf, w13, w2, terms, is_padding=pad_buf)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_buf = nvfp4_multi_term_routed_moe(x_buf, ids_buf, w_buf, w13, w2, terms, is_padding=pad_buf)

    # Replay 1: all active tokens with fresh inputs and varied expert assignments.
    x1 = torch.randn(m, k, generator=rng).bfloat16().cuda()
    ids1 = torch.randint(0, experts, (m, top_k), generator=rng, dtype=torch.int32).cuda()
    w1 = torch.softmax(torch.randn(m, top_k, generator=rng), dim=-1).cuda()
    pad1 = torch.zeros(m, dtype=torch.bool, device="cuda")
    x_buf.copy_(x1)
    ids_buf.copy_(ids1)
    w_buf.copy_(w1)
    pad_buf.copy_(pad1)
    graph.replay()
    expected1 = nvfp4_multi_term_routed_moe(x1, ids1, w1, w13, w2, terms, is_padding=pad1)
    assert torch.equal(out_buf, expected1)

    # Replay 2: different experts + partial padding (with NaNs in padded tail).
    x2 = torch.randn(m, k, generator=rng).bfloat16().cuda()
    ids2 = torch.randint(0, experts, (m, top_k), generator=rng, dtype=torch.int32).cuda()
    w2_in = torch.softmax(torch.randn(m, top_k, generator=rng), dim=-1).cuda()
    pad2 = torch.zeros(m, dtype=torch.bool, device="cuda")
    if m > 1:
        pad2[-1] = True
        x2[-1] = float("nan")
        w2_in[-1] = float("nan")
    x_buf.copy_(x2)
    ids_buf.copy_(ids2)
    w_buf.copy_(w2_in)
    pad_buf.copy_(pad2)
    graph.replay()
    expected2 = nvfp4_multi_term_routed_moe(x2, ids2, w2_in, w13, w2, terms, is_padding=pad2)
    assert torch.equal(out_buf, expected2)


def test_routed_moe_sass_zero_spills():
    import re
    import shutil
    import subprocess
    from pathlib import Path
    from torch.utils.cpp_extension import CUDA_HOME
    from tessera.multi_term_nvfp4 import _extension

    dump = shutil.which("cuobjdump") or str(Path(CUDA_HOME) / "bin/cuobjdump")
    sass = subprocess.check_output([dump, "-sass", _extension().__file__], text=True)
    funcs = sass.split("Function : ")[1:]
    assert funcs, "no SM121a kernels found in SASS"
    for kernel in funcs:
        header = kernel.splitlines()[0]
        assert not re.search(r"\b(?:LDL|STL)\b", kernel), f"{header} spills to local memory"
    routed = [s for s in funcs if "routed_proj" in s.splitlines()[0]]
    assert routed, "no routed_proj kernels found in SASS"
    headers = "\n".join(s.partition("\n")[0] for s in routed)
    names = subprocess.check_output(["c++filt"], input=headers, text=True)
    for kernel in ("routed_proj_grouped", "routed_proj_grouped_bk256"):
        # Both stages serve T1 and T2. Only T2 can count both executed terms.
        for stage in ("false", "true"):
            for terms, counted in ((1, "false"), (2, "false"), (2, "true")):
                assert f"{kernel}<{terms}, {stage}, {counted}>" in names
    for kernel in routed:
        header = kernel.splitlines()[0]
        assert "OMMA.SF.16864" in kernel, f"{header} missing OMMA.SF.16864"
        assert not re.search(r"\bLDG\.E\.U8\b", kernel), f"{header} compiled byte loads for packed words"
    quant_vec8 = [s for s in funcs if "quantize_vec8" in s.splitlines()[0]]
    assert len(quant_vec8) == 5, f"expected 5 quantize_vec8 kernels, found {len(quant_vec8)}"
    reduce_vec8 = [s for s in funcs if "reduce_topk_inv_vec8" in s.splitlines()[0]]
    assert len(reduce_vec8) == 2, f"expected 2 reduce_topk_inv_vec8 kernels, found {len(reduce_vec8)}"
    quant_high_occ = [
        s for s in funcs
        if "quantize_pairs" in s.splitlines()[0]
        and re.search(r"ILi(?:1792ELi224|2048ELi256)", s.splitlines()[0])
    ]
    assert quant_high_occ, "no high-occupancy quantize_pairs (224/256 lanes) kernels found in SASS"


@pytest.mark.parametrize("m,k,n,experts,top_k,terms,skew_expert0,alt_dtypes", [
    (128, 2048, 1792, 32, 4, 1, 0, False),
    (128, 2048, 1792, 32, 4, 2, 0, False),
    (256, 2048, 1792, 32, 4, 2, 0, False),
    (33, 256, 256, 2, 4, 1, 105, False),
    (33, 256, 256, 2, 4, 2, 105, False),
    (52, 256, 256, 2, 4, 1, 201, False),
    (64, 256, 256, 4, 2, 1, 0, True),
    (64, 256, 256, 4, 2, 2, 0, True),
])
def test_routed_moe_grouped_prefill_parity(m, k, n, experts, top_k, terms, skew_expert0, alt_dtypes):
    from tessera.multi_term_nvfp4 import (
        nvfp4_multi_term_routed_moe, nvfp4_multi_term_routed_moe_reference,
    )

    rng = torch.Generator().manual_seed(50000 + m * 17 + k + n + terms)
    x = torch.randn(m, k, generator=rng).bfloat16().cuda()
    if skew_expert0:
        # Force multi-group splitting on expert 0 (>96 routes for T=2, >192 routes and chunk idx >= 8 for T=1).
        flat_ids = torch.zeros(m * top_k, dtype=torch.int32)
        flat_ids[skew_expert0:] = 1
        perm = torch.randperm(m * top_k, generator=rng)
        topk_ids = flat_ids[perm].view(m, top_k).contiguous().cuda()
    else:
        id_dtype = torch.int64 if alt_dtypes else torch.int32
        topk_ids = torch.randint(0, experts, (m, top_k), generator=rng, dtype=id_dtype).cuda()
    w_dtype = torch.bfloat16 if alt_dtypes else torch.float32
    topk_weights = torch.softmax(torch.randn(m, top_k, generator=rng), dim=-1).to(w_dtype).cuda()
    w13, w2 = _make_routed_weights(experts, k, n, rng, per_expert_scale=not alt_dtypes)

    actual = nvfp4_multi_term_routed_moe(x, topk_ids, topk_weights, w13, w2, terms)
    expected = nvfp4_multi_term_routed_moe_reference(x, topk_ids, topk_weights, w13, w2, terms)
    assert actual.shape == (m, k) and actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


def test_routed_moe_grouped_prefill_dispatch():
    from tessera.multi_term_nvfp4 import (
        nvfp4_multi_term_routed_moe, nvfp4_multi_term_routed_moe_reference,
    )

    def kernel_names(fn):
        fn()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        return [ev.key for ev in prof.key_averages() if ev.device_time_total > 0]

    lfm_cache = {}
    def make_case(m, k, n, experts, top_k, seed):
        rng = torch.Generator().manual_seed(seed)
        x = torch.randn(m, k, generator=rng).bfloat16().cuda()
        ids = torch.randint(0, experts, (m, top_k), generator=rng, dtype=torch.int32).cuda()
        weights = torch.softmax(torch.randn(m, top_k, generator=rng), dim=-1).cuda()
        key = (experts, k, n)
        if key not in lfm_cache:
            lfm_cache[key] = _make_routed_weights(experts, k, n, torch.Generator().manual_seed(51999 + experts + k + n))
        w13, w2 = lfm_cache[key]
        return x, ids, weights, w13, w2

    # Positive controls (BK=256 fused SwiGLU): 2*M*top_k >= experts*capacity(T) -> routed_proj_grouped_bk256 + reduce_topk_inv_vec8.
    for idx, (m, k, n, experts, top_k, terms) in enumerate([
        (32, 2048, 1792, 32, 4, 2),
        (64, 2048, 1792, 32, 4, 1),
        (64, 2048, 1792, 32, 4, 2),
        (128, 2048, 1792, 32, 4, 1),
        (128, 2048, 1792, 32, 4, 2),
    ]):
        x, ids, weights, w13, w2 = make_case(m, k, n, experts, top_k, 52000 + idx)
        names = kernel_names(lambda: nvfp4_multi_term_routed_moe(x, ids, weights, w13, w2, terms))
        assert any("routed_proj_grouped_bk256" in name for name in names), (
            f"expected routed_proj_grouped_bk256 for M={m} T={terms}, launched={names}"
        )
        if m > 32:
            assert any("quantize_vec8" in name for name in names), (
                f"expected quantize_vec8 for M={m} T={terms}, launched={names}"
            )
        assert any("reduce_topk_inv_vec8" in name for name in names), (
            f"expected reduce_topk_inv_vec8 for M={m} T={terms}, launched={names}"
        )

    # Positive controls (BK=128 fallback): K or N is multiple of 128 but not 256 -> must launch routed_proj_grouped< (not bk256).
    for idx, (m, k, n, experts, top_k, terms) in enumerate([
        (64, 128, 128, 2, 4, 2),
        (64, 384, 256, 2, 4, 2),
        (64, 256, 384, 2, 4, 2),
        (33, 128, 7168, 1, 1, 2),
    ]):
        x, ids, weights, w13, w2 = make_case(m, k, n, experts, top_k, 52500 + idx)
        names = kernel_names(lambda: nvfp4_multi_term_routed_moe(x, ids, weights, w13, w2, terms))
        assert any("routed_proj_grouped<" in name for name in names), (
            f"expected BK=128 routed_proj_grouped fallback for K={k} N={n}, launched={names}"
        )
        if n == 7168:
            assert any("quantize_pairs<7168,448,true" in name.replace(" ", "") for name in names), names
        assert not any("routed_proj_grouped_bk256" in name for name in names), (
            f"unexpected bk256 launch for K={k} N={n}, launched={names}"
        )
        actual = nvfp4_multi_term_routed_moe(x, ids, weights, w13, w2, terms)
        expected = nvfp4_multi_term_routed_moe_reference(x, ids, weights, w13, w2, terms)
        assert torch.equal(actual, expected)

    # 4-byte-aligned (non-16-byte) w13_sf with 16-byte-aligned w13_q must fall back from bk256 to BK=128 grouped and stay bit-exact.
    x, ids, weights, w13, w2 = make_case(64, 256, 256, 2, 4, 52800)
    sf_buf = torch.empty(w13[1].numel() + 4, dtype=torch.uint8, device="cuda")
    w13_sf_unaligned = sf_buf[4:].view(w13[1].shape).copy_(w13[1])
    assert w13_sf_unaligned.data_ptr() % 4 == 0 and w13_sf_unaligned.data_ptr() % 16 != 0
    w13_sf_off = (w13[0], w13_sf_unaligned, w13[2])
    names = kernel_names(lambda: nvfp4_multi_term_routed_moe(x, ids, weights, w13_sf_off, w2, 2))
    assert any("routed_proj_grouped<" in name for name in names), f"expected BK=128 fallback on 4B-aligned w13_sf: {names}"
    assert not any("routed_proj_grouped_bk256" in name for name in names), f"launched bk256 on 4B-aligned w13_sf: {names}"
    assert torch.equal(
        nvfp4_multi_term_routed_moe(x, ids, weights, w13_sf_off, w2, 2),
        nvfp4_multi_term_routed_moe_reference(x, ids, weights, w13_sf_off, w2, 2),
    )

    # Negative controls: predicate false -> must stay on routed_proj and never launch routed_proj_grouped.
    for idx, (m, k, n, experts, top_k, terms) in enumerate([
        (1, 2048, 1792, 32, 4, 2),
        (4, 2048, 1792, 32, 4, 2),
        (16, 2048, 1792, 32, 4, 2),
        (32, 2048, 1792, 32, 4, 1),
        (32, 128, 128, 32, 4, 2),
        (64, 256, 256, 2, 4, 3),
        (64, 256, 192, 2, 4, 2),
        (64, 192, 256, 2, 4, 2),
    ]):
        x, ids, weights, w13, w2 = make_case(m, k, n, experts, top_k, 53000 + idx)
        names = kernel_names(lambda: nvfp4_multi_term_routed_moe(x, ids, weights, w13, w2, terms))
        assert not any("routed_proj_grouped" in name for name in names), (
            f"unexpected routed_proj_grouped for M={m} K={k} N={n} T={terms}, launched={names}"
        )
        assert any("routed_proj<" in name for name in names), (
            f"expected routed_proj fallback for M={m} K={k} N={n} T={terms}, launched={names}"
        )

    # Unaligned 4-byte (non-16-byte) w13_q view must fall back to routed_proj and stay bit-exact.
    x, ids, weights, w13, w2 = make_case(64, 256, 256, 2, 4, 54000)
    buf = torch.empty(w13[0].numel() + 4, dtype=torch.uint8, device="cuda")
    w13_q_unaligned = buf[4:].view(w13[0].shape).copy_(w13[0])
    assert w13_q_unaligned.data_ptr() % 4 == 0 and w13_q_unaligned.data_ptr() % 16 != 0
    w13_unaligned = (w13_q_unaligned, w13[1], w13[2])
    names = kernel_names(lambda: nvfp4_multi_term_routed_moe(x, ids, weights, w13_unaligned, w2, 2))
    assert not any("routed_proj_grouped" in name for name in names), f"launched grouped on 4B-aligned w13_q: {names}"
    assert any("routed_proj<" in name for name in names)
    actual = nvfp4_multi_term_routed_moe(x, ids, weights, w13_unaligned, w2, 2)
    expected = nvfp4_multi_term_routed_moe_reference(x, ids, weights, w13_unaligned, w2, 2)
    assert torch.equal(actual, expected)

    # Unaligned 4-byte-offset x at rows > 32 must fall back from quantize_vec8 to quantize_pairs and stay bit-exact.
    x_big = torch.randn(64, 2048, generator=torch.Generator().manual_seed(54100)).bfloat16().cuda()
    x_buf = torch.empty(x_big.numel() + 2, dtype=torch.bfloat16, device="cuda")
    x_unaligned = x_buf[2:].view(x_big.shape).copy_(x_big)
    assert x_unaligned.data_ptr() % 4 == 0 and x_unaligned.data_ptr() % 16 != 0
    q_names = kernel_names(lambda: quantize_nvfp4_multi_term_cuda(x_unaligned, 2))
    assert not any("quantize_vec8" in name for name in q_names), f"launched quantize_vec8 on 4B-aligned x: {q_names}"
    assert any("quantize_pairs" in name for name in q_names)
    gpu_q = quantize_nvfp4_multi_term_cuda(x_unaligned, 2)
    cpu_q = quantize_nvfp4_multi_term(x_big.cpu(), 2)
    assert all(torch.equal(a.cpu(), b) for a, b in zip(gpu_q, cpu_q))


def test_routed_moe_grouped_prefill_padding_cudagraph_and_nonfinite():
    import subprocess
    import sys
    from tessera.multi_term_nvfp4 import (
        nvfp4_multi_term_routed_moe, nvfp4_multi_term_routed_moe_reference,
    )

    rng = torch.Generator().manual_seed(51282)
    m, k, n, experts, top_k, terms = 128, 2048, 1792, 32, 4, 2
    w13, w2 = _make_routed_weights(experts, k, n, rng)
    counter = torch.zeros(4, dtype=torch.int64, device="cuda")

    x_buf = torch.full((m, k), float("nan"), dtype=torch.bfloat16, device="cuda")
    ids_buf = torch.randint(0, experts, (m, top_k), generator=rng, dtype=torch.int32).cuda()
    w_buf = torch.full((m, top_k), float("nan"), dtype=torch.float32, device="cuda")
    pad_buf = torch.ones(m, dtype=torch.bool, device="cuda")

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        out_warm = nvfp4_multi_term_routed_moe(
            x_buf, ids_buf, w_buf, w13, w2, terms, is_padding=pad_buf, call_counter=counter,
        )
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.equal(out_warm, torch.zeros_like(x_buf))
    assert counter.cpu().tolist() == [0, 0, 0, 1]

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_buf = nvfp4_multi_term_routed_moe(
            x_buf, ids_buf, w_buf, w13, w2, terms, is_padding=pad_buf, call_counter=counter,
        )
    assert counter.cpu().tolist() == [0, 0, 0, 1]

    # Replay 1: all 128 active tokens on grouped prefill path.
    x1 = torch.randn(m, k, generator=rng).bfloat16().cuda()
    ids1 = torch.randint(0, experts, (m, top_k), generator=rng, dtype=torch.int32).cuda()
    w1 = torch.softmax(torch.randn(m, top_k, generator=rng), dim=-1).cuda()
    pad1 = torch.zeros(m, dtype=torch.bool, device="cuda")
    x_buf.copy_(x1)
    ids_buf.copy_(ids1)
    w_buf.copy_(w1)
    pad_buf.copy_(pad1)
    graph.replay()
    expected1 = nvfp4_multi_term_routed_moe_reference(x1, ids1, w1, w13, w2, terms, is_padding=pad1)
    assert torch.equal(out_buf, expected1)
    assert counter.cpu().tolist() == [1, m, m * terms, 1]

    # Replay 2: mixed active (73) + NaN-poisoned padded tail (55) on grouped prefill path.
    x2 = torch.randn(m, k, generator=rng).bfloat16().cuda()
    ids2 = torch.randint(0, experts, (m, top_k), generator=rng, dtype=torch.int32).cuda()
    w2_in = torch.softmax(torch.randn(m, top_k, generator=rng), dim=-1).cuda()
    pad2 = torch.zeros(m, dtype=torch.bool, device="cuda")
    pad2[73:] = True
    x2[73:] = float("nan")
    w2_in[73:] = float("inf")
    x_buf.copy_(x2)
    ids_buf.copy_(ids2)
    w_buf.copy_(w2_in)
    pad_buf.copy_(pad2)
    graph.replay()
    expected2 = nvfp4_multi_term_routed_moe_reference(x2, ids2, w2_in, w13, w2, terms, is_padding=pad2)
    assert torch.equal(out_buf, expected2)
    assert torch.equal(out_buf[73:], torch.zeros_like(out_buf[73:]))
    assert counter.cpu().tolist() == [2, m + 73, (m + 73) * terms, 1]

    # Active row with NaN on grouped prefill path MUST still abort fail-closed.
    script = """
import torch
from tessera.multi_term_nvfp4 import nvfp4_multi_term_routed_moe
x = torch.ones(128, 2048, dtype=torch.bfloat16, device="cuda")
x[72, 17] = float("nan")
pad = torch.zeros(128, dtype=torch.bool, device="cuda")
pad[73:] = True
ids = torch.zeros(128, 4, dtype=torch.int32, device="cuda")
weights = torch.full((128, 4), 0.25, dtype=torch.float32, device="cuda")
wq13 = torch.zeros(2, 256, 1024, dtype=torch.uint8, device="cuda")
ws13 = torch.zeros(2, 256, 128, dtype=torch.uint8, device="cuda")
wg13 = torch.ones(2, dtype=torch.float32, device="cuda")
wq2 = torch.zeros(2, 2048, 64, dtype=torch.uint8, device="cuda")
ws2 = torch.zeros(2, 2048, 8, dtype=torch.uint8, device="cuda")
wg2 = torch.ones(2, dtype=torch.float32, device="cuda")
nvfp4_multi_term_routed_moe(x, ids, weights, (wq13, ws13, wg13), (wq2, ws2, wg2), 2, is_padding=pad)
torch.cuda.synchronize()
"""
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert run.returncode != 0
    assert "x must be finite" in run.stderr, run.stderr


@pytest.mark.parametrize("width", [128, 256])
@pytest.mark.parametrize("m", [4, 64])
@pytest.mark.parametrize("terms", [1, 2])
def test_routed_moe_epilogue_exact_boundaries(width, m, terms):
    import struct
    from tessera.multi_term_nvfp4 import (
        nvfp4_multi_term_routed_moe, nvfp4_multi_term_routed_moe_reference,
    )

    k, n, experts, top_k = width, width, 2, 2
    x = torch.zeros((m, k), dtype=torch.bfloat16, device="cuda")
    # Row 0: tiny subnormal-quotient regime (exercises FP64 scale fallback).
    x[0, :] = 2.0 ** -90
    # Row 1: large dynamic-range two-term residual cancellation.
    x[1, 0] = 2688.0
    x[1, 16] = 1.0 + 1.0 / 256.0
    x[1, 17] = -(1.0 + 1.0 / 256.0)
    # Remaining rows: varied random magnitudes plus an exact zero row.
    rng = torch.Generator().manual_seed(6000 + width + m * 10 + terms)
    x[2:, :] = torch.randn(m - 2, k, generator=rng).bfloat16().cuda()
    x[-1, :] = 0.0

    ids = torch.zeros((m, top_k), dtype=torch.int32, device="cuda")
    ids[:, 1] = 1
    weights = torch.full((m, top_k), 0.5, dtype=torch.float32, device="cuda")

    w13_q = torch.full((experts, 2 * n, k // 2), 0x77, dtype=torch.uint8, device="cuda")
    w13_s = torch.full((experts, 2 * n, k // 16), 0x7e, dtype=torch.uint8, device="cuda")
    w13_g = torch.ones((experts, 2 * n), dtype=torch.float32, device="cuda")
    # Mix subnormal scale, zero scale, and normal scale across columns.
    w13_g[0, :32] = 2.0 ** -60
    w13_g[0, 32:64] = 0.0
    w13_g[1, :] = 2.0 ** -15

    w2_q = torch.full((experts, k, n // 2), 0x22, dtype=torch.uint8, device="cuda")
    w2_s = torch.full((experts, k, n // 16), 0x38, dtype=torch.uint8, device="cuda")
    w2_g = torch.ones((experts, k), dtype=torch.float32, device="cuda")
    w2_g[0, :32] = 2.0 ** -55
    w2_g[1, :32] = 0.0

    actual = nvfp4_multi_term_routed_moe(x, ids, weights, (w13_q, w13_s, w13_g), (w2_q, w2_s, w2_g), terms)
    expected = nvfp4_multi_term_routed_moe_reference(x, ids, weights, (w13_q, w13_s, w13_g), (w2_q, w2_s, w2_g), terms)
    assert torch.equal(actual, expected)

    if m >= 64:
        # Exercise silu_mul_bf16_exact saturation boundaries directly with single-code weights
        # so gate[0] lands on each boundary value and up[0] = +/-1.0 without cancellation.
        silu_vals = [-100.0, -90.0, -89.0, -88.5, -20.0, -1.0, -0.0, 0.0, 1.0, 17.0, 17.5, 18.0, 18.5, 100.0]
        x_silu = torch.zeros((m, k), dtype=torch.bfloat16, device="cuda")
        for idx_s, sv in enumerate(silu_vals):
            x_silu[2 * idx_s, 0] = sv
            x_silu[2 * idx_s, 16] = 1.0
            x_silu[2 * idx_s + 1, 0] = sv
            x_silu[2 * idx_s + 1, 16] = -1.0
        s_ids = torch.zeros((m, top_k), dtype=torch.int32, device="cuda")
        s_weights = torch.full((m, top_k), 0.5, dtype=torch.float32, device="cuda")
        s_w13_q = torch.zeros((experts, 2 * n, k // 2), dtype=torch.uint8, device="cuda")
        s_w13_q[0, 0, 0] = 0x02   # gate[0] = 1.0 * x[0] = sv
        s_w13_q[0, n, 8] = 0x02   # up[0]   = 1.0 * x[16] = +/-1.0
        s_w13_s = torch.full((experts, 2 * n, k // 16), 0x38, dtype=torch.uint8, device="cuda")
        s_w13_g = torch.ones((experts, 2 * n), dtype=torch.float32, device="cuda")
        s_w2_q = torch.zeros((experts, k, n // 2), dtype=torch.uint8, device="cuda")
        s_w2_q[0, 0, 0] = 0x02    # out[0]  = 1.0 * silu(gate[0]) * up[0]
        s_w2_s = torch.full((experts, k, n // 16), 0x38, dtype=torch.uint8, device="cuda")
        s_w2_g = torch.ones((experts, k), dtype=torch.float32, device="cuda")
        actual_silu = nvfp4_multi_term_routed_moe(
            x_silu, s_ids, s_weights, (s_w13_q, s_w13_s, s_w13_g), (s_w2_q, s_w2_s, s_w2_g), terms,
        )
        expected_silu = nvfp4_multi_term_routed_moe_reference(
            x_silu, s_ids, s_weights, (s_w13_q, s_w13_s, s_w13_g), (s_w2_q, s_w2_s, s_w2_g), terms,
        )
        assert torch.equal(actual_silu, expected_silu)
        idx_18 = silu_vals.index(18.0)
        idx_m89 = silu_vals.index(-89.0)
        assert actual_silu[2 * idx_18, 0].item() == pytest.approx(18.0, rel=0.05)
        assert actual_silu[2 * idx_18 + 1, 0].item() == pytest.approx(-18.0, rel=0.05)
        assert actual_silu[2 * idx_m89, 0].item() < 0.0
        assert actual_silu[2 * idx_m89 + 1, 0].item() == -actual_silu[2 * idx_m89, 0].item()

    # Direct synthetic BF16 midpoint tie-flip witness across decode (M=4 with T=1 or width=128)
    # and grouped prefill (M=4 with T=2 & width=256, and M=64 on BK=128 & BK=256):
    # With x[:, 0] = 5.0 (a0 = 2688/5 = 537.5999755859375, d0 = 2688.0) and w = 0x3e4d9999 (~0.2007812411),
    # naive FP32 (d0*w)*(1/a0) lands on the exact BF16 tie 1.00390625 (0x8000) and rounds to 1.0 (0x3f80),
    # whereas exact FP64 gives 1.003906250886974 and rounds up to 1.0078125 (0x3f81).
    w_tie = struct.unpack("<f", struct.pack("<I", 0x3E4D9999))[0]
    x_mid = torch.zeros((m, k), dtype=torch.bfloat16, device="cuda")
    x_mid[:, 0] = 5.0
    m_ids = torch.zeros((m, top_k), dtype=torch.int32, device="cuda")
    m_weights = torch.full((m, top_k), 0.5, dtype=torch.float32, device="cuda")
    m_w13_q = torch.zeros((experts, 2 * n, k // 2), dtype=torch.uint8, device="cuda")
    m_w13_q[0, 0, 0] = 0x02   # gate[0] = 1.0 * x[0]
    m_w13_q[0, n, 0] = 0x02   # up[0]   = 1.0 * x[0]
    m_w13_s = torch.full((experts, 2 * n, k // 16), 0x38, dtype=torch.uint8, device="cuda")
    m_w13_g = torch.ones((experts, 2 * n), dtype=torch.float32, device="cuda")
    m_w13_g[0, 0] = w_tie
    m_w2_q = torch.zeros((experts, k, n // 2), dtype=torch.uint8, device="cuda")
    m_w2_q[0, 0, 0] = 0x02    # out[0]  = 1.0 * inter[0]
    m_w2_s = torch.full((experts, k, n // 16), 0x38, dtype=torch.uint8, device="cuda")
    m_w2_g = torch.ones((experts, k), dtype=torch.float32, device="cuda")
    actual_mid = nvfp4_multi_term_routed_moe(
        x_mid, m_ids, m_weights, (m_w13_q, m_w13_s, m_w13_g), (m_w2_q, m_w2_s, m_w2_g), terms,
    )
    expected_mid = nvfp4_multi_term_routed_moe_reference(
        x_mid, m_ids, m_weights, (m_w13_q, m_w13_s, m_w13_g), (m_w2_q, m_w2_s, m_w2_g), terms,
    )
    assert torch.equal(actual_mid, expected_mid)


@pytest.mark.parametrize("k", [1024, 1792, 2048, 4096, 7168])
@pytest.mark.parametrize("terms", [1, 2, 3, 4])
def test_quantize_vec8_prefill_parity_and_edges(k, terms):
    rng = torch.Generator().manual_seed(61000 + k + terms)
    x = torch.randn(64, k, generator=rng).bfloat16()
    x[0, :] = 0.0
    x[1, 0] = 2.0 ** -133
    x[1, 1] = -0.0
    x[2, :16] = torch.tensor([0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5.0, -6.0] * 2, dtype=torch.bfloat16)
    x[2, 16] = 2688.0
    x[3, 0] = 3.0e38
    x_cuda = x.cuda()
    assert x_cuda.data_ptr() % 16 == 0
    if terms == 2:
        quantize_nvfp4_multi_term_cuda(x_cuda, terms)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            quantize_nvfp4_multi_term_cuda(x_cuda, terms)
            torch.cuda.synchronize()
        launched = [ev.key for ev in prof.key_averages() if ev.device_time_total > 0]
        assert any(f"quantize_vec8<{k}>" in name for name in launched), (
            f"expected quantize_vec8<{k}> dispatch for K={k}, launched={launched}"
        )
    cpu = quantize_nvfp4_multi_term(x, terms)
    gpu = quantize_nvfp4_multi_term_cuda(x_cuda, terms)
    assert all(torch.equal(a.cpu(), b) for a, b in zip(gpu, cpu))
    if k == 7168:
        for offset in (1, 2):  # Scalar and bfloat162 loads, neither aligned for uint4.
            storage = x_cuda.new_empty(x.numel() + offset)
            view = storage[offset:].view_as(x_cuda).copy_(x_cuda)
            assert view.data_ptr() % 16 == 2 * offset
            gpu = quantize_nvfp4_multi_term_cuda(view, terms)
            assert all(torch.equal(a.cpu(), b) for a, b in zip(gpu, cpu))


@pytest.mark.parametrize("m", [1, 4])
@pytest.mark.parametrize("terms", [1, 2])
def test_routed_moe_call_counter_eager_and_cudagraph(m, terms):
    from tessera.multi_term_nvfp4 import nvfp4_multi_term_routed_moe

    rng = torch.Generator().manual_seed(900 + m * 10 + terms)
    k, n, experts, top_k = 2048, 1792, 8, 4
    w13, w2 = _make_routed_weights(experts, k, n, rng)
    counter = torch.zeros(4, dtype=torch.int64, device="cuda")

    x_buf = torch.full((m, k), float("nan"), dtype=torch.bfloat16, device="cuda")
    ids_buf = torch.randint(0, experts, (m, top_k), generator=rng, dtype=torch.int32).cuda()
    w_buf = torch.softmax(torch.randn(m, top_k, generator=rng), dim=-1).cuda()
    pad_buf = torch.ones(m, dtype=torch.bool, device="cuda")

    # Eager all-padded call increments padded_calls only.
    nvfp4_multi_term_routed_moe(x_buf, ids_buf, w_buf, w13, w2, terms, is_padding=pad_buf, call_counter=counter)
    assert counter.cpu().tolist() == [0, 0, 0, 1]

    # Eager active call increments active calls, active tokens, and active token*terms.
    x_act = torch.randn(m, k, generator=rng).bfloat16().cuda()
    nvfp4_multi_term_routed_moe(x_act, ids_buf, w_buf, w13, w2, terms, call_counter=counter)
    assert counter.cpu().tolist() == [1, m, m * terms, 1]

    # CUDA graph capture on all-padded buffers + active & partial/padded replays.
    counter.zero_()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        nvfp4_multi_term_routed_moe(x_buf, ids_buf, w_buf, w13, w2, terms, is_padding=pad_buf, call_counter=counter)
    torch.cuda.current_stream().wait_stream(stream)
    assert counter.cpu().tolist() == [0, 0, 0, 1]

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_buf = nvfp4_multi_term_routed_moe(
            x_buf, ids_buf, w_buf, w13, w2, terms, is_padding=pad_buf, call_counter=counter,
        )
    # Capture does not execute kernels until replay.
    assert counter.cpu().tolist() == [0, 0, 0, 1]

    x_buf.copy_(x_act)
    pad_buf.zero_()
    graph.replay()
    assert counter.cpu().tolist() == [1, m, m * terms, 1]
    assert torch.equal(out_buf, nvfp4_multi_term_routed_moe(x_act, ids_buf, w_buf, w13, w2, terms))

    if m > 1:
        pad_buf.zero_()
        pad_buf[m // 2:] = True
        x_buf[m // 2:] = float("nan")
        graph.replay()
        active2 = m // 2
        assert counter.cpu().tolist() == [2, m + active2, (m + active2) * terms, 1]
    else:
        pad_buf.fill_(True)
        x_buf.fill_(float("nan"))
        graph.replay()
        assert counter.cpu().tolist() == [1, 1, terms, 2]


@pytest.mark.parametrize("bad_arg,match", [
    ("activation", "activation"),
    ("num_terms", "num_terms"),
    ("is_padding", "is_padding"),
    ("call_counter", "call_counter"),
    ("topk_ids", "topk_ids"),
    ("topk_weights", "topk_weights"),
    ("w13", "w13"),
    ("w2", "w2"),
])
def test_routed_moe_refuses_invalid_inputs(bad_arg, match):
    from tessera.multi_term_nvfp4 import nvfp4_multi_term_routed_moe

    x = torch.ones(2, 64, dtype=torch.bfloat16, device="cuda")
    topk_ids = torch.zeros(2, 2, dtype=torch.int32, device="cuda")
    topk_weights = torch.full((2, 2), 0.5, dtype=torch.float32, device="cuda")
    w13 = (torch.zeros(2, 128, 32, dtype=torch.uint8, device="cuda"),
           torch.zeros(2, 128, 4, dtype=torch.uint8, device="cuda"),
           torch.ones(2, dtype=torch.float32, device="cuda"))
    w2 = (torch.zeros(2, 64, 32, dtype=torch.uint8, device="cuda"),
          torch.zeros(2, 64, 4, dtype=torch.uint8, device="cuda"),
          torch.ones(2, dtype=torch.float32, device="cuda"))
    kw = dict(is_padding=None, activation="silu")
    terms = 2
    if bad_arg == "activation":
        kw["activation"] = "gelu"
    elif bad_arg == "num_terms":
        terms = 5
    elif bad_arg == "is_padding":
        kw["is_padding"] = torch.zeros(3, dtype=torch.bool, device="cuda")
    elif bad_arg == "call_counter":
        kw["call_counter"] = torch.zeros(4, dtype=torch.int32, device="cuda")
    elif bad_arg == "topk_ids":
        topk_ids = topk_ids.float()
    elif bad_arg == "topk_weights":
        topk_weights = topk_weights.double()
    elif bad_arg == "w13":
        w13 = (w13[0][:, :64, :], w13[1][:, :64, :], w13[2])
    elif bad_arg == "w2":
        w2 = (w2[0][:, :32, :], w2[1][:, :32, :], w2[2])
    with pytest.raises((ValueError, RuntimeError), match=match):
        nvfp4_multi_term_routed_moe(x, topk_ids, topk_weights, w13, w2, terms, **kw)


def test_no_dead_quantize_masked_export():
    from tessera.multi_term_nvfp4 import _extension

    assert not hasattr(_extension(), "quantize_masked")


def test_routed_moe_refuses_m_above_grid_limit():
    from tessera.multi_term_nvfp4 import _extension, nvfp4_multi_term_routed_moe

    ext = _extension()
    m, k, n, experts = 65536, 64, 64, 1
    x = torch.zeros((m, k), dtype=torch.bfloat16, device="cuda")
    ids = torch.zeros((m, 1), dtype=torch.int32, device="cuda")
    weights = torch.ones((m, 1), dtype=torch.float32, device="cuda")
    w13 = (torch.zeros((experts, 2 * n, k // 2), dtype=torch.uint8, device="cuda"),
           torch.zeros((experts, 2 * n, k // 16), dtype=torch.uint8, device="cuda"),
           torch.ones((experts, 2 * n), dtype=torch.float32, device="cuda"))
    w2 = (torch.zeros((experts, k, n // 2), dtype=torch.uint8, device="cuda"),
          torch.zeros((experts, k, n // 16), dtype=torch.uint8, device="cuda"),
          torch.ones((experts, k), dtype=torch.float32, device="cuda"))
    empty_pad = torch.empty(0, dtype=torch.bool, device="cuda")
    empty_cnt = torch.empty(0, dtype=torch.int64, device="cuda")

    with pytest.raises(RuntimeError, match=r"m must be <= 65535"):
        ext.routed_moe(x, ids, weights, *w13, *w2, 1, empty_pad, empty_cnt)
    with pytest.raises(ValueError, match=r"m must be <= 65535"):
        nvfp4_multi_term_routed_moe(x, ids, weights, w13, w2, 1)


@pytest.mark.parametrize("case,expected_err,expected_kernel", [
    ("oob_m1_neg", "topk_ids out of range", None),
    ("oob_m1_hi", "topk_ids out of range", None),
    ("oob_m4_neg", "topk_ids out of range", None),
    ("oob_m4_hi", "topk_ids out of range", None),
    ("nonfinite_swiglu", "x must be finite", "quantize_pairs"),
    ("nonfinite_swiglu_grouped", "x must be finite", "silu_mul_bf16_exact"),
    ("nonfinite_swiglu_grouped_bk128", "x must be finite", "quantize_pairs"),
    ("nonfinite_x_vec8", "x must be finite", "quantize_vec8"),
])
def test_routed_moe_traps_oob_topk_and_nonfinite_swiglu(case, expected_err, expected_kernel):
    import subprocess
    import sys

    script = """
import sys, torch
from tessera.multi_term_nvfp4 import nvfp4_multi_term_routed_moe, quantize_nvfp4_multi_term_cuda
case = sys.argv[1]
if case == "nonfinite_swiglu":
    x = torch.ones(1, 2048, dtype=torch.bfloat16, device="cuda")
    ids = torch.zeros(1, 4, dtype=torch.int32, device="cuda")
    weights = torch.full((1, 4), 0.25, dtype=torch.float32, device="cuda")
    w13 = (torch.full((2, 3584, 1024), 0x77, dtype=torch.uint8, device="cuda"),
           torch.full((2, 3584, 128), 0x7e, dtype=torch.uint8, device="cuda"),
           torch.full((2,), 1e38, dtype=torch.float32, device="cuda"))
    w2 = (torch.zeros(2, 2048, 896, dtype=torch.uint8, device="cuda"),
          torch.zeros(2, 2048, 112, dtype=torch.uint8, device="cuda"),
          torch.ones(2, dtype=torch.float32, device="cuda"))
    nvfp4_multi_term_routed_moe(x, ids, weights, w13, w2, 2)
elif case == "nonfinite_swiglu_grouped":
    # Grouped BK=256 fused-SwiGLU prefill path (M=128, E=32, top_k=4, T=2) with partial padding.
    x = torch.ones(128, 2048, dtype=torch.bfloat16, device="cuda")
    pad = torch.zeros(128, dtype=torch.bool, device="cuda")
    pad[73:] = True
    x[73:] = float("nan")
    ids = torch.zeros(128, 4, dtype=torch.int32, device="cuda")
    weights = torch.full((128, 4), 0.25, dtype=torch.float32, device="cuda")
    w13 = (torch.full((32, 3584, 1024), 0x77, dtype=torch.uint8, device="cuda"),
           torch.full((32, 3584, 128), 0x7e, dtype=torch.uint8, device="cuda"),
           torch.full((32,), 1e38, dtype=torch.float32, device="cuda"))
    w2 = (torch.zeros(32, 2048, 896, dtype=torch.uint8, device="cuda"),
          torch.zeros(32, 2048, 112, dtype=torch.uint8, device="cuda"),
          torch.ones(32, dtype=torch.float32, device="cuda"))
    nvfp4_multi_term_routed_moe(x, ids, weights, w13, w2, 2, is_padding=pad)
elif case == "nonfinite_swiglu_grouped_bk128":
    # Grouped BK=128 fallback path (K=384, N=1024) traps in quantize_pairs<1024, 256, true>.
    x = torch.ones(64, 384, dtype=torch.bfloat16, device="cuda")
    ids = torch.zeros(64, 4, dtype=torch.int32, device="cuda")
    weights = torch.full((64, 4), 0.25, dtype=torch.float32, device="cuda")
    w13 = (torch.full((2, 2048, 192), 0x77, dtype=torch.uint8, device="cuda"),
           torch.full((2, 2048, 24), 0x7e, dtype=torch.uint8, device="cuda"),
           torch.full((2,), 1e38, dtype=torch.float32, device="cuda"))
    w2 = (torch.zeros(2, 384, 512, dtype=torch.uint8, device="cuda"),
          torch.zeros(2, 384, 64, dtype=torch.uint8, device="cuda"),
          torch.ones(2, dtype=torch.float32, device="cuda"))
    nvfp4_multi_term_routed_moe(x, ids, weights, w13, w2, 2)
elif case == "nonfinite_x_vec8":
    x = torch.ones(64, 2048, dtype=torch.bfloat16, device="cuda")
    x[41, 19] = float("nan")
    quantize_nvfp4_multi_term_cuda(x, 2)
else:
    m = 1 if "m1" in case else 4
    x = torch.ones(m, 64, dtype=torch.bfloat16, device="cuda")
    ids = torch.zeros(m, 2, dtype=torch.int32, device="cuda")
    ids[-1, 1] = -1 if "neg" in case else 2
    weights = torch.full((m, 2), 0.5, dtype=torch.float32, device="cuda")
    w13 = (torch.zeros(2, 128, 32, dtype=torch.uint8, device="cuda"),
           torch.zeros(2, 128, 4, dtype=torch.uint8, device="cuda"),
           torch.ones(2, dtype=torch.float32, device="cuda"))
    w2 = (torch.zeros(2, 64, 32, dtype=torch.uint8, device="cuda"),
          torch.zeros(2, 64, 4, dtype=torch.uint8, device="cuda"),
          torch.ones(2, dtype=torch.float32, device="cuda"))
    nvfp4_multi_term_routed_moe(x, ids, weights, w13, w2, 2)
torch.cuda.synchronize()
"""
    run = subprocess.run([sys.executable, "-c", script, case], capture_output=True, text=True, timeout=120)
    assert run.returncode != 0
    assert expected_err in run.stderr, run.stderr
    if expected_kernel is not None:
        assert expected_kernel in run.stderr, run.stderr



@pytest.mark.parametrize("m,width", [(1, 64), (5, 64), (23, 128), (209, 256)])
def test_projection_counts_consumed_rows(m, width):
    from tessera.multi_term_nvfp4 import nvfp4_multi_term_routed_moe

    rng = torch.Generator().manual_seed(29)
    w13, w2 = _make_routed_weights(2, width, width, rng)
    x = torch.ones(m, width, dtype=torch.bfloat16, device="cuda")
    ids = torch.zeros(m, 2, dtype=torch.int32, device="cuda")
    weights = torch.full((m, 2), .5, device="cuda")
    pad = torch.arange(m, device="cuda") % 3 == 2
    counts = torch.zeros(4, dtype=torch.int64, device="cuda")
    graph = torch.cuda.CUDAGraph()
    for capture in (False, True):
        if capture:
            with torch.cuda.graph(graph):
                nvfp4_multi_term_routed_moe(x, ids, weights, w13, w2, 2,
                                            is_padding=pad, stage_counter=counts)
            counts.zero_()
            graph.replay()
        else:
            nvfp4_multi_term_routed_moe(x, ids, weights, w13, w2, 2,
                                        is_padding=pad, stage_counter=counts)
        expected = 2 * (m - m // 3)
        hi13, lo13, hi2, lo2 = counts.tolist()
        assert hi13 == hi2 == expected
        assert lo13 == lo2 == expected
    pad.fill_(True)
    counts.zero_()
    graph.replay()
    assert counts.tolist() == [0] * 4


@pytest.mark.parametrize("index,name", [(0, "x"), (1, "topk_ids"), (2, "topk_weights"),
                                        (3, "w13"), (4, "w13"), (5, "w13"),
                                        (6, "w2"), (7, "w2"), (8, "w2"), (11, "call_counter"),
                                        (12, "stage_counter")])
def test_native_routed_refuses_lazy_negative(index, name):
    from tessera.multi_term_nvfp4 import _extension

    w13, w2 = _make_routed_weights(1, 64, 64, torch.Generator().manual_seed(38),
                                   per_expert_scale=False)
    args = [torch.ones(1, 64, device="cuda", dtype=torch.bfloat16),
            torch.zeros(1, 1, device="cuda", dtype=torch.int32), torch.ones(1, 1, device="cuda"),
            *w13, *w2, 2, torch.zeros(1, device="cuda", dtype=torch.bool),
            torch.zeros(4, device="cuda", dtype=torch.int64)]
    args.append(torch.zeros_like(args[11]))
    args[index] = torch._neg_view(args[index])
    with pytest.raises(RuntimeError, match=name):
        _extension().routed_moe(*args)
