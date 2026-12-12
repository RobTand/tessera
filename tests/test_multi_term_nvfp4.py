import pytest
import torch

from tessera.e4m3_operands import E2M1_MMA_PLATFORMS
from tessera.multi_term_nvfp4 import dequantize_nvfp4_multi_term, quantize_nvfp4_multi_term


@pytest.mark.parametrize("token", (*E2M1_MMA_PLATFORMS, "sm_80", "sm_86", "sm_89", "gfx1201", None, ""))
def test_extension_platform_gate(monkeypatch, token):
    from tessera.serving import nvfp4_quant

    monkeypatch.setattr(nvfp4_quant, "probed_platform_token", lambda device, torch: token)
    loaded = []
    monkeypatch.setattr(nvfp4_quant, "_load", loaded.append)
    if token in E2M1_MMA_PLATFORMS:
        nvfp4_quant.extension()
        assert loaded == [token]
    else:
        with pytest.raises(ValueError, match="cannot run multi-term NVFP4"):
            nvfp4_quant.extension()
        assert loaded == []


def test_codes_scales_and_residuals():
    # With a row maximum of 2688 the input scale is exactly one.
    row = torch.zeros(64)
    row[:16] = torch.tensor([6, -6, .25, .75, 1.25, 1.75, 2.5, 3.5,
                             5, -5, -.25, -.75, -1.25, -1.75, -2.5, -3.5])
    row[16] = 2688
    row[32] = 6 * 2**-10  # UE4M3 underflow tie.
    x = torch.stack((row, torch.zeros_like(row), torch.randn(64, generator=torch.Generator().manual_seed(19))))
    q, sf, a = quantize_nvfp4_multi_term(x, 4)
    assert q.shape == (4, 3, 32)
    assert q[0, 0, :8].tolist() == [0xf7, 0x20, 0x42, 0x64, 0xe6, 0xa8, 0xca, 0xec]
    assert sf[0, 0].tolist() == [0x38, 0x7e, 0, 0]
    assert a[0, 0] == 1
    assert torch.all(q[:, 1] == 0) and torch.all(sf[:, 1] == 0)
    assert torch.all(a[:, 1] == 1)
    before = x.double().norm()
    for t in range(1, 5):
        prefix = quantize_nvfp4_multi_term(x, t)
        assert all(torch.equal(short, long[:t]) for short, long in zip(prefix, (q, sf, a)))
        after = (dequantize_nvfp4_multi_term(*prefix, dtype=torch.float64) - x).norm()
        assert after < before
        before = after


def test_tiny_rows():
    x = torch.tensor([2**-149, 2**-133, 2**-100], dtype=torch.float32)[:, None].repeat(1, 64)
    q, sf, a = quantize_nvfp4_multi_term(x, 4)
    assert torch.isfinite(a).all() and (a > 0).all()
    assert not q[:, 0].any() and not sf[:, 0].any()
    decoded = dequantize_nvfp4_multi_term(q, sf, a)
    assert torch.equal(decoded[0], torch.zeros_like(decoded[0]))
    assert torch.equal(decoded[2], x[2])


@pytest.mark.parametrize('x,terms,field', [
    (torch.empty(64), 1, '2-D'), (torch.empty(0, 64), 1, 'nonempty'),
    (torch.empty(2, 0), 1, 'nonempty'), (torch.empty(1, 65), 2, '64'),
    (torch.zeros(64, 2).T, 2, 'contiguous'), (torch.ones(1, 64).long(), 2, 'floating'),
    (torch.full((1, 64), float('inf')), 1, 'finite'), (torch.full((1, 64), float('nan')), 1, 'finite'),
    (torch.empty(1, 64), 5, 'num_terms'), (torch.empty(1, 64), True, 'num_terms'),
])
def test_refuses_input(x, terms, field):
    with pytest.raises(ValueError, match=field):
        quantize_nvfp4_multi_term(x, terms)


def test_reference_uses_fp32_with_fp64_default():
    x = torch.randn(4, 256, generator=torch.Generator().manual_seed(53)).bfloat16()
    before = quantize_nvfp4_multi_term(x, 4)
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        after = quantize_nvfp4_multi_term(x, 4)
    finally:
        torch.set_default_dtype(old)
    assert all(torch.equal(p, v) for p, v in zip(before, after))


def test_direct_bf16_rounding_at_midpoints():
    from tessera.multi_term_nvfp4 import round_fp64_to_bf16

    mid = torch.tensor([1 + 1/256, 1 + 3/256, 2**-134], dtype=torch.float64)
    above = torch.nextafter(mid, torch.full_like(mid, torch.inf))
    below = torch.nextafter(mid, torch.zeros_like(mid))
    values = torch.stack((below, mid, above))
    expected = torch.tensor([[1, 1+1/128, 0], [1, 1+2/128, 0], [1+1/128, 1+2/128, 2**-133]],
                            dtype=torch.bfloat16)
    for sign in (-1, 1):
        assert torch.equal(round_fp64_to_bf16(sign*values), sign*expected)


def test_quantize_cuda_signature_minimal():
    import inspect
    from tessera.multi_term_nvfp4 import quantize_nvfp4_multi_term_cuda

    assert tuple(inspect.signature(quantize_nvfp4_multi_term_cuda).parameters) == ("x", "num_terms")


def test_routed_moe_reference_and_padding_mask():
    import math
    from tessera.multi_term_nvfp4 import nvfp4_multi_term_routed_moe_reference

    # Independent hand-derived closed-form oracle using exact raw NVFP4 dyadic weights (sf=0x38 -> 1.0, wg=1.0).
    # Row 0: x[0, 0] = 2.0 (exact 1-term NVFP4), routed to experts [0, 2] with weights [0.75, 0.25].
    # Row 1: x[1, 0] = 2688.0, x[1, 16] = 1.0; term 1 encodes col 16 as 6 * (11/64) = 1.03125,
    #        and term 2 cancels the -1/32 residual exactly to 1.0. Routed to duplicate experts [1, 1].
    # Row 2: padded (NaN activations & weights) -> exact zeros.
    m, k, n, experts, top_k = 3, 64, 64, 3, 2
    x = torch.zeros((m, k), dtype=torch.bfloat16)
    x[0, 0] = 2.0
    x[1, 0] = 2688.0
    x[1, 16] = 1.0
    x[2, :] = float("nan")

    topk_ids = torch.tensor([[0, 2], [1, 1], [0, 1]], dtype=torch.int32)
    topk_weights = torch.tensor([[0.75, 0.25], [0.625, 0.375], [float("nan"), float("nan")]], dtype=torch.float32)
    is_padding = torch.tensor([False, False, True], dtype=torch.bool)

    w13_q = torch.zeros((experts, 2 * n, k // 2), dtype=torch.uint8)
    w13_s = torch.full((experts, 2 * n, k // 16), 0x38, dtype=torch.uint8)
    w13_g = torch.ones((experts,), dtype=torch.float32)
    # E2M1 codes: 0x01=0.5, 0x02=1.0, 0x03=1.5, 0x04=2.0, 0x05=3.0, 0x0a=-1.0, 0x0c=-2.0.
    w13_q[0, 0, 0] = 0x02    # expert 0 gate[0] <- 1.0 * x[0]
    w13_q[0, n, 0] = 0x04    # expert 0 up[0]   <- 2.0 * x[0]
    w13_q[1, 0, 8] = 0x02    # expert 1 gate[0] <- 1.0 * x[16]
    w13_q[1, n, 8] = 0x05    # expert 1 up[0]   <- 3.0 * x[16]
    w13_q[2, 0, 0] = 0x0a    # expert 2 gate[0] <- -1.0 * x[0]
    w13_q[2, n, 0] = 0x03    # expert 2 up[0]   <- 1.5 * x[0]
    w13 = (w13_q, w13_s, w13_g)

    w2_q = torch.zeros((experts, k, n // 2), dtype=torch.uint8)
    w2_s = torch.full((experts, k, n // 16), 0x38, dtype=torch.uint8)
    w2_g = torch.ones((experts,), dtype=torch.float32)
    w2_q[0, 0, 0] = 0x02     # expert 0 out[0] <- 1.0 * inter[0]
    w2_q[0, 1, 0] = 0x0c     # expert 0 out[1] <- -2.0 * inter[0]
    w2_q[1, 0, 0] = 0x04     # expert 1 out[0] <- 2.0 * inter[0]
    w2_q[2, 0, 0] = 0x02     # expert 2 out[0] <- 1.0 * inter[0]
    w2_q[2, 2, 0] = 0x01     # expert 2 out[2] <- 0.5 * inter[0]
    w2 = (w2_q, w2_s, w2_g)

    def bf16(val):
        return torch.tensor(val, dtype=torch.float32).bfloat16().float().item()

    def swiglu_bf16(g, u):
        return bf16((g / (1.0 + math.exp(-g))) * u)

    c0 = swiglu_bf16(2.0, 4.0)
    c2 = swiglu_bf16(-2.0, 3.0)
    c1_t2 = swiglu_bf16(1.0, 3.0)
    c1_t1 = swiglu_bf16(1.03125, 3.09375)

    expected_t2 = torch.zeros((m, k), dtype=torch.bfloat16)
    expected_t2[0, 0] = bf16(0.75 * c0 + 0.25 * c2)
    expected_t2[0, 1] = bf16(0.75 * (-2.0 * c0))
    expected_t2[0, 2] = bf16(0.25 * (0.5 * c2))
    expected_t2[1, 0] = bf16(0.625 * (2.0 * c1_t2) + 0.375 * (2.0 * c1_t2))

    counter = torch.zeros(4, dtype=torch.int64)
    actual_t2 = nvfp4_multi_term_routed_moe_reference(
        x, topk_ids, topk_weights, w13, w2, 2, is_padding=is_padding, call_counter=counter,
    )
    assert actual_t2.shape == (m, k) and actual_t2.dtype == torch.bfloat16
    assert torch.equal(actual_t2, expected_t2)
    assert counter.tolist() == [1, 2, 4, 0]

    # At terms=1, Row 1 keeps the 1-term quantization value 1.03125 (distinct from terms=2).
    actual_t1 = nvfp4_multi_term_routed_moe_reference(
        x, topk_ids, topk_weights, w13, w2, 1, is_padding=is_padding,
    )
    expected_row1_t1 = torch.zeros(k, dtype=torch.bfloat16)
    expected_row1_t1[0] = bf16(0.625 * (2.0 * c1_t1) + 0.375 * (2.0 * c1_t1))
    assert torch.equal(actual_t1[1], expected_row1_t1)
    assert not torch.equal(actual_t1[1], actual_t2[1])

    all_pad = torch.ones(m, dtype=torch.bool)
    zeros = nvfp4_multi_term_routed_moe_reference(
        x, topk_ids, topk_weights, w13, w2, 2, is_padding=all_pad, call_counter=counter,
    )
    assert torch.equal(zeros, torch.zeros_like(zeros))
    assert counter.tolist() == [1, 2, 4, 1]

    x_fin = x.clone()
    x_fin[2] = 0.0
    w_fin = topk_weights.clone()
    w_fin[2] = 0.5
    with pytest.raises(ValueError, match="finite"):
        nvfp4_multi_term_routed_moe_reference(x, topk_ids, w_fin, w13, w2, 2)
    with pytest.raises(ValueError, match="activation"):
        nvfp4_multi_term_routed_moe_reference(x_fin, topk_ids, w_fin, w13, w2, 2, activation="gelu")
    with pytest.raises(ValueError, match="is_padding"):
        nvfp4_multi_term_routed_moe_reference(x_fin, topk_ids, w_fin, w13, w2, 2,
                                              is_padding=torch.zeros(m, dtype=torch.int32))
    with pytest.raises(ValueError, match="call_counter"):
        nvfp4_multi_term_routed_moe_reference(x_fin, topk_ids, w_fin, w13, w2, 2,
                                              call_counter=torch.zeros(3, dtype=torch.int64))
    with pytest.raises(ValueError, match="out of range"):
        nvfp4_multi_term_routed_moe_reference(
            x_fin, torch.tensor([[0, 3], [0, 0], [0, 0]], dtype=torch.int32), w_fin, w13, w2, 2,
        )
    # B5: m > 65535 must be refused by name before launch (even when all-padded).
    x_big = torch.zeros((65536, k), dtype=torch.bfloat16)
    ids_big = torch.zeros((65536, 1), dtype=torch.int32)
    w_big = torch.ones((65536, 1), dtype=torch.float32)
    pad_big = torch.ones(65536, dtype=torch.bool)
    with pytest.raises(ValueError, match=r"m must be <= 65535"):
        nvfp4_multi_term_routed_moe_reference(x_big, ids_big, w_big, w13, w2, 1, is_padding=pad_big)


def test_nvfp4_refuses_to_build_in_retained_mode(monkeypatch, tmp_path):
    from torch.utils import cpp_extension
    from tessera.serving import nvfp4_quant

    monkeypatch.setenv("TESSERA_LOAD_BUILT", str(tmp_path))
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path))
    monkeypatch.setattr(cpp_extension, "load", lambda *a, **kw: pytest.fail("NVFP4 started a retained build"))
    monkeypatch.setattr(cpp_extension, "_get_build_directory",
                        lambda *a, **kw: pytest.fail("NVFP4 created a retained build directory"))
    with pytest.raises(RuntimeError, match="tessera_multi_term_nvfp4: TESSERA_LOAD_BUILT"):
        nvfp4_quant._load.__wrapped__("sm_121")
    name = nvfp4_quant.STOCK_NVFP4_MODULE_NAME
    assert not (tmp_path / f"{name}{nvfp4_quant.ext.GUARDED_BUILD_SUFFIX}").exists()
    assert not (tmp_path / name).exists()


def _load_nvfp4(patch, root, token):
    from tessera.serving.nvfp4_quant import _load

    return _load.__wrapped__(token).__file__


@pytest.mark.parametrize("token", ["sm_120", "sm_121"])
def test_second_link_preserves_nvfp4_mapping(tmp_path, token):
    from _jit_output_check import check_mapped_output

    check_mapped_output(_load_nvfp4, tmp_path, token)


def test_half_decode_divides_before_rounding_the_multiplier():
    x = torch.full((1, 64), 1 / 32)
    terms = quantize_nvfp4_multi_term(x, 1)
    decoded = dequantize_nvfp4_multi_term(*terms, dtype=torch.float16)
    assert decoded.dtype == torch.float16 and torch.equal(decoded, x.half())
