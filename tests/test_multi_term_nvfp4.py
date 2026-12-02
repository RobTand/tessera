import pytest
import torch

from tessera.multi_term_nvfp4 import dequantize_nvfp4_multi_term, quantize_nvfp4_multi_term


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


def test_routed_moe_reference_and_padding_mask():
    from tessera.multi_term_nvfp4 import (
        nvfp4_multi_term_oracle, nvfp4_multi_term_routed_moe_reference, round_fp64_to_bf16,
    )

    rng = torch.Generator().manual_seed(101)
    m, k, n, experts, top_k = 4, 128, 64, 5, 2
    x = torch.randn(m, k, generator=rng).bfloat16()
    topk_ids = torch.tensor([[0, 2], [2, 4], [0, 0], [1, 3]], dtype=torch.int32)
    topk_weights = torch.tensor([[0.6, 0.4], [0.3, 0.7], [0.5, 0.5], [0.2, 0.8]], dtype=torch.float32)

    w13_raw = torch.randn(experts * 2 * n, k, generator=rng).bfloat16()
    w13_q, w13_s, w13_a = quantize_nvfp4_multi_term(w13_raw, 1)
    w13 = (w13_q[0].view(experts, 2 * n, -1), w13_s[0].view(experts, 2 * n, -1),
           w13_a[0].view(experts, 2 * n).reciprocal())

    w2_raw = torch.randn(experts * k, n, generator=rng).bfloat16()
    w2_q, w2_s, w2_a = quantize_nvfp4_multi_term(w2_raw, 1)
    w2 = (w2_q[0].view(experts, k, -1), w2_s[0].view(experts, k, -1),
          w2_a[0].view(experts, k).reciprocal())

    is_padding = torch.tensor([False, False, False, True], dtype=torch.bool)
    x_pad = x.clone()
    x_pad[3] = float("nan")
    w_pad = topk_weights.clone()
    w_pad[3] = float("nan")

    counter = torch.zeros(4, dtype=torch.int64)
    actual = nvfp4_multi_term_routed_moe_reference(
        x_pad, topk_ids, w_pad, w13, w2, 2, is_padding=is_padding, call_counter=counter,
    )
    assert actual.shape == (m, k) and actual.dtype == torch.bfloat16
    assert torch.equal(actual[3], torch.zeros(k, dtype=torch.bfloat16))
    assert counter.tolist() == [1, 3, 6, 0]

    all_pad = torch.ones(m, dtype=torch.bool)
    zeros = nvfp4_multi_term_routed_moe_reference(
        x_pad, topk_ids, w_pad, w13, w2, 2, is_padding=all_pad, call_counter=counter,
    )
    assert torch.equal(zeros, torch.zeros_like(zeros))
    assert counter.tolist() == [1, 3, 6, 1]

    # Independently check each active row through single-expert FP64 oracles and FP32 accumulation.
    for row in range(3):
        acc = torch.zeros(k, dtype=torch.float32)
        px = quantize_nvfp4_multi_term(x[row:row + 1], 2)
        for slot in range(top_k):
            e = int(topk_ids[row, slot])
            w13_e = tuple(p[e] for p in w13)
            w2_e = tuple(p[e] for p in w2)
            gu = round_fp64_to_bf16(nvfp4_multi_term_oracle(px, w13_e))
            gate, up = gu.chunk(2, dim=-1)
            inter = (gate.float() / (1.0 + torch.exp(-gate.float())) * up.float()).bfloat16()
            pi = quantize_nvfp4_multi_term(inter, 2)
            y = round_fp64_to_bf16(nvfp4_multi_term_oracle(pi, w2_e))
            acc += topk_weights[row, slot].float() * y[0].float()
        assert torch.equal(actual[row], acc.bfloat16())

    with pytest.raises(ValueError, match="finite"):
        nvfp4_multi_term_routed_moe_reference(x_pad, topk_ids, topk_weights, w13, w2, 2)
    with pytest.raises(ValueError, match="activation"):
        nvfp4_multi_term_routed_moe_reference(x, topk_ids, topk_weights, w13, w2, 2, activation="gelu")
    with pytest.raises(ValueError, match="is_padding"):
        nvfp4_multi_term_routed_moe_reference(x, topk_ids, topk_weights, w13, w2, 2,
                                              is_padding=torch.zeros(m, dtype=torch.int32))
    with pytest.raises(ValueError, match="call_counter"):
        nvfp4_multi_term_routed_moe_reference(x, topk_ids, topk_weights, w13, w2, 2,
                                              call_counter=torch.zeros(3, dtype=torch.int64))

