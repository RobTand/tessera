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
def test_decode_kl_and_weight_identity():
    import math
    from experiments.fp4_reeval.eval_nvfp4_kl import score, weight_digest

    teacher = torch.tensor([[.75, .25]], dtype=torch.float64).log()
    target = torch.tensor([1])
    assert score(teacher, teacher, target)[0].item() == 0
    kl, agreement, nll = score(teacher, torch.tensor([[.4, .6]], dtype=torch.float64).log(), target)
    assert kl.item() == pytest.approx(.75 * math.log(.75 / .4) + .25 * math.log(.25 / .6))
    assert agreement.item() == 0
    assert nll.item() == pytest.approx(-math.log(.6))
    planes = (torch.tensor([[1]], dtype=torch.uint8), torch.tensor([[2]], dtype=torch.uint8), torch.tensor([1.]))
    assert weight_digest(planes) == weight_digest(tuple(x.clone() for x in planes))
    for index in range(3):
        changed = list(planes)
        changed[index] = changed[index] + 1
        assert weight_digest(changed) != weight_digest(planes)


@pytest.mark.parametrize("terms,limit", [(2, 8), (3, 4)])
def test_chunked_expert_rows(terms, limit):
    from experiments.fp4_reeval.eval_nvfp4_kl import expert_batches

    rows = torch.arange(19 * 64).reshape(19, 64).float()
    encoded = []
    sizes = []
    for batch, route in expert_batches(rows, f"T{terms}-chunked-prefill"):
        assert route == f"T{terms}"
        sizes.append(len(batch))
        encoded.append(quantize_nvfp4_multi_term(batch.contiguous(), terms))
    assert sizes == [limit] * (len(rows) // limit) + [len(rows) % limit]
    actual = [torch.cat(parts, dim=1) for parts in zip(*encoded)]
    assert all(torch.equal(a, b) for a, b in zip(actual, quantize_nvfp4_multi_term(rows, terms)))
