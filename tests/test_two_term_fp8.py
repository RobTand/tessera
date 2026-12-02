"""Exact dynamic E4M3 scales and residuals on CPU."""
import pytest
import torch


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
