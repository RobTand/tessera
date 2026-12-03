"""Check the shared FP8 / tensor lazy-negative view resolution helpers."""
import pytest

torch = pytest.importorskip("torch")
from tessera.lazy_neg import resolve_neg, resolve_neg_float


def test_resolve_neg_passthrough_without_copy():
    assert resolve_neg(None) is None
    assert resolve_neg_float(None) is None
    for tensor in (
        torch.tensor([1.0, -2.0], dtype=torch.float32),
        torch.tensor([1.0, -2.0], dtype=torch.bfloat16),
        torch.tensor([1.0, -2.0], dtype=torch.float16),
        torch.tensor([1.0, -2.0]).to(torch.float8_e4m3fn),
        torch.tensor([0x38, 0xB8], dtype=torch.uint8),
        torch.tensor([1, -2], dtype=torch.int32),
    ):
        assert resolve_neg(tensor) is tensor
        assert resolve_neg_float(tensor) is tensor


def test_resolve_neg_float8_flips_sign_bit_including_zero_and_nan():
    raw = torch.tensor([0x00, 0x80, 0x38, 0xB8, 0x7E, 0xFE, 0x7F, 0xFF], dtype=torch.uint8)
    neg = raw.view(torch.float8_e4m3fn)._neg_view()
    assert neg.is_neg()
    for fn in (resolve_neg, resolve_neg_float):
        resolved = fn(neg)
        assert not resolved.is_neg() and resolved.dtype == torch.float8_e4m3fn
        assert torch.equal(resolved.view(torch.uint8), raw ^ 0x80)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_resolve_neg_floating_dtypes_preserve_signed_zero(dtype):
    dt = getattr(torch, dtype)
    src = torch.tensor([[0.0, -0.0, 1.5, -2.25]], dtype=dt)
    neg = src._neg_view()
    expected = (-src).view(torch.uint8)
    for fn in (resolve_neg, resolve_neg_float):
        resolved = fn(neg)
        assert not resolved.is_neg() and resolved.dtype == dt
        assert torch.equal(resolved.view(torch.uint8), expected)


def test_resolve_neg_vs_resolve_neg_float_on_non_float_and_non_contiguous():
    # uint8: resolve_neg materializes logical bytes (sm86_regdirect contract); resolve_neg_float leaves it flagged.
    codes = torch.tensor([0x00, 0x38, 0x7E, 0xB8], dtype=torch.uint8)
    neg_u8 = (codes ^ 0x80).neg()._neg_view()
    resolved_u8 = resolve_neg(neg_u8)
    assert neg_u8.is_neg() and not resolved_u8.is_neg() and torch.equal(resolved_u8, codes ^ 0x80)
    assert resolve_neg_float(neg_u8) is neg_u8

    neg_i32 = torch.tensor([1, -3, 7], dtype=torch.int32)._neg_view()
    resolved_i32 = resolve_neg(neg_i32)
    assert not resolved_i32.is_neg() and resolved_i32.tolist() == [-1, 3, -7]
    assert resolve_neg_float(neg_i32) is neg_i32

    bf16_nc = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).t()._neg_view()
    resolved_bf16 = resolve_neg(bf16_nc)
    assert not bf16_nc.is_contiguous() and bf16_nc.is_neg()
    assert not resolved_bf16.is_neg() and torch.equal(resolved_bf16, -bf16_nc._neg_view())
    assert resolve_neg_float(bf16_nc) is bf16_nc

    fp8_src = torch.arange(12, dtype=torch.uint8).reshape(3, 4).t().view(torch.float8_e4m3fn)
    fp8_nc = fp8_src._neg_view()
    resolved_fp8 = resolve_neg(fp8_nc)
    assert not fp8_nc.is_contiguous() and fp8_nc.is_neg() and not resolved_fp8.is_neg()
    assert torch.equal(resolved_fp8.view(torch.uint8), fp8_src.view(torch.uint8) ^ 0x80)
    assert resolve_neg_float(fp8_nc) is fp8_nc
