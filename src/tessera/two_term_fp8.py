"""Per-row E4M3 activation and residual with independent FP32 scales."""
import torch


def _quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = x.abs().amax(dim=1)
    torch._assert_async(amax.isfinite().all(), "expected finite FP32 activations and residuals")
    # Scalar CUDA division can multiply by a rounded reciprocal. Round the quotient once.
    scale = (amax.double() / 448).float()
    normalized = x / torch.where(scale == 0, 1., scale)[:, None]
    return normalized.clamp(-448, 448).to(torch.float8_e4m3fn).contiguous(), scale


def quantize_e4m3_two_term(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize FP32 values twice. The second pass takes the first pass's FP32 residual.

    Each scale is RN32(amax / 448). Both passes use FP32 division and nearest-even E4M3
    conversion. This matches the native vLLM rule where its scale floor does not bind.
    If the scale rounds to zero, the row contributes zero.
    """
    if x.ndim != 2 or x.shape[1] == 0 or not x.is_floating_point():
        raise ValueError("expected a 2-D floating tensor with at least one column")
    x = x.float()
    hi, scale_hi = _quantize(x)
    lo, scale_lo = _quantize(x - hi.float() * scale_hi[:, None])
    return hi, scale_hi, lo, scale_lo


def dequantize_e4m3_two_term(hi: torch.Tensor, scale_hi: torch.Tensor,
                             lo: torch.Tensor, scale_lo: torch.Tensor) -> torch.Tensor:
    """Decode both [M, K] code planes with their [M] scales and add them in FP32."""
    if (hi.ndim != 2 or lo.shape != hi.shape or hi.dtype != torch.float8_e4m3fn
            or lo.dtype != hi.dtype or scale_hi.shape != hi.shape[:1]
            or scale_lo.shape != scale_hi.shape or scale_hi.dtype != torch.float32
            or scale_lo.dtype != torch.float32):
        raise ValueError("expected two E4M3FN [M, K] planes and two FP32 [M] scales")
    return hi.float() * scale_hi[:, None] + lo.float() * scale_lo[:, None]
