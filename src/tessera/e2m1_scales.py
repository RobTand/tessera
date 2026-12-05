"""FP32 scale checks for the E2M1 kernel and its checkpoint producer."""

import torch

from .errors import GrammarError


def require_positive_scale(scale: torch.Tensor, field: str) -> torch.Tensor:
    if not bool((torch.isfinite(scale) & (scale > 0)).all()):
        raise GrammarError(f"{field} must have finite positive FP32 values")
    return scale


def static_global_ratio(weight, activation, context: str) -> torch.Tensor:
    """Check the rounded ratio of two wire scalars or two FP32 tensors."""
    if not isinstance(weight, torch.Tensor):
        weight, activation = torch.tensor((float(weight), float(activation)),
                                          dtype=torch.float32, device="cpu").unbind()
    return require_positive_scale((weight.detach() / activation).contiguous(),
                                  f"{context}: weight_global / input_global_scale ratio")
