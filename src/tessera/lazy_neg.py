"""Materialize PyTorch lazy-negative views before crossing raw-pointer boundaries."""


def resolve_neg(t):
    if t is None or not t.is_neg():
        return t
    import torch
    if t.dtype == torch.float8_e4m3fn:
        # PyTorch has no FP8 negation op. Flip the sign bit in the physical bytes.
        return t._neg_view().view(torch.uint8).bitwise_xor(0x80).view(t.dtype)
    return t.resolve_neg()


def resolve_neg_float(t):
    """Resolve contiguous floating-point lazy-negative views; leave others for native refusal."""
    return t if t is None or not t.is_contiguous() or not t.is_floating_point() else resolve_neg(t)
