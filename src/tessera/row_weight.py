"""The output-channel row weight an encode may carry: one rule, one home.

``row_weight`` is a unit's output-channel Fisher diagonal ``hout_diag``
(tessera#2909).  ``encode_unit``, ``scale_channel.channel_global`` and
``ActivationSource`` all accept it, and all three read it through
:func:`check_row_weight`, so a producer path and a direct call cannot
disagree about what a valid weight is.
"""
from __future__ import annotations

import torch

from .errors import GrammarError


def check_row_weight(row_weight: "torch.Tensor | None",
                     rows: "int | None" = None) -> "torch.Tensor | None":
    """Refuse a row weight that is not this unit's; return it, or ``None``.

    The objective ``sum_r w_r (W_r - W_hat_r) H (W_r - W_hat_r)^T`` weights
    row ``r`` by ``w_r``.  So ``row_weight`` is a 1-D real floating-point
    tensor of ``rows`` values (any length when ``rows`` is ``None``, the
    producer's check before it knows the unit), finite and strictly positive:
    a zero row would be free to quantise to anything, a negative one would
    reward error.  A lazily negated view is refused before any copy is made,
    because a raw read sees it unsigned.  ``bool``, integer and complex
    tensors are refused: a cast would invent a weight the caller did not
    state, and a complex weight cast to real drops half of it.

    Every check runs at the input's own precision (widened, exactly, to
    float64), so two weights that differ only below fp32's resolution are
    still two weights.  A vector with no rows, or a constant one, returns
    ``None``: ``c * L`` has the minimisers ``L`` has, so ``None`` is the one
    spelling that makes the bytes the unweighted bytes by construction.

    Otherwise the return is the exact float64 tensor on the host, with no
    non-power-of-two rescaling so exact rank decisions (such as CHANNEL's
    weighted lower median via ``math.fsum``) see the input masses without
    rounding.  Downstream products (``w * sv^2``, ``w * scale^2``, refits)
    normalise in float64 before lowering to fp32.
    """
    if row_weight is None:
        return None
    if not isinstance(row_weight, torch.Tensor):
        raise GrammarError(
            f"row_weight is a tensor of one positive factor per output row, got "
            f"{type(row_weight).__name__}")
    if row_weight.is_neg():
        raise GrammarError("row_weight is a lazily negated view; resolve_neg() it before encoding")
    if not row_weight.is_floating_point():
        raise GrammarError(
            f"row_weight must be a real floating-point tensor, got {row_weight.dtype}")
    if row_weight.ndim != 1 or (rows is not None and row_weight.numel() != rows):
        raise GrammarError(
            f"row_weight holds one positive factor per output row: "
            f"{tuple(row_weight.shape)}" + ("" if rows is None else f" for {rows} rows"))
    if row_weight.numel() == 0:
        return None
    w = row_weight.detach().to("cpu", torch.float64)
    if not bool((w.isfinite() & (w > 0)).all()):
        raise GrammarError("row_weight must be finite and strictly positive in every row")
    return None if bool(w.min() == w.max()) else w


def shared_row_weight(w: torch.Tensor, sv: torch.Tensor | None) -> torch.Tensor:
    """Bound the Fisher factor before the trellis and shared LUT fit.

    Mix three parts observation with one part unit mean. A single large
    observation can still dominate the mean. Limit its advantage to 64:1.
    Normalise first so even the largest finite float64 has a safe sum.
    """
    w = w / w.max()
    w = w + w.mean() / 3
    w = (w / w.max()).clamp_min(1 / 64)
    if sv is not None:
        w *= sv.to("cpu", torch.float64).square()
        w /= w.max()
    return w.float()
