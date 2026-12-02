"""Activation limits for routed expert kernels."""
from __future__ import annotations

import math

from .errors import GrammarError


def checked_swiglu_limit(limit: "float | None", *, where: str = "") -> "float | None":
    """Validate a model's SwiGLU clamp limit, or ``None`` when absent.

    vLLM carries this as ``gemm1_clamp_limit`` and refuses, in its own words,
    to let a backend "silently select one and drop the clamp"; a value that is
    not a finite positive number is a model fact we cannot reproduce, so it
    fails closed here instead of arming a clamp that does nothing.
    """
    if limit is None:
        return None
    try:
        value = float(limit)
    except (TypeError, ValueError) as exc:
        raise GrammarError(
            f"{where}swiglu_limit {limit!r} is not a number; refusing") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise GrammarError(
            f"{where}swiglu_limit {value!r} is not finite and positive; refusing")
    return value
