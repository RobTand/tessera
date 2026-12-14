"""Unified public facade for RDNA register-direct serving dispatch.

Serving routes import only their family-scoped dispatch module
(``rdna_window_dispatch`` for BF16/E4M3 or ``rdna_a4_dispatch`` for E2M1 W4A4/W4A16) so
dense/routed routes keep loose cross-family coupling. This facade exposes the
combined preparation and custom-op surface for direct callers and tests.
"""
from __future__ import annotations

from typing import Sequence

import torch

from . import rdna_a4_dispatch as _a4
from . import rdna_target as _target
from . import rdna_window_dispatch as _win
from .rdna_a4_dispatch import (
    PreparedRdnaA4DenseModule,
    ResidentRdnaA4MoE,
    _rdna_dense_e2m1,
    _rdna_routed_e2m1,
)
from .rdna_target import (
    LANE_RDNA_REGDIRECT,
    is_rdna_device,
    rdna_launch_pair,
    rdna_unit_refusal,
    require_rdna_device,
)
from .rdna_window_dispatch import (
    PreparedRdnaWindowDenseModule,
    ResidentRdnaWindowMoE,
    _rdna_dense_bf16,
    _rdna_dense_e4m3,
    _rdna_dense_e4m3_t2,
    _rdna_routed_bf16,
    _rdna_routed_e4m3,
    _rdna_routed_e4m3_t2,
)

__all__ = [
    "LANE_RDNA_REGDIRECT",
    "PreparedRdnaA4DenseModule",
    "PreparedRdnaWindowDenseModule",
    "ResidentRdnaA4MoE",
    "ResidentRdnaWindowMoE",
    "_rdna_dense_bf16",
    "_rdna_dense_e2m1",
    "_rdna_dense_e4m3",
    "_rdna_dense_e4m3_t2",
    "_rdna_routed_bf16",
    "_rdna_routed_e2m1",
    "_rdna_routed_e4m3",
    "_rdna_routed_e4m3_t2",
    "is_rdna_device",
    "prepare_rdna_dense_module",
    "prepare_rdna_moe_from_packed",
    "prepare_rdna_moe_from_units",
    "rdna_launch_pair",
    "rdna_unit_refusal",
    "require_rdna_device",
]


def _warm_rdna_extensions(device: torch.device, family: str, *, two_term: bool = False,
                          w4a16: bool = False) -> None:
    if family in ("value", "e4m3"):
        if w4a16:
            raise ValueError(f"w4a16 is supported for RDNA e2m1 only, got {family!r}")
        _win._warm_window_extensions(device, family)
    elif family == "e2m1":
        if two_term:
            raise ValueError("two-term activations are not supported for RDNA e2m1")
        _a4._warm_a4_extensions(device, w4a16)
    else:
        raise ValueError(f"unsupported RDNA family {family!r}")


def prepare_rdna_dense_module(
    role_units: Sequence[tuple[str, object]],
    *,
    family: str,
    device="cuda",
    two_term: bool = False,
    w4a16: bool = False,
    input_global: float | None = None,
    context: str = "RDNA dense",
):
    """Pack compact per-role units into a resident RDNA register-direct dense module."""
    dev = _target.canonical_device(device)
    require_rdna_device(dev, context)
    if family == "e2m1":
        if two_term:
            raise ValueError(f"{context}: two-term activations are supported for e4m3 only, got {family!r}")
        return _a4.prepare_rdna_a4_dense(
            role_units, device=dev, input_global=input_global, w4a16=w4a16, context=context,
            warm=lambda d: _warm_rdna_extensions(d, "e2m1", two_term=False, w4a16=w4a16),
        )
    if w4a16:
        raise ValueError(f"{context}: w4a16 is valid for e2m1 only, got {family!r}")
    if input_global is not None:
        raise ValueError(f"{context}: input_global is valid for e2m1 only, got {input_global!r}")
    return _win.prepare_rdna_window_dense(
        role_units, family=family, device=dev, two_term=two_term, context=context,
        warm=lambda d, fam: _warm_rdna_extensions(d, fam, two_term=two_term),
    )


def prepare_rdna_moe_from_units(
    gate_units: Sequence,
    up_units: Sequence,
    down_units: Sequence,
    *,
    family: str,
    device="cuda",
    two_term: bool = False,
    w4a16: bool = False,
    gs13: float | None = None,
    gs2: float | None = None,
    context: str = "RDNA routed MoE",
):
    """Pack per-expert gate/up/down compact units into a resident RDNA MoE owner."""
    dev = _target.canonical_device(device)
    require_rdna_device(dev, context)
    if family == "e2m1":
        if two_term:
            raise ValueError(f"{context}: two-term activations are supported for e4m3 only, got {family!r}")
        return _a4.prepare_rdna_a4_moe_from_units(
            gate_units, up_units, down_units, device=dev, gs13=gs13, gs2=gs2, w4a16=w4a16, context=context,
            warm=lambda d: _warm_rdna_extensions(d, "e2m1", two_term=False, w4a16=w4a16),
        )
    if w4a16:
        raise ValueError(f"{context}: w4a16 is valid for e2m1 only, got {family!r}")
    if gs13 is not None or gs2 is not None:
        raise ValueError(f"{context}: gs13/gs2 are valid for e2m1 only")
    return _win.prepare_rdna_window_moe_from_units(
        gate_units, up_units, down_units, family=family, device=dev, two_term=two_term, context=context,
        warm=lambda d, fam: _warm_rdna_extensions(d, fam, two_term=two_term),
    )


def prepare_rdna_moe_from_packed(
    bundles,
    *,
    two_term: bool = False,
    w4a16: bool = False,
    gs13: float | None = None,
    gs2: float | None = None,
    context: str = "RDNA routed MoE",
):
    """Convert ``PackedWindowMoeBundles`` into a resident RDNA register-direct MoE owner."""
    device = bundles.device
    require_rdna_device(device, context)
    family = str(bundles.family)
    if family == "e2m1":
        if two_term:
            raise ValueError(f"{context}: two-term activations are supported for e4m3 only, got {family!r}")
        return _a4.prepare_rdna_a4_moe_from_packed(
            bundles, gs13=gs13, gs2=gs2, w4a16=w4a16, context=context,
            warm=lambda d: _warm_rdna_extensions(d, "e2m1", two_term=False, w4a16=w4a16),
        )
    if w4a16:
        raise ValueError(f"{context}: w4a16 is valid for e2m1 only, got {family!r}")
    if gs13 is not None or gs2 is not None:
        raise ValueError(f"{context}: gs13/gs2 are valid for e2m1 only")
    return _win.prepare_rdna_window_moe_from_packed(
        bundles, two_term=two_term, context=context,
        warm=lambda d, fam: _warm_rdna_extensions(d, fam, two_term=two_term),
    )
