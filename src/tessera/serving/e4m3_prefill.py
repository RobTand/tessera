"""Decode-once E4M3 weights for large-M dense prefill (tessera#931).

The T-8 dense lanes decode the wire inside the GEMM.  At prefill M that decode,
not the arithmetic, sets the time: on GB10 the fused lane takes 1.7-2.4x the
BF16 GEMM at M = 2048 while ``torch._scaled_mm`` on the same E4M3 numbers takes
0.45x (docs/measurements/2026-10-04-bf16-projection-gemm.md).  A module whose
weights are decoded ONCE to plain E4M3 bytes serves large M with a row-wise
scaled FP8 GEMM and keeps the window lanes for small M.

THE CONTRACT IS THE E4M3 FAMILY'S, UNCHANGED.  ``window_gemm`` states it: the
weight is the E4M3 byte ``native[codes_of_state[state]]``, the activation is
vLLM's native per-token FP8 quantisation with scale ``a_scale[m]``, and
``y = bf16((acc * a_scale[m]) * w_scale[n])`` with ``acc`` the fp32 sum of the
exact E4M3 x E4M3 products.  :class:`DecodedE4M3` holds the same bytes and the
same fp32 row scale, so the scaled GEMM computes the same function; it differs
from the window lanes only in fp32 summation order and in how the epilogue's
two multiplies associate, both inside ``tests/fused_bound.dense_bound``.

THE DECODE IS THE SERVED DECODER, NOT A SECOND ONE.  Each role's frozen
``PreparedWindowGemm`` is called with its row scale replaced by ones on an FP8
identity whose per-token scale is one.  Every output is then one exact product
``1 * w`` plus exact zeros, times one, twice: the E4M3 value itself, which bf16
represents exactly, so the cast back to E4M3 is exact.  Output ``[k, n]`` of
row ``k`` of the identity is ``W[n, k]`` in the module's input column order
(the bundle applies its own column permutation to ``x``).
"""
from __future__ import annotations

import dataclasses

import torch

__all__ = ["DecodedE4M3", "FLAG", "MIN_M", "SCALED_MM_MULTIPLE", "decode_e4m3", "enabled",
           "prefill_apply", "require_scaled_mm_shape"]

E4M3 = torch.float8_e4m3fn

#: Default off. Explicit 1 enables resident modules with an eager forward.
#: Decode once at load and serve M >= MIN_M from the resident copy.
FLAG = "TESSERA_E4M3_DECODE_ONCE"

#: The smallest M the decoded lane takes.  Measured, not chosen: 256 is the
#: smallest M at which it beat the fused window lane on all four GLM-5.3
#: projection shapes timed (kda_in, KDA o_proj, MLA q_b, MLA o_proj); at
#: M = 64 it lost on two of them (0.95x, 0.61x).  Receipt:
#: docs/measurements/2026-10-04-e4m3-decode-once-prefill.md (PB 58e2764f9fd7).
MIN_M = 256


def enabled() -> bool:
    """``TESSERA_E4M3_DECODE_ONCE``, strictly parsed and latched per process."""
    from .flags import latched_bool

    return latched_bool(FLAG, default=False, meaning="the decode-once E4M3 dense prefill lane")


@dataclasses.dataclass(frozen=True)
class DecodedE4M3:
    """A module's weights as plain E4M3 bytes and their fp32 row scale."""

    weight: torch.Tensor   # e4m3 [rows, cols], the module's input column order
    scale: torch.Tensor    # fp32 [rows], ``PreparedDenseNativeModule.row_scale()``

    @property
    def nbytes(self) -> int:
        return (self.weight.numel() * self.weight.element_size()
                + self.scale.numel() * self.scale.element_size())


def _decode_role(bundle, chunk: int) -> torch.Tensor:
    """One role's ``[rows, cols]`` E4M3 bytes through its own served decoder."""
    if bundle.family != "e4m3":
        raise ValueError(f"decode-once serves the E4M3 family, not {bundle.family!r}")
    unit = (bundle.with_unit_scale() if hasattr(bundle, "with_unit_scale")
            else dataclasses.replace(bundle, scale=torch.ones_like(bundle.scale)))
    cols, device = int(bundle.cols), bundle.scale.device
    weight = torch.empty(int(bundle.rows), cols, dtype=E4M3, device=device)
    for k0 in range(0, cols, chunk):
        k1 = min(cols, k0 + chunk)
        eye = torch.zeros(k1 - k0, cols, dtype=torch.float32, device=device)
        eye[:, k0:k1].fill_diagonal_(1.0)
        ones = torch.ones(k1 - k0, dtype=torch.float32, device=device)
        y = unit(eye.to(E4M3), ones)                     # [k1-k0, rows] = W[:, k0:k1]^T
        weight[:, k0:k1] = y.t().to(E4M3)
    return weight


def decode_e4m3(module, *, chunk: int = 1024) -> DecodedE4M3:
    """``PreparedDenseNativeModule`` (E4M3 family) -> its :class:`DecodedE4M3`.

    ``chunk`` bounds the transient bf16 output to ``chunk x rows`` per role.
    """
    if module.family != "e4m3":
        raise ValueError(f"decode-once serves the E4M3 family, not {module.family!r}")
    require_scaled_mm_shape(int(module.rows), int(module.columns))
    weight = torch.cat([_decode_role(b, chunk) for b in module.role_bundles])
    return DecodedE4M3(weight=weight.contiguous(), scale=module.row_scale().float().contiguous())


#: ``torch._scaled_mm`` refuses a ``mat2`` whose dims are not multiples of 16.
SCALED_MM_MULTIPLE = 16


def require_scaled_mm_shape(rows: int, columns: int) -> None:
    """Refuse at load a decoded copy :func:`prefill_apply` could not multiply.

    ``mat2`` is the weight's transpose, ``[columns, rows]``, and CUDA's scaled
    GEMM needs both dims divisible by 16.  A TP shard can be narrower than
    that (a 320-column Bresenham mix cut 8 ways is 40 columns), and a copy
    attached anyway would crash on the first prefill at ``M >= MIN_M``.
    """
    bad = {name: value for name, value in (("K (columns)", columns), ("N (rows)", rows))
           if value % SCALED_MM_MULTIPLE}
    if bad:
        raise RuntimeError(
            f"{FLAG}=1 decodes this module for torch._scaled_mm, which needs both weight dims "
            f"divisible by {SCALED_MM_MULTIPLE}; this rank's module has "
            + ", ".join(f"{name} = {value}" for name, value in bad.items())
            + f". Serve with {FLAG}=0, or with a tensor_parallel_size that keeps both dims "
            f"multiples of {SCALED_MM_MULTIPLE}")


def prefill_apply(decoded: DecodedE4M3, xq: torch.Tensor, a_scale: torch.Tensor) -> torch.Tensor:
    """``xq`` e4m3 ``[M, cols]`` with its per-token fp32 scale -> bf16 ``[M, rows]``."""
    m = int(xq.shape[0])
    return torch._scaled_mm(xq, decoded.weight.t(), scale_a=a_scale.reshape(m, 1),
                            scale_b=decoded.scale.reshape(1, -1), out_dtype=torch.bfloat16)
