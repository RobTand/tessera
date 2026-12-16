"""MCW1 v1.4 block codec: ``WIRE.md`` section 4 (``mcw1_block.h``), shared by ``mcw1`` and ``mcw1_gather``.

Each function takes a tensor whose last axis holds the 8 coordinates of a block, so one block is a
``[8]`` tensor. The arithmetic is in ``int64``. For ``1 <= k <= 8`` each value is below 2**13, so the
results are the ``int32`` results of ``mcw1_block.h``.
"""

from __future__ import annotations

import torch

from .errors import GrammarError
from .mcw1_rules import MCW1_ROOT_COUNT

_I64 = torch.int64
_PAIRS = [(i, j) for i in range(8) for j in range(i + 1, 8)]


def mcw1_root(code: int) -> tuple[int, ...]:
    """Root code 0..239 -> ``2C``, in the order of ``e8wire._roots``."""
    if not (isinstance(code, int) and 0 <= code < MCW1_ROOT_COUNT):
        raise GrammarError(f"MCW1 root code {code!r} is outside 0..{MCW1_ROOT_COUNT - 1}")
    if code < 112:
        (i, j), c2 = _PAIRS[code >> 2], [0] * 8
        c2[i], c2[j] = -2 if code & 1 else 2, -2 if code & 2 else 2
        return tuple(c2)
    s = code - 112
    return tuple(-1 if s >> t & 1 else 1 for t in range(7)) + (-1 if s.bit_count() & 1 else 1,)


MCW1_ROOTS2 = torch.tensor([mcw1_root(code) for code in range(MCW1_ROOT_COUNT)], dtype=torch.int32, device="cpu")


def mcw1_synth(L: torch.Tensor, k: int) -> tuple[torch.Tensor, int]:
    """Labels -> ``(S, B)``: the point to quantize is ``S / 2**B`` (section 4, steps 1-3)."""
    m = k >> 1
    L = L.to(_I64)
    u = (L[..., None] >> (m * torch.arange(8))) & ((1 << m) - 1)
    if k & 1:
        u[..., [0, 1, 3, 6]] += ((L[..., None] >> (8 * m + torch.arange(4))) & 1) << m
    R = torch.empty_like(u)
    R[..., 0] = u[..., 0]
    R[..., 1:7] = u[..., :1] + 2 * u[..., 1:7]
    R[..., 7] = u[..., 0] - 2 * u[..., 1:7].sum(-1) + 4 * u[..., 7]
    if not k & 1:
        return R, m + 1
    S = torch.empty_like(R)
    S[..., 0::2], S[..., 1::2] = R[..., 0::2] + R[..., 1::2], R[..., 0::2] - R[..., 1::2]
    return S, m + 2


def mcw1_residual_ref(S: torch.Tensor, B: int) -> torch.Tensor:
    """Normative form (section 4, step 4): two candidates, two distances. ``2**B * (x - Q_E8(x))``."""
    half, full = 1 << (B - 1), 1 << B
    e, d = [], []
    for f, shift in (((S + half) >> B, 0), (S >> B, half)):
        r = S - f * full - shift
        j = r.abs().argmax(-1, keepdim=True)
        fix = torch.where(r.gather(-1, j) >= 0, -full, full) * (f.sum(-1, keepdim=True) & 1)
        r = r.scatter_add(-1, j, fix)
        e.append(r)
        d.append(r.square().sum(-1))
    one = (d[1] < d[0]) | ((d[1] == d[0]) & (e[1][..., 0] > e[0][..., 0]))
    return torch.where(one[..., None], e[1], e[0])


def mcw1_residual(S: torch.Tensor, B: int) -> torch.Tensor:
    """Kernel form of ``mcw1_block.h``: one pass, equal to the normative form for each input."""
    half, full = 1 << (B - 1), 1 << B
    e = ((S & (full - 1)) ^ half) - half
    a = e.abs()
    jmax, jmin = a.argmax(-1, keepdim=True), a.argmin(-1, keepdim=True)
    par1 = (S >> B).sum(-1, keepdim=True) & 1
    par0 = par1 ^ ((e < 0).sum(-1, keepdim=True) & 1)
    delta = (2 * full - a.sum(-1, keepdim=True) + par1 * 2 * a.gather(-1, jmin)
             - par0 * 2 * (half - a.gather(-1, jmax)))
    s = torch.where(e >= 0, 1, -1)
    lane = torch.arange(8)
    v0 = e - (par0 * (lane == jmax)) * full * s
    v1 = torch.where((par1 == 1) & (lane == jmin), e + half * s, e - half * s)
    one = (delta < 0) | ((delta == 0) & (v1[..., :1] > v0[..., :1]))
    return torch.where(one, v1, v0)


def _pairs(r: torch.Tensor, k: int, shift: int) -> torch.Tensor:
    """Apply ``M`` (odd ``k``) to coordinate pairs, then an arithmetic shift."""
    if not k & 1:
        return r >> shift if shift >= 0 else r << -shift
    out = torch.empty_like(r)
    a, b = r[..., 0::2], r[..., 1::2]
    out[..., 0::2], out[..., 1::2] = a + b, a - b
    return out >> shift if shift >= 0 else out << -shift


def mcw1_decode_labels(L: torch.Tensor, k: int, *, normative: bool = False) -> torch.Tensor:
    """Labels -> ``n = 2z``, the canonical point of each coset (``int32``, last axis 8)."""
    S, B = mcw1_synth(L, k)
    r = (mcw1_residual_ref if normative else mcw1_residual)(S, B)
    return _pairs(r, k, 1 if k & 1 else 0).to(torch.int32)


def mcw1_add_carry(n: torch.Tensor, c2: torch.Tensor, k: int) -> torch.Tensor:
    """``n + 2 T_k C`` for ``c2 = 2C``."""
    return n.to(_I64) + _pairs(c2.to(_I64), k, -(k >> 1))
