"""MCW1 v1.4 E8 codec: the normative integer block codec, the row-gather encoder and the CPU reference decoder.

The codec is ``WIRE.md`` v1.4 section 4 (``mcw1_block.h``). Each function takes a
tensor whose last axis holds the 8 coordinates of a block, so one block is a
``[8]`` tensor. The arithmetic is in ``int64``. For ``1 <= k <= 8`` each value is
below 2**13, so the results are the ``int32`` results of ``mcw1_block.h``.
Weights decode as ``RNE_bf16(f32(scale) * f32(n) * 0.5)`` (A4). The container
is ``tessera.mcw1_wire``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

import torch
import torch.nn.functional as F

from .errors import GrammarError, SchemaError
from .mcw1_wire import (
    MCW1_BLOCK_ELEMS,
    MCW1_ESCAPE_CODE,
    MCW1_GUARD_BYTES,
    MCW1_N_ABS_MAX,
    MCW1_ROOT_COUNT,
    MCW1_TILE_BLOCKS,
    Mcw1Header,
    Mcw1Planes,
    mcw1_header,
    mcw1_ntile,
    mcw1_row_stride,
    pack_mcw1,
    parse_mcw1,
)

# Rows per encode or decode pass hold at most this many weights. It bounds memory; it changes no byte.
_CHUNK_WEIGHTS = 1 << 21
_FP16_MIN = 2.0 ** -24  # the smallest positive FP16 value (bits 0x0001)
_I64 = torch.int64
_PAIRS = [(i, j) for i in range(8) for j in range(i + 1, 8)]


# ---------------------------------------------------------------------------------------------- block codec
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


MCW1_ROOTS2 = torch.tensor([mcw1_root(code) for code in range(MCW1_ROOT_COUNT)], dtype=torch.int32)


def _root_codes(c2: torch.Tensor) -> torch.Tensor:
    """Inverse of ``mcw1_root`` for ``[M, 8]`` roots ``2C``."""
    neg, two = (c2 < 0).to(_I64), (c2.abs() == 2).to(_I64)
    i, j = two.argmax(-1), 7 - two.flip(-1).argmax(-1)
    pair = 7 * i - i * (i - 1) // 2 + j - i - 1
    first = 4 * pair + neg.gather(-1, i[:, None])[:, 0] + 2 * neg.gather(-1, j[:, None])[:, 0]
    return torch.where(two.any(-1), first, 112 + (neg[:, :7] << torch.arange(7)).sum(-1))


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


def mcw1_encode_y2(y2: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``y2 = 2Y`` for ``Y`` in E8 -> ``(label, c2 = 2C)`` with ``Y = z + T_k C`` (``mcw1_ref.c:13-39``)."""
    m, y2 = k >> 1, y2.to(_I64)
    u = torch.empty_like(y2)
    u[..., 0] = y2[..., 0]
    u[..., 1:7] = (y2[..., 1:7] - y2[..., :1]) >> 1
    u[..., 7] = (y2.sum(-1) - 8 * y2[..., 0]) >> 2
    L = ((u & ((1 << m) - 1)) << (m * torch.arange(8))).sum(-1)
    if k & 1:
        t = (u >> m) & 1
        high = (t[..., 0] | (t[..., 1] ^ t[..., 4] ^ t[..., 5]) << 1 | (t[..., 2] ^ t[..., 3] ^ t[..., 4] ^ t[..., 5]) << 2
                | (t[..., 2] ^ t[..., 4] ^ t[..., 6]) << 3)
        L = L | high << (8 * m)
    d = _pairs(y2 - mcw1_decode_labels(L, k).to(_I64), k, 0)
    shift = m + (k & 1)
    if bool((d & ((1 << shift) - 1)).any()):
        raise GrammarError("MCW1 encode: a block is not 2Y for an E8 point Y")
    return L, d >> shift


def _nearest_e8(x: torch.Tensor) -> torch.Tensor:
    """Nearest E8 point (``WIRE.md`` 3.1), float64: ``floor(x + 1/2)``, the parity repair moves the first
    largest residual (``+1`` when it is zero or more), and a coset tie keeps the smaller coordinate 0."""
    best, dist = [], []
    for off in (0.0, 0.5):
        p = torch.floor(x + (0.5 - off)) + off
        r = x - p
        j = r.abs().argmax(-1, keepdim=True)
        odd = ((p - off).sum(-1, keepdim=True).to(_I64) & 1).to(x.dtype)
        p = p.scatter_add(-1, j, odd * torch.where(r.gather(-1, j) >= 0, 1.0, -1.0).to(x.dtype))
        best.append(p)
        dist.append((x - p).square().sum(-1))
    half = (dist[1] < dist[0]) | ((dist[1] == dist[0]) & (best[1][..., 0] < best[0][..., 0]))
    return torch.where(half[..., None], best[1], best[0])


# ---------------------------------------------------------------------------------------------- encoder
def _group(k: int) -> tuple[int, int]:
    """(blocks, bytes) of the smallest byte-aligned run of labels: one block for even ``k``, two for odd."""
    g = 1 if k % 2 == 0 else 2
    return g, g * k // 2


def _pack_labels(L: torch.Tensor, k: int, stride: int) -> torch.Tensor:
    n, nb = L.shape
    g, nbytes = _group(k)
    P = F.pad(L, (0, -nb % g)).view(n, -1, g)
    P = P[..., 0] if g == 1 else P[..., 0] | P[..., 1] << (4 * k)
    flat = ((P[..., None] >> (8 * torch.arange(nbytes))) & 0xFF).view(n, -1)[:, :-(-nb * 4 * k // 8)]
    return F.pad(flat, (0, stride - flat.shape[1])).to(torch.uint8)


def _unpack_labels(rows: torch.Tensor, k: int, nb: int) -> torch.Tensor:
    n = rows.shape[0]
    g, nbytes = _group(k)
    need = -(-nb // g) * nbytes
    by = F.pad(rows.to(_I64), (0, max(0, need - rows.shape[1])))[:, :need].reshape(n, -1, nbytes)
    P = (by << (8 * torch.arange(nbytes))).sum(-1)
    L = P[..., None] if g == 1 else torch.stack((P & ((1 << 4 * k) - 1), P >> (4 * k)), -1)
    return L.reshape(n, -1)[:, :nb]


def _clip(x: torch.Tensor, k: int) -> torch.Tensor:
    """kind 0: for each block, ``2 Q_E8(t x)`` at the largest ``t`` in ``[0, 1]`` whose carry is zero.

    This is Track D's clip (``encode.py`` 242-262): a bisection on ``t`` from the carry-free ``t = 0``.
    It ends at its float64 fixed point, where no midpoint lies strictly between the two bounds."""
    lo, hi = torch.zeros(len(x), dtype=x.dtype), torch.ones(len(x), dtype=x.dtype)
    best = torch.zeros(x.shape, dtype=_I64)
    while True:
        mid = (lo + hi) / 2
        live = ((lo < mid) & (mid < hi)).nonzero()[:, 0]
        if not len(live):
            return best
        y2 = (2 * _nearest_e8(x[live] * mid[live, None])).to(_I64)
        ok = ~mcw1_encode_y2(y2, k)[1].any(-1)
        lo[live[ok]], hi[live[~ok]] = mid[live[ok]], mid[live[~ok]]
        best[live[ok]] = y2[ok]


def _carry_segments(c2: torch.Tensor, D: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``[n, nb, 8]`` carries -> (carry blob bytes, words per tile ``[n * ntile]``) in row-major tile order."""
    n, nb = c2.shape[:2]
    ntile = mcw1_ntile(D)
    pad = ntile * MCW1_TILE_BLOCKS - nb
    has = c2.any(-1)
    esc = has & (c2.square().sum(-1) != 8)
    codes = torch.full((n, nb), MCW1_ESCAPE_CODE, dtype=_I64)
    codes[has & ~esc] = _root_codes(c2[has & ~esc])
    tiles = lambda t: F.pad(t.to(_I64), (0, pad)).view(n, ntile, MCW1_TILE_BLOCKS)  # noqa: E731
    has_t, esc_t, codes_t = tiles(has).bool(), tiles(esc).bool(), tiles(codes)
    words = (torch.clamp(nb - MCW1_TILE_BLOCKS * torch.arange(ntile), max=MCW1_TILE_BLOCKS) + 31) // 32
    m, E = has_t.sum(-1), esc_t.sum(-1)
    seg = torch.where(m > 0, 4 * ((4 * words + m + 8 * E + 3) // 4), 0)
    off = (seg.reshape(-1).cumsum(0) - seg.reshape(-1)).view(n, ntile, 1)
    blob = torch.zeros(int(seg.sum()), dtype=torch.uint8)
    mask_bytes = (has_t.view(n, ntile, 32, 8).to(_I64) << torch.arange(8)).sum(-1)
    used = (m > 0)[..., None] & (torch.arange(32) < 4 * words[:, None])
    blob[(off + torch.arange(32))[used]] = mask_bytes[used].to(torch.uint8)
    base = off + 4 * words[:, None]
    blob[(base + has_t.cumsum(-1) - has_t.to(_I64))[has_t]] = codes_t[has_t].to(torch.uint8)
    records = F.pad(c2, (0, 0, 0, pad)).view(n, ntile, MCW1_TILE_BLOCKS, 8)[esc_t]
    at = (base + m[..., None] + 8 * (esc_t.cumsum(-1) - esc_t.to(_I64)))[esc_t]
    blob[at[:, None] + torch.arange(8)] = records.to(torch.int8).view(torch.uint8)
    return blob, (seg // 4).reshape(-1)


def _refuse_rows(bad: torch.Tensor, row0: int, why: str) -> None:
    if bool(bad.any()):
        raise GrammarError(f"MCW1 row {row0 + int(bad.nonzero()[0, 0])}: {why}")


def _encode_rows(W: torch.Tensor, scale: torch.Tensor, k: int, kind: int, row0: int):
    """Rows of one band -> (labels ``[n, stride]``, carry blob, words per tile).

    The label and the carry come from the section 4 split. Before it returns, the writer decodes its own
    label and carry bytes and refuses a block whose point differs (``WIRE.md`` A7)."""
    n, D = W.shape
    nb = D // MCW1_BLOCK_ELEMS
    zero = scale == 0
    _refuse_rows(zero & W.ne(0).any(1), row0, "a +0.0 scale is only for an all-zero row")
    x = (W / torch.where(zero, 1.0, scale.to(W.dtype))[:, None]).view(n, nb, MCW1_BLOCK_ELEMS)
    y2 = 2 * _nearest_e8(x)
    _refuse_rows(y2.abs().amax((1, 2)) > MCW1_N_ABS_MAX, row0,
                 f"|n| = |2Y| exceeds {MCW1_N_ABS_MAX}; the row scale is too small (WIRE.md 3.3 limits)")
    y2 = y2.to(_I64)
    L, c2 = mcw1_encode_y2(y2, k)
    if kind == 0:
        over = c2.any(-1)
        if bool(over.any()):
            y2[over] = _clip(x[over], k)
            L, c2 = mcw1_encode_y2(y2, k)
        _refuse_rows(c2.any((1, 2)), row0, "kind 0 has a block with a nonzero carry (WIRE.md A7)")
    _refuse_rows(((c2 < -128) | (c2 > 127)).any((1, 2)), row0,
                 "an escape 2C is outside [-128, 127] (WIRE.md 3.3 limits)")
    labels, blob, words = _pack_labels(L, k, mcw1_row_stride(D, k)), torch.zeros(0, dtype=torch.uint8), None
    wire_n = mcw1_decode_labels(_unpack_labels(labels, k, nb), k, normative=True)
    if kind:
        blob, words = _carry_segments(c2, D)
        offsets = torch.cat((torch.zeros(1, dtype=_I64), words.cumsum(0)))
        guarded = F.pad(blob, (0, MCW1_GUARD_BYTES))  # the wire's zero guard
        wire_n = mcw1_add_carry(wire_n, _carries(offsets, guarded, torch.arange(n), D), k)
    _refuse_rows((wire_n != y2).any((1, 2)), row0, "the reference decode of the written bytes differs from the "
                 "encoded point (WIRE.md A7)")
    return labels, blob, words


def _chunks(start: int, stop: int, D: int):
    step = max(1, _CHUNK_WEIGHTS // D)
    return ((a, min(a + step, stop)) for a in range(start, stop, step))


def _bytes(t: torch.Tensor) -> bytearray:
    flat = t.contiguous().view(torch.uint8).reshape(-1)
    out = bytearray(flat.numel())
    if out:
        torch.frombuffer(out, dtype=torch.uint8).copy_(flat)
    return out


def _encode(W: torch.Tensor, scale: torch.Tensor, kind: int, header: Mcw1Header, bands: dict) -> bytes:
    N, D = W.shape
    labels, blobs, words = [], [], []
    for first, stop, k in ((0, header.split_row, header.k_hot), (header.split_row, N, header.k_cold)):
        for a, b in _chunks(first, stop, D):
            rows, blob, w = _encode_rows(W[a:b], scale[a:b], k, kind, a)
            labels.append(rows.reshape(-1))
            blobs.append(blob)
            words.append(w)
    tiles = {}
    if kind:
        offsets = torch.cat((torch.zeros(1, dtype=_I64), torch.cat(words).cumsum(0)))
        tiles = dict(tile_headers=_bytes(_u32(offsets)), carry_payload=_bytes(torch.cat(blobs)))
    return pack_mcw1(N=N, D=D, kind=kind, scales=_bytes(scale), labels_payload=_bytes(torch.cat(labels)), **bands,
                     **tiles)


def _u32(words: torch.Tensor) -> torch.Tensor:
    """u32 words as their ``int32`` bit patterns, little-endian on the wire."""
    if bool((words > 0xFFFFFFFF).any()):
        raise GrammarError("MCW1 carry blob exceeds 2**32 words (16 GiB)")
    return (words - ((words >> 31) << 32)).to(torch.int32)


def _check_weight(weight) -> torch.Tensor:
    if not (isinstance(weight, torch.Tensor) and weight.is_floating_point() and weight.ndim == 2):
        raise GrammarError("encode_mcw1: weight must be a 2-D floating-point tensor [N, D]")
    W = weight.detach().to("cpu", torch.float64)
    if not bool(torch.isfinite(W).all()):
        raise GrammarError("encode_mcw1: weight holds a NaN or an infinity")
    return W


def _scales_from(alpha: float, rms: torch.Tensor) -> torch.Tensor:
    if not (isinstance(alpha, (int, float)) and math.isfinite(alpha) and alpha > 0):
        raise GrammarError(f"encode_mcw1: alpha is {alpha!r}; it must be finite and positive")
    s = (rms * alpha).to(torch.float16)
    if not bool(torch.isfinite(s).all()):
        raise GrammarError(f"encode_mcw1: alpha {alpha!r} times the row RMS overflows FP16")
    # An all-zero row keeps +0.0 (WIRE.md A4); a nonzero row whose scale underflows gets the FP16 minimum.
    return torch.where((s == 0) & (rms > 0), torch.tensor(_FP16_MIN, dtype=torch.float16), s)


def _check_scales(scales, N: int) -> torch.Tensor:
    if not (isinstance(scales, torch.Tensor) and scales.dtype == torch.float16 and tuple(scales.shape) == (N,)):
        raise GrammarError(f"encode_mcw1: scales must be a float16 tensor of shape [{N}]")
    s = scales.detach().cpu()
    if not bool((torch.isfinite(s) & (s.view(torch.int16) >= 0)).all()):
        raise GrammarError("encode_mcw1: each scale must be finite with a clear sign bit (no -0.0; WIRE.md A4)")
    return s


def _fit(W, rms, kind, header, bands, target_bpw) -> bytes:
    """The smallest ``alpha`` whose unit fits ``floor(N * D * target_bpw / 8)`` bytes, by bisection.

    A gallop by factors of 2 from ``alpha = 1`` (scale = row RMS) brackets the budget. The bisection
    ends at its float64 fixed point. A scale vector that was encoded before is not encoded again,
    so the rounds that change no FP16 scale cost nothing. The result fits; bytes are not proven
    monotone in ``alpha``, so it is the edge of a fitting interval."""
    if kind != 1:
        raise GrammarError("encode_mcw1: target_bpw needs kind 1; kind 0 bytes do not depend on the scale")
    if not (isinstance(target_bpw, (int, float)) and math.isfinite(target_bpw) and target_bpw > 0):
        raise GrammarError(f"encode_mcw1: target_bpw is {target_bpw!r}; it must be finite and positive")
    N, D = W.shape
    budget = math.floor(Fraction(target_bpw) * N * D / 8)
    if header.total_bytes > budget:  # the unit with no carry is the smallest of this shape
        raise GrammarError(f"encode_mcw1: target_bpw {target_bpw} gives {budget} bytes; a unit of this shape "
                           f"needs at least {header.total_bytes}")
    seen = {}

    def trial(alpha):
        """(scale key, fits, unit). Only a scale vector not seen before is encoded; scales are monotone
        in alpha, so a seen vector inside the bracket is the vector of one of its ends."""
        try:
            scale = _scales_from(alpha, rms)
        except GrammarError:
            return None, False, None
        key = tuple(scale.view(torch.int16).tolist())
        if key in seen:
            return key, seen[key], None
        try:
            unit = _encode(W, scale, kind, header, bands)
        except GrammarError:
            unit = None
        seen[key] = unit is not None and len(unit) <= budget
        return key, seen[key], unit if seen[key] else None

    lo = hi = None
    alpha = 1.0
    key, fits, best = trial(alpha)
    while not fits:  # gallop up until a unit fits; FP16 overflow ends it
        if key is None:
            raise GrammarError(f"encode_mcw1: no FP16 row scale fits {budget} bytes (target_bpw {target_bpw})")
        lo, alpha = alpha, 2 * alpha
        key, fits, best = trial(alpha)
    hi = alpha
    while lo is None:  # gallop down until a unit does not fit
        down, fits, unit = trial(hi / 2)
        if down == key:  # every row scale is at the FP16 floor: no smaller alpha gives other bytes
            return best
        if not fits:
            lo = hi / 2
        else:
            hi, key, best = hi / 2, down, unit
    while lo < (mid := (lo + hi) / 2) < hi:
        _, fits, unit = trial(mid)
        if fits:
            hi, best = mid, unit or best
        else:
            lo = mid
    return best


def encode_mcw1(weight: torch.Tensor, *, k: int | None = None, kind: int = 1, split_row: int = 0,
                k_hot: int | None = None, k_cold: int | None = None, alpha: float | None = None,
                target_bpw: float | None = None, scales: torch.Tensor | None = None) -> bytes:
    """Encode a row table ``[N, D]`` as one MCW1 v1.4 unit.

    Give one of ``scales`` (FP16 ``[N]``), ``alpha`` (scale = FP16(alpha * row RMS)) or ``target_bpw``
    (kind 1: the smallest alpha whose all-in bytes fit ``floor(N * D * target_bpw / 8)``). Each block is
    the nearest E8 point of ``w / scale``. kind 1 stores the carry; kind 0 clips to a zero carry."""
    W = _check_weight(weight)
    N, D = W.shape
    bands = dict(k=k, split_row=split_row, k_hot=k_hot, k_cold=k_cold)
    header = mcw1_header(N, D, kind, **bands)
    given = [name for name, value in (("scales", scales), ("alpha", alpha), ("target_bpw", target_bpw))
             if value is not None]
    if len(given) != 1:
        raise GrammarError(f"encode_mcw1 needs exactly one of scales, alpha and target_bpw; got {given or 'none'}")
    rms = W.square().mean(1).sqrt()
    if target_bpw is not None:
        return _fit(W, rms, kind, header, bands, target_bpw)
    scale = _check_scales(scales, N) if scales is not None else _scales_from(alpha, rms)
    return _encode(W, scale, kind, header, bands)


# ---------------------------------------------------------------------------------------------- tensors and decode
@dataclass(frozen=True)
class Mcw1Tensors:
    """The resident planes. ``hdr`` holds the u32 word offsets as ``int32`` bit patterns."""

    header: Mcw1Header
    scales: torch.Tensor
    labels: torch.Tensor
    hdr: torch.Tensor | None
    blob: torch.Tensor | None


def mcw1_to_tensors(data_or_planes, *, device=None, validate_carries: bool = True) -> Mcw1Tensors:
    """The resident planes of a unit. Bytes are parsed, and by default each carry segment is checked."""
    p = data_or_planes if isinstance(data_or_planes, Mcw1Planes) else parse_mcw1(
        data_or_planes, validate_carries=validate_carries)

    def plane(view, dtype):
        t = torch.frombuffer(bytearray(view), dtype=dtype)
        return t if device is None else t.to(device)

    kind = p.header.kind
    return Mcw1Tensors(p.header, plane(p.scales, torch.float16), plane(p.labels, torch.uint8),
                       plane(p.tile_headers, torch.int32) if kind else None,
                       plane(p.carry_blob, torch.uint8) if kind else None)


def _refuse_tiles(bad: torch.Tensor, rows: torch.Tensor, why) -> None:
    """Refuse the first (row, tile) in ``bad``; ``why(r, t)`` names the reason."""
    if bool(bad.any()):
        r, t = bad.nonzero()[0].tolist()
        raise SchemaError(f"MCW1 carry segment of row {int(rows[r])} tile {t}: {why(r, t)}")


def _carries(hdr: torch.Tensor, blob: torch.Tensor, rows: torch.Tensor, D: int) -> torch.Tensor:
    """``2C`` of each block of ``rows`` (zero without a carry) -> ``[n, nb, 8]``; ``hdr`` holds u32 words.

    Each byte it reads lies inside its own segment, and it refuses a code in 240..254, so planes
    that did not come through ``parse_mcw1`` cannot decode to a wrong point."""
    nb, ntile = D // MCW1_BLOCK_ELEMS, mcw1_ntile(D)
    tile = torch.arange(ntile)
    index = rows[:, None] * ntile + tile
    start, b = 4 * hdr[index], 4 * hdr[index + 1]
    words = (torch.clamp(nb - MCW1_TILE_BLOCKS * tile, max=MCW1_TILE_BLOCKS) + 31) // 32
    _refuse_tiles(b > blob.numel(), rows, lambda r, t: f"it reaches past the carry blob ({blob.numel()} bytes)")
    _refuse_tiles((b < start) | ((b > start) & (b - start < 4 * words)), rows,
                  lambda r, t: "it starts after it ends or is shorter than its mask")
    block = torch.arange(MCW1_TILE_BLOCKS)
    live = (b > start)[..., None] & (MCW1_TILE_BLOCKS * tile[:, None] + block < nb)
    a = start[..., None]
    has = live & ((blob[torch.where(live, a + block // 8, 0)].to(_I64) >> (block % 8)) & 1).bool()
    m, base = has.sum(-1), a + 4 * words[:, None]
    _refuse_tiles((b > start) & (b - start < 4 * words + m), rows, lambda r, t: "it is shorter than its codes")
    code = blob[torch.where(has, base + has.cumsum(-1) - has.to(_I64), 0)].to(_I64)
    esc = has & (code == MCW1_ESCAPE_CODE)
    need = torch.where(b > start, 4 * ((4 * words + m + 8 * esc.sum(-1) + 3) // 4), 0)
    _refuse_tiles(need != b - start, rows, lambda r, t: f"it has {int(b[r, t] - start[r, t])} bytes; it needs "
                  f"{int(need[r, t])} for its mask, codes and escapes")
    illegal = has & (code >= MCW1_ROOT_COUNT) & ~esc
    _refuse_tiles(illegal.any(-1), rows, lambda r, t: f"code {int(code[r, t][illegal[r, t]][0])} is illegal; "
                  f"only 0..239 and 255 are codes (240..254 are refused)")
    at = base + m[..., None] + 8 * (esc.cumsum(-1) - esc.to(_I64))
    records = blob[torch.where(esc, at, 0)[..., None] + torch.arange(8)].view(torch.int8).to(_I64)
    c2 = torch.where(esc[..., None], records, MCW1_ROOTS2.to(_I64)[torch.where(has & ~esc, code, 0)])
    c2 = torch.where(has[..., None], c2, 0)
    return c2.view(len(rows), ntile * MCW1_TILE_BLOCKS, 8)[:, :nb]


def decode_mcw1_rows(data_or_planes_or_tensors, row_ids: torch.Tensor | Sequence[int]) -> torch.Tensor:
    """Bit-exact CPU reference gather: rows -> ``[len(row_ids), D]`` ``bfloat16``."""
    t = data_or_planes_or_tensors
    if not isinstance(t, Mcw1Tensors):
        t = mcw1_to_tensors(t, validate_carries=True)
    h = t.header
    rows = torch.as_tensor(row_ids).cpu()
    if rows.is_floating_point() or rows.is_complex() or rows.dtype == torch.bool or rows.ndim != 1:
        raise GrammarError("decode_mcw1_rows: row_ids must be a 1-D sequence of integers")
    rows = rows.to(_I64)
    if len(rows) and not bool(((rows >= 0) & (rows < h.N)).all()):
        raise GrammarError(f"decode_mcw1_rows: a row id is outside 0..{h.N - 1}")
    nb = h.D // MCW1_BLOCK_ELEMS
    scales, labels = t.scales.cpu(), t.labels.cpu()
    signed = (scales[rows].view(torch.int16) < 0).nonzero()
    if len(signed):
        raise SchemaError(f"decode_mcw1_rows: the scale of row {int(rows[signed[0, 0]])} has the sign bit set; "
                          f"a zero coordinate must decode to +0.0 (WIRE.md A4)")
    if h.kind:
        hdr, blob = t.hdr.cpu().to(_I64) & 0xFFFFFFFF, t.blob.cpu()
    out = torch.empty((len(rows), h.D), dtype=torch.bfloat16)
    for hot, k, stride in ((True, h.k_hot, h.row_stride_hot), (False, h.k_cold, h.row_stride_cold)):
        where = ((rows < h.split_row) == hot).nonzero()[:, 0]
        for a, b in _chunks(0, len(where), h.D):
            r = rows[where[a:b]]
            first = torch.where(r < h.split_row, r * stride, h.cold_label_offset + (r - h.split_row) * stride)
            n = mcw1_decode_labels(_unpack_labels(labels[first[:, None] + torch.arange(stride)], k, nb), k)
            if h.kind:
                n = mcw1_add_carry(n, _carries(hdr, blob, r, h.D), k)
            n = n.view(len(r), h.D)
            zero = ((scales[r] == 0) & n.ne(0).any(1)).nonzero()
            if len(zero):  # +0.0 times a negative n would be -0.0
                raise SchemaError(f"decode_mcw1_rows: row {int(r[zero[0, 0]])} has scale +0.0 and a nonzero point; "
                                  f"a +0.0 scale is only for an all-zero row (WIRE.md A4)")
            out[where[a:b]] = (scales[r].float()[:, None] * n.float() * 0.5).to(torch.bfloat16)
    return out


def decode_mcw1(data_or_planes_or_tensors) -> torch.Tensor:
    """The whole table, ``[N, D]`` ``bfloat16``."""
    t = data_or_planes_or_tensors
    if not isinstance(t, Mcw1Tensors):
        t = mcw1_to_tensors(t, validate_carries=True)
    return decode_mcw1_rows(t, torch.arange(t.header.N))
