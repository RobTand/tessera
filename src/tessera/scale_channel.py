"""Segment 2b per output channel: the scale plane an FP8 tensor core consumes.

S6b and the LUT plane set one scale per half of sixteen weights along a row:
the layout NVFP4's block-scaled MMA takes, and the plane that carries the
column structure an E2M1 tile cannot express by itself
(``tessera-scale-plane-buys-column-structure``).  An E4M3 tile carries its
own exponent, and the FP8 MMA that executes it takes **one scale per output
channel** -- ``compressed-tensors``' ``strategy: channel`` -- so on that grid
the block plane is redundant twice over: it spends a quarter-bit per weight
the tile does not need, and it is not the scale layout the kernel reads.
Measured on six GLM experts at 4.0 bpp, the window body over a per-channel
plane is 1.07x better than over the LUT plane at the same bytes
(``docs/measurements/tessera-window-body-2026-09-02.md``).

The CHANNEL plane (``ScalePlaneKind.CHANNEL``, schema minor 3) is spelled
with elements the wire already has: the row scale rides the **DIAG_SV**
plane -- one fp16 per output row, the field segment 2a already declares --
over the unit's fp32 ``global_scale``, and SCALE_BASE, SCALE_REFINE and
DIAG_SU are absent.  A weight decodes as ``grid_value(code) * global *
sv[row]``.  No plane kind, element width or order changes, which is why it
is a minor.

The fit is the same discipline as the block planes': an initial scale from
the row's RMS against the modelled source spread, then least-squares refits
to the codes the trellis chose, every scale **landed on the stored fp16
word** before the trellis sees it again, so the encoder quantises against
exactly what the decoder reconstructs.
"""

from __future__ import annotations

import math
from functools import lru_cache, partial
from typing import NamedTuple

import torch

from .alphabet import GAUSSIAN_SOURCE, GridCacheKey, PayloadGrid, grid_cache_key
from .canonical import fits_uint
from .errors import GrammarError
from .row_weight import check_row_weight

__all__ = [
    "default_channel_sigma",
    "channel_global",
    "check_refit_metric",
    "check_row_weight",
    "land_channel_scale",
    "initial_channel_scale",
    "refit_channel_scale",
    "land_at_least",
    "channel_scale_field",
]

#: fp16's largest finite value; a stored row word may not exceed it.
_FP16_MAX = 65504.0
#: The exponent field of an fp32 word: alone, it is the value's binade.
_FP32_EXPONENT = 0x7F800000
#: The largest ``|e|`` for which the manifest can write a global ``2^e``: it
#: writes the exact ratio, so ``2^|e|`` must be a varint the codec holds.
#: Read off ``canonical.fits_uint``, the codec's one statement of its range.
_WIRE_EXPONENT = next(k for k in range(4096) if not fits_uint(2 ** (k + 1)))


@lru_cache(maxsize=32)
def _default_sigma_cached(key: GridCacheKey) -> float:
    return _default_sigma(key.grid.values)


def _default_sigma(values: "tuple[float, ...]") -> float:
    """The RTN-optimal Gaussian spread on the grid's scalar values, in grid units.

    Derived from the objective rather than chosen: over a **quarter-binade**
    ladder of spreads below the grid's peak (``peak * 2^(-k/4)``, forty rungs,
    ten binades), the one whose nearest-value error on a unit Gaussian is
    smallest, relative to the variance quantised.  On E2M1 this lands near
    ``peak / 2.7``; on E4M3, whose values are log-spaced, the objective is
    periodic in the binade and nearly flat across it: the four rungs of one
    binade span 1.1% and the winner -- ``448 * 2^-2.25 = 94.18`` -- beats the
    runner-up by 0.11%, so the ladder is choosing between near-equals.

    The step is a quarter binade and **is not dyadic**, which is worth saying
    plainly because the docstring said the opposite: the four rungs of a
    binade sit in four different residue classes of ``log2(sigma)``, and which
    class the ladder lands in is decided by that 0.11%.  Where the table's
    outermost entry then *snaps* is a different question from the one this
    objective asks -- a scalar RTN quantiser is not how the window body uses
    the table (issue #89).

    Measured, and recorded because the margin is so thin.  Under
    ``sigma -> 2^k sigma`` this plane's encode is *exactly* invariant (every
    stored fp16 row word is bit-identical and the whole table scales by
    ``2^k``), so on E4M3 the forty rungs are four residues, not forty spreads.
    A window-body sweep across one binade at 8 b/wt on a massive-activation
    unit puts the Hessian-weighted error of those four at 1.00 / 1.18 / 1.32 /
    1.35 -- and the residue this objective picks by 0.11% is the 1.00.  The two
    objectives agree on the winner and the loser and swap the middle pair, so
    the constant is right here for a reason it cannot see, on a margin that
    could not have justified it.  Do not read that as licence to re-derive the
    constant against the window body: the effect is 0.1% at 4 b/wt, where the
    E4M3 wire ships, and it inverts -- the alternative measures 0.9677, better
    than the default -- once the refit is given the full Hessian production
    uses.  That inversion is **one pair at one refit count, not a ladder**:
    nobody has walked the seven bands under the full-H objective, so it says
    the production objective moves this and does not say where the optimum is.
    Evidence: ``experiments/results/ts89_ladder.json``,
    ``ts89_residue_ladder.json``, ``ts89_fullh.json``.

    Deterministic: the source is ``GAUSSIAN_SOURCE``'s fixed quantile sample.
    """
    scalar = torch.tensor(sorted(set(values)), dtype=torch.float64)
    peak = float(scalar.abs().max())
    sample = torch.tensor(GAUSSIAN_SOURCE(1 << 12, 1.0), dtype=torch.float64)
    best, best_err = None, None
    for k in range(0, 40):
        sigma = peak * 2.0 ** (-k / 4)
        # Nearest grid value to each sample expressed in grid units.
        scaled = sample * sigma
        # On a sorted scalar alphabet the nearest value is one of the two
        # neighbours of the insertion point.  Subtract those same float64
        # values directly: this preserves the exhaustive minimum exactly,
        # including midpoint ties, without a samples-by-alphabet matrix
        # (roughly 2 GiB per spread for BF16).
        right = torch.searchsorted(scalar, scaled).clamp_max(scalar.numel() - 1)
        left = (right - 1).clamp_min(0)
        err = torch.minimum((scaled - scalar[left]).abs(),
                            (scaled - scalar[right]).abs())
        rel = float((err * err).mean() / (sigma * sigma))
        if best_err is None or rel < best_err:
            best, best_err = sigma, rel
    return float(best)


def default_channel_sigma(grid: PayloadGrid) -> float:
    """The per-channel plane's modelled source spread for ``grid``, in grid units.

    A row is first scaled so its RMS sits at this spread; the window table
    (and a TCQ forest under this plane) models the same Gaussian.  It is the
    starting point the refit moves from, not a constraint on the fit.
    """
    # Check all three PyTorch mode stacks inline so scale_channel stays decoupled from _encode_tables.
    if (
        torch._C._len_torch_dispatch_stack()
        or torch._C._len_torch_function_stack()
        or torch._ops._len_torch_dispatch_stack_pre_dispatch()
    ):
        return _default_sigma(grid.values)
    key = grid_cache_key(grid)
    if key is None:
        return _default_sigma(grid.values)
    return _default_sigma_cached(key)


def check_refit_metric(metric: torch.Tensor, cols: int) -> torch.Tensor:
    """Refuse a refit metric that is not this unit's, and say which it is.

    Every refit that takes a metric reads it as ``[cols]`` (the diagonal
    objective) or ``[cols, cols]`` (the full Hessian).  Only the *rank* was
    checked, so a metric of the wrong width reached the arithmetic and came
    back as a raw ``RuntimeError`` about broadcasting or matmul shapes -- and a
    length-1 metric broadcast silently, weighting every column equally under a
    name that says it does not.  A metric belongs to a unit's columns; one that
    does not fit them is a caller error, and it is refused by name.
    """
    if metric.ndim == 1:
        if metric.numel() != cols:
            raise GrammarError(
                f"a per-column refit metric holds one weight per input column: "
                f"{metric.numel()} for {cols} columns"
            )
    elif metric.ndim == 2:
        if tuple(metric.shape) != (cols, cols):
            raise GrammarError(
                f"a full-Hessian refit metric is [cols, cols]: "
                f"{tuple(metric.shape)} for {cols} columns"
            )
    else:
        raise GrammarError(
            f"a refit metric is per-column [cols] or a full [cols, cols] Hessian, "
            f"got shape {tuple(metric.shape)}"
        )
    return metric


def _refit_checks(metric, cols, field):
    check_refit_metric(metric, cols)
    if metric.is_complex():
        raise GrammarError(f"{field} must be real")
    diagonal = metric if metric.ndim == 1 else metric.diagonal()
    return (
        ((diagonal >= 0).all(), f"{field} diagonal must contain finite non-negative values"),
        (metric.float().isfinite().all(), f"{field} must contain only finite values in float32"),
    )


def channel_global(scale: torch.Tensor, row_weight: "torch.Tensor | None" = None) -> float:
    """A power of two that puts the median row scale near one.

    fp16 holds five decades; a global keeps every row's stored word normal
    whatever the tensor's magnitude, and a power of two keeps the product
    ``word * global`` exact in fp32.

    The manifest writes it as a ratio, so it is writable exactly while the
    median row scale's binade is inside the codec's varint
    (``canonical.fits_uint``, 64 bits: exponents down to -63).  No grid peak
    enters: the row scale is ``rms / sigma``.  Measured with ``encode_linear``
    on ``randn`` rows: E4M3 (sigma ~2**7) writes at median row rms ``2**-40``
    and is refused at ``2**-60``; BF16 (sigma 1) writes at ``2**-63`` and is
    refused at ``2**-64`` -- a dead tensor either way.

    A finite row scale above ``65504`` times this binade has no fp16 word over
    it, and is refused here, where the global is decided (tessera#2841).

    ``row_weight`` (``check_row_weight``) makes the median the **weighted**
    lower median: the binade centres the rows that carry half the output
    Fisher mass, not half the rows.  A row word keeps a full fp16 mantissa
    anywhere between ``2^-14`` and ``65504``, so the global decides only which
    rows fall off the normal range; under a weight those are the rows the
    objective prices least.  The top row is a constraint, not a preference:
    a weighted binade too low to hold it is raised to the smallest that does,
    so a weight never refuses a tensor the unweighted global accepts.  The
    weighted rank is decided exactly (``_weighted_lower_median``): a sum in
    float would absorb a light row into a heavy one and pick the wrong
    binade.  And the weighted binade is kept on the wire: one whose ratio the
    codec cannot write is moved to the nearest binade it can
    (``_WIRE_EXPONENT``), still holding the top row.
    """
    return _channel_globals(scale.reshape(1, -1), [check_row_weight(row_weight, scale.numel())])[0]


def _channel_globals(scales, row_weights=None):
    # Sorting puts invalid rows last.  The lower median is the first rank whose
    # cumulative weight reaches half the total: under unit weights the sums are
    # exact integers and that rank is ``(n - 1) // 2``, positive.median()'s.
    if not scales.shape[1]:
        return [1.0] * scales.shape[0]
    if not scales.is_floating_point():
        scales = scales.double()
    positive = scales.isfinite() & (scales > 0)
    ordered, order = scales.masked_fill(~positive, float("inf")).sort(dim=1)
    last = (positive.sum(dim=1, keepdim=True) - 1).clamp_min(0)
    weighted = [w is not None for w in (row_weights or ())]
    middle = last // 2
    if any(weighted):
        order_host, positive_host = order.cpu(), positive.cpu()
        middle = middle.cpu()
        for unit, w in enumerate(row_weights):
            if w is not None:
                mass = w.to("cpu", torch.float64).masked_fill(~positive_host[unit], 0)
                middle[unit, 0] = _weighted_lower_median(mass[order_host[unit]].tolist())
        middle = middle.to(scales.device)
    # The median and the loudest row leave the device in one host read.
    picked = ordered.gather(1, torch.cat([middle, last], dim=1)).tolist()
    globals_ = [2.0 ** math.floor(math.log2(m)) if math.isfinite(m) else 1.0 for m, _ in picked]
    for unit, ((_, top), g) in enumerate(zip(picked, globals_)):
        if unit < len(weighted) and weighted[unit]:
            if _FP16_MAX * g < top < math.inf:
                g = 2.0 ** math.ceil(math.log2(top / _FP16_MAX))
            globals_[unit] = g = _wire_binade(g, top)
        if _FP16_MAX * g < top < math.inf:
            loud = int((positive[unit] & (scales[unit].double() > _FP16_MAX * g)).sum())
            raise GrammarError(
                f"{loud} of {scales.shape[1]} row scales are above fp16's range over a "
                f"global of {g}; the largest is {top} and the largest word is {_FP16_MAX * g}"
            )
    return globals_


def _weighted_lower_median(mass: "list[float]") -> int:
    """The first rank whose prefix mass reaches the rest, decided exactly.

    ``mass`` is in ascending scale order.  Rank ``k`` qualifies when
    ``sum(mass[:k+1]) >= sum(mass[k+1:])``.  ``math.fsum`` rounds the exact
    sum correctly, so the sign of the difference is the exact sign, and no
    ratio between weights can absorb one into another.  The predicate is
    monotone in ``k``, so a bisection finds the first rank.
    """
    lo, hi = 0, len(mass) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        terms = mass[:mid + 1] + [-m for m in mass[mid + 1:]]
        try:
            diff = math.fsum(terms)
        except OverflowError:
            ratios = [m.as_integer_ratio() for m in terms]
            common = max(d for _, d in ratios)
            diff = sum(n * (common // d) for n, d in ratios)
        if diff >= 0:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _wire_binade(g: float, top: float) -> float:
    """The binade nearest ``g`` that the wire can write and that holds ``top``.

    ``g`` itself when no such binade exists; the manifest then refuses it by
    name, as it refuses an unweighted global out of range.
    """
    e = round(math.log2(g))
    landed = min(max(e, -_WIRE_EXPONENT), _WIRE_EXPONENT)
    if landed != e and not _FP16_MAX * 2.0 ** landed < top < math.inf:
        return 2.0 ** landed
    return g


class _ChannelInit(NamedTuple):
    work: torch.Tensor
    sigma: float
    reach: float | torch.Tensor | None
    row_weight: torch.Tensor | None = None


class _ChannelRefit(NamedTuple):
    work: torch.Tensor
    units: torch.Tensor
    stored: torch.Tensor
    global_scale: float
    metric: torch.Tensor | None
    floor: torch.Tensor | None


def land_channel_scale(
    scale: torch.Tensor, global_scale: float
) -> "tuple[torch.Tensor, torch.Tensor]":
    """Store ``scale`` as fp16 words over ``global_scale``.

    Returns ``(stored fp16 [rows], effective fp32 [rows])`` where the
    effective scale is re-derived from the stored word -- the value the
    decoder will reconstruct and therefore the one the trellis quantises
    against.  A zero or non-finite row lands on the floor the clamp applies to
    every row, so that no target is ever divided by zero; its codes decode to
    nothing either way.  That floor is ``2^-14``, the smallest positive
    **normal** fp16 word -- not the smallest positive one, since fp16's
    subnormals run down to ``2^-24``.  Staying above them is what keeps every
    stored row word carrying its full mantissa.

    The clamp at the top word saturates, and this function does not refuse it:
    a host read here would cost every refit pass one.  The callers own the
    refusal.  The initial plane's rows are refused by :func:`channel_global`.
    A floor is refused by :func:`_bump_below_floor`.  A refit candidate may
    saturate, because its accept test prices the landed word.  A direct call
    with another global saturates silently.
    """
    if global_scale <= 0 or not math.isfinite(global_scale):
        raise GrammarError(f"the CHANNEL global scale must be positive and finite, got {global_scale}")
    word = scale.float() / global_scale
    word = torch.where(torch.isfinite(word) & (word > 0), word, torch.full_like(word, 2.0 ** -14))
    stored = word.clamp(2.0 ** -14, _FP16_MAX).to(torch.float16)
    return stored, stored.float() * global_scale


def initial_channel_scale(
    work: torch.Tensor, sigma: float, reach: "float | torch.Tensor | None" = None,
    row_weight: "torch.Tensor | None" = None,
) -> "tuple[torch.Tensor, torch.Tensor, float]":
    """The initial plane: every row's RMS lands on ``sigma`` grid units, and
    every **raised** row's largest weight lands at or inside the body's
    ``reach``.

    ``reach`` is the largest magnitude, in grid units, the body can emit: the
    window table's extreme entry, or the largest reachable TCQ value for
    each column's rate and completion depth.
    A row whose largest weight would land beyond it starts lower instead, at
    the sigma that puts that weight exactly on the reach, because nothing
    downstream recovers a clipped weight -- the trellis can only emit the
    reach for it, and the refit is a least-squares step on the codes the
    trellis chose, which re-inflates a globally lowered sigma back to the
    clip.  Rows inside the reach are untouched, so on a light-tailed source
    this is the plain RMS start byte for byte; ``None`` is that start for
    every row.

    **The raise is a lower bound, so it is landed upward.**  ``scale = amax /
    reach`` is a lower bound: an effective scale below it puts ``amax /
    effective`` back past the reach and clips the very weight the raise exists
    for.  The ordinary cast rounds to nearest, so :func:`_bump_below_floor`
    steps a raised row to the next fp16 word wherever that cast fell short.
    The same helper serves :func:`land_at_least`, so the start that computes a
    reach floor and the refit that re-imposes one cannot disagree about the
    landing rule.

    Before that correction, 29609 of 87870 raised rows over 196 dense
    Qwen3-0.6B Linears at E4M3/L=14 landed short, worst relative shortfall
    3.2e-4 (issue #87, ``experiments/reach_land_census.py``).  This is a
    contract repair, not a quality result: the shipping refit runs with
    ``refit_reach_floor=False`` and may move a row below the bound again.  The
    mask is deliberately the raise's ``over`` mask.  An unraised row keeps its
    plain RMS word; the measured half-ulp boundary left by that narrower rule
    is tracked separately by issue #115.

    A **bf16-valued source** has no shortfall at all, and not by luck: the BF16
    reach is exactly 4.0 and the global is a power of two, so
    ``amax / 4 / global`` is exact in fp16.  0 of 100575 raised rows landed
    short over the same 196 Linears.  That is a fact about the source and not
    about the wire -- fed fp32 weights the same plane lands short, which is why
    two of ``audit_byte_baseline``'s BF16 shape cases (``torch.randn``, fp32)
    would move under a landing change while the identical fixtures snapped to
    bf16 would not.  Every shipped BF16 artifact has a bf16 source.

    Why per row and not per unit: the source model the alphabet and the
    table were fit to is a Gaussian, whose rows exceed the E4M3 table's
    4.08-sigma reach 4.5% of the time at width 1024.  Qwen3-0.6B's rows do
    so 25% of the time (59% of ``down_proj`` rows, up to 30 sigma), and the
    clipped entries sat in the Hessian-dominant columns.  Measured there
    (``experiments/dense_spread_fix.py``, ``dense_spread_census.py``): the
    worst unit's H-weighted error 0.410 -> 0.058 against production NVFP4
    GPTQ+JSO at 0.053, the 196-tensor geomean 0.0872 -> 0.0765 (NVFP4
    0.0955) with plain error 0.0742 -> 0.0704; a global lower sigma moved
    nothing.

    ``row_weight`` moves only the shared binade (``channel_global``): every
    row's start is its own, and a per-row factor cancels in it.

    Returns ``(stored fp16 [rows], effective fp32 [rows], global)``.
    """
    targets = _initial_targets(work, sigma, reach)
    global_scale = channel_global(targets[0], row_weight)
    stored, effective = _land_initial(*targets, global_scale, _bump_below_floor)
    return stored, effective, global_scale


def _initial_targets(work, sigma, reach):
    if not sigma > 0:
        raise GrammarError(f"the channel source sigma must be positive, got {sigma}")
    w = work.float()
    amax = w.abs().amax(dim=1)
    # An fp32 square overflows above 1.8e19, and the ``+inf`` rms sent a finite
    # row to the ``2^-14`` floor.  A row of 2.0 or louder is squared at its own
    # binade instead.  A power of two scales exactly, so a row whose squares
    # fit keeps its bits, and a row below 2.0 is divided by 1.0 (tessera#2856).
    binade = (amax.view(torch.int32) & _FP32_EXPONENT).view(torch.float32).clamp_min(1.0)
    rms = (w / binade[:, None]).pow(2).mean(dim=1).sqrt() * binade
    row_sigma = torch.full_like(rms, float(sigma))
    floor = over = None
    if isinstance(reach, torch.Tensor):
        floor = (w.abs() / reach).amax(dim=1)
        scale = rms / row_sigma
        return torch.maximum(scale, floor), floor, floor > scale
    if reach is not None:
        if not reach > 0:
            raise GrammarError(f"the body's reach must be positive grid units, got {reach}")
        # A row's largest weight in grid units is ``amax / rms * sigma``; past
        # the reach the row starts at ``reach * rms / amax`` instead.
        over = amax * float(sigma) > float(reach) * rms
        row_sigma = torch.where(over, float(reach) * rms / amax.clamp_min(1e-30), row_sigma)
        floor = amax / float(reach)
    return rms / row_sigma, floor, over


def _land_initial(scale, floor, where, global_scale, bump):
    stored, effective = land_channel_scale(scale, global_scale)
    if floor is None:
        return stored, effective
    return bump(stored, effective, floor, global_scale, where=where)


def _bump_below_floor(
    stored: torch.Tensor,
    effective: torch.Tensor,
    floor: torch.Tensor,
    global_scale: float,
    where: "torch.Tensor | None" = None,
    *, failures: list | None = None,
) -> "tuple[torch.Tensor, torch.Tensor]":
    """Step landed words below ``floor`` to the next fp16 word upward.

    This is the one home for the upward step shared by the initial reach raise
    and the refit's :func:`land_at_least`.  ``where`` restricts which rows own
    a floor; other stored words remain byte-identical.

    The step is taken on the **bit pattern**, not by multiplying by
    ``1 + 2^-10``.  Every word here is positive and finite, so incrementing the
    stored bits is exactly ``nextafter(w, +inf)`` and the result is the
    smallest word that clears the floor -- multiply-then-round is not: it
    overshoots by two ulps on 263 of 1500 sampled floors, and at the top of the
    range ``65504 * (1 + 2^-10)`` rounds to **infinity**, whose ``0 * inf`` in
    the refit's ``A s^2 - 2 B s`` is a NaN that then decides the accept test by
    comparing false.  A floor no fp16 word over this global can carry is
    refused instead: saturating would silently reinstate the very clip the
    floor exists to prevent.
    """
    short = effective < floor
    if where is not None:
        short = short & where
    bits = stored.contiguous().view(torch.int16)
    bumped = (bits + 1).view(torch.float16)
    stored = torch.where(short, bumped, stored)
    effective = stored.float() * global_scale
    over = short & ~torch.isfinite(effective)
    failed = (over | (short & (effective < floor))).any()
    if failures is not None:
        failures.append(failed)
        return stored, effective
    if not bool(failed):
        return stored, effective
    if bool(over.any()):
        raise GrammarError(
            f"{int(over.sum())} of {effective.numel()} row scale floors are above "
            f"fp16's range over a global of {global_scale}; the largest is "
            f"{float(floor.float()[short].max())} and the largest word is "
            f"{_FP16_MAX * global_scale}"
        )
    raise GrammarError(
        "landing a row scale upward left it below its floor; one ulp above "
        "a round-to-nearest cast should always clear it"
    )


def land_at_least(
    floor: torch.Tensor, global_scale: float
) -> "tuple[torch.Tensor, torch.Tensor]":
    """The smallest fp16 word over ``global_scale`` that is at least ``floor``.

    ``land_channel_scale`` rounds to nearest, which may land a hair *below* a
    scale that was computed as a lower bound.  A reach floor that is missed by
    one ulp clips the very weight it was raised for, so this casts and then
    delegates the exact next-word step to :func:`_bump_below_floor`.
    """
    return _land_initial(floor, floor, None, global_scale, _bump_below_floor)


def refit_channel_scale(
    work: torch.Tensor,
    units: torch.Tensor,
    stored: torch.Tensor,
    global_scale: float,
    metric: "torch.Tensor | None" = None,
    floor: "torch.Tensor | None" = None,
) -> "tuple[torch.Tensor, torch.Tensor]":
    """One least-squares step on the row scales, landed on fp16 words.

    With the codes fixed a row's error is ``A s^2 - 2 B s + C`` in its scale,
    ``A = <u, u>`` and ``B = <w, u>`` over the row's unscaled grid values
    ``u``; the optimum ``B / A`` is landed on a word and kept only where the
    landed word lowers the row's error, so no row ends worse than it began and
    the *step* is monotone in squared error.

    The *alternation* with the trellis is monotone only where the trellis
    descends that same error: ``trellis_weighting="scale"`` (the exporter's
    default -- ``encode_unit``'s signature default ``"none"`` minimises the
    normalised error instead), no ``ldl`` (which points the trellis at the
    compensated target while this step refits against ``work``), and
    ``metric=None``, since the Viterbi's branch metric never sees ``metric``.
    Elsewhere the step is monotone in its own error and the pair is not.

    **A row with ``B <= 0`` keeps the scale it has**, which is the hold the LUT
    plane's refit (``encode._refit_scales_lut``) and S6b's both carry.  Such a
    row's codes anti-correlate with its weights, so the parabola has no
    positive minimiser: it falls all the way to ``s -> 0``, the word floors on
    fp16's smallest positive value, and the accept test *prefers* it because
    ``A s^2 - 2 B s`` really is smaller there.  The row then decodes to about
    nothing, and the next trellis pass sees ``work / scale`` at four orders of
    magnitude, which is the residual it has to spend the column's shared path
    on.  A scale that is optimal for frozen codes and ruinous for the codes
    that follow is not a step this alternation may take.

    ``metric`` changes which error that is, and nothing else.  ``None`` is the
    plain squared error above.  A 1-D ``[cols]`` tensor is a per-input-column
    weight (the diagonal-Hessian objective ``sum_j h_j e_ij^2``, or any power
    of it).  A 2-D ``[cols, cols]`` tensor is the full Hessian, for which the
    row's true proxy loss ``(w_r - s u_r) H (w_r - s u_r)^T`` is the same
    scalar quadratic with ``A = u_r H u_r^T`` and ``B = w_r H u_r^T`` -- the
    exact form, with no exponent to choose.  The monotone guard is evaluated
    under whichever metric was asked for, so the *step* stays monotone in
    *that* error -- the alternation does not, per the paragraph above.

    ``floor`` is a per-row lower bound on the effective scale, landed upward.
    It is how the body's reach survives a refit: a least-squares step is
    amax-blind, and a row whose target exceeds ``reach * s`` clips at the
    trellis, which no later step recovers (``initial_channel_scale``).  The
    bound is applied after the guard, so a row is never left both clipping and
    "improved".

    There is no ``row_weight``: under ``sum_r w_r L_r`` a row's step, its
    accept test and its floor all compare that row's own ``L_r`` against
    itself, so a positive ``w_r`` cancels in each.  The shared global is
    fixed at the initial plane, which is where a row weight enters
    (``initial_channel_scale``).
    """
    if metric is not None:
        for valid, message in _refit_checks(metric, work.shape[1], "refit_metric"):
            if not valid:
                raise GrammarError(message)
    A, B = _refit_quadratic(work, units, metric)
    return _land_refit(A, B, stored, floor, global_scale, _bump_below_floor)


def _refit_quadratic(work, units, metric):
    W = work.float()
    U = units.float()
    if metric is None:
        A = (U * U).sum(dim=1)
        B = (W * U).sum(dim=1)
    else:
        check_refit_metric(metric, W.shape[1])
        if metric.ndim == 1:
            m = metric.to(W.dtype).to(W.device).reshape(1, -1)
            A = (U * U * m).sum(dim=1)
            B = (W * U * m).sum(dim=1)
        else:
            H = metric.to(W.dtype).to(W.device)
            UH = U @ H
            A = (UH * U).sum(dim=1)
            B = (UH * W).sum(dim=1)
    return A, B


def _land_refit(A, B, stored, floor, global_scale, bump):
    old_eff = stored.float() * global_scale
    valid = (A > 0) & (B > 0)
    candidate = torch.where(valid, B / torch.where(valid, A, 1.0), old_eff)
    new_stored, new_eff = land_channel_scale(candidate, global_scale)
    # Compare the factored quadratic difference. Subtracting separately
    # rounded losses erases improvements below their shared magnitude
    # (and made a legacy FP8 row depend on the CPU reduction order, #360).
    delta = (new_eff - old_eff) * (A * (new_eff + old_eff) - 2 * B)
    keep_new = valid & (delta < 0)
    stored_out = torch.where(keep_new, new_stored, stored)
    if floor is not None:
        floor = floor.float()
        floor_stored, floor_eff = _land_initial(floor, floor, None, global_scale, bump)
        below = stored_out.float() * global_scale < floor_eff
        stored_out = torch.where(below, floor_stored, stored_out)
    return stored_out, stored_out.float() * global_scale


def _land_batch(inputs, globals_, land):
    # A Python scalar divisor and a tensor divisor can take different CUDA
    # division kernels. Group equal globals to retain the single-unit op.
    groups = {}
    for i, g in enumerate(globals_):
        groups.setdefault(g, []).append(i)
    failures = []
    bump = partial(_bump_below_floor, failures=failures)
    results = [None] * len(inputs)
    for g, indices in groups.items():
        fields = zip(*(inputs[i] for i in indices))
        args = [None if col[0] is None else torch.stack(col) for col in fields]
        stored, effective = land(*args, g, bump)
        for i, result in zip(indices, zip(stored.unbind(), effective.unbind())):
            results[i] = result
    if failures and bool(torch.stack(failures).any()):
        # Recreate the first refusal with its own row count, floor and global.
        for args, g in zip(inputs, globals_):
            land(*args, g, _bump_below_floor)
    return results


def _run_channel_inits(reqs):
    inputs = [_initial_targets(r.work, r.sigma, r.reach) for r in reqs]
    globals_ = _channel_globals(torch.stack([scale for scale, _, _ in inputs]),
                                [r.row_weight for r in reqs])
    return [(*pair, g) for pair, g in zip(_land_batch(inputs, globals_, _land_initial), globals_)]


def _run_channel_refits(reqs):
    inputs = [(*_refit_quadratic(r.work, r.units, r.metric), r.stored, r.floor) for r in reqs]
    return _land_batch(inputs, [r.global_scale for r in reqs], _land_refit)


def channel_scale_field(
    stored: torch.Tensor, global_scale: float, rows: int, cols: int
) -> torch.Tensor:
    """The per-position scale a CHANNEL plane decodes to: ``[rows, cols]`` fp32."""
    if stored.numel() != rows:
        raise GrammarError(
            f"a CHANNEL plane holds one word per output row: {stored.numel()} words for {rows} rows"
        )
    return (stored.float() * float(global_scale)).view(rows, 1).expand(rows, cols)
