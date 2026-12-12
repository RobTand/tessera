"""Encode linear weights with an explicit encoder identity policy."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
import copy
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
import os
from concurrent.futures import ThreadPoolExecutor
import threading
from typing import Mapping, NamedTuple, Sequence

import torch

from .alphabet import (
    GAUSSIAN_SOURCE, SERIALISABLE_GRIDS, PayloadGrid, build_forest,
)
from .decode import _weights_from_codes
from .encode import EncodedUnit, encode_units
from .errors import GrammarError
from .grammar import Q256_UNIT, bresenham_rate_schedule, importance_rate_schedule
from .activation_source import (
    DEFAULT_LDLQ_BLOCK,
    _check_full_refit_metric,
    _check_hessian_diag,
    column_importance_tensor,
    validate_column_importance_scores,
)
from .wire_recipes import (DEFAULT_CHANNEL_SIGMA, DEFAULT_WINDOW_SIGMA,
                           _resolve_recipe, rung_ceiling, tcq_cap_q256)
from .manifest import BodyKind, RotationState, ScalePlaneKind, body_rate_cap
from .trellis import ConvCode
from .unit_codec import _BatchBodies, _frame_and_parse, _read_container_artifact, prepare_unit


DEFAULT_CODE = ConvCode(memory=6)
DEFAULT_GROUP = 32
DEFAULT_HALF = 16
#: Scale-plane refits per unit (``encode_unit``).  An encoder setting, not
#: wire: it changes which bytes the encoder writes, not how any reader
#: decodes them.  Recorded in the config so a merge can refuse parts built
#: at different settings.
DEFAULT_SCALE_REFIT = 4
#: Branch-metric weighting for the Viterbi (``encode_unit``).  ``"scale"``
#: weights every position by its half's scale squared so the path minimises
#: the true squared error rather than the per-half normalised one -- the
#: objective the plane refit already descends.  Measured 1.0077x at the
#: default wire on six GLM experts (every tensor 1.005-1.010x), 1.014x on the
#: span-1/S6b/refit-0 wire, at no encode cost
#: (``experiments/results/tessera_trellis_weighting_check.json``).  An encoder
#: setting, not wire; recorded in the config for the merge guard.
DEFAULT_TRELLIS_WEIGHTING = "scale"


@dataclass(frozen=True)
class ExportedUnit:
    """One serialised Linear, with the bytes it actually cost."""

    name: str
    blob: bytes
    rows: int
    columns: int
    q256: int
    exact_bytes: int

    @property
    def params(self) -> int:
        return self.rows * self.columns

    @property
    def bpp(self) -> Fraction:
        """Bits per quantizable parameter, exact -- counted, never estimated."""
        return Fraction(self.exact_bytes * 8, self.params)


def plan_cache_bound() -> int:
    """Distinct ``(grid, rung, body)`` keys the plan memo can be asked for.

    Counted, never stated: every serialisable grid contributes its whole rung
    interval under each body, and the interval's ends are the grammar's own.
    The floor is ``Q256_UNIT // arity`` on every grid, because
    ``bresenham_rate_schedule`` refuses a root below rate 1
    (``grammar._check_rate``); the ceiling is the body's cap --
    :func:`tcq_cap_q256` for TCQ (the trellis spends one payload bit on its
    code) and :func:`rung_ceiling` for the window body (which spends none).
    A grid whose arity does not divide the q256 grid has no integer rung
    interval at all and contributes no keys, which is why it is skipped rather
    than rounded.

    The writer accepts only grids in ``SERIALISABLE_GRIDS``. A research free grid
    asked of :func:`_plan_for` directly is outside this count -- it is also
    outside anything a checkpoint can carry.

    This bounds three of the memo's five axes.  ``columns`` and
    ``source_sigma`` have no bound at import time -- a width is whatever a
    checkpoint presents and a sigma is a float -- so they are NOT folded in
    here with a guessed factor: they key the outer table in
    :func:`_plan_memo`, one memo per shape a run actually presents, and the
    bound above is what each of those memos holds.  A single memo sized by
    this number alone would evict across widths, which is exactly the
    per-rung/per-unit category error tessera#46 fixed one level down.
    """
    total = 0
    for grid in SERIALISABLE_GRIDS.values():
        lo, remainder = divmod(Q256_UNIT, grid.arity)
        if remainder:
            continue                # no integer rung interval; not a key space
        total += (tcq_cap_q256(grid) - lo + 1) + (rung_ceiling(grid) - lo + 1)
    return total


_PLAN_BOUND: "list[int]" = []
_PLAN_MEMOS: "dict[tuple[int, float | None], object]" = {}
_PLAN_MEMO_LOCK = threading.Lock()


def _plan_memo(columns: int, source_sigma: "float | None"):
    """The ``(grid, rung, body)`` memo for one shape, built on first use.

    Two levels because the key space has two kinds of axis.  The rung axis is
    countable (:func:`plan_cache_bound`) and is sized exactly, so a pass over
    the whole rung space at one shape recomputes nothing on its second lap.
    The shape axes -- ``columns`` and ``source_sigma`` -- are not countable
    before a checkpoint is opened, so they key this table instead: one entry
    per shape a run actually presents, which is the run's own finite set,
    created on demand and never evicted.  Sizing the whole thing off the rung
    count alone was the bug (a literal 256 against a space nobody counted);
    folding the widths in with a guessed factor would be the same bug with a
    bigger number.

    Built lazily and behind a lock: counting the space walks every grid, which
    an import must not do, and ``encode_checkpoint`` encodes on worker threads.
    """
    key = (int(columns), source_sigma)
    memo = _PLAN_MEMOS.get(key)
    if memo is not None:
        return memo
    with _PLAN_MEMO_LOCK:
        memo = _PLAN_MEMOS.get(key)
        if memo is None:
            if not _PLAN_BOUND:
                bound = plan_cache_bound()
                if bound < 1:
                    raise GrammarError(
                        f"the plan memo's bound counted {bound} keys; a memo sized zero is "
                        "not a memo, and an empty rung space means the space, not the bound, "
                        "is wrong")
                _PLAN_BOUND.append(bound)

            def build(grid, q256, body, _columns=key[0], _sigma=key[1]):
                return _build_plan(grid, q256, _columns, body, _sigma)

            memo = lru_cache(maxsize=_PLAN_BOUND[0])(build)
            _PLAN_MEMOS[key] = memo
    return memo


class PlanCacheInfo(NamedTuple):
    """``lru_cache``'s counters, summed over the per-shape memos."""

    hits: int
    misses: int
    maxsize: int
    currsize: int
    shapes: int


def _plan_cache_info() -> PlanCacheInfo:
    infos = [memo.cache_info() for memo in list(_PLAN_MEMOS.values())]
    return PlanCacheInfo(
        hits=sum(i.hits for i in infos),
        misses=sum(i.misses for i in infos),
        maxsize=_PLAN_BOUND[0] if _PLAN_BOUND else 0,
        currsize=sum(i.currsize for i in infos),
        shapes=len(infos),
    )


def _plan_cache_clear() -> None:
    with _PLAN_MEMO_LOCK:
        _PLAN_MEMOS.clear()
        _PLAN_BOUND.clear()


def _plan_for(
    grid: PayloadGrid, q256: int, columns: int, body: BodyKind = BodyKind.TCQ,
    source_sigma: "float | None" = None,
):
    """Rate schedule and forests for one (grid, rung, width).

    Cached because the forests are an exhaustive per-rate optimisation and are
    identical for every Linear of the same width at the same rung -- on a
    288-expert MoE layer that is hundreds of units sharing one plan, and
    rebuilding it per tensor is the export's largest avoidable cost.  A
    window body has no forests: the second element is then the grid itself,
    which is what every decode-side entry point accepts in their place.

    The rate ceiling depends on the body.  The TCQ trellis spends one bit of
    the payload on its code, so its cap is ``payload_bits - 1``; the window
    body's shaping is the ``L - R`` bits of shared history, not a code bit,
    so a position may spend the grid's whole width -- ``R = payload_bits``
    is an ordinary rung there (E2M1x2 at 4.0 body bits per weight).

    ``source_sigma`` is the spread, in grid units, of the Gaussian a TCQ
    forest is optimised against -- the CHANNEL plane's rows are scaled to it
    -- and ``None`` is the amax-bounded source a block plane delivers.

    The memo is two-level and sized, not guessed: :func:`_plan_memo` holds one
    ``lru_cache`` per ``(columns, source_sigma)`` shape, each sized to the
    whole ``(grid, rung, body)`` space :func:`plan_cache_bound` counts.  So a
    second pass over any set of rungs, at any set of shapes, recomputes
    nothing -- which the 256-entry literal this replaced did not give: 25
    distinct Linear shapes x the rungs a menu asks per shape run past it, and
    a shape revisited after 256 intervening keys rebuilt its forests.
    ``_plan_for.cache_info()`` reports the counters summed over the shapes.
    """
    return _plan_memo(columns, source_sigma)(grid, q256, BodyKind(body))


def _build_plan(
    grid: PayloadGrid, q256: int, columns: int, body: BodyKind,
    source_sigma: "float | None",
):
    """One plan, built.  Memoised through :func:`_plan_for`; never called raw."""
    root = Fraction(q256 * grid.arity, 256)
    body = BodyKind(body)
    cap = body_rate_cap(body, grid)
    rates = bresenham_rate_schedule(root, columns, cap=cap)
    if body is BodyKind.WINDOW:
        return rates, grid
    samples = None if source_sigma is None else GAUSSIAN_SOURCE(1 << 14, float(source_sigma))
    forests = {
        rate: build_forest(rate, samples=samples, grid=grid) for rate in sorted(set(rates))
    }
    return rates, forests


_plan_for.cache_info = _plan_cache_info
_plan_for.cache_clear = _plan_cache_clear


#: The keys of ``ActivationSource.for_unit`` that are one tensor PER UNIT, and
#: so travel to ``encode_units`` as a sequence; every other key it emits is
#: an encoder setting the batch shares and must agree across the units.
_PER_UNIT_KEYS = ("ldl", "hessian_diag", "refit_metric", "refit_metric_trailing", "row_weight")


#: The per-unit mapping keys the JOINED trellis must share: encoder settings
#: that are one value per batch, not per unit.  The batched entry refuses a
#: mixed mapping by key; a caller that PREPARES batches -- the exporter's
#: joined fresh encodes -- partitions on this set first, so a valid run is
#: split where its schedules genuinely differ instead of refused.
SHARED_PER_UNIT_SETTINGS = frozenset(
    {"ldl_block", "refit_reach_floor", "refit_gauss_seidel"})


#: Most framing threads a batch uses: hashing and packing stop scaling well
#: before the batch does.
_FRAMING_WORKERS = 4


def _pipeline(prepare, finish, items):
    """Prepare ``items`` on the caller, run ``finish`` on a bounded pool, and
    yield ``(item, result)`` in item order.

    At most ``workers`` prepared items are in flight at once, where
    ``workers = min(cpus, len(items), _FRAMING_WORKERS)``, ``cpus`` being
    the process's CPU affinity (``os.cpu_count()`` where there is none).
    One worker or fewer runs inline.  A ``prepare`` failure is queued at its own
    item's slot rather than raised ahead of an earlier item that has not yet
    finished or been verified by the caller, so the first failing item in order
    always wins.
    """
    items = list(items)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    workers = min(cpus, len(items), _FRAMING_WORKERS)
    if workers <= 1:
        for item in items:
            yield item, finish(prepare(item))
        return
    pool = ThreadPoolExecutor(workers)
    pending: deque = deque()
    it = iter(items)
    stopped = False

    def fill():
        nonlocal stopped
        while not stopped and len(pending) < workers:
            try:
                item = next(it)
            except StopIteration:
                stopped = True
                return
            try:
                prepared = prepare(item)
            except BaseException as exc:
                pending.append((item, None, exc))
                stopped = True
                return
            pending.append((item, pool.submit(finish, prepared), None))

    try:
        fill()
        while pending:
            item, future, prep_exc = pending.popleft()
            if prep_exc is not None:
                raise prep_exc
            result = future.result()
            yield item, result
            fill()
    finally:
        pool.shutdown(cancel_futures=True)


def _stage_framing_planes(units):
    """Copy wire fields on the producer stream. Packing reads them after one wait."""
    def host(fields):
        return torch.stack([t.detach() for t in fields]).to("cpu", non_blocking=True).unbind()

    first = units[0]
    staged = [{} for _ in units]
    for name in ("window_codes", "scale_rows", "scale_lut", "scale_base", "scale_refine"):
        field = getattr(first, name)
        if field is not None and field.numel():
            for out, value in zip(staged, host(getattr(u, name) for u in units)):
                out[name] = value
    if first.diagonals is not None:
        sv = host(u.diagonals.sv for u in units)
        su = host(u.diagonals.su for u in units)
        for out, v, u in zip(staged, sv, su):
            out["diagonals"] = replace(first.diagonals, sv=v, su=u)
    if first.body is BodyKind.WINDOW or first.completion_limit == 0:
        # pack_levels checks only whether a zero-width plane has a nonzero word.
        completion = [flag.expand_as(u.completion_bits) for u, flag in
                      zip(units, host(u.completion_bits.any() for u in units))]
    else:
        completion = host(u.completion_bits for u in units)
    if first.body_bits.is_cuda:
        torch.cuda.current_stream(first.body_bits.device).synchronize()
    # ``copy``, not ``replace``: ``replace`` reads every field, and reading a
    # window unit's ``codes`` builds the int64 plane the unit does not store.
    framed = [copy.copy(unit) for unit in units]
    for unit, c, out in zip(framed, completion, staged):
        vars(unit).update(completion_bits=c, **out)
    return framed


def encode_linears_planes(
    weights: "Sequence[torch.Tensor]",
    *,
    stamp: Callable[[], bytes | None],
    grid: PayloadGrid,
    q256: int,
    names: "Sequence[str] | None" = None,
    per_unit: "Sequence[Mapping] | None" = None,
    code: ConvCode = DEFAULT_CODE,
    group: int = DEFAULT_GROUP,
    half: int = DEFAULT_HALF,
    rotation: RotationState = RotationState.NONE,
    with_diagonals: bool = False,
    completion: "int | None" = 0,
    verify: bool = True,
    scale_refit: int = DEFAULT_SCALE_REFIT,
    span: "int | None" = None,
    scale_plane: "ScalePlaneKind | None" = None,
    trellis_weighting: str = DEFAULT_TRELLIS_WEIGHTING,
    body: "BodyKind | None" = None,
    window_bits: "int | None" = None,
    window_seed: "int | None" = None,
    window_sigma: "float | None" = DEFAULT_WINDOW_SIGMA,
    channel_sigma: "float | None" = DEFAULT_CHANNEL_SIGMA,
    ldl: "Sequence[torch.Tensor | None] | None" = None,
    ldl_block: int = DEFAULT_LDLQ_BLOCK,
    hessian_diag: "Sequence[torch.Tensor | None] | None" = None,
    refit_metric: "Sequence[torch.Tensor | None] | None" = None,
    refit_metric_trailing: "Sequence[torch.Tensor | None] | None" = None,
    refit_reach_floor: bool = False,
    refit_gauss_seidel: bool = False,
    refit_lut_exact: bool = False,
    refit_coupled_landing: bool | str = False,
    row_weight: "Sequence[torch.Tensor | None] | None" = None,
) -> "list[tuple[ExportedUnit, EncodedUnit, object]]":
    """``encode_linear_planes`` over a batch of same-shape weights at one rung.

    The batched entry point (tessera#385): one recipe resolution, one rate
    schedule and one set of forests for the batch, then ``encode.encode_units``
    runs every unit through one trellis schedule with the Viterbi calls
    joined along the column axis, and each unit's bytes are built and
    verified exactly as ``encode_linear_planes`` builds and verifies one.
    Every unit's blob is byte-identical to the blob ``encode_linear_planes``
    writes for that unit alone; ``encode_linear_planes`` is this function at
    one unit.

    Per-unit inputs come one of two ways, never both:

    * ``ldl`` / ``refit_metric`` / ``refit_metric_trailing`` / ``row_weight`` as sequences of
      ``len(weights)`` (``None`` for the sequence means ``None`` for every
      unit), with ``ldl_block`` and the refit flags shared; or
    * ``per_unit``: one mapping per weight, each exactly what
      ``ActivationSource.for_unit`` returned for that unit.  The tensor keys
      (``_PER_UNIT_KEYS``) are split out per unit; the remaining keys
      (``ldl_block``, ``refit_reach_floor``, ``refit_gauss_seidel``) are
      encoder settings the joined trellis has to share, so they must agree
      across the mappings and are applied for the batch.  A disagreement is
      refused by key: a batch whose units want different block schedules is
      two batches, not one.

    ``names`` labels each artifact (``"unit"`` for all when omitted).  Returns
    ``(exported, unit, forests)`` per weight, in order.
    """
    weights = list(weights)
    count = len(weights)
    if count == 0:
        raise ValueError("encode_linears_planes needs at least one weight")
    names = ["unit"] * count if names is None else list(names)
    if len(names) != count:
        raise ValueError(f"{len(names)} names for {count} weights")
    for name, weight in zip(names, weights):
        if weight.ndim != 2:
            raise ValueError(f"{name}: expected a 2-D weight, got {tuple(weight.shape)}")
    if per_unit is not None:
        if (
            ldl is not None
            or hessian_diag is not None
            or refit_metric is not None
            or refit_metric_trailing is not None
            or row_weight is not None
        ):
            raise ValueError(
                "per_unit carries each unit's ldl / hessian_diag / refit_metric / "
                "refit_metric_trailing / row_weight; pass one spelling, not both"
            )
        per_unit = [dict(m) for m in per_unit]
        if len(per_unit) != count:
            raise ValueError(f"{len(per_unit)} per_unit mappings for {count} weights")
        ldl = [m.pop("ldl", None) for m in per_unit]
        hessian_diag = [m.pop("hessian_diag", None) for m in per_unit]
        refit_metric = [m.pop("refit_metric", None) for m in per_unit]
        refit_metric_trailing = [m.pop("refit_metric_trailing", None) for m in per_unit]
        row_weight = [m.pop("row_weight", None) for m in per_unit]
        for key in sorted(set().union(*(m.keys() for m in per_unit))):
            missing = [name for name, m in zip(names, per_unit) if key not in m]
            if missing:
                raise GrammarError(
                    f"per_unit[{key!r}] is missing for {missing!r} but present "
                    "for another unit. Shared settings must be explicit in "
                    "every mapping or omitted from every mapping"
                )
        shared: dict = {}
        for name, m in zip(names, per_unit):
            for key, value in m.items():
                if key not in shared:
                    shared[key] = (name, value)
                elif shared[key][1] != value:
                    raise GrammarError(
                        f"per_unit[{key!r}] differs across the batch: {name} "
                        f"has {value!r}, {shared[key][0]} has {shared[key][1]!r}. "
                        "The joined trellis runs one schedule, so an encoder "
                        "setting is one value per batch -- split the batch"
                    )
        unknown = set(shared) - SHARED_PER_UNIT_SETTINGS
        if unknown:
            raise GrammarError(
                f"per_unit carries keys this entry point does not route: "
                f"{sorted(unknown)}; it accepts what ActivationSource.for_unit "
                f"returns ({sorted(SHARED_PER_UNIT_SETTINGS | set(_PER_UNIT_KEYS))})"
            )
        if "ldl_block" in shared:
            ldl_block = shared["ldl_block"][1]
        if "refit_reach_floor" in shared:
            refit_reach_floor = shared["refit_reach_floor"][1]
        if "refit_gauss_seidel" in shared:
            refit_gauss_seidel = shared["refit_gauss_seidel"][1]
    # Compute the encoder identity here, before any encode and on the calling
    # thread, rather than leaving ``build_unit_artifact`` to trigger it from
    # wherever the last unit happens to finish.  The fixture encodes are torch
    # work, the graph-capture contract forbids surprise device work from a
    # worker thread while a capture may be running, ``fixture_build.building()``
    # is thread-local, and this call is memoised so every unit in the batch
    # carries the same value without calling ``stamp`` from framing workers.
    # Inside the fixture build itself it answers ``None`` and does no work.
    fixture_id = stamp()
    batch_stamp = lambda: fixture_id  # noqa: E731
    rows, columns = weights[0].shape
    for name, weight in zip(names, weights):
        if weight.shape[0] % grid.arity:
            raise GrammarError(
                f"{name}: {weight.shape[0]} rows is not divisible by the grid arity {grid.arity}"
            )
    recipe = _resolve_recipe(
        grid, span, scale_plane, body, window_bits, window_seed, window_sigma,
        channel_sigma,
    )(q256)
    span, scale_plane, body = recipe.span, recipe.scale_plane, recipe.body
    window_bits, window_seed = recipe.window_bits, recipe.window_seed
    window_sigma, channel_sigma = recipe.window_sigma, recipe.channel_sigma
    source_sigma = channel_sigma if scale_plane is ScalePlaneKind.CHANNEL else None
    ldl_seq = [None] * count if ldl is None else list(ldl)
    if isinstance(hessian_diag, torch.Tensor):
        raise GrammarError(
            "hessian_diag: expected a per-unit sequence of 1-D tensors, got a bare Tensor"
        )
    hessian_diag_seq = [None] * count if hessian_diag is None else list(hessian_diag)
    if len(hessian_diag_seq) != count:
        raise GrammarError(
            f"hessian_diag: {len(hessian_diag_seq)} entries for {count} units -- a per-unit "
            "argument is one entry per weight, in order"
        )
    metric_seq = [None] * count if refit_metric is None else list(refit_metric)
    trailing_seq = (
        [None] * count if refit_metric_trailing is None else list(refit_metric_trailing)
    )
    if isinstance(row_weight, torch.Tensor):
        raise GrammarError(
            "row_weight: expected a per-unit sequence of 1-D tensors, got a bare Tensor"
        )
    rw_seq = [None] * count if row_weight is None else list(row_weight)
    diag_checks: list[tuple[str, torch.Tensor]] = []
    for name, weight, diag in zip(names, weights, hessian_diag_seq):
        if diag is not None:
            checked = _check_hessian_diag(diag, weight.shape[1], name=name)
            diag_checks.append(("hessian_diag", checked))
    if len(metric_seq) == count:
        for name, weight, metric in zip(names, weights, metric_seq):
            m_diag = _check_full_refit_metric(metric, weight.shape[1], name=name, field="refit_metric")
            if m_diag is not None:
                diag_checks.append(("refit_metric", m_diag))
    if len(trailing_seq) == count:
        for name, weight, metric in zip(names, weights, trailing_seq):
            t_diag = _check_full_refit_metric(
                metric, weight.shape[1], name=name, field="refit_metric_trailing"
            )
            if t_diag is not None:
                diag_checks.append(("refit_metric_trailing", t_diag))
    if diag_checks:
        by_device: dict[torch.device, list[tuple[str, torch.Tensor]]] = {}
        for field_name, d_vec in diag_checks:
            by_device.setdefault(d_vec.device, []).append((field_name, d_vec))
        for entries in by_device.values():
            flags = torch.stack(
                [(d.isfinite() & (d >= 0)).all() for _, d in entries]
            ).detach().cpu().tolist()
            for (field_name, _), ok in zip(entries, flags):
                if not ok:
                    if field_name == "hessian_diag":
                        raise GrammarError("hessian_diag must contain finite non-negative values")
                    raise GrammarError(
                        f"{field_name} diagonal must contain finite non-negative values"
                    )
    rates, forests = _plan_for(grid, q256, columns, body, source_sigma)
    if body is BodyKind.WINDOW and completion not in (None, 0):
        raise GrammarError(f"{names[0]}: a window body has no completion axis")
    rates_arg: "tuple[int, ...] | list[tuple[int, ...]]" = rates
    if (
        len(set(rates)) > 1
        and len(ldl_seq) == count
        and len(metric_seq) == count
        and len(rw_seq) == count
        and all(w.shape == (rows, columns) for w in weights)
        and len({str(w.device) for w in weights}) == 1
        and all(l is not None for l in ldl_seq)
        and not (with_diagonals and scale_plane in (ScalePlaneKind.CHANNEL, ScalePlaneKind.MX))
    ):
        root = Fraction(q256 * grid.arity, 256)
        cap = body_rate_cap(body, grid)
        scored: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        for i in range(count):
            computed = column_importance_tensor(
                weights[i],
                ldl=ldl_seq[i],
                ldl_block=ldl_block,
                hessian_diag=hessian_diag_seq[i],
                refit_metric=metric_seq[i],
                row_weight=rw_seq[i],
                rotation=rotation,
                with_diagonals=with_diagonals,
            )
            if computed is not None:
                scored.append((i, computed[0], computed[1]))
        if scored:
            packed = (
                torch.stack(
                    [
                        torch.cat(
                            [s, (d.isfinite() & (d >= 0)).all().to(s.dtype).unsqueeze(0)]
                        )
                        for _, s, d in scored
                    ]
                )
                .detach()
                .cpu()
                .tolist()
            )
            per_unit_rates = [rates] * count
            for (i, _, d_col), row in zip(scored, packed):
                s_host, diag_ok = row[:-1], bool(row[-1])
                valid = validate_column_importance_scores(s_host, d_col, diag_ok=diag_ok)
                if valid is not None:
                    per_unit_rates[i] = importance_rate_schedule(root, valid, cap=cap)
            rates_arg = (
                per_unit_rates[0]
                if count == 1 or len(set(per_unit_rates)) == 1
                else per_unit_rates
            )
    verification_scales = [] if verify else None
    units = encode_units(
        weights, forests, rates_arg, code, _verification_scales=verification_scales,
        rotation=rotation, with_diagonals=with_diagonals,
        completion=0 if body is BodyKind.WINDOW else completion, group=group, half=half,
        scale_refit=scale_refit, span=span, scale_plane=scale_plane,
        trellis_weighting=trellis_weighting,
        body=body, window_bits=window_bits, window_seed=window_seed,
        window_sigma=window_sigma, channel_sigma=channel_sigma,
        ldl=ldl, ldl_block=ldl_block, refit_metric=refit_metric,
        refit_metric_trailing=refit_metric_trailing,
        refit_reach_floor=refit_reach_floor,
        refit_gauss_seidel=refit_gauss_seidel,
        refit_lut_exact=refit_lut_exact,
        refit_coupled_landing=refit_coupled_landing,
        row_weight=row_weight,
    )
    # Packing reads the tensors, so it runs here, on the thread that owns them.
    # Framing, hashing and the byte parse are bytes alone and run on a bounded
    # sliding-window pool sized by the CPUs this process may run on; the decode
    # and the comparison read tensors again and come back here.  Results and
    # preparation errors surface strictly in unit order, so the first failing
    # unit wins across prepare, frame, parse and verify alike.
    #
    # ``q256`` is the rung's PER-POSITION rate (the R-number in a rung name, and
    # what ``artifact_bpp`` prices).  ``build_unit_artifact`` declares the
    # per-CODE rate, and a code spans ``arity`` positions.  Passing the
    # per-position number straight through produces a legal artifact whose
    # manifest states half the rate it carries -- silent, and exactly the
    # confusion ``build_unit_artifact``'s own comment flags.
    framing_units = _stage_framing_planes(units) if count > 1 and units[0].body_bits.is_cuda else units
    bodies = _BatchBodies(units) if count > 1 else None

    def prepare_one(i):
        return prepare_unit(framing_units[i], names[i], forests, q256 * grid.arity, code,
                            stamp=batch_stamp, _body_batch=bodies)

    def finish_one(frame):
        return _frame_and_parse(frame, verify)

    verify_memo: dict = {}
    pending_checks: list[tuple[str, torch.Tensor | bool]] = []

    def _mismatch(unit_name: str) -> GrammarError:
        return GrammarError(
            f"{unit_name}: the bytes do not decode to the encoder's own "
            "reconstruction -- refusing to write a unit whose surrogate "
            "and payload disagree"
        )

    def _flush_checks(*, suppress_context: bool = False) -> None:
        if not pending_checks:
            return
        tensor_idx = [i for i, (_, ok) in enumerate(pending_checks) if isinstance(ok, torch.Tensor)]
        results = [ok for _, ok in pending_checks]
        if tensor_idx:
            resolved = torch.stack([pending_checks[i][1] for i in tensor_idx]).tolist()
            for i, val in zip(tensor_idx, resolved):
                results[i] = bool(val)
        names_checked = [n for n, _ in pending_checks]
        pending_checks.clear()
        for unit_name, ok in zip(names_checked, results):
            if not ok:
                err = _mismatch(unit_name)
                if suppress_context:
                    raise err from None
                raise err

    out = []
    try:
        for i, (region, blob, parsed) in _pipeline(prepare_one, finish_one, range(count)):
            name, weight, unit = names[i], weights[i], units[i]
            if verify:
                recovered = _read_container_artifact(parsed, device=weight.device, memo=verify_memo)
                scale, repeat = verification_scales[i]
                if repeat > 1:
                    scale = scale.repeat_interleave(repeat, dim=1)
                reference = _weights_from_codes(unit, grid, unit.codes, scale)
                if (count > 1 and recovered.is_cuda and reference.is_cuda
                        and recovered.device == reference.device
                        and recovered.dtype == reference.dtype
                        and recovered.shape == reference.shape):
                    pending_checks.append((name, (recovered == reference).all()))
                elif not torch.equal(recovered, reference):
                    _flush_checks()
                    raise _mismatch(name)
            out.append((ExportedUnit(
                name=name, blob=blob, rows=int(weight.shape[0]), columns=columns,
                q256=q256, exact_bytes=len(region),
            ), unit, forests))
    except BaseException:
        _flush_checks(suppress_context=True)
        raise
    _flush_checks()
    return out


def encode_linear_planes(
    weight: torch.Tensor,
    *,
    stamp: Callable[[], bytes | None],
    grid: PayloadGrid,
    q256: int,
    name: str = "unit",
    code: ConvCode = DEFAULT_CODE,
    group: int = DEFAULT_GROUP,
    half: int = DEFAULT_HALF,
    rotation: RotationState = RotationState.NONE,
    with_diagonals: bool = False,
    completion: "int | None" = 0,
    verify: bool = True,
    scale_refit: int = DEFAULT_SCALE_REFIT,
    span: "int | None" = None,
    scale_plane: "ScalePlaneKind | None" = None,
    trellis_weighting: str = DEFAULT_TRELLIS_WEIGHTING,
    body: "BodyKind | None" = None,
    window_bits: "int | None" = None,
    window_seed: "int | None" = None,
    window_sigma: "float | None" = DEFAULT_WINDOW_SIGMA,
    channel_sigma: "float | None" = DEFAULT_CHANNEL_SIGMA,
    ldl: "torch.Tensor | None" = None,
    ldl_block: int = DEFAULT_LDLQ_BLOCK,
    hessian_diag: "torch.Tensor | None" = None,
    refit_metric: "torch.Tensor | None" = None,
    refit_metric_trailing: "torch.Tensor | None" = None,
    refit_reach_floor: bool = False,
    refit_gauss_seidel: bool = False,
    refit_lut_exact: bool = False,
    refit_coupled_landing: bool | str = False,
    row_weight: "torch.Tensor | None" = None,
) -> "tuple[ExportedUnit, EncodedUnit, object]":
    """Encode one ``[out_features, in_features]`` weight to artifact bytes.

    Returns ``(exported, unit, forests)``: the bytes with their exact cost,
    and the planes and forests they were built from, for a caller that
    materialises the same unit a second way (``stock.materialize_stock``)
    and needs it to be *this* encoding and not a re-run of it.  ``encode_linear``
    is the same call returning the bytes alone.

    ``span``, ``scale_plane``, ``body``, ``window_bits`` and ``window_seed``
    default to ``None``, which means *the recipe*: ``wire_recipe(grid,
    q256)`` resolves each one the caller left unset, so a caller that names
    none of them gets the shipping wire for its grid, and one that names
    some overrides only those.  ``window_sigma``/``channel_sigma`` are the
    modelled source spreads (``encode_unit``).

    ``completion`` is the second rate axis and it was previously nailed shut at
    zero here.  A column at body rate ``R`` may spend up to ``cap - R`` further
    bits selecting among the descendants its trellis subset reaches; ``None``
    spends every one of them, an integer spends at most that many, and ``0``
    spends none.  It is a real rate: the artifact pays for what it spends, so
    ``(q256, completion)`` is a two-dimensional rate grid, not a rung and a
    switch.  The default stays ``0`` so the exporter's rung names keep meaning
    the rate they have always meant -- ``q256`` alone -- and a caller that wants
    the other axis asks for it.

    ``refit_gauss_seidel`` orders the LUT plane's metric-aware block-scale
    refit as a sequential sweep instead of a parallel step (issue #35).  It is
    a measurement option, encoder-side and opt-in: ``ActivationSource``
    carries it (tessera#103, per scale plane since tessera#107) and the merge
    guard compares it, and with it off the encode is byte for byte what it
    was.  Here it is one bool for the unit, because here there is one unit and
    its plane is already resolved.

    ``refit_coupled_landing`` (issue #50) is the rule ``refit_gauss_seidel``
    used to be held to, and still is until somebody wants it on a real export:
    a measurement option reachable only from here, with **no**
    ``ActivationSource`` field, so no ``export_checkpoint`` run can set it and
    no ``tessera_config.json`` can record a landing the merge guard has no
    field to compare.  Unlike its neighbour it does move bytes when it is on,
    which is the reason the rule matters here and not only tidiness --
    promoting it means adding the field, the guard entry and a wire identity
    that says which landing produced the bytes, in one change.

    ``ldl``/``ldl_block``/``refit_metric``/``refit_reach_floor`` are the
    activation-aware encoder settings (``encode_unit``): the input Hessian's
    LDL factor for this unit's columns, and the error the row-scale refit
    minimises.  They change no byte of the wire's grammar -- an artifact built
    with them is read by the same decoder -- but an encode that uses them is
    not reproducible from the weights alone, so an exporter that sets them
    records where its Hessian came from.

    ``refit_metric_trailing`` swaps the trailing refit's objective at the same
    pass count (issue #75's fair pair); ``None`` is the uniform schedule.
    ``ActivationSource.refit_objective_trailing`` carries it (tessera#103):
    ``None`` there is this same uniform schedule, and the merge guard compares
    the leg it records.

    ``row_weight`` is the unit's output-channel Fisher diagonal
    (``encode_unit``); ``ActivationSource.hout_diags`` carries it per unit.

    ``verify`` reads the bytes back and compares to the encoder's own
    reconstruction.  It is on by default and costs one decode: the guarantee
    that the shipped bytes mean what the surrogate priced is worth more than
    the milliseconds, and an exporter that only *believes* it round-trips is
    how a rendering confound gets into an artifact.
    """
    return encode_linears_planes(
        [weight], stamp=stamp, grid=grid, q256=q256, names=[name], code=code, group=group,
        half=half, rotation=rotation, with_diagonals=with_diagonals,
        completion=completion, verify=verify, scale_refit=scale_refit,
        span=span, scale_plane=scale_plane, trellis_weighting=trellis_weighting,
        body=body, window_bits=window_bits, window_seed=window_seed,
        window_sigma=window_sigma, channel_sigma=channel_sigma,
        ldl=[ldl], ldl_block=ldl_block, hessian_diag=[hessian_diag], refit_metric=[refit_metric],
        refit_metric_trailing=[refit_metric_trailing],
        refit_reach_floor=refit_reach_floor,
        refit_gauss_seidel=refit_gauss_seidel,
        refit_lut_exact=refit_lut_exact,
        refit_coupled_landing=refit_coupled_landing,
        row_weight=[row_weight],
    )[0]
