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
from weakref import WeakKeyDictionary, ref

import torch

from .alphabet import (
    GAUSSIAN_SOURCE, SERIALISABLE_GRIDS, PayloadGrid, build_forest,
)
from .decode import _weights_from_codes
from .encode import (
    DEFAULT_STUDENT_T5_KURTOSIS_THRESHOLD, WINDOW_SOURCE_GAUSSIAN, EncodedUnit, InitialLutScales, _refit_checks,
    _tensor_binding, encode_units,
)
from .errors import GrammarError
from .grammar import Q256_UNIT, bresenham_rate_schedule, importance_rate_schedule
from .activation_source import (
    DEFAULT_LDLQ_BLOCK,
    _check_full_refit_metric,
    _check_hessian_diag,
    check_row_weight,
    column_importance_tensor,
    validate_column_importance_scores,
)
from .wire_recipes import (DEFAULT_CHANNEL_SIGMA, DEFAULT_WINDOW_SIGMA, E2M1X2_SERVED_WINDOW_BITS,
                           _resolve_recipe, rung_ceiling, tcq_cap_q256)
from .manifest import BodyKind, RotationState, ScalePlaneKind, body_rate_cap, resolve_scale_settings
from .trellis import ConvCode
from .unit_codec import (
    ObservedWire, _BatchBodies, _frame_and_parse, _metadata_from_container, _read_container_artifact, prepare_unit,
)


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
#: ``encode_linears_planes``' column rate placements; the first is the default.
RATE_SCHEDULES = ("importance", "bresenham")


# Equal exports can come from different verification modes. Key by identity.
_verified_exports = {}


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
    def observed_wire(self) -> ObservedWire | None:
        """Return this export's observation only after the entire batch passes decode verification."""
        entry = _verified_exports.get(id(self))
        return entry[1] if entry is not None and entry[0]() is self else None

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


def _batch_inputs(names, per_unit, ldl, hessian_diag, refit_metric, trailing, row_weight):
    """Split each unit's tensors from settings that must agree across the batch."""
    count = len(names)
    values = (ldl, hessian_diag, refit_metric, trailing, row_weight)
    if per_unit is None:
        inputs = {}
        for key, seq in zip(_PER_UNIT_KEYS, values):
            if key in ("hessian_diag", "row_weight") and isinstance(seq, torch.Tensor):
                raise GrammarError(f"{key}: expected a per-unit sequence of 1-D tensors, got a bare Tensor")
            entries = [None] * count if seq is None else list(seq)
            if len(entries) != count:
                raise GrammarError(f"{key}: {len(entries)} entries for {count} units -- a per-unit "
                                   "argument is one entry per weight, in order")
            inputs[key] = entries
        return inputs, {}
    if any(value is not None for value in values):
        raise ValueError("per_unit carries each unit's tensors. Pass one spelling, not both")
    mappings = [dict(m) for m in per_unit]
    if len(mappings) != count:
        raise ValueError(f"{len(mappings)} per_unit mappings for {count} weights")
    inputs = {key: [m.pop(key, None) for m in mappings] for key in _PER_UNIT_KEYS}
    for key in sorted(set().union(*mappings)):
        if key not in SHARED_PER_UNIT_SETTINGS:
            raise GrammarError(f"per_unit carries keys this entry point does not route: {key!r}")
        missing = [name for name, m in zip(names, mappings) if key not in m]
        if missing:
            raise GrammarError(f"per_unit[{key!r}] is missing for {missing!r} but present for another unit")
        if any(m[key] != mappings[0][key] for m in mappings[1:]):
            raise GrammarError(f"per_unit[{key!r}] differs across the batch. Split the batch")
    return inputs, mappings[0]


def _score_inputs(weights, inputs, block, rotation, with_diagonals):
    return [dict(weight=w, ldl_block=block, rotation=rotation, with_diagonals=with_diagonals,
                 **{k: seq[i] for k, seq in inputs.items() if k != "refit_metric_trailing"})
            for i, w in enumerate(weights)]


def _check_score_metrics(names, inputs):
    by_device = {}
    for name, args in zip(names, inputs):
        cols = args["weight"].shape[1]
        diag = args["hessian_diag"]
        if diag is not None:
            d = _check_hessian_diag(diag, cols, name=name)
            by_device.setdefault(d.device, []).append((d.isfinite() & (d >= 0)).all())
        _check_full_refit_metric(args["refit_metric"], cols, name=name)
    for flags in by_device.values():
        if not torch.stack(flags).all():
            raise GrammarError("hessian_diag must contain finite non-negative values")


def _host_scores(inputs):
    """Copy the scores and validation flags to the host in one batch."""
    scored = []
    for i, args in enumerate(inputs):
        computed = column_importance_tensor(**args)
        if computed is not None:
            scored.append((i, *computed))
    rows = [None] * len(inputs)
    if scored:
        packed = torch.stack([torch.cat((s, (d.isfinite() & (d >= 0)).all().to(s.dtype).view(1)))
                              for _, s, d in scored]).detach().cpu().tolist()
        for (i, _, diag), row in zip(scored, packed):
            valid = validate_column_importance_scores(row[:-1], diag, diag_ok=bool(row[-1]))
            if valid is not None:
                rows[i] = tuple(valid)
    return rows


def _score_binding(*, ldl_block, rotation, with_diagonals, **tensors):
    def bind(t):
        if t is None:
            return None
        if not isinstance(t, torch.Tensor) or t.layout != torch.strided or t.is_inference():
            raise GrammarError("column_importance requires strided tensors with version counters")
        return _tensor_binding(t)

    if type(ldl_block) is not int or type(with_diagonals) is not bool or type(rotation) is not RotationState:
        raise GrammarError("column_importance needs an integer block, a RotationState and a diagonal flag")
    return (ldl_block, rotation, with_diagonals, *(bind(t) for t in tensors.values()))


def _column_importance_handles():
    # Keep the scores and binding together. A caller cannot replace one field.
    entries = WeakKeyDictionary()

    @dataclass(frozen=True, eq=False, repr=False)
    class ColumnImportanceScores:
        """Validated FP64 scores for one unchanged unit. None selects the uniform schedule."""

        __slots__ = ("__weakref__",)

        @property
        def scores(self) -> tuple[float, ...] | None:
            return entries[self][1]

    def issue(binding, scores):
        handle = ColumnImportanceScores()
        entries[handle] = binding, scores
        return handle

    def consume(handle, inputs):
        entry = entries.get(handle) if type(handle) is ColumnImportanceScores else None
        if entry is None or entry[0] != _score_binding(**inputs):
            raise GrammarError("column_importance differs from the weight, calibration or transform")
        return entry[1]

    return ColumnImportanceScores, issue, consume


ColumnImportanceScores, _issue_scores, _consume_scores = _column_importance_handles()


@torch.no_grad()
def prepare_column_importance_scores(
    weights: Sequence[torch.Tensor], *, per_unit=None, ldl=None, ldl_block=DEFAULT_LDLQ_BLOCK,
    hessian_diag=None, refit_metric=None, row_weight=None, rotation=RotationState.NONE,
    with_diagonals=False,
) -> tuple[ColumnImportanceScores, ...]:
    """Prepare one vector per matrix for reuse across fractional rates.

    Pass the tuple as column_importance to encode_linears_planes or one entry to
    encode_linear_planes. Keep all input storage unchanged until the last encode.
    Integer rates check the bindings and keep their original schedules.
    """
    weights = list(weights)
    if not weights or any(w.ndim != 2 or not w.numel() or w.shape != weights[0].shape
                          or w.device != weights[0].device for w in weights):
        raise GrammarError("column_importance needs same-shape nonempty matrices on one device")
    names = ["unit"] * len(weights)
    inputs, settings = _batch_inputs(names, per_unit, ldl, hessian_diag, refit_metric, None, row_weight)
    block = settings.get("ldl_block", ldl_block)
    rows, cols = weights[0].shape
    args = _score_inputs(weights, inputs, block, rotation, with_diagonals)
    bindings = [_score_binding(**a) for a in args]
    _check_score_metrics(names, args)
    for a in args:
        factor, metric = a["ldl"], a["refit_metric"]
        if factor is not None and (block < 1 or cols % block or factor.shape != (cols, cols)):
            raise GrammarError("column_importance needs an LDL factor and block that fit the columns")
        check_row_weight(a["row_weight"], rows)
        if metric is not None:
            for valid, message in _refit_checks(metric, cols, "refit_metric"):
                if not valid:
                    raise GrammarError(message)
    return tuple(_issue_scores(key, row) for key, row in zip(bindings, _host_scores(args)))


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
    scale_group_k: int | None = None,
    scale_grid: str | None = None,
    scale_headroom: float = 1.0,
    initial_lut_scales: Sequence[InitialLutScales] | None = None,
    column_importance: Sequence[ColumnImportanceScores] | None = None,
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
    window_source: str = WINDOW_SOURCE_GAUSSIAN,
    student_t5_kurtosis_threshold: float = DEFAULT_STUDENT_T5_KURTOSIS_THRESHOLD,
    rate_schedule: str = RATE_SCHEDULES[0],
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

    ``rate_schedule`` spreads a fractional rung's rates over the columns.
    ``"importance"`` (the default) gives the higher rates to the columns the
    LDL or column-importance scores rank first, when the batch has them, and
    ``"bresenham"`` always uses the even ``bresenham_rate_schedule``.
    ``"bresenham"`` refuses ``column_importance``, which it would not read.
    ``window_source`` and ``student_t5_kurtosis_threshold`` choose the window
    table (``encode.encode_units``).

    ``names`` labels each artifact (``"unit"`` for all when omitted).  Returns
    ``(exported, unit, forests)`` per weight, in order.
    """
    if rate_schedule not in RATE_SCHEDULES:
        raise GrammarError(f"rate_schedule must be one of {RATE_SCHEDULES}, got {rate_schedule!r}")
    if rate_schedule == "bresenham" and column_importance is not None:
        raise GrammarError("column_importance ranks columns for the importance schedule; "
                           "rate_schedule='bresenham' would not read it")
    scale_plane, group, half, scale_grid = resolve_scale_settings(
        grid, scale_plane, scale_grid, scale_group_k, group, half)
    if scale_grid is not None:
        body = BodyKind.WINDOW if body is None else body
        window_bits = E2M1X2_SERVED_WINDOW_BITS if window_bits is None else window_bits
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
    inputs, settings = _batch_inputs(names, per_unit, ldl, hessian_diag, refit_metric,
                                     refit_metric_trailing, row_weight)
    ldl_block = settings.get("ldl_block", ldl_block)
    refit_reach_floor = settings.get("refit_reach_floor", refit_reach_floor)
    refit_gauss_seidel = settings.get("refit_gauss_seidel", refit_gauss_seidel)
    score_inputs = _score_inputs(weights, inputs, ldl_block, rotation, with_diagonals)
    if column_importance is not None:
        if not isinstance(column_importance, Sequence) or len(column_importance) != count:
            raise GrammarError("column_importance needs one entry per weight")
        scores = [_consume_scores(handle, args) for handle, args in zip(column_importance, score_inputs)]
    else:
        _check_score_metrics(names, score_inputs)
    for name, w, trailing in zip(names, weights, inputs["refit_metric_trailing"]):
        _check_full_refit_metric(trailing, w.shape[1], name=name, field="refit_metric_trailing")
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
    rates, forests = _plan_for(grid, q256, columns, body, source_sigma)
    if body is BodyKind.WINDOW and completion not in (None, 0):
        raise GrammarError(f"{names[0]}: a window body has no completion axis")
    rates_arg: "tuple[int, ...] | list[tuple[int, ...]]" = rates
    if (
        rate_schedule == "importance"
        and len(set(rates)) > 1
        and all(w.shape == (rows, columns) for w in weights)
        and len({str(w.device) for w in weights}) == 1
        and all(l is not None for l in inputs["ldl"])
        and not (with_diagonals and scale_plane in (ScalePlaneKind.CHANNEL, ScalePlaneKind.MX))
    ):
        root = Fraction(q256 * grid.arity, 256)
        cap = body_rate_cap(body, grid)
        if column_importance is None:
            scores = _host_scores(score_inputs)
        schedules = [rates if row is None else importance_rate_schedule(root, list(row), cap=cap)
                     for row in scores]
        rates_arg = schedules[0] if len(set(schedules)) == 1 else schedules
    verification_scales = [] if verify else None
    units = encode_units(
        weights, forests, rates_arg, code, _verification_scales=verification_scales,
        scale_headroom=scale_headroom, initial_lut_scales=initial_lut_scales,
        rotation=rotation, with_diagonals=with_diagonals,
        completion=0 if body is BodyKind.WINDOW else completion, group=group, half=half,
        scale_refit=scale_refit, span=span, scale_plane=scale_plane, scale_grid=scale_grid,
        trellis_weighting=trellis_weighting,
        body=body, window_bits=window_bits, window_seed=window_seed,
        window_sigma=window_sigma, channel_sigma=channel_sigma,
        ldl=inputs["ldl"], ldl_block=ldl_block, refit_metric=inputs["refit_metric"],
        refit_metric_trailing=inputs["refit_metric_trailing"],
        refit_reach_floor=refit_reach_floor,
        refit_gauss_seidel=refit_gauss_seidel,
        refit_lut_exact=refit_lut_exact,
        refit_coupled_landing=refit_coupled_landing,
        row_weight=inputs["row_weight"],
        window_source=window_source,
        student_t5_kurtosis_threshold=student_t5_kurtosis_threshold,
    )
    # The manifest declares bits per code. The rung prices each of its arity positions.
    device = weights[0].device
    cpu = device.type == "cpu"
    framing_units = _stage_framing_planes(units) if count > 1 and units[0].body_bits.is_cuda else units
    bodies = _BatchBodies(units) if count > 1 else None
    verify_memo: dict = {}
    metadata_memo: dict = {}
    host_tables = verify_memo if cpu else metadata_memo
    memo_lock = threading.Lock()
    pending_checks: list[tuple[str, torch.Tensor]] = []

    def prepare_one(i):
        return i, prepare_unit(framing_units[i], names[i], forests, q256 * grid.arity, code,
                               stamp=batch_stamp, _body_batch=bodies)

    def mismatch(name):
        return GrammarError(
            f"{name}: the bytes do not decode to the encoder's own "
            "reconstruction -- refusing to write a unit whose surrogate "
            "and payload disagree"
        )

    def check(i, metadata):
        recovered = _read_container_artifact(metadata, device=device, memo=verify_memo)
        unit = units[i]
        scale, repeat = verification_scales[i]
        if repeat > 1:
            scale = scale.repeat_interleave(repeat, dim=1)
        # An unreleased WINDOW stores states. Gather with the table's own
        # dtype. Dequantization uses int32 indices for both code widths.
        codes = (unit.window_codes[unit.anchors]
                 if unit.body is BodyKind.WINDOW and not unit.release_index.numel() else unit.codes)
        reference = _weights_from_codes(unit, grid, codes, scale)
        if (count > 1 and recovered.is_cuda and recovered.device == reference.device
                and recovered.dtype == reference.dtype and recovered.shape == reference.shape):
            pending_checks.append((names[i], (recovered == reference).all()))
        elif not torch.equal(recovered, reference):
            raise mismatch(names[i])

    def finish_one(prepared):
        i, frame = prepared
        region, blob, parsed, observation = _frame_and_parse(frame, verify)
        if verify:
            # Publish the checked CPU table once. CPU workers share it.
            # Only the caller expands CUDA planes and owns the device memo.
            with memo_lock:
                parsed = _metadata_from_container(parsed, "cpu", memo=metadata_memo,
                                                  window_memo=host_tables)
            if cpu:
                check(i, parsed)
                parsed = None
        return len(region), blob, parsed, observation

    def flush_checks():
        if pending_checks:
            checked, flags = zip(*pending_checks)
            for name, ok in zip(checked, torch.stack(flags).tolist()):
                if not ok:
                    raise mismatch(name) from None

    out = []
    observations = []
    try:
        for i, (size, blob, parsed, observation) in _pipeline(prepare_one, finish_one, range(count)):
            if parsed is not None:
                check(i, parsed)
            exported = ExportedUnit(names[i], blob, rows, columns, q256, size)
            out.append((exported, units[i], forests))
            if verify:
                observations.append((exported, observation))
    except BaseException:
        # An earlier device mismatch takes precedence over a later pipeline error.
        flush_checks()
        raise
    flush_checks()
    for exported, observation in observations:
        key = id(exported)
        _verified_exports[key] = ref(exported, lambda _, k=key: _verified_exports.pop(k, None)), observation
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
    scale_group_k: int | None = None,
    scale_grid: str | None = None,
    scale_headroom: float = 1.0,
    initial_lut_scales: InitialLutScales | None = None,
    column_importance: ColumnImportanceScores | None = None,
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
    window_source: str = WINDOW_SOURCE_GAUSSIAN,
    student_t5_kurtosis_threshold: float = DEFAULT_STUDENT_T5_KURTOSIS_THRESHOLD,
    rate_schedule: str = RATE_SCHEDULES[0],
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
        half=half, scale_group_k=scale_group_k, scale_grid=scale_grid, scale_headroom=scale_headroom,
        initial_lut_scales=None if initial_lut_scales is None else [initial_lut_scales],
        column_importance=None if column_importance is None else [column_importance],
        rotation=rotation, with_diagonals=with_diagonals,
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
        window_source=window_source,
        student_t5_kurtosis_threshold=student_t5_kurtosis_threshold,
        rate_schedule=rate_schedule,
    )[0]
