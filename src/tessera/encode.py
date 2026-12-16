"""The Tessera encoder: scales, trellis body, completion, release (doc S5-S9).

Vectorised over columns, which is the only axis that parallelises: the trellis
runs *down* a column (S5's per-column integer rates), so positions within a
column are sequentially dependent while columns are independent.  A GLM expert
is 4096 columns wide, so that is 4096-way parallelism at every step --
principle 7's GPU-first requirement met by the structure of the problem rather
than by a kernel.

The pass order is forced by what each stage needs:

1. **Group scales first.**  The trellis quantises ``w / scale`` against the
   E2M1 grid, so the scale has to exist before the body does.
2. **Viterbi body**, with S9's anticipated-completion metric.
3. **Completion bits**, which refine within the anchor's own tree.
4. **Release**, last, because S9's canonical placement orders positions by
   "descending decoded |value| within the superblock" -- the *pre-release*
   decoded value.  Ordering on the post-release value would be circular: the
   decoder cannot reproduce an order that depends on the overrides it has not
   read yet.
"""

from __future__ import annotations

import collections
import math
import os
import re
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from sys import float_info
from typing import NamedTuple, Sequence

import torch

import functools

from ._encode_tables import (
    E4M3_NORMAL_BYTES,
    EncodedUnit,
    _canonical_release_order,
    _descendant_values,
    _fixed_sum,
    _grid_peak,
    _grid_peak_cached,
    _grid_vector_table_cached,
    _grid_vector_table_cpu,
    _lut_cost,
    _subset_table,
    _torch_mode_active,
    _transition_tables,
    e2m1_value_table,
    grid_value_table,
    grid_vector_table,
    require_memory,
)
from .alphabet import (
    E2M1_GRID,
    GAUSSIAN_SOURCE,
    GROUP_SCALED_SOURCE,
    LAPLACE_SOURCE,
    STUDENT_T5_SOURCE,
    AnchorForest,
    GridCacheKey,
    PayloadGrid,
    build_forest,
    grid_cache_key,
    require_mx_grid,
    student_t_source,
)
from .diagonals import (
    Diagonals,
    apply_diagonals,
    apply_rotation,
    fit_diagonals,
    _LDL_FINITE_ERROR, _ldl_feedback_check, _remember_ldl, _tensor_binding,
    ldl_diagonals_match,
    require_ldl_diagonal,
    undo_diagonals,
)
from .manifest import (E2M1X2_SERVED_WINDOW_BITS, IDENTITY_V1, PO2_LUT, WINDOW_BITS_MAX,
                       BodyKind, RotationState, ScalePlaneKind, require_mx_scale_group_k, resolve_scale_grid)
from .errors import GrammarError, NonFiniteWindowCost
from .window_cost import WindowCost, require_window_chunk, traceback_dtype, traceback_row_bytes, window_chunk
from .grammar import require_release_defined, require_scale_groups
from .row_weight import check_row_weight, shared_row_weight
from .scale_channel import _ChannelInit, _ChannelRefit, _refit_checks, _run_channel_inits, _run_channel_refits
from .trellis import SUBSET_COUNT, ConvCode, TCQ

__all__ = [
    "EncodedUnit",
    "InitialLutScales",
    "prepare_initial_lut_scales",
    "encode_unit",
    "e2m1_value_table",
    "grid_value_table",
    "require_memory",
    "LUT_ENTRIES",
    "LUT_LANDING_MODES",
    "LUT_LANDING_WIRE",
    "lut_landing",
    "refit_diagnostics",
]


#: Entries in the per-unit scale table of a ``ScalePlaneKind.LUT`` plane.  The
#: SCALE_REFINE plane is four bits per half, so sixteen is what a nibble
#: indexes; fewer is legal on the wire and wastes index bits.
LUT_ENTRIES = 16

#: E4M3 scale grid, used for the segment-2b refinement (S6b).
_E4M3_MAX = 448.0


@functools.lru_cache(maxsize=32)
def _anchor_block_table(forest: AnchorForest, device):
    """``[n_anchors, 2^(cap-R)]`` of the forest's codes, on ``device``.

    ``encode_unit``'s trellis pass built this with ``torch.tensor(forest.blocks,
    ...)`` per call, which is a Python tuple-of-tuples walked on the host and
    copied over the bus -- once per LDLQ column block per refit pass.
    """
    with torch.inference_mode(False), torch.no_grad():
        return torch.tensor(forest.blocks, device=device, dtype=torch.long)


#: Whether the TCQ Viterbi's step loop is replayed as a CUDA graph, on every
#: call the fused trellis does not take (``_TCQ_FUSED_ENV``).  Unset
#: lets the reuse rule in ``viterbi_columns`` decide, "0" forces the eager
#: loop, "1" captures as soon as a shape repeats.  A measurement
#: knob, never a correctness one: both spellings run the same ops in the same
#: order on the same buffers and return the same states and the same ``sse``
#: float, which ``tests/test_tcq_graph.py`` pins.
_TCQ_GRAPH_ENV = "TESSERA_TCQ_GRAPH"
#: How many calls one shape must draw before capture is worth its cost.  It is
#: paid once per shape and saves on every call after, so the question is only
#: whether a shape recurs at all.  Measured on Qwen3-0.6B ``layers.0.mlp.
#: down_proj``, cropped to 512x512 so both arms run in one process on one
#: tree: the *weights-only* encode makes four calls of one shape, and capture
#: still wins it -- 2.50 s eager against 1.51 s captured.  So two is not a
#: threshold this shape needs protecting from.  One call is: a shape seen once
#: would pay a capture it never replays, which the first-call reference path
#: avoids.
_TCQ_GRAPH_MIN_CALLS = 2
#: How many shapes hold buffers at once, per thread.  A plan's ``choice``
#: plane is ``supers * cols * states`` bools, so this is real residency and is
#: bounded.  Measured on the unit below, the whole plan costs 80 MiB: peak
#: allocation over a Qwen3-0.6B ``down_proj`` encode went 0.295 -> 0.375 GiB.
_TCQ_PLAN_CACHE = 4
#: Plans are **per thread**, and that is a correctness requirement, not a
#: tuning choice.  A plan owns the buffers its Viterbi writes, so two threads
#: sharing one would overwrite each other's front, traceback and outputs --
#: and encoder workers process units concurrently in one process.  The
#: table memos above are shared because they are read-only; these are not.
_TCQ_LOCAL = threading.local()
#: Whether ``auto`` takes the fused trellis (``tcq_fused``) wherever it is
#: admitted.  Unset or "1" takes it; "0" leaves ``auto`` on the reference and
#: graph rule above, which is the control an A/B of the two machines measures
#: against -- ``TESSERA_TCQ_GRAPH`` governs that rule and nothing else.  A
#: measurement knob, never a correctness one: the fused path returns the
#: reference's anchors, body field and ``sse`` float, which
#: ``tests/test_tcq_fused.py`` pins.
_TCQ_FUSED_ENV = "TESSERA_TCQ_FUSED"


def _tcq_fused_wanted() -> bool:
    raw = os.environ.get(_TCQ_FUSED_ENV, "")
    if raw in ("", "1"):
        return True
    if raw == "0":
        return False
    raise GrammarError(
        f"{_TCQ_FUSED_ENV}={raw!r} is not 0 (the graph rule), 1 or unset "
        "(the fused trellis wherever it is admitted)")


def _tcq_maps():
    plans = getattr(_TCQ_LOCAL, "plans", None)
    if plans is None:
        plans = _TCQ_LOCAL.plans = collections.OrderedDict()
        _TCQ_LOCAL.seen = collections.OrderedDict()
    return plans, _TCQ_LOCAL.seen


class _TCQPlan:
    """One TCQ Viterbi's tensors, and the graph that replays its step loop.

    ``run`` is **the definition** of the vectorised coset trellis -- the
    reference path and the graph path both execute this method, so they cannot
    drift.  What differs between them is only where the tensors come from: the
    reference path builds a plan per call and throws it away, and the graph
    path keeps one per shape so the addresses are stable enough to capture.

    Why a graph at all (issue #13): the step loop is ``supers`` Python
    iterations of about forty small kernels, plus a traceback of the same
    length.  Its wall cost is therefore fixed per CALL and almost independent
    of how many columns the call carries -- which is exactly what the issue
    measured, ``0.694 s`` a segment whether the segment was 32 columns wide or
    4096.  LDLQ turns one call into ``cols / ldl_block`` calls, so that fixed
    cost is what multiplies.  Nothing about the arithmetic is slow; the launch
    stream is.  Capturing the loop once per shape and replaying it is
    principle 10's answer and the same one ``window_viterbi`` already took.
    """

    __slots__ = ("device", "rows", "cols", "arity", "steps", "supers", "span",
                 "states", "points", "point_dtype", "shift", "memory",
                 "targets", "weights", "tuples", "wrows", "dvals", "subsets",
                 "prev", "subset_of", "roll", "column", "cost_a", "cost_b",
                 "taken", "cost", "end", "choice", "picked", "fold",
                 "anchors", "bits", "graph", "done", "invalid")

    def __init__(self, *, device, rows, cols, dtype, weight_dtype, forest,
                 code, completion, span, owns_input):
        grid = forest.grid
        self.device, self.rows, self.cols = device, rows, cols
        self.arity = grid.arity
        self.steps = steps = rows // self.arity
        self.span = span
        self.supers = supers = steps // span
        self.states = states = code.states
        self.memory = code.memory
        self.prev, self.subset_of = _transition_tables(code, device)
        self.dvals = _descendant_values(forest, completion, device)  # [A,2^c,k]
        self.subsets = _subset_table(TCQ(forest, code), device)      # [4, P]
        self.points = points = self.subsets.shape[1]
        # The traceback stores the winning point index per (step, column,
        # subset).  A byte holds it up to rate 9; above that the index must
        # widen or it wraps silently -- the same "a code is a nibble"
        # assumption that corrupted the body plane at rate 9.  Width follows
        # the rate; it is never assumed.
        self.point_dtype = torch.uint8 if points <= 256 else torch.int32
        self.shift = points.bit_length() - 1
        # A captured graph reads its inputs from fixed addresses, so a
        # persistent plan owns them and the caller copies in; a per-call plan
        # points straight at the caller's tensors and copies nothing.
        self.targets = (torch.empty(rows, cols, dtype=dtype, device=device)
                        if owns_input else None)
        self.weights = (torch.empty(rows, cols, dtype=weight_dtype, device=device)
                        if owns_input and weight_dtype is not None else None)
        self.tuples = self.wrows = None
        # The front's type is the one the reference reaches: it starts as the
        # fp32 ``torch.full`` and is promoted by the first branch cost, which
        # carries ``promote(targets, dvals)`` and ``dvals`` is fp32.  Starting
        # there is value-identical -- the only fp32 values in the front at that
        # point are the ``inf`` and the ``0.0`` this fill writes, and both are
        # exact in every wider type.
        cost_dtype = torch.promote_types(dtype, torch.float32)
        self.cost_a = torch.empty(cols, states, dtype=cost_dtype, device=device)
        self.cost_b = torch.empty(cols, states, dtype=cost_dtype, device=device)
        self.taken = torch.empty(cols, states, dtype=torch.long, device=device)
        self.cost = None
        self.end = torch.empty(cols, dtype=torch.long, device=device)
        self.choice = torch.empty(supers, cols, states, dtype=torch.bool, device=device)
        self.picked = torch.empty(steps, cols, SUBSET_COUNT,
                                  dtype=self.point_dtype, device=device)
        # The fold's argument per stored position: which label ``v`` position
        # i took, indexed by the accumulated label after it.  Empty at L = 1.
        self.fold = torch.empty(supers, max(span - 1, 0), cols, SUBSET_COUNT,
                                dtype=torch.uint8, device=device)
        self.roll = torch.arange(SUBSET_COUNT, device=device)
        self.column = torch.arange(cols, device=device)
        self.anchors = torch.empty(steps, cols, dtype=torch.long, device=device)
        self.bits = torch.empty(steps, cols, dtype=torch.long, device=device)
        self.invalid = torch.empty(cols, dtype=torch.bool, device=device)
        self.graph = None
        # The fence a cache hit waits on before it writes this plan's buffers:
        # recorded after the last call copied ``anchors`` and ``bits`` out.
        self.done = None

    def bind(self, targets, weights):
        """Point the plan at this call's targets, copying only if it owns them.

        Staging runs under ``no_grad()`` with detached inputs so grad-bearing
        callers never attach autograd history to cached buffers or trip
        ``torch.min(..., out=...)`` during eager execution or capture.
        """
        with torch.no_grad():
            t = targets.detach()
            w = None if weights is None else weights.detach()
            if self.targets is None:
                source_t, source_w = t, w
            else:
                self.targets.copy_(t)
                source_t = self.targets
                if w is None:
                    source_w = None
                else:
                    self.weights.copy_(w)
                    source_w = self.weights
            # [steps, arity, cols]: a tuple is ``arity`` CONSECUTIVE ROWS of one
            # column, because the trellis runs down columns and the k positions of
            # a code have to share one branch decision.
            self.tuples = source_t.reshape(self.steps, self.arity, self.cols)
            self.wrows = (None if source_w is None
                          else source_w.reshape(self.steps, self.arity, self.cols))

    @torch.no_grad()
    def run(self):
        """The exact Viterbi, writing into this plan's tensors."""
        cols, arity, span = self.cols, self.arity, self.span
        dvals, subsets, points = self.dvals, self.subsets, self.points
        prev, subset_of, roll = self.prev, self.subset_of, self.roll
        tuples, wrows = self.tuples, self.wrows
        picked, fold, choice = self.picked, self.fold, self.choice
        cost, spare, taken = self.cost_a, self.cost_b, self.taken
        self.invalid.zero_()
        cost.fill_(float("inf"))
        cost[:, 0] = 0.0
        flat_subsets = subsets.reshape(-1)
        for sup in range(self.supers):
            acc = None
            for offset in range(span):
                step = sup * span + offset
                target = tuples[step].t().reshape(cols, 1, 1, arity)   # [cols,1,1,k]
                # Anticipated-completion metric, in k dimensions: score the
                # best reachable descendant under squared Euclidean distance.
                # At k=1 the sum is over one term and this is bit-identical to
                # the scalar form.
                sq = (target - dvals.unsqueeze(0)) ** 2                # [cols,A,2^c,k]
                if wrows is not None:
                    sq = sq * wrows[step].t().reshape(cols, 1, 1, arity)
                metric = sq.sum(dim=3)
                self.invalid.logical_or_(~metric.isfinite().all(dim=(1, 2)))
                err = metric.amin(dim=2)                               # [cols,A]
                by_subset = err[:, flat_subsets].reshape(cols, SUBSET_COUNT, points)
                best, point = by_subset.min(dim=2)                     # [cols, 4]
                picked[step] = point.to(self.point_dtype)
                if acc is None:
                    acc = best
                    continue
                terms = torch.stack(
                    [acc[:, (roll - v) % SUBSET_COUNT] + best[:, v : v + 1]
                     for v in range(SUBSET_COUNT)],
                    dim=2,
                )                                                      # [cols, 4, 4]
                acc, arg = terms.min(dim=2)
                # The fold is exact in COST and not in labels.  ``trellis.TCQ``
                # enumerates the ``4^(L-1)`` label assignments lexicographically
                # and keeps the first strict minimum; this keeps the first
                # minimum of each 4x4 step in turn.  Both reach the same
                # super-symbol cost -- that is what makes the fold a valid
                # substitute for the enumeration -- but when two assignments
                # tie they can land on different labels, and hence on different
                # stored bytes.  Measured: never at ``L = 2`` (exhaustive over
                # binary error tables, and 6000 random end-to-end trials agree
                # exactly); at ``L = 3`` about one column in 5000, e.g. labels
                # ``(2,0,1)`` from the oracle against ``(2,1,0)`` here at
                # identical cost.  So the two encoders are equal-cost, not
                # byte-identical, above ``L = 2``.  Making them agree is a
                # determinism change that rewrites those columns' bytes; it is
                # written down here rather than taken.
                fold[sup, offset - 1] = arg.to(torch.uint8)

            branch = torch.stack(
                [cost[:, prev[side]] + acc[:, subset_of[side]] for side in (0, 1)]
            )                                                    # [2, cols, states]
            # ``out=`` rather than a rebinding, so the winner lands in a
            # tensor this plan owns and a captured graph writes the same
            # address every replay.  The pair ping-pongs for the same reason a
            # rebinding would: the next step reads the front the last one
            # wrote, and nothing reads the one it is about to overwrite.
            torch.min(branch, dim=0, out=(spare, taken))
            cost, spare = spare, cost
            choice[sup] = taken.bool()
        self.cost = cost
        end = self.end
        torch.argmin(cost, dim=1, out=end)                       # [cols]

        anchors, bits, column = self.anchors, self.bits, self.column
        state = end
        for sup in range(self.supers - 1, -1, -1):
            side = choice[sup][column, state].long()             # [cols]
            label = subset_of[side, state]                       # super-label
            # ``side`` says which *predecessor* won, which is not the input
            # bit.  For this code ``next = (bit << m-1) | (state >> 1)``, so
            # both predecessors of a state share one input bit and it is read
            # off the state itself.  Emitting ``side`` instead would produce a
            # stream that replays to different anchors -- the round-trip test
            # catches it.
            select = (state >> (self.memory - 1)) & 1
            labels = [None] * span
            for offset in range(span - 1, 0, -1):
                v = fold[sup, offset - 1][column, label].long()
                labels[offset] = v
                label = (label - v) % SUBSET_COUNT
            labels[0] = label
            for offset in range(span):
                step = sup * span + offset
                pt = picked[step][column, labels[offset]].long()
                anchors[step] = subsets[labels[offset], pt]
                head = select if offset == 0 else labels[offset]
                bits[step] = (head << self.shift) | pt
            state = prev[side, state]

    def capture(self):
        """Warm on a side stream, then capture ``run`` as one graph.

        Serialised process-wide, and for the reasons ``window_viterbi``'s own
        capture block records: under CUDA's default ``global`` error mode any
        CUDA call from another thread while a capture is open faults it, and
        even ``thread_local`` mode leaves two captures' begin/end bookkeeping
        to invalidate each other.  The lock is shared with that module so a
        window capture and a TCQ capture cannot overlap either.  The one call
        no mode permits while a capture is open anywhere is a device-wide
        ``torch.cuda.synchronize()``; nothing in this package makes one.

        ``_capture_graph`` holds the rest: the plan's device stays current
        (tessera#2965), each CUDA buffer is recorded on the warm stream, the
        caller is ordered after the warm-up, and the caller gets its stream
        back when the capture raises.
        """
        from .window_viterbi import _capture_graph

        self.graph = _capture_graph(self, self.run)

    def record_on(self, stream):
        """Record each CUDA buffer of this plan on ``stream``.

        The caching allocator orders the reuse of a freed block after the
        stream that allocated it only.  A call can run this plan on another
        stream, and a plan can be freed with no drain: a failed capture's
        eager run, or a worker that exits with its plans cached.  Recording
        makes the free wait for ``stream`` too.
        """
        for name in self.__slots__:
            buffer = getattr(self, name, None)
            if getattr(buffer, "is_cuda", False):
                buffer.record_stream(stream)

    def wait_previous(self):
        """Order this call's writes after the previous call's last reader.

        Per-thread plans stop two threads from sharing a plan, not one thread
        from replaying it on a second stream while the first stream still
        reads ``anchors`` (the TCQ twin of issue #244).  A stream-level wait,
        free when the two streams are one.
        """
        if self.done is not None:
            torch.cuda.current_stream(self.device).wait_event(self.done)

    def record_done(self):
        """Record the fence ``wait_previous`` waits on, after the output copies."""
        if self.done is None:
            self.done = torch.cuda.Event()
        self.done.record(torch.cuda.current_stream(self.device))

    def drain(self):
        """Host-wait for this plan's last reader, so its buffers can be freed."""
        if self.done is not None:
            with torch.cuda.device(self.device):
                self.done.synchronize()

    def replay(self):
        """Run the plan on its device, where its graph was captured."""
        with torch.cuda.device(self.device):
            if self.graph is None:
                self.run()
            else:
                self.graph.replay()

    def finish_cost(self, bits, want_sse, nonfinite):
        from .tcq_fused import _tcq_cost

        final = self.cost.gather(1, self.end.unsqueeze(1)).flatten()
        final.masked_fill_(self.invalid, torch.inf)
        return _tcq_cost(final, want_sse, nonfinite, bits)


def _tcq_plan(key, *, device, rows, cols, dtype, weight_dtype, forest, code,
              completion, span):
    """The persistent plan for one shape, captured once it has earned it."""
    plans, _ = _tcq_maps()
    plan = plans.get(key)
    if plan is not None:
        plans.move_to_end(key)
        return plan
    # Release before allocate: a drain that raises leaves no new plan cached.
    while len(plans) >= _TCQ_PLAN_CACHE:
        plans.popitem(last=False)[1].drain()
    # Persistent buffers outlive the call that allocates them and are updated
    # in place on cache hits; keep them normal tensors even when first
    # allocated inside ``torch.inference_mode()`` (#2509).
    with torch.inference_mode(False), torch.no_grad():
        plan = _TCQPlan(device=device, rows=rows, cols=cols, dtype=dtype,
                        weight_dtype=weight_dtype, forest=forest, code=code,
                        completion=completion, span=span, owns_input=True)
    plans[key] = plan
    return plan


def tcq_plan_cache_clear() -> None:
    """Drop this thread's cached plans and their graphs.

    For tests, and for a caller that wants the residency back.  It clears the
    calling thread's maps only, which is the same scope they are built in.
    Each dropped plan is drained: a stream may still read its buffers.  A
    drain that raises skips no other drain; the first error is raised last.
    """
    plans, seen = _tcq_maps()
    dropped = list(plans.values())
    plans.clear()
    seen.clear()
    first = None
    for plan in dropped:
        try:
            plan.drain()
        except BaseException as error:
            first = first or error
    if first is not None:
        raise first


def viterbi_columns(
    targets: torch.Tensor,
    forest: AnchorForest,
    code: ConvCode,
    completion: int,
    span: int = 1,
    weights: "torch.Tensor | None" = None,
    impl: str = "auto",
    want_sse: bool = True,
    nonfinite: torch.Tensor | None = None,
) -> "tuple[torch.Tensor, torch.Tensor, float | None]":
    """Exact Viterbi down every column at once.

    ``targets`` is ``[rows, cols]`` already divided by its group scale.
    Returns ``(anchor_index[steps, cols], body_field[steps, cols], sse)`` where
    ``steps = rows // grid.arity`` -- one trellis position per *code*, which is
    one row only when the grid is scalar.

    ``weights`` is an optional ``[rows, cols]`` positive weight per POSITION
    on the branch metric.  The targets are normalised per half, so an
    unweighted trellis minimises ``sum (w/c - q)^2`` -- every position's error
    divided by its own scale squared, which over-serves the quiet groups a
    column passes through.  With ``weights = c^2`` the path minimises the
    true ``sum (w - c q)^2``.  The weight is applied per row inside a code's
    Euclidean sum: a half is sixteen consecutive columns of one row, so the
    ``arity`` rows of a code sit in different halves and carry different
    scales.  ``None`` is bit-identical to the unweighted encoder.

    ``span`` is the super-symbol length L (``trellis.py``).  One trellis step
    then covers L consecutive positions: each position's best point per subset
    is found independently, the L per-subset cost vectors are folded with a
    min-plus convolution over Z/4 -- ``acc[l] = min_v acc[(l - v) mod 4] +
    best[v]`` -- so the trellis branch sees one four-entry cost vector per
    super-symbol exactly as it sees one per position at L = 1, and the
    traceback descends the fold to recover every position's label.  The fold
    is exact: it is the same minimisation the scalar oracle does by exhausting
    ``4^(L-1)`` label assignments, in ``L`` steps of a 4x4 minimum.

    The body field per position is ``[select | point]`` at position 0 of a
    super-symbol and ``[label | point]`` at the others (``R + 1`` bits); at
    ``L = 1`` every position is ``[select | point]`` and this function is
    bit-identical to the per-position encoder it replaces.

    ``want_sse=False`` returns ``None`` for ``sse``: reading the float waits
    for the device, and a caller that recomputes the error from the codes
    has no use for it. Invalid columns set the optional scalar bool
    ``nonfinite`` or return body words of -1 when no flag or SSE is requested.

    ``impl`` picks the machine, never the answer, exactly as it does on
    ``viterbi_window``.  ``"reference"`` builds a plan for this call alone and
    runs its step loop eagerly; ``"graph"`` keeps a plan per shape and replays
    a captured CUDA graph of the same loop.  Both run ``_TCQPlan.run``, so
    the states, the body field and the ``sse`` float are the same object graph
    evaluated the same way -- the difference is the launch stream, which is
    what issue #13 measured and what a graph removes.  ``"fused"`` is the
    fused CUDA C++ trellis in ``tcq_fused`` (tessera#2472), falling back to
    its three-launch Triton path (tessera#486) when ``nvcc``/``ninja`` is
    absent or a shape/knob requests Triton, returning the identical anchors,
    body field and ``sse`` float by construction and by test; it takes
    float32, float16 and bfloat16 inputs at arity 1 and 2 on CUDA, and
    refuses anything else by name.  ``"auto"`` is ``"fused"``
    wherever that path admits the call (unless ``TESSERA_TCQ_FUSED=0``), then
    ``"graph"`` on CUDA once a shape has been asked for
    ``_TCQ_GRAPH_MIN_CALLS`` times, and ``"reference"`` before that and on
    CPU.
    """
    if impl not in ("auto", "reference", "graph", "fused"):
        raise GrammarError(f"unknown viterbi_columns impl {impl!r}")
    device = targets.device
    rows, cols = targets.shape
    grid = forest.grid
    arity = grid.arity
    require_memory(code)
    if rows % arity:
        raise GrammarError(
            f"{rows} rows is not a whole number of arity-{arity} tuples; a "
            "k-tuple code spans k consecutive rows and cannot straddle the edge"
        )
    steps = rows // arity
    if span < 1 or steps % span:
        raise GrammarError(
            f"{steps} trellis positions is not a whole number of span-{span} "
            "super-symbols; the multidimensional trellis needs the column "
            "length to be a multiple of its span"
        )

    if nonfinite is not None and (
        nonfinite.device != device or nonfinite.dtype != torch.bool or nonfinite.ndim != 0
    ):
        raise GrammarError("nonfinite must be a scalar bool tensor on the targets device")

    def checked(result):
        if want_sse and not math.isfinite(result[2]):
            raise _invalid_cost(BodyKind.TCQ)
        return result

    if impl == "fused" or (impl == "auto" and device.type == "cuda"
                           and _tcq_fused_wanted()):
        from .tcq_fused import tcq_fused_refusal, viterbi_columns_fused

        refusal = tcq_fused_refusal(targets, weights, arity)
        if refusal is None:
            return checked(viterbi_columns_fused(targets, weights, forest, code, completion,
                                                  span, want_sse=want_sse, nonfinite=nonfinite))
        if impl == "fused":
            raise GrammarError(f"the fused TCQ trellis cannot take this call: {refusal}")

    weight_dtype = None if weights is None else weights.dtype
    key = (device, rows, cols, targets.dtype, weight_dtype, forest, code,
           completion, span)
    forced = os.environ.get(_TCQ_GRAPH_ENV, "")
    if impl == "auto":
        if device.type != "cuda" or forced == "0":
            impl = "reference"
        elif forced == "1":
            impl = "graph"
        else:
            _, seen_map = _tcq_maps()
            seen = seen_map.get(key, 0) + 1
            seen_map[key] = seen
            seen_map.move_to_end(key)
            while len(seen_map) > 64:
                seen_map.popitem(last=False)
            impl = "graph" if seen >= _TCQ_GRAPH_MIN_CALLS else "reference"
    if impl == "graph" and device.type != "cuda":
        raise GrammarError("the captured TCQ trellis needs a CUDA device")

    if impl == "reference":
        plan = _TCQPlan(device=device, rows=rows, cols=cols,
                        dtype=targets.dtype, weight_dtype=weight_dtype,
                        forest=forest, code=code, completion=completion,
                        span=span, owns_input=False)
        plan.bind(targets, weights)
        plan.run()
        return checked((plan.anchors, plan.bits, plan.finish_cost(plan.bits, want_sse, nonfinite)))

    plan = _tcq_plan(key, device=device, rows=rows, cols=cols,
                     dtype=targets.dtype, weight_dtype=weight_dtype,
                     forest=forest, code=code, completion=completion, span=span)
    # The fence, the records and the copies run on the plan's device and its
    # current stream, as the replay and the capture do (tessera#2965).
    with torch.cuda.device(plan.device):
        plan.wait_previous()      # a cache hit on another stream must not overwrite
        plan.record_on(torch.cuda.current_stream(plan.device))
        fence, returned = True, False
        try:
            plan.bind(targets, weights)
            if plan.graph is None:
                try:
                    plan.capture()
                except BaseException as error:
                    from .window_viterbi import _CaptureUnsyncedError

                    # A capture that will not take is a performance loss, never a
                    # wrong answer: the eager replay below is the same ops on the
                    # same tensors.  The plan is dropped so the next call does not
                    # retry, and a plan whose warm stream can still write is never
                    # run.  An interrupt drops the plan and propagates.  No cache
                    # hit can find the plan, so it records no fence.
                    fence = False
                    _tcq_maps()[0].pop(key, None)
                    if not isinstance(error, Exception) or isinstance(error, _CaptureUnsyncedError):
                        raise
            plan.replay()
            anchors, bits = plan.anchors.clone(), plan.bits.clone()
            result = checked((anchors, bits, plan.finish_cost(bits, want_sse, nonfinite)))
            returned = True
            return result
        finally:
            if fence:
                # Nothing above waited on the device, so the copies out may still
                # read the plan; the next cache hit waits for them, and for any
                # write a raising call queued before it raised.  A plan with no
                # fence leaves the cache, and a fence error never replaces the
                # error or interrupt that is already raised.
                try:
                    plan.record_done()
                except BaseException:
                    plans = _tcq_maps()[0]
                    if plans.get(key) is plan:
                        del plans[key]
                    if returned:
                        raise


#: The ALPHABET plane carries the selected table. Only the encoder needs the policy.
WINDOW_SOURCE_GAUSSIAN = "gaussian"
WINDOW_SOURCE_STUDENT_T5 = "student_t5"
WINDOW_SOURCE_LAPLACE = "laplace"
WINDOW_SOURCE_AUTO_STUDENT_T5 = "auto_student_t5"
MAX_AUTO_WINDOW_SOURCES = 8
_WINDOW_SOURCES = (WINDOW_SOURCE_GAUSSIAN, WINDOW_SOURCE_STUDENT_T5, WINDOW_SOURCE_LAPLACE)
_AUTO_STUDENT_T5 = (WINDOW_SOURCE_GAUSSIAN, WINDOW_SOURCE_STUDENT_T5)
#: The screen separates routed experts (0.08-0.32) from heavy-tailed dense and
#: shared matrices (1.25-5.33) on the original ten Qwen4 matrices.
DEFAULT_WINDOW_SOURCE_KURTOSIS_THRESHOLD = 0.5
DEFAULT_STUDENT_T5_KURTOSIS_THRESHOLD = DEFAULT_WINDOW_SOURCE_KURTOSIS_THRESHOLD


def validate_window_source(window_source, *, allow_auto: bool = False) -> str:
    """Return the canonical table name or ordered policy before any cache lookup."""
    if isinstance(window_source, str):
        if window_source in _WINDOW_SOURCES or (allow_auto and window_source == WINDOW_SOURCE_AUTO_STUDENT_T5):
            return window_source
        kind, _, spec = window_source.partition(":")
        if kind == "student_t" and re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", spec):
            nu = float(spec)
            if 2 < nu < math.inf:
                if nu == 5:
                    return WINDOW_SOURCE_STUDENT_T5
                value = int(nu) if nu.is_integer() and nu < 1e16 else nu
                return f"student_t:{value!r}"
        if allow_auto and kind == "auto":
            parts = spec.split(",")
            if not 2 <= len(parts) <= MAX_AUTO_WINDOW_SOURCES:
                raise GrammarError(f"window_source={window_source!r} needs 2 to {MAX_AUTO_WINDOW_SOURCES} candidates")
            candidates = tuple(map(validate_window_source, parts))
            if len(set(candidates)) != len(parts):
                raise GrammarError(f"window_source={window_source!r} has duplicate candidates")
            return WINDOW_SOURCE_AUTO_STUDENT_T5 if candidates == _AUTO_STUDENT_T5 else "auto:" + ",".join(candidates)
    raise GrammarError(f"invalid window_source={window_source!r}, expected a concrete source"
                       + (" or an auto policy" if allow_auto else ""))


_validate_window_source = validate_window_source


def window_source_candidates(window_source: str) -> tuple[str, ...]:
    source = validate_window_source(window_source, allow_auto=True)
    if source == WINDOW_SOURCE_AUTO_STUDENT_T5:
        return _AUTO_STUDENT_T5
    return tuple(source[5:].split(",")) if source.startswith("auto:") else (source,)


def is_auto_window_source(window_source: str) -> bool:
    return len(window_source_candidates(window_source)) > 1


def _validate_window_source_kurtosis_threshold(threshold, window_source: str | None = None) -> float | None:
    if threshold is None:
        return None
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not abs(threshold) <= float_info.max):
        raise GrammarError(f"window_source_kurtosis_threshold must be finite, got {threshold!r}")
    if window_source is not None and not is_auto_window_source(window_source):
        raise GrammarError("window_source_kurtosis_threshold applies only to an auto window_source policy, "
                           f"got {window_source!r}")
    return 0.0 if threshold == 0 else float(threshold)


def _resolve_window_source_for_recipe(window_source: str, body, scale_plane, window_sigma) -> str:
    if window_source == WINDOW_SOURCE_GAUSSIAN or (
            BodyKind(body) is BodyKind.WINDOW and not _group_scaled_window(scale_plane, window_sigma)):
        return window_source
    if WINDOW_SOURCE_GAUSSIAN not in window_source_candidates(window_source):
        raise GrammarError(f"window_source={window_source!r} needs a WINDOW table over a source with a sigma "
                           f"(CHANNEL or window_sigma set), got {BodyKind(body).name} "
                           f"on {ScalePlaneKind(scale_plane).name}")
    return WINDOW_SOURCE_GAUSSIAN


def _require_table_sigma(sigma):
    """Refuse a table sigma that is not ``None`` or a positive number, by name; return it."""
    if isinstance(sigma, bool) or (sigma is not None and not sigma > 0):
        raise GrammarError(f"the window source sigma must be a positive number or None, got {sigma!r}")
    return sigma


def _group_scaled_window(scale_plane, window_sigma) -> bool:
    """Whether a window table models ``GROUP_SCALED_SOURCE`` (``sigma=None``).

    Under CHANNEL the table takes the row spread when ``window_sigma`` is
    unset, and an unset ``channel_sigma`` resolves to the grid default, so a
    CHANNEL table always has a sigma.
    """
    return window_sigma is None and ScalePlaneKind(scale_plane) is not ScalePlaneKind.CHANNEL


def row_excess_kurtosis(weight: torch.Tensor) -> float:
    """The excess kurtosis of ``weight`` with each row scaled to unit RMS.

    A near-Gaussian matrix reads near 0 and a
    heavy-tailed one well above it.  Zero rows carry no shape and are dropped;
    a matrix with no nonzero row, or no spread, reads 0.  Each row is divided
    by its own peak before anything is squared, so a power-of-two scale of
    the weight moves no bit of the result.  Moments in float64.
    """
    return float(_row_excess_kurtosis(weight))


@torch.no_grad()
def _row_excess_kurtosis(weight: torch.Tensor) -> torch.Tensor:
    if not weight.numel():
        return torch.zeros((), dtype=torch.float64, device=weight.device)
    w = weight if weight.dtype == torch.float64 else weight.float()
    peak = w.abs().amax(dim=1, keepdim=True)
    live = peak > 0
    u = w / torch.where(live, peak, 1.0)            # within [-1, 1]: its square cannot overflow
    rms = u.square().mean(dim=1, keepdim=True).sqrt()
    z = (u / torch.where(live, rms, 1.0)).double()  # zero on a zero row
    n = live.sum(dtype=torch.float64) * w.shape[1]
    d = torch.where(live, z - z.sum() / n, 0.0)
    m2, m4 = d.square().sum() / n, d.pow(4).sum() / n
    # No nonzero row (n = 0) or no spread leaves m2 nan or 0: no shape to read.
    return torch.where(m2 > 0, m4 / (m2 * m2) - 3.0, 0.0)


def _build_window_points_cpu(
    grid: PayloadGrid,
    window_bits: int,
    sigma: "float | None",
    seed: int,
    half: int,
    peak: float,
    window_source: str = WINDOW_SOURCE_GAUSSIAN,
) -> torch.Tensor:
    size = 1 << window_bits
    window_source = validate_window_source(window_source)
    if window_source != WINDOW_SOURCE_GAUSSIAN and sigma is None:
        raise GrammarError(f"window_source={window_source!r} needs a sigma, "
                           "but sigma=None selects the bounded GROUP_SCALED_SOURCE")
    if sigma is None:
        # The group-scaled source is built in whole halves, so a table
        # narrower than a half takes order statistics of one half's worth.
        count = max(size, half)
        sample = torch.tensor(
            GROUP_SCALED_SOURCE(peak, half, count=count),
            device="cpu",
            dtype=torch.float32,
        )
        if sample.numel() != count:
            raise GrammarError(
                f"the group-scaled source yielded {sample.numel()} values for "
                f"{count}; half {half} must divide the table size"
            )
        picks = (
            (torch.arange(size, device="cpu", dtype=torch.float64) + 0.5) * count / size
        ).long()
        quantiles = sample[picks]
    else:
        sources = {WINDOW_SOURCE_GAUSSIAN: GAUSSIAN_SOURCE, WINDOW_SOURCE_STUDENT_T5: STUDENT_T5_SOURCE,
                   WINDOW_SOURCE_LAPLACE: LAPLACE_SOURCE}
        sample = (sources[window_source](size, float(sigma)) if window_source in sources else
                  student_t_source(size, float(window_source.split(":", 1)[1]), float(sigma)))
        quantiles = torch.tensor(sample, device="cpu", dtype=torch.float32)
    generator = torch.Generator().manual_seed(int(seed))
    return torch.stack(
        [
            quantiles[torch.randperm(size, generator=generator, device="cpu")]
            for _ in range(grid.arity)
        ],
        dim=1,
    )                                                           # [size, arity] float32


@functools.lru_cache(maxsize=64)
def _window_points_cached(
    key: GridCacheKey, window_bits: int, sigma: "float | None", seed: int, half: int,
    window_source: str = WINDOW_SOURCE_GAUSSIAN,
) -> torch.Tensor:
    with torch.inference_mode(False), torch.no_grad():
        return _build_window_points_cpu(
            key.grid, window_bits, sigma, seed, half, _grid_peak_cached(key), window_source,
        )


def _window_points_cpu(
    grid: PayloadGrid, window_bits: int, sigma: "float | None", seed: int, half: int,
    window_source: str = WINDOW_SOURCE_GAUSSIAN,
) -> torch.Tensor:
    """The table's points **before** they are snapped: ``[2^window_bits, arity]``.

    Split out of ``_window_table_cpu`` so the spread a caller asked for can be
    compared with the one the grid delivered (``window_table_reach``).  Cached
    through ``GridCacheKey`` so repeated calls on wide grids like BF16 never
    hash ``grid.values``.
    """
    window_source = validate_window_source(window_source)
    sigma_key = None if sigma is None else float(sigma)
    key = None if _torch_mode_active() else grid_cache_key(grid)
    if key is None:
        return _build_window_points_cpu(
            grid, int(window_bits), sigma_key, int(seed), int(half), _grid_peak(grid), window_source,
        )
    return _window_points_cached(key, int(window_bits), sigma_key, int(seed), int(half), window_source)


def _window_reach_from_table(
    points: torch.Tensor,
    table: torch.Tensor,
    vectors: torch.Tensor,
    peak: float,
) -> "WindowTableReach":
    values = vectors[table.long()]
    realised = float(values.abs().max())
    requested = float(points.abs().max())
    on_peak = int((values.abs().amax(dim=-1) >= peak - 1e-12).sum())
    return WindowTableReach(
        requested=requested,
        realised=realised,
        delivered=realised / requested if requested > 0 else 1.0,
        saturated=on_peak,
        # ``table`` is the code array -- one entry per table slot, shape
        # ``[size]`` -- so its ``numel`` IS the entry count.  Dividing it by
        # the arity halved ``size`` and doubled ``saturated_fraction`` on
        # every arity>1 grid, where the fraction can then exceed 1.0.  It is
        # the ``values`` array (``[size, arity]``) that carries the arity, and
        # ``on_peak`` is already counted over its per-entry ``amax``.  This is
        # a live path: ``E2M1X2_SUBCAP_RECIPE`` is a WINDOW body on the
        # arity-2 grid and is what ``wire_recipe`` returns below the cap.
        saturated_fraction=on_peak / float(table.numel()),
        size=int(table.numel()),
    )


def _build_window_table_cpu(
    grid: PayloadGrid,
    points: torch.Tensor,
    vectors: torch.Tensor,
    values_f64: "torch.Tensor | None" = None,
) -> torch.Tensor:
    # Nearest grid vector, ties to the lower code: E4M3's duplicate slots
    # (the two former NaNs, the negative zero) sit above the legal byte.
    if grid.arity == 1 and grid.size > 256:
        codes = _nearest_scalar_code(points[:, 0], grid, values=values_f64)
    else:
        codes = torch.cdist(points, vectors).argmin(dim=1)
    return codes.to(torch.uint8) if grid.size <= 256 else codes.to(torch.int32)


@functools.lru_cache(maxsize=64)
def _window_table_and_reach_cached(
    key: GridCacheKey, window_bits: int, sigma: "float | None", seed: int, half: int,
    window_source: str = WINDOW_SOURCE_GAUSSIAN,
) -> "tuple[torch.Tensor, tuple[float, float, float, int, float, int]]":
    with torch.inference_mode(False), torch.no_grad():
        grid = key.grid
        points = _window_points_cached(key, window_bits, sigma, seed, half, window_source)
        vectors = _grid_vector_table_cached(key, torch.float32)  # [codes, arity]
        values_f64 = (
            _grid_vector_table_cached(key, torch.float64).squeeze(1)
            if grid.arity == 1 and grid.size > 256 else None
        )
        table = _build_window_table_cpu(grid, points, vectors, values_f64=values_f64)
        reach = _window_reach_from_table(points, table, vectors, _grid_peak_cached(key))
        return table, (
            reach.requested,
            reach.realised,
            reach.delivered,
            reach.saturated,
            reach.saturated_fraction,
            reach.size,
        )


def _window_table_cpu(
    grid: PayloadGrid, window_bits: int, sigma: "float | None", seed: int, half: int,
    window_source: str = WINDOW_SOURCE_GAUSSIAN,
) -> torch.Tensor:
    window_source = validate_window_source(window_source)
    sigma_key = None if sigma is None else float(sigma)
    key = None if _torch_mode_active() else grid_cache_key(grid)
    if key is None:
        points = _window_points_cpu(grid, int(window_bits), sigma_key, int(seed), int(half), window_source)
        vectors = _grid_vector_table_cpu(grid, torch.float32)
        return _build_window_table_cpu(grid, points, vectors)
    return _window_table_and_reach_cached(
        key, int(window_bits), sigma_key, int(seed), int(half), window_source)[0]


def _nearest_scalar_code(
    points: torch.Tensor,
    grid: PayloadGrid,
    *,
    values: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """``argmin_c |points - value(c)|``, ties to the lower code, exactly.

    The same answer ``cdist(...).argmin`` gives, computed the way a sorted
    one-dimensional grid allows -- and computed in float64, which matters at
    this width for two separate reasons.  BF16 is 65536 codes: the pairwise
    matrix is 4 GB at L=14, and ``cdist``'s ``x^2 + y^2 - 2xy`` expansion is
    not the exact ``|x - y|``, so a quantile a hair from a midpoint can land
    on the wrong side of it in float32.  Neither is a problem a byte-wide
    grid has, which is why the narrow path is left exactly as it was.

    "Ties to the lower code" is a statement about *codes*, not values, so
    duplicate values are collapsed to the lowest code carrying them before
    the search and the two candidates are compared as codes at an exact
    midpoint.  On BF16 that makes the snap round-half-toward-zero, next to
    bf16 hardware's round-half-to-even; they differ only on exact midpoints
    of the table's quantiles, which the receipt counts.
    """
    if values is None:
        values = grid_vector_table(grid, device=points.device, dtype=torch.float64).squeeze(1)
    dev = values.device
    order = torch.argsort(values, stable=True)
    ordered = values[order]
    # First code of each distinct value, in ascending value order.
    keep = torch.ones(ordered.numel(), device=dev, dtype=torch.bool)
    keep[1:] = ordered[1:] != ordered[:-1]
    uniq, ucode = ordered[keep], torch.zeros(int(keep.sum()), device=dev, dtype=torch.long)
    # ``order`` is a stable sort, so among equal values the lowest code comes
    # first -- but only within the sort's own tie order, which is code order.
    ucode.scatter_reduce_(
        0, torch.cumsum(keep.long(), 0) - 1, order, reduce="amin", include_self=False
    )
    p = points.to(device=dev, dtype=torch.float64)
    right = torch.searchsorted(uniq, p).clamp(0, uniq.numel() - 1)
    left = (right - 1).clamp_min(0)
    dl, dr = (p - uniq[left]).abs(), (p - uniq[right]).abs()
    take_left = torch.where(
        dl == dr, ucode[left] < ucode[right], dl < dr
    )
    return torch.where(take_left, ucode[left], ucode[right])


def window_table(
    grid: PayloadGrid,
    window_bits: int,
    *,
    sigma: "float | None" = None,
    seed: int = 0,
    half: int = 16,
    device=None,
    window_source: str = WINDOW_SOURCE_GAUSSIAN,
) -> torch.Tensor:
    """The window body's table: ``2^window_bits`` grid codes, one per state.

    A state is the last ``window_bits`` bits of a column's stream, so the
    table is what turns shared history into shaped reconstruction: the
    trellis picks a path whose states index good values, and the shaping
    gain comes from the ``2^(window_bits - R)`` states every R-bit choice can
    land in.  The entries are a seeded permutation of equal-mass quantiles of
    the modelled source, snapped to the grid (Tseng et al.'s "random Gaussian
    codebook", on the tile); a computed (hash) table was measured worse than
    the stored one at every width, so the table is stored, on the ALPHABET
    plane, and priced there.

    ``window_source`` names a concrete distribution. Only the Gaussian
    default can use the bounded group model when ``sigma`` is absent.

    Deterministic in ``(grid, window_bits, sigma, seed, half, window_source)`` and cached:
    every unit on one grid at one width shares the table, and a table that
    changed run to run would make artifacts irreproducible.  The table is
    wire regardless -- a reader takes it off the plane, never rebuilds it.
    """
    if not 1 <= window_bits <= WINDOW_BITS_MAX:
        raise GrammarError(f"window_bits {window_bits} outside 1..{WINDOW_BITS_MAX}")
    _require_table_sigma(sigma)
    table = _window_table_cpu(grid, int(window_bits), sigma, int(seed), int(half),
                              _validate_window_source(window_source))
    return table.to(device=device, copy=True) if device is not None else table.clone()


@dataclass(frozen=True)
class WindowTableReach:
    """What a window table's spread request actually bought, in grid units.

    ``requested`` is the modelled source's outermost quantile -- the spread
    the caller asked for, before the grid is consulted.  ``realised`` is the
    outermost entry *after* snapping, which is what the trellis can emit and
    what ``initial_channel_scale`` scales rows against.  On a grid with a
    finite peak the two part company: ``delivered`` is their ratio and
    ``saturated`` counts the entries sitting on the peak.
    """

    requested: float
    realised: float
    delivered: float
    saturated: int
    saturated_fraction: float
    size: int


def window_table_reach(
    grid: PayloadGrid,
    window_bits: int,
    *,
    sigma: "float | None" = None,
    seed: int = 0,
    half: int = 16,
    window_source: str = WINDOW_SOURCE_GAUSSIAN,
) -> WindowTableReach:
    """The spread a window table was asked for against the one the grid gave.

    A window table's entries are drawn from the grid, and a grid has a largest
    finite magnitude.  Ask for a spread that would put the outermost quantile
    past it and the entry clamps: the table stops widening, silently, and
    every further widening only piles more quantiles onto the same peak.  On
    E4M3 that ceiling arrives early -- a requested window/channel ratio of 4x
    delivers 1.167x of the shipped reach, and 1.25x already delivers all of it
    (issue #84, measured on 8 dense Qwen3-0.6B units).

    So a sweep that reports only the realised reach reads the flat curve past
    the clamp as "the axis stopped mattering", and that reading is wrong: the
    reach stops moving while the error keeps moving, because the interior of
    the table keeps deforming.  ``saturated`` is the quantity that separates
    the two, which is why it is reported beside the reach and not instead of
    it.

    Costs nothing a table build did not already pay: table and reach share one
    cache entry.
    """
    sigma_key = None if _require_table_sigma(sigma) is None else float(sigma)
    window_source = _validate_window_source(window_source)
    key = None if _torch_mode_active() else grid_cache_key(grid)
    if key is None:
        points = _window_points_cpu(grid, int(window_bits), sigma_key, int(seed), int(half), window_source)
        table = _window_table_cpu(grid, int(window_bits), sigma_key, int(seed), int(half), window_source)
        return _window_reach_from_table(
            points, table, _grid_vector_table_cpu(grid, torch.float32), _grid_peak(grid),
        )
    return WindowTableReach(*_window_table_and_reach_cached(
        key, int(window_bits), sigma_key, int(seed), int(half), window_source)[1])


# Triton fallback crossover from the GB10 L=14, 1024x1024 front-form scan.
# Native CUDA kernels also qualify above it unless the caller sets a rate cap.
# See docs/measurements/tessera-window-viterbi-scan-2026-09-02.md.
WINDOW_FUSED_MAX_RATE = 11


def _fused_max_rate() -> int:
    raw = os.environ.get("TESSERA_WINDOW_FUSED_MAX_RATE")
    if raw is None:
        return WINDOW_FUSED_MAX_RATE
    try:
        return int(raw)
    except ValueError:
        raise GrammarError(
            f"TESSERA_WINDOW_FUSED_MAX_RATE={raw!r} is not an integer rate"
        ) from None


#: The CPU class minimum is a comparison tournament up to this rate and
#: ``torch.min(dim=0)`` above it.  A speed choice, never an answer: both
#: return the same bytes.  ``torch.min`` with indices runs a scalar loop per
#: output; the tournament runs vectorised passes whose count grows with the
#: rate.  Measured on dl380g10 (x86, one thread) with a one-off timing of
#: the minimum alone, L = 14, 256 columns, integer-valued costs, ms per step
#: (``experiments/window_viterbi_cpu_bench.py`` times the whole call):
#:
#:     R             1      2      3      4      6      8
#:     torch.min   25.7   23.6   21.9   17.4    9.9   12.0
#:     tournament   4.6    8.3    9.7   10.8   11.2   11.6
#:
#: A second run, on a busier box where every figure about doubled, placed
#: the crossover between 5 and 6: R = 4, 5, 6, 7 took 35.3, 26.6, 20.8,
#: 21.0 ms under torch.min and 22.4, 22.6, 23.5, 23.2 ms as a tournament.
_TOURNAMENT_MAX_RATE = 5


def _viterbi_window_cpu(tuples, wrows, table, window_bits, rate, cols, chunk, want_sse=True,
                        nonfinite: torch.Tensor | None = None):
    """The reference trellis on CPU, step for step, without its copies.

    It returns the reference's states and the reference's ``sse`` float,
    bit for bit, for every input (``tests/test_window_viterbi_cpu.py`` holds
    it to a verbatim copy of the reference).  It differs only in where each
    value is stored and in which order commutative operations meet:

    * The branch cost is computed directly in the ``[size, n]`` layout, as
      ``(t - x)^2``, which is ``(x - t)^2`` exactly.  The weight multiplies
      the square, as in the reference: ``((t - x)^2) * w``.
    * At arity 1 the length-1 sum is skipped, and at arity 2 it is one add,
      ``a + b``.  The two can differ from ``torch.sum`` only in the sign of a
      zero.  That sign never reaches a path cost: the start costs are ``+0``
      and ``+inf``, ``c + b`` is ``-0`` only when both ``c`` and ``b`` are,
      and every ``c`` is a minimum over earlier path costs, so no path cost
      is ever ``-0``.  Arities above 2 keep the reference's sum.
    * ``best`` is added in place through a ``[low, fan, n]`` view of the
      branch buffer: a new state is ``(low class << R) | new bits``, so a low
      class's ``fan`` states are consecutive.  That is the reference's
      ``repeat_interleave`` add with its operands swapped.
    * The class minimum over ``fan`` predecessors is a tournament of strict
      ``<`` comparisons between ADJACENT predecessors (``2k`` against
      ``2k + 1``, then pair against pair).  Every left side then holds only
      lower indices than its right side, so keeping the left side on a tie
      returns the first minimal index exactly as ``torch.min(dim=0)`` does.
      Halving instead (``k`` against ``k + fan/2``) does not: from the
      second round on a left side can hold ``k + fan/2`` against a right
      side's ``k + fan/4``, and the property test caught exactly that.
      The value side is ``torch.minimum``, which on equal operands returns
      their common value, and the index rides along as uint8 arithmetic.  A
      finite branch added to any predecessor cannot produce NaN, even
      when a signed path cost has already overflowed. The rate alone
      selects between the tournament and ``torch.min``.
    * Four buffers are allocated once per call instead of four to six
      ``[size, n]`` tensors per step.
    """
    steps, arity, _ = tuples.shape
    device = tuples.device
    size = table.shape[0]
    fan = 1 << rate
    low = size >> rate
    states = torch.empty(steps, cols, dtype=torch.long, device=device)
    result = WindowCost(device, want_sse, nonfinite)
    width = max(min(chunk, cols), 0)
    tournament = rate <= _TOURNAMENT_MAX_RATE
    front = torch.empty(size * width, device=device, dtype=torch.float32)
    spare = torch.empty(size * width, device=device, dtype=torch.float32)
    term = (torch.empty(size * width, device=device, dtype=torch.float32)
            if arity == 2 else None)
    best_flat = torch.empty(low * width, device=device, dtype=torch.float32)
    back_dtype = traceback_dtype(fan)
    back_flat = torch.empty(steps * low * width, dtype=back_dtype, device=device)
    columns = [table[:, a].contiguous().unsqueeze(1) for a in range(arity)]
    if tournament:
        half = fan >> 1
        mask_flat = torch.empty(half * low * width, dtype=torch.bool, device=device)
        gap_flat = torch.empty(half * low * width, dtype=torch.uint8, device=device)
        value_flat = (
            torch.empty(half * low * width, device=device, dtype=torch.float32),
            torch.empty(half * low * width, device=device, dtype=torch.float32))
        index_flat = (torch.empty(half * low * width, dtype=torch.uint8, device=device),
                      torch.empty(half * low * width, dtype=torch.uint8, device=device))
    else:
        pred = torch.empty(low * width, dtype=torch.long, device=device)
    for start in range(0, cols, chunk):
        x = tuples[:, :, start : start + chunk]                  # [steps, arity, n]
        n = x.shape[2]
        w = None if wrows is None else wrows[:, :, start : start + chunk]
        cost = front[: size * n].view(size, n)
        nxt = spare[: size * n].view(size, n)
        cost.fill_(float("inf"))
        cost[0] = 0.0
        bad_branch = torch.zeros(n, dtype=torch.bool, device=device)
        best = best_flat[: low * n].view(low, n)
        back = back_flat[: steps * low * n].view(steps, low, n)
        for step in range(steps):
            if tournament:
                # Round ``level`` merges blocks of ``span`` predecessors.  A
                # block's index is local to it: the winner of a merge is the
                # left block's, or the right block's plus ``span``.
                values = cost.view(fan, low, n)
                indices = None
                h, span, level = half, 1, 0
                while h:
                    m = h * low * n
                    pairs = values.view(h, 2, low, n)
                    a, b = pairs[:, 0], pairs[:, 1]
                    mask = torch.lt(b, a, out=mask_flat[:m].view(h, low, n))
                    if h == 1:
                        value_out = best.view(1, low, n)
                        index_out = back[step].view(1, low, n)
                    else:
                        value_out = value_flat[level & 1][:m].view(h, low, n)
                        index_out = index_flat[level & 1][:m].view(h, low, n)
                    torch.minimum(a, b, out=value_out)
                    if indices is None:
                        index_out.copy_(mask)
                    else:
                        local = indices.view(h, 2, low, n)
                        gap = torch.sub(local[:, 1], local[:, 0],
                                        out=gap_flat[:m].view(h, low, n))
                        gap.add_(span).mul_(mask)
                        torch.add(local[:, 0], gap, out=index_out)
                    values, indices = value_out, index_out
                    h, span, level = h >> 1, span << 1, level + 1
            else:
                torch.min(cost.view(fan, low, n), dim=0,
                          out=(best, pred[: low * n].view(low, n)))
                back[step] = pred[: low * n].view(low, n).to(back_dtype)
            if arity <= 2:
                torch.sub(columns[0], x[step, 0], out=nxt)
                nxt.mul_(nxt)
                if w is not None:
                    nxt.mul_(w[step, 0])
                if arity == 2:
                    other = term[: size * n].view(size, n)
                    torch.sub(columns[1], x[step, 1], out=other)
                    other.mul_(other)
                    if w is not None:
                        other.mul_(w[step, 1])
                    nxt.add_(other)
            else:
                diff = x[step].t().unsqueeze(1) - table.unsqueeze(0)  # [n, size, arity]
                diff = diff * diff
                if w is not None:
                    diff = diff * w[step].t().unsqueeze(1)
                nxt.copy_(diff.sum(dim=2).t())
            bad_branch.logical_or_(~nxt.isfinite().all(dim=0))
            nxt.view(low, fan, n).add_(best.unsqueeze(1))
            cost, nxt = nxt, cost
        final, state = cost.min(dim=0)                           # [n]
        column = torch.empty(steps, n, dtype=torch.long, device=device)
        for step in range(steps - 1, -1, -1):
            column[step] = state
            lowbits = state >> rate
            pred_bits = back[step].gather(0, lowbits.unsqueeze(0)).squeeze(0).long()
            state = (pred_bits << (window_bits - rate)) | lowbits
        result.record(column, final, bad_branch)
        states[:, start : start + chunk] = column
    return states, result.sse()


def viterbi_window(
    targets: torch.Tensor,
    vectors: object,
    window_bits: int,
    rate: int,
    weights: "torch.Tensor | None" = None,
    chunk: "int | None" = None,
    impl: str = "auto",
    want_sse: bool = True,
    nonfinite: torch.Tensor | None = None,
) -> "tuple[torch.Tensor, float | None]":
    """Exact Viterbi over the bitshift trellis, down every column at once.

    ``targets`` is ``[rows, cols]`` already divided by its scale; ``vectors``
    is ``[2^window_bits, arity]`` -- the table's reconstruction per state.
    Returns ``(state[steps, cols] int64, sse)``, ``steps = rows // arity``.
    With ``want_sse=True``, a non-finite branch, winning cost or SSE raises
    ``NonFiniteWindowCost``. Each fp32 chunk sum can overflow, so refusal can depend on ``chunk``.
    With ``want_sse=False``, every state in an invalid column is -1 and the SSE is None.
    An invalid column sets the optional scalar bool ``nonfinite`` on the targets device.
    This mode never reads the costs on the host.

    The trellis: ``state_t = ((state_{t-1} << R) | bits_t) mod 2^L`` from
    ``state_{-1} = 0``, so a state's ``2^R`` predecessors share its low
    ``L - R`` bits and differ in the ``R`` bits that fall off the top.  One
    step is a minimum over those predecessors per low class -- a ``[2^R,
    2^(L-R)]`` reduction -- then every state adds its own branch cost.  The
    start is **pinned** at state 0, exactly as the decoder assumes: a free
    start would encode information the reader cannot recover.

    ``weights`` is the same per-POSITION branch-metric weight as
    ``viterbi_columns`` takes; ``chunk`` bounds the column batch, since the
    cost front holds ``2^L`` floats per column and the traceback holds
    ``2^(L-R)`` predecessors per position per column.  ``chunk=None`` is
    ``window_cost.window_chunk``: 512 columns, or fewer when their scratch on
    the path that runs exceeds ``window_chunk_bytes(device)`` (tessera#2566,
    tessera#2957).  The code uses an explicit ``chunk`` as given.

    ``chunk`` is exact in the states and approximate in the float.  Columns
    are independent, so the returned states are bit-identical at every chunk
    size; ``sse``, however, is accumulated one chunk at a time in fp32 and so
    depends on how the columns were partitioned.  Measured on 32x96 CPU
    targets at L=8, R=2: identical states at chunk 7/16/32/96/512, and
    ``sse`` spread over 3.05e-05 on a total of 910.09 -- about one ulp per
    partial sum.  A figure anyone quotes is recomputed from the codes, not
    read off this return; the equality tests that do read it hold ``chunk``
    fixed, which is also the sense in which the fused path below returns "the
    identical sse float".

    ``"reference"`` uses torch. On eligible CUDA inputs, ``"auto"`` uses a
    native CUDA kernel when available, or Triton through ``WINDOW_FUSED_MAX_RATE``.
    All other inputs use the reference. An explicit ``TESSERA_WINDOW_FUSED_MAX_RATE``
    sets the maximum rate for both fused backends in ``"auto"`` mode.
    ``"fused"`` requests the fused path at any rate and ignores the cap.

    On CPU with the float32 default dtype, the reference runs as
    :func:`_viterbi_window_cpu`, the same chain without its per-step copies,
    which returns the identical states and the identical sse float
    (tessera#795). Buffers stay on the input device even under a different
    default-device context. Other default dtypes retain the torch chain
    below: its branch costs are float32 before promotion into the cost front,
    which an in-place front of another dtype would change (tessera#816).
    Gradient-bearing inputs with autograd enabled retain that chain too:
    its functional operations support them, while optimized ``out=``
    buffers do not. No-grad calls keep the optimized CPU path.
    Every other device runs that chain unchanged, so the definition the fused
    kernel is tested against does not move.
    """
    if impl not in ("auto", "reference", "fused"):
        raise GrammarError(f"unknown viterbi_window impl {impl!r}")
    if chunk is not None:
        chunk = require_window_chunk(chunk)
    device = targets.device
    rows, cols = targets.shape
    size, arity = vectors.shape
    if size != 1 << window_bits:
        raise GrammarError(
            f"the table holds {size} states, window_bits {window_bits} needs {1 << window_bits}"
        )
    if not 1 <= rate <= window_bits:
        raise GrammarError(f"rate {rate} does not fit a {window_bits}-bit window")
    if rows % arity:
        raise GrammarError(
            f"{rows} rows is not a whole number of arity-{arity} tuples; a "
            "k-tuple code spans k consecutive rows and cannot straddle the edge"
        )
    steps = rows // arity
    fan = 1 << rate                                  # predecessors per state
    low = size >> rate                               # low classes
    if impl != "reference":
        from .window_viterbi import (_FUSED_UNAVAILABLE_REASON, _front_refusal, fused_available,
                                     has_native_cuda_kernel, viterbi_window_fused)

        refusal = _front_refusal()
        wanted = impl == "fused"
        if wanted and refusal:
            raise GrammarError(refusal)
        if not wanted and not refusal:
            wanted = rate <= _fused_max_rate() or (
                os.environ.get("TESSERA_WINDOW_FUSED_MAX_RATE") is None
                and targets.is_cuda and has_native_cuda_kernel(device, window_bits, rate, vectors)
            )
        if wanted and targets.is_cuda and fused_available(device):
            return viterbi_window_fused(targets, vectors, window_bits, rate,
                                        weights=weights, chunk=chunk,
                                        want_sse=want_sse, nonfinite=nonfinite)
        if impl == "fused":
            raise GrammarError(
                "the fused window Viterbi is a CUDA path and needs triton; "
                f"targets are on {device}: {_FUSED_UNAVAILABLE_REASON}"
            )
    if chunk is None:
        chunk = window_chunk(steps, size, traceback_row_bytes(fan, low), device)
    tuples = targets.float().reshape(steps, arity, cols)
    wrows = None if weights is None else weights.float().reshape(steps, arity, cols)
    if isinstance(vectors, torch.Tensor):
        table = vectors.float().to(device)
    else:
        from .window_viterbi import IndexedWindowTable

        if not isinstance(vectors, IndexedWindowTable):
            raise TypeError(f"viterbi_window expects Tensor or IndexedWindowTable, got {type(vectors).__name__}")
        table = vectors.materialize(device)
    if device.type == "cpu" and torch.get_default_dtype() == torch.float32:
        needs_autograd = torch.is_grad_enabled() and (
            tuples.requires_grad or table.requires_grad
            or (wrows is not None and wrows.requires_grad))
        if not needs_autograd:
            return _viterbi_window_cpu(tuples, wrows, table, window_bits, rate,
                                       cols, chunk, want_sse, nonfinite)
    states = torch.empty(steps, cols, dtype=torch.long, device=device)
    result = WindowCost(device, want_sse, nonfinite)
    for start in range(0, cols, chunk):
        x = tuples[:, :, start : start + chunk]                  # [steps, arity, n]
        n = x.shape[2]
        cost = torch.full((size, n), float("inf"), device=device)
        cost[0] = 0.0
        bad_branch = torch.zeros(n, dtype=torch.bool, device=device)
        # The traceback stores the winning predecessor's top R bits per
        # (step, low class, column).  A byte holds it up to rate 8.
        back = torch.empty(steps, low, n, dtype=traceback_dtype(fan), device=device)
        for step in range(steps):
            best, pred = cost.view(fan, low, n).min(dim=0)      # [low, n]
            back[step] = pred.to(back.dtype)
            diff = x[step].t().unsqueeze(1) - table.unsqueeze(0)  # [n, size, arity]
            diff = diff * diff
            if wrows is not None:
                diff = diff * wrows[step, :, start : start + chunk].t().unsqueeze(1)
            branch = diff.sum(dim=2).t()                          # [size, n]
            bad_branch.logical_or_(~branch.isfinite().all(dim=0))
            # new state = (low class << R) | new bits: consecutive states
            # share one predecessor class.
            cost = best.repeat_interleave(fan, dim=0) + branch
        final, state = cost.min(dim=0)                           # [n]
        column = torch.empty(steps, n, dtype=torch.long, device=device)
        for step in range(steps - 1, -1, -1):
            column[step] = state
            lowbits = state >> rate
            pred = back[step].gather(0, lowbits.unsqueeze(0)).squeeze(0).long()
            state = (pred << (window_bits - rate)) | lowbits
        result.record(column, final, bad_branch)
        states[:, start : start + chunk] = column
    return states, result.sse()



def _pack_scales(
    weights: torch.Tensor, group: int, half: int, peak: float = 6.0,
    headroom: float = 1.0,
):
    """S6b: one E8M0 base byte per group, one 4-bit refinement per half.

    The refinement word is ``d`` (one exponent-delta bit) and ``m`` (three
    mantissa bits), giving the half's scale ``2^(E-127+d) * (1 + m/8)``.  Both
    halves share the base and ``d <= 1``, so the two half-exponents lie within
    one octave -- S6b is explicit that arbitrary legal E4M3 pairs are therefore
    *not* representable, and that the cost of that restriction is arm 5's to
    measure.

    Groups are cut per output row, and a width that is not a whole number of
    groups is refused: the two halves of a group share one base exponent, so
    a group spanning two rows would couple unrelated magnitudes (issue #57).
    Through ``grammar.require_scale_groups``, which is where that rule is
    written -- the writer and the reader raise the same words from the same
    function (issue #260).
    """
    if weights.ndim != 2:
        raise GrammarError(
            f"expected a 2-D weight, got shape {tuple(weights.shape)}"
        )
    require_scale_groups(weights.shape[1], group)
    groups = weights.reshape(-1, group)
    halves = weights.reshape(-1, half)
    # An all-zero group takes the quietest nonzero group's amax.  Its own is
    # ``1e-30``, about 97 binades under its neighbours, and no E4M3 plane holds
    # that span (``wire.nvfp4_scale_bytes``).  A unit with no nonzero group
    # keeps ``1e-30``, and a unit with no rows has no group.  A zero half needs
    # no substitute: its ratio is below 1, so the mantissa clamp gives
    # ``d = 0, m = 0`` (tessera#2841).
    amax_group = groups.abs().amax(dim=1)
    quiet = 0.0
    if amax_group.numel():
        quiet = amax_group.masked_fill(amax_group == 0, torch.inf).min().nan_to_num(posinf=0.0)
    amax_group = amax_group.clamp_min(quiet).clamp_min(1e-30)
    amax_half = halves.abs().amax(dim=1).clamp_min(1e-30)

    # Base: the po2 that puts the group's amax at the top of the payload grid's
    # range -- 6.0 for E2M1, 448.0 for E4M3.  Scaling to the wrong peak wastes
    # binades at one end and clips at the other.
    #
    # ``headroom`` scales that landing point.  ``amax / peak`` is a *heuristic*,
    # and a weaker one than it looks: the exponent below is a ``floor``, so the
    # base lands on or under ``amax / peak`` and the group's own peak can be
    # clipped by up to 2x -- measured at 10% on ``amax = 6.6`` against a peak
    # of 6.0, where the largest encodable value comes back 6.0.  ``ceil`` would
    # clip nothing; it would also spend a binade.  Below 1.0 the extremes clip
    # harder and everything else is coded finer; above 1.0 the reverse.  Which
    # is better is a property of the weight distribution and the grid, so it is
    # a question for the objective, not for a rule -- principle 2.  1.0 and
    # ``floor`` are exactly today's behaviour, byte for byte, and every shipped
    # recipe selects the CHANNEL or LUT plane rather than this one.
    target = amax_group / (peak * headroom)
    exponent = torch.floor(torch.log2(target)).clamp(-127, 128)
    base_byte = (exponent + 127).clamp(0, 255).to(torch.uint8)

    per_half = amax_half / (peak * headroom)
    base_for_half = torch.repeat_interleave(exponent, group // half)
    ratio = per_half / torch.exp2(base_for_half)
    # d picks the octave, m the mantissa within it -- and the wire allows
    # ``ratio`` in [1, 4).  What this expression can PRODUCE is [0, 2): the
    # base is ``floor(log2(amax_group / (peak * headroom)))`` and every half's
    # ``per_half <= amax_group``, so ``ratio < 2`` always and ``delta`` is
    # provably zero here, whatever the weights.  Half the refine code space is
    # dead on the pack, and only ``_refit_scales`` (which searches bases) ever
    # emits ``d = 1``.  Evaluating both bases per group at pack time is the fix,
    # and it rewrites S6b bytes -- which is why it is written down here and not
    # taken: no shipping recipe selects this plane, and the replay path that
    # can (``export.encode_settings_from_config``) promises byte identity on
    # the checkpoints that already carry it.
    delta = (ratio >= 2.0).to(torch.long)
    mantissa = torch.floor((ratio / torch.exp2(delta.float()) - 1.0) * 8.0)
    mantissa = mantissa.clamp(0, 7).to(torch.long)
    refine = ((delta << 3) | mantissa).to(torch.uint8)
    effective = torch.exp2(base_for_half + delta.float()) * (1.0 + mantissa.float() / 8.0)
    return base_byte, refine, effective


def _refit_scales(
    work: torch.Tensor,
    units: torch.Tensor,
    group: int,
    half: int,
    base_byte: torch.Tensor,
    refine: torch.Tensor,
    effective: torch.Tensor,
):
    """One least-squares step on the scale plane, landed on S6b words.

    ``_pack_scales`` sets a half's scale from its amax so that nothing clips.
    That is a legality rule, not a minimiser: once the trellis has chosen its
    codes, the scale that minimises the half's squared error is
    ``<w, u> / <u, u>`` over the half's weights ``w`` and their unscaled grid
    values ``u`` -- and it is lower, because amax/peak spends the half's whole
    range on one element.  This step moves every half toward that optimum.

    The optimum is a float; the wire stores one E8M0 base per group and a
    ``(d, m)`` refinement per half.  With the codes fixed a half's error is a
    parabola in its scale, ``A s^2 - 2 B s + C`` with ``A = <u, u>`` and
    ``B = <w, u>``, so the choice between candidate words is exact arithmetic
    on ``A`` and ``B``: three base candidates are tried, each half rounds to its
    nearest ``(d, m)`` under that base, and a group keeps the word it had
    wherever no candidate lowers its error.  No group ends worse than it began,
    so the *step* is monotone in weight-space squared error.

    The *alternation* in ``encode_unit`` is monotone only where the trellis
    pass that follows descends that same error, and two settings stop it from
    doing so.  ``trellis_weighting="none"`` -- ``encode_unit``'s signature
    default -- minimises the per-half normalised error instead; only
    ``"scale"`` weights each position by its scale squared, which per column
    is the same argmin as the true squared error, and that is what the
    exporter ships (``export.DEFAULT_TRELLIS_WEIGHTING``).  And under ``ldl``
    the trellis minimises the error against the LDLQ-compensated target while
    this step refits against ``work``, whatever the weighting.  Outside those
    two cases each half can undo the other's gain, and only the trailing refit
    is guaranteed.

    Words are emitted canonical: a group whose halves both carry ``d = 1`` is
    written one base higher with ``d = 0``, the form ``scale_codec`` names.
    The bytes' meaning is unchanged -- ``scales_from_planes`` reads them exactly
    as it reads the amax plane -- which is what makes this an encoder choice
    and not a wire change.

    Halves are cut per output row, like the pack's: the refit groups the same
    halves the pack grouped, so it refuses the same widths (issue #57), from
    the same ``grammar.require_scale_groups`` the pack calls.
    """
    if work.ndim != 2 or units.ndim != 2:
        raise GrammarError(
            f"expected 2-D work and units, got {tuple(work.shape)} and "
            f"{tuple(units.shape)}"
        )
    rows, cols = work.shape
    require_scale_groups(cols, group)
    per_group = group // half
    W = work.float().reshape(rows, -1, half).reshape(-1, half)
    U = units.float().reshape(rows, -1, half).reshape(-1, half)
    A = (U * U).sum(dim=1)
    B = (W * U).sum(dim=1)
    # A half whose codes are all zero, or whose fit points the wrong way, has
    # no least-squares scale; it keeps the one it has.
    desired = torch.where(A > 0, B / torch.where(A > 0, A, 1.0), effective)
    desired = torch.where(desired > 0, desired, effective)

    # Consecutive halves pair within a row: the guard above leaves an even
    # number of halves per row, so no group spans rows here either.
    g = desired.reshape(-1, per_group)
    Ag, Bg = A.reshape(-1, per_group), B.reshape(-1, per_group)
    prev = effective.reshape(-1, per_group)
    best_cost = (Ag * prev * prev - 2.0 * Bg * prev).sum(dim=1)
    best_E = base_byte.to(torch.float32) - 127.0
    word = refine.to(torch.long).reshape(-1, per_group)
    best_d = ((word >> 3) & 1).to(torch.float32)
    best_m = (word & 7).to(torch.float32)

    lo = torch.floor(torch.log2(g.min(dim=1).values))
    hi = torch.floor(torch.log2(g.max(dim=1).values)) - 1.0
    for E in (lo, lo + 1.0, hi):
        E = E.clamp(-127.0, 126.0)
        ratio = (g / torch.exp2(E)[:, None]).clamp(1.0, 4.0)
        d = (ratio >= 2.0).to(torch.float32)
        m = torch.round((ratio / torch.exp2(d) - 1.0) * 8.0)
        carry = (m >= 8.0) & (d == 0.0)
        m = torch.where(carry, torch.zeros_like(m), m)
        d = torch.where(carry, torch.ones_like(d), d)
        m = m.clamp(max=7.0)
        both = d.min(dim=1).values == 1.0
        E = torch.where(both, E + 1.0, E)
        d = torch.where(both[:, None], torch.zeros_like(d), d)
        eff = torch.exp2(E[:, None] + d) * (1.0 + m / 8.0)
        cost = (Ag * eff * eff - 2.0 * Bg * eff).sum(dim=1)
        take = cost < best_cost
        best_cost = torch.where(take, cost, best_cost)
        best_E = torch.where(take, E, best_E)
        best_d = torch.where(take[:, None], d, best_d)
        best_m = torch.where(take[:, None], m, best_m)

    new_base = (best_E + 127.0).clamp(0.0, 255.0).to(torch.uint8)
    new_refine = ((best_d.to(torch.long) << 3) | best_m.to(torch.long)).reshape(-1).to(torch.uint8)
    new_effective = torch.exp2(
        torch.repeat_interleave(best_E, per_group) + best_d.reshape(-1)
    ) * (1.0 + best_m.reshape(-1) / 8.0)
    return new_base, new_refine, new_effective


def e4m3_positive_values(device=None) -> torch.Tensor:
    """``[119]`` -- the positive *normal* E4M3FN values, ascending; entry ``i``
    is byte ``i + 8``.

    Subnormals (bytes 0x01..0x07, ``2^-6 * m/8``) are excluded on purpose: the
    kernel lane decodes a scale byte by field arithmetic, ``2^(e-7) (1+m/8)``,
    which is the S6b relabelling's contract (``wire.nvfp4_scale_bytes`` only
    ever emits exponent fields 1..15) and is wrong at exponent field 0.  The
    LUT plane is materialised to the same bytes, so it holds to the same range.
    Seventeen binades remain; a unit whose scales span more is not a unit.
    """
    lo, hi = E4M3_NORMAL_BYTES
    return (
        torch.arange(lo, hi + 1, dtype=torch.uint8, device=device)
        .view(torch.float8_e4m3fn)
        .float()
    )


def _nearest(targets: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Index of the nearest table entry, in the linear domain.

    With the codes fixed a half's error is ``A s^2 - 2 B s + C``, a parabola
    with its minimum at ``s* = B/A``, so among candidate scales the nearest to
    ``s*`` in *linear* distance is the exact minimiser -- not the nearest in
    log distance, which is what an E4M3 rounder would do.
    """
    return (targets[:, None] - table[None, :]).abs().argmin(dim=1)


def _fit_lut_exact(
    targets: torch.Tensor,
    weights: torch.Tensor,
    global_scale: float,
    entries: int = LUT_ENTRIES,
) -> "tuple[torch.Tensor, torch.Tensor]":
    """The same objective as ``_fit_lut``, solved exactly rather than greedily.

    ``_fit_lut`` minimises ``sum_b w_b (s_b - nearest(table, s_b))^2`` over
    sixteen E4M3 values by greedy backward elimination plus swap passes.  That
    objective is a **one-dimensional weighted k-median with the medians drawn
    from a sorted finite candidate set**, and that problem has an exact
    O(entries * n_candidates^2) dynamic program -- so the greedy is a heuristic
    where an explicit exists (AGENTS.md principle 2), and issue #50's question
    "how much does the sixteen-entry landing give back" cannot be attributed
    between *the solver* and *the sixteen-entry budget* until the solver is
    exact.

    **Why the decomposition is exact.**  Sort the targets.  For a chosen
    ascending table ``v_{i1} < ... < v_{iE}`` every target lands on its nearest
    entry, so the assignment is decided by the midpoints between *consecutive*
    chosen entries and by nothing else.  The cost therefore splits into a left
    tail (targets below ``v_{i1}``), one term per consecutive chosen pair, and
    a right tail (targets at or above ``v_{iE}``) -- a shortest path through
    the candidates, which is what the DP walks.  Each term is read off
    prefix sums of ``w``, ``w s`` and ``w s^2`` in float64, so a segment's cost
    is O(1) and the whole table costs O(E * n^2) with n <= 119.

    The candidate bracket is ``_fit_lut``'s, and it is lossless rather than a
    budget: it runs from the largest grid value below the smallest target to
    the smallest grid value above the largest, and an entry outside that
    interval is dominated by the bracket's own endpoint (every target is on one
    side of it), so the DP's optimum over the bracket is the optimum over the
    whole E4M3 grid.

    Returns ``(bytes[entries] uint8 ascending, values[entries] float32)``,
    ``_fit_lut``'s contract exactly.  The chosen indices come out of the DP
    strictly ascending, so the bytes are strictly ascending and distinct with
    no re-sort -- which is what the manifest requires of a LUT table.
    """
    device = targets.device
    grid_values = e4m3_positive_values(device) * global_scale
    live = weights > 0
    if not bool(live.any()):
        first_byte = E4M3_NORMAL_BYTES[0]
        return (
            torch.arange(first_byte, first_byte + entries, dtype=torch.uint8, device=device),
            grid_values[:entries],
        )
    # float64 on the CPU: the DP's arithmetic is the one place the fit's
    # answer is decided, the tensors are small, and a segment cost is a
    # difference of prefix sums, which is where float32 would lose the
    # sub-ulp residual the fit is choosing between.
    s = targets[live].detach().double().cpu()
    w = weights[live].detach().double().cpu()
    order = torch.argsort(s)
    s, w = s[order].contiguous(), w[order].contiguous()
    n_t = int(s.numel())
    lo, hi = float(s[0]), float(s[-1])
    gv = grid_values.detach().double().cpu()
    first = max(int((gv < lo).sum()) - 1, 0)
    last = min(int((gv <= hi).sum()) + 1, gv.numel())
    while last - first < entries:
        if first > 0:
            first -= 1
        if last - first < entries and last < gv.numel():
            last += 1
    cand = gv[first:last].contiguous()
    n = int(cand.numel())

    zero = torch.zeros(1, dtype=torch.float64)
    P0 = torch.cat([zero, torch.cumsum(w, 0)])
    P1 = torch.cat([zero, torch.cumsum(w * s, 0)])
    P2 = torch.cat([zero, torch.cumsum(w * s * s, 0)])

    def seg(a: torch.Tensor, b: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """``sum_{a <= k < b} w_k (s_k - v)^2`` from the prefix sums."""
        return (P2[b] - P2[a]) - 2.0 * v * (P1[b] - P1[a]) + v * v * (P0[b] - P0[a])

    # ``idx[k]`` = the first target at or above ``cand[k]``.
    idx = torch.searchsorted(s, cand)
    lo_i = torch.zeros(n, dtype=idx.dtype)
    hi_i = torch.full((n,), n_t, dtype=idx.dtype)
    left = seg(lo_i, idx, cand)            # [n] targets below cand[k] -> cand[k]
    right = seg(idx, hi_i, cand)           # [n] targets at/above cand[k] -> cand[k]

    # ``pair[i, j]`` (i < j) = the cost of the targets strictly between two
    # consecutive chosen entries, each on the nearer of the two.
    mid = (cand[:, None] + cand[None, :]) * 0.5
    m = torch.searchsorted(s, mid.reshape(-1).contiguous()).reshape(n, n)
    ai = idx[:, None].expand(n, n)
    bj = idx[None, :].expand(n, n)
    pair = seg(ai, m, cand[:, None]) + seg(m, bj, cand[None, :])
    pair = torch.where(
        torch.arange(n)[:, None] < torch.arange(n)[None, :],
        pair, torch.full_like(pair, float("inf")),
    )

    best = left.clone()                                   # one entry chosen
    back = torch.zeros(entries, n, dtype=torch.long)
    for m_ in range(1, entries):
        tot = best[:, None] + pair                        # [prev, next]
        best, arg = tot.min(dim=0)
        back[m_] = arg
    j = int((best + right).argmin())
    chosen = [j]
    for m_ in range(entries - 1, 0, -1):
        j = int(back[m_][j])
        chosen.append(j)
    chosen_t = torch.tensor(sorted(chosen), dtype=torch.long, device=device)
    FIRST = E4M3_NORMAL_BYTES[0]
    return (
        (chosen_t + (first + FIRST)).to(torch.uint8),
        grid_values[chosen_t + first],
    )


def _fit_lut(
    targets: torch.Tensor,
    weights: torch.Tensor,
    global_scale: float,
    entries: int = LUT_ENTRIES,
    swaps: int = 32,
    exact: bool = False,
) -> "tuple[torch.Tensor, torch.Tensor]":
    """Choose ``entries`` DISTINCT E4M3 scales minimising the weighted error.

    Returns ``(bytes[entries] uint8 ascending, values[entries] float32)``
    where ``values = e4m3(bytes) * global_scale``.

    Two things this deliberately is not.  It is not k-means: continuous
    centroids snapped to E4M3 after each Lloyd step collapse onto one another
    (sixteen centroids became eleven distinct scales on a GLM expert, a 3.4%
    loss), because the snap is not part of the objective Lloyd minimises.  And
    it is not a rounder: the objective is exact per assignment, on the finite
    grid the wire can actually store.

    Greedy backward elimination from every in-range E4M3 value: each round
    removes the entry whose loss is smallest.  Removing entry ``i`` moves
    exactly the targets assigned to it, each to the nearer of its two
    neighbours in the sorted table, so the loss of every candidate removal is
    one ``index_add`` over the current assignment rather than a full
    re-evaluation per candidate.  A few swap passes then try each table entry
    against each unused grid value at full cost.

    ``swaps`` is only the safety backstop bounding those passes: the
    refinement ends the first pass that improves the running cost by less
    than one ulp of that cost in the cost's own dtype -- below that an
    "improvement" is rounding noise, not a descent step, so the threshold
    is ``torch.finfo(cost.dtype).eps`` scaled by the current cost, never a
    constant -- and every production caller takes this default.

    ``exact=True`` (issue #50, opt-in and default off) hands the same objective
    to :func:`_fit_lut_exact`, which solves it by dynamic program instead of
    greedily.  Everything above stays the description of the default path.
    """
    tb, tv, _ = _run_lut_fits([
        _LutFit(targets, weights, global_scale, entries, swaps=swaps, exact=exact)
    ])[0]
    return tb, tv


def _lut_eliminate(s, w, table, entries, ordered):
    """``_fit_lut``'s greedy backward elimination: the indices of ``table`` it keeps.

    On CUDA one fused launch runs every round (``lut_fused.eliminate_fused``)
    wherever it is admitted; ``ordered`` is ``_fit_lut``'s finding that the
    inputs are finite and inside the grid, which the kernel's runs assume.
    """
    if ordered and s.is_cuda:
        from .lut_fused import eliminate_fused, lut_eliminate_refusal

        if lut_eliminate_refusal(s, w, table, entries) is None:
            return eliminate_fused(s, w, table, entries)
    return _lut_eliminate_reference(s, w, table, entries)


_LUT_ELIMINATE_DEFAULT = _lut_eliminate


def _lut_eliminate_reference(s, w, table, entries):
    """The elimination as torch ops, one round at a time: the definition.

    Each round removes the entry whose removal costs least, ``loss[k] = sum
    w (alt^2 - here^2)`` over the targets assigned to ``k``, ties to the
    lowest index.  Returns the ascending indices of the ``entries`` survivors.
    """
    device = s.device
    kept = torch.arange(table.numel(), device=device)
    while table.numel() > entries:
        assign = _nearest(s, table)
        left = table[(assign - 1).clamp_min(0)]
        right = table[(assign + 1).clamp_max(table.numel() - 1)]
        left_gap = torch.where(assign > 0, (s - left).abs(), torch.full_like(s, float("inf")))
        right_gap = torch.where(
            assign < table.numel() - 1, (s - right).abs(), torch.full_like(s, float("inf"))
        )
        here = (s - table[assign]).abs()
        alt = torch.minimum(left_gap, right_gap)
        loss = torch.zeros(table.numel(), device=device, dtype=s.dtype).index_add_(
            0, assign, w * (alt * alt - here * here)
        )
        drop = int(loss.argmin())
        keep = torch.ones(table.numel(), dtype=torch.bool, device=device)
        keep[drop] = False
        table, kept = table[keep], kept[keep]
    return kept


#: The cost the swap passes are defined on.  The fused passes reproduce this
#: function, so they run only while ``_lut_cost`` is still it: a test that
#: scripts the cost drives the reference loop, which is the loop it means.
_LUT_COST_REFERENCE = _lut_cost
#: Whether ``_fit_lut``'s swap passes take the fused kernels (``lut_fused``)
#: wherever they are admitted.  Unset or "1" takes them; "0" runs
#: ``_lut_swap_passes_reference`` on every fit, which is the control an A/B
#: measures against.  A measurement knob, never a correctness one: the fused
#: passes return the reference's table and bytes, which
#: ``tests/test_lut_fused.py`` pins.
_LUT_FUSED_ENV = "TESSERA_LUT_FUSED"


def _lut_fused_wanted() -> bool:
    raw = os.environ.get(_LUT_FUSED_ENV, "")
    if raw in ("", "1"):
        return True
    if raw == "0":
        return False
    raise GrammarError(
        f"{_LUT_FUSED_ENV}={raw!r} is not 0 (the reference swap passes), 1 or unset "
        "(the fused passes wherever they are admitted)")


def _lut_swap_passes(s, w, table, candidate_bytes, grid_values, first, last, swaps):
    """``_fit_lut``'s swap refinement: the fused passes where admitted, else the reference.

    Both return ``(table, candidate_bytes)`` as the passes leave them.  The
    fused passes also hand a fit back when their tripwire sees their cost
    differ from torch's; the reference then runs from the same arguments.
    """
    if (swaps > 0 and s.is_cuda and _lut_cost is _LUT_COST_REFERENCE
            and _lut_fused_wanted()):
        from .lut_fused import lut_swap_refusal, swap_passes_fused

        if lut_swap_refusal(s, w, table, grid_values) is None:
            fused = swap_passes_fused(s, w, table, candidate_bytes, grid_values,
                                      first, last, swaps)
            if fused is not None:
                return fused
    return _lut_swap_passes_reference(s, w, table, candidate_bytes, grid_values,
                                      first, last, swaps)


_LUT_SWAP_PASSES_DEFAULT = _lut_swap_passes


def _lut_swap_passes_reference(s, w, table, candidate_bytes, grid_values, first, last, swaps):
    """The swap passes as torch ops, one trial at a time: the definition.

    Each pass tries every table entry against every unused grid value in the
    bracket ``[first, last)`` at full cost; ``_fit_lut``'s docstring states the
    stop rule.  ``lut_fused.swap_passes_fused`` is this loop fused, and returns
    what this returns.
    """
    device = s.device
    FIRST = E4M3_NORMAL_BYTES[0]
    for _ in range(swaps):
        improved = False
        base_cost = _lut_cost(s, w, table)
        base = float(base_cost)
        # The stop test is derived from the precision of the dtype the cost
        # is accumulated in: a swap must lower the running cost by at least
        # one ulp of that cost, else the "improvement" is rounding noise. An
        # exactly-represented (non-floating) cost needs no threshold at all.
        step = (torch.finfo(base_cost.dtype).eps
                if base_cost.is_floating_point() else 0.0)
        all_bytes = torch.arange(first + FIRST, last + FIRST, dtype=torch.long, device=device)
        unused = all_bytes[~torch.isin(all_bytes, candidate_bytes)]
        for i in range(table.numel()):
            for byte in unused.tolist():
                trial = table.clone()
                trial[i] = grid_values[byte - FIRST]
                cost = float(_lut_cost(s, w, trial))
                if cost < base * (1.0 - step):
                    table, base, improved = trial, cost, True
                    candidate_bytes = candidate_bytes.clone()
                    candidate_bytes[i] = byte
                    unused = all_bytes[~torch.isin(all_bytes, candidate_bytes)]
        if not improved:
            break
    return table, candidate_bytes


def _lut_values(table_bytes: torch.Tensor, global_scale: float) -> torch.Tensor:
    """E4M3 bytes -> scales, exactly as ``scales_from_lut`` reads them."""
    return table_bytes.view(torch.float8_e4m3fn).float() * global_scale


def _po2_lut(words: torch.Tensor):
    """Embed every E8M0 word in the same normal E4M3FN exponent range."""
    low, high = torch.aminmax(words)
    lo, hi = int(low) - 127, int(high) - 127
    if lo == -127 or hi == 128:
        raise GrammarError("E8M0 0x00 is below the global scale range and 0xFF is NaN")
    if hi - lo >= len(PO2_LUT):
        raise GrammarError(f"E8M0 scale span {hi - lo} exceeds 14")
    g = min(62, lo + 6)
    if g < max(-63, hi - 8):
        raise GrammarError(f"E8M0 exponents {lo}..{hi} need an unwritable global scale")
    table = torch.tensor(list(PO2_LUT), dtype=torch.uint8, device=words.device)
    return table, (words - (127 + g - 6)).reshape(-1), 2.0 ** g


def identity_v1_unit(packed: torch.Tensor, scales: torch.Tensor) -> EncodedUnit:
    """Transpose horizontal I8 nibble pairs into vertical E2M1 pairs without a float conversion."""
    if packed.ndim != 2 or packed.dtype not in (torch.int8, torch.uint8) or not packed.numel():
        raise GrammarError("MXFP4 weights require a nonempty I8 or uint8 [N, K/2] tensor")
    rows, width = packed.shape
    if rows % 2 or width % 16 or scales.shape != (rows, width // 16):
        raise GrammarError("MXFP4 requires even N, K divisible by 32 and [N, K/32] scales")
    if scales.dtype not in (torch.uint8, getattr(torch, "float8_e8m0fnu", None)):
        raise GrammarError("MXFP4 scales require F8_E8M0 or raw uint8 bytes")
    if scales.device != packed.device:
        raise GrammarError("MXFP4 weights and scales must be on the same device")
    table, index, global_scale = _po2_lut(scales.view(torch.uint8))
    raw = packed.view(torch.uint8)
    even, odd = raw[::2], raw[1::2]
    body = torch.stack(((even << 4) | (odd & 15), (even & 0xf0) | (odd >> 4)), -1).flatten(1)
    zeros = torch.zeros((), device=packed.device, dtype=torch.long).expand_as(body)
    empty = zeros.new_empty(0)
    return EncodedUnit(
        rates=(8,) * body.shape[1], anchors=zeros, codes=body, body_bits=body, completion_bits=zeros,
        release_index=empty, release_code=empty, sse=0.0, completion_limit=0,
        scale_base=index.new_empty(0), scale_refine=index, group=32, half=32,
        scale_plane=ScalePlaneKind.LUT, scale_lut=table, scale_global=global_scale,
        body=BodyKind.WINDOW, window_bits=E2M1X2_SERVED_WINDOW_BITS, body_recipe="identity-v1",
        window_codes=torch.frombuffer(bytearray(IDENTITY_V1), dtype=torch.uint8), scale_grid="po2")


def _mx_po2_field(exponent: torch.Tensor) -> torch.Tensor:
    """``2^E`` exactly, for integer-valued fp32 ``E`` in ``[-127, 127]``.

    The encoder's copy of the decoder's arithmetic: the same bit construction
    ``wire.mx_scales_from_plane`` uses, so the plane the trellis quantised
    against and the plane the reader derives are the same fp32 numbers.
    """
    biased = (exponent + 127.0).to(torch.int32)
    bits = torch.where(biased == 0, torch.full_like(biased, 1 << 22), biased << 23)
    return bits.view(torch.float32)


def _rtn_sse(groups: torch.Tensor, scale: torch.Tensor, emit: torch.Tensor) -> torch.Tensor:
    """Per-group squared error of round-to-nearest onto ``emit`` at ``scale``.

    ``groups`` is ``[G, group]``, ``scale`` ``[G]``, ``emit`` the sorted
    distinct values the body can reconstruct (in grid units).  The nearest
    value is found by search on the sorted set rather than by a table over
    codes, because the set is what matters here: two codes that decode to one
    value are one candidate.
    """
    target = groups / scale[:, None]
    # Mixed rates carry a sorted alphabet per column.
    values = (target.flatten() if emit.ndim == 1 else
              target.reshape(-1, emit.shape[0]).t().contiguous())
    hi = torch.searchsorted(emit, values).clamp_max_(emit.shape[-1] - 1)
    lower = emit.gather(-1, (hi - 1).clamp_min_(0))
    upper = emit.gather(-1, hi)
    nearest = torch.where((values - lower).abs() <= (upper - values).abs(), lower, upper)
    nearest = nearest.t().reshape_as(groups)
    return ((groups - nearest * scale[:, None]) ** 2).sum(dim=1)


class _FiniteCheck(NamedTuple):
    checks: list[tuple[torch.Tensor, str]]


def _run_finite_checks(reqs):
    flags, errors = zip(*(pair for r in reqs for pair in r.checks))
    for valid, message in zip(torch.stack(flags).tolist(), errors):
        if not valid:
            raise GrammarError(message)
    return [None] * len(reqs)


def _tcq_codes(forest, completion, device):
    depth = forest.cap - forest.rate
    level = depth if completion is None else min(completion, depth)
    blocks = _anchor_block_table(forest, device)
    return level, blocks[:, :: 1 << (depth - level)]


def _tcq_alphabet(grid, forests, rates, completion, device, *, mx):
    """Use the same completion stride as traceback, with each column's own rate."""
    vectors = grid_vector_table(grid, "cpu")
    values = {}
    peaks = {}
    for rate in sorted(set(rates)):
        _, codes = _tcq_codes(forests[rate], completion, "cpu")
        points = vectors[codes].float()
        peaks[rate] = float(points.abs().max())
        if peaks[rate] <= 0:
            raise GrammarError(f"TCQ rate {rate} has no positive reach")
        if mx:
            values[rate] = points.unique()
    if len(set(peaks.values())) == 1:
        if not mx:
            return None, peaks[rates[0]]
        first = values[rates[0]]
        if all(torch.equal(first, v) for v in values.values()):
            return first.to(device, non_blocking=True), peaks[rates[0]]
    reach = torch.tensor([peaks[r] for r in rates], dtype=torch.float32, device=device)
    if not mx:
        return None, reach
    # Extend short search rows with copies of their last value.
    width = max(map(len, values.values()))
    padded = {r: torch.cat((v, v[-1:].expand(width - len(v)))) for r, v in values.items()}
    return torch.stack([padded[r] for r in rates]).to(device), reach


def _mx_alphabet(grid, window_bits, window_sigma, window_seed, group, device, window_source):
    # The MX window models the whole scale group.
    opts = dict(sigma=window_sigma, seed=window_seed, half=group, window_source=window_source)
    codes = window_table(grid, window_bits, device="cpu", **opts)
    emit = grid_vector_table(grid, "cpu")[codes.long()].float().unique()
    return emit.to(device, non_blocking=True), float(emit.abs().max()), window_table_reach(
        grid, window_bits, **opts)


def _pack_scales_mx(
    weights: torch.Tensor, group: int, emit: torch.Tensor, reach: float | torch.Tensor | None = None,
) -> "tuple[torch.Tensor, torch.Tensor]":
    """The MX plane's initial words: one E8M0 per block (tessera#443).

    A block's scale is a bare power of two, so there is no mantissa to land
    on and only one question per block: which binade.  The candidates are the
    two the block's amax and the body's reach leave open -- ``E_hi =
    ceil(log2(amax / reach))``, the lowest binade at which the loudest weight
    is still inside what the body can emit, and ``E_hi - 1``, which codes
    everything else one binade finer and clips the loudest weight by at most
    2x.  Which is better is a property of the block's distribution and the
    grid (the S6b pack's own comment says so and takes ``floor`` anyway), so
    it is decided by measuring: round-to-nearest squared error onto the
    values the body can reconstruct, per block, and the lower one wins.  A
    rule would be a heuristic; this is the objective.

    A block whose weights are all zero has no amax to place and takes byte
    0x00 (``2^-127``): every code then decodes to at most ``448 * 2^-127``
    in magnitude, finite and below fp32's normal range.  The block does not
    reconstruct to exactly zero under a window body, because the trellis's
    shared history can leave nonzero codes where the target was zero, and the
    floor word is what makes those codes negligible rather than a rule that
    pretends they are absent.  Not 0xFF, which is E8M0's NaN and is refused
    everywhere.  Nonfinite weights are
    refused by the caller before this runs: an E8M0 word has no way to say
    "this block held a NaN", and neither has an E4M3 tile.

    For mixed TCQ rates each column uses its own reachable alphabet.
    The largest required column scale sets the block's upper candidate.

    Returns ``(base_byte [G] uint8, effective [G] fp32)``.
    """
    if weights.ndim != 2:
        raise GrammarError(f"expected a 2-D weight, got shape {tuple(weights.shape)}")
    rows, cols = weights.shape
    require_scale_groups(cols, group)
    groups = weights.float().reshape(rows, -1, group).reshape(-1, group)
    if reach is None:
        reach = float(emit.abs().max())
    if isinstance(reach, torch.Tensor):
        required = (weights.float().abs() / reach).reshape(-1, group).amax(dim=1)
        nonzero = required > 0
    else:
        amax = groups.abs().amax(dim=1)
        required = amax.clamp_min(1e-30) / reach
        nonzero = amax > 0
    e_hi = torch.ceil(torch.log2(required)).clamp(-127.0, 127.0)
    e_lo = (e_hi - 1.0).clamp(-127.0, 127.0)
    cost_hi = _rtn_sse(groups, _mx_po2_field(e_hi), emit)
    cost_lo = _rtn_sse(groups, _mx_po2_field(e_lo), emit)
    exponent = torch.where(cost_lo < cost_hi, e_lo, e_hi)
    exponent = torch.where(nonzero, exponent, torch.full_like(exponent, -127.0))
    base_byte = (exponent + 127.0).to(torch.uint8)
    return base_byte, _mx_po2_field(exponent)


def _refit_scales_mx(
    work: torch.Tensor,
    units: torch.Tensor,
    group: int,
    base_byte: torch.Tensor,
    effective: torch.Tensor,
    metric: "torch.Tensor | None" = None,
) -> "tuple[torch.Tensor, torch.Tensor]":
    """One least-squares step on the MX plane, landed on E8M0 words.

    With the codes fixed a block's error is ``A s^2 - 2 B s + C`` in its
    scale, ``A = <u, u>`` and ``B = <w, u>`` over the block's unscaled grid
    values ``u``.  The wire holds a power of two, and a convex parabola's
    minimum over the powers of two is one of the two bracketing ``B / A``, so
    both are costed exactly and the block keeps the word it had unless one of
    them is strictly lower: no block ends worse than it began and the *step*
    is monotone in squared error.  The same hold the CHANNEL and S6b refits
    carry: a block with ``A <= 0`` or ``B <= 0`` has no positive minimiser and
    keeps its word.

    ``metric`` is ``None`` (the plain squared error) or a 1-D ``[cols]``
    per-input-column weight, under which ``A`` and ``B`` are the weighted
    sums.  A 2-D metric couples the blocks of a row and is refused by
    ``encode_unit`` before this runs: the coupled po2 search is not written,
    and a flag that ran the separable solve under a coupled metric would name
    an arm that did something else.

    Blocks are cut per output row, as the pack cut them, from the same
    ``grammar.require_scale_groups``.
    """
    if work.ndim != 2 or units.ndim != 2:
        raise GrammarError(
            f"expected 2-D work and units, got {tuple(work.shape)} and {tuple(units.shape)}"
        )
    rows, cols = work.shape
    require_scale_groups(cols, group)
    W = work.float()
    U = units.float()
    if metric is None:
        weighted = U
    else:
        from .scale_channel import check_refit_metric

        check_refit_metric(metric, cols)
        if metric.ndim != 1:
            raise GrammarError(
                "the MX plane's refit is written for a 1-D per-column metric; a "
                f"{tuple(metric.shape)} metric couples the blocks and has no po2 "
                "search here"
            )
        weighted = U * metric.to(W.dtype).to(W.device).reshape(1, -1)
    A = (weighted * U).reshape(rows, -1, group).sum(dim=2).reshape(-1)
    B = (weighted * W).reshape(rows, -1, group).sum(dim=2).reshape(-1)
    valid = (A > 0) & (B > 0)
    star = torch.where(valid, B / torch.where(valid, A, 1.0), effective)
    e_lo = torch.floor(torch.log2(star.clamp_min(1e-38))).clamp(-127.0, 127.0)
    e_hi = (e_lo + 1.0).clamp(-127.0, 127.0)
    old_e = base_byte.to(torch.float32) - 127.0

    def cost(exponent):
        s = _mx_po2_field(exponent)
        return A * s * s - 2.0 * B * s

    best_e, best_cost = old_e, cost(old_e)
    for candidate in (e_lo, e_hi):
        c = cost(candidate)
        better = valid & (c < best_cost)
        best_e = torch.where(better, candidate, best_e)
        best_cost = torch.where(better, c, best_cost)
    return (best_e + 127.0).to(torch.uint8), _mx_po2_field(best_e)


@dataclass(frozen=True, eq=False)
class _LutFit:
    """One unit's LUT table fit request, yielded to ``_drive_in_step`` when batched."""

    targets: torch.Tensor
    weights: torch.Tensor
    global_scale: "float | None"
    entries: int
    swaps: int = 32
    exact: bool = False


def _run_lut_fits(reqs: "list[_LutFit]") -> "list[tuple[torch.Tensor, torch.Tensor, float]]":
    """Solve one or more ``_LutFit`` requests through one shared implementation.

    ``_fit_lut`` calls this with ``count == 1``.  When ``count > 1`` units
    share one device and ``entries`` (non-exact, non-empty), any deferred
    initial ``global_scale`` exponents are read in one batched sync, per-unit
    bracket stats are read in one batched sync, admitted same-``n``
    eliminations run in one batched Triton launch, and admitted swap passes
    run across active units in one CUDA C++ wave per position.
    """
    count = len(reqs)
    if count == 0:
        return []
    # Split heterogeneous batches before stacking any per-unit device scalars
    # (including deferred global scales on mixed devices).
    if count > 1 and (
        any(r.exact or r.targets.numel() == 0 for r in reqs)
        or len({r.entries for r in reqs}) != 1
        or len({r.targets.device for r in reqs}) != 1
    ):
        return [_run_lut_fits([r])[0] for r in reqs]

    device = reqs[0].targets.device
    entries = reqs[0].entries
    with torch.no_grad():
        missing_gs = [i for i, r in enumerate(reqs) if r.global_scale is None]
        gs_list: list[float] = [r.global_scale for r in reqs]  # type: ignore[misc]
        if missing_gs:
            if len(missing_gs) == 1:
                idx = missing_gs[0]
                t = reqs[idx].targets
                gs_list[idx] = float(2.0 ** (torch.floor(torch.log2(t.max())).item() - 6.0))
            else:
                exps = torch.stack([
                    torch.floor(torch.log2(reqs[i].targets.max())) for i in missing_gs
                ]).tolist()
                for idx, exp in zip(missing_gs, exps):
                    gs_list[idx] = float(2.0 ** (exp - 6.0))

    if count == 1 and reqs[0].exact:
        r0, gs0 = reqs[0], gs_list[0]
        tb, tv = _fit_lut_exact(r0.targets, r0.weights, gs0, r0.entries)
        return [(tb, tv, gs0)]

    FIRST = E4M3_NORMAL_BYTES[0]
    base_grid = e4m3_positive_values(device)
    if count == 1 and reqs[0].targets.numel() == 0:
        gv0 = base_grid * gs_list[0]
        return [(
            torch.arange(FIRST, FIRST + entries, dtype=torch.uint8, device=device),
            gv0[:entries],
            gs_list[0],
        )]

    normal_min = torch.finfo(base_grid.dtype).tiny
    grid_list = [base_grid * gs for gs in gs_list]

    # The live targets' range, the grid values below and up to it, and whether
    # the fused elimination may take the fit, read from the device together.
    # It may when every live target and weight is finite and no live target
    # is farther from zero than the grid's top value: then a target's
    # distance to an entry is under 2^16 times any entry, far inside the 2^19
    # at which float32 could round its distances to two adjacent E4M3
    # entries equal, so ``argmin |s - t|`` is monotone in ``s``.
    lives = [r.weights > 0 for r in reqs]
    stats_rows = []
    for r, live, gv in zip(reqs, lives, grid_list):
        lo = torch.where(live, r.targets, float("inf")).amin()
        hi = torch.where(live, r.targets, float("-inf")).amax()
        stats_rows.append(torch.stack([
            live.sum(), (gv < lo).sum(), (gv <= hi).sum(),
            ((~live | (r.targets.isfinite() & r.weights.isfinite())).all()
             & gv.isfinite().all()
             & (gv[0] >= normal_min)
             & (gv[1:] > gv[:-1]).all()
             & (hi <= gv[-1]) & (lo >= -gv[-1])).long(),
        ]))
    all_stats = (
        [stats_rows[0].tolist()] if count == 1 else torch.stack(stats_rows).tolist()
    )

    results: list = [None] * count
    prepared: list[tuple] = []
    for i, (r, live, gv, gs, (live_count, below, upto, ordered)) in enumerate(
        zip(reqs, lives, grid_list, gs_list, all_stats)
    ):
        if not live_count:
            # Nothing to fit: a unit of all-zero halves.  Any table decodes it.
            results[i] = (
                torch.arange(FIRST, FIRST + entries, dtype=torch.uint8, device=device),
                gv[:entries],
                gs,
            )
            continue
        # ``targets[live]``, in order, without the device read a boolean index makes.
        if live_count == r.targets.numel():
            s, w = r.targets, r.weights
        else:
            slot = torch.where(live, live.cumsum(0) - 1, live_count)
            s = r.targets.new_empty(live_count + 1).scatter_(0, slot, r.targets)[:live_count]
            w = r.weights.new_empty(live_count + 1).scatter_(0, slot, r.weights)[:live_count]
        # The grid values bracketing [lo, hi], one step wider each side, and never
        # fewer than ``entries`` candidates: a unit whose targets span less than
        # two octaves has fewer in-range E4M3 values than the table holds.
        first = max(below - 1, 0)
        last = min(upto + 1, gv.numel())
        while last - first < entries:
            if first > 0:
                first -= 1
            if last - first < entries and last < gv.numel():
                last += 1
        # Grid index -> byte: entry ``i`` of ``e4m3_positive_values`` is byte
        # ``i + FIRST``; the swap loop below inverts it the same way.
        candidate_bytes = torch.arange(first + FIRST, last + FIRST, dtype=torch.long, device=device)
        table = gv[first:last]
        prepared.append((i, s, w, table, candidate_bytes, gv, first, last, r.swaps, gs, bool(ordered)))

    if not prepared:
        return results

    kept_list: list = [None] * len(prepared)
    if len(prepared) == 1 or _lut_eliminate is not _LUT_ELIMINATE_DEFAULT or not device.type == "cuda":
        for p, item in enumerate(prepared):
            _, s, w, table, _, _, _, _, _, _, ordered = item
            kept_list[p] = _lut_eliminate(s, w, table, entries, ordered)
    else:
        from .lut_fused import eliminate_fused_batched, lut_eliminate_refusal

        elim_fused_pos: list[int] = []
        elim_ref_pos: list[int] = []
        for p, item in enumerate(prepared):
            _, s, w, table, _, _, _, _, _, _, ordered = item
            if ordered and lut_eliminate_refusal(s, w, table, entries) is None:
                elim_fused_pos.append(p)
            else:
                elim_ref_pos.append(p)
        if elim_fused_pos:
            kept_batch = eliminate_fused_batched(
                [prepared[p][1] for p in elim_fused_pos],
                [prepared[p][2] for p in elim_fused_pos],
                [prepared[p][3] for p in elim_fused_pos],
                entries,
            )
            for p, kept in zip(elim_fused_pos, kept_batch):
                kept_list[p] = kept
        for p in elim_ref_pos:
            _, s, w, table, *_ = prepared[p]
            kept_list[p] = _lut_eliminate_reference(s, w, table, entries)

    post_elim: list[tuple] = []
    for p, item in enumerate(prepared):
        i, s, w, table, cb, gv, first, last, swaps, gs, _ = item
        kept = kept_list[p]
        post_elim.append((i, s, w, table[kept], cb[kept], gv, first, last, swaps, gs))

    swapped: list = [None] * len(post_elim)
    if len(post_elim) == 1 or _lut_swap_passes is not _LUT_SWAP_PASSES_DEFAULT or not device.type == "cuda":
        for p, item in enumerate(post_elim):
            _, s, w, tab_k, cb_k, gv, first, last, swaps, _ = item
            swapped[p] = _lut_swap_passes(s, w, tab_k, cb_k, gv, first, last, swaps)
    else:
        from .lut_fused import lut_swap_refusal, swap_passes_fused_batched

        use_fused_swaps = _lut_cost is _LUT_COST_REFERENCE and _lut_fused_wanted()
        swap_fused_pos: list[int] = []
        swap_ref_pos: list[int] = []
        for p, item in enumerate(post_elim):
            _, s, w, tab_k, cb_k, gv, first, last, swaps, _ = item
            if swaps > 0 and use_fused_swaps and lut_swap_refusal(s, w, tab_k, gv) is None:
                swap_fused_pos.append(p)
            else:
                swap_ref_pos.append(p)
        if swap_fused_pos:
            fused_items = [
                (
                    post_elim[p][1], post_elim[p][2], post_elim[p][3], post_elim[p][4],
                    post_elim[p][5], post_elim[p][6], post_elim[p][7], post_elim[p][8],
                )
                for p in swap_fused_pos
            ]
            fused_out = swap_passes_fused_batched(fused_items)
            for p, ans in zip(swap_fused_pos, fused_out):
                if ans is not None:
                    swapped[p] = ans
                else:
                    swap_ref_pos.append(p)
        for p in swap_ref_pos:
            _, s, w, tab_k, cb_k, gv, first, last, swaps, _ = post_elim[p]
            swapped[p] = _lut_swap_passes_reference(s, w, tab_k, cb_k, gv, first, last, swaps)

    for p, (tab_f, cb_f) in enumerate(swapped):
        i = post_elim[p][0]
        gs = post_elim[p][9]
        order = torch.argsort(cb_f)
        results[i] = (cb_f[order].to(torch.uint8), tab_f[order], gs)
    return results


def _pack_scales_lut_steps(
    weights: torch.Tensor, half: int, peak: float = 6.0, headroom: float = 1.0,
    entries: int = LUT_ENTRIES,
):
    flat = weights.reshape(-1)
    halves = flat.reshape(-1, half)
    amax_half = halves.abs().amax(dim=1).clamp_min(1e-30)
    target = amax_half / (peak * headroom)
    energy = ((halves / target[:, None]) ** 2).sum(dim=1)
    table_bytes, table, global_scale = yield _LutFit(target, energy, None, entries)
    index = _nearest(target, table)
    return table_bytes, index.to(torch.uint8), table[index], global_scale


def _pack_scales_lut(
    weights: torch.Tensor, half: int, peak: float = 6.0, headroom: float = 1.0,
    entries: int = LUT_ENTRIES,
):
    """The LUT plane's starting point: amax targets, energy weights.

    Returns ``(table_bytes[entries], index[halves] uint8, effective[halves],
    global_scale)``.  The global is a power of two placing the largest target
    in E4M3's seventh binade from the top, so the table has headroom above
    (the least-squares refit can raise a scale past its amax) and seventeen
    binades below.  Weighting each half by the energy of its normalised
    weights approximates the ``<u, u>`` the refit will use once codes exist.

    The global is ``2**(floor(log2(amax / (peak * headroom))) - 6)`` and the
    refits never move it, so it is writable exactly when that exponent fits
    the ratio codec's varint (``canonical.fits_uint``, 64 bits: exponents
    down to -63), i.e. while ``amax >= peak * headroom * 2**-57``.  On E2M1
    (peak 6) that is ``amax >= 4.2e-17`` and on E4M3 (peak 448)
    ``3.1e-15`` -- a dead tensor -- but on the BF16 grid (peak 2**128) it is
    ``amax >= 2**71``, so a LUT plane there is refused by the manifest on any
    weight; BF16 ships the CHANNEL plane, whose global is the median row
    scale's binade and carries no grid peak.  Measured: E2M1 at amax 2**-50
    writes and at 2**-55 is refused; BF16 with ``scale_plane=LUT`` is refused
    at 2**-132 on ``randn`` weights.
    """
    gen = _pack_scales_lut_steps(weights, half, peak=peak, headroom=headroom, entries=entries)
    req = next(gen)
    try:
        gen.send(_run_lut_fits([req])[0])
    except StopIteration as stop:
        return stop.value
    raise AssertionError("_pack_scales_lut_steps yielded more than once")


#: Opt-in sink for the metric refit's own arithmetic (``refit_diagnostics``).
#: ``None`` -- the state every encode runs in -- means the refit records
#: nothing and costs nothing extra.
_REFIT_DIAG: "list | None" = None

#: Opt-in landing mode for the LUT plane's metric refit (``lut_landing``).
#: ``"table"`` -- the state every encode runs in -- is the wire.
_LUT_LANDING: str = "table"
_LUT_LANDING_SINK: "dict | None" = None

#: What a LUT refit is allowed to land its per-block optimum on.
#:
#: ``"table"``  the wire: sixteen E4M3 entries chosen by ``_fit_lut``, each
#:              block assigned nearest-in-linear.  Four bits per block.
#: ``"grid"``   every in-range E4M3 value, nearest-in-linear.  Eight bits per
#:              block, which the LUT plane's index does not have.
#: ``"none"``   the continuous per-block optimum itself.  Not a plane at all.
#:
#: Only ``LUT_LANDING_WIRE`` is a wire.  The other two are ceiling reads for
#: issue #50 and are refused everywhere they could be mistaken for an encoder
#: setting -- including in a promotion's evidence (issue #85).
LUT_LANDING_MODES = ("table", "grid", "none")

#: The one mode of :data:`LUT_LANDING_MODES` that is a wire.  Named rather than
#: taken as "the first entry": a downstream gate has to say *which* landing a
#: number was taken under (``tessera.control.assert_plane_promotion``, issue
#: #85), and a rule spelled as a position in a tuple is a rule that moves when
#: the tuple is reordered.  One rule, one home -- this is the home.
LUT_LANDING_WIRE = "table"


@contextmanager
def lut_landing(mode: str = "table"):
    """Measurement-only: what the LUT refit's block scales are allowed to land on.

    Issue #50 asks how much of the metric refit's step the sixteen-entry table
    gives back, and the only honest way to bound that is to run the encode with
    the landing removed and read the same geomean.  ``"none"`` does exactly
    that -- every block keeps the continuous optimum the refit computed -- so
    the number it produces is **the most any table fit could return**, not a
    number a table fit reaches.  ``"grid"`` sits between: it removes the
    sixteen-entry budget but keeps the E4M3 values the wire can name, so the
    pair separates "the table is too small" from "the grid is too coarse".

    **The unit that comes back is not serialisable in either non-default mode.**
    Its ``scale_lut`` and ``scale_refine`` are the plane it started the last
    refit with, and its effective scales are not on that table -- so
    ``materialize_stock``/``stock_dequant`` decode *a different weight* from
    the one measured.  That is why this yields a sink: the encode writes the
    reconstruction it actually built into ``sink["work_reconstruction"]``, and
    a caller that scores anything else is scoring bytes the run never held.
    The sink is filled in ``"table"`` mode too, so a control arm can prove the
    two agree before any ceiling arm is believed.

    Debug-only: floats out, no byte in.  With the context inactive the encode
    is byte for byte what it was and pays nothing --
    ``experiments/gs_refit_byte_baseline.py`` is the proof.
    """
    if mode not in LUT_LANDING_MODES:
        raise GrammarError(
            f"unknown LUT landing mode {mode!r}; one of {list(LUT_LANDING_MODES)}"
        )
    global _LUT_LANDING, _LUT_LANDING_SINK
    outer, outer_sink = _LUT_LANDING, _LUT_LANDING_SINK
    sink: dict = {}
    _LUT_LANDING, _LUT_LANDING_SINK = mode, sink
    try:
        yield sink
    finally:
        _LUT_LANDING, _LUT_LANDING_SINK = outer, outer_sink


@contextmanager
def refit_diagnostics():
    """Collect one record per metric-aware LUT refit call, for a measurement.

    A refit's *landed* error is the number an encode acts on, and it is
    the sum of two different things: how good a point the step reaches, and
    how much of that the sixteen-entry table and its nearest-in-linear landing
    give back.  A screen that moves and a screen that does not are the same
    landed number until those are separated, so this yields the list the refit
    appends to.  With ``coupled_landing`` on, the plane the encode acts on is
    the record's ``coupled`` instead, and ``landed`` stays the separable
    landing so the two remain readable side by side (issue #50).  Debug-only:
    floats out, no byte in.  For a 1-D metric the
    recorded costs are the separable parabola ``sum A c^2 - 2 B c``, which
    equals the true weighted error only up to a constant -- so compare records
    within one call, never a 1-D call's numbers against a full-H call's.
    """
    global _REFIT_DIAG
    outer, _REFIT_DIAG = _REFIT_DIAG, []
    try:
        yield _REFIT_DIAG
    finally:
        _REFIT_DIAG = outer


def _parabola_change(A, B, C, C0, weight=None):
    """The float64 change of ``sum weight (A C^2 - 2 B C)`` from ``C0`` to ``C``.

    Each block adds ``(C - C0) (A (C + C0) - 2 B)``, so the shared constant
    ``-sum B^2 / A`` never enters and a kept block adds zero (tessera#3149).
    """
    C, C0 = C.double(), C0.double()
    q = (C - C0) * (A.double() * (C + C0) - 2.0 * B.double())
    return _fixed_sum(q if weight is None else q * weight.double())


def _metric_cost(G, E, weight=None):
    """``sum weight G E`` for ``G = E @ H`` in float64: the one sum the refit and
    ``_coupled_landing`` compare.  ``E @ H`` keeps the BLAS library's order."""
    q = (G * E).double()
    return _fixed_sum(q if weight is None else q * weight.double())


def _refit_scales_lut_metric_steps(
    work: torch.Tensor,
    units: torch.Tensor,
    half: int,
    table_bytes: torch.Tensor,
    index: torch.Tensor,
    effective: torch.Tensor,
    global_scale: float,
    metric: torch.Tensor,
    gauss_seidel: bool = False,
    exact_fit: bool = False,
    coupled_landing: bool = False,
    row_weight: "torch.Tensor | None" = None,
):
    """The LUT plane's refit under an input metric -- JSO's knob, solved with H.

    ``row_weight`` is the source-basis row weighting ``sv^2`` when segment-2a
    diagonals are present (tessera#231): the objective the export prices is
    ``sum_r sv_r^2 E_r H' E_r^T``, and while every per-row quantity below --
    targets, steps, line searches, landing argmins -- cancels a positive
    per-row factor exactly, the sixteen-entry table is SHARED across rows, so
    its fit weights and every cross-row cost comparison must carry it or the
    plane is chosen for the balanced coordinates instead of the objective.
    With output Fisher weights, this argument carries the bounded factor
    times ``sv_r^2`` when present. It is ``None`` without either factor.

    ``_refit_scales_lut`` minimises the plain squared error, for which a
    16-block's scale is ``<w, u> / <u, u>`` over its own sixteen columns and
    nothing else.  Under a metric the blocks stop being independent, and this
    is the same least-squares step taken in the metric's geometry.

    **The closed form.**  Row ``r`` reconstructs as ``w_hat_r = sum_b s_rb
    u_rb``, where ``u_rb`` is the row's unscaled grid values on block ``b`` and
    zero elsewhere.  The proxy loss is ``L = sum_r (w_r - w_hat_r) H (w_r -
    w_hat_r)^T`` -- H couples input features, so *columns* interact and *rows*
    do not, which is why every step below is exact per row.  Differentiating in
    one block's scale with the others held:

        dL/ds_rb = -2 (w_r - w_hat_r) H u_rb^T
        s*_rb    = (r_rb H u_rb^T) / (u_rb H u_rb^T),
                   r_rb = w_r - sum_{b' != b} s_rb' u_rb'

    which is the projection of the block's residual onto its own codes in the
    H inner product.  Written incrementally -- the form actually computed --
    with ``G = (W - S*U) H`` the current gradient field and ``A_rb = u_rb H
    u_rb^T`` the block's curvature:

        s*_rb = s_rb + (G_rb . u_rb) / A_rb

    ``A`` needs only H's **diagonal 16x16 blocks**; the off-diagonal coupling
    enters through ``G``.  At ``H = I`` the cross terms vanish because blocks
    have disjoint support, ``A = <u, u>``, ``G . u = <w, u> - s <u, u>``, and
    the form collapses to ``<w, u> / <u, u>`` -- the plain refit, exactly.  A
    1-D metric (the diagonal ``h^alpha`` objective) is separable the same way
    and is computed directly.

    **This is JSO's question with H in place of the grid search.**  Joint scale
    optimisation asks which per-block scale minimises an activation-weighted
    error and answers it by trying a small ladder of levels; here the answer is
    the stationary point of that same error, in closed form, with no ladder and
    no level to choose.

    **Three things are approximate, and the guard is where they are paid for.**
    (a) Every block moves at once, so the vector step is Jacobi, not the joint
    minimiser -- corrected by an exact per-row step length ``t*`` along the
    direction, which is the true minimiser on that line and is identically 1
    when the metric is separable.  ``gauss_seidel`` replaces that Jacobi step
    with one sequential sweep: block ``b`` is solved against a residual that
    already carries blocks ``0..b-1``, which is the textbook fix for exactly
    this and is what issue #35 asks to be measured.  It is **encoder-side and
    opt-in**: no byte of the wire's grammar moves, the same decoder reads the
    result, and with the flag off this function computes what it always
    computed.  It is offered through ``export.ActivationSource`` as
    ``refit_gauss_seidel`` (tessera#103) -- the field and the guard's entry
    for it arrived in the same change, so no checkpoint config can record a
    sweep the merge guard has no field to compare.
    (b) ``_fit_lut`` chooses the sixteen table
    entries under the separable second-order model ``sum_b A_b (c_b - s*_b)^2``,
    i.e. the expansion around the current plane with cross-block terms dropped.
    (c) Assignment is nearest-in-linear to ``s*``, the exact per-block optimum
    given the others -- given the others *at the continuous target*, which is
    not where the others land.  The accept test is where the cross terms come
    back: the candidate planes are scored on the **full quadratic**, and the
    plane the unit already has is one of the candidates, so the *step* is
    monotone in the metric's own error.  The *alternation* with the trellis is
    not: the Viterbi's branch metric never sees ``metric``, so under an
    H-weighted refit the two halves descend different errors by construction.
    ``ldl`` and ``trellis_weighting="none"`` separate them further, exactly as
    in ``_refit_scales``.

    **Which of (b) and (c) costs anything was measured, not argued** (issue
    #50, `docs/measurements/tessera-lut-landing-oracle-2026-09-03.md`).  On
    six Qwen3-0.6B units at the E2M1x2 cap wire, 24 Gauss-Seidel passes: the
    ``new-table`` candidate won 4 (q_proj's first pass and three passes of
    L2.down_proj, the unit whose plane starts furthest from its optimum) and
    the table the unit already had was re-assigned on the other 20; an exact
    coordinate step over the sixteen entries with every cross-block term
    kept, started from the coupled assignment, moved 0 entries on every pass
    of five of the six units, and on L2.down_proj 6-19 entries a pass worth
    0.9% of that unit's error after re-assignment had taken its out-space
    error from 0.02383 to 0.01002 (the cited receipt, section 2).
    (b) is separable and it is not where the loss is.  (c) is: a block landed
    nearest to ``s*_b`` is not at its conditional minimiser once its
    neighbours have landed somewhere else.
    ``coupled_landing`` fixes exactly that, and nothing else: starting from
    the plane the accept test chose, each block is re-assigned to the table
    entry minimising the full quadratic given every other block where it now
    stands, with the gradient field carried block to block as the
    Gauss-Seidel step carries it (``_coupled_landing``).  Every move lowers
    the quadratic by an exactly known amount, so the result is a fourth
    candidate that can only be at or below the third, and the guard is
    unchanged.  Under a 1-D metric the blocks are independent and nearest-in-
    linear IS the conditional minimiser, so there is nothing for the sweep to
    do -- the oracle's replay of the diagonal control found one fp32 tie in
    3.67 million block-passes -- and ``encode_unit`` refuses the flag
    there rather than name an arm that did nothing.  Encoder-side and
    opt-in like ``gauss_seidel``: the wire, the decoder and the profile id do
    not move, and an exporter cannot set it.

    Landing is unchanged and needs no rounding rule of its own: the table holds
    exact E4M3 bytes, and nearest-in-linear to ``s*`` is the exact minimiser
    among them (``_nearest``).  ``land_at_least``'s round-up exists for a
    *floor*, which is a CHANNEL-plane mechanism; there is no floor here.
    """
    rows, cols = work.shape
    if cols % half:
        raise GrammarError(
            f"a metric-aware LUT refit needs each {half}-weight scale block to lie "
            f"within one row, and {cols} input features is not a multiple of {half}"
        )
    nb = cols // half
    W = work.float()
    U = units.float()
    S = effective.reshape(rows, nb)
    Ub = U.reshape(rows, nb, half)

    from .scale_channel import check_refit_metric

    check_refit_metric(metric, cols)
    rw = None
    if row_weight is not None:
        if row_weight.numel() != rows:
            raise GrammarError(
                f"a row weight holds one factor per output row: "
                f"{row_weight.numel()} for {rows} rows"
            )
        rw = row_weight.to(W.dtype).to(W.device).reshape(rows, 1)
    if metric.ndim == 1:
        h = metric.to(W.dtype).to(W.device).reshape(1, nb, half)
        A = (Ub * Ub * h).sum(dim=2)
        B = (W.reshape(rows, nb, half) * Ub * h).sum(dim=2)
        target = torch.where(A > 0, B / torch.where(A > 0, A, 1.0), S)

        def change(C: torch.Tensor, C0: torch.Tensor) -> torch.Tensor:
            return _parabola_change(A, B, C, C0, rw)

        def cost(C: torch.Tensor) -> torch.Tensor:
            return change(C, torch.zeros_like(C))
    else:
        H = metric.to(W.dtype).to(W.device)
        Hd = torch.diagonal(H.reshape(nb, half, nb, half), dim1=0, dim2=2).permute(2, 0, 1)
        A = torch.einsum("rbi,bij,rbj->rb", Ub, Hd, Ub)
        E = W - S.repeat_interleave(half, dim=1) * U
        G = E @ H
        if gauss_seidel:
            # One in-place sweep in the natural block order.  Each block's
            # coordinate step is the exact minimiser GIVEN the blocks already
            # moved, so ``G`` has to carry those moves: block ``b``'s update
            # changes ``E`` only on its own sixteen columns, and the gradient
            # field it feeds forward is that change through H's rows for those
            # columns.  Total work is one ``E @ H``'s worth of flops, split
            # into ``nb`` panels.
            live = G.clone()
            step = torch.zeros_like(S)
            for b in range(nb):
                lo, hi = b * half, (b + 1) * half
                Ubb = Ub[:, b, :]
                d = (live[:, lo:hi] * Ubb).sum(dim=1).div(torch.where(A[:, b] > 0, A[:, b], 1.0))
                d = torch.where(A[:, b] > 0, d, torch.zeros_like(d))
                step[:, b] = d
                live = live - (d.unsqueeze(1) * Ubb) @ H[lo:hi, :]
            del live
        else:
            step = ((G.reshape(rows, nb, half) * Ub).sum(dim=2)).div(torch.where(A > 0, A, 1.0))
            step = torch.where(A > 0, step, torch.zeros_like(step))
        # The exact step length along that direction, per row -- rows are
        # independent under H, so each has its own line minimiser and the
        # pre-landing candidate can never raise the loss.  ``G`` here is the
        # gradient field at ``S``, before any sweep, which is what makes ``t``
        # the minimiser of the true line through ``S`` in direction ``D`` under
        # either optimiser; a Gauss-Seidel direction already satisfies ``t=1``
        # descent, and the line search can only improve on it.
        D = step.repeat_interleave(half, dim=1) * U
        num = (G * D).sum(dim=1)
        den = ((D @ H) * D).sum(dim=1)
        t = torch.where(den > 0, num / torch.where(den > 0, den, 1.0), torch.zeros_like(num))
        target = S + t.clamp_min(0.0).unsqueeze(1) * step

        def cost(C: torch.Tensor) -> torch.Tensor:
            Ec = W - C.repeat_interleave(half, dim=1) * U
            return _metric_cost(Ec @ H, Ec, rw)

        def change(C: torch.Tensor, C0: torch.Tensor) -> torch.Tensor:
            return cost(C) - cost(C0)

    diagnostic = _REFIT_DIAG
    if diagnostic is not None:
        from .fixture_build import building
        # The first exported unit computes its identity with internal fixture
        # encodes. Those are not refits of the unit being measured.
        if building():
            diagnostic = None
    stepped = target if diagnostic is None else target.clone()
    valid = (A > 0) & (target > 0)
    target = torch.where(valid, target, S)
    weights = torch.where(valid, A, torch.zeros_like(A))
    if rw is not None:
        # The shared-table fit's weights carry the row factors; the per-row
        # revert/target logic above already cancelled them exactly.
        weights = weights * rw

    flat_t, flat_w = target.reshape(-1), weights.reshape(-1)

    # Each candidate is kept on the device only when its float64 change from
    # the incumbent is negative.  A NaN change keeps the incumbent.  ``won``
    # indexes ``labels``.
    best_bytes, best_index, best_eff = table_bytes, index.long().reshape(-1), S
    labels = ("kept", "old-table", "new-table", _LUT_LANDING)
    won = torch.zeros((), dtype=torch.long, device=S.device)

    def keep(here, code):
        take = change(here, best_eff) < 0
        return take, torch.where(take, code, won)

    if _LUT_LANDING == "table":
        old_table = _lut_values(table_bytes, global_scale)
        new_bytes, new_table, _ = yield _LutFit(
            flat_t, flat_w, global_scale, table_bytes.numel(), exact=exact_fit,
        )

        # Three candidates, scored on the full quadratic: the plane the unit
        # already has, the same table re-assigned to the new targets, and the
        # freshly fit table.  Keeping the current plane in the running is what
        # makes this monotone once the cross-block terms are charged -- under a
        # separable metric it never wins, because re-assignment lands every block
        # on its own minimiser.
        for code, cand_bytes, cand_table in ((1, table_bytes, old_table),
                                             (2, new_bytes, new_table)):
            idx = _nearest(flat_t, cand_table)
            eff = cand_table[idx].reshape(rows, nb)
            take, won = keep(eff, code)
            best_bytes = torch.where(take, cand_bytes, best_bytes)
            best_index = torch.where(take, idx, best_index)
            best_eff = torch.where(take, eff, best_eff)
    else:
        # The ceiling read (issue #50, ``lut_landing``).  One candidate against
        # the plane the unit has, scored on the same full quadratic and kept
        # under the same accept test, so the arm is monotone in exactly the
        # sense the wire arm is and the only difference between them is what
        # the block scales are allowed to be.  ``best_bytes``/``best_index``
        # are deliberately left as the plane the pass STARTED with: they no
        # longer describe ``best_eff``, and a unit built this way decodes to
        # something the run never held.  ``lut_landing``'s sink is the only
        # reconstruction a caller may score.
        if _LUT_LANDING == "grid":
            free = e4m3_positive_values(target.device) * global_scale
            cand = free[_nearest(flat_t, free)].reshape(rows, nb)
        else:
            cand = target
        take, won = keep(cand, 3)
        best_eff = torch.where(take, cand, best_eff)
    landed = best_eff
    coupled = None
    if coupled_landing and metric.ndim == 2:
        # The fourth candidate: the chosen plane with its assignment made
        # cross-block aware.  It used to be taken without a comparison, on
        # the reasoning that every move lowers the quadratic "by
        # construction" -- true in exact arithmetic, and exactly the reading
        # tessera#232's witness broke in FP32.  The sweep now rolls back a
        # sweep its own recompute rejects, and this call site holds it to
        # the SAME accept test every other candidate passes: returned only
        # when its recomputed full cost wins.  The sink records both so the
        # separable landing stays measurable next to it.  It re-assigns INTO
        # the table, so a ``lut_landing`` ceiling mode -- which removed the
        # table -- has nothing for it to assign into.
        if _LUT_LANDING != "table":
            raise GrammarError(
                f"coupled_landing re-assigns blocks into the sixteen-entry table; "
                f"lut_landing({_LUT_LANDING!r}) removed it, so the two cannot be "
                "read in one refit"
            )
        best = float(cost(best_eff))
        c_eff, c_index, c_cost, coupled = _coupled_landing(
            W, U, Ub, H, A, best_eff, best_index.reshape(rows, nb),
            _lut_values(best_bytes, global_scale), half, best, row_weight=rw)
        if c_cost < best:
            best_eff, best_index = c_eff, c_index.reshape(-1)
            labels = tuple(label + "+coupled" for label in labels)
        else:
            # The incumbent stands; the record describes the plane returned,
            # which is what the sink's one consumer scores.
            coupled = {"cost": best, "sweeps": coupled["sweeps"], "moves": 0}
    if diagnostic is not None:
        # Debug-only, floats only, appended after every decision this call
        # made.  The refit's landed error is three things added together and
        # the landed number alone cannot tell them apart:
        #
        #   before   -> stepped     the STEP.  Jacobi against Gauss-Seidel,
        #                           each with its exact per-row line search;
        #                           the only quantity issue #35 is about.
        #   stepped  -> continuous  the non-positive-target REVERT.  A block
        #                           whose optimum is a collapsed scale keeps
        #                           the one it has, which un-does part of any
        #                           step, both optimisers' alike.
        #   continuous -> landed    the LANDING.  ``_fit_lut``'s separable
        #                           model -- the one that drops every
        #                           cross-block term -- plus nearest-in-linear
        #                           assignment into sixteen table entries.
        #
        # ``reverted`` counts the blocks the middle leg held back.
        # ``gauss_seidel`` records the optimiser that RAN, not the argument
        # that was passed.  The sweep is read only on the coupled branch: under
        # a 1-D metric the blocks are separable and the separable step is taken
        # whatever the flag says.  ``encode_unit`` refuses the flag when no leg
        # of the schedule couples, so this used to be unreachable -- the
        # trailing schedule (issue #75) reaches it, because a coupled trailing
        # leg legitimately carries the flag past three separable inner passes.
        # A record that said a sweep ran there would misdescribe the refit to
        # the one consumer this dict has, a measurement.
        diagnostic.append({
            "gauss_seidel": bool(gauss_seidel) and metric.ndim != 1,
            "gauss_seidel_requested": bool(gauss_seidel),
            "metric_ndim": int(metric.ndim),
            "rows": int(rows), "blocks": int(nb),
            "before": float(cost(S)),
            "stepped": float(cost(stepped)),
            "continuous": float(cost(target)),
            "landed": float(cost(landed)),
            "landing": _LUT_LANDING,
            "reverted": int((~valid).sum()),
            "candidate": labels[int(won)],
            **({} if coupled is None else {
                "coupled": coupled["cost"], "coupled_sweeps": coupled["sweeps"],
                "coupled_moves": coupled["moves"]}),
        })
    return best_bytes, best_index.reshape(-1).to(torch.uint8), best_eff.reshape(-1)


def _coupled_landing(W, U, Ub, H, A, C, I, table, half, start_cost,
                     row_weight=None):
    """Re-assign every block to the table entry minimising the FULL quadratic
    given every other block where it now stands -- the landing (c) above with
    the cross-block terms kept.

    A block's error with the others held is a parabola in its own scale,
    ``A_b (c_b - s_b)^2 + const`` with ``s_b = c_b + (G_b . u_b) / A_b`` the
    conditional optimum read off the CURRENT gradient field ``G = (W - C U) H``.
    The table entry nearest ``s_b`` in linear distance is its exact minimiser
    over the table, and the decrease from moving there is exactly ``A_b
    ((c_b - s_b)^2 - (t - s_b)^2)``.  A move is taken only where that is
    positive, and ``G`` is pushed through H's rows for the block's sixteen
    columns so the next block sees it -- one ``E @ H`` of flops per sweep,
    split into ``nb`` panels, the same shape as the Gauss-Seidel step.  A
    block whose conditional optimum is non-positive is held where it is, the
    refit's own revert rule (``valid``): the trellis runs on ``work / scale``
    and a collapsed scale was measured to break the alternation's
    monotonicity, so the sweep re-assigns and never collapses.

    Sweeps repeat until no block moves or a whole sweep lowers the quadratic
    by less than fp32 can resolve on it (``torch.finfo(float32).eps`` times
    the cost -- a dtype constant, not a tuning).  The gradient field and the
    cost are recomputed exactly at the top of every sweep, so the stop rule
    reads a true cost and rounding in the incremental pushes cannot
    accumulate across sweeps.

    **A sweep the recomputed cost rejects is rolled back** (tessera#232).
    The per-move gains are exact in exact arithmetic, but in FP32 a sweep's
    local gains can disagree with the recomputed full quadratic on
    ill-conditioned inputs -- near-cancelling loud blocks under an H with an
    off-diagonal term one ulp from 1 raised the recomputed cost by 24 ulps
    while every local gain read positive.  The stop rule already reads the
    disagreement; what it must not do is keep the plane it just measured as
    worse, so the walk restores the last accepted sweep's ``C``/``I`` before
    breaking, ``moves`` counts accepted moves only, and the returned cost is
    the returned plane's own recomputed number -- at or below ``start_cost``
    by construction again, this time including the rounding.  Whether the
    exact quadratic would have improved is beside the point: the function's
    acceptance IS its own recompute, the float64 ``_metric_cost`` of the FP32
    ``E @ H`` products, and a candidate its own check calls worse is not
    returned.  Returns ``(C, I, cost, record)``.
    """
    rows, nb = C.shape
    C, I = C.clone(), I.clone()
    eps = torch.finfo(torch.float32).eps
    prev = start_cost
    sweeps = moves = 0
    # ``row_weight`` (tessera#231) weights the COST sums only: every per-row
    # quantity -- conditional optima, argmins, gains -- cancels a positive
    # per-row factor exactly, so the moves are the moves; what the factor
    # changes is what one sweep's total is worth against the stop rule, which
    # must be measured on the same functional the refit compares candidates on.
    rw = None if row_weight is None else row_weight.reshape(rows, 1)
    kept_C = kept_I = None
    last_moved = 0
    while True:
        E = W - C.repeat_interleave(half, dim=1) * U
        G = E @ H
        now = float(_metric_cost(G, E, rw))
        if sweeps:
            if now >= prev:
                # The last sweep's local gains disagreed with the recomputed
                # full cost: roll it back and keep the incumbent
                # (tessera#232).  ``moves`` stays the accepted count.
                C, I = kept_C, kept_I
                moves -= last_moved
                break
            if prev - now <= eps * prev:
                break
        kept_C, kept_I = C.clone(), I.clone()
        prev = now
        moved = 0
        for b in range(nb):
            lo, hi = b * half, (b + 1) * half
            Ubb = Ub[:, b, :]
            Ab = A[:, b]
            s = C[:, b] + (G[:, lo:hi] * Ubb).sum(dim=1) / torch.where(Ab > 0, Ab, 1.0)
            j = (s[:, None] - table[None, :]).abs().argmin(dim=1)
            new = table[j]
            gain = Ab * ((C[:, b] - s) ** 2 - (new - s) ** 2)
            # The refit's own revert rule, unchanged: a block whose conditional
            # optimum is non-positive keeps the scale it has (see ``valid``
            # above and the measured reason in ``_refit_scales_lut``) -- the
            # sweep may re-assign, never collapse.
            take = (Ab > 0) & (s > 0) & (gain > 0)
            if bool(take.any()):
                d = torch.where(take, new - C[:, b], torch.zeros_like(new))
                G = G - (d.unsqueeze(1) * Ubb) @ H[lo:hi, :]
                C[:, b] = torch.where(take, new, C[:, b])
                I[:, b] = torch.where(take, j, I[:, b])
                moved += int(take.sum())
        sweeps += 1
        moves += moved
        last_moved = moved
        if moved == 0:
            break
    # ``prev`` is the exact cost of the plane as it stood at the top of the
    # last completed sweep; the final plane is at or below it, so read it once
    # more so the record is the plane's own number.
    E = W - C.repeat_interleave(half, dim=1) * U
    final = float(_metric_cost(E @ H, E, rw))
    return C, I, final, {"cost": final, "sweeps": sweeps, "moves": moves}


def _refit_scales_lut_metric(
    work: torch.Tensor,
    units: torch.Tensor,
    half: int,
    table_bytes: torch.Tensor,
    index: torch.Tensor,
    effective: torch.Tensor,
    global_scale: float,
    metric: torch.Tensor,
    gauss_seidel: bool = False,
    exact_fit: bool = False,
    coupled_landing: bool = False,
    row_weight: "torch.Tensor | None" = None,
):
    gen = _refit_scales_lut_metric_steps(
        work, units, half, table_bytes, index, effective, global_scale, metric,
        gauss_seidel=gauss_seidel, exact_fit=exact_fit,
        coupled_landing=coupled_landing, row_weight=row_weight,
    )
    try:
        req = next(gen)
    except StopIteration as stop:
        return stop.value
    try:
        gen.send(_run_lut_fits([req])[0])
    except StopIteration as stop:
        return stop.value
    raise AssertionError("_refit_scales_lut_metric_steps yielded more than once")


def _refit_scales_lut_steps(
    work: torch.Tensor,
    units: torch.Tensor,
    half: int,
    table_bytes: torch.Tensor,
    index: torch.Tensor,
    effective: torch.Tensor,
    global_scale: float,
    metric: "torch.Tensor | None" = None,
    gauss_seidel: bool = False,
    exact_fit: bool = False,
    coupled_landing: bool = False,
    row_weight: "torch.Tensor | None" = None,
):
    if metric is not None:
        return (yield from _refit_scales_lut_metric_steps(
            work, units, half, table_bytes, index, effective, global_scale, metric,
            gauss_seidel=gauss_seidel, exact_fit=exact_fit,
            coupled_landing=coupled_landing, row_weight=row_weight,
        ))
    rw = None
    if row_weight is not None:
        # One factor per half, which needs every half inside one row.
        rows, cols = work.shape
        if cols % half:
            raise GrammarError(
                f"a row-weighted LUT refit needs each {half}-weight scale block to lie "
                f"within one row, and {cols} input features is not a multiple of {half}"
            )
        rw = row_weight.to(device=work.device, dtype=torch.float32).repeat_interleave(cols // half)
    W = work.float().reshape(-1, half)
    U = units.float().reshape(-1, half)
    A = (U * U).sum(dim=1)
    B = (W * U).sum(dim=1)
    # The assignment rule.  A half with ``B <= 0`` -- codes that anti-correlate
    # with its weights -- has its exact minimiser at the smallest positive
    # scale, but handing it a collapsed scale is not free: the trellis runs on
    # ``work / scale`` (a per-half normalised objective, see ``encode_unit``),
    # so the next pass would be forced to spend the column's shared path on
    # that half's enormous normalised residual.  Measured: the alternation
    # stops being monotone in true SSE.  Such a half keeps its scale.
    valid = (A > 0) & (B > 0)
    targets = torch.where(valid, B / torch.where(valid, A, 1.0), effective)
    weights = torch.where(valid, A, torch.zeros_like(A))
    if rw is not None:
        # Each half's own target cancels its row's factor; the shared table and
        # the accept test between tables do not.
        weights = weights * rw

    # The accept rule, exact.  ``_lut_cost`` is what the fit optimises -- a
    # weighted distance that equals the per-half parabola ``A c^2 - 2 B c`` up
    # to a constant only where ``valid``.  The decision between the two tables
    # is made on the parabola's change, over every half, so a re-assignment of
    # a held half under the new table is charged at its true cost and the
    # step is monotone with no hole: under the old table each valid half
    # lands on its exact minimiser and each held half on the entry it holds.
    old_table = _lut_values(table_bytes, global_scale)
    new_bytes, new_table, _ = yield _LutFit(
        targets, weights, global_scale, table_bytes.numel(), exact=exact_fit,
    )
    old_index, new_index = _nearest(targets, old_table), _nearest(targets, new_table)
    # Strict, so a NaN change keeps the old table.
    take = _parabola_change(A, B, new_table[new_index], old_table[old_index], rw) < 0
    table_bytes = torch.where(take, new_bytes, table_bytes)
    table, index = torch.where(take, new_table, old_table), torch.where(take, new_index, old_index)
    return table_bytes, index.to(torch.uint8), table[index]


def _refit_scales_lut(
    work: torch.Tensor,
    units: torch.Tensor,
    half: int,
    table_bytes: torch.Tensor,
    index: torch.Tensor,
    effective: torch.Tensor,
    global_scale: float,
    metric: "torch.Tensor | None" = None,
    gauss_seidel: bool = False,
    exact_fit: bool = False,
    coupled_landing: bool = False,
    row_weight: "torch.Tensor | None" = None,
):
    """One least-squares step on the LUT plane, monotone by construction.

    The per-half optimum ``s* = <w, u> / <u, u>`` is the same as in
    ``_refit_scales``; what differs is where it lands.  Two tables are tried:
    the one the unit has, re-assigned nearest-in-linear (which cannot cost
    more than the current assignment), and a fresh ``_fit_lut`` on the new
    targets.  The lower weighted cost wins, so a greedy fit that happens to be
    worse than the table it would replace is never taken -- without this the
    alternation with the trellis could oscillate.

    ``metric`` hands the step off to ``_refit_scales_lut_metric``, which is the
    same least squares in the metric's geometry; the plain path below keeps
    the plain closed form, and its accept test reads the exact change of the
    parabola (tessera#3149).  ``row_weight`` (``[rows]``, ``encode_unit``'s output Fisher
    weight) weights the shared table's fit and the cost between tables; each
    half's own target cancels it.  ``None`` is the unweighted refit.
    """
    gen = _refit_scales_lut_steps(
        work, units, half, table_bytes, index, effective, global_scale,
        metric=metric, gauss_seidel=gauss_seidel, exact_fit=exact_fit,
        coupled_landing=coupled_landing, row_weight=row_weight,
    )
    try:
        req = next(gen)
    except StopIteration as stop:
        return stop.value
    try:
        gen.send(_run_lut_fits([req])[0])
    except StopIteration as stop:
        return stop.value
    raise AssertionError("_refit_scales_lut_steps yielded more than once")


def _working_weight(weights, rotation, with_diagonals, diagonals):
    rotated, rotation_block = apply_rotation(weights, rotation)
    # A caller may supply a fit made on a WIDER matrix than this call sees.
    # ``sv`` is per output row and a row spans every column, so a fit made on a
    # column slice is not the fit a whole-matrix encode would make -- which
    # silently breaks the slice-equals-whole property ``compensate.py`` relies
    # on to be preprocessing rather than surgery.  Passing the whole matrix's
    # fit in is how a compensated encode stays reproducible from its target.
    # A supplied pair is FP16 words, exactly what the wire will carry:
    # ``apply_diagonals`` below refuses a wider dtype by field name, so the
    # factors this encode balances with, reports ``sse`` against and returns
    # on the unit are the bytes the writer packs (tessera#286).
    if diagonals is not None and with_diagonals:
        raise GrammarError(
            "with_diagonals=True fits its own; pass one or the other, not both"
        )
    fitted = diagonals if diagonals is not None else (
        fit_diagonals(rotated) if with_diagonals else None
    )
    work = apply_diagonals(rotated, fitted) if fitted else rotated
    return work, fitted, rotation_block


def _initial_lut_steps(work, half, peak, headroom, scale_grid, batched):
    if scale_grid == "po2":
        # A zero block has no scale target. Give it the smallest live scale.
        target = work.float().reshape(-1, half).abs().amax(1) / (peak * headroom)
        mantissa, exponent = torch.frexp(target)
        exponent -= (mantissa <= 0.75).int()
        first = torch.where(target > 0, exponent, 128).amin()
        exponent = torch.where(target > 0, exponent, torch.where(first == 128, 0, first))
        words = (exponent + 127).clamp(0, 255).to(torch.uint8)
        table, refine, global_scale = _po2_lut(words)
        return table, refine, _mx_po2_field(exponent), global_scale, words
    if batched and _LUT_LANDING == "table":
        plane = yield from _pack_scales_lut_steps(work, half, peak=peak, headroom=headroom)
    else:
        plane = _pack_scales_lut(work, half, peak=peak, headroom=headroom)
    return (*plane, None)


def _lut_binding(weight, grid, half, headroom, scale_grid, rotation, with_diagonals):
    if weight.is_inference():
        raise GrammarError("initial_lut_scales requires a weight with a version counter")
    return (*_tensor_binding(weight),
            grid, _grid_peak(grid), half, headroom, scale_grid, rotation, with_diagonals, _LUT_LANDING)


def _copy_lut(plane, stream=None):
    def copy(value):
        if not isinstance(value, torch.Tensor):
            return value
        if stream is not None:
            value.record_stream(stream)
        return value.clone()

    return tuple(map(copy, plane))


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class InitialLutScales:
    """A private starting plane for one unchanged weight. Use prepare_initial_lut_scales."""

    _binding: tuple
    __plane: tuple
    __ready: torch.cuda.Event | None

    def _consume(self, weight):
        stream = None
        if self.__ready is not None:
            stream = torch.cuda.current_stream(weight.device)
            stream.wait_event(self.__ready)
            weight.record_stream(stream)
        return _copy_lut(self.__plane, stream)


@torch.no_grad()
def prepare_initial_lut_scales(
    weights: Sequence[torch.Tensor], *, grid: PayloadGrid, half: int = 16,
    scale_group_k: int | None = None, scale_grid: str | None = None,
    scale_headroom: float = 1.0, rotation: RotationState = RotationState.NONE,
    with_diagonals: bool = False,
) -> tuple[InitialLutScales, ...]:
    """Fit one starting LUT per weight. Keep the weights unchanged until the last encode.

    Pass the tuple to encode_units or encode_linears_planes. Pass one entry to
    encode_unit or encode_linear_planes. Use only versioned PyTorch storage.
    """
    weights = tuple(weights)
    if (not weights or type(half) is not int or half <= 0 or not math.isfinite(scale_headroom)
            or scale_headroom <= 0):
        raise GrammarError("initial_lut_scales requires weights, a positive half and finite positive headroom")
    _, half, scale_grid = resolve_scale_grid(grid, scale_grid, scale_group_k, max(32, half), half)
    first = weights[0]
    if (first.ndim != 2 or not first.numel() or first.shape[0] % grid.arity or first.shape[1] % half
            or any(w.shape != first.shape or w.device != first.device for w in weights)):
        raise GrammarError("initial_lut_scales requires same-shape matrices with whole tuples and blocks on one device")
    keys = [_lut_binding(w, grid, half, scale_headroom, scale_grid, rotation, with_diagonals) for w in weights]
    work = [_working_weight(w, rotation, with_diagonals, None)[0] for w in weights]
    _run_finite_checks([_FiniteCheck([(x.isfinite().all(), "initial_lut_scales requires finite weights")])
                        for x in work])
    planes = _drive_in_step([_initial_lut_steps(x, half, _grid_peak(grid), scale_headroom,
                                               scale_grid, len(work) > 1) for x in work], None)
    copies = [_copy_lut(plane) for plane in planes]
    ready = torch.cuda.current_stream(first.device).record_event() if first.is_cuda else None
    return tuple(InitialLutScales(key, plane, ready) for key, plane in zip(keys, copies))


def encode_unit(
    weights: torch.Tensor,
    forest: "AnchorForest | dict[int, AnchorForest]",
    rates: "tuple[int, ...]",
    code: ConvCode = ConvCode(),
    rotation: RotationState = RotationState.NONE,
    with_diagonals: bool = False,
    diagonals: "Diagonals | None" = None,
    completion: int | None = None,
    released_positions: int = 0,
    group: int = 32,
    half: int = 16,
    scale_headroom: float = 1.0,
    superblock: int = 256,
    scale_refit: int = 4,
    span: int = 1,
    scale_plane: ScalePlaneKind = ScalePlaneKind.S6B,
    trellis_weighting: str = "none",
    body: BodyKind = BodyKind.TCQ,
    window_bits: int = 0,
    window_seed: int = 0,
    window_sigma: "float | None" = None,
    channel_sigma: "float | None" = None,
    ldl: "torch.Tensor | None" = None,
    ldl_block: int = 32,   # DEFAULT_LDLQ_BLOCK in export.py; kept literal to avoid a cycle
    refit_metric: "torch.Tensor | None" = None,
    refit_metric_trailing: "torch.Tensor | None" = None,
    refit_reach_floor: bool = False,
    refit_gauss_seidel: bool = False,
    refit_lut_exact: bool = False,
    refit_coupled_landing: bool | str = False,
    row_weight: "torch.Tensor | None" = None,
    scale_grid: str | None = None,
    initial_lut_scales: InitialLutScales | None = None,
    window_source: str = WINDOW_SOURCE_GAUSSIAN,
    window_source_kurtosis_threshold: float | None = None,
) -> EncodedUnit:
    """Encode one Linear.  ``weights`` is ``[rows, cols]`` in the source dtype.

    ``scale_plane=CHANNEL`` (schema minor 3) sets one scale per output row
    instead of a block plane: rows start at ``channel_sigma`` grid units of
    RMS (``scale_channel.default_channel_sigma`` when ``None``), and
    ``scale_refit`` least-squares refits every row to its codes.  Segment 2a
    cannot be fitted under it: the row field *is* the plane.

    ``body`` selects the trellis (schema minor 2): ``TCQ`` is the shaped
    convolutional trellis over the anchor forests; ``WINDOW`` is the bitshift
    trellis over a ``2^window_bits``-entry table (``window_table``,
    ``viterbi_window``), which needs no forest, no completion axis and span
    1.  ``window_seed``/``window_sigma`` parameterise the table and are
    recorded by the exporter so a replay rebuilds the same one.

    ``window_source`` names a concrete table or an ordered auto policy
    (see ``encode_units``). Only Gaussian can serve a recipe without a
    WINDOW table and sigma. The ALPHABET plane carries the chosen table.

    ``trellis_weighting`` is the branch-metric weight the Viterbi runs under:
    ``"none"`` minimises the per-half normalised error (the encoder as first
    built), ``"scale"`` weights each code by its half's scale squared so the
    path minimises the true squared error (``viterbi_columns``).  An encoder
    setting, not wire: any decoder reads either.

    ``ldl`` turns the pass into **LDLQ**: the unit-block-lower factor of the
    regularised input Hessian (``compensate.block_ldl``) over this unit's
    columns, under which the encoder quantises column blocks of ``ldl_block``
    from last to first and pushes each block's residual into the blocks not
    yet quantised.  Columns are independent inside the Viterbi, so a block is
    exactly the columns of a whole-matrix pass restricted to that range --
    which is what makes this a scheduling change and not a second encoder.
    The scale plane is shared by every block and refit between passes, so the
    slice-equals-whole property the standalone ``compensate.compensated_targets``
    needs does not arise.  Encoder-side only: no byte of the wire changes, and
    the same decoder reads the result.

    ``refit_metric`` is the error the scale refit minimises: ``None`` the plain
    squared error, ``[cols]`` a per-input-column weight (a diagonal Hessian, or
    a power of one), ``[cols, cols]`` the full Hessian's exact quadratic.  It
    is read by the CHANNEL plane's row-scale refit
    (``scale_channel.refit_channel_scale``) and by the LUT plane's per-16
    block-scale refit (``_refit_scales_lut_metric``), which is the same closed
    form restricted to a block's columns; S6b has no metric-aware refit and
    refuses one rather than ignoring it.      ``refit_reach_floor`` keeps every
    row's refit scale high enough that the pass's own target stays inside the
    body's reach, and is CHANNEL-only for the same reason -- a block scale
    already tracks its own sixteen weights.  Both are encoder settings; neither
    is wire.

    **The metric's basis is the working basis** -- the coordinates of the
    matrix the body actually quantises, after ``rotation`` and after the
    diagonals divide (tessera#231).  ``refit_metric``,
    ``refit_metric_trailing`` and ``ldl`` are all read against ``work``, so a
    caller that rotates or balances must transport a source-coordinate H
    first: ``H' = Du R^T H R Du`` (``diagonals.transport_metric`` states the
    rule; ``ActivationSource.for_unit`` is the boundary that applies it and
    refactors the LDL from the transported, then regularised, H').  With no
    transform the two bases coincide and nothing changes.  The row half of
    the transport -- the source objective weights row ``r`` by ``sv_r^2`` --
    is the encoder's own job because only it holds the fit: per-row refit
    decisions cancel the factor exactly, and the one cross-row decision, the
    LUT plane's shared table, is handed ``sv^2`` below.

    ``refit_metric_trailing`` swaps the objective of the trailing refit only
    (issue #75): inner passes minimise ``refit_metric``, the last refit
    minimises ``refit_metric_trailing`` instead, at the same pass count -- the
    fair pair ``T R_h T R_h T R_h T R_H`` against ``T R_h T R_h T R_h T R_h``,
    which one ``refit_metric`` on every pass cannot express.  ``None`` -- the
    state every encode runs in -- is the uniform schedule, byte for byte.
    The two legs are **not** symmetric, and the asymmetry is load-bearing:
    ``refit_metric=None`` makes the inner passes plain, but
    ``refit_metric_trailing=None`` means *inherit the base leg* -- the
    selection below is ``refit_metric_trailing if last and it is not None else
    refit_metric`` -- so a plain trailing pass over a weighted base leg has no
    spelling here.  ``ActivationSource.for_unit`` refuses that combination
    rather than encoding one thing and recording another (#103).  At
    ``scale_refit=1`` the single refit IS the trailing one and runs under the
    trailing leg.  Encoder-side and opt-in like ``refit_gauss_seidel``:
    ``ActivationSource.refit_objective_trailing`` reads it (tessera#103), the
    checkpoint config records the schedule, and the merge guard compares it.

    ``refit_gauss_seidel`` sweeps the LUT plane's block scales sequentially
    instead of stepping every block from one residual (issue #35).  It is
    meaningful only where the blocks are actually coupled -- a full-Hessian
    ``refit_metric`` on the LUT plane -- and is refused anywhere else rather
    than accepted as a no-op, for the same reason ``refit_metric`` is: a
    silently ignored encoder setting is how an export ships bytes it did not
    ask for.  Encoder-side and opt-in: the wire, the decoder and the profile
    id are untouched, and with it off the encode is byte for byte what it was.

    ``refit_coupled_landing`` makes the same refit's landing cross-block aware
    (issue #50): after the table is chosen, every block is re-assigned to the
    entry minimising the full quadratic given where its neighbours landed
    (``_coupled_landing``), instead of nearest to its own continuous target.
    ``True`` (or ``"every"``) does it on every pass's refit; ``"trailing"`` on
    the last refit only, leaving the alternation's inner passes exactly as
    they were -- the Viterbi's branch metric never sees ``refit_metric``, so a
    plane moved further under H between passes is a plane the next trellis
    pass did not ask for, and the two modes are measured as two arms.
    Refused under the same three conditions as ``refit_gauss_seidel`` and for
    the same reason -- under a 1-D metric nearest-in-linear already IS the
    conditional minimiser, so the flag would name an arm that changed
    nothing.  Independent of ``refit_gauss_seidel``: the two are separate
    treatments and are measured as such.

    ``row_weight`` supplies one positive Fisher weight per output row.
    CHANNEL uses the exact masses for its global scale. Both trellises
    and the shared LUT fit use ``row_weight.shared_row_weight``. The factor
    cancels in row-local decisions. A constant vector gives the same
    bytes as ``None``.
    Encoder-side: no byte of the wire's grammar moves.

    ``span`` is the trellis super-symbol length (``viterbi_columns``) and
    ``scale_plane`` how segment 2b is written; both are wire and both default
    to the per-position trellis over the S6b plane so that every artifact
    built before they existed is reproducible from its source.  The exporter
    sets the shipping defaults (``export.DEFAULT_SPAN``,
    ``export.DEFAULT_SCALE_PLANE``).
    """
    return encode_units(
        [weights], forest, rates, code,
        rotation=rotation,
        with_diagonals=with_diagonals,
        diagonals=[diagonals],
        initial_lut_scales=None if initial_lut_scales is None else [initial_lut_scales],
        completion=completion,
        released_positions=released_positions,
        group=group,
        half=half,
        scale_headroom=scale_headroom,
        superblock=superblock,
        scale_refit=scale_refit,
        span=span,
        scale_plane=scale_plane, scale_grid=scale_grid,
        trellis_weighting=trellis_weighting,
        body=body,
        window_bits=window_bits,
        window_seed=window_seed,
        window_sigma=window_sigma,
        channel_sigma=channel_sigma,
        ldl=[ldl],
        ldl_block=ldl_block,
        refit_metric=[refit_metric],
        refit_metric_trailing=[refit_metric_trailing],
        refit_reach_floor=refit_reach_floor,
        refit_gauss_seidel=refit_gauss_seidel,
        refit_lut_exact=refit_lut_exact,
        refit_coupled_landing=refit_coupled_landing,
        row_weight=[row_weight],
        window_source=window_source,
        window_source_kurtosis_threshold=window_source_kurtosis_threshold,
    )[0]


def _constant_stride_slice(listed: "list[int]") -> "slice | None":
    """Return ``slice(start, stop, step)`` when ``listed`` is an ascending arithmetic progression."""
    n = len(listed)
    if n == 0:
        return slice(0, 0)
    if n == 1:
        return slice(listed[0], listed[0] + 1)
    step = listed[1] - listed[0]
    if step <= 0:
        return None
    for i in range(2, n):
        if listed[i] - listed[i - 1] != step:
            return None
    return slice(listed[0], listed[-1] + 1, step)


def _invalid_cost(body):
    if BodyKind(body) is BodyKind.WINDOW:
        return NonFiniteWindowCost()
    return GrammarError("TCQ Viterbi has a non-finite metric, path cost or SSE")


def encode_units(
    weights: "Sequence[torch.Tensor]",
    forest: "AnchorForest | dict[int, AnchorForest]",
    rates: "tuple[int, ...] | Sequence[tuple[int, ...]]",
    code: ConvCode = ConvCode(),
    rotation: RotationState = RotationState.NONE,
    with_diagonals: bool = False,
    diagonals: "Sequence[Diagonals | None] | None" = None,
    completion: int | None = None,
    released_positions: int = 0,
    group: int = 32,
    half: int = 16,
    scale_headroom: float = 1.0,
    superblock: int = 256,
    scale_refit: int = 4,
    span: int = 1,
    scale_plane: ScalePlaneKind = ScalePlaneKind.S6B,
    trellis_weighting: str = "none",
    body: BodyKind = BodyKind.TCQ,
    window_bits: int = 0,
    window_seed: int = 0,
    window_sigma: "float | None" = None,
    channel_sigma: "float | None" = None,
    ldl: "Sequence[torch.Tensor | None] | None" = None,
    ldl_block: int = 32,   # DEFAULT_LDLQ_BLOCK in export.py; kept literal to avoid a cycle
    refit_metric: "Sequence[torch.Tensor | None] | None" = None,
    refit_metric_trailing: "Sequence[torch.Tensor | None] | None" = None,
    refit_reach_floor: bool = False,
    refit_gauss_seidel: bool = False,
    refit_lut_exact: bool = False,
    refit_coupled_landing: bool | str = False,
    row_weight: "Sequence[torch.Tensor | None] | None" = None,
    _verification_scales: list | None = None,
    scale_grid: str | None = None,
    initial_lut_scales: Sequence[InitialLutScales] | None = None,
    window_source: str = WINDOW_SOURCE_GAUSSIAN,
    window_source_kurtosis_threshold: float | None = None,
    _objectives: "Sequence[list | None] | None" = None,
) -> "list[EncodedUnit]":
    """Encode ``len(weights)`` same-shape Linears through ONE trellis schedule.

    The batch axis of ``encode_unit`` (tessera#385).  Every unit runs exactly
    the per-unit encode -- its own scale plane, its own LDL feedback
    (``residual @ ldl_factor`` at the same shapes, strides and alignment), its
    own scale refit, its own ``sse``.  The trellis passes run as one
    (``_run_pass``): the units are stacked on a leading axis, so each LDLQ
    block's elementwise arithmetic, gathers and scatters are one launch for
    the batch (tessera#2472), and at each point where a unit would call
    ``viterbi_window`` or ``viterbi_columns`` on its ``[rows, n]`` slice of
    columns, the batch makes one ``[rows, B * n]`` call on the ``B`` slices
    joined along the column axis.  Columns are independent inside both
    trellises (``viterbi_window``, ``viterbi_columns``: the branch metric and
    the min-scan are per column, the traceback is per column), so each unit's
    columns of the joined answer are the columns its own call would have
    returned.  The wire per unit is therefore **byte-identical** to
    ``encode_unit`` on that unit alone, and ``encode_unit`` IS this function at
    ``B = 1`` -- there is one implementation, not a fast path and a reference.

    What it buys: the trellis launch count is divided by ``B``.  Under LDLQ a
    unit makes ``cols / ldl_block`` narrow Viterbi calls per pass, each a
    ``steps``-deep chain of launches over ``ldl_block`` columns; the coset
    trellis (``_TCQPlan``) is launch-bound at that width and the campaign's
    ``[1792, 2048]`` experts ran it at 32 columns a call.  Joined, one chain
    covers ``B * ldl_block`` columns for the same launches.  For the fused window body, the L2 budget limits the
    column width of each batch by the size of two buffers of class minima.

    Per-unit arguments are sequences of ``len(weights)``: ``weights``, and
    optionally ``diagonals``, ``ldl``, ``refit_metric``,
    ``refit_metric_trailing`` and ``row_weight`` (``None`` for the whole
    sequence means ``None`` for every unit).  Everything else is shared, because the joined call must
    be the same call for every unit: one grid and forests, one rate schedule,
    one body, one plane, one ``ldl_block`` and pass count.  A batch that mixes
    units with and without an LDL factor is refused -- the block schedule is
    what keeps the units in step -- as is one whose weights differ in shape or
    device.  ``rows`` must match because the joined tensor is ``[rows, B * n]``;
    ``cols`` because the schedule is per column.  Under
    ``trellis_weighting="none"`` a batch that mixes weighted and unweighted
    units is refused too: one has a branch-metric weight and the other none.

    Memory is ``B`` times one unit's working set (``work``, its fp32 LDLQ
    copy, its scale and trellis weights) twice over during a pass, since the
    pass stacks a copy of each beside the unit's own, plus the stacked
    ``residual`` / ``units`` / ``ldlq_target``, the joined calls' own
    buffers, and during batched LUT fits ``B * entries * n * 4`` bytes for
    the swap suffix scratch; the caller sizes ``B`` to the device.

    Auto policies encode the batch with Gaussian when available, otherwise
    the first candidate. Each other candidate encodes the units above
    ``window_source_kurtosis_threshold`` together. A tie keeps caller order.

    Returns the ``EncodedUnit`` per unit, in order.
    """
    call = dict(locals())
    count = len(weights)
    if count == 0:
        raise GrammarError("encode_units needs at least one unit")
    window_source = validate_window_source(window_source, allow_auto=True)
    threshold = _validate_window_source_kurtosis_threshold(window_source_kurtosis_threshold, window_source)
    window_source = _resolve_window_source_for_recipe(window_source, body, scale_plane, window_sigma)

    def per_unit(name, values):
        if values is None:
            return [None] * count
        values = list(values)
        if len(values) != count:
            raise GrammarError(
                f"{name}: {len(values)} entries for {count} units -- a per-unit "
                "argument is one entry per weight, in order"
            )
        return values

    weights = list(weights)
    if len(rates) > 0 and isinstance(rates[0], Sequence):
        rates_ = [tuple(r) for r in rates]
        if len(rates_) != count:
            raise GrammarError(
                f"rates: {len(rates_)} entries for {count} units -- a per-unit "
                "argument is one entry per weight, in order"
            )
    else:
        shared_rates = tuple(rates)
        rates_ = [shared_rates] * count
    diagonals_ = per_unit("diagonals", diagonals)
    objectives_ = per_unit("_objectives", _objectives)
    starts = per_unit("initial_lut_scales", initial_lut_scales)
    if initial_lut_scales is not None:
        first = next(iter(forest.values())) if isinstance(forest, dict) else forest
        grid = first if isinstance(first, PayloadGrid) else first.grid
        for w, start, diag in zip(weights, starts, diagonals_):
            if (type(start) is not InitialLutScales or scale_plane != ScalePlaneKind.LUT or diag is not None
                    or start._binding != _lut_binding(w, grid, half, scale_headroom, scale_grid,
                                                      rotation, with_diagonals)):
                raise GrammarError("initial_lut_scales differs from the weight, transform or LUT settings")
    ldl_ = per_unit("ldl", ldl)
    refit_metric_ = per_unit("refit_metric", refit_metric)
    refit_metric_trailing_ = per_unit("refit_metric_trailing", refit_metric_trailing)
    row_weight_ = [w if w is None or x.ndim != 2 else check_row_weight(w, x.shape[0])
                   for w, x in zip(per_unit("row_weight", row_weight), weights)]
    if count > 1 and trellis_weighting == "none" and len({w is None for w in row_weight_}) > 1:
        raise GrammarError(
            "a batch under trellis_weighting='none' runs one branch metric: every "
            "unit carries a non-constant row_weight or none does (a constant one "
            "is no weight). Split the batch"
        )
    if count > 1:
        shapes = {tuple(w.shape) for w in weights}
        if len(shapes) != 1:
            raise GrammarError(
                f"a batch shares one shape; got {sorted(shapes)}. The joined "
                "trellis call is [rows, B * n], so rows must agree, and the rate "
                "schedule is per column, so cols must"
            )
        devices = {str(w.device) for w in weights}
        if len(devices) != 1:
            raise GrammarError(f"a batch lives on one device; got {sorted(devices)}")
        with_ldl = [l is not None for l in ldl_]
        if any(with_ldl) and not all(with_ldl):
            raise GrammarError(
                "a batch runs one LDLQ schedule: every unit carries an LDL "
                "factor or none does. The block schedule is what keeps the "
                "units' trellis calls in step"
            )

    if is_auto_window_source(window_source):
        return _encode_units_auto(dict(
            call, weights=weights, rates=rates_, diagonals=diagonals_, ldl=ldl_,
            refit_metric=refit_metric_, refit_metric_trailing=refit_metric_trailing_, row_weight=row_weight_,
            initial_lut_scales=None if initial_lut_scales is None else starts, _objectives=objectives_,
        ), window_source, DEFAULT_WINDOW_SOURCE_KURTOSIS_THRESHOLD if threshold is None else threshold)

    ldl_checked = False
    if count > 1 and ldl_[0] is not None and weights[0].ndim == 2:
        cols = weights[0].shape[1]
        first_ldl = ldl_[0]
        if (
            ldl_block >= 1
            and cols > 0
            and cols % ldl_block == 0
            and all(len(rs) == cols for rs in rates_)
            and first_ldl.device.type in ("cpu", "cuda")
            and first_ldl.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            and first_ldl.layout == torch.strided
            and first_ldl.is_contiguous()
            and all(
                l is not None
                and l.layout == torch.strided
                and l.is_contiguous()
                and l.shape == (cols, cols)
                and l.dtype == first_ldl.dtype
                and l.device == first_ldl.device
                for l in ldl_
            )
        ):
            unique_ldls = {id(l): l for l in ldl_}
            ldl_checked = ldl_diagonals_match(unique_ldls.values(), ldl_block)

    nonfinite = torch.zeros((), dtype=torch.bool, device=weights[0].device)
    deferred_sse: "list[torch.Tensor] | None" = (
        [] if (count > 1 and _LUT_LANDING_SINK is None) else None
    )
    shared_tables: dict = {}
    steps = [
        _encode_unit_steps(
            weights[i], forest, rates_[i], code,
            rotation=rotation,
            with_diagonals=with_diagonals,
            diagonals=diagonals_[i],
            initial_lut_scales=starts[i],
            completion=completion,
            released_positions=released_positions,
            group=group,
            half=half,
            scale_headroom=scale_headroom,
            superblock=superblock,
            scale_refit=scale_refit,
            span=span,
            scale_plane=scale_plane, scale_grid=scale_grid,
            trellis_weighting=trellis_weighting,
            body=body,
            nonfinite=nonfinite if i == 0 else None,
            window_bits=window_bits,
            window_seed=window_seed,
            window_sigma=window_sigma,
            channel_sigma=channel_sigma,
            ldl=ldl_[i],
            ldl_block=ldl_block,
            refit_metric=refit_metric_[i],
            refit_metric_trailing=refit_metric_trailing_[i],
            refit_reach_floor=refit_reach_floor,
            refit_gauss_seidel=refit_gauss_seidel,
            refit_lut_exact=refit_lut_exact,
            refit_coupled_landing=refit_coupled_landing,
            row_weight=row_weight_[i],
            _ldl_checked=ldl_checked,
            _deferred_sse=deferred_sse,
            _verification_scales=_verification_scales,
            _shared_tables=shared_tables,
            _batched=count > 1,
            window_source=window_source,
            _objective=objectives_[i],
        )
        for i in range(count)
    ]
    try:
        results = _drive_in_step(steps, nonfinite)
        if deferred_sse is not None:
            sses = torch.stack(deferred_sse).tolist()
            if any(s == -1 for s in sses):
                raise _invalid_cost(body)
            for unit, s in zip(results, sses):
                unit.sse = float(s)
        return results
    except GrammarError as error:
        # A refit can reject an invalid pass before the final SSE read.
        if not isinstance(error, NonFiniteWindowCost) and bool(nonfinite):
            raise _invalid_cost(body) from error
        raise


#: ``encode_units``' per-unit arguments, which auto policies subset.
_PER_UNIT_ARGS = ("weights", "rates", "diagonals", "ldl", "refit_metric", "refit_metric_trailing",
                  "row_weight", "initial_lut_scales")


def _encode_units_auto(call: dict, window_source: str, threshold: float) -> list[EncodedUnit]:
    """Run one joined pass per source and compare all objectives in one host read."""
    candidates = window_source_candidates(window_source)
    base = WINDOW_SOURCE_GAUSSIAN if WINDOW_SOURCE_GAUSSIAN in candidates else candidates[0]
    weights = call["weights"]
    kurtosis = torch.stack([_row_excess_kurtosis(w) for w in weights]).tolist()
    heavy = [i for i, k in enumerate(kurtosis) if k > threshold]
    call.update(window_source=base, window_source_kurtosis_threshold=None)
    if not heavy:
        return encode_units(**call)
    if _LUT_LANDING_SINK is not None:
        raise GrammarError("lut_landing's sink records one encode, and an auto window_source runs multiple")

    scales, objectives = call["_verification_scales"], call["_objectives"]
    chosen_scales = None if scales is None else []
    sinks = objectives.copy()
    for i in heavy:
        sinks[i] = []
    units = encode_units(**dict(call, _objectives=sinks, _verification_scales=chosen_scales))
    losses = {base: [sinks[i][0] for i in heavy]}
    alternatives = {}
    subset = {name: None if call[name] is None else [call[name][i] for i in heavy] for name in _PER_UNIT_ARGS}
    for source in candidates:
        if source == base:
            continue
        sinks = [[] for _ in heavy]
        other_scales = None if scales is None else []
        other = encode_units(**dict(call, **subset, window_source=source, _objectives=sinks,
                                    _verification_scales=other_scales))
        alternatives[source] = other, other_scales
        losses[source] = [sink[0] for sink in sinks]

    flat = torch.stack([loss for source in candidates for loss in losses[source]])
    scores = flat.view(len(candidates), -1).tolist()
    for j, i in enumerate(heavy):
        best, lowest = candidates[0], scores[0][j]
        for source, row in zip(candidates[1:], scores[1:]):
            if math.isfinite(lowest) and math.isfinite(row[j]) and row[j] < lowest:
                best, lowest = source, row[j]
        if best != base:
            other, other_scales = alternatives[best]
            units[i] = other[j]
            if chosen_scales is not None:
                chosen_scales[i] = other_scales[j]
        if objectives[i] is not None:
            objectives[i].append(losses[best][j])
    if scales is not None:
        scales.extend(chosen_scales)
    return units


#: The quantile of a non-Gaussian table's ``|values|`` that the CHANNEL plane's
#: initial row scale reads as the body's reach (``_student_t5_init_reach``).
#: Chosen, not derived.  The one measured arm (self_attn.q_proj at R=3, Part
#: 3B/3C report section 5.2) used a fixed reach of 4.0 sigma; this quantile is
#: 3.69 sigma at L=14.
STUDENT_T5_INIT_REACH_QUANTILE = 0.995


def _student_t5_init_reach(grid, codes) -> float:
    """Use the dense shoulder of a non-Gaussian table for the initial row scale.

    The Student-t table's largest entry (about 9.6 sigma at L=14) is one of
    16384 states.  As ``initial_channel_scale``'s reach it raises no row, and
    an under-scaled heavy-tailed row starts the trellis in a worse minimum.
    ``body_reach`` keeps the true peak for ``refit_reach_floor``.  Computed on
    the host so every device starts from the same scale.  Returns 0.0 for a
    table of zeros, which the caller replaces with the peak.
    """
    values = grid_vector_table(grid, "cpu")[codes.cpu().long()].abs().reshape(-1).double()
    return float(torch.quantile(values, STUDENT_T5_INIT_REACH_QUANTILE))


def _encoder_objective(work, reconstructed, fitted, metric, row_weight) -> torch.Tensor:
    """The loss the trailing refit minimises, in source units: a float64 scalar on the unit's device.

    ``metric`` is the trailing refit's (``refit_metric_trailing``, else
    ``refit_metric``), already in the working basis: ``H' = Du R^T H R Du``
    (``diagonals.transport_metric``).  A working-coordinate error ``E`` then
    costs ``sum_r sv_r^2 E_r H' E_r^T`` in source units.  With no metric the
    loss is the plain squared error that ``sse`` reports, ``Dv E Du``: a
    rotation moves no row norm.  ``row_weight`` weights each row by its exact
    Fisher mass, not by the trellis's bounded ``shared_row_weight``.  ``ldl``
    is not a term: it feeds each block's residual forward, and the quadratic
    cannot be rebuilt from its unit factor alone.  ``hessian_diag`` only
    schedules rates.  Under ``ActivationSource``'s defaults the CHANNEL plane's
    metric is the regularised full Hessian, the LUT plane's ``h^1.0`` a
    diagonal, and S6b has none.
    """
    error = work.double() - reconstructed.double()
    if metric is None:
        if fitted is not None:
            error = undo_diagonals(error, fitted)
        per_row = error.square().sum(1)
    else:
        m = metric.to(error.device, torch.float64)
        per_row = (error.square() * m).sum(1) if m.ndim == 1 else ((error @ m) * error).sum(1)
        if fitted is not None:
            per_row = per_row * fitted.sv.to(error.device, torch.float64).square()
    return per_row.sum() if row_weight is None else per_row @ row_weight.to(error.device, torch.float64)


def _encode_unit_steps(
    weights: torch.Tensor,
    forest: "AnchorForest | dict[int, AnchorForest]",
    rates: "tuple[int, ...]",
    code: ConvCode = ConvCode(),
    rotation: RotationState = RotationState.NONE,
    with_diagonals: bool = False,
    diagonals: "Diagonals | None" = None,
    completion: int | None = None,
    released_positions: int = 0,
    group: int = 32,
    half: int = 16,
    scale_headroom: float = 1.0,
    superblock: int = 256,
    scale_refit: int = 4,
    span: int = 1,
    scale_plane: ScalePlaneKind = ScalePlaneKind.S6B,
    trellis_weighting: str = "none",
    body: BodyKind = BodyKind.TCQ,
    window_bits: int = 0,
    window_seed: int = 0,
    window_sigma: "float | None" = None,
    channel_sigma: "float | None" = None,
    ldl: "torch.Tensor | None" = None,
    ldl_block: int = 32,   # DEFAULT_LDLQ_BLOCK in export.py; kept literal to avoid a cycle
    refit_metric: "torch.Tensor | None" = None,
    refit_metric_trailing: "torch.Tensor | None" = None,
    refit_reach_floor: bool = False,
    refit_gauss_seidel: bool = False,
    refit_lut_exact: bool = False,
    refit_coupled_landing: bool | str = False,
    row_weight: "torch.Tensor | None" = None,
    nonfinite: torch.Tensor | None = None,
    _ldl_checked: bool = False,
    _deferred_sse: "list[torch.Tensor] | None" = None,
    _shared_tables: "dict | None" = None,
    _verification_scales: list | None = None,
    _batched: bool = False,
    scale_grid: str | None = None,
    initial_lut_scales: InitialLutScales | None = None,
    window_source: str = WINDOW_SOURCE_GAUSSIAN,
    _objective: list | None = None,
):
    """``encode_unit``'s body as a generator: every trellis pass is yielded.

    The per-unit encode -- its validation, transforms, scale plane, refits
    and release -- except that where it would run a trellis pass it yields a
    ``_Pass`` and receives that pass's ``(units, ldlq_target)``, with its
    planes rewritten.  ``encode_units`` drives one of these per unit in lock
    step and runs each round's passes as one (``_run_pass``); the generator's
    return value is the ``EncodedUnit``.  Not an entry point: ``encode_unit``
    and ``encode_units`` are, and ``row_weight`` arrives through
    ``check_row_weight``: exact float64 on the host, non-constant, or ``None``.
    """
    if weights.ndim != 2:
        raise GrammarError(f"expected a 2-D weight, got shape {tuple(weights.shape)}")
    rows, cols = weights.shape
    if _shared_tables is None:
        _shared_tables = {}
    if len(rates) != cols:
        raise GrammarError(f"{len(rates)} rates for {cols} columns")
    body = BodyKind(body)
    if isinstance(forest, PayloadGrid):
        # A window body has no forests; the grid is all it needs.
        if body is not BodyKind.WINDOW:
            raise GrammarError("a TCQ body needs its anchor forests, not a bare grid")
        grid, forests = forest, {}
    else:
        forests = forest if isinstance(forest, dict) else {forest.rate: forest}
        grid = next(iter(forests.values())).grid
        if any(f.grid != grid for f in forests.values()):
            raise GrammarError("a unit's rate schedule must share one payload grid")
        for present in sorted(set(rates)):
            if present not in forests and body is BodyKind.TCQ:
                raise GrammarError(
                    f"the schedule uses rate {present} but no forest was supplied "
                    f"for it; got forests for {sorted(forests)}"
                )
    device = weights.device
    if body is BodyKind.WINDOW:
        if span != 1:
            raise GrammarError(f"a window body has no super-symbols; span must be 1, got {span}")
        if completion not in (None, 0):
            raise GrammarError(
                "a window body has no completion axis: its table is flat, not a "
                f"forest; got completion={completion}"
            )
        if window_bits < max(rates):
            raise GrammarError(
                f"window_bits {window_bits} cannot hold a rate-{max(rates)} position's bits"
            )
        completion = 0
    elif window_bits:
        raise GrammarError("window_bits is only meaningful under a window body")

    # S5 transforms, outermost first: rotate the input basis, then remove the
    # rank-1 magnitude field, then set scales on what is left.  The order is
    # forced -- fitting diagonals before rotating would fit the rotation's
    # own structure, and setting scales first would price a matrix the body
    # never sees.
    arity = grid.arity
    if rows % arity:
        raise GrammarError(
            f"{rows} rows is not a whole number of arity-{arity} tuples; a "
            "k-tuple code spans k consecutive rows and cannot straddle the edge"
        )
    if released_positions:
        require_release_defined(grid)

    initial = None if initial_lut_scales is None else initial_lut_scales._consume(weights)
    work, fitted, rotation_block = _working_weight(weights, rotation, with_diagonals, diagonals)
    row_weight32 = None
    if row_weight is not None:
        row_weight32 = shared_row_weight(row_weight, fitted.sv if fitted else None).to(device)
    checks = [(work.isfinite().all(), "nonfinite weights are refused: no scale plane has a "
                                      "word that says a block held NaN or inf")]
    ldl_factor = signature = None
    if ldl is not None:
        if ldl.shape != (cols, cols):
            raise GrammarError(
                f"the LDL factor is {tuple(ldl.shape)}, expected ({cols}, {cols}) "
                "-- one row and column per input feature of THIS unit"
            )
        if ldl_block < 1:
            raise GrammarError(f"the LDLQ block must be at least one column, got {ldl_block}")
        if cols % ldl_block:
            raise GrammarError(
                f"{cols} input features is not a multiple of the LDLQ block {ldl_block}; "
                "block_ldl refuses the same shape, so the factor and the schedule "
                "cannot both be right"
            )
        if not _ldl_checked:
            require_ldl_diagonal(ldl, ldl_block)
        key = ("ldl", id(ldl))
        if key not in _shared_tables:
            factor = ldl.to(device=device, dtype=torch.float32)
            valid, signature = _ldl_feedback_check(factor, ldl_block)
            _shared_tables[key] = factor
            if valid is not None:
                checks.append((valid, _LDL_FINITE_ERROR))
        ldl_factor = _shared_tables[key]
    for field, metric in (("refit_metric", refit_metric), ("refit_metric_trailing", refit_metric_trailing)):
        key = ("metric", id(metric))
        if metric is not None and key not in _shared_tables:
            checks.extend((flag.to(device), message) for flag, message in _refit_checks(metric, cols, field))
            _shared_tables[key] = True
    request = _FiniteCheck(checks)
    if _batched:
        yield request
    else:
        _run_finite_checks([request])
    if signature is not None and ldl_factor is ldl:
        _remember_ldl(ldl, ldl_block, signature)

    peak = _grid_peak(grid)
    scale_plane = ScalePlaneKind(scale_plane)
    if scale_plane is ScalePlaneKind.MX:
        require_mx_grid(grid, purpose="the MX scale plane")
    if scale_grid is not None:
        resolve_scale_grid(grid, scale_grid, None, group, half)
        if (scale_plane is not ScalePlaneKind.LUT or body is not BodyKind.WINDOW
                or window_bits != E2M1X2_SERVED_WINDOW_BITS):
            raise GrammarError("scale_grid requires E2M1x2 with a WINDOW L14 body and LUT scales")
        if cols % half:
            raise GrammarError("scale_group_k requires whole K blocks and matching group_weights")
        if scale_grid == "po2" and (refit_lut_exact or _LUT_LANDING != "table"):
            raise GrammarError("po2 has a fixed LUT and uses exact power-of-two refits")
    # The reach spellings as told, before the CHANNEL branch resolves
    # ``channel_sigma=None`` to the grid default for its own arithmetic: the
    # unit records the spelling (so the profile id binds what was asked, and
    # a default build keeps the digest it always had), the math below uses
    # the resolved value.
    reach_seed = int(window_seed)
    reach_window_sigma = None if window_sigma is None else float(window_sigma)
    reach_channel_sigma = None if channel_sigma is None else float(channel_sigma)
    table_bytes, global_scale = None, 1.0
    channel_rows = effective_rows = None
    body_reach = None
    table_reach = None
    channel_window_codes = None

    def tcq_alphabet():
        key = ("tcq_alphabet", rates, completion)
        if key not in _shared_tables:
            _shared_tables[key] = _tcq_alphabet(
                grid, forests, rates, completion, device, mx=scale_plane is ScalePlaneKind.MX)
        return _shared_tables[key]

    if scale_plane is ScalePlaneKind.CHANNEL:
        from .scale_channel import default_channel_sigma, initial_channel_scale

        if fitted is not None:
            raise GrammarError(
                "a CHANNEL scale plane carries its row scale on the DIAG_SV field; "
                "segment 2a diagonals cannot also be fitted under it"
            )
        if channel_sigma is None:
            channel_sigma = default_channel_sigma(grid)
        # The body's reach in grid units, so the initial plane starts every
        # raised row's largest weight on what the trellis can emit
        # (``initial_channel_scale`` lands the lower bound upward since #87):
        # the window table’s extreme entry, or the largest value each column can
        # reach at its completion depth. The finished plane is separate: ``refit_reach_floor`` below
        # re-imposes the bound after refit passes, and is off by default.
        if body is BodyKind.WINDOW:
            reach_sigma = channel_sigma if window_sigma is None else window_sigma
            channel_window_codes = window_table(
                grid, window_bits, sigma=reach_sigma, seed=window_seed, half=half,
                window_source=window_source,
            )
            key = None if _torch_mode_active() else grid_cache_key(grid)
            sigma_key = None if reach_sigma is None else float(reach_sigma)
            cached_codes = cached_reach = None
            if key is not None:
                cached_codes, cached_reach = _window_table_and_reach_cached(
                    key, int(window_bits), sigma_key, int(window_seed), int(half), window_source,
                )
            if (cached_codes is not None
                    and channel_window_codes.device.type == "cpu"
                    and channel_window_codes.dtype == cached_codes.dtype
                    and torch.equal(channel_window_codes, cached_codes)):
                table_reach = WindowTableReach(*cached_reach)
            else:
                points = _window_points_cpu(
                    grid, int(window_bits), reach_sigma, int(window_seed), int(half), window_source,
                )
                vectors_live = grid_vector_table(grid, channel_window_codes.device)
                table_reach = _window_reach_from_table(
                    points.to(channel_window_codes.device),
                    channel_window_codes,
                    vectors_live,
                    peak,
                )
            reach = table_reach.realised
        else:
            _, reach = tcq_alphabet()
        body_reach = init_reach = reach
        if body is BodyKind.WINDOW and window_source != WINDOW_SOURCE_GAUSSIAN:
            init_reach = _student_t5_init_reach(grid, channel_window_codes) or reach
        if _batched:
            channel_rows, effective_rows, global_scale = yield _ChannelInit(work, channel_sigma, init_reach, row_weight)
        else:
            channel_rows, effective_rows, global_scale = initial_channel_scale(
                work, channel_sigma, init_reach, row_weight)
        base_byte = torch.zeros(0, dtype=torch.uint8, device=device)
        refine = torch.zeros(0, dtype=torch.uint8, device=device)
        effective = None
    elif scale_plane is ScalePlaneKind.LUT:
        if initial is None:
            initial = yield from _initial_lut_steps(work, half, peak, scale_headroom, scale_grid, _batched)
        table_bytes, refine, effective, global_scale, words = initial
        del initial
        base_byte = table_bytes.new_empty(0)
    elif scale_plane is ScalePlaneKind.MX:
        require_mx_scale_group_k(group)
        if fitted is not None:
            raise GrammarError(
                "the MX scale plane carries no DIAG_SU/DIAG_SV planes: an MXFP8 "
                "tile is codes times block scales and nothing after, so "
                "segment 2a diagonals cannot be fitted under it"
            )
        require_scale_groups(cols, group)
        # What the body can reconstruct, in grid units: the plane is fit
        # against these values, never against the grid's nominal peak.
        if body is BodyKind.TCQ:
            emit, body_reach = tcq_alphabet()
        else:
            mx_key = ("mx_alphabet", window_source)
            if mx_key not in _shared_tables:
                _shared_tables[mx_key] = _mx_alphabet(
                    grid, window_bits, window_sigma, window_seed, group, device, window_source)
            emit, body_reach, table_reach = _shared_tables[mx_key]
        base_byte, effective = _pack_scales_mx(work, group, emit, body_reach)
        refine = torch.zeros(0, dtype=torch.uint8, device=device)
    else:
        base_byte, refine, effective = _pack_scales(
            work, group, half, peak=peak, headroom=scale_headroom,
        )

    # A code covers ``arity`` consecutive rows, so every per-code plane is
    # ``steps`` tall, not ``rows``.  The scale planes stay per-position.
    steps = rows // arity
    if span < 1 or steps % span:
        raise GrammarError(
            f"{steps} trellis positions per column is not a whole number of "
            f"span-{span} super-symbols; pass span=1 for this shape"
        )
    # One code costs R bits -- R + 1 at positions carrying a stored label when
    # span > 1 -- so the body plane is a uint8 only while that fits.  A
    # 1024-code k-tuple grid runs at R=9 and wrapped silently here, decoding
    # to weights worse than zero (rel_err 1.55) with nothing raising.
    body_dtype = torch.uint8 if max(rates) + (1 if span > 1 else 0) <= 8 else torch.int32
    # A window state is below ``2^WINDOW_BITS_MAX``, so int32 holds it, and its
    # codes are ``window_codes[state]``, which the unit computes on read: the
    # encoder holds 5 bytes per position into its first Viterbi, not 17
    # (tessera#2964).
    tcq = body is BodyKind.TCQ
    anchors = torch.empty(steps, cols, dtype=torch.long if tcq else torch.int32, device=device)
    body_bits = torch.empty(steps, cols, dtype=body_dtype, device=device)
    completion_bits = (torch.zeros((steps, cols), dtype=torch.long, device=device) if tcq
                       else torch.zeros((), dtype=torch.long, device=device).expand(steps, cols))
    codes = torch.empty(steps, cols, dtype=torch.long, device=device) if tcq else None
    vkey = ("vectors", id(grid), device)
    vectors = _shared_tables.get(vkey)
    if vectors is None:
        vectors = _shared_tables[vkey] = grid_vector_table(grid, device)
    vectors_1d = vectors.squeeze(1) if arity == 1 else None
    window_codes = window_table_key = None
    if body is BodyKind.WINDOW:
        # CHANNEL supplies the row spread. On a block plane, None selects
        # the bounded group source.
        table_sigma = window_sigma
        if table_sigma is None and scale_plane is ScalePlaneKind.CHANNEL:
            table_sigma = channel_sigma
        # The MX plane's block is the group, and its branch above already
        # built (and cached) this exact table.
        table_half = group if scale_plane is ScalePlaneKind.MX else half
        window_table_key = (grid, window_bits, table_sigma, window_seed, table_half, window_source)
        wkey = ("window_codes", id(grid), window_bits, table_sigma, window_seed, table_half,
                window_source, device)
        window_codes = _shared_tables.get(wkey)
        if window_codes is None:
            window_codes = _shared_tables[wkey] = (
                channel_window_codes.to(device=device)
                if channel_window_codes is not None
                else window_table(
                    grid, window_bits, sigma=table_sigma, seed=window_seed, half=table_half, device=device,
                    window_source=window_source,
                )
            )
        # Under a block plane the CHANNEL branch above never ran, so this is
        # where the table's delivered spread is first known.  Recorded on
        # every window body and not only the one that needs the reach for a
        # row start: the clamp is a property of the table (#84).
        if table_reach is None:
            table_reach = window_table_reach(
                grid, window_bits, sigma=table_sigma, seed=window_seed, half=table_half,
                window_source=window_source,
            )

    def current_scale() -> torch.Tensor:
        # The per-position scale the trellis quantises against, ``[rows,
        # cols]``: a block plane's halves repeated along the row, or a
        # CHANNEL plane's row word broadcast along it.
        if scale_plane is ScalePlaneKind.CHANNEL:
            from .scale_channel import channel_scale_field

            return channel_scale_field(channel_rows, global_scale, rows, cols)
        if scale_plane is ScalePlaneKind.MX:
            return torch.repeat_interleave(effective, group).reshape(rows, cols)
        return torch.repeat_interleave(effective, half).reshape(rows, cols)

    # The amax plane and the trellis are each set without knowledge of the
    # other.  ``scale_refit`` alternates them: re-fit every half's scale to
    # the codes just chosen (``_refit_scales``), then let the trellis choose
    # again for the new plane.  The schedule ENDS on a refit: a refit after
    # the last trellis pass costs no Viterbi and is monotone, and at equal
    # pass count it always beats ending on the trellis (six GLM experts,
    # held-out: T 1.000, TR 1.044, TRTR 1.072, TRTRTRTR 1.084 vs TRTRTRT
    # 1.082).  So ``scale_refit=k`` runs k trellis passes and k refits, and
    # ``scale_refit=0`` is the amax plane, byte for byte.  Each refit is a
    # plane VALUE written in the same S6b bytes: the decoder, the kernel and
    # the profile id are untouched.
    if trellis_weighting not in ("none", "scale"):
        raise GrammarError(f"trellis_weighting must be 'none' or 'scale', got {trellis_weighting!r}")
    # The refit metric and the reach floor are read only by the refit below,
    # and only where that refit implements them.  Handed to a plane or a
    # schedule that does not, they would be silently dropped and the unit
    # would encode as if the caller had passed nothing -- an activation-aware
    # export would then ship weights-only bytes and raise nothing, which is
    # the whole failure this plumbing exists to prevent.  Refuse instead of
    # ignoring, one message per reason.
    if (refit_metric is not None or refit_metric_trailing is not None) \
            and scale_plane is ScalePlaneKind.S6B:
        raise GrammarError(
            "refit_metric is implemented for the CHANNEL plane's row scale and "
            "the LUT plane's per-half block scale; S6b's grouped (base, refine) "
            "words have no metric-aware refit, so this would be silently ignored"
        )
    if scale_plane is ScalePlaneKind.MX or scale_grid == "po2":
        # The MX refit is the separable po2 search (``_refit_scales_mx``): a
        # 1-D metric weights columns and keeps the blocks independent; a 2-D
        # one couples a row's blocks and has no coupled po2 search here, so
        # it is refused rather than solved as if it were diagonal.
        for name, m in (("refit_metric", refit_metric),
                        ("refit_metric_trailing", refit_metric_trailing)):
            if m is not None and m.ndim != 1:
                raise GrammarError(
                    f"{name} of shape {tuple(m.shape)} couples the power-of-two plane's "
                    "blocks; only a 1-D per-column metric has a po2 refit here, "
                    "and running the separable step under a coupled metric "
                    "would name an arm that did something else"
                )
    if refit_reach_floor and scale_plane is not ScalePlaneKind.CHANNEL:
        raise GrammarError(
            "refit_reach_floor is a CHANNEL-plane mechanism: it raises a ROW's "
            "scale so the row's loudest weight stays inside the body's reach. A "
            "block plane's scale already tracks its own sixteen weights' amax, "
            "and there is no measured floor for one, so this would be silently "
            "ignored"
        )
    # Admission reads the metrics of refits that actually run, in schedule
    # order (one representative for the inner passes, then the trailing one).
    # A single refit is trailing; an unset trailing metric inherits the base.
    # Zero refits still run one trellis pass, but have no active refit metric.
    trailing_metric = (refit_metric_trailing if refit_metric_trailing is not None
                       else refit_metric)
    active_refit_metrics = (
        ([refit_metric] if scale_refit > 1 else []) + [trailing_metric]
        if scale_refit > 0 else []
    )
    active_refit_metrics = [m for m in active_refit_metrics if m is not None]
    if refit_gauss_seidel:
        # The sweep is a different OPTIMISER for one objective: the coupled
        # least squares the LUT plane's block scales solve under a full
        # Hessian.  Under no metric there is no such solve; under a diagonal
        # one the sixteen-column blocks decouple exactly and a sequential
        # sweep computes the same numbers as a parallel one, so accepting the
        # flag there would name an arm that did nothing -- the failure mode
        # the sweep is being measured against.  On CHANNEL there is one scale
        # per row and no block to sweep.  Refuse, one message per reason.
        # Under a trailing schedule (issue #75) the legs that run are the
        # base on the inner passes and the trailing leg on the last one, so
        # the flag is meaningful when EITHER leg couples -- a coupled
        # trailing refit after separable inner passes is the arm the
        # schedule exists to express -- and refused only when no leg that
        # runs couples.
        from .scale_channel import check_refit_metric as _check_gs_metric

        if refit_metric_trailing is not None:
            _check_gs_metric(refit_metric_trailing, cols)
        if refit_metric is None and refit_metric_trailing is None:
            raise GrammarError(
                "refit_gauss_seidel is a sweep order for the metric-aware block-scale "
                "refit, and without refit_metric no such refit runs: the plain "
                "least squares is already per-block exact"
            )
        in_use = active_refit_metrics
        if in_use and all(m.ndim == 1 for m in in_use):
            raise GrammarError(
                "refit_gauss_seidel needs a metric that couples the blocks. A 1-D "
                f"refit_metric ({tuple(in_use[0].shape)}) is separable: each "
                "16-column block's step is already its joint minimiser, so a "
                "sequential sweep computes exactly the parallel one's numbers and "
                "the flag would name an arm that changed nothing"
            )
        if scale_plane is not ScalePlaneKind.LUT:
            raise GrammarError(
                f"refit_gauss_seidel sweeps the LUT plane's per-{half} block scales; "
                f"the {scale_plane.name} plane has no block sweep to order "
                "(CHANNEL's row scales are independent under H and its refit is "
                "already the exact minimiser), so this would be silently ignored"
            )
    if refit_lut_exact:
        # The exact fit is a different SOLVER for one objective: the weighted
        # k-median ``_fit_lut`` already states.  It changes what the refit's
        # table is, so it needs a refit to run and a table for that refit to
        # choose; off the LUT plane there is no table, and at ``scale_refit=0``
        # the amax plane is written byte for byte and no fit is re-run.  Refuse
        # each rather than accept a flag that names an arm that did nothing --
        # exactly what ``refit_gauss_seidel`` refuses above, for the same reason.
        if scale_plane is not ScalePlaneKind.LUT:
            raise GrammarError(
                f"refit_lut_exact solves the LUT plane's sixteen-entry table fit "
                f"exactly; the {scale_plane.name} plane has no such table, so this "
                "would be silently ignored"
            )
        if scale_refit == 0:
            raise GrammarError(
                "refit_lut_exact chooses the table a scale REFIT fits, and "
                "scale_refit=0 runs none: the amax plane is written byte for byte "
                "and the argument would be silently ignored"
            )
    if refit_coupled_landing is True:
        refit_coupled_landing = "every"
    if refit_coupled_landing not in (False, "every", "trailing"):
        raise GrammarError(
            f"refit_coupled_landing={refit_coupled_landing!r}: expected False, True "
            "(every pass's refit) or 'trailing' (the last refit only)"
        )
    if refit_coupled_landing:
        # Same three refusals as the sweep, for the same reason: under no
        # metric there is no coupled quadratic; under a 1-D one the blocks are
        # independent and nearest-in-linear is already each block's
        # conditional minimiser; on CHANNEL there is one scale per row and no
        # block.
        # Which metrics actually run, not which argument was passed: #75's
        # schedule puts a coupled metric on the TRAILING pass behind 1-D inner
        # ones, and reading refit_metric alone would refuse
        # refit_coupled_landing="trailing" -- the one arm the schedule exists
        # to express.  Both gates read the shared active schedule; trailing
        # mode restricts admission to its last metric rather than any inner one.
        in_use = (active_refit_metrics[-1:] if refit_coupled_landing == "trailing"
                  else active_refit_metrics)
        if not in_use:
            raise GrammarError(
                "refit_coupled_landing re-assigns the LUT plane's blocks under the "
                "metric-aware refit, and without refit_metric no such refit runs: "
                "the plain landing is already per-block exact"
            )
        if all(m.ndim == 1 for m in in_use):
            raise GrammarError(
                "refit_coupled_landing needs a metric that couples the blocks. A 1-D "
                f"refit_metric ({tuple(in_use[0].shape)}) is separable: nearest-"
                "in-linear is already each block's conditional minimiser, so the "
                "coupled sweep moves nothing and the flag would name an arm that "
                "changed nothing"
            )
        if scale_plane is not ScalePlaneKind.LUT:
            raise GrammarError(
                f"refit_coupled_landing re-assigns the LUT plane's per-{half} block "
                f"scales; the {scale_plane.name} plane has no table to assign into, "
                "so this would be silently ignored"
            )
    if _LUT_LANDING != "table":
        # A ceiling read (``lut_landing``, issue #50) is only a ceiling on the
        # thing it removes.  Off the LUT plane there is no table to remove; with
        # no metric the plain path is left literally untouched so that a
        # weights-only encode stays byte for byte what it was; and under a
        # rotation or fitted diagonals the sink's reconstruction is of ``work``
        # and not of the weight, so the number would be read in the wrong space.
        # Refuse each rather than return a number that means something else.
        if scale_plane is not ScalePlaneKind.LUT:
            raise GrammarError(
                f"lut_landing removes the LUT plane's sixteen-entry table; the "
                f"{scale_plane.name} plane has none, so this would be silently ignored"
            )
        if refit_metric is None and refit_metric_trailing is None:
            raise GrammarError(
                "lut_landing is implemented for the metric-aware LUT refit; the "
                "plain least squares path is deliberately unchanged, so without "
                "refit_metric this would be silently ignored"
            )
        if rotation is not RotationState.NONE or with_diagonals or diagonals is not None:
            raise GrammarError(
                "lut_landing's sink records the reconstruction of the WORKING "
                "matrix; under a rotation or fitted diagonals that is not the "
                "weight, and the ceiling would be read in the wrong space"
            )
        if scale_refit == 0:
            raise GrammarError(
                "lut_landing changes where a scale REFIT lands, and scale_refit=0 "
                "runs none: the amax plane is written byte for byte and the "
                "context would be silently ignored"
            )
    if scale_refit == 0 and (refit_metric is not None
                              or refit_metric_trailing is not None
                              or refit_reach_floor):
        named = ("refit_metric_trailing" if refit_metric is None and refit_metric_trailing is not None
                 else "refit_metric" if refit_metric is not None else "refit_reach_floor")
        raise GrammarError(
            f"{named} shapes the scale refit, and scale_refit=0 runs none: "
            f"the amax plane is written byte for byte and the argument "
            f"would be silently ignored"
        )
    schedule = _Schedule(
        rates=rates, rows=rows, arity=arity, body=body, body_dtype=body_dtype,
        vectors=vectors, forests=forests, code=code, completion=completion, span=span,
        window_codes=window_codes, window_bits=window_bits, window_table_key=window_table_key,
        ldl_block=ldl_block, reach_floor=refit_reach_floor,
    )
    planes = (anchors, body_bits, completion_bits, codes)
    ldlq_target = None
    units = None
    ldlq_base = work.float() if ldl is not None else None
    def current_scale_compact() -> "tuple[torch.Tensor, int]":
        # The per-position scale in its compact block representation when each
        # block sits inside one row (``cols % scale_block == 0``), avoiding a
        # full ``[rows, cols]`` expansion across the pass.
        if scale_plane is ScalePlaneKind.CHANNEL:
            return (channel_rows.float() * float(global_scale)).view(rows, 1), 1
        scale_block = group if scale_plane is ScalePlaneKind.MX else half
        if cols > 0 and scale_block > 1 and cols % scale_block == 0 and effective.numel() == rows * (cols // scale_block):
            return effective.reshape(rows, cols // scale_block), scale_block
        return current_scale(), 1

    passes = max(scale_refit, 1)
    for p in range(passes):
        # The schedule (issue #75): inner refits minimise ``refit_metric``,
        # the trailing one ``refit_metric_trailing`` when set.  At
        # ``scale_refit=1`` the single refit IS the trailing one.
        last = scale_refit > 0 and p == passes - 1
        metric_now = (refit_metric_trailing if last and refit_metric_trailing is not None
                      else refit_metric)
        # The scale the trellis quantises against: a CHANNEL plane's ``[rows,
        # 1]`` row scale, or a block plane's compact ``[rows, cols // sr]``
        # scale (or full ``[rows, cols]`` when a block straddles rows).
        scale, scale_repeat = current_scale_compact()
        # One trellis weight per scale entry, normalised to the column's
        # loudest position so the fp32 path costs stay O(1); a per-column
        # constant moves no argmin.  Under CHANNEL every column shares the
        # row scale; under a compact block plane every column in a block
        # shares the block's scale, so normalising the compact table is
        # bit-identical to normalising the expanded ``[rows, cols]`` matrix.
        if row_weight is None:
            weights = ((scale / scale.amax(dim=0, keepdim=True)) ** 2
                       if trellis_weighting == "scale" else None)
        elif trellis_weighting == "scale":
            combined = scale.double().square().mul_(row_weight32[:, None])
            weights = combined.div_(combined.amax(dim=0)).float().clamp_min_(torch.finfo(torch.float32).tiny)
            del combined
        else:
            weights = row_weight32[:, None].expand_as(scale)
        # The pass writes ``planes`` on the final pass only; earlier passes
        # are immediately overwritten after the scale refit and need only
        # ``units`` (and ``ldlq_target`` under a reach floor).
        need_planes = p == passes - 1
        units, ldlq_target = yield _Pass(
            schedule, work if ldl is None else ldlq_base, scale, weights, ldl_factor, planes,
            need_planes=need_planes, scale_repeat=scale_repeat,
        )
        if scale_refit == 0:
            break
        if scale_plane is ScalePlaneKind.CHANNEL:
            from .scale_channel import refit_channel_scale

            floor = None
            if refit_reach_floor:
                if body_reach is None:
                    raise GrammarError("a reach floor needs the body's reach; none was computed")
                # The target the trellis actually saw this pass -- W without
                # LDLQ, the compensated target with it, which is the one that
                # can walk out past the table's last entry.
                seen = work.float() if ldlq_target is None else ldlq_target
                floor = ((seen.abs() / body_reach).amax(dim=1) if isinstance(body_reach, torch.Tensor)
                         else seen.abs().amax(dim=1) / body_reach)
            if _batched or metric_now is not None:
                request = _ChannelRefit(work, units, channel_rows, global_scale, metric_now, floor, final=last)
                channel_rows, effective_rows = ((yield request) if _batched
                                                else _run_channel_refits([request])[0])
            else:
                channel_rows, effective_rows = refit_channel_scale(
                    work, units, channel_rows, global_scale, floor=floor, final=last)
        elif scale_grid == "po2":
            words, effective = _refit_scales_mx(work, units, half, words, effective, metric=metric_now)
            table_bytes, refine, global_scale = _po2_lut(words)
        elif scale_plane is ScalePlaneKind.LUT:
            refit_kwargs = dict(
                metric=metric_now, gauss_seidel=refit_gauss_seidel,
                exact_fit=refit_lut_exact,
                # The source-basis row factors (tessera#231): with segment-2a
                # diagonals the metric-aware objective weights row r by
                # sv_r^2.  Per-row decisions cancel the factor; the shared
                # sixteen-entry table does not, so the refit is told.  An
                # output Fisher weight is told on both refits; without one the
                # plain refit stays the balanced-coordinate fit it always was.
                row_weight=(
                    row_weight32 if row_weight32 is not None
                    else None if fitted is None or metric_now is None
                    else fitted.sv.to(device=device, dtype=torch.float32).pow(2)
                ),
                coupled_landing=(
                    refit_coupled_landing == "every"
                    or (refit_coupled_landing == "trailing" and last)
                ),
            )
            if _batched and _LUT_LANDING == "table":
                table_bytes, refine, effective = yield from _refit_scales_lut_steps(
                    work, units, half, table_bytes, refine, effective, global_scale,
                    **refit_kwargs,
                )
            else:
                table_bytes, refine, effective = _refit_scales_lut(
                    work, units, half, table_bytes, refine, effective, global_scale,
                    **refit_kwargs,
                )
        elif scale_plane is ScalePlaneKind.MX:
            base_byte, effective = _refit_scales_mx(
                work, units, group, base_byte, effective, metric=metric_now,
            )
        else:
            base_byte, refine, effective = _refit_scales(
                work, units, group, half, base_byte, refine, effective
            )
    del ldlq_base
    # The plane may have moved after the last pass, and release below may still
    # move codes.  ``sse`` is computed once, at the end, from the planes and
    # codes the unit actually returns.
    release_index = torch.zeros(0, dtype=torch.long, device=device)
    release_code = torch.zeros(0, dtype=torch.long, device=device)
    if released_positions:
        # Release overrides codes, so a window body that releases stores them.
        codes = schedule.window_index[anchors] if codes is None else codes
        scale = current_scale()
        values = grid_value_table(grid, device)
        decoded = values[codes] * scale
        release_index = _canonical_release_order(
            decoded, cols, superblock, released_positions
        )
        flat_t = (work.reshape(-1))[release_index]
        flat_s = (scale.reshape(-1))[release_index]
        best = ((flat_t / flat_s).unsqueeze(1) - values.unsqueeze(0)) ** 2
        release_code = best.argmin(dim=1)
        codes.reshape(-1)[release_index] = release_code
        units = None
        final_scale, final_scale_repeat = scale, 1
    else:
        final_scale, final_scale_repeat = current_scale_compact()

    # ``sse``, and it means ONE thing: the unweighted squared error of this
    # unit's reconstruction against the weight it was built from, in the
    # weight's own units, over the planes and codes the unit returns.
    #
    # It used to mean three.  The trellis total is in per-half *normalised*
    # units and is the WEIGHTED sum when ``trellis_weighting="scale"`` -- the
    # shipping setting -- so the same weights reported 444.11 unweighted and
    # 138.08 weighted; the refit branch replaced it with an unweighted
    # normalised sum, whose units move with every refit; and neither was
    # recomputed after release, which mutates ``codes``, so what came back was
    # the error of an encoding the unit no longer held.  Weight space is the
    # one form that does not drift: it is what ``trellis_weighting="scale"``
    # and the plain refit both minimise, and it is the axis the LDLQ receipt's
    # own ``plain`` column is measured on, so the diagnostic and the receipt
    # now speak about the same quantity.
    #
    # "The weight's own units" includes the S5 transforms (tessera#230):
    # ``work`` is the BALANCED matrix, and for a balanced error E the
    # source-weight error is ``Dv E Du R^T``, so the diagonal factors must be
    # multiplied back or the number depends on the balancing gauge (the
    # issue's sv=2 witness read exactly 4x low).  The remaining rotation is
    # blockwise-orthogonal and moves no Frobenius norm, so undoing the
    # diagonals on the error IS the source-space number, without paying a
    # rotation round trip whose only effect is its own rounding.
    #
    # Diagnostic, not wire: no plane carries it, ``unit_artifact`` parses one
    # back as 0.0, and no artifact byte depends on it.
    if units is None:
        units = (
            vectors_1d[codes] if arity == 1
            else vectors[codes].permute(0, 2, 1).reshape(rows, cols)
        )
    if final_scale_repeat > 1:
        reconstructed = (
            units.reshape(rows, cols // final_scale_repeat, final_scale_repeat)
            * final_scale.unsqueeze(-1)
        ).reshape(rows, cols)
    else:
        reconstructed = units * final_scale
    if _verification_scales is not None:
        # Keep the compact scale that priced the final codes, including releases.
        _verification_scales.append((final_scale, final_scale_repeat))
    if _objective is not None:
        _objective.append(_encoder_objective(work, reconstructed, fitted, trailing_metric, row_weight))
    error = work - reconstructed
    if fitted is not None:
        error = undo_diagonals(error, fitted)
    squared_error = (error ** 2).sum()
    if nonfinite is not None:
        # The first unit reads the whole batch flag with its nonnegative SSE.
        squared_error.masked_fill_(nonfinite, -1)
    if _deferred_sse is not None:
        _deferred_sse.append(squared_error)
        sse = 0.0
    else:
        sse = float(squared_error)
        if sse == -1:
            raise _invalid_cost(body)

    if _LUT_LANDING_SINK is not None:
        # Debug-only, floats out, no byte in.  In a non-default landing mode
        # the returned unit's scale plane is NOT what this encode built, so the
        # reconstruction has to travel out of band or the caller scores bytes
        # the run never held.  It is recorded in ``"table"`` mode too, so a
        # control arm can prove it equals ``stock_dequant`` of the same unit
        # before any ceiling arm is believed.
        _LUT_LANDING_SINK["mode"] = _LUT_LANDING
        _LUT_LANDING_SINK["serialisable"] = _LUT_LANDING == "table"
        _LUT_LANDING_SINK["work_reconstruction"] = reconstructed.detach().clone()

    return EncodedUnit(
        rates=rates,
        anchors=anchors,
        codes=codes,
        body_bits=body_bits,
        completion_bits=completion_bits,
        scale_base=base_byte,
        scale_refine=refine,
        release_index=release_index,
        release_code=release_code,
        sse=sse,
        rotation=rotation,
        rotation_block=rotation_block,
        diagonals=fitted,
        group=group,
        half=half,
        completion_limit=completion,
        scale_refit=scale_refit,
        span=span,
        scale_plane=scale_plane,
        scale_lut=table_bytes,
        scale_grid=scale_grid, body_recipe="shaped-l14" if scale_grid is not None else None,
        scale_global=global_scale,
        body=body,
        window_bits=window_bits,
        window_codes=None if window_codes is None else window_codes.clone(),
        scale_rows=channel_rows,
        window_seed=reach_seed,
        window_sigma=reach_window_sigma,
        channel_sigma=reach_channel_sigma,
        table_reach=table_reach,
    )


@dataclass(eq=False)
class _Schedule:
    """What every unit of a batch shares in a pass, and what is derived from it.

    Each unit's ``_encode_unit_steps`` builds one from the same shared
    arguments -- one grid and forests, one rate schedule, one body, one
    ``ldl_block`` -- so they are equal by construction, and ``key`` is where
    that construction is asserted rather than assumed.  ``_run_pass`` reads
    the lead unit's, which is why the tables and column indices below are
    built once per batch and kept across its passes.
    """

    rates: "tuple[int, ...]"
    rows: int
    arity: int
    body: BodyKind
    body_dtype: torch.dtype
    vectors: torch.Tensor
    forests: dict
    code: ConvCode
    completion: "int | None"
    span: int
    window_codes: "torch.Tensor | None"
    window_bits: int
    window_table_key: "tuple | None"
    ldl_block: int
    reach_floor: bool

    def __post_init__(self):
        self._columns: dict = {}
        self._tcq: dict = {}

    @functools.cached_property
    def key(self) -> tuple:
        """Everything two units' passes must share to run as one."""
        return (len(self.rates), self.rows, self.arity, self.body, self.body_dtype,
                tuple((rate, id(forest)) for rate, forest in sorted(self.forests.items())),
                self.code, self.completion, self.span, self.window_bits,
                self.window_table_key, self.ldl_block, self.reach_floor)

    def same_schedule_as(self, other: "_Schedule") -> bool:
        """Check schedule metadata plus actual ``vectors`` and ``window_codes`` compatibility."""
        if self.key != other.key:
            return False
        if self.vectors is not other.vectors:
            if (self.vectors.shape != other.vectors.shape
                    or self.vectors.dtype != other.vectors.dtype
                    or self.vectors.device != other.vectors.device
                    or not torch.equal(self.vectors, other.vectors)):
                return False
        if self.window_codes is not other.window_codes:
            if (self.window_codes is None) != (other.window_codes is None):
                return False
            if self.window_codes is not None and (
                    self.window_codes.shape != other.window_codes.shape
                    or self.window_codes.dtype != other.window_codes.dtype
                    or self.window_codes.device != other.window_codes.device
                    or not torch.equal(self.window_codes, other.window_codes)):
                return False
        return True

    @functools.cached_property
    def window_index(self) -> torch.Tensor:
        # The table as indices, once: a pass reads a state's code through it
        # at every span, and converting the stored uint8/int32 table there
        # made a fresh copy per span and rate.
        return self.window_codes.long()

    @functools.cached_property
    def window_decoded(self) -> torch.Tensor:
        # Each state's reconstruction, ``[2^L, arity]``: a pass decodes its
        # states through it with one gather and never builds int64 codes.
        return self.vectors[self.window_index]

    @functools.cached_property
    def window_vectors(self) -> object:
        vectors = self.vectors
        if (vectors.device.type == "cuda" and self.arity == 2
                and self.window_codes.dtype == torch.uint8 and vectors.shape[0] == 256):
            from .window_viterbi import IndexedWindowTable

            return IndexedWindowTable.from_codes(self.window_codes, vectors)
        return self.window_decoded

    def columns_of(
        self, lo: int, hi: int, present: int
    ) -> "tuple[slice | torch.Tensor, slice | torch.Tensor | None, int]":
        """The columns of rate ``present`` in ``[lo, hi)``: global, local to ``lo``, count.

        Computed once from the schedule instead of by a ``torch.nonzero`` per
        block per pass: the schedule is static, so the index is too, and
        ``nonzero`` is a device-to-host sync -- one per LDLQ block per rate per
        pass, which on the campaign's shapes was several hundred a unit
        (tessera#385).  The indices are exactly what ``nonzero`` returned:
        ascending, one per column whose rate is ``present`` inside the
        half-open range.  Columns forming an ascending arithmetic progression
        -- uniform-rate runs (step 1) and half-integer Bresenham mixes such as
        E4M3@896 (step 2) -- are a ``slice``: the same columns, read and
        written as a view, with no index gather and no index scatter.  A local
        ``None`` is the whole range.
        """
        key = (lo, hi, present)
        found = self._columns.get(key)
        if found is None:
            listed = [i for i in range(lo, hi) if self.rates[i] == present]
            slc = _constant_stride_slice(listed)
            if slc is not None:
                local = slice(slc.start - lo, slc.stop - lo, slc.step)
                if local.start == 0 and local.stop == hi - lo and local.step in (None, 1):
                    local = None
                found = (slc, local, len(listed))
            else:
                picked = torch.tensor(listed, dtype=torch.long, device="cpu")
                device = self.vectors.device
                # Through pinned memory on CUDA, so the upload is enqueued and
                # the host moves on.  A pageable host tensor copied to the
                # device ends in a stream sync (the buffer must outlive the
                # copy), and that sync would be where the pass stalled.
                # Same indices either way.
                upload = ((lambda t: t.pin_memory().to(device, non_blocking=True))
                          if device.type == "cuda" else (lambda t: t.to(device)))
                found = (upload(picked), upload(picked - lo), len(listed))
            self._columns[key] = found
        return found

    def tcq_rate(self, present: int) -> "tuple[AnchorForest, int, torch.Tensor]":
        """A rate's forest, completion level and reachable codes.

        At level 0 -- every rung at its body cap -- each anchor reaches one
        code, kept as the 1-D ``[n_anchors]`` table the codes are read from.
        """
        found = self._tcq.get(present)
        if found is None:
            picked = self.forests[present]
            level, codes = _tcq_codes(picked, self.completion, self.vectors.device)
            reachable = codes[:, 0].contiguous() if level == 0 else codes
            found = self._tcq[present] = (picked, level, reachable)
        return found

    def tcq_anchor_vectors(self, present: int) -> torch.Tensor:
        """Composed ``vectors[reachable]`` for a level-0 rate (one gather instead of two)."""
        key = ("av", present)
        found = self._tcq.get(key)
        if found is None:
            _, _, reachable = self.tcq_rate(present)
            av = self.vectors[reachable]
            found = self._tcq[key] = av.squeeze(1) if self.arity == 1 else av
        return found


@dataclass(frozen=True, eq=False)
class _Pass:
    """One unit's trellis pass, as ``_encode_unit_steps`` yields it.

    ``base`` is the ``[rows, cols]`` matrix the pass quantises: the working
    weight, or its fp32 copy under LDLQ.  ``scale`` is a CHANNEL plane's
    ``[rows, 1]`` row scale, a compact block plane's ``[rows, cols // scale_repeat]``
    scale, or a full ``[rows, cols]`` position scale, and ``weights`` (the
    trellis weighting, or ``None``) has its shape.  ``ldl`` is the fp32 LDL
    factor or ``None``.  ``planes`` are the unit's own ``(anchors, body_bits,
    completion_bits, codes)``, which the pass rewrites when ``need_planes`` is
    True; a window body's ``codes`` is ``None`` (``EncodedUnit.codes``).
    """

    schedule: _Schedule
    base: torch.Tensor
    scale: torch.Tensor
    weights: "torch.Tensor | None"
    ldl: "torch.Tensor | None"
    planes: tuple
    need_planes: bool = True
    scale_repeat: int = 1

    def same_pass_as(self, other: "_Pass") -> bool:
        return (
            self.schedule.same_schedule_as(other.schedule)
            and self.base.device == other.base.device
            and self.base.shape == other.base.shape
            and self.scale.shape == other.scale.shape
            and (self.weights is None) == (other.weights is None)
            and (self.ldl is None) == (other.ldl is None)
            and self.need_planes == other.need_planes
            and self.scale_repeat == other.scale_repeat
        )


#: The CUDA caching allocator's block granule in bytes: a fresh tensor starts
#: on one.  It is a multiple of the CPU allocator's 64-byte alignment.
_ALLOC_GRANULE = 512

#: The bytes one temporary of ``_run_pass``'s window epilogue may hold.  It
#: bounds scratch and nothing else: every slab size writes the same values
#: (``tests/test_window_body.py`` pins it), so it trades launches for memory.
#: A slab holds at most two temporaries at once (a gather and its arity-2
#: reshape), so the epilogue's scratch is at most 2 x 64 MiB = 128 MiB: half
#: of the 256 MB that tessera#2964 allows it.  An lm_head [248320, 2048]
#: takes 61 slabs; a unit of 4096 x 2048 positions takes one.
_WINDOW_EPILOGUE_BYTES = 1 << 26


def _pitched(count: int, rows: int, cols: int, device) -> torch.Tensor:
    """``[count, rows, cols]`` fp32 whose every ``[rows, cols]`` slab starts on a granule.

    Slab ``i`` has the strides and the alignment of ``torch.empty(rows,
    cols)``, so a matmul or reduction that reads or writes it is the call the
    unit makes alone.  A contiguous stack would start slab ``i`` wherever
    ``i * rows * cols`` floats fall, and a BLAS or a reduction may choose its
    kernel, and with it the summation order, from operand alignment.
    """
    pitch = -(-rows * cols * 4 // _ALLOC_GRANULE) * _ALLOC_GRANULE // 4
    return torch.empty(count * pitch, dtype=torch.float32, device=device).as_strided(
        (count, rows, cols), (pitch, cols, 1))


def _run_pass(passes: "list[_Pass]", nonfinite, *, _cache: "dict | None" = None) -> list:
    """Run one trellis pass for a batch of units, the units stacked on a leading axis.

    This is the per-unit pass -- LDLQ blocks last to first, each block's
    reconstruction residual pushed into the blocks still to come -- written
    over ``[B, rows, n]`` tensors.  Every elementwise op, gather and scatter
    runs once for the batch and computes each unit's elements exactly as the
    unit's own op would.  Two steps run per unit, at the unit's own shapes,
    strides and alignment: the LDL feedback (``residual @ ldl_factor``: one
    ``mm`` per unit into ``_pitched`` slabs for contiguous bases when autocast
    is off, ``@`` when autocast is active, and ``empty_like`` slabs when any
    base is non-contiguous, since each unit has its own factor and a matmul's
    summation order is the BLAS's choice) and, above completion level 0,
    ``_completion_choice``.

    The Viterbi is one call per rate on the ``B`` units' columns joined along
    the column axis, ``[rows, B * n]``.  Columns are independent inside both
    trellises (``viterbi_window``, ``viterbi_columns``: the branch metric and
    the min-scan are per column, the traceback is per column), so each unit's
    columns of the joined answer are the columns its own call would return.

    Returns ``(units, ldlq_target)`` per unit: the decoded grid units of the
    pass and, under a reach floor with LDLQ, the target the trellis saw.
    """
    schedules = [p.schedule for p in passes]
    s = schedules[0]
    count, rows, cols, arity = len(passes), s.rows, len(s.rates), s.arity
    uniform_rates = count == 1 or all(sc.rates == s.rates for sc in schedules[1:])
    device = passes[0].base.device
    steps = rows // arity
    need_planes = passes[0].need_planes
    sr = passes[0].scale_repeat
    per_unit = list(zip(*(p.planes for p in passes))) if need_planes else ()
    all_rates = set(s.rates) if uniform_rates else set().union(*(sc.rates for sc in schedules))
    writes_completion = (
        need_planes
        and s.body is BodyKind.TCQ
        and any(s.tcq_rate(r)[2].ndim > 1 for r in all_rates)
    )
    with torch.no_grad():
        bases = [p.base.detach() for p in passes]
        scales = [p.scale.detach() for p in passes]
        ldls = None if passes[0].ldl is None else [p.ldl.detach() for p in passes]
        weights_list = None if passes[0].weights is None else [p.weights.detach() for p in passes]
        mixed_scale = count > 1 and len({sc.dtype for sc in scales}) > 1
        mixed_weights = count > 1 and weights_list is not None and len({w.dtype for w in weights_list}) > 1
        if sr > 1 and (mixed_scale or mixed_weights):
            scales = [sc.repeat_interleave(sr, dim=1) for sc in scales]
            if weights_list is not None:
                weights_list = [w.repeat_interleave(sr, dim=1) for w in weights_list]
            sr = 1
        if count == 1:
            base = bases[0].unsqueeze(0)
            scale = scales[0].unsqueeze(0)
            weights = None if weights_list is None else weights_list[0].unsqueeze(0)
            if need_planes:
                anchors, body_bits, completion_bits, codes = (
                    None if pl is None else pl.unsqueeze(0) for pl in passes[0].planes)
            else:
                anchors = body_bits = completion_bits = codes = None
        else:
            mixed_base = ldls is None and len({b.dtype for b in bases}) > 1
            if mixed_base:
                base = None
            elif _cache is not None and not any(p.base.is_inference() for p in passes):
                base_key = tuple((id(p.base), p.base._version) for p in passes)
                if _cache.get("base_key") == base_key:
                    base = _cache["base"]
                else:
                    base = torch.stack(bases)
                    _cache["base_key"] = base_key
                    _cache["base_refs"] = tuple(p.base for p in passes)
                    _cache["base"] = base
            else:
                base = torch.stack(bases)
            scale = None if mixed_scale else torch.stack(scales)
            weights = None if weights_list is None else torch.stack(weights_list)
            if need_planes:
                anchors = torch.empty((count, steps, cols), dtype=per_unit[0][0].dtype, device=device)
                body_bits = torch.empty((count, steps, cols), dtype=per_unit[1][0].dtype, device=device)
                completion_bits = torch.stack(per_unit[2]) if writes_completion else None
                codes = (None if per_unit[3][0] is None
                         else torch.empty((count, steps, cols), dtype=per_unit[3][0].dtype, device=device))
            else:
                anchors = body_bits = completion_bits = codes = None
        if sr > 1 and ldls is not None and s.ldl_block % sr != 0:
            scale = scale.repeat_interleave(sr, dim=2)
            if weights is not None:
                weights = weights.repeat_interleave(sr, dim=2)
            sr = 1
        row_weights: dict = {}

        def join(x):            # [B, rows, n] -> [rows, B * n], unit-major columns
            return x.permute(1, 0, 2).reshape(rows, count * x.shape[2]).contiguous()

        def split(x):           # [steps, B * n] -> [B, steps, n]
            return x.reshape(x.shape[0], count, x.shape[1] // count).permute(1, 0, 2)

        def joined_weights(which, width):
            if weights is None:
                return None
            if sr > 1:
                if isinstance(which, slice):
                    w_start, w_stop, step_s = which.indices(cols)
                    if step_s == 1 and w_start % sr == 0 and w_stop % sr == 0:
                        b0, b1 = w_start // sr, w_stop // sr
                        return (
                            weights[:, :, b0:b1]
                            .permute(1, 0, 2)
                            .unsqueeze(-1)
                            .expand(rows, count, b1 - b0, sr)
                            .reshape(rows, count * width)
                            .contiguous()
                        )
                    if width == 0:
                        return weights.new_empty(rows, 0)
                    lo_blk = w_start // sr
                    hi_blk = (w_stop - 1) // sr + 1
                    off_start = w_start - lo_blk * sr
                    off_stop = w_stop - lo_blk * sr
                    expanded = weights[:, :, lo_blk:hi_blk].repeat_interleave(sr, dim=2)
                    return join(expanded[:, :, off_start:off_stop:step_s])
                return join(weights[:, :, which // sr])
            if weights.shape[2] > 1:
                return join(weights[:, :, which])
            # A row weight depends only on the call's width.
            found = row_weights.get(width)
            if found is None:
                found = row_weights[width] = join(weights.expand(count, rows, width))
            return found

        def unit_weights(i, which, width):
            if weights is None:
                return None
            if sr > 1:
                if isinstance(which, slice):
                    w_start, w_stop, step_s = which.indices(cols)
                    if step_s == 1 and w_start % sr == 0 and w_stop % sr == 0:
                        return weights[i, :, w_start // sr : w_stop // sr].repeat_interleave(sr, dim=1)
                    if width == 0:
                        return weights.new_empty(rows, 0)
                    lo_blk = w_start // sr
                    hi_blk = (w_stop - 1) // sr + 1
                    off_start = w_start - lo_blk * sr
                    off_stop = w_stop - lo_blk * sr
                    return weights[i, :, lo_blk:hi_blk].repeat_interleave(sr, dim=1)[:, off_start:off_stop:step_s]
                return weights[i, :, which // sr]
            if weights.shape[2] > 1:
                return weights[i, :, which]
            return weights[i].expand(rows, width)

        def decode(c):          # [B, steps, n] codes -> [B, rows, n] grid units
            if arity == 1:
                return s.vectors.squeeze(1)[c]
            return s.vectors[c].permute(0, 1, 3, 2).reshape(count, rows, c.shape[2])

        def decode_anchors(a, rate, width):
            av = s.tcq_anchor_vectors(rate)
            if arity == 1:
                return av[a].reshape(steps, count, width).permute(1, 0, 2)
            return av[a].reshape(steps, count, width, arity).permute(1, 0, 3, 2).reshape(count, rows, width)

        def window_out(lo, hi, into):
            return torch.empty((count, rows, hi - lo), dtype=s.window_decoded.dtype,
                               device=device) if into is None else into

        def window_states(state, rate, unit, which, local, out):
            # ``state`` is ``[b, steps, n]``, units ``unit`` of the batch at
            # columns ``which``.  Its planes (when the pass writes them) and
            # its decoded grid units (into ``out[unit, :, local]``) are written
            # a slab of steps at a time, so no temporary is a whole-state
            # int64: one was 4 GB at lm_head [248320, 2048] (tessera#2964).
            # Every element is computed as it was unsliced.
            b, n = state.shape[0], state.shape[2]
            dst = slice(None) if local is None else local
            chunk = max(1, _WINDOW_EPILOGUE_BYTES // (b * n * max(8, 4 * arity)))
            for r0 in range(0, steps, chunk):
                part = state[:, r0 : r0 + chunk]
                if need_planes:
                    anchors[unit, r0 : r0 + chunk, which] = part.to(anchors.dtype)
                    body_bits[unit, r0 : r0 + chunk, which] = (part & ((1 << rate) - 1)).to(s.body_dtype)
                out[unit, r0 * arity : (r0 + chunk) * arity, dst] = (
                    s.window_decoded[part].permute(0, 1, 3, 2).reshape(b, -1, n))

        def trellis_per_unit(targets, lo, hi, unit_targets=None, into=None):
            block_rates = sorted(set().union(*(sc.rates[lo:hi] for sc in schedules)))
            rate_groups = []
            for rate in block_rates:
                active = []
                t_parts = []
                w_parts = []
                for i in range(count):
                    which_i, local_i, width_i = schedules[i].columns_of(lo, hi, rate)
                    if width_i == 0:
                        continue
                    active.append((i, which_i, local_i, width_i))
                    t_parts.append(targets[i] if local_i is None else targets[i, :, local_i])
                    if weights is not None:
                        w_parts.append(unit_weights(i, which_i, width_i))
                sub = t_parts[0].contiguous() if len(t_parts) == 1 else torch.cat(t_parts, dim=1).contiguous()
                sub_w = (
                    None if weights is None
                    else (w_parts[0].contiguous() if len(w_parts) == 1 else torch.cat(w_parts, dim=1).contiguous())
                )
                rate_groups.append((rate, active, sub, sub_w))

            if s.body is BodyKind.WINDOW:
                states = _run_group(
                    [(rate, sub, sub_w) for rate, _, sub, sub_w in rate_groups],
                    s, nonfinite,
                )
                out = window_out(lo, hi, into)
                for (rate, active, _, _), state in zip(rate_groups, states):
                    offset = 0
                    for i, which_i, local_i, width_i in active:
                        window_states(state[:, offset : offset + width_i].unsqueeze(0), rate,
                                      slice(i, i + 1), which_i, local_i, out)
                        offset += width_i
                return out

            block_codes = (
                None if need_planes
                else torch.empty((count, steps, hi - lo), dtype=torch.long, device=device)
            )
            for rate, active, sub, sub_w in rate_groups:
                forest, level, reachable = s.tcq_rate(rate)
                a, b, _ = viterbi_columns(
                    sub, forest, s.code, level, span=s.span, weights=sub_w, want_sse=False, nonfinite=nonfinite,
                )
                if need_planes:
                    offset = 0
                    for i, which_i, _, width_i in active:
                        anchors[i, :, which_i] = a[:, offset : offset + width_i]
                        body_bits[i, :, which_i] = b[:, offset : offset + width_i].to(s.body_dtype)
                        offset += width_i
                if reachable.ndim == 1:
                    offset = 0
                    for i, which_i, local_i, width_i in active:
                        part_codes = reachable[a[:, offset : offset + width_i]]
                        if need_planes:
                            codes[i, :, which_i] = part_codes
                        else:
                            dst = slice(None) if local_i is None else local_i
                            block_codes[i, :, dst] = part_codes
                        offset += width_i
                    continue
                per_code = s.vectors[reachable]
                offset = 0
                for i, which_i, local_i, width_i in active:
                    a_i = a[:, offset : offset + width_i]
                    t_i = (
                        (unit_targets[i] if local_i is None else unit_targets[i][:, local_i])
                        if unit_targets is not None
                        else sub[:, offset : offset + width_i]
                    ).contiguous().reshape(steps, arity, width_i).permute(0, 2, 1).unsqueeze(2)
                    w_i = (
                        None if weights_list is None
                        else (
                            (weights_list[i][:, which_i] if weights_list[i].shape[1] > 1
                             else weights_list[i].expand(rows, width_i))
                            if mixed_weights
                            else sub_w[:, offset : offset + width_i]
                        ).contiguous()
                    )
                    c_i = _completion_choice(t_i, per_code[a_i], w_i, steps, arity)
                    if need_planes:
                        completion_bits[i, :, which_i] = c_i
                        codes[i, :, which_i] = reachable[a_i, c_i]
                    else:
                        dst = slice(None) if local_i is None else local_i
                        block_codes[i, :, dst] = reachable[a_i, c_i]
                    offset += width_i
            return decode(codes[:, :, lo:hi] if need_planes else block_codes)

        def trellis(targets, lo, hi, unit_targets=None, into=None):
            if not uniform_rates:
                return trellis_per_unit(targets, lo, hi, unit_targets=unit_targets, into=into)
            # One Viterbi per rate on ``targets``, the ``[B, rows, hi - lo]``
            # columns ``[lo, hi)``: a mixed-rate schedule is a partition of
            # columns and not a harder problem.  Encoding a range is
            # bit-identical to the same columns of a full pass, which is all
            # LDLQ needs from the trellis.  Returns the decoded ``[B, rows,
            # hi - lo]`` grid units for this range; a window body writes them
            # into ``into`` when the caller passes one.
            present_cols = [(rate, *s.columns_of(lo, hi, rate)) for rate in sorted(set(s.rates[lo:hi]))]

            def joined(local):
                return join(targets if local is None else targets[:, :, local])

            if s.body is BodyKind.WINDOW:
                states = _run_group(
                    [(rate, joined(local), joined_weights(which, width))
                     for rate, which, local, width in present_cols],
                    s, nonfinite,
                )
                out = window_out(lo, hi, into)
                for (rate, which, local, _), state in zip(present_cols, states):
                    window_states(split(state), rate, slice(None), which, local, out)
                return out

            if not need_planes and len(present_cols) == 1 and present_cols[0][2] is None:
                rate, which, local, width = present_cols[0]
                forest, level, reachable = s.tcq_rate(rate)
                if reachable.ndim == 1:
                    sub, sub_w = joined(local), joined_weights(which, width)
                    a, _, _ = viterbi_columns(
                        sub, forest, s.code, level, span=s.span, weights=sub_w, want_sse=False, nonfinite=nonfinite,
                    )
                    return decode_anchors(a, rate, width)

            block_codes = (
                None if need_planes
                else torch.empty((count, steps, hi - lo), dtype=torch.long, device=device)
            )
            uniform_decoded = None
            for rate, which, local, width in present_cols:
                forest, level, reachable = s.tcq_rate(rate)
                sub, sub_w = joined(local), joined_weights(which, width)
                a, b, _ = viterbi_columns(
                    sub, forest, s.code, level, span=s.span, weights=sub_w, want_sse=False, nonfinite=nonfinite,
                )
                if need_planes:
                    anchors[:, :, which] = split(a)
                    body_bits[:, :, which] = split(b.to(s.body_dtype))
                if reachable.ndim == 1:
                    # One reachable descendant: the choice is index 0 whatever
                    # the metric says, and ``completion_bits`` stays zero.
                    if need_planes:
                        codes[:, :, which] = split(reachable[a])
                        if len(present_cols) == 1 and local is None:
                            uniform_decoded = decode_anchors(a, rate, width)
                    else:
                        dst = slice(None) if local is None else local
                        block_codes[:, :, dst] = split(reachable[a])
                    continue
                per_code = s.vectors[reachable]               # [n_anchors, D, arity]
                c_bits = torch.cat([
                    _completion_choice(
                        (
                            (unit_targets[i] if local is None else unit_targets[i][:, local])
                            if unit_targets is not None
                            else sub[:, i * width : (i + 1) * width]
                        ).contiguous().reshape(steps, arity, width).permute(0, 2, 1).unsqueeze(2),
                        per_code[a[:, i * width : (i + 1) * width]],
                        (
                            None if weights_list is None
                            else (
                                (weights_list[i][:, which] if weights_list[i].shape[1] > 1
                                 else weights_list[i].expand(rows, width))
                                if mixed_weights
                                else sub_w[:, i * width : (i + 1) * width]
                            ).contiguous()
                        ),
                        steps, arity,
                    )
                    for i in range(count)
                ], dim=1)
                if need_planes:
                    completion_bits[:, :, which] = split(c_bits)
                    codes[:, :, which] = split(reachable[a, c_bits])
                else:
                    dst = slice(None) if local is None else local
                    block_codes[:, :, dst] = split(reachable[a, c_bits])
            if uniform_decoded is not None:
                return uniform_decoded
            return decode(codes[:, :, lo:hi] if need_planes else block_codes)

        # What each unit gets back starts on a granule too: its refit reduces
        # over it, and a reduction may vectorise its loads by alignment.
        ldlq_target = None
        if ldls is None:
            units = _pitched(count, rows, cols, device)
            if base is None or scale is None:
                unit_targets = [
                    (b / sc) if sr == 1 else (b.reshape(rows, cols // sr, sr) / sc.unsqueeze(-1)).reshape(rows, cols)
                    for b, sc in zip(bases, scales)
                ]
                targets = torch.stack(unit_targets)
            elif sr > 1:
                unit_targets = None
                targets = (base.reshape(count, rows, cols // sr, sr) / scale.unsqueeze(-1)).reshape(count, rows, cols)
            else:
                unit_targets = None
                targets = base / scale
            decoded = trellis(targets, 0, cols, unit_targets=unit_targets, into=units)
            if decoded is not units:        # TCQ decodes into its own tensor
                units.copy_(decoded)
        else:
            block = s.ldl_block
            contiguous_base = all(b.is_contiguous() for b in bases)
            autocast_active = (
                torch.amp.is_autocast_available(device.type)
                and torch.is_autocast_enabled(device.type)
            )
            units = (_pitched(count, rows, cols, device) if contiguous_base
                     else [torch.empty_like(b) for b in bases])
            residual = (_pitched(count, rows, cols, device) if contiguous_base
                        else [torch.empty_like(b) for b in bases])
            feedback = None if autocast_active else _pitched(count, rows, block, device)
            residual_rows = residual.unbind() if contiguous_base else residual
            feedback_rows = () if feedback is None else feedback.unbind()
            if s.reach_floor:
                ldlq_target = (_pitched(count, rows, cols, device) if contiguous_base
                               else [torch.empty_like(b) for b in bases])
            # ``cols % ldl_block`` is refused per unit, so no block is short.
            for stop in range(cols, 0, -block):
                start = stop - block
                block_target = base[:, :, start:stop]
                if stop < cols:
                    if autocast_active:
                        fb = [
                            r[:, stop:] @ ldl_i[stop:, start:stop]
                            for r, ldl_i in zip(residual_rows, ldls)
                        ]
                        block_target = block_target + torch.stack(fb)
                    else:
                        for r, ldl_i, out in zip(residual_rows, ldls, feedback_rows):
                            torch.mm(r[:, stop:], ldl_i[stop:, start:stop], out=out)
                        block_target = block_target + feedback
                if ldlq_target is not None:
                    if contiguous_base:
                        ldlq_target[:, :, start:stop] = block_target
                    else:
                        for i in range(count):
                            ldlq_target[i][:, start:stop] = block_target[i]
                if scale is not None:
                    unit_targets = None
                    if sr > 1:
                        nb_blk = block // sr
                        sc_c = scale[:, :, start // sr : stop // sr].unsqueeze(-1)
                        targets = (block_target.reshape(count, rows, nb_blk, sr) / sc_c).reshape(count, rows, block)
                    else:
                        block_scale = scale if scale.shape[2] == 1 else scale[:, :, start:stop]
                        targets = block_target / block_scale
                else:
                    block_scales = [sc if sc.shape[1] == 1 else sc[:, start:stop] for sc in scales]
                    unit_targets = [block_target[i] / block_scales[i] for i in range(count)]
                    targets = torch.stack(unit_targets)
                block_units = trellis(targets, start, stop, unit_targets=unit_targets)
                if contiguous_base:
                    units[:, :, start:stop] = block_units
                else:
                    for i in range(count):
                        units[i][:, start:stop] = block_units[i]
                if start > 0:
                    if scale is not None and contiguous_base:
                        if sr > 1:
                            scaled_u = (block_units.reshape(count, rows, nb_blk, sr) * sc_c).reshape(count, rows, block)
                        else:
                            scaled_u = block_units * block_scale
                        if scaled_u.dtype == residual.dtype and base.dtype == residual.dtype:
                            torch.sub(base[:, :, start:stop], scaled_u, out=residual[:, :, start:stop])
                        else:
                            residual[:, :, start:stop] = base[:, :, start:stop] - scaled_u
                    else:
                        for i in range(count):
                            sc_src = scales[i] if scale is None else scale[i]
                            if sr > 1:
                                sc_i = sc_src[:, start // sr : stop // sr].unsqueeze(-1)
                                scaled_i = (block_units[i].reshape(rows, nb_blk, sr) * sc_i).reshape(rows, block)
                            else:
                                sc_i = sc_src if sc_src.shape[1] == 1 else sc_src[:, start:stop]
                                scaled_i = block_units[i] * sc_i
                            r_val = bases[i][:, start:stop] - scaled_i
                            if contiguous_base:
                                residual[i, :, start:stop] = r_val
                            else:
                                residual[i][:, start:stop] = r_val
        if count > 1 and need_planes:
            # A plane the pass did not stack -- completion it does not write, a
            # window body's codes -- has nothing to copy back.
            for planes, stacked in zip(per_unit, (anchors, body_bits, completion_bits, codes)):
                for plane, value in zip(planes, () if stacked is None else stacked):
                    plane.copy_(value)
        return [(units[i], None if ldlq_target is None else ldlq_target[i]) for i in range(count)]


#: ``0`` runs a window span's rate calls one after another on the caller's
#: stream; anything else (the default) runs each on its own CUDA stream.  A
#: measurement control, never a correctness one: the calls are independent and
#: each returns the same states on any stream.
_RATE_STREAMS_ENV = "TESSERA_WINDOW_RATE_STREAMS"

_RATE_STREAMS_LOCAL = threading.local()


def _rate_streams(device: torch.device, count: int) -> "list[torch.cuda.Stream]":
    """``count`` side streams on ``device``, kept per thread and reused.

    Per thread for the reason ``window_viterbi``'s plan cache is: a stream is
    where this thread's rate calls are ordered, and two threads encoding their
    own units must not order their work behind each other's.
    """
    cache = getattr(_RATE_STREAMS_LOCAL, "streams", None)
    if cache is None:
        cache = _RATE_STREAMS_LOCAL.streams = {}
    held = cache.setdefault(device, [])
    while len(held) < count:
        held.append(torch.cuda.Stream(device=device))
    return held[:count]


def _run_group(calls: "list[tuple]", schedule: _Schedule, nonfinite) -> list:
    """Run each rate's joined window call ``(rate, targets, weights)``; return each one's states.

    On CUDA each rate runs on its own side stream, forked from and joined
    back to the caller's stream, and records invalid costs on its own flag.
    The calls are the ones a serial loop makes -- same tensors, same plans,
    same kernels -- and share nothing: each reads its own columns and each
    rate has its own plan (the plan key carries the rate), so the answers are
    the serial loop's answers.

    Allocator ordering across the fork: the inputs were allocated on the
    caller's stream and are read on a side stream, and the answers are the
    reverse, so each is recorded on the stream that reads it; a block is then
    not reused until that stream's reader has run.
    """
    vectors, bits = schedule.window_vectors, schedule.window_bits

    def run(rate, targets, weights, flag):
        state, _ = viterbi_window(targets, vectors, bits, rate, weights=weights,
                                  want_sse=False, nonfinite=flag)
        return state

    lead = calls[0][1]
    if (len(calls) < 2 or not lead.is_cuda
            or os.environ.get(_RATE_STREAMS_ENV, "") == "0"):
        return [run(*call, nonfinite) for call in calls]
    main = torch.cuda.current_stream(lead.device)
    streams = _rate_streams(lead.device, len(calls))
    ready = main.record_event()
    out = []
    flags = []
    for stream, (rate, targets, weights) in zip(streams, calls):
        stream.wait_event(ready)
        targets.record_stream(stream)
        if weights is not None:
            weights.record_stream(stream)
        vectors.record_stream(stream)
        with torch.cuda.stream(stream):
            flag = torch.zeros_like(nonfinite)
            flags.append(flag)
            out.append(run(rate, targets, weights, flag))
    for stream, state, flag in zip(streams, out, flags):
        main.wait_stream(stream)
        nonfinite.logical_or_(flag)
        flag.record_stream(main)
        state.record_stream(main)
    return out


def _drive_in_step(steps: list, nonfinite) -> list:
    """Advance every unit's generator together, running each round's passes as one.

    Every unit runs the same schedule -- the same passes over the same blocks
    at the same rates -- so the generators yield a pass at the same time and
    finish together.  A batch that falls out of step is a bug in that
    construction, and it is refused by name rather than run.
    """
    count = len(steps)
    results: list = [None] * count
    pending: list = [None] * count

    def advance(i, value):
        try:
            pending[i] = steps[i].send(value)
        except StopIteration as stop:
            results[i] = stop.value
            pending[i] = None

    for i in range(count):
        advance(i, None)
    pass_cache: dict = {}
    batch_operations = {_LutFit: _run_lut_fits, _ChannelInit: _run_channel_inits,
                        _ChannelRefit: _run_channel_refits, _FiniteCheck: _run_finite_checks}
    while True:
        live = [i for i in range(count) if pending[i] is not None]
        if not live:
            break
        if len(live) != count:
            raise GrammarError(
                f"batch fell out of step: {count - len(live)} of {count} units "
                "finished while the rest still had trellis passes to make"
            )
        request_type = type(pending[0])
        if any(type(request) is not request_type for request in pending):
            raise GrammarError("batch fell out of step: units requested different encoder operations")
        if request_type is not _Pass:
            answers = batch_operations[request_type](pending)
            for i, answer in enumerate(answers):
                advance(i, answer)
            continue
        for i in live[1:]:
            if not pending[i].same_pass_as(pending[0]):
                raise GrammarError(
                    f"batch fell out of step: unit {i} asked for a different "
                    "trellis pass than unit 0 at the same point of the schedule"
                )
        for i, answer in zip(
            live,
            _run_pass([pending[i] for i in live], nonfinite, _cache=pass_cache),
        ):
            advance(i, answer)
    return results


def _completion_choice(
    want: torch.Tensor, per_pos: torch.Tensor,
    weights: "torch.Tensor | None", steps: int, arity: int,
) -> torch.Tensor:
    """Which descendant each position spends its completion bits on.

    The second rate axis's only decision, in one place.  The completion bits
    choose among the descendants the anchor reaches, under the SAME metric the
    trellis scored the anchor with: per-position weights, summed over the
    tuple's coordinates (``viterbi_columns``' ``sq * wrows``).  At arity 1 the
    sum has one term and a positive scalar cancels in the argmin, which is why
    every artifact written so far is unaffected; at arity > 1 the coordinates
    carry different weights and the unweighted pick is a different code.

    ``per_pos`` is ``[steps, n, D, arity]`` and ``D`` is the reachable set.  At
    ``completion=0`` -- the exporter's default, and every rung at its body cap
    -- ``D`` is 1, the answer is zeros whatever the metric says, and the
    encoder does not call this (tessera#2472).  A fixture at a rung with
    headroom is the only thing that watches it (tessera#143).
    """
    err = (want - per_pos) ** 2
    if weights is not None:
        err = err * weights.reshape(steps, arity, want.shape[1]).permute(0, 2, 1).unsqueeze(2)
    return err.sum(dim=3).argmin(dim=2)
