"""The coset TCQ trellis, fused, on the GPU it is meant to run on.

``encode._TCQPlan.run`` is the definition: an exact Viterbi down every column
over a rate-1/2 convolutional code, where one super-step scores every anchor
of every subset at ``span`` positions, takes the best point per subset, folds
the per-position subset costs with a min-plus convolution over Z/4, and then
adds the folded cost onto a ``2^memory``-state front.  Written as torch ops it
is about forty generic kernels a super-step plus a traceback of the same
length, so a call is tens of thousands of launches whatever its width
(tessera#486: 82 % of a live GLM census row's host samples waited on them).

On CUDA the default is ``csrc/tcq_viterbi.cu`` (tessera#2472), which runs
all of it -- minima, fold, front, argmin and traceback -- with no host
synchronization.  The shipping E2M1x2@896 shape takes two launches whose
loads and stores are coalesced across adjacent columns: the minima and fold
for every (super-step, column), then the front one warp a column and the
traceback one lane a column.  Every other shape it takes runs in one launch
of one CTA a column.  It is built on first use with the window kernel's
toolchain rule and flags; without ``nvcc`` and ``ninja``, on a build failure,
at a shape it does not take, or when a Triton knob or spy is set, the Triton
path below answers instead, with the same bytes and the same ``sse`` float.

The Triton path is the same recurrence in three launches:

  * ``_minima`` -- the best point per subset, for every (step, column,
    subset) at once.  It depends on the targets and the tables and on
    nothing the trellis decides, so it is computed for all steps in one
    launch, before the recurrence runs.  This is where the arithmetic is:
    ``4 * points * 2^completion * arity`` squared distances per position.
  * ``_forward`` -- the fold and the state recurrence, one column per lane,
    super-steps looped inside the program.  It writes the fold's argument
    and the branch choice, which are all the traceback reads.
  * ``_traceback`` -- the state walk backwards, one column per lane.

**Bit-exactness is the contract, not an aspiration.**  The anchors and the
body field this returns are identical to the reference's, and the ``sse`` is
the same float, which takes the same deliberate choices ``window_viterbi``
documents:

  * ``enable_fp_fusion=False`` on every launch, and every multiply written as
    the inline-asm ``mul.f32`` (``_mul``), because on Blackwell the packed
    NVPTX pair is contracted into an FMA even with fusion off.  The
    reference is separate torch kernels, which never contract.
  * the squared distance is associated exactly as the reference associates
    it: ``(t - d) * (t - d)`` (torch's CUDA ``pow`` at exponent 2 is that
    product -- checked, not assumed, in ``tests/test_tcq_fused.py``), then
    ``* w`` when weighted, then the sum over the ``arity`` coordinates.  At
    arity 1 and 2 that sum has one spelling (IEEE addition commutes), which
    is why the fused path is admitted at those two arities only.
  * every minimum that returns an index is a scan in index order with a
    strict ``<`` from an ``inf`` seed, so the winner is the FIRST minimal
    index: the point per subset, the fold's label per super-label and the
    branch's predecessor per state.  That is what ``torch.min(dim)`` returns
    on CUDA, ties included (checked on this box in the tests, including the
    all-``inf`` states of the first super-steps, where both branches tie).
    The descendant minimum returns a value only, and a minimum's value does
    not depend on its order.
  * the epilogue's ``float(sum)`` is torch's, so the ``sse`` is summed in
    the reference's order.  The Triton path leaves the ``argmin`` and the
    gather to torch too; the CUDA kernel takes the first minimal state and
    writes its cost, one float a column, for torch to sum.

The fused path takes float32, float16 and bfloat16 targets and weights,
whose front is float32 in the reference too (``promote_types(dtype,
float32)``), and converts them exactly with ``.float()``.  Float64 promotes
the reference's front to float64 and is refused here, as are arities above
2: ``tcq_fused_refusal`` names the reason, ``encode.viterbi_columns``'s
``auto`` falls back to the captured graph, and an explicit ``impl="fused"``
raises.  NaN targets are outside the contract, as they are for the window
kernels: the strict scans do not propagate NaN the way torch's reductions do.
"""
from __future__ import annotations

import fcntl
import functools
import hashlib
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .alphabet import SUBSET_COUNT
from ._encode_tables import _descendant_values, _subset_table, _transition_tables
from .window_viterbi import (_FUSED_UNAVAILABLE_REASON, _build_mul, _cuda_tool_dirs,
                             fused_available)

__all__ = ["fused_available", "tcq_fused_refusal", "viterbi_columns_fused"]

#: The dtypes whose front the reference keeps in float32.
_ADMITTED = (torch.float32, torch.float16, torch.bfloat16)

#: How many super-steps one ``_forward`` launch runs.  ``0`` is all of them --
#: one launch a call.  A positive value launches the same kernel over
#: consecutive ranges, which is the per-step spelling an A/B measures against.
#: A measurement knob, never a correctness one: the front ping-pongs on the
#: super-step's parity whatever the ranges are, so every value writes the same
#: bytes and the same ``sse`` float.  Read per call.
_SUPERS_ENV = "TESSERA_TCQ_FUSED_SUPERS"
#: ``BS,BC,W;BC,W;BC,W``: the minima tile (steps x columns per program, warps),
#: the forward's columns per program and warps, and the traceback's.  Unset
#: takes ``_tiles``.  Every tile writes identical bytes -- each kernel masks
#: both of its axes -- so a screen that cannot show identical anchors, bits
#: and ``sse`` for every configuration has measured something else.
_TILE_ENV = "TESSERA_TCQ_FUSED_TILE"
#: The minima loops inherit unroll 32 from the retired front-form window step.
#: See docs/measurements/tessera-window-viterbi-scan-2026-09-02.md.
_UNROLL_ENV = "TESSERA_TCQ_FUSED_UNROLL"


def tcq_fused_refusal(targets: torch.Tensor, weights: "torch.Tensor | None",
                      arity: int) -> "str | None":
    """Why the fused trellis cannot serve this call, or ``None`` when it can."""
    if not targets.is_cuda:
        return f"targets are on {targets.device}"
    if not fused_available():
        return _FUSED_UNAVAILABLE_REASON
    if targets.dim() != 2:
        return f"targets are {targets.dim()}-dimensional"
    if targets.dtype not in _ADMITTED:
        return (f"targets are {targets.dtype}, whose reference front is not float32; "
                "the fused kernel is float32 end to end")
    if weights is not None:
        if weights.dtype not in _ADMITTED:
            return (f"weights are {weights.dtype}, which promotes the reference's "
                    "branch metric past float32")
        if weights.device != targets.device:
            return f"weights are on {weights.device}, targets on {targets.device}"
        if weights.shape != targets.shape:
            return f"weights are {tuple(weights.shape)} for {tuple(targets.shape)} targets"
    if arity not in (1, 2):
        return (f"arity {arity}: the coordinate sum has one IEEE spelling at arity 1 "
                "and 2 only")
    return None


@dataclass(frozen=True)
class _Tables:
    dsub: torch.Tensor        # [4P, 2^c, arity] fp32: descendant values, subset order
    anchor: torch.Tensor      # [4P] int32: anchor index per (subset, point)
    prev: torch.Tensor        # [2S] int32: predecessor per (side, state)
    subset: torch.Tensor      # [2S] int32: super-label per (side, state)
    points: int
    descendants: int
    ready: "torch.cuda.Event | None" = field(default=None, compare=False, hash=False)
    ready_external: bool = field(default=False, compare=False, hash=False)
    ready_done: list = field(default_factory=lambda: [False], compare=False, hash=False)
    origin_stream: int = field(default=0, compare=False, hash=False)
    cuda_tables: dict = field(default_factory=dict, compare=False, hash=False)
    lock: threading.Lock = field(default_factory=threading.Lock, compare=False, hash=False)


# Captured Triton CUDA graphs bind raw device pointers to ``_Tables`` tensors
# and (when cross-stream) the external readiness event. Retaining only those
# immutable payload objects for the process lifetime — keyed by ``id(tabs.dsub)``,
# which stays alive in the value so a later eviction + recapture cannot reuse
# the key and drop an earlier graph's tables — keeps PyTorch's caching
# allocator from reusing them while leaving ``cuda_tables`` free.
_CAPTURED_TRITON_LOCK = threading.Lock()
_CAPTURED_TRITON_REFS: "dict[int, tuple]" = {}


def _make_ready_event() -> "tuple[torch.cuda.Event, bool]":
    """Create a CUDA readiness event, using external mode when supported."""
    try:
        return torch.cuda.Event(external=True), True
    except TypeError:
        return torch.cuda.Event(), False


@functools.lru_cache(maxsize=32)
def _tables(forest, completion: int, code, device) -> _Tables:
    """The reference's own tables, laid out for the kernels.

    Both encoders read the same cached tensors. Tables are assembled and
    bound-checked on CPU before uploading to ``device``, and a CUDA readiness
    event (external-mode when ``torch.cuda.Event(external=True)`` is
    supported, otherwise synchronized once at table creation outside capture)
    orders cross-stream consumers after the upload before cloning or reading.
    The tables are ordinary tensors even when first built under
    ``torch.inference_mode()``.
    """
    from .trellis import TCQ

    with torch.inference_mode(False), torch.no_grad():
        dvals = _descendant_values(forest, completion, "cpu")       # [A, 2^c, k]
        subsets = _subset_table(TCQ(forest, code), "cpu")           # [4, P]
        prev, subset_of = _transition_tables(code, "cpu")           # [2, S] each
        points = subsets.shape[1]
        if subsets.shape[0] != SUBSET_COUNT or dvals.shape[0] != SUBSET_COUNT * points:
            raise ValueError(
                f"{dvals.shape[0]} anchors do not split into {SUBSET_COUNT} subsets of {points}")
        if not bool(((prev >= 0) & (prev < code.states)
                     & (subset_of >= 0) & (subset_of < SUBSET_COUNT)).all()):
            raise ValueError(f"the transition tables of {code} index outside "
                             f"{code.states} states or {SUBSET_COUNT} subsets")
        dsub = dvals[subsets.reshape(-1)].contiguous().to(device=device)
        anchor = subsets.reshape(-1).to(device=device, dtype=torch.int32).contiguous()
        prev_i32 = prev.reshape(-1).to(device=device, dtype=torch.int32).contiguous()
        subset_i32 = subset_of.reshape(-1).to(device=device, dtype=torch.int32).contiguous()
        ready = None
        ready_external = False
        ready_done = False
        origin_stream = 0
        if dsub.is_cuda:
            with torch.cuda.device(dsub.device):
                cur = torch.cuda.current_stream(dsub.device)
                origin_stream = int(cur.cuda_stream)
                ready, ready_external = _make_ready_event()
                ready.record(cur)
                if not ready_external and not torch.cuda.is_current_stream_capturing():
                    # Without ``Event(external=True)``, cross-stream capture
                    # cannot emit ``cudaEventWaitExternal``. Complete this
                    # one-time ~16 KiB upload once at table creation so every
                    # subsequent eager or captured stream can read safely.
                    ready.synchronize()
                    ready_done = True
        return _Tables(
            dsub=dsub, anchor=anchor, prev=prev_i32, subset=subset_i32,
            points=points, descendants=dvals.shape[1], ready=ready,
            ready_external=ready_external, ready_done=[ready_done],
            origin_stream=origin_stream,
        )


def _order_tables_for_current_stream(
    tabs: _Tables, *, retain_for_triton_capture: bool = False,
) -> None:
    """Order the current CUDA stream after ``tabs``'s upload and track lifetime."""
    if tabs.ready is None:
        return
    dev = tabs.dsub.device
    with torch.cuda.device(dev):
        stream = torch.cuda.current_stream(dev)
        if torch.cuda.is_current_stream_capturing():
            if not tabs.ready_done[0] and int(stream.cuda_stream) != tabs.origin_stream:
                if not tabs.ready_external:
                    raise RuntimeError(
                        "cross-stream CUDA graph capture with a pending _tables upload "
                        "requires torch.cuda.Event(external=True); complete the upload "
                        "with an eager call outside capture before capturing"
                    )
                # ``tabs.ready`` uses ``external=True``, so PyTorch issues
                # ``cudaEventWaitExternal`` during stream capture rather than
                # invalidating capture on an externally-recorded event.
                stream.wait_event(tabs.ready)
            if retain_for_triton_capture:
                with _CAPTURED_TRITON_LOCK:
                    _CAPTURED_TRITON_REFS[id(tabs.dsub)] = (
                        tabs.dsub, tabs.anchor, tabs.prev, tabs.subset, tabs.ready,
                    )
            return
        if not tabs.ready_done[0]:
            if tabs.ready.query():
                tabs.ready_done[0] = True
            elif not tabs.ready_external:
                tabs.ready.synchronize()
                tabs.ready_done[0] = True
            else:
                stream.wait_event(tabs.ready)
        for tensor in (tabs.dsub, tabs.anchor, tabs.prev, tabs.subset):
            tensor.record_stream(stream)


def _build():
    import triton
    import triton.language as tl

    _mul = _build_mul()

    @triton.jit(do_not_specialize=["cols", "steps"])
    def _minima(xptr, wptr, dsub, best, point, cols, steps,
                ARITY: tl.constexpr, P: tl.constexpr, J: tl.constexpr,
                HAS_W: tl.constexpr, POINT_U8: tl.constexpr,
                BS: tl.constexpr, BC: tl.constexpr, UNROLL: tl.constexpr):
        """Best point per subset for a tile of ``BS`` steps x ``BC`` columns.

        The reference's ``err = ((t - d)**2 [* w]).sum(k).amin(2^c)`` and
        ``by_subset.min(dim=2)``, per lane ``(step, column, subset)``: the
        points are a strict-``<`` scan in point order from an ``inf`` seed,
        so ``point`` is the first minimal index and ``best`` its value.
        ``best`` and ``point`` are ``[cols, steps, 4]``, a column's steps
        contiguous, because the two kernels after this walk one column a lane.
        """
        si = tl.program_id(0) * BS + tl.arange(0, BS)            # steps
        ci = tl.program_id(1) * BC + tl.arange(0, BC)            # columns
        m2 = (si < steps)[:, None] & (ci < cols)[None, :]
        m3 = tl.broadcast_to(m2[:, :, None], (BS, BC, 4))
        s64 = si.to(tl.int64)
        c64 = ci.to(tl.int64)
        lab = tl.arange(0, 4)
        # Coordinate k of step s is row s*ARITY + k: a tuple is ARITY
        # consecutive rows of one column (``_TCQPlan.bind``).
        xo = s64[:, None] * ARITY * cols + c64[None, :]
        x0 = tl.load(xptr + xo, mask=m2, other=0.0)[:, :, None]
        if HAS_W:
            w0 = tl.load(wptr + xo, mask=m2, other=0.0)[:, :, None]
        if ARITY == 2:
            x1 = tl.load(xptr + xo + cols, mask=m2, other=0.0)[:, :, None]
            if HAS_W:
                w1 = tl.load(wptr + xo + cols, mask=m2, other=0.0)[:, :, None]
        bst = tl.full([BS, BC, 4], float("inf"), tl.float32)
        pt = tl.zeros([BS, BC, 4], dtype=tl.int32)
        for p in tl.range(0, P, loop_unroll_factor=UNROLL):
            if J == 1:
                off = (lab * P + p) * ARITY
                d = x0 - tl.load(dsub + off)[None, None, :]
                e = _mul(d, d)
                if HAS_W:
                    e = _mul(e, w0)
                if ARITY == 2:
                    d = x1 - tl.load(dsub + off + 1)[None, None, :]
                    f = _mul(d, d)
                    if HAS_W:
                        f = _mul(f, w1)
                    e = e + f
            else:
                # The descendant minimum returns a value, so its order is free;
                # the strict ``<`` keeps it from depending on the lane.
                e = tl.full([BS, BC, 4], float("inf"), tl.float32)
                for j in tl.range(0, J, loop_unroll_factor=UNROLL):
                    off = ((lab * P + p) * J + j) * ARITY
                    d = x0 - tl.load(dsub + off)[None, None, :]
                    g = _mul(d, d)
                    if HAS_W:
                        g = _mul(g, w0)
                    if ARITY == 2:
                        d = x1 - tl.load(dsub + off + 1)[None, None, :]
                        f = _mul(d, d)
                        if HAS_W:
                            f = _mul(f, w1)
                        g = g + f
                    e = tl.where(g < e, g, e)
            take = e < bst
            bst = tl.where(take, e, bst)
            pt = tl.where(take, p, pt)
        boff = ((c64[None, :] * steps + s64[:, None]) * 4)[:, :, None] + lab[None, None, :]
        tl.store(best + boff, bst, mask=m3)
        if POINT_U8:
            tl.store(point + boff, pt.to(tl.uint8), mask=m3)
        else:
            tl.store(point + boff, pt, mask=m3)

    @triton.jit(do_not_specialize=["cols", "steps", "supers", "sup0", "sup1"])
    def _forward(best, front, accbuf, fold, choice, prev_tab, sub_tab,
                 cols, steps, supers, sup0, sup1,
                 S: tl.constexpr, SPAN: tl.constexpr, NFOLD: tl.constexpr,
                 BC: tl.constexpr):
        """The fold and the state recurrence for super-steps ``[sup0, sup1)``.

        ``front`` is ``[2, cols, S]`` and ping-pongs on the super-step's
        parity, so the front after super-step ``sup`` is half ``(sup+1) & 1``
        however the super-steps are split across launches.  The fold is the
        reference's ``terms[l, v] = acc[(l - v) mod 4] + best[v]`` scanned in
        ``v`` order with a strict ``<``; the branch is ``cost[prev] +
        acc[subset]`` on both sides and side 1 wins only when strictly less.
        """
        ci = tl.program_id(0) * BC + tl.arange(0, BC)
        mc = ci < cols
        c64 = ci.to(tl.int64)
        m4 = tl.broadcast_to(mc[:, None], (BC, 4))
        ms = tl.broadcast_to(mc[:, None], (BC, S))
        lab = tl.arange(0, 4)
        si = tl.arange(0, S)
        p0 = tl.load(prev_tab + si)
        p1 = tl.load(prev_tab + S + si)
        u0 = tl.load(sub_tab + si)
        u1 = tl.load(sub_tab + S + si)
        for sup in tl.range(sup0, sup1):
            h_in = sup & 1
            fin = front + h_in * cols * S + c64[:, None] * S          # [BC, 1]
            fout = front + (1 - h_in) * cols * S + c64[:, None] * S
            step0 = sup * SPAN
            if SPAN == 1:
                abase = best + (c64 * steps + step0) * 4                # [BC]
            else:
                for oo in tl.static_range(1, SPAN):
                    if oo == 1:
                        src = best + (c64 * steps + step0) * 4
                    else:
                        src = accbuf + c64 * 4
                    bstep = best + (c64 * steps + step0 + oo) * 4
                    cur = tl.full([BC, 4], float("inf"), tl.float32)
                    arg = tl.zeros([BC, 4], dtype=tl.int32)
                    for v in tl.static_range(0, 4):
                        a = tl.load(src[:, None] + ((lab[None, :] - v) & 3), mask=m4,
                                    other=0.0)
                        b = tl.load(bstep + v, mask=mc, other=0.0)
                        t = a + b[:, None]
                        tk = t < cur
                        cur = tl.where(tk, t, cur)
                        arg = tl.where(tk, v, arg)
                    if oo > 1:
                        # All warps must finish reading the previous fold's
                        # ``accbuf`` before any warp overwrites it in place.
                        tl.debug_barrier()
                    tl.store(accbuf + c64[:, None] * 4 + lab[None, :], cur, mask=m4)
                    tl.store(fold + ((c64[:, None] * supers + sup) * NFOLD + (oo - 1)) * 4
                             + lab[None, :], arg.to(tl.uint8), mask=m4)
                    # ``accbuf`` is shared across warps reading ``abase`` (and the
                    # next fold step); order writes before cross-warp loads.
                    tl.debug_barrier()
                abase = accbuf + c64 * 4
            c0 = tl.load(fin + p0[None, :], mask=ms, other=0.0) \
                + tl.load(abase[:, None] + u0[None, :], mask=ms, other=0.0)
            c1 = tl.load(fin + p1[None, :], mask=ms, other=0.0) \
                + tl.load(abase[:, None] + u1[None, :], mask=ms, other=0.0)
            take = c1 < c0
            tl.store(fout + si[None, :], tl.where(take, c1, c0), mask=ms)
            tl.store(choice + (c64[:, None] * supers + sup) * S + si[None, :],
                     take.to(tl.uint8), mask=ms)
            # ``fout`` becomes the next super-step's ``fin`` across all warps.
            tl.debug_barrier()

    @triton.jit(do_not_specialize=["cols", "steps", "supers"])
    def _traceback(end, choice, fold, point, prev_tab, sub_tab, anchor_tab,
                   anchors, bits, cols, steps, supers,
                   S: tl.constexpr, SPAN: tl.constexpr, NFOLD: tl.constexpr,
                   P: tl.constexpr, MEMSHIFT: tl.constexpr, SHIFT: tl.constexpr,
                   BC: tl.constexpr):
        """The reference's traceback, one column a lane, super-steps backwards."""
        ci = tl.program_id(0) * BC + tl.arange(0, BC)
        mask = ci < cols
        c64 = ci.to(tl.int64)
        state = tl.load(end + ci, mask=mask, other=0).to(tl.int32)
        for i in range(0, supers):
            sup = supers - 1 - i
            srow = c64 * supers + sup
            side = tl.load(choice + srow * S + state, mask=mask, other=0).to(tl.int32)
            label = tl.load(sub_tab + side * S + state, mask=mask, other=0)
            # The input bit is read off the state, not off ``side``: both
            # predecessors of a state share it (``_TCQPlan.run``).
            select = (state >> MEMSHIFT) & 1
            for o in tl.static_range(1, SPAN):
                oo = SPAN - o
                v = tl.load(fold + (srow * NFOLD + (oo - 1)) * 4 + label, mask=mask,
                            other=0).to(tl.int32)
                step = c64 * 0 + sup * SPAN + oo
                pt = tl.load(point + (c64 * steps + step) * 4 + v, mask=mask,
                             other=0).to(tl.int32)
                anc = tl.load(anchor_tab + v * P + pt, mask=mask, other=0)
                tl.store(anchors + step * cols + c64, anc.to(tl.int64), mask=mask)
                tl.store(bits + step * cols + c64, ((v << SHIFT) | pt).to(tl.int64),
                         mask=mask)
                label = (label - v) & 3
            step = c64 * 0 + sup * SPAN
            pt = tl.load(point + (c64 * steps + step) * 4 + label, mask=mask,
                         other=0).to(tl.int32)
            anc = tl.load(anchor_tab + label * P + pt, mask=mask, other=0)
            tl.store(anchors + step * cols + c64, anc.to(tl.int64), mask=mask)
            tl.store(bits + step * cols + c64, ((select << SHIFT) | pt).to(tl.int64),
                     mask=mask)
            state = tl.load(prev_tab + side * S + state, mask=mask, other=0)

    return _minima, _forward, _traceback


_CACHE: dict = {}
_BUILT_KERNELS = None


def _kernels():
    global _BUILT_KERNELS
    if "k" not in _CACHE:
        _BUILT_KERNELS = _build()
        _CACHE["k"] = _BUILT_KERNELS
    return _CACHE["k"]


def _triton_override_active() -> bool:
    """True when a screen sets a Triton knob or a test spies on ``_CACHE['k']``."""
    if any(os.environ.get(name) for name in (_SUPERS_ENV, _TILE_ENV, _UNROLL_ENV)):
        return True
    return "k" in _CACHE and _CACHE["k"] is not _BUILT_KERNELS


#: Producer-only CUDA C++ trellis (relative to ``tessera``).
_CUDA_SOURCE_REL = "csrc/tcq_viterbi.cu"
_CUDA_EXT_LOCK = threading.Lock()
_CUDA_EXT_CACHE: dict = {}


def _cuda_source_path() -> Path:
    return Path(__file__).resolve().parent / _CUDA_SOURCE_REL


def _cuda_build(cap) -> tuple:
    """Build ``_CUDA_SOURCE_REL`` for compute capability ``cap``, as ``window_viterbi`` builds its own."""
    nvcc, ninja, extra = _cuda_tool_dirs()
    if nvcc is None or ninja is None:
        missing = [n for n, p in (("nvcc", nvcc), ("ninja", ninja)) if p is None]
        return "no_toolchain", f"missing {', '.join(missing)}"
    old_path = os.environ.get("PATH")
    try:
        src = _cuda_source_path()
        key = hashlib.sha256(src.read_bytes())
        key.update(f"\0{torch.__version__}\0py{sys.version_info[0]}{sys.version_info[1]}".encode())
        name = f"tessera_tcq_viterbi_sm{cap[0]}{cap[1]}_{key.hexdigest()[:12]}"
        build = Path(os.environ.get("TORCH_EXTENSIONS_DIR")
                     or os.path.expanduser("~/tmp/torch-ext-viterbi")) / name
        build.mkdir(parents=True, exist_ok=True)
        if extra:
            os.environ["PATH"] = os.pathsep.join(
                [*extra, *(old_path.split(os.pathsep) if old_path else [])])
        from torch.utils.cpp_extension import load

        with open(build / ".build.lock", "w", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            return "loaded", load(name=name, sources=[str(src)], build_directory=str(build),
                                  extra_cflags=["-O3", "-std=c++20"],
                                  extra_cuda_cflags=["-O3", "-fmad=false", "-std=c++20"],
                                  verbose=False)
    except Exception as exc:
        return "build_failed", exc
    finally:
        if old_path is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = old_path


def _cuda_ext_status(device) -> tuple:
    """``('loaded', module)``, ``('no_toolchain', reason)`` or ``('build_failed', exc)``."""
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
        return "no_toolchain", "CUDA unavailable or HIP build"
    cap = torch.cuda.get_device_capability(device)
    if cap not in _CUDA_EXT_CACHE:
        with _CUDA_EXT_LOCK:
            if cap not in _CUDA_EXT_CACHE:
                _CUDA_EXT_CACHE[cap] = _cuda_build(cap)
    return _CUDA_EXT_CACHE[cap]


def _cuda_ext(device):
    """The loaded CUDA C++ extension module, or ``None`` when it is unavailable."""
    status, payload = _cuda_ext_status(device)
    return payload if status == "loaded" else None


def _pow2(n: int, cap: int) -> int:
    b = 1
    while b < n and b < cap:
        b *= 2
    return b


def _tiles(steps: int, cols: int, states: int):
    """``((BS, BC, W), (BC, W), (BC, W))`` for the three kernels.

    The minima's lanes are ``BS * BC * 4``, sized at about 256 a program with
    the point loop inside, the shape ``window_viterbi._tile_best`` measured
    for a scan carried in a loop; the forward's are one column's ``S``
    states times ``BC`` columns, about two thousand; the traceback's are
    columns.  Starting points, not measurements: ``_TILE_ENV`` sweeps them.
    """
    bc = _pow2(cols, 4)
    bs = _pow2(steps, max(1, 64 // bc))
    minima = (bs, bc, max(1, min(8, bs * bc * 4 // 64)))
    fbc = _pow2(cols, max(1, 2048 // states))
    forward = (fbc, max(1, min(8, fbc * states // 512)))
    tbc = _pow2(cols, 128)
    traceback = (tbc, max(1, min(4, tbc // 32)))
    return minima, forward, traceback


def _resolve_tiles(steps: int, cols: int, states: int):
    raw = os.environ.get(_TILE_ENV, "")
    if raw == "":
        return _tiles(steps, cols, states)
    try:
        parts = [[int(x) for x in part.split(",")] for part in raw.split(";")]
    except ValueError as exc:
        raise ValueError(f"{_TILE_ENV}={raw!r} is not BS,BC,W;BC,W;BC,W") from exc
    if [len(p) for p in parts] != [3, 2, 2]:
        raise ValueError(f"{_TILE_ENV}={raw!r} is not BS,BC,W;BC,W;BC,W")
    for value in (v for p in parts for v in p):
        if value < 1 or value > (1 << 16) or value & (value - 1):
            raise ValueError(f"{_TILE_ENV}={raw!r}: {value} is not a power of two")
    return tuple(parts[0]), tuple(parts[1]), tuple(parts[2])


def _resolve_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "")
    if raw == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} is not an integer") from exc
    if value < 0:
        raise ValueError(f"{name}={raw!r} is negative")
    return value


def viterbi_columns_fused(targets: torch.Tensor, weights: "torch.Tensor | None",
                          forest, code, completion: int, span: int, want_sse: bool = True):
    """The fused CUDA path behind ``encode.viterbi_columns``.

    Same arguments, same returns -- ``(anchor_index[steps, cols],
    body_field[steps, cols], sse)`` -- identical tensors and the identical
    ``sse`` float.  The caller has validated the shape (``rows`` a multiple
    of the arity, ``steps`` of the span) and ``tcq_fused_refusal`` has
    admitted the call; callers go through ``viterbi_columns``, and this entry
    point exists so the tests can pin the implementation.  The CUDA kernel
    takes spans up to 3, 4 to 256 states and up to 256 points a subset.
    """
    device = targets.device
    rows, cols = targets.shape
    arity = forest.grid.arity
    steps = rows // arity
    supers = steps // span
    if steps == 0 or cols == 0:
        # The reference runs no step and no traceback: its anchors are an
        # empty ``[steps, cols]`` and its sse sums the pinned start's zeros
        # (or nothing), exactly ``0.0``.  Launching nothing answers the same.
        empty = torch.empty(steps, cols, dtype=torch.long, device=device)
        return empty, torch.empty_like(empty), (0.0 if want_sse else None)

    tabs = _tables(forest, completion, code, device)
    states = code.states
    points = tabs.points
    # ``.float()`` is exact from every admitted dtype and a no-op on float32;
    # it is the conversion the reference's ``target - dvals`` performs.
    x = targets.detach().float().contiguous().resolve_neg()
    w = None if weights is None else weights.detach().float().contiguous().resolve_neg()
    if (not _triton_override_active() and span <= 3 and 4 <= states <= 256
            and 1 <= points <= 256 and (points & (points - 1)) == 0
            and (ext := _cuda_ext(device)) is not None):
        ctabs = tabs.cuda_tables.get(id(ext))
        if ctabs is None:
            with tabs.lock:
                ctabs = tabs.cuda_tables.get(id(ext))
                if ctabs is None:
                    _order_tables_for_current_stream(tabs)
                    ctabs = ext.prepare_tcq_tables(tabs.dsub, tabs.anchor, tabs.prev, tabs.subset)
                    tabs.cuda_tables[id(ext)] = ctabs
        anchors = torch.empty(steps, cols, dtype=torch.long, device=device)
        bits = torch.empty_like(anchors)
        final_cost = torch.empty(cols, dtype=torch.float32, device=device)
        ext.tcq_viterbi_fused(x, w, ctabs, anchors, bits, final_cost, span)
        return anchors, bits, float(final_cost.sum()) if want_sse else None

    import triton

    _order_tables_for_current_stream(tabs, retain_for_triton_capture=True)
    minima, forward, traceback = _kernels()
    point_u8 = points <= 256
    (bs, bc, warps), (fbc, fwarps), (tbc, twarps) = _resolve_tiles(steps, cols, states)
    unroll = _resolve_int(_UNROLL_ENV, 32)

    best = torch.empty(cols, steps, SUBSET_COUNT, dtype=torch.float32, device=device)
    point = torch.empty(cols, steps, SUBSET_COUNT,
                        dtype=torch.uint8 if point_u8 else torch.int32, device=device)
    minima[(triton.cdiv(steps, bs), triton.cdiv(cols, bc))](
        x, x if w is None else w, tabs.dsub, best, point, cols, steps,
        ARITY=arity, P=points, J=tabs.descendants, HAS_W=w is not None,
        POINT_U8=point_u8, BS=bs, BC=bc, UNROLL=unroll,
        num_warps=warps, enable_fp_fusion=False,
    )

    nfold = max(span - 1, 1)
    front = torch.empty(2, cols, states, dtype=torch.float32, device=device)
    front[0].fill_(float("inf"))
    front[0, :, 0] = 0.0
    accbuf = (torch.empty(cols, SUBSET_COUNT, dtype=torch.float32, device=device)
              if span > 1 else best)
    fold = torch.empty(cols, supers, nfold, SUBSET_COUNT, dtype=torch.uint8, device=device)
    choice = torch.empty(cols, supers, states, dtype=torch.uint8, device=device)
    per_launch = _resolve_int(_SUPERS_ENV, 0) or supers
    for sup0 in range(0, supers, per_launch):
        forward[(triton.cdiv(cols, fbc),)](
            best, front, accbuf, fold, choice, tabs.prev, tabs.subset,
            cols, steps, supers, sup0, min(supers, sup0 + per_launch),
            S=states, SPAN=span, NFOLD=nfold, BC=fbc,
            num_warps=fwarps, enable_fp_fusion=False,
        )

    # The reference's epilogue on a front of its shape: ``[cols, states]``,
    # contiguous, so the gather and the sum run the reference's kernels over
    # the reference's layout and the float is the same float.
    cost = front[supers & 1]
    end = torch.argmin(cost, dim=1)
    anchors = torch.empty(steps, cols, dtype=torch.long, device=device)
    bits = torch.empty(steps, cols, dtype=torch.long, device=device)
    traceback[(triton.cdiv(cols, tbc),)](
        end, choice, fold, point, tabs.prev, tabs.subset, tabs.anchor,
        anchors, bits, cols, steps, supers,
        S=states, SPAN=span, NFOLD=nfold, P=points, MEMSHIFT=code.memory - 1,
        SHIFT=points.bit_length() - 1, BC=tbc,
        num_warps=twarps, enable_fp_fusion=False,
    )
    return anchors, bits, float(cost.gather(1, end.unsqueeze(1)).sum()) if want_sse else None
