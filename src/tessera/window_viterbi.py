"""The window body's Viterbi, fused, on the GPU it is meant to run on.

``encode.viterbi_window`` is the definition: an exact Viterbi over ``2^L``
states for a column stream of ``R`` bits per position, one step being a
``[2^R, 2^(L-R)]`` minimum followed by a per-state branch cost.  Written as a
chain of torch ops it is a chain of *materialised* ``[2^L, cols]`` fp32
intermediates -- a view, a min, a repeat_interleave, a subtract, a square, a
sum, an add -- so a step moves eight fronts through memory to do one front's
worth of arithmetic.  That is why the reference reads 96% "utilisation" at a
third of this board's power envelope: it is bandwidth-bound on scratch.

The fused step keeps one minimum and one predecessor per class and column.
Two buffers of class minima share the L2 budget. Only the last step writes
the full state costs for the epilogue. A separate kernel traces the winning
states through the stored predecessors.

**Bit-exactness is the contract, not an aspiration.**  The states this
returns are identical to the reference's and the sse is the same float, which
takes four things the kernels do deliberately:

  * ``enable_fp_fusion=False`` on every launch.  Triton contracts ``a*b + c``
    into an FFMA by default -- measured here, 246017 differing results in a
    2^20-element probe -- while the reference, being separate torch kernels,
    never contracts.
  * that flag is *not sufficient* on Blackwell, and the multiply that feeds
    an add is written as inline asm.  See ``_mul``.
  * the class minimum is a scan over the ``2^R`` predecessors with a strict
    ``<``, so the winner is the *first* minimal index.  That is what
    ``torch.min(dim=0)`` returns (verified on this box for CPU and CUDA,
    including the all-``inf`` classes at step 0, where every candidate ties).
    The scan is spelled as a runtime loop rather than a flat unroll
    (``_resolve_scan_unroll``) -- which changes how many loads are in flight and not
    the order the selects run in, so it changes the clock and not the bytes.
  * the branch cost is associated exactly as the reference associates it:
    ``(d*d) * w`` per coordinate, then the arity sum, then ``best + branch``.

The epilogue -- the final ``min`` over states and ``sse += float(final.sum())``
-- is left to torch on the assembled front, so the summation order over a
chunk is the reference's summation order and the sse is the same float, not
merely the same number to a tolerance.
"""
from __future__ import annotations

import collections
import functools
import os
import threading

import torch

__all__ = ["fused_available", "viterbi_window_fused", "window_plan_cache_clear"]

#: The step loop's working set is two class-minimum buffers of ``width`` columns; this is the
#: byte budget that sets ``width``.  GB10's L2 is 24 MB and a sixth of it is
#: the knee, with a cliff after it: at L=16, 5.34 s at 4 MB, 6.23 s at 8 MB,
#: 14.59 s at 16 MB (L=14: 1.31 / 1.59 / 3.78 s).  It is a measurement knob,
#: never a correctness one -- every value returns the same bytes, `sse`
#: included.
_L2_BUDGET = int(os.environ.get("TESSERA_WINDOW_L2_BYTES", "0")) or None
# One alternative was built, measured and dropped; the number is here so
# nobody pays for it twice.  A *register-resident column kernel* -- one block
# per column holding the whole 2^L front in registers for every step, so the
# only traffic is the traceback byte -- is exact and lost: at L=12, R=4,
# 2048x4096 it ran 1.156 s against this module's 0.980 s, identical states and
# identical sse.  The front never leaves the block, but tl.min(axis=0,
# return_indices) and the reshape that shifts the front are block-wide
# barriers twice a step, where the tiled kernel's scan is thread-local --
# holding the front costs more than moving it through L2.

#: Whether the batch is captured as a CUDA graph: unset lets the rules in
#: ``_plan_for_call`` decide, 0 forces the eager loop, 1 captures as soon as a
#: shape is asked for.  Principle 10 asks for graphs where they apply, and here
#: they do: the profiler puts a step at 4.8-4.9 us of kernel while the eager
#: loop takes 9.9 us of wall for it, and replay takes 6.3 us.  Whole-tensor,
#: that is 2x at L=14 and L=16 (2.74 -> 1.34 s, 10.88 -> 5.30 s).
#:
#: An earlier reading here said graphs did not help.  It was wrong and the
#: mistake is worth keeping: it compared a ``cudaEvent`` span against wall,
#: and an event span measures the *stream*, launch gaps included, so it read
#: 19.1 ms of "pure board time" for 21.7 ms of wall and hid exactly the gap
#: the graph closes.  Only the per-kernel profiler number exposes it.
#:
#: Read per CALL, not once at import.  It used to be a module constant, which
#: made it unsweepable from inside one process -- a matched pair could not put
#: the two spellings on one tensor seconds apart, which is the only way to
#: measure either of them on a shared box.  ``encode``'s own graph knob was
#: already per call.
_GRAPH_ENV = "TESSERA_WINDOW_GRAPH"
#: Captures are serialised per process; see ``_WindowPlan.capture``.
_CAPTURE_LOCK = threading.Lock()
#: How many times one shape must be asked for before a PERSISTENT plan is
#: built for it and captured.  A capture is paid once per shape and saves on
#: every call after it, so the only question is whether a shape recurs at all;
#: one is the case that must not pay, since a shape seen once would buy a
#: capture it never replays.  This is the half issue #94 was about: LDLQ hands
#: this function ``ldl_block`` columns at a time, which is ONE batch, and the
#: old break-even rule (six batches a call, ``_GRAPH_MIN_BATCHES``) refused
#: the capture on every one of the hundreds of identical calls a pass makes
#: -- while the same tensor encoded in one call captured and replayed 96
#: times.  The eager and captured spellings were split by whether the caller
#: was compensating, which is not a property the launch stream has any
#: business reading.
#:
#: The other half of that rule -- a call wide enough to amortise its own
#: capture captured INSIDE the call, on a per-call plan, and kept nothing --
#: went with tessera#385.  A batched LDLQ (``encode.encode_units``) makes the
#: narrow calls wide again: ``B`` units' blocks joined along the column axis
#: is one call of ``B * ldl_block`` columns, hundreds of times a pass, at ONE
#: shape.  Under the old rule every one of them paid a fresh capture, and a
#: capture is not only its own nodes: ``torch.cuda.graph`` synchronises the
#: device and empties the caching allocator on entry, so the LDL feedback
#: matmuls between the calls re-allocated from the driver every block.  A
#: wide shape that recurs earns a persistent plan exactly as a narrow one
#: does, and the rule is now one rule.
_WINDOW_GRAPH_MIN_CALLS = 2
#: How many shapes hold buffers at once, per thread.  What one holds is its
#: front (``nmax * 2^L`` floats) and its traceback (``nmax * steps * low``
#: bytes, the larger of the two at every shipping rung); ``nmax`` is the
#: call's width capped at ``chunk`` (512), so a batched call of 512 columns
#: over 1792 rows at L=14, R=7 holds ~117 MiB and one over 7168 rows ~470
#: MiB. A persistent plan also owns full-call input buffers, including the
#: optional metric weights, which grow with ``cols`` beyond ``chunk``. Eight
#: is a bound on plan count, not bytes; callers size their batch for the
#: scratch and input buffers of the shapes they retain.
#:
#: The shipping schedule asks for few shapes.  Bresenham spreads a fractional
#: rate over the columns, so at the served rung (E4M3, q256=1042) every one of
#: the 96 LDLQ blocks of ``model.layers.0.mlp.down_proj`` carries the same two
#: rates ({4: 2856, 5: 216} columns) and therefore the same two widths -- four
#: keys for the whole unit, each recurring in every block, so each earns the
#: capture it is given.  Eight leaves margin for a mixed unit without letting
#: residency run.  A plan's traceback is ``nmax * steps * low`` bytes and
#: dominates it, so at that wire the two rate-4 plans are ~36 MiB each and the
#: two rate-5 plans ~1 MiB -- ~74 MiB for the unit, and a bound of eight of
#: the larger kind rather than an unbounded map.
_WINDOW_PLAN_CACHE = 8
#: Plans are **per thread**, and that is a correctness requirement rather than
#: a tuning choice: a plan owns the fronts and the traceback its Viterbi
#: writes, so two threads sharing one would overwrite each other's states, and
#: encoder workers process units concurrently in one process.  The kernel
#: cache above is shared because it is read-only; these are not.
_WINDOW_LOCAL = threading.local()


def _resolve_graph():
    """``True`` to capture, ``False`` to stay eager, ``None`` to let the rules decide."""
    raw = os.environ.get(_GRAPH_ENV, "")
    if raw == "":
        return None
    if raw in ("0", "1"):
        return raw == "1"
    raise ValueError(
        f"{_GRAPH_ENV}={raw!r} is not 0 (eager), 1 (capture) or unset (auto)"
    )


def _window_maps():
    plans = getattr(_WINDOW_LOCAL, "plans", None)
    if plans is None:
        plans = _WINDOW_LOCAL.plans = collections.OrderedDict()
        _WINDOW_LOCAL.seen = collections.OrderedDict()
    return plans, _WINDOW_LOCAL.seen


def window_plan_cache_clear() -> None:
    """Drop this thread's cached plans and their graphs.

    For tests, and for a caller that wants the residency back.  It clears the
    calling thread's maps only, which is the same scope they are built in.
    Each dropped plan is drained first: its traceback may still be in flight
    on the stream of the call that used it, and freeing the buffers under it
    would hand the allocator memory that stream is still reading.
    """
    plans, seen = _window_maps()
    for plan in plans.values():
        plan.drain()
    plans.clear()
    seen.clear()


def _l2_budget(device) -> int:
    """The byte budget the column width is sized to."""
    return _L2_BUDGET if _L2_BUDGET is not None else _device_l2_budget(device)


@functools.lru_cache(maxsize=8)
def _device_l2_budget(device) -> int:
    """A sixth of this board's L2, memoised.

    ``torch.cuda.get_device_properties`` is a real query and this module was
    making one per call -- which under LDLQ is once per column block per refit
    pass, for a number that is a property of the board and nothing else.  The
    override above is deliberately left OUT of the memo so a test that rebinds
    it is not answered from a cache keyed on the device alone.
    """
    return getattr(torch.cuda.get_device_properties(device),
                   "L2_cache_size", 24 << 20) // 6


#: Refusal message shared by ``tcq_fused`` and ``lut_fused`` when
#: :func:`fused_available` returns ``False``.
_FUSED_UNAVAILABLE_REASON = (
    "triton is absent, or this torch is a HIP build whose fused encoder "
    "bit-identity is not yet qualified"
)


def fused_available() -> bool:
    """Whether the fused CUDA path can run at all.

    ``torch.cuda`` is also how a ROCm build spells HIP, and ``import triton``
    succeeds there too, so those two questions alone answer "yes" on an AMD
    board that cannot safely default to this kernel without a qualification
    receipt: before #481, :func:`_build` emitted NVPTX inline asm (``mul.f32``),
    and the Triton JIT aborted on gfx1201 with ``couldn't allocate output
    register for constraint 'f'`` -- a backend fatal, not a Python exception,
    so a caller could not catch it and fall back (RX 9070 XT, ROCm 7.2.4 /
    Triton 3.7.0, tessera#472).  A shared HIP spelling of ``_mul`` now exists
    for window Viterbi, TCQ, and LUT (see :func:`_mul_asm` and
    :func:`_build_mul`), while default HIP dispatch stays gated until full
    gfx1201 qualification lands (#481).
    """
    if not torch.cuda.is_available():
        return False
    if getattr(torch.version, "hip", None):
        return False
    try:
        import triton  # noqa: F401
    except Exception:                                        # pragma: no cover
        return False
    return True


#: The contraction-proof multiply, per backend.
#:
#: NVPTX first: ``enable_fp_fusion=False`` reaches ptxas as ``--fmad=false``,
#: which is enough for scalar fp32 but not for the packed ``mul.rn.f32x2`` /
#: ``add.rn.f32x2`` the backend emits on Blackwell -- measured, the fused path
#: returned exactly ``fma(d0, d0, e1)`` where the reference returns
#: ``(d0*d0) + e1``, one ulp apart on a third of the elements at arity 2.  An
#: inline-asm multiply is opaque, so every add downstream of it keeps its own
#: rounding, which is the reference's rounding.
#:
#: HIP second: the AMDGCN lane multiply ``v_mul_f32``, opaque for the same
#: reason, under that backend's register class.  UNVERIFIED: no gfx1201 box
#: has compiled or run this spelling (wsl-gpu offline 2026-09-19), so
#: :func:`fused_available` still refuses HIP and no default path reaches it.
#: The spelling is selected at build time so the first gfx1201 verification
#: run exercises exactly what a flipped guard would ship -- and so a wrong
#: guess here can only break that deliberate run, never a default encode.
_MUL_ASM_NVPTX = ("mul.f32 $0, $1, $2;", "=f,f,f")
_MUL_ASM_HIP = ("v_mul_f32 $0, $1, $2;", "=v,v,v")


def _mul_asm() -> "tuple[str, str]":
    """The ``(template, constraints)`` pair :func:`_build_mul` compiles for ``_mul``.

    One rule, one home: the backend question is answered here, and
    :func:`_build_mul` only splices the answer in for window Viterbi, TCQ, and
    LUT.  ``torch.version.hip`` is read with ``getattr`` because a non-ROCm
    torch may not define the attribute at all.
    """
    if getattr(torch.version, "hip", None):
        return _MUL_ASM_HIP
    return _MUL_ASM_NVPTX


def _build_mul():
    """Select the contraction-proof literal ``_mul`` before Triton traces a kernel.

    Two spellings of ONE multiply, selected here -- at build time, in plain
    Python -- and never inside the traced body: the Triton JIT refuses a call
    to an ordinary function from inside a kernel (``RuntimeError: Unsupported
    function referenced``), so :func:`_mul_asm` picks which literal-baked
    definition exists and the encoder kernels close over that name.  On
    Blackwell, ``enable_fp_fusion=False`` reaches ptxas as ``--fmad=false``
    for scalar fp32, but NVPTX still contracts packed ``mul.rn.f32x2`` /
    ``add.rn.f32x2`` into FMA (1 ulp apart on a third of arity-2 elements);
    inline asm keeps each multiply opaque so downstream adds keep reference
    rounding.
    """
    import triton
    import triton.language as tl

    if _mul_asm() == _MUL_ASM_HIP:
        @triton.jit
        def _mul(a, b):
            return tl.inline_asm_elementwise("v_mul_f32 $0, $1, $2;", "=v,v,v", [a, b],
                                             dtype=tl.float32, is_pure=True, pack=1)
    else:
        @triton.jit
        def _mul(a, b):
            return tl.inline_asm_elementwise("mul.f32 $0, $1, $2;", "=f,f,f", [a, b],
                                             dtype=tl.float32, is_pure=True, pack=1)

    return _mul


_Kernels = collections.namedtuple("_Kernels", "init step final traceback")


def _build():
    import triton
    import triton.language as tl

    _mul = _build_mul()

    @triton.jit
    def _tile_indices(axis: tl.constexpr, block: tl.constexpr):
        return tl.program_id(axis).to(tl.int64) * block + tl.arange(0, block)

    @triton.jit
    def _init_best(best, back, ctl, steps, LOW: tl.constexpr,
                   BACK_U8: tl.constexpr, BS: tl.constexpr, BC: tl.constexpr):
        """The pinned start, already reduced to its class minimum.

        State 0 starts at zero cost. All other states start at infinity.
        The first predecessor wins ties, so every initial predecessor is 0.
        """
        loff = tl.load(ctl + 1)
        m = tl.load(ctl + 2)
        ci = _tile_indices(1, BC)
        si = _tile_indices(0, BS)
        mask = (ci < m)[:, None] & (si < LOW)[None, :]
        val = tl.broadcast_to(tl.where(si[None, :] == 0, 0.0, float("inf")), (BC, BS))
        tl.store(best + ci[:, None] * LOW + si[None, :], val, mask=mask)
        slot = back + (loff + ci)[:, None] * (tl.cast(steps, tl.int64) * LOW) + si[None, :]
        if BACK_U8:
            tl.store(slot, tl.zeros([BC, BS], dtype=tl.uint8), mask=mask)
        else:
            tl.store(slot, tl.zeros([BC, BS], dtype=tl.int32), mask=mask)

    @triton.jit(do_not_specialize=["step", "back_step"])
    def _step_best(best_in, best_out, back, xptr, wptr, table, ctl,
                   cols, steps, step, back_step, low,
                   ARITY: tl.constexpr, FAN: tl.constexpr, RATE: tl.constexpr,
                   HAS_W: tl.constexpr, BACK_U8: tl.constexpr,
                   BL: tl.constexpr, BC: tl.constexpr,
                   SCAN_UNROLL: tl.constexpr):
        """One trellis step carrying the class minimum, never the front.

        Substituting ``cost_s[f*LOW + c] = best_(s-1)[(f*LOW + c) >> R] +
        B_(s-1)(f*LOW + c)`` into the class minimum removes the front from the
        recurrence:

            best_s[c]  = min over f of that sum        (first minimal f)
            back[s][c] = that argmin

        Compare candidates in state order with a strict minimum. This keeps the
        first predecessor on ties and preserves the reference's fp32 rounding.
        """
        goff = tl.load(ctl + 0)
        loff = tl.load(ctl + 1)
        m = tl.load(ctl + 2)
        cols = tl.cast(cols, tl.int64)
        low = tl.cast(low, tl.int64)
        li = _tile_indices(0, BL)            # classes c
        ci = _tile_indices(1, BC)            # columns
        mask_l = li < low
        mask_c = ci < m
        m2 = mask_c[:, None] & mask_l[None, :]
        base = ci[:, None] * low                                 # [BC, 1]
        xoff = step * (ARITY * cols) + goff + ci

        # Reuse the first target and weight across all predecessors.
        x0 = tl.load(xptr + xoff, mask=mask_c, other=0.0)[:, None]
        if HAS_W:
            w0 = tl.load(wptr + xoff, mask=mask_c, other=0.0)[:, None]

        # ``inf`` and a strict ``<`` from f = 0 is exactly the reference's
        # "seed with f = 0, then improve strictly": a finite first candidate
        # beats ``inf`` and lands at predecessor 0, an all-``inf`` class never
        # improves and stays at predecessor 0.  Written this way so the loop
        # body has no ``f == 0`` special case to broadcast against the tile.
        best = tl.full([BC, BL], float("inf"), tl.float32)
        pred = tl.zeros([BC, BL], dtype=tl.int32)
        if SCAN_UNROLL <= 0:
            for f in tl.static_range(0, FAN):
                state = f * low + li                             # [BL]
                prev = tl.load(best_in + base + (state >> RATE)[None, :],
                               mask=m2, other=float("inf"))
                d = x0 - tl.load(table + state * ARITY, mask=mask_l,
                                 other=0.0)[None, :]
                cost = _mul(d, d)
                if HAS_W:
                    cost = _mul(cost, w0)
                for k in tl.static_range(1, ARITY):
                    d = tl.load(xptr + xoff + k * cols, mask=mask_c,
                                other=0.0)[:, None] \
                        - tl.load(table + state * ARITY + k, mask=mask_l,
                                  other=0.0)[None, :]
                    e = _mul(d, d)
                    if HAS_W:
                        e = _mul(e, tl.load(wptr + xoff + k * cols, mask=mask_c,
                                            other=0.0)[:, None])
                    cost = cost + e
                cand = prev + cost
                take = cand < best
                best = tl.where(take, cand, best)
                pred = tl.where(take, f, pred)
        else:
            for f in tl.range(0, FAN, loop_unroll_factor=SCAN_UNROLL):
                state = f * low + li
                prev = tl.load(best_in + base + (state >> RATE)[None, :],
                               mask=m2, other=float("inf"))
                d = x0 - tl.load(table + state * ARITY, mask=mask_l,
                                 other=0.0)[None, :]
                cost = _mul(d, d)
                if HAS_W:
                    cost = _mul(cost, w0)
                for k in tl.static_range(1, ARITY):
                    d = tl.load(xptr + xoff + k * cols, mask=mask_c,
                                other=0.0)[:, None] \
                        - tl.load(table + state * ARITY + k, mask=mask_l,
                                  other=0.0)[None, :]
                    e = _mul(d, d)
                    if HAS_W:
                        e = _mul(e, tl.load(wptr + xoff + k * cols, mask=mask_c,
                                            other=0.0)[:, None])
                    cost = cost + e
                cand = prev + cost
                take = cand < best
                best = tl.where(take, cand, best)
                pred = tl.where(take, f, pred)

        tl.store(best_out + base + li[None, :], best, mask=m2)
        slot = back + (loff + ci)[:, None] * (steps * low) \
            + back_step * low + li[None, :]
        if BACK_U8:
            tl.store(slot, pred.to(tl.uint8), mask=m2)
        else:
            tl.store(slot, pred, mask=m2)

    @triton.jit(do_not_specialize=["step"])
    def _final_best(best_in, dst, xptr, wptr, table, ctl, cols, step, low,
                    ARITY: tl.constexpr, FAN: tl.constexpr, SIZE: tl.constexpr,
                    HAS_W: tl.constexpr, BL: tl.constexpr, BC: tl.constexpr):
        """The last step, written as a front, so the epilogue sees the reference's tensor.

        Write each class minimum plus the last branch cost. The epilogue then
        reduces the same state costs in the same order as the reference.
        """
        goff = tl.load(ctl + 0)
        loff = tl.load(ctl + 1)
        m = tl.load(ctl + 2)
        cols = tl.cast(cols, tl.int64)
        li = _tile_indices(0, BL)
        ci = _tile_indices(1, BC)
        mask_l = li < low
        mask_c = ci < m
        best = tl.load(best_in + ci[:, None] * low + li[None, :],
                       mask=mask_c[:, None] & mask_l[None, :], other=float("inf"))
        state = li[None, :, None] * FAN + tl.arange(0, FAN)[None, None, :]
        ml3 = mask_l[None, :, None]
        mc3 = mask_c[:, None, None]
        xoff = step * (ARITY * cols) + goff + ci
        d = tl.load(xptr + xoff, mask=mask_c, other=0.0)[:, None, None] \
            - tl.load(table + state * ARITY, mask=ml3, other=0.0)
        cost = _mul(d, d)
        if HAS_W:
            cost = _mul(cost, tl.load(wptr + xoff, mask=mask_c, other=0.0)[:, None, None])
        for k in tl.static_range(1, ARITY):
            d = tl.load(xptr + xoff + k * cols, mask=mask_c, other=0.0)[:, None, None] \
                - tl.load(table + state * ARITY + k, mask=ml3, other=0.0)
            e = _mul(d, d)
            if HAS_W:
                e = _mul(e, tl.load(wptr + xoff + k * cols, mask=mask_c,
                                    other=0.0)[:, None, None])
            cost = cost + e
        cost = best[:, :, None] + cost
        tl.store(dst + (loff + ci)[:, None, None] * SIZE
                 + state, cost, mask=mc3 & ml3)

    @triton.jit
    def _traceback(back, final_state, states, n, cols, steps, low, col0,
                   RATE: tl.constexpr, SHIFT: tl.constexpr, BC: tl.constexpr):
        """The shift register run backwards: ``s = (pred << (L-R)) | (s >> R)``."""
        cols = tl.cast(cols, tl.int64)
        low = tl.cast(low, tl.int64)
        ci = _tile_indices(0, BC)
        mask = ci < n
        s = tl.load(final_state + ci, mask=mask, other=0).to(tl.int32)
        cbase = ci * (steps * low)
        for i in range(0, steps):
            t = steps - 1 - i
            tl.store(states + t * cols + col0 + ci, s.to(tl.int64), mask=mask)
            lowbits = s >> RATE
            p = tl.load(back + cbase + t * low + lowbits, mask=mask, other=0).to(tl.int32)
            s = (p << SHIFT) | lowbits

    return _Kernels(_init_best, _step_best, _final_best, _traceback)


_CACHE: dict = {}


def _kernels():
    if "k" not in _CACHE:
        _CACHE["k"] = _build()
    return _CACHE["k"]


#: Zero selects a flat scan. Positive values unroll the runtime loop.
_SCAN_UNROLL_ENV = "TESSERA_WINDOW_SCAN_UNROLL"


def _resolve_scan_unroll() -> int:
    raw = os.environ.get(_SCAN_UNROLL_ENV)
    if raw is None or raw == "":
        return 32  # The GB10 scan sweep for #11 selected this factor.
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{_SCAN_UNROLL_ENV}={raw!r} is not an integer unroll factor") from exc


def _tile(fan: int, low: int, n: int):
    """Tile the final step over states and columns."""
    bl = 1
    while bl < low and bl * fan < 1024:
        bl *= 2
    bl = min(bl, low)
    bc = 1
    while bc < n and bl * fan * bc < 2048:
        bc *= 2
    warps = max(1, min(8, (bl * fan * bc) // 512))
    return bl, bc, warps


def _tile_best(low: int, n: int):
    """Class/column tile for the best-form step.

    ``_tile`` sizes a program by its ``FAN``-wide *output*; the best-form's
    output is one float per class with the ``FAN`` in a loop, so the same rule
    would leave a program ``FAN`` times too small.  Size it by the lanes
    instead -- about 256 class-column elements a program, never wider than the
    problem. The grid is ``(cdiv(low, bl), cdiv(width, bc))``; its overall
    dimensions also change when ``_layout`` admits a wider column batch.
    """
    bl = 1
    while bl < low and bl < 128:
        bl *= 2
    bl = min(bl, low)
    bc = 1
    while bc < n and bl * bc < 256:
        bc *= 2
    warps = max(1, min(8, (bl * bc) // 64))
    return bl, bc, warps


#: An explicit ``BL,BC,WARPS`` for the best-form step, so its tile can be
#: screened instead of assumed.  ``_tile_best``'s rule caps ``bl`` at 128 and
#: then admits only ``bc = 2``, because its budget test is ``bl * bc < 256``;
#: both production shapes therefore land on the same 128x2 at 4 warps, a point
#: chosen before ``_layout`` began admitting ``FAN`` times as many columns.
#: Whether that point is still right in the wider column shape is a
#: measurement, and this is the knob that takes it.
#:
#: Read per call and carried in the plan-cache key, like the other two window
#: knobs, so one process can put several tiles on one tensor.  Every tile
#: writes identical bytes: ``_step_best`` masks both axes (``li < low``,
#: ``ci < m``), so an oversized tile wastes lanes and changes nothing else.
#: A screen that cannot show identical states and an identical ``sse`` for
#: every configuration has measured something other than this tile.
_BEST_TILE_ENV = "TESSERA_WINDOW_BEST_TILE"


def _resolve_tile_best(low: int, n: int):
    raw = os.environ.get(_BEST_TILE_ENV)
    if raw is None or raw == "":
        return _tile_best(low, n)
    parts = raw.split(",")
    if len(parts) != 3:
        raise ValueError(
            f"{_BEST_TILE_ENV}={raw!r} is not BL,BC,WARPS")
    try:
        bl, bc, warps = (int(x) for x in parts)
    except ValueError as exc:
        raise ValueError(
            f"{_BEST_TILE_ENV}={raw!r} is not three integers") from exc
    for name, v, hi in (("BL", bl, 1 << 16), ("BC", bc, 1 << 16),
                        ("WARPS", warps, 32)):
        # Triton takes powers of two for a block size and for a warp count,
        # and rejects them late and obscurely.  Refuse here, where the name of
        # the setting is still in hand.
        if v < 1 or v > hi or (v & (v - 1)):
            raise ValueError(
                f"{_BEST_TILE_ENV}={raw!r}: {name}={v} is not a power of two "
                f"in [1, {hi}]")
    return bl, bc, warps


def _layout(device, low: int, cols: int, chunk: int):
    """Fit two fp32 buffers of class minima in the column budget.

    Each descriptor holds the global column offset, the offset in the chunk,
    and the number of columns in the batch.
    """
    nmax = min(chunk, cols)
    width = max(1, min(_l2_budget(device) // (2 * low * 4), nmax))
    descs = []
    for start in range(0, cols, chunk):
        n = min(chunk, cols - start)
        for c0 in range(0, n, width):
            descs.append((start + c0, c0, min(width, n - c0)))
    return nmax, width, descs


class _WindowPlan:
    """One window Viterbi's tensors, and the graph that replays its batch.

    ``one_batch`` is **the definition** of the fused window trellis -- the
    per-call path and the persistent path both execute this method, so they
    cannot drift.  What differs between them is only where the tensors come
    from: a per-call plan points straight at the caller's targets and throws
    its scratch away, and a persistent plan owns both so the addresses are
    stable enough to capture once and replay for every later call.

    Why a persistent plan at all (issue #94): every batch is the same
    ``1 + steps`` launches at the same pointers, with only the three-integer
    descriptor moving, and the descriptor lives on the device so one capture
    covers every batch.  A call wide enough to run six batches used to
    capture inside itself, and keep nothing.  LDLQ makes the calls narrow
    instead of few -- ``ldl_block`` columns is ONE batch -- so the same tensor,
    same table, same rate ran captured when it was encoded in one call and
    eager when it was encoded in ``cols / ldl_block`` of them, hundreds of
    times a pass, plus a fresh allocate and a fresh board query each time.
    A batched LDLQ (tessera#385) then made those hundreds of calls wide, and
    the per-call capture would have been paid hundreds of times; the plan is
    now persistent at every width (``_plan_for_call``).
    """

    __slots__ = ("device", "rows", "cols", "arity", "size", "rate", "chunk",
                 "steps", "fan", "low", "back_u8", "nmax", "width",
                 "bl", "bc", "warps", "scan_unroll", "grid", "cgrid", "bs",
                 "cbc", "owns_input", "tuples", "wrows", "table", "front_all",
                 "back", "cur", "nxt", "ctl", "desc", "batches", "graph",
                 "done", "bbl", "bbc", "bwarps", "bgrid")

    def __init__(self, *, device, rows, cols, arity, size, rate, chunk,
                 has_weights, owns_input):
        import triton

        self.device, self.rows, self.cols = device, rows, cols
        self.arity, self.size, self.rate, self.chunk = arity, size, rate, chunk
        self.owns_input = owns_input
        self.steps = steps = rows // arity
        self.fan = fan = 1 << rate
        self.low = low = size >> rate
        self.back_u8 = back_u8 = fan <= 256

        nmax, width, descs = _layout(device, low, cols, chunk)
        self.nmax, self.width = nmax, width

        self.front_all = torch.empty(nmax, size, dtype=torch.float32, device=device)
        self.back = torch.empty(nmax, steps, low,
                                dtype=torch.uint8 if back_u8 else torch.int32,
                                device=device)
        self.cur = torch.empty(width, low, dtype=torch.float32, device=device)
        self.nxt = torch.empty(width, low, dtype=torch.float32, device=device)

        self.bl, self.bc, self.warps = _tile(fan, low, width)
        self.bbl, self.bbc, self.bwarps = _resolve_tile_best(low, width)
        self.scan_unroll = _resolve_scan_unroll()
        self.grid = (triton.cdiv(low, self.bl), triton.cdiv(width, self.bc))
        self.bgrid = (triton.cdiv(low, self.bbl), triton.cdiv(width, self.bbc))
        self.bs = bs = min(low, 1024)
        self.cbc = cbc = max(1, 2048 // bs)
        self.cgrid = (triton.cdiv(low, bs), triton.cdiv(width, cbc))

        # A persistent plan ships the descriptors to the device once instead
        # of once per call: ``torch.tensor(descs, device=...)`` is a host
        # allocation, a walk over a Python list and a copy over the bus, and
        # under LDLQ it was one of those per column block per refit pass.
        self.batches = len(descs)
        self.ctl = torch.empty(3, dtype=torch.int32, device=device)
        self.desc = torch.tensor(descs, dtype=torch.int32, device=device)

        # A captured graph reads its inputs from fixed addresses, so a
        # persistent plan owns them and ``bind`` copies in; a per-call plan
        # points at the caller's tensors and copies nothing beyond the
        # ``.float().contiguous()`` the kernels need anyway.
        if owns_input:
            self.tuples = torch.empty(steps, arity, cols, dtype=torch.float32,
                                      device=device)
            self.wrows = (torch.empty(steps, arity, cols, dtype=torch.float32,
                                      device=device) if has_weights else None)
            self.table = torch.empty(size, arity, dtype=torch.float32, device=device)
        else:
            self.tuples = self.wrows = self.table = None
        self.graph = None
        # The fence a cache hit waits on before touching this plan's scratch:
        # recorded after the LAST reader of ``back`` (the traceback launch).
        # No host sync covers it: the chunk loop never waits on the device.
        self.done = None

    def wait_previous(self):
        """Order this call's writes after the previous call's last reader.

        Thread-local caching stops two THREADS from sharing a plan; it does
        not stop one thread from replaying a cached plan under a second CUDA
        stream while the first stream's traceback is still reading
        ``self.back`` (issue #244).  Waiting on ``done`` from the new call's
        current stream closes that: it is a stream-level wait, free when the
        two streams are one, and never a device-wide synchronize.
        """
        if self.done is not None:
            torch.cuda.current_stream(self.device).wait_event(self.done)

    def record_done(self):
        """Record the fence ``wait_previous`` waits on, after the traceback."""
        if self.done is None:
            self.done = torch.cuda.Event()
        self.done.record(torch.cuda.current_stream(self.device))

    def drain(self):
        """Host-wait until this plan's last reader has finished.

        For eviction and cache clearing: after this the plan's buffers may be
        freed even though the caching allocator only orders their reuse
        against the stream they were allocated on, not the stream the last
        call ran them on.
        """
        if self.done is not None:
            self.done.synchronize()

    def bind(self, targets, vectors, weights):
        """Point the plan at this call's inputs, copying only if it owns them.

        The copy is exact: ``copy_`` into an fp32 buffer rounds a wider source
        the way ``.float()`` does, and an fp32 source is moved unchanged.  So
        both spellings hand the kernels the identical bits, which is what lets
        ``tests/test_window_graph`` demand byte equality rather than a
        tolerance.
        """
        steps, arity, cols = self.steps, self.arity, self.cols
        if self.owns_input:
            self.tuples.copy_(targets.reshape(steps, arity, cols))
            if self.wrows is not None:
                self.wrows.copy_(weights.reshape(steps, arity, cols))
            self.table.copy_(vectors)
        else:
            self.tuples = targets.float().reshape(steps, arity, cols).contiguous()
            self.wrows = (None if weights is None else
                          weights.float().reshape(steps, arity, cols).contiguous())
            self.table = vectors.float().to(self.device).contiguous()

    def one_batch(self):
        """Carry class minima between steps. Write full state costs once at the end."""
        kernels = _kernels()
        kernels.init[self.cgrid](self.cur, self.back, self.ctl, self.steps,
                                 LOW=self.low, BACK_U8=self.back_u8,
                                 BS=self.bs, BC=self.cbc, num_warps=4)
        a, b = self.cur, self.nxt
        for step in range(self.steps - 1):
            kernels.step[self.bgrid](
                a, b, self.back, self.tuples,
                self.tuples if self.wrows is None else self.wrows, self.table,
                self.ctl, self.cols, self.steps, step, step + 1, self.low,
                ARITY=self.arity, FAN=self.fan, RATE=self.rate,
                HAS_W=self.wrows is not None, BACK_U8=self.back_u8,
                BL=self.bbl, BC=self.bbc, SCAN_UNROLL=self.scan_unroll,
                num_warps=self.bwarps, enable_fp_fusion=False,
            )
            a, b = b, a
        kernels.final[self.grid](
            a, self.front_all, self.tuples,
            self.tuples if self.wrows is None else self.wrows, self.table,
            self.ctl, self.cols, self.steps - 1, self.low,
            ARITY=self.arity, FAN=self.fan, SIZE=self.size,
            HAS_W=self.wrows is not None, BL=self.bl, BC=self.bc,
            num_warps=self.warps, enable_fp_fusion=False,
        )

    def capture(self):
        """Warm on a side stream, then capture ``one_batch`` as one graph.

        One capture at a time, per process.  A capture is a few milliseconds
        and the replays are the long pole, so serialising the captures costs
        nothing; running them concurrently costs the graph.  Two things break
        a concurrent capture: under CUDA's default ``global`` error mode any
        CUDA call from *another* thread while a capture is open faults it (an
        allocator call from a second worker encoding its own unit is enough),
        and even ``thread_local`` mode leaves the two captures' begin/end
        bookkeeping -- ``torch.cuda.graph`` synchronises the device and empties
        the cache on entry -- to invalidate each other.  Encoder workers
        process units concurrently in one process, so the capture takes the lock
        and stays thread-local; replays, eager launches, allocations and
        stream-level syncs (``.item()``, ``.cpu()``) on the other threads
        proceed.  The lock is shared with ``encode``'s coset-trellis capture so
        a window capture and a TCQ capture cannot overlap either.  The one call
        no mode permits while a capture is open anywhere is a device-wide
        ``torch.cuda.synchronize()``: nothing in this package makes one, and a
        threaded caller must not either.
        """
        with _CAPTURE_LOCK:
            self.ctl.copy_(self.desc[0])
            warm = torch.cuda.Stream()
            warm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warm):
                self.one_batch()             # compiles and warms; capture runs nothing
            torch.cuda.current_stream().wait_stream(warm)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                self.one_batch()
        self.graph = graph

    def replay(self):
        if self.graph is None:
            self.one_batch()
        else:
            self.graph.replay()


def _plan_for_call(*, device, rows, cols, arity, size, rate, chunk, has_weights):
    """The plan this call runs on, and whether it should be captured.

    Two rules:

    * ``TESSERA_WINDOW_GRAPH=0`` is the eager loop on a per-call plan -- the
      spelling that owns nothing, so it is also the control an A/B measures
      against.
    * otherwise a shape gets a PERSISTENT plan the second time it is asked
      for (the first time at ``TESSERA_WINDOW_GRAPH=1``), so the capture is
      paid once and replayed by every call after -- which is what turns
      LDLQ's hundreds of one-batch calls from hundreds of eager step loops
      into hundreds of replays (issue #94), and a batched LDLQ's hundreds of
      wide calls from hundreds of captures into hundreds of replays
      (tessera#385).  The first call of a shape stays eager on a per-call
      plan, so a shape seen once never buys a capture it cannot use.

    There used to be a third: a call wide enough to run six batches captured
    inside itself and kept nothing.  See ``_WINDOW_GRAPH_MIN_CALLS`` for why
    that rule went.
    """
    forced = _resolve_graph()
    plans, seen = _window_maps()
    key = (device, rows, cols, arity, size, rate, chunk, has_weights,
           _L2_BUDGET, os.environ.get(_SCAN_UNROLL_ENV, ""),
           os.environ.get(_BEST_TILE_ENV, ""))

    def fresh(owns):
        return _WindowPlan(device=device, rows=rows, cols=cols, arity=arity,
                           size=size, rate=rate, chunk=chunk,
                           has_weights=has_weights, owns_input=owns)

    if forced is False:
        # Ahead of the lookup on purpose: ``0`` is the eager control, and a
        # plan cached earlier under ``auto`` must not replay a graph behind it.
        return fresh(False), False

    plan = plans.get(key)
    if plan is not None:
        plans.move_to_end(key)
        return plan, True

    count = seen.get(key, 0) + 1
    seen[key] = count
    seen.move_to_end(key)
    while len(seen) > 64:
        seen.popitem(last=False)

    if forced is None and count < _WINDOW_GRAPH_MIN_CALLS:
        return fresh(False), False
    plan = fresh(True)
    plans[key] = plan
    while len(plans) > _WINDOW_PLAN_CACHE:
        plans.popitem(last=False)[1].drain()
    return plan, True


def viterbi_window_fused(targets, vectors, window_bits: int, rate: int,
                         weights=None, chunk: int = 512, want_sse: bool = True):
    """The fused CUDA path behind ``encode.viterbi_window``.

    Same arguments, same returns, identical states and identical sse.
    Callers go through ``viterbi_window``; this entry point exists so the
    tests can pin the implementation.

    The machine is picked by ``_plan_for_call`` and is never the answer: a
    per-call plan and a persistent one run the same ``one_batch`` over the same
    values in the same order, and the epilogue below -- the final ``min`` over
    states, the per-chunk ``final.sum()`` and the traceback -- runs on the host
    stream either way, so the ``sse`` float is summed in the reference's order
    whichever plan produced the front.

    **The chunk loop never waits on the device.**  The reference accumulates
    ``sse += float(final.sum())`` per chunk, and ``float()`` is a host sync:
    the encoder's whole pass used to stop at every chunk for one round trip,
    which left the GPU idle for the trip and the host's next launches, ~10 %
    of a batched pass, and every call started from an empty queue.  Here the
    same fp32 ``final.sum()`` is added into a float64 device scalar in chunk
    order -- ``float(x)`` converts an fp32 exactly, and a float64 ``add_`` is
    the same IEEE addition the host loop did -- so the value read once at the
    end is the reference's float, bit for bit, and the host runs ahead of the
    device through the pass. With ``want_sse=False``, the encoder skips the
    accumulator, the chunk sums and the host read. It returns ``None`` for the cost.
    """
    import triton

    traceback_kernel = _kernels().traceback
    device = targets.device
    rows, cols = targets.shape
    size, arity = vectors.shape
    steps = rows // arity
    low = size >> rate

    if steps == 0 or cols == 0:
        # Empty inputs have no initial predecessor or final branch cost.
        return (torch.empty(steps, cols, dtype=torch.long, device=device),
                0.0 if want_sse else None)

    plan, wants_graph = _plan_for_call(
        device=device, rows=rows, cols=cols, arity=arity, size=size, rate=rate,
        chunk=chunk, has_weights=weights is not None)
    plan.wait_previous()      # a cache hit on another stream must not overwrite
    plan.bind(targets, vectors, weights)
    if wants_graph and plan.graph is None:
        plan.capture()

    states = torch.empty(steps, cols, dtype=torch.long, device=device)
    if want_sse:
        sse_acc = torch.zeros((), dtype=torch.float64, device=device)
    b = 0
    for start in range(0, cols, chunk):
        n = min(chunk, cols - start)
        for _ in range(0, n, plan.width):
            plan.ctl.copy_(plan.desc[b])
            b += 1
            plan.replay()

        cost = plan.front_all[:n].t().contiguous()            # [size, n]
        final, state = cost.min(dim=0)                        # [n]
        if want_sse:
            sse_acc.add_(final.sum().to(torch.float64))
        tb = 128
        traceback_kernel[(triton.cdiv(n, tb),)](
            plan.back, state.to(torch.int32), states, n, cols, steps, low, start,
            RATE=rate, SHIFT=window_bits - rate, BC=tb,
            num_warps=4, enable_fp_fusion=False,
        )
    if plan.owns_input:
        # A persistent plan outlives this call and nothing above waited on
        # the device, so the last traceback is still reading ``plan.back``
        # when this returns; the event is what the next cache hit (possibly
        # on another stream) orders itself behind.
        plan.record_done()
    return states, (float(sse_acc) if want_sse else None)
