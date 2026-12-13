"""Routing-weighted per-expert input Hessians, streamed one MoE layer at a time.

A routed expert only sees the tokens the router sends it, so quantizing every
expert against the layer's one shared input Hessian prices a distribution the
expert is never served.  This module builds the Hessian each expert is served:

    H_shared  = (1/N) sum_t x_t x_t^T                     every calibration token
    H_routed  = sum_t p_te x_t x_t^T / sum_t p_te         tokens, weighted by routing
    H_e       = (1 - eps) H_routed_e + eps H_shared       the convex blend

``p_te`` is the weight the router gives expert ``e`` on token ``t`` (zero when
the router does not select it).  Every matrix is a *mean* -- its scale is that
of ``H_shared`` -- so the two blend terms are commensurable.

**The ExLlamaV3 token-weight form is this blend.**  ExLlamaV3's
``--moe_affinity_eps`` (``conversion/moe_affinity.py``) weights token ``t`` by
``w_t = a + p_te / pbar_e`` with ``pbar_e = (1/N) sum_t p_te`` (the mean over
ALL calibration tokens, ``p`` zero where unrouted).  Then

    sum_t w_t x x^T / sum_t w_t = (a H_shared + H_routed_e) / (1 + a),

which is ``H_e`` at ``eps = a / (1 + a)``.  :func:`convex_eps` is that map; the
two parameterisations are one object, not two arms.

**Closed forms.**  ``eps = 1`` gives ``H_shared`` and ``eps = 0`` gives
``H_routed_e``, each exactly (a zero times a finite is an exact zero).  An
expert with no routed mass has no ``H_routed``; it collapses to ``H_shared``,
which is the ``eps -> 1`` limit and the only choice that cannot rank-collapse.
Uniform routing (``p_te`` constant in ``t``) makes ``H_routed = H_shared``.

**Numerics.**  Accumulation is float64; the output is float32, symmetrised as
``0.5 (H + H^T)`` before the cast, so it is exactly symmetric.  A convex
combination of PSD matrices is PSD.

**Streaming.**  :func:`stream_layer` takes a *replayable* source of the layer's
cached inputs and hands each finalized ``H_e`` to a consumer ``sink`` at once.
It writes nothing and retains nothing past the layer.  When the accumulators
for every expert exceed ``budget_bytes`` the experts run in deterministic
index-ordered chunks.  Smaller budgets use one expert at a time and replay
the inputs for pairs of transposed tiles.  :func:`stream_layers` repeats
that process layer by layer.

``budget_bytes`` bounds the accounted accumulator bytes: the shared and expert
float64 accumulators and the finalize temporaries.  The per-batch float64
copies are reported apart (``peak_batch_bytes``); the caller's own batch
tensors and what ``sink`` keeps are not counted.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import hashlib
import math

import torch

from .errors import GrammarError

__all__ = ["DEFAULT_EPS", "LayerReceipt", "convex_eps", "require_batch", "stream_layer",
           "stream_layers"]

#: ExLlamaV3's documented typical affinity eps (a token weight, not a blend
#: fraction); issue #2910 states the blend with the same number.  The default
#: is the issue's, applied as the blend fraction ``eps`` below.
DEFAULT_EPS = 0.01

ACCUMULATOR_BYTES = 8   # float64
OUTPUT_BYTES = 4        # float32


@dataclass(frozen=True)
class LayerReceipt:
    """What one layer's stream did.  Counts are exact.  The byte figures are this
    module's tensors. They exclude internal BLAS workspace."""

    tokens: int
    calibration_sha256: str
    experts: int
    chunk: int                         #: experts accumulated per pass
    passes: int
    routed_mass: tuple[float, ...]     #: sum_t p_te per expert
    routed_tokens: tuple[int, ...]     #: tokens with p_te > 0 per expert
    zero_mass_experts: tuple[int, ...]  #: experts that collapsed to H_shared
    peak_bytes: int                    #: peak accumulator + finalize bytes (<= budget_bytes)
    peak_batch_bytes: int              #: peak per-batch float64 copies (set by the batch size)


def convex_eps(token_eps: float) -> float:
    """Blend fraction of the ExLlamaV3 weight ``token_eps + p_te / mean_t p_te``."""
    _require_unit_interval("token_eps", token_eps, closed_top=False)
    return token_eps / (1.0 + token_eps)


def _require_unit_interval(name, value, *, closed_top=True):
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or
            not math.isfinite(value) or value < 0 or (closed_top and value > 1)):
        raise GrammarError(f"{name} must be a finite number in [0, {1 if closed_top else 'inf'}"
                           f"{']' if closed_top else ')'}, got {value!r}")


class _Ledger:
    """Live and peak bytes of the float64/float32 tensors this module allocates,
    in two books: accumulators and finalize (what ``budget_bytes`` bounds) and
    per-batch copies (what the caller's batch size sets)."""

    def __init__(self):
        self.live = self.peak = self.batch_live = self.batch_peak = 0

    def hold(self, nbytes, *, batch=False):
        if batch:
            self.batch_live += nbytes
            self.batch_peak = max(self.batch_peak, self.batch_live)
        else:
            self.live += nbytes
            self.peak = max(self.peak, self.live)

    def release(self, nbytes, *, batch=False):
        if batch:
            self.batch_live -= nbytes
        else:
            self.live -= nbytes


def require_batch(x, r, width, experts):
    """Refuse a malformed ``(inputs, routing_weights)`` batch, naming the field.

    One rule for every consumer of a layer's tokens (this stream and the A/B
    gate's held-out scoring).  The dtype is checked before any cast, because a
    cast to float64 drops a complex tensor's imaginary part and turns bool and
    integer inputs into numbers nobody captured.
    """
    for field, tensor in (("inputs", x), ("routing_weights", r)):
        if not isinstance(tensor, torch.Tensor):
            raise GrammarError(f"{field}: expected a tensor, got {type(tensor).__name__}")
        if not tensor.dtype.is_floating_point:
            raise GrammarError(f"{field}: dtype must be a real floating type, got {tensor.dtype}")
    if x.ndim != 2 or x.shape[1] != width:
        raise GrammarError(f"inputs: expected [n, {width}], got {tuple(x.shape)}")
    if r.shape != (x.shape[0], experts):
        raise GrammarError(f"routing_weights: expected [{x.shape[0]}, {experts}] to match "
                           f"inputs and experts, got {tuple(r.shape)}")
    if not bool(torch.isfinite(x).all()):
        raise GrammarError("inputs: calibration inputs hold NaN or Inf")
    if not bool(torch.isfinite(r).all()) or bool((r < 0).any()):
        raise GrammarError("routing_weights: routing weights must be finite and non-negative")


class _Replay:
    """Bind each pass to the same ordered input and routing batches."""

    def __init__(self, source, width, experts):
        self.source, self.width, self.experts = source, width, experts
        self.digest = None

    def __call__(self):
        digest = hashlib.sha256()
        for x, r in self.source():
            require_batch(x, r, self.width, self.experts)
            for t in (x, r):
                digest.update(f"{t.dtype} {tuple(t.shape)}\n".encode())
                # A singleton last column can be contiguous with any stride.
                data = t.detach().resolve_neg().cpu().contiguous().unsqueeze(-1)
                digest.update(data.view(torch.uint8).numpy())
                del data
            yield x, r
        current = digest.hexdigest()
        if self.digest is not None and current != self.digest:
            raise GrammarError("batches are not replayable: inputs or routing_weights changed")
        self.digest = current


@dataclass(frozen=True)
class _Plan:
    mode: str
    chunk: int
    cells: int  # Gram entries per expert per pass, including both orientations
    peak_bytes: int


def _plan_layer(width, experts, budget_bytes):
    for name, value in (("width", width), ("experts", experts)):
        if type(value) is not int or value < 1:
            raise GrammarError(f"{name} must be a positive integer, got {value!r}")
    area = width * width
    square, output = ACCUMULATOR_BYTES * area, OUTPUT_BYTES * area
    fixed = 3 * square + output
    if budget_bytes is None:
        budget_bytes = fixed + experts * square
    if type(budget_bytes) is not int:
        raise GrammarError(f"budget_bytes must be a positive integer, got {budget_bytes!r}")
    chunk = min(experts, (budget_bytes - fixed) // square)
    if chunk >= 1:
        return _Plan("chunk", chunk, area, fixed + chunk * square)
    # A diagonal scalar needs one cell. An off-diagonal pair needs two.
    pair = min(area, 2)
    minimum = output + 2 * pair * ACCUMULATOR_BYTES
    if budget_bytes < minimum:
        raise GrammarError(f"budget_bytes {budget_bytes} at width {width} needs at least {minimum} bytes")
    available = (budget_bytes - output) // ACCUMULATOR_BYTES
    if available >= 2 * area:
        return _Plan("resident", 1, area, output + 2 * square)
    if available >= area + pair:
        cells = available - area
        return _Plan("routed", 1, cells, output + square + cells * ACCUMULATOR_BYTES)
    cells = available // 2
    return _Plan("both", 1, cells, output + 2 * cells * ACCUMULATOR_BYTES)


def _tiles(width, capacity):
    """Pack a square and its transposed pairs into passes. Split only at a pass boundary."""
    full = slice(0, width)
    pending = [(full, full)]
    group, free = [], capacity
    while pending:
        r, c = pending.pop()
        h, w = r.stop - r.start, c.stop - c.start
        size = h * w * (1 if r == c else 2)
        if size <= free:
            group.append((r, c))
            free -= size
        elif free < 2:
            yield group
            group, free = [], capacity
            pending.append((r, c))
        elif r == c:
            mid = r.start + h // 2
            a, b = slice(r.start, mid), slice(mid, r.stop)
            pending.extend(((b, b), (a, a), (a, b)))
        else:
            if h > w:
                r, c, h, w = c, r, w, h
            mid = c.start + (free // (2 * h) or w // 2)
            pending.extend(((r, slice(mid, c.stop)), (r, slice(c.start, mid))))
    yield group


def _blocks(group, buffer):
    """Map each direction to disjoint contiguous storage in the pass buffer."""
    offset = 0
    for r, c in group:
        h, w = r.stop - r.start, c.stop - c.start
        n = h * w
        forward = buffer[offset:offset + n].view(h, w)
        offset += n
        reverse = forward
        if r != c:
            reverse = buffer[offset:offset + n].view(w, h)
            offset += n
        yield r, c, forward, reverse


def _gram(group, buffer, left, right):
    for r, c, forward, reverse in _blocks(group, buffer):
        forward.addmm_(left[:, r].T, right[:, c])
        if r != c:
            reverse.addmm_(left[:, c].T, right[:, r])


def _pass(batches, lo, hi, shared, routed, mass, count, device, ledger, group, first):
    """One walk of the cached inputs, accumulating experts ``[lo, hi)``."""
    tokens = 0
    for x, r in batches():
        columns = r[:, lo:hi]
        x64, r64 = x.to(device, torch.float64), columns.to(device, torch.float64)
        batch_bytes = (0 if x64 is x else x64.nbytes) + (0 if r64 is columns else r64.nbytes)
        ledger.hold(batch_bytes, batch=True)
        tokens += x64.shape[0]
        if shared is not None:
            if shared.ndim == 2:
                shared.addmm_(x64.T, x64)
            else:
                _gram(group, shared, x64, x64)
        for e in range(lo, hi):
            rows = torch.nonzero(r64[:, e - lo] > 0).flatten()
            if rows.numel() == 0:
                continue
            w = r64[rows, e - lo]
            ledger.hold(w.nbytes, batch=True)
            if first:
                ledger.hold(ACCUMULATOR_BYTES, batch=True)
                mass[e] += float(w.sum())
                ledger.release(ACCUMULATOR_BYTES, batch=True)
                if not math.isfinite(mass[e]):
                    raise GrammarError(f"routing_weights: the routed mass of expert {e} overflows float64")
                count[e] += int(rows.numel())
            weighted = x64.index_select(0, rows)
            ledger.hold(weighted.nbytes, batch=True)
            weighted.mul_(w[:, None])
            ledger.release(w.nbytes, batch=True)
            del w
            xs = x64.index_select(0, rows)
            ledger.hold(xs.nbytes, batch=True)
            _gram(group, routed[e - lo], weighted, xs)
            ledger.release(weighted.nbytes + xs.nbytes, batch=True)
            del weighted, xs
        ledger.release(batch_bytes, batch=True)
        del x64, r64, columns
    return tokens


def _blend(shared_mean, routed, mass, eps):
    if mass <= 0.0 or eps == 1.0:
        return routed.copy_(shared_mean)
    return routed.div_(mass).mul_(1.0 - eps).add_(shared_mean, alpha=eps)


def _finalize(shared_mean, routed, mass, eps):
    """Return the symmetric float64 mean for a full expert."""
    blend = _blend(shared_mean, routed.clone(), mass, eps)
    return (blend + blend.T).mul_(0.5)


def _mirror(out, r, c, forward, reverse):
    forward.add_(reverse.T).mul_(0.5)
    out[r, c].copy_(forward)
    out[c, r].copy_(out[r, c].T)


def _diagonal(out, blend):
    """Use a finished quadrant as scratch for both diagonal quadrants."""
    n = len(blend) // 2
    if len(blend) % 2:
        _mirror(out, slice(-1, None), slice(None, -1), blend[-1:, :-1], blend[:-1, -1:])
        out[-1, -1].copy_(blend[-1, -1])
    if n:
        a, b = slice(0, n), slice(n, 2 * n)
        scratch = blend[a, b]
        _mirror(out, a, b, scratch, blend[b, a])
        for s in (a, b):
            torch.add(blend[s, s], blend[s, s].T, out=scratch)
            out[s, s].copy_(scratch.mul_(0.5))


def _write_tiles(out, group, shared, routed, mass, eps):
    local = shared.ndim == 1
    if local:
        _blend(shared, routed, mass, eps)
    for r, c, forward, reverse in _blocks(group, routed):
        if not local:
            _blend(shared[r, c], forward, mass, eps)
        if r == c:
            _diagonal(out[r, c], forward)
        else:
            if not local:
                _blend(shared[c, r], reverse, mass, eps)
            _mirror(out, r, c, forward, reverse)


@torch.no_grad()
def stream_layer(batches: Callable[[], Iterable[tuple[torch.Tensor, torch.Tensor]]], *,
                 width: int, experts: int,
                 sink: Callable[[int, torch.Tensor], None],
                 eps: float = DEFAULT_EPS, budget_bytes: "int | None" = None,
                 device: "str | torch.device" = "cpu") -> LayerReceipt:
    """Stream one layer's cached inputs; call ``sink(expert, H_e)`` for each expert.

    ``batches()`` returns a fresh iterable of ``(inputs [n, width],
    routing_weights [n, experts])`` each call -- the layer's cached inputs,
    replayed once per chunk or tile group.  ``sink`` gets experts in ascending order and owns
    the float32 ``[width, width]`` tensor it receives.  ``budget_bytes`` bounds
    the accounted bytes (see the module docstring); ``None`` runs every expert
    in one pass.
    """
    _require_unit_interval("eps", eps)
    plan = _plan_layer(width, experts, budget_bytes)
    chunk = plan.chunk
    batches = _Replay(batches, width, experts)
    ledger = _Ledger()
    shape = (plan.cells,) if plan.mode == "both" else (width, width)
    shared = torch.empty(shape, dtype=torch.float64, device=device)
    ledger.hold(shared.nbytes)
    mass, count = [0.0] * experts, [0] * experts
    tokens = passes = 0
    for lo in range(0, experts, chunk):
        hi = min(lo + chunk, experts)
        routed = shared.new_empty((hi - lo, plan.cells))
        ledger.hold(routed.nbytes)
        for index, group in enumerate(_tiles(width, plan.cells)):
            accumulate = plan.mode == "both" or passes == 0
            seen = _pass(batches, lo, hi, shared.zero_() if accumulate else None,
                         routed.zero_(), mass, count, device, ledger, group, index == 0)
            if passes == 0:
                tokens = seen
                if tokens == 0:
                    raise GrammarError("inputs: no calibration tokens")
            passes += 1
            if accumulate:
                shared.div_(tokens)
            if plan.mode != "chunk":
                if index == 0:
                    out = torch.empty(width, width, dtype=torch.float32, device=device)
                    ledger.hold(out.nbytes)
                _write_tiles(out, group, shared, routed[0], mass[lo], eps)
        for e in range(lo, hi):
            if plan.mode == "chunk":
                out = torch.empty(width, width, dtype=torch.float32, device=device)
                ledger.hold(out.nbytes + 2 * shared.nbytes)
                out.copy_(_finalize(shared, routed[e - lo].view_as(shared), mass[e], eps))
                ledger.release(2 * shared.nbytes)
            if e == hi - 1:
                ledger.release(routed.nbytes)
                del routed
            ledger.hold(2 * OUTPUT_BYTES)
            finite = all(math.isfinite(float(v)) for v in torch.aminmax(out))
            ledger.release(2 * OUTPUT_BYTES)
            if not finite:
                raise GrammarError(
                    f"H_e: expert {e}'s Hessian is not finite in float32 (inputs or routing "
                    f"weights too large for float32 output, or float64 accumulation overflowed)")
            sink(e, out)
            ledger.release(out.nbytes)
            del out
    ledger.release(shared.nbytes)
    return LayerReceipt(
        tokens=tokens, experts=experts, chunk=chunk, passes=passes, calibration_sha256=batches.digest,
        routed_mass=tuple(mass), routed_tokens=tuple(count),
        zero_mass_experts=tuple(e for e in range(experts) if mass[e] <= 0.0),
        peak_bytes=ledger.peak, peak_batch_bytes=ledger.batch_peak)


def stream_layers(layers: Iterable[tuple[str, Callable]], *, width: int, experts: int,
                  sink: Callable[[str, int, torch.Tensor], None],
                  **kwargs) -> dict[str, LayerReceipt]:
    """:func:`stream_layer` over ``(name, batches)`` pairs, one layer at a time.

    ``sink(name, expert, H_e)``.  A layer's accumulators are gone before the
    next layer's ``batches`` is first called, so the accounted peak of the run
    is the largest layer's, not the sum.  ``layers`` may be a generator that
    produces each layer's inputs lazily.
    """
    return {name: stream_layer(batches, width=width, experts=experts,
                               sink=lambda e, H, name=name: sink(name, e, H), **kwargs)
            for name, batches in layers}
