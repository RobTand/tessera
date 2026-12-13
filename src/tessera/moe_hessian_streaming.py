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
index-ordered chunks, one pass over the cached inputs per chunk; each expert's
accumulation order is the same under every chunking, so the output does not
depend on the budget.  :func:`stream_layers` repeats that layer by layer.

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
    module's ledger of its own tensors, not an allocator reading: the temporaries
    of ``x.T @ x`` and ``@`` are outside it."""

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


def _pass(batches, lo, hi, shared, routed, mass, count, device, ledger):
    """One walk of the cached inputs, accumulating experts ``[lo, hi)``."""
    tokens = 0
    for x, r in batches():
        x64, r64 = x.to(device, torch.float64), r[:, lo:hi].to(device, torch.float64)
        batch_bytes = ACCUMULATOR_BYTES * (x64.numel() + r64.numel())
        ledger.hold(batch_bytes, batch=True)
        tokens += x64.shape[0]
        if shared is not None:
            shared += x64.T @ x64
        for e in range(lo, hi):
            rows = torch.nonzero(r64[:, e - lo] > 0).flatten()
            if rows.numel() == 0:
                continue
            xs, w = x64.index_select(0, rows), r64[rows, e - lo]
            ledger.hold(ACCUMULATOR_BYTES * 2 * xs.numel(), batch=True)
            routed[e - lo] += (xs * w[:, None]).T @ xs
            ledger.release(ACCUMULATOR_BYTES * 2 * xs.numel(), batch=True)
            mass[e] += float(w.sum())
            if not math.isfinite(mass[e]):
                raise GrammarError(f"routing_weights: the routed mass of expert {e} overflows float64")
            count[e] += int(rows.numel())
        ledger.release(batch_bytes, batch=True)
    return tokens


def _finalize(shared_mean, routed, mass, eps):
    """``H_e`` in float64 (symmetrised), from one routed accumulator."""
    if mass <= 0.0:
        blend = shared_mean.clone()
    else:
        blend = (routed / mass).mul_(1.0 - eps).add_(shared_mean, alpha=eps)
    symmetric = blend + blend.T
    return symmetric.mul_(0.5)


@torch.no_grad()
def stream_layer(batches: Callable[[], Iterable[tuple[torch.Tensor, torch.Tensor]]], *,
                 width: int, experts: int,
                 sink: Callable[[int, torch.Tensor], None],
                 eps: float = DEFAULT_EPS, budget_bytes: "int | None" = None,
                 device: "str | torch.device" = "cpu") -> LayerReceipt:
    """Stream one layer's cached inputs; call ``sink(expert, H_e)`` for each expert.

    ``batches()`` returns a fresh iterable of ``(inputs [n, width],
    routing_weights [n, experts])`` each call -- the layer's cached inputs,
    replayed once per chunk.  ``sink`` gets experts in ascending order and owns
    the float32 ``[width, width]`` tensor it receives.  ``budget_bytes`` bounds
    the accounted bytes (see the module docstring); ``None`` runs every expert
    in one pass.
    """
    _require_unit_interval("eps", eps)
    for name, value in (("width", width), ("experts", experts)):
        if type(value) is not int or value < 1:
            raise GrammarError(f"{name} must be a positive integer, got {value!r}")
    square = ACCUMULATOR_BYTES * width * width
    # Resident for the whole layer: the shared accumulator.  A finalize holds
    # two float64 matrices (the blend and its symmetrisation) and the float32 output.
    fixed = 3 * square + OUTPUT_BYTES * width * width
    chunk = experts
    if budget_bytes is not None:
        if type(budget_bytes) is not int or budget_bytes < 1:
            raise GrammarError(f"budget_bytes must be a positive integer, got {budget_bytes!r}")
        chunk = min(experts, (budget_bytes - fixed) // square)
        if chunk < 1:
            raise GrammarError(
                f"budget_bytes {budget_bytes} cannot hold one expert at width {width}: "
                f"the shared accumulator, one expert accumulator and the finalize "
                f"temporaries need {fixed + square} bytes")
    batches = _Replay(batches, width, experts)
    ledger = _Ledger()
    shared = torch.zeros(width, width, dtype=torch.float64, device=device)
    ledger.hold(square)
    mass, count = [0.0] * experts, [0] * experts
    tokens = passes = 0
    for lo in range(0, experts, chunk):
        hi = min(lo + chunk, experts)
        routed = torch.zeros(hi - lo, width, width, dtype=torch.float64, device=device)
        ledger.hold(square * (hi - lo))
        seen = _pass(batches, lo, hi, shared if lo == 0 else None,
                     routed, mass, count, device, ledger)
        passes += 1
        if lo == 0:
            tokens = seen
            if tokens == 0:
                raise GrammarError("inputs: no calibration tokens")
            shared_mean = shared.div_(tokens)
        for e in range(lo, hi):
            ledger.hold(2 * square + OUTPUT_BYTES * width * width)
            H = _finalize(shared_mean, routed[e - lo], mass[e], eps)
            out = H.float()
            del H
            if not bool(torch.isfinite(out).all()):
                raise GrammarError(
                    f"H_e: expert {e}'s Hessian is not finite in float32 (inputs or routing "
                    f"weights too large for float32 output, or float64 accumulation overflowed)")
            ledger.release(2 * square)
            sink(e, out)
            del out
            ledger.release(OUTPUT_BYTES * width * width)
        del routed
        ledger.release(square * (hi - lo))
    del shared, shared_mean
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
