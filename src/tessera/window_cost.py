"""Window Viterbi column chunks and cost checks shared by the three trellises."""
import math

import torch

from .errors import GrammarError, NonFiniteWindowCost

#: The column batch of a window Viterbi call that names no ``chunk``.
WINDOW_CHUNK = 512
#: The most scratch bytes one default chunk holds (tessera#2566). Three limits set it.
#: A weights-only ``lm_head [248320, 2048]`` runs two rate calls at once
#: (``encode._run_group``) beside its fp32 targets (2.03 GB), its int64 states
#: (4.07 GB) and the persistent plans' fp32 input copy (2.03 GB): at most
#: 16.7 GB at this budget, which fits a 24 GB board.
#: The GB10 Hessian smoke of the issue encoded that shape at q256 1088 (R = 4
#: and 5) in 32-column LDLQ blocks; the CUDA kernel holds 33 columns of it at
#: either rate. At R >= 4, 512 columns fit up to 8064 steps on every path, which
#: holds the expert shapes ``[2048, 4096]`` and ``[4096, 2048]`` of tessera#668.
WINDOW_CHUNK_BYTES = 1 << 32


def window_chunk(steps: int, size: int, back_row_bytes: int) -> int:
    """The default chunk: ``WINDOW_CHUNK`` columns, or fewer when their scratch exceeds the budget.

    A column's scratch is its traceback (``steps * back_row_bytes``, as the
    path that runs stores it), its int64 state column and one fp32 cost front
    of ``size`` states. The chunk is at least one column.

    The reference and the fused path cut a call into the same chunks, except
    when the budget caps a call at arity 1 and R <= 4 on the CUDA kernel, which
    stores a nibble where the reference stores a byte. The states are equal at
    every chunk; the ``sse`` floats can then differ in the chunk sums' rounding.
    """
    column = steps * (back_row_bytes + 8) + 4 * size
    return max(1, min(WINDOW_CHUNK, WINDOW_CHUNK_BYTES // column))


class WindowCost:
    def __init__(self, device, want_sse, nonfinite):
        if nonfinite is not None and (
            nonfinite.device != device or nonfinite.dtype != torch.bool or nonfinite.ndim != 0
        ):
            raise GrammarError("nonfinite must be a scalar bool tensor on the targets device")
        self.want_sse = want_sse
        self.nonfinite = nonfinite
        self.total = (torch.zeros((), dtype=torch.float64, device=device)
                      if want_sse and device.type in ("cpu", "cuda") else None)
        self.partial = []

    def record(self, states, final, bad_branch=None):
        """Record one chunk after traceback. Each column has one winning cost."""
        final = final.detach()
        if bad_branch is not None:
            final = final.masked_fill(bad_branch, -float("inf"))
        if not self.want_sse or self.nonfinite is not None:
            bad = ~final.isfinite()
            if self.nonfinite is not None:
                self.nonfinite.logical_or_(bad.any())
            if not self.want_sse:
                states.masked_fill_(bad, -1)
                return
        if self.total is None:
            self.partial.append(final.sum())
        else:
            self.total.add_(final.sum())

    def sse(self):
        if not self.want_sse:
            return None
        if self.total is not None:
            value = float(self.total)
        else:
            # Some devices lack fp64. Copy all chunk sums in one read.
            value = 0.0
            if self.partial:
                for chunk_sum in torch.stack(self.partial).tolist():
                    value += chunk_sum
        if not math.isfinite(value):
            raise NonFiniteWindowCost()
        return value
