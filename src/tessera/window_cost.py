"""Window Viterbi cost checks shared by the three trellises."""
import math

import torch

from .errors import GrammarError, NonFiniteWindowCost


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
