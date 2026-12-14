"""Window Viterbi column chunks and cost checks shared by the three trellises."""
import math

import torch

from .errors import GrammarError, NonFiniteWindowCost

#: The column batch of a window Viterbi call that names no ``chunk``.
WINDOW_CHUNK = 512
#: The most scratch bytes one default chunk holds off CUDA (tessera#2566); a
#: CUDA device budgets its own memory (``window_chunk_bytes``).
#: Cuts ``lm_head [248320, 2048]`` traceback scratch from 65.10 GB to <= 4.20 GB
#: per chunk, keeps the GB10 Hessian smoke's 32-column LDLQ blocks at q256 1088
#: (R = 4 and 5) in one chunk per call (the CUDA a1 kernel holds 33 columns),
#: and keeps ``chunk = 512`` up to 8064 steps at R >= 4 (4048 at R = 3 on byte
#: traceback), covering standard expert shapes such as ``[2048, 4096]`` and
#: ``[4096, 2048]``. Non-scratch pass tensors (targets, weights, output states,
#: persistent plan input copies) are outside this per-chunk scratch budget.
WINDOW_CHUNK_BYTES = 1 << 32


def traceback_dtype(fan: int) -> torch.dtype:
    """Reference and Triton traceback dtype: ``uint8`` through R = 8, then ``int32``."""
    return torch.uint8 if fan <= 256 else torch.int32


def traceback_bits(fan: int, *, native: bool = False) -> int:
    """Bits one stored predecessor takes on a window Viterbi path.

    The reference and Triton store ``traceback_dtype``. Native CUDA packs R
    bits through R = 2 (``fan = 4``), a nibble through ``fan = 16``, a byte
    through ``fan = 256``, then 16 bits. ``pred_bits`` in
    ``csrc/window_viterbi.cu`` states the same rule.
    """
    if not native:
        return 8 * traceback_dtype(fan).itemsize
    return fan.bit_length() - 1 if fan <= 4 else 4 if fan <= 16 else 8 if fan <= 256 else 16


def traceback_row_bytes(fan: int, low: int, *, native: bool = False) -> int:
    """Traceback bytes per step and column on one window Viterbi path."""
    return low * traceback_bits(fan, native=native) // 8


def require_window_chunk(chunk: int) -> int:
    """Refuse non-positive or non-int explicit ``chunk`` values by name."""
    if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1:
        raise GrammarError(
            f"window Viterbi chunk must be a positive int, got {chunk!r}"
        )
    return chunk


def _front_refusal() -> str | None:
    dtype = torch.get_default_dtype()
    if dtype != torch.float32:
        return f"fused window Viterbi requires a float32 default dtype, got {dtype}"
    return None


def require_float32_default_dtype() -> None:
    """Refuse non-float32 default dtypes before launching fp32 fused kernels."""
    if refusal := _front_refusal():
        raise GrammarError(refusal)


def window_chunk_bytes(device=None) -> int:
    """The live scratch budget of one default chunk, and of retained plans, on ``device``.

    Off CUDA it is ``WINDOW_CHUNK_BYTES``. On a CUDA device it is a quarter of
    the memory ``torch.cuda.mem_get_info`` currently reports free, rechecked
    whenever new scratch is sized so later memory pressure shrinks the default
    chunk instead of exhausting VRAM. The budget reads the device's memory,
    never a platform name, on unified and discrete memory alike.
    """
    if device is None or torch.device(device).type != "cuda":
        return WINDOW_CHUNK_BYTES
    return max(0, _cuda_chunk_bytes(torch.device(device)))


def _cuda_chunk_bytes(device) -> int:
    free, _total = torch.cuda.mem_get_info(device)
    return free // 4


def window_chunk(steps: int, size: int, back_row_bytes: int, device=None,
                 *, budget_bytes: int | None = None) -> int:
    """The default chunk: ``WINDOW_CHUNK`` columns, or fewer when their scratch exceeds the budget.

    A column's scratch is its traceback (``steps * back_row_bytes``, as the
    path that runs stores it), its int64 state column and one fp32 cost front
    of ``size`` states. The budget is ``window_chunk_bytes(device)`` unless
    ``budget_bytes`` is supplied explicitly. The chunk is at least one column.

    ``traceback_bits`` gives the stored predecessor: native CUDA packs R bits
    at R <= 2, a nibble at R <= 4 and int16 at R >= 9, where the reference
    stores one byte, one byte and int32. Different chunk limits preserve
    states but can change how the SSE sum rounds.
    """
    budget = window_chunk_bytes(device) if budget_bytes is None else max(0, int(budget_bytes))
    column = steps * (back_row_bytes + 8) + 4 * size
    return max(1, min(WINDOW_CHUNK, budget // column))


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
