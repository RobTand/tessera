"""Pure-Python rate and history-lane rules for the register-direct fragment wire."""
from __future__ import annotations

from math import ceil

__all__ = ["FRAGMENT_RATES", "FRAGMENT_WINDOW", "history_lanes"]

FRAGMENT_RATES = (2, 3, 4, 5)
FRAGMENT_WINDOW = 14


def history_lanes(rate: int) -> int:
    """Return the trailing lanes that supply the first window's incoming bits.

    Four lanes hold two rows. R5 needs one such group. The eight-lane minimum
    gives R5 the same four-row history layout as R3 and R4.
    """
    if isinstance(rate, bool) or not isinstance(rate, int) or rate not in FRAGMENT_RATES:
        raise ValueError(f"unsupported fragment rate {rate}, expected one of {FRAGMENT_RATES}")
    return max(8, 4 * ceil((FRAGMENT_WINDOW - rate) / (2 * rate)))
