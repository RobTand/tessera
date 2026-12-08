"""Column-rate runs in the WINDOW kernel tile-word layout."""
from __future__ import annotations

from collections import Counter

from .errors import GrammarError

TILE_ROWS = 512
RATE_MIN = 1

#: The routed-expert lanes and the E2M1 dense loader read rates up to 8.
WINDOW_GEMM_RATE_MAX = 8
#: The Triton dense loader reads every rate that fits a 14-bit window (#750).
DENSE_WINDOW_RATE_MAX = 14
DENSE_RATE_MAX = {"value": DENSE_WINDOW_RATE_MAX, "e4m3": WINDOW_GEMM_RATE_MAX}


def tiled_rows(code_rows: int, tail: int = TILE_ROWS) -> int:
    """The code rows a tile-word layout holds: whole ``TILE_ROWS`` tiles, the
    last one cut to whole ``tail`` rows (``TILE_ROWS``: a whole tile)."""
    if tail <= 0 or tail % 32 or TILE_ROWS % tail:
        raise GrammarError(f"a tile's tail of {tail} rows is not whole words that divide {TILE_ROWS}")
    return -(-int(code_rows) // tail) * tail


def require_window_rates(rates, *, rate_max):
    """Check the rates a compact WINDOW repack will read."""
    if not 1 <= rate_max <= DENSE_WINDOW_RATE_MAX:
        raise ValueError(f"rate_max {rate_max} is outside 1..{DENSE_WINDOW_RATE_MAX}")
    bad = sorted(set(rates) - set(range(RATE_MIN, rate_max + 1)))
    if bad:
        raise GrammarError(
            f"rates {bad} are outside this lane's window GEMM rates 1.."
            f"{rate_max}: a column chunk is 16 * rate int32 words for every "
            "integer rate, and the caller's lane bounds the rates it serves "
            "(the CUDA GEMV roster is not this bound)"
        )


def window_column_runs(rates):
    """Return the tile-word runs in the packer's stable rate order."""
    col0 = word0 = 0
    runs = []
    for rate, count in sorted(Counter(rates).items()):
        runs.append((rate, col0, count, word0))
        col0 += count
        word0 += count * (TILE_ROWS // 32) * rate
    return runs, word0


def run_pair_values(runs, cols: int, *, rate_max: int = WINDOW_GEMM_RATE_MAX):
    """Return the fused kernel's run pair or the reason for refusal.

    The packer groups columns into one ``(rate, col0, ncols, word0)`` run per rate.
    The kernel has a separate instantiation for each single rate or adjacent pair.
    It reads ``(r_lo, 0, n_lo, 0, r_hi, n_lo, n_hi, w_hi)`` and uses zero for ``n_hi`` with one run.
    """
    rates = range(RATE_MIN, int(rate_max) + 1)
    n_runs = len(runs)
    if n_runs not in (1, 2):
        return None, f"run table has {n_runs} runs; the lane reads one or two (the two rates bracketing the root)"
    rows = [tuple(int(value) for value in row) for row in runs]
    r_lo, c_lo, n_lo, w_lo = rows[0]
    if r_lo not in rates or c_lo != 0 or w_lo != 0 or n_lo <= 0:
        return None, f"first run {rows[0]} is not (rate in {RATE_MIN}..{rate_max}, 0, n, 0)"
    if n_runs == 1:
        if n_lo != cols:
            return None, f"the one run covers {n_lo} of {cols} columns"
        pair = (r_lo, 0, n_lo, 0, 0, n_lo, 0, 16 * n_lo * r_lo)
    else:
        r_hi, c_hi, n_hi, w_hi = rows[1]
        if r_hi not in rates or r_hi <= r_lo:
            return None, f"second run rate {r_hi} is not above the first's {r_lo} within {RATE_MIN}..{rate_max}"
        if r_hi != r_lo + 1:
            return None, (f"second run rate {r_hi} is not adjacent to the first's {r_lo}: the lane reads the "
                          "two adjacent rates bracketing a root (grammar.rate_set)")
        if c_hi != n_lo or n_hi <= 0 or n_lo + n_hi != cols or w_hi != 16 * n_lo * r_lo:
            return None, f"runs {rows} do not tile {cols} columns as (rate, 0, n_lo, 0), (rate, n_lo, n_hi, 16 * n_lo * rate)"
        pair = (r_lo, 0, n_lo, 0, r_hi, n_lo, n_hi, w_hi)
    return pair, None
