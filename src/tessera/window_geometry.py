"""Shared window row tiles, block-size and rate checks, without a tensor runtime."""
from __future__ import annotations

from numbers import Integral

from .errors import GrammarError
from .manifest import WINDOW_BITS_MAX
from .window_layout import TILE_ROWS

__all__ = ["TILE_ROWS", "MIN_BLOCK", "require_window_geometry", "require_block_sizes"]

#: ``tl.dot`` needs a 16-row minimum operand; any M is served by masking.
MIN_BLOCK = 16


def require_block_sizes(block_m: int, block_n: int, block_k: int) -> None:
    """Refuse GEMM block sizes that cannot serve a ``TILE_ROWS`` wire tile."""
    for name, size in (("block_m", block_m), ("block_n", block_n), ("block_k", block_k)):
        if isinstance(size, bool) or not isinstance(size, Integral) or size < MIN_BLOCK or size & (size - 1):
            raise GrammarError(f"{name}={size!r} must be an integer power of two >= {MIN_BLOCK}")
    if TILE_ROWS % block_n:
        raise GrammarError(
            f"block_n={block_n!r} does not divide the {TILE_ROWS}-row wire tile; "
            "one N block must stay inside one tile (its lookback would be wrong)"
        )


def require_window_geometry(window_bits: int, rates) -> None:
    """Refuse a window width or column rate that the wire cannot represent."""
    if not 1 <= int(window_bits) <= WINDOW_BITS_MAX:
        raise GrammarError(
            f"window_bits {window_bits} outside 1..{WINDOW_BITS_MAX}, the widest "
            "window the wire carries"
        )
    rates = tuple(rates)
    if rates and max(rates) > int(window_bits):
        raise GrammarError(
            f"rate {max(rates)} does not fit a {window_bits}-bit window"
        )
