"""Torch-free unit tests for ``tessera.window_geometry``."""
from __future__ import annotations

import re

import pytest

from tessera.errors import GrammarError
from tessera.window_geometry import MIN_BLOCK, TILE_ROWS, require_block_sizes


class _IntSubclass(int):
    """Non-bool ``numbers.Integral`` subclass accepted by block-size validation."""


def test_require_block_sizes_accepts_valid_powers_of_two():
    require_block_sizes(MIN_BLOCK, MIN_BLOCK, MIN_BLOCK)
    require_block_sizes(MIN_BLOCK * 4, TILE_ROWS, MIN_BLOCK * 8)
    require_block_sizes(
        _IntSubclass(MIN_BLOCK * 2),
        _IntSubclass(MIN_BLOCK * 4),
        _IntSubclass(MIN_BLOCK * 8),
    )


@pytest.mark.parametrize("field,value,reason", [
    ("block_m", MIN_BLOCK // 2, "power of two"),
    ("block_m", MIN_BLOCK * 3, "power of two"),
    ("block_m", 0, "power of two"),
    ("block_m", -MIN_BLOCK, "power of two"),
    ("block_m", True, "power of two"),
    ("block_m", False, "power of two"),
    ("block_m", float(MIN_BLOCK * 2), "power of two"),
    ("block_m", "64", "power of two"),
    ("block_m", None, "power of two"),
    ("block_n", MIN_BLOCK // 2, "power of two"),
    ("block_n", MIN_BLOCK * 3, "power of two"),
    ("block_n", float(MIN_BLOCK * 2), "power of two"),
    ("block_n", TILE_ROWS * 2, f"divide.*{TILE_ROWS}"),
    ("block_k", MIN_BLOCK // 2, "power of two"),
    ("block_k", MIN_BLOCK * 3, "power of two"),
    ("block_k", float(MIN_BLOCK * 2), "power of two"),
])
def test_require_block_sizes_rejects_invalid_values(field, value, reason):
    kwargs = {
        "block_m": MIN_BLOCK * 4,
        "block_n": MIN_BLOCK * 4,
        "block_k": MIN_BLOCK * 4,
        field: value,
    }
    with pytest.raises(GrammarError) as exc_info:
        require_block_sizes(**kwargs)
    message = str(exc_info.value)
    assert f"{field}={value!r}" in message
    assert re.search(reason, message)
