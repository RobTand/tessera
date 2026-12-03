"""CUDA resident byte prices for rank-local WINDOW projections."""


#: The native dense and routed window width (restated here so this module
#: stays torch-free and standalone-loadable; ``tests/test_serving_parts.py``
#: pins ``(NATIVE_WINDOW_BITS,) == kernel_roster.WINDOW_BITS_SUPPORTED`` and
#: ``tests/test_export_routed_resident_pricing.py`` pins it equal to
#: ``routed_fused.WINDOW_BITS``).
NATIVE_WINDOW_BITS = 14


def require_resident_pricing_backend(backend: str) -> None:
    if type(backend) is not str or backend != "cuda":
        raise ValueError(f"resident pricing for backend {backend!r} ({type(backend).__name__}) is unavailable. "
                         "Use the string 'cuda'.")


def _require_native_window_bits(window_bits: int, context: str) -> int:
    bits = int(window_bits)
    if bits != NATIVE_WINDOW_BITS:
        raise ValueError(f"{context}: window_bits {bits} != {NATIVE_WINDOW_BITS}")
    return bits


def routed_window_unit_resident_bytes(family: str, rows: int, cols: int, rates,
                                      *, window_bits: int, tile_rows: int, backend: str = "cuda") -> int:
    """Retained native words, weight scales, init and has_init for one unit.

    Packed words use the existing padded-tile layout. Raw run tables,
    permutations, offsets, grid codes and native-grid planes are load-time
    inputs only and are retired by the sole class dispatcher. Its composed
    table and launch descriptors are priced by routed_fused_unit_bytes.
    Tensor-parallel cuts price the rank-local rows or columns as before.
    """
    require_resident_pricing_backend(backend)
    if family not in ("TESSERA_BF16", "TESSERA_FP8", "TESSERA_NVFP4"):
        raise ValueError(f"no native routed accounting for family {family!r}")
    rows, cols, tile = int(rows), int(cols), int(tile_rows)
    rates = tuple(int(rate) for rate in rates)
    if rows <= 0 or cols <= 0 or len(rates) != cols or tile <= 0 or tile % 8:
        raise ValueError("invalid native routed unit geometry")
    bits = _require_native_window_bits(window_bits, "invalid native routed window layout")
    if any(rate < 1 or rate > 8 for rate in rates):
        raise ValueError("invalid native routed window layout")
    if family == "TESSERA_NVFP4":
        if tile != 512 or rows % 2 or cols % 16:
            raise ValueError("invalid paired LUT window layout")
        padded = -(-(rows // 2) // tile) * tile
        words = padded * sum(rates) // 8
        return (words + (1 << bits) + rows * cols // 32 + 16 + 4
                + len(set(rates)) * 16 + cols * 8 + 16)
    padded = -(-rows // tile) * tile
    words = padded * sum(rates) // 8
    return words + rows * 4 + cols * 4 + 4  # weight scales, init, has_init


def routed_fused_table_bytes(window_bits: int, *, element_bytes: int, backend: str = "cuda") -> int:
    """Price the selected native table without a tensor-runtime dependency."""
    require_resident_pricing_backend(backend)
    if type(element_bytes) is not int or element_bytes not in (1, 2):
        raise ValueError("native routed table element_bytes must be 1 or 2")
    bits = _require_native_window_bits(window_bits, "native routed table")
    return element_bytes * (1 << bits)


#: The fused routed lane's per-projection launch tables since contract v45
#: (tessera#694), restated from ``tessera.routed_fused`` so this module stays
#: torch-free (``tests/test_export_routed_resident_pricing.py`` pins them
#: equal): the run pair is int32 ``[8]`` per expert, and each ``BK``-column
#: block carries an int32 ``[BDESC_INTS]`` descriptor.
ROUTED_FUSED_RUN_PAIR_INTS = 8
ROUTED_FUSED_BLOCK_COLS = 32
ROUTED_FUSED_BDESC_INTS = 12


def lut_launch_bytes(window_bits, cols, table_element_bytes, backend):
    cols = int(cols)
    if cols <= 0 or cols % ROUTED_FUSED_BLOCK_COLS:
        raise ValueError(f"the fused routed lane reads whole {ROUTED_FUSED_BLOCK_COLS}-column "
                         f"blocks; {cols} columns are not")
    return (routed_fused_table_bytes(window_bits, element_bytes=table_element_bytes, backend=backend)
            + 4 * ROUTED_FUSED_RUN_PAIR_INTS
            + 4 * ROUTED_FUSED_BDESC_INTS * (cols // ROUTED_FUSED_BLOCK_COLS))


def lut_stack_resident_bytes(family, experts, layouts, *, class_count, tile_rows, table_element_bytes, backend="cuda"):
    """Price the rank-local projections, inverse expert map and class counters."""
    require_resident_pricing_backend(backend)
    units = tables = 0
    for part in layouts:
        units += routed_window_unit_resident_bytes(family, part["rows"], part["cols"], part["rates"],
                                                   window_bits=part["window_bits"], tile_rows=tile_rows, backend=backend)
        tables += lut_launch_bytes(part["window_bits"], part["cols"], table_element_bytes, backend)
    return units, (tables + 4 * experts + 8 * class_count if units else 0)
