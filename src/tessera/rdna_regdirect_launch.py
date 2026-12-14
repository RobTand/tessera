"""Launch identities and supported targets for RDNA register-direct serving."""
from __future__ import annotations

RDNA_REGDIRECT_PLATFORMS: frozenset[str] = frozenset({"gfx1151", "gfx1201"})
LANE_RDNA_REGDIRECT: str = "rdna_regdirect"

RDNA_QUANT_MODULE_PREFIX = "tessera_rdna_quant_"
RDNA_REGDIRECT_E4M3_MODULE_PREFIX = "tessera_rdna_regdirect_e4m3_"
RDNA_REGDIRECT_BF16_MODULE_PREFIX = "tessera_rdna_regdirect_bf16_"
RDNA_REGDIRECT_A4_MODULE_PREFIX = "tessera_rdna_regdirect_a4_"

RDNA_DENSE_BF16_PAIR = ("tessera::rdna_regdirect_dense_bf16", "native_rdna_regdirect_dense_bf16")
RDNA_DENSE_FP8_PAIR = ("tessera::rdna_regdirect_dense_e4m3", "native_rdna_regdirect_dense_e4m3")
RDNA_DENSE_FP8_T2_PAIR = ("tessera::rdna_regdirect_dense_e4m3_t2", "native_rdna_regdirect_dense_e4m3_t2")
RDNA_DENSE_A4_PAIR = ("tessera::rdna_regdirect_dense_e2m1", "native_rdna_regdirect_dense_e2m1")
RDNA_DENSE_A4_BF16_PAIR = ("tessera::rdna_regdirect_dense_e2m1_bf16", "native_rdna_regdirect_dense_e2m1_bf16")

RDNA_ROUTED_BF16_PAIR = ("tessera::rdna_regdirect_routed_bf16", "native_rdna_regdirect_routed_bf16")
RDNA_ROUTED_FP8_PAIR = ("tessera::rdna_regdirect_routed_e4m3", "native_rdna_regdirect_routed_e4m3")
RDNA_ROUTED_FP8_T2_PAIR = ("tessera::rdna_regdirect_routed_e4m3_t2", "native_rdna_regdirect_routed_e4m3_t2")
RDNA_ROUTED_A4_PAIR = ("tessera::rdna_regdirect_routed_e2m1", "native_rdna_regdirect_routed_e2m1")
RDNA_ROUTED_A4_BF16_PAIR = ("tessera::rdna_regdirect_routed_e2m1_bf16", "native_rdna_regdirect_routed_e2m1_bf16")

RDNA_REGDIRECT_PAIRS = (
    RDNA_DENSE_BF16_PAIR,
    RDNA_DENSE_FP8_PAIR,
    RDNA_DENSE_FP8_T2_PAIR,
    RDNA_DENSE_A4_PAIR,
    RDNA_DENSE_A4_BF16_PAIR,
    RDNA_ROUTED_BF16_PAIR,
    RDNA_ROUTED_FP8_PAIR,
    RDNA_ROUTED_FP8_T2_PAIR,
    RDNA_ROUTED_A4_PAIR,
    RDNA_ROUTED_A4_BF16_PAIR,
)

RDNA_REGDIRECT_DECODERS: frozenset[str] = frozenset(decoder for _, decoder in RDNA_REGDIRECT_PAIRS)


def rdna_shape_reason(rows: int, columns: int, *, paired: bool = False) -> str | None:
    if rows <= 0 or columns <= 0:
        return f"rows ({rows}) and cols ({columns}) must be positive"
    if columns % 16:
        return f"columns ({columns}) must be a multiple of 16"
    if paired and rows % 2:
        return f"e2m1 rows ({rows}) must be a multiple of 2"
    return None


def rdna_window_layout_reason(rows, cols, window_bits, rates, *, paired):
    """Check the shape and rate schedule for RDNA register-direct."""
    reason = rdna_shape_reason(rows, cols, paired=paired)
    if reason is not None:
        return reason
    if type(window_bits) is not int or not 10 <= window_bits <= 14:
        return f"window_bits must be an integer in 10..14, got {window_bits!r}"
    if len(rates) != cols:
        return f"rate schedule length {len(rates)} disagrees with cols {cols}"
    for group in range(0, cols, 16):
        r0 = rates[group]
        if type(r0) is not int or not 1 <= r0 <= 8:
            return f"rate {r0!r} at column {group} is outside RDNA's supported 1..8 range"
        if any(r != r0 for r in rates[group:group + 16]):
            return f"rate changes inside 16-column group {group // 16}"
    return None


def is_rdna_regdirect_decoder(decoder: str) -> bool:
    """Return True iff ``decoder`` names an RDNA register-direct serving launch."""
    return decoder in RDNA_REGDIRECT_DECODERS


def gather_pair(grid):
    suffix = {"E4M3": "e4m3", "BF16": "bf16", "E2M1x2": "e2m1"}[grid]
    return "tessera::rdna_regdirect_gather_" + suffix, "native_rdna_regdirect_gather_" + suffix
