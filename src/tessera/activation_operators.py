"""Activation operators and the full-logical-K rule: a leaf below metadata and serving (#2803)."""
from collections.abc import Iterable, Mapping, Sequence

from . import SUPPORTED_QUANT_METHODS
from .platform_token import validate_platform_token

NVFP4_ACTIVATION_CONTRACT = "e2m1_group16_ue4m3_static"

FP8_ACTIVATION_CONTRACT = "fp8_per_token_dynamic"

# BF16 passes the input through unchanged. ACTIVATION_OPERATORS lists only quantizers.
BF16_ACTIVATION_CONTRACT = "bf16_unquantized"

NVFP4_T2 = "e2m1_group16_ue4m3_dynamic_t2"
FP8_T1_UNFLOORED = "e4m3_per_row_unfloored"
FP8_T2 = "e4m3_per_row_unfloored_t2"


def _activation_operator(grid, row_scale, scope, terms, required_quant_method, static=False):
    grouped = grid == "E2M1"
    return dict(grid=grid, group_size=16 if grouped else None,
                block_scale_dtype="UE4M3" if grouped else None,
                row_scale=row_scale, scale_scope=scope,
                residual_dtype="float32" if terms == 2 else None,
                num_terms=terms, term_policy="all_active_rows",
                requires_input_global_scale=static,
                required_quant_method=required_quant_method)


ACTIVATION_OPERATORS = {
    NVFP4_ACTIVATION_CONTRACT: _activation_operator(
        "E2M1", "fp32_static_per_module", "static_per_module", 1, "tessera", static=True),
    FP8_ACTIVATION_CONTRACT: _activation_operator(
        "E4M3FN", "fp32_floored_dequant_multiplier", "per_row_rank_local_k", 1, "tessera"),
    NVFP4_T2: _activation_operator(
        "E2M1", "fp32_quant_multiplier", "per_term_per_row_full_logical_k", 2, "tessera_activation_v1"),
    FP8_T2: _activation_operator(
        "E4M3FN", "fp32_unfloored_dequant_multiplier", "per_term_per_row_full_logical_k", 2, "tessera_activation_v1"),
}


def activation_quant_method(operator: str) -> str:
    if operator == BF16_ACTIVATION_CONTRACT:
        return SUPPORTED_QUANT_METHODS[0]
    if operator == FP8_T1_UNFLOORED:
        return "tessera_activation_v1"
    return ACTIVATION_OPERATORS[operator]["required_quant_method"]


def activation_quant_method_for_operators(operators: Iterable[str]) -> str:
    return max(map(activation_quant_method, operators), key=SUPPORTED_QUANT_METHODS.index,
               default=SUPPORTED_QUANT_METHODS[0])


def normalize_activation_operator_map(raw, *, allowed_operators: Iterable[str], target: str) -> dict[str, str]:
    where = f"{target}: activation_operators"
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(f"{where} must be a nonempty platform map")
    allowed = set(allowed_operators) & {*ACTIVATION_OPERATORS, BF16_ACTIVATION_CONTRACT, FP8_T1_UNFLOORED}
    result = {}
    for key, operator in raw.items():
        token = validate_platform_token(key, where)
        if token in result:
            raise ValueError(f"{where} repeats platform {token!r}")
        if not isinstance(operator, str) or operator not in allowed:
            raise ValueError(f"{where}[{token!r}] must be one of {sorted(allowed)}, got {operator!r}")
        result[token] = operator
    return dict(sorted(result.items()))


class UnsupportedPlatformOperatorError(ValueError):
    """The checkpoint has no operator for this platform."""


def resolve_activation_operator(operator_map: Mapping[str, str], platform: str, *, target: str) -> str:
    if not isinstance(platform, str) or platform not in operator_map:
        raise UnsupportedPlatformOperatorError(
            f"{target}: no activation operator for platform {platform!r}. Declared platforms are {sorted(operator_map)}")
    return operator_map[platform]


def require_rank_operator_agreement(target: str, rank_operators: Mapping[int, str] | Sequence[str]) -> str:
    if not isinstance(rank_operators, (Mapping, Sequence)) or isinstance(rank_operators, str):
        raise ValueError(f"{target}: expected a mapping or sequence of rank operators")
    ranks = rank_operators if isinstance(rank_operators, Mapping) else dict(enumerate(rank_operators))
    if (any(type(i) is not int or i < 0 or not isinstance(op, str) or not op.strip() for i, op in ranks.items())
            or len(set(ranks.values())) != 1):
        raise ValueError(f"{target}: ranks must agree on one activation operator, got {ranks}")
    return next(iter(ranks.values()))


def require_full_activation_k(target: str, operator: str, k_sharded: bool) -> None:
    if operator == BF16_ACTIVATION_CONTRACT:
        return  # no activation is quantized, so no K cut needs a collective
    if k_sharded and ACTIVATION_OPERATORS[operator]["scale_scope"] == "per_term_per_row_full_logical_k":
        raise ValueError(f"{target}: {operator} requires a full-logical-K TP collective "
                         "for K-sharded input. This collective is not implemented.")
