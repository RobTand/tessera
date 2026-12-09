"""Activation operators and the full-logical-K rule: a leaf below metadata and serving (#2803)."""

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


def require_full_activation_k(target: str, operator: str, k_sharded: bool) -> None:
    if operator == BF16_ACTIVATION_CONTRACT:
        return  # no activation is quantized, so no K cut needs a collective
    if k_sharded and ACTIVATION_OPERATORS[operator]["scale_scope"] == "per_term_per_row_full_logical_k":
        raise ValueError(f"{target}: {operator} requires a full-logical-K TP collective "
                         "for K-sharded input. This collective is not implemented.")
