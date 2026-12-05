# Numerics Pass Rule (`tessera.numerics_summary.v1`)

This document is the frozen pass rule bound by `rule_sha256` inside every
`tessera.numerics_summary.v1` summary under `docs/measurements/numerics/`.

## Scope

- Every record attests arithmetic only for its listed `measured` launch
  configurations (`scope: "measured_m_configurations_only"`) and, by D3,
  by-rule rungs outside the census sharing an identical rate-rule run table.
- A summary record covers one `(cell, symbol, decoder, cut)` tuple, where
  `cut` is `TP1` or `TP<size>/rank<rank>` up to the family's closed-world
  `tensor_parallel.units[].max_world_size`.
- The full per-case numerical measurements live in the raw receipt bound by
  `receipt_sha256`.

## Reference and Error Bound

For every measured configuration `(rung, rows, cols, k_split, last_tile_partial, superblock_width)`:

1. **Exact represented-operand reference.** Decode the exact packed wire
   weights and exact quantized activations into binary64 (`float64`) and
   compute the exact contraction `y_ref` and exact absolute-product mass
   `M = |A_rep| @ |W_rep|^T` in `float64`.
   - For `bf16_unquantized` (`gfx1201.wmma.rne.v1:bf16`): `A_rep` is the
     exact `bfloat16` activation tensor and `W_rep` is the exact replayed
     `bfloat16` window table value; the output multiplies by the FP32 row
     scale before BF16 conversion.
   - For `fp8_per_token_dynamic` (`gfx1201.wmma.rne.v1:fp8_fp8`): `A_rep` is
     the exact E4M3FN quantized activation with its FP32 per-row dequant scale
     `a_scale`, and `W_rep` is the exact replayed E4M3FN weight with its FP32
     per-row scale `w_scale`.
   - For `e4m3_per_row_unfloored_t2` (`gfx1201.wmma.rne.v1:fp8_fp8`): `A_rep`
     is the exact two-term pair `(A_hi, s_hi)` and `(A_lo, s_lo)` produced by
     the RDNA quantizer; each term contracts against `W_rep`, scales by
     `s_hi` / `s_lo`, sums in FP32, multiplies by `w_scale`, and rounds to
     BF16.
   - For `e2m1_group16_ue4m3_static` (`gfx1201.wmma.rne.v1:folded_f16`):
     `A_rep` is the exact E2M1 activation code multiplied by its UE4M3 group-16
     scale, and `W_rep` is the exact replayed E2M1 weight code multiplied by
     its UE4M3 LUT16 group-16 scale; the dot scales by
     `weight_global / input_global` before BF16 conversion.
   - For `routed_moe`: gate and up projections are bounded individually as
     above, propagated monotonically through clamped SwiGLU (`gate / (1 +
     exp(-gate)) * up`) across the eight interval corners (plus BF16 rounding
     and, for W4A4, intermediate static E2M1 quantization), contracted through
     the down projection with routing weights, and reduced via `token_sum`.

2. **Silicon-attested accumulation bound.** For each cell's declared
   `arithmetic_identity`, validate the live silicon receipt via
   `tessera.arithmetic_models.require_silicon_arithmetic_receipt` bound to
   the in-tree RDNA kernel sources, and derive the per-element WMMA
   accumulation error bound `E_acc = derive_model_bound(M, k=cols,
   identity=arithmetic_identity, receipt=silicon_receipt)["absolute_bound"]`.
   Add the exact IEEE-754 boundary terms for each post-accumulation operation:
   - FP32 scalar scale multiplication: `|scale| * (M + E_acc) * 2^-24 + 2^-150`
     (per multiplication step; for two-term FP8, the FP32 sum adds one FP32
     RNE rounding `(|t_hi| + |t_lo| + E_hi + E_lo) * 2^-24 + 2^-150`).
   - BF16 output conversion: `(|y_scaled| + E_scaled) * 2^-8 + 2^-134`.
   - For routed MoE `token_sum` over `top_k` BF16 expert outputs: `top_k - 1`
     FP32 additions (`(top_k - 1) * sum(|r_i|) * 2^-24`) followed by BF16
     conversion (`(|sum| + E_sum) * 2^-8 + 2^-134`), plus any propagated
     down-projection error from the bounded intermediate activation.

## Verdict Rule

- Every measured output element must be finite (`isfinite(y_kernel)`) when the
  exact reference is finite, and satisfy `|float64(y_kernel) - y_ref| <=
  bound_element` (or lie within `[low_bf16, high_bf16]` for interval-bounded
  SwiGLU outputs).
- A measured configuration passes iff zero elements violate finiteness or the
  derived bound.
- A summary record's `verdict` is `"PASS"` iff every measured configuration
  for every rung in `rungs_pass` passes. Any failing or unattested
  configuration withdraws its rung into `rungs_withdrawn`.
