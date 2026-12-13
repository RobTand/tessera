# Blackwell CUDA stack qualification for v89, 2026-12-13

Lead F ran the CUDA tests, row-term checks, linked SASS audit and isolated-cache microbenchmarks on NVIDIA GB10 (`sm_121`, `torch 2.14.0+cu130`).

| Input | Value |
| --- | --- |
| Qualified commit | `96ca592d406c688d242663292752af18522ac107` |
| Base on `staging/issue-zero-20261213` | `3812129ca0938bba778aa3c9bae4d5b5478e87dd` |
| Image | `192.168.1.107:5000/prismaquant/spark-vllm-nccl230@sha256:bb9a79c4709c1d2aed234b486b17175bac662764ac40e210b53794b63532259d` |
| `multi_term_nvfp4.cu` SHA-256 | `2626f9bf94aef7fbce05be0f3a7b0b86c16a163f82b0c7d80c3b28fed9f645a2` |
| `nvfp4_quant.cuh` SHA-256 | `f87d16f58d9eb07f18180357c8a98bbc37547e62e5b5f834d65c272c51a66fb7` |

The packaged contract stays at v88. These runs did not measure served KL against a BF16 teacher.
The v89 release cutover requires that separate evaluation.

## CUDA serving tests

The last column counts tests that allocated CUDA memory. No module went uncollected.

| Host and Flux job | Selection | Passed | Failed | Skipped | CUDA |
| --- | --- | ---: | ---: | ---: | ---: |
| sparky `ƒ8AtPM8S8mu` | `test_t3b_cuda_serving_numerics.py --strict-cuda` | 34 | 0 | 0 | 17 |
| sparky `ƒ8AtPM8S8mu` | `test_native_row_terms_batch_invariance` | 10 | 0 | 0 | 10 |
| sparky `ƒ8AwWZNpdcT` | `test_regdirect_op_cuda.py` and 38 NVFP4 subprocess trap tests | 45 | 0 | 0 | 6 |
| sparky `ƒ8AwWZNpdcT` | Remaining `test_multi_term_nvfp4_cuda.py` cases | 227 | 0 | 0 | 224 |
| sparklina `ƒ8AtPRCAAaj` | `test_routed_fused_e2m1.py`, `test_dense_fused_window.py`, `test_routed_paired_k32.py` with `--strict-cuda` | 657 | 0 | 0 | 516 |
| sparklina `ƒ8Ax1uePzrb` | `test_routed_fused_window.py --strict-cuda` | 501 | 0 | 0 | 485 |
| sparklina `ƒ8Ax1uePzrb` | `test_kernel_window_gemv.py` | 133 | 0 | 7 | 114 |
| **Total** | | **1,607** | **0** | **7** | **1,372** |

Five GEMV cases skipped because the `gbfam` checkpoint was absent on sparklina.
Two skipped with `needs two CUDA devices`.

## Live SM121 row terms

On sparky, `ƒ8AtPM8S8mu` reproduced the packaged vectors before the source pin changed.
The comparison excluded the library build identifier. All row terms matched bit for bit.
After updating the source pin and header check at `ee71cafdae8c17e6bf0245e9f68785906a3fc094`,
sparky `ƒ8B5JWzsugT` passed all 12 cases of unmodified `tests/test_activation_attestation_row_terms_cuda.py --strict-cuda` (0 failed, 0 skipped, 10 CUDA-allocating tests).

| Contract | Matched | Mismatches | Live `kernel_build` |
| --- | ---: | ---: | --- |
| `e2m1_group16_ue4m3_dynamic_t2` | 8/8 | 0 | `sha256:978e21195569ede9118bcbe2e74eb276c5daa342cfaa9771e1e3c9d7e0a0df5b` |
| `e4m3_per_row_unfloored_t2` | 9/9 | 0 | `sha256:11f8cc7cf0a8fe92adffd487fb5aa0d07db46ba5322e8728be08d83412dd1818` |

## Linked SM121 SASS

Jobs `ƒ8AwWZNpdcT` and `ƒ8Ax1uePzrb` used `cuobjdump --dump-sass` on the freshly linked libraries.
The audit found **0 LDL and 0 STL** across **1,234 unique kernels in 12 unique extensions**.
Ten serving extensions contributed 1,104 kernels. Two encoder extensions contributed 130.

| Extension | Kernels |
| --- | ---: |
| `mhc_fused` | 1 |
| `mla_prefill` | 2 |
| `multi_term_nvfp4` | 85 |
| `regdirect_routed` | 24 |
| `routed_fused_e2m1` | 188 |
| `routed_fused_e4m3` | 263 |
| `routed_fused_mma_e4m3` | 299 |
| `routed_fused_value` | 163 |
| `two_term_fp8_quant` | 12 |
| `window_gemv` | 67 |
| `lut_fused` | 14 |
| `window_viterbi` | 116 |

## Isolated-cache four-arm ABBA

Job `ƒ8AtPM8S8mu` on sparky compared the base with the qualified commit on 27 kernel cases.
Speed is base time divided by candidate time. Work/J is candidate work per joule divided by base work per joule.
The tables retain the reported ratios and rounded times.

| Kernel | Base (ms) | Candidate (ms) | Speed | Work/J |
| --- | ---: | ---: | ---: | ---: |
| `nvfp4_quant_k7168_m16_t2` | 0.0181 | 0.0085 | 2.119x | 2.16x |
| `nvfp4_quant_k7168_m128_t2` | 0.0225 | 0.0127 | 1.777x | 2.26x |
| `fp4_quantize_t2_k2048_m16` | 0.0114 | 0.0084 | 1.352x | 1.65x |
| `fp4_quantize_t2_k2048_m128` | 0.0112 | 0.0086 | 1.299x | 1.61x |
| `fp4_quantize_t2_k7168_m16` | 0.0225 | 0.0086 | 2.631x | 3.06x |
| `fp4_quantize_t2_k7168_m128` | 0.0317 | 0.0123 | 2.577x | 2.83x |
| `nvfp4_moe_llm_m1` (`wg=0.02`) | 0.0658 | 0.0683 | 0.964x | 1.02x |
| `nvfp4_moe_llm_m512` (`wg=0.02`) | 1.1021 | 1.1109 | 0.992x | 1.00x |
| `window_fp4_real_t2_splitk4`, M = 1 | 0.0244 | 0.0244 | 1.002x | 1.00x |
| `window_fp4_real_t2_splitk4`, M = 16 | 0.0287 | 0.0287 | 0.999x | 0.98x |
| `window_gemv_unsplit_m1` | 0.0527 | 0.0503 | 1.050x | 1.05x |
| `window_gemv_splitk_m1` | 0.0334 | 0.0339 | 0.984x | 0.99x |
| `window_gemv_splitk_m4` | 0.0686 | 0.0618 | 1.111x | 1.09x |

For `window_fp4_real` with `k_split=1`, the eight T1 and T2 shapes from M = 1 to 128
gave **0.998x–1.001x** speed and **0.94x–1.02x** work/J.

For the six `nvfp4_moe` stress cases (`wg=1.0`), about 22% of the synthetic gates fell in `[-186, -89]`.
The candidate preserves representable nonzero SwiGLU tails that the base flushed to `-0.0`.

| M | Speed | Work/J |
| ---: | ---: | ---: |
| 1 | 0.933x | 1.06x |
| 4 | 0.978x | 0.99x |
| 16 | 0.983x | 0.92x |
| 64 | 0.993x | 0.98x |
| 128 | 0.994x | 0.99x |
| 512 | 0.908x | 0.91x |

[RobTand/tessera issue 3107](https://github.com/RobTand/tessera/issues/3107) records the earlier inner-loop FP64 regressions on GB10, where the FP64 to FP32 throughput ratio is 1:64.
