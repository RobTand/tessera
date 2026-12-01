# Two-term E4M3 activations on routed GB10 decode

The residual reduced gate/up relative output error by 96.77% to 96.84%.
Down error fell by 93.85% to 94.20%.
Warm time for quantization, padding and the kernel increased by 3.48% to 69.17% across the ten cells.
The experiment stays off by default. Promotion requires served KL against a BF16 teacher at matched bytes.

## Output error

The benchmark used deterministic synthetic R896 fragment weights, 288 experts, top-k 8, hidden width 4096 and local intermediate width 1024.
Balanced routing assigned each active expert one route (`cnt = 1` everywhere — the best case; under real uneven routing, superblocks with more than four routes fall back to the high term only, making per-token precision batch-dependent, so a served KL A/B must record the fraction of two-term routes). Each projection received its own seeded BF16 input.
The reference decoded the same weights independently, evaluated the BF16 activation products in FP64 and applied the served BF16 rounding boundaries.
Gate/up used a SwiGLU limit of 10. Down applied the route weight. Error is the Frobenius norm of the difference divided by the reference norm.

| Projection | Tokens | K parts | Single-term error | Two-term error | Reduction |
|---|---:|---:|---:|---:|---:|
| Gate/up | 1 | 3 | 0.07365652 | 0.00236663 | 96.787% |
| Gate/up | 2 | 3 | 0.07193166 | 0.00232552 | 96.767% |
| Gate/up | 4 | 3 | 0.07304593 | 0.00234170 | 96.794% |
| Gate/up | 8 | 3 | 0.07230310 | 0.00230916 | 96.806% |
| Gate/up | 16 | 1 | 0.07205806 | 0.00228030 | 96.835% |
| Down | 1 | 1 | 0.02709820 | 0.00158317 | 94.158% |
| Down | 2 | 1 | 0.02677614 | 0.00164598 | 93.853% |
| Down | 4 | 1 | 0.02664558 | 0.00156877 | 94.112% |
| Down | 8 | 1 | 0.02660015 | 0.00154333 | 94.198% |
| Down | 16 | 1 | 0.02657186 | 0.00154753 | 94.176% |

## Operator timing and power

Each pair gives single-term / two-term. Prepare includes quantization, FP32 scales and sentinel rows.
Kernel starts with prepared operands. Combined captures preparation and the projection together in one CUDA graph.
The baseline uses the native IMG-N quantizer. The candidate uses the unfloored FP32 rule for both terms.
The graph excludes routing, source preparation, capture, and eager Python dispatch.

| Projection | Tokens | Warm prepare, µs | Warm kernel, µs | Warm combined, µs | Combined power, W | Combined tokens/J |
|---|---:|---:|---:|---:|---:|---:|
| Gate/up | 1 | 6.2 / 57.3 | 160.0 / 159.9 | 165.7 / 229.5 | 42.4 / 35.1 | 142 / 124 |
| Gate/up | 2 | 6.2 / 59.4 | 375.0 / 374.2 | 381.1 / 447.8 | 38.7 / 35.8 | 136 / 125 |
| Gate/up | 4 | 6.2 / 61.4 | 758.7 / 758.4 | 765.8 / 835.2 | 39.0 / 37.7 | 134 / 127 |
| Gate/up | 8 | 6.2 / 63.5 | 1522.1 / 1520.2 | 1527.7 / 1597.2 | 39.4 / 39.1 | 133 / 128 |
| Gate/up | 16 | 6.2 / 71.7 | 2624.4 / 2639.3 | 2633.8 / 2725.5 | 43.8 / 43.5 | 139 / 135 |
| Down | 1 | 6.1 / 53.9 | 67.4 / 67.7 | 71.5 / 120.9 | 49.5 / 36.1 | 282 / 229 |
| Down | 2 | 6.2 / 61.4 | 149.1 / 153.7 | 154.1 / 223.7 | 49.1 / 39.7 | 264 / 225 |
| Down | 4 | 6.2 / 59.4 | 282.6 / 284.9 | 288.2 / 363.9 | 52.5 / 46.4 | 264 / 237 |
| Down | 8 | 6.2 / 61.4 | 544.5 / 544.4 | 551.4 / 629.3 | 55.9 / 52.2 | 260 / 243 |
| Down | 16 | 6.2 / 65.5 | 1072.9 / 1072.2 | 1086.2 / 1171.8 | 56.7 / 55.6 | 260 / 245 |

| Projection | Tokens | Cold prepare, µs | Cold kernel, µs | Cold combined, µs | Warm prepare power, W | Warm kernel power, W |
|---|---:|---:|---:|---:|---:|---:|
| Gate/up | 1 | 9.1 / 72.4 | 175.1 / 175.1 | 181.0 / 245.5 | 12.6 / 13.4 | 42.9 / 43.6 |
| Gate/up | 2 | 8.8 / 75.1 | 363.7 / 366.6 | 368.8 / 436.3 | 13.3 / 14.0 | 39.1 / 39.7 |
| Gate/up | 4 | 9.2 / 76.5 | 745.4 / 744.1 | 751.8 / 820.5 | 13.9 / 15.2 | 39.5 / 40.0 |
| Gate/up | 8 | 9.3 / 78.8 | 1504.9 / 1504.5 | 1512.3 / 1580.3 | 14.8 / 15.7 | 39.6 / 40.2 |
| Gate/up | 16 | 9.2 / 86.2 | 2629.0 / 2646.8 | 2637.0 / 2743.8 | 15.9 / 16.3 | 43.5 / 44.5 |
| Down | 1 | 7.2 / 57.5 | 88.8 / 91.1 | 95.0 / 146.3 | 13.9 / 14.7 | 51.6 / 52.3 |
| Down | 2 | 9.0 / 76.1 | 161.2 / 165.8 | 169.1 / 242.8 | 14.3 / 15.2 | 50.1 / 50.0 |
| Down | 4 | 9.1 / 74.9 | 288.8 / 290.8 | 293.9 / 368.8 | 15.4 / 16.9 | 53.8 / 54.5 |
| Down | 8 | 9.3 / 76.7 | 548.6 / 551.2 | 559.1 / 634.0 | 17.6 / 18.6 | 56.0 / 57.5 |
| Down | 16 | 9.7 / 80.1 | 1075.4 / 1078.3 | 1091.6 / 1173.6 | 20.9 / 20.4 | 57.0 / 58.7 |

Each cell ran in forward and reverse arm order on one exclusive GB10. The tables show the mean of the two pass statistics.
Cold times use the median of 15 CUDA-event samples after separate, untimed 256 MiB reads.
Warm times use the median batch mean over 64 replays per batch.
After at least 1.1 s of warmup, NVML sampled each measurement window for at least 1.2 s.
The windows supplied 23 to 27 power samples each. Tokens/J uses the combined warm time and mean power.

## Verification and receipts

Tested source was `d81f1e01d0037b8deaaa01a7b5c9f254d8dcba69`. The GB10 jobs used rootless Podman and image
`localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a`.
The receipt root is `/mnt/shared/flux-jobs/tessera-two-term-lVjjoiZP`.

| Check | Receipt | Result |
|---|---|---|
| GB10 correctness on sparklina | `f5qDfJDSP5y`, `verify/surface.json` | Exit 0. Strict CUDA, 2 worksteal workers, 93 passed (`test_two_term_fp8.py`, `test_regdirect_two_term_cuda.py`, `test_regdirect_op_cuda.py`, `test_regdirect_layer_build.py`), 83 allocated on device, 0 skips, 0 uncollected modules. |
| Default output bytes on sparklina | `f5qEfXFNSMD`, `compat-final/base.json` and `candidate.json` | Exit 0. All 36 output digests matched base `11adae18`. Native high codes and scales matched on 256 × 4096 BF16 values above the scale floor. |
| CPU tests on dl380g10 | `f5qEYh5QMcj`, `cpu-triton/surface.json` | Exit 0. CPU, 2 worksteal workers, 10 passed, 0 skips, 0 uncollected modules. |
| Generated BUILD files | `f5qCLzCpV1h`, `gen/status.json` | Generator and `--check` exited 0. |
| Targeted remote Bazel tests | `f5qDevsWin3`, `bb/stdout` | Exit 0. All eight amd64 torch and bytes targets passed (device-less amd64 executors: CUDA-gated targets `test_regdirect_two_term_cuda` and `test_regdirect_op_cuda` pass by module-level skip on CPU and are covered on device by row 1). [BuildBuddy test invocation](https://app.buildbuddy.io/invocation/e46a55c3-0083-47b0-af74-1843ea2d4646) |
| Exclusive benchmark on sparky | `f5qDfXXqvud`, `measure/bench.json` | Exit 0. All ten cells recorded both passes. SHA-256 `ca2fbfb83a35dc0cf6f71b0591baa288f7cc48b67a58ff3c2862f781bc2aeae1`. |

The CPU screen measured activation relative L2 of 0.02648495 and 0.00066891 on 256 × 4096 seeded BF16 values, a 39.6-fold reduction.
The strict CUDA matrix covered unsplit and split-K accumulators, eligible and full decode tiles, both prefill widths, both down weighting choices and class dispatch.
The FP64 test used exact integer dot products and dyadic scales. It checked the gate/up rounding interval and the down output bits.
It also checked zero-residual output bits and malformed residual pairs.

### Pre-fix failures

| Test | Flux job | Failure on the unfixed source |
|---|---|---|
| CPU reconstruction and invalid-input cases | `f5qA8j6kE3q` | `ModuleNotFoundError: No module named 'tessera.two_term_fp8'` |
| CUDA idle-column matrix and pair validation | `f5q9sbsHBhh` | `TypeError: FragmentStack.launch() got an unexpected keyword argument 'x_lo'` |
| Opt-in class dispatch | `f5qCEmyJzW3` | `ModuleNotFoundError: No module named 'tessera.two_term_fp8'` |
| Smallest BF16 residual | `f5qCpTFUm6P` | `RuntimeError: nonzero row exceeds FP32 scale precision` |

The smallest BF16 input has a representable high scale. Its residual scale rounds to FP32 zero, so the low term contributes zero.
The CPU rerun used the gate's Triton 3.8.0 dependency. The compatibility rerun included the base snapshot's version metadata.
The timing tables use only the completed run after the subnormal fix. Served KL and end-to-end token throughput remain unmeasured.
