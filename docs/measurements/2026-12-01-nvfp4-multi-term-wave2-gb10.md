# Multi-term NVFP4 Wave 2 on GB10

Wave 2 cold weight bandwidth was 160.1 to 193.6 GB/s over the eight captured-token cells. 0 of eight reached 200 GB/s. At four routes the warm combined T2 overhead was +10.1% for gate/up and +16.0% for down. The target was 0–5%.

## Four routes per expert

| Projection | Warm scope | Wave 1 T1 µs | Wave 1 T2 µs | Wave 2 T1 µs | Wave 2 T2 µs | Wave 2 T2 overhead |
| --- | --- | --- | --- | --- | --- | --- |
| gate-up | quantize | 6.14 | 11.14 | 2.34 | 4.22 | +80.6% |
| gate-up | gemm | 43.00 | 51.78 | 15.17 | 15.24 | +0.5% |
| gate-up | combined | 48.87 | 62.10 | 17.58 | 19.36 | +10.1% |
| down-proj | quantize | 2.56 | 4.42 | 1.47 | 2.37 | +60.7% |
| down-proj | gemm | 18.02 | 22.02 | 7.04 | 7.71 | +9.5% |
| down-proj | combined | 20.48 | 26.05 | 8.51 | 9.87 | +16.0% |

Combined latency fell in 64 of 64 cells. Combined tokens per joule rose in 64 of 64 cells.

## Eight active experts

Each call reads eight distinct expert weights and produces one routed token with one route per expert. The layer-5 router selects eight of 288 experts for the last captured input. Each gate receives the same token. Each down projection receives its own clipped SwiGLU output and uses the first 1024 intermediate columns. Effective weight bandwidth divides the packed codes and group-scale bytes by event time. The runs recorded no memory-controller byte counter. Gate/up reads 36 MiB. Down reads 18 MiB. Each cold event follows a cache flush of twice the reported L2 capacity. Device copy bandwidth counts both the read and the write. The percentage compares effective weight bandwidth with this copy measurement. It uses decimal GB/s. The reported 24 MiB L2 exceeds the 18 MiB down footprint, so down depends on the explicit flush.

| Projection | Wave | T | Cold µs | Weight GB/s | Copy GB/s | Copy % | W | Tokens/J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gate-up | 1 | 1 | 375.63 | 100.5 | 275.0 | 36.5 | 23.2 | 73 |
| gate-up | 1 | 2 | 352.51 | 107.1 | 275.0 | 38.9 | 24.0 | 74 |
| gate-up | 1 | 3 | 359.02 | 105.1 | 275.0 | 38.2 | 24.8 | 71 |
| gate-up | 1 | 4 | 356.66 | 105.8 | 275.0 | 38.5 | 25.0 | 70 |
| gate-up | 2 | 1 | 223.95 | 168.6 | 271.2 | 62.2 | 20.8 | 113 |
| gate-up | 2 | 2 | 204.66 | 184.4 | 271.2 | 68.0 | 21.5 | 115 |
| gate-up | 2 | 3 | 204.96 | 184.2 | 271.2 | 67.9 | 21.6 | 113 |
| gate-up | 2 | 4 | 235.79 | 160.1 | 271.2 | 59.0 | 21.2 | 108 |
| down-proj | 1 | 1 | 169.38 | 111.4 | 312.7 | 35.6 | 22.0 | 119 |
| down-proj | 1 | 2 | 151.89 | 124.3 | 312.7 | 39.7 | 23.5 | 117 |
| down-proj | 1 | 3 | 165.79 | 113.8 | 312.7 | 36.4 | 23.4 | 113 |
| down-proj | 1 | 4 | 161.39 | 117.0 | 312.7 | 37.4 | 23.7 | 113 |
| down-proj | 2 | 1 | 101.01 | 186.9 | 312.9 | 59.7 | 21.5 | 152 |
| down-proj | 2 | 2 | 97.84 | 192.9 | 312.9 | 61.7 | 21.6 | 153 |
| down-proj | 2 | 3 | 97.47 | 193.6 | 312.9 | 61.9 | 21.8 | 151 |
| down-proj | 2 | 4 | 109.10 | 173.0 | 312.9 | 55.3 | 22.0 | 144 |

## Correctness and build

The two-worker strict CUDA run passed 103 tests on torch 2.13.0+cu130, 1 CUDA device(s), device 0 = NVIDIA GB10. It skipped 0 and left zero modules uncollected. 5,616 outputs had a maximum difference of 0 BF16 ULPs against the independently decoded FP64 oracle. The eight-expert probe checked 4,992 outputs across six widths, aligned and offset views, and four term counts. [published-exact/surface.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-exact/surface.json) · [published-exact/rounding.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-exact/rounding.json) · [published-exact/expert_probe.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-exact/expert_probe.json)

Across nine captured GLM expert projections, total relative errors were T1 11.038%, T2 7.676%, W4A8 7.954%, W4A16 7.642%. [published-exact/accuracy.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-exact/accuracy.json)

## Captured-token oracle

The router selected experts [36, 239, 46, 259, 237, 9, 118, 5] for row 8191. Tensor digests matched between revisions. CPU and GPU FP64 each multiply decoded values before accumulation. The acceptance rule uses exact packed arithmetic for cancellation and retains both FP64 comparisons. CPU and GPU ULP columns use direct round-to-nearest, ties-to-even. The two PyTorch cast columns retain the double-rounded comparison. The last column counts outputs that fail the acceptance rule.

| Shape | Wave | T | Outputs | CPU differences | CPU max ULP | GPU differences | GPU max ULP | PyTorch CPU cast differences | PyTorch GPU cast differences | Exact cancellations | Acceptance failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2048x4096 | 1 | 1 | 16384 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2048x4096 | 1 | 2 | 16384 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2048x4096 | 1 | 3 | 16384 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2048x4096 | 1 | 4 | 16384 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2048x4096 | 2 | 1 | 16384 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2048x4096 | 2 | 2 | 16384 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2048x4096 | 2 | 3 | 16384 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2048x4096 | 2 | 4 | 16384 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4096x1024 | 1 | 1 | 32768 | 1 | 9098 | 1 | 9232 | 1 | 1 | 1 | 0 |
| 4096x1024 | 1 | 2 | 32768 | 3 | 1 | 3 | 1 | 1 | 1 | 0 | 3 |
| 4096x1024 | 1 | 3 | 32768 | 2 | 1 | 2 | 1 | 1 | 1 | 0 | 2 |
| 4096x1024 | 1 | 4 | 32768 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4096x1024 | 2 | 1 | 32768 | 1 | 9098 | 1 | 9232 | 1 | 1 | 1 | 0 |
| 4096x1024 | 2 | 2 | 32768 | 0 | 0 | 0 | 0 | 2 | 2 | 0 | 0 |
| 4096x1024 | 2 | 3 | 32768 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 |
| 4096x1024 | 2 | 4 | 32768 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

For down expert 239, output column 1945, the signed integer dot is exactly zero. The kernel returns zero for this dot. The CPU FP64 sum is about −1.49e−17 and the GPU FP64 sum is about −3.12e−17. Against direct BF16 rounding, Wave 1 had three further down differences at T2 and two at T3. The native PyTorch cast exposed one at each term count. The Wave 2 epilogue applies global factors and sums in FP64, then converts directly to BF16. The pre-fix midpoint test failed at T2, T3 and T4 with `AssertionError: assert 1.0 == (1 + (1 / 128))`. [mid-red/stdout](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/mid-red/stdout) · [real-result/population.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/real-result/population.json) · [direct-baseline/compared.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/direct-baseline/compared.json)

## Generated instructions

All seven SM121a kernels have zero stack bytes, spill stores and spill loads. Each GEMM uses word loads. The disassembly contains zero LDL, STL or LDG.E.U8 instructions in every projection specialization. Executed MMA count is K/64 per participating warp. The static counts below include the epilogue and compiler-generated loop tails. [published-exact/ptxas.log](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-exact/ptxas.log) · [published-exact/sass.txt](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-exact/sass.txt)

| T | Static OMMA.SF.16864 sites | Static instructions |
| --- | --- | --- |
| 1 | 5 | 792 |
| 2 | 5 | 760 |
| 3 | 5 | 776 |
| 4 | 5 | 768 |

## Kernel experiments

The quantizer reads BF16 inputs and keeps FP32 residuals in registers at K = 1024 and 4096. Eight lanes share a scale group. Each lane decodes one positive FP4 magnitude with round-to-nearest division and shares it with the other seven lanes. The wider row uses 1024 threads. Other widths use the shared-memory implementation and accumulate the next maximum during each residual write.

The single-expert GEMM assigns four warps to a block. The expert-batch GEMM uses one warp per block and issues L2 prefetches at 64-byte intervals. Both use aligned 32-bit fragment loads. Offset tensors take an aligned copy. Valid rows supply the unused MMA operands. The epilogue discards those rows. The scale row is selected before the K loop. For multiple terms, each four-lane group computes the FP64 reciprocals once and shares them for the epilogue.

The following pilots used exclusive GB10 allocations and CUDA events. They compare prototypes before the final FP64 epilogue. The four-route warm quantizer at K = 4096 measured 3.27 / 7.03 µs for T1 / T2 with one group per thread, 2.62 / 5.25 µs with eight lanes per group and 512 threads, and 2.32 / 4.22 µs with shared magnitude decoding and 1024 threads. [qpilot-aligned/pilot.log](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/qpilot-aligned/pilot.log) · [qpilot-pairs/pilot.log](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/qpilot-pairs/pilot.log) · [retry-qfast/pilot-3.log](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/retry-qfast/pilot-3.log)

Staging the activation fragments once per CTA gave 18.61 / 18.87 µs for warm four-route gate/up T1 / T2. Word loads with four warps per CTA gave 15.68 / 16.64 µs in the comparison. Cooperative weight copies gave 254.00 / 269.09 µs on cold eight-expert gate/up. Sixteen K splits gave 213.79 / 217.52 µs there and 241.34 / 237.34 µs on down. The pilot with a programmatic dependent launch took 19.20 / 22.21 µs combined on warm gate/up and 7.00 / 8.56 µs on down. [pilot-staged/pilot.log](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/pilot-staged/pilot.log) · [pilot-aligned/pilot.log](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/pilot-aligned/pilot.log) · [pilot-stream/pilot.log](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/pilot-stream/pilot.log) · [retry-split/pilot-7.log](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/retry-split/pilot-7.log) · [pilot-pdl/pilot.log](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/pilot-pdl/pilot.log)

Sharing FP64 scale reciprocals within the lane group measured 17.41 / 19.34 µs for warm combined four-route gate/up and 8.51 / 9.84 µs for down. The final kernel uses sharing for T2 through T4 and keeps the T1 epilogue. [reciprocal-pilot/pilot.log](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/reciprocal-pilot/pilot.log)

Accumulating each K64 result in FP64 inside the GEMM loop gave 37.24 µs for warm T1 gate/up. The direct rounding comparison traced the apparent new mismatches to the native PyTorch cast of the FP64 reference. The shipped kernel keeps the MMA accumulator in FP32 and applies FP64 only in the epilogue. [tiledot-check/pilot.log](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/tiledot-check/pilot.log) · [tiledot-check/population.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/tiledot-check/population.json)

BuildBuddy reproduced the pre-fix CPU failure at `FAILED tests/test_multi_term_nvfp4.py::test_direct_bf16_rounding_at_midpoints`. The direct-rounding test covers both neighbors of odd and even BF16 midpoints and the smallest BF16 subnormal. On the old CUDA reference path the midpoint-neighbor check failed with `AssertionError: native cast failed the midpoint-neighbor assertion`. [direct-baseline/red.log](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/direct-baseline/red.log) · [cpu-round-red/buildbuddy.log](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/cpu-round-red/buildbuddy.log)

CUDA graph replay checked 72 changed-input replays, with widths 960, 1024 and 4096, one and eight experts, and all four term counts. [published-exact/graph-replay.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-exact/graph-replay.json)

## Single-expert win counts

| Scope | Cells | Lower event latency | Lower wall latency | Higher tokens/J | All three |
| --- | --- | --- | --- | --- | --- |
| quantize | 64 | 64 | 64 | 64 | 64 |
| gemm | 64 | 64 | 64 | 64 | 64 |
| combined | 64 | 64 | 64 | 64 | 64 |

Across individual forward and reverse measurements, warm mean power ranged from 12.0 to 17.4 W for quantize, 27.2 to 35.5 W for gemm, 23.4 to 29.9 W for combined. The reference system envelope is about 140 W.

For quantize, the smallest latency speedup was 1.44× at down-proj cold, M=8, requested T=2. The smallest Wave 2 to Wave 1 tokens/J ratio was 1.02× at down-proj cold, M=4, requested T=1.

For gemm, the smallest latency speedup was 1.13× at down-proj cold, M=2, requested T=1. The smallest Wave 2 to Wave 1 tokens/J ratio was 1.06× at down-proj cold, M=4, requested T=1.

For combined, the smallest latency speedup was 1.29× at down-proj cold, M=1, requested T=1. The smallest Wave 2 to Wave 1 tokens/J ratio was 1.07× at down-proj cold, M=4, requested T=1.

## Single-expert measurements

Each entry shows Wave 1 → Wave 2. Event latency is the mean of the forward and reverse medians. Wall latency divides elapsed wall time in the sampled interval by completed calls and averages the two directions. The power and tokens/J columns use the arithmetic mean of the two order results. Power includes the cache flush for cold calls. The event excludes it. The cold wall interval also includes the cache flush. The combined call includes quantization and projection. Q measures quantization alone. These tokens/J values apply to the named operator.

### gate-up warm

| Routes | Requested T | Used T | Q event µs | Q wall µs | Q W | Q tokens/J | GEMM event µs | GEMM wall µs | GEMM W | GEMM tokens/J | Combined event µs | Combined wall µs | Combined W | Combined tokens/J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 6.14 → 2.31 | 6.11 → 2.31 | 12.7 → 13.1 | 12880 → 33060 | 36.74 → 13.70 | 36.72 → 13.69 | 25.3 → 29.8 | 1076 → 2455 | 42.70 → 15.92 | 42.76 → 15.89 | 23.7 → 27.4 | 987 → 2296 |
| 1 | 2 | 2 | 11.11 → 4.10 | 11.09 → 4.10 | 12.9 → 13.2 | 6970 → 18511 | 40.89 → 12.65 | 40.86 → 12.63 | 25.3 → 30.9 | 966 → 2561 | 52.00 → 16.64 | 52.04 → 16.63 | 22.8 → 26.4 | 843 → 2275 |
| 1 | 3 | 3 | 16.07 → 5.93 | 16.07 → 5.90 | 12.7 → 13.2 | 4902 → 12844 | 39.75 → 13.37 | 39.76 → 13.34 | 26.3 → 30.9 | 957 → 2423 | 55.66 → 19.14 | 55.64 → 19.14 | 22.4 → 25.1 | 802 → 2083 |
| 1 | 4 | 4 | 20.99 → 7.74 | 20.98 → 7.71 | 12.8 → 13.1 | 3736 → 9867 | 41.29 → 15.29 | 41.29 → 15.27 | 26.1 → 29.3 | 929 → 2233 | 62.28 → 22.85 | 62.28 → 22.85 | 21.6 → 23.6 | 745 → 1858 |
| 2 | 1 | 1 | 6.12 → 2.34 | 6.09 → 2.31 | 13.0 → 13.7 | 25298 → 63345 | 38.17 → 14.27 | 38.15 → 14.23 | 25.6 → 29.6 | 2050 → 4744 | 44.20 → 16.45 | 44.19 → 16.44 | 23.9 → 27.4 | 1892 → 4444 |
| 2 | 2 | 2 | 11.13 → 4.11 | 11.08 → 4.10 | 13.2 → 13.7 | 13663 → 35489 | 43.30 → 13.29 | 43.28 → 13.29 | 25.7 → 30.9 | 1798 → 4874 | 54.09 → 17.28 | 54.10 → 17.26 | 23.2 → 26.8 | 1591 → 4332 |
| 2 | 3 | 3 | 16.06 → 5.93 | 16.06 → 5.90 | 13.1 → 13.8 | 9483 → 24491 | 46.31 → 15.11 | 46.29 → 15.11 | 25.3 → 29.6 | 1705 → 4473 | 62.15 → 20.98 | 62.13 → 20.93 | 22.1 → 25.1 | 1455 → 3810 |
| 2 | 4 | 4 | 20.99 → 7.74 | 20.97 → 7.70 | 13.1 → 13.8 | 7272 → 18778 | 51.33 → 16.52 | 51.31 → 16.52 | 24.8 → 29.3 | 1571 → 4133 | 71.94 → 24.26 | 71.91 → 24.25 | 21.2 → 24.2 | 1312 → 3409 |
| 4 | 1 | 1 | 6.14 → 2.34 | 6.09 → 2.31 | 13.5 → 14.7 | 48835 → 117691 | 43.00 → 15.17 | 42.98 → 15.16 | 24.8 → 29.5 | 3753 → 8929 | 48.87 → 17.58 | 48.86 → 17.55 | 23.3 → 27.2 | 3523 → 8376 |
| 4 | 2 | 2 | 11.14 → 4.22 | 11.12 → 4.20 | 13.5 → 15.0 | 26723 → 63320 | 51.78 → 15.24 | 51.76 → 15.22 | 24.7 → 30.2 | 3129 → 8706 | 62.10 → 19.36 | 62.10 → 19.35 | 22.8 → 26.9 | 2830 → 7683 |
| 4 | 3 | 3 | 16.32 → 6.08 | 16.29 → 6.08 | 13.6 → 15.0 | 18049 → 43686 | 61.73 → 19.27 | 61.72 → 19.27 | 24.0 → 27.9 | 2700 → 7454 | 77.84 → 25.34 | 77.85 → 25.33 | 21.8 → 24.5 | 2361 → 6446 |
| 4 | 4 | 4 | 21.44 → 7.94 | 21.44 → 7.94 | 13.7 → 15.2 | 13672 → 33167 | 72.10 → 21.21 | 72.08 → 21.20 | 23.1 → 27.2 | 2405 → 6928 | 93.65 → 29.07 | 93.66 → 29.08 | 20.9 → 23.9 | 2049 → 5762 |
| 8 | 1 | 1 | 6.14 → 2.37 | 6.09 → 2.32 | 14.4 → 16.8 | 91341 → 205042 | 52.85 → 18.62 | 52.83 → 18.62 | 24.1 → 28.3 | 6288 → 15189 | 59.14 → 20.90 | 59.12 → 20.90 | 23.0 → 26.7 | 5879 → 14315 |
| 8 | 2 | 2 | 11.66 → 4.35 | 11.66 → 4.36 | 15.0 → 17.3 | 45881 → 106075 | 72.26 → 19.97 | 72.24 → 19.97 | 23.3 → 27.7 | 4750 → 14442 | 84.03 → 24.32 | 84.00 → 24.29 | 22.1 → 25.7 | 4304 → 12833 |
| 8 | 3 | 1 | 6.14 → 2.37 | 6.10 → 2.32 | 14.7 → 16.8 | 89140 → 204766 | 53.03 → 18.63 | 53.01 → 18.63 | 24.2 → 28.0 | 6231 → 15335 | 59.14 → 20.89 | 59.12 → 20.89 | 23.3 → 26.9 | 5802 → 14244 |
| 8 | 4 | 1 | 6.14 → 2.37 | 6.09 → 2.32 | 14.8 → 16.8 | 88886 → 204785 | 52.87 → 18.63 | 52.86 → 18.63 | 24.6 → 28.1 | 6152 → 15290 | 59.14 → 20.91 | 59.12 → 20.90 | 23.4 → 26.7 | 5793 → 14359 |

### gate-up cold

| Routes | Requested T | Used T | Q event µs | Q wall µs | Q W | Q tokens/J | GEMM event µs | GEMM wall µs | GEMM W | GEMM tokens/J | Combined event µs | Combined wall µs | Combined W | Combined tokens/J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 12.34 → 5.95 | 222.25 → 209.78 | 17.1 → 17.0 | 264 → 281 | 63.20 → 40.82 | 273.00 → 245.68 | 18.1 → 17.4 | 202 → 233 | 71.52 → 44.05 | 282.69 → 249.83 | 18.1 → 17.4 | 196 → 230 |
| 1 | 2 | 2 | 18.27 → 6.37 | 226.11 → 211.52 | 17.1 → 17.2 | 259 → 275 | 67.50 → 34.80 | 280.12 → 239.88 | 18.1 → 17.3 | 197 → 242 | 74.59 → 38.91 | 282.34 → 243.79 | 18.4 → 17.5 | 192 → 234 |
| 1 | 3 | 3 | 22.42 → 8.22 | 232.30 → 213.58 | 17.1 → 16.9 | 251 → 277 | 62.38 → 36.48 | 274.00 → 240.57 | 18.4 → 17.6 | 198 → 236 | 80.85 → 40.85 | 293.77 → 246.15 | 18.1 → 17.4 | 188 → 233 |
| 1 | 4 | 4 | 28.48 → 10.11 | 237.97 → 215.34 | 17.0 → 16.9 | 247 → 274 | 63.33 → 46.91 | 272.97 → 251.59 | 18.4 → 17.2 | 199 → 231 | 85.84 → 54.03 | 294.64 → 258.82 | 18.0 → 17.3 | 189 → 224 |
| 2 | 1 | 1 | 12.35 → 5.92 | 221.63 → 209.63 | 17.3 → 16.9 | 522 → 564 | 61.39 → 41.66 | 271.69 → 246.16 | 18.5 → 17.5 | 397 → 465 | 73.63 → 43.78 | 282.06 → 248.50 | 18.3 → 17.3 | 387 → 466 |
| 2 | 2 | 2 | 18.26 → 6.38 | 227.01 → 211.72 | 17.2 → 17.2 | 513 → 548 | 72.53 → 36.69 | 282.39 → 241.43 | 18.5 → 17.5 | 383 → 474 | 74.59 → 38.75 | 285.31 → 244.22 | 18.6 → 17.6 | 378 → 465 |
| 2 | 3 | 3 | 22.43 → 8.34 | 232.16 → 213.24 | 17.2 → 16.9 | 500 → 556 | 65.25 → 36.75 | 272.08 → 241.51 | 18.6 → 17.5 | 396 → 474 | 84.61 → 40.83 | 293.74 → 246.15 | 18.3 → 17.4 | 374 → 467 |
| 2 | 4 | 4 | 28.45 → 10.08 | 239.80 → 215.53 | 17.1 → 16.9 | 489 → 550 | 68.56 → 48.98 | 279.69 → 253.56 | 18.7 → 17.3 | 383 → 455 | 88.99 → 54.91 | 297.77 → 259.88 | 18.2 → 17.5 | 369 → 441 |
| 4 | 1 | 1 | 12.38 → 5.95 | 220.57 → 209.79 | 17.2 → 17.0 | 1055 → 1118 | 64.53 → 42.82 | 273.49 → 247.41 | 18.4 → 17.3 | 797 → 936 | 73.33 → 43.58 | 280.76 → 248.77 | 18.2 → 17.6 | 785 → 914 |
| 4 | 2 | 2 | 18.27 → 7.95 | 224.24 → 211.96 | 17.2 → 17.0 | 1040 → 1111 | 76.58 → 38.53 | 282.15 → 243.11 | 18.3 → 17.6 | 775 → 934 | 78.70 → 38.94 | 286.37 → 244.79 | 18.5 → 17.5 | 756 → 933 |
| 4 | 3 | 3 | 22.56 → 8.45 | 229.57 → 213.90 | 17.0 → 17.1 | 1023 → 1092 | 76.59 → 38.74 | 283.16 → 243.25 | 18.7 → 17.6 | 755 → 932 | 91.92 → 41.23 | 299.08 → 246.90 | 18.5 → 17.7 | 725 → 915 |
| 4 | 4 | 4 | 28.45 → 10.26 | 234.67 → 215.77 | 17.0 → 16.8 | 1005 → 1103 | 83.86 → 50.88 | 291.50 → 254.74 | 18.8 → 17.5 | 729 → 898 | 104.43 → 55.10 | 312.13 → 259.80 | 18.4 → 17.5 | 696 → 880 |
| 8 | 1 | 1 | 12.40 → 5.95 | 218.84 → 210.41 | 17.4 → 17.1 | 2105 → 2223 | 68.50 → 44.83 | 276.25 → 250.24 | 18.7 → 17.6 | 1547 → 1813 | 78.46 → 44.58 | 286.38 → 249.49 | 18.7 → 17.8 | 1498 → 1805 |
| 8 | 2 | 2 | 18.27 → 8.00 | 227.02 → 212.45 | 17.4 → 17.1 | 2023 → 2206 | 86.29 → 39.76 | 294.99 → 244.71 | 18.9 → 17.6 | 1433 → 1855 | 94.10 → 40.67 | 303.25 → 245.06 | 19.1 → 17.7 | 1382 → 1841 |
| 8 | 3 | 1 | 12.40 → 5.94 | 221.35 → 209.86 | 17.5 → 17.0 | 2066 → 2246 | 69.54 → 44.88 | 278.17 → 249.73 | 18.8 → 17.6 | 1532 → 1817 | 78.83 → 43.84 | 288.93 → 249.23 | 18.9 → 17.7 | 1468 → 1811 |
| 8 | 4 | 1 | 12.51 → 5.95 | 220.50 → 210.02 | 17.7 → 17.1 | 2051 → 2222 | 69.50 → 44.90 | 278.60 → 249.52 | 19.0 → 17.4 | 1513 → 1839 | 77.89 → 43.22 | 288.55 → 248.83 | 19.0 → 17.7 | 1463 → 1821 |

### down-proj warm

| Routes | Requested T | Used T | Q event µs | Q wall µs | Q W | Q tokens/J | GEMM event µs | GEMM wall µs | GEMM W | GEMM tokens/J | Combined event µs | Combined wall µs | Combined W | Combined tokens/J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 2.56 → 1.47 | 2.56 → 1.48 | 13.2 → 12.2 | 29592 → 55354 | 15.24 → 6.43 | 15.22 → 6.41 | 28.0 → 33.9 | 2349 → 4600 | 17.74 → 7.81 | 17.73 → 7.82 | 26.0 → 29.5 | 2171 → 4333 |
| 1 | 2 | 2 | 4.29 → 2.31 | 4.29 → 2.31 | 13.3 → 12.4 | 17474 → 34933 | 15.82 → 6.39 | 15.82 → 6.40 | 29.0 → 34.5 | 2182 → 4531 | 20.10 → 8.80 | 20.09 → 8.78 | 25.9 → 27.8 | 1922 → 4098 |
| 1 | 3 | 3 | 6.02 → 3.14 | 6.00 → 3.14 | 13.2 → 12.5 | 12651 → 25468 | 16.38 → 6.94 | 16.34 → 6.92 | 28.8 → 33.1 | 2128 → 4363 | 22.34 → 10.05 | 22.37 → 10.06 | 24.5 → 26.3 | 1827 → 3777 |
| 1 | 4 | 4 | 7.74 → 3.97 | 7.72 → 3.97 | 13.4 → 12.5 | 9641 → 20087 | 17.28 → 7.35 | 17.27 → 7.34 | 28.2 → 32.4 | 2053 → 4202 | 25.03 → 11.20 | 24.99 → 11.27 | 23.5 → 25.2 | 1704 → 3521 |
| 2 | 1 | 1 | 2.56 → 1.47 | 2.57 → 1.48 | 13.5 → 12.7 | 57852 → 106406 | 15.97 → 6.65 | 15.94 → 6.62 | 28.2 → 34.3 | 4449 → 8803 | 18.45 → 8.13 | 18.43 → 8.13 | 26.1 → 29.5 | 4158 → 8349 |
| 2 | 2 | 2 | 4.42 → 2.34 | 4.42 → 2.31 | 13.6 → 12.8 | 33193 → 67442 | 17.53 → 6.73 | 17.50 → 6.71 | 28.3 → 34.0 | 4039 → 8760 | 21.84 → 9.11 | 21.82 → 9.12 | 25.3 → 27.9 | 3621 → 7879 |
| 2 | 3 | 3 | 6.46 → 3.26 | 6.47 → 3.27 | 13.6 → 12.9 | 22696 → 47269 | 19.40 → 7.61 | 19.37 → 7.60 | 27.7 → 33.2 | 3724 → 7923 | 25.79 → 10.96 | 25.78 → 10.96 | 24.1 → 26.4 | 3217 → 6910 |
| 2 | 4 | 4 | 8.51 → 4.22 | 8.51 → 4.19 | 13.5 → 12.9 | 17397 → 37033 | 21.63 → 7.90 | 21.61 → 7.90 | 26.7 → 32.2 | 3467 → 7856 | 30.03 → 12.03 | 30.02 → 12.16 | 22.8 → 25.2 | 2926 → 6527 |
| 4 | 1 | 1 | 2.56 → 1.47 | 2.57 → 1.48 | 13.9 → 13.4 | 112104 → 201535 | 18.02 → 7.04 | 17.98 → 7.05 | 27.4 → 33.9 | 8130 → 16724 | 20.48 → 8.51 | 20.46 → 8.49 | 25.5 → 29.8 | 7674 → 15789 |
| 4 | 2 | 2 | 4.42 → 2.37 | 4.42 → 2.31 | 13.8 → 13.6 | 65493 → 126745 | 22.02 → 7.71 | 21.99 → 7.70 | 27.1 → 33.0 | 6721 → 15756 | 26.05 → 9.87 | 26.06 → 9.87 | 24.7 → 28.0 | 6227 → 14467 |
| 4 | 3 | 3 | 6.47 → 3.27 | 6.47 → 3.27 | 14.0 → 13.8 | 44315 → 88701 | 26.44 → 8.93 | 26.42 → 8.93 | 25.5 → 31.5 | 5934 → 14232 | 32.70 → 12.18 | 32.71 → 12.17 | 23.2 → 26.6 | 5269 → 12351 |
| 4 | 4 | 4 | 8.51 → 4.22 | 8.51 → 4.23 | 14.0 → 13.9 | 33514 → 68049 | 31.07 → 9.28 | 31.05 → 9.25 | 24.4 → 31.4 | 5281 → 13791 | 39.42 → 13.44 | 39.42 → 13.45 | 22.2 → 25.7 | 4572 → 11550 |
| 8 | 1 | 1 | 2.56 → 1.47 | 2.57 → 1.48 | 14.5 → 14.7 | 214416 → 367076 | 22.57 → 8.45 | 22.55 → 8.43 | 26.1 → 32.1 | 13614 → 29595 | 25.09 → 9.92 | 25.07 → 9.87 | 24.7 → 29.3 | 12904 → 27689 |
| 8 | 2 | 2 | 4.42 → 2.43 | 4.42 → 2.41 | 15.2 → 15.2 | 119340 → 218659 | 31.14 → 8.88 | 31.11 → 8.86 | 24.7 → 31.8 | 10428 → 28410 | 35.47 → 11.26 | 35.47 → 11.24 | 23.5 → 28.2 | 9602 → 25244 |
| 8 | 3 | 1 | 2.56 → 1.47 | 2.57 → 1.48 | 14.8 → 14.6 | 210358 → 370038 | 22.56 → 8.45 | 22.54 → 8.42 | 26.1 → 31.9 | 13603 → 29813 | 25.09 → 9.89 | 25.07 → 9.88 | 24.9 → 29.2 | 12810 → 27737 |
| 8 | 4 | 1 | 2.56 → 1.47 | 2.57 → 1.48 | 14.8 → 14.6 | 211180 → 371522 | 22.56 → 8.45 | 22.54 → 8.43 | 25.9 → 32.1 | 13705 → 29587 | 25.09 → 9.92 | 25.07 → 9.87 | 24.4 → 29.3 | 13059 → 27715 |

### down-proj cold

| Routes | Requested T | Used T | Q event µs | Q wall µs | Q W | Q tokens/J | GEMM event µs | GEMM wall µs | GEMM W | GEMM tokens/J | Combined event µs | Combined wall µs | Combined W | Combined tokens/J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 5.98 → 3.90 | 221.21 → 207.37 | 17.1 → 17.2 | 264 → 280 | 22.35 → 19.46 | 233.27 → 222.70 | 17.8 → 17.3 | 240 → 259 | 26.45 → 20.53 | 237.09 → 224.48 | 18.0 → 17.4 | 234 → 256 |
| 1 | 2 | 2 | 8.02 → 4.94 | 217.04 → 208.27 | 17.3 → 17.2 | 266 → 280 | 24.42 → 18.22 | 234.40 → 221.81 | 18.1 → 17.3 | 235 → 261 | 26.69 → 20.34 | 237.99 → 224.35 | 18.2 → 17.3 | 231 → 258 |
| 1 | 3 | 3 | 10.08 → 5.97 | 218.36 → 209.36 | 17.7 → 17.5 | 259 → 273 | 24.19 → 18.32 | 233.93 → 222.30 | 18.1 → 17.6 | 236 → 256 | 29.42 → 22.27 | 240.50 → 226.06 | 18.1 → 17.7 | 230 → 251 |
| 1 | 4 | 4 | 11.84 → 6.02 | 220.27 → 210.04 | 17.3 → 17.1 | 263 → 278 | 24.40 → 18.61 | 234.75 → 222.69 | 18.3 → 17.4 | 233 → 258 | 31.87 → 24.13 | 241.08 → 227.08 | 18.1 → 17.5 | 229 → 252 |
| 2 | 1 | 1 | 5.95 → 3.90 | 215.98 → 207.34 | 17.6 → 17.4 | 525 → 554 | 22.61 → 20.00 | 233.23 → 223.06 | 18.1 → 17.6 | 473 → 510 | 26.50 → 20.56 | 239.39 → 224.65 | 18.2 → 17.6 | 460 → 507 |
| 2 | 2 | 2 | 8.00 → 4.32 | 217.14 → 208.20 | 17.5 → 17.4 | 526 → 552 | 26.21 → 18.22 | 235.88 → 221.92 | 18.2 → 17.4 | 467 → 519 | 28.46 → 20.35 | 239.04 → 224.60 | 18.1 → 17.8 | 462 → 499 |
| 2 | 3 | 3 | 10.06 → 5.90 | 221.39 → 209.07 | 17.6 → 17.4 | 513 → 551 | 24.54 → 18.19 | 235.67 → 222.26 | 18.2 → 17.7 | 467 → 507 | 32.27 → 22.27 | 245.53 → 225.79 | 18.2 → 17.6 | 448 → 503 |
| 2 | 4 | 4 | 12.13 → 6.16 | 223.95 → 210.15 | 17.6 → 17.2 | 508 → 554 | 26.43 → 19.36 | 240.48 → 222.88 | 18.2 → 17.6 | 456 → 511 | 34.88 → 24.30 | 246.39 → 227.24 | 18.3 → 17.6 | 444 → 501 |
| 4 | 1 | 1 | 5.95 → 3.90 | 214.84 → 207.44 | 17.3 → 17.6 | 1074 → 1097 | 24.38 → 20.24 | 233.59 → 223.27 | 18.1 → 17.9 | 945 → 999 | 26.53 → 20.54 | 236.48 → 225.01 | 18.1 → 17.7 | 934 → 1004 |
| 4 | 2 | 2 | 8.00 → 4.34 | 216.46 → 208.30 | 17.5 → 17.3 | 1054 → 1108 | 28.48 → 18.24 | 237.72 → 222.03 | 18.3 → 17.6 | 921 → 1023 | 30.74 → 20.29 | 240.37 → 224.75 | 18.3 → 17.7 | 912 → 1006 |
| 4 | 3 | 3 | 10.05 → 5.95 | 217.56 → 209.16 | 17.3 → 17.4 | 1062 → 1097 | 30.53 → 18.34 | 239.70 → 222.17 | 18.4 → 17.8 | 907 → 1013 | 36.78 → 22.26 | 247.43 → 225.92 | 18.2 → 17.8 | 888 → 997 |
| 4 | 4 | 4 | 12.05 → 6.21 | 219.32 → 211.18 | 17.3 → 17.2 | 1053 → 1099 | 34.62 → 18.69 | 244.84 → 222.95 | 18.4 → 17.7 | 890 → 1015 | 43.17 → 24.40 | 254.02 → 227.54 | 18.3 → 17.9 | 862 → 983 |
| 8 | 1 | 1 | 5.98 → 3.86 | 215.93 → 207.60 | 17.8 → 17.5 | 2084 → 2205 | 26.66 → 20.26 | 237.54 → 223.52 | 18.5 → 17.9 | 1819 → 2000 | 30.54 → 20.69 | 240.87 → 224.98 | 18.6 → 17.9 | 1790 → 1984 |
| 8 | 2 | 2 | 8.02 → 5.55 | 217.49 → 208.47 | 17.7 → 17.6 | 2077 → 2182 | 34.66 → 18.24 | 245.40 → 222.23 | 18.7 → 17.6 | 1747 → 2046 | 38.98 → 20.42 | 251.30 → 225.06 | 18.6 → 17.8 | 1709 → 2000 |
| 8 | 3 | 1 | 5.95 → 3.84 | 215.47 → 207.49 | 17.8 → 17.5 | 2087 → 2209 | 27.49 → 20.27 | 238.61 → 223.43 | 18.6 → 18.0 | 1806 → 1996 | 30.54 → 22.00 | 240.86 → 225.17 | 18.4 → 17.7 | 1802 → 2011 |
| 8 | 4 | 1 | 5.97 → 3.89 | 215.11 → 207.51 | 17.9 → 17.4 | 2083 → 2215 | 26.78 → 20.29 | 237.78 → 223.61 | 18.4 → 17.7 | 1832 → 2025 | 30.53 → 20.66 | 240.88 → 225.19 | 18.4 → 17.9 | 1809 → 1987 |

## Scope and controls

Wave 1 commit `679dec41` returned zero projections in 77 of 90 tests. Its disassembly contained no OMMA. Wave 1 commit `b9fd96ea` corrected this before the timing baseline. Its four GEMM specializations each had 96 LDG.E.U8 instructions. They also stored the two activation addresses in local memory and loaded a scale address from local memory at three loop sites. [Initial test log](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/final/stdout) · [Initial disassembly](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/asm/ext-final.sass) · [Wave 1 disassembly](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/verified/sass.txt)

The static activation multiplier of 896 clips magnitudes above 3. The experiment used this value without calibration for these layers. It did not measure a calibrated static control. The parity probe reused the random seeds from the strict CUDA tests. Zero BF16 ULPs applies to those inputs. The separate eight-expert probe uses its own seed per width.

Nonfinite inputs trigger a device assertion. CUDA reports a sticky cudaErrorAssert and the worker must restart its CUDA context. [published-exact/invalid.log](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-exact/invalid.log)

The roughly 140 W GB10 system envelope gives context for the warm operator power. Each cold tokens/J measurement also counts the cache flush. The synthetic single-expert and matched checkpoint timings cover standalone projection operators. They do not measure full-model serving, decoding rate, or served KL.

## Regression evidence

Before the aligned word-load change, the new GB10 check reported `AssertionError: aligned GEMM compiled byte loads for packed words`. Before the input checks changed, all seven field cases reported `AssertionError: Regex pattern did not match.` The unsupported-architecture case reported `Failed: DID NOT RAISE <class ValueError>`. [red/stdout](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/red/stdout) · [refusal-red/stdout](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/refusal-red/stdout)

## CPU and device populations

The Flux CPU job ran the generated BUILD check and five Bazel targets on BuildBuddy amd64. All five targets passed. CPU PyTorch reported 89 skips with the reason `requires GB10 SM121 NVFP4 MMA` and zero uncollected modules in the CUDA test target. The two byte targets used an interpreter without torch. Each listed two uncollected modules, `test_graph_attest_d30_memory_guard.py` and its respective `test_multi_term_nvfp4.py` or `test_multi_term_nvfp4_cuda.py`. The strict GB10 job used two xdist workers with work stealing, zero skips, zero uncollected modules and 88 tests with a recorded device allocation. [published-cpu/buildbuddy.log](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-cpu/buildbuddy.log) · [published-exact/stdout](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-exact/stdout)

## Revisions and timing method

The Wave 1 revision was `b9fd96eaaf850a1b1b294fee48d28f6257bc0142`. The timed Wave 2 kernel revision was `a7c6552c949aeb433b881f41770a70bca78c43be`. The captured-token harness added CPU FP64 and rational cancellation checks in Wave 2. The timed operations and event protocol match Wave 1. The separate Wave 1 oracle job applied the same direct rounding and exact cancellation rule. Only SM121a ran on hardware. The host column in the receipt table identifies the Spark for each run. Same-shape comparisons can span the two GB10 systems. Each scored job held all four GPU shares, ran the immutable IMG-N image and saw no GPU process at entry. Power came from NVML. Each timing has 21 event samples in each direction.

## Receipts

| Job | Spark or CPU host | Flux ID | Exit | Files |
| --- | --- | --- | --- | --- |
| published-exact | sparklina | f5r9QhRcaH5 | 0 | [published-exact/status.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-exact/status.json) · [published-exact/ptxas.log](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-exact/ptxas.log) · [published-exact/sass.txt](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-exact/sass.txt) |
| published-cpu | dl380g10 | f5r9QWpMiKy | 0 | [published-cpu/status.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-cpu/status.json) · [published-cpu/buildbuddy.log](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-cpu/buildbuddy.log) |
| real-wave1 | sparky | f5qwRzwZYxo | 0 | [real-wave1/status.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/real-wave1/status.json) · [real-wave1/2048x4096.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/real-wave1/2048x4096.json) · [real-wave1/4096x1024.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/real-wave1/4096x1024.json) |
| direct-baseline | sparky | f5r5C7PJkQw | 0 | [direct-baseline/status.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/direct-baseline/status.json) |
| controls | sparky | f5r5Pp8owXV | 0 | [controls/status.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/controls/status.json) |
| wave1-gate-up | sparklina | f5qk4CWr1Zh | 0 | [wave1-gate-up/status.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/wave1-gate-up/status.json) · [wave1-gate-up/timing.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/wave1-gate-up/timing.json) |
| wave1-down-proj | sparky | f5qk4NyCwpj | 0 | [wave1-down-proj/status.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/wave1-down-proj/status.json) · [wave1-down-proj/timing.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/wave1-down-proj/timing.json) |
| published-gate-up | sparky | f5r9Qrkk48w | 0 | [published-gate-up/status.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-gate-up/status.json) · [published-gate-up/timing.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-gate-up/timing.json) · [published-gate-up/multi.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-gate-up/multi.json) |
| published-down-proj | sparklina | f5r9R3HYxF1 | 0 | [published-down-proj/status.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-down-proj/status.json) · [published-down-proj/timing.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-down-proj/timing.json) · [published-down-proj/multi.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-down-proj/multi.json) |

## Receipt digests

| File | SHA-256 |
| --- | --- |
| [wave1-gate-up/timing.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/wave1-gate-up/timing.json) | 89c96716f29d4302603f8b64854f8536ca1a97f6183a56998fb5faa47bfd839d |
| [wave1-down-proj/timing.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/wave1-down-proj/timing.json) | 53b45c2f23e685e51474718679b20638616dc2cc323540ee3ce96e988fd52493 |
| [published-gate-up/timing.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-gate-up/timing.json) | a705c8f5372fdc5cc966ef626d033fb8d5a17587274acd1c26966e84b73aadad |
| [published-down-proj/timing.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-down-proj/timing.json) | cad27209b0266cfeca15b4b0fb1b871e37f955a0e97474a76649dca36cebbbc9 |
| [published-gate-up/multi.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-gate-up/multi.json) | 7f2f92bb89e3ac4e73bd47ea4724c9ae43fc668b7a2960a551ef9fdb3c47d5b1 |
| [published-down-proj/multi.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-down-proj/multi.json) | 6d53bd7f5fd92bfad9bb279fdbcc231f5f141de3e8859163bca5d803ca5893da |
| [published-exact/surface.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-exact/surface.json) | 71195616c535e0f432af5b4cb02a93a834729e1251af01bbb94abbda696c11f8 |
| [published-exact/rounding.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-exact/rounding.json) | d1ee177d468479977f281bad260bedf2f35f0f0aa0b0f1fe4e4ce18cbf124b1b |
| [published-exact/compared.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-exact/compared.json) | 5966362da3154971b402856944180fae62b0f432611d80221f3d86dc41d4b028 |
| [published-exact/accuracy.json](/mnt/shared/flux-jobs/tessera-wave2-kRotpAYU/published-exact/accuracy.json) | ba918931793304a91ba0aa0851cdf58ac6b76d4dcd0bed163707797c33f67298 |
