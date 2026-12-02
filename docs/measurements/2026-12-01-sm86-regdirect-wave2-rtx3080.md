# Wave 2 RTX 3080 register-direct measurements

The highest cold effective bandwidth was 348.9 GB/s for 4 tokens with FP16 gate/up in the forward sweep. This was 51.6% of the Wave 1 copy reference of 675.6 GB/s. The routed run measured 672.2 GB/s for its own copy. The 70% target was 472.9 GB/s.

Across 40 matched routed cells, cold latency changed by -23.8% and tokens/J by +30.1%. Across 40 matched dense cells, the changes were -15.9% and +19.4%. These are geometric means of matched ratios. Both directions count separately.

Dense FP16 down at M = 256 was the latency regression. Cold time increased from 69.6 / 70.7 µs to 75.8 / 76.7 µs. At M = 64, E4M3 gate/up took 69.6 µs cold in the forward sweep against 59.4 µs for FP16. The 5% prefill parity target held at M = 16 but did not hold across the sweep. The largest useful dense GEMM rate was 33.6 TFLOP/s for 256 FP16 gate/up tokens, counting two operations per requested multiply-add and excluding padded rows.

## Method

Code commit `01e3fb03` ran on trixie's RTX 3080 with 68 SMs and PyTorch 2.6.0+cu124. The baseline used `6c5af90c`. The dense baseline comes from the Wave 1 receipt. The routed baseline ran in a separate Wave 1 source directory with the Wave 2 benchmark and the two supported input formats. Each launch used the machine lock and a 2100 MiB host memory limit.

Each entry gives forward / reverse order. Warm and cold times are medians of 21 CUDA-event intervals. A 64 MiB device copy precedes each cold interval. Each warm power loop ran for at least 1.25 seconds. Tokens/J counts completed tokens and integrates sampled board power in wall time. The first cell's power depends on the previous idle period.

Gate/up used 1024 output rows and 4096 input columns. Down used 4096 output rows and 1024 input columns. Half the K slots used R3 and half used R4. The routed benchmark cycled through 32 experts with eight different experts per token. The first token touches eight experts. Four or more tokens touch all 32. Effective bandwidth counts the eight resident planes for active experts, input activations, activation scales and BF16 outputs once. It excludes scratch, route metadata and repeated loads. No hardware DRAM-transaction or Tensor Core utilization counter was collected. CUDA graphs cover the prepared projection, scratch initialization and epilogue. The results measure synthetic projections. They include no vLLM serve or teacher KL.

[Wave 1 dense samples](/mnt/shared/flux-jobs/tessera-sm86-4CcWTFOG/trixie/bench-final/timings.json) · [Wave 1 routed samples](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/routed-wave1.json) · [Wave 2 dense samples](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/selected/dense.json) · [Wave 2 routed samples](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/selected/routed.json)

## Kernel choices

- RT = 2 covers 16 routes. RT = 4 covers 32. At M = 64, capping RT at 4 reduced gate/up cold FP16 time from 105.5 to 80.9 µs in the 128-row split sweep. The RT = 8 retest at M = 256 also lost. Direct FP16 loads at RT = 8 took 88.1 µs cold in both orders for down at M = 256. [Direct RT = 8](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/down8/down8.json) With RT = 4, direct vector reads of FP16 activations cut cold gate/up time by 13–15% at M = 64 and 22–23% at M = 256. E4M3 retains cooperative widening and two shared stages. [RT sweep](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/p128-rt4/quick.log) · [RT = 8](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/p128/quick.log) · [Large RT retest](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/large/large.json) · [FP16 vector reads](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/direct/direct.json)
- The lookup-table comparison changed the table representation at fixed geometry policy. Wider tables changed routed gate/up cold time by +7.7% and tokens/J by −4.0%. For routed down the changes were −4.2% and +3.8%. For dense down the changes were +2.7% and −1.2%. The selected kernel widens the table only for routed down. A byte-table block checks for either signed NaN in the prologue. For finite tables it shifts the weight bits into FP16 and applies the common factor of 256 after accumulation. [Byte dense](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/final/dense.json) · [Wide dense](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/fair/dense.json) · [Byte routed](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/final/routed.json) · [Wide routed](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/fair/routed.json)
- The retained wire ring has two stages with unconditional loads and an L2 evict-first hint. Activation and table vector loads use evict-last. R4 uses byte permutations. Single-part blocks reuse their table across tiles of one expert. An atomic counter elects the last split block. That block sums partials in ascending K-part order and resets the counter. The graph still initializes the counter allocation. Three prefetch stages, 256-row and 512-row blocks, and forcing three resident RT = 1 blocks caused register spills in some variants. Splitting gate and up between warp groups passed the projection tests but increased one-token routed gate/up cold time in the split sweep. [Depth 3](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/p128-d3/ptxas.log) · [256 rows](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/p256/ptxas.log) · [512 rows](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/p512/ptxas.log) · [Occupancy](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/occupancy/ptxas.log) · [Split projections](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/splitpg/quick.log)
- The 64-row experiments increased one-token gate/up cold time with wide tables. Persistent 64-row blocks with byte tables took 139.3 µs in the one-token routed FP16 gate/up split sweep. The selected layout keeps 128 output rows per CTA. Wave 1 down RT = 1 used 48 registers per thread and admitted five CTAs per SM for either input format. Six 256-thread blocks would require 73,728 registers against 65,536 on the RTX 3080. [64-row times](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/dense64.json) · [Persistent sweep](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/persist.log) · [Wave 1 resources](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/wave1/resources.log) · [Wave 1 occupancy](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/wave1/capacity.log)

## Accuracy and correctness

The accuracy screen used four synthetic BF16 input rows per projection, converted exactly to FP16 for the reference call. The high term used row-scaled E4M3. The low term quantized the residual with its own row scale. The gate/up relative RMSE changed from 0.086538 to 0.002439, a 97.2% reduction. Down changed from 0.025958 to 0.001539, a 94.1% reduction. At one routed token, the measured warm residual time changed by +0.0% to +1.7% across projections and orders. Larger batches can require additional four-route blocks.

- Trixie ran the full module-specific `--strict-cuda` suite. All 118 CUDA tests allocated on the RTX 3080 and passed. The run skipped zero tests and left zero modules uncollected. The graph test changed inputs between replays and read the counter after completion. Removing the reset produced `assert (1 == 1 and 2 == 0)`. The pre-feature tests reported `TypeError: forward() got an unexpected keyword argument 'x_lo'`. [CUDA population](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/selected/routed-test-surface.json) · [CUDA log](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/selected/routed-green.log) · [Counter mutation](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/reset.log) · [Residual red](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/red.log) · [Routed residual red](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/wave1/routed-red.log)
- The selected native kernel matched Wave 1 bit for bit in 48 fixed-part dense comparisons, including tables with NaNs. Automatic part counts can change with occupancy. [Bit comparisons and source hashes](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/selected/run.log)
- BuildBuddy ran the CPU kernel target and issue-reference target through Flux with two work-stealing workers. The targets passed 17 and 3 tests on amd64 with CPU-only PyTorch 2.11.0. Each skipped zero tests, left zero modules uncollected and allocated on zero CUDA devices. The generated BUILD-file check passed. Before the geometry change the new 16-route check reported `assert (8, 8) == (2, 8)`. [BuildBuddy](https://app.buildbuddy.io/invocation/45b3edcb-6f17-49bb-98d7-487bc941da67) · [CPU logs](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/selected-cpu/buildbuddy.log) · [Geometry red](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/geometry-red/buildbuddy.log)
- The combined selected compile, correctness and benchmark run peaked at 620.0 MiB of cgroup RAM and 755 MiB of sampled device memory. Across recorded Wave 2 runs, the maxima were 814.8 MiB and 821 MiB. NVML sampled device memory at approximately 200 ms intervals. PyTorch recorded 358.8 MiB of peak live tensors in the routed benchmark. [Resource samples](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/logs/run-z2eUVOgE/host-kib-gpu-mib) · [Cgroup peak](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/logs/run-z2eUVOgE/cgroup-peak-bytes) · [Compiled variants](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/selected/ptxas.log) · [cuobjdump](/mnt/shared/flux-jobs/tessera-sm86-wave2-2N9yw6MC/selected/resources.log)

## Dense projections

### Latency and effective bandwidth

| Projection | Tokens | Input | Wave 1 warm µs | Wave 2 warm µs | Wave 1 cold µs | Wave 2 cold µs | Wave 1 warm GB/s | Wave 2 warm GB/s | Wave 1 cold GB/s | Wave 2 cold GB/s |
|---|---|---|---|---|---|---|---|---|---|---|
| Gate/up | 1 | FP16 | 27.6 / 25.6 | 26.6 / 24.6 | 30.4 / 28.7 | 28.7 / 26.6 | 135.1 / 145.9 | 140.3 / 152.0 | 122.8 / 130.3 | 130.3 / 140.3 |
| Gate/up | 1 | E4M3 | 27.6 / 27.6 | 25.6 / 26.6 | 30.7 / 30.7 | 27.6 / 28.7 | 135.0 / 135.0 | 145.8 / 140.2 | 121.5 / 121.5 | 135.0 / 130.2 |
| Gate/up | 4 | FP16 | 28.7 / 28.7 | 27.6 / 27.6 | 31.7 / 31.7 | 29.7 / 29.7 | 131.4 / 131.4 | 136.2 / 136.2 | 118.7 / 118.7 | 126.8 / 126.8 |
| Gate/up | 4 | E4M3 | 30.7 / 30.7 | 28.7 / 28.7 | 33.8 / 33.8 | 30.7 / 31.7 | 122.1 / 122.1 | 130.8 / 130.8 | 111.0 / 111.0 | 122.1 / 118.1 |
| Gate/up | 16 | FP16 | 49.2 / 50.2 | 44.0 / 44.0 | 53.2 / 53.2 | 46.1 / 47.1 | 79.1 / 77.5 | 88.3 / 88.3 | 73.0 / 73.0 | 84.4 / 82.6 |
| Gate/up | 16 | E4M3 | 69.6 / 70.7 | 44.0 / 44.0 | 69.6 / 70.7 | 46.1 / 46.1 | 54.9 / 54.1 | 86.8 / 86.8 | 54.9 / 54.1 | 83.0 / 83.0 |
| Gate/up | 64 | FP16 | 80.9 / 80.9 | 56.3 / 56.3 | 81.9 / 81.9 | 59.4 / 60.4 | 54.2 / 54.2 | 77.8 / 77.8 | 53.5 / 53.5 | 73.8 / 72.5 |
| Gate/up | 64 | E4M3 | 163.8 / 164.9 | 65.5 / 65.5 | 164.9 / 164.9 | 69.6 / 69.6 | 25.1 / 25.0 | 62.9 / 62.9 | 25.0 / 25.0 | 59.2 / 59.2 |
| Gate/up | 256 | FP16 | 159.7 / 160.8 | 128.0 / 129.0 | 160.8 / 162.8 | 135.2 / 137.2 | 39.7 / 39.5 | 49.6 / 49.2 | 39.5 / 39.0 | 47.0 / 46.3 |
| Gate/up | 256 | E4M3 | 221.2 / 224.3 | 166.9 / 166.2 | 222.2 / 225.3 | 174.1 / 172.0 | 24.0 / 23.6 | 31.8 / 31.9 | 23.8 / 23.5 | 30.4 / 30.8 |
| Down | 1 | FP16 | 17.4 / 19.5 | 19.5 / 19.5 | 19.5 / 19.5 | 19.5 / 19.5 | 108.0 / 96.6 | 96.6 / 96.6 | 96.6 / 96.6 | 96.6 / 96.6 |
| Down | 1 | E4M3 | 18.4 / 18.4 | 18.4 / 18.4 | 20.5 / 20.5 | 20.5 / 20.5 | 101.9 / 101.9 | 101.9 / 101.9 | 91.7 / 91.7 | 91.7 / 91.7 |
| Down | 4 | FP16 | 18.4 / 18.4 | 19.5 / 18.4 | 21.5 / 20.5 | 20.5 / 20.5 | 103.7 / 103.7 | 98.2 / 103.7 | 88.8 / 93.3 | 93.3 / 93.3 |
| Down | 4 | E4M3 | 20.5 / 20.5 | 19.5 / 19.5 | 22.5 / 22.5 | 22.5 / 22.5 | 93.1 / 93.1 | 98.0 / 98.0 | 84.6 / 84.6 | 84.6 / 84.6 |
| Down | 16 | FP16 | 27.6 / 27.6 | 23.6 / 23.6 | 30.7 / 30.7 | 25.6 / 25.6 | 73.5 / 73.5 | 86.3 / 86.3 | 66.2 / 66.2 | 79.4 / 79.4 |
| Down | 16 | E4M3 | 36.9 / 36.9 | 24.6 / 24.6 | 38.9 / 39.9 | 25.6 / 26.6 | 54.7 / 54.7 | 82.1 / 82.1 | 51.8 / 50.5 | 78.8 / 75.8 |
| Down | 64 | FP16 | 43.0 / 43.0 | 37.9 / 36.9 | 43.0 / 44.0 | 38.9 / 38.9 | 58.7 / 58.7 | 66.6 / 68.5 | 58.7 / 57.3 | 64.9 / 64.9 |
| Down | 64 | E4M3 | 51.2 / 52.2 | 38.9 / 38.9 | 52.2 / 52.2 | 42.0 / 42.0 | 48.0 / 47.1 | 63.2 / 63.2 | 47.1 / 47.1 | 58.6 / 58.6 |
| Down | 256 | FP16 | 67.6 / 68.6 | 74.8 / 73.7 | 69.6 / 70.7 | 75.8 / 76.7 | 66.5 / 65.5 | 60.1 / 60.9 | 64.5 / 63.6 | 59.3 / 58.6 |
| Down | 256 | E4M3 | 103.4 / 102.4 | 85.0 / 85.0 | 105.5 / 104.4 | 91.1 / 91.1 | 40.9 / 41.3 | 49.8 / 49.8 | 40.1 / 40.5 | 46.4 / 46.4 |

### Board power and energy efficiency

| Projection | Tokens | Input | Wave 1 W | Wave 2 W | Wave 1 tokens/J | Wave 2 tokens/J | Change in tokens/J |
|---|---|---|---|---|---|---|---|
| Gate/up | 1 | FP16 | 160.5 / 261.2 | 170.6 / 276.6 | 250.2 / 155.1 | 248.9 / 153.9 | -0.5% / -0.7% |
| Gate/up | 1 | E4M3 | 252.1 / 255.1 | 273.9 / 261.9 | 150.9 / 149.8 | 150.2 / 156.4 | -0.5% / +4.4% |
| Gate/up | 4 | FP16 | 245.7 / 255.7 | 257.5 / 268.6 | 591.2 / 561.8 | 604.2 / 565.7 | +2.2% / +0.7% |
| Gate/up | 4 | E4M3 | 251.1 / 252.7 | 268.6 / 258.5 | 540.9 / 532.9 | 547.4 / 565.4 | +1.2% / +6.1% |
| Gate/up | 16 | FP16 | 245.7 / 256.3 | 240.5 / 238.6 | 1,344.2 / 1,261.7 | 1,567.2 / 1,562.2 | +16.6% / +23.8% |
| Gate/up | 16 | E4M3 | 256.4 / 264.1 | 235.9 / 239.6 | 915.9 / 884.7 | 1,590.6 / 1,567.2 | +73.7% / +77.1% |
| Gate/up | 64 | FP16 | 247.5 / 234.4 | 262.5 / 275.0 | 3,273.8 / 3,419.9 | 4,432.9 / 4,195.0 | +35.4% / +22.7% |
| Gate/up | 64 | E4M3 | 231.9 / 251.7 | 271.9 / 276.9 | 1,694.5 / 1,558.8 | 3,693.6 / 3,612.3 | +118.0% / +131.7% |
| Gate/up | 256 | FP16 | 291.7 / 317.3 | 314.4 / 326.2 | 5,524.5 / 5,055.3 | 6,293.2 / 6,104.6 | +13.9% / +20.8% |
| Gate/up | 256 | E4M3 | 318.0 / 315.7 | 314.9 / 316.3 | 3,652.4 / 3,683.6 | 4,917.6 / 4,902.7 | +34.6% / +33.1% |
| Down | 1 | FP16 | 245.2 / 247.7 | 256.8 / 243.9 | 254.3 / 253.6 | 245.9 / 252.6 | -3.3% / -0.4% |
| Down | 1 | E4M3 | 241.0 / 251.9 | 242.5 / 257.2 | 241.1 / 231.1 | 240.1 / 227.0 | -0.4% / -1.8% |
| Down | 4 | FP16 | 247.3 / 249.1 | 254.2 / 246.7 | 935.4 / 922.4 | 946.3 / 958.6 | +1.2% / +3.9% |
| Down | 4 | E4M3 | 245.8 / 247.9 | 245.2 / 245.7 | 859.0 / 845.0 | 907.9 / 913.0 | +5.7% / +8.0% |
| Down | 16 | FP16 | 260.4 / 257.2 | 238.3 / 241.4 | 2,299.6 / 2,310.8 | 3,071.9 / 2,981.6 | +33.6% / +29.0% |
| Down | 16 | E4M3 | 255.6 / 250.1 | 240.1 / 261.3 | 1,764.2 / 1,787.9 | 2,985.5 / 2,742.8 | +69.2% / +53.4% |
| Down | 64 | FP16 | 256.7 / 282.0 | 279.2 / 289.6 | 6,068.7 / 5,430.0 | 6,465.5 / 6,156.9 | +6.5% / +13.4% |
| Down | 64 | E4M3 | 281.4 / 292.4 | 287.3 / 306.4 | 4,541.4 / 4,376.8 | 5,917.7 / 5,531.0 | +30.3% / +26.4% |
| Down | 256 | FP16 | 313.7 / 306.3 | 318.2 / 332.6 | 11,454.8 / 11,617.5 | 10,791.4 / 10,339.5 | -5.8% / -11.0% |
| Down | 256 | E4M3 | 309.5 / 322.5 | 329.9 / 327.1 | 8,190.8 / 7,796.0 | 9,283.7 / 9,360.2 | +13.3% / +20.1% |

## Routed projections

### Latency and effective bandwidth

| Projection | Tokens | Input | Wave 1 warm µs | Wave 2 warm µs | Wave 1 cold µs | Wave 2 cold µs | Wave 1 warm GB/s | Wave 2 warm GB/s | Wave 1 cold GB/s | Wave 2 cold GB/s |
|---|---|---|---|---|---|---|---|---|---|---|
| Gate/up | 1 | FP16 | 121.9 / 115.7 | 101.4 / 97.3 | 122.9 / 116.7 | 104.4 / 98.3 | 244.8 / 257.8 | 294.2 / 306.6 | 242.8 / 255.5 | 285.6 / 303.4 |
| Gate/up | 1 | E4M3 | 131.1 / 132.1 | 102.4 / 103.4 | 132.1 / 132.1 | 105.5 / 106.5 | 227.5 / 225.8 | 291.3 / 288.4 | 225.8 / 225.8 | 282.8 / 280.1 |
| Gate/up | 1 | Two-term | — | 103.4 / 103.4 | — | 105.5 / 105.5 | — | 288.4 / 288.4 | — | 282.8 / 282.8 |
| Gate/up | 4 | FP16 | 404.5 / 410.7 | 340.0 / 342.0 | 406.5 / 408.6 | 342.0 / 344.1 | 295.0 / 290.5 | 351.0 / 348.9 | 293.5 / 292.0 | 348.9 / 346.8 |
| Gate/up | 4 | E4M3 | 456.7 / 463.9 | 374.8 / 374.8 | 455.7 / 462.8 | 375.8 / 378.9 | 261.2 / 257.2 | 318.3 / 318.3 | 261.8 / 257.8 | 317.5 / 314.9 |
| Gate/up | 4 | Two-term | — | 374.8 / 373.8 | — | 377.9 / 377.9 | — | 318.4 / 319.2 | — | 315.8 / 315.8 |
| Gate/up | 8 | FP16 | 414.7 / 415.7 | 345.1 / 345.1 | 415.7 / 413.7 | 346.1 / 346.1 | 287.9 / 287.2 | 346.0 / 346.0 | 287.2 / 288.7 | 345.0 / 345.0 |
| Gate/up | 8 | E4M3 | 463.9 / 469.0 | 378.9 / 379.9 | 463.9 / 468.0 | 379.9 / 379.9 | 257.4 / 254.6 | 315.1 / 314.2 | 257.4 / 255.1 | 314.2 / 314.2 |
| Gate/up | 8 | Two-term | — | 378.9 / 378.9 | — | 382.0 / 382.0 | — | 315.2 / 315.2 | — | 312.6 / 312.6 |
| Gate/up | 16 | FP16 | 423.9 / 421.9 | 347.1 / 346.1 | 425.0 / 422.9 | 349.2 / 349.2 | 282.1 / 283.5 | 344.6 / 345.6 | 281.5 / 282.8 | 342.5 / 342.5 |
| Gate/up | 16 | E4M3 | 479.2 / 483.3 | 379.9 / 377.9 | 478.2 / 483.3 | 380.9 / 379.9 | 249.5 / 247.3 | 314.7 / 316.4 | 250.0 / 247.3 | 313.8 / 314.7 |
| Gate/up | 16 | Two-term | — | 380.9 / 383.0 | — | 384.0 / 384.0 | — | 314.0 / 312.3 | — | 311.5 / 311.5 |
| Gate/up | 64 | FP16 | 930.8 / 929.8 | 451.6 / 449.5 | 933.9 / 938.0 | 451.6 / 450.6 | 129.8 / 129.9 | 267.5 / 268.7 | 129.3 / 128.8 | 267.5 / 268.1 |
| Gate/up | 64 | E4M3 | 1,255.4 / 1,266.7 | 426.0 / 427.0 | 1,297.4 / 1,296.4 | 428.0 / 430.1 | 96.0 / 95.2 | 282.9 / 282.3 | 92.9 / 93.0 | 281.6 / 280.2 |
| Gate/up | 64 | Two-term | — | 1,508.4 / 1,526.8 | — | 1,553.4 / 1,550.3 | — | 80.1 / 79.1 | — | 77.8 / 77.9 |
| Down | 1 | FP16 | 61.4 / 61.4 | 57.3 / 56.3 | 62.5 / 62.5 | 59.4 / 59.4 | 244.8 / 244.8 | 262.3 / 267.0 | 240.8 / 240.8 | 253.2 / 253.2 |
| Down | 1 | E4M3 | 69.6 / 70.7 | 59.4 / 59.4 | 70.7 / 71.7 | 62.2 / 62.5 | 215.9 / 212.7 | 253.1 / 253.1 | 212.7 / 209.7 | 241.6 / 240.6 |
| Down | 1 | Two-term | — | 60.4 / 60.4 | — | 63.5 / 63.5 | — | 248.9 / 248.9 | — | 236.9 / 236.9 |
| Down | 4 | FP16 | 199.7 / 200.7 | 195.8 / 197.6 | 200.7 / 200.7 | 197.6 / 198.7 | 301.3 / 299.7 | 307.2 / 304.4 | 299.7 / 299.7 | 304.4 / 302.8 |
| Down | 4 | E4M3 | 237.6 / 235.5 | 207.9 / 209.0 | 235.5 / 236.5 | 213.0 / 214.0 | 253.1 / 255.3 | 289.2 / 287.7 | 255.3 / 254.2 | 282.3 / 280.9 |
| Down | 4 | Two-term | — | 212.0 / 210.9 | — | 216.1 / 214.0 | — | 283.8 / 285.2 | — | 278.4 / 281.1 |
| Down | 8 | FP16 | 205.8 / 207.9 | 198.7 / 197.6 | 206.8 / 208.9 | 201.7 / 201.7 | 293.9 / 291.0 | 304.5 / 306.0 | 292.4 / 289.5 | 299.8 / 299.8 |
| Down | 8 | E4M3 | 242.7 / 240.6 | 213.0 / 214.0 | 242.7 / 240.6 | 216.1 / 218.1 | 249.0 / 251.1 | 283.7 / 282.3 | 249.0 / 251.1 | 279.6 / 277.0 |
| Down | 8 | Two-term | — | 217.1 / 218.1 | — | 218.1 / 220.2 | — | 278.6 / 277.3 | — | 277.3 / 274.7 |
| Down | 16 | FP16 | 217.1 / 220.2 | 199.7 / 197.7 | 218.1 / 220.2 | 202.8 / 201.7 | 281.6 / 277.7 | 306.2 / 309.3 | 280.3 / 277.7 | 301.5 / 303.1 |
| Down | 16 | E4M3 | 263.2 / 259.1 | 214.0 / 215.0 | 262.1 / 260.1 | 218.1 / 218.1 | 231.8 / 235.5 | 285.1 / 283.7 | 232.7 / 234.6 | 279.7 / 279.7 |
| Down | 16 | Two-term | — | 218.1 / 218.1 | — | 217.1 / 218.1 | — | 280.3 / 280.3 | — | 281.6 / 280.3 |
| Down | 64 | FP16 | 436.2 / 436.2 | 281.6 / 278.5 | 436.2 / 436.2 | 283.6 / 280.6 | 149.2 / 149.2 | 231.1 / 233.6 | 149.2 / 149.2 | 229.4 / 231.9 |
| Down | 64 | E4M3 | 672.8 / 667.6 | 268.3 / 269.3 | 669.7 / 664.6 | 272.4 / 273.4 | 95.9 / 96.7 | 240.6 / 239.7 | 96.4 / 97.1 | 237.0 / 236.1 |
| Down | 64 | Two-term | — | 812.0 / 812.0 | — | 817.2 / 831.5 | — | 80.1 / 80.1 | — | 79.6 / 78.3 |

### Board power and energy efficiency

| Projection | Tokens | Input | Wave 1 W | Wave 2 W | Wave 1 tokens/J | Wave 2 tokens/J | Change in tokens/J |
|---|---|---|---|---|---|---|---|
| Gate/up | 1 | FP16 | 206.9 / 343.1 | 221.2 / 346.0 | 41.2 / 24.8 | 46.7 / 29.6 | +13.3% / +19.3% |
| Gate/up | 1 | E4M3 | 344.5 / 342.5 | 348.0 / 342.9 | 22.1 / 22.1 | 27.9 / 28.0 | +26.1% / +26.6% |
| Gate/up | 1 | Two-term | — | 341.7 / 345.9 | — | 28.2 / 27.5 | — |
| Gate/up | 4 | FP16 | 344.1 / 341.8 | 345.6 / 346.3 | 27.4 / 27.5 | 32.7 / 32.3 | +19.1% / +17.6% |
| Gate/up | 4 | E4M3 | 342.5 / 343.7 | 345.8 / 345.9 | 24.8 / 24.5 | 30.2 / 29.9 | +21.8% / +21.8% |
| Gate/up | 4 | Two-term | — | 345.9 / 348.2 | — | 29.9 / 29.5 | — |
| Gate/up | 8 | FP16 | 340.3 / 342.0 | 345.4 / 346.5 | 54.8 / 54.3 | 64.7 / 64.3 | +18.1% / +18.4% |
| Gate/up | 8 | E4M3 | 343.8 / 342.3 | 345.3 / 346.7 | 48.6 / 48.7 | 59.4 / 59.0 | +22.3% / +21.1% |
| Gate/up | 8 | Two-term | — | 346.1 / 344.9 | — | 58.8 / 58.8 | — |
| Gate/up | 16 | FP16 | 341.9 / 340.2 | 345.7 / 347.3 | 106.7 / 107.1 | 128.2 / 127.4 | +20.1% / +19.0% |
| Gate/up | 16 | E4M3 | 343.0 / 342.9 | 345.7 / 345.7 | 94.4 / 94.3 | 118.2 / 118.0 | +25.2% / +25.1% |
| Gate/up | 16 | Two-term | — | 344.6 / 345.7 | — | 117.2 / 116.7 | — |
| Gate/up | 64 | FP16 | 321.4 / 306.5 | 345.0 / 344.9 | 212.2 / 222.7 | 405.5 / 405.5 | +91.1% / +82.1% |
| Gate/up | 64 | E4M3 | 304.8 / 293.9 | 347.2 / 346.3 | 160.5 / 166.7 | 420.8 / 420.4 | +162.1% / +152.2% |
| Gate/up | 64 | Two-term | — | 344.0 / 346.0 | — | 119.7 / 119.0 | — |
| Down | 1 | FP16 | 341.5 / 341.4 | 342.3 / 341.6 | 47.8 / 47.4 | 53.4 / 52.9 | +11.7% / +11.6% |
| Down | 1 | E4M3 | 340.9 / 343.2 | 348.5 / 346.0 | 42.0 / 41.5 | 49.2 / 49.1 | +17.1% / +18.3% |
| Down | 1 | Two-term | — | 340.5 / 340.9 | — | 49.8 / 49.2 | — |
| Down | 4 | FP16 | 344.3 / 341.5 | 346.4 / 344.6 | 54.9 / 55.1 | 58.6 / 58.5 | +6.8% / +6.0% |
| Down | 4 | E4M3 | 341.6 / 341.4 | 343.9 / 344.9 | 47.6 / 47.3 | 54.9 / 54.6 | +15.3% / +15.5% |
| Down | 4 | Two-term | — | 345.5 / 345.2 | — | 54.0 / 53.8 | — |
| Down | 8 | FP16 | 344.1 / 343.9 | 344.7 / 345.9 | 107.3 / 107.0 | 116.6 / 116.0 | +8.7% / +8.4% |
| Down | 8 | E4M3 | 343.5 / 343.0 | 344.5 / 346.3 | 92.5 / 92.4 | 107.1 / 106.4 | +15.8% / +15.2% |
| Down | 8 | Two-term | — | 344.9 / 341.6 | — | 104.6 / 105.8 | — |
| Down | 16 | FP16 | 340.9 / 342.3 | 347.2 / 346.3 | 205.1 / 204.1 | 228.9 / 229.0 | +11.6% / +12.2% |
| Down | 16 | E4M3 | 343.0 / 334.1 | 346.1 / 342.4 | 172.2 / 176.6 | 211.3 / 213.4 | +22.7% / +20.8% |
| Down | 16 | Two-term | — | 342.0 / 343.6 | — | 208.9 / 207.7 | — |
| Down | 64 | FP16 | 293.0 / 293.0 | 342.9 / 344.3 | 468.0 / 467.0 | 669.6 / 665.9 | +43.1% / +42.6% |
| Down | 64 | E4M3 | 296.3 / 304.5 | 345.4 / 342.9 | 313.5 / 304.3 | 688.0 / 692.5 | +119.5% / +127.6% |
| Down | 64 | Two-term | — | 348.1 / 344.9 | — | 215.6 / 217.6 | — |

## Compiler resources

| Projection | RT | Input | Registers/thread | Static shared B | Dynamic shared B | Stack B | Spill stores / loads B |
|---|---|---|---|---|---|---|---|
| Down | 4 | E4M3 | 128 | 16 | 20480 | 0 | 0 / 0 |
| Down | 4 | FP16 | 128 | 16 | 16384 | 0 | 0 / 0 |
| Down | 2 | E4M3 | 116 | 16 | 18432 | 0 | 0 / 0 |
| Down | 2 | FP16 | 113 | 16 | 18432 | 0 | 0 / 0 |
| Down | 1 | E4M3 | 100 | 16 | 16384 | 0 | 0 / 0 |
| Down | 1 | FP16 | 99 | 16 | 16384 | 0 | 0 / 0 |
| Routed down | 4 | E4M3 | 124 | 16 | 36864 | 0 | 0 / 0 |
| Routed down | 4 | FP16 | 128 | 16 | 32768 | 0 | 0 / 0 |
| Routed down | 2 | E4M3 | 123 | 16 | 34816 | 0 | 0 / 0 |
| Routed down | 2 | FP16 | 125 | 16 | 34816 | 0 | 0 / 0 |
| Routed down | 1 | E4M3 | 127 | 16 | 32768 | 0 | 0 / 0 |
| Routed down | 1 | FP16 | 127 | 16 | 32768 | 0 | 0 / 0 |
| Down | 1 | DUMP | 98 | 0 | 16384 | 0 | 0 / 0 |
| Gate/up | 4 | E4M3 | 159 | 16 | 36864 | 0 | 0 / 0 |
| Gate/up | 4 | FP16 | 158 | 16 | 32768 | 0 | 0 / 0 |
| Gate/up | 2 | E4M3 | 124 | 16 | 34816 | 0 | 0 / 0 |
| Gate/up | 2 | FP16 | 124 | 16 | 34816 | 0 | 0 / 0 |
| Gate/up | 1 | E4M3 | 101 | 16 | 32768 | 0 | 0 / 0 |
| Gate/up | 1 | FP16 | 102 | 16 | 32768 | 0 | 0 / 0 |
| Gate/up | 1 | DUMP | 104 | 0 | 32768 | 0 | 0 / 0 |
