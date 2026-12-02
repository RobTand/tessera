# NVFP4 Wave 7 GB10 prefill checkpoint

Wave 6 split 129 of 647 active expert instances in a live 512-row prefill.
Interleaving weight tiles reduced one captured layer from 1,219.33 to 1,171.46 µs.
Each complete prototype regressed at least one measured case.
The serving kernel at this checkpoint is Wave 6. [Tracking issue](https://github.com/RobTand/tessera/issues/2035)

## Population and inputs

| Item | Recorded value |
|---|---|
| Host and accelerator | `sparklina`, NVIDIA GB10, `sm_121a`, four exclusive Flux GPU shares |
| Baseline commit | `1a389e6c038ad08c587e578e9595bded06866c7a` |
| Baseline CUDA source SHA-256 | `0d9fcbb3ba1bf0acf8692a458ef0df9ad3ebe44b742cd7052402ceb6523c7f62` |
| Container digest | `sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a` |
| Checkpoint | `/mnt/shared/flux-jobs/tessera-nvfp4-vllm-4Q4qCNlO/stock2/lfm-nvfp4` |
| Wave 6 checkpoint file manifest SHA-256 | `3aa07720af110d46287d2e824fe54e3d414d5590620d8aca751c472e1ac7e909` |
| Campaign root | `/mnt/shared/flux-jobs/tessera-nvfp4-wave7-r1` |
| Standalone decode, routed live, Stock live | `f5xaraQVTvf`, `f5xbi2x9rCF`, `f5xdEKawFPD` |

All three diagnostic jobs exited 0. Stock selected FlashInfer CUTLASS W4A4.
The eager vLLM servers used the Wave 6 checkpoint, batch limits and WikiText prompt slices.
Each request returned 128 tokens and reported zero cached prompt tokens.
The diagnostic client used a new cache salt for each capture.
Routing and CUPTI ran on separate passes.
Each trace contains calls from all 22 routed layers. [Wave 6 measurements](2026-12-02-nvfp4-wave6-prefill-gb10.md)

## Routing

An expert instance is one expert in one layer and one scheduler chunk.
A hot instance has more than 96 active routes.
Each extra group issues another logical pass over 6,193,152 bytes of weight codes and scales.
DRAM transactions can differ because the GPU caches weights.

The table counts hot instances among active instances. Each layer contains 32 expert slots.
Route percentiles include all slots. Byte percentiles use layer calls and the nearest-rank rule.

| Prompt × requests | Actual rows | Layer calls | Hot / active | Maximum / p95 routes per expert | Maximum / p95 extra bytes per layer | Total extra bytes |
|---|---:|---:|---:|---:|---:|---:|
| 128 × 1 | 128 | 22 | 15 / 600 | 115 / 63 | 12,386,304 / 6,193,152 | 92,897,280 |
| 128 × 4 | 128 | 22 | 6 / 612 | 121 / 57 | 12,386,304 / 6,193,152 | 37,158,912 |
| 128 × 4 | 385 | 22 | 85 / 661 | 366 / 161 | 49,545,216 / 49,545,216 | 712,212,480 |
| 512 × 4 | 512 | 22 | 129 / 647 | 474 / 207 | 80,510,976 / 74,317,824 | 1,226,244,096 |
| 512 × 4 | 497 | 44 | 256 / 1,302 | 479 / 226 | 86,704,128 / 80,510,976 | 2,489,647,104 |
| 512 × 4 | 498 | 22 | 134 / 664 | 460 / 205 | 80,510,976 / 74,317,824 | 1,189,085,184 |
| 512 × 4 | 51 | 22 | 0 / 532 | 48 / 25 | 0 / 0 | 0 |

Across four 512-token requests, 519 of 3,145 active expert instances split into multiple groups.
They required 792 extra passes over 4,904,976,384 logical weight bytes.
Across four 128-token requests, 91 of 1,273 active instances split, adding 121 passes over 749,371,392 bytes.
The eight NPZ files preserve token-level expert IDs, route weights and any supplied padding mask.
`expert-histograms.tsv` gives all 32 counts for each of the 176 layer calls.

## Live eager CUPTI measurements

Values are mean microseconds per routed layer.
The CPU columns measure elapsed time inside the instrumented MoE call.
GPU kernels execute asynchronously. CPU and GPU times can overlap.

| Request and actual rows | Arm | Quantize x | Worklist | Expand + strides | w13 | Activation quantization | w2 | Separate reduction | GPU total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 × 1, 128 | T2 | 5.21 | 4.06 | — | 514.67 | 10.76 | 262.90 | 3.60 | 801.20 |
| 128 × 1, 128 | Stock | 1.96 | 1.70 | 11.23 | 516.47 | 14.50 | 254.00 | — | 799.86 |
| 512 × 4, 512 | T2 | 12.71 | 8.20 | — | 771.48 | 35.01 | 391.94 | 12.14 | 1,231.47 |
| 512 × 4, 512 | Stock | 4.41 | 7.84 | 24.90 | 632.93 | 54.13 | 314.80 | — | 1,039.02 |

At 512 rows, `w13` and `w2` accounted for 138.55 and 77.14 µs of the difference, respectively.
SwiGLU runs inside routed `w13`. Stock uses an activation kernel between its projections.

| Request and actual rows | Arm | CPU MoE scope (µs) | `aten::empty*` calls | CPU time in those calls (µs) | CPU kernel launch time (µs) |
|---|---|---:|---:|---:|---:|
| 128 × 1, 128 | T2 | 354.65 | 15 | 34.31 | 28.36 |
| 128 × 1, 128 | Stock | 583.22 | 8 | 37.42 | 38.59 |
| 512 × 4, 512 | T2 | 216.49 | 15 | 35.77 | 41.86 |
| 512 × 4, 512 | Stock | 330.11 | 8 | 33.26 | 50.33 |
| 512 × 4, all five chunks | T2 | 184.73 | 15 | 31.98 | 39.66 |
| 512 × 4, all five chunks | Stock | 385.17 | 8 | 37.39 | 50.77 |

The recorded MoE scopes contained zero `cudaMalloc` or `cudaFree` calls.
The allocation timings give no measured TTFT saving for a workspace pool.
The four-request 128-token CUPTI pass contained one 512-row chunk for T2 and 128- and 385-row chunks for Stock.
`live-stages.tsv` lists these populations separately. `p0-stock/stages.json` retains the individual scopes and kernel names.

## Standalone decode

Each latency is the median of 21 cold CUDA graph replays.
Each stage is a separate eight-repetition CUPTI mean in microseconds.
T2 uses two activation terms and `wg=0.015`.

| M | Stock graph | T2 graph | T2 quantize x | Worklist | T2 w13 | Quantize SwiGLU | T2 w2 | Reduce | Stock w13 / w2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 137.2 | 142.1 | 4.0 | — | 85.9 | 3.5 | 45.4 | 1.7 | 123.7 combined |
| 2 | 236.6 | 256.8 | 3.9 | 3.7 | 156.6 | 3.7 | 86.7 | 1.7 | 147.7 / 79.5 |
| 4 | 398.2 | 405.8 | 4.0 | 3.6 | 256.9 | 3.9 | 135.3 | 1.7 | 253.2 / 132.8 |
| 8 | 582.5 | 591.7 | 3.9 | 3.7 | 384.4 | 4.1 | 194.9 | 1.7 | 376.0 / 194.0 |
| 16 | 790.3 | 822.1 | 3.9 | 3.6 | 531.3 | 6.9 | 285.6 | 1.9 | 517.0 / 261.8 |

The profiler combined identical Stock GEMM names at one row.
`decode-stages.tsv` also records Stock quantization, sorting, expansion, stride setup and activation.

## Controlled ablations

Each batch interleaved its own baseline and candidate graphs in seeded order.
Each case used 21 replays per graph and a read-only 128 MiB L2 flush before each replay.
Candidate outputs matched baseline BF16 bits on each sampled input before timing.
Synthetic weights and activations followed the Wave 6 seeds.
Skewed cases replayed real router IDs and weights with those synthetic matrices.

The table shows T2 medians in microseconds at `wg=0.015`.
The last column uses layer 22 from the 512-row capture.
The three selected layers ranked first, middle and last by group count, then maximum routes.

| Batch and Flux job | Variant | Uniform M=4 | Uniform M=16 | Uniform M=512 | Captured M=512 |
|---|---|---:|---:|---:|---:|
| A1 `f5xeyMKWc2s` | Baseline | 410.46 | 834.56 | 1,075.36 | 1,219.33 |
| | `inter128` | 437.09 | 873.44 | 1,072.83 | 1,171.46 |
| | `inter256` | 448.51 | 891.71 | 1,166.21 | 1,248.29 |
| | `wide64` | 430.21 | 855.33 | 1,119.20 | 1,206.43 |
| A2 `f5xgR4FEiqM` | Baseline | 407.58 | 825.28 | 1,080.13 | 1,217.34 |
| | `bn32g16` | 404.48 | 824.29 | 1,369.92 | 1,441.98 |
| | `bn32g8` | 407.55 | 825.34 | 1,448.64 | 1,502.24 |
| | `bn32n2` | 412.96 | 837.63 | 1,488.67 | 1,560.38 |
| | `early` | 418.62 | 826.18 | 1,076.22 | 1,216.29 |
| A3 `f5xhRp8bqEo` | Baseline | — | — | 1,073.95 | 1,214.46 |
| | `full` | — | — | 2,318.14 | 2,400.03 |
| | `hybrid` | — | — | 1,085.44 | 2,042.69 |
| A4 `f5xi1W5KHA7` | Baseline | 408.48 | 819.20 | 1,073.15 | 1,218.72 |
| | `bulk` | 387.07 | 812.86 | 1,206.27 | 1,324.03 |
| | `mixed` | 405.82 | 820.22 | 1,203.23 | 1,333.25 |
| | `stag` | 418.62 | 808.77 | 1,074.18 | 1,213.47 |
| | `thresh` | 405.92 | 816.96 | 1,081.34 | 1,222.50 |
| A5 `f5xk2cL6thm` | Baseline | 409.60 | 838.46 | 1,078.30 | 1,217.66 |
| | `cg12` | 506.11 | 1,122.34 | 1,411.87 | 1,426.53 |
| | `cg8` | 452.42 | 1,081.73 | 1,394.69 | 1,443.65 |
| | `cgd4` | 436.48 | 863.01 | 1,345.50 | 1,494.21 |
| | `cgd8short` | 405.50 | 827.62 | 1,331.30 | 1,493.98 |

- A1 interleaved output tiles across partitions of the same expert. It saved 13.09, 47.87 and 53.21 µs on the three captured 512-row layers. Larger decode blocks regressed. Increasing capacity to 128 routes also slowed uniform prefill.
- A2 reduced tile width to 32 columns or enabled grouped projection early. The narrower tiles slowed 512-row prefill. Early dispatch slowed four-row decode.
- A3 kept each expert weight tile in shared memory across all its routes. Loading each tile once slowed both the full and hot-expert variants.
- A4 prefetched the next eight output columns during decode. Its independent grouped bulk prefetch slowed prefill. Midpoint comparisons saved 25.63 µs at uniform `wg=1.0` and cost 8.19 µs at `wg=0.015`, both at 512 rows.
- A5 staged weights with `cp.async.cg`. All four variants slowed uniform and skewed 512-row prefill. The initial screen, `f5xj6pit8XH`, excluded all four candidates for an unused-helper compiler warning. The timed batch removed that helper.

All five timed jobs exited 0. Each of the 17 timed variants had zero compiler warnings.
Raw `ptxas` reported zero stack-frame, spill-store and spill-load bytes for every compiled entry.
SASS contained zero `LDL` and `STL` instructions across 66 kernels per variant, or 68 for A3.
`ablation-compiler.tsv` lists each source digest and binary count.
`compile-*.log` contains assembler output. `extensions/` retains the binaries for disassembly.
The benchmark retained SASS instruction counts. A final raw SASS dump remains part of verification.
`ablation-timings.tsv` contains all 376 medians, including controls. Each batch's `results.json` contains the raw samples.

## Resumption

Flux job `f5xmM23L2cw` exited 18 before A6 compilation or timing.
The loaded driver reported `595.99.02`. The installed NVML library reported `595.112.07`.
The fleet coordinator paused GPU submissions. A6 and A7 have source files only for their candidates.
At 14:38 UTC, the loaded module and installed library on `sparklina` both reported `595.112.07`.
Fleet telemetry showed `OPEN`. GPU execution on this driver still needs a fresh receipt.

After fleet clearance, verify the campaign files with `sha256sum -c SHA256SUMS` from the campaign root.
Use `./stage-resume` to copy the isolation test into a fresh directory with its own compiler cache.
From that directory, use `./run resume-isolate 10m` after clearance for `sparklina`.
The test separates A1 prefill scheduling, A4 decode lookahead and their combination.
It includes Wave 6, both term counts, both weight scales, uniform routing and captured routing.
Repeat Wave 6 and Stock on the recovered host and driver before comparing performance.
The launcher pins `sparklina`. A host change requires a new pin and a matching host check in the copied launcher.

Validation still requires independent FP64 boundary, padding, counter, graph and multistream checks.
Run the matched live HTTP, WikiText KL and energy measurements on the final source.
Final TTFT, watts, tokens per joule, KL, strict-CUDA and BuildBuddy verdicts are pending.

| Receipt | SHA-256 |
|---|---|
| `baseline.tgz` | `d6875a13ffa4613135c698fe3e7698d17e73c5a3573846a8e0591a00204cad60` |
| `p0-stock/routing.json` | `2c81966e7e730786b07415585feebbba576607991cb9ae7390bdf143f2635c36` |
| `p0-stock/stages.json` | `d8258846717221d08c47c49459c1c25600e5b07ea8c931ae42dcfab8c7638c4e` |
| `p0-decode/decode.json` | `65697bdb28ccc9557405fad4f6ebee6341eab7e7f4427fdfe7588bc11e76b867` |
