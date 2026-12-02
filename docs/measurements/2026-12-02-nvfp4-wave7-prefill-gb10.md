# NVFP4 Wave 7 prefill on GB10

Wave 6 remains the serving kernel. The 512-token TTFT gap remains open. [Tessera issue 2035](https://github.com/RobTand/tessera/issues/2035)
At one and four requests, the final Wave 6 serve took 48.12 and 136.02 ms. Stock W4A4 took 41.16 and 118.25 ms.
Wave 7 improved captured prefill on layers 21 and 22. The earlier matched Wave 6 serve delivered more tokens per joule in every batch.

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
The benchmark retained SASS instruction counts. The production binary audit below also retained the raw disassembly.
`ablation-timings.tsv` contains all 376 medians, including controls. Each batch's `results.json` contains the raw samples.

## Resumption

Flux job `f5xmM23L2cw` exited 18 before A6 compilation or timing.
The loaded driver reported `595.99.02`. The installed NVML library reported `595.112.07`.
The fleet coordinator paused GPU submissions. A6 and A7 have source files only for their candidates.
At 14:38 UTC, the loaded module and installed library on `sparklina` both reported `595.112.07`.
Fleet telemetry showed `OPEN`. Subsequent jobs recorded the loaded driver and device before execution.
The isolation test ran on `sparklina` with a fresh compiler cache. It measured A1, A4 and their combination against Wave 6.
The jobs below cover standalone timing, strict CUDA checks, live HTTP serving, KL scoring and CPU verification.

| Receipt | SHA-256 |
|---|---|
| `baseline.tgz` | `d6875a13ffa4613135c698fe3e7698d17e73c5a3573846a8e0591a00204cad60` |
| `p0-stock/routing.json` | `2c81966e7e730786b07415585feebbba576607991cb9ae7390bdf143f2635c36` |
| `p0-stock/stages.json` | `d8258846717221d08c47c49459c1c25600e5b07ea8c931ae42dcfab8c7638c4e` |
| `p0-decode/decode.json` | `65697bdb28ccc9557405fad4f6ebee6341eab7e7f4427fdfe7588bc11e76b867` |

## Measurements after the driver update

Wave 6 remains in production. The candidate improved standalone timings on captured 512-row layers 21 and 22 across all four settings.
The single-batch serving results showed no repeatable energy advantage. The served decode outputs also differed, for reasons the measurements could not establish.

The resume directory is `/mnt/shared/flux-jobs/tessera-nvfp4-wave7-r1/resumed-eTSi0FvT`.
All 416 entries in the original checkpoint manifest passed SHA-256 verification before staging.
The isolation job used the original Wave 6 checkout. The retained-kernel correctness and live runs used `b063c54aa6c3c6d7204080e2f29c76257daa26a6`, based on `6aebb38a2538baa8c3481273eba4a6a7878edcff`.
The Wave 6 CUDA source in both checkouts had SHA-256 `0d9fcbb3ba1bf0acf8692a458ef0df9ad3ebe44b742cd7052402ceb6523c7f62`.
Each allocated GPU job queried its device and required NVIDIA GB10 driver `595.112.07`.
Timed jobs held all four GPU shares. Shared correctness jobs held one share and ran two pytest workers.
The 64 GiB serving jobs drained the selected host's efficiency-core instance before admission.

The isolation job measured 64 combinations of routing, term count and weight scale.
Each of the four binaries had 66 entries, zero warnings, zero stack and spill bytes, and zero SASS `LDL` or `STL` instructions.
Each variant used the same matrices and matched Wave 6 BF16 output bits before timing.
The harness interleaved 21 graph replays per variant and flushed 128 MiB before each replay.
Against the Wave 6 median in each 21-replay run, the variants gave these counts.

| Variant | Faster | Equal | Slower |
|---|---:|---:|---:|
| A1 prefill alone | 32 | 6 | 26 |
| A4 decode alone | 41 | 1 | 22 |
| A1 + A4 | 48 | 1 | 15 |
| `look` (one-row or two-term lookahead) | 34 | 4 | 26 |
| `single` (one-row lookahead) | 32 | 1 | 31 |

With A1 + A4, both weight scales were slower at uniform `M=32, T=1`. All 12 captured 512-row medians improved.

A second job tested adjacent pairs of groups within an expert.
It restricted bulk decode lookahead to the direct one-row specialization and the two-term kernel.
The candidate is `qualified-candidates/pair.cu`. The staged `verify.git` stores its full checkout at `028a58f5d36be7de1badc9b52ca35a035d284525`.
A separate confirmation used 101 replays per case, private CUDA graphs and two independently compiled copies of Wave 6.
After timing, each graph's final output matched the Wave 6 BF16 bits.
Across all 64 cases, the absolute difference between the two Wave 6 medians was 0.98 µs at the median, 3.74 µs at p90 and 4.32 µs at maximum.
These values use the raw replay medians and linear percentiles. The ranges below use differences between the published hundredth-microsecond medians.

Six uniform and four captured 128-row cases were slower in both the screen and confirmation.
In confirmation they exceeded the slower control by 0.36 to 2.05 µs, all below the 3.74 µs p90 gap.
At 512 captured rows, candidate gains against the faster control ranged from 8.10 to 39.72 µs on layer 21 and 16.48 to 28.83 µs on layer 22.
Both layers cleared the largest control gap at both term counts and scales. Layer 4 saved 2.72 to 7.39 µs. Three of its four settings cleared that gap.

For each case, a two-sided exact sign test compared the candidate with each control on the same 101 shuffled replay rounds.
The test omitted tied rounds and applied Holm correction across all 128 comparisons at a familywise level of 0.05.
Against both controls, 25 cases were faster, one was slower and 38 had no common significant direction.
The slower case was uniform `M=512, T=1, wg=1`. Its 2.05 µs excess was detectable within the run but smaller than the p90 control gap.
The faster cases included all eight settings on captured layers 21 and 22, three on captured 512-row layer 4, and some smaller shapes.

Each cell counts faster / equal / slower medians against the first Wave 6 control in the same run.
Each row covers ten uniform row counts and six captured layers across the two prompt sizes.

| Terms | Weight scale | A1 + A4 (21 replays) | Paired groups (21 replays) | Paired groups (101 replays) |
|---:|---:|---:|---:|---:|
| 1 | 1.0 | 12 / 1 / 3 | 10 / 0 / 6 | 5 / 2 / 9 |
| 1 | 0.015 | 10 / 0 / 6 | 8 / 0 / 8 | 11 / 0 / 5 |
| 2 | 1.0 | 14 / 0 / 2 | 12 / 1 / 3 | 13 / 0 / 3 |
| 2 | 0.015 | 12 / 0 / 4 | 13 / 0 / 3 | 11 / 1 / 4 |

The three `timings.tsv` files under `resume-isolate`, `qualified-candidates` and `confirm-private` contain every median.
Each corresponding `results.json` contains the raw samples, expert counts and captured layer names.

### Standalone routed layer

Values are median cold CUDA graph latency in microseconds. The Tessera columns use two terms and a weight scale of 0.015.
Wave 6, A1, A4 and A1 + A4 share a run on `sparklina`. Both repeat controls and paired groups share a run on `sparky`.
Stock ran separately on `sparklina` with FlashInfer CUTLASS. It quantized its own synthetic weights at global scale 1.0.
Each routed comparison used the same weights, activations and routing within its run.

| Rows | Routing | Wave 6 | A1 prefill | A4 decode | A1 + A4 | Wave 6 repeat | Duplicate Wave 6 | Paired groups | Stock |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | uniform | 137.18 | 137.22 | 129.02 | 129.02 | 141.12 | 141.09 | 130.05 | 133.1 |
| 2 | uniform | 245.76 | 246.56 | 228.32 | 227.42 | 249.06 | 249.89 | 230.40 | 229.4 |
| 4 | uniform | 387.23 | 387.26 | 370.46 | 370.75 | 394.46 | 394.34 | 372.58 | 375.8 |
| 8 | uniform | 560.00 | 561.18 | 550.14 | 547.84 | 570.53 | 574.85 | 559.14 | 545.8 |
| 16 | uniform | 789.54 | 796.70 | 781.31 | 781.34 | 802.85 | 801.79 | 791.01 | 745.5 |
| 32 | uniform | 836.64 | 837.57 | 836.64 | 837.47 | 863.07 | 863.87 | 864.26 | 821.2 |
| 64 | uniform | 842.53 | 843.55 | 846.27 | 843.78 | 868.13 | 868.35 | 868.35 | 839.7 |
| 128 | uniform | 854.82 | 852.03 | 852.74 | 853.98 | 878.59 | 878.62 | 880.29 | 866.3 |
| 256 | uniform | 890.98 | 891.17 | 891.71 | 890.66 | 907.30 | 908.29 | 907.26 | 915.5 |
| 512 | uniform | 1,043.46 | 1,043.46 | 1,045.73 | 1,041.41 | 1,052.67 | 1,056.77 | 1,050.66 | 1,059.6 |
| 128 | Captured layer 10 | 595.74 | 596.96 | 595.97 | 599.01 | 610.30 | 610.18 | 610.30 | n/a |
| 128 | Captured layer 18 | 768.35 | 763.90 | 769.89 | 762.88 | 789.50 | 788.48 | 781.31 | n/a |
| 128 | Captured layer 4 | 850.69 | 851.68 | 850.72 | 852.00 | 875.52 | 875.30 | 875.97 | n/a |
| 512 | Captured layer 4 | 1,111.84 | 1,104.90 | 1,110.21 | 1,103.65 | 1,124.13 | 1,125.38 | 1,118.02 | n/a |
| 512 | Captured layer 22 | 1,175.55 | 1,138.69 | 1,173.50 | 1,139.52 | 1,187.84 | 1,190.69 | 1,159.01 | n/a |
| 512 | Captured layer 21 | 1,251.33 | 1,212.32 | 1,251.17 | 1,212.22 | 1,266.50 | 1,269.54 | 1,226.78 | n/a |

Four follow-up variants passed the sampled BF16 parity check in all 64 cases.
The A6 four-tile lookahead and unit-scale variants each increased 25 medians.
Adding unit-scale quantization to paired groups increased 22 medians.
The A7 resident-weight variant increased 40 medians.
On captured layer 21 at 512 rows, two terms and scale 0.015, A7 took 1,676.10 µs. Its Wave 6 control took 1,281.02 µs.

### Correctness and production binaries

The tests used two xdist workers with work stealing and strict CUDA checks on one GB10 on `sparky`.
The controller and both workers agreed on the tracked source at entry and exit.
Both candidate test runs issued one pytest cache warning because the checkout was read-only.
The retained-kernel run used a writable scratch cache.

| Source | Flux job | Passed | CUDA-allocating tests | Skipped | Uncollected | Skip reasons | Surface SHA-256 |
|---|---|---:|---:|---:|---:|---|---|
| Paired groups, kernel and reference | `f5yXJ7X1wsu` | 240 | 189 | 0 | 0 | `{}` | `d877394cb544a2738795bfc0d6af8f599390642854b0f10e1f18e3e32f2ae5bf` |
| Paired groups, exporter and routes | `f5yXBabmWNB` | 93 | 22 | 0 | 0 | `{}` | `86982583069286f42bced6ed3b00ade0df1121039376ced5fb6b510ab44935a1` |
| Wave 6, all nine modules | `f5yYUg1bc63` | 333 | 211 | 0 | 0 | `{}` | `4fe60960a0d98ead9d1267ded31f8d958df80d1ade354d5d311671f5d80ce8a6` |

The kernel tests covered FP64 midpoint ties, subnormals, padding, graph capture and replay, invalid inputs, counter updates and the CUDA grid limit.
For the LFM shape at 64 and 128 rows, the one-term dispatch test observed BK=256 grouped projection, vector quantization and inverse reduction.
Independent streams ran one unpadded row at one term and 257 rows with 220 active rows at two terms.
Both outputs matched the reference bit for bit on 66,048 BF16 elements per source.
The active-token and token-term counters crossed the unsigned 32-bit boundary and retained the expected 64-bit values.
This work added no repository tests.

The production loader compiled each source with its normal flags and verbose assembler output.
The audit ran `cuobjdump --dump-sass` on the loaded binary. Each binary had 66 assembler entries and 66 disassembled entries.
Every entry used zero stack bytes, spill-store bytes and spill-load bytes. Both dumps contained zero `LDL` and zero `STL` instructions. Compilation emitted zero warnings.

| Binary and representation | Loaded .so SHA-256 | Raw SASS SHA-256 before gzip | Raw ptxas log SHA-256 |
|---|---|---|---|
| Wave 6 | `ecb51467e77adb77ae8d29e1322a9ada10860aede7cdb6f1ad58842505671552` | `eb670d005f57dc3f14def06b9ea5cecad8a31e50e0d431d7211179966d161e38` | `831605231b3b49ddf56e1942bc6e457ec88eff54cd80ded17397a169a3ebce15` |
| Paired groups | `80eabb6490a456a64f3e8244cfb26d4eb2a5e6e59f6cbd19d07836f02ec18975` | `369d11aecd1cb512772e9027805bb3e34abb5f32ef864c9f290f0d13828f9483` | `2c41c009f9108d72ab68d903485dc6dc49d5bbb54100c68e3d59b4709a4dd021` |

### BuildBuddy CPU checks

The campaign's `bazel-final` job ran all 12 selected targets on amd64. Its logs recorded 166 passes and 11 skips with `torch 2.11.0+cpu`, and zero uncollected modules.
Nine skips said `needs a CUDA device`. Two said `the route prepares wires with CUDA packers`.
The revised report has a separate uncached run of the same targets, including `test_audit_doc_claims` and `test_issue_refs`. [Revised report test results](https://app.buildbuddy.io/invocation/ad0dfb36-1d3c-47ff-91b0-4543bcc3ba50)

### Live graph serving

All live serves ran LFM2.5-8B-A1B in the same vLLM image on one NVIDIA GB10, `sparklina`, with driver `595.112.07`. Stock selected the `FLASHINFER_CUTLASS` MoE backend.
All servers logged CUDA graph capture sizes of 1, 2, 4 and 8. The standalone harness also captured 128- and 512-row graphs.
Each student checked the same 23 safetensors files, totaling 5,794,624,752 bytes, plus the configuration and tensor index.
The manifest SHA-256 was `3aa07720af110d46287d2e824fe54e3d414d5590620d8aca751c472e1ac7e909`.
The BF16 teacher and all students used the same eight 512-token WikiText chunks and tokenizer.
At each of 256 one-row decode positions, the KL tool compared the token IDs in both the teacher and student top-20 lists. It grouped the remaining probability into one bucket.
The resulting KL values are lower bounds. The support can differ between students.

| Student | Scored positions | Mean KL lower bound vs BF16 (nats/position) | Top-1 agreement |
|---|---:|---:|---:|
| Wave 6 T2 | 256 | 0.079714 | 79.30% |
| Wave 7 T2 decode | 256 | 0.082835 | 80.08% |
| Stock W4A4 | 256 | 0.209933 | 73.83% |

The two Wave 6 dumps matched at all 256 positions. The candidate differed from Wave 6 at 236 of 256 positions.
A mismatch means any difference in the 20 stored token IDs or log probabilities at that position.
The two BF16 teacher dumps differed at 135 of 256 positions. Their first positions matched in every chunk. Six chunks later diverged and two matched throughout.

Per layer, the KL counters recorded `8 × (513 + 32 × 1 + 31 × 17) = 8,576` active rows.
For each chunk, the request logs show 513 uncached warmup tokens, 32 scored one-row requests and 31 unscored 17-row priming requests.
With 32 experts, top-k 4 and T2 capacity 8, BK=256 pairing requires at least 128 routes, or 32 rows.
The scored and priming requests fall below that threshold. On those paths the candidate adds only L2 prefetch. The larger warmups were unscored.

Served KL increased from 0.079714 to 0.082835 nats per position, cause not identified.
Kernel attribution needs a repeat serve or a side-by-side MoE parity check that includes scored forwards of at least 32 rows.
The dumps, request logs and dispatch source are in the resume directory under the corresponding live arms and `qualified-candidates/pair.cu`.

The HTTP client used separate WikiText slices for warmup and measurement. Every measured response reported zero cached prompt tokens and returned 128 tokens.

TTFT is the mean time to the first streamed token. Throughput counts all output tokens in the batch.
For each measured batch, the client sampled NVML device power before and after the batch and approximately every 100 ms during it. It integrated those samples from the earliest request start to the last response end. Mean watts and output tokens per joule use this device energy.
The GB10 reference power envelope is about 140 W. Each cell contains one measured batch.

| Prompt + output | Concurrent requests | Student | TTFT (ms) | Output tok/s | Mean W | Output tok/J |
|---|---:|---|---:|---:|---:|---:|
| 128+128 | 1 | Wave 6 T2 (earlier) | 33.40 | 89.55 | 24.52 | 3.653 |
| 128+128 | 1 | Wave 6 T2 (final) | 32.29 | 88.19 | 25.56 | 3.451 |
| 128+128 | 1 | Wave 7 paired groups T2 | 33.74 | 89.44 | 25.20 | 3.549 |
| 128+128 | 1 | Stock W4A4 | 32.91 | 90.76 | 23.58 | 3.849 |
| 128+128 | 4 | Wave 6 T2 (earlier) | 60.04 | 267.95 | 25.60 | 10.465 |
| 128+128 | 4 | Wave 6 T2 (final) | 57.01 | 259.92 | 26.44 | 9.830 |
| 128+128 | 4 | Wave 7 paired groups T2 | 62.13 | 271.46 | 26.25 | 10.342 |
| 128+128 | 4 | Stock W4A4 | 60.44 | 277.80 | 22.94 | 12.112 |
| 512+128 | 1 | Wave 6 T2 (earlier) | 47.05 | 88.35 | 25.19 | 3.507 |
| 512+128 | 1 | Wave 6 T2 (final) | 48.12 | 86.61 | 26.65 | 3.250 |
| 512+128 | 1 | Wave 7 paired groups T2 | 47.34 | 88.84 | 25.77 | 3.447 |
| 512+128 | 1 | Stock W4A4 | 41.16 | 89.93 | 24.21 | 3.714 |
| 512+128 | 4 | Wave 6 T2 (earlier) | 132.92 | 254.77 | 27.26 | 9.346 |
| 512+128 | 4 | Wave 6 T2 (final) | 136.02 | 248.78 | 28.24 | 8.809 |
| 512+128 | 4 | Wave 7 paired groups T2 | 132.49 | 255.92 | 27.90 | 9.174 |
| 512+128 | 4 | Stock W4A4 | 118.25 | 259.95 | 24.27 | 10.711 |

Both Wave 6 serves used the same host, driver, image, weights, source checkout and allocation (cores 5–8 and GPU shares 0–3).
The earlier serve, `live-w6-t2-v2`, wrote every measurement before its verifier opened an obsolete counter filename.
The `counter-recheck` job read the recorded counters and verified all 22 routed layers.

The candidate beat the final Wave 6 serve on output tok/J in every batch. The earlier Wave 6 serve beat the candidate in all four.
At 128+128 with one request, the earlier serve also delivered 89.55 tok/s against the candidate's 89.44. Stock led all four batches on tok/J.
At one and four 128+128 requests, the candidate exceeded the slower Wave 6 TTFT by 0.34 and 2.09 ms.
The two Wave 6 serves differed by 1.11 and 3.03 ms. The candidate's excess falls within this observed serve-to-serve variation, with only one batch per cell.

In both Tessera arms, each of 22 routed layers recorded 8,576 active tokens and 17,152 token-terms during KL scoring, including warmup and priming.
Across the HTTP runs, including warmup, each layer recorded 8,940 active tokens and 17,880 token-terms.
The reduction kernel counts active rows and multiplies that count by its term argument. Zero active rows fell back to one term in these passes.

Both live Tessera builds had 66 entries, zero compiler warnings, zero stack and spill bytes, and zero SASS `LDL` and `STL` instructions.
The binary SHA-256 was the same before and after serving. The `disassembly/` directory contains the raw dumps.

| Live build | Loaded binary SHA-256 | Raw SASS SHA-256 | Raw ptxas log SHA-256 |
|---|---|---|---|
| Wave 6 | `16699ea98653314052800e4b43a503345cbf25a59c51a995d207d2f6c9116ce8` | `6573d26758576d2c775805393dc5baec01c0841024140aec4d16288bf0466a46` | `418937c9841a9260db1f0a1845405310bf9e12d9b0038216b30b9e92ca5eaf57` |
| Paired groups | `4efd8e759e0f4eb25a70abdf7709eb16f4bd20d0f2f07db2096d7f8f466bf5bf` | `03ac38ba44afe3f07dfc7b31088717ae1a051097a6fa1d513b8ef5e24cd414f7` | `5f7ede182c1663ee25b74f9f40e3114770f9e3a8a8d4073908d5860c9f677948` |

### Measurement receipts

Paths in the table start at the resume directory. Each job directory contains its logs, native Flux status and event log.
The index records the SHA-256 of each job manifest. Each manifest covers the individual artifacts, including the HTTP timings and power samples.
The campaign stored its last CPU verification in `bazel-final/`. The revised report links its own BuildBuddy run above.

| Artifact | SHA-256 |
|---|---|
| `resume-isolate/results.json` | `fe6beb938cb0f00b289386cd4ac6e6fb38e72c8baa49adbf57cd43e71f7ecca3` |
| `qualified-candidates/results.json` | `86cbca11a9bffa7883e5a89b0bb6339e5b533b47de2d491f408c5f944dea01d9` |
| `confirm-private/results.json` | `5832b585a309d68336d66b134b672597b0af5a2fbb4e80abfcd6194f9d848739` |
| `alternatives/results.json` | `c31653c64b83f2f09f8e768ecf9d01b1a12dcca031eb22442a47bb6b2695bc2c` |
| `stock-standalone/results.json` | `8ed976acc83a9dc12561bf135b6cab146315d0b6d1b3681df2d71f23245c3d09` |
| `live-teacher-v2/decode.json.npz` | `caaa3b96ddc8b4849abf6d148c849c03ccc6492fa6e3d601b8bb02b8e0eb2771` |
| `live-stock/decode.json.npz` | `fa0f528810c46e782c8ad9f0ff3d818afbeb8d520970426e98d5e1d067b0d26e` |
| `live-w6-final/decode.json.npz` | `7796784cd34b98ab9012151cde93d3ef7e16b8368939437cccc07d960c3561a8` |
| `live-w7-final/decode.json.npz` | `3e0e9b7956ca443387c00a3c23e78e8648b6223a6c52b282ba6624d59ccd843b` |
| `score/live-stock-kl.json` | `46b6592b575d398255134d5dbb9d32cfd7303848856fab041a38345da62a4c20` |
| `score/live-w6-final-kl.json` | `c150545156da11422ef1ae0585838f23a09906cd723110e30d52b14dc424f3ba` |
| `score/live-w7-final-kl.json` | `b68339a21e740e236721160909ab08dcc0190cda79d6e0051a71a5d08b1e3a2c` |
| `protocol.sha256` | `a6d9fe52e96ea5a25b2b6445bd40f502170a52881ac90970b70523125a07d457` |
| `job-index-before-final-bazel.tsv` | `5db2493369a793228ea08368a43446123dbd144f6dee58f18da0e2d2c10ff952` |

The following runs belong to the resumed campaign. The first teacher run exceeded the HTTP cache salt limit after it wrote its KL dump.
A helper named `concurrent.py` shadowed the Python standard library in the first Wave 6 serve and the first candidate correctness job.
The second Wave 6 serve wrote all measurements, then its verifier read an obsolete counter filename. The CPU recheck verified its recorded counters.
The candidate serve stopped before it repeated that verifier error. Both final serves used the corrected counter path.
The initial confirmation job was cancelled before allocation. The replacement used private CUDA graph pools.

| Run | Flux job | Host | Exit |
|---|---|---|---:|
| alternatives | `f5yZgtvLZGs` | sparklina | 0 |
| bazel | `f5yc3bkVaPH` | dl380g10 | 0 |
| bazel-final | `f5zC8haGrGF` | dl380g10 | 0 |
| confirm | `f5yXZhwup4w` | (unallocated) | 125 |
| confirm-private | `f5yXnKFXYaT` | sparky | 0 |
| counter-recheck | `f5yep3tdP83` | dl380g10 | 0 |
| live-stock | `f5yeeBXUetf` | sparklina | 0 |
| live-teacher | `f5yV4HGBqzP` | sparklina | 1 |
| live-teacher-v2 | `f5ygbTW3wqh` | sparklina | 0 |
| live-w6-final | `f5ymQ9PFe7Z` | sparklina | 0 |
| live-w6-t2 | `f5yWrJMPDrf` | sparklina | 1 |
| live-w6-t2-v2 | `f5ycdxha8Lo` | sparklina | 1 |
| live-w7-final | `f5yucxYvazT` | sparklina | 0 |
| live-w7-t2 | `f5yeR1Grt8f` | sparklina | 143 |
| qualified-candidates | `f5yVwhCRJMd` | sparky | 0 |
| resume-isolate | `f5yTR4XVEgw` | sparklina | 0 |
| score | `f5zBhucDSud` | dl380g10 | 0 |
| stock-standalone | `f5yXBaYoXoV` | sparklina | 0 |
| strict-kernel | `f5yX63AmDdy` | sparky | 1 |
| strict-kernel-v2 | `f5yXJ7X1wsu` | sparky | 0 |
| strict-routes | `f5yXBabmWNB` | sparky | 0 |
| strict-wave6 | `f5yYUg1bc63` | sparky | 0 |
