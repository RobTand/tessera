# NVFP4 Wave 5: Expert-Major Grouped Prefill Weight Reuse on GB10

Date: 2026-12-02
Host: `sparky` (NVIDIA GB10, `sm_121a`, `48` SMs, `24.0 MiB` L2, `100 KB` SMEM/SM, `65536` regs/SM, `239.64–241.18 GB/s` raw copy bandwidth ceiling, `427.16 TFLOP/s` measured peak `OMMA.SF.16864`)
Container image: `localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a` (vLLM `0.30.1rc1.dev336+gaf5b4857e.d20260929`, PyTorch `2.13.0+cu130`)
Campaign directory: `/mnt/shared/flux-jobs/tessera-nvfp4-wave5-r1`
Matched NVFP4 checkpoint: `/mnt/shared/flux-jobs/tessera-nvfp4-vllm-4Q4qCNlO/stock2/lfm-nvfp4` (23 safetensors files, `5,794,624,752` bytes; `identity/checkpoint.sha256` SHA-256 `3aa07720af110d46287d2e824fe54e3d414d5590620d8aca751c472e1ac7e909`)
Kernel & test commits: initial Wave 5 kernel `e5768798` (all microbenchmark and live HTTP timings below were measured at `e5768798`), refined by `b9155fb7` (`GROUP_CHUNKS` single source of truth + `__align__(16)` SMEM, `113` regs on `routed_proj_grouped<1,true>`, not re-timed) and `0020fb4c` (profiler dispatch, `T=1` `201`-route multi-group, grouped SwiGLU trap, and synthetic midpoint tie-flip tests; verified in `verify-wave5-v2` and live `b1-*` runs)

## 1. Phase 1 Bottleneck Diagnosis (GB10 Single-Layer LFM Prefill Profile)

Profiling the Wave 4 kernel (`7eebe967`, Flux `f5t9DQKUrFy`) against Stock FlashInfer CUTLASS W4A4 (Flux `f5tACCsEs8T`) on identical routing seeds (`20261202 + M`, read-only 128 MiB L2 flush `flush.sum()`) for the LFM2.5-8B-A1B MoE shape (`E=32, top_k=4, H=2048, I=1792`, `198.18 MB` total 32-expert weight footprint = `827 µs` at `240 GB/s`) isolated four concrete prefill bottlenecks:

1. **Multi-chunk weight re-streaming:** At `M=512, T=2` (`2,048` routes, max `78` routes/expert), `capacity(2) = 8` spawned `269` independent 1-warp CTAs (`~8.4×` experts), re-reading each expert's `w13` (`4.13 MB`) and `w2` (`2.06 MB`) up to `10×` from LPDDR5X (`routed_w13 = 2,924.0 µs`, `routed_w2 = 1,261.9 µs`).
2. **Unstaged global activation loads in multi-chunk loops:** Loading `g = 0..7` across distinct activation rows directly from global memory caused `48` L1 tag transactions per chunk per warp per `K=64` step.
3. **SM121 1/64 FP64 epilogue throughput wall:** Micro-diagnostic `f5tHdUxREYP` measured that unconditional FP64 scaling on `M=512`'s `11.53M` BF16 outputs consumed `718–1,306 µs` vs `122.5 µs` in FP32.
4. **Low-occupancy prefill quantization:** `quantize_pairs` launched `896` or `1024` threads/CTA (`1` CTA/SM, `42%` SM underutilization at `896` lanes on `48` SMs) with scalar 16-bit BF16 loads (`quantize_swiglu = 181.7 µs`, `quantize_x = 34.8 µs` at `M=512, T=2`).

## 2. Wave 5 Kernel Architecture (`e5768798`, `b9155fb7`)

All changes live in `src/tessera/serving/csrc/multi_term_nvfp4.cu` (plus docstring in `src/tessera/multi_term_nvfp4.py` and architecture update in `docs/ARCHITECTURE.md`) with **zero T1 prefill fallback** — every active prefill and decode token executes all `T` requested terms:

- **Expert-sorted group worklist (`build_group_worklist`):** Packs active routes contiguously per expert (`sorted_routes[0..num_active-1]`) using the same `3 * experts * 4` bytes of shared memory as Wave 4 (reusing `counts` as `write_pos`, preserving the `experts <= 4096` 48 KB SMEM ceiling). `w13` writes contiguously into expert-sorted `w13_out[pos]`; `quantize_pairs<SwiGLU=true>` early-exits on `r >= num_active[0]` while keeping active rows fail-closed on nonfinite values; `w2` reads contiguous `qi[pos]` and writes slot-indexed `route_out[sorted_routes[pos]]` so `reduce_topk` remains deterministic in slot order `0..top_k-1`.
- **Multi-chunk grouped prefill projection (`routed_proj_grouped<T, IsW13>`, `__launch_bounds__(256, 2)`):** Statically dispatched on the host (zero device-to-host sync, CUDA-graph-capturable) when `!fast_m1 && terms <= 2 && K % 128 == 0 && N % 128 == 0`, 16-byte weight alignment holds, and `2 * M * top_k > experts * capacity(T)` (i.e., `M > 32` for `T=2` and `M > 64` for `T=1` on LFM `E=32, top_k=4`). Each 8-warp (`256`-thread) CTA computes `BN = 64` output columns (`MW=4, NW=2, NPW=4`) across up to `GROUP_CHUNKS = 12` chunks (`GW = GROUP_CHUNKS / MW = 3`, shared as a single namespace-scope `constexpr int GROUP_CHUNKS = 12` between host and device: **`96` `T=2` routes or `192` `T=1` routes**, fitting every LFM expert at `M=512` in a single weight pass) using a 2-stage `BK = 128` shared-memory pipeline (`__align__(16)` `s_aq`/`s_bq`, `39,936` B SMEM, `110–113` regs, **`2` CTAs/SM**): activations `A` stage via `cp.async.ca` (L2-cached across `N`-tiles) while weights `B` stream via `ld.global.cs.v4.u32` / `ld.global.cs.u32` (L2 evict-first so weights never evict `A` or intermediates), with 1-bit XOR SMEM swizzling (`col ^ (row & 4)`).
  - **Measured dispatch crossover (`phase2-ablation6`, Flux `f5tNZxdc4m5`, + matched profile `f5tYHdTic5d`):** At `M=32, T=2` (`2*128 == 32*8`), 1-chunk decode `routed_proj` (`915.4 µs` in `ablation6`, `913.6 µs` in `f5tYHdTic5d`) beats `routed_proj_grouped` (`972.8 µs`, `+57 µs`); at `M=64, T=2` (`2*256 > 32*8`), grouped (`991.2 µs` in `ablation6`, `984.7 µs` in `f5tYHdTic5d`) beats 1-chunk decode (`1,090.6 µs` in `ablation6`, `1,104.7 µs` in Wave 4, `1.10–1.12×`). At `M=64, T=1` (`2*256 == 32*16`), 1-chunk decode (`934.7 µs` in `ablation6`, `932.7 µs` in `f5tYHdTic5d`) beats grouped (`981.0 µs`, `+46 µs`); at `M=128, T=1` (`2*512 > 32*16`), grouped (`1,005.8 µs` in `ablation6`, `1,009.4 µs` in `f5tYHdTic5d`) beats 1-chunk decode (`1,083.4 µs` in `ablation6`, `1,073.2 µs` in Wave 4, `1.06–1.08×`). Thus `2 * M * top_k > experts * capacity(T)` lands cleanly on the measured crossover for both `T=1` and `T=2`.
- **Mathematically bounded bit-exact epilogue (`epilogue_t1_exact` / `epilogue_t2_exact`):** Under `--fmad=false`, when `a0, a1 in [1e-10, 1e10]`, `w == 0` or `|w| in [1e-10, 1e10]`, and `|d| <= 1e12`, every nonzero NVFP4 MMA dot (`|d| >= 2^-20`) stays normal in FP32 with error `<= 3` ULPs (`T=1`) or `<= 49` ULPs (`T=2` when `|sum| >= 0.125 * (|v0| + |v1|)`). Values more than `32` (`T=1`) or `128` (`T=2`) FP32 ULPs away from the BF16 midpoint `0x8000` round directly in FP32 with vectorized `__nv_bfloat162` stores; boundary, cancellation, huge-dot, and subnormal cases fall back to exact FP64 (`__double2bfloat16`), guaranteeing 100% bit-for-bit equality with the FP64 reference.
- **Adaptive-occupancy `quantize_pairs`:** Uses 32-bit `bfloat162` loads at **every row count when 4-byte aligned** (falling back to scalar 16-bit loads only for unaligned offset BF16 views in `quantize`), retains full-width `512/896/1024`-lane CTAs for small batches (`rows <= 32`, where `<= 32` blocks already under-subscribe GB10's `48` SMs so maximum per-block width minimizes row latency), and switches to `224/256`-lane CTAs (`6` CTAs/SM = `1,344–1,536` threads/SM vs `1` CTA/SM at `896/1024` lanes) for `rows > 32` (cutting `quantize_swiglu` at `M=512, T=2` from `181.7 → 101.3 µs` and `quantize_x` from `34.8 → 20.4 µs`).
- **Wave 4 review cleanup:** Removed the redundant `x.size(0) <= INT_MAX` check at `routed_moe` entry (`m <= 65535` is checked immediately below).

## 3. Isolated LFM Layer Microbenchmark (`E=32, top_k=4, H=2048, I=1792`)

Same host (`sparky`), identical routing seeds (`20261202 + M`, identical `uniq_experts` and `max_routes_per_expert` verified row-for-row), identical read-only 128 MiB L2 flush (`flush.sum()`), cold-L2 CUDA graph median over 21 replays. Sources: Phase 1 Wave 4 (`7eebe967`, Flux `f5t9DQKUrFy`, copy BW `239.64 GB/s`), Phase 1 Stock FlashInfer CUTLASS W4A4 (Flux `f5tACCsEs8T`), and Wave 5 (`e5768798`, Flux `f5tYHdTic5d`, copy BW `241.18 GB/s`):

### `T=2` Cold CUDA Graph (`µs`, 100% 2-Term Execution Across All `M`)

| `M` | Unique experts | Max routes/expert | Stock W4A4 (`T=1`) (µs) | Wave 4 `T=2` (µs) | **Wave 5 `T=2` (µs)** | Speedup vs Wave 4 | Wave 5 / Stock | Wave 5 weight GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 1 | 137.2 | 146.2 | **146.3** | 1.00× | 1.07× | 169.4 |
| 4 | 14 | 2 | 397.1 | 405.2 | **411.5** | 0.98× | 1.04× | 210.7 |
| 8 | 21 | 3 | 579.6 | 589.6 | **590.8** | 1.00× | 1.02× | 220.1 |
| 16 | 29 | 4 | 789.3 | 821.0 | **833.7** | 0.98× | 1.06× | 215.4 |
| 32 | 32 | 8 | 873.3 | 928.6 | **913.6** | 1.02× | 1.05× | 216.9 |
| 64 | 32 | 13 | 883.7 | 1,104.7 | **984.7** | **1.12×** | 1.11× | 201.3 |
| 128 | 32 | 21 | 914.4 | 1,436.4 | **1,024.8** | **1.40×** | 1.12× | 193.4 |
| 256 | 32 | 49 | 956.3 | 2,424.6 | **1,122.0** | **2.16×** | 1.17× | 176.6 |
| 512 | 32 | 78 | 1,048.6 | 4,423.5 | **1,374.0** | **3.22×** | 1.31× | 144.2 |

### `T=1` Cold CUDA Graph (`µs`)

| `M` | Unique experts | Max routes/expert | Stock W4A4 (`T=1`) (µs) | Wave 4 `T=1` (µs) | **Wave 5 `T=1` (µs)** | Speedup vs Wave 4 | Wave 5 / Stock | Wave 5 weight GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 1 | 137.2 | 140.3 | **139.2** | 1.01× | 1.01× | 177.9 |
| 4 | 14 | 2 | 397.1 | 398.3 | **404.8** | 0.98× | 1.02× | 214.2 |
| 8 | 21 | 3 | 579.6 | 579.4 | **580.6** | 1.00× | 1.00× | 224.0 |
| 16 | 29 | 4 | 789.3 | 794.6 | **806.8** | 0.98× | 1.02× | 222.6 |
| 32 | 32 | 8 | 873.3 | 897.1 | **896.8** | 1.00× | 1.03× | 221.0 |
| 64 | 32 | 13 | 883.7 | 940.8 | **932.7** | 1.01× | 1.06× | 212.5 |
| 128 | 32 | 21 | 914.4 | 1,073.2 | **1,009.4** | **1.06×** | 1.10× | 196.3 |
| 256 | 32 | 49 | 956.3 | 1,524.5 | **1,067.8** | **1.43×** | 1.12× | 185.6 |
| 512 | 32 | 78 | 1,048.6 | 2,565.1 | **1,224.5** | **2.09×** | 1.17× | 161.8 |

### CUPTI Cold-L2 Stage Breakdown (`T=2`, Wave 4 → Wave 5, `µs`)

| `M` | Stage | Wave 4 (`f5t9DQKUrFy`) | Wave 5 (`f5tYHdTic5d`) | Speedup |
|---:|---|---:|---:|---:|
| 128 | `quantize_x` | 10.88 | **7.93** | 1.37× |
| 128 | `worklist` | 4.20 | 4.30 | 0.98× |
| 128 | `w13` (`routed_proj` → `routed_proj_grouped`) | 957.99 | **627.39** | **1.53×** |
| 128 | `quantize_swiglu` | 47.49 | **30.61** | **1.55×** |
| 128 | `w2` (`routed_proj` → `routed_proj_grouped`) | 437.11 | **348.24** | **1.26×** |
| 128 | `reduce_topk` | 4.89 | **3.80** | 1.29× |
| 512 | `quantize_x` | 34.84 | **20.42** | **1.71×** |
| 512 | `worklist` | 8.54 | **8.22** | 1.04× |
| 512 | `w13` (`routed_proj` → `routed_proj_grouped`) | 2,923.98 | **801.88** | **3.65×** |
| 512 | `quantize_swiglu` | 181.67 | **101.28** | **1.79×** |
| 512 | `w2` (`routed_proj` → `routed_proj_grouped`) | 1,261.92 | **428.57** | **2.94×** |
| 512 | `reduce_topk` | 20.08 | **12.69** | **1.58×** |

At `M=512, T=2`, Wave 5 saves **`3.05 ms` per MoE layer (`67.1 ms` across 22 layers)**. The remaining `+325 µs/layer` vs Stock `T=1` (`1,374.0` vs `1,048.6 µs`) reflects the physical cost of executing `2×` activation terms (`+105 µs` pure `OMMA.SF.16864` tensor-core floor for `90.2` vs `45.1` GFLOPs at `427 TFLOP/s`, `+63 µs` for 2-term input and SwiGLU quantization, and `2×` `A` shared-memory staging + 2-term epilogue).

## 4. Live End-to-End vLLM HTTP Serving on GB10 (`sparky`)

All six matched same-session serving arms (`Stock W4A4`, `Wave 5 Routed T1`, `Wave 5 Routed T2` in both Graph and Eager modes) ran exclusively on `sparky` (`slot/[core=4;memory=64;gpu=4]`, `fv1e` drained during each job and undrained on `clean`) from commit `e5768798` on the identical `5,794,624,752`-byte NVFP4 checkpoint (`--max-model-len 1024 --max-num-batched-tokens 512 --max-num-seqs 4 --gpu-memory-utilization .35 --enable-prefix-caching --enable-prompt-tokens-details --max-logprobs 20`). Each live server ran: (a) 256-position decode KL (`score_live.py`), (b) standard `128` prompt + `128` output streaming HTTP (`live_http.py`, `M=1, 4`), and (c) fresh disjoint `512` prompt + `128` output streaming HTTP (`M=1, 4`, verified `cached_tokens_max = 0` on every request). All comparisons below are strictly matched-mode (Graph vs Graph, Eager vs Eager).

> **Scope and confound disclosures:**
> 1. **Activation-scale confound:** Stock FlashInfer CUTLASS W4A4 uses the static uncalibrated checkpoint input divisor `896` across all `2,112` expert input scales, whereas `Routed T1` and `Routed T2` compute dynamic per-row global scales and accumulate top-k outputs in FP32. `Routed T2 vs Routed T1` is the unconfounded 2-term vs 1-term ablation; `Stock W4A4 vs Routed T1/T2` combines kernel and input-scaling differences.
> 2. **Cross-session vs same-session baselines:** Wave 5 `Stock W4A4`, `Routed T1`, and `Routed T2` ran in the same session; Wave 4 rows (`f5s*`) ran in an earlier session on the same host (`sparky`), so Wave 4 → Wave 5 deltas compare across sessions (where same-commit Stock Eager varied by `2.4%`, `263.62 → 257.33 tok/s`, and Stock Graph varied by `1.4%`, `268.24 → 264.43 tok/s`).
> 3. **CUDA graph capture scope in live Graph arms:** vLLM's `cudagraph_capture_sizes` for `--max-num-seqs 4` stops at `[1, 2, 4, 8]`, so `routed_proj_grouped` (dispatched for `M > 32` at `T=2` and `M > 64` at `T=1`) ran eagerly during live Graph-mode prefills and did not execute inside a captured CUDA graph in live serving. CUDA graph capture and replay of `routed_proj_grouped` at `M=128` is verified directly in `tests/test_multi_term_nvfp4_cuda.py::test_routed_moe_grouped_prefill_padding_cudagraph_and_nonfinite`.

### Standard Live HTTP Streaming (`128` prompt + `128` output, EOS ignored)

| Mode | Server | `M` | Output tok/s | TTFT ms | ITL ms | Mean W | tok/J | Flux job |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Graph | Wave 4 Stock ctrl (prior session) | 1 | 86.71 | 32.69 | 11.37 | 22.75 | 3.811 | `f5sYDyYfoYb` |
| Graph | Wave 4 Stock ctrl (prior session) | 4 | 268.24 | 62.56 | 14.51 | 22.34 | 12.006 | `f5sYDyYfoYb` |
| Graph | Wave 4 Routed `T1` (prior session) | 1 | 85.65 | 39.07 | 11.46 | 23.50 | 3.645 | `f5sTxZdmN1m` |
| Graph | Wave 4 Routed `T1` (prior session) | 4 | 257.92 | 87.16 | 14.92 | 24.72 | 10.434 | `f5sTxZdmN1m` |
| Graph | Wave 4 Routed `T2` (prior session) | 1 | 84.46 | 48.62 | 11.55 | 23.73 | 3.558 | `f5sSFPCv2Ph` |
| Graph | Wave 4 Routed `T2` (prior session) | 4 | 255.29 | 117.31 | 14.84 | 25.16 | 10.146 | `f5sSFPCv2Ph` |
| Graph | **Wave 5 Stock W4A4 (same-session)** | 1 | 86.68 | 33.65 | 11.36 | 22.57 | 3.841 | `f5tYobLUit7` |
| Graph | **Wave 5 Stock W4A4 (same-session)** | 4 | 264.43 | 62.69 | 14.72 | 21.91 | 12.066 | `f5tYobLUit7` |
| Graph | **Wave 5 Routed `T1`** | 1 | 86.15 | **35.72** | 11.42 | 23.29 | 3.699 | `f5tbeyRr1CT` |
| Graph | **Wave 5 Routed `T1`** | 4 | 258.15 | **65.76** | 15.07 | 24.16 | 10.686 | `f5tbeyRr1CT` |
| Graph | **Wave 5 Routed `T2`** | 1 | **85.22** | **36.48** | **11.54** | 23.50 | **3.626** | `f5taEbmrTJP` |
| Graph | **Wave 5 Routed `T2`** | 4 | **262.51** | **70.65** | **14.78** | 24.85 | **10.564** | `f5taEbmrTJP` |
| Eager | Wave 4 Stock ctrl (prior session) | 1 | 85.82 | 31.89 | 11.49 | 22.81 | 3.762 | `f5sZZFzkMrF` |
| Eager | Wave 4 Stock ctrl (prior session) | 4 | 263.62 | 61.92 | 14.78 | 22.39 | 11.772 | `f5sZZFzkMrF` |
| Eager | Wave 4 Routed `T1` (prior session) | 1 | 85.36 | 38.88 | 11.50 | 23.69 | 3.603 | `f5sWZr9vhio` |
| Eager | Wave 4 Routed `T1` (prior session) | 4 | 254.15 | 87.17 | 15.15 | 24.92 | 10.199 | `f5sWZr9vhio` |
| Eager | Wave 4 Routed `T2` (prior session) | 1 | 83.96 | 48.79 | 11.62 | 23.85 | 3.520 | `f5sVJBLCbX5` |
| Eager | Wave 4 Routed `T2` (prior session) | 4 | 251.40 | 117.68 | 15.08 | 25.35 | 9.919 | `f5sVJBLCbX5` |
| Eager | **Wave 5 Stock W4A4 (same-session)** | 1 | 85.92 | 34.01 | 11.46 | 22.60 | 3.803 | `f5tdYdVkywm` |
| Eager | **Wave 5 Stock W4A4 (same-session)** | 4 | 257.33 | 62.43 | 15.15 | 22.57 | 11.400 | `f5tdYdVkywm` |
| Eager | **Wave 5 Routed `T1`** | 1 | 85.51 | **35.97** | 11.50 | 23.34 | 3.664 | `f5tgEEEZ7GK` |
| Eager | **Wave 5 Routed `T1`** | 4 | 258.41 | **66.87** | 15.05 | 24.13 | 10.709 | `f5tgEEEZ7GK` |
| Eager | **Wave 5 Routed `T2`** | 1 | 84.72 | **35.05** | 11.62 | 23.58 | 3.593 | `f5tet8KPYeK` |
| Eager | **Wave 5 Routed `T2`** | 4 | 257.70 | **69.80** | 15.07 | 24.52 | 10.512 | `f5tet8KPYeK` |

### Prefill-Heavy Live HTTP Streaming (`512` uncached prompt + `128` output, `cached_tokens_max = 0`)

| Mode | Server | `M` | Output tok/s | TTFT ms | ITL ms | Mean W | tok/J | Flux job |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Graph | Wave 5 Stock W4A4 (same-session) | 1 | 86.01 | 43.29 | 11.38 | 22.89 | 3.758 | `f5tYobLUit7` |
| Graph | Wave 5 Stock W4A4 (same-session) | 4 | 252.99 | 120.45 | 14.83 | 22.95 | 11.023 | `f5tYobLUit7` |
| Graph | Wave 5 Routed `T1` | 1 | 85.29 | 48.77 | 11.43 | 23.80 | 3.584 | `f5tbeyRr1CT` |
| Graph | Wave 5 Routed `T1` | 4 | 246.33 | 136.94 | 15.13 | 25.42 | 9.689 | `f5tbeyRr1CT` |
| Graph | Wave 5 Routed `T2` | 1 | 84.04 | 55.81 | 11.55 | 24.14 | 3.481 | `f5taEbmrTJP` |
| Graph | Wave 5 Routed `T2` | 4 | 240.52 | 155.14 | 15.38 | 26.40 | 9.111 | `f5taEbmrTJP` |
| Eager | Wave 5 Stock W4A4 (same-session) | 1 | 84.74 | 42.75 | 11.56 | 23.09 | 3.670 | `f5tdYdVkywm` |
| Eager | Wave 5 Stock W4A4 (same-session) | 4 | 245.72 | 119.85 | 15.30 | 23.65 | 10.390 | `f5tdYdVkywm` |
| Eager | Wave 5 Routed `T1` | 1 | 84.48 | 48.88 | 11.55 | 23.78 | 3.553 | `f5tgEEEZ7GK` |
| Eager | Wave 5 Routed `T1` | 4 | 245.90 | 136.73 | 15.15 | 25.25 | 9.740 | `f5tgEEEZ7GK` |
| Eager | Wave 5 Routed `T2` | 1 | 83.48 | 55.72 | 11.63 | 24.24 | 3.444 | `f5tet8KPYeK` |
| Eager | Wave 5 Routed `T2` | 4 | 239.96 | 155.74 | 15.41 | 26.30 | 9.125 | `f5tet8KPYeK` |

**Honest live serving takeaways (single-run observations, `n = 1` run per arm):**
- **Graph `128+128` (`M=4`):** Across sessions, Wave 5 `Routed T2` cuts live TTFT from `117.31 ms` (Wave 4) → **`70.65 ms`** (`−46.66 ms`, `1.66×` faster TTFT, closing `85.4%` of the gap against Stock `62.69 ms`), lifts total throughput from `255.29` → **`262.51 tok/s`** (`99.27%` of same-session Stock `264.43 tok/s`), holds decode ITL at **`14.78 ms`** (within `0.06 ms` of same-session Stock `14.72 ms`), and lifts energy efficiency from `10.146` → `10.564 tok/J`. At `M=1`, TTFT drops `48.62` → **`36.48 ms`** (`−12.14 ms`, `1.33×` faster, within `+2.83 ms` of same-session Stock `33.65 ms`).
- **Eager `128+128` (`M=4`):** Across sessions, Wave 5 `Routed T2` cuts TTFT `117.68` → **`69.80 ms`** (`−47.88 ms`, `1.69×` faster) and **matches same-session Stock W4A4 within single-run noise** (`257.70` vs `257.33 tok/s`, ITL `15.07` vs `15.15 ms`, `n = 1` run each, where Stock Eager varied `2.4%` across sessions); Wave 5 `Routed T1` likewise matches within noise (`258.41` vs `257.33 tok/s`, TTFT `66.87 ms`, ITL `15.05 ms`; on `512+128` Eager `M=4`, `T1` is `245.90` vs `245.72 tok/s`).
- **Remaining TTFT delta against Stock W4A4 (`+7.96 ms` on `M=4` `128+128` Graph; `+34.69 ms` across `4 × 512` uncached chunks on `M=4` `512+128` Graph):** Matches the `22 × 325 µs = 7.15 ms` per 512-token chunk microbenchmark delta from executing `2×` activation terms (`T=2`) vs Stock's single-term (`T=1`) quantization. Wave 5 does not beat Stock W4A4 on `TTFT` or Graph-mode `tok/s` at `T=2` (`−0.73%` Graph `tok/s` on `128+128` `M=4`, `−4.9%` on `512+128` `M=4`), while cutting `~85%` of the Wave 4 prefill TTFT gap with zero T1 prefill fallback.

### Live Decode Quality and Graph `T=2` Bitwise Parity Investigation (256 WikiText Positions, `cached_tokens = prompt_length - 1`)

Scored via `kl_tool.py compare` + paired 8-chunk statistics on `dl380g10` (Flux `f5thoGt4zZu`, `compare-all/summary.json`, and `f5u9TsKosNf`, `compare-b1/matrix.json`) against the matched `bf16-graph` (`f5rXgfbU3kb`) and `bf16-eager` (`f5rUQHLsGf9`) teachers:

| Mode | Student arm | Flux job | Mean KL lower bound | Top-1 agreement | Teacher tail mass | Common-support KL |
|---|---|---|---:|---:|---:|---:|
| Eager | Wave 5 Stock W4A4 (same-session) | `f5tdYdVkywm` | 0.174518 | 70.31% | 16.51% | 0.165053 |
| Eager | **Wave 5 Routed `T1`** (`e5768798`) | `f5tgEEEZ7GK` | 0.119826 | 74.61% | 14.40% | 0.111916 |
| Eager | **Wave 5 Routed `T2`** (`e5768798`) | `f5tet8KPYeK` | **0.072638** | **83.98%** | **13.50%** | **0.065554** |
| Graph | Wave 5 Stock W4A4 (same-session) | `f5tYobLUit7` | 0.201446 | 73.44% | 16.48% | 0.187737 |
| Graph | **Wave 5 Routed `T1`** (`e5768798`) | `f5tbeyRr1CT` | 0.177161 | 79.30% | 14.38% | 0.113297 |
| Graph | **Wave 5 Routed `T2`** (`e5768798`) | `f5taEbmrTJP` | **0.078089** | **80.86%** | **13.51%** | **0.069934** |
| Graph | Wave 5 Routed `T2` repeat 1 (`0020fb4c`) | `f5u4y1DBPEf` | 0.078089 | 80.86% | 13.51% | — |
| Graph | Wave 5 Routed `T2` repeat 2 (`0020fb4c`) | `f5u6QnXuNWT` | 0.078467 | 79.69% | 13.51% | — |
| Graph | Wave 4 Routed `T2` same-session (`7eebe967`) | `f5u7rHSqJrs` | 0.075660 | 79.69% | 13.49% | — |
| Graph | Wave 5 Routed `T2` side-by-side (`0020fb4c` returning `y5_a`) | `f5uBGbK5S8f` | 0.075660 | 79.69% | 13.49% | — |

- **Position-by-position parity vs Wave 4 (`compare-b1/matrix.json`, Flux `f5u9TsKosNf`):**
  - `Routed T1` Eager, `Routed T2` Eager, and `Routed T1` Graph had **`0/256` differing positions** (`0.00000` max top-1 logprob diff) against Wave 4 (`19496631`).
  - Between Wave 4 (`routed-t2-graph-v2`, `19496631`) and Wave 5 (`w5-routed-t2-graph`, `e5768798`), Graph `T=2` differed on **`236/256` positions** (`8/256 = 3.1%` top-1 token ID diffs, median top-1 logprob shift `0.02443`, max `0.33649`; KL `0.075660 → 0.078089`, Top-1 `79.69% → 80.86%`). Across those same two sessions, Stock varied by `248/256` positions in both Eager (`44/256` top-1) and Graph (`37/256` top-1) modes; the source of the Stock variation was not measured.
  - Back-to-back same-commit Graph `T=2` repeats at `0020fb4c` (`b1-t2-graph-rep1` `f5u4y1DBPEf` vs `b1-t2-graph-rep2` `f5u6QnXuNWT`) **also differed from each other on `239/256` positions** (`11/256 = 4.3%` top-1, median shift `0.02599`, KL `0.078089` vs `0.078467`), while `b1-t2-graph-rep2` matched same-session Wave 4 `b1-t2-graph-w4` (`7eebe967`, `f5u7rHSqJrs`) bit-identically (`0/32`) on chunks `0` and `2` (`135/256` overall) and `b1-t2-graph-w4` matched `routed-t2-graph-v2` `0/256`.
  - **Live side-by-side bitwise isolation (`b1-side-by-side`, Flux `f5uBGbK5S8f`):** Running `y5_a`, `y5_b` (`0020fb4c`), and `y4` (`7eebe967`) side-by-side on the exact same inputs inside one live Graph `T=2` vLLM server across all `22` routed layers (counting bitwise `int16` mismatches on GPU inside both CUDA graphs and eager prefills) recorded **`0 / 17,314` calls with `y5_a != y4`** (`418` startup/capture + `16,896 = 22 × 768` KL calls) and **`0 / 17,314` calls with `y5_a != y5_b`**, and its `decode.json.npz` (serving `y5_a`) matched `b1-t2-graph-w4` and `routed-t2-graph-v2` on `256/256` positions (`0/256` diff, `KL = 0.075660`, `Top-1 = 79.69%`). Across the six Graph `T=2` boots, every boot that ran the Wave 4 kernel (`routed-t2-graph-v2`, `b1-t2-graph-w4`, and `b1-side-by-side`, all `0/256` pairwise) landed in the same logit state (`B`), while the Wave-5-only boots landed in two other states (`A`: `w5-routed-t2-graph` and `b1-t2-graph-rep1`, `0/256` in `compare-b1/matrix.json`; `C`: `b1-t2-graph-rep2`). Thus `b1-side-by-side` shows that the Wave 4 and Wave 5 kernels produced identical bits on identical inputs in that one boot, but because that boot landed in state `B` it never observed the divergent states (`A` or `C`); the source of the cross-boot Graph `T=2` state variation has not been found and is tracked in https://github.com/RobTand/tessera/issues/2018.
- **Paired 8-chunk Graph statistics (`bf16-graph` teacher, `f5thoGt4zZu`):** `Routed T2` beats `Routed T1` in **`8/8` chunks** on both per-student (`−0.099073`, `t = −13.64`) and common support (`−0.043363`, `t = −5.73`), and beats same-session `Stock W4A4` in **`8/8` chunks** on both per-student (`−0.123357`, `t = −4.41`, **`−61.2%` KL**, **`+7.42 pp` Top-1**) and common support (`−0.117803`, `t = −5.10`).
- **Paired 8-chunk Eager statistics (`bf16-eager` teacher, `f5thoGt4zZu`):** `Routed T2` beats `Routed T1` in `6/8` chunks (`−0.047189`, `t = −3.11`; `+9.37 pp` Top-1) and beats same-session `Stock W4A4` in **`8/8` chunks** (`−0.101881`, `t = −3.99`, **`−58.4%` KL**, **`+13.67 pp` Top-1**; common support `−0.099499`, `t = −4.29`).

### GPU-Side Execution Counter Attestation (Zero Hot-Path I/O)

Verified across all `22/22` routed MoE layers (all layers agreed identically in every arm; Graph arms completed both capture passes cleanly: profiling pass `4/4` piecewise + `2/2` full in `82–84 s`, followed by final capture `4/4` piecewise + `3/3` full in `1 s`, `0.02–0.03 GiB`). Across the `512` KL requests (`256` scored `1`-token decodes, `248` `17`-token primes split into `16 + 1`, and `8` `513`-token chunk primes split into `512 + 1` by `--max-num-batched-tokens 512`), every layer executed `256 + 496 + 16 = 768` calls and `256*1 + 248*17 + 8*513 = 8,576` active tokens:

| Arm | Mode | Startup padded / layer | KL tokens / token-terms | `128+128` HTTP tokens / token-terms | `512+128` HTTP tokens / token-terms (`cached=0`) |
|---|---|---:|---:|---:|---:|
| Wave 5 Routed `T1` | Graph | 13 | 8,576 / 8,576 (`1.000×`) | 2,550 / 2,550 (`1.000×`) | 6,390 / 6,390 (`1.000×`) |
| Wave 5 Routed `T2` | Graph | 13 | 8,576 / 17,152 (`2.000×`) | 2,550 / 5,100 (`2.000×`) | 6,390 / 12,780 (`2.000×`) |
| Wave 5 Routed `T1` | Eager | 0 | 8,576 / 8,576 (`1.000×`) | 2,550 / 2,550 (`1.000×`) | 6,390 / 6,390 (`1.000×`) |
| Wave 5 Routed `T2` | Eager | 0 | 8,576 / 17,152 (`2.000×`) | 2,550 / 5,100 (`2.000×`) | 6,390 / 12,780 (`2.000×`) |

## 5. Verification Receipts

### Pre-Fix Failure & Mutation Receipts (Rule 8 & B2)
- **SASS pre-fix failure (`dddc7ffc` against Wave 4 kernel, GB10 Flux `f5tTMpEH9hZ`, `prefix-wave5/prefix.log`):**
  - `FAILED tests/test_multi_term_nvfp4_cuda.py::test_routed_moe_sass_zero_spills` — `AssertionError: no routed_proj_grouped kernels found in SASS` (`PYTEST_RC=1`).
- **Profiler dispatch pre-fix failure (`0020fb4c` test against `7eebe967` kernel, GB10 Flux `f5u1jVZotxo`, `review-receipts/prefix_dispatch_7eebe967.log`):**
  - `FAILED tests/test_multi_term_nvfp4_cuda.py::test_routed_moe_grouped_prefill_dispatch` — `AssertionError: expected routed_proj_grouped for M=64 T=2, launched=[...routed_proj<2, false, true, true>..., ...routed_proj<2, false, true, false>...]` (`PREFIX_DISPATCH_7EEBE967_RC=1`).
- **Epilogue midpoint-guard mutation receipt (`0020fb4c`, GB10 Flux `f5u1jVZotxo`, `review-receipts/epilogue_mutation.log`):**
  - Temporarily mutating `if (abs(low16 - 0x8000) > 32)` / `> 128` to `>= 0` in `epilogue_t1_exact` and `epilogue_t2_exact` (forcing naive FP32 at exact BF16 midpoints) failed all `4/4` parametrized cases of `test_routed_moe_epilogue_exact_boundaries` (`[1-4]`, `[1-64]`, `[2-4]`, `[2-64]`, `actual_mid[:, 0] = 3.6562` vs exact FP64 `expected_mid[:, 0] = 3.6875`, `EPILOGUE_MUTATION_RC=1`).

### Post-Fix `ptxas`, SASS, and Strict-CUDA GB10 Receipt (`0020fb4c`, Flux `f5u2C7nopns`; prior `e5768798`, Flux `f5tVci91PJo`)
- **Compiler & SASS audit (`verify-wave5-v2/ptxas.log`, `verify-wave5-v2/sass.txt`):** Built on GB10 (`sm_121a`) with `-O3 --fmad=false -Xptxas=-v`:
  - **`56` compiled SM121a kernels, `0` warnings:** **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** and **`LDL = 0`, `STL = 0`** across all `56` kernels.
  - **`routed_proj` (`16` kernels):** `38–56` registers, `LDL = 0`, `STL = 0`, `LDG.E.U8 = 0`, `OMMA.SF.16864 = 5`.
  - **`routed_proj_grouped` (`4` kernels):** **`110–113` registers** (`<1, false>`: `110`, `<2, false>`: `111`, `<2, true>`: `112`, `<1, true>`: `113`), `39,936` bytes SMEM, `LDL = 0`, `STL = 0`, `LDG.E.U8 = 0`, `OMMA.SF.16864 = 48`.
- **Strict-CUDA pytest (`verify-wave5-v2/pytest.log`, `verify-wave5-v2/surface.json`):**
  - Command: `python3 -m pytest --strict-cuda --surface-json /out/surface.json -v --durations=15 tests/test_multi_term_nvfp4.py tests/test_multi_term_nvfp4_cuda.py` (serial, exclusive GB10 on `sparky`).
  - Source & receipt digests: Because `git archive` strips `.git`, `surface.json` records `commit: null` and `source_identity.verification: "unknown"`; the exact tested tree is bound to commit `0020fb4ce4ab0e7f61bacb8e65b8081d4c290e70` via `verify-wave5-v2/checkout.tgz` (SHA-256 `c771240449194d994c0ef3eba11b1767b2c59a4857b25af5e4d6926c22deeaec`) and `verify-wave5-v2/surface.json` (SHA-256 `c2b3074b59376be8192b8c0767577dc1c6d2cfe4b6f7c566025c32bfcbd5535c`). (Prior `e5768798` run `f5tVci91PJo` passed `215/0/0/167`, `checkout.tgz` SHA-256 `1da001a8ca004b98c91c0115d6b9985f16e2431c1ab08904b544ed4712ab3927`, `surface.json` SHA-256 `0ebf955a4d41e40202b9259e6806a054626fd939aa5f9288fa64e52830a12666`.)
  - Population (`0020fb4c`): `CUDA -- torch 2.13.0+cu130, 1 CUDA device(s), device 0 = NVIDIA GB10`, **`218 passed, 0 failed, 0 skipped, 0 uncollected, 169 CUDA-allocating`**, `skip_reasons: {}`.
