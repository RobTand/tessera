# NVFP4 Wave 6: Single-Pass `BK=256` Fused-SwiGLU Prefill Optimization on GB10

Date: 2026-12-02
Tracking issue: https://github.com/RobTand/tessera/issues/2035
Host: `sparklina` (NVIDIA GB10, `sm_121a`, `48` SMs, `24.0 MiB` L2, `100 KB` SMEM/SM, `65536` regs/SM, `241.41 GB/s` raw copy bandwidth ceiling); pre-fix failure receipt on `sparky` (identical GB10 SKU)
Container image: `localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a` (vLLM `0.30.1rc1.dev336+gaf5b4857e.d20260929`, PyTorch `2.13.0+cu130`)
Campaign directory: `/mnt/shared/flux-jobs/tessera-nvfp4-wave6-r1`
Matched NVFP4 checkpoint: `/mnt/shared/flux-jobs/tessera-nvfp4-vllm-4Q4qCNlO/stock2/lfm-nvfp4` (23 safetensors files, `5,794,624,752` bytes; `identity/checkpoint.sha256` SHA-256 `3aa07720af110d46287d2e824fe54e3d414d5590620d8aca751c472e1ac7e909`)
Tested Wave 6 source archive (identical across microbenchmark, SASS audit, mutation witness, and all six live serving arms): `wave6-serve-checkout.tgz` / `phase1-bench-final2/checkout.tgz` (SHA-256 `05d210b31e90db24a83a33055f05c3fa125a05fd857899feb49133327ae96205`)

## 1. Phase 1 Bottleneck Diagnosis & Controlled Ablations

Reproducing the Wave 5 baseline (`0b49499ee`, Flux `f5uvGK5wCrj` on `sparklina`) against Stock FlashInfer CUTLASS W4A4 (`f5uvGK5wCrj` and `f5vp74trCD5`) on the LFM2.5-8B-A1B MoE layer (`E=32, top_k=4, H=2048, I=1792`, `198.18 MB` total 32-expert weight footprint = `821 µs` at `241.41 GB/s`) isolated five concrete Wave 5 prefill costs at `M=512, T=2` (`1,362.1 µs` on `sparklina`; `1,374.0 µs` on `sparky`):

1. **Short `BK=128` inner K-loop & `B` SMEM round-trip (`routed_w13_grouped = 800.6 µs`, `routed_w2_grouped = 420.7 µs`):** Wave 5 staged both `A` and `B` through shared memory across `16` (`w13`) and `14` (`w2`) `BK=128` iterations with `ld.shared` scalar operand loads, stalling on barrier and register-stage latency rather than feeding `OMMA.SF.16864` directly from `ldmatrix.x4` and register-buffered `B`.
2. **Unfused `w13` SwiGLU intermediate traffic (`quantize_swiglu = 101.3 µs`):** Writing both `gate` and `up` (`[2048, 3584]` = `14.7 MB` BF16) to global memory and reading both back in `quantize_pairs<true>` with per-element `expf()` plus FP32 divisions saturated both memory traffic and SFU throughput.
3. **Scalar `bfloat162` loads and redundant E2M1 decode divisions in `quantize_pairs` (`quantize_x = 20.6 µs`, `quantize_swiglu = 101.3 µs`):** Each lane processed 2 elements and ran 8 FP32 divisions across 2 terms when decoding the quantized first-term nibble back to FP32 residual.
4. **Scatter writes in `w2` and scalar reads in `reduce_topk` (`reduce_topk = 14.9 µs`):** `w2` scattered BF16 rows through `sorted_routes[pos]`, defeating write coalescing when `B` loads were not `.cs` or when expert routes spanned large token gaps.
5. **Dispatch threshold inversions at `M=32, T=2` and `M=64, T=1`:** Wave 5's strict inequality `2 * M * top_k > experts * capacity(T)` kept `M=32, T=2` (`256 == 256`) and `M=64, T=1` (`512 == 512`) on single-chunk `routed_proj` even after grouped prefill became faster at the equality boundary.

### Controlled Phase 1 Ablation Progression (`sparklina`, `E=32, k=4, H=2048, I=1792`, cold-L2 CUDA graph `µs`)

Every design candidate was measured on `sparklina` with identical seeds (`20261202 + M`), read-only 128 MiB L2 flush, and `-Xptxas=-v` + `cuobjdump -sass` spill verification. Only measured zero-spill wins were kept:

| Experiment | Flux job | Key design tested | `M=64 T2` | `M=128 T2` | `M=256 T2` | `M=512 T2` (synth / real `wg=0.015`) | `M=512 T1` | Outcome |
|---|---|---|---:|---:|---:|---:|---:|---|
| Wave 5 baseline | `f5uvGK5wCrj` | `BN=64, G=12, BK=128`, 2-stage SMEM `A+B`, `2` CTAs/SM | 974.7 | 1,013.6 | 1,111.0 | 1,362.1 / — | 1,212.3 | Reference |
| `ablate1` | `f5uypQHUh19` | `BN=128, 512T, 1` CTA/SM, 3/4-stage `cp.async.cg` for `B` | 1,314–1,321 | 1,347–1,361 | 1,441–1,447 | 1,775–1,797 | 1,568–1,577 | **Rejected:** `1` CTA/SM and `cp.async.cg` on `B` lost `-415 µs` |
| `ablate1` (`G=10`) | `f5uypQHUh19` | `BN=128, 256T, G=10`, `2` CTAs/SM | — | — | — | — | — | **Rejected:** spilled (`LDL=2, STL=1`) |
| `ablate2` / `ablate3` | `f5v3g7ynr1M`, `f5v6wtC15kb` | `BK=128` incremental `ldmatrix` / `2`-ahead `B` / register-`A` (`R0..R4`) | 950–1,493 | 982–1,579 | 1,121–1,775 | 1,414–2,435 | 1,200–1,957 | **Rejected:** no `BK=256` amortization; register-`A` lost `-330+ µs` |
| `diag4` (`L3/L6`) | `f5vAcjj8WMm` | `BK=256` + `ldmatrix.x4` + register `B` (`BN=128, G=4/6, B_ca`) | 993–995 | 1,032–1,036 | 1,116–1,126 | 1,291–1,340 | 1,176–1,253 | Confirmed `BK=256` + `ldmatrix.x4` win, exposed `G=4/6` 2-pass `B` penalty |
| `ablate6..9` (`R0/U0/F0`) | `f5vP6PjHv7H`, `f5vVFAWMfjM`, `f5vXpdnszEj` | `BN=128, G=6, BK=256` (`A2B1`, `SW4w13`, `PIN_L2`, balanced split, `FASTDEC`) | 1,005–1,039 | 1,037–1,074 | 1,102–1,129 | 1,171–1,239 | 1,175–1,198 | `1,171 µs` at `M=512 T2`, but `M=64..128` regressed (`>1,000 µs`); `PIN_L2`, balanced split, `FASTDEC` rejected |
| `ablate10` (`S1`) | `f5vadorBHyq` | + Fused in-register `w13` `gate+up` SwiGLU (`BN=128, G=6`) | 992.3 | 1,016.6 | 1,072.9 | 1,134.4 / 1,108.8 | 1,109.8 | **Kept:** `-26 µs` synth, `-15 µs` real, halved `w13_out` (`14.7 → 7.34 MB`) |
| `ablate11` (`U1`) | `f5vdRT8bc1M` | + `quantize_vec8` `uint4` + `PairLUT` 4-div E2M1 decode (`BN=128, G=6`) | 999.3 | 1,012.5 | 1,061.9 | 1,130.3 / 1,096.5 | 1,128.3 | **Kept:** `q_x 15.9 → 13.5 µs`, `q_i 80.9 → 66.9 µs` (`46.4 → 34.5 µs` real) |
| **`ablate11` (`U2`, shipped)** | `f5vdRT8bc1M` | **Unified single-pass `BN=64, G=12, BK=256, A1_CP, FusedSwiGLU, B_cs, PairLUT, inv_routes`** | **909.1** | **922.3** | **960.3** | **1,103.7 / 1,065.8** | **999.3** | **Selected:** beats `BN=128 G=6` at **every** `M=64..512`, `0` spills, `2` CTAs/SM |

The decisive insight (`U2` vs `U1` in `ablate11`) was that **`BN=64, G=12, BK=256` with 1-stage `cp.async.ca` for `A` (`A1_CP`) and `ld.global.cs.L2::256B` for `B` (`B_cs`)** solves both small-`M` and large-`M` bottlenecks simultaneously in one kernel:
- `G=12` packs `96` `T=2` routes (`192` `T=1` routes) per group, so all `32` experts at `M=512` (`max = 78` routes/expert) execute in **1 weight pass** (`32` groups vs `64` groups for `G=6`), cutting weight traffic back to `1×` (`198.18 MB`) and cutting `M=64..256` by `-80 to -102 µs`.
- Staging L2-resident `A` in 1 SMEM buffer via `cp.async.ca` after `__syncthreads()` eliminates `16–24` `aq_r` registers, keeping `routed_proj_grouped_bk256` at **`115–119` registers** and **`38,400` B SMEM** (`2` CTAs/SM, **`0` spills**), while DRAM `B` loads into `bq_r` remain fully overlapped with `4× ldmatrix.x4` `OMMA.SF.16864` K-steps.
- Streaming `B` with `ld.global.cs.L2::256B` keeps `A`, `w13_out`, and contiguous `route_out` resident in GB10's `24 MiB` L2, cutting `reduce_topk_inv_vec8` from `21.6 → 11.5–12.4 µs`.

## 2. Wave 6 Kernel Architecture

All kernel changes live in `src/tessera/serving/csrc/multi_term_nvfp4.cu` (with updated docstring in `src/tessera/multi_term_nvfp4.py`, normative update in `docs/ARCHITECTURE.md`, and expanded CUDA tests in `tests/test_multi_term_nvfp4_cuda.py`), preserving **zero `T=1` prefill fallback**, **100% bit-exact FP64 epilogue parity**, **zero SM121a register spills**, and **zero D2H syncs (CUDA-graph capturable)**:

- **Unified single-pass `routed_proj_grouped_bk256<T, IsW13>` (`__launch_bounds__(256, 2)`):** Statically dispatched on the host when `!fast_m1 && terms <= 2 && K % 256 == 0 && N % 256 == 0`, all four weight code and scale planes are 16-byte aligned, `T * M * top_k <= INT_MAX`, and `2 * M * top_k >= experts * capacity(T)` (i.e. `M >= 32` for `T=2` and `M >= 64` for `T=1` on LFM `E=32, k=4`, closing the `M=32 T=2` and `M=64 T=1` crossovers).
  - `MW=4, NW=2, NPW=4`, `BN=64`, `GROUP_CHUNKS=12` (`96` `T=2` routes or `192` `T=1` routes), `BK=256`, `K_STEPS=4`, `38,400` B SMEM, `115–119` regs, `2` CTAs/SM, `0` spills.
  - When `IsW13 == true`, each CTA loads matching `HALF_BN=32` gate (`0..N-1`) and up (`N..2N-1`) weight rows, applies `silu_mul_bf16_exact` in registers, and writes `[R, N]` BF16 (`7.34 MB` vs `14.7 MB` at `M=512`).
  - When `IsW13 == false`, `w2` writes contiguous expert-sorted `route_out[pos]` (L2-resident under `B_cs`), which `reduce_topk_inv_vec8<WeightT>` reads with `uint4` vectorized loads via `inv_routes` populated in `build_group_worklist` (zero additional worklist SMEM).
  - Narrower 128-multiple or 4-byte-scale-aligned shapes (`K % 128 == 0 && N % 128 == 0`, 16-byte weight codes, `2 * M * top_k > experts * capacity(T)`) fall back cleanly to Wave 5's `BK=128` 2-stage `routed_proj_grouped`. Batches below the grouped crossover (`2 * M * top_k < experts * capacity(T)` for `BK=256` and `<=` for `BK=128` — on LFM `E=32, k=4`, `M=1..31` including `M=17..31` for `T=2` and `M=1..63` for `T=1`) remain on Wave 4/5 `routed_proj`.
- **Directed-rounding interval epilogue (`epilogue_t2_interval`) & exact SiLU saturation bypass (`silu_mul_bf16_exact`):**
  - `epilogue_t2_interval` bounds the true FP64 sum `s = d0*(w*ia0) + d1*(w*ia1)` inside `[sum - eps, sum + eps]` using IEEE-754 round-to-plus-infinity `eps = __fmul_ru(5e-7f, __fadd_ru(|v0|, |v1|))` (derived from the `~4 * 2^-24` (`~2.39e-7`) combined FP32 rounding error under `--fmad=false`, leaving a `~2.1×` safety margin inside `5e-7f`). When `__float2bfloat16_rn(__fsub_rd(sum, eps)) == __float2bfloat16_rn(__fadd_ru(sum, eps))`, both endpoints map to the identical BF16 bit pattern so FP32 rounding is mathematically guaranteed bit-exact (eliminating Wave 5's `0.125` cancellation cliff); any interval straddling a BF16 midpoint or out-of-range magnitude falls back to exact FP64 (`__double2bfloat16`).
  - `silu_mul_bf16_exact` enforces `CUDA_KERNEL_ASSERT(isfinite(g) && isfinite(u) && "x must be finite")`, returns `g * u` directly for `g >= 18.f` (`exp(-18) < 1.53e-8 < 2^-25`, below FP32 half-ULP of `1.0` so `1.0f + expf(-g) == 1.0f` identically in FP32) and `0.f` (preserving IEEE sign) for `g <= -89.f`, and uses `__float2bfloat16_rn((g / (1.f + expf(-g))) * u)` in between — matching `quantize_pairs<true>` bit-for-bit.
- **Vectorized prefill quantizer (`quantize_vec8<K>`):** For non-SwiGLU inputs (`K in {1024, 1792, 2048, 4096}`, `rows > 32`, 16-byte aligned), launches `K/8` threads/CTA with `uint4` (8 BF16) loads, `uint32_t` packed nibble stores, and lane-pair 4-division E2M1 decode LUT sharing (`PairLUT`) across the 2 lanes per 16-element micro-block, preserving full `is_padding` / `active_m1` / `num_active` semantics and fail-closed nonfinite traps.

## 3. Isolated LFM Layer Microbenchmark (`E=32, top_k=4, H=2048, I=1792`)

Same host (`sparklina`), identical routing seeds (`20261202 + M`, verified identical `uniq_experts` and `max_routes_per_expert`), identical read-only 128 MiB L2 flush (`flush.sum()`), cold-L2 CUDA graph median over 21 replays. Sources: same-host Wave 5 baseline (`0b49499ee`, Flux `f5uvGK5wCrj`, `sparklina`) and Wave 6 + Stock FlashInfer CUTLASS W4A4 (`phase1-bench-final2`, Flux `f5vp74trCD5`, `sparklina`, `copy_BW = 241.41 GB/s`). For `T=2`, both synthetic uniform-unit weight scale (`wg=1.0`, matching Wave 5's harness) and realistic LFM weight scale (`wg=0.015`, matching `lfm-nvfp4` intermediate scale distribution in `quantize_vec8`) are reported explicitly:

### `T=2` Cold CUDA Graph (`µs`, 100% 2-Term Execution Across All `M`)

| `M` | Unique experts | Max routes/expert | Stock W4A4 (`T=1`) (µs) | Wave 5 `T=2` `wg=1.0` (`sparklina`, µs) | **Wave 6 `T=2` `wg=1.0` (µs)** | Matched delta (`wg=1.0`, W6−W5) | **Wave 6 `T=2` real `wg=0.015` (µs)** | W6 / Stock (`wg=1.0` / `wg=0.015`) | W6 weight GB/s (`wg=1.0` / `wg=0.015`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 1 | 142.5 | 143.2 | **143.2** | 0.0 µs | **141.3** | 1.005× / **0.992×** | 173.0 / 175.4 |
| 4 | 14 | 2 | 390.1 | 411.4 | **409.7** | −1.7 µs | **410.5** | 1.050× / 1.052× | 211.6 / 211.2 |
| 8 | 21 | 3 | 575.5 | 587.6 | **595.0** | +7.4 µs | **591.7** | 1.034× / 1.028× | 218.6 / 219.8 |
| 16 | 29 | 4 | 784.4 | 836.4 | **828.3** | −8.1 µs | **822.2** | 1.056× / 1.048× | 216.9 / 218.5 |
| 32 | 32 | 8 | 871.4 | 926.0 | **897.8** | **−28.2 µs** | **893.1** | 1.030× / 1.025× | 220.7 / 221.9 |
| 64 | 32 | 13 | 871.3 | 974.7 | **907.1** | **−67.6 µs** | **899.9** | 1.041× / 1.033× | 218.5 / 220.2 |
| 128 | 32 | 21 | 901.9 | 1,013.6 | **921.4** | **−92.2 µs** | **916.7** | 1.022× / 1.016× | 215.1 / 216.2 |
| 256 | 32 | 49 | 942.8 | 1,111.0 | **962.7** | **−148.3 µs** | **946.1** | 1.021× / **1.004×** | 205.9 / 209.5 |
| 512 | 32 | 78 | 1,041.5 | 1,362.1 | **1,114.2** | **−247.9 µs** | **1,072.5*** | 1.070× / **1.030×** | 177.9 / 184.8 |

*\*Scale-matching note: Wave 5 was measured on `sparklina` across all `M=1..512` only with the synthetic `wg=1.0` harness (`f5uvGK5wCrj`), so the matched Wave 6 vs Wave 5 delta column compares `wg=1.0` against `wg=1.0`. At `M=512, T=2`, Wave 5 with realistic `wg=0.015` was also measured in `ablate11` (`f5vdRT8bc1M`) at `1,314.8 µs` (unmeasured for Wave 5 at `M <= 256`). Thus the `<= 1,100 µs` standalone target is met on the realistic `wg=0.015` LFM scale harness (`1,072.5 µs`, `−242.3 µs` / `1.226×` vs Wave 5 `1,314.8 µs`), whereas the matched synthetic `wg=1.0` harness measures `1,114.2 µs` (`−247.9 µs` vs same-host Wave 5 `1,362.1 µs` and `−259.8 µs` vs Wave 5 `sparky` `1,374.0 µs`, `+14.2 µs` above `1,100 µs`).*

### `T=1` Cold CUDA Graph (`µs`)

| `M` | Unique experts | Max routes/expert | Stock W4A4 (`T=1`) (µs) | Wave 5 `T=1` (`sparklina`, µs) | **Wave 6 `T=1` (µs)** | Delta vs Wave 5 | Wave 6 / Stock | Wave 6 weight GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 1 | 142.5 | 136.1 | **136.2** | +0.1 µs | **0.956×** | 181.9 |
| 4 | 14 | 2 | 390.1 | 403.3 | **402.5** | −0.8 µs | 1.032× | 215.4 |
| 8 | 21 | 3 | 575.5 | 577.3 | **583.7** | +6.4 µs | 1.014× | 222.8 |
| 16 | 29 | 4 | 784.4 | 805.0 | **815.1** | +10.1 µs | 1.039× | 220.4 |
| 32 | 32 | 8 | 871.4 | 905.3 | **905.0** | −0.3 µs | 1.039× | 219.0 |
| 64 | 32 | 13 | 871.3 | 945.0 | **897.8** | **−47.2 µs** | 1.030× | 220.7 |
| 128 | 32 | 21 | 901.9 | 996.4 | **908.1** | **−88.3 µs** | 1.007× | 218.2 |
| 256 | 32 | 49 | 942.8 | 1,065.8 | **930.8** | **−135.0 µs** | **0.987×** | 212.9 |
| 512 | 32 | 78 | 1,041.5 | 1,212.3 | **1,005.4** | **−206.9 µs** | **0.965×** | 197.1 |

At `M=256` and `M=512`, Wave 6 `T=1` **beats Stock FlashInfer CUTLASS W4A4** (`930.8` vs `942.8 µs`, and `1,005.4` vs `1,041.5 µs`, **`-36.1 µs` / `-3.5%`**). Decode latencies at `M=1..16` stay within run-to-run noise (`~1%`; `M=1` unchanged at `136.2` / `143.2 µs`, and Stock itself shifted `138.1 → 142.5 µs` / `404.3 → 390.1 µs` / `798.5 → 784.4 µs` between `f5uvGK5wCrj` and `f5vp74trCD5`).

### CUPTI Cold-L2 Stage Breakdown (`T=2`, Wave 5 `f5uvGK5wCrj` → Wave 6 `f5vp74trCD5` on `sparklina`, `µs`)

| `M` | Stage | Wave 5 `T=2` (`wg=1.0`) | Wave 6 `T=2` (`wg=1.0`) | Matched speedup (`wg=1.0`, W5 → W6) | Wave 6 `T=2` (`wg=0.015` real) | Wave 6 `T=1` |
|---:|---|---:|---:|---:|---:|---:|
| 128 | `quantize_x` | 7.92 | **6.8** | 1.16× | **6.8** | 4.5 |
| 128 | `worklist` | 4.28 | 4.4 | 0.97× | 4.3 | 4.3 |
| 128 | `w13` (+ fused SwiGLU in W6) | 644.54 | **588.5** | **1.10×** | **594.9** | 592.0 |
| 128 | `quantize_i` (`quantize_swiglu` → `quantize_vec8`) | 30.55 | **20.9** | **1.46×** | **10.7** | 11.4 |
| 128 | `w2` | 339.94 | **300.5** | **1.13×** | **303.8** | 298.7 |
| 128 | `reduce_topk` (`reduce_topk_inv_vec8`) | 4.03 | **3.3** | **1.22×** | **3.3** | 3.3 |
| 512 | `quantize_x` | 20.60 | **13.9** | **1.48×** | **14.0** | 10.4 |
| 512 | `worklist` | 8.21 | 8.4 | 0.98× | 8.3 | 8.3 |
| 512 | `w13` (+ fused SwiGLU in W6) | 800.56 | **652.9** | **1.23×** | **646.7** | 608.1 |
| 512 | `quantize_i` (`quantize_swiglu` → `quantize_vec8`) | 101.28 | **68.8** | **1.47×** | **34.6** | 36.2 |
| 512 | `w2` | 420.66 | **357.3** | **1.18×** | **356.8** | 342.4 |
| 512 | `reduce_topk` (`reduce_topk_inv_vec8`) | 14.89 | **12.3** | **1.21×** | **12.4** | 11.4 |

## 4. Live End-to-End vLLM HTTP Serving on GB10 (`sparklina`)

All six matched same-session serving arms (`Stock W4A4`, `Wave 6 Routed T1`, `Wave 6 Routed T2` in both Graph and Eager modes) ran exclusively on the **same host (`sparklina`)** (`slot/[core=4;memory=64;gpu=4]`, `fv1e` drained during each job and undrained on completion) from the identical tested Wave 6 archive (`05d210b31e90db24a83a33055f05c3fa125a05fd857899feb49133327ae96205`) on the identical `5,794,624,752`-byte NVFP4 checkpoint (`--max-model-len 1024 --max-num-batched-tokens 512 --max-num-seqs 4 --gpu-memory-utilization .35 --enable-prefix-caching --enable-prompt-tokens-details --max-logprobs 20`). Every arm ran: (a) 256-position decode KL (`score_live.py`), (b) `128` prompt + `128` output streaming HTTP (`live_http.py`, `M=1, 4`), and (c) fresh disjoint `512` prompt + `128` output streaming HTTP (`M=1, 4`, verified `cached_tokens_max = 0` on every request). All comparisons are strictly matched-mode (Graph vs Graph, Eager vs Eager).

> **Scope and confound disclosures:**
> 1. **Activation-scale confound:** Stock FlashInfer CUTLASS W4A4 uses the static uncalibrated checkpoint input divisor `896` across all `2,112` expert input scales, whereas `Routed T1` and `Routed T2` compute dynamic per-row global scales and accumulate top-k outputs in FP32. `Routed T2 vs Routed T1` is the unconfounded 2-term vs 1-term ablation; `Stock W4A4 vs Routed T1/T2` combines kernel and input-scaling differences.
> 2. **Same-host Wave 6 A/B vs cross-host Wave 5 reference:** All six Wave 6 arms (`Stock`, `T1`, `T2` × `Graph`, `Eager`) ran back-to-back on `sparklina` in one session. The Wave 5 reference rows below ran on `sparky` (same GB10 SKU) in the Wave 5 session (`docs/measurements/2026-12-02-nvfp4-wave5-prefill-reuse-gb10.md`), where Stock `128+128 M=4` matched within `0.02 ms` Graph (`62.69` vs `62.67 ms`) and `0.60 ms` Eager (`62.43` vs `61.83 ms`), while Stock power differed by `+1.1–1.4 W` between `sparky` and `sparklina` boards.
> 3. **CUDA graph capture scope in live Graph arms:** vLLM's `cudagraph_capture_sizes` for `--max-num-seqs 4` is `[1, 2, 4, 8]`, so `routed_proj_grouped_bk256` (`M >= 32` for `T=2`, `M >= 64` for `T=1`) ran eagerly during live Graph-mode prefills. CUDA graph capture and replay of `routed_proj_grouped_bk256` at `M=128` is verified directly in `tests/test_multi_term_nvfp4_cuda.py::test_routed_moe_grouped_prefill_padding_cudagraph_and_nonfinite`.

### Standard Live HTTP Streaming (`128` prompt + `128` output, EOS ignored)

| Mode | Server | `M` | Output tok/s | TTFT ms | ITL ms | Mean W | tok/J | Flux job (host) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Graph | Wave 5 Stock W4A4 (prior `sparky`) | 1 | 86.68 | 33.65 | 11.36 | 22.57 | 3.841 | `f5tYobLUit7` (`sparky`) |
| Graph | Wave 5 Stock W4A4 (prior `sparky`) | 4 | 264.43 | 62.69 | 14.72 | 21.91 | 12.066 | `f5tYobLUit7` (`sparky`) |
| Graph | Wave 5 Routed `T1` (prior `sparky`) | 1 | 86.15 | 35.72 | 11.42 | 23.29 | 3.699 | `f5tbeyRr1CT` (`sparky`) |
| Graph | Wave 5 Routed `T1` (prior `sparky`) | 4 | 258.15 | 65.76 | 15.07 | 24.16 | 10.686 | `f5tbeyRr1CT` (`sparky`) |
| Graph | Wave 5 Routed `T2` (prior `sparky`) | 1 | 85.22 | 36.48 | 11.54 | 23.50 | 3.626 | `f5taEbmrTJP` (`sparky`) |
| Graph | Wave 5 Routed `T2` (prior `sparky`) | 4 | 262.51 | 70.65 | 14.78 | 24.85 | 10.564 | `f5taEbmrTJP` (`sparky`) |
| Graph | **Wave 6 Stock W4A4 (same-session)** | 1 | 87.58 | 32.75 | 11.25 | 24.00 | 3.649 | `f5vqRGeF8Es` (`sparklina`) |
| Graph | **Wave 6 Stock W4A4 (same-session)** | 4 | 263.91 | 62.67 | 14.76 | 23.10 | 11.423 | `f5vqRGeF8Es` (`sparklina`) |
| Graph | **Wave 6 Routed `T1`** | 1 | 83.42 | 35.97 | 11.80 | 24.78 | 3.367 | `f5vrx1dXkyM` (`sparklina`) |
| Graph | **Wave 6 Routed `T1`** | 4 | 252.58 | 67.12 | 15.41 | 25.26 | 9.998 | `f5vrx1dXkyM` (`sparklina`) |
| Graph | **Wave 6 Routed `T2`** | 1 | **85.39** | **34.53** | **11.53** | 25.10 | **3.402** | `f5vtTYi4Fxj` (`sparklina`) |
| Graph | **Wave 6 Routed `T2`** | 4 | **259.76** | **66.70** | **14.97** | 25.79 | **10.072** | `f5vtTYi4Fxj` (`sparklina`) |
| Eager | Wave 5 Stock W4A4 (prior `sparky`) | 1 | 85.92 | 34.01 | 11.46 | 22.60 | 3.803 | `f5tdYdVkywm` (`sparky`) |
| Eager | Wave 5 Stock W4A4 (prior `sparky`) | 4 | 257.33 | 62.43 | 15.15 | 22.57 | 11.400 | `f5tdYdVkywm` (`sparky`) |
| Eager | Wave 5 Routed `T1` (prior `sparky`) | 1 | 85.51 | 35.97 | 11.50 | 23.34 | 3.664 | `f5tgEEEZ7GK` (`sparky`) |
| Eager | Wave 5 Routed `T1` (prior `sparky`) | 4 | 258.41 | 66.87 | 15.05 | 24.13 | 10.709 | `f5tgEEEZ7GK` (`sparky`) |
| Eager | Wave 5 Routed `T2` (prior `sparky`) | 1 | 84.72 | 35.05 | 11.62 | 23.58 | 3.593 | `f5tet8KPYeK` (`sparky`) |
| Eager | Wave 5 Routed `T2` (prior `sparky`) | 4 | 257.70 | 69.80 | 15.07 | 24.52 | 10.512 | `f5tet8KPYeK` (`sparky`) |
| Eager | **Wave 6 Stock W4A4 (same-session)** | 1 | 86.47 | 33.33 | 11.39 | 23.90 | 3.618 | `f5vuy7aMtgF` (`sparklina`) |
| Eager | **Wave 6 Stock W4A4 (same-session)** | 4 | 263.67 | 61.83 | 14.78 | 23.24 | 11.345 | `f5vuy7aMtgF` (`sparklina`) |
| Eager | **Wave 6 Routed `T1`** | 1 | **87.04** | **33.49** | **11.32** | 24.42 | 3.564 | `f5vwNodtd4B` (`sparklina`) |
| Eager | **Wave 6 Routed `T1`** | 4 | 259.81 | **60.39** | 15.02 | 24.83 | 10.464 | `f5vwNodtd4B` (`sparklina`) |
| Eager | **Wave 6 Routed `T2`** | 1 | **86.12** | **33.50** | **11.44** | 24.50 | 3.515 | `f5vxjt9Qmbd` (`sparklina`) |
| Eager | **Wave 6 Routed `T2`** | 4 | **256.83** | **64.22** | **15.16** | 25.29 | 10.155 | `f5vxjt9Qmbd` (`sparklina`) |

### Prefill-Heavy Live HTTP Streaming (`512` uncached prompt + `128` output, `cached_tokens_max = 0`)

| Mode | Server | `M` | Output tok/s | TTFT ms | ITL ms | Mean W | tok/J | Flux job (host) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Graph | Wave 5 Stock W4A4 (prior `sparky`) | 1 | 86.01 | 43.29 | 11.38 | 22.89 | 3.758 | `f5tYobLUit7` (`sparky`) |
| Graph | Wave 5 Stock W4A4 (prior `sparky`) | 4 | 252.99 | 120.45 | 14.83 | 22.95 | 11.023 | `f5tYobLUit7` (`sparky`) |
| Graph | Wave 5 Routed `T1` (prior `sparky`) | 1 | 85.29 | 48.77 | 11.43 | 23.80 | 3.584 | `f5tbeyRr1CT` (`sparky`) |
| Graph | Wave 5 Routed `T1` (prior `sparky`) | 4 | 246.33 | 136.94 | 15.13 | 25.42 | 9.689 | `f5tbeyRr1CT` (`sparky`) |
| Graph | Wave 5 Routed `T2` (prior `sparky`) | 1 | 84.04 | 55.81 | 11.55 | 24.14 | 3.481 | `f5taEbmrTJP` (`sparky`) |
| Graph | Wave 5 Routed `T2` (prior `sparky`) | 4 | 240.52 | 155.14 | 15.38 | 26.40 | 9.111 | `f5taEbmrTJP` (`sparky`) |
| Graph | **Wave 6 Stock W4A4 (same-session)** | 1 | 86.83 | 42.12 | 11.27 | 24.74 | 3.510 | `f5vqRGeF8Es` (`sparklina`) |
| Graph | **Wave 6 Stock W4A4 (same-session)** | 4 | 252.61 | 119.98 | 14.85 | 24.18 | 10.449 | `f5vqRGeF8Es` (`sparklina`) |
| Graph | **Wave 6 Routed `T1`** | 1 | 82.85 | **44.86** | 11.81 | 25.45 | 3.256 | `f5vrx1dXkyM` (`sparklina`) |
| Graph | **Wave 6 Routed `T1`** | 4 | 242.34 | **122.75** | 15.50 | 26.59 | 9.114 | `f5vrx1dXkyM` (`sparklina`) |
| Graph | **Wave 6 Routed `T2`** | 1 | 84.49 | **49.78** | 11.54 | 25.77 | 3.278 | `f5vtTYi4Fxj` (`sparklina`) |
| Graph | **Wave 6 Routed `T2`** | 4 | 240.88 | **136.12** | 15.50 | 27.49 | 8.764 | `f5vtTYi4Fxj` (`sparklina`) |
| Eager | Wave 5 Stock W4A4 (prior `sparky`) | 1 | 84.74 | 42.75 | 11.56 | 23.09 | 3.670 | `f5tdYdVkywm` (`sparky`) |
| Eager | Wave 5 Stock W4A4 (prior `sparky`) | 4 | 245.72 | 119.85 | 15.30 | 23.65 | 10.390 | `f5tdYdVkywm` (`sparky`) |
| Eager | Wave 5 Routed `T1` (prior `sparky`) | 1 | 84.48 | 48.88 | 11.55 | 23.78 | 3.553 | `f5tgEEEZ7GK` (`sparky`) |
| Eager | Wave 5 Routed `T1` (prior `sparky`) | 4 | 245.90 | 136.73 | 15.15 | 25.25 | 9.740 | `f5tgEEEZ7GK` (`sparky`) |
| Eager | Wave 5 Routed `T2` (prior `sparky`) | 1 | 83.48 | 55.72 | 11.63 | 24.24 | 3.444 | `f5tet8KPYeK` (`sparky`) |
| Eager | Wave 5 Routed `T2` (prior `sparky`) | 4 | 239.96 | 155.74 | 15.41 | 26.30 | 9.125 | `f5tet8KPYeK` (`sparky`) |
| Eager | **Wave 6 Stock W4A4 (same-session)** | 1 | 86.18 | 42.61 | 11.36 | 24.19 | 3.563 | `f5vuy7aMtgF` (`sparklina`) |
| Eager | **Wave 6 Stock W4A4 (same-session)** | 4 | 250.03 | 119.96 | 15.03 | 24.20 | 10.331 | `f5vuy7aMtgF` (`sparklina`) |
| Eager | **Wave 6 Routed `T1`** | 1 | 86.02 | **44.16** | 11.37 | 24.68 | 3.486 | `f5vwNodtd4B` (`sparklina`) |
| Eager | **Wave 6 Routed `T1`** | 4 | **251.68** | **121.10** | **14.90** | 25.94 | 9.703 | `f5vwNodtd4B` (`sparklina`) |
| Eager | **Wave 6 Routed `T2`** | 1 | 85.18 | **47.14** | 11.46 | 25.33 | 3.363 | `f5vxjt9Qmbd` (`sparklina`) |
| Eager | **Wave 6 Routed `T2`** | 4 | 238.98 | **134.86** | 15.64 | 26.89 | 8.889 | `f5vxjt9Qmbd` (`sparklina`) |

**Honest live serving takeaways (single-run observations, `n = 1` run per arm):**
- **Eager `128+128` (`M=1, 4`):** Wave 6 `Routed T1` **beats same-session Stock W4A4** on `M=4` TTFT (`60.39` vs `61.83 ms`, **`-1.44 ms`**) and `M=1` throughput (`87.04` vs `86.47 tok/s`), and matches `M=1` TTFT (`33.49` vs `33.33 ms`). Wave 6 `Routed T2` cuts `M=4` TTFT from `69.80 ms` (Wave 5) → **`64.22 ms`** (`-5.58 ms`, within **`+2.39 ms` / `+3.9%`** of same-session Stock `61.83 ms`) and holds `M=1` TTFT at `33.50 ms` (`+0.17 ms` vs Stock).
- **Graph `128+128` (`M=1, 4`):** Wave 6 `Routed T2` cuts `M=4` TTFT from `70.65 ms` (Wave 5) → **`66.70 ms`** (`-3.95 ms`, `+4.03 ms` / `+6.4%` vs same-session Stock `62.67 ms`; closes `50%` of the remaining Wave 5 gap and `92.6%` of the Wave 4 `117.31 ms` gap) and `M=1` TTFT from `36.48 → 34.53 ms` (`+1.78 ms` vs Stock `32.75 ms`). On `M=4`, `Routed T2` reaches `259.76 tok/s` (`98.4%` of Stock `263.91 tok/s`, ITL `14.97` vs `14.76 ms`). Note that `w6-routed-t1-graph` (`f5vrx1dXkyM`) showed `~0.4–0.5 ms/tok` slower decode ITL (`11.80` / `15.41 ms`) than both `w6-routed-t2-graph` (`11.53` / `14.97 ms`) and `w6-routed-t1-eager` (`11.32` / `15.02 ms`), consistent with single-run GB10 frequency/boot variance (`n = 1` run per arm; the decode `routed_proj` kernel is unchanged from Wave 5).
- **Prefill-heavy uncached `512+128` (`M=1, 4`, `cached_tokens_max = 0`):** Wave 6 `Routed T1` cuts `M=4` TTFT by **`-14.19 ms`** Graph (`136.94 → 122.75 ms`, within `+2.77 ms` of Stock `119.98 ms`) and **`-15.63 ms`** Eager (`136.73 → 121.10 ms`, within `+1.14 ms` of Stock `119.96 ms`, while **beating Stock on throughput**: `251.68` vs `250.03 tok/s`). Wave 6 `Routed T2` cuts `M=4` TTFT by **`-19.02 ms`** Graph (`155.14 → 136.12 ms`) and **`-20.88 ms`** Eager (`155.74 → 134.86 ms`), and cuts `M=1` TTFT by `-6.03 ms` Graph (`55.81 → 49.78 ms`) and `-8.58 ms` Eager (`55.72 → 47.14 ms`).
- **Unprofiled hypotheses for why live `T=2` TTFT remains `+2.39–4.03 ms` (`128+128 M=4`) and `+14.9–16.1 ms` (`512+128 M=4`, `~+3.7–4.0 ms` per 512-token chunk vs `+0.68–1.60 ms` = `22 × 31–73 µs` on uniform-routed standalone `M=512`) above Stock `T=1` (live vLLM CUPTI profiling was not collected):**
  1. **Hypothesis — skewed real LFM2.5-8B routing:** Unlike the uniform random routing seed (`max = 78` routes/expert at `M=512`), skewed real prompt routing may send `> 96` tokens per 512-token chunk to hot experts; at `T=1`, `GROUP_CHUNKS * 16 = 192` routes/group would absorb larger hot experts in 1 weight pass (consistent with Eager `T=1` staying within `+1.14 ms` of Stock across `4 × 512` chunks), whereas at `T=2`, `GROUP_CHUNKS * 8 = 96` routes/group would split experts exceeding 96 routes into 2+ weight passes (`+6.19 MB` extra weight read per split expert per layer). Not directly instrumented in live vLLM.
  2. **Hypothesis — per-layer eager workspace allocation:** During `M > 8` eager prefills, each of the `22` routed layers calls `at::empty` for temporary quantized activations, worklist, and route intermediates, whereas Stock FlashInfer reuses persistent workspace buffers. Allocation overhead was not isolated in live serving.
  3. **Hypothesis — physical `2×` MMA & quantization floor:** Executing all `2` activation terms on every active prefill token carries an irreducible `2×` `OMMA.SF.16864` compute + 2-term quantization cost (estimated `~2–3 ms` across 22 layers at `M=512` from standalone CUPTI deltas, not separately profiled inside live vLLM).

### Live Decode Quality & Wave 6 vs Wave 5 Parity (256 WikiText Positions, `cached_tokens = prompt_length - 1`)

Scored via `kl_tool.py compare` + paired 8-chunk statistics on `dl380g10` (Flux `f5vzDCKTiS3`, `compare-all/summary.json`) against the matched `bf16-graph` (`f5rXgfbU3kb`) and `bf16-eager` (`f5rUQHLsGf9`) teachers:

| Mode | Student arm | Flux job | Mean KL lower bound | Top-1 agreement | Teacher tail mass | Common-support KL | Diffs vs Wave 5 (`decode.json.npz`) |
|---|---|---|---:|---:|---:|---:|---|
| Eager | Wave 6 Stock W4A4 (same-session) | `f5vuy7aMtgF` | 0.193745 | 71.48% | 16.53% | 0.182430 | `248/256` (`43/256` top-1) |
| Eager | **Wave 6 Routed `T1`** | `f5vwNodtd4B` | 0.119826 | 74.61% | 14.40% | 0.112595 | **`0/256` (`0.00000` max diff)** |
| Eager | **Wave 6 Routed `T2`** | `f5vxjt9Qmbd` | **0.072638** | **83.98%** | **13.50%** | **0.066493** | **`0/256` (`0.00000` max diff)** |
| Graph | Wave 6 Stock W4A4 (same-session) | `f5vqRGeF8Es` | 0.196289 | 71.88% | 16.22% | 0.186688 | `248/256` (`37/256` top-1) |
| Graph | **Wave 6 Routed `T1`** | `f5vrx1dXkyM` | 0.172972 | 76.56% | 14.34% | 0.110310 | `243/256` (`36/256` top-1)* |
| Graph | **Wave 6 Routed `T2`** | `f5vtTYi4Fxj` | **0.078089** | **80.86%** | **13.51%** | **0.070907** | **`0/256` (`0.00000` max diff)** |

*\*Wave 6 matches Wave 5 **bit-for-bit on `256/256` positions** (`0/256` diff, `0.00000` max top-1 logprob diff) on Eager `T1`, Eager `T2`, and Graph `T2`. On Graph `T1`, `w6-routed-t1-graph` differed from `w5-routed-t1-graph` on `243/256` positions (`36/256` top-1, median shift `0.08082`; KL `0.172972` vs `0.177161`, common-support `0.110310` vs `0.113297`), alongside Stock Eager/Graph varying by `248/256` positions across boots — the same cross-boot vLLM CUDA-graph state variation previously observed on Wave 5 Graph `T2` and tracked in https://github.com/RobTand/tessera/issues/2018.*

- **Paired 8-chunk Graph statistics (`bf16-graph` teacher, `f5vzDCKTiS3`):** `Routed T2` beats `Routed T1` in **`8/8` chunks** on both per-student (`−0.094884`, `t = −13.29`) and common support (`−0.039404`, `t = −6.07`), and beats same-session `Stock W4A4` in **`8/8` chunks** on both per-student (`−0.118200`, `t = −4.60`, **`−60.2%` KL**, **`+8.98 pp` Top-1**) and common support (`−0.115782`, `t = −5.20`).
- **Paired 8-chunk Eager statistics (`bf16-eager` teacher, `f5vzDCKTiS3`):** `Routed T2` beats `Routed T1` in `6/8` chunks (`−0.047189`, `t = −3.11`; `+9.37 pp` Top-1; common support `−0.046102`, `t = −3.27`) and beats same-session `Stock W4A4` in **`8/8` chunks** (`−0.121107`, `t = −3.71`, **`−62.5%` KL**, **`+12.50 pp` Top-1**; common support `−0.115937`, `t = −4.17`).

### GPU-Side Execution Counter Attestation (Zero Hot-Path I/O)

Verified across all `22/22` routed MoE layers (identical counts on every layer in every arm; Graph arms completed both capture passes cleanly: profiling pass `4/4` piecewise + `2/2` full in `85 s`, followed by final capture `4/4` piecewise + `3/3` full in `< 1 s`):

| Arm | Mode | Startup padded / layer | KL tokens / token-terms | `128+128` HTTP tokens / token-terms | `512+128` HTTP tokens / token-terms (`cached=0`) |
|---|---|---:|---:|---:|---:|
| Wave 6 Routed `T1` | Graph | 13 | 8,576 / 8,576 (`1.000×`) | 2,550 / 2,550 (`1.000×`) | 6,390 / 6,390 (`1.000×`) |
| Wave 6 Routed `T2` | Graph | 13 | 8,576 / 17,152 (`2.000×`) | 2,550 / 5,100 (`2.000×`) | 6,390 / 12,780 (`2.000×`) |
| Wave 6 Routed `T1` | Eager | 0 | 8,576 / 8,576 (`1.000×`) | 2,550 / 2,550 (`1.000×`) | 6,390 / 6,390 (`1.000×`) |
| Wave 6 Routed `T2` | Eager | 0 | 8,576 / 17,152 (`2.000×`) | 2,550 / 5,100 (`2.000×`) | 6,390 / 12,780 (`2.000×`) |

## 5. Verification Receipts

### Pre-Fix Failure & Mutation Receipts (Rule 8)
- **Wave 6 tests against unmodified Wave 5 base `0b49499ee` (`prefix-wave6-v2`, GB10 Flux `f5voPUiYjL3` on `sparky`, `PREFIX_RC=1`, `4 failed`):**
  - `FAILED tests/test_multi_term_nvfp4_cuda.py::test_routed_moe_sass_zero_spills` — `AssertionError: expected 4 routed_proj_grouped_bk256 kernels, found 0`
  - `FAILED tests/test_multi_term_nvfp4_cuda.py::test_routed_moe_grouped_prefill_dispatch` — `AssertionError: expected routed_proj_grouped_bk256 for M=32 T=2, launched=[...routed_proj<2, false, true, true>..., ...]`
  - `FAILED tests/test_multi_term_nvfp4_cuda.py::test_routed_moe_traps_oob_topk_and_nonfinite_swiglu[nonfinite_swiglu_grouped-x must be finite-silu_mul_bf16_exact]` — Wave 5 trapped in `quantize_pairs`, not `silu_mul_bf16_exact`
  - `FAILED tests/test_multi_term_nvfp4_cuda.py::test_routed_moe_traps_oob_topk_and_nonfinite_swiglu[nonfinite_x_vec8-x must be finite-quantize_vec8]` — Wave 5 trapped in `quantize_pairs`, not `quantize_vec8`
- **`epilogue_t2_interval` midpoint-guard mutation witness (`phase1-bench-final2`, GB10 Flux `f5vp74trCD5` on `sparklina`, `epilogue_mutation.log`, `EPILOGUE_MUTATION_RC=1`):**
  - Temporarily mutating `if (__bfloat16_as_ushort(blo) == __bfloat16_as_ushort(bhi)) return blo;` to `if (true) return __float2bfloat16_rn(sum);` in `epilogue_t2_interval` failed `test_routed_moe_epilogue_exact_boundaries[2-64-256]` on the exact BF16 midpoint tie-flip (`w_tie = 0x3E4D9999`): `actual_mid = 3.6562` vs exact FP64 `expected_mid = 3.6875`.
- **`quantize_vec8` pre-fix dispatch & `d4`/`d5` mutation witnesses (`b5-witnesses`, GB10 Flux `f5wHfLXjWAK` on `sparklina`):**
  - Pre-fix against Wave 5 `0b49499ee` (`prefix_vec8.log`, `PREFIX_VEC8_RC=1`, `4 failed`): `test_quantize_vec8_prefill_parity_and_edges[2-1024]`, `[2-1792]`, `[2-2048]`, and `[2-4096]` all failed with `AssertionError: expected quantize_vec8<K> dispatch for K=..., launched=['void (anonymous namespace)::quantize_pairs<K, 256/224, false, true>(...)']`.
  - Fault-injection mutation on Wave 6 (`mut_vec8.log`, `MUT_VEC8_RC=1`, `4 failed`): swapping `d4` and `d5` in `quantize_vec8` failed `test_quantize_vec8_prefill_parity_and_edges[2-1024]`, `[2-1792]`, `[2-2048]`, and `[2-4096]` at `assert all(torch.equal(a.cpu(), b) for a, b in zip(gpu, cpu))` (`AssertionError: assert False`).
- **`nonfinite_swiglu_grouped_bk128` mutation witness (`b5-witnesses`, GB10 Flux `f5wHfLXjWAK` on `sparklina`, `mut_bk128.log`, `MUT_BK128_RC=1`):**
  - Removing `CUDA_KERNEL_ASSERT(isfinite(lo[j]) && isfinite(hi[j]) && "x must be finite");` in `quantize_pairs` failed `test_routed_moe_traps_oob_topk_and_nonfinite_swiglu[nonfinite_swiglu_grouped_bk128-x must be finite-quantize_pairs]` at `assert run.returncode != 0` (`AssertionError: assert 0 != 0`).

### Post-Fix `ptxas`, SASS, Strict-CUDA GB10, and BuildBuddy Receipts (`verify-wave6-final`, Flux `f5w4pUDi6TZ` on `sparklina`)
- **Compiler & SASS audit (`verify-wave6-final/ptxas.log`, `verify-wave6-final/sass.txt`, commit `d09f700112d1cc4611d10ef725e44a64552eb62d`):** Built on GB10 (`sm_121a`) with `-O3 --fmad=false -Xptxas=-v` (matching `phase1-bench-final2` Flux `f5vp74trCD5` identically):
  - **`66` compiled SM121a kernels, `0` warnings:** **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** and **`LDL = 0`, `STL = 0`** across all `66` kernels (`TOTAL_KERNELS=66 TOTAL_SPILLS=0`, `PTXAS_ZERO_WARNINGS_AND_ZERO_SPILLS_OK`).
  - **`routed_proj_grouped_bk256` (`4` kernels):** **`115–119` registers** (`<1, true>`: `115`, `<2, true>`: `117`, `<1, false>`: `119`, `<2, false>`: `119`), `38,400` bytes SMEM, `LDL = 0`, `STL = 0`, `LDG.E.U8 = 0`, `OMMA.SF.16864 = 96`.
  - **`routed_proj_grouped` (`BK=128` fallback, `4` kernels):** `110–113` registers, `39,936` bytes SMEM, `LDL = 0`, `STL = 0`, `LDG.E.U8 = 0`, `OMMA.SF.16864 = 48`.
  - **`quantize_vec8` (`4` kernels, `K in {1024, 1792, 2048, 4096}`):** `48` registers, `16–64` bytes SMEM, `LDL = 0`, `STL = 0`.
  - **`reduce_topk_inv_vec8` (`2` kernels) & `build_group_worklist` (`2` kernels):** `40` registers each, `LDL = 0`, `STL = 0`.
  - **`routed_proj` (`16` decode kernels):** `38–56` registers (untouched from Wave 5), `LDL = 0`, `STL = 0`, `LDG.E.U8 = 0`, `OMMA.SF.16864 = 5`.
- **Full Detached-Git Strict-CUDA GB10 Receipt (`verify-wave6-final`, Flux `f5w4pUDi6TZ` on `sparklina`, `290.1s`, `EXIT=0`):**
  - Command: `python3 -m pytest --strict-cuda --surface-json /out/surface.json -v --durations=15 tests/test_multi_term_nvfp4.py tests/test_multi_term_nvfp4_cuda.py` (serial, exclusive GB10 on `sparklina`, staged via detached git bundle `repo.bundle` of `d09f700112d1cc4611d10ef725e44a64552eb62d`).
  - Source identity & digests: `commit = d09f700112d1cc4611d10ef725e44a64552eb62d`, `source_identity.verification = "verified"` (`2,166` tracked files verified, `agrees: true`, tree SHA-256 `233de291e46c3841079f0f9c6ca5c82c835c3a06e232e20bec8b6c7737c604d3`), `repo.bundle` SHA-256 `6eba06e52ee0e54c043f72c8b3d67cc15289d2f2eda3a0fdc0cccee5d91b03a5`, `surface.json` SHA-256 `a76087ff5c7a1c7c02410227fe0ed4b4aba8b6cd965f94ff1366a7cf1deb3d01`, `ptxas.log` SHA-256 `23c649f7a42771ff303070f0aeded9841c796246ea9302bb92bcdf529baefcc3`, `sass.txt` SHA-256 `a76d1b5f37cba53bd7e6fa75eed6ba35dcc330871e91afa18a3446e7b4844764`.
  - Population (`verify-wave6-final/surface.json`): `CUDA -- torch 2.13.0+cu130, 1 CUDA device(s), device 0 = NVIDIA GB10`, **`240 passed, 0 failed, 0 skipped, 0 error, 0 uncollected, 189 CUDA-allocating`**, `skip_reasons: {}`.
- **BuildBuddy CPU Receipt (`d09f700112d1cc4611d10ef725e44a64552eb62d`, `dl380g10` Flux job, `--nocache_test_results`):**
  - Runner: `https://app.buildbuddy.io/invocation/beb84d2e-1367-4681-b64e-32583871f350` (`OK`, `success: true`); child tests `https://app.buildbuddy.io/invocation/920d2a87-d62b-4b25-9a75-202652a8f394` (`SUCCESS`, `3/3` passed: `//tests:test_multi_term_nvfp4`, `//tests:test_eval_nvfp4_kl`, `//tests:test_audit_doc_claims`).
- **Post-review comment/test/doc polish:** Zero executable kernel code changed vs `d09f700112d1cc4611d10ef725e44a64552eb62d` (comment-only update in `multi_term_nvfp4.cu`, expanded `quantize_vec8` dispatch & single-code SiLU boundary tests in `tests/test_multi_term_nvfp4_cuda.py`, and doc clarifications above); the amended `HEAD` commit is re-verified by fresh detached-git `--strict-cuda` on `sparklina` and uncached BuildBuddy CPU (`//tests:test_multi_term_nvfp4`, `//tests:test_eval_nvfp4_kl`, `//tests:test_audit_doc_claims`, `//tests:test_issue_refs`).
