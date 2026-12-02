# NVFP4 Wave 4: Native GPU-Routed MoE, CUDA Graphs, and Live vLLM Serving on GB10

Date: 2026-12-02
Host: `sparky` (NVIDIA GB10, `sm_121a`)
Container image: `localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a` (vLLM `0.30.1rc1.dev336+gaf5b4857e.d20260929`, PyTorch `2.13.0+cu130`)
Campaign directory: `/mnt/shared/flux-jobs/tessera-nvfp4-wave4-r1`
Matched NVFP4 checkpoint: `/mnt/shared/flux-jobs/tessera-nvfp4-vllm-4Q4qCNlO/stock2/lfm-nvfp4` (23 safetensors files, `5,794,624,752` bytes; `identity/checkpoint.sha256` SHA-256 `3aa07720af110d46287d2e824fe54e3d414d5590620d8aca751c472e1ac7e909`)

## 1. Root Cause and Fail-Closed Fix for [Issue 1950](https://github.com/RobTand/tessera/issues/1950)

Live vLLM serving of `LFM2.5-8B-A1B` (`24` layers: `2` dense, `22` MoE with `hidden_size=2048`, `moe_intermediate_size=1792`, `num_experts=32`, `top_k=4`, and `18` `ShortConv` layers) previously failed during CUDA graph capture at `multi_term_nvfp4.cu:86` (`quantize_row: Assertion x must be finite failed`, Flux jobs `f5rciTThais` and `f5rci7YoECF`).

Upstream vLLM source inspection, an isolated GB10 reproducer, and a single-variable live A/B identify **two upstream vLLM `ShortConv` uninitialized-output mechanisms** (not observed via nonfinite MoE input records in diagnostic runs `f5rxqMBPM1Z` and `f5rzLmay5Sw`: both completed CUDA graph capture, with the last capture pass logged as `Graph capturing finished in 2 secs` and `in 63 secs`; `f5rxqMBPM1Z` printed `SERVER_READY`, and `f5rzLmay5Sw` logged `Application startup complete` and then shut down without `SERVER_READY`; all `748` MoE-input records were finite, and the single nonfinite record was an unwritten ShortConv `pre_out` buffer):

1. **Case A — Documented upstream null-block padding behavior in `causal_conv1d_fn` / `ShortConv` (`vllm/model_executor/layers/mamba/ops/causal_conv1d.py:143-149, 558, 834-840`; `short_conv.py:340`):**
   - `causal_conv1d_fn` allocates `out = torch.empty_like(x)`. Both `_causal_conv1d_fwd_kernel` and `_causal_conv1d_update_kernel` return early on `conv_states_input_coord == null_block_id` (`0`, documented upstream as `"null block (padding)"`) without writing `out`.
   - In `Lfm2MoeShortConvDecoderLayer.forward`, `output = torch.empty_like(hidden_states)` is allocated, and `ShortConv.forward_cuda` writes only `output[:num_actual_tokens]`.
   - During `profile_cudagraph_memory` (`cudagraph_utils.py:729, 747, 870, 908`), vLLM runs dummy capture batches (`M=8`, `state_indices_p=[0,0,0,0]`, `is_padding=[True]*8`). Recycled caching-allocator memory from the preceding 512-token `profile_run` can hold NaN/Inf floats; `ffn_norm` (`RMSNorm`) then spreads NaNs across all `2048` elements of those padded rows before MoE entry.
   - **Evidence basis:** Upstream vLLM source inspection plus standalone GB10 reproducer `f5s5fxzKZQB` (`diag-conv1d-v2/stdout`), where poisoning the CUDA caching allocator with NaNs and invoking `causal_conv1d_fn` with `cache_indices=[0,0,0,0]` (`NULL_BLOCK_ID`) returned `finite_rows=[False]*8, nan_counts=[2048]*8`, while valid slots `[1,2,3,1]` returned `finite_rows=[True]*8, nan_counts=[0]*8`.
2. **Bug B — Discarded `ShortConv.forward_cuda` profile-run result while `is_padding=False` (`vllm/model_executor/layers/mamba/short_conv.py:253-258`; `model_runner.py:1800, 1858-1862`):**
   - During `is_profile=True` dummy runs (`profile_run` and `flashinfer_autotune` in `kernel_warmup.py:365`), `model_runner.py:1800` sets `is_padding=False` while `model_runner.py:1858` omits `MambaSpec` metadata (`attn_metadata is None`).
   - `ShortConv.forward_cuda` (`short_conv.py:253-258`) computes `contextualized_states` and executes `return contextualized_states` instead of copying into the in-place `output` tensor expected by `vllm::short_conv`, leaving `torch.empty_like(hidden_states)` uninitialized after 82 s of CUDA graph capture frees allocator buffers.
   - **Evidence basis:** Upstream vLLM source inspection plus a single-variable live A/B (1 run each): without the profile-only copy wrapper, `f5sPGmxmnzs` (`routed-t2-graph/server.log`) completed `4/4` piecewise and `2/2` full CUDA graph captures in `82 s`, then logged a generic asynchronous `cudaErrorAssert` in `kv_block_zeroer.warmup` immediately after `Running FlashInfer autotune with 512 tokens` (with no kernel assertion text printed); adding the profile-only `output.copy_(res)` wrapper in `19496631` produced clean startup and serving in `f5sSFPCv2Ph`.

**Principled fail-closed fixes (active tokens never suppress nonfinite checks):**
- `multi_term_nvfp4.cu` / `multi_term_nvfp4.py` accept an optional `[M]` CUDA `bool` `is_padding` mask on `nvfp4_multi_term_routed_moe` (fed from vLLM's static `get_forward_context().is_padding` buffer). Active (`False`) rows unconditionally enforce `CUDA_KERNEL_ASSERT(isfinite(...) && "x must be finite")`; padded (`True`) rows skip reading `x`, routing tables, and weights, and emit exact zeros.
- `experiments/fp4_reeval/vllm_worker/expert_hook.py` wraps `ShortConv.forward_cuda` so that **only** when the original method returns a non-`None` tensor (`attn_metadata is None`, profile-only path), it copies that finite result into `output` (`output.copy_(res)`). Live prefill, decode, and CUDA-graph paths always have `attn_metadata is not None` and remain untouched.

## 2. Native GPU-Routed Multi-Term NVFP4 MoE Kernels

`nvfp4_multi_term_routed_moe` (`src/tessera/serving/csrc/multi_term_nvfp4.cu`, `src/tessera/multi_term_nvfp4.py`) eliminates all `22` per-step GPU-to-CPU `topk_ids.unique().tolist()` synchronizations, per-expert `torch.where` loops, redundant input quantizations, and BF16 `index_add_` accumulation drift:

- **Register-resident quantizer (`quantize_pairs<K, Lanes, SwiGLU>`):** Extended to `K in {1024, 1792, 2048, 4096}` (covering LFM's `H=2048` and `I=1792`), with a fused `SwiGLU=true` specialization that reads `w13_out [R, 2*N]` from L2, computes `silu(gate)*up` to BF16 in registers, and quantizes all `T` residual planes in one launch.
- **Zero-sync GPU routing & unified single-stream `routed_proj`:** `build_expert_worklist` groups active routes per expert on GPU and splits each expert into chunks of at most `capacity(T)` (`16` for `T=1`, `8` for `T=2`, `4` for `T=3,4`), so every route executes all `T` terms for `1 <= M <= 65535` (refusing `m > 65535` by name before launch). A direct `M=1` specialization (`fast_m1`) skips `build_expert_worklist`. Both `w13` (`2*N` rows) and `w2` (`K` rows) share one single-stream 8-row `routed_proj` kernel with early `if (col >= n) return;` guard before prefetch (Wave 3 N2) and `cp.async.bulk.prefetch.L2.global` for `T <= 2`.
- **Deterministic FP32 top-k reduction & GPU-side attestation (`reduce_topk`):** Accumulates across `s = 0..top_k-1` in FP32 before rounding once to BF16, and optionally atomically updates a `[4]` CUDA `int64` `call_counter` (`[active_calls, active_tokens, active_token_terms, all_padded_calls]`) inside both eager and full CUDA graph replays with zero host sync or disk I/O.

### `ptxas` and SASS Audit (`37d244bd`, Flux `f5stMaHqh8j`; prior `5cb06b3c`, Flux `f5sJLRrRJCF`)

Built on GB10 (`sm_121a`) with `-O3 --fmad=false -Xptxas=-v` (`verify-b567-v2/ptxas.log`, `verify-b567-v2/sass.txt`):
- **Spills / stack frame:** **0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads** across all `36` compiled SM121a kernels.
- **Local memory instructions:** `LDL = 0`, `STL = 0` across all `36` kernels.
- **Projection kernels (`6` `projection` + `16` `routed_proj` = `22` kernels):** `LDG.E.U8 = 0`, `OMMA.SF.16864 = 5` in every single projection kernel (`38–58` registers).

### Isolated LFM Layer Microbenchmark (`H=2048, I=1792, E=32, top_k=4`)

Measured on `sparky` (GB10 copy bandwidth ceiling `242.1–242.4 GB/s`) comparing the old `e119c8b6` Python expert loop, the initial Wave 4 fused-`w13_swiglu` prototype (`a8ea9c13`, Flux `f5sDgmZfxTq`), and the unified single-stream `routed_proj` + fused SwiGLU quantize implementation (`5cb06b3c`, Flux `f5sJLRrRJCF`). Cold-L2 timings flush L2 with `flush_buf.zero_()` (`128 MB`) before each timed call (a write-based flush that leaves dirty L2 lines evicted by the subsequent read):

| Case | Unique experts (v1 / v2) | Old Python loop (µs) | Initial `routed_w13_swiglu` graph (µs / GB/s) | Unified `routed_proj` graph (µs / GB/s) | % Copy BW (unified) | Speedup vs old |
|---|---:|---:|---:|---:|---:|---:|
| `M=1, T=1` | 4 / 4 | 578.50 | 243.74 / 101.64 | **210.64 / 117.61** | 48.5% | **2.75×** |
| `M=1, T=2` | 4 / 4 | 558.18 | 233.38 / 106.15 | **220.90 / 112.15** | 46.3% | **2.53×** |
| `M=4, T=1` | 12 / 14 | 1727.17 | 484.54 / 153.38 | **479.28 / 180.90** | 74.6% | **3.60×** |
| `M=4, T=2` | 12 / 14 | 1635.04 | 487.14 / 152.56 | **486.14 / 178.35** | 73.6% | **3.36×** |
| `M=8, T=1` | 19 / 23 | 2745.02 | 683.71 / 172.10 | **707.33 / 201.38** | 83.1% | **3.88×** |
| `M=8, T=2` | 19 / 23 | 2624.19 | 687.84 / 171.07 | **720.61 / 197.67** | 81.5% | **3.64×** |

**Routing-draw confound between v1 (`a8ea9c13`) and v2 (`5cb06b3c`):** The `M=4` and `M=8` bandwidth numbers above are not an unconfounded comparison of kernel unification. Run v1 (`f5sDgmZfxTq`) generated routes via `topk` (`12` unique experts / `74.32 MB` at `M=4`; `19` unique experts / `117.67 MB` at `M=8`), whereas run v2 (`f5sJLRrRJCF`) generated routes via `randperm` (`14` unique experts / `86.70 MB` at `M=4`; `23` unique experts / `142.44 MB` at `M=8`). Wall latency was effectively flat at `M=4, T=2` (`487.14 → 486.14 µs`) and higher at `M=8, T=2` (`687.84 → 720.61 µs`), while at matched `M=1` (4 unique experts in both runs) latency improved (`233.38 → 220.90 µs` for `T=2`, `243.74 → 210.64 µs` for `T=1`). CUPTI stage timings in `f5sJLRrRJCF` measured `quantize_pairs<2048,1024,false> = 4.5 µs`, `build_expert_worklist = 4.1 µs`, `quantize_pairs<1792,896,true> = 4.0–4.5 µs`, and `reduce_topk = 2.0 µs`.

## 3. Live End-to-End vLLM HTTP Serving on GB10 (`sparky`)

All serving arms ran exclusively on `sparky` (`slot/[core=4;memory=64;gpu=4]`, `fv1e` drained during each job and undrained immediately after `clean`) using the identical `5,794,624,752`-byte NVFP4 shards (`--max-model-len 1024 --max-num-batched-tokens 512 --max-num-seqs 4 --gpu-memory-utilization .35 --enable-prefix-caching --enable-prompt-tokens-details --max-logprobs 20`). All routed live serving arms ran from commit `19496631`; `experiments/fp4_reeval/vllm_worker/expert_hook.py` is unchanged after `19496631`.

> **Activation-scale confound disclosure:** Stock FlashInfer CUTLASS W4A4 reads the static uncalibrated checkpoint input divisor `896` across all `2,112` expert input scales (clipping activations above `3.0`). Both `Routed T1` and `Routed T2` ignore `*_input_global_scale`, compute dynamic per-row global scales inside the multi-term quantizer, and accumulate top-k expert outputs in FP32 before BF16 conversion. Consequently, `Routed T2 vs Routed T1` is the unconfounded 2-term vs 1-term ablation, whereas `Stock W4A4 vs Routed T1/T2` combines both kernel and input-scaling differences.

### Quality (256 Decoded WikiText Positions, `cached_tokens = prompt_length - 1`)

Scored via `kl_tool.py compare` against the matched `bf16-eager` (`f5rUQHLsGf9`) and `bf16-graph` (`f5rXgfbU3kb`) teachers on `sparky` (top-20 teacher-student intersection lower bound, plus common top-20 support across teacher and all three students). Compare and statistics Flux jobs: `f5sYCqaDmCb` (`compare-all`, which exited 1 in its trailing inline stats block on `KeyError: 'per_position_kl_lb'` after all 6 `kl_tool.py compare` JSON files completed cleanly), `f5sb4JXGh4T` (`compare-ctrls`, exited 0), and `f5sYeQQ9S8P` (`paired-stats-v2`, exited 0):

| Mode | Student arm | Flux job | Mean KL lower bound | Top-1 agreement | Teacher tail mass | Common-support KL |
|---|---|---|---:|---:|---:|---:|
| Eager | Stock W4A4 (`e119c8b6`) | `f5raCemWH1R` | 0.195269 | 75.39% | 16.41% | 0.184280 |
| Eager | Stock W4A4 (same-session ctrl) | `f5sZZFzkMrF` | 0.186641 | 72.27% | 16.42% | — |
| Eager | Old `T1` (`e119c8b6`) | `f5raDCeEqRR` | 0.176663 | 76.17% | 14.59% | — |
| Eager | Old `T2` (`e119c8b6`) | `f5raCxH3o3d` | 0.074474 | 81.64% | 13.49% | — |
| Eager | **Routed `T1` (Wave 4)** | `f5sWZr9vhio` | 0.119826 | 74.61% | 14.40% | 0.111950 |
| Eager | **Routed `T2` (Wave 4)** | `f5sVJBLCbX5` | **0.072638** | **83.98%** | **13.50%** | **0.065914** |
| Graph | Stock W4A4 (`e119c8b6`) | `f5rchmFf4ST` | 0.207828 | 73.44% | 16.47% | 0.196486 |
| Graph | Stock W4A4 (same-session ctrl) | `f5sYDyYfoYb` | 0.198769 | 73.44% | 16.46% | — |
| Graph | **Routed `T1` (Wave 4)** | `f5sTxZdmN1m` | 0.177161 | 79.30% | 14.38% | 0.113107 |
| Graph | **Routed `T2` (Wave 4)** | `f5sSFPCv2Ph` | **0.075660** | **79.69%** | **13.49%** | **0.067132** |

Paired across the 8 chunks (32 scored positions per chunk, `paired-stats-v2/summary.json`, Flux `f5sYeQQ9S8P`):
- **Graph mode (`bf16-graph` teacher):** `Routed T2` is lower than `Routed T1` in **8/8 chunks** on both per-student (`−0.101501`, `t = −17.24`) and common top-20 support (`−0.045975`, `t = −6.83`), and lower than `Stock W4A4` in **8/8 chunks** on both per-student (`−0.132168`, `t = −3.61`, **−63.6%** KL, **+6.25 pp** Top-1) and common support (`−0.129354`, `t = −4.18`).
- **Eager mode (`bf16-eager` teacher):** `Routed T2` is lower than `Routed T1` in `6/8` chunks (`−0.047189`, `t = −3.11`; common support `−0.046036`, `t = −3.27`) with **+9.37 pp** higher Top-1 (`83.98%` vs `74.61%`), and lower than `Stock W4A4` in **8/8 chunks** (`−0.122632`, `t = −3.42`, **−62.8%** KL, **+8.59 pp** Top-1).

### Live HTTP Streaming Throughput and NVML Energy (`128` prompt + `128` output tokens, EOS ignored)

| Mode | Server | M | Output tok/s | TTFT ms | ITL ms | Mean W | tok/J | Flux job |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Eager | BF16 (`e119c8b6`) | 1 | 56.11 | 78.28 | 17.34 | 21.28 | 2.637 | `f5rUQHLsGf9` |
| Eager | BF16 (`e119c8b6`) | 4 | 121.72 | 147.65 | 31.91 | 20.13 | 6.046 | `f5rUQHLsGf9` |
| Eager | Stock W4A4 (`e119c8b6`) | 1 | 85.96 | 33.10 | 11.46 | 23.09 | 3.723 | `f5raCemWH1R` |
| Eager | Stock W4A4 (`e119c8b6`) | 4 | 261.20 | 62.40 | 14.92 | 23.73 | 11.006 | `f5raCemWH1R` |
| Eager | Stock W4A4 (same-session ctrl) | 1 | 85.82 | 31.89 | 11.49 | 22.81 | 3.762 | `f5sZZFzkMrF` |
| Eager | Stock W4A4 (same-session ctrl) | 4 | 263.62 | 61.92 | 14.78 | 22.39 | 11.772 | `f5sZZFzkMrF` |
| Eager | Old `T1` (`e119c8b6`) | 1 | 44.61 | 182.34 | 21.15 | 18.12 | 2.462 | `f5raDCeEqRR` |
| Eager | Old `T1` (`e119c8b6`) | 4 | 89.99 | 560.11 | 40.38 | 16.50 | 5.455 | `f5raDCeEqRR` |
| Eager | Old `T2` (`e119c8b6`) | 1 | 44.99 | 182.86 | 20.96 | 18.10 | 2.486 | `f5raCxH3o3d` |
| Eager | Old `T2` (`e119c8b6`) | 4 | 90.88 | 557.73 | 39.97 | 16.59 | 5.477 | `f5raCxH3o3d` |
| Eager | **Routed `T1` (Wave 4)** | 1 | **85.36** | 38.88 | **11.50** | 23.69 | **3.603** | `f5sWZr9vhio` |
| Eager | **Routed `T1` (Wave 4)** | 4 | **254.15** | 87.17 | **15.15** | 24.92 | **10.199** | `f5sWZr9vhio` |
| Eager | **Routed `T2` (Wave 4)** | 1 | **83.96** | 48.79 | **11.62** | 23.85 | **3.520** | `f5sVJBLCbX5` |
| Eager | **Routed `T2` (Wave 4)** | 4 | **251.40** | 117.68 | **15.08** | 25.35 | **9.919** | `f5sVJBLCbX5` |
| Graph | BF16 (`e119c8b6`) | 1 | 56.47 | 78.27 | 17.23 | 21.22 | 2.661 | `f5rXgfbU3kb` |
| Graph | BF16 (`e119c8b6`) | 4 | 122.00 | 149.54 | 31.81 | 20.05 | 6.086 | `f5rXgfbU3kb` |
| Graph | Stock W4A4 (`e119c8b6`) | 1 | 86.69 | 32.54 | 11.37 | 22.88 | 3.788 | `f5rchmFf4ST` |
| Graph | Stock W4A4 (`e119c8b6`) | 4 | 265.81 | 62.63 | 14.65 | 21.79 | 12.200 | `f5rchmFf4ST` |
| Graph | Stock W4A4 (same-session ctrl) | 1 | 86.71 | 32.69 | 11.37 | 22.75 | 3.811 | `f5sYDyYfoYb` |
| Graph | Stock W4A4 (same-session ctrl) | 4 | 268.24 | 62.56 | 14.51 | 22.34 | 12.006 | `f5sYDyYfoYb` |
| Graph | **Routed `T1` (Wave 4)** | 1 | **85.65** | 39.07 | **11.46** | 23.50 | **3.645** | `f5sTxZdmN1m` |
| Graph | **Routed `T1` (Wave 4)** | 4 | **257.92** | 87.16 | **14.92** | 24.72 | **10.434** | `f5sTxZdmN1m` |
| Graph | **Routed `T2` (Wave 4)** | 1 | **84.46** | 48.62 | **11.55** | 23.73 | **3.558** | `f5sSFPCv2Ph` |
| Graph | **Routed `T2` (Wave 4)** | 4 | **255.29** | 117.31 | **14.84** | 25.16 | **10.146** | `f5sSFPCv2Ph` |

**Key live serving takeaways (honest wins and remaining gap):**
- **Matched-mode Eager `T2` speedup vs old `T2` (`e119c8b6`):** `Routed T2` Eager achieves **`2.77×`** throughput (`90.88 → 251.40 tok/s`) and **`1.81×`** energy efficiency (`5.477 → 9.919 tok/J`) at `M=4`, and **`1.87×`** throughput (`44.99 → 83.96 tok/s`) and **`1.42×`** energy efficiency (`2.486 → 3.520 tok/J`) at `M=1`.
- **Graph `Routed T2` vs Eager old `T2` (no old Graph baseline exists because `f5rci7YoECF` exited 1 during capture):** `Routed T2` Graph captures all `4/4` piecewise and `3/3` full CUDA graphs (`1 s`, `0.02 GiB` in final capture) and reaches **`255.29 tok/s`** / **`10.146 tok/J`** at `M=4` (**`2.81×`** tok/s and **`1.85×`** tok/J vs Eager old `T2`) and **`84.46 tok/s`** / **`3.558 tok/J`** at `M=1` (**`1.88×`** tok/s and **`1.43×`** tok/J vs Eager old `T2`).
- **Decode ITL vs Stock FlashInfer CUTLASS (single-run observations, 1 run per arm):** At `M=4` Graph, `Routed T2` measured `14.84 ms` ITL (slightly lower than `Routed T1` Graph's `14.92 ms` in this single-run pair) and sits within `0.19–0.33 ms` (`1.3%–2.3%`) of Stock W4A4 Graph (`14.65 ms` / `14.51 ms`), while delivering `−63.6%` KL lower bound and `+6.25 pp` Top-1 agreement.
- **Remaining gap — prefill TTFT (`117.3 ms` vs Stock `62.6 ms` at `M=4`):** **Hypothesis (no live prefill profiler trace was collected):** at `M=4 × 128 = 512` prefill tokens (~64 routes per expert), decode-oriented chunking at `capacity(2)=8` would read each expert's weights ~8× during prefill (~4× for `T1` at `capacity(1)=16`), which would account for both the `117.3 ms` vs `87.2 ms` (`T2` vs `T1`) and `117.3 ms` vs `62.6 ms` (`T2` vs Stock) TTFT delta (and the `~4.8%` end-to-end `tok/s` gap against same-session Stock Graph `268.24 tok/s`). A prefill-specialized grouped GEMM for large `M` is natural follow-on work.

### GPU-Side Execution Counter Attestation (Zero Hot-Path I/O)

Snapshots collected over a local AF_UNIX socket at idle phase boundaries (`after_startup`, `after_kl`, `after_http`) and verified via `experiments/fp4_reeval/route_counts.py`:

| Arm | Mode | Startup padded calls / layer | KL calls / layer | KL active tokens / layer | KL executed token-terms / layer | HTTP calls / layer | HTTP active tokens / layer | HTTP executed token-terms / layer |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Routed `T1` | Eager | 0 | 768 | 8,576 | 8,576 (`1.000×`) | 515 | 2,550 | 2,550 (`1.000×`) |
| Routed `T2` | Eager | 0 | 768 | 8,576 | 17,152 (`2.000×`) | 515 | 2,550 | 5,100 (`2.000×`) |
| Routed `T1` | Graph | 13 | 768 | 8,576 | 8,576 (`1.000×`) | 515 | 2,550 | 2,550 (`1.000×`) |
| Routed `T2` | Graph | 13 | 768 | 8,576 | 17,152 (`2.000×`) | 515 | 2,550 | 5,100 (`2.000×`) |

All `22` routed MoE layers agreed identically in every arm, matching `sum(prompt - cached) = 8,576` exact active tokens across the `512` KL requests (`256` scored one-token decodes, each with `cached_tokens = prompt_length - 1`), and `13` all-padded warmup/capture calls per layer in Graph mode.

## 4. Verification Receipts

### Coordinator Waiver (Branch History)
The coordinator explicitly waived splitting or rewriting earlier commits `a8ea9c13`, `5cb06b3c`, `765020e3`, and `d9b19878` so all live GB10 serving and verification receipts (`a8ea9c13`, `5cb06b3c`, `765020e3`, `19496631`, `f5srAR1gWqu`) remain SHA-bound.

### Pre-Fix Failure Receipts (Rule 8)
- **Routed MoE & pair widths (`259d9295`):**
  - CPU BuildBuddy (`f5s7q3WwES3`): [invocation `cf55695e-3102-451a-b902-2f532766d728`](https://app.buildbuddy.io/invocation/cf55695e-3102-451a-b902-2f532766d728) — `ImportError: cannot import name 'nvfp4_multi_term_routed_moe_reference' from 'tessera.multi_term_nvfp4'`.
  - GB10 CUDA (`f5s9tSzkJkw`, `prefix-cuda-v2/pytest.log`): `quantize_row` failed assertion instead of `quantize_pairs` on `K=1792, 2048`; `ImportError: cannot import name 'nvfp4_multi_term_routed_moe'`; `AssertionError: no routed MoE projection kernels found in SASS`.
- **Unified `routed_proj` SASS & GPU `call_counter` (`32413f3f`):**
  - GB10 CPU+CUDA (`f5sGG4efDXd`, `prefix-unified/stdout`): `TypeError: nvfp4_multi_term_routed_moe_reference() got an unexpected keyword argument 'call_counter'`, `AssertionError: no routed_proj kernels found in SASS`, `TypeError: nvfp4_multi_term_routed_moe() got an unexpected keyword argument 'call_counter'`.
- **Live vLLM GPU counter verifier (`d9d0eb57`):**
  - CPU BuildBuddy (`f5sMSC2iXAf`): [invocation `91d91e93-8664-4ccf-b953-edf281c093a1`](https://app.buildbuddy.io/invocation/91d91e93-8664-4ccf-b953-edf281c093a1) — `ImportError: cannot import name 'verify_gpu_counters' from 'experiments.fp4_reeval.route_counts'`.
- **`m <= 65535` guard, dead `quantize_masked` removal, and `M=64` oracle precision (`b2fce129` / `d9b19878`):**
  - GB10 CPU+CUDA (`f5sqiHiva2B`, `prefix-b567/stdout` on `b2fce129`): `test_quantize_cuda_signature_minimal` failed `assert ('x', 'num_terms', 'is_padding') == ('x', 'num_terms')`; `test_routed_moe_reference_and_padding_mask` failed `DID NOT RAISE <class 'ValueError'>` at `m=65536`; `test_no_dead_quantize_masked_export` failed `assert not True`; `test_routed_moe_refuses_m_above_grid_limit` failed `Regex pattern did not match.` (bare CUDA invalid-configuration launch error instead of `"m must be <= 65535"`).
  - GB10 CUDA (`f5srAR1gWqu`, `verify-b567-v1/pytest.log` on `d9b19878` + `diag-m64-t1`): `test_routed_moe_lfm_m64_parity[1]` failed on one output element, `(38, 445)` (`routed_moe=-21760.0`, `ref=-21888.0`), while `routed_moe` and the unfused GEMM agreed on all `131,072` elements. The diagnostic traced the difference to one down-projection element for row `38`, slot `2`, expert `8`: `y(0,445)` (`fp64=3255.9999999999563`, `ref=3248.0`, `gemm=3264.0`). `37d244bd` updated `nvfp4_multi_term_oracle` to apply global scales after the unscaled FP64 dot, matching the kernel's FP64 epilogue order (`.cu:318`, `:519`).

### Post-Fix Strict-CUDA GB10 Receipt (`37d244bd`, Flux `f5stMaHqh8j`)
- Command: `python3 -m pytest --strict-cuda --surface-json /out/surface.json -v --durations=15 tests/test_multi_term_nvfp4.py tests/test_multi_term_nvfp4_cuda.py` (serial, exclusive GB10 on `sparky`).
- Source & receipt digests: Because `git archive` strips `.git`, `surface.json` records `commit: null` and `source_identity.verification: "unknown"`; the exact tested tree is bound to commit `37d244bdd01889881c905b15db681353d301eaf7` via `verify-b567-v2/checkout.tgz` (SHA-256 `508fcf7198f203269bdba9ce20c21252882948c75dd8ed6677ade8f0efe4b638`) and `verify-b567-v2/surface.json` (SHA-256 `6edcf7ebfeeabcbcb89f95c1490e1ebfbc6c293def62b97e7f830a41ddc55cf3`). (Earlier `5cb06b3c` run `f5sJLRrRJCF` is bound via `verify-unified-v1/checkout.tgz` SHA-256 `9dabad3a6690ad221cd95e8ac3d063f3b9ae9b4593272c77a7dee75ef643a126` and `verify-unified-v1/surface.json` SHA-256 `8028eaaa31464d926fd634da239a04c09f5b971231b03481c4b6303e55083807`.)
- Population: `CUDA -- torch 2.13.0+cu130, 1 CUDA device(s), device 0 = NVIDIA GB10`, **`203 passed, 0 failed, 0 skipped, 0 uncollected, 155 CUDA-allocating`**, `skip_reasons: {}`.
- Kernel source (`src/tessera/serving/csrc/multi_term_nvfp4.cu` and `src/tessera/multi_term_nvfp4.py`) is unchanged after `37d244bd`, and `experiments/fp4_reeval/vllm_worker/expert_hook.py` is unchanged after live-serving commit `19496631`.
