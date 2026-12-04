# gfx1201 served cells on LFM2.5-8B-A1B (Contract v82, #2422)

Date: 2026-12-04. Device: AMD Radeon RX 9070 XT (`gfx1201`, RDNA4, 16 GiB) on celestia.
Image: `192.168.1.107:5000/prismaquant/vllm-rocm@sha256:0461258dfe253a3e0baca9c62804a4b41a21ab445b2624b6fca0d51711e14000` (vLLM 0.30.0.dev0, torch 2.11.0+rocm7.2.4).
Model: `/mnt/shared/models/LFM2.5-8B-A1B-BF16` (`Lfm2MoeForCausalLM`; 38 Tessera modules: 16 dense, 22 routed MoE with 32 experts and top-4). TP1, `TESSERA_SERVE_MODE=resident`.
Raw run directory: `/mnt/shared/tessera-runs/v82-gfx1201-lfm25/`. The receipts that the contract reads are copied into `experiments/results/lfm25_gfx1201_*` and `docs/measurements/numerics/`.

The v82 cells grade `route_only`. The KL below is measured but is not an `evidence.kl` entry: its scorer (`qualify_gfx1201_arm.py` in the run directory) is not in this repository, and no cell may claim a full-vocabulary grade until one is. Whether to promote it is a decision for Rob.

## Served KL against a BF16 teacher

Teacher-forced scoring of 8 windows x 511 targets (4088 positions) from `gate_ids.safetensors` (sha256 `f3f336dc...111f`), by `scripts/qualify_gfx1201_arm.py` in the run directory (sha256 `ca4aa566cf0cc65f5ed403bcc7fb46e663785a02eec0b11b7a88c3c834b54717`, `measure_kl_and_ppl`). It takes the student log-softmax in float64 over all 128000 logits and reads float64 teacher log-probabilities (`teacher_bf16_gfx1201/window_*.npy`, shape 511 x 128000). The receipts themselves record neither precision; the scorer source is the evidence for it. The celestia teacher is the unquantized checkpoint served in the same image; the GB10 teacher is the Stage 4 BF16 teacher. This is prefill (`batch` regime) scoring; no decode-regime KL was scored.

KL(T||S) is `kl_teacher_to_student` = sum p_T (log p_T - log p_S); KL(S||T) is `kl_student_to_teacher`. Means over positions.

| Arm | Family / activation | q256 | Mode | Positions | KL(T||S) celestia | KL(S||T) celestia | p99 KL(T||S) | Top-1 agree | KL(T||S) GB10 | PPL | Sampler anchors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16_r1024 | TESSERA_BF16_K1 / bf16_unquantized | 1024 | eager | 4088 | 0.2071 | 0.2080 | 1.577 | 0.781 | 0.2116 | 51.93 | 8/8 |
| bf16_r1024 | TESSERA_BF16_K1 / bf16_unquantized | 1024 | hipgraph | 1022 | 0.1955 | 0.2039 | 1.317 | 0.782 | 0.1995 | 44.56 | 2 ok |
| fp8_t1_r1024 | TESSERA_E4M3_K1 / fp8_per_token_dynamic | 1024 | eager | 4088 | 0.2326 | 0.2314 | 1.755 | 0.760 | 0.2352 | 50.79 | 8/8 |
| fp8_t1_r1024 | TESSERA_E4M3_K1 / fp8_per_token_dynamic | 1024 | hipgraph | 1022 | 0.2216 | 0.2194 | 1.678 | 0.767 | 0.2222 | 43.26 | 2 ok |
| fp8_t2_r1024 | TESSERA_E4M3_K1 / e4m3_per_row_unfloored_t2 | 1024 | eager | 4088 | 0.1972 | 0.1945 | 1.613 | 0.794 | 0.1941 | 49.53 | 8/8 |
| fp8_t2_r1024 | TESSERA_E4M3_K1 / e4m3_per_row_unfloored_t2 | 1024 | hipgraph | 1022 | 0.1873 | 0.1876 | 1.662 | 0.792 | 0.1937 | 39.79 | 2 ok |
| nvfp4_t1_r896 | TESSERA_E2M1_K2 / e2m1_group16_ue4m3_static | 896 | eager | 4088 | 0.4225 | 0.4227 | 2.554 | 0.695 | 0.4191 | 53.43 | 8/8 |
| nvfp4_t1_r896 | TESSERA_E2M1_K2 / e2m1_group16_ue4m3_static | 896 | hipgraph | 1022 | 0.4281 | 0.4380 | 2.694 | 0.686 | 0.4229 | 52.15 | 2 ok |

The HIP-graph rows score 2 windows (1022 positions), not 8. They are a screen, not the cell metric.

## priced == served

Live resident bytes from `quant_method.resident_tensors` and registered scale buffers, compared module by module with the manifest price.

| Arm | Mode | Modules matched | Priced bytes | Served bytes | Delta |
|---|---|---|---|---|---|
| bf16_r1024 | eager | 38/38 | 5,026,757,816 | 5,026,757,816 | 0 |
| bf16_r1024 | hipgraph | 38/38 | 5,026,757,816 | 5,026,757,816 | 0 |
| fp8_t1_r1024 | eager | 38/38 | 4,991,663,288 | 4,991,663,288 | 0 |
| fp8_t1_r1024 | hipgraph | 38/38 | 4,991,663,288 | 4,991,663,288 | 0 |
| fp8_t2_r1024 | eager | 38/38 | 4,991,663,288 | 4,991,663,288 | 0 |
| fp8_t2_r1024 | hipgraph | 38/38 | 4,991,663,288 | 4,991,663,288 | 0 |
| nvfp4_t1_r896 | eager | 38/38 | 3,987,577,104 | 3,987,577,104 | 0 |
| nvfp4_t1_r896 | hipgraph | 38/38 | 3,987,577,104 | 3,987,577,104 | 0 |

## Construction

`docs/measurements/construction/lfm25-8b-a1b-vllm-rocm714-gfx1201.json` is the `Lfm2MoeForCausalLM` construction census in this image (the file name follows the image tag). It derives the same `offered` and `never_offered` modules as the active GB10 receipt `lfm25-8b-a1b-eugr-0281rc1.json`, so the contract's construction block does not change.

## Route census and live route telemetry

| Arm | Census | Verdict | Prefill decoders | Decode decoders | Live fallbacks (eager / HIP graph) |
|---|---|---|---|---|---|
| bf16_r1024 | `lfm25_gfx1201_bf16_r1024_eager_census.json` (sha256 `4ce6c1441650`, tessera `c26e6db36`) | served | {'native_rdna_regdirect_dense_bf16': 16, 'native_rdna_regdirect_routed_bf16': 22} | {'native_rdna_regdirect_dense_bf16': 16, 'native_rdna_regdirect_routed_bf16': 22} | 0/0 |
| fp8_t1_r1024 | `lfm25_gfx1201_fp8_t1_r1024_eager_census.json` (sha256 `2f0fa76564e3`, tessera `fb0b04a2e`) | served | {'native_rdna_regdirect_dense_e4m3': 16, 'native_rdna_regdirect_routed_e4m3': 22} | {'native_rdna_regdirect_dense_e4m3': 16, 'native_rdna_regdirect_routed_e4m3': 22} | 0/0 |
| fp8_t2_r1024 | `lfm25_gfx1201_fp8_t2_r1024_eager_census.json` (sha256 `43ba85a7b71a`, tessera `197847323`) | served | {'native_rdna_regdirect_dense_e4m3_t2': 16, 'native_rdna_regdirect_routed_e4m3_t2': 22} | {'native_rdna_regdirect_dense_e4m3_t2': 16, 'native_rdna_regdirect_routed_e4m3_t2': 22} | 0/0 |
| nvfp4_t1_r896 | `lfm25_gfx1201_nvfp4_t1_r896_eager_census.json` (sha256 `a48c5474a50a`, tessera `fb0b04a2e`) | served | {'native_rdna_regdirect_dense_e2m1': 16, 'native_rdna_regdirect_routed_e2m1': 22} | {'native_rdna_regdirect_dense_e2m1': 16, 'native_rdna_regdirect_routed_e2m1': 22} | 0/0 |

The census commits are pre-rebase commits of the #2422 branch. They stay fetchable on `origin/tessera-2422-v82-receipt-commits` (head `197847323`), whose ancestry holds all three.

The census tool attests eager execution only. A HIP-graph serve replays decode batches that the Python route telemetry does not observe, so v82 mints no `full_replay` cell.

## Arithmetic numerics

The RX 9070 XT passed all 60 arithmetic cases in the pinned ROCm 7.2.4 image.
The `tessera.numerics_summary.v2` receipt records 32 passes across 16 cells and zero withdrawn rungs.
The independent CPU E2M1 quantizer matched the packed codes and scale bytes in all six input checks and all three fused checks.
All three routed down-projection sums fell within the propagated end-to-end FP64 intervals.

The native C++ planner returned the following values across measured configurations.
The raw receipt gives each launch's exact settings.

| Operator | Projection | `k_split` | `superblock_width` |
|---|---|---|---|
| BF16 | `dense` | 4 | n/a |
| BF16 | `gate_up` | 1 | 16, 32 |
| BF16 | `down` | 1 | 16, 32, 64 |
| E2M1 | `dense` | 4, 8 | n/a |
| E2M1 | `gate_up` | 1 | 16, 32 |
| E2M1 | `down` | 1, 2 | 16, 32, 64 |
| E4M3 | `dense` | 2, 4, 8, 16 | n/a |
| E4M3 | `gate_up` | 1, 2 | 16, 32 |
| E4M3 | `down` | 1, 2 | 16, 32, 64 |
| E4M3_T2 | `dense` | 1, 2, 4, 8, 16 | n/a |
| E4M3_T2 | `gate_up` | 1, 2 | 8, 16 |
| E4M3_T2 | `down` | 1, 2 | 8, 32 |

| Receipt or source | SHA-256 |
|---|---|
| `docs/measurements/numerics/gfx1201_v82_summary.json` | `e8f364884ec674c3138d7bf201b0dbc9110deeee058663ab6b5efd991a12fd9a` |
| `experiments/results/lfm25_gfx1201_v82_numerics_raw_receipt.json` | `113b6ae7aab29079d943bda5c15c11a901d7dbacb2b68d2734088b901a63c116` |
| `scripts/measure_gfx1201_numerics_v2.py` in the raw run directory | `cdb5b4f7fd8ae5332727634047036088fbd0fe7fbf6e0d18d0d2eba21efc2395` |
| Serving source at `518a221be6392173e4e10939929b4e2e01b93f1a` | `edaf3523ed4928faa771d73f9a58f7154c7ee594c55528ca186733fcc089ff13` |
| `docs/measurements/numerics/pass-rule.md` | `493092df16eae258d1a224c50a031788e5ec91d24c08634a68f48c13ecf4a7fd` |

The silicon arithmetic receipt is `docs/measurements/numerics/gfx1201_wmma_arith_receipt.json`.

## Step throughput (in-process engine)

Aggregate step throughput is `1000 × total_tokens / sum(step_ms)` across 16 timed repetitions at each shape (`M1`..`M8` decode, `M512`/`M2048` prefill).

| Arm | Mode | M1 | M4 | M8 | M512 | M2048 |
|---|---|---|---|---|---|---|
| bf16_r1024 | eager | 58.8 | 198.0 | 299.7 | 4192.2 | 6387.5 |
| bf16_r1024 | hipgraph | 89.9 | 239.4 | 374.8 | not run | not run |
| fp8_t1_r1024 | eager | 59.3 | 231.0 | 395.8 | 9380.3 | 12627.7 |
| fp8_t1_r1024 | hipgraph | 57.8 | 195.8 | 363.3 | not run | not run |
| fp8_t2_r1024 | eager | 57.6 | 227.5 | 354.4 | 5956.7 | 7011.2 |
| fp8_t2_r1024 | hipgraph | 56.3 | 197.5 | 359.8 | not run | not run |
| nvfp4_t1_r896 | eager | 57.6 | 219.7 | 400.5 | 5880.4 | 7531.7 |
| nvfp4_t1_r896 | hipgraph | 108.4 | 303.4 | 463.1 | not run | not run |

## Served-request latency: 128 prompt + 128 output tokens

`vllm serve` per arm and mode with the qualification engine arguments (max_model_len 1024, max_num_seqs 8, gpu_memory_utilization 0.70, no prefix caching, no chunked prefill, no async scheduling), measured by `tools/served_generation_client.py` at L=128, c in {1, 4}, 1 warmup + 5 trials, temperature 0, `ignore_eos`. The two concurrency settings used 24 distinct prompts from a pool of 32 KL corpus slices of 128 tokens each. Values are medians over measured requests (TTFT, TPOT) or token gaps (ITL). J/token uses trapezoidal integration between consecutive interior `power1_average` samples, divided by measured output tokens. The two unsampled edges total 36.2 to 147.0 ms per cell.

| Arm | Mode | c | TTFT ms (median / p90) | ITL ms (median / p90) | TPOT ms | Output tok/s | J/token | Complete |
|---|---|---|---|---|---|---|---|---|
| bf16_r1024 | eager | 1 | 58.7 / 61.8 | 17.16 / 17.35 | 17.22 | 58.1 | 2.641 | True |
| bf16_r1024 | eager | 4 | 155.7 / 179.5 | 22.81 / 23.76 | 22.92 | 169.0 | 1.151 | True |
| bf16_r1024 | hipgraph | 1 | 58.5 / 62.5 | 10.85 / 10.93 | 10.86 | 92.1 | 2.037 | True |
| bf16_r1024 | hipgraph | 4 | 155.9 / 159.2 | 19.26 / 20.21 | 19.50 | 197.4 | 1.067 | True |
| fp8_t1_r1024 | eager | 1 | 34.4 / 35.2 | 16.51 / 16.68 | 16.53 | 60.5 | 2.381 | True |
| fp8_t1_r1024 | eager | 4 | 81.5 / 83.2 | 16.90 / 17.11 | 17.05 | 231.0 | 0.887 | True |
| fp8_t1_r1024 | hipgraph | 1 | 35.1 / 35.5 | 8.78 / 8.86 | 8.78 | 113.9 | 1.662 | True |
| fp8_t1_r1024 | hipgraph | 4 | 82.2 / 82.9 | 12.64 / 12.97 | 12.74 | 306.7 | 0.784 | True |
| fp8_t2_r1024 | eager | 1 | 40.3 / 40.6 | 16.82 / 16.97 | 16.84 | 59.4 | 2.452 | True |
| fp8_t2_r1024 | eager | 4 | 108.5 / 109.8 | 17.20 / 17.40 | 17.46 | 224.5 | 0.899 | True |
| fp8_t2_r1024 | hipgraph | 1 | 40.6 / 41.0 | 8.83 / 8.91 | 8.83 | 113.2 | 1.677 | True |
| fp8_t2_r1024 | hipgraph | 4 | 108.9 / 109.7 | 12.61 / 12.93 | 12.82 | 303.2 | 0.792 | True |
| nvfp4_t1_r896 | eager | 1 | 41.6 / 42.1 | 17.38 / 17.67 | 17.43 | 57.4 | 2.714 | True |
| nvfp4_t1_r896 | eager | 4 | 107.2 / 108.3 | 18.74 / 19.10 | 18.77 | 207.5 | 1.056 | True |
| nvfp4_t1_r896 | hipgraph | 1 | 41.7 / 42.2 | 9.01 / 9.09 | 9.01 | 110.9 | 1.876 | True |
| nvfp4_t1_r896 | hipgraph | 4 | 107.6 / 108.4 | 13.71 / 14.14 | 13.82 | 282.5 | 0.931 | True |

Raw client receipts (every token arrival; not in the repository): `ttft_itl/bf16_r1024_eager.json` sha256 `ef7b56bb782da936`; `ttft_itl/bf16_r1024_hipgraph.json` sha256 `a9417d699b66cc90`; `ttft_itl/fp8_t1_r1024_eager.json` sha256 `40f5db4791ed2f0a`; `ttft_itl/fp8_t1_r1024_hipgraph.json` sha256 `5c26c0d752bbc631`; `ttft_itl/fp8_t2_r1024_eager.json` sha256 `6ad19c19cb1da796`; `ttft_itl/fp8_t2_r1024_hipgraph.json` sha256 `a9aea8dd8b46f4d4`; `ttft_itl/nvfp4_t1_r896_eager.json` sha256 `3b8948457af34dc6`; `ttft_itl/nvfp4_t1_r896_hipgraph.json` sha256 `0724305a817380a0`; prompts `ttft_itl/prompts.json` sha256 `736f02176ecb3e19`.

In some c=4 trials (for example `bf16_r1024` eager) the scheduler prefilled one request alone before the other three, so that cell's TTFT spread is measured queueing, not noise.

**Open discrepancy.** For both FP8 arms the in-process HIP-graph step throughput at M1 (table above) equals eager, while the served HIP-graph decode is about twice as fast; for BF16 and NVFP4 the two instruments agree. The served numbers come from the later runs. The cause of the FP8 in-process HIP-graph figure is not found, so do not read it as a graph result.

## Not measured

- Decode-regime KL: the eight decode cells grade `route_only`.
- HIP-graph route attestation: no `full_replay` cell is minted.
- TP > 1 serving and expert parallelism on gfx1201 (the numerics cover TP2 cuts of E4M3 arithmetic only).
- gfx1151.
- A ROCm activation-quantizer attestation for `fp8_per_token_dynamic` and `e2m1_group16_ue4m3_static` on gfx1201: only `e4m3_per_row_unfloored_t2` has one. The validator does not require it.
- One vLLM version string: the census `versions.vllm` (and the cells) read `0.30.0.dev0`; the in-image activation-quantizer receipt reads `0.30.0.dev0+rocm714`. Both are what the image reported to the two tools.

## Incident

The 09:04 UTC numerics run and the bf16 HIP-graph rerun failed with `hipErrorInvalidImage` and `hipErrorInvalidValue`. The GPU was healthy: the bind-mounted `HOME` and `TMPDIR` directories of the run cache were missing, and `torch.ones(device='cuda')` failed in that environment only. After the directories were made again, both runs passed. The failed receipt is kept as `arms/bf16_r1024/hipgraph_receipt.failed-missing-tmpdir.json`.
