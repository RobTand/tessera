# 2026-12-14 — RDNA A4Fragment Seed Removal (-0.25 bpp) & [word][quartet] 64 B Layout (Experiment E8, #3123)

## Provenance

- **Issue:** `#3123` (W2.4a of `tessera-quant 1.90.0`)
- **Host / GPU:** `celestia` — `AMD Radeon RX 9070 XT` (`gfx1201`, 32 WGPs, wave32), ROCm 7.14 serve image `192.168.1.107:5000/prismaquant/vllm-rocm@sha256:0461258dfe253a3e0baca9c62804a4b41a21ab445b2624b6fca0d51711e14000` (AMD clang 23.0.0git)
- **Flux Job:** `ƒ8KxTH4SLrb` (`-n 1 -c 8 -g 1 -t 10m --requires=host:celestia`, isolated `PROBE_CACHE` per arm)
- **Base Arm (`A`):** `a7b0995415fe15183d818590cfb47144b75d901c` (`rdna_regdirect_a4.cu` sha256 `6288cb6ab4c8c469...`, `rdna_fragment_wire_a4.py` `e0520c5d837c2b15...`)
- **Candidate Arm (`B`):** `37dba0a3ac20b56b6171ad249b5c8d38ea5672fb` (`rdna_regdirect_a4.cu` sha256 `e2b59e1963a63a16...`, `rdna_fragment_wire_a4.py` `9b0b9cf1f742ac1a...`)
- **Not measured here:** End-to-end vLLM served KL / tokens-per-second (this receipt attests ISA resources, exact decode/GEMM bit-parity, resident VRAM pricing, and isolated kernel microbenchmark latency/power on live `gfx1201`).

## ISA & Standalone HIP Qualification (`gfx1201` + cross-compiled `gfx1151`)

- **`check_rdna_regdirect_a4.py --target gfx1201`:**
  - `PASS gfx1201: 180 producer variants passed the ISA and resource checks`
  - `PASS dense and persistent Down, GateUp and GateQuant parity`
  - `PASS 25073583 E2M1 nibbles and BF16 outputs`
  - `0` VGPR spills, `0` SGPR spills, `0` private bytes, `0` static LDS bytes, `wavefront_size=32` across all 180 producer variants, reducers, route kernels, and `gather_rows_kernel` (`L=10..14`).
- **`check_rdna_regdirect_a4.py --target gfx1151 --compile-only`:**
  - `PASS gfx1151: 180 producer variants passed the ISA and resource checks`
  - `0` VGPR spills, `0` SGPR spills, `0` private bytes, `0` static LDS bytes, `wavefront_size=32`.

## Live `gfx1201` Strict-CUDA Pytest Population

- **Command:** `pytest tests/test_rdna_regdirect_a4.py tests/test_rdna_resident_pricing.py tests/test_rdna_serving_dispatch.py tests/test_rdna_index_bounds.py tests/test_rdna_shared_tables.py tests/test_embedding_gather.py --strict-cuda --surface-json ...`
- **Device:** `torch 2.11.0+rocm7.2.4.git5fbd98f3, 1 CUDA device(s), device 0 = AMD Radeon RX 9070 XT` (`torch 2.11.0+rocm7.2.4.git5fbd98f3`)
- **Verdict:** **371 passed / 0 failed / 0 skipped / 0 uncollected** (`cuda_surface.executed` = `52` CUDA-allocating tests).

## Experiment E8 — Clock-Locked 4-Arm Isolated-Cache ABBA (`A1 -> B1 -> B2 -> A2`)

All cases verified `prepared_bytes == resident_bytes == rdna_regdirect_stack_bytes` and bit-exact GPU `dump()` == CPU `decode_a4_fragment()` before timing. `cold_M1` rotates through disjoint GPU weight-pool clones totaling `>= 135 MiB` (`> 2.1x` the `64 MiB` Infinity Cache on `gfx1201`; `>= 160 MiB` on routed cases).

| Case | Seeds Base -> Cand | Total VRAM Base -> Cand (Saved) | Metric | Base A (us) | Cand B (us) | B/A | Pwr A (W) | Pwr B (W) | Energy B/A |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen4_routed_gu_r4_l14` | 4.19 -> 0.52 MB | 42.03 -> 38.36 MB (-8.73%) | `cold_M1` | 43.38 | 42.70 | 0.984x | 88.5 | 95.2 | 1.059x |
| `qwen4_routed_gu_r4_l14` | 4.19 -> 0.52 MB | 42.03 -> 38.36 MB (-8.73%) | `M1` | 51.41 | 50.08 | 0.974x | 88.5 | 81.5 | 0.897x |
| `qwen4_routed_gu_r4_l14` | 4.19 -> 0.52 MB | 42.03 -> 38.36 MB (-8.73%) | `M8` | 180.74 | 175.94 | 0.973x | 88.5 | 81.5 | 0.896x |
| `qwen4_routed_gu_r4_l14` | 4.19 -> 0.52 MB | 42.03 -> 38.36 MB (-8.73%) | `M128` | 294.92 | 286.77 | 0.972x | 88.5 | 81.5 | 0.895x |
| `qwen4_routed_dn_r4_l14` | 2.10 -> 0.07 MB | 21.01 -> 18.97 MB (-9.67%) | `cold_M1` | 33.40 | 34.46 | 1.032x | 106.8 | 109.0 | 1.053x |
| `qwen4_routed_dn_r4_l14` | 2.10 -> 0.07 MB | 21.01 -> 18.97 MB (-9.67%) | `M1` | 35.40 | 35.70 | 1.008x | 103.5 | 109.0 | 1.062x |
| `qwen4_routed_dn_r4_l14` | 2.10 -> 0.07 MB | 21.01 -> 18.97 MB (-9.67%) | `M8` | 125.64 | 125.97 | 1.003x | 106.8 | 109.0 | 1.024x |
| `qwen4_routed_dn_r4_l14` | 2.10 -> 0.07 MB | 21.01 -> 18.97 MB (-9.67%) | `M128` | 199.81 | 195.43 | 0.978x | 106.8 | 109.0 | 0.999x |
| `qwen4_dense_r4_l14` | 0.33 -> 0.00 MB | 3.29 -> 2.97 MB (-9.82%) | `cold_M1` | 42.04 | 42.04 | 1.000x | 54.0 | 54.0 | 1.000x |
| `qwen4_dense_r4_l14` | 0.33 -> 0.00 MB | 3.29 -> 2.97 MB (-9.82%) | `M1` | 41.86 | 41.61 | 0.994x | 54.0 | 54.0 | 0.994x |
| `qwen4_dense_r4_l14` | 0.33 -> 0.00 MB | 3.29 -> 2.97 MB (-9.82%) | `M8` | 42.76 | 42.12 | 0.985x | 54.0 | 54.0 | 0.985x |
| `qwen4_dense_r4_l14` | 0.33 -> 0.00 MB | 3.29 -> 2.97 MB (-9.82%) | `M128` | 136.32 | 127.49 | 0.935x | 54.0 | 54.0 | 0.935x |
| `dsv41_routed_gu_r4_l14` | 11.80 -> 0.33 MB | 118.02 -> 106.55 MB (-9.72%) | `cold_M1` | 315.69 | 303.01 | 0.960x | 225.2 | 266.5 | 1.136x |
| `dsv41_routed_gu_r4_l14` | 11.80 -> 0.33 MB | 118.02 -> 106.55 MB (-9.72%) | `M1` | 352.70 | 345.21 | 0.979x | 166.5 | 61.0 | 0.359x |
| `dsv41_routed_gu_r4_l14` | 11.80 -> 0.33 MB | 118.02 -> 106.55 MB (-9.72%) | `M8` | 488.38 | 476.63 | 0.976x | 166.5 | 139.0 | 0.815x |
| `dsv41_routed_gu_r4_l14` | 11.80 -> 0.33 MB | 118.02 -> 106.55 MB (-9.72%) | `M128` | 1811.88 | 1704.52 | 0.941x | 224.0 | 163.8 | 0.688x |
| `dsv41_routed_dn_r4_l14` | 5.90 -> 0.07 MB | 59.02 -> 53.19 MB (-9.87%) | `cold_M1` | 180.08 | 179.57 | 0.997x | 114.5 | 194.5 | 1.694x |
| `dsv41_routed_dn_r4_l14` | 5.90 -> 0.07 MB | 59.02 -> 53.19 MB (-9.87%) | `M1` | 207.20 | 208.63 | 1.007x | 82.2 | 133.5 | 1.634x |
| `dsv41_routed_dn_r4_l14` | 5.90 -> 0.07 MB | 59.02 -> 53.19 MB (-9.87%) | `M8` | 364.50 | 342.45 | 0.940x | 114.0 | 133.5 | 1.100x |
| `dsv41_routed_dn_r4_l14` | 5.90 -> 0.07 MB | 59.02 -> 53.19 MB (-9.87%) | `M128` | 1004.63 | 981.57 | 0.977x | 114.5 | 194.5 | 1.660x |
| `dsv41_dense_r8_idv1` | 0.37 -> 0.00 MB | 6.64 -> 6.27 MB (-5.48%) | `cold_M1` | 44.54 | 44.51 | 0.999x | 67.0 | 52.5 | 0.783x |
| `dsv41_dense_r8_idv1` | 0.37 -> 0.00 MB | 6.64 -> 6.27 MB (-5.48%) | `M1` | 44.13 | 43.58 | 0.988x | 67.0 | 50.0 | 0.737x |
| `dsv41_dense_r8_idv1` | 0.37 -> 0.00 MB | 6.64 -> 6.27 MB (-5.48%) | `M8` | 44.99 | 44.37 | 0.986x | 67.0 | 52.5 | 0.773x |
| `dsv41_dense_r8_idv1` | 0.37 -> 0.00 MB | 6.64 -> 6.27 MB (-5.48%) | `M128` | 154.30 | 142.14 | 0.921x | 67.0 | 52.5 | 0.722x |

### K-Loop Hoist Finding (`0ff154943` -> `37dba0a3a`)

An initial live E8 ABBA on `0ff154943` (`ƒ8KsJRXTGMm`) showed a `+11.0%`..`+13.8%` slowdown on `dsv41_routed_gu_r4_l14` (`MT=1`) because keeping `load_history`'s branches inside the `for (step)` loop broke LLVM strength reduction (~25 extra address ALU instructions/step). Hoisting `skip_hist`, `use_tile_seed`, `read_seeds`, `read_prev`, `prev_off`, and `seed_base` out of the inner K-group loop (`37dba0a3a`) reversed `dsv41_routed_gu_r4_l14` `cold_M1` from `1.110x` to `0.960x` (`-4.0%` faster than baseline `a7b099541`).
