# Routed register-direct GB10 re-benchmark after R2/R5 instantiation and eager host-sync removal

This receipt covers [issue 2044](https://github.com/RobTand/tessera/issues/2044) on NVIDIA GB10 (`sparky`, `sm_121`).
It records eager host-sync removal, post-loop `CUDA_KERNEL_ASSERT` codegen, and R2–R5 decode and prefill benchmarks.

## Summary

- **Eager host sync eliminated**: single-class `stack.launch` (`mode=0, M=1`) dropped from `cudaStreamSynchronize=1, DtoH=3` to `0 / 0`.
  Its b2b16 eager delta over CUDA graph dropped from `+21.38 µs` to `−1.43 µs`.
  Its stream-drain host return behind `torch.cuda._sleep(100_000_000)` dropped from `45.706 ms` to `0.025 ms`.
  Three-class `dispatch_class_projection` b2b16 time fell from `238.70 µs` to `149.32 µs` on gate/up (`+97.45` to `+2.18 µs` vs graph).
  On down it fell from `136.34 µs` to `68.09 µs` (`+66.55` to `−0.33 µs` vs graph).
  Full three-class `tessera::routed_regdirect_classes` (`M=1`) fell from `614.41 µs` (`6` syncs, `18` DtoH) to `370.66 µs` (`0` syncs, `0` DtoH, `−39.7%`).
- **Compiler codegen catch and fix**: in-loop `CUDA_KERNEL_ASSERT` (`4feb7ee1e`) added `8–24 B` stack and `8–28 B` spill stores (`8–48 B` spill loads) in `rd_decode`.
  It also added `+10` registers in `rd_prefill<2, 8>`.
  In production-flag paired A/B/C/C/B/A (`f5x3dXktYFH`), in-loop assertions regressed latency by `+3.19%` to `+9.89%` across seven cells.
  Hoisting `check_expert_planes()` to expert transitions and asserting post-loop (`92004636a`) restored `0 B` stack and `0 B` spills across all 12 kernels (`f5xFWXqZcvK`).
  Paired production latency recovered to `−1.84%` to `+1.16%` across all 11 cells (`−1.08%` to `+0.56%` on decode).
- **Post-R2/R5 delta vs `2026-12-01` baseline**: on idle GB10 (`d0865b837`, `f5wDfXsAXqZ`), R896 gate/up warm kernel latency improved `1.67%` to `8.20%` at `M=1..8` (`+0.46%` at `M=16`).
  R896 down (`mode=2`) warm kernel latency increased by `+2.67%` to `+7.13%` (`M=1: 67.4 -> 69.20 µs`, `M=16: 1072.9 -> 1138.63 µs`).
  That pre-existing R896 down delta is tracked in [issue 2089](https://github.com/RobTand/tessera/issues/2089).
  Pre-existing `kperm` entry bounds validation is tracked separately in [issue 2090](https://github.com/RobTand/tessera/issues/2090).
  Board power sits at `40–55 W` vs GB10's `~140 W` envelope (`137–146` gate/up and `255–276` down combined `tokens/J`).
- **Promotion scope (Rule 7)**: these are synthetic-weight, balanced-routing operator microbenchmarks.
  End-to-end vLLM serving and served KL against a BF16 teacher remain unmeasured.
  `regdirect_routed` stays stage-1 and off by default.

## Methodology and environment

- **Hardware and image**: NVIDIA GB10 (`sparky`, 48 SMs, `sm_121`, `~140 W` envelope, `236.4 GB/s` STREAM copy reference), `torch 2.13.0+cu130`.
  Container image: `localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a`.
- **Workload geometry**: synthetic fragment weights, `E = 288` experts, `top_k = 8`, `hidden = 4096`, `inter = 1024`, balanced routing, SwiGLU limit `10.0`.
  Part A matches `docs/measurements/2026-12-01-regdirect-two-term-fp8-act.md` (single-term E4M3, R896, forward/reverse passes, 256 MiB L2 flush, 64 warm replays/batch, NVML power).
- **Concurrency accounting**:
  - `f5wDfXsAXqZ` (BEFORE `d0865b837`, `11:09:00–11:15:56 UTC`): idle `sparky` after `11:09:27 UTC`.
  - `f5x3dXktYFH` (production-flag paired A/B/C/C/B/A on `92004636a`, `12:51:04–12:53:56 UTC`): GPU timing ran `12:53:05–12:53:56 UTC` on idle `sparky`.
    Prior CPU check `f5x2sAxGtVM` finished at `12:52:28 UTC` during compilation.
  - `f5wi8xCUV3M` (AFTER full sweep on `876277af3`, `12:10:02–12:17:04 UTC`): one CPU job (`f5wifz2vawh`) shared `sparky` CPU cores over the same window.
    Across the 48 Part B cells, `f5wi8xCUV3M` differed by `−8.7%` to `+11.2%` vs idle `f5wDfXsAXqZ`.
    Three cells exceeded `+6%`: `Gate/up R512 M=2048` (`+11.2%`), `Gate/up R768 M=4096` (`+6.3%`), and `Gate/up R896_25 M=2048` (`+6.1%`).
    GB10 shares unified LPDDR5X bandwidth between CPU and GPU; kernel codegen parity comes from the idle production-flag paired run `f5x3dXktYFH`.
  - Relative to `876277af3`, `92004636a` removes native host validation and three unused headers, and moves `w0`/`h0` declarations inside `rd_decode` and `rd_prefill`.
    Part A/B/C sweeps measure `876277af3`; only the 11-cell paired run `f5x3dXktYFH` and raw `ptxas` audit `f5xFWXqZcvK` measure `92004636a` directly.

## Eager launch overhead, stream drain, and profiler audit (Part C)

Comparing BEFORE (`d0865b837`, `f5wDfXsAXqZ`) vs AFTER (`876277af3`, `f5wi8xCUV3M`) on R896.
`1-cls` is one `FragmentStack.launch`, `3-cls` is 3-class `dispatch_class_projection`, and `b2b16` is the mean of 16 back-to-back launches.

| Mode | M | 1-cls wall − graph (B → A), µs | 1-cls b2b16 eager / graph (B → A), µs | 1-cls b2b Δ (B → A), µs | 3-cls b2b16 eager / graph (B → A), µs | 3-cls b2b Δ (B → A), µs |
|---|---:|---:|---:|---:|---:|---:|
| Gate/up (0) | 1 | +23.95 → +5.13 | 167.23 / 145.85 → 147.15 / 148.58 | +21.38 → −1.43 | 238.70 / 141.25 → 149.32 / 147.14 | +97.45 → +2.18 |
| Gate/up (0) | 16 | +22.51 → +11.79 | 2664.14 / 2638.92 → 2688.27 / 2690.05 | +25.22 → −1.78 | 2721.29 / 2682.48 → 2728.85 / 2741.37 | +38.81 → −12.52 |
| Down (2) | 1 | +22.11 → +4.11 | 87.22 / 69.54 → 66.58 / 67.84 | +17.68 → −1.26 | 136.34 / 69.79 → 68.09 / 68.42 | +66.55 → −0.33 |
| Down (2) | 16 | +19.20 → +6.18 | 1166.34 / 1145.60 → 1160.54 / 1183.33 | +20.74 → −22.79 | 1163.21 / 1140.75 → 1201.31 / 1160.57 | +22.46 → +40.74 |

| Check | BEFORE (`d0865b837`, `f5wDfXsAXqZ`) | AFTER (`876277af3`, `f5wi8xCUV3M`) |
|---|---|---|
| Stream drain behind `torch.cuda._sleep(100_000_000)`, `mode=0 M=1` | `45.706 ms` (`drained=True`) | **`0.025 ms` (`drained=False`)** |
| Stream drain behind `torch.cuda._sleep(100_000_000)`, `mode=2 M=1` | `45.536 ms` (`drained=True`) | **`0.022 ms` (`drained=False`)** |
| Profiler: `stack.launch` (`mode=0 M=1`) | `cudaStreamSynchronize=1`, `DtoH=3`, `cudaMemcpyAsync=3` | **`cudaStreamSynchronize=0`, `DtoH=0`, `cudaMemcpyAsync=0`** |
| Profiler: `routed_regdirect_classes` (3-class, `M=1`) | `cudaStreamSynchronize=6`, `DtoH=18`, `cudaMemcpyAsync=25` | **`cudaStreamSynchronize=0`, `DtoH=0`, `cudaMemcpyAsync=7`** (D2D `with_zero_row` only) |
| Custom op `routed_regdirect_classes` (3-class, `M=1`, b2b16 eager / graph) | `614.41 µs` / `309.99 µs` (`+304.42 µs`) | **`370.66 µs` / `311.50 µs` (`+59.16 µs`, −39.7% eager)** |

`torch.profiler` teardown itself records one `cudaDeviceSynchronize` on `__exit__` in both runs.
Zero `cudaStreamSynchronize` and zero DtoH events occur inside `regdirect_routed.forward()` or `tessera::routed_regdirect_classes`.

## Production-flag paired A/B/C/C/B/A kernel codegen check (`f5x3dXktYFH`)

All three variants compiled with exact `_ext()` production flags: `-O3 -lineinfo -std=c++17 -gencode arch=compute_121,code=sm_121`.
Arms alternated `base` (`d0865b837`), `inloop` (`4feb7ee1e`), and `hoisted` (`92004636a`) in one process on idle `sparky`.
Cells cover all six non-dump instantiations, including `rd_prefill<0, 8>` and `rd_prefill<2, 16>`.

| Mode | Profile | M | rt | P | `base` (`d0865b837`), µs | `inloop` (`4feb7ee1e`), µs | `hoisted` (`92004636a`), µs |
|---|---|---:|---:|---:|---:|---:|---:|
| Gate/up (0) | R896 | 1 | 1 | 3 | 145.84 | 160.26 (+9.89%) | **146.17 (+0.23%)** |
| Gate/up (0) | R896 | 8 | 1 | 3 | 1290.23 | 1380.14 (+6.97%) | **1289.15 (−0.08%)** |
| Gate/up (0) | R1024 | 1 | 1 | 3 | 171.15 | 187.78 (+9.72%) | **172.11 (+0.56%)** |
| Down (2) | R768 | 16 | 1 | 1 | 971.26 | 1064.03 (+9.55%) | **966.49 (−0.49%)** |
| Down (2) | R896 | 16 | 1 | 1 | 1225.31 | 1225.66 (+0.03%) | **1212.09 (−1.08%)** |
| Down (2) | R1024 | 16 | 1 | 1 | 1386.55 | 1386.89 (+0.02%) | **1380.73 (−0.42%)** |
| Down (2) | R1280 | 16 | 1 | 1 | 1735.65 | 1769.28 (+1.94%) | **1728.40 (−0.42%)** |
| Gate/up (0) | R896 | 2048 | 8 | 1 | 6237.48 | 6436.25 (+3.19%) | **6309.85 (+1.16%)** |
| Gate/up (0) | R896_25 | 4096 | 16 | 1 | 11028.32 | 10808.06 (−2.00%) | **10825.09 (−1.84%)** |
| Down (2) | R896 | 2048 | 8 | 1 | 4009.75 | 4345.64 (+8.38%) | **4004.20 (−0.14%)** |
| Down (2) | R896 | 4096 | 16 | 1 | 6533.00 | 6771.48 (+3.65%) | **6474.58 (−0.89%)** |

## R896 decode vs `2026-12-01` R3/R4-only baseline (Part A)

Single-term E4M3 decode at R896.
`12-01` is `d81f1e01` (R3/R4-only) from `docs/measurements/2026-12-01-regdirect-two-term-fp8-act.md`.
`B` is idle `d0865b837` (`f5wDfXsAXqZ`); `A` is `876277af3` (`f5wi8xCUV3M`, concurrent CPU job `f5wifz2vawh`).
The pre-existing `+2.67%` to `+7.13%` down (`mode=2`) delta (`B` vs `12-01`) is tracked in [issue 2089](https://github.com/RobTand/tessera/issues/2089).

| Projection | M | P | Warm kernel 12-01 / B / A, µs | Δ B vs 12-01 | Warm combined 12-01 / B / A, µs | Cold kernel 12-01 / B / A, µs | Combined power B / A, W | Combined tok/J 12-01 / B / A | SM clock A, MHz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gate/up | 1 | 3 | 160.0 / 146.88 / 149.94 | −8.20% | 165.7 / 153.46 / 154.44 | 175.1 / 167.06 / 171.86 | 44.6 / 45.4 | 142 / 146.0 / 142.5 | 2184 |
| Gate/up | 2 | 3 | 375.0 / 368.74 / 364.05 | −1.67% | 381.1 / 367.95 / 370.47 | 363.7 / 354.19 / 357.81 | 39.5 / 40.6 | 136 / 137.7 / 133.0 | 2190 |
| Gate/up | 4 | 3 | 758.7 / 725.13 / 764.96 | −4.42% | 765.8 / 731.60 / 734.16 | 745.4 / 714.26 / 739.57 | 39.7 / 41.2 | 134 / 137.6 / 132.4 | 2190 |
| Gate/up | 8 | 3 | 1522.1 / 1439.58 / 1495.07 | −5.42% | 1527.7 / 1452.33 / 1489.86 | 1504.9 / 1426.00 / 1507.66 | 40.1 / 41.6 | 133 / 137.4 / 129.1 | 2190 |
| Gate/up | 16 | 1 | 2624.4 / 2636.57 / 2693.32 | +0.46% | 2633.8 / 2647.83 / 2708.86 | 2629.0 / 2632.96 / 2701.92 | 42.2 / 44.0 | 139 / 143.2 / 134.3 | 2190 |
| Down | 1 | 1 | 67.4 / 69.20 / 67.62 | +2.67% | 71.5 / 73.67 / 71.79 | 88.8 / 93.49 / 97.52 | 49.2 / 51.7 | 282 / 276.1 / 269.7 | 2184 |
| Down | 2 | 1 | 149.1 / 153.67 / 153.63 | +3.07% | 154.1 / 159.24 / 160.04 | 161.2 / 171.47 / 172.85 | 48.8 / 50.0 | 264 / 257.4 / 249.7 | 2190 |
| Down | 4 | 1 | 282.6 / 299.95 / 306.11 | +6.14% | 288.2 / 306.44 / 313.97 | 288.8 / 302.93 / 311.38 | 50.9 / 51.3 | 264 / 256.3 / 248.1 | 2190 |
| Down | 8 | 1 | 544.5 / 583.32 / 598.11 | +7.13% | 551.4 / 592.39 / 606.41 | 548.6 / 587.22 / 607.01 | 53.0 / 53.1 | 260 / 255.0 / 248.6 | 2190 |
| Down | 16 | 1 | 1072.9 / 1138.63 / 1183.52 | +6.13% | 1086.2 / 1149.06 / 1191.09 | 1075.4 / 1142.59 / 1181.09 | 54.4 / 53.8 | 260 / 256.0 / 249.9 | 2190 |

## Full R2 through R5 decode and prefill sweep (Part B)

Graph-captured kernel timing covers `R512` (R2), `R768` (R3), `R896` (R3+R4), `R1024` (R4), `R1280` (R5), and `R896_25` (R2+R5).
Column `B` is idle `d0865b837` (`f5wDfXsAXqZ`); `A` is `876277af3` (`f5wi8xCUV3M`).
`Cold BW` divides actual wire and history bytes by cold latency; `%GB10` divides by `236.4 GB/s`.

| Projection | Profile | M | rt | P | Warm B / A, µs | Cold A, µs | Cold BW, GB/s (%GB10) | Power A, W | tok/J A | SM clock A, MHz |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gate/up | R512 | 1 | 1 | 3 | 106.62 / 106.56 | 120.72 | 139.8 (59.1%) | 59.4 | 157.9 | 2184 |
| Gate/up | R512 | 16 | 1 | 1 | 1490.55 / 1479.86 | 1485.41 | 181.8 (76.9%) | 65.1 | 166.1 | 2190 |
| Gate/up | R512 | 2048 | 8 | 1 | 5395.37 / 5998.81 | 6018.09 | 101.0 (42.7%) | 62.0 | 5508.5 | 2190 |
| Gate/up | R512 | 4096 | 16 | 1 | 10094.60 / 9909.25 | 10021.02 | 60.6 (25.6%) | 63.6 | 6498.2 | 2188 |
| Gate/up | R768 | 1 | 1 | 3 | 120.90 / 110.33 | 149.78 | 168.7 (71.3%) | 58.7 | 154.4 | 2177 |
| Gate/up | R768 | 16 | 1 | 1 | 2295.01 / 2321.54 | 2323.46 | 174.0 (73.6%) | 53.0 | 130.1 | 2190 |
| Gate/up | R768 | 2048 | 8 | 1 | 5853.14 / 5847.81 | 5905.45 | 154.0 (65.2%) | 61.5 | 5691.8 | 2190 |
| Gate/up | R768 | 4096 | 16 | 1 | 10313.14 / 10967.63 | 11074.13 | 82.1 (34.7%) | 61.4 | 6082.3 | 2177 |
| Gate/up | R896 | 1 | 1 | 3 | 143.36 / 145.97 | 170.77 | 172.6 (73.0%) | 50.8 | 134.9 | 2190 |
| Gate/up | R896 | 16 | 1 | 1 | 2625.32 / 2690.46 | 2698.05 | 174.8 (73.9%) | 47.2 | 126.0 | 2190 |
| Gate/up | R896 | 2048 | 8 | 1 | 6022.63 / 6163.75 | 6173.41 | 171.9 (72.7%) | 59.7 | 5569.8 | 2190 |
| Gate/up | R896 | 4096 | 16 | 1 | 10523.67 / 10433.98 | 10578.74 | 100.3 (42.4%) | 63.2 | 6215.8 | 2185 |
| Gate/up | R1024 | 1 | 1 | 3 | 165.61 / 175.39 | 192.67 | 174.8 (74.0%) | 44.2 | 128.8 | 2190 |
| Gate/up | R1024 | 16 | 1 | 1 | 2968.35 / 3050.87 | 3071.73 | 175.5 (74.2%) | 42.5 | 123.4 | 2190 |
| Gate/up | R1024 | 2048 | 8 | 1 | 6297.46 / 6350.40 | 6447.70 | 188.1 (79.6%) | 57.8 | 5581.2 | 2190 |
| Gate/up | R1024 | 4096 | 16 | 1 | 10203.60 / 10300.31 | 10436.92 | 116.2 (49.1%) | 63.4 | 6273.9 | 2190 |
| Gate/up | R1280 | 1 | 1 | 3 | 231.97 / 237.25 | 235.71 | 178.6 (75.6%) | 39.8 | 106.0 | 2190 |
| Gate/up | R1280 | 16 | 1 | 1 | 3773.33 / 3867.24 | 3842.86 | 175.3 (74.2%) | 39.6 | 104.5 | 2190 |
| Gate/up | R1280 | 2048 | 8 | 1 | 7770.77 / 7842.10 | 7870.75 | 192.6 (81.5%) | 53.0 | 4929.0 | 2190 |
| Gate/up | R1280 | 4096 | 16 | 1 | 10602.53 / 10534.92 | 10653.30 | 142.3 (60.2%) | 64.1 | 6064.3 | 2190 |
| Gate/up | R896_25 | 1 | 1 | 3 | 150.15 / 154.20 | 172.56 | 170.9 (72.3%) | 49.3 | 131.6 | 2185 |
| Gate/up | R896_25 | 16 | 1 | 1 | 2595.20 / 2669.13 | 2656.98 | 177.6 (75.1%) | 48.4 | 123.8 | 2190 |
| Gate/up | R896_25 | 2048 | 8 | 1 | 6124.62 / 6497.42 | 6562.27 | 161.8 (68.4%) | 58.8 | 5365.4 | 2190 |
| Gate/up | R896_25 | 4096 | 16 | 1 | 10803.29 / 10612.04 | 10780.24 | 98.5 (41.7%) | 63.2 | 6102.1 | 2189 |
| Down | R512 | 1 | 1 | 1 | 63.57 / 63.52 | 74.03 | 113.5 (48.0%) | 55.1 | 285.7 | 2184 |
| Down | R512 | 16 | 1 | 1 | 855.12 / 842.69 | 850.98 | 157.9 (66.8%) | 63.3 | 300.0 | 2190 |
| Down | R512 | 2048 | 8 | 1 | 3612.14 / 3610.49 | 3609.25 | 83.8 (35.5%) | 61.6 | 9214.3 | 2190 |
| Down | R512 | 4096 | 16 | 1 | 5372.14 / 5501.98 | 5495.82 | 55.0 (23.3%) | 59.6 | 12483.7 | 2190 |
| Down | R768 | 1 | 1 | 1 | 65.56 / 64.41 | 86.40 | 145.8 (61.7%) | 56.2 | 276.4 | 2180 |
| Down | R768 | 16 | 1 | 1 | 985.14 / 996.61 | 998.93 | 201.7 (85.3%) | 60.1 | 267.2 | 2190 |
| Down | R768 | 2048 | 8 | 1 | 3719.37 / 3710.35 | 3704.70 | 122.4 (51.8%) | 61.2 | 9016.9 | 2190 |
| Down | R768 | 4096 | 16 | 1 | 5510.92 / 5445.60 | 5430.22 | 83.5 (35.3%) | 60.9 | 12360.4 | 2189 |
| Down | R896 | 1 | 1 | 1 | 69.33 / 67.66 | 97.54 | 150.7 (63.7%) | 54.8 | 269.5 | 2184 |
| Down | R896 | 16 | 1 | 1 | 1142.52 / 1163.56 | 1158.18 | 203.0 (85.9%) | 55.9 | 246.1 | 2190 |
| Down | R896 | 2048 | 8 | 1 | 3987.36 / 3994.72 | 3987.87 | 132.7 (56.1%) | 57.3 | 8953.2 | 2190 |
| Down | R896 | 4096 | 16 | 1 | 6571.69 / 6479.29 | 6475.84 | 81.7 (34.5%) | 53.9 | 11720.9 | 2184 |
| Down | R1024 | 1 | 1 | 1 | 67.58 / 65.86 | 103.42 | 162.4 (68.7%) | 52.1 | 291.2 | 2184 |
| Down | R1024 | 16 | 1 | 1 | 1258.48 / 1279.74 | 1280.05 | 209.9 (88.8%) | 50.6 | 247.0 | 2190 |
| Down | R1024 | 2048 | 8 | 1 | 3930.11 / 3978.66 | 3967.69 | 152.4 (64.5%) | 56.4 | 9131.7 | 2190 |
| Down | R1024 | 4096 | 16 | 1 | 5477.97 / 5487.22 | 5458.41 | 110.8 (46.9%) | 59.5 | 12548.1 | 2190 |
| Down | R1280 | 1 | 1 | 1 | 69.04 / 69.06 | 114.50 | 183.3 (77.6%) | 52.7 | 274.7 | 2185 |
| Down | R1280 | 16 | 1 | 1 | 1566.75 / 1586.66 | 1579.86 | 212.6 (89.9%) | 47.6 | 211.7 | 2190 |
| Down | R1280 | 2048 | 8 | 1 | 4587.75 / 4596.81 | 4582.47 | 164.9 (69.8%) | 52.9 | 8415.5 | 2190 |
| Down | R1280 | 4096 | 16 | 1 | 5878.70 / 5827.76 | 5794.39 | 130.4 (55.2%) | 58.2 | 12071.0 | 2190 |
| Down | R896_25 | 1 | 1 | 1 | 68.05 / 67.65 | 94.88 | 154.9 (65.5%) | 55.0 | 268.7 | 2179 |
| Down | R896_25 | 16 | 1 | 1 | 1134.67 / 1143.05 | 1143.20 | 205.7 (87.0%) | 57.1 | 245.3 | 2190 |
| Down | R896_25 | 2048 | 8 | 1 | 4052.30 / 4073.32 | 4073.88 | 129.9 (54.9%) | 57.2 | 8792.7 | 2190 |
| Down | R896_25 | 4096 | 16 | 1 | 6558.68 / 6406.38 | 6438.14 | 82.2 (34.8%) | 54.3 | 11766.0 | 2187 |

## Unified production-flag `ptxas -v` audit (`sm_121`, `f5x3dXktYFH` and `f5xFWXqZcvK`)

All three columns come from one production flag set (`-O3 -lineinfo -std=c++17 -gencode arch=compute_121,code=sm_121`).
Spill bytes come from the unfiltered raw `ptxas -v` logs in `f5xFWXqZcvK`.
All 12 kernels on `92004636a` and `d0865b837` compile with `0 B` stack, `0 B` spills, and identical `blocks_per_sm` occupancy.

| Kernel | `d0865b837` (`__trap()`) | `4feb7ee1e` (in-loop assert) | `92004636a` (hoisted post-loop assert) | `blocks_per_sm` |
|---|---:|---:|---:|---:|
| `rd_decode<0, false>` | 128 regs, 0 B stack, 0 B spills | 128 regs, 8 B stack, 8 B st / 8 B ld | **128 regs, 0 B stack, 0 B spills** | 2 |
| `rd_decode<2, false>` | 128 regs, 0 B stack, 0 B spills | 128 regs, 16 B stack, 16 B st / 12 B ld | **128 regs, 0 B stack, 0 B spills** | 2 |
| `rd_decode<0, true>` | 128 regs, 0 B stack, 0 B spills | 128 regs, 24 B stack, 24 B st / 48 B ld | **128 regs, 0 B stack, 0 B spills** | 2 |
| `rd_decode<2, true>` | 128 regs, 0 B stack, 0 B spills | 128 regs, 24 B stack, 28 B st / 44 B ld | **128 regs, 0 B stack, 0 B spills** | 2 |
| `rd_prefill<0, 8, false, false>` | 252 regs, 0 B stack, 0 B spills | 255 regs, 0 B stack, 0 B spills | **253 regs, 0 B stack, 0 B spills** | 1 |
| `rd_prefill<0, 16, true, false>` | 248 regs, 0 B stack, 0 B spills | 248 regs, 0 B stack, 0 B spills | **247 regs, 0 B stack, 0 B spills** | 1 |
| `rd_prefill<2, 8, false, false>` | 244 regs, 0 B stack, 0 B spills | 254 regs, 0 B stack, 0 B spills | **244 regs, 0 B stack, 0 B spills** | 1 |
| `rd_prefill<2, 16, false, false>` | 255 regs, 0 B stack, 0 B spills | 255 regs, 0 B stack, 0 B spills | **255 regs, 0 B stack, 0 B spills** | 1 |
| `rd_prefill<0, 8, false, true>` | 255 regs, 0 B stack, 0 B spills | 255 regs, 0 B stack, 0 B spills | **255 regs, 0 B stack, 0 B spills** | 1 |
| `rd_prefill<0, 16, true, true>` | 251 regs, 0 B stack, 0 B spills | 254 regs, 0 B stack, 0 B spills | **249 regs, 0 B stack, 0 B spills** | 1 |
| `rd_prefill<2, 8, false, true>` | 254 regs, 0 B stack, 0 B spills | 255 regs, 0 B stack, 0 B spills | **254 regs, 0 B stack, 0 B spills** | 1 |
| `rd_prefill<2, 16, false, true>` | 255 regs, 0 B stack, 0 B spills | 255 regs, 0 B stack, 0 B spills | **255 regs, 0 B stack, 0 B spills** | 1 |

## Verification and receipts

Tested code commit: `92004636a4b11e83fdccfff057bed3ab2bfdf627` (base `d0865b837ed22920416e138e690ab18087ec7f54`).
Its `src/tessera` tree (`05141444300ea081114c4f3ee3283786eba586c7`) and `tests` tree (`ddad58d0126a9bbf352fbc6e5f3b5e3e1fe42e96`) match the docs commit identically.

| Check | Receipt | Result |
|---|---|---|
| Pre-fix GB10 CUDA + CPU RED (`sparky`) | `f5x3dcSCGpP`, `/mnt/shared/flux-jobs/tessera-2044-cuda-red-final-92004636a` | `24 failed, 0 passed` on detached `d0865b837` + final tests (`validate_planes`, `__trap()`, zero-sync profiler, all 4 named `CUDA_KERNEL_ASSERT` cases, `regdirect_op.bind`). |
| BEFORE benchmark on idle `sparky` (`d0865b837`) | `f5wDfXsAXqZ`, `/mnt/shared/flux-jobs/tessera-2044-bench-before-d0865b837/out/bench.json` | Exit 0. SHA-256 `85f21b7379485e047e5a21411f387ca489ab89b48ae5b2e896d5101491f6d5d5`. |
| Production-flag paired A/B/C/C/B/A (`sparky`) | `f5x3dXktYFH`, `/mnt/shared/flux-jobs/tessera-2044-prod-ab-92004636a/out/prod_ab.json` | Exit 0. Exact `_ext()` flags, 11 cells (`−1.84%..+1.16%`), 0 B stack. SHA-256 `8b20bfe25e2af193385353e00813701aa8e1d11486fb90a78978c4730911fa87`. |
| Unfiltered raw `ptxas -v` audit (`sparky`) | `f5xFWXqZcvK`, `/mnt/shared/flux-jobs/tessera-2044-ptxas-raw-20261202T131639Z/out/ptxas.sha256` | Exit 0. Exact `_ext()` flags, 12/12 kernels `0 B` spills and `0 B` stack on `d0865b837` (`d23170e0…`) and `92004636a` (`ffbaf464…`); `4feb7ee1e` (`2a85ae2b…`) spills `8–28 B` st / `8–48 B` ld in `rd_decode`. |
| Post-fix GB10 strict-CUDA suite (`92004636a`, `sparky`) | `f5x3dgaNGUF`, `/mnt/shared/flux-jobs/tessera-2044-cuda-green-final-92004636a/out/surface.json` | Exit 0. `source_identity.verification == "verified"`, 2 worksteal workers, **344 passed, 0 failed, 0 skipped, 0 uncollected**, `cuda_surface.executed = 268`, 123.97 s. Surface SHA-256 `fc188aded1961fa785b615a341bc5b8b2393c1d73a26c1e30e2579c96c981cfd`. |
| AFTER full sweep on `sparky` (`876277af3`) | `f5wi8xCUV3M`, `/mnt/shared/flux-jobs/tessera-2044-bench-after-876277af3/out/bench.json` | Exit 0. SHA-256 `7c36f88f9e931b7611e5968445a371c3c97fb5fe9178e6de586bbe443db24226`. |
