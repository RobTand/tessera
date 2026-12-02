# RDNA Register-Direct W4A16 (`bf16`) & W4A4 (`a4`) Shared Split-K Measurements

Tracking issue: https://github.com/RobTand/tessera/issues/2041 (`[P2]`)  
Shared planner: `src/tessera/serving/csrc/rdna_regdirect_common.cuh` (introduced in https://github.com/RobTand/tessera/issues/1949; extended with `SliceBlock`, `slice_block`, `work_range`, `reducer_vec_width`, `is_gfx1151`, `plan_splits`, and `routed_live_splits` in https://github.com/RobTand/tessera/issues/2041).  
Wired consumers (Wave 6B): `tessera.rdna_regdirect_bf16` (W4A16) and `tessera.rdna_regdirect_a4` (W4A4).  
Follow-ups:
- W4A4 (`a4`) partial-cost calibration trade-off (`void` `dense/gate_up/L{10,12}/M128` `1 -> 2` and `celestia` `dense/down/L{10,12}/M8` `4 -> 8`, `dense/gate_up/L12/M16` `8 -> 16`): https://github.com/RobTand/tessera/issues/2077 (`[P2]`, `needs-decision`, `measurement-needed`).
- Wire W4A8 (`tessera.rdna_regdirect`) onto the four shared `plan_splits`/`routed_live_splits`/`reducer_vec_width`/`is_gfx1151` helpers: https://github.com/RobTand/tessera/issues/2096 (`[P3]`).

## 1. Environments & Commit Scope

Primary live dual-GPU verification and single-pass counterbalanced 58-case ABBA A/B sweeps were executed at candidate commit `b8b3382b5cadb3f2cf9053183c5dad1e05620efa` against Wave 6A baseline `4c5906d2a9c9b9a67f3c692cf88dbb66c1686437`. Subsequent commit `489c8c3606719c442be695c7f0873ffbdbd6e7f4` removed unused `paired`/`Paired` default parameters and the dead `nullptr` check in `rdna_regdirect_common.cuh` plus test-only cleanup; Dual-Clang ISA comparison ([BuildBuddy `bb4096df`](https://app.buildbuddy.io/invocation/bb4096df-8e0b-43d3-95ba-2d35fd435247)) confirmed matching kernel sets, `d_ins = [+0, +0]`, `d_vgpr = [+0, +0]`, `d_sgpr = [+0, +0]`, `lds = 0`, `priv = 0`, and `udiv = 0` across all 23 `bf16` and 57 `a4` kernels vs `b8b3382b5` (and all 77 `w4a8` kernels vs `origin/master` `56412aa3a`) on both Clang 21 and AMD Clang 23 for both `gfx1151` and `gfx1201`. Follow-up test commit `7d947c7799043b22eb06b73594835a427fdd3242` restored `sha256` in `tests/test_rdna_quant_contract.py` and re-parametrized the transitive staging test per lane, verified live on `void` (`gfx1151`) with `--strict-cuda` (Section 3.2). Earlier exploratory sweeps at `e8566907d39ae0d25f11881c8b9cee8127f5221e` vs `2ea5a66ee44f8876ada81d92557d46ffe0510a93` are disclosed separately in Section 2.4 for repeat-run consistency and anomaly transparency.

| Property | `void` (`gfx1151`, Strix Halo Radeon 8060S) | `celestia` (`gfx1201`, Radeon RX 9070 XT) |
| --- | --- | --- |
| ROCm / HIP version | `7.13.60980-c76140fa27` | `7.1.52801-9999` (runtime `7.1.52802`) |
| Compiler | `AMD clang version 23.0.0git` (`7beee31bc454a713...`) | `Ubuntu clang version 21.1.8 (6ubuntu1)` |
| PyTorch | `2.12.0a0+rocm7.13.0a20260411` | `2.12.1+rocm7.1` |
| `multiProcessorCount` / `sharedMemPerBlock` | `20` WGPs / `65536` B | `32` WGPs / `65536` B |
| Power telemetry sensor (`power1_label = PPT`) | `/sys/class/drm/card0/device/hwmon/hwmon7/power1_average` (`PPT`) | `/sys/class/drm/card1/device/hwmon/hwmon12/power1_average` (`PPT`) |

## 2. Unified Single-Pass 58-Case Counterbalanced ABBA A/B (`4c5906d2a` -> `b8b3382b5`)

**Harness provenance (archived off-repo on both hosts, byte-identical):**
- Script: `/home/rob/.cache/tessera-amd-ab/w6b_abba_harness.py` (archived on both `dl380g10` and `celestia`; verified `sha256:1dd2d823ec6ae6b52fea1ff36a4748dcdafeb3d015a95d169f188a8632489dca` at execution on both GPUs).
- Raw timestamped logs (single pass, zero crashes, zero harness edits):
  - **`celestia` (`gfx1201`)**: `/home/rob/.cache/tessera-amd-ab/w6b-b8b3382b5-celestia-v2.log` on `celestia` (`bf16` table lines 282–353, `a4` table lines 355–427).
  - **`void` (`gfx1151`)**: `/home/rob/.cache/tessera-amd-ab/w6b-b8b3382b5-void-v2.log` on `dl380g10` (`bf16` table lines 239–309, `a4` table lines 311–383).
- **Identical workload roster on both GPUs (`5,783,680` output words per lane on both hosts):**
  - Shared code table `[1, 1, 2**L]` (matching the Wave 6A https://github.com/RobTand/tessera/issues/1949 benchmark convention), `E = 1` for dense, `E = 8`, `top_k = 2`, `routes = M` (`tokens = M // 2`) for all 22 routed cases.
  - **Dense (`n = 36`)**: `{gate_up, down} × L ∈ {10, 12, 14} × M ∈ {1, 8, 16, 32, 64, 128}`.
  - **Balanced routed (`n = 12`)**: `{gate_up, down} × L ∈ {10, 12, 14} × M ∈ {8, 32}` (round-robin across all 8 experts).
  - **Skewed routed (`n = 10`)**: `{gate_up, down} × L ∈ {12, 14} × M ∈ {16, 64}` (`M // 2` routes on expert 0, remainder across experts 1..7) plus `down_h12 × L ∈ {12, 14} × M = 16` (`12` routes on expert 0, `1` each on experts 1..4).
- **Protocol:** Two pipe-synchronized workers (`base` and `cand`), only one holding live GPU tensors at a time (enforcing `< 64 MiB` peak live Torch allocation and `torch.cuda.memory_allocated() == 0` between periods), alternating ABBA (even cases) / BAAB (odd cases) for `58 × 4 × 2 = 464` periods per GPU. Each period captures a `CUDAGraph`, warms up `>= 0.5 s` in synchronized 16-call batches, times `64` HIP-event graph replays (median µs), and integrates `PPT` sensor power trapezoidally over `>= 1.0 s` (`>= 40 ms` cadence). Per-case `live_splits` are probed directly from each commit's C++ planner (`SPLITS_PROBE_CPP`) and verified against exact bitwise output parity on all unchanged-split cases (`same_splits_diffs = 0`). Per-case rows from a single pass are screens; only cases confirmed across both independent sweeps (Section 2.4) are treated as repeated effects.

### 2.1 W4A16 (`tessera.rdna_regdirect_bf16`) Summary

| Metric | `celestia` (`gfx1201`, `w6b-b8b3382b5-celestia-v2.log`) | `void` (`gfx1151`, `w6b-b8b3382b5-void-v2.log`) |
| --- | --- | --- |
| Overall 58-case speedup geomean | **`1.04947×`** (`40/58` faster; `2` rows `< 0.97×`, both unchanged-split) | **`1.04952×`** (`38/58` faster; `1` row `< 0.97×`, bimodal period) |
| Dense speedup geomean (`n = 36`) | **`1.07250×`** (`28/36` faster; `+3.80%` `PPT` GFLOP/J) | **`1.07951×`** (`27/36` faster; `+7.14%` `PPT` GFLOP/J) |
| Balanced routed speedup geomean (`n = 12`) | **`1.02268×`** (`7/12` faster; `+2.20%` `PPT` GFLOP/J) | `1.00104×` (`6/12` faster, all `1 -> 1`; `+0.52%` `PPT` GFLOP/J) |
| Skewed routed speedup geomean (`n = 10`) | `1.00120×` (`5/10` faster; `+0.25%` `PPT` GFLOP/J) | `1.00364×` (`5/10` faster, all `1 -> 1`; `+0.52%` `PPT` GFLOP/J) |
| Overall `PPT` energy efficiency (`GFLOP/J`) | `24.8590 -> 25.3808` (**`+2.10%`**) | `34.2982 -> 35.1571` (**`+2.50%`**) |
| Peak live Torch allocation | `57.3320 -> 57.6992 MiB` (`< 64 MiB`) | `57.3320 -> 57.5938 MiB` (`< 64 MiB`, `E = 8`) |
| Output parity (`5,783,680` words) | `5,783,680` exact (`diff_words = 0`, **`same_splits_diffs = 0`** across `4,733,952` words; `26` split-changed cases) | `5,747,678` exact (`diff_words = 36,002`, **`same_splits_diffs = 0`** across `4,254,720` words; `22` split-changed cases) |
| Same-splits noise floor (`NOISE_FLOOR_SAME_SPLITS`) | `n = 32`: `0.95569×` .. `1.01097×` | `n = 36`: `0.97135×` .. `1.08373×` |
| Repeated wins (confirmed in both `e8566907d` & `b8b3382b5-v2`) | `dense/gate_up/L10/M64` (`1 -> 4`, `1.59988×`), `L12/M64` (`1 -> 4`, `1.59948×`), `L14/M64` (`1 -> 2`, `1.38531×`) | `dense/gate_up/L10/M64` (`1 -> 2`, `1.34467×`), `L12/M64` (`1 -> 2`, `1.27456×`), `L14/M128` (`1 -> 4`, `1.18452×`), `dense/down/L10/M64` (`1 -> 2`, `1.32072×`), `L12/M64` (`1 -> 2`, `1.30794×`) |

*Parity note:* `w6b_abba_harness.py` draws BF16 tables and activations from exact quarter-integers (`[-1.0, 1.0]`, scale `0.125`), so IEEE FP32 WMMA on `gfx1201` sums products associatively with `diff_words = 0` across split counts, whereas RDNA 3.5 `gfx1151.wmma.ones_complement.v1` leaves a signed cancellation residual whose FP32 sum order varies when `live_splits` changes (`same_splits_diffs = 0` on all `4,254,720` unchanged-split words).

**Every W4A16 row `< 0.97×` in `b8b3382b5-v2` (0 repeated split-changed regressions across both GPUs):**
- **`celestia` (`2` rows, both unchanged splits, `diff_words = 0`):**
  - `dense/down/L10/M32` (`splits 4 -> 4`): `34.510 -> 36.110 µs` (`0.95569×`, periods `36.22, 32.80 / 36.08, 36.14`, `PPT GFLOP/J 56.08 -> 56.51`) — defines the `celestia` same-splits noise floor; the earlier `0.827×` bimodal spike did not recur.
  - `dense/down/L14/M32` (`splits 2 -> 2`): `34.420 -> 35.570 µs` (`0.96767×`, periods `34.48, 34.36 / 34.44, 36.70`).
- **`void` (`1` row, single bimodal period, non-repeating):**
  - `dense/gate_up/L12/M128` (`splits 1 -> 4`): `220.806 -> 228.591 µs` (`0.96594×`, periods `222.08, 219.53 / 217.89, 239.29`, `PPT GFLOP/J 126.32 -> 126.90`) — candidate period 1 (`217.89 µs`) beat both base periods, `PPT GFLOP/J` improved, and the earlier `e8566907d-void-ab.log` measured `1.020×` on this shape. None of the 11 `< 0.97×` `void` W4A16 rows from `e8566907d-void-ab.log` repeated. Because zero split-changed W4A16 rows regress reproducibly on either target, no W4A16 regression issue is warranted.

### 2.2 W4A4 (`tessera.rdna_regdirect_a4`) Summary

| Metric | `celestia` (`gfx1201`, `w6b-b8b3382b5-celestia-v2.log`) | `void` (`gfx1151`, `w6b-b8b3382b5-void-v2.log`) |
| --- | --- | --- |
| Overall 58-case speedup geomean | **`1.07343×`** (`42/58` faster; `3` rows `< 0.97×`) | **`1.03129×`** (`36/58` faster; `3` rows `< 0.97×`, `1` unchanged-split) |
| Dense speedup geomean (`n = 36`) | **`1.09484×`** (`26/36` faster; `+3.42%` `PPT` GFLOP/J) | **`1.05273×`** (`27/36` faster; `-0.21%` `PPT` GFLOP/J) |
| Balanced routed speedup geomean (`n = 12`) | **`1.04621×`** (`10/12` faster; `+5.54%` `PPT` GFLOP/J) | `0.99906×` (`5/12` faster; `+0.38%` `PPT` GFLOP/J) |
| Skewed routed speedup geomean (`n = 10`) | **`1.03105×`** (`6/10` faster; `+3.38%` `PPT` GFLOP/J) | `0.99485×` (`4/10` faster; `+0.24%` `PPT` GFLOP/J) |
| Overall `PPT` energy efficiency (`GFLOP/J`) | `24.8079 -> 25.8394` (**`+4.16%`**) | `40.9265 -> 40.9823` (**`+0.14%`**) |
| Peak live Torch allocation | `28.9717 -> 30.5171 MiB` (`< 64 MiB`) | `28.5518 -> 28.9600 MiB` (`< 64 MiB`) |
| Output parity (`5,783,680` words) | `5,783,680` exact (`diff_words = 0`, **`same_splits_diffs = 0`** across `3,862,528` words; `31` split-changed cases) | `5,770,279` exact (`diff_words = 13,401`, **`same_splits_diffs = 0`** across `3,953,664` words; `27` split-changed cases) |
| Same-splits noise floor (`NOISE_FLOOR_SAME_SPLITS`) | `n = 27`: `0.97701×` .. `1.00788×` | `n = 31`: `0.95799×` .. `1.03124×` |
| Repeated wins (confirmed in both `e8566907d` & `b8b3382b5-v2`) | `dense/gate_up/L10/M128` (`1 -> 4`, `1.78901×`), `L12/M128` (`1 -> 4`, `1.78861×`), `L14/M128` (`1 -> 2`, `1.25122×`), `bal/gate_up/L10/M8` (`1 -> 8`, `1.15985×`), `L12/M8` (`1 -> 8`, `1.15740×`) | `dense/down/L10/M32` (`1 -> 4`, `1.47230×`), `L12/M32` (`1 -> 4`, `1.45863×`), `L14/M32` (`1 -> 2`, `1.26011×`) |

**Every W4A4 row `< 0.97×` in `b8b3382b5-v2`:**
- **`celestia` (`3` rows, all `diff_words = 0`, all 3 repeated across both `e8566907d` & `b8b3382b5-v2`):**
  - `dense/down/L12/M8` (`splits 4 -> 8`): `28.360 -> 30.920 µs` (`0.91719×`, periods `28.36, 28.36 / 30.96, 30.88`; earlier `e8566907d`: `0.92764×`).
  - `dense/down/L10/M8` (`splits 4 -> 8`): `28.260 -> 29.720 µs` (`0.95089×`, periods `28.28, 28.24 / 29.72, 29.72`; earlier `e8566907d`: `0.94444×`).
  - `dense/gate_up/L12/M16` (`splits 8 -> 16`): `39.680 -> 40.961 µs` (`0.96874×`, periods `39.68, 39.68 / 41.04, 40.88`; earlier `e8566907d`: `0.96093×`).
- **`void` (`3` rows: `2` repeated split-changed outliers + `1` unchanged-split row that also measured `< 0.97×` earlier):**
  - `dense/gate_up/L10/M128` (`splits 1 -> 2`): `267.053 -> 334.711 µs` (`0.79786×`, `PPT GFLOP/J 117.77 -> 94.93`, periods `265.60, 268.51 / 334.05, 335.37`; earlier `e8566907d`: `0.7999×`).
  - `dense/gate_up/L12/M128` (`splits 1 -> 2`): `265.210 -> 338.688 µs` (`0.78305×`, `PPT GFLOP/J 120.81 -> 96.00`, periods `267.04, 263.38 / 335.41, 341.96`; earlier `e8566907d`: `0.8019×`).
  - `dense/gate_up/L14/M32` (`splits 4 -> 4`): `84.539 -> 88.246 µs` (`0.95799×`, `diffs = 0`, periods `84.26, 84.82 / 83.04, 93.46`) — defines the `void` `a4` same-splits noise floor; note that it also measured `< 0.97×` in the earlier run (`0.9404×`, `diffs = 0`, `w6b-e8566907d-void-ab.log:104, 157`) despite unchanged `4 -> 4` splits (not a Split-K decision change).

The repeated W4A4 split-decision regressions (`void` `dense/gate_up/L{10,12}/M128` `1 -> 2`, which also drive the `-0.21%` `void` dense `PPT GFLOP/J` delta due to `M = 128` FLOP weight, and `celestia` `dense/down/L{10,12}/M8` `4 -> 8` and `dense/gate_up/L12/M16` `8 -> 16`) are tracked for calibration/decision in https://github.com/RobTand/tessera/issues/2077 (`[P2]`, `needs-decision`, `measurement-needed`).

### 2.3 Tracking Issue Targets vs Delivered (https://github.com/RobTand/tessera/issues/2041)

| Target from https://github.com/RobTand/tessera/issues/2041 | GPU | Delivered (`b8b3382b5-v2`, single-pass) | Earlier `e8566907d` run | Status |
| --- | --- | --- | --- | --- |
| W4A16 `dense/gate_up/L12/M64`: `-43%` (`~1.75×`) | `celestia` | `1 -> 4`, `103.791 -> 64.890 µs`, **`1.59948×`** (`-37.5%`, `PPT 70.40 -> 80.60`) | `1.54132×` (`-35.1%`) | Repeated win (same `s = 4` split); below `-43%` screen in both runs |
| W4A4 `dense/gate_up/L10/M128`: `-32%` to `-41%` | `celestia` | `1 -> 4`, `223.431 -> 124.891 µs`, **`1.78901×`** (`-44.1%`, `PPT 66.67 -> 79.87`) | `1.36621×` (`-26.8%`) | Repeated win; target met in `v2` only (earlier: `-26.8%`; base shifted `+29.5%`, see Section 2.4) |
| W4A4 `dense/gate_up/L12/M128`: `-32%` to `-41%` | `celestia` | `1 -> 4`, `223.972 -> 125.221 µs`, **`1.78861×`** (`-44.1%`, `PPT 66.59 -> 79.58`) | `1.35696×` (`-26.3%`) | Repeated win; target met in `v2` only (earlier: `-26.3%`; base shifted `+29.7%`, see Section 2.4) |
| W4A4 `dense/gate_up/L14/M128`: `-32%` to `-41%` | `celestia` | `1 -> 2`, `211.032 -> 168.661 µs`, **`1.25122×`** (`-20.1%`, `PPT 62.74 -> 70.06`) | `1.24398×` (`-19.6%`) | Repeated win (`s = 2` at `L = 14`); below `-32%` target in both runs |
| W4A4 `dense/down/L10,L12/M32`: `1.40×–1.51×` | `void` | `L10`: `1 -> 4`, **`1.47230×`**; `L12`: `1 -> 4`, **`1.45863×`** (`L14`: `1 -> 2`, `1.26011×`) | `1.346×` / `1.304×` (`L14`: `1.140×`) | Repeated win; `1.40×–1.51×` target met in `v2` only (earlier: `1.346×` / `1.304×`) |
| W4A4 `dense/down/L12,L14/M32` (control check) | `celestia` | `L12`: `1 -> 4`, `49.181 -> 40.351 µs` (`1.21884×`); `L14`: `1 -> 4`, `53.180 -> 41.810 µs` (`1.27194×`) | `0.75336×` / `0.79595×` | Does not repeat (`0.753× / 0.796×` vs `1.219× / 1.272×`; earlier cand bimodal, see Section 2.4) |

### 2.4 Repeat-Run Consistency & Disclosure of Earlier Runs

To separate real split-decision deltas from single-run noise and record all measurement anomalies (Rule 7), the primary `b8b3382b5-v2` runs above are compared against earlier off-repo logs:
- **Earlier `celestia` run (`celestia:/home/rob/.cache/tessera-amd-ab/w6b-e8566907d-celestia.log`, `2ea5a66ee -> e8566907d`):**
  - Overall geomeans agreed in direction (`bf16` `1.04622×` vs `1.04947×`; `a4` `1.04828×` vs `1.07343×`), but the earlier run suffered mid-run OOM crashes and harness edits: `bf16` rows 1–37 used harness 1 (`:404–672`), row 38 OOMed (`:880–919`), a restart failed (`:1200–1226`), and rows 38–58 used harness 3 (`:1227–1511`); `a4` row 37 OOMed during graph capture (`:1827–1854`) and resumed under harness 4 (`:1855–2139`). Untimestamped `VERIFIED` summary tables (including `a4 L-3 PASS ... live_splits=2` at `:790`) were printed between `bf16` rows 20 and 21 (`:784–797`).
  - Its sole `bf16` `< 0.97×` row (`dense/down/L10/M32`, `0.82722×` at `:730`) had unchanged `live_splits = 4 -> 4` (`diff = 0`) with a bimodal baseline period (`:727`, up to `365.5 µs`) inside a `0.827×..1.098×` same-splits range, and did not recur at `0.827×` in `b8b3382b5-v2`.
  - **`a4 dense/down/L12,L14/M32` bimodal candidate (does not repeat):** In `w6b-e8566907d-celestia.log`, these were `a4` rows 22 and 34 (`:1753`, `:1813`) run under harness 3 *before* the row-37 OOM at `:1827`. The per-period samples (`:1749–1752`, `:1809–1812`) show stable base periods (`53.8 µs` and `57.7 µs`) against a bimodal candidate: a fast mode of `43.7–47.4 µs` (in `12–30` of `64` samples per period), a slow mode of `69–80 µs`, and outliers up to `388 µs` (yielding `0.75336×` / `0.79595×` period medians despite `-7.7%` / `-6.9%` lower energy per call). In `b8b3382b5-v2`, period medians were `49.181 -> 40.351 µs` (`1.21884×`, `42.10, 38.60 µs`) and `53.180 -> 41.810 µs` (`1.27194×`, `41.80, 41.82 µs`); because `v2` logs only period medians, it cannot determine whether the slow mode vanished or moved below the 50th percentile, so this pair does not repeat across runs. By contrast, `dense/down/L{10,12}/M8` (`4 -> 8`) and `dense/gate_up/L12/M16` (`8 -> 16`) repeated `< 0.97×` in both runs and remain tracked in https://github.com/RobTand/tessera/issues/2077.
  - **`a4 dense/gate_up/L10,L12/M128` base-time shift and synthetic weight differences:** Between `e8566907d` and `b8b3382b5-v2`, the `celestia` `a4` base time on `dense/gate_up/L10/M128` shifted `+29.5%` from `172.47 µs` (tight periods `172.4/172.5 µs`) to `223.43 µs` (tight periods `225.3/221.6 µs`), and `L12/M128` shifted `+29.7%` (`172.66 -> 223.97 µs`), while the candidate stayed level (`126.24 -> 124.89 µs` and `127.24 -> 125.22 µs`). Because `2ea5a66ee` and `4c5906d2a` have identical `a4` base build inputs (differing only in NVIDIA constants in `serving/backend.py`), the unattributed shift co-occurs with synthetic weight-data differences between harness 3 (`w6b-e8566907d-celestia.log:1269–1293`) and `v2` (`w6b_abba_harness.py:304–312`):

| Synthetic `a4` weight field | Harness 3 (`e8566907d-celestia.log:1269–1293`) | `v2` (`w6b_abba_harness.py:304–312`) |
| --- | --- | --- |
| Seeds | chained from previous tile words | random `[0, 2**L)` |
| Scale LUT | `0x28..0x37` | `0x30..0x3f` |
| Words | full 32-bit `[-2**31, 2**31)` | signed 31-bit `[-(1<<30), 1<<30)` (30 magnitude bits + sign) |
| `weight_global` scale | random `(0.5..1.5)/sqrt(K)` | constant `0.125` |

- **Earlier `void` runs (`dl380g10:/home/rob/.cache/tessera-amd-ab/w6b-e8566907d-void.log` & `w6b-e8566907d-void-ab.log`, `2ea5a66ee -> e8566907d`):**
  - The first attempt (`w6b-e8566907d-void.log`, lines 206–241) tripped the `< 64 MiB` live Torch assertion on `bal/gate_up/L10/M32` (`111.58 MiB`) and left `kfd_processes=1` at line 269 (an unclean abort, not a clean teardown).
  - The completed `w6b-e8566907d-void-ab.log` used an unarchived harness with no `live_splits`, `E = 4` for routed W4A16 `gate_up`, and `7,455,872` output words (2× routed output vs `celestia`'s `5,783,680`). Across the two `e8566907d` `void` W4A16 runs, 8/36 dense rows flipped between `< 0.97×` and `> 1.03×` (baseline time shifted up to `1.30×`, e.g., `dense/down/L10/M32` moved from `0.897×` to `1.299×`), while dense geomeans held (`1.0568×`, `1.0524×`, and `1.07951×` in `b8b3382b5-v2`). None of those earlier noisy W4A16 regressions repeated in `b8b3382b5-v2`; on W4A4, `dense/gate_up/L{10,12}/M128` (`1 -> 2`) repeated identically (`0.800× / 0.802×` and `0.798× / 0.783×`) and remain tracked in https://github.com/RobTand/tessera/issues/2077.
- **Aborted first `b8b3382b5` unified-harness attempts (fixed before `v2`):**
  - `celestia:/home/rob/.cache/tessera-amd-ab/w6b-b8b3382b5-celestia.log`: STEP 1 & STEP 2 passed (92/92 cold+warm), then STEP 3 segfaulted in `libhsa-runtime64.so` on row 1 due to an unsynchronized `while` warmup loop overflowing the ROCm 7.1 AQL ring buffer; fixed in `1dd2d823...` via synchronized 16-call batches.
  - `dl380g10:/home/rob/.cache/tessera-amd-ab/w6b-b8b3382b5-void.log`: STEP 1 passed, STEP 2 missed `experiments` on `PYTHONPATH=src` (`91/92`), and STEP 3 hit `peak_mib=112.34 >= 64 MiB` on row 37 because loop-local tensor variables outlived `release_case()`; both fixed before `w6b-b8b3382b5-void-v2.log`.

## 3. BuildBuddy CPU / Dual-Clang ISA & Live Dual-GPU Verification Receipts

### 3.1 BuildBuddy Remote Verification (amd64 CPU executors, `0` CUDA allocations)

- **Rule 8 pre-fix failures (against unfixed `4c5906d2a` production code):**
  - [BuildBuddy `6b00d008`](https://app.buildbuddy.io/invocation/6b00d008-adf4-4aa8-a6ea-54f9216f797d) / [child `3877d425`](https://app.buildbuddy.io/invocation/3877d425-3eff-4ec4-9425-a60f13e753d9):
    - `reducer_vec_width` host `static_assert`s (now deduplicated to one authoritative pin at `tests/csrc/test_rdna_regdirect_bf16.hip:36-41`) without `partials_addr % 16 == 0`: failed to compile with `error: static assertion failed: (4 == 1)` (`BF16_NOALIGN_RC=1`, `A4_NOALIGN_RC=1`).
    - Pre-refactor (`b8b3382b5`) staging test against base `4c5906d2a` `rdna_regdirect_{bf16,a4}.py`: `[rdna_regdirect_bf16-rdna_regdirect_bf16.cu]` and `[rdna_regdirect_a4-rdna_regdirect_a4.cu]` failed with `AssertionError: missing transitive headers: {'rdna_regdirect_common.cuh'}` (`STAGING_PREFIX_RC=3`).
    - Direct compilation of the committed `.hip` test files against `4c5906d2a` failed at compile time (`6b00d008` `M5a`, `RC=2`) because the base planner signatures lack the unified arguments.
  - [BuildBuddy `e2f457df`](https://app.buildbuddy.io/invocation/e2f457df-7884-471b-91c9-eaecc28e41b9) (shared transitive staging & mutation helper at `7d947c779`, subsequently extracted verbatim into `tests/_rdna_staging_check.py` and called by `test_read_only_source_staging` in `test_rdna_regdirect.py`, `test_rdna_regdirect_bf16.py`, and `test_rdna_regdirect_a4.py` to keep `test_rdna_quant_contract.py` at zero graph-impact fanout):
    - Missing-header pre-fix ([child `5f4d661d`](https://app.buildbuddy.io/invocation/5f4d661d-7aeb-49bc-bdd0-383a4dd009b0), base `4c5906d2a` `rdna_regdirect_{bf16,a4}.py`): both `[rdna_regdirect_a4]` and `[rdna_regdirect_bf16]` failed with `AssertionError: <lane>: missing transitive headers: {'rdna_regdirect_common.cuh'}` (`2 failed, 7 passed, 2 skipped`, `D3_STAGE_PREFIX_RC=3`).
    - Digest-mutation pre-fix ([child `26f840bd`](https://app.buildbuddy.io/invocation/26f840bd-38e1-4020-8859-2864b27d9670), omitting `contents[-1]` from `rdna_quant._load`'s digest): all three lanes `[rdna_regdirect]`, `[rdna_regdirect_a4]`, `[rdna_regdirect_bf16]` failed with `AssertionError: <lane>: rdna_wmma.cuh not hashed into extension name` (`3 failed, 6 passed, 2 skipped`, `D3_MUTATION_PREFIX_RC=3`).
    - Clean pass at `7d947c779` ([child `ad6dff52`](https://app.buildbuddy.io/invocation/ad6dff52-ca87-4586-bc54-1b5178e0309c)): `9 passed, 2 skipped, 0 not collected` (`NO CUDA -- torch 2.11.0+cpu`, `2  requires a ROCm wave32 device`, `0` warnings).
  - [BuildBuddy `1ffc54fc`](https://app.buildbuddy.io/invocation/1ffc54fc-487d-4871-bf94-64819b786575) (`=== M5C_PREFIX ===`, adapted stand-in harness `dl380g10:/home/rob/.cache/tessera-amd-ab/w6b_dual_clang_v2.sh:199–240` copying 6 committed `bf16` and 3 committed `a4` planner checks onto the pre-unification base `4c5906d2a` API):
    - `bf16` stand-in (`M5C_BF16_PREFIX_RC=1`): `FAIL bf16_gfx1201_gu_L12_NT1_M64: got 1 expected 4`, `FAIL bf16_gfx1201_gu_L12_NT2_M64: got 1 expected 4`, `FAIL bf16_gfx1201_gu_L14_M64: got 1 expected 2`, `FAIL bf16_gfx1151_dn_L12_M64: got 1 expected 2`, `FAIL bf16_G16_split2: got 1 expected 2`, `FAIL bf16_G31_split2: got 1 expected 2`.
    - `a4` stand-in (`M5C_A4_PREFIX_RC=1`): `FAIL a4_gfx1201_gu_L12_M128.splits: got 1 expected 2`, `FAIL a4_gfx1151_dn_L12_M32.splits: got 1 expected 2`, `FAIL a4_gfx1151_dn_L14_M32: got 1 expected 2`.
- **Dual-Clang ISA & `UDIV` audit (`b8b3382b5` vs `4c5906d2a`, all 8 compiler × target × lane combinations):**
  - [BuildBuddy `1ffc54fc`](https://app.buildbuddy.io/invocation/1ffc54fc-487d-4871-bf94-64819b786575) (`DUAL_CLANG_ISA_AND_DINS_PASS`; archived in invocation artifacts `command-1/dual_clang_summary.txt` + 8 CSVs). Every compiled kernel across Ubuntu Clang `21.1.8` (`clang21`) and AMD Clang `23.0.0git 7beee31b` (`clang23`) on both `gfx1151` and `gfx1201` has **0 static LDS bytes, 0 private bytes, 0 SGPR spills, 0 VGPR spills, `d_vgpr = [+0, +0]`, `0` `UDIV` hits, and `0` `PROBE_NODIV` `div_ops`** (note: `a4` has unified compute kernels with no separate dense kernel):

| Compiler | Target | Lane | Kernel group (`n`) | `d_ins` range (med) | `d_vgpr` | `d_sgpr` | `UDIV` / total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `clang21` | `gfx1151` | `bf16` | dense (`7`) / dump (`3`) / routed (`7`) / reducer (`4`) | `[+0,+0]` / `[+0,+0]` / `[+103,+112]` (`+110`) / `[+96,+98]` (`+98`) | `[+0,+0]` | `[-2,+0]` | `0 / 23` |
| `clang21` | `gfx1151` | `a4` | compute (`35`) / dump (`15`) / reducer (`4`) | `[+97,+98]` (`+98`) / `[+0,+0]` / `[+93,+96]` (`+96`) | `[+0,+0]` | `[+0,+0]` | `0 / 57` |
| `clang21` | `gfx1201` | `bf16` | dense (`7`) / dump (`3`) / routed (`7`) / reducer (`4`) | `[+0,+0]` / `[+0,+0]` / `[+118,+140]` (`+136`) / `[+110,+114]` (`+112`) | `[+0,+0]` | `[-2,+0]` | `0 / 23` |
| `clang21` | `gfx1201` | `a4` | compute (`35`) / dump (`15`) / reducer (`4`) | `[+108,+127]` (`+109`) / `[+0,+0]` / `[+112,+117]` (`+114`) | `[+0,+0]` | `[+0,+0]` | `0 / 57` |
| `clang23` | `gfx1151` | `bf16` | dense (`7`) / dump (`3`) / routed (`7`) / reducer (`4`) | `[+0,+0]` / `[+0,+0]` / `[+102,+108]` (`+107`) / `[+93,+95]` (`+95`) | `[+0,+0]` | `[-2,+0]` | `0 / 23` |
| `clang23` | `gfx1151` | `a4` | compute (`35`) / dump (`15`) / reducer (`4`) | `[+94,+95]` (`+95`) / `[+0,+0]` / `[+90,+95]` (`+94`) | `[+0,+0]` | `[+0,+0]` | `0 / 57` |
| `clang23` | `gfx1201` | `bf16` | dense (`7`) / dump (`3`) / routed (`7`) / reducer (`4`) | `[+0,+0]` / `[+0,+0]` / `[+113,+139]` (`+135`) / `[+105,+108]` (`+107`) | `[+0,+0]` | `[-2,+0]` | `0 / 23` |
| `clang23` | `gfx1201` | `a4` | compute (`35`) / dump (`15`) / reducer (`4`) | `[+103,+113]` (`+110`) / `[+0,+0]` / `[+110,+111]` (`+111`) | `[+0,+0]` | `[+0,+0]` | `0 / 57` |

- **Post-cleanup Dual-Clang 3-lane ISA metric comparison & W4A8 compile check (`489c8c360`):**
  - [BuildBuddy `bb4096df`](https://app.buildbuddy.io/invocation/bb4096df-8e0b-43d3-95ba-2d35fd435247) (`R2B_AND_N3_ISA_IDENTITY_PASS`, artifact `command-1/r2b_isa_identity.txt`): across all 12 combinations (`clang21` & `clang23` × `gfx1151` & `gfx1201` × `bf16` 23 kernels vs `b8b3382b5`, `a4` 57 kernels vs `b8b3382b5`, `w4a8` 77 kernels vs `origin/master` `56412aa3a`), `assert_identical_isa` verified equal kernel symbol sets, per-kernel instruction counts (`d_ins = [+0, +0]`), `next_free_vgpr` (`d_vgpr = [+0, +0]`), `next_free_sgpr` (`d_sgpr = [+0, +0]`), `lds = 0`, `priv = 0`, and `udiv = 0` (note: this compares per-kernel counts and flags rather than raw assembly bytes; `check_rdna_regdirect.py <arch> --compile-only` also ran in the background before a bare `wait`, so its exit code was not gated by the script — its only evidence in `bb4096df` is an error-free log alongside the gated 77-kernel `w4a8` compilation and metric checks).
- **Uncached 11-target CPU suite (`--config=remote --jobs=16 --nocache_test_results --test_output=all`) at `489c8c360`:**
  - [BuildBuddy `b6d47f13`](https://app.buildbuddy.io/invocation/b6d47f13-5333-4b56-9913-45d7ded1c070) / [child `035217cd`](https://app.buildbuddy.io/invocation/035217cd-d714-427f-9fdf-20810ac44656) — **11/11 targets passed** (`NO CUDA`, `0` tests allocated on device; CPU-only coverage, does not cover the CUDA-gated surface):
    - `//tests:test_issue_refs` (`torch 2.11.0+cpu`, 0 CUDA): `3 passed, 0 skipped, 0 not collected`.
    - `//tests:test_rdna_quant_contract` (`torch 2.11.0+cpu`): `7 passed, 2 skipped, 0 not collected` (`2  requires a ROCm wave32 device`).
    - `//tests:test_rdna_regdirect_bf16` (`torch 2.11.0+cpu`): `33 passed, 2 skipped, 0 not collected` (`2  requires live ROCm gfx1151 or gfx1201`).
    - `//tests:test_rdna_regdirect_a4` (`torch 2.11.0+cpu`): `41 passed, 5 skipped, 0 not collected` (`5  requires a gfx1151 or gfx1201 ROCm device`).
    - `//tests:test_rdna_regdirect` (`torch 2.11.0+cpu`): `41 passed, 2 skipped, 0 not collected` (`2  requires a ROCm device`).
    - `//tests:test_rdna_regdirect_two_term` (`torch 2.11.0+cpu`): `19 passed, 0 skipped, 0 not collected`.
    - `//tests:test_rdna_window` (`torch 2.11.0+cpu`): `30 passed, 3 skipped, 0 not collected` (`3  requires a ROCm wave32 device`).
    - Bytes lanes (`no torch in this interpreter (ModuleNotFoundError)`, each with `1` module not collected: `test_graph_attest_d30_memory_guard.py`, skip reason `could not import 'torch': No module named 'torch'`): `test_rdna_regdirect.bytes` (`0 passed, 1 skipped`), `test_rdna_regdirect_bf16.bytes` (`15 passed, 20 skipped`), `test_rdna_regdirect_a4.bytes` (`16 passed, 30 skipped`), `test_rdna_regdirect_two_term.bytes` (`2 passed, 17 skipped`).

### 3.2 Live Dual-GPU Verification on `b8b3382b5cadb3f2cf9053183c5dad1e05620efa`

Repo verification scripts (`tests/csrc/check_rdna_regdirect_bf16.py`, `sha256:c1270f9d6c61b8d401e3827e64760248e2a7131a8e1f95c22a1838c9e05aadf7`; `tests/csrc/check_rdna_regdirect_a4.py`, `sha256:85e1794750db6eb3bb3295b11c5d11cde51aca9e085447d8a786e94b3f656dc7`):

```sh
PYTHONPATH=src:. python3 tests/csrc/check_rdna_regdirect_bf16.py --target <arch>
PYTHONPATH=src:. python3 tests/csrc/check_rdna_regdirect_a4.py --target <arch>
PYTHONPATH=src:. pytest -q --strict-cuda --surface-json <path> tests/test_rdna_regdirect_bf16.py tests/test_rdna_regdirect_a4.py tests/test_rdna_quant_contract.py
```

- **`celestia` (`gfx1201`, RX 9070 XT, off-repo log `celestia:/home/rob/.cache/tessera-amd-ab/w6b-b8b3382b5-celestia-v2.log`):**
  - `check_rdna_regdirect_bf16.py --target gfx1201` (lines 28–56; includes `reducer_vec_width` `static_assert`s at `test_rdna_regdirect_bf16.hip:36-41` plus device execution coverage of `partials_offset=2` at `:531-533`): `0` static LDS / `0` private / `0/0` spills; `PASS exact_comparisons=3718228 banded_comparisons=0 total_comparisons=3718228` (`exit=0`).
  - `check_rdna_regdirect_a4.py --target gfx1201` (lines 57–121; includes L-3 `routes=21 > bm=16` `planned=4 -> live=2` via `bpw_override` at `test_rdna_regdirect_a4.hip:547-550` and device execution coverage of `partials_offset=1` at `:555`): `0` static LDS / `0` private / `0/0` spills; `PASS 1913833 E2M1 nibbles and BF16 outputs` (`exit=0`).
  - Cold (`25.73 s`, lines 122–147) & warm (`6.46 s`, lines 198–223) `pytest --strict-cuda -n 2 --dist worksteal`: **92 passed, 0 failed, 0 error, 0 skipped, `not_collected=[]`, `skip_reasons={}`, `cuda_surface.executed=9`**, `0` `hipBLASLt` `DT_NEEDED` entries on all three extensions, exact cold=warm `.so` SHA-256 parity (`rdna_quant`: `89f9e84501c41ade...`, `a4`: `b38e1d0287caa605...`, `bf16`: `9548015989044c2b...`).
  - Cleanup receipt (line 439): `head=b4405cc3 status_entries=0 src_hip_files=0 kfd_processes=0`.
- **`void` (`gfx1151`, Strix Halo Radeon 8060S, off-repo log `dl380g10:/home/rob/.cache/tessera-amd-ab/w6b-b8b3382b5-void-v2.log`):**
  - `check_rdna_regdirect_bf16.py --target gfx1151` (lines 14–41): `0` static LDS / `0` private / `0/0` spills; `PASS exact_comparisons=3617340 banded_comparisons=64839 total_comparisons=3682179` (`exit=0`).
  - `check_rdna_regdirect_a4.py --target gfx1151` (lines 42–104): `0` static LDS / `0` private / `0/0` spills; `PASS 1867342 E2M1 nibbles and BF16 outputs` (`exit=0`).
  - Cold (`45.58 s`, lines 105–168) & warm (`4.27 s`, lines 169–231) serial `pytest --strict-cuda`: **92 passed, 0 failed, 0 error, 0 skipped, `not_collected=[]`, `skip_reasons={}`, `cuda_surface.executed=9`**, `EXT_DT_NEEDED_HIPBLASLT=0`, exact cold=warm `.so` SHA-256 parity (`rdna_quant`: `43d946d84accc00a...`, `a4`: `a2625b43d2998e9c...`, `bf16`: `f3bd470146f6f94e...`), matching cold/warm population digest `sha256:cd422448c8db9fa8fd1848e52cc2299995d3030a79f474c9eca23b42e1fcbd92`.
  - Cleanup receipt (line 392): `CLEANUP_RECEIPT head=55bdd54e status_entries=0 src_hip_files=0 kfd_processes=0`.
- **Follow-up live `void` (`gfx1151`) `--strict-cuda` verification after `7d947c779` test refactor (`dl380g10:/home/rob/.cache/tessera-amd-ab/w6b-7d947c779-void.log`):**
  - Pre-fix check at `ab7999095` (lines 1–39): reproduced `tests/test_rdna_quant_contract.py:254: NameError: name 'sha256' is not defined` in `test_vector_quantizers_match_all_bf16_encodings_and_row_edges`.
  - Fixed `7d947c779` cold (`45.59 s`, lines 41–111) & warm (`4.23 s`, lines 112–174) serial `pytest --strict-cuda` on all three test files (including the per-lane parametrized staging test): **92 passed, 0 failed, 0 error, 0 skipped, `0` warnings, `not_collected=[]`, `skip_reasons={}`, `cuda_surface.executed=9`**, `EXT_DT_NEEDED_HIPBLASLT=0`, exact cold=warm `.so` SHA-256 parity (`rdna_quant`: `c573b5edd91da046...`, `a4`: `cfc80f7c9f382bde...`, `bf16`: `e6731f02486756b0...`), matching cold/warm population digest `sha256:0b3c4df5725227046464f6009895ab9bad2d4d54f2b5cf9f443b9d6db77ffcb0`.
  - Cleanup receipt (line 183): `CLEANUP_RECEIPT head=1a389e6c status_entries=0 src_hip_files=0 kfd_processes=0`.
