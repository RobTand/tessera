# RDNA Register-Direct W4A16 (`bf16`) & W4A4 (`a4`) Shared Split-K Measurements

Tracking issue: https://github.com/RobTand/tessera/issues/2041 (`[P2]`)  
Shared planner: `src/tessera/serving/csrc/rdna_regdirect_common.cuh` (introduced in https://github.com/RobTand/tessera/issues/1949; extended with `slice_block` and `work_range` in https://github.com/RobTand/tessera/issues/2041).  
Wired consumers (Wave 6B): `tessera.rdna_regdirect_bf16` (W4A16) and `tessera.rdna_regdirect_a4` (W4A4).  
Follow-up:
- W4A4 (`a4`) partial-cost calibration trade-off (`celestia` `down/M32`, `void` `gate_up/M128`): https://github.com/RobTand/tessera/issues/2077 (`[P2]`, `needs-decision`, `measurement-needed`).

## 1. Environments & Commit Scope

Live dual-GPU verification and counterbalanced 58-case ABBA A/B sweeps were executed at candidate commit `e8566907d39ae0d25f11881c8b9cee8127f5221e` against Wave 6A baseline `2ea5a66ee44f8876ada81d92557d46ffe0510a93` (subsequent merge of Wave 6A `4c5906d2a` into the Wave 6B branch carried only comment, documentation, and Bazel updates plus `origin/master` `c3420d9b6`, with zero functional diff to `rdna_regdirect_common.cuh`, `rdna_regdirect_bf16.{cu,cuh}`, or `rdna_regdirect_a4.{cu,cuh}`).

| Property | `void` (`gfx1151`, Strix Halo Radeon 8060S) | `celestia` (`gfx1201`, Radeon RX 9070 XT) |
| --- | --- | --- |
| ROCm / HIP version | `7.13.60980-c76140fa27` | `7.1.52801-9999` (runtime `7.1.52802`) |
| Compiler | `AMD clang version 23.0.0git` (`7beee31bc454a713...`) | `Ubuntu clang version 21.1.8 (6ubuntu1)` |
| PyTorch | `2.12.0a0+rocm7.13.0a20260411` | `2.12.1+rocm7.1` |
| `multiProcessorCount` / `sharedMemPerBlock` | `20` WGPs / `65536` B | `32` WGPs / `65536` B |
| Board power telemetry source | `/sys/class/drm/card0/device/hwmon/hwmon7/power1_average` | `amdgpu` board power sensor (`hwmon`) |

## 2. Dual-Silicon 58-Case Counterbalanced ABBA A/B (`2ea5a66ee` -> `e8566907d`)

**Harness provenance (not committed to the repo):**
- **`celestia` (`gfx1201`):** Temporary pipe-synchronized two-worker ABBA/BAAB harness (deleted by EXIT trap; archived raw log `/home/rob/.cache/tessera-amd-ab/w6b-e8566907d-celestia.log` on `celestia`, W4A16 table at line 1625, W4A4 table at line 2258). Each lane completed 58 cases × 4 periods = 232 periods (`464` total); each period ran `>= 1 s` warmup, `64` HIP-event graph replays, and `>= 2 s` board-power sampling. Routed cases used `E = 8` experts, `top_k = 2`, and `M` total routes.
- **`void` (`gfx1151`):** Temporary pipe-synchronized two-worker ABBA harness (deleted by EXIT trap; archived raw log `/home/rob/.cache/tessera-amd-ab/w6b-e8566907d-void-ab.log` on `dl380g10`). Note: an earlier `E = 8` W4A16 attempt inside `/home/rob/.cache/tessera-amd-ab/w6b-e8566907d-void.log` (on `dl380g10`, lines 202–267) tripped our `< 64 MiB` live Torch safety assertion on `bal/gate_up/L10/M32` (`111.58 MiB`) and aborted cleanly; the completed sweep in `w6b-e8566907d-void-ab.log` used `E = 4` experts (`top_k = 2`) for routed W4A16 `gate_up` (`56.74 MiB < 64 MiB`) and `E = 8` experts for routed W4A16 `down` and all W4A4 routed cases (`29.67 MiB < 64 MiB`).

All 58 cases per lane:
- **Dense (`n = 36`)**: `{gate_up, down} × L ∈ {10, 12, 14} × M ∈ {1, 8, 16, 32, 64, 128}`.
- **Balanced routed (`n = 12`)**: `{gate_up, down} × L ∈ {10, 12, 14} × M ∈ {8, 32}`.
- **Skewed routed (`n = 10`)**: `{gate_up, down} × L ∈ {12, 14} × M ∈ {16, 64}` plus `down_h12 × L ∈ {12, 14} × M = 16`.

### 2.1 W4A16 (`tessera.rdna_regdirect_bf16`) Summary

| Metric | `celestia` (`gfx1201`) | `void` (`gfx1151`) |
| --- | --- | --- |
| Overall 58-case speedup geomean | **`1.04622×`** (`42/58` faster; `1` case `< 0.97×`) | **`1.0386×`** (`34/58` faster; `11` cases `< 0.97×`) |
| Dense speedup geomean (`n = 36`) | **`1.06796×`** (`29/36` faster; `+6.11%` GFLOP/J) | **`1.0524×`** (`+5.06%` GFLOP/J) |
| Balanced routed speedup geomean (`n = 12`) | **`1.02068×`** (`8/12` faster; `+2.29%` GFLOP/J) | **`1.0232×`** (`+2.31%` GFLOP/J) |
| Skewed routed speedup geomean (`n = 10`) | `1.00080×` (`5/10` faster; `-0.44%` GFLOP/J) | `1.0083×` (`+0.96%` GFLOP/J) |
| Overall board energy efficiency (`GFLOP/J`) | `23.8655 -> 24.4947` (**`+2.64%`**) | `92.392 -> 95.875` (**`+3.77%`**) |
| Peak live Torch allocation | `56.93 -> 57.70 MiB` | `56.74 -> 56.74 MiB` |
| Output parity | `5,783,172 / 5,783,680` exact (`diff_words = 508`, **`same_splits_diffs = 0`** across `4,733,952` words; `26` split-changed cases) | `7,455,178 / 7,455,872` exact (`diff_words = 694`; `same_splits_diffs` not separately logged on `void`) |
| Notable wins | `dense/gate_up/L12/M64`: `102.931 -> 66.781 µs` (**`1.54132×`**) | `dense/gate_up/L10/M64` (`1.308×`), `L12/M64` (`1.293×`), `L14/M128` (`1.191×`), `dense/down/L10/M32` (`1.299×`) |

**Every W4A16 case `< 0.97×`:**
- **`celestia` (`1` case):** `dense/down/L10/M32` (`37.151 -> 44.910 µs`, `0.82722×`, bimodal candidate period medians `37.32 / 52.50 µs` vs baseline `37.22 / 37.08 µs`).
- **`void` (`11` cases):** `dense/gate_up/L12/M8` (`46.08 -> 52.79 µs`, `0.8728×`, `diffs=2`), `dense/gate_up/L12/M16` (`53.06 -> 56.99 µs`, `0.9310×`, `diffs=7`), `dense/down/L10/M1` (`29.74 -> 33.90 µs`, `0.8772×`, `diffs=1`), `dense/down/L12/M1` (`36.47 -> 42.99 µs`, `0.8484×`, `diffs=0`), `dense/down/L12/M8` (`31.32 -> 32.39 µs`, `0.9669×`, `diffs=7`), `dense/down/L12/M16` (`35.63 -> 38.26 µs`, `0.9312×`, `diffs=0`), `dense/down/L12/M32` (`45.13 -> 50.20 µs`, `0.8989×`, `diffs=0`), `bal/gate_up/L10/M32` (`183.28 -> 189.43 µs`, `0.9675×`, `diffs=0`), `bal/down/L12/M8` (`189.62 -> 197.01 µs`, `0.9625×`, `diffs=0`), `bal/down/L14/M8` (`256.25 -> 273.26 µs`, `0.9377×`, `diffs=0`), `skew/down/L12/M16` (`207.31 -> 220.52 µs`, `0.9401×`, `diffs=0`).

### 2.2 W4A4 (`tessera.rdna_regdirect_a4`) Summary

| Metric | `celestia` (`gfx1201`) | `void` (`gfx1151`) |
| --- | --- | --- |
| Overall 58-case speedup geomean | **`1.04828×`** (`36/58` faster; `6` cases `< 0.97×`) | **`1.0580×`** (`45/58` faster; `5` cases `< 0.97×`) |
| Dense speedup geomean (`n = 36`) | **`1.05487×`** (`23/36` faster; `+4.20%` GFLOP/J) | **`1.0637×`** (`+6.37%` GFLOP/J) |
| Balanced routed speedup geomean (`n = 12`) | **`1.04515×`** (`10/12` faster; `+5.79%` GFLOP/J) | **`1.0729×`** (`+7.21%` GFLOP/J) |
| Skewed routed speedup geomean (`n = 10`) | **`1.02857×`** (`3/10` faster; `+4.01%` GFLOP/J) | **`1.0205×`** (`+2.07%` GFLOP/J) |
| Overall board energy efficiency (`GFLOP/J`) | `24.3798 -> 25.5246` (**`+4.70%`**) | `45.335 -> 47.960` (**`+5.79%`**) |
| Peak live Torch allocation | `28.97 -> 30.52 MiB` | `29.67 -> 29.67 MiB` |
| Output parity | **`5,783,680 / 5,783,680` exact** (`diff_words = 0`, **`same_splits_diffs = 0`**, across `31` split-changed cases) | `7,454,423 / 7,455,872` exact (`diff_words = 1,449`; `same_splits_diffs` not separately logged on `void`) |
| Notable wins | `dense/gate_up/L10/M128` (`1.36621×`), `L12/M128` (`1.35696×`), `L14/M128` (`1.24398×`) | `dense/down/L14/M8` (`1.357×`), `L10/M32` (`1.346×`), `L12/M32` (`1.304×`), `L14/M32` (`1.140×`), `bal/gate_up/L12/M8` (`1.255×`) |

**Every W4A4 case `< 0.97×`:**
- **`celestia` (`6` cases, all `diff_words = 0`):** `dense/down/L12/M32` (`53.791 -> 71.401 µs`, `0.75336×`), `dense/down/L14/M32` (`57.691 -> 72.480 µs`, `0.79595×`), `dense/down/L12/M8` (`28.980 -> 31.240 µs`, `0.92764×`), `dense/down/L10/M8` (`28.220 -> 29.880 µs`, `0.94444×`), `dense/gate_up/L12/M16` (`39.341 -> 40.940 µs`, `0.96093×`), `dense/gate_up/L10/M16` (`39.240 -> 40.500 µs`, `0.96888×`).
- **`void` (`5` cases):** `dense/down/L10/M8` (`29.57 -> 39.07 µs`, `0.7568×`, `diffs=0`), `dense/gate_up/L10/M128` (`258.42 -> 323.06 µs`, `0.7999×`, `diffs=69`), `dense/gate_up/L12/M128` (`260.65 -> 325.02 µs`, `0.8019×`, `diffs=85`), `dense/gate_up/L10/M16` (`48.45 -> 52.20 µs`, `0.9281×`, `diffs=0`), `dense/gate_up/L14/M32` (`78.14 -> 83.09 µs`, `0.9404×`, `diffs=0`).

The reproducible W4A4 split-decision outliers (`celestia` `dense/down/L12,L14/M32` where unified `rho_den = 6` picks `s = 4` despite faster 4-bit E2M1 K-groups vs 4 B FP32 partials, and `void` `dense/gate_up/L10,L12/M128` where `s = 4` narrowly beats 1-wave `s = 1`) are filed for decision in https://github.com/RobTand/tessera/issues/2077 (`[P2]`, `needs-decision`, `measurement-needed`).

## 3. BuildBuddy CPU / Dual-Clang ISA & Live Dual-GPU Verification Receipts

### 3.1 BuildBuddy Remote Verification (amd64 CPU executors, `0` CUDA allocations)

- **Rule 8 pre-fix failures (new tests on unfixed `2ea5a66ee`, temp commit `d9048e0c8`):**
  - [BuildBuddy `5c4b1a05`](https://app.buildbuddy.io/invocation/5c4b1a05-6105-4f9b-8d03-89041d628c5b) / [child `d9e53979`](https://app.buildbuddy.io/invocation/d9e53979-0d42-4882-a61c-2344446f9054):
    - `//tests:test_rdna_regdirect_bf16`: `FAIL bf16_gfx1201_gu_L12_M64: got 1 expected 4`, `FAIL bf16_gfx1201_gu_L14_M64: got 1 expected 2`, `FAIL bf16_gfx1151_dn_L12_M64: got 1 expected 2`, `test_loader_and_input_boundary`: `Right contains one more item: 'rdna_regdirect_common.cuh'`.
    - `//tests:test_rdna_regdirect_a4`: `FAIL a4_gfx1201_gu_L12_M128: got 1 expected 2`, `FAIL a4_gfx1151_dn_L12_M32: got 1 expected 2`, `FAIL a4_gfx1151_dn_L14_M32: got 1 expected 2`, `test_api_validation_and_loader`: `('rdna_regdirect_a4.cu', 'rdna_regdirect_a4.cuh') != ('rdna_regdirect_a4.cu', 'rdna_regdirect_a4.cuh', 'rdna_regdirect_common.cuh')`.
- **Dual-Clang ISA & `UDIV` audit (`e8566907d` vs `2ea5a66ee`, Ubuntu Clang `21.1.8` & AMD Clang `23.0.0git 7beee31b`, `gfx1151` & `gfx1201`):**
  - [BuildBuddy `ee8464ef`](https://app.buildbuddy.io/invocation/ee8464ef-8e7c-4093-b383-5c93db5a0711) (`DUAL_CLANG_ISA_AND_DINS_PASS`): **all 23 `bf16` and 57 `a4` kernels** across both compilers and both targets — **0 static LDS bytes, 0 private bytes, 0 SGPR spills, 0 VGPR spills, `d_vgpr = [+0, +0]`, `d_sgpr = [-2, +0]` (`bf16`) / `[+0, +0]` (`a4`), 0 `UDIV` / `v_rcp_f64` / `PROBE_NODIV` hits** (`dense +0`, `dump +0`, `routed +94..+140`, `reducer +90..+117` instructions).
- **Uncached 11-target CPU suite (`--config=remote --jobs=16 --nocache_test_results`):**
  - At `e8566907d`: [BuildBuddy `8f0422aa`](https://app.buildbuddy.io/invocation/8f0422aa-8a4c-49b8-97f8-cb220b127071) / [child `d181906d`](https://app.buildbuddy.io/invocation/d181906d-b3ad-40e5-8acf-1a961b0b693c) — **11/11 targets passed** (`//tests:test_rdna_regdirect_bf16`, `.bytes`, `//tests:test_rdna_regdirect_a4`, `.bytes`, `//tests:test_rdna_regdirect`, `.bytes`, `//tests:test_rdna_regdirect_two_term`, `.bytes`, `//tests:test_rdna_quant_contract`, `//tests:test_rdna_window`, `//tests:test_issue_refs`).

### 3.2 Live Dual-GPU Verification on `e8566907d39ae0d25f11881c8b9cee8127f5221e`

Repo verification scripts (`tests/csrc/check_rdna_regdirect_bf16.py`, `sha256:c1270f9d6c61b8d401e3827e64760248e2a7131a8e1f95c22a1838c9e05aadf7`; `tests/csrc/check_rdna_regdirect_a4.py`, `sha256:85e1794750db6eb3bb3295b11c5d11cde51aca9e085447d8a786e94b3f656dc7`):

```sh
PYTHONPATH=src python3 tests/csrc/check_rdna_regdirect_bf16.py --target <arch>
PYTHONPATH=src python3 tests/csrc/check_rdna_regdirect_a4.py --target <arch>
PYTHONPATH=src pytest -q --strict-cuda --surface-json <path> tests/test_rdna_regdirect_bf16.py tests/test_rdna_regdirect_a4.py
```

- **`celestia` (`gfx1201`, RX 9070 XT, off-repo log `/home/rob/.cache/tessera-amd-ab/w6b-e8566907d-celestia.log` on `celestia`):**
  - `check_rdna_regdirect_bf16.py --target gfx1201` (including `partials_offset=2` fallback at `test_rdna_regdirect_bf16.hip:527`): 23 symbols, `0` static LDS / `0` private / `0/0` spills; `PASS exact_comparisons=3718228 banded_comparisons=0 total_comparisons=3718228` (`exit=0`).
  - `check_rdna_regdirect_a4.py --target gfx1201` (including L-3 `routes=21 > bm=16` `planned=4 -> live=2` at `test_rdna_regdirect_a4.hip:550` and `partials_offset=1` fallback at `:555`): 50 variants + 4 reducers, `0` static LDS / `0` private / `0/0` spills; `PASS 1913833 E2M1 nibbles and BF16 outputs` (`exit=0`; delegate verification also printed `a4 L-3 PASS routes=21 bm=16 planned_splits=4 live_splits=2`).
  - Cold (`25.94 s`) & warm (`6.59 s`) `pytest --strict-cuda -n 2 --dist worksteal`: **83 passed, 0 failed, 0 error, 0 skipped, `not_collected=[]`, `skip_reasons={}`, `cuda_surface.executed=7`**, `0` hipBLASLt `DT_NEEDED` entries on both extensions, exact cold=warm `.so` SHA-256 parity (`a4`: `152fd202612b6d8b...`, `bf16`: `b80b8a964aad1a79...`).
  - Cleanup receipt: `head=b4405cc3 status_entries=0 src_hip_files=0 kfd_processes=0`.
- **`void` (`gfx1151`, Strix Halo Radeon 8060S, off-repo logs `/home/rob/.cache/tessera-amd-ab/w6b-e8566907d-void.log` & `w6b-e8566907d-void-ab.log` on `dl380g10`):**
  - `check_rdna_regdirect_bf16.py --target gfx1151` (including `partials_offset=2` fallback at `test_rdna_regdirect_bf16.hip:527`): 23 symbols, `0` static LDS / `0` private / `0/0` spills; `PASS exact_comparisons=3617340 banded_comparisons=64839 total_comparisons=3682179` (`exit=0`).
  - `check_rdna_regdirect_a4.py --target gfx1151` (including L-3 `routes=21 > bm=16` `planned=4 -> live=2` at `test_rdna_regdirect_a4.hip:550` and `partials_offset=1` fallback at `:555`): 50 variants + 4 reducers, `0` static LDS / `0` private / `0/0` spills; `PASS 1867342 E2M1 nibbles and BF16 outputs` (`exit=0`).
  - Cold (`44.66 s`) & warm (`3.50 s`) serial `pytest --strict-cuda`: **83 passed, 0 failed, 0 error, 0 skipped, `not_collected=[]`, `skip_reasons={}`, `cuda_surface.executed=7`**, `EXT_DT_NEEDED_HIPBLASLT=0`, exact cold=warm `.so` SHA-256 parity (`a4`: `b53613157c356f07...`, `bf16`: `32705730b83bac73...`, `rdna_quant`: `94ce8f73286cab12...`), matching cold/warm population digest `sha256:d107c1b94ff9b389f1a388aacfe176cde6108de0d40274bad8449c8a164b72b8`.
  - Cleanup receipt (`w6b-e8566907d-void-ab.log`): `head=53bfcc17 status_entries=0 src_hip_files=0 kfd_processes=0`.
