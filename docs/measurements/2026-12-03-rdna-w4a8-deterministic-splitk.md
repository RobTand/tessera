# RDNA Register-Direct W4A8 Deterministic Per-Layer Split-K Order Measurements

Tracking issue: https://github.com/RobTand/tessera/issues/1864  
Implementation commit (code, tests, and normative `docs/ARCHITECTURE.md` update): `214ce39b3b0950f22603568aeac813d51ae0c2ca`  
ABBA benchmark commit (identical device kernels; `git diff d251e8a13..214ce39b3 -- src/` adds only two host-side `shape.parts == expected_parts` checks in `launch()` and `run()`): `d251e8a13cbcfdc7924806e77b482291bcbbfc41`  
Baseline commit: `4cef34406dcb97db96b494265e312731702b51c3`  
Touched runtime files: `src/tessera/serving/csrc/rdna_regdirect_common.cuh`, `src/tessera/serving/csrc/rdna_regdirect.cuh`, `src/tessera/serving/csrc/rdna_regdirect.cu`.

## 1. Scope & Hardware Availability Disclosure

- Live ROCm verification and counterbalanced A/B latency and board-power measurements were run on `celestia` (`gfx1201`, Radeon RX 9070 XT, 32 WGPs, `torch 2.12.1+rocm7.1`, HIP runtime `7.1.52802`, `ROCPROFILER_REGISTER_ENABLED=0`) in `/home/rob/.cache/tessera-amd-work`. Every `celestia` run verified clean idle pre-state and post-state (`kfd_processes=0`, `status_entries=0`, `src_hip_files=0`).
- `void` (`gfx1151`, Strix Halo Radeon 8060S) was offline throughout this session. `gfx1151` coverage at `214ce39b3` is therefore **compile-only ISA / VGPR / SGPR / spill verification** (`tests/csrc/check_rdna_regdirect.py gfx1151 --compile-only`, all 85 kernel variants + all 8 split reducers, zero spills). Live `gfx1151` execution, paired check, `--strict-cuda` pytest, and `gfx1151` ABBA latency/power remain unmeasured until `void` returns online.
- Scope of `#1864`: standalone W4A8 (`tessera.rdna_regdirect`, both single-term and two-term paired FP8 residual). Adopting `canonical_parts` + balanced binary-tree reduction in W4A16 (`rdna_regdirect_bf16`) and W4A4 (`rdna_regdirect_a4`) is tracked separately before their serving admission.
- Serving KL against a BF16 teacher was not run here; this change enforces bitwise Split-K reduction invariance across batch sizes, routed expert distributions, live split collapses, and device capacities on a given target architecture.

## 2. Baseline Drift Reproduction & Rule 8 Pre-Fix REDs

### 2.1 Live `gfx1201` batch-size & routing drift on baseline `4cef34406`

Constructed fixture (`N=4096, G=256, P=1, L=12`, rate 4; decoded weights `448.0` at canceling positions and `1.0` at small positions; activations `+448.0` in group `0`, `-448.0` in group `192`, `0.0078125` in one lane of each of groups `64..127`; all rows identical):

| Mode / Case | `live_slices` | BF16 word | Mismatches vs `M=1` / 1-row ref |
| --- | ---: | --- | ---: |
| Dense `M=1` | `16` | `0x3f00` (`0.5`) | reference |
| Dense `M=16`, `M=32`, `M=64` | `4` | `0x3f00` (`0.5`) | `0` |
| Dense `M=128` | `2` | `0x0000` (`0.0`) | `524,288 / 524,288` |
| Routed `E=4, top_k=1`: expert 0 gets `1` row (ref) | `16` | `0x3f00` (`0.5`) | reference |
| Routed `E=4, top_k=1`: expert 0 gets `16/32/64` rows (all → 0) | `4` | `0x3f00` (`0.5`) | `0` |
| Routed `E=4, top_k=1`: expert 0 gets `128` rows (all → 0) | `1` | `0x0000` (`0.0`) | `524,288 / 524,288` |
| Routed `E=4, top_k=1`: expert 0 gets `1` row of `64` (63 → expert 1) | `2` | `0x0000` (`0.0`) | `4,096 / 4,096` |

### 2.2 Verbatim Rule 8 Pre-Fix Failures

1. **Host C++ header test compile RED (`rc=2`, on `4cef34406` `src/`):** compiling new `tests/csrc/test_rdna_regdirect.hip` against unmodified `4cef34406` headers failed because `LaunchShape` had no member `parts` and `canonical_parts`, `carry_planes_for`, and `valid_canonical_parts` were undeclared.
2. **Host C++ Split-K planning RED (`rc=1`, on `4cef34406` `src/`):** baseline `plan_splits` without the `canonical_parts` cap produced `baseline_splits high_wg_M1=8 M64=4 M128=2 M256=1` (exceeding `canonical_parts(4096, 256) == 4`).
3. **Live `celestia` (`gfx1201`) pytest RED (`rc=1`, `git diff 4cef34406 -- src/` empty):** running `tests/test_rdna_regdirect.py -k test_split_k_order_invariant_across_batches_and_routing` failed (`1 failed, 62 deselected`):
   ```text
   AssertionError: row B got 0x0 expected 0x3c00
   assert tensor(False)
   tests/test_rdna_regdirect.py:742: AssertionError
   ```
4. **Live `celestia` (`gfx1201`) non-canonical `parts` refusal RED (`rc=1`, `git diff d251e8a13 -- src/` empty):** running `tests/csrc/check_rdna_regdirect.py gfx1201` with `tests/csrc/test_rdna_regdirect.hip` from `214ce39b3` against pre-tightening `launch()` at `d251e8a13` failed:
   ```text
   FAIL w4a8_non_canonical_parts: got hipErrorInvalidValue expected hipErrorInvalidConfiguration
   ```

## 3. ISA, VGPR, Occupancy & Correctness Receipts (`214ce39b3`)

### 3.1 Compile-only `gfx1151` and live `gfx1201` ISA / VGPR / spill summary

All 85 producer variants (`kernel` and `kernel_paired`) and all 8 split reducers (`reduce_splits` and `reduce_splits_paired`) compiled with `static_LDS_bytes = 0`, `private_bytes = 0`, `SGPR_spills = 0`, and `VGPR_spills = 0` on both targets:

| Target | Baseline `4cef34406` VGPRs (min / max, 85 variants) | Candidate `214ce39b3` VGPRs (min / max, 85 variants) | Spills (SGPR / VGPR / private B) |
| --- | --- | --- | --- |
| `gfx1151` (`--compile-only`) | `79 / 233` | `79 / 237` (`+4` max) | `0 / 0 / 0` |
| `gfx1201` (live) | `79 / 186` | `79 / 189` (`+3` max) | `0 / 0 / 0` |

`L ∈ {12, 14}, dump = 0` VGPRs used (`paired=1 / paired=0`, identical between `d251e8a13` and `214ce39b3`):

| `L` | `P / NT` | `MT=1` (`gfx1201` base → cand) | `MT=2` (`gfx1201` base → cand) | `MT=4` (`gfx1201` base → cand) | `MT=1` (`gfx1151` base → cand) | `MT=2` (`gfx1151` base → cand) | `MT=4` (`gfx1151` base → cand) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `12` | `1 / 1` | `99/98 → 103/102` | `120/122 → 124/126` | `163/163 → 169/175` | `133/133 → 137/137` | `164/164 → 171/171` | `194/194 → 195/195` |
| `12` | `2 / 1` | `158/157 → 162/161` | `183/185 → 187/189` | `—` | `195/195 → 199/199` | `232/232 → 236/236` | `—` |
| `12` | `2 / 2` | `158/157 → 162/161` | `183/185 → 187/189` | `—` | `180/180 → 184/184` | `203/203 → 207/207` | `—` |
| `14` | `1 / 1` | `99/98 → 103/102` | `116/116 → 123/125` | `163/163 → 168/174` | `126/126 → 130/130` | `139/139 → 141/141` | `190/190 → 191/191` |
| `14` | `2 / 1` | `158/157 → 162/161` | `182/184 → 186/188` | `—` | `180/180 → 184/184` | `202/202 → 206/206` | `—` |
| `14` | `2 / 2` | `158/157 → 162/161` | `182/184 → 186/188` | `—` | `180/180 → 184/184` | `202/202 → 206/206` | `—` |

Live `gfx1201` occupancy (`device=gfx1201 wave=32 processors=32`) and standalone HIP verifiers at `214ce39b3` (including full `parts = 32` single-term and paired `P ∈ {1, 2}` coverage across all `splits ∈ {32, 16, 8, 4, 2, 1}` and `w4a8_non_canonical_parts` refusal):

```text
L10 P1 NT1 MT1 dump=1 static=0 dynamic=1024  alu_blocks=16 resident_blocks=512
L12 P1 NT1 MT4 dump=0 static=0 dynamic=4096  alu_blocks=8  resident_blocks=256
L13 P1 NT1 MT1 dump=0 static=0 dynamic=8192  alu_blocks=14 resident_blocks=448
L14 P1 NT1 MT1 dump=0 static=0 dynamic=16384 alu_blocks=14 resident_blocks=256
L14 P2 NT2 MT2 dump=0 static=0 dynamic=32768 alu_blocks=8  resident_blocks=128
# Four FP32 WMMA probes (cancellation, all-negative, zero-mass, signed-zero): banded=0, peak_abs_error_over_mass=0x0p+0
PASS exact_comparisons=5081485 banded_comparisons=0 peak_bf16_ulps=0
PASS arch=gfx1201 exact_comparisons=225120 banded_comparisons=0 peak_bf16_ulps=0
```

### 3.2 Suite & Dynamic-Link Receipts at Exact `214ce39b3b0950f22603568aeac813d51ae0c2ca`

- **Live `celestia` (`gfx1201`) serial `--strict-cuda` 4-file pytest** (`tests/test_rdna_regdirect.py`, `tests/test_rdna_regdirect_two_term.py`, `tests/test_rdna_regdirect_bf16.py`, `tests/test_rdna_regdirect_a4.py`; clean pre- and post-state `kfd_processes=0`, `status_entries=0`, `src_hip_files=0`):
  - `175 passed, 0 failed, 0 error, 0 skipped, 0 xfailed, 0 xpassed` in `6.06 s`; `skip_reasons = {}`, `not_collected = []`, `cuda_surface.executed = 15` (floor), `box_artifact_skips = {}`.
  - Surface JSON `/tmp/tessera-1864-gfx1201-214ce39b3.json` `sha256`: `dc881c09eceb11fa02716778d657a6ada3a659cddd1141df27d1cc0d6cb389cd`.
  - `source_identity`: `snapshot_commit = 214ce39b3b0950f22603568aeac813d51ae0c2ca`, `sha256 = 28e63ac76135169e19912860ddea63581f123cdbe50f2ea57f4c943e8f2c25ae`, `verification = verified`, `files_verified = 2342`, `measurement_span.agrees = true`.
  - `readelf -d` on `tessera_rdna_regdirect_gfx1201_d14543d00036ca4a0040b5a4e94b74ea23efe00b68f667742c3305be4acdb1ec.so`: `0` `hipBLASLt` entries in `DT_NEEDED`.
- **Approved `bbrun.py` (`selfhosted-amd64`, uncached `--nocache_test_results --noremote_accept_cached`, 7 targets):**
  - [Wrapper `50213a05-ae37-4d73-a9fd-1138a92e56ef`](https://app.buildbuddy.io/invocation/50213a05-ae37-4d73-a9fd-1138a92e56ef) (`bazelExitCode=OK`, `artifact scan: PASS`) / [Child `4ab9afd2-be10-496a-af54-07debe42d36b`](https://app.buildbuddy.io/invocation/4ab9afd2-be10-496a-af54-07debe42d36b) (`bazelExitCode=SUCCESS`, `commitSha=214ce39b3b0950f22603568aeac813d51ae0c2ca`, `7 / 7 PASSED` in `14.4 s`, all 7 `TestRunner` actions executed uncached on self-hosted amd64 worker `0d7f75c2-dda6-4860-bd6a-b620c4665b63`, `status=0`): `//tests:test_rdna_regdirect`, `//tests:test_rdna_regdirect.bytes`, `//tests:test_rdna_regdirect_two_term`, `//tests:test_rdna_regdirect_two_term.bytes`, `//tests:test_rdna_regdirect_bf16`, `//tests:test_rdna_regdirect_a4`, `//tests:test_issue_refs`.
- **Flux CPU 7-file xdist (`-n 4 --dist worksteal`) on `dl380g10`** (`test_rdna_regdirect.py`, `test_rdna_regdirect_two_term.py`, `test_rdna_regdirect_bf16.py`, `test_rdna_regdirect_a4.py`, `test_issue_refs.py`, `test_graph_impact.py`, `test_directory_read_census.py`):
  - `233 passed, 0 failed, 17 skipped` in `41.40 s` (`torch 2.11.0+cpu`, `cuda_surface.executed = 0`, `not_collected = []`).
  - Verbatim skip reasons: `7 requires a gfx1151 or gfx1201 ROCm device`, `5 requires a ROCm device`, `3 requires live ROCm gfx1151 or gfx1201`, `2 TESSERA_SRCDEPS_RS names no tessera-srcdeps-rs binary`.
  - Surface JSON `/tmp/tessera-1864-cpu-214ce39b3.json` `sha256`: `0ce9e99b52b0df2a889f6c6d5dd5d4d1d2ab259e874085ec7b5cc1f22c37b83a`.
  - `source_identity`: `snapshot_commit = 214ce39b3b0950f22603568aeac813d51ae0c2ca`, `sha256 = 28e63ac76135169e19912860ddea63581f123cdbe50f2ea57f4c943e8f2c25ae` (identical source digest to `celestia`), `verification = verified`, `files_verified = 2342`, `measurement_span.agrees = true`, all 4 workers `gw0..gw3` agree.
- **Static & merge checks:** `tools/bazel/build_files.py --check` (exit 0), `tools/ci/graph_impact_tessera.py check` (`U 12.4% -> 12.4%, SCC max 1 -> 1, new tests 0, new edges 0, none to a hub`), `git merge-tree --write-tree origin/master HEAD` clean.

## 4. Counterbalanced ABBA/BAAB Latency & Board-Power Benchmark (`celestia`, `gfx1201`)

Protocol: `A = 4cef34406dcb97db96b494265e312731702b51c3`, `B = d251e8a13cbcfdc7924806e77b482291bcbbfc41` (identical device kernels to `214ce39b3`; only two host-side `shape.parts == expected_parts` checks were added in `214ce39b3`), clean pre- and post-state (`kfd_processes=0`, `status_entries=0`, `src_hip_files=0`), 6 alternating ABBA/BAAB rounds (12 processes per arm), 16 warmups + 32 timed calls per case, median across processes of each process's median. Dense and paired cases used HIP graph replay; routed cases ran eager. Both arms received identical seeded inputs with mixed per-group rates cycling `(8, 1, 3, 4, 2, 7, 5, 6)`; paired cases ran dense with `x_lo`; routed cases used seeded `top_k = 2` routes. Live slice counts were read from the Split-K scratch and matched across all 12 processes of each arm. Speedup is `base / cand` (`> 1.0` = faster candidate).

| Case | `M` | Slices `base → cand` | Base µs | Cand µs | Speedup (`base/cand`) |
| --- | ---: | :---: | ---: | ---: | ---: |
| dense `down` `N4096 G88 L12` | `1` | `4 → 4` | `32.04` | `31.63` | `1.013` |
| dense `down` `N4096 G88 L12` | `16` | `4 → 4` | `33.97` | `34.00` | `0.999` |
| dense `down` `N4096 G88 L12` | `64` | `1 → 1` | `59.58` | `60.79` | `0.980` |
| dense `down` `N4096 G88 L12` | `128` | `1 → 1` | `66.51` | `68.44` | `0.972` |
| dense `down` `N4096 G88 L12` | `256` | `1 → 1` | `126.09` | `109.18` | `1.155` |
| dense `down` `N4096 G88 L12` | `512` | `1 → 1` | `201.33` | `202.45` | `0.994` |
| dense `down` `N4096 G88 L14` | `1` | `4 → 4` | `29.60` | `29.09` | `1.018` |
| dense `down` `N4096 G88 L14` | `16` | `4 → 4` | `31.31` | `31.34` | `0.999` |
| dense `down` `N4096 G88 L14` | `64` | `1 → 1` | `53.26` | `54.16` | `0.983` |
| dense `down` `N4096 G88 L14` | `128` | `1 → 1` | `59.73` | `61.28` | `0.975` |
| dense `down` `N4096 G88 L14` | `256` | `1 → 1` | `127.29` | `109.70` | `1.160` |
| dense `down` `N4096 G88 L14` | `512` | `1 → 1` | `190.41` | `202.33` | `0.941` |
| dense `down` `N4096 G256 L12` | `1` | **`16 → 4`** | `43.28` | `44.72` | `0.968` |
| dense `down` `N4096 G256 L12` | `64` | `4 → 4` | `84.95` | `84.36` | `1.007` |
| dense `down` `N4096 G256 L12` | `128` | `2 → 2` | `160.14` | `160.54` | `0.998` |
| dense `down` `N4096 G256 L12` | `256` | `1 → 1` | `336.73` | `319.77` | `1.053` |
| dense `gate_up` `N1408 G256 P2 L12` | `1` | `8 → 8` | `43.21` | `42.40` | `1.019` |
| dense `gate_up` `N1408 G256 P2 L12` | `16` | `8 → 8` | `45.70` | `45.83` | `0.997` |
| dense `gate_up` `N1408 G256 P2 L12` | `64` | `4 → 4` | `72.48` | `71.81` | `1.009` |
| dense `gate_up` `N1408 G256 P2 L12` | `128` | `2 → 2` | `111.57` | `111.79` | `0.998` |
| dense `gate_up` `N1408 G256 P2 L12` | `256` | `1 → 1` | `203.90` | `196.85` | `1.036` |
| dense `gate_up` `N1408 G256 P2 L12` | `512` | `2 → 2` | `323.80` | `330.13` | `0.981` |
| dense `gate_up` `N1408 G256 P2 L14` | `1` | `4 → 4` | `52.20` | `52.24` | `0.999` |
| dense `gate_up` `N1408 G256 P2 L14` | `16` | `4 → 4` | `54.88` | `55.40` | `0.991` |
| dense `gate_up` `N1408 G256 P2 L14` | `64` | `2 → 2` | `86.11` | `86.97` | `0.990` |
| dense `gate_up` `N1408 G256 P2 L14` | `128` | `1 → 1` | `160.56` | `139.38` | `1.152` |
| dense `gate_up` `N1408 G256 P2 L14` | `256` | `2 → 2` | `218.06` | `219.05` | `0.995` |
| dense `gate_up` `N1408 G256 P2 L14` | `512` | `1 → 1` | `410.18` | `392.75` | `1.044` |
| routed `down` `E8 N4096 G88 L12 k2` | `8` | `1 → 1` | `78.78` | `79.09` | `0.996` |
| routed `down` `E8 N4096 G88 L12 k2` | `64` | `1 → 1` | `92.45` | `93.63` | `0.987` |
| paired `gate_up` `N1408 G256 P2 L14` | `1` | `4 → 4` | `52.36` | `52.40` | `0.999` |
| paired `gate_up` `N1408 G256 P2 L14` | `8` | `4 → 4` | `55.42` | `55.53` | `0.998` |
| paired `gate_up` `N1408 G256 P2 L14` | `32` | `2 → 2` | `86.96` | `88.04` | `0.988` |

**Geomean speedup (`base / cand`):** overall (33 cases) **`1.0108×`** (**`0.9973×`** across the 30 cases excluding the three `+15%` unchanged-slice outliers below), dense (28 cases) **`1.0139×`**, routed (2 cases) **`0.9917×`**, paired (3 cases) **`0.9950×`**.

**Board power** (`hwmon12/power1_average` for GPU `0000:03:00.0`, ABBA 2 runs/arm, 1.5 s ramp + 4.0 s integrated across the 33-case mix; paired cases counted as 2 terms identically in both arms):

| Arm | Run 1 | Run 2 | Mean W | Mean `GFLOP/J` |
| --- | --- | --- | ---: | ---: |
| Base (`4cef34406`) | `302.52 W`, `76.18 GFLOP/J` | `303.56 W`, `76.33 GFLOP/J` | `303.04 W` | `76.26` |
| Cand (`d251e8a13`) | `303.44 W`, `76.00 GFLOP/J` | `300.36 W`, `75.75 GFLOP/J` | `301.90 W` | `75.88` (`-0.5%`) |

**Caveats:**
- Per-case spread across the 12 processes was not logged, so three `+15%` cases (`down G88 L12/L14 M256` at `1.155×`/`1.160×` and `gate_up L14 M128` at `1.152×`, all with unchanged `1 → 1` slice counts where baseline medians looked elevated) should not be claimed as deterministic speedups; excluding them gives `0.9973×` across the remaining 30 cases. The worst individual case is `down G88 L14 M512` at `0.941×`, and the only slice-count change is `down N4096 G256 L12 M1` (`16 → 4` slices) at `0.968×`.
- Mean `GFLOP/J` delta (`-0.5%`) is within the run-to-run spread (`76.00` vs `75.75 GFLOP/J`), consistent with neutral performance and energy efficiency for deterministic Split-K invariance on `gfx1201`.
