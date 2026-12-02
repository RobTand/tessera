# RDNA Register-Direct Split-K Cost Model & Hardware Residency Measurements

Tracking issue: https://github.com/RobTand/tessera/issues/1949  
Shared planner: `src/tessera/serving/csrc/rdna_regdirect_common.cuh`  
Wired consumer (Wave 6A): `tessera.rdna_regdirect` (W4A8 + two-term FP8 residual).  
Follow-ups:
- Wave 6B (W4A16 `rdna_regdirect_bf16` and W4A4 `rdna_regdirect_a4` adoption + Wave 5B cleanup): https://github.com/RobTand/tessera/issues/2041 (`[P2]`).
- Large-M (`M >= 192`) persistent-grid Split-K trade-off decision: https://github.com/RobTand/tessera/issues/2056 (`[P2]`, `needs-decision`, `measurement-needed`).
- Paired-collapse `partial_width` mismatch fixture (N6) & reducer `% 16` alignment unit pin (L3): https://github.com/RobTand/tessera/issues/2063 (`[P3]`).
- Remove `SplitCostSpec::rho_den = 12` default (M6 nit): https://github.com/RobTand/tessera/issues/2064 (`[P3]`).

## 1. Environments, Versions & Hardware Roofline Baselines

All live GPU measurements were collected on two dedicated RDNA hosts:

| Property | `void` (`gfx1151`, Strix Halo Radeon 8060S) | `celestia` (`gfx1201`, Radeon RX 9070 XT) |
| --- | --- | --- |
| ROCm / HIP version | `7.13.60980-c76140fa27` | `7.1.52801-9999` (runtime `7.1.52802`) |
| Compiler | `AMD clang version 23.0.0git` (`7beee31bc454a713...`) | `Ubuntu clang version 21.1.8 (6ubuntu1)` |
| PyTorch | `2.12.0a0+rocm7.13.0a20260411` | `2.12.1+rocm7.1` |
| `hipDeviceProp_t.multiProcessorCount` | `20` (WGPs; 40 CUs) | `32` (WGPs; 64 CUs) |
| `sharedMemPerBlock` / `sharedMemPerMultiprocessor` | `65536` / `65536` B | `65536` / `2097152` B |
| `maxThreadsPerMultiProcessor` / `warpSize` | `2048` (64 Wave32 / WGP) / `32` | `2048` (64 Wave32 / WGP) / `32` |
| Physical last-level cache | `32 MiB` MALL (`2 MiB` L2) | `64 MiB` Infinity Cache |
| Sustained DRAM bandwidth (roofline probe) | `226.05 GB/s` | `610.91 GB/s` |
| Sustained LLC bandwidth (roofline working set) | `589.63 GB/s` (`16 MiB` probe in `32 MiB` MALL) | `827.26 GB/s` (`32 MiB` probe in `64 MiB` IC) |
| Measured LLC / DRAM bandwidth ratio | `2.61×` | `1.35×` |

## 2. True Silicon Concurrent Workgroup Residency vs. `hipOccupancyMaxActiveBlocksPerMultiprocessor`

In RDNA WGP mode (no `-mcumode`), `multiProcessorCount` (`20` / `32`) and `hipOccupancyMaxActiveBlocksPerMultiprocessor(..., 128, 0)` (`alu_blocks`, up to `16` 4-wave workgroups = 64 Wave32 / WGP) are **per WGP**, whereas on LDS-bound dynamic LDS sizes (`>= 8704` B on `gfx1151`, `>= 8192` B on `gfx1201`) `hipOccupancyMaxActiveBlocksPerMultiprocessor(..., 128, dynamic_lds)` divides by the `65536` B per-block/per-CU limit rather than the WGP's `128 KiB` LDS — returning at most half of actual hardware residency (`8 / 7 / 4 / 3 / 2 / 1` vs `16 / 14 / 8 / 7 / 4 / 2`, including `3` vs `7` at `16896` B). At ALU-capped small sizes (`1024` B on both GPUs and `4096` B on `gfx1201`), `hipOccupancy` returns `16` and matches hardware residency (`16/WGP`).

**Probe provenance:** Run from temporary standalone HIP harnesses (`mktemp -d /tmp/tessera-b1atom-*` / `mktemp -d /tmp/tessera-n1atom-*`, deleted by each host's EXIT trap and not committed to the repo), compiled with `hipcc -O3 --offload-arch=<arch>`. Archived raw logs:
- `void` (`gfx1151`): `/home/rob/.cache/tessera-amd-ab/w6-b1-atomic-void.log` (archived on `dl380g10`; its cleanup receipt at lines 11–12 reads `kfd_processes=1` rather than `0`, though measured peaks are at their theoretical upper bounds). Note: the older N1 table inside `/home/rob/.cache/tessera-amd-ab/w6-00ccd1ea6-n1n2-void.log:9-17` (on `dl380g10`) came from an earlier interval-overlap probe (`204/84/84/116/81/80/40`) and is not used in this table.
- `celestia` (`gfx1201`): `/home/rob/.cache/tessera-amd-ab/w6-b1-atomic-celestia.log` (archived on `celestia`; no cleanup receipt block was printed in that log). Note: `/home/rob/.cache/tessera-amd-ab/w6-00ccd1ea6-n1n2-celestia.log:42-57` (on `celestia`) holds an older probe, not used in §2.

The kernel launches `wgps * alu0 * 2` blocks (`640` on `void`, `1024` on `celestia`) of `128` threads, increments a global `active` atomic counter and tracks `atomicMax(peak, cur)`, holds all 4 waves resident across a bounded `wall_clock64()` spin (`1,000,000` ticks, loop cap `20,000,000`) bracketed by `__syncthreads()`, then decrements `active` (max of 3 trials per size). On both GPUs, `0 B` was omitted from the kernel launch (`hipOccupancy` query only) because the probe touches `smem[0]`.

| `dynamic_lds` (B) | `hipOccupancy` (`occ`) | `blocks_per_wgp` (`min(16, 2*floor(65536/lds))`) | `void` (`gfx1151`, 20 WGPs) measured peak (`peak / 20`) | `celestia` (`gfx1201`, 32 WGPs) measured peak (`peak / 32`) |
| ---: | ---: | ---: | ---: | ---: |
| `0` | `16` | `16` (`alu0`) | unmeasured (query only; `occ=16`) | unmeasured (query only; `occ=16`) |
| `1024` (`L=10 dump`) | `16` | `16` | `320` (`16.00/WGP`, exact) | `512` (`16.00/WGP`, exact) |
| `4096` (`gfx1201 L=12 dn`) | `16` | `16` | not probed (ALU-capped by inference) | `512` (`16.00/WGP`, exact) |
| `8192` (`gfx1201 L=12 gu`) | `8` | `16` | not probed (ALU-capped by inference) | `512` (`16.00/WGP`, exact `2× occ`) |
| `8704` (`gfx1151 L=12`) | `7` | `14` | `280` (`14.00/WGP`, exact `2× occ`) | not probed in atomic sweep (not a `gfx1201` size; older probe at `n1n2-celestia.log:45` excluded) |
| `16384` (`16 KiB`) | `4` | `8` | `160` (`8.00/WGP`, exact `2× occ`) | `256` (`8.00/WGP`, exact `2× occ`) |
| `16896` (`16.5 KiB`, synthetic) | `3` | `6` | `140` (`7.00/WGP`, `bpw` conservative) | `224` (`7.00/WGP`, `bpw` conservative) |
| `32768` (`32 KiB`) | `2` | `4` | `80` (`4.00/WGP`, exact `2× occ`) | `128` (`4.00/WGP`, exact `2× occ`) |
| `65536` (`64 KiB`, `gfx1151` max) | `1` | `2` | `40` (`2.00/WGP`, exact `2× occ`) | `64` (`2.00/WGP`, exact `2× occ`; `gfx1201` `rdna_regdirect` max is `32 KiB`) |

**Takeaway:** Across every probed power-of-two/`8704` B `rdna_regdirect` LDS size (`1024, 8704, 16384, 32768, 65536` B on `gfx1151`, and `1024, 4096, 8192, 16384, 32768` B on `gfx1201` — covering all 5 `check_rdna_regdirect.py` configurations on both GPUs), `blocks_per_wgp(alu_blocks, 65536, bytes) = min(alu_blocks, 2 * floor(65536 / bytes))` matches measured atomic-counter hardware concurrency to the exact workgroup, and on the LDS-bound sizes (`>= 8704` B on `gfx1151`, `>= 8192` B on `gfx1201`) `hipOccupancy(..., bytes)` under-reports by `2×`. Unprobed smaller intermediate sizes (`2048, 2560, 4096, 4608, 8192` B on `gfx1151`; `2048` B on `gfx1201`) lie between measured bracketing points (`1024 B -> 16/WGP` and `8704 B -> 14/WGP` / `4096 B -> 16/WGP`) and are ALU-capped by inference. At the synthetic `16896` B (`16.5 KiB`) size, both `gfx1151` and `gfx1201` pool `128 KiB` WGP LDS to reach `7` blocks/WGP, making `2 * floor(65536 / bytes) = 6` conservative by `1`.

Exact `check_rdna_regdirect.py` occupancy printout on `00ccd1ea65899dd0259af4441fbd6d80c9319595`:

```text
# void (gfx1151):
device=gfx1151 wave=32 processors=20
L10 P1 NT1 MT1 dump=1 static=0 dynamic=1024 alu_blocks=16 resident_blocks=320
L12 P1 NT1 MT4 dump=0 static=0 dynamic=8704 alu_blocks=8 resident_blocks=160
L13 P1 NT1 MT1 dump=0 static=0 dynamic=16384 alu_blocks=12 resident_blocks=160
L14 P1 NT1 MT1 dump=0 static=0 dynamic=32768 alu_blocks=12 resident_blocks=80
L14 P2 NT2 MT2 dump=0 static=0 dynamic=65536 alu_blocks=8 resident_blocks=40

# celestia (gfx1201):
device=gfx1201 wave=32 processors=32
L10 P1 NT1 MT1 dump=1 static=0 dynamic=1024 alu_blocks=16 resident_blocks=512
L12 P1 NT1 MT4 dump=0 static=0 dynamic=4096 alu_blocks=9 resident_blocks=288
L13 P1 NT1 MT1 dump=0 static=0 dynamic=8192 alu_blocks=14 resident_blocks=448
L14 P1 NT1 MT1 dump=0 static=0 dynamic=16384 alu_blocks=14 resident_blocks=256
L14 P2 NT2 MT2 dump=0 static=0 dynamic=32768 alu_blocks=7 resident_blocks=128
```

## 3. Model Provenance: Hardware Invariants vs. Empirically Calibrated Constants

`choose_splits` minimizes the exact integer-scaled objective (in K-group units) over power-of-two slice counts `s` with `groups / s >= min_groups_per_slice`:

```text
J(s) = G * ceil(T * s / C) / s
     + c_wave * ceil(T * s / C)
     + [s > 1] * (c_launch / P + partial_width * mult(s) / rho_den * (ntiles * routes * s) / W)
```

| Quantity | Formula / value | Provenance |
| --- | --- | --- |
| `blocks_per_wgp` | `min(alu_blocks, 2 * floor(cu_lds / bytes))` | Measured on probed LDS sizes (§2; conservative by 1 at synthetic `16.5 KiB`; intermediate small sizes ALU-capped by inference) |
| `ntiles` | `ceil(rows / 64)` | Hardware/kernel invariant (64-row output tile) |
| `waves(s)` | `ceil(T * s / C)` | Exact persistent-grid wave quantization |
| `partial_width` | `1` (4 B FP32) or `2` (8 B paired `float2`) | Exact partial element width (`split_uses_paired_partials`) |
| `partial_bytes(s)` | `4 * partial_width * s * P * routes * rows` | Exact scratch allocation bytes |
| `min_groups_per_slice` | `8` | Minimum K-loop groups per slice (Wave 4C floor) |
| Routed saturation rule | `tiles >= capacity -> s = 1` | Hardware saturation (heterogeneous routed experts fill every WGP) + exact bound `waves <= s <= 64` enabling division-free doubling in `choose_splits<true>` |
| Matched-bandwidth partial/weight ratio | `512 B / 2560 B = 1 / 5` | Hardware ratio at rate-4 weights, 4 blocks/WGP; multiplying by measured LLC/DRAM ratio (§1) gives `~13.04` (`gfx1151`) and `~6.77` (`gfx1201`) |
| `rho_den = partial_cost_den(gfx11)` | `12` (`gfx1151`), `6` (`gfx1201`) | **Empirically calibrated** from raw `13.04 / 6.77` against `dn/L10..14/M64` and `skew/down/L12/M64` (§4.1) |
| `c_wave` | `4 + lds_bytes / 4096` | **Empirically calibrated** per-wave LUT copy + barrier + epilogue cost against `void` 22-shape sweep (§4.2) |
| `c_launch` | `4` (amortized by `1 / P`) | **Empirically calibrated** reducer launch/sync floor in K-group units |
| `dram_mult` | `4` | **Empirically calibrated** DRAM spill penalty when `partial_bytes(s) > cache_bytes` |
| `cache_bytes` default | `1.5 MiB / WGP` (`30 MiB` in `32 MiB` MALL on `gfx1151`, `48 MiB` in `64 MiB` IC on `gfx1201`) | **Empirically calibrated** effective LLC working-set threshold per WGP |
| `max_splits` | `32` | **Empirically calibrated** upper power-of-two slice cap |

## 4. Calibration Fit Receipts & Dual-Silicon W4A8 58-Case A/B

### 4.1 `rho_den` Calibration Data (`dn/L10..14/M64` & `skew/down/L12/M64`)

**Probe provenance:** Run at `00ccd1ea65899dd0259af4441fbd6d80c9319595` from temporary standalone HIP harnesses (`hipcc -O3 --offload-arch=<arch> -I src/tessera/serving/csrc`, `#define TESSERA_RDNA_STANDALONE`, `#include "rdna_regdirect.cu"`, calling production `launch()`, deleted by each host's EXIT trap and not committed to the repo). Archived raw logs: `/home/rob/.cache/tessera-amd-ab/w6-00ccd1ea6-n1n2-void.log` (on `dl380g10`; note its lines 9–17 contain the older interval-overlap N1 probe, not used in §2) and `/home/rob/.cache/tessera-amd-ab/w6-00ccd1ea6-n1n2-celestia.log` (on `celestia`; lines 42–57 hold an older probe, not used in §2). Synthetic rate-4 wire, 100 ms warmup, 7 symmetric rotating forward/reverse ABBA rounds × 32 eager launches = 14 HIP-event samples per split count, median `[q25..q75]` in `µs`:

| Device | Shape (`N=4096, G=88, P=1, M=64`) | `T` | `C` | Planned `s` | `s = 1` (`µs`) | `s = 2` (`µs`) | `s = 4` (`µs`) | `s = 1 / plan` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `celestia` (`gfx1201`, `rho_den=6`) | `dn/L10/M64` | `64` | `288` | `1` | **`28.071 [27.939..28.196]`** | `32.444 [32.413..32.613]` | `33.599 [33.493..33.708]` | `1.000×` |
| `celestia` (`gfx1201`, `rho_den=6`) | `dn/L12/M64` | `64` | `288` | `1` | **`28.249 [28.209..28.294]`** | `32.618 [32.556..32.825]` | `33.837 [33.635..34.025]` | `1.000×` (`s=2` `-15.5%`) |
| `celestia` (`gfx1201`, `rho_den=6`) | `dn/L14/M64` | `64` | `256` | `1` | **`28.873 [28.732..28.978]`** | `33.422 [33.340..33.526]` | `34.768 [34.666..34.990]` | `1.000×` |
| `void` (`gfx1151`, `rho_den=12`) | `dn/L10/M64` | `64` | `160` | `2` | `85.3 [85.3..85.4]` | **`65.3 [65.2..65.5]`** | `85.4 [85.2..85.6]` | **`1.306×`** |
| `void` (`gfx1151`, `rho_den=12`) | `dn/L12/M64` | `64` | `160` | `2` | `86.2 [86.1..86.3]` | **`66.1 [65.9..66.1]`** | `85.5 [85.5..85.6]` | **`1.304×`** |
| `void` (`gfx1151`, `rho_den=12`) | `dn/L14/M64` | `64` | `80` | `1` | **`108.0 [107.7..108.1]`** | `117.3 [116.7..117.5]` | `130.0 [129.6..130.6]` | `1.000×` |

In the archived 58-case A/B on `celestia` (using the temporary harness `/tmp/tessera-w6-run/bench.py`, `sha256:01000940cb8e2c1741541a726b305306b6eea787a1d846b6ac38f8e9fe6c2214`; see §4.2), uncalibrated `05700b1ba` (`rho_den=12`, log `/home/rob/.cache/tessera-amd-ab/w6-05700b1ba-celestia.log` on `celestia`) split `dense/down/L12/M64` (`s=1 -> 4`, `43.68 -> 49.58 µs`, `0.88100×`) and `skew/down/L12/M64` (`s=1 -> 2`, `77.48 -> 92.54 µs`, `0.83726×`); calibrating `rho_den=6` in `2441d867b` (`w6-2441d867b-celestia.md` on `celestia`) restored `1 -> 1` on `dense/down/L10,L12,L14/M64` (`0.99905×`, `1.00058×`, `1.00383×`) and `skew/down/L12/M64` (`1.00216×`).

### 4.2 Dual-Silicon Single-Term W4A8 58-Case A/B (`6dbd88df0` -> `2441d867b`)

**Harness provenance (not committed to the repo):**
- **`celestia` (`gfx1201`):** Temporary paired A/B harness `/tmp/tessera-w6-run/bench.py` (`sha256:01000940cb8e2c1741541a726b305306b6eea787a1d846b6ac38f8e9fe6c2214`, deleted after run; digest recorded at `w6-2441d867b-celestia.log:229` and `w6-05700b1ba-celestia.log:230`, full harness source archived inside `/home/rob/.cache/tessera-amd-ab/w6-2441d867b-celestia.log` starting at line 598, summary in `/home/rob/.cache/tessera-amd-ab/w6-2441d867b-celestia.md`, both on `celestia`). Method: median of 32 replays after 5 warmups, HIP graphs for dense cases, eager native calls for routed cases, paired board power telemetry (`GFLOP/J`). Note: `w6-2441d867b-celestia.log:876-878` recorded a non-zero outer controller cleanup exit (`exit=1`), followed by an independent cleanup check that exited `0`.
- **`void` (`gfx1151`):** Temporary counterbalanced ABBA pipe-synchronized worker wrapper (deleted by EXIT trap; wrapper source and warmup/replay settings were not archived or hashed; archived log `/home/rob/.cache/tessera-amd-ab/w6-2441d867b-void.log` on `dl380g10`).

All 58 cases are single-term W4A8 (`x_lo = None`, collected prior to adding `partial_width`):
- **Dense (`n = 36`)**: `{gate_up, down} × L ∈ {10, 12, 14} × M ∈ {1, 8, 16, 32, 64, 128}`.
- **Balanced routed (`n = 12`)**: `{gate_up, down} × L ∈ {10, 12, 14} × M ∈ {8, 32}`.
- **Skewed routed (`n = 10`)**: `{gate_up, down} × L ∈ {12, 14} × M ∈ {16, 64}` plus `down_h12 × L ∈ {12, 14} × M = 16`.

| Metric | `celestia` (`gfx1201`) | `void` (`gfx1151`) |
| --- | --- | --- |
| Overall 58-case speedup geomean | **`1.08080×`** (`37/58` faster; `1` case `< 0.97×`) | **`1.0318×`** (`43/58` faster; `3` cases `< 0.97×`) |
| Dense speedup geomean (`n = 36`) | **`1.10580×`** (`0/36` `< 0.97×`) | **`1.0502×`** (`3/36` `< 0.97×`: `down/L12/M32` `0.915×`, `gate_up/L10/M1` `0.961×`, `down/L14/M16` `0.962×`, all `diff_words = 0`) |
| Balanced routed speedup geomean (`n = 12`) | **`1.05637×`** (`1/12` `< 0.97×`: `down/L12/M32` `0.95951×`, `1 -> 1` splits, `0` diffs) | **`1.0076×`** (`10/12` faster, `0/12` `< 0.97×`, worst `0.989×`) |
| Skewed routed speedup geomean (`n = 10`) | **`1.02308×`** (`0/10` `< 0.97×`) | `0.9962×` (`0/10` `< 0.97×`, worst `0.977×`) |
| Energy efficiency (`GFLOP/J`) | `39.7192 -> 40.7296` (**`+2.54%`**, positive in all 3 populations) | `63.453 -> 64.446` (**`+1.56%`**) |
| Peak device memory | `28.36 -> 29.09 MiB` | `28.82 -> 29.03 MiB` |
| `same_splits_diffs` | `0` (`5,783,603 / 5,783,680` exact; FP64 matched cand 40 vs base 36 on split-changed words) | `7,455,750 / 7,455,872` exact (`122` differing words; `w6-2441d867b-void.log:178` does not log a splits column) |
| 22-shape `c_wave` oracle sweep (`void`, temporary HIP sweep, `/home/rob/.cache/tessera-amd-ab/w6-void-w4a8-sweep-fixed.log` on `dl380g10`) | — | `1.0021×` of oracle (`19/22` exact, worst `1.026×`) |

## 5. Two-Term Paired FP8 (`H1`) & Dense Large-M (`M = 192..512`, `N2`) Sweeps

### 5.1 Two-Term Paired FP8 Silicon Sweep (`26a084bd1`, `H1`)

**Probe provenance:** Temporary standalone HIP harnesses (`hipcc -O3 --offload-arch=<arch> -I src/tessera/serving/csrc -DTESSERA_RDNA_STANDALONE`, calling production `launch()` with `x_lo != nullptr`, deleted by each host's EXIT trap and not committed to the repo). Archived raw logs: `/home/rob/.cache/tessera-amd-ab/w6-h1-m3-void.log` (on `dl380g10`) and `/home/rob/.cache/tessera-amd-ab/w6-h1-m3-celestia.log` (on `celestia`). This `void` sweep is the sole live silicon evidence for `partial_width = 2`:

- **`celestia` (`gfx1201`)**: `8/8` exact oracle match:
  - `2t/gu/L12` (`M = 1, 4, 8`): `s = 8` (`32.8–34.2 µs`)
  - `2t/gu/L14` (`M = 1, 4, 8`): `s = 4` (`38.9–40.1 µs`)
  - `2t/dn/L12` and `2t/dn/L14` (`M = 8`): `s = 4` (`22.9–24.0 µs`)
- **`void` (`gfx1151`)**:
  - `2t/gu/L14/M8` (`T=22, C=80, lds=32768`): `s=1: 105.3 µs`, **`s=2: 63.7 µs`**, `s=4: 70.1 µs`, `s=8: 68.8 µs`, `s=16: 78.3 µs` — **`s = 2` beats `s = 8` by `1.080×`**, confirming `partial_width = 2` (`8 B` paired `float2`), which moves `launch_shape(1408, 8, 1, 2, 256, 0, false, 80, 20, 32768, true, true)` from `s = 8` (`J=139.9 vs 143.5` at `pw=1`) to `s = 2` (`J=144.9 vs 145.7` at `pw=2`).
  - `2t/gu/L12/M8`: `s = 8` (`48.6 µs`); `2t/dn/L12/M8`: `s = 2` (`35.0 µs`); `2t/dn/L14/M8`: `s = 1` (`42.3 µs`).

### 5.2 Dense Large-M (`M = 192..512`) Counterbalanced ABBA + IQR Sweep (`00ccd1ea6`, `N2`)

**Probe provenance:** Same temporary standalone HIP harnesses as §4.1 (`00ccd1ea65899dd0259af4441fbd6d80c9319595`, deleted by EXIT trap; archived raw logs `/home/rob/.cache/tessera-amd-ab/w6-00ccd1ea6-n1n2-void.log` on `dl380g10`, whose lines 9–17 hold an older interval-overlap probe not used in §2, and `/home/rob/.cache/tessera-amd-ab/w6-00ccd1ea6-n1n2-celestia.log` on `celestia`, whose lines 42–57 hold an older probe not used in §2). Synthetic rate-4 wire, 100 ms warmup, 7 symmetric rotating forward/reverse ABBA rounds × 32 eager launches = 14 HIP-event samples per split count, median `[q25..q75]` in `µs`, `N = 1408, G = 256, P = 2`. Because pre-Wave-6 `master` restricted dense Split-K to `routes <= 32`, `s = 1 / plan` is the speedup against `master`:

#### `celestia` (`gfx1201`, `NT = 2`, 8-case speedup geomean **`1.085×`** from table medians)

| Shape | `T` | `C` | `blocks` | Plan `s` | `s = 1` (`µs`) | `s = 2` (`µs`) | `s = 4` (`µs`) | `s = 1 / plan` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gu/L12/M192` | `132` | `256` | `132` | `1` | `130.592 [129.918..131.464]` | `113.411 [109.628..114.676]` | `109.799 [108.813..109.965]` | `1.000×` |
| `gu/L12/M256` | `176` | `256` | `176` | `1` | `135.241 [134.744..135.680]` | `129.837 [129.373..130.315]` | `139.570 [139.171..139.874]` | `1.000×` |
| `gu/L12/M384` | `264` | `256` | `264` | `2` | `222.692 [221.450..223.820]` | **`200.006 [198.277..200.874]`** | `197.578 [195.495..198.514]` | **`1.113×`** |
| `gu/L12/M512` | `352` | `256` | `352` | `2` | `247.903 [247.220..248.572]` | `250.590 [250.249..251.989]` | `259.349 [258.063..260.551]` | `0.989×` (`-1.08%`) |
| `gu/L14/M192` | `132` | `128` | `132` | `2` | `149.397 [149.178..149.767]` | **`114.630 [114.483..114.857]`** | `115.487 [115.419..115.734]` | **`1.303×`** |
| `gu/L14/M256` | `176` | `128` | `176` | `2` | `168.015 [167.487..168.888]` | **`136.090 [135.217..136.768]`** | `145.071 [144.565..145.670]` | **`1.235×`** |
| `gu/L14/M384` | `264` | `128` | `128` | `2` | `238.706 [237.493..239.349]` | **`220.341 [219.829..221.632]`** | `226.670 [225.319..227.426]` | **`1.083×`** |
| `gu/L14/M512` | `352` | `128` | `128` | `1` | `295.864 [294.661..296.738]` | `283.967 [283.059..285.618]` | `292.092 [290.564..292.965]` | `1.000×` |

#### `void` (`gfx1151`, `NT = 1`, 8-case speedup geomean **`1.029×`** from table medians)

| Shape | `T` | `C` | `blocks` | Plan `s` | `s = 1` (`µs`) | `s = 2` (`µs`) | `s = 4` (`µs`) | `s = 1 / plan` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gu/L12/M192` | `132` | `120` | `132` | `4` | `378.8 [378.2..380.7]` | `331.0 [330.6..336.4]` | **`321.9 [320.5..324.9]`** | **`1.177×`** |
| `gu/L12/M256` | `176` | `120` | `176` | `2` | `454.4 [449.4..504.1]` | **`406.0 [403.6..407.5]`** | `425.9 [423.2..442.5]` | **`1.119×`** |
| `gu/L12/M384` | `264` | `120` | `120` | `2` | `746.7 [730.1..775.4]` | **`737.2 [721.1..766.5]`** | `699.6 [687.8..703.7]` | **`1.013×`** |
| `gu/L12/M512` | `352` | `120` | `120` | `1` | `870.7 [864.0..892.4]` | `914.2 [867.8..936.5]` | `951.5 [930.1..962.0]` | `1.000×` |
| `gu/L14/M192` | `132` | `80` | `132` | `1` | `414.8 [409.9..425.6]` | `409.0 [403.5..420.1]` | `411.3 [407.4..418.3]` | `1.000×` |
| `gu/L14/M256` | `176` | `80` | `80` | `2` | `613.9 [611.8..620.4]` | **`609.1 [591.7..611.8]`** | `560.9 [543.0..564.9]` | **`1.008×`** |
| `gu/L14/M384` | `264` | `80` | `80` | `2` | `769.2 [764.3..778.8]` | `821.2 [804.3..834.6]` | `861.7 [841.1..865.4]` | `0.937×` (`-6.8%`) |
| `gu/L14/M512` | `352` | `80` | `80` | `1` | `1053.1 [1042.7..1060.4]` | `1106.7 [1086.4..1111.4]` | `1128.8 [1103.8..1141.6]` | `1.000×` |

The two measured large-M regressions (`celestia gu/L12/M512` `-1.08%`, `void gu/L14/M384` `-6.8%` under persistent grid `T >= 2*C`) and all five missed large-M speedups exceeding 3% vs planned split with non-overlapping IQRs (`celestia gu/L12/M192` `s=1 -> s=4` `1.189×`, `celestia gu/L12/M256` `s=1 -> s=2` `1.042×`, `celestia gu/L14/M512` `s=1 -> s=2` `1.042×`, `void gu/L14/M256` `s=2 -> s=4` `1.086×`, `void gu/L12/M384` `s=2 -> s=4` `1.054×`) are filed for explicit decision in https://github.com/RobTand/tessera/issues/2056 (`[P2]`, `needs-decision`, `measurement-needed`). `tessera.rdna_regdirect` is standalone with no serving plugin entry.

## 6. BuildBuddy CPU / Dual-Clang ISA & Live Dual-GPU Verification Receipts (`00ccd1ea6`–`4175e53dd`)

### 6.1 BuildBuddy Remote Verification (amd64 CPU executors, `0` CUDA allocations)

- **Rule 8 pre-fix failures:**
  - Initial Wave 6 (`6dbd88df` base): [BuildBuddy `6b30f124`](https://app.buildbuddy.io/invocation/6b30f124-981e-45a9-9ea3-9fbb8640bc2d) (`blocks_per_wgp(16,65536,16896)` & calibrated split failures).
  - Calibration (`05700b1ba` base): [BuildBuddy `309d3770`](https://app.buildbuddy.io/invocation/309d3770-f930-4d2c-8d47-edf3c4d74ebc) / [child `a24f5218`](https://app.buildbuddy.io/invocation/a24f5218-7c71-46ec-b951-fd7418ea8b58) (`FAIL w4a8_gu_L14_M64`, `w4a8_dn_L12_M64`, `cel_bal_dn_L14_M32`, `cel_skew_dn_L12_M64`, `gfx1151_gu_L14_M1/16/32`, `cel_skew_dn_L14_M16_h12`).
  - H1 paired `partial_width` (`26a084bd1` 11-param `launch_shape(1408, 8, 1, 2, 256, 0, false, 80, 20, 32768, true)` before adding `bool paired` and `partial_width = 2`): [BuildBuddy `716a9f7a`](https://app.buildbuddy.io/invocation/716a9f7a-31d5-43ac-bc0d-20b2ca92dd89) / [child `eddfebb2`](https://app.buildbuddy.io/invocation/eddfebb2-1f88-412e-a3d7-dfee351c68ac) (`FAIL two_term_gfx1151_gu_L14_M8: got 8 expected 2`).
  - N5 paired `p_bytes` cache-spill discrimination (remote sandbox removing `u_pw` only from the byte-budget terms in `rdna_regdirect_common.cuh` while retaining `u_pw` in cost terms): [BuildBuddy `499674af`](https://app.buildbuddy.io/invocation/499674af-8c69-4c34-baa5-c8804e76ab82) (`FAIL paired_cache_spill_4MiB_pw2: got 4 expected 2`, `FAIL routed_paired_cache_spill_4MiB_pw2: got 4 expected 2`, `N5_PREFIX_RC=1`).
- **Dual-Clang ISA audit (`00ccd1ea6`, Ubuntu Clang 21.1.8 & AMD Clang 23.0.0git `7beee31b`, `gfx1151` & `gfx1201`):**
  - [BuildBuddy `4157ee20`](https://app.buildbuddy.io/invocation/4157ee20-0daf-4b13-a285-803fb80b7a72) (`OK`, `success: true`): **77/77 `.amdhsa_kernel` symbols** per target (`35` compute + `15` dump + `15` `kernel_residual` = `65` tile/residual CSV rows, plus `4` `reduce_splits` + `4` `reduce_splits_paired` + `1` `sum_kernel` + `3` test/probe kernels), `0` static LDS, `0` private bytes, `0` SGPR spills, `0` VGPR spills, `d_vgpr = [+0, +0]`, **`0` integer divisions (`UDIV`)** in `choose_splits<true>` / `routed_live_splits`.
- **Uncached 7-target CPU suite (`--config=remote --jobs=16 --nocache_test_results`, `//tests:test_rdna_regdirect`, `//tests:test_rdna_regdirect.bytes`, `//tests:test_rdna_regdirect_two_term`, `//tests:test_rdna_regdirect_two_term.bytes`, `//tests:test_rdna_quant_contract`, `//tests:test_rdna_window`, `//tests:test_issue_refs`):**
  - At `00ccd1ea6`: [BuildBuddy `1911045b`](https://app.buildbuddy.io/invocation/1911045b-2c62-4629-8324-512c2b8abfd9) / [child `13deeef0`](https://app.buildbuddy.io/invocation/13deeef0-ee76-4e50-a701-70961326a415) — **7/7 targets passed**.
  - At `2ea5a66ee`: [BuildBuddy `532671c4`](https://app.buildbuddy.io/invocation/532671c4-c29c-4405-8cb5-32ec65c4a01c) / [child `3e1fbde1`](https://app.buildbuddy.io/invocation/3e1fbde1-7bf8-4f8c-b28d-6d00348dbc24) — **7/7 targets passed** (zero production code diff vs `00ccd1ea6`).
  - At `4175e53dd`: [BuildBuddy `bfb6f5cf`](https://app.buildbuddy.io/invocation/bfb6f5cf-b95a-4337-b5d1-1a8aaccf899c) / [child `f586b5b8`](https://app.buildbuddy.io/invocation/f586b5b8-f756-4b2e-8b54-4e4b25845950) — **7/7 targets passed** (zero production code diff vs `00ccd1ea6`).

### 6.2 Live Dual-GPU Verification on `00ccd1ea65899dd0259af4441fbd6d80c9319595`

Repo verification scripts (`tests/csrc/check_rdna_regdirect.py`, `sha256:573e2eeca5bd00cf7681dbe0b50cb3f94bb13f42745f08d9c1139da8cda0817d`; `tests/csrc/check_rdna_regdirect_two_term.py`, `sha256:09375d2f90ed3feecfccbae85e79d600e65759582b62fc643d64f2c436a8bc4c`) run on each GPU host (`<arch>` = `gfx1151` on `void`, `gfx1201` on `celestia`; off-repo logs `/home/rob/.cache/tessera-amd-ab/w6-00ccd1ea6-void.log` on `dl380g10` and `/home/rob/.cache/tessera-amd-ab/w6-00ccd1ea6-celestia.log` on `celestia`):

```sh
PYTHONPATH=src python3 tests/csrc/check_rdna_regdirect.py <arch>
PYTHONPATH=src python3 tests/csrc/check_rdna_regdirect_two_term.py <arch>
PYTHONPATH=src pytest -q --strict-cuda --surface-json <path> tests/test_rdna_regdirect.py tests/test_rdna_regdirect_two_term.py
```

- **`celestia` (`gfx1201`, RX 9070 XT, ROCm 7.1 / Clang 21.1.8, PyTorch `2.12.1+rocm7.1`):**
  - `check_rdna_regdirect.py gfx1201` (exercising M1 `exercise_paired_collapse` `2->1` and `4->2` on `kernel_residual` + `reduce_splits_paired` and L3 `partials_offset=2` fallback to `reduce_splits<P, 1>`): all 77 compiled `.amdhsa_kernel` symbols (`65` tile/residual CSV rows + 8 reducers + `sum_kernel` + 3 test probes) `0` static LDS / `0` private / `0/0` SGPR/VGPR spills; `PASS exact_comparisons=4850678 banded_comparisons=0 peak_bf16_ulps=0` (`exit=0`).
  - `check_rdna_regdirect_two_term.py gfx1201`: all 6 routed `[8, 9, 15, 2], K=560` cases `splits=4`, `exact=2278`, `banded=0`; `CAPTURED_TAIL` `P=1`/`P=2` `exact=1876`, `banded=0`; `PASS arch=gfx1201 exact_comparisons=155440 banded_comparisons=0 peak_bf16_ulps=0` (`exit=0`).
  - Cold & warm `pytest --strict-cuda -n 2 --dist worksteal`: **63 passed, 0 failed, 0 error, 0 skipped, `not_collected=[]`, `skip_reasons={}`, `cuda_surface.executed=2`**, `0` hipBLASLt API calls (positive control verified); matching cold/warm population digest `sha256:b0b12ff30b5b7fbe401af4b9d57c3bef86909868394b2c018a1ca416c17e2266`.
  - Cleanup receipt: `head=b4405cc3 status_entries=0 src_hip_files=0 kfd_processes=0 temp_paths=0`.
- **`void` (`gfx1151`, Strix Halo Radeon 8060S, ROCm 7.13 / AMD Clang 23.0.0git, PyTorch `2.12.0a0+rocm7.13.0a20260411`):**
  - `check_rdna_regdirect.py gfx1151` (exercising M1 `exercise_paired_collapse` and L3 `partials_offset=2`): all 65 printed tile/residual CSV rows (77 total `.amdhsa_kernel` symbols verified in BuildBuddy `4157ee20`) `0` static LDS / `0` private / `0/0` SGPR/VGPR spills; `PASS exact_comparisons=3579121 banded_comparisons=69 peak_bf16_ulps=13932` (`exit=0`).
  - `check_rdna_regdirect_two_term.py gfx1151`: `PASS arch=gfx1151 exact_comparisons=152076 banded_comparisons=3364 peak_bf16_ulps=13608` (`P=1` `-94.11%` RMSE, `P=2` `-95.07%` RMSE; `exit=0`).
  - Cold (`35.53s`) & warm (`3.40s`) serial `pytest --strict-cuda`: **63 passed, 0 failed, 0 error, 0 skipped, `not_collected=[]`, `skip_reasons={}`, `cuda_surface.executed=2`**, matching cold/warm population digest `sha256:b8b476623a6bfb4c23e9fa349fd4732bfb8746e27006946a2dce0223695ee819`.
  - Live H1 plan verification: `H1_LIVE_PLAN gfx1151 gu/L14/M8 C=80 bytes=32768 single_term_splits=8 paired_two_term_splits=2` (`exit=0`).
  - Cleanup receipt: `head=b50e9cc0 status_entries=0 src_hip_files=0 kfd_processes=0`.

*(Note on L3 `partials_offset=2`: RDNA `flat_load_dwordx4` supports dword-aligned hardware loads, so the `% 16` alignment check in `launch_reducer` is a C++ strict-alignment contract for `float4` vectorization rather than a hardware fault barrier; unit-pinning the guard is tracked in https://github.com/RobTand/tessera/issues/2063.)*
