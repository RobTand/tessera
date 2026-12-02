# RDNA Register-Direct Split-K Cost Model & Per-CU Occupancy Measurements

Tracking issue: https://github.com/RobTand/tessera/issues/1949  
Shared planner: `src/tessera/serving/csrc/rdna_regdirect_common.cuh`  
Wired consumer (Wave 6A): `tessera.rdna_regdirect` (W4A8 + two-term FP8 residual; Wave 6B follow-up for W4A16/W4A4 tracked in https://github.com/RobTand/tessera/issues/2041).

## 1. Silicon Roofline & Per-CU LDS Occupancy Baselines

Measured live on both RDNA targets (`void` = Strix Halo `gfx1151`, 20 WGPs; `celestia` = Radeon RX 9070 XT `gfx1201`, 32 WGPs):

| Hardware property | `void` (`gfx1151`, 20 WGPs) | `celestia` (`gfx1201`, 32 WGPs) |
| --- | ---: | ---: |
| DRAM sustained bandwidth | `226.05 GB/s` | `610.91 GB/s` |
| Last-level cache sustained bandwidth | `589.63 GB/s` (16 MiB MALL) | `827.26 GB/s` (32 MiB Infinity Cache) |
| Measured LLC / DRAM bandwidth ratio | `2.61×` | `1.35×` |
| `hipOccupancyMaxActiveBlocksPerMultiprocessor(..., 16 KiB)` | `4` blocks/WGP | `4` blocks/WGP |
| `hipOccupancyMaxActiveBlocksPerMultiprocessor(..., 16.5 KiB)` | `3` blocks/WGP | `3` blocks/WGP |
| `hipOccupancyMaxActiveBlocksPerMultiprocessor(..., 32 KiB)` | `2` blocks/WGP | `2` blocks/WGP |

The live `hipOccupancyMaxActiveBlocksPerMultiprocessor` probes at `16 / 16.5 / 32 KiB` confirm that each WGP's two 64 KiB CUs allocate dynamic LDS independently (`2 * floor(64 KiB / bytes)`), rather than pooling 128 KiB across both CUs. `launch()` therefore queries HIP at zero dynamic LDS to read the register/wave cap (`alu_blocks`) and computes `blocks_per_wgp(alu_blocks, lds_per_cu, bytes) = min(alu_blocks, 2 * floor(lds_per_cu / bytes))`.

## 2. Model Provenance: Hardware Invariants vs. Empirically Calibrated Constants

`choose_splits` minimizes the exact integer-scaled objective (in K-group units) over power-of-two slice counts `s` with `groups / s >= min_groups_per_slice`:

```text
J(s) = G * ceil(T * s / C) / s
     + c_wave * ceil(T * s / C)
     + [s > 1] * (c_launch / P + partial_width * mult(s) / rho_den * (ntiles * routes * s) / W)
```

| Quantity | Formula / value | Provenance |
| --- | --- | --- |
| `blocks_per_wgp` | `min(alu_blocks, 2 * floor(lds_per_cu / bytes))` | Hardware invariant (probed live on `gfx1151` and `gfx1201`) |
| `ntiles` | `ceil(rows / 64)` | Hardware/kernel invariant (64-row output tile) |
| `waves(s)` | `ceil(T * s / C)` | Exact persistent-grid wave quantization |
| `partial_width` | `1` (4 B FP32) or `2` (8 B paired `float2`) | Exact partial element width (`split_uses_paired_partials`) |
| `partial_bytes(s)` | `4 * partial_width * s * P * routes * rows` | Exact scratch allocation bytes |
| `min_groups_per_slice` | `8` | Minimum K-loop groups per slice (Wave 4C floor) |
| Routed saturation rule | `tiles >= capacity -> s = 1` | Hardware saturation (heterogeneous routed experts fill every WGP) + exact bound `waves <= s <= 64` enabling division-free doubling in `choose_splits<true>` |
| Matched-bandwidth partial/weight ratio | `512 B / 2560 B = 1 / 5` | Hardware ratio at rate-4 weights, 4 blocks/WGP; multiplying by measured LLC/DRAM ratio gives `~13.04` (`gfx1151`) and `~6.77` (`gfx1201`) |
| `rho_den = partial_cost_den(gfx11)` | `12` (`gfx1151`), `6` (`gfx1201`) | **Empirically calibrated** from raw `13.04 / 6.77` against `w4a8_dn_L10..14_M64` and `cel_skew_dn_L12_M64` |
| `c_wave` | `4 + lds_bytes / 4096` | **Empirically calibrated** per-wave LUT copy + barrier + epilogue cost (matches `L=10..14` on both GPUs) |
| `c_launch` | `4` (amortized by `1 / P`) | **Empirically calibrated** reducer launch/sync floor in K-group units |
| `dram_mult` | `4` | **Empirically calibrated** DRAM spill penalty when `partial_bytes(s) > cache_bytes` |
| `cache_bytes` default | `1.5 MiB / WGP` (`30 MiB` `gfx1151`, `48 MiB` `gfx1201`) | **Empirically calibrated** effective working-set threshold per WGP |
| `max_splits` | `32` | **Empirically calibrated** upper power-of-two slice cap |

## 3. Dual-Silicon W4A8 58-Case A/B (`6dbd88df0` -> `2441d867b`)

Measured live on both GPUs comparing pre-Wave-6 baseline `6dbd88df0` against calibrated Wave 6 `2441d867b`:

| Metric | `celestia` (`gfx1201`) | `void` (`gfx1151`) |
| --- | --- | --- |
| Overall 58-case geomean | **`1.08080×`** | **`1.0318×`** (`43/58` faster) |
| Dense population | **`1.10580×`** (`0/36` regressions) | **`1.0502×`** |
| Balanced routed population | **`1.05637×`** | **`1.0076×`** (`10/12` faster) |
| Skewed routed population | **`1.02308×`** (`0/10` regressions) | `0` `L=14`/routed regressions |
| Energy efficiency (`GFLOP/J`) | `39.7192 -> 40.7296` (**`+2.54%`**, positive in all 3 populations) | `63.453 -> 64.446` (**`+1.56%`**) |
| Peak device memory | `28.36 -> 29.09 MiB` | `28.82 -> 29.03 MiB` |
| `same_splits_diffs` | `0` | — |
| 22-shape oracle sweep (`void`) | — | `1.0021×` of oracle (`19/22` exact, worst `1.026×`) |

## 4. Two-Term Paired FP8 Silicon Sweep (`26a084bd1`, H1)

Measured live on both GPUs for paired `float2` (`8 B` partial) two-term FP8 launches (`kernel_residual` + `reduce_splits_paired`):

- **`celestia` (`gfx1201`)**: `8/8` exact oracle match:
  - `2t/gu/L12` (`M = 1, 4, 8`): `s = 8` (`32.8–34.2 µs`)
  - `2t/gu/L14` (`M = 1, 4, 8`): `s = 4` (`38.9–40.1 µs`)
  - `2t/dn/L12` and `2t/dn/L14` (`M = 8`): `s = 4` (`22.9–24.0 µs`)
- **`void` (`gfx1151`)**:
  - `2t/gu/L14/M8`: **`s = 2` (`63.7 µs`) beats `s = 8` (`68.8 µs`) by `1.080×`** — directly confirming that paired `float2` partials must be priced at `partial_width = 2` (8 B), which moves `launch_shape(1408, 8, 1, 2, 256, 0, false, 80, 20, 32768, true, true)` from `s = 8` (`partial_width = 1`) to `s = 2` (`partial_width = 2`).
  - `2t/gu/L12/M8`: `s = 8` (`48.6 µs`)
  - `2t/dn/L12/M8`: `s = 2` (`35.0 µs`)
  - `2t/dn/L14/M8`: `s = 1` (`42.3 µs`)

## 5. Dense Large-M (`M = 192..512`) Silicon Sweep (`26a084bd1`, M3)

Measured live on both GPUs across dense `gate_up` (`N = 1408`, `G = 256`) for `M = 192, 256, 384, 512`:

### `celestia` (`gfx1201`)

| Shape | Planned `s` | Planned latency | Reference / alternative latencies | Delta vs `s = 1` |
| --- | ---: | ---: | --- | ---: |
| `gu/L12 M=192` | `1` | `150.4 µs` | `s=2: 106.1 µs`, `s=4: 101.0 µs` | `1.000×` |
| `gu/L12 M=256` | `1` | `143.4 µs` | `s=2: 115.3 µs` | `1.000×` |
| `gu/L12 M=384` | `2` | `166.7 µs` | `s=1: 193.0 µs` | **`1.158×`** |
| `gu/L12 M=512` | `2` | `210.1 µs` | `s=1: 201.9 µs` | `-4.0%` |
| `gu/L14 M=192` | `2` | `115.4 µs` | `s=1: 152.1 µs` | **`1.318×`** |
| `gu/L14 M=256` | `2` | `133.4 µs` | `s=1: 165.3 µs` | **`1.239×`** |
| `gu/L14 M=384` | `2` | `209.8 µs` | `s=1: 230.5 µs` | **`1.099×`** |
| `gu/L14 M=512` | `1` | `279.3 µs` | `s=2: 266.5 µs` | `1.000×` |

### `void` (`gfx1151`)

| Shape | Planned `s` | Planned latency | Reference / alternative latencies | Delta vs `s = 1` |
| --- | ---: | ---: | --- | ---: |
| `gu/L12 M=192` | `4` | `341.5 µs` | `s=1: 375.7 µs` | **`1.100×`** |
| `gu/L12 M=256` | `2` | `399.2 µs` | `s=1: 444.3 µs` | **`1.113×`** |
| `gu/L12 M=384` | `2` | `718.4 µs` | `s=1: 721.6 µs` | `1.004×` |
| `gu/L12 M=512` | `1` | `823.3 µs` | — | `1.000×` |
| `gu/L14 M=192` | `1` | `412.4 µs` | `s=2: 394.6 µs` | `1.000×` |
| `gu/L14 M=256` | `2` | `571.1 µs` | `s=1: 610.3 µs` | **`1.069×`** |
| `gu/L14 M=384` | `2` | `805.8 µs` | `s=1: 739.0 µs` | `-9.0%` |
| `gu/L14 M=512` | `1` | `1004.3 µs` | — | `1.000×` |

## 6. Post-Review Re-Verification Scope

All hardware measurements in §§1–5 were taken live on `celestia` (`gfx1201`) and `void` (`gfx1151`) at commits `6dbd88df0`, `2441d867b`, and `26a084bd1`. On the subsequent Opus review closure commit (adding `partial_width` to `SplitCostSpec`, `make_split_cost_spec`, M1 paired collapse device tests, and L3 misaligned-partials fallback tests), BuildBuddy verifies dual-Clang ISA (`77` kernels per target, `0` spills, `0` `UDIV` in `choose_splits<true>` / `routed_live_splits`) and all 7 uncached CPU targets; live post-fix dual-GPU re-execution (`check_rdna_regdirect.py` + `check_rdna_regdirect_two_term.py` + `--strict-cuda`) is run by the coordinator after push.
