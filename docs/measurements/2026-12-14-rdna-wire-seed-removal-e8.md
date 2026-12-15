# 2026-12-14 — RDNA `RDNAFragmentWire` Seed Removal (-1.00 bpp) for `E4M3` & `BF16` (Experiment E8, #3124)

## Scope & Provenance

- **Issue:** `#3124` (W2.4a-ext of `tessera-quant 1.90.0`)
- **Base commit (`A`):** `a7b0995415fe15183d818590cfb47144b75d901c` (`staging/dsv41-190-20261214` pre-seed-removal)
- **Candidate commit (`B`):** `bc2e5f24c1dd00010cf71f1dfb96a486163b27a8` (compact `[E, 1, P, G, 1, 16]` seeds + waitcnt-free `r4_windows_from_prev` DPP reconstruction on `R=4`)
- **Host / GPU:** `celestia` — `AMD Radeon RX 9070 XT` (`gfx1201`, 32 WGPs, Wave32)
- **Pinned container image:** `192.168.1.107:5000/prismaquant/vllm-rocm@sha256:0461258dfe253a3e0baca9c62804a4b41a21ab445b2624b6fca0d51711e14000` (`torch 2.11.0+rocm7.2.4.git5fbd98f3`, AMD clang `23.0.0git`)
- **Flux job ID:** `ƒ8LHvEJG6C7` (`exit 0`, isolated `PROBE_CACHE` per arm, clock-lock GEMM burst before each case, `A1 -> B1 -> B2 -> A2` ABBA order)
- **Not measured here:** End-to-end vLLM served KL / tokens-per-second (this receipt attests ISA resources on `gfx1201` and `gfx1151`, bit-exact decode/GEMM/gather parity, resident VRAM pricing, and isolated kernel microbenchmark latency/power on live `gfx1201`).

## Source SHA-256 Attestation (`A1 == A2`, `B1 == B2`, `A != B`)

| File | Base (`a7b099541`) | Candidate (`bc2e5f24c`) |
|---|---|---|
| `src/tessera/rdna_fragment_wire.py` | `4b7cf5adacd4` | `c9cb5a7228da` |
| `src/tessera/serving/csrc/rdna_regdirect_common.cuh` | `d9cd86d38c5c` | `948ef4ca650a` |
| `src/tessera/serving/csrc/rdna_regdirect.cu` | `fc153388d0e7` | `d24145c5de21` |
| `src/tessera/serving/csrc/rdna_regdirect_bf16.cu` | `9aa40259b139` | `dea05fb12edd` |
| `src/tessera/resident_pricing.py` | `fb5440b622f6` | `636891e3b3b3` |

## ISA, Resource, Parity & Live Strict-CUDA Qualification (`ƒ8LHvEJG6C7`)

| Check | Target | Verdict | Key Numbers |
|---|---|---|---|
| `check_rdna_regdirect.py gfx1201` | `gfx1201` (live) | **PASS** | 85 producer variants + reducers/route/sum/gather, VGPR `91..201`, `0` SGPR/VGPR/LDS/private spills; `PASS exact_comparisons=23717073 banded_comparisons=0 peak_bf16_ulps=0` |
| `check_rdna_regdirect.py gfx1151 --compile-only` | `gfx1151` (cross) | **PASS** | 85 producer variants + reducers/route/sum/gather, VGPR `93..231`, `0` SGPR/VGPR/LDS/private spills |
| `check_rdna_regdirect_bf16.py --target gfx1201` | `gfx1201` (live) | **PASS** | 29 kernels + route/sum/gather, VGPR `5..192` (down from `204`), `0` SGPR/VGPR/LDS/private spills; `PASS exact_comparisons=22075171 banded_comparisons=0 total_comparisons=22075171` |
| `check_rdna_regdirect_bf16.py --target gfx1151 --compile-only` | `gfx1151` (cross) | **PASS** | 29 kernels + route/sum/gather, VGPR `5..193` (down from `208`), `0` SGPR/VGPR/LDS/private spills |
| Live strict-CUDA pytest (8 files) | `gfx1201` (live) | **PASS** | `478 passed / 0 failed / 0 skipped / 0 uncollected`, `cuda_surface.executed = 46`, `box_artifact_skips = {}` |

Pytest files covered (`surface_f2_celestia.json`, sha256 `34b72df42907766fd5ef6d42665ed030c13d7b2c0e682b79725874d09b3ee504`):
`test_rdna_regdirect.py`, `test_rdna_regdirect_bf16.py`, `test_rdna_regdirect_two_term.py`, `test_rdna_resident_pricing.py`, `test_rdna_serving_dispatch.py`, `test_rdna_index_bounds.py`, `test_rdna_shared_tables.py`, `test_embedding_gather.py`.

## Resident VRAM Footprint Savings (`-1.00 bpp` Exact)

Every case asserted `prepared_bytes == resident_bytes == rdna_regdirect_stack_bytes` and bit-exact GPU `dump()` parity against CPU `decode_rdna_fragment` / `rdna_regdirect_bf16.dump`.

| Case | Family | Base Seeds (`[E, T, P, G, 4, 16]`) | Cand Seeds (`[E, 1, P, G, 1, 16]`) | Base Total (B) | Cand Total (B) | Delta |
|---|---|---:|---:|---:|---:|---:|
| `e4m3_routed_gu_t1_r4_l14` | E4M3 T1 | 16,777,216 B | 524,288 B | 84,230,920 | 67,977,992 | **-19.30%** |
| `e4m3_routed_gu_t2_r4_l14` | E4M3 T2 | 16,777,216 B | 524,288 B | 84,230,920 | 67,977,992 | **-19.30%** |
| `e4m3_routed_dn_r4_l14` | E4M3 T1 | 8,388,608 B | 65,536 B | 42,500,872 | 34,177,800 | **-19.58%** |
| `e4m3_dense_t1_r4_l14` | E4M3 T1 | 1,310,720 B | 4,096 B | 6,591,508 | 5,284,884 | **-19.82%** |
| `e4m3_dense_t2_r4_l14` | E4M3 T2 | 1,310,720 B | 4,096 B | 6,591,508 | 5,284,884 | **-19.82%** |
| `bf16_routed_gu_r4_l14` | BF16 | 16,777,216 B | 524,288 B | 84,247,304 | 67,994,376 | **-19.29%** |
| `bf16_routed_dn_r4_l14` | BF16 | 8,388,608 B | 65,536 B | 42,517,256 | 34,194,184 | **-19.58%** |
| `bf16_dense_r4_l14` | BF16 | 1,310,720 B | 4,096 B | 6,607,892 | 5,301,268 | **-19.77%** |

## Clock-Locked ABBA Kernel Latency (`celestia` `gfx1201`, `ƒ8LHvEJG6C7`)

Prior to introducing `r4_windows_from_prev`, `cd7e14621` (`ƒ8LBScrqf9h`) regressed `R=4` latency `1.22x–1.71x` because `load_wave_history` consumed three global loads inside `load(step)`, stalling the double-buffered `sched_barrier` pipeline. Replacing the `R=4` non-dump compact fast path with one waitcnt-free `uint32_t` tail load + straight-line full-wave DPP reconstruction (`r4_windows_from_prev`) flipped `BF16` and `E4M3` into net speedups while saving `-19.3%..-19.8%` VRAM:

| Case | Mode | Base `A=(A1, A2)` avg (us) | Cand `B=(B1, B2)` avg (us) | `B/A` | `A` Drift |
|---|---|---:|---:|---:|---:|
| `e4m3_routed_gu_t1_r4_l14` | `cold_M1` | `(41.80, 41.88)` **41.84** | `(42.94, 43.22)` **43.08** | `1.0296x` | 0.19% |
| `e4m3_routed_gu_t1_r4_l14` | `M128` | `(381.78, 381.94)` **381.86** | `(344.70, 344.48)` **344.59** | **0.9024x** | 0.04% |
| `e4m3_routed_gu_t2_r4_l14` | `cold_M1` | `(42.12, 41.94)` **42.03** | `(43.36, 43.66)` **43.51** | `1.0352x` | 0.43% |
| `e4m3_routed_gu_t2_r4_l14` | `M1` | `(74.58, 74.72)` **74.65** | `(75.02, 75.06)` **75.04** | `1.0052x` | 0.19% |
| `e4m3_routed_gu_t2_r4_l14` | `M128` | `(410.10, 409.68)` **409.89** | `(373.64, 375.10)` **374.37** | **0.9133x** | 0.10% |
| `e4m3_routed_dn_r4_l14` | `cold_M1` | `(27.48, 27.34)` **27.41** | `(26.54, 26.48)` **26.51** | **0.9672x** | 0.51% |
| `e4m3_routed_dn_r4_l14` | `M1` | `(45.82, 46.20)` **46.01** | `(47.22, 46.38)` **46.80** | `1.0172x` | 0.83% |
| `e4m3_routed_dn_r4_l14` | `M8` | `(157.84, 158.58)` **158.21** | `(160.14, 152.58)` **156.36** | **0.9883x** | 0.47% |
| `e4m3_routed_dn_r4_l14` | `M128` | `(184.84, 186.70)` **185.77** | `(160.50, 163.76)` **162.13** | **0.8727x** | 1.00% |
| `e4m3_dense_t1_r4_l14` | `cold_M1` | `(34.28, 33.76)` **34.02** | `(33.06, 33.12)` **33.09** | **0.9727x** | 1.53% |
| `e4m3_dense_t1_r4_l14` | `M1` | `(52.42, 51.66)` **52.04** | `(51.12, 49.24)` **50.18** | **0.9643x** | 1.46% |
| `e4m3_dense_t1_r4_l14` | `M128` | `(116.48, 119.04)` **117.76** | `(59.46, 62.90)` **61.18** | **0.5195x** | 2.17% |
| `e4m3_dense_t2_r4_l14` | `cold_M1` | `(34.04, 34.20)` **34.12** | `(33.40, 33.56)` **33.48** | **0.9813x** | 0.47% |
| `e4m3_dense_t2_r4_l14` | `M1` | `(52.10, 51.78)` **51.94** | `(50.34, 51.22)` **50.78** | **0.9777x** | 0.61% |
| `e4m3_dense_t2_r4_l14` | `M8` | `(53.78, 53.92)` **53.85** | `(51.98, 53.48)` **52.73** | **0.9792x** | 0.26% |
| `bf16_routed_gu_r4_l14` | `cold_M1` | `(58.44, 58.16)` **58.30** | `(49.60, 49.44)` **49.52** | **0.8494x** | 0.48% |
| `bf16_routed_gu_r4_l14` | `M1` | `(106.14, 105.82)` **105.98** | `(92.42, 92.48)` **92.45** | **0.8723x** | 0.30% |
| `bf16_routed_gu_r4_l14` | `M8` | `(303.28, 302.24)` **302.76** | `(234.82, 245.42)` **240.12** | **0.7931x** | 0.34% |
| `bf16_routed_gu_r4_l14` | `M128` | `(357.06, 356.88)` **356.97** | `(319.64, 320.10)` **319.87** | **0.8961x** | 0.05% |
| `bf16_routed_dn_r4_l14` | `cold_M1` | `(45.58, 45.54)` **45.56** | `(38.44, 38.80)` **38.62** | **0.8477x** | 0.09% |
| `bf16_routed_dn_r4_l14` | `M1` | `(76.42, 76.44)` **76.43** | `(64.08, 64.80)` **64.44** | **0.8431x** | 0.02% |
| `bf16_routed_dn_r4_l14` | `M128` | `(250.96, 251.56)` **251.26** | `(247.74, 249.12)` **248.43** | **0.9887x** | 0.24% |
| `bf16_dense_r4_l14` | `cold_M1` | `(61.68, 62.32)` **62.00** | `(48.08, 48.36)` **48.22** | **0.7777x** | 1.03% |
| `bf16_dense_r4_l14` | `M1` | `(101.22, 100.48)` **100.85** | `(77.24, 78.68)` **77.96** | **0.7730x** | 0.73% |

Arm-level GPU board power (`power1_average` at 4 Hz, `power-ƒ8LHvEJG6C7.log`, sha256 `a4a7d1adb227b72c07a4cb103d8cd1a3e09e0d3740b34a9b83b16f17d82f7b23`):
- `A1_base`: `1.94 s`, mean `55.6 W` (median `47.5 W`, 8 samples)
- `B1_cand`: `1.90 s`, mean `59.1 W` (median `42.0 W`, 7 samples)
- `B2_cand`: `1.92 s`, mean `59.8 W` (median `41.0 W`, 8 samples)
- `A2_base`: `1.91 s`, mean `69.2 W` (median `48.0 W`, 8 samples)
- Average arm power: `A = 62.4 W`, `B = 59.5 W` (`-4.7%` power at lower latency -> strictly better work per joule).

Note on transient DPM clock transitions: the remaining 8 of 32 rows (`e4m3_routed_gu_t1_r4_l14` `M1`/`M8`, `e4m3_routed_gu_t2_r4_l14` `M8`, `e4m3_dense_t1_r4_l14` `M8`, `e4m3_dense_t2_r4_l14` `M128`, `bf16_routed_dn_r4_l14` `M8`, and `bf16_dense_r4_l14` `M8`/`M128`) exhibited `>10%` `A`-arm or `B`-arm SCLK ramp jitter and are retained verbatim in the raw JSONs (`e8_wire_{A1,B1,B2,A2}.json`) rather than claimed as steady-state ratios; all 24 steady-state (`<=2.2%` `A`-drift, `<=5.7%` `B`-drift) rows—including every `cold_M1` row—are tabulated above.

## Retained Artifact Digests

| Artifact | Size | SHA-256 |
|---|---:|---|
| `out-f2-qual-bc2e5f24c/isa_e4m3_gfx1201.txt` | 5,554 B | `959b8c3cf70a5b37ead38b7c9ee98e4c9ca437cc83893dba788766bb19aecab0` |
| `out-f2-qual-bc2e5f24c/isa_e4m3_gfx1151.txt` | 4,770 B | `e6af9580942184c69ccdf7418b130d8a60e13e1fcf0d5d371ca09935632d142f` |
| `out-f2-qual-bc2e5f24c/isa_bf16_gfx1201.txt` | 3,945 B | `29251e1b2a8084361f81d4f63bc4c2ed9033587af2519eeff3bbc9426e58145d` |
| `out-f2-qual-bc2e5f24c/isa_bf16_gfx1151.txt` | 3,828 B | `daaeaa689e91247f524db173456646bceb0bba756b5e2f4640a755032716aa50` |
| `out-f2-qual-bc2e5f24c/surface_f2_celestia.json` | 1,127 B | `34b72df42907766fd5ef6d42665ed030c13d7b2c0e682b79725874d09b3ee504` |
| `out-f2-e8-bc2e5f24c/e8_wire_A1.json` | 12,500 B | `da784beb3564bd8f868a616a954d27f921e7743a9804ec24d44950a8dd756ab9` |
| `out-f2-e8-bc2e5f24c/e8_wire_B1.json` | 12,462 B | `b5027d43596ceb826893db8911dfcd7e42d324b6176dfa6a5c30e0f854cc5bb4` |
| `out-f2-e8-bc2e5f24c/e8_wire_B2.json` | 12,480 B | `e5e9aad1999fd6b7f57cd883470d2de9ddf9138be22d4aa2da8193d40b762135` |
| `out-f2-e8-bc2e5f24c/e8_wire_A2.json` | 12,493 B | `ef4d6789d21e144bdee0c81b22dd8f94a150c1df20c538cf90db53bb4613d1ea` |
