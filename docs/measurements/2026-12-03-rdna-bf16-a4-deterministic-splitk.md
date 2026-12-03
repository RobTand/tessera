# RDNA W4A16 and W4A4 Deterministic Per-Layer Split-K Measurements

**Date:** 2026-12-03  
**Baseline:** `d4b0d30e2cf27051ccb940673440787225a558d8` (master, after W4A8 deterministic Split-K `#1864`)  
**Candidate (Commit 1):** `208ccbf0ad38085acae7ddd76cda8b36fad29f3f` (all GPU, ISA, Flux CPU, and initial BuildBuddy runs below executed on `30d063fda2ceab6153101860222d370345d92a33`, whose `src/` and `tests/` trees are byte-identical to `208ccbf0a`; the amend updated only the commit message and one sentence in `docs/ARCHITECTURE.md`)  
**Live GPU host:** `celestia` (`gfx1201`, RX 9070 XT, 32 WGPs, ROCm 7.1, PyTorch 2.12.1+rocm7.1)  
**Compile-only target:** `gfx1151` (Strix Halo, 20 WGPs) — `void` was offline during this run; all `gfx1151` ISA, VGPR, spill, static-LDS, `int_div`, and `dense <= persistent` checks ran via `--target gfx1151 --compile-only`, and live `gfx1151` execution is tracked on the existing offline-host follow-up issue.

## 1. Baseline Split-K Drift Reproduction (`d4b0d30e2`, live `gfx1201`)

Fixture: `N = 4096, G = 256 (K = 4096), L = 12`, non-associative cancellation sum whose exact 4-part balanced binary tree output is `+1.0` (BF16 `0x3f80`), with `dump()` verified bit-exact before every run.

| Case | W4A16 planned splits | W4A16 word | W4A16 mismatches | W4A4 planned splits | W4A4 word | W4A4 mismatches |
|---|---:|---|---:|---:|---|---:|
| dense `M=1` | 4 | `0x3f80` | 0 / 4,096 | 8 | `0x3f80` | 0 / 4,096 |
| dense `M=16` | 4 | `0x3f80` | 0 / 65,536 | 8 | `0x3f80` | 0 / 65,536 |
| dense `M=64` | 4 | `0x3f80` | 0 / 262,144 | 4 | `0x3f80` | 0 / 262,144 |
| dense `M=128` | 2 | `0x0000` | 524,288 / 524,288 | 2 | `0x0000` | 524,288 / 524,288 |
| routed `[0]` | 4 | `0x3f80` | 0 / 4,096 | 8 | `0x3f80` | 0 / 4,096 |
| routed `[0]*64` | 4 | `0x3f80` | 0 / 262,144 | 4 | `0x3f80` | 0 / 262,144 |
| routed `[0]*128` | 1 (no partials) | `0x0000` | 524,288 / 524,288 | 1 (no partials) | `0x0000` | 524,288 / 524,288 |
| routed `[0]+[1]*63` | 4 (collapsed on device) | `0x0000` | 262,144 / 262,144 | 4 (collapsed on device) | `0x0000` | 262,144 / 262,144 |

Both W4A16 and W4A4 drifted on 100% of output words at `M=128` (`524,288 / 524,288`) and under matched-route routing spread `[0]+[1]*63` (`262,144 / 262,144`).

## 2. Pre-Fix Rule 8 Failure Lines (`d4b0d30e2` `src/` + new tests)

- **Host C++ W4A16 (`tests/csrc/test_rdna_regdirect_bf16.hip` vs `d4b0d30e2` headers):**
  `tests/csrc/test_rdna_regdirect_bf16.hip:49:19: error: 'canonical_parts' was not declared in this scope`
  `tests/csrc/test_rdna_regdirect_bf16.hip:51:19: error: 'carry_planes_folded' was not declared in this scope`
- **Host C++ W4A4 (`tests/csrc/test_rdna_regdirect_a4.hip` vs `d4b0d30e2` headers):**
  `tests/csrc/test_rdna_regdirect_a4.hip:122:19: error: 'canonical_parts' was not declared in this scope`
  `tests/csrc/test_rdna_regdirect_a4.hip:124:19: error: 'carry_planes_folded' was not declared in this scope`
- **Live `gfx1201` W4A16 pytest (`tests/test_rdna_regdirect_bf16.py::test_split_k_order_invariant_across_batches_and_routing` vs `d4b0d30e2` `src/`):**
  `tests/test_rdna_regdirect_bf16.py:599: AssertionError: row B got 0x0 expected 0x3f00` (`1 failed, 38 deselected`)
- **Live `gfx1201` W4A4 pytest (`tests/test_rdna_regdirect_a4.py::test_split_k_order_invariant_across_batches_and_routing` vs `d4b0d30e2` `src/`):**
  `tests/test_rdna_regdirect_a4.py:808: AssertionError: row B got 0x0 expected 0x3f00` (`1 failed, 55 deselected`)

## 3. ISA, VGPR, Spill, and Static-LDS Audits (`30d063fda`)

Every compiled producer and reducer kernel across W4A8, W4A16, and W4A4 on both `gfx1151` (`--compile-only`) and `gfx1201` (live) passed with **0 SGPR spills, 0 VGPR spills, 0 private bytes, and 0 static LDS bytes**:

| Suite | Variants | `gfx1151` VGPRs (base → cand) | `gfx1201` VGPRs (base → cand) | Live `gfx1201` verdict |
|---|---:|---|---|---|
| W4A8 (`check_rdna_regdirect.py`) | 85 producers + 8 reducers | `79–237` (unchanged) | `79–189` (unchanged) | `PASS exact_comparisons=5081485 banded_comparisons=0 peak_bf16_ulps=0` |
| W4A16 (`check_rdna_regdirect_bf16.py`) | 17 producers + 4 reducers | `78–196` → `78–200` | `78–203` → `78–206` | `PASS exact_comparisons=4242466 banded_comparisons=0 total_comparisons=4242466` |
| W4A4 (`check_rdna_regdirect_a4.py`) | 180 producers + 8 reducers | `43–214` → `43–214` | `43–190` → `43–210` | `PASS gfx1201: 180 producer variants passed the ISA and resource checks`; `PASS dense and persistent Down, GateUp and GateQuant parity`; `PASS 7337620 E2M1 nibbles and BF16 outputs` |

W4A4 ISA invariants verified on all 180 producer variants on both `gfx1151` and `gfx1201`:
- `0` integer division instructions in `dense_kernel` (`75/75` dense variants).
- `[vs]_mul_hi_u32` emitted in all `75/75` dense variants (the tied-scalar `bx_carry` barrier inside `if (per_slice > 1)` keeps `zext(blockIdx.x)` single-use in `dense_strip_421`, preventing LLVM from CSE'ing `blockIdx.x` with `bid` into `s_mul_u64` on `gfx1201`).
- `0` `dense > persistent` VGPR violations across all `75/75` dense/persistent pairs.

### W4A16 Compute VGPRs (`dense / routed`, `30d063fda`)

| `(P, NT, MT)` | `gfx1151` base | `gfx1151` cand | `gfx1201` base | `gfx1201` cand |
|---|---:|---:|---:|---:|
| `(1, 1, 1)` | 106 / 106 | 110 / 110 | 108 / 102 | 111 / 106 |
| `(1, 1, 2)` | 135 / 133 | 139 / 137 | 141 / 130 | 142 / 134 |
| `(1, 1, 4)` | 186 / 180 | 190 / 184 | 191 / 166 | 191 / 167 |
| `(2, 1, 1)` | 161 / 161 | 165 / 165 | 154 / 148 | 157 / 152 |
| `(2, 1, 2)` | 196 / 196 | 200 / 200 | 203 / 192 | 206 / 196 |
| `(2, 2, 1)` | 161 / 161 | 165 / 165 | 154 / 148 | 157 / 152 |
| `(2, 2, 2)` | 196 / 196 | 200 / 200 | 203 / 192 | 206 / 196 |

W4A16 reducers (`V=1 / V=4`): `gfx1151` `P=1` `27 / 51`, `P=2` `29 / 55`; `gfx1201` `P=1` `26 / 50`, `P=2` `28 / 54`.

### W4A4 BF16 Producer VGPRs (`dense / persistent`, `30d063fda`)

| `(P, NT, MT)` | `gfx1151` L12 | `gfx1151` L14 | `gfx1201` L12 | `gfx1201` L14 |
|---|---:|---:|---:|---:|
| `(1, 1, 1)` | 73 / 77 | 75 / 88 | 69 / 71 | 73 / 82 |
| `(1, 1, 2)` | 87 / 92 | 89 / 96 | 85 / 87 | 89 / 93 |
| `(1, 1, 4)` | 117 / 119 | 117 / 119 | 114 / 115 | 114 / 118 |
| `(2, 1, 1)` | 109 / 113 | 108 / 120 | 93 / 95 | 94 / 94 |
| `(2, 1, 2)` | 141 / 146 | 143 / 157 | 119 / 119 | 129 / 138 |
| `(2, 1, 4)` | 198 / 202 | 198 / 201 | 178 / 180 | 178 / 188 |
| `(2, 2, 1)` | 109 / 113 | 108 / 111 | 93 / 95 | 94 / 94 |
| `(2, 2, 2)` | 141 / 146 | 143 / 147 | 119 / 119 | 129 / 130 |
| `(2, 2, 4)` | 198 / 202 | 207 / 213 | 178 / 180 | 201 / 202 |

W4A4 reducers (`V=1 / V=4`): `gfx1151` `P=1` `27 / 51`, `P=2` `29 / 55`, `quant` `29 / 56`, `token_sum` `30 / 57`; `gfx1201` `P=1` `26 / 50`, `P=2` `28 / 54`, `quant` `28 / 55`, `token_sum` `29 / 56`.

## 4. Test Suite and Build Verification Receipts (`30d063fda`)

- **Live `gfx1201` serial `--strict-cuda` pytest (`celestia`):**
  `tests/test_rdna_regdirect.py tests/test_rdna_regdirect_bf16.py tests/test_rdna_regdirect_a4.py tests/test_rdna_regdirect_two_term.py`
  - Verdict: **177 passed, 0 failed, 0 skipped, 0 errors**, `not_collected: []`, `skip_reasons: {}`.
  - `device`: `torch 2.12.1+rocm7.1, 1 CUDA device(s), device 0 = AMD Radeon Graphics`.
  - `cuda_surface`: `executed: 17`, `is_a_floor: true`, `box_artifact_skips: {}`.
  - `source_identity`: `snapshot_commit: 30d063fda2ceab6153101860222d370345d92a33`, `verification: verified`, `files_verified: 2346`, `measurement_span.agrees: true`, `sha256: 979c84f43a16306fb0eedf79fa67fd2494bdb99d60c45f63dd291d5cff0649db`.
  - `readelf -d` on loaded `tessera_rdna_regdirect*.so` extensions: **0 `hipBLASLt` `NEEDED` entries**.
- **Remote Bazel (`bbrun.py`, `selfhosted-amd64`, device-less CPU runner, uncached — ROCm GPU tests skip on `amd64`; live `gfx1201` GPU coverage is in the `celestia` `--strict-cuda` receipt above):**
  - Wrapper invocation: `9079aaaf-e06b-495d-89ca-ddefb696823f` (`commitSha=30d063fda2ceab6153101860222d370345d92a33`, `bazelExitCode=OK`, `success=True`, `role=HOSTED_BAZEL`).
  - Child test invocation: `19f200c5-0b6b-4545-a73f-adda05b3447c` (`commitSha=30d063fda2ceab6153101860222d370345d92a33`, `bazelExitCode=SUCCESS`, `success=True`, worker `0d7f75c2-dda6-4860-bd6a-b620c4665b63`, 7/7 targets `PASSED`: `//tests:test_rdna_regdirect`, `//tests:test_rdna_regdirect_bf16`, `//tests:test_rdna_regdirect_a4`, `//tests:test_rdna_regdirect_two_term`, `//tests:test_graph_impact`, `//tests:test_directory_read_census`, `//tests:test_issue_refs`).
- **Flux CPU xdist (`dl380g10`, `slot/[core=4;memory=8]`, `-n 4 --dist worksteal`):**
  - Verdict: **233 passed, 0 failed, 19 skipped** (`8` `requires a gfx1151 or gfx1201 ROCm device`, `5` `requires a ROCm device`, `4` `requires live ROCm gfx1151 or gfx1201`, `2` `TESSERA_SRCDEPS_RS names no tessera-srcdeps-rs binary`), `0` uncollected modules, `source_identity` verified at `30d063fda2ceab6153101860222d370345d92a33` (`gw0..gw3` agree).

## 5. Counterbalanced ABBA Latency & Telemetry (`gfx1201`, `A = d4b0d30e2` vs `B = 30d063fda`)

Method: `A → B → B → A` legs in isolated worktrees and `TORCH_EXTENSIONS_DIR` caches; 0.4 s sustained-load warm-up followed by 60 timed CUDA-graph iterations (16 calls per graph) per leg using `torch.cuda.Event`. `A_us` and `B_us` are pooled medians across both legs; `speedup = A_us / B_us` (`< 1.0` means B is slower). Board power (`A_W`, `B_W`, `power1_average` over a 0.6 s sustained window) is recorded purely as headroom/saturation telemetry.

Summary:
- **W4A16 (18 cases):** geomean speedup **`0.9852×`** (`-1.48%`; pair 1 `0.9841×`, pair 2 `0.9862×`; mean board power `276 W` vs `279 W`).
- **W4A4 (23 cases):** geomean speedup **`0.9856×`** (`-1.44%`; pair 1 `0.9846×`, pair 2 `0.9865×`; mean board power `292 W` vs `292 W`).

### W4A16 ABBA Table (`gfx1201`, `L = 12` unless noted)

| Case | `A_us` | `B_us` | Speedup (`A/B`) | `A_W` | `B_W` |
|---|---:|---:|---:|---:|---:|
| dense `down` `N=4096 G=88 M=1` | 20.33 | 19.73 | 1.031 | 247 | 253 |
| dense `down` `N=4096 G=88 M=16` | 20.12 | 20.22 | 0.995 | 291 | 292 |
| dense `down` `N=4096 G=88 M=64` | 47.25 | 51.19 | 0.923 | 225 | 216 |
| dense `down` `N=4096 G=88 M=128` | 53.64 | 57.24 | 0.937 | 298 | 298 |
| dense `down` `N=4096 G=256 M=1` | 41.06 | 40.85 | 1.005 | 304 | 303 |
| dense `down` `N=4096 G=256 M=16` | 41.94 | 41.89 | 1.001 | 305 | 303 |
| dense `down` `N=4096 G=256 M=64` | 74.32 | 74.58 | 0.997 | 303 | 303 |
| dense `down` `N=4096 G=256 M=128` | 126.43 | 120.92 | 1.046 | 304 | 302 |
| dense `gate_up` `N=1408 G=256 M=1` | 32.56 | 31.72 | 1.027 | 245 | 258 |
| dense `gate_up` `N=1408 G=256 M=16` | 32.48 | 33.37 | 0.973 | 281 | 295 |
| dense `gate_up` `N=1408 G=256 M=64` | 56.23 | 58.04 | 0.969 | 304 | 304 |
| dense `gate_up` `N=1408 G=256 M=128` | 100.91 | 104.64 | 0.964 | 304 | 303 |
| dense `gate_up` `N=1408 G=256 L=14 M=1` | 68.51 | 70.52 | 0.971 | 165 | 169 |
| dense `gate_up` `N=1408 G=256 L=14 M=64` | 101.56 | 104.00 | 0.977 | 227 | 236 |
| dense `gate_up` `N=1408 G=256 L=14 M=128` | 152.19 | 157.64 | 0.965 | 263 | 264 |
| routed `down` `E=4` `[0]*64` | 76.58 | 76.85 | 0.996 | 298 | 305 |
| routed `down` `E=4` `[0]+[1]*63` | 113.15 | 114.43 | 0.989 | 303 | 304 |
| routed `down` `E=4` `[0]*128` | 135.78 | 139.10 | 0.976 | 304 | 304 |

### W4A4 ABBA Table (`gfx1201`, `L = 12` unless noted)

| Case | `A_us` | `B_us` | Speedup (`A/B`) | `A_W` | `B_W` |
|---|---:|---:|---:|---:|---:|
| dense `down` `N=4096 G=88 M=1` | 19.57 | 19.03 | 1.028 | 270 | 263 |
| dense `down` `N=4096 G=88 M=16` | 20.04 | 20.22 | 0.991 | 298 | 297 |
| dense `down` `N=4096 G=88 M=64` | 45.35 | 47.30 | 0.959 | 297 | 297 |
| dense `down` `N=4096 G=88 M=128` | 70.03 | 74.08 | 0.945 | 304 | 304 |
| dense `down` `N=4096 G=256 M=1` | 39.66 | 41.33 | 0.960 | 303 | 303 |
| dense `down` `N=4096 G=256 M=16` | 43.11 | 43.39 | 0.994 | 281 | 297 |
| dense `down` `N=4096 G=256 M=64` | 108.36 | 116.58 | 0.930 | 304 | 303 |
| dense `down` `N=4096 G=256 M=128` | 189.95 | 183.71 | 1.034 | 303 | 303 |
| dense `gate_up` `N=1408 G=256 M=1` | 29.43 | 29.81 | 0.987 | 276 | 262 |
| dense `gate_up` `N=1408 G=256 M=16` | 32.35 | 31.73 | 1.020 | 295 | 300 |
| dense `gate_up` `N=1408 G=256 M=64` | 63.45 | 63.01 | 1.007 | 303 | 302 |
| dense `gate_up` `N=1408 G=256 M=128` | 109.33 | 112.30 | 0.974 | 303 | 303 |
| dense `gate_up_quant` `N=1408 G=256 M=1` | 29.86 | 30.22 | 0.988 | 275 | 264 |
| dense `gate_up_quant` `N=1408 G=256 M=64` | 64.32 | 63.79 | 1.008 | 292 | 304 |
| dense `gate_up_quant` `N=1408 G=256 M=128` | 110.94 | 113.84 | 0.975 | 304 | 304 |
| dense `gate_up` `N=1408 G=256 L=14 M=1` | 42.79 | 43.57 | 0.982 | 217 | 215 |
| dense `gate_up` `N=1408 G=256 L=14 M=64` | 83.29 | 85.65 | 0.973 | 281 | 288 |
| dense `gate_up` `N=1408 G=256 L=14 M=128` | 148.96 | 153.45 | 0.971 | 293 | 288 |
| routed `down` `E=4` `[0]*64` | 106.52 | 107.04 | 0.995 | 304 | 303 |
| routed `down` `E=4` `[0]+[1]*63` | 150.42 | 152.43 | 0.987 | 303 | 304 |
| routed `down` `E=4` `[0]*128` | 208.76 | 212.90 | 0.981 | 303 | 303 |
| `routed_down_sum` `E=4` `[0]*64` | 106.68 | 106.58 | 1.001 | 303 | 303 |
| `routed_down_sum` `E=4` `[0]+[1]*63` | 149.97 | 151.84 | 0.988 | 303 | 304 |

### Measurement Caveats

- An initial un-warmed pass showed up to 59% CV on `M=1` due to GPU clock ramp after CPU weight repacking and was discarded; all reported figures are from the warmed 0.4 s sustained-load rerun.
- Small-batch cases `W4A16 gate_up M=16` (`1.022 / 0.931` pair split), `W4A16 down G=88 M=64` (`0.892 / 0.949`), and `W4A4 down G=256 M=16` (`CV 73%`) showed elevated variance; medium/large-batch cases (`M=64, 128`, routed) were consistent across both ABBA pairs.
- Most `G=256` shapes ran near the ~303 W board power cap on `gfx1201`.
- `gfx1151` live execution and latency receipts are pending `void` returning online.
