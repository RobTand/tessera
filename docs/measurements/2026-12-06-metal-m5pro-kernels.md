# M5 Pro Metal kernels: parity, compiler audit and AC benchmarks (tessera#2567, PR 2)

Status: kernel screens. This page has no served-KL number, and `runtime_contract.json` makes no claim about Metal.

## What ran, and on which code

- **Code:** commit `e9cbcd4630b1298ca60c40acde168ad6567f8484` (branch `tessera-2567-metal-kernels`), from a `git archive` of that commit on the Mac (`~/tessera-mac/pr2_work/final/repo`, `COMMIT` file).
- **Source sha256 in the receipt:**

  | File | sha256 |
  |---|---|
  | `src/tessera/metal_kernels.py` | `95f8f018ab2e885778d7a7c0ed1e00a26bb453f555fe6dd6fc791ea4fd4498d1` |
  | `src/tessera/metal_ops.py` | `11ba736f462b6ba89869a36771fc2bb50bfe77577292d3e40cc281eb826ba934` |
  | `src/tessera/metal_modules.py` | `9348aaa81950ac427ec96c1b658063793889121fef66475fc00036508f81fe30` |
  | `tools/metal_bench.py` | `fdcbae4df4b59275b71deab0b2bf75a4e75918b4ed7ec94ddc78282e852bff39` |
  | `tests/_metal_synth.py` | `a8b1c936934fbe6edf62e1399e6158bac1496f61211ae9b65dda804308b660c7` |

- **Host:** `roberts.macbook.pro.lan`, Apple M5 Pro (`applegpu_g17s`), 64 GiB, macOS 27.2.1. MLX 0.32.5, Python 3.12.16, `xcrun metal` 32023.922.
- **Receipt:** `2026-12-06-metal-m5pro-kernels.json` next to this page (schema `tessera.metal-bench/1`, sha256 `02422d6063124c60d35e29abb8e808d629314d8e0f055689151eacc8c2712d57`). The run was 2026-12-06T03:02:32Z to 03:10:10Z, exit 0.

## Parity and compiler audit

`PYTHONPATH=src:tests python -m pytest tests/test_metal_kernels.py -v -s` on the same archive gave **241 passed in 26.41 s** (exit 0).
The device is the M5 Pro GPU through MLX. Torch reports no CUDA device, so the CUDA-gated surface was not run and is not claimed.

- `test_every_emitted_kernel_compiles_without_a_warning` builds kernels the dispatch emits with `xcrun -sdk macosx metal -std=metal4.1 -Wall -Wextra`. It compares the set of names that MLX compiled, not a list kept in the test.
  On this commit its roster gave **84 kernels, 0 errors, 0 warnings**. That roster had one rate ceiling per family and covered gather; dense M = 1, 2, 4, 8, 64 and 192; routed T = 1, 8 and 16 with int32 ids, lockstep and not; at float16, bfloat16 and float32.
  Some emitted variants were missing from it. The wider roster is in the next item.
- **After the merge of `origin/master` 0e113f34a** (branch commit `398ab173e2320e26bfb61875c6e0c74c24bf91b3`): the merge changed `metal_planes.py` (stricter family and scale-plane checks) and `tests/_metal_fixtures.py`. The kernel sources are unchanged (sha256 above).
  The same test file, from a `git archive` of that commit, gave **241 passed in 25.53 s**, and the audit gave 84 kernels with 0 errors and 0 warnings. The benchmark was not run again.
- **Wider audit roster** (commit `1b4f60ae0`, test file sha256 `450dc8c67d08e85199db8fa1d92b351323b6184ae74c0c725c5b970582c4acbb`, run on the archive of `398ab173e` plus that file): it adds the following, and gave **143 kernels, 0 errors, 0 warnings; 241 passed in 48.50 s**:
  - P2 at tm 32 (M = 20), sorted decode at mt 1 (T = 4) and routed NAX at tm 32 (T = 72)
  - uint32 ids (the dtype `mlx-lm` routes with) for gather and routed
  - every widened BF16 rate ceiling 9–14 of the contract's run tables, on each dense path and gather (float16)

  Each family's other rate ceilings (1–8) differ only in how many switch cases are compiled, and they were not each built.
- **Post-review rerun on final code** (commit `a730a5b37`, applying all Opus 5.5 review fixes: `P1_M_MIN = 64`, `MT_MAX` cap on non-KT routed decode, fail-closed `threadgroup_bytes` parser, derived rate/chunk constants, `mx.metal.is_available()` skip guard, expanded routed `bfloat16`/`float32`/NAX-`tm32`/non-KT parity, and `tools/metal_bench.py` live-bytes/stream fixes; timed JSON receipt remains bound to `e9cbcd463` above):
  - `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer PYTHONPATH=src:tests python -m pytest tests/test_metal_kernels.py -v -s` from a `git archive` of `a730a5b37` on AC power gave **259 passed in 33.60 s** (`metal audit: 143 kernels, 0 with an error or warning`, `BENCH_SANITY_OK`).
  - Population block: `tessera surface: NO CUDA -- torch 2.15.0 reports no CUDA device`, `0 test(s) skipped, 0 module(s) not collected`, `0 test(s) allocated on the device` (Apple M5 Pro Metal GPU via MLX; CUDA-gated surface not exercised).
- **Rule 8 RED:** with the prototype's `canonical_e4m3` (E4M3 NaN codes saturated to ±448) put back into `_kernel_table`, 3 tests failed and 13 passed:
  - `tests/test_metal_kernels.py:114 AssertionError: assert (np.False_)`
  - `tests/test_metal_kernels.py:127 AssertionError: assert False` (float16 and float32 cases)
- **Negative controls:** one flipped word, and a perturbed table row, each make the GEMV leave its bound. A schedule whose threadgroup arrays pass 32,768 B is refused by kernel name before it compiles.

## Benchmark rules (all met in every block)

- One `flock` on `~/tessera-mac/probes/.gpu_bench.lock` per timed block. No lock was held for CPU parity. The largest lock wait was 0.0 s.
- All 54 blocks ran on `AC Power` with no wait for it. GPU idle residency at block entry was ≥ 90.41 % (`powermetrics`).
- Every round reads ≥ 288 MiB (301,989,888 B) of distinct weight copies. Reps are ≥ 100 ms, 5 reps per arm, and arms interleave rep by rep.
- **Parity at bench shape** covers the dispatched path only. Before each block was timed, `metal_dense` (the dispatched path), `metal_gather_rows` or `metal_routed_swiglu` passed parity against `metal_reference` in the same process.
  The check uses sampled rows (dense) or the first token's pairs (MoE), with the any-order NAX bound `n = K + 8`. The worst error / bound is ≤ 0.001 in every block. Gather is bit-exact.
  The prefill blocks also time the paths that are not dispatched, and those were not checked at bench shape. The suite checks every path on three-tile units of all three families: GEMV at M = 3 and 33, P2 at M = 1 and 200, P1 at M = 1 and 70, and each at the widened BF16 rates.
- `eval us` is `mx.eval` time per call. `build us` is the Python graph build per call, timed apart.
- **Bytes per call:** words, plus 12 B of column metadata per column, plus the scales. The 16–32 KiB decode tables are not counted. MoE bytes are those of the experts that a call's routing touches.
- GPU power is the median `powermetrics gpu_power` sample at 200 ms over a loop of about 3 s. GB/J = GB/s / W.
- **Spread:** the tables give medians.
  - Every dense M = 1, gather, P1 and MoE Tessera arm has its minimum within 5 % of its median. A few have one slow rep, which gives (max − min) / median up to 1.43 (`dense o_proj` E2M1).
  - The prefill arms that the dispatch does not pick vary more. P2 at M ≥ 8 and the GEMV at M ≥ 64 have medians up to 70 % above their minimum (`median / min = 1.696`, `(median − min) / median = 41 %`, P2 BF16 M = 64).

## Dense, M = 1 (float16 x, float16 out)

| Shape | Family q256 | Schedule | Tessera µs | GB/s | No-op µs | Stream µs (GB/s) | MLX BF16 µs (GB/s) | MLX q4 µs (GB/s) | Build µs | GPU W | GB/J |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `o_proj` 2048×2048 | BF16 1024 | rb32 s2 g2 | 17.7 | 120.2 | 2.9 | 8.9 (239.9) | 33.8 (248.4) | 10.0 (234.8) | 6.4 | 19.9 | 6.03 |
| | E4M3 1024 | rb32 s2 g2 | 17.8 | 119.6 | 3.0 | 8.8 (240.7) | 33.4 (251.4) | 10.0 (235.5) | 6.3 | 17.4 | 6.86 |
| | E2M1 896 | rb16 s2 g2 | 18.6 | 106.9 | 3.2 | 7.8 (256.2) | 33.5 (250.7) | 10.0 (235.2) | 6.6 | 23.4 | 4.56 |
| | E2M1 960 (two runs) | rb16 s2 g2 | 19.5 | 108.8 | 3.4 | 8.4 (252.2) | 33.5 (250.1) | 10.1 (233.7) | 6.8 | 23.1 | 4.71 |
| `in_proj_qkv` 8192×2048 | BF16 1024 | rb32 s2 g2 | **65.8** | 128.3 | 5.4 | 39.0 (216.3) | 133.2 (251.9) | 39.5 (238.8) | 7.4 | 26.4 | 4.86 |
| | E4M3 1024 | rb32 s2 g2 | **66.3** | 127.3 | 5.4 | 39.0 (216.6) | 136.4 (246.1) | 39.8 (237.0) | 7.7 | 23.3 | 5.45 |
| | E2M1 896 | rb16 s2 g2 | **70.1** | 112.5 | 5.0 | 32.8 (240.5) | 144.8 (231.7) | 39.4 (239.8) | 8.1 | 32.0 | 3.52 |
| | E2M1 960 (two runs) | rb16 s2 g2 | **74.3** | 113.3 | 5.3 | 36.4 (230.9) | 141.8 (236.6) | 39.8 (237.2) | 8.3 | 30.4 | 3.73 |
| `lm_head` 128000×2048 | BF16 1024 | rb32 s2 g2 | 983.4 | 133.8 | 45.9 | 506.5 (259.8) | 2062.1 (254.2) | 577.8 (255.2) | 23.1 | 29.8 | 4.49 |
| | E4M3 1024 | rb32 s2 g2 | 995.3 | 132.2 | 46.3 | 511.0 (257.6) | 2125.7 (246.6) | 570.0 (258.7) | 25.9 | 26.1 | 5.07 |
| | E2M1 896 | rb16 s2 g2 | 1085.0 | 113.3 | 45.8 | 450.4 (272.9) | 2189.6 (239.4) | 595.9 (247.4) | 25.0 | 35.9 | 3.15 |
| | E2M1 960 (two runs) | rb16 s2 g2 | 1118.7 | 117.2 | 45.2 | 482.2 (271.9) | 2095.3 (250.2) | 600.4 (245.6) | 25.5 | 35.1 | 3.34 |

The q256 values are synthetic planes (`tests/_metal_synth.py`). BF16 and E4M3 at 1024 are 4 bits per weight at one rate (R4). E2M1 at 896 is 7 bits per two-weight code at one rate (R7). E2M1 at 960 mixes R7 and R8 (two runs). The stock arms run `bfloat16` activations.

## `gather_rows`, `lm_head` 128000×2048, bfloat16 rows

| Family q256 | B | Tessera µs | No-op µs | Build µs | Float32 bit-exact |
|---|---|---|---|---|---|
| BF16 1024 | 1 | 42.2 | 43.2 | 5.3 | yes |
| BF16 1024 | 64 | 82.9 | 42.9 | 5.3 | yes |
| E4M3 1024 | 1 | 42.5 | 43.0 | 5.3 | yes |
| E4M3 1024 | 64 | 83.9 | 43.3 | 5.8 | yes |
| E2M1 896 | 1 | 43.6 | 44.2 | 5.8 | yes |
| E2M1 896 | 64 | 90.3 | 44.1 | 5.8 | yes |

At B = 1 the gather costs the same as a no-op kernel that binds the same arrays. See finding 3.

## Prefill, `in_proj_qkv` 8192×2048, float16 x and out: µs per call (TFLOPS)

| Family q256 | M | Dispatched | GEMV | P2 | P1 |
|---|---|---|---|---|---|
| BF16 1024 | 8 | p2 | 210.9 (1.27) | 242.1 (1.11) | 315.4 (0.85) |
| | 64 | p2 | 2065.4 (1.04) | 1408.3 (1.52) | **326.9 (6.57)** |
| | 192 | p1 | 6212.1 (1.04) | 2601.1 (2.48) | 442.8 (14.55) |
| | 512 | p1 | 15235.7 (1.13) | 7059.4 (2.43) | 826.6 (20.78) |
| E4M3 1024 | 8 | p2 | 181.7 (1.48) | 161.6 (1.66) | 197.2 (1.36) |
| | 64 | p2 | 1650.7 (1.30) | 1008.5 (2.13) | **252.4 (8.51)** |
| | 192 | p1 | 4807.8 (1.34) | 2051.7 (3.14) | 384.1 (16.77) |
| | 512 | p1 | 12517.8 (1.37) | 5754.8 (2.99) | 801.4 (21.44) |
| E2M1 896 | 8 | p2 | 204.4 (1.31) | 282.6 (0.95) | 308.5 (0.87) |
| | 64 | p2 | 1555.8 (1.38) | 1165.0 (1.84) | **321.8 (6.67)** |
| | 192 | p1 | 4748.7 (1.36) | 1675.9 (3.84) | 476.7 (13.52) |
| | 512 | p1 | 12421.7 (1.38) | 4961.9 (3.46) | 841.5 (20.42) |

## Routed MoE, one layer (float16 x)

Qwen4 shape: E 256, top 8, H 2048, I 512. LFM2.5 shape: E 32, top 4, H 2048, I 1792. Each call draws a new routing, and the layers alternate.

Two defects in `tools/metal_bench.py` at receipt commit `e9cbcd463` (sha256 `fdcbae4df…`) change how this table reads; both are fixed on this branch in commit `518bffb4d` without re-running the timed receipt (which remains bound to `e9cbcd463`).
- **Live GB/s counts tile padding.** `live_bytes` takes each expert's prepared words (`words.nbytes / E`), padding rows of the last 512-code tile included, but the kernels skip those rows.
  So the live GB/s (and GB/J) are too high: ×1.67 for Qwen4 E2M1 (256 code rows of gate and up in a 512-row tile), ×1.09 for every LFM2.5 family (1792 rows in 2048), ×1.00 for Qwen4 BF16 and E4M3. For example, Qwen4 E2M1 T = 1 is about 93 GB/s, not 154.8.
- **The stream control is truncated.** It reads `gate.words[:bytes // 4]`, so it covers at most one projection's words. In the rows where a call's bytes exceed that (Qwen4 T ≥ 64, LFM2.5 T ≥ 8), the stream µs covers fewer bytes than the call, and the receipt's `stream.GBps` is not valid.

| Model | Family q256 | T | Plan | Tessera ms | Live GB/s | No-op µs | Stream µs | MLX q4 ms | GPU W | GB/J |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen4 | BF16 1024 | 1 | decode: gu rb32 s4g2, dn rb32 s1g4 | **0.1178** | 111.4 | 21.8 | 39.1 | 0.0579 | 24.7 | 4.51 |
| | | 8 | decode | 0.8419 | 110.6 | 37.8 | 372.9 | 0.4354 | | |
| | | 64 | decode (mt 2) | 4.8037 | 76.2 | 81.7 | 606.1 | 2.9765 | | |
| | | 512 | NAX tm16 tn128 | 9.6943 | 43.3 | 73.2 | 601.1 | 23.1766 | | |
| | E4M3 1024 | 1 | decode: gu rb16 s4g2, dn rb32 s1g4 | **0.1179** | 111.3 | 21.9 | 38.9 | 0.0570 | 22.9 | 4.87 |
| | | 8 | decode | 0.9105 | 102.2 | 37.1 | 363.8 | 0.4254 | | |
| | | 64 | decode (mt 2) | 5.5701 | 65.7 | 92.7 | 610.6 | 2.9992 | | |
| | | 512 | NAX tm16 tn128 | 8.5485 | 49.1 | 72.5 | 595.7 | 24.6177 | | |
| | E2M1 896 | 1 | decode: gu rb8 s4g2, dn rb16 s1g4 | **0.1265** | 154.8 | 22.3 | 56.2 | 0.0640 | 30.0 | 5.17 |
| | | 8 | decode | 1.0151 | 136.8 | 46.5 | 530.8 | 0.4360 | | |
| | | 64 | decode (mt 2) | 6.2575 | 87.2 | 90.3 | 844.1 | 2.9920 | | |
| | | 512 | NAX tm16 tn128 | 9.3368 | 67.1 | 72.0 | 884.8 | 24.5112 | | |
| LFM2.5 | BF16 1024 | 1 | decode: gu rb32 s4g2, dn rb32 s1g4 | **0.1922** | 127.4 | 16.0 | 101.8 | 0.1095 | 27.3 | 4.67 |
| | | 8 | decode | 1.3361 | 97.4 | 37.9 | 282.6 | 0.6566 | | |
| | | 64 | NAX tm16 tn128 | 2.8421 | 68.9 | 39.0 | 286.2 | 4.5183 | | |
| | | 512 | NAX tm32 tn128 | 13.0272 | 15.0 | 36.7 | 277.1 | 35.7387 | | |
| | E4M3 1024 | 1 | decode: gu rb16 s4g2, dn rb32 s1g4 | **0.2312** | 105.9 | 15.4 | 99.9 | 0.1073 | 21.3 | 4.98 |
| | | 8 | decode | 1.4648 | 88.8 | 37.1 | 281.7 | 0.6776 | | |
| | | 64 | NAX tm16 tn128 | 2.4861 | 78.8 | 37.2 | 282.3 | 4.5017 | | |
| | | 512 | NAX tm32 tn128 | 10.8149 | 18.1 | 36.6 | 277.1 | 35.9225 | | |
| | E2M1 896 | 1 | decode: gu rb8 s4g2, dn rb16 s1g4 | **0.2253** | 101.0 | 25.2 | 95.8 | 0.1061 | 31.4 | 3.22 |
| | | 8 | decode | 1.5763 | 76.7 | 38.1 | 254.9 | 0.6577 | | |
| | | 64 | NAX tm16 tn128 | 2.8343 | 64.2 | 40.0 | 257.5 | 4.4624 | | |
| | | 512 | NAX tm32 tn128 | 12.8989 | 14.1 | 36.6 | 254.7 | 35.0855 | | |

The stock MLX arm is `gather_qmm` at 4 bits, group 64, with no index sort. `mlx-lm` sorts the pairs at 64 or more, so the stock arm at T ≥ 8 does not show what `mlx-lm` serves.

## Against the targets in the brief

| Target | Earlier receipt | This code |
|---|---|---|
| Dense GEMV, 8192×2048, M = 1 | 72.8–78.5 µs (PR 2 prototype) | BF16 65.8, E4M3 66.3, E2M1 70.1 µs |
| E2M1 M = 1, 8192×2048, ≤ 80 µs (A15) | 553.9–990.4 µs (prototype) | 70.1 µs one run, 74.3 µs two runs |
| Qwen4 routed T = 1 | 0.1228 / 0.1221 / 0.1404 ms BF16 / E4M3 / E2M1 (Sprint 1) | 0.1178 / 0.1179 / 0.1265 ms |
| LFM2.5 routed T = 1, BF16 | 0.1980 ms (Sprint 1) | 0.1922 ms |
| LFM2.5 routed T = 1, E4M3 | 0.2028 ms (Sprint 1) | **0.2312 ms: 14 % slower** |
| LFM2.5 routed T = 1, E2M1 | 0.209 ms (prototype), 0.2412 ms (Sprint 1) | **0.2253 ms: 8 % slower than the prototype**, 7 % faster than Sprint 1 |

The earlier numbers come from other sessions and other synthetic planes.
On this branch, earlier development probes (in the lock, not in the receipt) timed the plan that the code dispatches. LFM2.5 at T = 1 read 190–193 µs for E4M3 and 202–207 µs for E2M1. This session's numbers are higher.
Between sessions this Mac varied by 10–15 % here (LFM2.5 BF16: 168–171 µs in the probes, 192 µs in the receipt), and Sprint 5 saw more. So the two bold rows show a regression only against other sessions. A comparison inside one lock hold, against the prototype's routed kernel, was not run.

## Findings

1. **A15 cause and fix (the two-run E2M1 penalty).** The development A/B ran in the lock, 8192×2048, M = 1.
   - At rb16, the prototype's E2M1 body (an ALU nibble convert per weight) ran 68 µs with one rate (R7 or R8), but 90.5 µs with two (R7/R8). R4 against R3/R4 was 62.5 against 79 µs.
   - At rb8 there was no two-run penalty, but every case was slower (84 µs).
   - BF16 lost only about 6 % with two runs.
   - The compiled kernel is the same for q960 and q1024. Only the number of rate cases that run differs. So the cause is probably the code size of two hot rate cases, not a bandwidth or rate-8 effect. No counter confirms it.
   - A 256-entry product table removed the penalty but ran 74–81 µs with one rate (probably bank conflicts).
   - Two 16-entry threadgroup tables (the E2M1 values and the block scales, 16 banks, no conflict) give 68.5 / 70.6 / 69.8 µs for R7 / R7-R8 / R8, and they keep the oracle's weight bit for bit. The code keeps them.
   - A second cause of the prototype's slow M = 1: 64 accumulators per lane for E2M1 (rb32). They cost 90–100 µs against 70 µs at 32.
2. **Dense dispatch thresholds (`#2647`).** At receipt commit `e9cbcd463`, `GEMV_M_MAX = 4` and `P1_M_MIN = 192` came from the prototype receipt and did not fit this code's P2.
   - At M = 64, P1 is 3.6–4.3× faster than P2 in all three families (still 2.5–3.2× faster than P2's best rep).
   - At M = 8, the GEMV beats P2 for BF16 (211 against 242 µs) and E2M1 (204 against 283 µs), but not for E4M3.
   - Commit `58c24dbd0` sets `P1_M_MIN = 64`; the full M = 5..64 sweep (and whether to delete dense P2) plus routed `ME_STAR` crossovers are tracked in `#2647`.
3. **Launch floor with large buffers (`#2648`).** A no-op kernel that binds a unit's arrays costs 2.9–5.4 µs when they are small. It costs 45–46 µs when they hold the 128000-row `lm_head` (about 125 MiB of words). At T = 1 it costs 15–25 µs per routed call: two launches, each binding one routed projection's words (up to 128 MiB for Qwen4).
   - This matches Sprint 5's single data point (a 288 MiB binding cost about 10 µs more per launch). It also matches its probable cause: MLX commits a command buffer when the bound inputs pass `max_mb_per_buffer` (50 MB on `applegpu_g17s`).
   - At B = 1, `gather_rows` is all floor (42 µs). For routed T = 1 the floor is 19 % of Qwen4's 0.118 ms.
   - Untested levers tracked in `#2648`: `MLX_MAX_MB_PER_BUFFER`, or binding a 16-byte-aligned view per expert below 50 MB.
4. **LFM2.5 E4M3 / E2M1 routed T = 1 schedule A/B (`#2649`).** `GATE_UP_ROWS` sets 16 weight rows/lane for E4M3 (chosen on Qwen4 I = 512); an in-hold AC A/B of 16 vs 32 on LFM2.5 (I = 1792) is tracked in `#2649`.
5. **Tessera against stock MLX at 4 bits.** Stock `quantized_matmul` reads about the same bytes and is 1.7–1.9× faster on dense M = 1 (in_proj_qkv: 39.5 against 65.8 µs). `gather_qmm` is 1.8–2.2× faster on routed T = 1.
   Tessera reaches 107–134 GB/s on dense units against a 216–273 GB/s stream read of the same words. This agrees with Sprint 5: the window decode body binds, not DRAM.
6. **Routed grouped NAX** at T = 512 runs at 14–67 live GB/s, and at T = 64 the Qwen4 decode path (M_e = 2, mt 2) reaches 66–87 GB/s. Both ranges are as the `e9cbcd463` receipt counts them, padding included (see the MoE section).

## Not measured

- Served KL, and any real encoded unit at bench size. All timed planes are synthetic (random words, real layout).
- Timing with bfloat16 or float32 activations (dense parity and post-review routed parity cover them), dependent-chain (latency) timing, and `mx.compile`.
- An in-hold A/B against the prototype or the Sprint 1 kernels (`#2649`). Their numbers above come from their own receipts.
- Register use and spills: `mx.fast.metal_kernel` gives no pipeline statistics, and `xcrun metal` reports no spill count.
- The P2/P1 and GEMV/P2 crossovers between M = 8 and M = 64, routed NAX at M_e < 3, and decode at M_e ≥ 3 (`#2647`).
- Cross-threadgroup K split for small N (checklist A4), and the CPS kernel of Sprint 5.
