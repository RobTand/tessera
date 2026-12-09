# M5 Pro Metal dispatch in the regime mlx-lm serves (tessera#2647, #2648, #2649)

Branch `tessera-2647-p1-from-m5`. The probes ran at master `c3da48135` and the
tests at `c97f22afa`. The raw records are in
`2026-12-09-metal-dense-serving-regime.json`.

Host: `roberts.macbook.pro.lan`, Apple M5 Pro, macOS 27.2.1, MLX 0.32.5. No
import shim was used (tessera#2780 is fixed on master). Each timed block ran inside
`metal_bench.gpu_block`: the shared GPU lock, AC power and at least 90 % GPU
idle residency before the block (every block read 100 %).

## The regime

`mlx-lm` 0.32.2 (`mlx_lm/generate.py`, `generate_step`) evaluates once per
forward pass, and each forward pass covers every layer:
- decode calls `mx.async_eval(next_y, next_logprobs)` once per token
  (lines 466 and 472);
- prefill calls `mx.eval([c.state for c in prompt_cache])` once per chunk of
  up to `prefill_step_size` = 2048 tokens (line 450).

So in serving, a unit's call is one link of a dependent chain of distinct
layers inside one eval. The earlier receipts did not measure that regime:
2026-12-07 used 1 or 3 copies per eval, and the 2026-12-09 dense sweep (#2647
comment) used 4 calls per eval or all calls per eval over independent copies.

The probe (`chain.py`, sha256 `07a563d1...`) runs
`x(M, H) -> up (R x H) -> down (H x R) -> ...` over at least 288 MiB of
distinct synthetic units per shape, with one `mx.eval` per forward. It
reports the time per call (forward / calls). The arms interleave rep by rep
(at least 100 ms a rep, 5 reps), in both orders.

## #2647: dense GEMV vs P2 vs P1

GEMV, P2 and P1 were each forced on every unit of the chain. Shapes were
R × H with H = 2048 and R = 512, 1024, 2048 and 8192, so the down units have
K = 512 to 8192. Families BF16, E4M3 and E2M1; M = 2, 4, 5, 6, 8, 12, 16,
20, 24 and 32. That is 120 blocks per order.

- **P2 is never the fastest path** in any of the 240 blocks.
- **P1 beats P2 in every cell where the old dispatch chose P2.** That is
  M = 5 up to `P1_M_MIN` (24 for BF16 and E4M3, 32 for E2M1).
- **The rule "GEMV for M <= 4, else P1"** changes 152 cell × order
  measurements. Their new / old time is 0.35 to 1.01. The one cell above 1
  is BF16 8192×2048 at M 6, which is +0.9 % in one order and −8.7 % in the
  other.

Old P2 time → new P1 time, µs per call, mean of the two orders:

| Unit | Family | M 5 | M 8 | M 12 | M 16 | M 20 | M 24 |
|---|---|---|---|---|---|---|---|
| 512x2048 | BF16 | 82 → 43 (1.91×) | 83 → 43 (1.93×) | 87 → 44 (1.97×) | 92 → 44 (2.07×) | 109 → 45 (2.43×) | P1 (same) |
| 1024x2048 | BF16 | 96 → 61 (1.58×) | 97 → 61 (1.59×) | 104 → 62 (1.68×) | 109 → 62 (1.75×) | 129 → 63 (2.05×) | P1 (same) |
| 2048x2048 | BF16 | 123 → 98 (1.25×) | 124 → 99 (1.26×) | 136 → 100 (1.36×) | 144 → 100 (1.44×) | 172 → 102 (1.69×) | P1 (same) |
| 8192x2048 | BF16 | 341 → 316 (1.08×) | 348 → 318 (1.09×) | 375 → 318 (1.18×) | 401 → 319 (1.26×) | 476 → 322 (1.48×) | P1 (same) |
| 512x2048 | E4M3 | 76 → 41 (1.84×) | 77 → 42 (1.85×) | 84 → 42 (1.97×) | 88 → 43 (2.06×) | 107 → 43 (2.47×) | P1 (same) |
| 1024x2048 | E4M3 | 90 → 53 (1.70×) | 90 → 53 (1.71×) | 97 → 54 (1.81×) | 103 → 54 (1.91×) | 125 → 55 (2.28×) | P1 (same) |
| 2048x2048 | E4M3 | 117 → 75 (1.55×) | 118 → 76 (1.56×) | 125 → 77 (1.63×) | 136 → 77 (1.77×) | 167 → 78 (2.14×) | P1 (same) |
| 8192x2048 | E4M3 | 315 → 241 (1.31×) | 327 → 241 (1.36×) | 356 → 246 (1.45×) | 384 → 244 (1.57×) | 467 → 267 (1.75×) | P1 (same) |
| 512x2048 | E2M1 | 96 → 43 (2.23×) | 96 → 43 (2.22×) | 101 → 44 (2.29×) | 105 → 44 (2.37×) | 124 → 45 (2.76×) | 128 → 45 (2.84×) |
| 1024x2048 | E2M1 | 112 → 60 (1.86×) | 114 → 60 (1.89×) | 119 → 62 (1.92×) | 123 → 62 (2.00×) | 146 → 63 (2.31×) | 151 → 63 (2.38×) |
| 2048x2048 | E2M1 | 147 → 97 (1.52×) | 149 → 97 (1.53×) | 158 → 99 (1.59×) | 165 → 99 (1.66×) | 195 → 100 (1.95×) | 202 → 101 (2.01×) |
| 8192x2048 | E2M1 | 379 → 315 (1.20×) | 390 → 320 (1.22×) | 424 → 316 (1.34×) | 452 → 318 (1.42×) | 533 → 319 (1.67×) | 558 → 320 (1.74×) |

**Decision:** dense M > 4 is served by P1, and the dense P2 path is removed
(`P1_M_MIN`, `metal_dense_fused`, `p2_tm`, and the NAX kernel's `dense`
work item).

**Left open:** at M = 5–8, GEMV beats P1 on the 2048- and 8192-row units
(for example BF16 8192×2048 at M 5: 270 against 316 µs, −15 %), but not on
the 512- and 1024-row units. Taking that gain needs a rule that reads the
unit's shape, which these four shapes do not determine. It stays under #2647.

## #2648: the command-buffer commit floor

This uses the default dispatch at M = 1 (dense chains) and a Qwen4 routed
T = 1 chain (layers cycling at least 288 MiB). It ran in three processes, in
order: default, `MLX_MAX_MB_PER_BUFFER=100000`, default.

- **Dense, all 12 shape × family cells:** the env arm is −0.8 to +3.2 %
  against the mean of the two default runs. No effect beyond noise. In this
  regime the commits are not a measurable cost for dense calls.
- **Routed Qwen4 T = 1:** inconclusive. The two default runs alone differ by
  up to 40 % (BF16 245 and 344 µs per layer), so the env arm (401 µs) cannot
  be judged. The cause of that variance was not found.

No code for #2648. The library still does not set `MLX_MAX_MB_PER_BUFFER`.

## #2649: routed T = 1 gate/up schedules (`t1chain.py`, sha256 `88a34086...`)

Gate/up has rows 16 or 32 at `s 4, g 2` or `s 2, g 4`, with down as
dispatched. The chain is one eval per forward over distinct layers, both
orders. Times are µs per layer call, as orders fwd / rev.

| Model | Family | rows 16 s4g2 | rows 16 s2g4 | rows 32 s4g2 | rows 32 s2g4 |
|---|---|---|---|---|---|
| Qwen4 | E2M1 (dispatch: rows 16 s4g2) | 239.4 / 239.2 | 240.1 / 238.6 | 238.8 / 237.5 | 234.0 / 233.6 |
| LFM2.5 | E2M1 | 354.5 / 354.2 | 366.3 / 365.0 | 352.5 / 352.0 | 401.0 / 402.1 |
| Qwen4 | E4M3 (dispatch: rows 16 s2g4) | 215.2 / 212.9 | 216.3 / 215.7 | 222.7 / 221.8 | 220.0 / 218.3 |
| LFM2.5 | E4M3 | 319.7 / 318.2 | 317.3 / 318.1 | 323.3 / 324.0 | 365.2 / 372.4 |

No arm wins both models by more than the noise:
- E2M1 rows 32 `s 2, g 4` is −2.3 % on Qwen4 but +13 % on LFM2.5.
- E2M1 rows 32 `s 4, g 2` is within 0.7 % on both.
- E4M3 at rows 16, `s 4, g 2` and `s 2, g 4` are within 1.3 %.

So `GATE_UP` does not change. Rows 32 helps no family on both models.

## Tests

| Run | Where | Commit | Result |
|---|---|---|---|
| RED | Mac | `c3da48135` source + the head `test_metal_kernels.py` | `-k dense_matches_the_oracle_on_the_path`: 27 failed with `AssertionError: assert 'p2' == 'p1'`, 72 passed |
| GREEN | Mac | `c97f22afa` | `test_metal_kernels`, `test_metal_planes`, `test_metal_reference`, `test_metal_widened`: 602 passed, 0 skipped, 0 not collected, no CUDA (MLX Metal), population sha256 `43af2dd2...`; includes the `xcrun -Wall -Wextra` compile of every emitted kernel |

## Not measured

- served KL. The paths change accumulation order, and every path is held to
  the oracle's bound by the suite.
- real encoded units (all planes are synthetic).
- a full model's mixed shapes in one chain.
- `bfloat16` and `float32` activations.
- prefill M above 32.
