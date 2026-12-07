# M5 Pro Metal performance sprint: launch floor, dispatch crossovers and routed schedule (tessera#2567: #2647, #2648, #2649)

Status: kernel screens on synthetic planes. This page has no served-KL number, and `runtime_contract.json` makes no claim about Metal.

## Code

- **Base:** `26c15df50` (`master`, merge of PR 2 `tessera-2567-metal-kernels`; `src/` and `tests/` identical to `d4ee6e60f37273d8beba8f87d9c0dbd9bc988367`, the code commit of PR 2 on which the sweeps ran).
- **Branch `tessera-2567-metal-perf-pr` (stack of 3 commits on `26c15df50`):**
  - `f663253d9`: dense `P1_M_MIN` per family (BF16 24, E4M3 24, E2M1 32; was 64).
  - `ec1c2bb98`: E4M3 routed gate/up GEMV at `s 2, g 4` (`GATE_UP`, was `s 4, g 2`), keeping `ME_STAR = 3` for all families after `e4m3_me2_ab` showed `s 2, g 4` decode beats NAX at both `M_e = 2` band bottoms; plus `K % 32 != 0` (`lockstep` and `not_lockstep`) `mt = 4` audit coverage.
  - The commit of this page.
- **Code that the receipts ran.** Each run used a `git archive` (with a `COMMIT` file) on the Mac:
  - the probe and the three sweeps: `d4ee6e60f`;
  - the final A/B, the second pass, the bench and the method checks: `6d55e3681` and `1969e8b76` (earlier sprint branch checkpoints with a temporary one-eval-per-rep `tools/metal_bench.py` commit that was dropped before push; `metal_ops.py` sha256 `b6620c78…` and `8918c26a…`);
  - `method_ab3` and `method_ab4`: `0256f1d54`, which led to keeping BF16 `ME_STAR = 3` and raising E2M1 `P1_M_MIN` to 32;
  - `e4m3_me2_ab` (E4M3 `M_e = 2` NAX vs `s 2, g 4` vs `s 4, g 2`): `afcfeb75a`, which showed `s 2, g 4` decode beats NAX at both `M_e = 2` band bottoms and led to keeping `ME_STAR = 3` for E4M3 as well;
  - the final parity suite and compiler audit: exact code HEAD `ec1c2bb98` (see "Parity").
- **Host:** `roberts.macbook.pro.lan`, Apple M5 Pro (`applegpu_g17s`), 64 GiB, macOS 27.2.1, MLX 0.32.5, Python 3.12.16.
- **Receipt:** `2026-12-07-metal-m5pro-perf.json` next to this page (schema `tessera.metal-perf-sprint/1`). It holds every sprint run below, `e4m3_me2_ab`, the pytest populations (including exact code HEAD `ec1c2bb98`), and the text and sha256 of the scripts that produced them. The runs were 2026-12-07 04:33Z to 05:55Z, each with exit 0.

## Benchmark rules

- One `flock` on `~/tessera-mac/probes/.gpu_bench.lock` per timed block, through `metal_bench.gpu_block`. No lock was held for CPU parity. The pytest runs took the same lock (`lockrun.py`), so no timed block overlapped them.
- All 143 timed blocks (142 sprint blocks + `e4m3_me2_ab`) ran on `AC Power`. GPU idle residency at block entry (`powermetrics`) was 100.0 % in every block except three of the bench's 42 blocks (96.26 %, 96.84 % and 98.43 %).
- Every block cycles ≥ 288 MiB of distinct weight copies or routed layers. The first final pass ran its six MoE T = 1 blocks with 8 routings, which touch only about 96 MiB (Qwen4) or 168 MiB (LFM2.5) of distinct expert words. Those six blocks were run again with 48 routings (`final_ab_t1`), and the tables give that run. The two runs agree within 1.0 % on every arm. Reps are ≥ 100 ms, 5 reps per arm, and the arms of a block interleave rep by rep in one lock hold.
- Before a block is timed, each arm passes parity against `metal_reference` in the same process. Dense uses sampled rows, and MoE uses the first token's pairs, with the any-order NAX bound `n = K + 8`. The dense sweep checks all three paths at M = 6 and 48. The second pass checks P2 and the dispatched path at each M. Each MoE block checks every plan that it times. The worst error / bound is 0.00089. Float32 `gather_rows` is bit-exact in all three families.
- **Timing method: calls per `mx.eval` changes the result.** The probe and the sweeps use `time_arms` of the base commit: one `mx.eval` per pass over the copies. The final passes and the bench ran with a `time_arms` that ran one `mx.eval` per rep, which is not on the branch. The variable is how many calls one eval holds, and the base `time_arms` shows it too. LFM2.5 BF16 T = 64 NAX reads 2.80 ms at 4 routings per eval, 4.73 ms at 8 (the sweep) and 5.70 ms at one eval per rep. Decode reads 6.51, 8.29 and 8.18 ms. So more calls per eval slow NAX more than decode, and P1 (which allocates a chunk per call) more than P2. Each change on the branch wins in both regimes (for the units timed both ways). The candidates that did not (BF16 `ME_STAR` 4, E2M1 `P1_M_MIN` 24, and E4M3 `ME_STAR` 2 against HEAD's own `s 2, g 4` decode) were dropped before the final PR commits.
  - The dense sweep wraps the copies of a unit with fewer than 48 (`in_proj_qkv`, `lfm_w1`) into one call of 48. The tables divide those by 48, but the JSON keeps them per 48 calls.
  - The routed sweep issues ≥ 8 calls of ≥ 1.3 ms per eval.
- `before` arms force the base commit's choice through an explicit path or `RoutedPlan` (`before.json`: `P1_M_MIN 64`, `ME_STAR 3`, gate/up rows 32/16/16 at `s 4, g 2`). `after` arms call the dispatch of the code under test.

## #2648: the large-buffer launch floor

### The probes

**Calls per `mx.eval`** (`final2_wait`, one hold, four children ABAB without and with `mx.set_wired_limit`; µs per call, range of the four runs):

| Arm | 1 call per eval | 3 per eval | 48 per eval | one eval per ≥ 100 ms rep |
|---|---|---|---|---|
| no-op, one 1 MiB buffer | 172.0–178.1 | 52.5–53.3 | 3.91–3.97 | 1.19–1.22 |
| no-op, three 125 MiB uint32 buffers, cycled | 177.3–179.4 | 53.8–54.5 | 7.82–8.35 | 6.17–6.23 |
| `gather_rows` `lm_head` BF16 B = 1 (3 copies) | 131.9–132.3 | 49.2–49.3 | 11.97–12.06 | 7.68–7.90 |

`mx.set_wired_limit` (the residency set that `mlx-lm` sets) changed no arm by more than 3.5 % (the 1 MiB no-op at 1 call per eval, 172.0 against 178.1 µs). Each eval waits about 130–180 µs for the GPU.

**Buffer size, element type and views** (`floor_2648`, 48 launches per eval, one hold, children ABAB in the default environment and with `MLX_MAX_MB_PER_BUFFER=100000`; µs per launch):

| Arm | default | env 100000 | default | env 100000 |
|---|---|---|---|---|
| no-op, three 1 MiB uint32 buffers, cycled | 3.27 | 3.48 | 3.26 | 3.49 |
| no-op, one 125 MiB uint32 buffer | 3.27 | 3.44 | 3.27 | 3.45 |
| no-op, three 125 MiB uint32 buffers, cycled | **7.73** | 3.44 | **7.71** | 3.45 |
| no-op, three 60 MiB uint32 buffers, cycled | 3.26 | 3.45 | 3.25 | 3.45 |
| no-op, one 125 MiB **uint8** buffer | **13.46** | 3.43 | **13.79** | 3.43 |
| no-op, a 1 MiB view of each of three 125 MiB buffers | 3.26 | 3.45 | 3.23 | 3.44 |
| no-op, three 1 MiB views of one 125 MiB buffer | 3.26 | 3.44 | 3.23 | 3.45 |
| no-op, three 40 MiB uint32 slabs, cycled | 3.27 | 3.43 | 3.24 | 3.45 |
| `gather_rows` `lm_head` BF16, B = 1 | **8.80** | 4.93 | **8.77** | 4.96 |
| Qwen4 BF16 routed, T = 1 | **111.91** | 100.40 | **111.85** | 100.38 |

**The bench's two methods on large calls** (`method_ab` and `method_ab2`, one hold each; µs per call):

| Call | one eval per pass of the copies | one eval per rep |
|---|---|---|
| Qwen4 BF16 T = 512 (NAX) | 18793, 18751 | 22784, 22660 |
| LFM2.5 BF16 T = 64 (NAX) | 2800, 2803, 2796 | 5652, 5693, 5700 |
| LFM2.5 BF16 T = 64 (decode) | 6511 | 8184 |
| Qwen4 E4M3 T = 64 (NAX) | 5372, 5354 | 5600, 5581 |

### What this shows

1. **Most of the "floor" in the 2026-12-06 receipt is the benchmark's eval wait.** That `time_arms` runs one `mx.eval` per pass over the copies, and each eval waits 130–180 µs. `lm_head` has 3 copies, so a third of the wait read as a 42–46 µs `gather_rows` and no-op floor (49.2 µs here at 3 per eval). Pipelined, `gather_rows` B = 1 costs 7.7–12 µs. No kernel changed for this. It is a measurement correction, not a speedup. The brief's premise, that the floor was 19 % of Qwen4 T = 1 and 100 % of B = 1 `gather_rows`, came from this effect.
2. **The bench is not fixed on this branch.** One `mx.eval` per rep removes the wait from small calls, but it makes large routed calls up to 2.0× slower (LFM2.5 T = 64 NAX: 5.7 ms against 2.8 ms; the 2026-12-06 receipt read 2.84 ms). The cause was not found. A commit with that method was dropped from the branch before the push. A method that is right for both small and large calls is still open.
3. **MLX 0.32.5 counts elements, not bytes.** Here is the evidence:
   - One 125 MiB buffer of uint32 (32.8 M elements) never makes MLX commit. One of uint8 (131 M elements) makes it commit after each launch.
   - Three 60 MiB uint32 buffers (47 M elements together) do not make it commit. Two 125 MiB ones (66 M) do.

   So MLX commits the command buffer when the elements of the distinct inputs bound since the last commit pass a limit between 47 M and 66 M. That fits the 50 of `max_mb_per_buffer` that the earlier receipt read for this GPU, counted in elements. (`mlx/backend/metal/device.h` holds the counter `buffer_sizes_`; the unit comes from these arms, not from the source.) Each commit adds 9–10 µs: (7.73 − 3.27) × 2 for a commit every second launch, and 13.46 − 3.27 for one every launch.
4. **A view counts only its own elements.** A 1 MiB view of a 125 MiB buffer does not make MLX commit, and a slab under the limit does not either. But a kernel must bind all the words that it can read. Routed and `gather_rows` ids stay on the device (no host sync), so the kernel cannot know a smaller range before it runs. To bind a small view and read past it would hide memory from MLX's accounting. That is not a fix, and the code does not use it.
5. **The only lever is the environment.** `MLX_MAX_MB_PER_BUFFER=100000` removes the commits. It makes Qwen4 BF16 T = 1 10.3 % faster (111.9 → 100.4 µs), and `gather_rows` B = 1 takes 4.9 µs, not 8.8 µs. It costs 0.2 µs per no-op launch. MLX 0.32.5 has no API that sets this value: `dir(mx)` and `dir(mx.metal)` show `get_array_buffer_size` and the cache, memory and wired limits, and nothing else that matches. The brief excludes environment hacks, so library code does not set it. Stock MLX binds its 4-bit weights as uint32 words too, so it probably pays the same commits. That was not measured.

## #2647: dense dispatch crossovers

### The sweep (`d4ee6e60f`; µs per call, median; the fastest path at each M)

| Unit | Family | M 1 | M 4 | M 6 | M 8 | M 12 | M 16 | M 24 | M 32 | M 48 | M 64 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `o_proj` 2048×2048 | BF16 | GEMV 18 | GEMV 29 | P2 61 | P2 64 | P1 77 | P1 78 | P1 78 | P1 78 | P1 83 | P1 82 |
| | E4M3 | GEMV 18 | GEMV 26 | P2 39 | P2 39 | P2 47 | P2 55 | P1 64 | P1 66 | P1 70 | P1 68 |
| | E2M1 | GEMV 18 | GEMV 28 | GEMV 51 | P2 53 | P2 63 | P2 72 | P1 81 | P1 79 | P1 85 | P1 84 |
| `in_proj_qkv` 8192×2048 | BF16 | GEMV 64 | GEMV 108 | GEMV 213 | GEMV 249 | P1 304 | P1 304 | P1 305 | P1 310 | P1 316 | P1 322 |
| | E4M3 | GEMV 65 | GEMV 93 | GEMV 181 | P1 188 | P1 190 | P1 190 | P1 192 | P1 190 | P1 244 | P1 242 |
| | E2M1 | GEMV 67 | GEMV 106 | GEMV 200 | GEMV 203 | GEMV 301 | P1 305 | P1 306 | P1 310 | P1 316 | P1 321 |
| `lfm_w1` 7168×2048 | BF16 | GEMV 57 | GEMV 92 | GEMV 181 | GEMV 208 | P1 274 | P1 275 | P1 276 | P1 276 | P1 285 | P1 286 |
| | E4M3 | GEMV 57 | GEMV 80 | GEMV 155 | P2 162 | P1 179 | P1 178 | P1 180 | P1 179 | P1 217 | P1 220 |
| | E2M1 | GEMV 60 | GEMV 94 | GEMV 176 | GEMV 180 | GEMV 266 | P1 274 | P1 276 | P1 274 | P1 284 | P1 288 |

P2 time / P1 time (above 1: P1 is faster):

| Unit | Family | M 6 | M 8 | M 12 | M 16 | M 24 | M 32 | M 48 | M 64 |
|---|---|---|---|---|---|---|---|---|---|
| `o_proj` | BF16 | 0.80 | 0.84 | 1.02 | 1.21 | 1.90 | 2.11 | 3.11 | 3.44 |
| | E4M3 | 0.61 | 0.61 | 0.74 | 0.86 | 1.47 | 1.68 | 2.63 | 3.13 |
| | E2M1 | 0.67 | 0.66 | 0.80 | 0.89 | 1.41 | 1.65 | 2.37 | 2.73 |
| `in_proj_qkv` | BF16 | 1.09 | 1.14 | 1.45 | 1.67 | 2.59 | 2.77 | 3.99 | 4.14 |
| | E4M3 | 1.02 | 1.01 | 1.27 | 1.53 | 2.58 | 3.11 | 3.89 | 4.35 |
| | E2M1 | 0.91 | 0.85 | 1.05 | 1.23 | 1.85 | 2.10 | 2.97 | 3.19 |
| `lfm_w1` | BF16 | 1.00 | 1.03 | 1.38 | 1.64 | 2.58 | 2.92 | 4.14 | 4.35 |
| | E4M3 | 0.91 | 0.91 | 1.21 | 1.49 | 2.63 | 3.04 | 4.07 | 4.51 |
| | E2M1 | 0.93 | 0.91 | 1.10 | 1.29 | 1.94 | 2.24 | 3.16 | 3.42 |

The medians and the minimums give the same winner in every cell (`eval_us_min` in the receipt).

### Three more units (`final2_ab`, `6d55e3681`; µs per call, median; before / after)

| Unit | Family | M 12 | M 24 | M 32 |
|---|---|---|---|---|
| `kv_proj` 512×2048 | BF16 | P2 24.2 / P1 24.4 (0.99×) | P2 50.3 / P1 25.4 (1.98×) | P2 56.7 / P1 23.9 (2.37×) |
| | E4M3 | P2 13.6 / P2 14.8 (same kernel) | P2 32.2 / P1 18.8 (1.71×) | P2 38.4 / P1 17.6 (2.19×) |
| | E2M1 | P2 19.9 / P2 20.3 (same kernel) | P2 41.3 / P1 35.2 (1.17×) | P2 47.2 / P1 33.3 (1.42×) |
| `lfm_w2` 2048×7168 | BF16 | **P2 250.8 / P1 268.9 (0.93×)** | P2 451.1 / P1 274.6 (1.64×) | P2 528.5 / P1 279.2 (1.89×) |
| | E4M3 | P2 152.7 / P2 151.5 (same kernel) | P2 279.5 / P1 247.3 (1.13×) | P2 337.6 / P1 240.7 (1.40×) |
| | E2M1 | P2 188.4 / P2 185.3 (same kernel) | P2 340.4 / P1 275.7 (1.23×) | P2 395.2 / P1 274.6 (1.44×) |
| `lm_head` 128000×2048 | BF16 | P2 6818 / P1 4772 (1.43×) | P2 12284 / P1 4809 (2.55×) | P2 14107 / P1 4843 (2.91×) |
| | E4M3 | P2 3827 / P2 3749 (same kernel) | P2 8031 / P1 3759 (2.14×) | P2 9020 / P1 3844 (2.35×) |
| | E2M1 | P2 5281 / P2 5293 (same kernel) | P2 9106 / P1 4748 (1.92×) | P2 11044 / P1 4782 (2.31×) |

### Decision

- **P2 stays.** On `o_proj` it beats both other paths at M = 6–16 for E4M3 (by up to 1.6× at M = 8), at M = 6–8 for BF16, and at M = 8–16 for E2M1. On `lfm_w2` BF16 it beats P1 at M = 12 by 7 %. P2 is not dominated, so it is not deleted.
- **`P1_M_MIN` moves from 64 to BF16 24, E4M3 24, E2M1 32.** P1 is almost flat in M, and P2 grows with M, so the order holds between the measured points.
  - The sprint initially tested BF16 at 12 from the sweep's three `K = 2048` units; the second pass showed P1 7.2 % slower at M = 12 on `lfm_w2` BF16, so BF16 moved to 24.
  - At one eval per pass over all copies (`method_ab4`, `kv_proj`), E2M1 at M = 24 lost 3.6 % on P1, so E2M1 moved to 32 (`f663253d9`). BF16 and E4M3 win at 24 in both regimes on every unit measured both ways.
- **`GEMV_M_MAX` stays 4.** On `o_proj`, P2 beats the GEMV at M = 6 for BF16 and E4M3.

### One eval per pass over the copies (`method_ab3`, `method_ab4`, `0256f1d54`; µs per call, median; P2 / P1)

| Unit | Family | M 24 | M 32 | M 48 |
|---|---|---|---|---|
| `kv_proj` 512×2048 (549 / 549 / 310 copies per eval) | BF16 | 55.3 / 33.8 (1.64×) | 61.2 / 31.9 (1.92×) | 97.3 / 37.5 (2.59×) |
| | E4M3 | 37.3 / 26.4 (1.41×) | 42.8 / 25.5 (1.68×) | 70.0 / 30.7 (2.28×) |
| | E2M1 | **43.8 / 45.4 (0.96×)** | 48.6 / 43.1 (1.13×) | 72.9 / 49.0 (1.49×) |
| `lfm_w2` 2048×7168 (41 copies per eval) | E4M3 | 383.0 / 274.6 (1.39×) | | |

`method_ab4` also timed 48 calls per eval. Those calls cycle only the first 48 copies (24 MiB, below the 288 MiB rule), so they read from cache, and they are in the JSON but not used.

### Final A/B on the sweep's units (`final_ab`, `6d55e3681`; µs per call, median)

At `6d55e3681`, BF16 used `P1_M_MIN = 12`, so its M = 12 and 16 cells moved to P1. At the HEAD, those cells serve P2, as at the base. M = 32 is the same at both.

| Unit | Family | M 1 (control) | M 12 | M 16 | M 32 |
|---|---|---|---|---|---|
| `o_proj` | BF16 | 17.1 / 16.4 | P2 88.0 / P1 77.1 | P2 105.1 / P1 77.5 | P2 191.7 → P1 77.6 (**2.47×**) |
| | E4M3 | 17.0 / 17.1 | P2 49.0 / 48.4 | P2 59.0 / 58.6 | P2 122.5 → P1 65.0 (**1.88×**) |
| | E2M1 | 17.7 / 17.7 | P2 70.6 / 70.8 | P2 82.1 / 84.7 | P2 154.0 → P1 77.6 (**1.98×**) |
| `in_proj_qkv` | BF16 | 59.1 / 59.2 | P2 412.7 / P1 303.0 | P2 500.5 / P1 303.8 | P2 878.7 → P1 311.3 (**2.82×**) |
| | E4M3 | 59.7 / 59.8 | P2 229.5 / 230.6 | P2 281.8 / 281.6 | P2 568.1 → P1 179.2 (**3.17×**) |
| | E2M1 | 62.1 / 62.2 | P2 327.9 / 327.4 | P2 382.5 / 383.6 | P2 668.3 → P1 308.0 (**2.17×**) |
| `lfm_w1` | BF16 | 51.9 / 52.0 | P2 355.7 / P1 275.3 | P2 422.3 / P1 275.7 | P2 768.6 → P1 276.9 (**2.78×**) |
| | E4M3 | 52.5 / 52.6 | P2 203.0 / 202.5 | P2 245.9 / 253.2 | P2 510.2 → P1 162.4 (**3.14×**) |
| | E2M1 | 54.7 / 54.8 | P2 287.6 / 285.5 | P2 337.6 / 335.4 | P2 576.3 → P1 273.7 (**2.11×**) |

Cells with the same path in both arms run the same kernel. They show the spread between two arms of one kernel in one hold: up to 3 % here, and 8.5 % on the 13.6 µs `kv_proj` E4M3 cell above. This table and the one above were timed with one eval per rep. P1 allocates a chunk of up to 64 MiB per call, and that method holds every call of a rep in one eval, so if it penalizes a path, it is more likely P1. The sweep, timed with one eval per pass, gives the same direction at every changed M.

## #2647: routed decode/NAX crossover

### The sweep (`d4ee6e60f`; ms per call, median; decode / NAX)

| Model | Family | M_e 1 | M_e 2 | M_e 3 | M_e 4 | M_e 6 | M_e 8 |
|---|---|---|---|---|---|---|---|
| Qwen4 (E 256, k 8, I 512) | BF16 | T 32: 3.00 / 6.80 | T 64: 5.17 / 10.36 | T 96: **8.87 / 11.39** | T 128: 11.10 / 12.01 | T 192: 15.63 / 12.53 | T 256: 19.92 / 13.03 |
| | E4M3 | T 32: 3.40 / 3.74 | T 64: **7.44 / 5.59** | T 96: 25.65 / 6.16 | T 128: 32.73 / 6.55 | T 192: 47.54 / 6.74 | T 256: 61.35 / 6.91 |
| | E2M1 | T 32: 3.63 / 4.91 | T 64: 6.92 / 7.52 | T 96: 11.13 / 8.24 | T 128: 13.16 / 8.71 | T 192: 18.65 / 8.89 | T 256: 23.47 / 9.17 |
| LFM2.5 (E 32, k 4, I 1792) | BF16 | T 8: 1.33 / 2.88 | T 16: 2.26 / 3.62 | T 24: **3.55 / 4.11** | T 32: 4.41 / 4.34 | T 48: 6.24 / 4.62 | T 64: 8.29 / 4.73 |
| | E4M3 | T 8: 1.48 / 1.88 | T 16: **3.10 / 2.33** | T 24: 8.59 / 2.61 | T 32: 11.04 / 2.77 | T 48: 16.53 / 2.90 | T 64: 21.71 / 3.06 |
| | E2M1 | T 8: 1.60 / 2.37 | T 16: 3.07 / 2.99 | T 24: 4.35 / 3.30 | T 32: 5.36 / 3.49 | T 48: 7.45 / 3.65 | T 64: 9.54 / 3.78 |

From this sweep, the sprint first tested `ME_STAR` per family (BF16 4, E4M3 2, E2M1 3; was 3 for all). **On the rebased HEAD, all three families keep `ME_STAR = 3`** (tables below).
- BF16 at M_e = 4: LFM2.5's NAX wins by 1.7 % and Qwen4's decode by 8 %.
- E2M1 at M_e = 2: Qwen4's decode wins by 8 % and LFM2.5's NAX by 3 %, so E2M1 keeps 3.
- E4M3 at M_e = 2: NAX beat the base `s 4, g 2` decode across the band, **but once E4M3 gate/up moves to `s 2, g 4` (#2649), the new decode cuts every M_e = 2 cell by 10.4–15.0 % and beats NAX at both band bottoms by 6.9–17.7 % across 4 and 8 routings per eval** (`e4m3_me2_ab` below), while NAX still wins the band tops (12.2–15.2 %). Because integer `M_e = ceil(T k / E)` cannot split the band without regressing the bottoms against HEAD's own `s 2, g 4` decode, E4M3 also keeps `ME_STAR = 3`.
- `NAX_TM_SMALL_MAX` was not swept and does not change.

The sweep timed each M_e band only at its highest T. NAX grows more slowly with T than decode, so that T is NAX's best case. The band bottoms were timed too:

### Final A/B against the base `s 4, g 2` decode (µs per call, median)

| Model | Family | T (M_e) | Before (`s 4, g 2` / NAX) | Candidate | Speedup | Run |
|---|---|---|---|---|---|---|
| Qwen4 | BF16 | 96 (3, top) | NAX tm 16: 12293.6 | decode mt 4: 9006.8 | **1.365×** | `final_ab` |
| | BF16 | 65 (3, bottom) | NAX: 11217.7 | decode: 6816.8 | **1.646×** | `final2_ab` |
| | E4M3 | 64 (2, top) | decode mt 2 (`s 4, g 2`): 7082.6 | NAX tm 16: 5627.1 | **1.259×** | `final_ab` |
| | E4M3 | 33 (2, bottom) | decode (`s 4, g 2`): 4042.9 | NAX: 3923.0 | **1.031×** | `final2_ab` |
| LFM2.5 | BF16 | 24 (3, top) | NAX tm 16: 5005.1 | decode mt 4: 3711.6 | **1.348×** | `final_ab` |
| | BF16 | 17 (3, bottom) | NAX: 3454.2 | decode: 2810.4 | **1.229×** | `final2_ab` |
| | E4M3 | 16 (2, top) | decode mt 2 (`s 4, g 2`): 3083.1 | NAX tm 16: 2239.4 | **1.377×** | `final_ab` |
| | E4M3 | 9 (2, bottom) | decode (`s 4, g 2`): 1889.5 | NAX: 1686.8 | **1.120×** | `final2_ab` |

Neither `ME_STAR` move is on the HEAD:
- **BF16 at M_e = 3:** with 4 routings per eval (`method_ab3`, one eval per pass; µs, decode / NAX), BF16 changes its winner on LFM2.5:

| Call | 4 routings per eval | 8 routings per eval |
|---|---|---|
| Qwen4 BF16 T = 65 | 6816.8 / 11217.7 (from `final2_ab`, one eval per rep) | |
| Qwen4 BF16 T = 96 | **8489.7 / 9454.0** | 8891.1 / 11302.0 |
| LFM2.5 BF16 T = 17 | **2501.4 / 2262.3: NAX wins** | 2914.5 / 3748.1 |
| LFM2.5 BF16 T = 24 | **3070.6 / 2456.8: NAX wins** | 3571.2 / 4174.1 |

- **E4M3 at M_e = 2 against HEAD's own `s 2, g 4` decode** (`e4m3_me2_ab`, one lock hold, AC Power, 100.0 % idle, parity max rel ≤ 1e-6; µs per call, median):

| Model | T (M_e = 2) | Calls / eval | Base decode `s 4, g 2` | HEAD decode `s 2, g 4` | NAX `tm 16` | `s 2, g 4` vs base | Winner (`s 2, g 4` vs NAX, slower / faster) |
|---|---|---|---|---|---|---|---|
| Qwen4 | 33 (bottom) | 4 | 4171.3 | **3636.4** | 3887.2 | −12.8 % | **decode `s 2, g 4` (1.069×)** |
| | 33 (bottom) | 8 | 4118.5 | **3569.8** | 3940.1 | −13.3 % | **decode `s 2, g 4` (1.104×)** |
| | 64 (top) | 4 | 6974.5 | 6084.5 | **5280.9** | −12.8 % | NAX (1.152×) |
| | 64 (top) | 8 | 7368.2 | 6357.9 | **5537.3** | −13.7 % | NAX (1.148×) |
| LFM2.5 | 9 (bottom) | 4 | 1675.1 | **1501.7** | 1630.3 | −10.4 % | **decode `s 2, g 4` (1.086×)** |
| | 9 (bottom) | 8 | 1816.9 | **1551.6** | 1826.3 | −14.6 % | **decode `s 2, g 4` (1.177×)** |
| | 16 (top) | 4 | 2628.3 | 2351.5 | **2061.2** | −10.5 % | NAX (1.141×) |
| | 16 (top) | 8 | 3141.2 | 2670.7 | **2380.3** | −15.0 % | NAX (1.122×) |

Against the old `s 4, g 2` decode (also in `method_ab2` at 4 routings per eval: 4176.9 → 3979.9 µs on Qwen4 T = 33, 1668.8 → 1627.2 µs on LFM2.5 T = 9), NAX looked faster everywhere in M_e = 2. Against HEAD's own `s 2, g 4` decode, NAX regresses both band bottoms by 6.9–17.7 % in both regimes, so `ME_STAR` stays 3 and E4M3 takes the uniform 10.4–15.0 % win from `s 2, g 4`. A fractional `T k / E` crossover (around 1.5) is left open under #2647.

## #2649: routed T = 1 schedule

### The sweep (`d4ee6e60f`; T = 1; change against the base schedule, median)

The base is gate/up rows 32 (BF16) or 16 (E4M3, E2M1) at `s 4, g 2`, and down rb 32 (16 for E2M1) at `s 1, g 4`. "gu" arms change only gate/up, and "dn" arms change only down.

| Arm | Qwen4 BF16 | Qwen4 E4M3 | Qwen4 E2M1 | LFM2.5 BF16 | LFM2.5 E4M3 | LFM2.5 E2M1 |
|---|---|---|---|---|---|---|
| base (µs) | 112.6 | 111.1 | 116.8 | 176.4 | 211.3 | 214.4 |
| gu rows 16, s 4 g 2 | +6.3 % | base | base | +25.4 % | base | base |
| gu rows 16, s 2 g 4 | +4.9 % | **+0.5 %** | +4.9 % | +12.1 % | **−12.7 %** | −8.7 % |
| gu rows 16, s 2 g 2 | +8.2 % | +2.1 % | +8.6 % | +16.9 % | −8.6 % | −0.8 % |
| gu rows 16, s 1 g 4 | +5.6 % | +3.6 % | +8.3 % | +22.7 % | −10.2 % | −8.6 % |
| gu rows 32, s 4 g 2 | base | +21.8 % | +38.6 % | base | +0.3 % | +12.1 % |
| gu rows 32, s 2 g 4 | +0.4 % | +19.7 % | +35.4 % | +5.0 % | +9.6 % | +21.6 % |
| gu rows 32, s 2 g 2 | +1.8 % | +25.4 % | +43.0 % | +5.4 % | +4.4 % | +18.1 % |
| gu rows 32, s 1 g 4 | +11.2 % | +16.4 % | +39.8 % | +13.2 % | +22.7 % | +28.5 % |
| dn s 4 g 2 | +0.6 % | +0.5 % | +3.5 % | −1.0 % | −1.3 % | −0.5 % |
| dn s 2 g 4 | +0.2 % | +0.0 % | +0.7 % | −0.2 % | +0.3 % | +0.1 % |
| dn s 2 g 2 | +0.2 % | +1.0 % | +1.4 % | −0.1 % | +1.1 % | +0.5 % |

The promotion rule: an arm must make one model faster and the other no more than 2 % slower. Only **E4M3 gate/up `s 2, g 4`** passes (LFM2.5 −12.7 %, Qwen4 +0.5 %).
- E2M1 at `s 2, g 4` is 8.7 % faster on LFM2.5 but 4.9 % slower on Qwen4, so E2M1 keeps `s 4, g 2`.
- Rows 32 helps no E4M3 or E2M1 case.
- No down split gains more than 1.3 %.

The best `(s, g)` does not follow from `I` or from the threadgroup count. For example, LFM2.5 E4M3 at rows 16, `s 2, g 4` and at rows 32, `s 4, g 2` both launch 112 threadgroups, but they run 184 and 212 µs. So the rule is a per-family table, `GATE_UP = {family: (rows, s, g)}`.

### Final A/B (µs per call, median; min in brackets)

T = 1 rows come from `final_ab_t1` (48 routings). T = 8 and 32 rows come from `final_ab`.

| Model | Family | T | Before | After | Change | GPU W (after) |
|---|---|---|---|---|---|---|
| LFM2.5 | E4M3 | 1 | 212.0 (211.4) | **183.0** (182.7) | **−13.7 %** | 24.5 |
| | E4M3 | 8 (M_e 1) | 1513.7 (1508.9) | **1415.9** (1412.5) | **−6.5 %** | 27.3 |
| Qwen4 | E4M3 | 1 | 108.3 (108.2) | 107.6 (107.4) | −0.6 % | 21.4 |
| | E4M3 | 32 (M_e 1) | 3371.1 (3352.4) | **3164.4** (3139.3) | **−6.1 %** | 28.2 |
| Controls, same plan: | | | | | | |
| Qwen4 | BF16 | 1 | 108.3 (108.3) | 108.4 (108.3) | +0.1 % | 24.1 |
| Qwen4 | E2M1 | 1 | 113.5 (113.5) | 113.7 (113.6) | +0.1 % | 31.3 |
| LFM2.5 | BF16 | 1 | 172.7 (172.4) | 173.1 (172.5) | +0.3 % | 28.3 |
| LFM2.5 | E2M1 | 1 | 213.5 (213.2) | 212.9 (212.7) | −0.3 % | 32.5 |

In the sweep, Qwen4 E4M3 at `s 2, g 4` was 0.5 % slower. In this run it is 0.6 % faster. Both are within the spread of the same-plan controls. LFM2.5 E4M3 T = 1 was 0.2312 ms in the 2026-12-06 receipt and 0.2028 ms in Sprint 1, both from other sessions. In this session it is 0.1830 ms.

## Regression controls, GPU power and GB/J (`bench_final`: `tools/metal_bench.py --only dense,gather,moe` on `6d55e3681`)

| Unit | Family q256 | µs | GB/s | GPU W | GB/J |
|---|---|---|---|---|---|
| `o_proj` M = 1 | BF16 1024 / E4M3 1024 / E2M1 896 | 17.0 / 15.9 / 17.7 | 125.3 / 133.9 / 112.4 | 20.7 / 18.2 / 24.2 | 6.06 / 7.34 / 4.64 |
| `in_proj_qkv` M = 1 | same | 59.1 / 59.7 / 62.3 | 142.9 / 141.4 / 126.6 | 27.5 / 23.9 / 32.6 | 5.20 / 5.91 / 3.88 |
| `lm_head` M = 1 | same | 905.9 / 910.1 / 968.9 | 145.3 / 144.6 / 126.8 | 32.0 / 27.9 / 35.6 | 4.54 / 5.18 / 3.57 |
| Qwen4 MoE T = 1 | same | 108.4 / 107.3 / 113.8 | 121.1 / 122.3 / 107.5 | 24.9 / 22.0 / 31.7 | 4.87 / 5.57 / 3.39 |
| LFM2.5 MoE T = 1 | same | 173.1 / 182.9 / 212.9 | 129.3 / 122.4 / 98.3 | 28.5 / 24.5 / 31.7 | 4.54 / 5.00 / 3.10 |

`gather_rows` `lm_head` B = 1: 8.12 / 7.85 / 8.18 µs, against a no-op with the same bindings at 7.45 / 7.52 / 7.90 µs. B = 64: 32.7 / 32.7 / 35.2 µs.

This run used one eval per rep. Its M = 1 and T = 1 numbers are small calls, which that method reads without the eval wait. Its routed T ≥ 64 numbers are in the JSON but are not used here, because that method inflates them (#2648 above). No commit on this branch changes the dense M = 1, `lm_head` M = 1, `gather_rows` or BF16/E2M1 T = 1 paths.

## Parity, compiler audit and Rule 8

- `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer PYTHONPATH=src:tests python -m pytest tests/test_metal_kernels.py -q -s --surface-json ...` on a `git archive` of `ec1c2bb98` (exact code HEAD; this page's commit changes only `docs/`), under the GPU lock, gave **295 passed in 35.28 s** (exit 0; recorded in `pytest["ec1c2bb98"]` of the JSON receipt). Earlier sprint runs on `21a889bcb`, `1969e8b76` and `6d55e3681` gave 295, 277 and 259 passed.
- `test_every_emitted_kernel_compiles_without_a_warning` on `ec1c2bb98`: **`metal audit: 162 kernels, 0 with an error or warning`** (`xcrun -sdk macosx metal -std=metal4.1 -Wall -Wextra`). The roster of the base commit built 143. The new kernels cover the E4M3 gate/up schedule at `s 2, g 4` (at `mt = 1, 2, 4`) and a `K % 32 != 0` routed stack (both `lockstep` and `not_lockstep`) at `mt = 4` across all three families.
- Population block (`ec1c2bb98`): `tessera surface: NO CUDA -- torch 2.15.0 reports no CUDA device`, `0 test(s) skipped, 0 module(s) not collected`, `0 test(s) allocated on the device`. The device is the Apple M5 Pro GPU through MLX. The CUDA-gated surface was not run and is not claimed. `source_identity.verification` is `unknown` because the archive is not a git checkout. Its commit SHA and the source sha256 bind it.
- **Rule 8.** The dense dispatch test derives the expected path, and the boundary values `P1_M_MIN - 1` and `P1_M_MIN`, from `P1_M_MIN`. So it pins the rule, not the values. The test file of `ec1c2bb98`, run against the base `metal_ops.py`, fails to collect: `tests/test_metal_kernels.py:231: AttributeError: 'int' object has no attribute 'values'`. That RED shows only that `P1_M_MIN` changed from `int` to per-family `dict`. The values are performance facts, and their evidence is the in-hold A/B above. The E4M3 schedule adds no new invariant: the parity suite runs it (E4M3 routed at T = 1, 4, 8 and `non_kt`), and the audit compiles all three `mt` values (`1, 2, 4`).

## What did not improve, and what stays open

- **#2648 stays open. No code for it landed.** The 5–8× `gather_rows` gain in the brief does not exist: the kernel was never 42 µs.
  - The floor in the 2026-12-06 receipt is mostly the bench's eval wait over 3 copies. The rest is the MLX 0.32.5 command-buffer commit, at 9–10 µs per commit, which only `MLX_MAX_MB_PER_BUFFER` or an MLX change removes. That is −10.3 % on Qwen4 BF16 T = 1.
  - A bench method that is right for both small and large calls is still needed. Calls per `mx.eval` change NAX and P1 times by up to 2×, and the regime that matches `mlx-lm` serving was not measured.
  - The upstream MLX report was not filed. A message to another project is not this branch's decision.
- **#2647: the swept scope is done, but the dispatch leaves time unused on some shapes and inside `M_e = 2`.**
  - On the 7168- and 8192-row units, the GEMV beats P2 at M = 6–8 (BF16 by 26–35 %) and up to M = 12 (E2M1).
  - P1 beats P2 at M = 12–16 on `in_proj_qkv`, `lfm_w1` and `lm_head` (BF16 1.38–1.67×, one eval per rep).
  - BF16 decode beats NAX at M_e = 3 at 8 routings per eval, and loses on LFM2.5 at 4.
  - E4M3 `s 2, g 4` decode beats NAX at the bottom of M_e = 2 (Qwen4 T = 33 by 6.9–10.4 %, LFM2.5 T = 9 by 8.6–17.7 %) while NAX beats it at the top (Qwen4 T = 64 by 14.8–15.2 %, LFM2.5 T = 16 by 12.2–14.1 %); capturing the top without regressing the bottom needs a fractional `T k / E` crossover rather than integer `M_e = ceil(T k / E)`.
  - On `o_proj` and `lfm_w2`, P2 wins the dense M = 6–12 cells. A dispatch that reads only M cannot take both, so `GEMV_M_MAX` stays 4 and `P1_M_MIN` stays 24 (32 for E2M1). A rule that reads the unit's shape would need more units to derive.
  - `NAX_TM_SMALL_MAX` was not swept.
  - Keep `#2647` open for the dense shape rule, the fractional `T k / E` routed crossover, and the BF16 M_e = 3 regime question.
- **#2649: the E4M3 part is done, and E2M1 stays open.**
  - LFM2.5 E2M1 T = 1 can be 8.7 % faster at gate/up `s 2, g 4`, but Qwen4 E2M1 is then 4.9 % slower. A table by family cannot take that gain.
  - LFM2.5 E2M1 T = 1 is 212 µs. The prototype read 209 µs, in another session.
  - The E4M3 part is done.
- **Not measured:**
  - served KL;
  - real encoded units (all planes are synthetic);
  - the E4M3 gate/up at `s 2, g 4` on a `K % 32 != 0` stack at mt 2 and 4 (the parity suite and the audit run it, but no timing does);
  - `bfloat16` and `float32` activation timing;
  - dependent-chain latency;
  - why one eval per rep slows large routed calls.
