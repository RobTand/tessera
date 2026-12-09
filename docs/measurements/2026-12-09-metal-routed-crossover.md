# M5 Pro routed crossover and E2M1 T = 1 schedule (tessera#2647, #2649)

Branch `tessera-2647-e4m3-crossover`. The sweep ran at master `a526b9508`, and
the final A/B and the tests ran at `224cbe319`. The raw records are in
`2026-12-09-metal-routed-crossover.json`.

Host: `roberts.macbook.pro.lan`, Apple M5 Pro, macOS 27.2.1, MLX 0.32.5. Each
timed block ran inside `metal_bench.gpu_block`: the shared GPU lock, AC power
and at least 90 % GPU idle residency before the block (every block read 100 %).
Both arms of a block share layers and routings, and they interleave rep by rep
(at least 100 ms a rep, 5 reps). Every block ran at 4 calls per `mx.eval` (g4)
and at all calls per `mx.eval` (g8, g32 or g48), in both arm orders. The layers
are synthetic, built with `tests/_metal_synth.synth_routed` at the
`metal_bench` rungs, and each model's layers cycle at least 288 MiB.

**Environment shim (tessera#2780, not merged at these commits).** Every Mac run
put `~/tessera-mac/repos/tessera-2695/shim/sitecustomize.py` (sha256
`8ea40626...`) first on `PYTHONPATH`. It defines an `os.memfd_create` that is
never called. The source trees are the commits, byte for byte. The open fix
for tessera#2780 removes the need for it.

Probe: `sched.py` (sha256 `230fa3de...` for the sweep, `16777664...` with
the `final` experiment added).

## #2647: decode vs NAX at fractional T k / E (`cross`, `a526b9508`)

The decode arm is the dispatch's own decode plan (gate/up `GATE_UP`, down
`s 1, g 4`). The NAX arm uses tm 16 (tm 32 above M_e 16). The table gives NAX
against decode, median, as orders a,b / b,a.

| Family | Model | T k / E | g4 | all per eval |
|---|---|---|---|---|
| E4M3 | Qwen4 | 1.031 | −2.7 / −0.1 % | +1.4 / +3.4 % |
| | | 1.25 | −6.2 / −3.5 % | −2.6 / −0.6 % |
| | | 1.5 | −11.9 / −8.2 % | −5.7 / −6.4 % |
| | | 1.75 | −16.6 / −19.1 % | −14.4 / −13.1 % |
| | | 2.0 | −20.8 / −19.1 % | −13.2 / −16.1 % |
| E4M3 | LFM2.5 | 1.125 | +8.2 / +8.4 % | +14.2 / +15.0 % |
| | | 1.25 | +3.0 / +3.1 % | +10.0 / +10.0 % |
| | | 1.5 | +0.0 / +0.3 % | +7.0 / +8.2 % |
| | | 1.75 | −10.1 / −9.6 % | −5.7 / −5.1 % |
| | | 2.0 | −16.0 / −15.8 % | −11.6 / −10.5 % |
| E2M1 | Qwen4 | 1.5 | −1.1 / −1.0 % | +1.5 / +2.5 % |
| | | 1.75 | −2.3 / −2.6 % | −3.1 / −2.6 % |
| | | 2.0 | −6.9 / −10.0 % | −6.7 / −5.7 % |
| E2M1 | LFM2.5 | 1.5 | −0.6 / −0.3 % | +23.3 / +23.7 % |
| | | 1.75 | −10.4 / −10.2 % | +10.0 / +10.2 % |
| | | 2.0 | −16.1 / −16.2 % | +3.3 / +4.9 % |
| BF16 | Qwen4 | 1.03–2.0 | +0.9 to +35.3 % | +7.3 to +31.2 % |
| BF16 | LFM2.5 | 1.125–2.0 | +2.5 to +30.9 % | +63.4 to +107.2 % |
| BF16 | LFM2.5 | 2.25–3.0 | −11.6 to −19.0 % | +15.6 to +27.7 % |

The M_e = 3 band (T k / E from 2.25 to 3.0) is in the JSON. There NAX wins
every E4M3 and E2M1 cell (−14 to −55 %) and every Qwen4 BF16 cell. LFM2.5
BF16 splits by calls per eval.

**Decision** (an arm must win in both models and both regimes, and in both
orders):
- **E4M3: NAX above T k / E = 3/2.** NAX wins every cell from 7/4 on both
  models. At 3/2 it loses LFM2.5 (+0 to +8 %).
- **E2M1 keeps 2.** Above 3/2 NAX wins Qwen4 but loses LFM2.5 at all calls per
  eval (+3 to +10 % at 7/4 and 2).
- **BF16 keeps 2.** Decode wins the whole M_e = 2 band. M_e = 3 splits by
  calls per eval, as on 2026-12-07.

The rule is `t * k > NAX_ABOVE[family] * E` (`metal_ops.NAX_ABOVE`). For BF16
and E2M1 that is the integer `M_e >= 3` of before, so their plans do not
change.

## Final A/B at `224cbe319` (`final`): the head's dispatch vs the old plan

E4M3 only. "old" is the integer-M_e decode plan, and "head" is
`routed_plan`. The table gives head against old, median, as orders a,b / b,a.

| Model | T | T k / E | Head path | g4 | all per eval |
|---|---|---|---|---|---|
| Qwen4 | 48 | 1.5 | decode (same plan) | +2.0 / −2.6 % | +0.1 / +0.1 % |
| | 50 | 1.5625 | NAX | −12.7 / −9.0 % | −8.4 / −9.7 % |
| | 52 | 1.625 | NAX | −16.0 / −12.1 % | −12.0 / −12.2 % |
| | 54 | 1.6875 | NAX | −16.6 / −13.5 % | −12.1 / −7.3 % |
| | 56 | 1.75 | NAX | −15.9 / −16.7 % | −12.3 / −12.2 % |
| | 64 | 2.0 | NAX | −19.5 / −18.9 % | −16.8 / −16.5 % |
| LFM2.5 | 12 | 1.5 | decode (same plan) | −0.0 / −0.0 % | −1.3 / +0.8 % |
| | 13 | 1.625 | NAX | −6.6 / −6.7 % | −0.7 / −0.5 % |
| | 14 | 1.75 | NAX | −9.1 / −9.0 % | −4.8 / −5.4 % |
| | 16 | 2.0 | NAX | −15.4 / −15.1 % | −10.5 / −10.4 % |

Every cell that changes path is faster, including the cells inside
(3/2, 7/4) that the sweep did not have. The two controls at 3/2 run the same
plan with the same first-call bits, and they show the noise: ±2.6 %. Qwen4
E4M3 T = 64 drops from 5.60 to 4.51–4.67 ms per layer call.

## #2649: E2M1 T = 1 gate/up `s 2, g 4` vs `s 4, g 2` (`t1`, `a526b9508`)

| Model | g4 | g48 |
|---|---|---|
| Qwen4 | +7.3 / +7.3 % | +7.9 / +8.1 % |
| LFM2.5 | −5.8 / −5.6 % | −7.9 / −7.9 % |

This is still split by model, and Qwen4 now loses more (+7.3 to +8.1 %, against
+4.9 % on 2026-12-07, before the cut last tile of #2695). A per-family table
cannot take it, so E2M1 keeps `s 4, g 2`. A rule that reads the
intermediate size would need more than two shapes to derive. #2649 stays open
for E2M1.

## Tests

| Run | Where | Commit | Result |
|---|---|---|---|
| RED | Mac | `a526b9508` source + the head `test_metal_kernels.py` | `-k routed_swiglu_matches_the_oracle`: 75 failed with `AttributeError: module 'tessera.metal_ops' has no attribute 'NAX_ABOVE'`, 12 passed |
| GREEN | Mac | `224cbe319` | `test_metal_kernels`, `test_metal_planes`, `test_metal_reference`, `test_metal_widened`: 638 passed, 0 skipped, 0 not collected, no CUDA (MLX Metal), population sha256 `867f2643...` |
| CPU | BuildBuddy `67664f4e` (child `93d3d8ce`) | `224cbe319` | `//tests:test_metal_kernels` executed and passed (1 module skip: no MLX on Linux) |

The parity suite runs E4M3 routed NAX at T = 8 (T k / E = 2) against the
oracle, and decode at the new T = 6 (3/2). The compiler roster keeps an
M_e = 2 decode T in every family.

## Not measured

- served KL;
- real encoded units (all planes are synthetic);
- `bfloat16` and `float32` activations;
- the regime that matches `mlx-lm` serving: calls per eval still move NAX times
  (#2648);
- #2648 itself: there is no code here, and the 2026-12-07 finding stands
  (only `MLX_MAX_MB_PER_BUFFER` removes the commits).
