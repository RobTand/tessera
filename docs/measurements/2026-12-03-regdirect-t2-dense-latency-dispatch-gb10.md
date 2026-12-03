# Dense T2 projection latency on GB10

The dense rule changed 88 of 582 dense comparisons across 780 paired GB10 comparisons.
RT1 won all 88 warm and cold pairs. It also won all 88 warm pairs in each launch order.
The median warm speedup was 1.48×. The maximum was 2.94×.

| Projection | Tiles | M | RT1 parts | RT8 warm µs | RT1 warm µs | RT8 rail W | RT1 rail W |
|---|---:|---:|---:|---:|---:|---:|---:|
| Down | 8 | 5 | 6 | 99.60 | 33.82 | 22.85 | 46.66 |
| Gate/up | 8 | 8 | 6 | 113.52 | 40.24 | 22.84 | 46.77 |
| Gate/up | 8 | 16 | 3 | 116.94 | 62.74 | 22.60 | 54.40 |
| Gate/up | 12 | 8 | 4 | 113.47 | 49.38 | 24.03 | 52.30 |
| Down | 16 | 8 | 3 | 99.65 | 56.37 | 28.23 | 55.42 |

Each timing job reserved one whole GB10. Both widths read the same synthetic R3/R4 projection and two-term activations.
CUDA events measured graph replays in alternating order. A 128 MiB read preceded each cold replay.
NVML sampled the GPU rail at 30 Hz. The original study puts rail saturation near 95–100 W.
Across changed cells, RT8 drew 20.24–36.37 W and RT1 drew 46.66–60.20 W.
RT1 improved tokens per joule in 17 pairs and reduced them in 71.
The study measured isolated projection latency. Served throughput and KL require separate measurements.

## Width selection

For one expert, route count determines both item counts. Live occupancy determines each width's grid.
RT1 uses the existing K partition rule. RT8 uses one part.
For each rate segment, the model counts the wire loads and the pipeline refill.
It includes activation loads for each width and both transfers of split-K partials.
Each width's score equals CTA rounds times the largest part's byte count.
Only a strict RT1 win across all legal one-rate and two-segment profiles changes the width.

RT1 measured faster on 55 additional dense cells where the rule kept RT8.
The COO deferred dispatch by per-cell rate.

## Crossover sweep

Flux job `ƒ6DotjahYZM` applied geometry at `4f60b3a51` to the original #2202 crossover sweep.
Each count includes only strict winners where the selected width was in the measured pair.

| RT1/RT8 decode | Prefill rule latency | Dense rule latency | Prefill rule tok/J | Dense rule tok/J |
|---|---:|---:|---:|---:|
| Warm | 69/102 | 89/102 | 86/102 | 80/102 |
| Cold | 57/100 | 77/100 | 95/102 | 75/102 |

Across decode and prefill, the dense rule won 520/573 latency comparisons and 515/576 tok/J comparisons.
The prefill rule from [PR 2306](https://github.com/RobTand/tessera/pull/2306) won 480/573 and 541/576, respectively. [Flux recount](/mnt/shared/flux-jobs/tessera-2202-dense-v2-20261203/b2-recompute/stdout)

## Multi-expert control

Four experts with identical geometry gave opposite warm winners at M=9 for the 32-tile down projection.
With balanced routes, RT8 took 59.89 µs and RT1 took 51.41 µs.
With skewed routes, RT8 took 42.29 µs and RT1 took 51.54 µs.
The multi-expert decode rule keeps RT8 above four routes per expert because geometry cannot distinguish these inputs.

## Reference accuracy

An independent decoder reconstructed the E4M3 weights. FP64 dot products used both dequantized activation terms.
Both widths passed the same operand-dependent FP32 accumulation bound on all 148 cells, including 40 parent split-K controls at M=1–4.
The bound propagates dot-product error through the projection scales, BF16 rounding, and the serving epilogue.
All four replays per arm were finite and matched their original BF16 digest.
The 88 changed cells contain 1,410,048 output words per width.

| Population | Projection | Cells | RT8 max abs | RT1 max abs | RT8 max ULP | RT1 max ULP |
|---|---|---:|---:|---:|---:|---:|
| Changed | Gate/up | 40 | 0.865601 | 0.865601 | 99 | 99 |
| Changed | Down | 48 | 0.946489 | 0.946489 | 28,376 | 87 |
| M=1–4 | Gate/up | 20 | 0.620772 | 0.412685 | 88 | 88 |
| M=1–4 | Down | 20 | 0.498986 | 0.498986 | 9 | 3 |

Absolute error uses the FP64 output before final rounding. Gate/up includes its specified intermediate BF16 rounding.
ULP counts representable BF16 steps to the reference with the FP32 serving epilogue. The distance can grow across zero.
RT1 reduced squared error on 81 changed cells and increased it on seven.
The generic PyTorch BF16 closeness test missed 46 RT1 words and 121 RT8 words on these cells.
Both arms met the accumulation bound used for the M=1–4 controls.

[Paired latency CSV](/mnt/shared/flux-jobs/tessera-2202-dense-m5-8-verify-20261203/latency/cells.csv) · [Per-cell accuracy](/mnt/shared/flux-jobs/tessera-2202-dense-v2-20261203/gpu-reference/results.jsonl) · [Verification report](/mnt/shared/flux-jobs/tessera-2202-dense-v2-20261203/REPORT.md)
