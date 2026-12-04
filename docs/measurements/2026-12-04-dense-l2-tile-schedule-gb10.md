# Dense superblock order on GB10

One exclusive GB10 ran the baseline and grouped dense kernels at three activation offsets, with warm and cold cache preparation.
The GPU reported 25,165,824 bytes of L2.
LFM used packed checkpoint weights. GLM used seeded synthetic packed weights.
The study timed the dense forward, counter reset and split reduction in a CUDA graph.

The half-L2 rule reduced latency in all 102 changed comparisons, with a 37.2% geometric mean reduction.
All 168 comparisons at M ≤ 512 used the original kernel.
The sweep and fresh-input confirmation produced 3,204 matching BF16 output hashes across 3,204 comparisons, including baseline controls.
In both study builds, the 11 inspected dense specializations had identical register counts, zero spills and one CTA per SM.
SM clocks held at 2190 MHz, and the study repeated the windows with power-cap mask 4.

The production build preserved identical machine code for all 234 ungrouped BF16 and E4M3 entries and all 60 E2M1 entries.
Of 234 grouped entries, 233 kept their register counts.
The unsplit E4M3 MMA T2 entry at rates 7/8 and width 128 used 118 registers instead of 120.
It had zero spills and one CTA per SM.

Cold spread is the maximum minus the minimum median time across offsets of 0, 4 and 8 MiB.
Watts and tokens per joule describe separate warm GPU rail measurements at offset zero.
The study did not measure served throughput or KL.

| Shape | Format | M | Base cold ms | Rule cold ms | Cold Δ | Warm Δ | Offset spread ms, base / rule | Warm W, base / rule | Warm tok/J, base / rule |
|---|---|---|---|---|---|---|---|---|---|
| w2 | E4M3 R1024 T2 | 2048 | 4.162 | 2.858 | -31.3% | -29.8% | 0.205 / 0.014 | 49.5 / 66.3 | 9959 / 10942 |
| w2 | E4M3 R1024 T2 | 4096 | 9.245 | 5.519 | -40.3% | -40.2% | 0.201 / 0.032 | 50.1 / 70.8 | 8694 / 10492 |
| w2 | E4M3 R1088 T2 | 2048 | 4.290 | 3.965 | -7.6% | -6.6% | 0.073 / 0.007 | 58.4 / 60.9 | 8243 / 8535 |
| w2 | E4M3 R1088 T2 | 4096 | 9.432 | 7.722 | -18.1% | -18.0% | 0.216 / 0.010 | 54.2 / 61.7 | 7899 / 8603 |
| w2 | BF16 R1024 T1 | 2048 | 2.296 | 1.553 | -32.4% | -31.6% | 0.062 / 0.011 | 59.2 / 82.0 | 16658 / 16302 |
| w2 | BF16 R1024 T1 | 4096 | 5.992 | 3.038 | -49.3% | -49.0% | 0.125 / 0.003 | 50.7 / 82.0 | 13513 / 16470 |
| w13 | E4M3 R1024 T2 | 2048 | 5.522 | 5.522 | +0.0% | +0.0% | 0.017 / 0.020 | 73.5 / 73.5 | 5048 / 5048 |
| w13 | E4M3 R1024 T2 | 4096 | 11.369 | 11.370 | +0.0% | +0.0% | 0.152 / 0.146 | 73.1 / 73.1 | 4967 / 4967 |
| down | E4M3 R1024 T2 | 2048 | 18.189 | 9.218 | -49.3% | -47.3% | 0.298 / 0.045 | 44.0 / 72.4 | 2363 / 3067 |
| down | E4M3 R1024 T2 | 4096 | 35.850 | 18.329 | -48.9% | -49.0% | 0.398 / 0.007 | 42.5 / 73.2 | 2517 / 3055 |
| gate_up | E4M3 R1024 T2 | 2048 | 18.705 | 18.703 | -0.0% | -0.0% | 0.225 / 0.222 | 72.3 / 72.3 | 1533 / 1533 |
| gate_up | E4M3 R1024 T2 | 4096 | 66.470 | 36.976 | -44.4% | -44.2% | 1.085 / 0.019 | 42.0 / 72.6 | 1236 / 1523 |

Flux jobs `ƒ6En6CxRwGs`, `ƒ6EoAzsyfuZ` and `ƒ6EoB6rtmrF` built, timed and confirmed the kernels.
Jobs `ƒ6EuBuAGZjM` and `ƒ6Ev7dkYnf9` repeated the clock checks.
Jobs `ƒ6F1GYfEEMV`, `ƒ6EoN8kvncf`, `ƒ6EnGaFpeWb` and `ƒ6EsSQBJQg7` measured rail power.
The full receipt is `tessera-2357-study-20261203/REPORT.md` in the Flux job archive.
