# Two-term FP8 on the GB10 register-direct kernel

Order 6A covers one SM121 rank. Every active route consumes both activation terms in decode and prefill. [Issue #2192](https://github.com/RobTand/tessera/issues/2192)

## Projection measurements

Flux job `f61YshQDcyM` held all four GPU shares on sparklina. It ran both arms in one process, in T1, T2, T2, T1 order at each shape.
Gate/up used two 1024 × 4096 projections. Down used one 4096 × 1024 projection with sorted route weights.
The synthetic weights used equal numbers of R3 and R4 K steps. Dense used one expert and one route per token. Routed used four experts and two routes per token.

Both arms used the same BF16 inputs and fragment weights. The timer covered a captured projection with prepared inputs. Routing and quantization ran outside the timer.
Each latency is the mean of two CUDA-event medians. The cold timer read a 256 MiB buffer before each projection and excluded that read.
Warm energy includes graph submission. Cold-cycle energy also includes the cache flush. Both use sampled NVML board power times elapsed wall time.
Throughput counts input tokens per wall second in the warm energy interval. Energy efficiency counts input tokens per joule. Both pool the two intervals per arm.
Raw samples include timestamps and SM clocks.

At eight dense gate/up rows, T1 used eight K parts in decode. T2 selected unsplit prefill.
Warm latency rose from 31.7 to 111.6 µs. Warm efficiency fell from 7,948 to 4,051 tokens/J.

Each cell lists T1 / T2. RT counts physical route tiles. P counts K parts.

### Gate/up

| Routes | M | RT, P | Warm µs | Cold µs | Warm ktok/s | Warm W | Warm tokens/J | Cold-cycle W | Cold-cycle tokens/J |
|---|---|---|---|---|---|---|---|---|---|
| Dense | 1 | 1, 8 / 1, 8 | 29.9 / 30.3 | 39.0 / 39.6 | 34.72 / 34.17 | 32.9 / 32.7 | 1054 / 1044 | 25.1 / 25.3 | 35 / 34 |
| Dense | 4 | 1, 8 / 1, 8 | 31.2 / 31.6 | 39.6 / 39.9 | 131.95 / 129.79 | 32.4 / 32.8 | 4075 / 3954 | 25.6 / 25.4 | 136 / 137 |
| Dense | 8 | 1, 8 / 8, 1 | 31.7 / 111.6 | 40.1 / 119.8 | 259.45 / 72.24 | 32.6 / 17.8 | 7948 / 4051 | 26.4 / 17.2 | 263 / 380 |
| Dense | 16 | 8, 1 / 8, 1 | 117.7 / 113.6 | 124.8 / 123.9 | 136.93 / 141.86 | 17.3 / 18.5 | 7900 / 7658 | 17.0 / 17.6 | 763 / 739 |
| Dense | 32 | 8, 1 / 8, 1 | 120.1 / 119.9 | 130.2 / 131.9 | 268.21 / 267.93 | 17.8 / 19.5 | 15079 / 13705 | 17.3 / 18.2 | 1496 / 1415 |
| Dense | 64 | 8, 1 / 16, 1 | 125.9 / 120.8 | 140.0 / 139.8 | 511.92 / 534.13 | 18.8 / 26.7 | 27206 / 19973 | 17.9 / 21.9 | 2865 / 2342 |
| Dense | 128 | 16, 1 / 16, 1 | 111.4 / 121.8 | 130.0 / 140.4 | 1157.64 / 1058.52 | 27.0 / 42.9 | 42875 / 24683 | 22.0 / 31.7 | 4683 / 3231 |
| Routed | 1 | 1, 6 / 1, 6 | 39.9 / 41.0 | 55.4 / 59.6 | 25.60 / 25.14 | 45.4 / 44.8 | 564 / 561 | 30.7 / 33.0 | 28 / 26 |
| Routed | 4 | 1, 3 / 1, 3 | 62.2 / 64.2 | 85.8 / 87.2 | 64.98 / 63.54 | 53.1 / 52.3 | 1224 / 1216 | 34.7 / 37.1 | 96 / 90 |
| Routed | 8 | 1, 3 / 1, 3 | 62.6 / 64.4 | 86.7 / 87.1 | 129.84 / 125.80 | 53.6 / 53.3 | 2421 / 2359 | 37.4 / 37.8 | 178 / 176 |
| Routed | 16 | 1, 3 / 8, 1 | 64.4 / 118.4 | 86.9 / 126.7 | 251.70 / 136.17 | 53.4 / 37.2 | 4711 / 3664 | 39.0 / 29.0 | 341 / 446 |
| Routed | 32 | 8, 1 / 8, 1 | 121.7 / 120.5 | 129.0 / 129.6 | 264.50 / 267.51 | 35.1 / 40.1 | 7537 / 6672 | 28.6 / 30.8 | 904 / 836 |
| Routed | 64 | 8, 1 / 8, 1 | 123.8 / 125.9 | 133.9 / 138.1 | 519.41 / 510.76 | 37.9 / 46.0 | 13694 / 11114 | 29.2 / 33.1 | 1757 / 1543 |
| Routed | 128 | 8, 1 / 16, 1 | 129.7 / 240.6 | 142.4 / 263.2 | 997.23 / 535.11 | 42.8 / 45.3 | 23275 / 11819 | 31.8 / 32.9 | 3195 / 2821 |

### Down

| Routes | M | RT, P | Warm µs | Cold µs | Warm ktok/s | Warm W | Warm tokens/J | Cold-cycle W | Cold-cycle tokens/J |
|---|---|---|---|---|---|---|---|---|---|
| Dense | 1 | 1, 3 / 1, 3 | 19.1 / 19.2 | 25.9 / 26.1 | 56.31 / 53.99 | 37.3 / 37.0 | 1510 / 1459 | 27.6 / 28.2 | 32 / 31 |
| Dense | 4 | 1, 3 / 1, 3 | 19.3 / 19.8 | 26.5 / 26.5 | 215.93 / 215.51 | 37.9 / 38.3 | 5691 / 5626 | 27.9 / 29.3 | 126 / 120 |
| Dense | 8 | 1, 3 / 8, 1 | 19.4 / 29.4 | 26.5 / 36.1 | 431.11 / 282.95 | 38.1 / 28.0 | 11322 / 10107 | 29.1 / 23.2 | 241 / 301 |
| Dense | 16 | 8, 1 / 8, 1 | 27.7 / 27.5 | 30.9 / 38.3 | 596.24 / 597.81 | 27.2 / 31.3 | 21951 / 19119 | 22.9 / 24.9 | 606 / 557 |
| Dense | 32 | 8, 1 / 8, 1 | 25.5 / 28.2 | 35.6 / 44.4 | 1293.26 / 1173.66 | 30.9 / 34.9 | 41843 / 33627 | 24.8 / 27.8 | 1123 / 995 |
| Dense | 64 | 8, 1 / 16, 1 | 25.0 / 41.9 | 39.5 / 65.1 | 2706.59 / 1560.01 | 36.5 / 35.4 | 74179 / 44100 | 27.5 / 28.3 | 2014 / 1920 |
| Dense | 128 | 16, 1 / 16, 1 | 35.6 / 80.8 | 54.6 / 100.9 | 3665.54 / 1611.22 | 36.9 / 36.4 | 99289 / 44219 | 29.3 / 28.4 | 3724 / 3695 |
| Routed | 1 | 1, 3 / 1, 3 | 28.9 / 29.6 | 36.2 / 36.2 | 36.45 / 35.64 | 44.3 / 44.6 | 822 / 799 | 34.8 / 32.9 | 25 / 26 |
| Routed | 4 | 1, 2 / 1, 2 | 46.4 / 48.0 | 56.6 / 58.4 | 88.28 / 84.90 | 44.0 / 44.4 | 2005 / 1910 | 33.3 / 30.8 | 102 / 110 |
| Routed | 8 | 1, 2 / 1, 2 | 47.9 / 49.1 | 57.4 / 59.4 | 172.22 / 167.06 | 45.3 / 45.1 | 3798 / 3701 | 31.2 / 32.0 | 217 / 211 |
| Routed | 16 | 1, 2 / 8, 1 | 48.2 / 77.0 | 60.4 / 90.9 | 338.59 / 209.97 | 46.0 / 36.7 | 7358 / 5727 | 32.3 / 28.0 | 418 / 475 |
| Routed | 32 | 8, 1 / 8, 1 | 62.3 / 74.8 | 78.5 / 91.4 | 522.13 / 433.80 | 40.3 / 40.9 | 12963 / 10609 | 31.0 / 30.2 | 865 / 877 |
| Routed | 64 | 8, 1 / 8, 1 | 67.5 / 77.4 | 82.8 / 96.4 | 968.08 / 842.83 | 41.5 / 46.7 | 23308 / 18040 | 32.0 / 32.9 | 1663 / 1598 |
| Routed | 128 | 8, 1 / 16, 1 | 67.4 / 121.4 | 86.7 / 146.7 | 1912.91 / 1069.09 | 47.5 / 45.5 | 40305 / 23504 | 36.2 / 33.9 | 2916 / 2975 |

## Compiler resources

CUDA source SHA-256 is `ce215e09a3bf76c8e847fd3cc90f50e79e2e2f0c1763069d9d5b460a11b02c5d`.
The production build targeted `sm_121` with `-O3 -lineinfo`. All 24 specializations had zero stack bytes, spill stores and spill loads.
The full SASS dump had zero `LDL` and `STL` instructions.

Registers are per thread. Static and dynamic shared memory are bytes per CTA. Occupancy is the CUDA limit in 256-thread CTAs per SM.

| Projection | RT | Registers T1 / T2 | DUMP registers T1 / T2 | Static SMEM T1 / T2 | Dynamic SMEM | CTAs/SM T1 / T2 |
|---|---|---|---|---|---|---|
| Gate/up | 1 | 128 / 128 | 128 / 128 | 528 / 528 | 32768 | 2 / 2 |
| Gate/up | 8 | 250 / 252 | 250 / 255 | 512 / 528 | 53248 | 1 / 1 |
| Gate/up | 16 | 246 / 255 | 249 / 255 | 512 / 528 | 73728 | 1 / 1 |
| Down | 1 | 128 / 128 | 128 / 128 | 528 / 528 | 16384 | 2 / 2 |
| Down | 8 | 246 / 251 | 255 / 255 | 512 / 528 | 53248 | 1 / 1 |
| Down | 16 | 255 / 255 | 255 / 255 | 512 / 528 | 90112 | 1 / 1 |

## Storage and correctness

The public layer builder allocated 448,512 live CUDA bytes for either activation mode on the same three-expert fixture.
Unique backing storage was 293,772 bytes for gate/up and 150,292 bytes for down in both builds.
The byte digests of the planes matched. The persistent T2 minus T1 delta was **0 B**. These counts exclude forward scratch and CUDA graph pools.

The pre-fix GB10 run used the production files of `f843ffbab`.
Both dense and routed inputs failed the low-term mutation at M = 5, 8, 9, 16, 32, 33 and 64.
The failure line was `AssertionError: low term missing on active rows`. Wider prefill also failed. The base refused forced split-K prefill with `the prefill path has no K parts`.

The regression suite checks sorted and flat output positions, each low-term mutation, the signed-zero rule, fused cancellation and the NaN-preserving clamp. The oracle uses independently decoded weights. The T1 comparison checks full BF16 output bytes against the base on 96 shapes.

The receipts cover standalone projections and the experimental routed operation. Served KL and end-to-end serving performance require separate runs.

Raw GPU samples, assembly, per-case regressions, source identities and run verdicts are in the [receipt directory](/mnt/shared/flux-jobs/prismaquant-tessera-2192-fCDWNvZR/RESULTS.md).

## Decode-only split-K

All measured prefill shapes used one K part. Both T1 and T2 now require one K part for prefill.
The dense M=8 crossover and the cost of pairing at RT=16 await an exclusive GB10 comparison. [Issue #2202](https://github.com/RobTand/tessera/issues/2202)

After removal of split-K prefill, the CUDA source has SHA-256 `50a102c698d5f76c6c0a158d9af6197abc700a38fc76d3751b38f2d07bf12034`.
The compiler still emitted 24 kernels. The K part count was a runtime parameter.
Each kernel had zero stack bytes, spill stores, spill loads, `LDL` and `STL` instructions.
[Per-kernel audit](/mnt/shared/flux-jobs/prismaquant-tessera-2192-b1b-QGammCSA/gpu-final/compiler.tsv) · [Raw ptxas](/mnt/shared/flux-jobs/prismaquant-tessera-2192-b1b-QGammCSA/gpu-final/ptxas.raw.log) · [Raw SASS](/mnt/shared/flux-jobs/prismaquant-tessera-2192-b1b-QGammCSA/gpu-final/sass.raw.log)
