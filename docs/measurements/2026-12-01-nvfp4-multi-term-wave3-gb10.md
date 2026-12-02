# GB10 multi-term NVFP4 Wave 3

Cold eight-expert gate/up reached 182.14 GB/s at T1 and 191.67 GB/s at T2. The T2 result was 70.06% of measured copy bandwidth. Down T2 reached 192.47 GB/s. Neither projection reached 220 GB/s or 80% of copy bandwidth. The T2 quantizer took 4.10 µs at K=4096 and 2.31 µs at K=1024. The warm combined T2 overhead relative to T1 remained above 5% at both widths.

## Verification

The Wave 2 base was `84b02d8a`. The Wave 3 test commit was `f65f456d`. The test inputs include a BF16 subnormal, negative zero, a midpoint, and a group with a peak of 2688. Each of the four nonfinite tests starts a new CUDA process. The mutation control removed the finite-input check from the pair kernel and wrote zero in both code packing paths. The edge tests failed at the packed-plane comparison for all 12 width and term combinations. All four nonfinite subprocesses then exited with status zero, which failed their exit-status check. Wave 2 already implemented the behavior under test. The log gives the failure line for each mutation case. [Mutation log](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/mutation/pytest.log)

On the retained kernel commit `edb9f356`, the NVIDIA GB10 scoped strict-CUDA run passed 115 tests. It skipped zero tests and had zero uncollected modules. The allocator recorded device use in 96 test calls. The seeded probe matched all 5,616 outputs. The captured expert probe matched the accepted reference for all 196,608 outputs. Both probes used direct FP64-to-BF16 rounding. The job exited with status zero. [Strict-CUDA log](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/published-exact/stdout) · [Seeded outputs](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/published-exact/rounding.json) · [Captured outputs](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/published-exact/compared.json)

The generated BUILD check and five BuildBuddy targets passed. The amd64 CUDA test target skipped 101 cases with reason `requires GB10 SM121 NVFP4 MMA` and had zero uncollected modules. The two byte targets each had zero skips and two uncollected modules. Their interpreter had no torch. Each omitted the D30 memory-guard module and its corresponding multi-term test module. The Flux job exited with status zero. [BuildBuddy invocation](https://app.buildbuddy.io/invocation/f65bba27-4fb4-4b8f-acc9-35a6ebe98904) · [CPU log](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/published-cpu/buildbuddy.log)
The eight-shard byte audit passed all 18 CPU tests. Every shard reported zero skips and zero uncollected modules. The Flux job exited with status zero. [BuildBuddy audit](https://app.buildbuddy.io/invocation/2c0a874e-f32a-4053-91f9-5a97c203f040) · [Shard logs](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/audit/buildbuddy.log)

## Kernel experiments

Each projection screen used the eight captured experts on sparklina. An external CUDA event excluded the L2 flush. Each cell below gives the fastest median among the launch configurations in that row. The warm quantizer screens used four routes. These tables report operator latency. The ABBA timing receipts include the power and copy measurements.

| Projection experiment | Gate/up T2 µs | Down T2 µs | Source and samples |
| --- | ---: | ---: | --- |
| Two or three weight fragments loaded together | 359.94 | 126.98 | [variants/d2.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/variants/d2.json) · [variants/d3.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/variants/d3.json) |
| Two- or three-slot register ring with L2 eviction hints | 302.91 | 137.66 | [ring/d2.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/ring/d2.json) · [ring/d3.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/ring/d3.json) |
| Register ring plus the Wave 2 L2 prefetch loop | 242.05 | 101.41 | [hybrid/d2.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/hybrid/d2.json) · [hybrid/d3.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/hybrid/d3.json) |
| 80 or 160 persistent CTAs with 32-bit weight loads | 335.52 | 120.70 | [persistent/word.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/persistent/word.json) |
| 80 or 160 persistent CTAs with 64-bit weight loads | 274.27 | 120.83 | [persistent/wide.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/persistent/wide.json) |
| CTA prefetch with one, two, or four L2 sectors per request and shared T1 reciprocal | 206.08 | 98.94 | [prefetch/d1.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/prefetch/d1.json) · [prefetch/d2.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/prefetch/d2.json) · [prefetch/d4.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/prefetch/d4.json) |
| Specialized one-route activation and epilogue | 216.93 | 103.10 | [route1/single.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/route1/single.json) |
| One bulk L2 prefetch per weight plane and tile | 197.63 | 98.30 | [bulk/single.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/bulk/single.json) |
| Bulk L2 prefetch across one to eight tiles | 195.39 | 99.14 | [lookahead/single.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/lookahead/single.json) |

The warp-count sweep used one, two, four, and eight warps per CTA. The one-route specialization and the shared reciprocal both failed to recover the T1 gap. The comparison does not isolate a single cause for that gap.

| Four-route quantizer experiment | K=4096 T2 µs | K=1024 T2 µs | Source and samples |
| --- | ---: | ---: | --- |
| Paired BF16 load and alternating shared maxima | 4.16 | 2.30 | [variants/d2.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/variants/d2.json) |
| 16-bit packed stores | 4.23 | 2.44 | [stores/w2.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/stores/w2.json) |
| 32-bit packed stores | 4.35 | 2.50 | [stores/w4.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/stores/w4.json) |
| Packed FP4 conversion | 4.10 | 2.37 | [encode/wvec.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/encode/wvec.json) |
| Scaled midpoint comparisons | 4.42 | 2.30 | [encode/wcompare.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/encode/wcompare.json) |
| One CTA per row | 4.17 | 2.38 | [quant/split.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/quant/split.json) |
| Four CTAs per row | 4.49 | 4.18 | [quant/split.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/quant/split.json) |
| Eight CTAs per row | 4.26 | 4.17 | [quant/split.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/quant/split.json) |

The split quantizer used a cooperative grid barrier for each term. The run checked every packed plane against the CPU reference for one, two, and four rows and one through four terms. At K=1024 there are 512 input pairs, so its lane sweep used 256 and 512 threads. At K=4096 it also tested 1024 threads.

## Retained kernel changes

For aligned K=4096 weights, the multi-expert T1 and T2 projection issues two bulk L2 prefetch requests per warp. One request covers codes and one covers group scales. The dispatch checks both addresses for the 16-byte alignment that the instruction requires. Other widths, term counts, and single-expert calls use the Wave 2 projection. The pair quantizer converts two normalized FP32 values into one E2M1 byte with the packed CUDA conversion instruction.

The first candidate selected bulk prefetch inside the projection kernel. It slowed cold gate/up T2 from 203.66 to 218.42 µs. Selecting a separate specialization before launch keeps the original projection code for the other paths. The register-ring and persistent-CTA trials also lost to the baseline. [First candidate results](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/abba/table.md)

The final timing job held all four GPU shares on sparklina and used IMG-N. The job ran Wave 2 then Wave 3 in forward order, followed by Wave 3 then Wave 2 in reverse order. Each table entry averages the two direction-specific event medians or telemetry readings. Each median has 21 samples. Cold bandwidth counts packed code and group-scale bytes per event interval. The copy rate counts both read and write bytes. The energy figures include the cache flush for cold runs. The benchmark measures projection calls, with one routed token for eight experts and four tokens for the warm four-route batch. [Job and source selection](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/special/run.sh)

## Cold eight-expert projection

| N × K | T | Scope | Arm | µs | GB/s | Copy % | W | Tokens/J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2048x4096 | 1 | gemm | baseline | 223.90 | 168.60 | 62.27 | 20.76 | 112.06 |
| 2048x4096 | 1 | gemm | candidate | 207.25 | 182.14 | 66.58 | 21.15 | 114.82 |
| 2048x4096 | 2 | gemm | baseline | 204.77 | 184.35 | 68.08 | 21.18 | 115.35 |
| 2048x4096 | 2 | gemm | candidate | 196.94 | 191.67 | 70.06 | 21.35 | 116.71 |
| 4096x1024 | 1 | gemm | baseline | 101.73 | 185.58 | 58.08 | 21.03 | 154.91 |
| 4096x1024 | 1 | gemm | candidate | 102.62 | 183.99 | 58.36 | 20.97 | 155.03 |
| 4096x1024 | 2 | gemm | baseline | 97.60 | 193.39 | 60.53 | 20.67 | 159.70 |
| 4096x1024 | 2 | gemm | candidate | 98.10 | 192.47 | 61.05 | 20.72 | 159.06 |

## Warm four-route projection

| N × K | T | Scope | Arm | µs | W | Tokens/J |
| --- | --- | --- | --- | --- | --- | --- |
| 2048x4096 | 1 | quantize | baseline | 2.32 | 14.30 | 121034.36 |
| 2048x4096 | 1 | quantize | candidate | 2.28 | 14.16 | 125304.45 |
| 2048x4096 | 1 | gemm | baseline | 15.10 | 30.77 | 8618.45 |
| 2048x4096 | 1 | gemm | candidate | 15.11 | 30.68 | 8630.85 |
| 2048x4096 | 1 | combined | baseline | 17.57 | 28.01 | 8146.53 |
| 2048x4096 | 1 | combined | candidate | 17.50 | 28.03 | 8163.84 |
| 2048x4096 | 2 | quantize | baseline | 4.23 | 14.56 | 65274.38 |
| 2048x4096 | 2 | quantize | candidate | 4.10 | 14.27 | 68537.88 |
| 2048x4096 | 2 | gemm | baseline | 15.20 | 31.60 | 8337.78 |
| 2048x4096 | 2 | gemm | candidate | 15.20 | 31.00 | 8498.22 |
| 2048x4096 | 2 | combined | baseline | 19.35 | 27.67 | 7480.95 |
| 2048x4096 | 2 | combined | candidate | 19.22 | 27.26 | 7638.62 |
| 4096x1024 | 1 | quantize | baseline | 1.47 | 12.92 | 209530.05 |
| 4096x1024 | 1 | quantize | candidate | 1.47 | 13.30 | 204929.21 |
| 4096x1024 | 1 | gemm | baseline | 7.05 | 34.02 | 16685.20 |
| 4096x1024 | 1 | gemm | candidate | 7.10 | 33.89 | 16713.75 |
| 4096x1024 | 1 | combined | baseline | 8.46 | 29.45 | 15990.31 |
| 4096x1024 | 1 | combined | candidate | 8.51 | 29.76 | 15828.05 |
| 4096x1024 | 2 | quantize | baseline | 2.32 | 13.54 | 127588.16 |
| 4096x1024 | 2 | quantize | candidate | 2.31 | 13.50 | 128375.42 |
| 4096x1024 | 2 | gemm | baseline | 7.56 | 32.95 | 16067.40 |
| 4096x1024 | 2 | gemm | candidate | 7.56 | 32.78 | 16167.13 |
| 4096x1024 | 2 | combined | baseline | 9.86 | 27.95 | 14493.28 |
| 4096x1024 | 2 | combined | candidate | 9.86 | 27.91 | 14577.39 |

## Timing receipts

[baseline-forward-2048x4096-1.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/special/baseline-forward-2048x4096-1.json) · [baseline-reverse-2048x4096-1.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/special/baseline-reverse-2048x4096-1.json) · [candidate-forward-2048x4096-1.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/special/candidate-forward-2048x4096-1.json) · [candidate-reverse-2048x4096-1.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/special/candidate-reverse-2048x4096-1.json)

[baseline-forward-2048x4096-8.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/special/baseline-forward-2048x4096-8.json) · [baseline-reverse-2048x4096-8.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/special/baseline-reverse-2048x4096-8.json) · [candidate-forward-2048x4096-8.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/special/candidate-forward-2048x4096-8.json) · [candidate-reverse-2048x4096-8.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/special/candidate-reverse-2048x4096-8.json)

[baseline-forward-4096x1024-1.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/special/baseline-forward-4096x1024-1.json) · [baseline-reverse-4096x1024-1.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/special/baseline-reverse-4096x1024-1.json) · [candidate-forward-4096x1024-1.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/special/candidate-forward-4096x1024-1.json) · [candidate-reverse-4096x1024-1.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/special/candidate-reverse-4096x1024-1.json)

[baseline-forward-4096x1024-8.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/special/baseline-forward-4096x1024-8.json) · [baseline-reverse-4096x1024-8.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/special/baseline-reverse-4096x1024-8.json) · [candidate-forward-4096x1024-8.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/special/candidate-forward-4096x1024-8.json) · [candidate-reverse-4096x1024-8.json](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/special/candidate-reverse-4096x1024-8.json)


## Copy bandwidth and combined latency

| N × K | Arm | Copy GB/s, forward | Copy GB/s, reverse | Warm T2 combined overhead vs T1 |
| --- | --- | ---: | ---: | ---: |
| 2048x4096 | baseline | 272.31 | 269.23 | 10.12% |
| 2048x4096 | candidate | 274.94 | 272.25 | 9.81% |
| 4096x1024 | baseline | 323.72 | 315.33 | 16.55% |
| 4096x1024 | candidate | 320.30 | 310.19 | 15.87% |

The timing source was `13facbae`. Its CUDA source and the retained commit have the same SHA-256 digest, `260652bca7375c6db487c5211259035e5d78883ff58293cc69666412935dd747`.

## Device code

All nine SM121a kernels had zero stack bytes, zero spill stores, and zero spill loads. The complete disassembly contained zero LDL, STL, and LDG.E.U8 instructions. For one-warp CTAs the CUDA driver's occupancy calculation returned 24 active blocks per SM for every projection. The Wave 2 path has 792 static instructions at T1 and 760 at T2. The bulk specializations have 664 and 624. Both term counts have the same block limit. The measurements establish the T1 timing gap and exclude a difference in that occupancy limit. They do not establish the number of cycles spent in the epilogue. [ptxas log](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/published-exact/ptxas.log) · [SASS](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/published-exact/sass.txt) · [Driver occupancy](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/published-exact/occupancy.json)

One captured output differed from both floating-point reductions. The exact rational cancellation check resolved it, leaving zero differences against the accepted reference. The scoped GPU job also replayed CUDA graphs with fresh inputs and checked the CPU-packed planes and direct BF16 reference. [Capture comparisons](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/published-exact/compared.json) · [Graph replay](/mnt/shared/flux-jobs/tessera-wave3-lEHlI7eu/published-exact/graph-replay.json)
