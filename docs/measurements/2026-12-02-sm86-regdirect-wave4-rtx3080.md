# RTX 3080 Ampere register-direct Wave 4

The pinned Wave 3 control was `1a389e6c038ad08c587e578e9595bded06866c7a`. The GPU timing checkout was `7a3f2ba4ecdcabadaf52bcfbe446a4f61a3b4adf`.
All measurements used the 68-SM RTX 3080 on trixie. The kernels used CUDA 12.4.131 and PyTorch 2.6.0+cu124.

## Results

R3/R4 dense M=64 E4M3 cold latency was 3.70% above FP16 forward and 1.82% above FP16 in reverse. Routed M=4 FP16 gate/up gained 2.94% and 2.64% in cold GB/s against its control.

R2/R5 dense M=64 E4M3 cold latency was 3.45% below FP16 forward and 3.39% below FP16 in reverse. Routed M=4 FP16 gate/up gained 4.30% and 4.26% in cold GB/s against its control.

The Wave 3 target of 70% requires 472.9 GB/s against its 675.6 GB/s reference. Routed M=4 gate/up stayed below this target in both profiles.

## Kernel and wire

The launcher accepts each pair of fragment rates from R2 through R5, in either order.
Preparation keeps the R3/R4 kernel when every active slot uses R3 or R4.
A rate-R slot holds `R * (256 * ceil(rows/128) + history_lanes(R))` words.
The CPU tests compared this price with the eight owned allocations for both projections. The byte audit measured the stored history strides.

Dense RT=4 gate/up widens E4M3 input to FP16 and clears split counters in the same launch.
The split R3/R4 kernel uses dense row indices and computes one tile per block.
It holds four route tiles of FP32 accumulators while decoding the weight history.
The Wave 3 disassembly showed up to 117 live registers near history shuffles. The complete kernel reserved 152.

The selected split kernel uses 128 registers. CUDA admits 2 blocks per SM. The unsplit kernel uses 152 registers and admits 1.
For this M=64 shape, the planner assigns 16 tiles across four K parts. [Wave 3 register liveness](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/liveness-rt4/peak.txt) · [Compiled kernels](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/kernels.tsv) · [Occupancy](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/release/occupancy.json)

FP16 gate/up stages the permuted activation row once when each active expert has a single route.
Each worker reads that row and the same expert table for successive output tiles.
The launcher queries the kernel's shared memory limit. Oversized rows use direct loads.
Routed R3/R4 RT=1 FP16 down uses 75 registers and admits 3 blocks per SM.
The capacity decision remains with Rob. [Issue 1940](https://github.com/RobTand/tessera/issues/1940) · [Boundary checks](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/release/edge.log)

## Matched timing runs

Each pair gives the forward and reverse median. The two launchers used identical weights and input for each comparison.
The reverse sweep also reversed the launch order. All 24 independent BF16 output comparisons agreed.
The pinned control rejected R2/R5 during preparation. The R2/R5 control uses the first correct four-rate build, called `rates`.
Its compiler log includes spills. Only the R3/R4 control represents the pinned commit. [R2/R5 refusal](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/base/unsupported.log) · [Four-rate control](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/rates/source.patch)

| Rates | Arm | Build | Projection | M | Input | Warm µs | Cold µs | Warm GB/s | Cold GB/s | Board W | Tokens/J | Cold % of fresh copy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R3/R4 | dense | Wave 3 | Gate/up | 64 | fp16 | 56.32 / 56.32 | 58.37 / 58.37 | 77.79 / 77.79 | 75.06 / 75.06 | 282.47 / 292.00 | 4198.21 / 3985.07 | 11.17 / 11.17 |
| R3/R4 | dense | Wave 4 | Gate/up | 64 | fp16 | 53.25 / 54.27 | 55.30 / 56.32 | 82.27 / 80.72 | 79.23 / 77.79 | 290.36 / 297.50 | 4286.82 / 4172.13 | 11.79 / 11.57 |
| R3/R4 | dense | Wave 3 | Gate/up | 64 | e4m3 | 59.39 / 59.39 | 61.44 / 62.46 | 69.35 / 69.35 | 67.04 / 65.94 | 278.61 / 286.20 | 3973.23 / 3856.68 | 9.97 / 9.81 |
| R3/R4 | dense | Wave 4 | Gate/up | 64 | e4m3 | 54.27 / 54.27 | 57.34 / 57.34 | 75.90 / 75.90 | 71.83 / 71.83 | 291.25 / 297.88 | 4225.36 / 4081.91 | 10.69 / 10.69 |
| R3/R4 | dense | Wave 3 | Down | 256 | fp16 | 69.63 / 70.66 | 72.70 / 72.70 | 64.50 / 63.56 | 61.77 / 61.77 | 302.88 / 305.52 | 12256.69 / 12073.17 | 9.19 / 9.19 |
| R3/R4 | dense | Wave 4 | Down | 256 | fp16 | 70.91 / 70.66 | 72.70 / 72.70 | 63.33 / 63.56 | 61.77 / 61.77 | 300.65 / 309.12 | 12217.30 / 11884.75 | 9.19 / 9.19 |
| R3/R4 | routed | Wave 3 | Gate/up | 4 | fp16 | 355.33 / 356.35 | 358.40 / 358.40 | 335.79 / 334.83 | 332.92 / 332.92 | 348.08 / 349.13 | 32.48 / 32.24 | 49.53 / 49.53 |
| R3/R4 | routed | Wave 4 | Gate/up | 4 | fp16 | 346.11 / 346.11 | 348.16 / 349.18 | 344.74 / 344.74 | 342.71 / 341.70 | 348.65 / 349.15 | 33.36 / 33.17 | 50.99 / 50.84 |
| R3/R4 | routed | Wave 3 | Down | 4 | fp16 | 194.56 / 196.61 | 197.63 / 198.66 | 309.19 / 305.97 | 304.39 / 302.82 | 350.68 / 350.01 | 59.18 / 58.91 | 45.28 / 45.05 |
| R3/R4 | routed | Wave 4 | Down | 4 | fp16 | 194.56 / 195.58 | 196.61 / 198.66 | 309.19 / 307.57 | 305.97 / 302.82 | 351.03 / 350.07 | 58.99 / 59.01 | 45.52 / 45.05 |
| R3/R4 | routed | Wave 3 | Down | 1 | fp16 | 64.67 / 65.54 | 67.58 / 67.58 | 232.54 / 229.48 | 222.53 / 222.53 | 335.57 / 336.11 | 46.95 / 47.01 | 33.11 / 33.11 |
| R3/R4 | routed | Wave 4 | Down | 1 | fp16 | 65.54 / 65.54 | 68.61 / 67.58 | 229.48 / 229.48 | 219.20 / 222.53 | 335.44 / 335.18 | 46.87 / 47.12 | 32.61 / 33.11 |
| R2/R5 | dense | Four-rate control | Gate/up | 64 | fp16 | 56.32 / 56.32 | 59.39 / 59.39 | 77.82 / 77.82 | 73.80 / 73.80 | 297.35 / 300.99 | 3955.08 / 3889.35 | 10.98 / 10.98 |
| R2/R5 | dense | Wave 4 | Gate/up | 64 | fp16 | 55.30 / 57.34 | 59.39 / 60.42 | 79.26 / 76.43 | 73.80 / 72.55 | 297.22 / 299.92 | 3946.59 / 3906.42 | 10.98 / 10.79 |
| R2/R5 | dense | Four-rate control | Gate/up | 64 | e4m3 | 59.39 / 60.42 | 62.46 / 63.49 | 69.39 / 68.21 | 65.98 / 64.91 | 289.29 / 292.06 | 3807.88 / 3732.55 | 9.82 / 9.66 |
| R2/R5 | dense | Wave 4 | Gate/up | 64 | e4m3 | 55.30 / 55.30 | 57.34 / 58.37 | 74.53 / 74.53 | 71.87 / 70.61 | 298.23 / 300.83 | 4011.09 / 3921.40 | 10.69 / 10.50 |
| R2/R5 | dense | Four-rate control | Down | 256 | fp16 | 70.66 / 71.68 | 72.70 / 73.73 | 63.57 / 62.66 | 61.78 / 60.92 | 307.78 / 308.46 | 11916.00 / 11842.93 | 9.19 / 9.06 |
| R2/R5 | dense | Wave 4 | Down | 256 | fp16 | 70.66 / 70.66 | 73.57 / 73.63 | 63.57 / 63.57 | 61.05 / 61.00 | 302.02 / 307.53 | 12160.91 / 11920.91 | 9.08 / 9.07 |
| R2/R5 | routed | Four-rate control | Gate/up | 4 | fp16 | 369.66 / 373.76 | 372.74 / 375.81 | 322.95 / 319.41 | 320.29 / 317.67 | 348.82 / 349.41 | 31.03 / 30.83 | 47.65 / 47.26 |
| R2/R5 | routed | Wave 4 | Gate/up | 4 | fp16 | 355.33 / 358.40 | 357.38 / 360.45 | 335.98 / 333.10 | 334.05 / 331.21 | 349.38 / 349.13 | 32.17 / 32.04 | 49.70 / 49.27 |
| R2/R5 | routed | Four-rate control | Down | 4 | fp16 | 200.70 / 199.68 | 203.78 / 203.78 | 299.77 / 301.31 | 295.25 / 295.25 | 350.40 / 350.61 | 57.83 / 57.40 | 43.93 / 43.93 |
| R2/R5 | routed | Wave 4 | Down | 4 | fp16 | 202.75 / 203.78 | 206.85 / 205.82 | 296.74 / 295.25 | 290.86 / 292.31 | 350.25 / 350.00 | 57.06 / 56.74 | 43.27 / 43.49 |
| R2/R5 | routed | Four-rate control | Down | 1 | fp16 | 56.32 / 57.34 | 59.39 / 60.42 | 267.07 / 262.30 | 253.25 / 248.96 | 349.91 / 348.67 | 52.40 / 52.56 | 37.68 / 37.04 |
| R2/R5 | routed | Wave 4 | Down | 1 | fp16 | 57.34 / 57.34 | 59.39 / 59.39 | 262.30 / 262.30 | 253.25 / 253.25 | 349.47 / 350.68 | 51.84 / 51.68 | 37.68 / 37.68 |

The copy medians were 672.16 GB/s for R3/R4 and 672.16 GB/s for R2/R5.
Each replay followed a 64 MiB copy in the cold arm. Warm and cold medians each used 21 CUDA event pairs.
Each cell ran under board load before timing. NVML sampled warm replays for at least 1.25 seconds.
Tokens/J divides completed input tokens by integrated board energy. GB/s counts active expert allocations and the input and output bytes.
The measurements cover synthetic projections. Served model quality and DRAM traffic require separate measurements. [Event and power samples for R3/R4](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/paired-release/pair-34.json) · [R2/R5 samples](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/paired-release/pair-25.json)

## Complete projection sweeps

Dense runs covered M=1, 4, 16, 64 and 256 with FP16 and E4M3.
Routed runs covered M=1, 4, 8, 16 and 64 with FP16, E4M3 and two-term E4M3.
Gate/up used 1,024 rows and 4,096 columns. Down used 4,096 rows and 1,024 columns.
Routed runs selected eight of 32 experts per token. Each expert used the first rate for half its K slots.
The full tables contain 400 observations. They include both sweep orders, energy, warm and cold throughput, and each run's copy median.
[Full tables](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/sweeps.md) · [Machine-readable timings](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/sweeps.tsv) · [Paired changes](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/sweep-deltas.tsv) · [Copy medians](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/copy.tsv)

The R3/R4 full sweeps recorded higher cold medians in both orders for 19 of 50 cases. The largest relative cold increase was 1.02 µs (4.35%) for dense down M=16 e4m3.

The R3/R4 full sweeps recorded higher warm medians in both orders for 17 of 50 cases. The largest relative warm increase was 8.19 µs (33.33%) for dense gate/up M=1 fp16.

A separate control repeated the same baseline binary twice. In routed M=4 down, its reverse cold medians differed by 1.02 µs. Use the raw timings when comparing changes of this size. [Control replay](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/control-repeat/aa.json) · [Second interleaved comparison](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/control-repeat/ab.json)

For R3/R4 routed M=4 FP16 down, the paired release measured 196.61 / 198.66 µs cold. The control measured 197.63 / 198.66 µs. The complete sweep prevents a claim of universal latency parity.

A second interleaved run checked five cases from the full sweeps. All five matched warm medians in both orders.
Dense M=1 FP16 measured 24.58 µs warm for both builds. Its forward cold median remained 1.02 µs higher on Wave 4.
Routed M=16 FP16 gate/up took 367.62 µs cold in reverse. Its control took 366.59 µs.
The other three cases matched cold medians in both orders. [Five-case comparison](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/paired-tails/pair-34.json)

## Correctness and hardening

The detached strict-CUDA run used two xdist workers with work stealing.
All 391 tests passed and allocated on the RTX 3080. No tests skipped, and all selected modules collected. The skip-reason map was empty.
Both workers agreed on source digest `62266d7fc8f990150514a9ae9e282b0102224f423c19ada2d9b99f3d48c0c378`. The controller marked the source `verified`.
[CUDA population](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/release/surface.json) · [CUDA log](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/release/cuda.log) · [Publication-head population](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/final-head/surface.json)

The dump test compared every E4M3 byte with `fragment_wire.decode_fragment` across all ten unordered rate pairs.
Six additional mixed pairs reversed their segments. Finite activation controls compared BF16 words against a reference with FP64 dot products.
The matrix covered dense and routed gate/up and down, both input terms, explicit K partitions, automatic partitions and partial tiles.
The special-value controls checked NaNs, subnormals, signed widening and the RT=8 down kernel. [Tests and source hashes](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/release/source.sha256)

| Condition | Failure on the pinned base | Released behavior |
|---|---|---|
| R2 CPU preparation and GPU launches | `ValueError: expert 0: register-direct serves rates (3, 4), got (2, 2)` | The launcher accepts the fragment rate set. |
| Stored slot history | `KeyError: 'fragment-gate_up-r2/history_strides'` | The audit records the distance between adjacent stored offsets. |
| Gate/up NaNs | `Mismatched elements: 2 / 131 (1.5%)` | Output clipping preserves NaNs. |
| Maximum accepted row count | `signed integer overflow: 2147483520 + 128 cannot be represented in type 'int'` | UBSan returned 16,777,215 tiles with exit zero. |
| Misaligned FP32 scale | `Failed: DID NOT RAISE ValueError` | Preparation checks natural scalar alignment. |
| Expert count outside int32 | `Actual message: 'expert_ids outside expert range'` | Routing validates the count before inspecting IDs and groups only active experts. |
| Lazy negative input, scale or route weight | `assert 101 == 0` in each case | The launcher resolves each borrowed tensor's negative bit before reading storage. |
| Dense split counter initialization | `TypeError: _widen_rows() takes 1 positional argument but 2 were given` | Widening cleared 0, 1 and 513 counters. |

[CPU red](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/cpu-red/pytest.log) · [CUDA red](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/red-all/cuda-red.log) · [Stride red](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/audit-strides-red/pytest.log) · [UBSan red](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/row-red/probe.log) · [UBSan result](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/release/row-probe.log) · [Alignment and expert-count red](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/bounds-red/pytest.log) · [Negative-view red](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/neg-red-values/pytest.log) · [Counter red](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/widen-red/pytest.log)

## Compiler and trial records

The released `sm_86` binary contains 47 kernels. Every entry has zero stack bytes, spill stores and spill loads.
All original R3/R4 RT=1, RT=2 and RT=4 projection kernels retain their register counts.
RT=8 FP16 down uses 112 registers, down from 114. Widening uses 17, down from 22.
The split kernel for widened R2/R5 gate/up uses 128 registers and admits two blocks per SM.
Native R2/R5 FP16 gate/up uses 158 registers and admits one. R3/R4 singleton FP16 gate/up uses 98 registers and admits two. The measurement scope peaked at 1,187.7 MiB of host memory. The maximum sampled GPU memory was 775 MiB.
The resource run replayed the JIT compiler command with verbose assembler output. The archive contains the complete compiler output, linked binary, SASS and resource records.
[Compiler log](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/release/ptxas.log) · [Binary](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/release/kernel.so) · [SASS](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/release/sass.log.gz) · [JIT command](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/release/jit-command.json)

Three and four wire stages reduced routed throughput. A shared wire buffer raised routed M=4 cold time to 420.9 / 423.9 µs.
The fastest trial with both epilogues in one entry used 205 registers for R3/R4 RT=4 gate/up.
One four-rate down kernel in that build spilled 80 store bytes and 88 load bytes.
Separating every split and unsplit entry introduced spills in four kernels.
The generic split-only trial used 128 registers, but dense FP16 took 59.39 µs in both orders.
Specializing its dense row indices reduced that time.

The first packed widening trial failed all three widening controls. The exact packed variant passed 388 tests.
Its dense E4M3 cold time was 61.44 / 60.42 µs.
An early singleton trial failed an FP64 control with three experts. The selected path passed the same control and the oversized-row fallback.
The standalone shuffle trial lacked the fused counter interface. Its three failures came from the widening tests, so it has no qualified timing result.

The fixed-item loop removed a repeated item calculation and a barrier. Its R3/R4 M=4 forward cold median tied the selected loop.
Factoring the RT=8 history address reduced the R3/R4 instruction count from 1,976 to 1,968.
That variant slowed R2/R5 dense down from 72.70 / 72.70 µs to 73.73 / 73.57 µs.
[Matched alternatives](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/selection) · [Disassembly counts](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/instructions-down.txt)

The four-rate dense split trial reduced widened E4M3 cold time from 61.44 / 61.44 µs to 57.34 / 58.37 µs.
Native FP16 moved from 58.37 / 59.39 µs to 59.39 / 59.39 µs. The four-rate dispatch selects this split entry only for widened E4M3.

The native PTX NaN minimum and maximum passed all correctness checks. Dense M=16 FP16 cold time tied the selected clipping code in both orders.
The first comparison loaded incompatible launcher and library revisions and exited 139 before measuring a cell.
The replacement used a detached, matching launcher for each library. [Failed wrapper](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/nan-compare-wrapper.log) · [Matched comparison](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/nan-compare-abi/result.log)

[All trial timings and spills](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/trials.md) · [Machine-readable trials](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/trials.tsv) · [Launch scripts and sources](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE)

The final amd64 BuildBuddy job covers the Ampere CPU tests, issue references, graph impact and byte baseline.
It also checks generated BUILD files, import edges against the pinned commit, and diff whitespace.
[BuildBuddy log](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/final-cpu/buildbuddy.log) · [Child verdict](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/final-cpu/client.log) · [Executor records](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/final-cpu/execution.json) · [Graph check](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/final-cpu/graph.log)

The measured CUDA source has SHA-256 `6c3d2b974810d85dd37fb96d3d91a158bfb7cde27a4602ca3f4d741179364074`. The Python launcher has SHA-256 `a78a37d21a1cc6ec023a82e7164a0d34f1c8d5cb16513be8dfc869c1f09fb796`.
The GPU evidence manifest has SHA-256 `cc41504a7c09a1e58b718389d49d78fa616fc304a5e9f09610500d48387b64c9`.
[GPU evidence manifest](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/gpu-evidence.sha256) · [Complete archive manifest](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/archive.sha256)
