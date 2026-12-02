# RTX 3080 Ampere register-direct Wave 4

The pinned Wave 3 control was `1a389e6c038ad08c587e578e9595bded06866c7a`. The first GPU timing checkout was `7a3f2ba4ecdcabadaf52bcfbe446a4f61a3b4adf`.
All measurements used the 68-SM RTX 3080 on trixie. The kernels used CUDA 12.4.131 and PyTorch 2.6.0+cu124.
The final branch also specializes small dense FP16 batches. [Final branch measurements](#final-branch-measurements)

## First timing checkout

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
At M=64, 16 tiles across four K parts launch 64 blocks on 68 SMs, leaving the second block slot per SM unused. [Wave 3 register liveness](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/liveness-rt4/peak.txt) · [Compiled kernels](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/kernels.tsv) · [Occupancy](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/release/occupancy.json)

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

The R3/R4 full sweeps recorded higher cold medians in both orders for 19 of 50 cases. The largest relative cold increase in either order was 4.35% (1.02 µs) for dense M=16 E4M3 down.

The R3/R4 full sweeps recorded higher warm medians in both orders for 17 of 50 cases. The largest relative warm increase in either order was 33.33% (8.19 µs) for dense M=1 FP16 gate/up.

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
[CUDA population](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/release/surface.json) · [CUDA log](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/release/cuda.log) · [First receipt commit](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/final-head/surface.json)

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

The first timing checkout compiled 47 `sm_86` kernels. Every entry has zero stack bytes, spill stores and spill loads.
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

The first amd64 BuildBuddy job passed the Ampere CPU tests, issue references, graph impact and byte baseline.
It also checked generated BUILD files, import edges against the pinned commit, and diff whitespace.
[BuildBuddy log](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/final-cpu/buildbuddy.log) · [Child verdict](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/final-cpu/client.log) · [Executor records](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/final-cpu/execution.json) · [Graph check](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/final-cpu/graph.log)

The first checkout's CUDA source has SHA-256 `6c3d2b974810d85dd37fb96d3d91a158bfb7cde27a4602ca3f4d741179364074`. The Python launcher has SHA-256 `a78a37d21a1cc6ec023a82e7164a0d34f1c8d5cb16513be8dfc869c1f09fb796`.
The GPU evidence manifest has SHA-256 `cc41504a7c09a1e58b718389d49d78fa616fc304a5e9f09610500d48387b64c9`.
[GPU evidence manifest](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/gpu-evidence.sha256) · [Complete archive manifest](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/archive.sha256)

## Final branch measurements

Timing commit `7c4d64e14999f53868b092ae03bf52167bf677d9` specializes dense RT=1 and RT=2 FP16 gate/up.
Each pair gives the forward and reverse medians. Both builds used the same inputs for each cell.
R3/R4 uses the pinned Wave 3 control. R2/R5 uses the first working four-rate control.

| Rates | Projection | Build | Warm µs | Cold µs | Warm GB/s | Cold GB/s | Board W | Tokens/J |
|---|---|---|---|---|---|---|---|---|
| R3/R4 | Dense M=1 FP16 gate/up | Wave 3 | 24.58 / 24.58 | 26.62 / 27.65 | 152.01 / 152.01 | 140.32 / 135.12 | 269.26 / 281.22 | 160.36 / 151.10 |
| R3/R4 | Dense M=1 FP16 gate/up | Wave 4 | 23.55 / 23.55 | 25.60 / 25.60 | 158.62 / 158.62 | 145.93 / 145.93 | 277.19 / 287.84 | 165.41 / 159.21 |
| R3/R4 | Dense M=16 FP16 gate/up | Wave 3 | 37.89 / 36.86 | 38.91 / 38.91 | 102.66 / 105.51 | 99.95 / 99.95 | 258.70 / 266.04 | 1742.57 / 1677.14 |
| R3/R4 | Dense M=16 FP16 gate/up | Wave 4 | 35.84 / 35.84 | 36.86 / 36.86 | 108.52 / 108.52 | 105.51 / 105.51 | 260.70 / 267.42 | 1805.14 / 1765.55 |
| R3/R4 | Dense M=64 E4M3 gate/up | Wave 3 | 59.39 / 60.42 | 62.46 / 62.46 | 69.35 / 68.18 | 65.94 / 65.94 | 288.26 / 293.00 | 3830.03 / 3731.66 |
| R3/R4 | Dense M=64 E4M3 gate/up | Wave 4 | 54.27 / 54.27 | 57.34 / 57.34 | 75.90 / 75.90 | 71.83 / 71.83 | 300.23 / 305.01 | 4089.43 / 3962.62 |
| R3/R4 | Dense M=64 FP16 gate/up | Wave 3 | 56.32 / 56.32 | 59.39 / 59.39 | 77.79 / 77.79 | 73.76 / 73.76 | 295.48 / 301.61 | 3999.45 / 3831.49 |
| R3/R4 | Dense M=64 FP16 gate/up | Wave 4 | 53.25 / 54.27 | 56.32 / 56.32 | 82.27 / 80.72 | 77.79 / 77.79 | 300.56 / 305.51 | 4145.32 / 4035.22 |
| R3/R4 | Routed M=4 FP16 gate/up | Wave 3 | 358.40 / 361.47 | 361.47 / 364.54 | 332.92 / 330.09 | 330.09 / 327.31 | 348.99 / 349.31 | 31.98 / 31.73 |
| R3/R4 | Routed M=4 FP16 gate/up | Wave 4 | 349.18 / 351.23 | 351.23 / 354.30 | 341.70 / 339.71 | 339.71 / 336.76 | 348.68 / 349.11 | 32.93 / 32.67 |
| R2/R5 | Dense M=1 FP16 gate/up | Four-rate control | 24.58 / 24.58 | 27.65 / 27.65 | 152.09 / 152.09 | 135.20 / 135.20 | 286.48 / 283.06 | 148.71 / 147.57 |
| R2/R5 | Dense M=1 FP16 gate/up | Wave 4 | 23.55 / 23.55 | 25.60 / 25.60 | 158.71 / 158.71 | 146.01 / 146.01 | 294.68 / 289.23 | 153.48 / 155.20 |
| R2/R5 | Dense M=16 FP16 gate/up | Four-rate control | 37.89 / 37.89 | 39.94 / 39.94 | 102.71 / 102.71 | 97.44 / 97.44 | 268.38 / 266.27 | 1666.07 / 1639.07 |
| R2/R5 | Dense M=16 FP16 gate/up | Wave 4 | 35.84 / 37.89 | 38.91 / 38.91 | 108.58 / 102.71 | 100.01 / 100.01 | 266.80 / 264.84 | 1719.04 / 1714.91 |
| R2/R5 | Dense M=64 E4M3 gate/up | Four-rate control | 60.42 / 60.42 | 63.49 / 63.49 | 68.21 / 68.21 | 64.91 / 64.91 | 290.35 / 297.47 | 3773.82 / 3667.85 |
| R2/R5 | Dense M=64 E4M3 gate/up | Wave 4 | 55.30 / 56.32 | 57.34 / 58.37 | 74.53 / 73.17 | 71.87 / 70.61 | 299.15 / 306.14 | 3981.55 / 3853.39 |
| R2/R5 | Dense M=64 FP16 gate/up | Four-rate control | 56.32 / 56.32 | 59.39 / 59.39 | 77.82 / 77.82 | 73.80 / 73.80 | 299.48 / 306.90 | 3923.37 / 3792.79 |
| R2/R5 | Dense M=64 FP16 gate/up | Wave 4 | 56.32 / 56.32 | 59.39 / 59.39 | 77.82 / 77.82 | 73.80 / 73.80 | 298.16 / 305.63 | 3910.62 / 3814.41 |
| R2/R5 | Routed M=4 FP16 gate/up | Four-rate control | 373.76 / 376.13 | 375.81 / 378.88 | 319.41 / 317.40 | 317.67 / 315.09 | 348.90 / 349.44 | 30.71 / 30.58 |
| R2/R5 | Routed M=4 FP16 gate/up | Wave 4 | 360.45 / 365.57 | 363.52 / 367.62 | 331.21 / 326.57 | 328.41 / 324.75 | 348.97 / 348.95 | 31.87 / 31.82 |

R3/R4 dense M=64 E4M3 cold latency differed from FP16 by 1.82 / 1.82%.
Routed M=4 FP16 gained 2.92 / 2.89% cold throughput against its matched control.
It reached 50.54 / 50.10% of the 672.16 GB/s copy median.

The 70% target for this copy run was 470.51 GB/s.
Across 50 matched R3/R4 cases, 3 had higher cold medians in both orders. 2 had higher warm medians in both orders.
Routed M=64 FP16 gate/up had the largest absolute cold increase among these cases. Its medians rose by 3.46 / 3.07 µs.
Routed M=64 FP16 gate/up had the largest absolute warm increase among these cases. Its medians rose by 3.07 / 3.78 µs.

R2/R5 dense M=64 E4M3 cold latency differed from FP16 by -3.45 / -1.72%.
Routed M=4 FP16 gained 3.38 / 3.06% cold throughput against its matched control.
It reached 48.86 / 48.31% of the 672.16 GB/s copy median.

Across 50 matched R2/R5 cases, 10 had higher cold medians in both orders. 12 had higher warm medians in both orders.
Of these cases, routed M=64 FP16 gate/up had the largest absolute cold and warm increases against the branch's `rates` control.
Cold medians rose by 20.48 / 17.41 µs (4.56 / 3.85%). Warm medians rose by 20.48 / 18.27 µs (4.59 / 4.07%).
The runs did not measure the cause.

The two profiles produced 400 observations. All 200 comparisons returned identical BF16 output words.
The timing scope used up to 1,259.0 MiB of host memory. The highest sampled GPU memory was 835 MiB.
[Full timing and energy tables](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/final-timings/sweeps.md) · [Raw R3/R4 events and power](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/paired-wave4/pair-34.json) · [Raw R2/R5 events and power](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/paired-wave4/pair-25.json) · [All paired deltas](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/final-timings/sweep-deltas.tsv)

The final GPU evidence manifest has SHA-256 `b68aae8d3079c9d25732f14cc065991f84b06c2f5ea27e5faddfec16740bfaf2`.
[GPU evidence manifest](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/final-timings/gpu-evidence.sha256) · [Compiler log](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/wave4/ptxas.log) · [SASS](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/wave4/sass.log.gz) · [Register table](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/final-timings/kernels.tsv)

The dense RT=1 FP16 split kernel uses 75 registers and admits three blocks per SM for both profiles.
At RT=2, R3/R4 uses 90 registers and the four-rate kernel uses 80. Both admit two blocks per SM.
The dense R3/R4 RT=4 FP16 split kernel uses 128 registers and admits two blocks per SM.
Its unsplit kernel uses 152 registers. All 51 compiled kernels have zero stack bytes, spill stores and spill loads.
Routed R3/R4 RT=1 FP16 down uses 75 registers and admits three blocks per SM. [Occupancy records](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/wave4/occupancy.json)

The last routed trial specialized the singleton kernel for one K part.
R3/R4 M=4 cold time rose from 346.11 to 347.14 µs in both orders. The branch retains the previous singleton kernel.
[Singleton trial](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/singleton-full-paired/pair-34.json) · [Small dense trial](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/dense-small-paired/pair-34.json)
[RT=2 R3/R4 trial](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/dense-rt2-paired/pair-34.json) · [RT=2 R2/R5 trial](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/dense-rt2-paired/pair-25.json)

The intermediate RT=1 build improved M=1, 4 and 8, but R3/R4 dense M=16 FP16 remained 1.02 µs slower warm in both orders.
The RT=2 split trial improved M=9 and M=16 in both orders and both profiles. [Intermediate paired data](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/publication/paired.tsv)

The strict-CUDA timing run passed 391 tests. All 391 allocated on the RTX 3080.
Both workers verified the detached source. The controller recorded zero failures, skipped tests and uncollected modules.
[Timing population](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/wave4/surface.json) · [Branch-head population](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/published-head/surface.json) · [Branch-head CUDA log](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/published-head/cuda.log)

The branch-head CPU check covers the four Bazel targets, generated BUILD files, source import edges and whitespace.
[BuildBuddy verdict](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/published-cpu/client.log) · [Executor actions](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/published-cpu/execution.json) · [Graph check](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/published-cpu/graph.log)

The final CUDA source has SHA-256 `49ada86cfb84a056835943c1e1bd40e607dbd7ce90892308c818ffaa570622ea`.
[Source hashes](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/wave4/source.sha256) · [Complete archive manifest](/mnt/shared/flux-jobs/tessera-sm86-wave4-O5rRg0wE/archive.sha256)
