# Two-term E4M3 projection on the RTX 3080

The standalone Ampere register-direct kernel consumes both E4M3 activation terms for every dense row and every sorted route.
Four routes share eight MMA columns. Each route uses the same decoded weights for its high and low dots.
This measurement covers projection from quantized inputs through BF16 output. It excludes activation quantization, model serving, and teacher KL.

## Correctness

The pre-fix probe used master `785644d5b269b04123fe0ae8369acddb1eb219a3` with the changed test file.
The production file hashes match the Wave 3 receipt.
The dense and routed graph probes reported `residual changed 0/5 active rows` through `residual changed 0/64 active rows`.
Separate probes caught signed-zero loss and the unsupported PyTorch 2.6 CUDA negation of an E4M3 negative view.

The boundary checks use the same seeded rows at M = 1, 4, 5, 8, 9, 16, 17, 32, 33, and 64.
They capture both K schedules, mutate each residual operand in place, and compare each result with an independent projection.
The eager matrix also checks mixed experts, sorted scatter, route weights, clipping, and every supported rate pair.
The frozen Z and S probes compare BF16 output bits. S has high scale bits `0x00000092` and low scale bits `0x00000000`.
The fused cancellation probe distinguishes an FP32 FMA from a separately rounded low multiply.

## Matched projection cost

The dense case has one expert. The routed case uses eight routes per token over 32 experts.
Gate/up has K = 4096 and 1024 output columns. Down has K = 1024 and 4096 output columns.
Each expert splits its wire evenly between R3 and R4.
The two arms share the eight live weight allocations, the route order, the high activation, its scale, and the weights for output routes.
The persistent weight and table delta is 0 B. The low activation, split partials, and route worklists are workspace.

The job holds the RTX 3080 lock for both arms. Each CUDA graph captures a complete projection with automatic split selection.
Each cell runs in T1/T2 order and then in T2/T1 order.
CUDA events time 21 warm and 21 cold replays per arm per order. A 64 MiB device copy precedes each cold timing interval.
Each arm warms board power for at least 1.25 seconds. A separate warm replay loop integrates NVML board power for at least 1.25 seconds.
Work per joule counts input tokens per board joule, including all eight routes in each routed token.

The GPU was a GeForce RTX 3080 with 68 SMs and 10 GiB of device memory. The driver was 550.163.01.
The measured weight allocations for dense gate/up and down were 3,725,588 B and 1,869,652 B.
The 32-expert allocations were 119,218,816 B and 59,828,864 B.

Each pair gives T1 / T2. Latency is the median of 42 event samples. Power and tokens/J use the total energy across both orders.

| Routes | Projection | M | Warm µs | Cold µs | Board W | Tokens/J | Registers/thread | Resident CTAs/SM | Dynamic shared KiB | K parts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | Gate/up | 1 | 25.6 / 26.6 | 27.6 / 28.7 | 269.9 / 270.3 | 154.7 / 148.4 | 100 / 100 | 2 / 2 | 32 / 32 | 17 / 17 |
| Dense | Gate/up | 4 | 28.7 / 29.7 | 30.7 / 31.7 | 268.9 / 270.9 | 557.8 / 527.9 | 100 / 100 | 2 / 2 | 32 / 32 | 17 / 17 |
| Dense | Gate/up | 8 | 32.8 / 37.9 | 34.8 / 39.9 | 262.5 / 264.3 | 998.1 / 847.0 | 100 / 126 | 2 / 2 | 32 / 34 | 17 / 17 |
| Dense | Gate/up | 16 | 43.0 / 46.1 | 46.1 / 51.2 | 243.0 / 246.0 | 1590.8 / 1476.8 | 124 / 158 | 2 / 1 | 34 / 36 | 17 / 8 |
| Dense | Gate/up | 32 | 41.0 / 61.4 | 43.0 / 65.5 | 256.1 / 277.6 | 3236.1 / 1937.2 | 128 / 158 | 2 / 1 | 32 / 36 | 8 / 4 |
| Dense | Gate/up | 64 | 53.2 / 98.3 | 56.3 / 101.4 | 301.1 / 297.5 | 4131.5 / 2223.7 | 128 / 158 | 2 / 1 | 32 / 36 | 4 / 2 |
| Dense | Down | 1 | 20.5 / 20.5 | 20.5 / 20.5 | 251.4 / 254.5 | 241.8 / 232.0 | 124 / 125 | 2 / 2 | 16 / 16 | 4 / 4 |
| Dense | Down | 4 | 20.5 / 20.5 | 21.5 / 21.5 | 258.7 / 263.2 | 903.1 / 852.0 | 124 / 125 | 2 / 2 | 16 / 16 | 4 / 4 |
| Dense | Down | 8 | 20.5 / 21.5 | 21.5 / 23.6 | 262.3 / 264.1 | 1705.9 / 1526.6 | 124 / 97 | 2 / 2 | 16 / 18 | 4 / 4 |
| Dense | Down | 16 | 22.5 / 26.6 | 24.6 / 31.6 | 258.9 / 273.2 | 3026.3 / 2312.1 | 97 / 127 | 2 / 2 | 18 / 20 | 4 / 4 |
| Dense | Down | 32 | 30.2 / 35.8 | 34.8 / 38.9 | 263.8 / 312.6 | 4278.9 / 3059.3 | 126 / 127 | 2 / 2 | 20 / 20 | 4 / 2 |
| Dense | Down | 64 | 38.9 / 48.1 | 41.3 / 51.2 | 298.4 / 345.1 | 5774.9 / 4056.3 | 126 / 127 | 2 / 2 | 20 / 20 | 2 / 1 |
| Routed | Gate/up | 1 | 104.4 / 105.5 | 107.5 / 108.5 | 348.7 / 348.7 | 28.1 / 27.5 | 100 / 100 | 2 / 2 | 32 / 32 | 2 / 2 |
| Routed | Gate/up | 4 | 383.0 / 390.1 | 387.0 / 392.7 | 348.9 / 349.1 | 29.9 / 29.6 | 100 / 100 | 2 / 2 | 32 / 32 | 1 / 1 |
| Routed | Gate/up | 8 | 388.1 / 398.3 | 390.6 / 399.4 | 348.8 / 348.4 | 59.3 / 58.3 | 100 / 100 | 2 / 2 | 32 / 32 | 1 / 1 |
| Routed | Gate/up | 16 | 392.2 / 400.4 | 394.2 / 402.4 | 348.3 / 348.7 | 117.8 / 115.3 | 100 / 100 | 2 / 2 | 32 / 32 | 1 / 1 |
| Routed | Gate/up | 32 | 399.4 / 440.0 | 400.4 / 443.8 | 348.5 / 348.7 | 230.9 / 208.8 | 100 / 126 | 2 / 2 | 32 / 34 | 1 / 1 |
| Routed | Gate/up | 64 | 444.9 / 654.8 | 447.0 / 667.6 | 349.3 / 350.6 | 416.3 / 279.7 | 124 / 158 | 2 / 1 | 34 / 36 | 1 / 1 |
| Routed | Down | 1 | 60.4 / 71.7 | 64.5 / 74.8 | 348.1 / 349.5 | 49.1 / 40.8 | 128 / 80 | 2 / 3 | 32 / 32 | 1 / 1 |
| Routed | Down | 4 | 212.0 / 215.0 | 217.1 / 218.1 | 348.5 / 348.5 | 54.7 / 53.7 | 128 / 80 | 2 / 3 | 32 / 32 | 1 / 1 |
| Routed | Down | 8 | 215.0 / 221.2 | 221.2 / 226.3 | 348.7 / 348.3 | 107.3 / 103.8 | 128 / 80 | 2 / 3 | 32 / 32 | 1 / 1 |
| Routed | Down | 16 | 218.2 / 227.8 | 224.3 / 231.4 | 348.6 / 348.4 | 212.6 / 204.2 | 128 / 80 | 2 / 3 | 32 / 32 | 1 / 1 |
| Routed | Down | 32 | 222.4 / 267.3 | 228.4 / 272.4 | 348.9 / 350.8 | 414.4 / 342.8 | 128 / 98 | 2 / 2 | 32 / 34 | 1 / 1 |
| Routed | Down | 64 | 267.3 / 348.4 | 270.3 / 352.3 | 351.0 / 350.3 | 688.6 / 523.5 | 98 / 125 | 2 / 2 | 34 / 36 | 1 / 1 |

At M = 64, dense gate/up took 98.3 µs with T2 and 53.2 µs with T1.
The paired kernel used 158 registers per thread and admitted one CTA per SM.
The widened T1 split kernel used 128 registers per thread and admitted two CTAs per SM.
At M = 4, routed gate/up took 390.1 µs with T2 and 383.0 µs with T1.
Both kernels admitted two CTAs per SM.

## Receipts

The receipt root is `/mnt/shared/flux-jobs/prismaquant-tessera-2172-m7hcDmTL/`.
The benchmark used source commit `6d2eec8157df35a482dde3e92a3dd7ab7133e49a`.
The measured CUDA source has SHA-256 `6d9c36c30adeea38c0ddc4e9aef4d9724b922d14bed3fdd609e3abe60130024e`.

| Receipt under the root | Contents |
|---|---|
| `red/cuda.log`, `extra-red/cuda.log` | Master failure lines for missing terms, signed zero, fused cancellation, and typed negative views |
| `bench/bench.json`, `bench/bench.py` | Event samples, launch counts, durations, board power samples, launch geometry, and benchmark code |
| `compact/ptxas.log`, `compact/sass.log.gz` | All 68 sm_86 entry points. Maximum stack frame, spill stores, and spill loads were zero bytes. SASS contained zero LDL and zero STL instructions. |
| `compact/resources.log`, `compact/occupancy.json` | Loaded library resources and CUDA occupancy queries. Every single-term capacity entry matched Wave 3. |
| `parity/summary`, `parity/master.json`, `parity/head.json` | Split counts and BF16 hashes for matched single-term FP16 and E4M3 projections |
| `final/surface.json`, `final/cuda.log`, `final/summary` | Branch-head RTX 3080 population, detached source verification, and compiler checks |
| `static/`, `bb/client.log`, `bb/buildbuddy.log` | Static checks and uncached BuildBuddy invocation |
