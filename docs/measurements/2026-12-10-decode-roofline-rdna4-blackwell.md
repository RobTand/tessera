# Decode roofline audit: RDNA4 (gfx1201) live, Blackwell (sm_120/sm_121) static, and FP32 epilogue scale folding

Tracking issue: [#2911](https://github.com/RobTand/tessera/issues/2911). Counter defect found here: [#2915](https://github.com/RobTand/tessera/issues/2915).
Base: `staging/exl3v2-parity` at `e9e959e00ca3f80669c2bf38c7fc62ceedeb6378`.
Harness commits: `20e090ae305dc8fb19c5c6597b06fd9dc6618df5` (`experiments/bench_rdna_decode_roofline.py`) and `cd9cbf52b` (cold copies must own their storage).
Receipts: `docs/measurements/2026-12-10-decode-roofline-rdna4-blackwell/` (sha256 list in section 9).

## 1. Result

**No kernel changed.** Phase 2 has no admissible change on any audited lane:

1. **W4A8 (`rdna_regdirect`), W4A16 (`rdna_regdirect_bf16`), all four CUDA files and the two Triton window kernels** already apply every per-channel and per-row scale once, in the FP32 epilogue, after the K-loop. Their K-loops contain no scale multiply. This is the ExLlamaV3 shape that #2911 asks for. The RDNA lanes were checked in compiled gfx1201 ISA (section 4.3). The CUDA and Triton files were checked at source level only (section 6).
2. **W4A4 (`rdna_regdirect_a4`)** is the only lane with scale work in its K-loop. It scales each FP16 operand by its group-16 UE4M3 scale before `v_wmma_f32_16x16x16_f16`. These scales change every 16 K. One gfx1201 WMMA covers exactly one group, so no per-output FP32 epilogue can hold them. The only other placement is a per-WMMA FP32 rescale of an FP8 WMMA result (the `a4_mode="grouped"` form of `rdna_window`). By a source count (not measured), it needs a zeroed accumulator, eight FMAs and eight per-row scales per WMMA, against four `v_pk_mul_f16` per operand today. It is also not bit-exact with the current lane. Removing all A4 scale work in an ablation made the 20 measured rows **1.097–1.189x** faster (geomean **1.144x**, section 5). That measures these instructions at these shapes; it is not a bound on other implementations.
3. **GDDR6 bandwidth does not set decode time at these shapes, and a fixed per-call cost is a large term.** Each regdirect lane fits a fixed intercept plus a marginal byte rate, and the marginal rate is almost the same cold and hot (section 4.2). At 2048x2048 M=1 the fitted intercept is 55% of the W4A8 call, 38% of W4A16 and 46% of W4A4. W4A8 also pays a separate `reduce_splits` dispatch with a median 3.44 µs gap in front of it (section 3). These timings do not identify which instructions limit the marginal rate; the counters that could are dead (#2915).

**Receipts the brief asked for that this report does not have:**

- **VALU/WMMA/VMEM issue utilization, the stall breakdown, L2 hit rate, and measured occupancy: not measured.** On `celestia`, `rocprofv3` returns 0 for every SQ instruction counter, every GL2C counter, and every derived counter. Only `SQ_WAVES`, `SQ_BUSY_CYCLES` and `GRBM_GUI_ACTIVE` work (#2915, `counter_liveness.txt`). The same holds for the standalone HIP test binary with no torch in the process. The cause is a hypothesis (`kernel.perf_event_paranoid = 4`, rootless container), not tested, because the test needs a host change. In their place this report uses cold/hot latency fits, ablation ceilings and static K-loop instruction counts.
- **No live Blackwell measurement.** The brief keeps the Sparks off limits. Section 7 queues the GB10 `ncu` commands. Their metric and section names are not checked on a device.
- **No SASS.** The `sm_121` compile harness writes under `/mnt/shared`, which the brief does not allow. The CUDA audit is source level.
- **No before/after kernel receipts**, because no kernel changed. The ISA gates ran once at head as a baseline (section 4.4).
- No live `grouped` against `folded` A/B on the E2M1 window lane: only its VGPR counts were compared.

## 2. Hardware and toolchain

| Item | Value | Source |
|---|---|---|
| GPU | AMD Radeon RX 9070 XT, `gfx1201`, wave32, 64 CUs (32 WGPs) | `rocminfo`, `torch.cuda.get_device_properties` |
| Caches | L2 8192 KB, L3 (MALL) 65536 KB | `rocminfo` (`device_info.txt`) |
| Memory | GDDR6, 256-bit, 16304 MB, top MCLK level 1258 MHz | `amd-smi static --vram --bus --clock` (`device_info.txt`) |
| Derived peak | 1258 MHz x 16 transfers per MCLK x 256 bit / 8 = **644 GB/s**. The x16 factor is the GDDR6 convention that AMD MCLK reporting uses. It is not read from the device. | derived |
| Measured stream ceiling | 1 GiB device copy (read + write): **528.1 GB/s** in the sweep session, 546.9 GB/s in the final smoke session | `bench_head.json`, `final_smoke.json` |
| Board power | `hwmon` `power1_average` of the GPU, through `bench_rdna_suite.sensor` | |
| Image | `72394e46f616` = `192.168.1.107:5000/prismaquant/vllm-rocm:0.30.0.dev0-rocm714-gfx1201` | `podman images` |
| Compiler | HIP 7.14.60850, AMD clang 23.0.0git `f30ae3e6` | `hipcc --version` |
| Runtime | torch `2.11.0+rocm7.2.4.git5fbd98f3` (`torch.version.hip` `7.2.53211`) | |
| Profiler | `rocprofv3` from the same image | |

Every `celestia` run held `flock /tmp/celestia_gpu.lock` across the idle check, the run and the after-check. Each one printed `kfd_processes_pre=0` and `kfd_processes_post=0`. Correctness and timing runs set `ROCPROFILER_REGISTER_ENABLED=0`. Only `rocprofv3` runs left it unset. The trees were shared clones in a sibling directory, `/home/rob/.cache/tessera-amd-t2911/`, not in `/home/rob/.cache/tessera-amd-work` itself, and not in `/home/rob/tessera`. The work tree `/home/rob/.cache/tessera-amd-work` stayed at `status_entries=0`. The sibling trees were removed at the end. Outputs went to tmpfs `/tmp/t2911`. No byte went to `/mnt/shared`.

## 3. Method

**Cold-cache rows.** `bench_rdna_suite.py` repeats one weight copy, so the weights stay in the 8 MiB L2 or the 64 MiB L3, and its eager launches set the rate below about 100 µs. The first smoke row read 113 µs both cold and hot for a 2 MiB GEMV, which is the Python launch rate. `experiments/bench_rdna_decode_roofline.py` fixes both:

- It builds each lane's fixture with `bench_rdna_suite.workload`. Then it clones the device tensors of the prepared weight (frozen dataclasses included) until the copies hold at least 256 MiB, four times the L3.
- Every copy runs once eagerly, and all outputs must have the same sha256. Since `6efcdca2c`, the weight planes of each copy (every device tensor but the lane's activation arguments, including `Window._native.tensors()`) must not share a storage with any earlier copy, and each copy must hold at least its priced weight bytes in storages of its own. Each row records those unique weight bytes. `storage_smoke.json` is the positive and negative control at `6efcdca2c`: all four lanes pass with unique bytes equal to the priced bytes, and a copy forced to share the first copy's weights is refused on every lane. (`cd9cbf52b` had a weaker form: copy 0 only, and an allocator total that also counted activations.)
- `rdna_window` keeps its prepared planes in a native pybind object that the clone cannot copy. That check refused it, so its copies are new fixtures from the same seed. **The `rdna_window` rows of the main sweep (`bench_head.json`) shared most of their storage and were partly hot. They are replaced by `window_cold.json`**, which passed the weaker `cd9cbf52b` check; its copies are built the same way as in `storage_smoke.json`. The regdirect lanes pass that check too (`storage_check.json`), and their values there agree with the sweep within 0.71 µs.
- One HIP graph calls every copy once. That is the **cold** row. A second graph calls one copy 32 times. That is the **hot** row.
- Each row reports the median of 15 samples of 4 replays, then integrates board power over at least 2 s of cold replays.

Fixtures are synthetic: rate-4 trellis codes, window 12, one projection, as in `bench_rdna_suite`. Weight bytes are `prepared_bytes` of the lane, which includes seeds, tables and scales: 5.02 bits per weight for W4A8 and W4A16, and 2.51 bits per weight for the paired A4 wire. So compare lanes in weights per second, not in GB/s.

**Ablations (W4A4 only).** These are two scratch clones on `celestia`. Neither was committed. Their outputs are wrong by design.

- *full*: `operand()` returns the FP16 pairs unscaled. The scale-plane loads, the scale-table read, the UE4M3 LUT `__shfl` and the multiply are then dead code. It measures what these instructions cost at these shapes. It is not a bound on other implementations.
- *activation-only*: `activation_operand()` scales by `0x3c00` (1.0). The activation-scale loads and multiplies are dead, and the weight-side scaling stays.

Each arm ran in head, ablated, ablated, head order in one locked session.

**Static K-loop mix.** Each lane's standalone `tests/csrc/test_*.hip` was compiled to gfx1201 assembly with the gate flags (`-O2 -fno-fast-math -ffp-contract=off --offload-device-only -S`). The script `kloop_mix.py` (appendix) counts instruction classes in the basic blocks that contain `v_wmma`, together with each kernel's VGPR, SGPR, spill and static-LDS metadata.

**MoE rows.** The Qwen4-35B-A3B routed shapes (E=256, top_k=8, hidden 2048, intermediate 512, rate 4) came from `experiments/bench_rdna4_qwen4_roofline.py bench` under `rocprofv3 --kernel-trace`. That harness launches eagerly and reuses one routing per M, so these rows are a **screen**: kernel-only durations, with warm cache for the experts it re-touches. Calibration: on dense W4A8 2048x6144 M=1, the graph-replay time is 26.99 µs per call. The tracer gives 17.88 µs for `kernel` plus 1.52 µs for `reduce_splits` (`tracer_calibration.txt`, `tracer_calibration_bench.json`). Graph time minus kernel time is 7.59 µs per call. The paired intervals in the raw trace have medians of 3.44 µs from `kernel` end to `reduce_splits` start (80,484 pairs) and 3.40 µs from `reduce_splits` end to the next `kernel` start (80,447 pairs). The tracer excludes these gaps.

## 4. RDNA4 (gfx1201) roofline

### 4.1 Cold and hot latency, bandwidth and energy, B = 1, 4, 8, 16, 32

#### W4A8 (`rdna_regdirect`)

Source `bench_head.json`: commit `207dfba02`, dirty `False`, stream ceiling 528.1 GB/s.

| N x K | Weight bytes | Copies | M | Cold µs | Cold GB/s | % of copy ceiling | Hot µs | Board W | GFLOP/J |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048x2048 | 2,634,772 | 102 | 1 | 14.76 | 178.5 | 34% | 13.29 | 225.9 | 2.52 |
| 2048x2048 | 2,634,772 | 102 | 4 | 14.66 | 179.7 | 34% | 13.21 | 252.2 | 9.10 |
| 2048x2048 | 2,634,772 | 102 | 8 | 15.18 | 173.5 | 33% | 13.56 | 250.7 | 17.25 |
| 2048x2048 | 2,634,772 | 102 | 16 | 15.42 | 170.9 | 32% | 14.27 | 266.8 | 32.81 |
| 2048x2048 | 2,634,772 | 102 | 32 | 21.20 | 124.3 | 24% | 16.99 | 247.5 | 51.20 |
| 6144x2048 | 7,894,036 | 35 | 1 | 28.35 | 278.4 | 53% | 26.63 | 297.3 | 2.98 |
| 6144x2048 | 7,894,036 | 35 | 4 | 29.09 | 271.3 | 51% | 27.16 | 302.1 | 11.64 |
| 6144x2048 | 7,894,036 | 35 | 8 | 28.68 | 275.3 | 52% | 27.53 | 299.1 | 22.67 |
| 6144x2048 | 7,894,036 | 35 | 16 | 29.82 | 264.8 | 50% | 27.68 | 297.0 | 44.77 |
| 6144x2048 | 7,894,036 | 35 | 32 | 36.50 | 216.3 | 41% | 28.95 | 304.1 | 72.54 |
| 2048x6144 | 7,879,700 | 35 | 1 | 26.30 | 299.6 | 57% | 23.77 | 296.5 | 3.31 |
| 2048x6144 | 7,879,700 | 35 | 4 | 25.31 | 311.3 | 59% | 23.77 | 301.3 | 13.11 |
| 2048x6144 | 7,879,700 | 35 | 8 | 26.61 | 296.1 | 56% | 24.26 | 300.9 | 25.76 |
| 2048x6144 | 7,879,700 | 35 | 16 | 26.88 | 293.2 | 56% | 24.90 | 302.8 | 50.01 |
| 2048x6144 | 7,879,700 | 35 | 32 | 34.52 | 228.2 | 43% | 30.29 | 297.3 | 75.83 |
| 4096x2048 | 5,264,404 | 51 | 1 | 20.20 | 260.6 | 49% | 19.13 | 289.3 | 2.95 |
| 4096x2048 | 5,264,404 | 51 | 4 | 20.21 | 260.4 | 49% | 18.84 | 299.9 | 10.96 |
| 4096x2048 | 5,264,404 | 51 | 8 | 20.66 | 254.8 | 48% | 19.36 | 301.6 | 21.88 |
| 4096x2048 | 5,264,404 | 51 | 16 | 20.28 | 259.6 | 49% | 19.63 | 302.1 | 42.99 |
| 4096x2048 | 5,264,404 | 51 | 32 | 27.64 | 190.5 | 36% | 23.28 | 289.3 | 65.86 |

#### W4A16 (`rdna_regdirect_bf16`)

Source `bench_head.json`: commit `207dfba02`, dirty `False`, stream ceiling 528.1 GB/s.

| N x K | Weight bytes | Copies | M | Cold µs | Cold GB/s | % of copy ceiling | Hot µs | Board W | GFLOP/J |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048x2048 | 2,638,868 | 102 | 1 | 15.45 | 170.8 | 32% | 15.07 | 277.3 | 1.91 |
| 2048x2048 | 2,638,868 | 102 | 4 | 16.06 | 164.3 | 31% | 15.27 | 276.6 | 7.45 |
| 2048x2048 | 2,638,868 | 102 | 8 | 16.45 | 160.4 | 30% | 15.48 | 280.4 | 14.37 |
| 2048x2048 | 2,638,868 | 102 | 16 | 16.84 | 156.7 | 30% | 15.72 | 290.5 | 27.15 |
| 2048x2048 | 2,638,868 | 102 | 32 | 21.88 | 120.6 | 23% | 20.02 | 285.1 | 42.64 |
| 6144x2048 | 7,898,132 | 34 | 1 | 36.11 | 218.8 | 41% | 33.79 | 299.1 | 2.33 |
| 6144x2048 | 7,898,132 | 34 | 4 | 37.02 | 213.4 | 40% | 33.93 | 304.0 | 9.06 |
| 6144x2048 | 7,898,132 | 34 | 8 | 36.94 | 213.8 | 40% | 34.47 | 298.5 | 18.00 |
| 6144x2048 | 7,898,132 | 34 | 16 | 36.93 | 213.9 | 41% | 34.51 | 301.8 | 35.86 |
| 6144x2048 | 7,898,132 | 34 | 32 | 39.29 | 201.0 | 38% | 35.72 | 303.2 | 64.96 |
| 2048x6144 | 7,883,796 | 35 | 1 | 31.55 | 249.9 | 47% | 30.32 | 296.6 | 2.62 |
| 2048x6144 | 7,883,796 | 35 | 4 | 31.60 | 249.5 | 47% | 30.36 | 300.0 | 10.42 |
| 2048x6144 | 7,883,796 | 35 | 8 | 32.89 | 239.7 | 45% | 30.61 | 301.6 | 20.66 |
| 2048x6144 | 7,883,796 | 35 | 16 | 33.04 | 238.6 | 45% | 31.08 | 302.4 | 39.69 |
| 2048x6144 | 7,883,796 | 35 | 32 | 39.72 | 198.5 | 38% | 36.65 | 304.5 | 65.06 |
| 4096x2048 | 5,268,500 | 51 | 1 | 23.94 | 220.1 | 42% | 23.17 | 290.6 | 2.40 |
| 4096x2048 | 5,268,500 | 51 | 4 | 23.72 | 222.2 | 42% | 22.91 | 300.9 | 9.24 |
| 4096x2048 | 5,268,500 | 51 | 8 | 23.95 | 220.0 | 42% | 23.14 | 301.5 | 18.24 |
| 4096x2048 | 5,268,500 | 51 | 16 | 24.73 | 213.0 | 40% | 23.73 | 300.8 | 35.41 |
| 4096x2048 | 5,268,500 | 51 | 32 | 30.48 | 172.8 | 33% | 26.83 | 300.3 | 58.19 |

#### W4A4 (`rdna_regdirect_a4`)

Source `bench_head.json`: commit `207dfba02`, dirty `False`, stream ceiling 528.1 GB/s.

| N x K | Weight bytes | Copies | M | Cold µs | Cold GB/s | % of copy ceiling | Hot µs | Board W | GFLOP/J |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048x2048 | 1,315,880 | 204 | 1 | 15.08 | 87.3 | 17% | 14.53 | 252.2 | 2.23 |
| 2048x2048 | 1,315,880 | 204 | 4 | 15.09 | 87.2 | 17% | 14.40 | 271.4 | 8.15 |
| 2048x2048 | 1,315,880 | 204 | 8 | 15.51 | 84.8 | 16% | 15.03 | 275.5 | 15.54 |
| 2048x2048 | 1,315,880 | 204 | 16 | 16.17 | 81.4 | 15% | 15.45 | 289.1 | 28.60 |
| 2048x2048 | 1,315,880 | 204 | 32 | 27.58 | 47.7 | 9% | 24.65 | 254.3 | 38.11 |
| 6144x2048 | 3,937,320 | 69 | 1 | 32.85 | 119.8 | 23% | 31.95 | 296.7 | 2.57 |
| 6144x2048 | 3,937,320 | 69 | 4 | 33.23 | 118.5 | 22% | 32.63 | 299.9 | 10.04 |
| 6144x2048 | 3,937,320 | 69 | 8 | 33.88 | 116.2 | 22% | 33.10 | 301.5 | 19.66 |
| 6144x2048 | 3,937,320 | 69 | 16 | 34.03 | 115.7 | 22% | 34.20 | 301.7 | 38.56 |
| 6144x2048 | 3,937,320 | 69 | 32 | 44.70 | 88.1 | 17% | 42.52 | 301.2 | 58.82 |
| 2048x6144 | 3,939,368 | 69 | 1 | 28.63 | 137.6 | 26% | 27.91 | 297.9 | 2.83 |
| 2048x6144 | 3,939,368 | 69 | 4 | 29.22 | 134.8 | 26% | 28.46 | 300.1 | 11.21 |
| 2048x6144 | 3,939,368 | 69 | 8 | 29.79 | 132.2 | 25% | 29.00 | 302.2 | 22.19 |
| 2048x6144 | 3,939,368 | 69 | 16 | 30.51 | 129.1 | 24% | 29.46 | 304.3 | 42.20 |
| 2048x6144 | 3,939,368 | 69 | 32 | 45.73 | 86.2 | 16% | 44.32 | 302.3 | 57.04 |
| 4096x2048 | 2,626,600 | 103 | 1 | 22.31 | 117.8 | 22% | 21.50 | 290.0 | 2.62 |
| 4096x2048 | 2,626,600 | 103 | 4 | 22.41 | 117.2 | 22% | 21.52 | 303.8 | 9.82 |
| 4096x2048 | 2,626,600 | 103 | 8 | 22.72 | 115.6 | 22% | 22.14 | 301.8 | 19.35 |
| 4096x2048 | 2,626,600 | 103 | 16 | 23.51 | 111.7 | 21% | 22.49 | 300.6 | 37.60 |
| 4096x2048 | 2,626,600 | 103 | 32 | 32.29 | 81.3 | 15% | 30.77 | 303.5 | 54.60 |

#### E4M3 window (`rdna_window`)

Source `window_cold.json`: commit `6aa1059f6`, dirty `False`, stream ceiling 525.9 GB/s.

| N x K | Weight bytes | Copies | M | Cold µs | Cold GB/s | % of copy ceiling | Hot µs | Board W | GFLOP/J |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048x2048 | 2,126,336 | 127 | 1 | 109.69 | 19.4 | 4% | 98.29 | 179.8 | 0.44 |
| 2048x2048 | 2,126,336 | 127 | 4 | 109.53 | 19.4 | 4% | 97.93 | 182.8 | 1.72 |
| 2048x2048 | 2,126,336 | 127 | 8 | 109.78 | 19.4 | 4% | 98.02 | 184.5 | 3.37 |
| 2048x2048 | 2,126,336 | 127 | 16 | 110.05 | 19.3 | 4% | 98.40 | 188.3 | 6.66 |
| 2048x2048 | 2,126,336 | 127 | 32 | 113.92 | 18.7 | 4% | 102.28 | 196.6 | 12.34 |
| 6144x2048 | 6,337,024 | 43 | 1 | 211.05 | 30.0 | 6% | 198.09 | 222.9 | 0.55 |
| 6144x2048 | 6,337,024 | 43 | 4 | 209.57 | 30.2 | 6% | 196.51 | 223.9 | 2.19 |
| 6144x2048 | 6,337,024 | 43 | 8 | 211.88 | 29.9 | 6% | 199.68 | 225.6 | 4.32 |
| 6144x2048 | 6,337,024 | 43 | 16 | 212.13 | 29.9 | 6% | 201.94 | 229.2 | 8.49 |
| 6144x2048 | 6,337,024 | 43 | 32 | 219.93 | 28.8 | 5% | 214.87 | 236.6 | 15.67 |
| 2048x6144 | 6,354,432 | 43 | 1 | 299.81 | 21.2 | 4% | 280.02 | 191.7 | 0.45 |
| 2048x6144 | 6,354,432 | 43 | 4 | 301.36 | 21.1 | 4% | 279.02 | 191.7 | 1.80 |
| 2048x6144 | 6,354,432 | 43 | 8 | 301.52 | 21.1 | 4% | 288.82 | 192.8 | 3.57 |
| 2048x6144 | 6,354,432 | 43 | 16 | 301.70 | 21.1 | 4% | 287.48 | 196.8 | 6.96 |
| 2048x6144 | 6,354,432 | 43 | 32 | 311.14 | 20.4 | 4% | 289.21 | 204.2 | 13.04 |
| 4096x2048 | 4,231,680 | 64 | 1 | 114.78 | 36.9 | 7% | 116.90 | 243.8 | 0.61 |
| 4096x2048 | 4,231,680 | 64 | 4 | 115.01 | 36.8 | 7% | 118.86 | 245.6 | 2.43 |
| 4096x2048 | 4,231,680 | 64 | 8 | 114.99 | 36.8 | 7% | 118.64 | 241.7 | 4.86 |
| 4096x2048 | 4,231,680 | 64 | 16 | 115.47 | 36.6 | 7% | 113.71 | 250.0 | 9.33 |
| 4096x2048 | 4,231,680 | 64 | 32 | 121.46 | 34.8 | 7% | 117.57 | 267.0 | 16.89 |

### 4.2 Fixed intercept plus marginal rate

A least-squares line of latency against weight bytes over the four shapes, for each lane and M (`latency_fit.txt`):

| Lane | M | Fixed µs (cold) | Marginal GB/s cold / hot | R² cold | Marginal Gweights/s (cold) |
|---|---|---:|---|---:|---:|
| W4A8 | 1 / 4 / 8 / 16 | 8.07 / 8.04 / 8.58 / 8.19 | 413 / 440, 414 / 425, 417 / 423, 397 / 433 | 0.94–0.98 | ≈ 658 at M=1 |
| W4A8 | 32 | 13.69 | 364 / 416 | 0.984 | |
| W4A16 | 1 / 4 / 8 / 16 | 5.89 / 6.20 / 6.37 / 7.17 | 284 / 308, 283 / 308, 280 / 305, 286 / 306 | 0.94–0.97 | ≈ 452 at M=1 |
| W4A16 | 32 | 12.93 | 297 / 320 | 0.999 | |
| W4A4 | 1 / 4 / 8 / 16 | 6.95 / 6.66 / 6.89 / 7.78 | 166 / 169, 161 / 161, 159 / 162, 162 / 158 | 0.95–0.97 | ≈ 530 at M=1 |
| W4A4 | 32 | 16.86 | 143 / 135 | 0.948 | |
| E4M3 window | all | no fit (R² 0.70–0.77); time grows with K, not with bytes | 25.7–26.6 / 26.2–28.3 | | |

Readings:

- **The marginal rate is the same cold and hot**, within 0–10%. A cache-resident replay barely moves faster, so GDDR6 bandwidth does not set the marginal rate. Which instructions do is not measured (#2915). The best marginal rate (W4A8, about 413 GB/s) is 78% of the copy ceiling. No lane reaches that ceiling.
- **A fixed intercept of 6–8 µs per call is a large term at decode shapes.** At 2048x2048 M=1 it is 55% of the W4A8 call (8.07 of 14.76 µs), 38% of W4A16 (5.89 of 15.45 µs) and 46% of W4A4 (6.95 of 15.08 µs). For W4A8 it includes the separate `reduce_splits` dispatch (1.52 µs) and the paired gaps around it (medians 3.44 and 3.40 µs, section 3, one calibration row).
- **M=32 is a tile-count step on every lane** (16 → 32 rows is a second M tile). The fixed cost rises by 5–10 µs.
- So the headline "% of copy ceiling" in 4.1 (24–59% for the regdirect lanes at M ≤ 16) is in large part the fixed intercept at small shapes. It is not a bandwidth shortfall that scale folding could close.

### 4.3 Static K-loop instruction mix, VGPRs, spills, LDS (compiled gfx1201 ISA)

Basic blocks that contain `v_wmma`, `L = 12`, from `mix_rdna_regdirect.json`, `mix_rdna_regdirect_bf16.json`, `a4_mix_*.json`:

| Kernel | VGPR | SGPR | Spills | Static LDS | WMMA | Scale ops in K-loop (`v_pk_mul_f16` / `v_mul_f16` / FP32 mul or FMA) | `v_perm` | DPP | `ds_read` | All opcodes (incl. `s_delay_alu`, branches) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| W4A8 `kernel<12,1,1,1>` | 102 | 82 | 0 | 0 | 9 (rates 1–8, plus the separate final step of the pipelined rate-4 loop) | 0 / 0 / 0 | 78 | 72 | 72 | 916, summed over all nine blocks |
| W4A8 `kernel<12,1,1,2>` | 135 | 82 | 0 | 0 | 18 | 0 / 0 / 0 | 78 | 72 | 72 | 821 |
| W4A8 `kernel<12,2,1,1>` | 123 | 82 | 0 | 0 | 18 | 0 / 0 / 0 | 156 | 144 | 144 | 1753 |
| W4A16 `kernel<1,1,1,false,false>` | 112 | 78 | 0 | 0 | 9 | 0 / 0 / 0 | 0 | 0 | 0 | 178 |
| W4A16 `kernel<2,1,1,false,false>` | 123 | 76 | 0 | 0 | 18 | 0 / 0 / 0 | 0 | 0 | 0 | 134 |
| W4A4 `dense_kernel<12,1,1,1>` head | 67 | 72 | 0 | 0 | 1 | **8** / 0 / 0 | 16 | 2 | 5 | **133** |
| W4A4 same, activation-scale ablation | 67 | 70 | 0 | 0 | 1 | **4** / 0 / 0 | 16 | 2 | 4 | 118 |
| W4A4 same, full scale ablation | 64 | 68 | 0 | 0 | 1 | **0** / 0 / 0 | 16 | 2 | 4 | 104 |
| W4A4 `dense_kernel<12,2,1,2>` head | 125 | 80 | 0 | 0 | 4 | 16 / 0 / 0 | 32 | 4 | 10 | 237 |
| W4A4 same, full scale ablation | 117 | 72 | 0 | 0 | 4 | 0 / 0 / 0 | 32 | 4 | 8 | 189 |

In the A4 MT1 loop, the scale path costs 29 of 133 opcodes per WMMA (133 → 104 in the full ablation): 8 `v_pk_mul_f16`, 1 LDS scale-table read, 1 scale global load, 1 `ds_bpermute` (the LUT `__shfl`), 5 waits, 9 other VALU and 4 `s_delay_alu`. It also costs 3 VGPRs. The W4A8 blocks spend their VALU on the trellis window (`v_perm`, DPP shifts, LDS table reads). The 916 is a sum over all rates, so its average per WMMA (≈ 102) is not the rate-4 loop that section 4.1 timed. No W4A8 block holds scale arithmetic to move.

The same metadata gives the window lane (`rdna_window_isa.py`, `window_isa_table.txt`). For E2M1 (family 2), the `grouped` form (FP8 WMMA plus a per-group FP32 FMA) uses more VGPRs than `folded` in four of five variants: single MT4 188 vs 154, single MT2 109 vs 104, pair MT2 140 vs 132, pair MT1 94 vs 93. Single MT1 is the exception: grouped 77, folded 78. That is the only measured cost of the per-WMMA FP32 rescale form on this target. The VALU estimate in section 1 is from source, not measured.

### 4.4 ISA and parity gates at head (baseline; no kernel changed)

`tests/csrc/check_rdna_regdirect.py gfx1201`, `check_rdna_regdirect_a4.py --target gfx1201` and `check_rdna_regdirect_bf16.py --target gfx1201`, live, one locked session, all exit 0. The logs are in the receipt directory, and each script's JSON-free verdict is its `PASS` line, read here:

```text
gate_a4.log:   PASS gfx1201: 180 producer variants passed the ISA and resource checks
               PASS dense and persistent Down, GateUp and GateQuant parity
               PASS 24318463 E2M1 nibbles and BF16 outputs
gate_bf16.log: PASS exact_comparisons=21223949 banded_comparisons=0 total_comparisons=21223949
gate_w4a8.log: L12 P1 NT1 MT4 dump=0 static=0 dynamic=4096  alu_blocks=8  resident_blocks=256
               L14 P2 NT2 MT2 dump=0 static=0 dynamic=32768 alu_blocks=9  resident_blocks=128
               PASS exact_comparisons=22832711 banded_comparisons=0 peak_bf16_ulps=0
```

Occupancy is from these planner lines, as resident blocks per device. It is not a measured counter. `readelf -d` on every JIT extension built in this session (`tessera_rdna_{quant,regdirect_e4m3,regdirect_bf16,regdirect_a4,window}_gfx1201_*.so`) shows 0 hipBLASLt `DT_NEEDED` entries (`dt_needed.txt`).

### 4.5 Qwen4-35B-A3B routed MoE, W4A8 (screen)

Kernel-only medians from the tracer (`moe_w4a8_kernel_trace.txt`). Weight bytes are the resident bytes of the experts the routing touched, from the harness's own `logical_bytes`:

| Projection | M | Kernel µs | Touched weight MiB | GB/s | TFLOP/s |
|---|---:|---:|---:|---:|---:|
| w13 (gate/up, P=2) | 1 | 38.80 | 10.0 | 271.3 | 0.865 |
| w13 | 4 | 126.02 | 40.2 | 334.1 | 1.065 |
| w13 | 8 | 208.68 | 69.0 | 346.8 | 1.286 |
| w13 | 16 | 377.32 | 130.5 | 362.7 | 1.423 |
| w13 | 32 | 695.60 | 213.3 | 321.6 | 1.544 |
| w2 (down) | 1 | 23.54 | 5.1 | 225.6 | 0.713 |
| w2 | 4 | 64.12 | 20.3 | 331.3 | 1.047 |
| w2 | 8 | 101.46 | 34.8 | 359.9 | 1.323 |
| w2 | 16 | 179.06 | 65.8 | 385.6 | 1.499 |
| w2 | 32 | 292.32 | 107.6 | 386.1 | 1.837 |

These rows exclude the `reduce_splits` dispatch and the gaps between dispatches. They also re-touch the same experts on every call, so rows below 64 MiB are warm. They are likely faster than a served step, which streams cold experts, but that was not measured. They are not a served result.

## 5. W4A4 scale ablations (live gfx1201, B = 1..32)

Each ablation is compared only with the head runs of its own session. Head drifted by up to 3.2 µs on one row between sessions, so a pooled comparison would mix that drift into the ratio. Full tables: `a4_ablation_pairs.md`.

| Ablation | Session order | Head / ablated, geomean over 20 rows | Range | GFLOP/J ablated / head |
|---|---|---:|---|---:|
| All A4 scale work removed | H C C H, head `a4_head_1/2`, commit `207dfba02` | **1.1436** | 1.097–1.189 | 1.181 |
| Activation-side scale removed | H A A H, head `a4_head_3/4`, commit `f0aa8e73b` | **1.0649** | 1.031–1.132 | 1.070 |

All runs bound to `rdna_regdirect_a4.cu` sha256 `2f505777b8de…` (head), `c8404ed2ae75…` (full ablation) and `1dcd8763ca69…` (activation ablation), as recorded in each JSON's `csrc` map.

What these ablations measured:

- **Removing all A4 scale work** made the 20 rows 1.097–1.189x faster (geomean 1.1436x), that is 8.8–15.9% less time (largest at 2048x6144 M=32). This is a measurement of these ablations at these shapes, not a ceiling over other implementations. A real change would keep the scale loads.
- **The FP32-epilogue form is not expected to recover it** (source count, not measured). The group scale changes every WMMA. Moving it after the WMMA needs, per WMMA and per (projection, M tile): a zeroed accumulator, 8 row scales (activation scales vary by output row), 8 multiplies with the column scale, and 8 FMAs. Today it costs 4 `v_pk_mul_f16` per operand, and the operand is shared across M tiles or projections. On `rdna_window` the grouped form already costs more VGPRs (section 4.3). It also changes the FP32 summation order, so the outputs would change. Which receipts and stamps that moves was not checked. ARCHITECTURE names a `gfx1201.wmma.rne.v1:folded_f16` arithmetic model, and `a4_mode` is a `rdna_window` argument, not one of this lane.
- **Removing only the activation-side scale** made the rows 1.031–1.132x faster (geomean 1.0649x), that is 3.0–11.7% less time. That half has one exact placement, in the producer, not the epilogue. See section 8.

## 6. Blackwell (sm_120 / sm_121) static audit (source level; nothing compiled)

I did not compile these files. The `sm_121` nvcc + SASS harness on x86 Flux writes its outputs under `/mnt/shared`, and the brief allows zero bytes there. This audit reads the K-loops and epilogues at source level. For `routed_fused_window.cu` it traces the B-tile path from the producer warps' `decode_rows` (`:740-783`: funnel shift, 14-bit mask, table lookup, byte pack) through shared memory to the consumer (`:1735-1806`: `ldmatrix`, `__byte_perm`, `mma.sync`). Neither side multiplies.

| File | K-loop operand path | Scale applied in the K-loop? | Where the scales are applied |
|---|---|---|---|
| `multi_term_nvfp4.cu` `projection` (`:538-558`), `routed_proj` (`:797`), `routed_proj_grouped` (`:999-1051`), `routed_proj_grouped_bk256` (`:1296-1347`) | raw E2M1 words and UE4M3 scale words into `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` | **No.** The tensor core applies the group-16 UE4M3 block scales as part of the MMA. | `wg` (weight global) and the activation global (`1/a`, FP64) in the epilogue: `:560-585`, `:1054-1140` |
| `regdirect_routed.cu` `rd_decode` (`:600-640`) and the window path (`:280-306`) | trellis window → E4M3 table bytes into `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` | **No** | `scaled()` lambda in the epilogue: `a_scale` per row, `wscale` per column, two-term `a_scale_lo` FMA (`:336-361`) |
| `routed_fused_window.cu` E4M3 / value kernels (`routed_fused_kernel`, `:923-2030`) | E4M3 bytes into `m16n8k32 e4m3` (`:587`), or exact `cvt.rn.f16x2.e4m3x2` (`:529`) into `m16n8k16 f16` (`:515-520`) | **No.** The row scales load once per item (`:1070-1090`). | epilogue `:1902-2018`, dense reduce `:2529-2532` |
| `routed_fused_window.cu` FP4 kernel (`routed_fused_fp4_kernel`, `:2940-3575`) | scale-plane nibbles → 16-entry UE4M3 LUT bytes (`:3304-3312`) into `kind::mxf4nvf4.block_scale` MMA (`:3448-3449`) | **No FP multiply.** The LUT step is a byte lookup. | weight/input ratio in the epilogue `:3534-3561`, `dense_reduce_fp4_kernel` `:3593-3594` |
| Triton `window_gemm.py` (dense) and `window_gemm_grouped.py` (routed) | decoded table values into `tl.dot(..., out_dtype=tl.float32)` (`window_gemm.py:211`, `window_gemm_grouped.py:192`) | **No** | `scale` and `a_scale` after `tl.dot` (`window_gemm.py:213-221`, `window_gemm_grouped.py:194-203`). The grouped E2M1 family has no Triton GEMM (`:282-284`) and is served by the CUDA FP4 kernel above. The folded row scale that ARCHITECTURE records for contract v37 is history; v59 removed it. |
| `window_gemv.cu` `window_gemv_kernel` (`consume_chunk`, `:187-230`) | scalar trellis decode → table value → `fmaf(v, x, acc)` (`:216`), which is the dot product | **No** | row scale once per output after the full K, `:403-412`, or in `scale_rows_inplace_kernel` `:612-618` |

**Verdict: nothing to hoist.** Every CUDA and Triton decode kernel already feeds raw decoded values (or native block-scaled FP4) to the MMA and folds the per-channel and global scales once, in FP32 or FP64, after accumulation. The theoretical instruction and register saving from epilogue folding is therefore **zero** on all of them. A Blackwell gain for #2911 would have to come from the trellis decode itself (shifts, shuffles, table loads per weight), the per-tile `__syncthreads`, or launch and reduce overhead. That needs the `ncu` capture below before anyone writes a patch.

## 7. Queued GB10 (`sm_121`) capture — run after v87 on `sparky` or `sparklina`

Not run. The CLI flags below are from the Nsight Compute command-line reference, and step 0 checks them on the device. On a host with one GB10, `--query-metrics` with no chip flag lists that device's metrics; `--chips gb10` is the form for a host without the device. GB10 has no `dram__*` counters (`experiments/ncu_window_gemv_target.py` docstring), so the DRAM fraction must come from wall time over a measured stream read, as on gfx1201.

Each kernel family gets its own kernel-name filter, its own narrow driver selection, and its own export. The M coverage is what each driver offers:

| Family | Kernel filter | Driver | M covered |
|---|---|---|---|
| `regdirect_routed` decode | `regex:^rd_decode` | `experiments/regdirect_stage1/run.sh` with `BENCH_NCU=1` | 1, 4, 8, 16, 32 |
| `routed_fused_window` E4M3 (D41 baseline) | `regex:^routed_fused_kernel` | same stage-1 harness, same export | 1, 4, 8, 16, 32 |
| `window_gemv` | `regex:^window_gemv_kernel` | `experiments/ncu_window_gemv_target.py --M` | 1, 4, 8 (the kernel serves M ≤ 8) |
| `multi_term_nvfp4` dense | `regex:^projection` | `test_packed_gemm[{terms}-{m}-{k}]` with terms 1, k 4096 | 1, 4, 8, 16 (the test has no M=32) |
| `multi_term_nvfp4` routed | `regex:^routed_proj` | `test_routed_moe_exact_parity[{terms}-{m}-2048-1792-8-4]` with terms 1 | 1, 4, 8 |
| `routed_fused_window` FP4 dense | `regex:^routed_fused_fp4_kernel` | `test_dense_forward_against_the_decode[{m}-random]` | 1, 7 |
| `routed_fused_window` FP4 routed | `regex:^routed_fused_fp4_kernel` | `test_gate_up_against_the_decode[1024-random]` | fixed by the test's routing |
| Triton `window_gemm`, BF16 (value) and E4M3 | `regex:^_window_gemm_kernel` | `test_fallback_bitwise_parity[{m}-{family}-2048-4096]` | 1, 8, 16 |

A pytest case launches its kernel only a few times (`test_packed_gemm` twice), so each pytest capture takes one launch with a small `SKIP`. The step-6 check fails by name if a selection captured nothing. The pytest ids follow pytest's stacked-`parametrize` order, with the innermost decorator's value first. Collect them once on the device (`pytest --collect-only -q`) before the captures. **M=32 is reached only by the stage-1 harness.** The other families need a dedicated driver at M=32, which does not exist yet.

```bash
# On a Spark, in the pinned serving image, through Flux, with one whole GPU.
set -euo pipefail
NCU=/opt/nvidia/nsight-compute/2025.3.1/ncu        # the path experiments/regdirect_stage1/run.sh uses
OUT=<job dir>; CHECKOUT=<checkout at the #2911 head>; cd $CHECKOUT
# 0. Check the CLI, metric and section names and the pytest ids on this device before any capture.
$NCU --version > $OUT/ncu-version.txt
$NCU --query-metrics > $OUT/query-metrics.txt
$NCU --list-sections > $OUT/sections.txt
python -m pytest --collect-only -q tests/test_multi_term_nvfp4_cuda.py tests/test_routed_fused_e2m1.py \
  tests/test_window_gemm.py > $OUT/collected.txt
SECTIONS="--section SpeedOfLight --section MemoryWorkloadAnalysis --section MemoryWorkloadAnalysis_Tables \
  --section ComputeWorkloadAnalysis --section WarpStateStats --section SchedulerStats --section InstructionStats \
  --section Occupancy --section LaunchStats --section SourceCounters --import-source yes"
cap() {  # cap <export name> <kernel regex> <command...>: one launch of the kernel, after SKIP launches (default 0)
  local name=$1 regex=$2; shift 2
  $NCU --target-processes all --kernel-name "$regex" --launch-skip "${SKIP:-0}" --launch-count 1 $SECTIONS \
    --export "$OUT/$name" --force-overwrite "$@" > "$OUT/$name.log" 2>&1
}
# 1. regdirect_routed rd_decode and routed_fused_kernel: the stage-1 harness (its own regex and one export).
BENCH_NCU=1 ORACLE_IMAGE=<image> experiments/regdirect_stage1/run.sh $CHECKOUT $OUT/stage1 \
  --modes 0,2 --profiles R1024 --ms 1,4,8,16,32 --check-ms 1
# 2. window_gemv.
for M in 1 4 8; do SKIP=2 cap window_gemv_M$M 'regex:^window_gemv_kernel' \
  python experiments/ncu_window_gemv_target.py --rows 2048 --cols 2048 --M $M --launches 10; done
# 3. multi_term_nvfp4 dense projection and routed projections.
for M in 1 4 8 16; do SKIP=1 cap nvfp4_dense_M$M 'regex:^projection' \
  python -m pytest -q -p no:cacheprovider "tests/test_multi_term_nvfp4_cuda.py::test_packed_gemm[1-$M-4096]"; done
for M in 1 4 8; do cap nvfp4_routed_M$M 'regex:^routed_proj' \
  python -m pytest -q -p no:cacheprovider "tests/test_multi_term_nvfp4_cuda.py::test_routed_moe_exact_parity[1-$M-2048-1792-8-4]"; done
# 4. routed_fused_window FP4, dense and routed.
for M in 1 7; do cap fp4_dense_M$M 'regex:^routed_fused_fp4_kernel' \
  python -m pytest -q -p no:cacheprovider "tests/test_routed_fused_e2m1.py::test_dense_forward_against_the_decode[$M-random]"; done
cap fp4_routed_q1024 'regex:^routed_fused_fp4_kernel' \
  python -m pytest -q -p no:cacheprovider "tests/test_routed_fused_e2m1.py::test_gate_up_against_the_decode[1024-random]"
# 5. Triton window_gemm, BF16 (value) and E4M3.
for F in value e4m3; do for M in 1 8 16; do cap triton_${F}_M$M 'regex:^_window_gemm_kernel' \
  python -m pytest -q -p no:cacheprovider "tests/test_window_gemm.py::test_fallback_bitwise_parity[$M-$F-2048-4096]"; done; done
# 6. Check: every export holds at least one launch of its own kernel, and the stage-1 export holds both kernels.
check() {  # check <export name> <kernel name substring>
  $NCU --import "$OUT/$1.ncu-rep" --page raw --csv --metrics gpu__time_duration.sum > "$OUT/$1.csv"
  grep -q "$2" "$OUT/$1.csv" || { echo "MISSING $2 in $1"; exit 1; }
}
for M in 1 4 8; do check window_gemv_M$M window_gemv_kernel; check nvfp4_routed_M$M routed_proj; done
for M in 1 4 8 16; do check nvfp4_dense_M$M projection; done
for M in 1 7; do check fp4_dense_M$M routed_fused_fp4_kernel; done; check fp4_routed_q1024 routed_fused_fp4_kernel
for F in value e4m3; do for M in 1 8 16; do check triton_${F}_M$M _window_gemm_kernel; done; done
check stage1/regdirect rd_decode; check stage1/regdirect routed_fused_kernel
echo "all exports hold their kernels"
```

Read from each capture: `sm__inst_executed_pipe_{fma,alu,fp16,tensor}` per warp; `smsp__average_warp_latency_issue_stalled_*` (long scoreboard against math pipe throttle against barrier); `lts__t_bytes` against `gpu__time_duration`; and the SourceCounters stall per K-loop line. A hoist is in scope only if the stall concentrates on a scale instruction. Section 6 found no scale instruction in any K-loop, so the expected result is that the stalls sit on the trellis decode lines.

## 8. Patch plan, not implemented (`needs-decision`, `measurement-needed`)

**Pre-scaled FP16 activations for W4A4 on gfx1201.** Today every wave rescales the same activation operand on every WMMA:

`e2m1 → FP16 pair`, then `× UE4M3 scale → FP16`. The scale comes from an LDS table or from the conversion.

E2M1 × UE4M3 is exact in FP16 (`docs/ARCHITECTURE.md:161`). A 2-bit E2M1 significand times a 4-bit UE4M3 significand has at most 6 significant bits, and the products span 2^-10 .. 2688, inside the FP16 normal range. So `rdna_quant.e2m1_group16_ue4m3_static` could write the scaled FP16 activations once per (row, group). The K-loop would then read FP16 operands directly. The operands are bit-identical, so the outputs are bit-identical. The activation-scale ablation measured **1.065x** geomean, 1.031–1.132x over the rows (section 5).

Costs and open questions:
- The activation operand read grows from 8 bytes + 1 scale byte to 16 bytes per lane per WMMA. That is L2-resident at M ≤ 32, but it may eat the gain.
- It changes the operand contract of the A4 custom ops (`tessera.rdna_regdirect_launch`), and so the serving contract (rule 6).

Who decides: Rob, because a published op signature moves. Prototype first: one A4 kernel variant with FP16 activations, measured H/V/V/H against head with this harness.

## 9. Receipts

**Branch** `exl3v2/t2911-decode-roofline-epilogue`, in order:
1. harness `20e090ae3`
2. storage check, first form `cd9cbf52b`
3. issue snapshot refresh `ca308d604`
4. report `c9bec551b`
5. pairwise storage check by weight plane `6efcdca2c`
6. report corrections after the R1 review (this file at the branch head)

`git diff e9e959e00 <head> -- src tests/csrc` is empty. Every measured run recorded the same `csrc` sha256 map for the 13 RDNA sources as `final_smoke.json`. The only exceptions are the two ablation arms, which differ in `rdna_regdirect_a4.cu` alone.

The sweep (`207dfba02`), the A4 session-2 arms and the tracer calibration (`f0aa8e73b`) ran WIP commits of the harness whose bench path is the code at `20e090ae3`. The squash removed only an unused `profile`/`summarize` mode and a directory glob. Those runs also passed a leading `bench` argument. `window_cold.json` and `storage_check.json` ran at `6aa1059f6`, whose tree equals `cd9cbf52b` in `experiments/` and `src/`. `storage_smoke.json` ran at `6efcdca2c` (script in the appendix).

**BuildBuddy** (`bbrun`, `--nocache_test_results --noremote_accept_cached`): first at `20e090ae3`, wrapper [`2f8e9cf6-a522-4878-8112-ce53e575c91d`](https://app.buildbuddy.io/invocation/2f8e9cf6-a522-4878-8112-ce53e575c91d) `bazelExitCode=OK`, child [`815af28a-264e-4529-851e-d2170f099f5a`](https://app.buildbuddy.io/invocation/815af28a-264e-4529-851e-d2170f099f5a) `bazelExitCode=SUCCESS`, `Executed 16 out of 16 tests: 16 tests pass`. The targets were `//tests:test_{research_selected_driver_imports,serve_lock,serve_wrapper_topk,ts5_bound_collision,ts5_serving_gates,directory_read_census,issue_refs,graph_impact}` and each `.bytes` variant. Later runs of the same 16 targets: `c9bec551b` child [`4b742ddf-07a5-45ca-96e8-4d5dd8216c79`](https://app.buildbuddy.io/invocation/4b742ddf-07a5-45ca-96e8-4d5dd8216c79) 16 of 16 pass. The handback records the run at the final head.

**Static checks:** `python3 -B tools/bazel/build_files.py --check` exit 0. `python3 -B tools/ci/graph_impact_tessera.py check --base origin/staging/exl3v2-parity`: `SCC max 1 → 1, new tests 0, new edges 2, 1 to a hub; 1 new sources inherit experiments fan-out 2%`, exit 0. The `U` figure moves with the staging ref (14.5% → 14.4% at first, 14.4% → 14.4% after staging advanced).

**Pre-fix failure lines:** none. No test was added and no kernel changed. The storage check is harness logic, not a test. Its first form failed on the window lane before the fix: `AssertionError: rdna_window: 126 copies allocated less than their 2126336-byte weights`. The pairwise form refuses a shared copy on every lane, for example `rdna_window: copy 1 shares a weight storage with an earlier copy` (`storage_smoke.json`).

**Caveats**

- Cross-session drift reaches about 10%. For example, W4A8 2048x6144 M=1 cold read 26.30 µs in the sweep and 23.45 µs in the final smoke session, and the stream ceiling read 528.1 and 546.9 GB/s. Section 4.1 comes from one session per source file. Ratios in section 5 are within-session only.
- Board power is whole-board `power1_average` at 180–305 W. The issue text's "~140 W envelope" is GB10 and does not apply here.
- Fixtures are synthetic rate-4 codes at window 12. Served Qwen4 rungs mix rates and windows. The ISA counts cover `L = 12` only.
- The E4M3 window lane (`tessera.rdna_window`) is 6–11x slower than the regdirect lanes (`window_cold.json` against `bench_head.json`) and scales with K. ARCHITECTURE describes it as standalone with no served quality receipt. Serving routes dense and MoE projections through `rdna_window_dispatch` onto the regdirect kernels. So this is a note, not a serving defect.
- `counter_liveness.txt` for the torch process comes from a WIP `profile` mode at `f0aa8e73b` that the final harness no longer has. The no-torch binary run reproduces the result without it.
- One brief violation: I ran a single `find / -xdev -maxdepth 6 -name 'rocprofv3*'` on `celestia` while I looked for the profiler. The brief forbids `find /`. It read names only and wrote nothing.
- `experiments/bench_rdna_decode_roofline.py` is a new file outside the brief's ownership list (csrc, dispatch, tests, `docs/measurements`). It edits no existing experiment.

**Receipt files** (`docs/measurements/2026-12-10-decode-roofline-rdna4-blackwell/`, sha256):

| File | sha256 |
|---|---|
| `a4_ablation_pairs.md` | `5d4d5261c4fc5a2e14175b73e1180c3e30809e9fd748a6a98544095496d7211c` |
| `a4_actonly_1.json` | `ef6e4c7774f09bb249b0372f1f3d11a0b019d55a78c79217260aa30e8f954566` |
| `a4_actonly_2.json` | `7e3abb6a2d0b381221148b318c014f712e33116a36b0e28653bcd58fdfdd0715` |
| `a4_ceiling_1.json` | `df6c650460008e8598aecdcec5fa2eebda0c582c1b4dbdcc2082848a546a5fa6` |
| `a4_ceiling_2.json` | `0f4b7962e79f18717732e679c39f31b42753a69f2b6f1b85b84cf7c7c05f0ac7` |
| `a4_head_1.json` | `18da31161bdc03b4fd1a464b12ad20c462d16ac594779e4b1a0e1fec90f10d23` |
| `a4_head_2.json` | `f2fad3ff04c0c05d3086a077349c3acc0feef7b1663b8b2e84e314e5ef4860bb` |
| `a4_head_3.json` | `eadbd5ba1e4248249c7bee048c73802db8f7b59fb4e6f039952ff16772783900` |
| `a4_head_4.json` | `33a97c2a9a7294d4a497835ae461294bb375b5f6b8e32336a00cd97bc61f3276` |
| `a4_mix_actonly.json` | `825a735c0e65024b7263a962a481acac28aeb7ca344e93451f5ab5a49d015546` |
| `a4_mix_ceiling.json` | `02e1faa6ef2f1809d0161c47c47030d0068da5030a633031c3dd08ce53c13a33` |
| `a4_mix_head.json` | `4015ec04d08061c0814853c0674c7cc001b0038ee6d44443badff28a1df1298d` |
| `bench_head.json` | `8817ba16f7b8501fe5350e0cb268c1a16438a8bd6e4353e6ecd07194845111a0` |
| `counter_liveness.txt` | `9a272e3c99a52a20842aa2a43c0e405dcb134d6c136eff730920ed9a79f463d8` |
| `device_info.txt` | `cd67888a07c2ac75084637821b49b2e7512e59af2d5eb776eb4d9e44213e1325` |
| `dt_needed.txt` | `acf63f3288692da7f82cbc29f4f0e946169d0de94b9f3c584f36e2df24986ca8` |
| `final_smoke.json` | `070eb845c3b85ed12b2769038fee7b2c57c07c9947ba42fa5fde52d1ba8fa27f` |
| `gate_a4.log` | `34f5aa46f58fffd1489cb17a4726f323004400fcde064a09c6c0fe464997e3bc` |
| `gate_bf16.log` | `e502fbf186264b2c2a905e21cb9fd83b8a972eaee5f65764982042b0b98b480d` |
| `gate_w4a8.log` | `16380c681a510f007d37ab1c479ad3f4299c3618645519748aa07e37da5b4b85` |
| `latency_fit.txt` | `5339ad62f08117783ce8fa3dbea367af7b413dac08d792c6c7d04efe617d8921` |
| `mix_rdna_regdirect.json` | `9e49b830662d91f9e63fbb36ca6f00df4017b58a05560fbd02a9a343a9ff66b3` |
| `mix_rdna_regdirect_bf16.json` | `6c6e61bedd8c0f4ba1e9b89d740e113f898662bac9a8af07c1f252bfd69a40bd` |
| `moe_w4a8_bench.json` | `8c010611c3796cb10091b11d36b88030fe774ff6584b90d1d78be64ff527514b` |
| `moe_w4a8_kernel_trace.txt` | `52be17588f063e4ea9ef1849d3af5394c39a43af7649a3583c248f0795643263` |
| `storage_check.json` | `15a8e2e11e4f3d5264378966909f8f84cf0c796972210f2262d085f7d07f134d` |
| `storage_smoke.json` | `9c10ba220221bb823c8a2351dc4ade5c67e4e3c533a3448ad9f57d1661aa5079` |
| `tracer_calibration.txt` | `5278193d17c6b6fb4196ce3ec3f1834075456cc368bf4d9e1c54e89c9457bf51` |
| `tracer_calibration_bench.json` | `247af561c7e78f58479ef07bc9c9b95448835238d1a433ba99324fdf959d7d3e` |
| `window_cold.json` | `6eaa8265239767b016a45e5300f937fa951f0e0e968bc1d0115c19c458789102` |
| `window_isa_table.txt` | `6c57030a4df882e277cc8557f85b8c09fa5f9813d016f97ca02f0f8335dd53dd` |

## Appendix: exact commands and scripts

All `celestia` commands ran as `ssh rob@celestia "TREE=<head|ceiling|actonly> /tmp/t2911/run.sh <profile 0|1> '<command>'"`. The trees are shared clones in `/home/rob/.cache/tessera-amd-t2911/`.

Commands, in order. The measured runs at `207dfba02` and `f0aa8e73b` passed a leading `bench` mode argument. The final CLI drops it, so the lines below use the final form:

```bash
# 4.1 sweep (head), then the true-cold window rows and the storage check at 6aa1059f6
python3 -B experiments/bench_rdna_decode_roofline.py --json-out /t2911/bench_head.json
python3 -B experiments/bench_rdna_decode_roofline.py --lanes rdna_window --json-out /t2911/window_cold.json
python3 -B experiments/bench_rdna_decode_roofline.py --lanes rdna_regdirect rdna_regdirect_bf16 rdna_regdirect_a4 --shapes 2048x2048 6144x2048 --m 1 --json-out /t2911/storage_check.json
# 5 ablation arms, H C C H and then H A A H, each:
python3 -B experiments/bench_rdna_decode_roofline.py --lanes rdna_regdirect_a4 --json-out /t2911/a4_<arm>_<n>.json
# 4.3 ISA
bash /t2911/isa.sh /t2911/isa_<tree>; python3 -B tests/csrc/rdna_window_isa.py gfx1201 /t2911/isa_head/window
python3 kloop_mix.py <tree>/rdna_regdirect_a4.s '^_ZN7tessera4rdna2a412dense_kernelILi12ELi[12]ELi1ELi[124]E'
python3 kloop_mix.py <tree>/rdna_regdirect.s '9regdirect6kernelILi12ELi[12]ELi1ELi[124]ELb0E'
python3 kloop_mix.py <tree>/rdna_regdirect_bf16.s '14regdirect_bf166kernelILi[12]ELi1ELi[124]ELb0ELb0E'
# 4.4 gates
python3 -B tests/csrc/check_rdna_regdirect.py gfx1201; python3 -B tests/csrc/check_rdna_regdirect_a4.py --target gfx1201; python3 -B tests/csrc/check_rdna_regdirect_bf16.py --target gfx1201
# 4.5 MoE screen, tracer calibration, counter test without torch
bash /t2911/moe.sh /t2911/moe_head; bash /t2911/calib.sh; bash /t2911/hipcounters.sh
```

Ablation edits (scratch clones only, never committed):

```text
full:            rdna_regdirect_a4.cu operand():            `... pairs) * __builtin_bit_cast(_Float16, scale_bits);` -> `... pairs); (void)scale_bits;`
activation-only: rdna_regdirect_a4.cu activation_operand(): `operand(activation_fp16_pairs(bytes, lane >> 4), scale_bits, lane)` -> `... , 0x3c00, lane)`
```

`run.sh`:

```bash
#!/bin/bash
# Usage: run.sh <profile:0|1> <command...>  -- runs the command in the ROCm image under the GPU lock
# with an idle check before and after. Mounts the clone and /tmp/t2911.
set -u
prof=$1; shift
exec flock /tmp/celestia_gpu.lock bash -c '
pre=$(ls /sys/class/kfd/kfd/proc | wc -l); echo "kfd_processes_pre=$pre"
[ "$pre" = 0 ] || { echo "GPU not idle"; exit 99; }
mkdir -p /tmp/t2911/home /tmp/t2911/tmp
envs=(-e HOME=/t2911/home -e TMPDIR=/t2911/tmp -e PYTHONPATH=/home/rob/.cache/tessera-amd-t2911/${TREE:-head}/src)
[ "'"$prof"'" = 1 ] || envs+=(-e ROCPROFILER_REGISTER_ENABLED=0)
podman run --rm --pull=never --network=none --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt label=disable -v /tmp/t2911:/t2911 \
  -v /home/rob/.cache/tessera-amd-t2911:/home/rob/.cache/tessera-amd-t2911 \
  -v /home/rob/.cache/tessera-amd-work:/home/rob/.cache/tessera-amd-work:ro \
  -v /sys/class/hwmon:/sys/class/hwmon:ro \
  -w /home/rob/.cache/tessera-amd-t2911/${TREE:-head} "${envs[@]}" --entrypoint /bin/bash 72394e46f616 -c "$0"
rc=$?
post=$(ls /sys/class/kfd/kfd/proc | wc -l); echo "kfd_processes_post=$post rc=$rc"
exit $rc' "$*"
```

`isa.sh`:

```bash
#!/bin/bash
# Inside the container, from a checkout root: save gfx1201 assembly of the four standalone lane tests.
set -eu
out=$1; mkdir -p "$out"
inc=-Isrc/tessera/serving/csrc
for t in rdna_regdirect rdna_regdirect_a4 rdna_regdirect_bf16 rdna_window; do
  hipcc --offload-arch=gfx1201 -std=c++17 -O2 -fno-fast-math -ffp-contract=off $inc tests/csrc/test_$t.hip \
    --offload-device-only -S -Wno-unused-command-line-argument -o "$out/$t.s" && echo "$t ok"
done
hipcc --version | head -2 > "$out/hipcc-version.txt"
```

`moe.sh`:

```bash
#!/bin/bash
# Inside the container: W4A8 Qwen4-35B-A3B routed MoE rows (E=256, top_k=8) under rocprofv3 kernel trace.
set -u
out=$1; rm -rf "$out"; mkdir -p "$out"
rocprofv3 --kernel-trace -d "$out" -o run -f csv -- python3 -B experiments/bench_rdna4_qwen4_roofline.py bench \
  --dense --tokens 1 4 8 16 32 --terms 1 --rates 4 --seconds 0.3 --json-out "$out/bench.json"
echo "rocprofv3 exit $?"
```

`calib.sh`:

```bash
#!/bin/bash
# Inside the container: device cache facts, then one graph-timed dense row under the kernel tracer.
set -u
rocminfo 2>/dev/null | grep -E "Marketing Name|Cache Info|L1 |L2 |L3 |Compute Unit|Max Clock" | head -20
amd-smi static --vram --bus 2>/dev/null | grep -i -E "type|vendor|size|bit_width|width|max_bandwidth|speed" | head -20
out=/t2911/calib; rm -rf $out; mkdir -p $out
rocprofv3 --kernel-trace -d $out -o run -f csv -- python3 -B experiments/bench_rdna_decode_roofline.py bench \
  --lanes rdna_regdirect --shapes 2048x6144 --m 1 --json-out $out/bench.json 2>&1 | grep -E "^rdna|exit"
echo "rocprofv3 exit $?"
```

`hipcounters.sh`:

```bash
#!/bin/bash
# Inside the container: rocprofv3 counters on the standalone W4A8 HIP test binary (no torch in the process).
set -u
hipcc --offload-arch=gfx1201 -std=c++17 -O2 -fno-fast-math -ffp-contract=off -Isrc/tessera/serving/csrc \
  tests/csrc/test_rdna_regdirect.hip -o /t2911/test_rdna_regdirect_bin 2>&1 | grep -v -i warning | tail -3
out=/t2911/hipcounters; rm -rf $out; mkdir -p $out
rocprofv3 -d $out -o run -f csv --pmc "SQ_WAVES SQ_INSTS_VALU SQ_WAVE_CYCLES SQ_INSTS_LDS" --pmc "GL2C_HIT_sum GL2C_MISS_sum" \
  -- /t2911/test_rdna_regdirect_bin > $out/binary.log 2>&1
echo "rocprofv3 exit $?"; grep -E "PASS|FAIL" $out/binary.log | tail -2
python3 - <<'PY'
import csv, glob, collections
for path in sorted(glob.glob('/t2911/hipcounters/pass_*/run_counter_collection.csv')):
    nz, tot = collections.Counter(), collections.Counter()
    for r in csv.DictReader(open(path)):
        tot[r['Counter_Name']] += 1; nz[r['Counter_Name']] += float(r['Counter_Value']) != 0
    print(path.split('/')[-2], {k: f"{nz[k]}/{tot[k]}" for k in tot})
PY
```

`kloop_mix.py` (its final `other` class counts every remaining opcode, so the totals are all opcodes):

```python
"""Static instruction mix of the WMMA basic blocks (the K-loop bodies) of each kernel in an AMDGPU .s file.

usage: kloop_mix.py <file.s> <regex on kernel symbol> [json out]
"""
import json
import re
import subprocess
import sys

CLASSES = [
    ("wmma", r"v_wmma_"),
    ("pk_mul_f16", r"v_pk_mul_f16"),
    ("mul_f16", r"v_mul_f16"),
    ("fma_mul_f32", r"v_(?:fma|fmac|mul)_f32"),
    ("cvt", r"v_cvt_"),
    ("perm", r"v_perm_b32"),
    ("dpp", r"v_\w+.*\b(?:row_shr|row_shl|quad_perm|row_ror|row_mirror|row_share|dpp)"),
    ("ds_read", r"ds_(?:load|read)"),
    ("global_load", r"(?:global|buffer|flat)_load"),
    ("swizzle_shfl", r"ds_(?:bpermute|swizzle|permute)"),
    ("wait", r"s_wait"),
    ("salu", r"s_(?!wait|nop|branch|cbranch|barrier|setprio|delay)"),
    ("valu_other", r"v_"),
    ("other", r"\S"),  # everything else: s_delay_alu, branches, s_nop, barriers
]


def kernels(text):
    for m in re.finditer(r"(?m)^(\w+):[ \t]*(?:;[^\n]*)?\n(.*?)^\.Lfunc_end", text, re.S):
        yield m[1], m[2]


def mix(body):
    blocks = re.split(r"(?m)^\.LBB\w+:.*$", body)
    loop = [b for b in blocks if "v_wmma_" in b]
    counts = {k: 0 for k, _ in CLASSES}
    for b in loop:
        for line in b.splitlines():
            ins = line.strip()
            if not ins or ins.startswith((";", ".")):
                continue
            for key, pattern in CLASSES:
                if re.match(pattern, ins) or (key == "dpp" and re.search(pattern, ins) and ins.startswith("v_")):
                    counts[key] += 1
                    break
    counts["blocks"] = len(loop)
    counts["instructions"] = sum(v for k, v in counts.items() if k not in ("blocks",))
    return counts


def meta(text):
    out = {}
    for record in re.split(r"(?m)^  - ", text.split(".amdgpu_metadata", 1)[1]):
        f = dict(re.findall(r"(?m)^    \.(\w+):\s+(\S+)", record))
        if "name" in f:
            out[f["name"]] = {k: int(f[k]) for k in ("vgpr_count", "sgpr_count", "vgpr_spill_count",
                                                       "group_segment_fixed_size", "private_segment_fixed_size")}
    return out


def main():
    text = open(sys.argv[1]).read()
    resources = meta(text)
    pick = re.compile(sys.argv[2])
    rows = []
    for name, body in kernels(text):
        if pick.search(name):
            demangled = subprocess.run(["c++filt", name], capture_output=True, text=True).stdout.strip()
            rows.append(dict(kernel=demangled, **resources.get(name, {}), **mix(body)))
    keys = ["vgpr_count", "sgpr_count", "vgpr_spill_count", "group_segment_fixed_size", "blocks"] + [k for k, _ in CLASSES] + ["instructions"]
    print("kernel," + ",".join(keys))
    for r in rows:
        print(f"\"{r['kernel'][:110]}\"," + ",".join(str(r.get(k, "")) for k in keys))
    if len(sys.argv) > 3:
        json.dump(rows, open(sys.argv[3], "w"), indent=1)


if __name__ == "__main__":
    main()
```

`storage_smoke.py` (run from the checkout root at `6efcdca2c`):

```python
"""Positive and negative control of bench_rdna_decode_roofline.copies() storage check, M=1, 2048x2048."""
import json, sys
sys.path.insert(0, "experiments")
import torch
import bench_rdna_decode_roofline as b

res = {}
with torch.no_grad():
    for lane in b.LANES:
        calls, weight, unique, _, _ = b.copies(torch, lane, 1, 2048, 2048, 8 << 20)
        res[lane] = dict(copies=len(calls), weight_bytes=weight, unique_weight_bytes=unique)
        del calls
        clone, workload = b.clone, b.suite.workload
        first = workload(torch, lane, 1, 2048, 2048)
        b.clone = lambda torch, obj: obj                      # every copy shares the first copy's weights
        b.suite.workload = lambda *a, **k: first
        try:
            b.copies(torch, lane, 1, 2048, 2048, 8 << 20)
            res[lane]["negative_control"] = "NOT CAUGHT"
        except AssertionError as error:
            res[lane]["negative_control"] = f"caught: {error}"
        finally:
            b.clone, b.suite.workload = clone, workload
        torch.cuda.empty_cache()
ok = all(r["negative_control"].startswith("caught") and r["unique_weight_bytes"] >= r["weight_bytes"] for r in res.values())
json.dump(dict(verdict="PASS" if ok else "FAIL", rows=res), open("/t2911/storage_smoke.json", "w"), indent=1)
print(json.dumps(res, indent=1)); print("VERDICT", "PASS" if ok else "FAIL")
```
