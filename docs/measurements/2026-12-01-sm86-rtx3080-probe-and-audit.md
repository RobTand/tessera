# RTX 3080 arithmetic and kernel audit, 2026-12-01

The RTX 3080 ran the window GEMV, the routed and dense BF16 value kernels, and the mHC kernel. The routed E4M3 library failed assembly with `TESSERA_FUSED_E4M3_MMA=f16`. Its conversion instruction requires `sm_89`. This audit covers synthetic inputs on one GPU. It includes no vLLM serve or model KL measurement.

## Device and execution

| Property | Observed value |
|---|---|
| Host and GPU | `trixie`, NVIDIA GeForce RTX 3080, 10,240 MiB |
| Compute capability and SM count | 8.6, 68 SMs |
| Opt-in shared memory per block | 101,376 B (99 KiB) |
| L2 cache | 5,242,880 B (5 MiB) |
| Driver and CUDA API | 550.163.01, driver API 12040, runtime 12040 |
| Toolchain | NVCC 12.4.131, GCC 13.3.0, Python 3.12.16, PyTorch 2.6.0+cu124 |
| Kernel source revision | `11adae18ce0169259b140f055654aa9eafce3d7a` |
| Probe revision | `6e1ea03c964d1e4a6daac8049ec11564dd028fbf` |

The handoff check matched all 2,107 tracked files in the read-only source copy to the SHA-256 manifest for `ab33ee23`. [Source manifest](/mnt/shared/tessera-measurements/sm86-rtx3080-20261201-LmvpGu5h/repos/audit-tree.sha256) · [Verification log](/mnt/shared/tessera-measurements/sm86-rtx3080-20261201-LmvpGu5h/logs/handoff.log)

During review, `nvidia-smi` reported 10,240 MiB of total device memory. `ldd --version` reported Debian glibc 2.41. The installed mHC library still matched its original SHA-256, `2827a9efa62520245aa4261e5ba2b8dc37210a420ba2f7d83f7530ba40215e6e`. [Host observations](/mnt/shared/tessera-measurements/sm86-rtx3080-20261201-LmvpGu5h/review-NIiKKjBp/host.txt)

Rob authorized direct SSH for the CUDA 12.4 bootstrap and `sm_86` GPU validation on this external host. The CPU parser tests ran on BuildBuddy through Flux. The bootstrap used the NVMe work directory, a Python virtual environment, and the NVIDIA NVCC, CUDART and CCCL distributions. NVCC rejected the system glibc 2.41 declarations for `cospi`, `sinpi`, `cospif` and `sinpif`. The GCC 13 wrappers select private Debian glibc 2.36 headers with `-isysroot`.

Each GPU job held `/home/rob/sm86-work/trixie.lock`. Each build used one worker. The user systemd scope set a 2,100 MiB hard RAM limit with job swap disabled. The largest observed scope reached 2,100 MiB during a compiler attempt. The largest sampled drop in host-available RAM was 2,081 MiB. Device use peaked at 479 MiB, including the CUDA context and the bandwidth buffer. The selected GEMV and value tests peaked at 347 and 351 MiB in the device samples.

The logs contain `free -m` before and after each job, the cgroup peak, and samples of host-available RAM and total used VRAM. The short bandwidth test also read total used VRAM with its buffer live. External load can affect host-wide samples. The smoke kernel wrote the integer `86` into a PyTorch CUDA tensor. It passed again after cache cleanup.

## Measured rates

| Operation | Geometry and timing | Rate |
|---|---|---:|
| DRAM read | 256 MiB, 16-byte loads, 0.377856 ms | 710.42 GB/s |
| Device copy | 128 MiB read plus 128 MiB written, 0.395264 ms | 679.13 GB/s |
| FP16 MMA, FP32 accumulator | `m16n8k16`, 272 blocks, 8 chains, 0.294912 ms | 61.90 TFLOPS |
| BF16 MMA, FP32 accumulator | `m16n8k16`, 272 blocks, 4 chains, 0.294688 ms | 61.94 TFLOPS |
| TF32 MMA, FP32 accumulator | `m16n8k8`, 272 blocks, 4 chains, 0.294848 ms | 30.95 TFLOPS |
| FP16 `torch.mm` | 2,048 × 2,048 × 2,048, 0.359424 ms | 47.80 TFLOPS |
| BF16 `torch.mm` | 2,048 × 2,048 × 2,048, 0.358400 ms | 47.93 TFLOPS |

Each time is the median of seven CUDA-event samples after warmup. The native MMA rows give the fastest measured configuration among four or eight independent chains and one, two or four blocks per SM. Each block used 256 threads. Each warp issued 2,048 MMA instructions. The probe checked the accumulated output and counted two operations per multiply-add. The copy used disjoint halves of the read buffer. The final probe took 2.907 seconds including Python startup and cuBLAS, after compilation.

## Arithmetic

Each row uses one `mma.sync.aligned.m16n8k16.row.col` instruction with an FP32 accumulator. The register inputs repeat one dot product across the tile. The full receipt retains each observed FP32 result, including every exponent in the sweep.

| Inputs | FP16 operands | BF16 operands |
|---|---:|---:|
| Products 2¹⁶ and 2^(16−t), t = 1…28 | Exact for t = 1…23. Returned 65,536 for t = 24…28. | Same |
| Accumulator 2¹⁶ plus product 2^(16−t) | Same cutoff | Same cutoff |
| Accumulator 2²⁴, products 1 and 2 | 16,777,218 | 16,777,218 |
| Accumulator −2²⁴, products −1 and −2 | −16,777,218 | −16,777,218 |
| Products 2¹⁶, −2¹⁶ and 2⁻⁸ | 2⁻⁸ | 2⁻⁸ |
| 36 + 0.25 and −36 + 0.25 | 36.25 and −35.75 | 36.25 and −35.75 |
| M − M + 0.25, M = ±36 | 0.25 | 0.25 |
| 2⁻⁹ × 2⁻⁹ | 2⁻¹⁸ | 2⁻¹⁸ |
| 2⁻²⁴ × 1 | 2⁻²⁴ | 2⁻²⁴ |
| 2⁻¹³³ × 128 | 0 | 2⁻¹²⁶ |

The two signed 2²⁴ cases are consistent with both rounding the exact sum toward zero and rounding each addition to nearest, ties to even. In the positive case, sequential rounding gives 2²⁴ for 2²⁴ + 1. Adding 2 then gives 16,777,218. The negative case follows by symmetry.

The review repeated the one-instruction probe with products (2, 1) and (1, 1, 1). Both inputs returned 16,777,218 in both operand types. Reversing all signs returned −16,777,218. Sequential nearest-even in the listed positive orders would give 16,777,220 and 16,777,216, respectively. These controls rule out sequential nearest-even with C first. [Order controls](/mnt/shared/tessera-measurements/sm86-rtx3080-20261201-LmvpGu5h/review-NIiKKjBp/orders.jsonl)

After the launch checks changed, all 132 arithmetic results matched the original receipt. A control suppressed the BF16 store after FP16 wrote 36. The original probe reported 36 for BF16. The revised probe detected the unwritten output and exited 2. [Revised probe results](/mnt/shared/tessera-measurements/sm86-rtx3080-20261201-LmvpGu5h/review-NIiKKjBp/finite-check/probe.json) · [Missing-store diagnostic](/mnt/shared/tessera-measurements/sm86-rtx3080-20261201-LmvpGu5h/review-NIiKKjBp/finite-check/negative.stderr)

The exponent sweep preserved an addend one FP32 ULP above 2¹⁶. The earlier E4M3 probe used 2⁻⁹ as a subnormal operand. Both widened types represent it as a normal number. The last two rows exercise their actual minimum positive subnormals. In the last row, conversion of 2⁻¹³³ to FP16 yields zero. [Earlier GB10 probe](2026-09-30-fp8-prefill-roofline.md)

## Existing kernels

| Kernel and entry | Result on sm_86 |
|---|---|
| Window GEMV | 8 GPU tests passed. At M = 1, 2, 3, 4, 5 and 8, every result met the FP64-reference bound on a 1,000 × 640 synthetic unit. At M = 2 and 8, one-hot inputs reproduced every weight on a mixed-rate unit. |
| Routed BF16 value | 7 tokens, 5 experts, top-k 3. Maximum error divided by bound was 0.9622 for gate, 0.9621 for up and 0.8290 for down. The staged checks and compact-adapter comparison passed. |
| Dense BF16 value | M = 3, K = N = 256, four K splits. Maximum error divided by the FP64-reference bound was 0.9050. The Triton comparison also passed. |
| Routed or dense E4M3 with FP16 MMA | The shared library failed assembly. No numerical output exists for either entry. |
| Native E4M3 MMA | CUDA 12.4 `ptxas -arch=sm_86` rejected `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` with `Feature 'mma with FP8 floating point type' requires .target sm_89 or higher`. |
| Native E2M1 | The library requests an architecture-specific target for its block-scaled FP4 MMA. On this box the resulting flag failed with `nvcc fatal : Unsupported gpu architecture 'compute_86a'`. |
| mHC | The unchanged CUDA source compiled for `sm_86`. A three-token, one-split call checked 72 TF32 dot products, three square sums, and all four outputs exactly. The cubin contains `HMMA.1688.F32.TF32` and `LDGSTS.E.BYPASS.128`. |

The E4M3 selector in `src/tessera/routed_fused.py:332` chooses the 16-bit MMA library for `f16`. That library still emits `cvt.rn.f16x2.e4m3x2` at `src/tessera/serving/csrc/routed_fused_window.cu:503`. CUDA 12.4 reported `Feature 'cvt with .e4m3x2/.e5m2x2' requires .target sm_89 or higher`. The block-scaled E2M1 instruction is at line 2254 of the same source. [E4M3 conversion](https://github.com/RobTand/tessera/blob/11adae18ce0169259b140f055654aa9eafce3d7a/src/tessera/serving/csrc/routed_fused_window.cu#L503) · [E2M1 instruction](https://github.com/RobTand/tessera/blob/11adae18ce0169259b140f055654aa9eafce3d7a/src/tessera/serving/csrc/routed_fused_window.cu#L2254)

The mHC loader at `src/tessera/serving/mhc_fusion.py:64` pins `compute_121a`. CUDA 12.4 rejected that flag. The audit built the same source for `sm_86` and called its exported C entry with the repository's parameter structure. The result establishes synthetic kernel execution. The packaged loader and stock vLLM parity remain unqualified on Ampere. [Loader flags](https://github.com/RobTand/tessera/blob/11adae18ce0169259b140f055654aa9eafce3d7a/src/tessera/serving/mhc_fusion.py#L64)

Both GPU pytest runs used `--strict-cuda` and one RTX 3080 under PyTorch 2.6.0+cu124. The GEMV run reported 8 allocated tests. The value run reported 2. Both reported 0 skips and 0 uncollected modules. A clean rebuild repeated the same 10 tests in one process. All 10 allocated on the RTX 3080 and passed, with 0 skips and 0 uncollected modules. That run peaked at 353 MiB of sampled device use.

The companion branch `t3/sm86-routed-e4m3-and-mhc` implements E4M3 widening on Ampere and selects the active CUDA architecture in the mHC loader. [Routed conversion fix](https://github.com/RobTand/tessera/commit/667c74ff307c87645e3cc531d39b2bbf6582d822) · [mHC loader fix](https://github.com/RobTand/tessera/commit/f0c628ce64b3188e70643729815bd4804896efba)

## Reproduction and receipts

On `trixie`, start in `/home/rob/sm86-work`. The wrapper sets the disk-backed temporary and cache directories and sources the virtual environment.

```sh
./run_locked.sh bash -ec 'nvcc -ccbin "$CXX" -arch=sm_86 -O3 -std=c++17 src-probe/experiments/sm86/sm86_arith_probe.cu -o sm86-probe'
./run_locked.sh python src-probe/experiments/sm86/probe_sm86.py ./sm86-probe
./run_locked.sh env PYTHONPATH="$PWD/src-probe/src" src-probe/experiments/sm86/build_window.sh value
./run_locked.sh env PYTHONPATH="$PWD/src-probe/src" src-probe/experiments/sm86/build_window.sh gemv
./run_locked.sh bash -ec 'nvcc -ccbin "$CXX" -std=c++17 -O3 -arch=sm_86 --shared -Xcompiler=-fPIC -Xptxas=-v src-probe/src/tessera/serving/csrc/mhc_fused.cu -o mhc-sm86.so'
./run_locked.sh env PYTHONPATH="$PWD/src-probe/src" python src-probe/experiments/sm86/audit_mhc.py mhc-sm86.so
```

The session transcript preserves the exact mHC compile flags, both `--strict-cuda` pytest commands and their selectors. It also records the clean `verify-build` loop, including its `gemv` iteration, and the combined GPU test command. [Original commands](/mnt/shared/tessera-measurements/sm86-rtx3080-20261201-LmvpGu5h/review-NIiKKjBp/original-commands.txt)

The full PyTorch headers exhausted the 2,100 MiB compile budget. Three early interrupted Ninja runs reported zero in the resource wrapper and produced no library. The corrected wrapper records cgroup OOM kills as exit 137. The low-memory build releases Python after the Tessera loader writes its Ninja file. GEMV uses PyTorch's `TORCH_INDUCTOR_CPP_WRAPPER` include mode. The value and E4M3 builds also limit the device pass to the ATen tensor and pybind declarations they use. The host pass uses the installed PyTorch header. The kernel sources, family defines and `sm_86` assembly target are the originals. [Build script](../../experiments/sm86/build_window.sh) · [Device-pass header](../../experiments/sm86/include/torch/extension.h)

The retained evidence directory is `/mnt/shared/tessera-measurements/sm86-rtx3080-20261201-LmvpGu5h/`. It contains compiler plans, commands, GPU surfaces, SASS, build errors, per-job memory readings and the bootstrap scripts. The raw probe output is `logs/probe-final.json`, SHA-256 `e7b2664ed4718b4c9b859cbe653e74de553c0abf970df6006b5f25c361e698fd`.

| BuildBuddy parser test | Verdict |
|---|---|
| Before implementation, Flux `f5qTBdaLuCj` | 5 failed. The valid device returned `AssertionError: assert {} == {'arch': 'sm_...rce RTX 3080'}`. All four invalid inputs returned `Failed: DID NOT RAISE <class 'ValueError'>`. Bazel exited 3. The client exited 1. [Test log](https://app.buildbuddy.io/invocation/72800641-c6e4-4c21-965a-515f9bde2181) |
| After implementation, `6e1ea03c`, Flux `f5qW3xUHdiP` | 5 passed in each CPU lane. Both Bazel targets passed and the client exited 0. [Test log](https://app.buildbuddy.io/invocation/4a9ac3e5-d161-4880-a49d-5daf4b391430) |

Both CPU lanes used two xdist workers with work stealing and duration reporting. The torch lane reported PyTorch 2.11.0+cpu, 0 skips and 0 uncollected modules. The bytes lane had no torch, 0 skips and one uncollected module, `test_graph_attest_d30_memory_guard.py`. The parser test collected in both lanes.

The review run covers both parser targets, the twelve targets with regenerated shell-script inputs, and `//tests:test_issue_refs`. Its invocation records the tested revision and the verdict for each target. [15-target BuildBuddy receipt](https://app.buildbuddy.io/invocation/19ec6e13-12a1-4b37-a4ed-5cfd0eca8217)
