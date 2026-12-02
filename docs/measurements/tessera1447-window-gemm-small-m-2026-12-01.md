# Triton dense fallback small-M block override: tessera#1447

Status: **measured on GB10; bitwise parity verified.** For `1 <= M <= 16`,
`PreparedWindowGemm.__call__` overrides `(BM, BN)` to `(16, min(BN, 32))` while
keeping the prepared `BK` so every launch walks the same rate runs and K-loop
accumulation order. Across all 12 tested GB10 shapes (`value` and `e4m3`,
`12288x4096`, `4096x16384`, `2048x4096`, `M in {1, 8}`), the `16x32` schedule is
**1.19x-1.78x faster** in median kernel duration with **0 bitwise mismatches**
against `64x64`. Because doubling the N-tile grid lifts SM occupancy from a
starved baseline, board power rises from `32.6-49.6 W` (23-35% of the 140 W
envelope) to `43.9-70.1 W` (31-50% of the envelope), yielding `0.87x-1.10x`
calls per joule (`e4m3 4096x16384 M=1` improves both latency by `1.78x` and
work per joule by `1.10x`; `value 12288x4096 M=1` trades `1.34x` lower latency
for `0.87x` calls per joule).

Date: 2026-12-01. Commit tested: `267ddfbda5c459dd02f686061330c36b380600e5` on
`origin/master` `b4405cc335d57443db6843f3c3d1c42cb0bbf2ae`. Box: NVIDIA GB10
(`sparklina`, 140 W envelope), exclusive Flux GPU allocation (`gpu=4`,
`user.gpu_mode=exclusive`), rootless Podman image
`localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a`
(CUDA 13.0, Triton 3.7.1).

## Receipts

- **GB10 `--strict-cuda` test suite (Flux job `f5nuVgHw5MR`, exit 0, torch
  `2.13.0+cu130`):**
  - Pre-fix RED on `9d4d9590`: `1 failed in 1.23s` (`assert (64, 64) == (16, 32)`),
    `cuda_surface.executed: 1`.
  - Post-fix GREEN on `267ddfbd`: `tests/test_window_gemm.py` **46 passed, 0
    failed, 0 skipped, 0 uncollected in 16.30s**, `cuda_surface.executed: 41`
    (all 24 small-M bitwise parity cases across `M in {1, 8, 16}` x
    `value`/`e4m3` x 4 shapes plus all 17 independent-oracle tests).
- **GB10 exclusive ABBA timing and power (Flux job `f5nuwW87Uhd`, exit 0, torch
  `2.11.0+cu130`):**
  - Artifact: `/mnt/shared/flux-jobs/tessera-1447-gb10-p9b089/bench2/ab.json`.
  - Method: ABBA order (`64x64` vs `16x32`, both `BK=64`, `num_warps=8`) per
    cell; median kernel duration via `torch.profiler`; board power via
    `nvidia-smi --query-gpu=power.draw` against the 140 W envelope; bitwise
    parity checked on every cell (`parity_mismatches = 0` on all 12 cells).

## Results (GB10, ABBA, BK=64)

| Family | Shape (rows x cols) | M | 64x64 us | 16x32 us | Speedup | 64x64 W (% 140W) | 16x32 W (% 140W) | 64x64 c/J | 16x32 c/J | Work/J ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| value | 12288 x 4096 | 1 | 499.01 | 371.33 | 1.34x | 45.5 (32.5%) | 70.1 (50.1%) | 39.1 | 33.9 | 0.87x |
| value | 12288 x 4096 | 8 | 508.29 | 411.49 | 1.24x | 47.6 (34.0%) | 60.0 (42.9%) | 36.7 | 35.7 | 0.97x |
| value | 4096 x 16384 | 1 | 1057.62 | 595.95 | 1.77x | 32.6 (23.3%) | 60.8 (43.5%) | 25.5 | 24.5 | 0.96x |
| value | 4096 x 16384 | 8 | 1035.79 | 785.55 | 1.32x | 35.4 (25.3%) | 44.2 (31.6%) | 24.7 | 25.2 | 1.02x |
| value | 2048 x 4096 | 1 | 122.98 | 100.86 | 1.22x | 34.2 (24.5%) | 44.4 (31.7%) | 208.5 | 195.7 | 0.94x |
| value | 2048 x 4096 | 8 | 122.03 | 98.75 | 1.24x | 36.2 (25.9%) | 44.0 (31.5%) | 198.9 | 201.7 | 1.01x |
| e4m3 | 12288 x 4096 | 1 | 556.51 | 402.46 | 1.38x | 47.8 (34.2%) | 67.2 (48.0%) | 33.2 | 32.5 | 0.98x |
| e4m3 | 12288 x 4096 | 8 | 569.22 | 478.06 | 1.19x | 49.6 (35.4%) | 61.5 (44.0%) | 31.5 | 30.0 | 0.95x |
| e4m3 | 4096 x 16384 | 1 | 1145.84 | 644.70 | 1.78x | 35.8 (25.6%) | 57.6 (41.2%) | 21.6 | 23.7 | 1.10x |
| e4m3 | 4096 x 16384 | 8 | 1171.04 | 937.78 | 1.25x | 36.5 (26.0%) | 44.9 (32.1%) | 20.8 | 21.3 | 1.03x |
| e4m3 | 2048 x 4096 | 1 | 135.87 | 109.55 | 1.24x | 36.0 (25.7%) | 43.9 (31.3%) | 178.9 | 182.9 | 1.02x |
| e4m3 | 2048 x 4096 | 8 | 141.57 | 116.53 | 1.21x | 36.3 (25.9%) | 44.3 (31.6%) | 171.2 | 170.2 | 0.99x |

## Scope boundary

This measurement covers the standalone Triton dense fallback
(`PreparedWindowGemm`) microbenchmark and `--strict-cuda` parity/oracle suite.
End-to-end vLLM decode latency and served KL were not re-measured because no
wire bytes or K-accumulation order change (all 12 benchmark cells and all 24
small-M parity tests match bitwise).
