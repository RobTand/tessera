# The CUDA routed E2M1 stack's cut last tile on GB10 (tessera#2694)

Branch `tessera-2694-e2m1-tile-rows-padding`. Base: `d5b61e3b2`.

| Commit | What was measured there |
|---|---|
| `02b422c0a` (ref `bbrun/tessera-2694-receipts-02b422c`) | VRAM, master hashes, the 13-file GPU run |
| `fe742a270` | stride and rate probes, kernel RED |
| `8d0f55e90` | T2 |
| `3519a1b10` | after the R1 fixes: parity, T2 stages, compile gate |

In `src/`, `02b422c0a` and `fe742a270` differ only in `rdna_target.py`.
`512426f78` rewrites the cut-tile offset as `(cw0 >> 3) * pieces`. That is the
same value for every `cw0` below 2^28, so latency was not measured again after
it.

All GPU runs are on sparklina (GB10, sm_121), exclusive (`gpu=4`):
- image `spark-vllm-nccl230@sha256:f98fc178...`
- torch 2.11.0+cu130
- each arm in its own process

The layer is Qwen4-35B-A3B-shaped: E = 256, gate/up `[512, 2048]`, down
`[2048, 512]`, top-8. It is built through the production intake
(`prepare_window_lut_compact` -> `WindowUnitAxis` -> `_window_bundles` ->
`FusedRoutedE2M1MoE.from_bundles`). The wires are synthetic
(`tests/window_lut_reference.window_blob`): 8 distinct per projection, reused
over the experts.

## What was measured

| Quantity | master (whole tiles) | branch (cut) | Source |
|---|---:|---:|---|
| `gate.words_all`, q1024 (rate 8) | 268,435,456 B | 134,217,728 B | owner tensors |
| `up.words_all`, q1024 | 268,435,456 B | 134,217,728 B | owner tensors |
| `down.words_all`, q1024 | 134,217,728 B | 134,217,728 B | owner tensors |
| Live CUDA bytes of the layer, q1024 | 706,079,232 | 437,643,776 | `torch.cuda.memory_allocated` delta |
| Owner distinct storage, q1024 | 706,076,704 | 437,641,248 | `resident_bytes()` |
| Exporter price, q1024 | 706,076,704 | 437,641,248 | `routed_stack_resident_bytes` |
| Live CUDA bytes, q448 (rates 3/4) | 328,604,160 | 211,163,648 | as above |

- The price equals the owner storage exactly on both trees. The other 2,528 B
  of live bytes are the same in every arm.
- The forward output is bitwise identical across master, branch-cut and
  branch-whole, at M = 1 and 512, for q1024 and q448 (3 repeats each).
- At [768, 2048], [1536, 2048] and [2048, 2048], for q1024 and q448 (E = 32),
  branch-cut equals branch-whole bitwise. Branch-whole equals master at
  [512, 2048].
- Receipts: `/mnt/shared/flux-jobs/tessera-2694-gb10-LMznU8np`
  (f79Y3cCuCN3, `receipt.py`) and `.../tessera-2694-probe-sIEMS1nz`
  (f79tSckE6um, `probe.py`).

At Qwen4's 40 layers, the gate and up saving is 40 × 268,435,456 B =
10.74 GB at rate 8. This is computed from the measured layer, not measured on
a served model.

## Latency (T1, the static launch)

Ratios are branch-cut over branch-whole. Branch-whole equals master within
0.2% at q1024 and q448 (M = 1 and 512, 3 repeats). Gate/up is the mode-0
launch with the SwiGLU epilogue.

| rate | I | gate/up, M = 64 | gate/up, M = 512 | full forward, M = 512 | M = 1 |
|---|---|---:|---:|---:|---:|
| 3 | 512 | 0.975 | 0.975 | 0.972 | — |
| 4 | 512 | 0.838 | 0.832 | 0.891 | 1.004 |
| 5 | 512 | 0.915 | 0.897 | 0.939 | — |
| 6 | 512 | 0.913 | 0.907 | 0.940 | 0.992 |
| 7 | 512 | 0.913 | 0.908 | 0.937 | — |
| 8 | 512 | 1.074 | 1.097 | 1.049 | 1.002 |

The down launch's layout does not change, and its time does not change
(0.97-1.01).

The rate-8 cost is a 256-byte column stride:
- In a tile, a column holds `2 * rate * pieces` words. A rate-8 last tile cut
  to 4 pieces has a 256 B stride.
- At rate 8, the cut tile is 0.948 at I = 256 (128 B stride) and 0.985 at
  I = 768 (384 B).
- At rate 4, the whole tile (256 B stride) is the slow arm at I = 256, 512
  and 768 (cut: 0.753, 0.83, 0.868).
- Padding the expert stride does not change this.

The stride effect is on master already, and #2704 records it.
Jobs: `/mnt/shared/flux-jobs/tessera-2694-sweep-ENdxC1OY` (f79irL9C7i7) and
the probe job above.

T2 (`e2m1_group16_ue4m3_dynamic_t2`, the Qwen4 fp4 arms' contract, 32-route
superblocks) has the same profile. These are measured at `8d0f55e90`, I = 512,
cut over whole:

| rate | gate/up, M = 64 | gate/up, M = 512 | full forward, M = 512 | cut == whole | == master |
|---|---:|---:|---:|---|---|
| 4 | 0.864 | 0.950 | 0.972 | yes | yes |
| 6 | 0.905 | 0.923 | 0.949 | yes | — |
| 8 | 1.104 | 1.097 | 1.071 | yes | yes |

Job: `/mnt/shared/flux-jobs/tessera-2694-t2-s2MJRc1j` (f7A5PdnyxSB).

## Test populations

- **GB10, 13 files, `02b422c0a`** (`--strict-cuda`, `-n 4`, torch
  2.11.0+cu130): 1446 passed, 4 failed. 0 skipped, 0 modules not collected,
  1059 tests allocated on the device.
  - 2 failures are the parity test's column cut at 640 on a two-run unit. The
    cut is now 512.
  - 2 are `test_window_nvfp4_serving_t2` vLLM import errors. Master fails them
    in the same image (#2709).
- **GB10, `3519a1b10`**: the parity test, the T1 rank cut and the T2 routed
  stages and TP cuts. 15 passed, 0 skipped, 15 allocated on the device.
  Job f7A6omcvCsh.
- **CPU arms** (BuildBuddy, 68 targeted labels; the PR-gate selection, 740
  tests) have no device. Their CUDA cases skip, so they do not cover the
  CUDA-gated surface.

## Gates

- **sm_121 compile, at `02b422c0a` and `3519a1b10`.** No new warnings. 0
  stack, spill, LDL and STL. value / E4M3 / E4M3-MMA SASS is byte-identical to
  base (0 of 725 kernel functions moved). E2M1: 150 of 163 moved, with no
  register change.
  Location: `/mnt/shared/flux-jobs/tessera-2694-kernels`.
- **Pre-fix REDs.**
  - CPU, BuildBuddy `d983a4ca`, src before the cut: the intake writes whole
    tiles, `assert (256 == 256 and (28672 * 512) == (256 * 28672))`; the price
    charges whole tiles, `assert (88116 - 71732) == ((256 * 256) // 8)`.
  - RDNA refusal, `e5694ddd`: `Failed: DID NOT RAISE <class 'tessera.errors.GrammarError'>`.
  - Kernel with the cut tile's offsets unscaled, on GB10:
    `AssertionError: mode 1 q256=128 cut=None`, then an illegal memory access.

## Not measured

- A served vLLM model.
- KL.
- Power. The reported power is at the start and end of each job only.
- Metal (#2695).
- Dense E2M1 roles, which keep whole tiles (#2696).
