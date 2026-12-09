# The Metal E2M1 cut last tile on the M5 Pro (tessera#2695)

Branch `claude-sprint-metal-2695-cut-tail`. Base: `d4cc54645`. Unless a line
says otherwise, all receipts are at `31f717fcc`. The raw records are in
`2026-12-09-metal-e2m1-cut-tail.json`.

| Commit | What it does |
|---|---|
| `d237719e3` | The Metal kernels and the oracle read `rows_p` and address a cut last tile (refactor; the layout does not change) |
| `2b60e3fa6` | An E2M1 unit's last tile is cut to whole 64-tuple items |
| `31f717fcc` | The routed stack's `rows_p` refusals are pinned by message |

Host: `roberts.macbook.pro.lan`. Apple M5 Pro, 64 GiB unified memory, macOS
27.2.1, MLX 0.32.5, Python 3.12.16. The power source was AC, and each timed
block saw 100 % GPU idle residency before it started. Every GPU run held
`~/tessera-mac/probes/.gpu_bench.lock`.

**Environment shim (tessera#2780).** At `d4cc54645`, `tessera.native_wire`
looks up `memfd_create` at import, and macOS libc does not have it. So no
Metal module imports on a Mac. Every Mac run here put
`~/tessera-mac/repos/tessera-2695/shim/sitecustomize.py` (sha256 `8ea40626...`)
first on `PYTHONPATH`. It defines an `os.memfd_create` that raises if it is
called. It is never called: `PINNED` has no `arm64` entry, so the loader runs
Python. The source trees are the commits, byte for byte. The shim also shadows
Homebrew's `sitecustomize`, which only rewrites Homebrew path prefixes.

## Qwen4-35B-A3B routed layer: memory (measured)

The layer is synthetic with real layout: `tests/_metal_synth.synth_routed`,
256 experts, hidden 2048, intermediate 512, E2M1 at q256 896 (rate 7, the rung
of the v81 row-5 manifest's NVFP4 modules). Both arms hold the same words. The
cut arm drops only the padding past the last 64-tuple item.

| Per layer | Whole tiles | Cut | Change |
|---|---:|---:|---:|
| `gate_proj` words (`rows_p` 512 -> 256 tuples) | 234,881,024 B | 117,440,512 B | -50.0 % |
| `up_proj` words | 234,881,024 B | 117,440,512 B | -50.0 % |
| `down_proj` words (`rows_p` 1024, whole) | 117,440,512 B | 117,440,512 B | 0 |
| `metal_resident_bytes` (words, metadata, scales, tables) | 621,852,696 B | 386,971,672 B | -37.8 % |
| MLX `get_active_memory` after the upload | 626,752,512 B | 391,871,488 B | -37.5 % |

Over Qwen4's 40 routed layers, that is 9.40 GB (40 x 234,881,024 B) less
unified memory at this rung. The saving is half of the gate and up words at any
rung, because 256 tuples are half of a 512-tuple tile. This figure is computed
from one measured layer. A served Qwen4 model was not measured.

The dense E2M1 units (for example `in_proj_ba`, the shared expert's `gate_up`
and `qkv`) are also cut, to the 64-tuple item. Their saving was not measured.

## Parity

- **Mac tests at `31f717fcc`:** `test_metal_kernels`, `test_metal_planes`,
  `test_metal_reference` and `test_metal_widened` gave 623 passed, 0 failed,
  0 skipped, in serial mode. Device: MLX Metal on the M5 Pro, no CUDA (`tessera
  surface: NO CUDA`). Population sha256 `eacf7087...`. This includes the
  `xcrun metal -std=metal4.1 -Wall -Wextra` compile of every emitted kernel.
- **Whole vs cut, bit for bit:** in all four A/B runs, the Qwen4 layer's
  `metal_routed_swiglu` output had the same float32 bits on both arms at T = 1,
  8, 64 and 512 (decode direct, decode sorted and NAX). The cut arm's worst
  error against `metal_reference`, over its Higham bound, was 8.1e-6.
- **Master vs head on whole planes, bit for bit:** the first call's output
  sha256 was the same in all six kernel-overhead runs (below). It held for
  E2M1 and E4M3 at T = 1, 64 and 512.
- **New tests:** a cut unit and a cut routed stack give gather, the GEMV, P2,
  P1, routed decode and NAX the same bits as the whole layout, in all three
  families (`test_a_cut_last_tile_gives_every_dense_path_the_whole_tiles_bits`,
  `test_a_cut_routed_stack_gives_the_whole_stacks_bits`).

## Latency: cut vs whole (same kernels, same process)

The arms interleave rep by rep. Each rep is at least 100 ms and has 32 calls
that cycle two layers per arm. There are two calls-per-eval counts (g4 and
g32), and four runs in alternating allocation and time order (whole first,
cut first, twice each). The table gives the median of the four run medians,
and the change in each run.

| Block | Path | Whole (us) | Cut (us) | Cut vs whole, per run |
|---|---|---:|---:|---|
| T1 g4 | decode | 184.6 | 179.8 | -2.09, -2.28, -2.90, -2.15 % |
| T1 g32 | decode | 132.4 | 128.2 | -2.99, -3.25, -3.20, -2.97 % |
| T8 g4 | decode | 1033.8 | 1013.8 | -1.90, -2.28, -1.78, -1.97 % |
| T8 g32 | decode | 1015.0 | 1000.7 | -1.49, -1.32, -1.50, -1.46 % |
| T64 g4 | decode | 6432.3 | 6343.5 | -1.61, -1.04, -1.45, -3.00 % |
| T64 g32 | decode | 6414.6 | 6285.3 | -2.65, -1.69, -1.72, -0.74 % |
| T512 g4 | NAX | 10203.1 | 10294.9 | +0.86, +0.97, +1.01, +0.94 % |
| T512 g32 | NAX | 11554.2 | 11653.6 | +0.81, +0.62, +1.11, +0.75 % |

Decode is 1.5 to 3.1 % faster with the cut tile, in both orders. NAX at
T = 512 is 0.6 to 1.1 % slower, also in both orders. Both arms run the same
kernel source. They differ only in the expert stride (gate: 896 KiB whole,
448 KiB cut) and in the bytes held. The cause of the NAX cost was not
measured. #2647 (the NAX crossovers) is the place to look.

## Latency: the new addressing on whole tiles (master vs head)

This control measures what the `rows_p` addressing costs a unit that keeps
whole tiles (every CHANNEL unit). It uses the same Qwen4 layer with whole
tiles, g32, run in separate processes in the order A B C C B A. A is the head
before the fold (64-bit `(cb >> 4) * hr`), B is master `d4cc54645`, and C is
the 32-bit form that is now in `d237719e3`. The table gives each arm's mean
against master.

| Block | Master (us) | 64-bit form | 32-bit form (head) |
|---|---|---:|---:|
| E2M1 T1 | 131.1, 132.0 | +1.50 % | +0.57 % |
| E2M1 T64 | 6361.1, 6385.6 | +0.79 % | +0.20 % |
| E2M1 T512 | 11530.9, 11554.6 | +0.29 % | -0.03 % |
| E4M3 T1 | 128.9, 129.7 | +1.37 % | +0.45 % |
| E4M3 T64 | 5678.9, 5868.0 | +2.21 % | +0.35 % |
| E4M3 T512 | 10904.3, 10867.3 | -0.63 % | -1.55 % |

The 64-bit multiply cost 1.4 to 1.5 % at T = 1. The folded 32-bit form is
within the master runs' own spread at T = 1. Its two runs were 131.8 and
132.9 us, and master's were 131.1 and 132.0 us. An earlier hoist of the
held-row count out of the column loop changed nothing, which shows that the
compiler had already hoisted it. Net for a served E2M1 unit (cut tile, head
kernels) against master (whole tile, master kernels) at T = 1: about -2.5 %
(cut vs whole) and +0.5 % (addressing). That combination was not timed in one
process.

## RED and GREEN

| Run | Where | Commit | Result |
|---|---|---|---|
| RED A, planes | Mac | `d4cc54645` source + branch tests | `test_metal_planes -k last_tile`: 5 failed, 4 passed |
| RED A, kernels | Mac | same | 16 failed: `AttributeError: module 'tessera.metal_planes' has no attribute 'TAIL_ROWS'` |
| RED B, kernels | Mac | `c16bd260b` with master `metal_kernels.py` | 15 of 15 whole-vs-cut cases failed on `np.array_equal` (master's kernels read a cut tile at whole-tile addresses) |
| RED, CPU | BuildBuddy `aafe829d` (child `18afe5f3`) | `f4af9b1b2` (master source + branch tests) | `test_metal_planes` FAILED: 11 failed, 188 passed (the E2M1 byte-for-byte, extent, held-range, incoming-state and scale-field cases) |
| GREEN, CPU | BuildBuddy `960e9d44` (child `929365e2`) | `31f717fcc` | 4 of 4 executed and passed: planes 201, reference 91, widened 20, kernels 1 skipped (no MLX on Linux) |
| GREEN, Mac | Mac | `31f717fcc` | 623 passed |

`test_metal_kernels` skips at module load on every Linux host. A BuildBuddy
pass is not evidence for it; the Mac runs are.
