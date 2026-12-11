# The producer's fused paths on gfx1201: exact, and what they cost

**Date:** 2026-12-11 · **Issue:** #481 · **Box:** celestia (AMD Radeon RX 9070 XT,
gfx1201, wave32, 32 WGPs (64 CUs), 16 GB discrete VRAM, 304 W board power cap; host
Ryzen 7 9800X3D, 61 GiB) · **Image:**
`192.168.1.107:5000/prismaquant/vllm-rocm@sha256:0461258dfe253a3e0baca9c62804a4b41a21ab445b2624b6fca0d51711e14000`
(Python 3.12.14, torch 2.11.0+rocm7.2.4, Triton 3.7.0+rocm7.2.4, hipcc 7.14.60850 /
AMD clang 23) · **Base:** `23b4a4c14`.

Every GPU run held `/tmp/celestia_gpu.lock` in rootless Podman with the source
tree mounted read-only. Receipts: `/mnt/shared/tessera-runs/celestia-481-hip-producer-833995b2a525/`
(see `SUMMARY.md` and `SHA256SUMS` there).

The development runs below used a local tree (`f631756`, not pushed) whose
sources equal the tested commit `876b24ba` except two comments in
`window_viterbi.py`. Its tests predate the corrected ISA gate and one ROCm
skip. The receipt runs on `833995b2` and `876b24ba` (the last section) repeat
the GPU suites, the ISA audits, the Triton probe and the fused wire arm.

gfx1201 is the qualified ROCm producer architecture. `fused_available(device)`
admits a ROCm device only when it is wave32 and its bare `gcnArchName` is in
`window_viterbi._HIP_QUALIFIED` (`gfx1201`), and each device answers for
itself. gfx1151 is compile-only: its ISA audit is clean, but no gfx1151 device
ran the fused paths against the reference, so a gfx1151 device takes the
reference and is not enabled by default.

## Arithmetic: the code objects hold no contraction

`tests/csrc/check_hip_producer_isa.py gfx1201` builds the three producer
extensions through `window_viterbi._load_cuda_extension` and audits the code
object inside each library:

| source | kernels | float FMA-family opcodes | max static + dynamic LDS | max VGPRs | spills |
|---|---|---|---|---|---|
| `window_viterbi.cu` | 108 | 0 | 49 408 B | 233 | 0 |
| `tcq_viterbi.cu` | 17 | 0 | 43 408 B | 46 | 0 |
| `lut_fused.cu` | 14 | 0 | 16 384 B | 108 | 0 |

All 139 kernels are wave32 with fp32 denormals kept (mode 3) and round to
nearest even (mode 0). The only multiply-add opcodes are integer address
arithmetic (`v_mad_u32_u24`, `v_mad_co_u64_u32`, `v_mad_co_i64_i32`).

**The check can fail.** The same audit of a build without `-ffp-contract=off`
fails on 121 of 139 kernels: window Viterbi 108 of 108, TCQ 8 of 17 and LUT 5 of
14. Every one of them holds `v_fmac_f32_e32`, and some also hold `v_fma_f32`
or `v_dual_fmac_f32`. HIP defines `__fmul_rn(x, y)` as `x * y` and hipcc
contracts by default, so the CUDA spelling alone does not keep the multiply
apart on HIP. A compile-only pass for gfx1151 is clean on all 139 kernels; no
gfx1151 device ran them.

The gate's first pattern needed a word boundary after the float type, so it
missed `v_fmac_f32_e32` and the other suffixed forms, and counted 107 failures
here. The window Viterbi zero above was also screened with a looser pattern;
the TCQ and LUT zeros rest on the corrected gate, re-run on the receipt commit.
`tests/test_hip_producer_isa.py` holds the pattern to 22 multiply-add spellings;
on the first pattern it failed 7 of them (BuildBuddy `11a5f66e`).

The Triton kernels are audited too (`_mul` = `v_mul_f32` inline asm,
`enable_fp_fusion=False`). The first gfx1201 Triton run of the window Viterbi
left 25 `.amdgcn` files with zero float FMA-family opcodes, and its 9 cases
(L=10, 12 and 14, arity 1 and 2, R=1..7) matched the reference in states and
SSE. The receipt run audits the Triton code objects of the whole suite, scoped
to the kernels the window, TCQ and LUT builders return. The cache also holds
`kernel_wire._pack_body_uniform_kernel`, whose `s_fmac_f32` comes from an
integer division by a runtime value (a float reciprocal estimate, then an exact
integer correction); it is wire packing, not cost arithmetic. Triton spills are
reported there and not refused: the on-device spill tests for the shipping
tiles pass on gfx1201, and the spilling code objects come from tests that force
other tiles.

## Identity: fused is the reference on gfx1201

**GPU suites.** `--strict-cuda`, 4 xdist workers, one device:

- `test_window_viterbi_cuda.py`, `test_window_viterbi_fast.py`,
  `test_window_viterbi_best_form.py`: all passed on the first gfx1201 run
  (native a1 R=2..14, a2_u8 R=3..8, Triton for every other rate, graph
  capture and replay).
- TCQ, LUT, loader and chunk suites (`test_tcq_viterbi_cuda.py`,
  `test_tcq_fused.py`, `test_lut_fused_cuda.py`, `test_lut_fused.py`,
  `test_lut_eliminate.py`, `test_fused_available_hip.py`,
  `test_cuda_ext_cache_key.py`, `test_window_chunk.py`, `test_packaging.py`):
  577 passed, 0 failed, 98 skipped, `cuda_surface.executed` 444. Every skip
  names a ROCm rule below or a missing `cuobjdump`.

Before the fixes on this branch, the first TCQ and LUT run had 468 failures.
417 were `RuntimeError: External events are disallowed in rocm`, from
`torch.cuda.Event(external=True)` in `tcq_fused._make_ready_event`. The others
were LUT trial costs one or two ulps from torch's `sum`
(`assert 1253075490 == 1253075489`).

**Weights-only wires.** Qwen3-0.6B `model.layers.0.mlp.down_proj.weight`
(1024x3072 bf16, raw sha256 `01cc5c35...`, the #472 unit), `encode_linear`
with `grid`, `q256`, `name` and `verify` only. Each arm is its own process; the
reference arm sets `TESSERA_WINDOW_FUSED_MAX_RATE=0`, `TESSERA_TCQ_FUSED=0` and
`TESSERA_LUT_FUSED=0`.

| unit | gfx1201 fused (path) | gfx1201 reference | CPU reference | blob sha256 | bytes |
|---|---|---|---|---|---|
| `BF16_K1` q256 1792 | 0.221 s (native R=7) | 34.99 s | 185.7 s | `8c1faacb85abba27...` | 2 788 080 |
| `BF16_K1` q256 256 | 2.02 s (Triton R=1) | 35.10 s | 171.0 s | `91992a857c6d2689...` | 428 777 |
| `E4M3_K1` q256 1024 | 0.260 s (native R=4) | 34.75 s | 173.6 s | `4d835ad3df7d60ab...` | 1 592 042 |
| `E4M3_K1` q256 384 | 1.25 s (native R=2, Triton R=1) | 36.11 s | 155.3 s | `75fd039c41cdbab1...` | 608 998 |
| `E2M1x2` q256 512 | 1.30 s (Triton R=4) | 6.95 s | 14.4 s | `0362e11104be8bb0...` | 889 593 |
| `E2M1x2` q256 128 | 2.49 s (Triton R=1) | 8.22 s | 20.4 s | `48d606d5c1a136e4...` | 299 760 |

Each row is one blob: the three arms wrote the same bytes. The times are the
second of two encodes in one process.

The September GB10 blob for `BF16_K1_R1792` (`873af26a...`, 2 788 066 bytes,
Tessera `33d3a050`) is not comparable: the wire grew 14 bytes between
`33d3a050` and this base. No GB10 run was taken here (both Sparks run v88).

## Failure behaviour

An out-of-range `ctl` reaches the kernel's bound check and `__trap()`
(`__builtin_trap()` on HIP). The launch fails with
`AcceleratorError: unspecified launch failure` at the next synchronization and
the HSA queue aborts. That is the same class of failure as CUDA's trap: it is
not silent and it does not hang.

One development run of `test_tcq_fused.py::test_the_campaign_call_shape_matches_reference_and_graph`
under four xdist workers stopped in `hipGraphLaunch` (from `CUDAGraph.replay`)
for nine minutes with the GPU idle, and was killed. The same sequence in one
process completes on this branch (reference 0.44 s, fused 0.21 s, graph capture
1.52 s, replay 0.33 s), and the base tree's reference graph at the same shape
captures in 1.68 s and replays in 0.36 s. In the receipt runs it passed alone
(twice) and inside the whole file under four workers (207 passed). The stall
is not explained; [issue 2963](https://github.com/RobTand/tessera/issues/2963)
holds it.

## Device memory: one lm_head-shaped Viterbi call, and a whole lm_head encode

`viterbi_window(targets[248320, 2048], ...)` with the default chunk
(`window_cost.window_chunk`, a function of the shape and the path's traceback
row only), one call per rate, on a device with 16 304 MB. The latency-bound
rates have a chunk of a few columns, and a whole call at a1 R=1 ran for more
than 12 minutes at about 72 W, so every rate ran two default chunks while it
held ballast equal to the other columns' float32 targets, float32 weights and
int64 states. Three whole calls check that model.

| arity | rates | default chunk (columns) | peak allocated |
|---|---|---|---|
| 1 | 1 (Triton) | 2 | 12.21 GB |
| 1 | 2, 3 | 8, 16 | 12.23, 12.24 GB |
| 1 | 4..10 | 33..429 | 12.39..12.41 GB |
| 1 | 11..14 | 512 | 11.19, 10.17, 9.66, 9.41 GB |
| 2 | 1, 2 (Triton) | 4, 8 | 10.17, 10.18 GB |
| 2 | 3..8 (native `a2_u8`) | 33..476 | 10.33..10.38 GB |

| whole call | seconds | peak allocated | peak reserved | ballast model |
|---|---|---|---|---|
| a1 R=7 | 12.06 | 12.393 GB | 14.179 GB | 12.394 GB |
| a1 R=14 | 15.96 | 9.408 GB | 10.173 GB | 9.408 GB |
| a2 R=5 | 12.75 | 10.365 GB | 12.335 GB | 10.368 GB |

The largest peak is 12.41 GB, of which 8.1 GB are the call's own targets,
weights and states. No rate needs a smaller chunk for one call on a 16 GB
board, so `WINDOW_CHUNK_BYTES` stays as it is and the SSE rounding does not
move: the chunk is the same on every board.

**A whole lm_head encode does not fit.** `encode_linear` of the real Qwen4-35B
`lm_head.weight` (`[248320, 2048]` bf16), weights-only, at the v88 candidate
rungs `TESSERA_BF16_K1` q256 640 (R=2 and 3) and `TESSERA_E4M3_K1` q256 1408
(R=5 and 6), ran out of device memory after 1.7 s: 14.69 GiB allocated and
another 1.89 GiB (one float32 `[248320, 2048]`) requested. That is before or
around the first Viterbi call, so the chunk budget is not the cause.
The allocator snapshot at the OOM (BF16 q256 640) holds three int64
`[248320, 2048]` planes of `encode._encode_unit_steps`, 4.07 GB each
(`anchors`, `completion_bits` and `codes`, `encode.py:3610-3613`), the float32
weight from `apply_rotation` (2.03 GB), the bf16 weight (1.02 GB) and the uint8
body plane (0.51 GB). The options, none of which moves bytes, are in
[issue 2964](https://github.com/RobTand/tessera/issues/2964). Routed-expert
units fit: the 1 248-wire v88 slice below peaked at 9.47 GB allocated. As before, the native and reference
paths can choose different chunks (their traceback rows differ), so their
SSE floats can differ in the last bit. The states do not differ, and the
tests compare the SSE at a matched explicit chunk.

## Throughput and energy: a v88 wire-shard slice

The run used the real v88 stage, `prismaquant.pact_campaign` `wire_shard` (repo
`a13aa2fceb`), on the job `wire-model.layers.0.mlp.experts-0-768.json` with
`start=0, end=48`: 48 (expert, projection) units in 26 formats, 1 248 wires.
It used the same plan, topology, Hessian references, `hout_diags`, calibration
and source pins as v88, read-only. Four checks were bypassed because this box is
not a Spark and runs this branch: the Spark-host check, the serving-image check,
the measured-environment check and the Tessera runtime pin. The source digest
cache was a copy under `/tmp/celestia-bench`. Board power is `power1_average` of
the RX 9070 XT read every 0.5 s on the host.

| | celestia, this branch | GB10 sparky, v88 (Tessera `23b4a4c14`) |
|---|---|---|
| wires | 1 248 (units 0..47) | 19 968 (all 768 units) |
| wall time | 598.8 s | 3 679.2 s (Flux `f7h8XCjjhwM`, from `v88_chain.log`) |
| wires per second | **2.08** | **5.43** |
| board power | 191.7 W mean, 364 W peak sample, 37 W idle, GPU busy 96.6 % | not measured here |
| energy | 114.9 kJ | not measured here |
| wires per kJ | **10.9** | at least 38.8 if GB10 draws no more than its 140 W envelope (a bound, not a measurement) |
| device memory | 9.47 GB allocated, 15.50 GB reserved (peak) | not measured here |

On this workload celestia encodes at 0.38 times the GB10 rate and at most 0.28
times its work per joule. The celestia watts are the GPU board alone (sysfs
`power1_average`), and the GB10 bound uses the whole SoC's 140 W, so the bound
favours celestia. Per expert (3 projections x 26 formats) that is
37.4 s against GB10's 14.4 s; a whole layer of 256 experts would take about
160 minutes against 61.3. That figure is extrapolated from 1/16 of a layer;
between 4 and 48 units the peak allocation rose from 4.8 to 9.5 GB, with 15.5
of 15.9 GiB reserved, so whether a whole layer fits is not measured.

The same stage with every fused path off (`TESSERA_WINDOW_FUSED_MAX_RATE=0`,
`TESSERA_TCQ_FUSED=0`, `TESSERA_LUT_FUSED=0`), which is what celestia ran
before this branch, against the fused path on the same two units:

| units 0..1, 52 wires | wall time | wires/s | mean power | energy | wires/kJ |
|---|---|---|---|---|---|
| reference | 621.5 s | 0.084 | 204.3 W | 127.0 kJ | 0.41 |
| fused | 31.4 s | 1.654 | 161.3 W | 5.06 kJ | 10.3 |

All 52 Hessian-aware wires, with `hout_diags`, are byte-identical between the
two arms and to the same wires of the 48-unit run. On the real Hessian path,
then, the fused HIP paths are the reference bit for bit, at 19.8 times the
speed and 25 times the work per joule. The wall time includes the start-up (7.2 s to the
first GPU work). A 104-wire run (units 0..3) took 80.6 s, 1.29 wires/s and
131 W mean, 9.8 wires per kJ, with start-up a larger share. The HIP kernels run
the launch shapes tuned on GB10 (`_cuda_bc`, `MIN_BLOCKS`, Triton tiles); none
was tuned for RDNA4 here.

Of the 1 248 Hessian-aware wires, 258 are byte-identical to the GB10 v88 wires
for the same units and formats, and all 1 248 have the same size. A
Hessian-aware wire is not expected to match across the two ISAs; see
`tessera-gfx1201-hessian-divergence-2026-09-13.md`.

## Receipt run

The branch was tested at `876b24ba2ea96b201aaabc46bf35642af4184e9e`; the commit
that adds this receipt changes only documentation. The receipt run cloned it
on celestia, with the source identity verified (sha256 `333cb64c...`).
`833995b2`, which differs only in the gate's file argument and two comments,
gave the same counts (sha256 `d369054f...`):

- GPU suites under `--strict-cuda`, 4 workers: 2 682 passed, 0 failed,
  100 skipped, 0 uncollected, `cuda_surface.executed` 2 271. The campaign
  shape test is deselected from that run and run alone: 1 passed.
- `check_hip_producer_isa.py gfx1201` with the cache's Triton code objects: 490 kernels (139 native
  and 351 Triton code objects of the cost kernels), 0 failures. gfx1151
  compile-only: 139 kernels, 0 failures. Contraction on: 121 of 139 fail.
- On `454e4bc3`, whose sources equal `876b24ba` except two comments: the Triton probe (L=14 a1
  R=1, 2, 4 and 7, L=14 a2 R=1, 2 and 5, L=12 a1 R=3, L=10 a2 R=4), 9 of 9
  cases equal to the reference in states and SSE; the six weights-only wires,
  the same six blobs as the table above; and the two-unit v88 slices.

A device RED for the fused paths is their absence on the base: on `23b4a4c14`
the same GPU files on gfx1201 give 24 passed and 2 335 skipped ("the fused
window Viterbi is an NVPTX path", "the fused TCQ trellis is a CUDA path").
`test_window_viterbi_cpu.py::test_the_persistent_step_spills_at_no_rate_the_wire_can_carry`
compiled the AMDGCN `_mul` spelling for sm_121 on a ROCm torch and the process
died with `error: couldn't allocate output register for constraint 'v'`; it
now skips on a ROCm torch, as its LUT twin does.

BuildBuddy, CPU executors: 44 targeted targets on `0519b463` passed
(`b78262db`); 8 on `833995b2` passed (`7e2ee643`); 24 on `876b24ba` passed
(`35dc3318`), five of them the other tests that patch `torch.version.hip` and
reach these modules. The REDs on the base
sources failed where the fixes are (`69954960`, `11a5f66e`).

## R2 re-run after the R1 audit fixes

The R1 audit found that the ISA gate read only slot 1 of a dual-issue line,
only the kernel bodies, and no float WMMA. It also found that the gate gave
every Triton code object 0 bytes of dynamic LDS: Triton's LDS is one external
array, which the AMD driver sizes from the `shared` of the launch metadata.
The fixes are on top of `30c2c842`. They are tested at
`255f122f2ff2845059462d5fbcad2f3f74b2c1da`; the commit that adds this section
changes only documentation. Receipts:
`/mnt/shared/tessera-runs/celestia-481-hip-producer-r2-255f122f2ff2/`. The
Triton cache was new for the run, so each audited Triton code object was
compiled from the tested commit.

- GPU suites under `--strict-cuda`, 4 workers: 2 726 passed, 0 failed,
  145 skipped, 0 uncollected, `cuda_surface.executed` 2 271, source identity
  verified (sha256 `b53c7dfb...`). The campaign-shape test, run alone: 1 passed.
- The hardened gate, gfx1201, with the cache's Triton code objects: 467 kernels
  (139 native and 328 Triton code objects of the cost kernels), no other
  function in `.text`, 0 failures. Largest static plus dynamic LDS: window
  49 408 B, TCQ 43 408 B, LUT 16 384 B, Triton 16 384 B (dynamic 16 384 B, read
  from `shared`).
- Contraction on: 121 of 139 fail, as before; `v_dual_fmac_f32` is in 100 of them.
- gfx1151 compile-only: 139 kernels, 0 failures. gfx1151 stays on the reference.

## Not measured

- No GB10 run of this branch: both Sparks are reserved for v88. No CUDA device
  ran the refactored loader; the CUDA module name, key and flags are unchanged by
  construction and `test_cuda_ext_cache_key.py` holds them on CPU.
- A whole lm_head-sized encode does not fit on a 16 GB board (above, issue 2964).
- gfx1151 is checked compile-only; no gfx1151 device ran these kernels.
- The LUT swap passes stay on the reference on a ROCm torch, so the HIP native
  and Triton LUT replicas are audited and agree with each other, but they do
  not run in an encode there. Each device's reference LUT cost sums in that
  device's torch order, so a LUT table can differ by box when a trial lands
  within an ulp of the accept threshold. That did not happen on this unit; how
  often it happens is not measured
  ([issue 2960](https://github.com/RobTand/tessera/issues/2960)).
