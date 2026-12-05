# GB10 decode gap for #2412: static audit and plan

CPU-only work from 4 December 2026, on branch `tessera-2412-gb10-decode-prep`. No GPU job ran. Every millisecond figure in this file is a **screen**: the archived decode histograms contain kernel counts and no durations. The GB10 harness below takes the measurements that decide each figure.

Baseline: Wave 2C at `e3675a99a`, LFM2.5-8B-A1B, vLLM decode graphs. Decode tok/s at B1/B4/B8 was 65.845/186.898/296.494 for `wave2b-wire-match` and 74.739/232.045/385.588 for `tessera-stock-nvfp4-t2`. The ITL gaps were +1.792/+4.154/+6.245 ms. [Wave 2C results](/mnt/shared/flux-jobs/competitive-scorecard-phase0-20261202/receipts/nvidia-sm121-wave2c-pact-t2/WAVE2C_RESULTS.md)

## 1. What a decode step contains

The model has 24 layers (18 short-conv, 6 attention), 2 dense MLP layers and 22 MoE layers. Each MoE layer has 32 experts, top-4, hidden 2048 and expert width 1792 (`/mnt/shared/models/LFM2.5-8B-A1B-BF16/config.json`).

Per-step CUDA activities, from the B8 histograms of the attest jobs (wire-match `wave2b-wire-match-attest-graph-q05Zwh`, stock `nvidia-sm121-vllm/jobs/slot-fixed-auto-ZpalqC`):

| Family | wire-match | stock T2 |
|---|---|---|
| All activities | 987 | 422 |
| Routed projections | 40 `routed_fused_kernel` (20 BF16_R1024 value layers × 2) + 7 E2M1 | 44 `routed_proj` |
| Routing preparation | 22 `scatter_add`, 22 `warpMergeSort`, 44+44 CUB scan, 111 int fills, 22 gathers, 45 int/long copies, 22 `arange`, 22 add, 22 `div_floor`, 20 scatters (B8 only), 193 `memcpy32_post` | 22 `build_group_worklist`, 22 `reduce_topk`, 37 `memcpy32_post` |
| Token sum | 22 `token_sum_kernel` | fused into `routed_proj<…, true>` |
| Dense modules (16) | 15 T2 quantize + 27 dense launches + 23 `dense_reduce_t2_kernel` (+ E2M1 dense) | 16 BF16 cutlass GEMMs |
| Short-conv BF16 GEMMs | 36 cutlass + 36 BF16 mul | the same |

The constant count difference (565 to 587 activities at B1, B4 and B8) cannot explain an ITL gap that grows from 1.8 to 6.2 ms. The growth comes from work that scales with the experts touched.

### Confounds in the published gap

1. **Module coverage.** The stock arm runs the 16 dense modules (attention q/k/v and o, two dense MLPs) as BF16 GEMMs (34 instead of 18 `cutlass_80_wmma…128x2` launches). Wire-match runs them packed at about 4.25 bpp. This gives wire-match about 222 MB less read per step, which is about 0.9 ms at 250 GB/s (screen).
2. **Compile mode.** Wire-match ran `{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY"}`. The stock arm ran vLLM's default compilation (its histogram has Inductor `triton_red_fused_*` kernels; `http-config.json` has no `--compilation-config`). The size and sign of this effect are unknown.
3. **No durations.** The histograms count kernels and do not time them.

## 2. Screen model of the gap

`gap(B) = routed_excess(B) + node_overhead - dense_advantage`, with `D(B) = 32 (1 - (7/8)^B)` distinct experts per layer under uniform routing (4, 13.3 and 21.0).

All inputs here come from one run per arm: the p50 ITL of the wire-match attest run (`http-B{1,4,8}.json`: 15.234/21.340/27.288 ms) and of the stock T2 trial (`trial-1-1-B{1,4,8}.json`: 13.337/17.052/20.381 ms). On these runs the gaps are 1.90/4.29/6.91 ms. The per-row slope is 1.72 ms/row for wire-match and 1.01 ms/row for stock.

Both arms see the same routing. The stock arm reads about 10% more routed bytes (4.5 against 4.06 bpp), so the wire-match routed path does the marginal expert work at about 0.53 of the stock arm's efficiency. With `c = 7.04 ms / (D(8) - D(1))` per expert-layer step, `routed_excess = 0.71 c D(B)` gives 1.2, 3.9 and 6.2 ms. The residual, `gap - routed_excess`, is 0.7, 0.4 and 0.7 ms, which is constant within the noise of single runs. With the dense advantage of about 0.9 ms, the node overhead is about 1.3 to 1.6 ms, or about 2.3 to 2.8 µs for each of the about 565 extra nodes. The model agrees with itself, but it is a screen until the trace phase times it.

## 3. Ranked candidates

| Rank | Candidate | B1 | B4 | B8 | Decided by |
|---|---|---|---|---|---|
| 1 | Routed BF16_R1024 decode path (where the routed excess lives; what 1a/1b recover is unknown) | ≤ 1.2 | ≤ 3.9 | ≤ 6.2 | `attest` breakdown (`routed-proj` kernel ms against the byte floor) and paired `fixed` periods |
| 2 | One-kernel route worklist (replaces about 20 of about 25 nodes per MoE layer) | 1.0–1.3 | 1.0–1.3 | 1.0–1.3 | `attest` breakdown (`routing-prep` kernel + gap ms) |
| 3 | Promote the E4M3 module launch and delete `TESSERA_DENSE_MODULE_LAUNCH` (65 to 30 dense nodes, makespan split) | 0.1–0.2 | 0.1–0.2 | 0.1–0.2 | `parity` + paired `dml` periods |

The figures are ms of ITL per step, as screens. Rank 1 is where the routed excess lives, not what one change recovers: it is the upper bound if the routed path reached the stock arm's per-expert efficiency. Ranks 2 and 3 do not explain the growth with batch.

### Candidate 1: routed decode schedule (no wire change)

Two causes can explain the routed excess, and the archive cannot separate them:
- **Bandwidth-bound with too few bytes in flight.** Change 1a addresses this cause.
- **Producer LUT-decode-bound.** The producers decode every weight through the shared-memory table, independent of M. A prefetch then recovers nothing.

The `attest` decision rule (harness README) separates them: compare `routed-proj` kernel ms with the step's routed bytes at the repo's measured 232.2 GB/s (`routed_fused.py`, `DENSE_ITEM_FIXED_BYTES` note) and at the stock `routed_proj` rate. These figures are assumed and not measured on this path: 273 GB/s peak, 0.8 µs loaded DRAM latency and about 160 GB/s L2-to-SMEM per SM.

Evidence for the bandwidth cause:
- `routed_fused_kernel` (`routed_fused_window.cu:904`, `__launch_bounds__(THREADS, 1)`, grid = SM count) streams each item's words through `WORD_STAGES = 3` stages (`:187`) of `w_stage_ints(slot_words) = 2 * BK * slot_words` ints (`:343`). At rate 4 that is 2 KiB per stage, so about 6 KiB is in flight per SM.
- Little's law for 273 GB/s across 48 SMs needs about 4.5 KiB per SM at 0.8 µs latency (assumed). 6 KiB is enough at that latency and is not enough when the loaded latency rises above about 1.1 µs. The kernel prefetches only the activation, into L1 (`prefetch_a`, `:1196`). It never prefetches weight words into L2.
- The stock arm's `routed_proj` issues `cp.async.bulk.prefetch.L2` for the expert's full row slice before it starts (`multi_term_nvfp4.cu:739-740`).

**Change 1a.** When the producers claim an item, one thread issues `cp.async.bulk.prefetch.L2.global` for the item's word span over all K. The span is the 512-row tile span on the legacy layout, which the neighbouring items of the same expert also read at decode. Prefetch has no semantic effect, so the bits cannot move. Check the L2 footprint (48 × 133 KB in flight) and the M512/M2048 prefill.

**Change 1b.** Claim order: items of one expert are contiguous (`sbg = item / p.n_blocks`, `:1016`), and 48 persistent CTAs claim with one `atomicAdd` each (`:977`). With 28 gate/up items (and 16 down items) per expert, nearly every claim changes the expert. `if (e != last_e)` (`:1071`) then restages 2 × 32 KiB of tables (or 32 KiB for down) from L2. At B8 that is about 48 MB of L2-to-SMEM traffic per layer against about 117 MB of weights. Its exposed cost is about 1.5% per item (screen: 64 KiB at about 160 GB/s per SM, against 133 KB at about 5 GB/s per SM). Claiming contiguous runs of `ceil(items / sms)` at decode (equal-cost items) cuts the reloads to at most 2 per CTA. This is a smaller win, and it is bitwise (the item-to-output mapping does not change).

The BM=64 row use at decode is 1.6% to 2.4%. MMA is not on the critical path of a bandwidth-bound decode step, so a smaller tile is not ranked.

### Candidate 2: one-kernel route worklist (graph-capture safe, exact)

`_routing_tables` (`routed_class_dispatch.py:134-155`) runs on every MoE layer:
- `to(int64)` (`:144`), `zeros` ×2 and `ones_like`, and `scatter_add_` (`:146`);
- `cumsum` into a slice (`:148`): one CUB init and scan, and one D2D copy;
- stable `argsort` (`:149`, `warpMergeSortKVInPlace` plus `arange`);
- `to(int32)` (`:150`) and the gather (`:151`);
- `_item_off` per declared width (`:127-131`): `zeros`, add, `div_floor`, CUB init and scan, and one D2D copy.

`_UniformWindowKernel.launch` clones the counter seed twice per layer (`routed_fused.py:1256`). The four D2D copies per value layer (`:130`, `:148`, and two at `:1256`) account for 80 of the 156 extra `memcpy32_post`. The `attest` timeline attributes the rest by order.

The in-tree exemplar is `build_group_worklist` (`multi_term_nvfp4.cu:635`): one CTA does the counts, the bases and the scatter. Its `atomicAdd` scatter is not stable. Tessera needs a stable rank, so that `flat_sorted` equals the stable `argsort` bit for bit. The design:
- one CTA (1024 threads) per layer;
- per-warp `__match_any_sync` ranks with per-warp per-expert counts in shared memory (32 warps × E ints: 36 KB at E = 288);
- outputs: `offsets`, `flat_sorted`, `rw_sorted`, every declared `item_off` width and the counter seeds, into preallocated outputs.

Every output is an integer or a gathered float, so parity is `torch.equal` on every plane against `_routing_tables`, in eager and in replay, with duplicate and empty experts. This is O(P), so it is the only path at all T, and there is no small-T threshold. Measure M512/M2048 prefill, because prefill takes the same path.

### Candidate 3: E4M3 module launch, then delete the switch

Read the switch's effect from the code:
- **(a) E4M3 T1/T2 multi-role modules.** `_run_dense` (`native_window.py:255`) calls `dense_forward_roles_t2` once per module: one launch, with the split reduced in the kernel. The default calls `dense_forward_t2` once per role (`:268`), which is one launch per role (`routed_fused.py:1859`) plus a `dense_reduce_t2_kernel` per split role. Per step this is 15 quantize + 27 launches + 23 reduces = 65 nodes against 15 + 15 = 30.
- **(b) Single-role E4M3 modules.** One launch either way. The switch replaces the reduce launch with the in-kernel fixup and the bandwidth split with the makespan split. A 4096-row role at decode takes 3 instead of 2.
- **(c) Single-role value/BF16 modules.** Before `03d22982e`, `dense_k_split` read the switch, so the value family moved from the bandwidth model to the makespan model without a change of launch. Since `03d22982e` (this branch), the launch shape owns the model (`fixup=`, `routed_fused.py:1686`), and the value family is the same under either setting. This makes it a bitwise control for the A/B. Pre-fix failure lines (Flux `ƒ6MoGcYQ8kX`): `assert [3, 3, 3] == [2, 2, 3]` at setting 1 and `assert [2, 2, 2] == [2, 2, 3]` at setting 0.

Promotion patch (after GB10 `parity` passes and the `dml` periods show a strict improvement at B1/B4/B8 and no M512/M2048 regression):
- `_run_dense` always takes `dense_forward_roles[_t2]` for E4M3;
- delete `ENV_DENSE_MODULE`, `dense_module_launch_enabled`, `dense_forward_t2` and the `fixup=False` T2 grouping in `_dense_roles`;
- delete `dense_reduce_t2_kernel` if nothing else reaches it;
- delete the switch tests and the switch prose in `docs/ARCHITECTURE.md`.

This moves served bits at decode (a different split is a different K order). Served KL against the BF16 teacher (`replaykl`, both settings) is the quality receipt.

## 4. GB10 harness (ready, not submitted)

Path: `/mnt/shared/flux-jobs/tessera-2412-prep/gb10/` ([README](/mnt/shared/flux-jobs/tessera-2412-prep/gb10/README.md)). `submit.sh` refuses every job until the lead creates `GO`, because the Sparks are reserved for #2405 (Contract v81). None of it has run on a GPU. It was checked with `bash -n`, `py_compile`, a refused dry run, and a dry run of the kernel classifier over every archived kernel name.

| Phase | What it measures |
|---|---|
| `warm` | builds the extension cache once per source commit |
| `gputest` | the four test files that `03d22982e` touches, `--strict-cuda`, surface JSON under `/out`: device coverage of the edited CUDA tests and of the removed clamp |
| `parity` | the four LFM2 dense module shapes at R1088 (q/k/v, o, w1/w3, w2). E4M3 T2, E4M3 T1 and value family. M 1/4/8/64/512. Forced-split bitwise equality of setting 0 and setting 1. Value-family bitwise control at the natural split. Eager against two replays and a replay on new inputs, per setting. Natural splits and their ulp difference, informational |
| `fixed` | paired, interleaved ABBA/BAAB periods (frozen Phase 1 plan) for `dml` (wm0 against wm1) and `stock` (wm0 against t2, the same source and compile mode): B1/B4/B8 decode tok/s, ITL p50/p95, rail W, tok/J |
| `attest` | (`t2` also in `compile` mode, the published reference) ordered per-kernel timelines of 16 decode steps per width. `classify.py` charges each kernel its duration plus its preceding idle gap and gives ms per family: routed-proj, routing-prep, token-sum, dense-quant/proj/reduce, attention, short-conv, bf16-gemm, norm-act. It also checks that the setting reached the worker (dense reduce launches > 0 at 0 and = 0 at 1) |
| `prefill` | M512/M2048 TTFT and input tok/s. Run `wm0` on `e3675a99a` and on `faaf696` for the post-#2357 delta |
| `replaykl` | served KL against the BF16 teacher for each setting |

## 5. CPU receipts

| Job | Commit | Result |
|---|---|---|
| `ƒ6MoGcYQ8kX` (red) | `053fe4896` + the new test | 2 failed as required (lines in §3); Flux exit 0, payload exit 0, scratch removed |
| `ƒ6MoGcTxAuV` (green) | `03d22982e` (pre-rebase `c92263e79`) | 18 passed, 336 skipped; `build_files --check` passed; `graph_impact check --base 053fe4896`: U 13.3% → 13.3%, SCC max 1 → 1, new edges 0; Flux exit 0, payload exit 0, scratch removed |

Population of the green run: NO CUDA (torch 2.10.0+cpu), x86 `dl380g10`, `-n 4`. Skips verbatim: 298 "the lane is a CUDA kernel", 21 "dense WINDOW FP8 requires NVIDIA CUDA", 17 "needs a CUDA device". The CUDA-gated tests that `03d22982e` touches (`test_a_split_that_leaves_an_item_fewer_than_three_chunks_is_refused_by_the_fixup_only`, the GLM-shape and regime tests) did not run. The harness's `gputest` phase covers them on GB10, before `03d22982e` merges. No other forced-split site relied on the removed clamp: `test_dense_fused_window_t2.py:73` forces 1 or 2 at K = 256 (fixup max 2), and `test_dense_fused_window.py:1147` forces 1. Receipts: `/mnt/shared/flux-jobs/tessera-2412-prep/cpu/`.

## 6. Addendum: the kernel commits (4 December, CPU and compile gate only)

Branch `tessera-2412-gb10-decode-kernels`. No GPU job ran. Nothing below is a GB10 timing or a GB10 parity result.

| Commit | Change |
|---|---|
| `0ef112511` | Candidate 2: `route_worklist`, one CTA builds the routing tables and zeroes the claim counters |
| `0e954f95f` | Candidate 1b: routed items claimed in runs of `ceil(N / grid)` |
| `ba37cb629` | Candidate 1a: per-item `prefetch.global.L2` of the item's words |
| `fdd0807e8` | Two pre-existing nvcc warnings cleared without a SASS change (#2451 holds the third) |

**Correction to candidate 1a (§3).** The legacy word layout is strided: a column holds `16 * rate` words per 512-row tile, and a 64-row half reads `2 * rate` of them (`col_map`, `cw0 = p * 16 * RL`). A bulk prefetch of "the 512-row tile span" reads the whole tile, which is 512 KiB at rate 4 and K 2048, about 4 times the item. `ba37cb629` prefetches only the 32-byte sectors the copies read, 128 KiB per LFM2.5 gate/up item.

**Correction to candidate 1b.** A guided claim (CAS loop on the counter) was considered and rejected. 48 CTAs on one address serialise up to 48 L2 round trips at the first claim. The fixed run takes one `atomicAdd` per run.

**Compile gate.** nvcc 13.0.88 (conda-forge, CPU only) builds `routed_fused_window.cu` for `sm_121` (E2M1: `sm_121a`) with each loader's own flags (`_cflags`) on x86 Flux. The gate reads `ptxas -v`, `cuobjdump --dump-sass` and `--dump-resource-usage`. Two header shims and one host-declaration patch for glibc 2.41 are recorded in `/mnt/shared/flux-jobs/tessera-2412-kernels/` (`shim/`, `toolkit-glibc241.patch`). It is a screen. The receipt for the binary that GB10 runs is the harness `sass` phase.

| Job | Commit | Functions (value / E4M3 / E4M3-MMA / E2M1) | Stack, spill, LDL, STL | Warning lines | New vs base |
|---|---|---|---|---|---|
| `ƒ6Ng4rCHZBm` | `b69f2b270` | 156 / 256 / 292 / 156 | 0 | 3 / 33 / 32 / 22 | -- |
| `ƒ6NivuGXxFy` | `0ef112511` | 162 / 262 / 298 / 162 | 0 | 3 / 33 / 32 / 22 | 0 |
| `ƒ6NivuF3xyd` | `0e954f95f` | 162 / 262 / 298 / 162 | 0 | 3 / 33 / 32 / 22 | 0 |
| `ƒ6Nq2Ex49tB` | `ba37cb629` | 162 / 262 / 298 / 162 | 0 | 3 / 33 / 32 / 22 | 0 |
| `ƒ6Nq2EyY9AX` | `fdd0807e8` (code tree of the branch tip) | 162 / 262 / 298 / 162 | 0 | 2 / 2 / 2 / 21 | 0 |

The base warnings are #549-D (`cm_nxt`, every library), #128-D (30 lines, T2 dense fixup), #177-D (`mma16832_e4m3`) and, in E2M1 only, 20 more #177-D unused shared helpers. `fdd0807e8` clears #128-D and `mma16832_e4m3`. #2451 holds the rest. The per-function SASS opcode histograms move as follows (register counts: see the correction below):
- `0ef112511` adds the 6 worklist instantiations (40 registers) and moves no existing function in any library, E2M1 included (see the correction below).
- `0e954f95f` and `ba37cb629` each move exactly the non-dense routed kernels (45 value, 60 E4M3, 96 E4M3-MMA) and no E2M1 function.
- `fdd0807e8` moves nothing.

At `ba37cb629` the value library has 720 `CCTL.E.PF2` sites. Before that commit it has none.

**Correction (5 December): register counts did change.** The gate keyed each function by its raw mangled name. nvcc names the anonymous namespace `_GLOBAL__N__<hash>_<len>_routed_fused_window_cu_<hash>`, and both hashes change when the source text changes. So the functions of every edited build were unmatched, and each register delta read as zero. `sass_gate.py` and `sass_moved.py` now remove that namespace by its mangled length (`/mnt/shared/flux-jobs/tessera-2412-prep/gb10/overlay/sass_names.py`), and a base function with no match fails the gate. Recount of the same archived builds, each commit against its parent (`campaign/x86-r1-recount.txt` in the GB10 harness directory):

| Commit vs parent | value | E4M3 | E4M3-MMA | E2M1 |
|---|---|---|---|---|
| `0ef112511` | +6 functions, 0 moved | +6, 0 moved | +6, 0 moved | +6, 0 moved |
| `0e954f95f` | 10 moved, -2 to +1 registers | 2 moved, -1 | 12 moved, -4 to +1 | 0 |
| `ba37cb629` | 14 moved, +1 to +14 | 14 moved, +1 to +12 | 16 moved, +2 to +16 | 0 |
| `fdd0807e8` | 0 (no SASS change) | 0 | 0 | 0 |

The GB10 `sass` phase (the binaries that the Spark built, `cuobjdump` from the serving image) gives the same counts at every commit. It also shows 0 stack, 0 local, 0 `LDL` and 0 `STL` at all five commits. With normalized names, the E2M1 opcode comparison of `0ef112511` is conclusive: no existing function moved.

**CPU tests** (x86 `dl380g10`, torch 2.10.0+cpu, NO CUDA, 0 tests allocated on the device; the green run's 3536 skips are CUDA, ROCm, vLLM, PrismaQuant and box-artifact reasons, verbatim in its stdout):

| Job | Commit | Result |
|---|---|---|
| `ƒ6NP5sNEbou` (red) | `b69f2b270` + the new CPU tests | 2 failed as required: `TypeError: _routing_tables() takes 5 positional arguments but 6 were given`; `AttributeError: '_Routing' object has no attribute 'claim'` |
| `ƒ6NtaPNQ5Y3` (green) | `fdd0807e8` | 8383 passed, 8 failed, 3536 skipped. The 8 failures are the base check's 8, at the same lines: `test_issue_refs.py:104` (stale issue snapshot), `test_rung_allowability.py:221` and `test_rung_performant_policy.py:710` (`jsonschema` absent from the venv), `test_kernel_shape_guards.py:367` x3 and `:499`, `test_kernel_window.py:635` (Triton CPU interpreter) |
| `ƒ6NqGuBxGeB` (base check) | `b69f2b270` | the files that failed in green, alone: 8 failed, 126 passed, 31 skipped, the same 8. An earlier run of the same selection on a pre-rewrite tip also timed out twice in `test_ig790_verify.py` subprocesses under 8 workers; that file alone on the tip passed (3 passed, `ƒ6NqgYisrab`), and it passed in `ƒ6NtaPNQ5Y3` |

The green run is every test file whose graph closure holds a file that the branch changes (`tools/bazel/graph.py` selectors: 370 files), `-n 8`. `build_files --check` and `graph_impact check --base b69f2b270` passed (SCC max 1 → 1).

The CUDA-gated tests that these commits add (`test_route_worklist.py` parity, graph replay and refusals; `test_routed_claim_schedule.py`) have not run. They have no pre-fix failure line from this box. The harness `gputest` (`GPUTEST=kernels`), `kparity` and `sass` phases cover them on GB10.

## 7. Addendum: GB10 results (4-5 December)

Harness: `/mnt/shared/flux-jobs/tessera-2412-prep/gb10/` (`campaign/LEDGER.tsv` lists every job; `campaign/DECISION-RULE.md` was written before the first timed period). One Spark GPU job at a time through Flux. Timing pairs: the frozen Phase 1 plan, four blocks ABBA, BAAB, ABBA, BAAB, all on `sparklina`, uninstrumented fixed-token periods, `WIDTHS=1,4,8,16,32`. Power is the 30 Hz NVML rail over the decode span; GB10 `gpu_utilization` is not read.

**Correctness, all on GB10 (`--strict-cuda`, 0 skipped, 0 uncollected).**

| Check | Commit | Result |
|---|---|---|
| `kernels1` gputest `ƒ6SmfT354zj` | measured winner `4dc606c5b` | 998 passed, 912 allocated on the device |
| `dense` gputest `ƒ6SoKiCWQVM` | `4dc606c5b` | 354 passed, 335 allocated |
| kparity `ƒ6Sm3CfDXd1` | `4dc606c5b` | 144 worklist cases equal the torch tables; 36 grid checks equal; 36 routed output hashes equal `b69f2b270`'s |
| sass `ƒ6SkmkWfejh` vs `ƒ6Ss8FSmuyH` | `4dc606c5b` vs `0ef112511` | 0 stack, local, `LDL`, `STL`; 884 functions; 0 register and 0 opcode-histogram moves |
| RED `ƒ6RzqkCM8po` | `b69f2b270` + `test_route_worklist.py` | 173 failed, API only: `TypeError: _routing_tables() takes 5 positional arguments but 6 were given` (131), missing `WORKLIST_EXPERTS_MAX` (33), `route_worklist` (8), `claim` (1) |
| RED `ƒ6S2kGuBaqD` | `fdd0807e8` + the capacity test | 1 failed, behavioral: `RuntimeError: the route worklist serves 1 .. 1228 experts in 49152 bytes of shared memory, not 1229` |

**Measured source and shipped source.** The GB10 jobs above ran `4dc606c5b` (the kept commits on master `ef6a5b644`). The branch is rebased on `47c9d81b1`, whose only change to the routed build is that `routed_fused._cflags` no longer passes `-std=c++17`. The x86 sm_121 compile gate (nvcc 13.0.88, the loaders' own flags) built both trees: `ƒ6WrhttQ3aP` (`4dc606c5b`) and `ƒ6WvRbgBR4s` (the rebased tree). All 884 functions match under normalized names, with 0 register deltas, 0 opcode-histogram moves, 0 stack, spill, `LDL` and `STL`, and no new warning.

**Exact-HEAD GB10 verification (`3bce1d658`, 5 December).** All five `campaign/q4.txt` checks ran one at a time on portable `--requires=gb10` (`torch 2.13.0+cu130`, NVIDIA GB10; all Flux exit 0, payload exit 0, scratch removed; receipts under `/mnt/shared/flux-jobs/tessera-2412-prep/gb10/jobs/*-3bce1d658-*`, log `campaign/q4.log`):

| Phase | Flux job | Host | Result |
|---|---|---|---|
| `warm` | `ƒ6XF2Qa24Mu` | `sparklina` | extension build clean, Flux exit 0, payload exit 0 |
| `sass` | `ƒ6XHuxbtL9D` | `sparky` | 884 functions, 0 stack/local/`LDL`/`STL`; 0 register, 0 opcode, 0 function moves vs measured `4dc606c5b` |
| `kparity` | `ƒ6XJBNhqCUw` | `sparky` | 144/144 worklist cases equal torch reference; 36/36 grid checks equal; 36/36 output hashes match BASE `b69f2b270` |
| `gputest` `kernels1` (`--strict-cuda`) | `ƒ6XJqjpsH6X` | `sparky` | 998 passed, 0 failed, 0 skipped, 0 uncollected; 912 tests allocated on device |
| `gputest` `dense` (`--strict-cuda`) | `ƒ6XLVpP3ke3` | `sparky` | 354 passed, 0 failed, 0 skipped, 0 uncollected; 335 tests allocated on device |

**Post-review Rule-11 fixes (`412951bb9`, `aefe3ccdc`, CPU-only Python/test delta).** Independent CUDA review returned `APPROVE` and surfaced two Python-only fixes (zero `.cu` or kernel-launch changes) plus three follow-ups filed as #2549 (`[P3]` unread 8 B uniform `counters`), #2550 (`[P2]` `measurement-needed` GLM-sized 65k–131k route prefill), and #2551 (`[P3]` zero-route CUDA test coverage). Pre-fix RED verification (`bbrun.py` `6fa22568-3129-44c6-8073-d90ebf6e44ad` / child `f6783660-027b-4962-8354-4dd380e96844`) failed as required on both new tests; post-fix green verification (`bbrun.py` `035ba260-8490-46a4-9285-f99aff3fac3a` / child `7eeabfa9-8089-495a-9d45-6ae365d22427`, uncached `selfhosted-amd64`) passed 14/14 targets (`test_dense_fused_window{,.bytes}`, `test_t4_fused_qualify{,.bytes}`, `test_route_worklist{,.bytes}`, `test_routed_fused_window{,.bytes}`, `test_serving_native_window{,.bytes}`, `test_bazel_build`, `test_graph_impact`, `test_directory_read_census`, `test_issue_refs`).

**Kept: `0ef112511` (route worklist).** Paired ABBA against `b69f2b270`:

| B | tok/s | ITL p50 ms | W | tok/J |
|---|---|---|---|---|
| 1 | 66.4 -> 69.4 (+4.5% ± 1.2) | 15.04 -> 14.39 | 31.0 -> 31.8 | 2.142 -> 2.185 (+2.0% ± 0.4) |
| 4 | 188.3 -> 192.5 (+2.2% ± 0.3) | 21.24 -> 20.78 | 41.5 -> 42.0 | 4.533 -> 4.582 (+1.1% ± 0.4) |
| 8 | 298.6 -> 304.3 (+1.9% ± 0.1) | 26.81 -> 26.30 | 47.1 -> 47.6 | 6.333 -> 6.397 (+1.0% ± 0.5) |
| 16 | 485.6 -> 493.3 (+1.6% ± 0.1) | 32.96 -> 32.45 | 50.8 -> 51.1 | 9.564 -> 9.652 (+0.9% ± 0.3) |
| 32 | 850.9 -> 863.2 (+1.5% ± 0.1) | 37.65 -> 37.10 | 52.4 -> 52.8 | 16.247 -> 16.341 (+0.6% ± 0.4) |

Prefill (single jobs, base repeated): M512 TTFT 73.84 / 73.55 ms (`b69f2b270`, two jobs) -> 72.68 ms; M2048 212.04 / 211.73 -> 209.74 ms. The attest timelines put the gain in routing preparation: 977 -> 497 launches per decode step, the routing-preparation family and its glue 539 -> 61 launches and 0.62 -> 0.16 ms of kernel time per step at B1 (0.84 -> 0.32 ms with the preceding gaps, an upper bound under the profiler); routed projections unchanged.

**Dropped: `0e954f95f` (run claims) and `ba37cb629` (L2 prefetch).** Both are bit-exact. The drop rests on the decision rule's prefill criterion: against a base spread of 0.4%, run claims add 41% (M512) and 73% (M2048) to TTFT and the prefetch alone adds 10% and 6%. Neither has a paired decode ABBA (the planned pairs are in `fixed/chain-dropped/`); the decode columns below are single-slot attest screens, not paired results:

| Commit | routed-proj kernel ms/step B1 / B8 / B32 | decode tok/s B1 / B8 / B32 | prefill TTFT M512 / M2048 ms |
|---|---|---|---|
| `0ef112511` | 4.72 / 17.11 / 26.15 | 68.3 / 299.9 / 866.6 | 72.7 / 209.7 |
| `0e954f95f` (+ run claims) | 5.46 / 24.89 / 38.06 | 65.0 / 233.1 / 655.5 | 102.5 / 363.4 |
| `35ee7677e` (`0ef112511` + the prefetch hunks only) | 5.46 / 19.43 / 30.30 | 64.9 / 274.7 / 778.2 | 80.0 / 222.0 |

So candidate 1b's premise (that table restaging dominates) does not hold on GB10, and candidate 1a's prefetch costs more than it hides. The kernel A/B pair for each was not run, because the kernel timeline and the screen agree in sign at every width.

**`TESSERA_DENSE_MODULE_LAUNCH` (not promoted).** Paired ABBA, `0` -> `1` at `4dc606c5b`: tok/s +1.5% (B1), +1.1% (B4), +0.8% (B8), +0.3% (B16, neutral), +0.6% (B32); tok/J neutral at B1-B16, +0.6% at B32. The dense parity phase (`ƒ6Sp5esbkDm`, 540 checks, 0 failures) holds the forced splits bitwise equal, but at the natural splits the module launch takes other K splits and differs by up to 7 bf16 ulps (E4M3 T2) and 23 ulps (E4M3 T1). Served KL against the BF16 teacher, one replay each: 0.19177 (`0`, `ƒ6SpBCiKqTV`) and 0.19342 (`1`, `ƒ6Sqft2LSmV`). The rule promotes only a bit-exact or strictly KL-dominating win; this is a speed-for-KL trade and stays a switch.

**Inductor (`VLLM_COMPILE`, `FULL_DECODE_ONLY` kept).** Paired ABBA against the graph mode at `4dc606c5b`: tok/s +0.3% (B1, neutral), -0.15% (B4, neutral), +1.1% (B8), +1.7% (B16), +2.8% (B32); tok/J neutral at every width. Not measured: prefill and output bits under compile. A serving-configuration choice, not a code change.

**vLLM AWQ Marlin W4A16 (competitive reference).** Paired ABBA, Tessera `wm0` -> `awq`: tok/s +23.6% (B1), +34.7% (B4), +39.2% (B8), +44.1% (B16), +46.8% (B32); tok/J +56% to +122%; AWQ draws 21-37% less power. The EXL3 reference (B1/B4/B8 only, exllamav3 in process) stays `receipts/nvidia-sm121-exl3`.

**Not measured.** The #2431 worker-versus-client timing phase (`w2431`, CUDA events around `run_fullgraph` and host time of `execute_model` and `sample_tokens`) is built and planned (`fixed/chain/p4-w2431`) but has not run.
