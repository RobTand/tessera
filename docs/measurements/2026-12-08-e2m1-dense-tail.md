# The CUDA dense E2M1 role's cut last tile on GB10 (tessera#2696)

Branch `tessera-2696-dense-e2m1-cut-tail`. Base: `3946acac6`. All GPU and
CPU receipts below are at `bf9c30377`, unless a line says otherwise.

| Commit | What it does |
|---|---|
| `d57911b04` | The dense launch reads `rows_p` from its role's word count (refactor) |
| `62edd9f9b` | The CUDA dense role's last tile is cut to whole 128-tuple items |
| `bf9c30377` | The issue snapshot for #2752 |

## Qwen4-35B-A3B dense saving (computed)

This saving is computed from a real manifest. It was not measured on a
served model.

- Manifest: `tessera-2405-phase-b-v81-2503-20261205/models/row-5`, sha256
  `5a1e4b4589277393...`. It has 191 dense `TESSERA_NVFP4` modules, all T2 at
  q256 896 (rate 7), at TP1.
- Each record is priced with the whole-tile rule and with the cut rule. The
  whole-tile rule gives the recorded `resident_bytes_resident_mode` of all 191
  modules, with 0 mismatches.
- Script and output: `/mnt/shared/flux-jobs/tessera-2696-gb10-uRZeyHsO/savings.{py,txt}`.

| Modules | Roles (rows x 2048) | Saved |
|---|---|---:|
| 30 x `in_proj_ba` | 32, 32 | 41,287,680 B (72.8%) |
| 40 x `gate_up_proj` (shared expert) | 512, 512 | 36,700,160 B (47.0%) |
| 10 x `qkv_proj` | 8192, 512, 512 | 9,175,040 B (9.3%) |

- Dense NVFP4 drops from 778,956,128 B to 691,793,248 B: 87,162,880 B (11.19%).
- That is 0.33% of the manifest's 26,169,119,008 resident bytes.
- The other 111 dense modules fill whole tiles and do not change.

## GB10 receipts

All GPU runs are on sparklina (GB10, sm_121). Each job is exclusive (`gpu=4`)
and has a 10-minute limit:
- image `spark-vllm-nccl230@sha256:f98fc178...`
- torch 2.11.0+cu130
- the canary site-packages

The job directory is `/mnt/shared/flux-jobs/tessera-2696-gb10-uRZeyHsO`.

### Test populations (`--strict-cuda`, `-n 2`)

| Job | Flux ID | Selection | Result |
|---|---|---|---|
| pytest-a1 | ƒ7Co7c7nnNb | `test_routed_fused_e2m1.py` and `test_e2m1_dense_tail.py`, `-k "cut_dense_role or dense_tail"` | 41 passed, 0 skipped, 25 allocated on the device |
| pytest-a2 | ƒ7Con9SMvRm | `test_routed_fused_e2m1.py -k "(dense or run_table) and not cut_dense_role"` | 81 passed, 0 skipped, 75 allocated |
| pytest-a3 | ƒ7Cpt6dy4n3 | `test_serving_nvfp4_route.py` | 34 passed, 0 skipped, 9 allocated |
| pytest-b | ƒ7CqXktQwnF | `test_routed_fused_e2m1_t2.py`, `test_e2m1_routed_tail.py`, the routed cut parity test | 60 passed, 0 skipped, 35 allocated |

- No job has an uncollected module.
- An earlier job with `-n 4` (ƒ7ChzmCBDUs) reached the 10-minute limit with
  155 of 156 tests passed and none failed. Each extra xdist worker compiles a
  private library, one at a time (`serving/ext.py`, `jit_build_directory`).

What the GPU tests cover:
- The new test `test_a_cut_dense_role_serves_bitwise_as_the_whole_role`
  compares a cut role with the whole role. It covers T1 and T2, k_split 1 and
  the cap, q256 128 to 1024, and 32, 288, 512 and 1280 rows, plus a row cut
  with a carried state. All 25 cases are bitwise equal.
- The dense tests against the decode, the graph replay, the row-cut tests and
  the T2 tests against the fp64 reference now use the cut layout.

### RED (`red`, ƒ7CrE7HjBM1)

The base src, run with the branch tests, gives 26 failed:
- The base dense entry refuses each of the 25 cut roles:
  `RuntimeError: the role words must hold the 28672 words of each projection`.
- The base route holds whole tiles: `assert [512, 512, 512] == [128, 128, 128]`.

### Qwen4 dense modules (`receipts`, ƒ7CsURZbLZ5)

How each module was built and measured:
- Each module is built through the production intake:
  `prepare_window_lut_compact(tail)`, then `prepare_dense_roles`, with T2.
- The wires are synthetic (`window_lut_reference.window_blob`).
- The forward is the T2 launch of every role, pre-quantized, at `k_split` 1,
  as `nvfp4_route` makes it.

How to read the table:
- Ratios are cut over whole: the median of 9 interleaved repeats (ABAB).
- "Owner = price" compares `resident_storage_bytes` of the roles with
  `serving_parts.dense_resident_bytes_resident_mode`. The cut arm uses the cut
  rule and the whole arm the whole-tile rule. The two values are equal in each
  arm (0 B).
- Live CUDA bytes are 3,984 to 5,976 B above the owner storage in both arms, by
  the same amount.
- The output is bitwise equal at M = 1 and 512 in every row.

| Module | q256 (rate) | Words, whole | Words, cut | Live CUDA, whole | Live CUDA, cut | Owner = price (cut / whole) | M = 1 | M = 512 |
|---|---|---:|---:|---:|---:|---|---:|---:|
| in_proj_ba | 896 (7) | 1,835,008 | 458,752 | 1,893,376 | 517,120 | 513,136 / 1,889,392 | 0.996 | 1.018 |
| gate_up_proj | 896 (7) | 1,835,008 | 917,504 | 1,954,816 | 1,037,312 | 1,033,328 / 1,950,832 | 0.999 | 1.020 |
| qkv_proj | 896 (7) | 9,175,040 | 8,257,536 | 9,846,272 | 8,928,768 | 8,922,792 / 9,840,296 | 0.999 | 1.010 |
| in_proj_ba | 512 (4) | 1,048,576 | 262,144 | 1,106,944 | 320,512 | 316,528 / 1,102,960 | 0.990 | 1.005 |
| gate_up_proj | 512 (4) | 1,048,576 | 524,288 | 1,168,384 | 644,096 | 640,112 / 1,164,400 | 1.001 | 1.010 |
| qkv_proj | 512 (4) | 5,242,880 | 4,718,592 | 5,914,112 | 5,389,824 | 5,383,848 / 5,908,136 | 1.000 | 1.002 |
| in_proj_ba | 1024 (8) | 2,097,152 | 524,288 | 2,155,520 | 582,656 | 578,672 / 2,151,536 | 1.000 | 1.010 |
| gate_up_proj | 1024 (8) | 2,097,152 | 1,048,576 | 2,216,960 | 1,168,384 | 1,164,400 / 2,212,976 | 0.999 | 1.018 |
| qkv_proj | 1024 (8) | 10,485,760 | 9,437,184 | 11,156,992 | 10,108,416 | 10,102,440 / 11,151,016 | 0.999 | 1.002 |

### The M = 512 cost

At M = 512 the cut role is slower in all 9 pairs of every row above. The
spread inside an arm is about 0.1%.

The arms above are allocated cut first. A control job (`receipts-order`,
ƒ7Ct9QpwueF) allocated the whole arm first, at rate 7. The cost then falls to:
- 1.009 for `gate_up_proj` (9/9 pairs)
- 1.009 for `in_proj_ba` (9/9)
- 1.002 for `qkv_proj` (9/9)

M = 1 stays 0.996 to 1.002.

So about half of the first gap comes from where the allocation lands. The rest
(0.2% to 0.9%) comes from the layout. In the cut tile, a column's stride is
`8 * rate * pieces` bytes, not `64 * rate`, and the GB10 FP4 launch reads
some strides faster than others (#2704). Rate 4 also shows the cost, although
the cut moves its 256 B stride (the slow stride of #2704) to 128 B. So #2704
alone does not explain it. I did not profile it.

## Gates

- **sm_121 compile, x86 Flux, base `3946aca` against head `6e742be`.**
  - No new warnings. 0 stack, spill, LDL and STL. No register deltas.
  - All 888 device functions are SASS byte-identical to base (value 163,
    E4M3 263, E4M3-MMA 299, E2M1 163). The change is host-side only.
  - `src/` is the same at `bf9c30377`.
  - Location: `/mnt/shared/flux-jobs/tessera-2696-kernels`.
- **CPU, BuildBuddy, uncached.**
  - The 116 targeted labels (the direct importers of each touched module, the
    byte-baseline audit, the issue references): 112 passed at `6e742be`
    (child `0d778d22`).
  - The 4 dense price pins that failed there pass at `d3aa48dca` (child
    `acf6325d`, 10/10 with the new tests).
  - The PR-gate selection (`remote_gate.py pr`, 746 tests, at `d3aa48dca`)
    failed only `//tests:test_residency_plan.bytes`, a pinned whole-tile A4
    price. That test and its sibling pass at `bf9c30377` (2/2).
  - The CPU arms have no device: their CUDA cases skip.
- **CPU RED** (BuildBuddy, the base src with `test_e2m1_dense_tail.py`, probe
  ref `bbrun/tessera-2696-red`): 9 failed and 7 passed (the positive controls).
  - `assert (None is not None)`: the extent was not refused.
  - `TypeError: argument of type 'NoneType' is not iterable`: the RDNA repack
    did not refuse.
  - `assert (191608 - 158840) == ((640 * 256) // 8)`: the price charged whole
    tiles.

## Not measured

- A served vLLM model, KL, and the end-to-end prefill time.
- Power. The reported power is at the start and end of each job only.
- RDNA and Metal, which keep whole tiles and refuse a cut unit by name.
- The E2M1 tied vocabulary, which keeps whole tiles (#2752).
