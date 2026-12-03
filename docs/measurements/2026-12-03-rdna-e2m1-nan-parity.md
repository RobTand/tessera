# RDNA E2M1 Group-16 NaN-Scale Parity with Pinned vLLM (`#1845`)

Date: 2026-12-03  
Branch: `tessera-1845-nan-scale-parity`  
Base commit: `e2802956938b90c798ad3e2a43026dd330f8bc7f`  
Code/test commit: `80de98bdaf4bc64dcce31ca3a867c54318a5a290`  

## 1. Objective & Scope

Resolve `#1845` under the 2026-12-03 decision: match pinned vLLM's `torch.ops._C.scaled_fp4_quant` UE4M3 NaN-scale and E2M1 NaN-code edge-case contract bit-for-bit on RDNA (`tessera.rdna_quant.e2m1_group16_ue4m3_static` and the fused `GateQuant` epilogue in `src/tessera/serving/csrc/rdna_regdirect_a4.cu`), and add explicit cross-engine probe tests sharing one probe table (`tests/_nvfp4_nan_probes.py`).

**Disclosure of unmeasured scope:**
- `void` (`gfx1151`) silicon was offline during this campaign. `gfx1151` is verified by offline HIP compilation (`tests/csrc/test_rdna_primitives.hip -c` and `tests/csrc/check_rdna_regdirect_a4.py --target gfx1151 --compile-only`), not live `gfx1151` execution.
- This is a standalone quantizer / micro-kernel numerical parity receipt, not a served end-to-end KL or tokens/sec run.
- `bf16_hex_to_fp16_bits` in `tests/_nvfp4_nan_probes.py` maps any BF16 NaN (quiet or signaling) to a signed FP16 quiet NaN (`0x7e00 | payload`), so signaling NaNs (`0x7f81`/`0xff81`) are exercised on `torch.bfloat16` while `torch.float16` exercises quiet NaNs.
- The underflow probe `nan_with_underflow_g1` uses `±(6 * 2^-12)` (`0x3ac0`/`0xbac0`, so `amax/6 = 2^-12`, strictly below the `2^-10` UE4M3 underflow tie). The finite-only `2^-10` underflow tie (`0x1p-10f`) remains verified in `tests/csrc/test_rdna_primitives.hip`; a mixed NaN + exact `6 * 2^-10` (`0x3bc0`) tie vector was not separately probed on `sm_121`.

## 2. Live NVIDIA GB10 (`sm_121`) Measurement of Pinned vLLM `scaled_fp4_quant`

Measured via admitted Flux 1-GPU rootless Podman jobs (`tools/_flux_gpu_jobspec.py run`, `slot/[core=2;memory=16;gpu=1]`) on both pinned `sm_121` vLLM images:
- `localhost/prismaquant/spark-vllm-nccl230@sha256:f8dbe1a02e33ccb7416ab40b72a83e8c725dcb6fed3e90bae4a658cce5e1b7f5` (vLLM `0.28.1rc1.dev397+gfd4a15126.d20260904`, Torch `2.13.0+cu130`, NVIDIA GB10 CC 12.1) — Flux jobs `ƒ6AiF6McwM9` and `ƒ6Au7nBvVGb` on `sparklina`.
- `localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a` (vLLM `0.30.1rc1.dev336+gaf5b4857e.d20260929`, Torch `2.13.0+cu130`, NVIDIA GB10 CC 12.1) — Flux jobs `ƒ6Ah4aedvrb` (`sparky`), `ƒ6AiF6McwM9` (`sparklina`), and `ƒ6Au7nBvVGb` (`sparklina`).

Both pinned images and both input dtypes (`torch.bfloat16` and `torch.float16`) produced bitwise-identical outputs across every probe (raw JSON digests from `ƒ6AiF6McwM9`: `f8dbe1a0` `b4c4a1cea525656ec7d846c1103ed0da2c58e1350e53ad95b8391296b682401f`, `5be13705` `4d8fe192a2ad5f43261ba41e3f2a23906ca3d0f9e06025e75cffd8d1fe3706c9`):

| Probe ID | `G` | Group Composition | `stored_scale` | Notable E2M1 Codes |
| --- | --- | --- | --- | --- |
| `nan_lane0_pos_qnan_g1` | `1.0` | `+qNaN (0x7fc0)` + 15 finite (`amax=6`) | `0x38` (`1.0`) | Lane 0 = `7` (`+6.0`), finite lanes normal |
| `nan_lane0_pos_qnan_g1p5` | `1.5` | `+qNaN (0x7fc0)` + 15 finite (`amax=6`) | `0x3c` (`1.5`) | Lane 0 = `7`, finite lanes normal |
| `nan_lane0_neg_qnan_g1` | `1.0` | `-qNaN (0xffc0)` + 15 finite (`amax=6`) | `0x38` | Lane 0 = `7` (positive `+6.0` even for `-qNaN`) |
| `nan_lane0_payload_g1` / `neg_payload_g1` | `1.0` | `±sNaN (0x7f81/0xff81)` (BF16; qNaN on FP16) + 15 finite | `0x38` | Lane 0 = `7`, finite lanes normal |
| `nan_lane1_g1` / `lane7` / `lane15` | `1.0` | `+qNaN` at lane 1 / 7 / 15 + 15 finite | `0x38` | NaN lane = `7`, finite lanes normal |
| `nan_all_pos_g1` / `nan_all_neg_g1` | `1.0` | 16× `+qNaN` or 16× `-qNaN` | `0x7f` (UE4M3 NaN) | All 16 lanes = `7` |
| `nan_all_mixed_g1p5` | `1.5` | 16× mixed `±qNaN`/`±sNaN` | `0x7f` | All 16 lanes = `7` |
| `nan_pos_with_zeros_g1` / `neg_with_zeros` | `1.0` | `±qNaN` + `+0.0, -0.0, 0...` | `0x00` | Lane 0 = `7`, zeros = `0` / `8` |
| `nan_with_underflow_g1` | `1.0` | `±qNaN` + `±(6 * 2^-12)` (`0x3ac0`/`0xbac0`) + zeros | `0x00` | NaN lanes = `7`, underflows = `0` / `8` |
| `nan_with_overflow_g1` | `1.0` | `±qNaN` + `±3072.0` + zeros | `0x7e` (`448.0`) | NaN lanes = `7`, `±3072` = `7` / `15` |
| `nan_with_posinf_g1` | `1.0` | `+qNaN` + `+Inf` + 14 finite | `0x7e` | Lane 0 = `7`, Lane 1 = `7`, finite `±1..±6` = `0`/`8` |
| `posinf_lane0_g1` / `neginf_lane0_g1` | `1.0` | `±Inf` + 15 finite | `0x7e` | Lane 0 = `7` (`+Inf`) / `15` (`-Inf`) |

**Contract established:**
1. Group `amax` uses IEEE `maxNum` (ignoring both quiet and signaling NaNs when any non-NaN element is present; returning `NaN` iff all 16 elements are `NaN`).
2. `f32_to_ue4m3_rne(s)` maps any `NaN` to `0x7f`, `s <= 0` to `0x00`, and `s > 448` / `+Inf` to `0x7e`.
3. `f32_to_e2m1_rne(y)` maps any `NaN` (regardless of sign bit or payload) to E2M1 code `7` (`+6.0`, matching PTX `cvt.rn.satfinite.e2m1x2.f32`).
4. At zero scale (`scale_byte == 0x00`), finite values encode to signed zero (`0` / `8`) while nonfinite values encode to `7` (matching `0.f * x -> NaN -> 7`).

**Runtime test receipt (`sparklina`, Flux job `ƒ6Au7nBvVGb`):**
Executed `tests/test_activation_attestation_runtime.py` against both `f8dbe1a0` and `5be13705` (staged from `c2e6fe166`; `80de98bda` carries the identical 18 probe bit vectors and expected outputs in `VLLM_SM121_NAN_PROBES`, renaming only `nan_with_underflow_tie_g1` -> `nan_with_underflow_g1`, and leaves `tests/test_activation_attestation_runtime.py` unchanged):
- `PASS test_the_runtime_still_emits_every_published_vector`
- `PASS test_the_generated_table_passes_the_packaged_grammar`
- `PASS test_the_runtime_matches_vllm_sm121_nan_probes (18 BF16 + 18 FP16 probes)`

## 3. Pre-Fix RED Evidence on Baseline `e28029569` (Rule 8)

All new/strengthened RDNA and host test surfaces failed against unfixed baseline `e2802956938b90c798ad3e2a43026dd330f8bc7f` `src/` (excluding `tests/test_activation_attestation_runtime.py::test_the_runtime_matches_vllm_sm121_nan_probes`, which pins the upstream vLLM `sm_121` oracle rather than the RDNA fix):

1. **Host CPU (`dl380g10` Flux):**
   - `FAILED tests/test_rdna_quant_contract.py::test_host_primitives_match_vllm_sm121_nan_probes`
   - `AssertionError: nan_lane0_pos_qnan_g1: assert [56, 0, 2, 10, 0, 8, ...] == [56, 7, 2, 10, 0, 8, ...] (At index 1 diff: 0 != 7)`
2. **Live AMD `celestia` (`gfx1201`) — Fused `GateQuant` (`tests/test_rdna_regdirect_a4.py::test_fused_graph_parity`):**
   - Exit 1 (`1 failed, 54 deselected`):
     `assert (got[1][1] == 0x7F).all() and (got[0][1] == 0x77).all()` -> `AssertionError: assert (tensor(False, device='cuda:0'))` (`tensor([0, 0, 0, 0, 0], device='cuda:0', dtype=torch.uint8) == 127.all`).
   - Inline mixed-NaN check against baseline `e28029569` `src/` (since pytest stopped at the all-NaN assertion above): both `G=8` (`write_quant<1>`) and `G=32` (`write_quant<4>`) emitted `scale_byte got[1][:,0] unique=[0]` and `nibble got[0][:,1]>>4 unique=[0]`, failing the post-fix assertion requiring `0 < scale < 0x7F` and nibble `7`.
3. **Live AMD `celestia` (`gfx1201`) — Quantizer contract & 65,536-BF16 oracle (`tests/test_rdna_quant_contract.py`):**
   - Exit 1 (`2 failed, 8 deselected, 0 skipped, 0 not collected`):
     - `FAILED tests/test_rdna_quant_contract.py::test_python_quantizers_on_rdna_device` — `AssertionError: ('nan_lane0_pos_qnan_g1', torch.bfloat16)` / `assert [[0]] == [[56]]`
     - `FAILED tests/test_rdna_quant_contract.py::test_vector_quantizers_match_all_bf16_encodings_and_row_edges` — `AssertionError: assert False` (`torch.equal` over scale bytes: got `0 ... 127` vs want all `0`)
4. **Live AMD `celestia` (`gfx1201`) — Standalone primitives driver (`tests/csrc/test_rdna_primitives.hip`):**
   - Raw compile against baseline `e28029569` `src/` fails (exit 1): `test_rdna_primitives.hip:484:46: error: use of undeclared identifier 'nan_ignoring_max'`.
   - With a `/tmp` copy replacing line 484 with `fmaxf(a, std::fabs(x[j]))`, the binary compiles and fails live on `gfx1201` (exit 1, stops at first failure): `encode-fp4[2] got 0x0, expected 0x7`.

## 4. Live AMD `celestia` (`gfx1201`) and Offline `gfx1151` Receipts (`80de98bda`)

Toolchain on `celestia`: `hipcc` `7.1.52801` (ROCm 7.1), PyTorch `2.12.1+rocm7.1`, `ROCPROFILER_REGISTER_ENABLED=0`, pre/post state `kfd_processes=0, status_entries=0, src_hip_files=0`, exact `HEAD=80de98bdaf4bc64dcce31ca3a867c54318a5a290`.

1. **Standalone `tests/csrc/test_rdna_primitives.hip`:**
   - `gfx1201` live: `AMD Radeon RX 9070 XT gfx1201 wave32` — **`9318513 checks passed`** (exit 0).
   - `gfx1151` compile-only (`-c`): exit 0, zero warnings.
2. **W4A4 ISA & resource regression check (`tests/csrc/check_rdna_regdirect_a4.py` vs baseline `e28029569`):**
   - `gfx1201` live (exit 0):
     - `PASS gfx1201: 60 identical BF16/dump producer instruction streams and VGPR allocations`
     - `PASS gfx1201: 180 producer variants passed the ISA and resource checks`
     - `PASS dense and persistent Down, GateUp and GateQuant parity`
     - `PASS 6950944 E2M1 nibbles and BF16 outputs`
   - `gfx1151` `--compile-only` (exit 0):
     - `PASS gfx1151: 60 identical BF16/dump producer instruction streams and VGPR allocations`
     - `PASS gfx1151: 180 producer variants passed the ISA and resource checks`
3. **Pytest `--strict-cuda` on `celestia` (serial, 4 files: `test_rdna_quant_contract.py`, `test_rdna_quant_two_term.py`, `test_activation_attestation_row_terms_rocm.py`, `test_rdna_regdirect_a4.py`):**
   - **80 passed, 0 failed, 0 error, 0 skipped, 0 not collected** in `36.67s`.
   - `cuda_surface.executed = 22`, `box_artifact_skips = {}`.
   - `source_identity`: `snapshot_commit = 80de98bdaf4bc64dcce31ca3a867c54318a5a290`, `sha256 = 7a170d4ede53d9de6aef62494c5fdf254b748346de8da19e0ea26d84b9b99ce3`, `verification = "verified"`, `files_verified = 2342`, `measurement_span.agrees = true`.
   - Surface JSON `/tmp/tessera-1845-gfx1201-80de98bda.json` SHA-256: `2d1cffdb7bd24921e4cb0a3b2bd34756a193b6f9e029f11493ff68deb462233f`.
   - Loaded extension `readelf -d` (`tessera_rdna_quant_gfx1201_5f2da166...805efd49.so` and `tessera_rdna_regdirect_a4_gfx1201_385a6efa...2051a2e0f8.so`): **0 `hipBLASLt` `DT_NEEDED`**.
   - Confirms `e4m3_per_row_unfloored_t2` packaged ROCm row-term reproduction (`test_activation_attestation_row_terms_rocm.py`) is unaffected, all 65,536 BF16 encodings + competing `0x7f81+i` sNaNs pass, all 18 `VLLM_SM121_NAN_PROBES` pass on BF16 and FP16, and fused `GateQuant` all-NaN and mixed-NaN (`G=8` producer `write_quant<1>` and `G=32` Split-K reducer `write_quant<4>`, asserting `0 < scale < 0x7F` and nibble `7`) match `e2m1_group16_ue4m3_static` bit-for-bit.

## 5. CPU & Static Graph Receipts (`dl380g10` Flux & Remote Bazel, `80de98bda`)

- `python3 -B tools/bazel/build_files.py --check`: exit 0.
- `python3 -B tools/ci/graph_impact_tessera.py check`: exit 0 (`U 12.4% → 12.4%, SCC max 1 → 1, new tests 0 (reach none ≤ budget 122), new edges 3, none to a hub`).
- `git merge-tree origin/master HEAD`: CLEAN.
- Flux CPU 6-file xdist (`-n 4`, `NO CUDA`, `test_rdna_quant_contract.py`, `test_rdna_quant_two_term.py`, `test_activation_attestation.py`, `test_rdna_regdirect_a4.py`, `test_graph_impact.py`, `test_issue_refs.py`):
  - **200 passed, 0 failed, 17 skipped** (`10 requires a ROCm wave32 device`, `7 requires a gfx1151 or gfx1201 ROCm device`), `0 not collected`, `cuda_surface.executed = 0` (`37.90s`).
  - `source_identity`: `snapshot_commit = 80de98bdaf4bc64dcce31ca3a867c54318a5a290`, `sha256 = 7a170d4ede53d9de6aef62494c5fdf254b748346de8da19e0ea26d84b9b99ce3`, `verification = "verified"`, `files_verified = 2342`, `measurement_span.agrees = true`, workers `gw0..gw3 = agrees`.
  - Surface JSON `/tmp/tessera-1845-cpu-80de98bda.json` SHA-256: `64cb7c213b4d451ea52ac5bebfc96ae318468fcf8bb7265e4731918dc46ce7e8`.
- Local `bb test --config=remote --test_tag_filters=-runner` at exact `80de98bda` (local invocation `d05fe887-3a52-4907-9adb-c2298e457e49`): 5/5 targets passed (`test_rdna_quant_contract` 7 passed / 3 skipped, `test_rdna_quant_two_term` 2 passed / 7 skipped, `test_activation_attestation` 83 passed / 0 skipped, `test_rdna_regdirect_a4` 48 passed / 7 skipped, `test_issue_refs` 3 passed / 0 skipped).
