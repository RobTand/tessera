# Fused Viterbi and LUT swaps on gfx1201 and GB10

On 2026-12-13, both GPUs wrote the same six Qwen3 control wires.
The Qwen4 LUT wires also matched. The Qwen4 CHANNEL wires did not all match.
The RX 9070 XT ran the routed expert slice at 94.68% of the GB10 rate.
It ran out of memory on every full output head tested.

## Provenance

All paths below start at `/mnt/shared/tessera-runs/tessera-481-20261213/`.
The Flux drivers and probes are in `scripts/`. The logs are `flux-*.log`.
The timing, wire and ISA runs used the first revision. The second changed only test inputs.

| Field | Value |
|---|---|
| Producer | `846ee3cfc2c40557d51db97a082a809b71627971` |
| CPU generator fix | `3332755f2e20b4b71f7d40c6a19a53ffcf2e50e1` |
| `encoder_source_sha256` | `fddb0d0676bec4c55140cec2f3b2963c021bb982d28b8b7d1a4abdc5382b0202` |
| `fixture_id` | `3c999ca1b87ef69cc6b8d12863a98508cc6985761bd3c0f48aff2dc1eeec98c3` |
| `celestia` | AMD Radeon RX 9070 XT, gfx1201, torch `2.11.0+rocm7.2.4.git5fbd98f3` |
| AMD image | `192.168.1.107:5000/prismaquant/celestia-rocm-producer:tessera-a1e87c8da-rocm714-gfx1201` |
| `sparky` | NVIDIA GB10, sm_121, torch `2.14.0+cu130` |
| NVIDIA image | `192.168.1.107:5000/prismaquant/spark-vllm-nccl230@sha256:bb9a79c4709c1d2aed234b486b17175bac662764ac40e210b53794b63532259d` |

The AMD receipts record the image tag only. Flux jobs `ƒ89MPDCo3So` and
`ƒ89MP8tF8pX` produced the main AMD and NVIDIA measurements, respectively.
Each probe has its own verdict. Both jobs later exited with errors during testing.
Section 4 gives the separate test results.

## 1. Weights-only wire identity

[Issue 481](https://github.com/RobTand/tessera/issues/481), criterion 4,
holds for the original Qwen3-0.6B unit, `model.layers.0.mlp.down_proj.weight`
(BF16, 1,024 × 3,072). Each SHA-256 below covers the entire wire.
GB10 fused, gfx1201 fused and gfx1201 reference matched on all six.

| Grid | q256 | Bytes | SHA-256 on all three runs |
|---|---:|---:|---|
| BF16 | 1792 | 2,788,080 | `86080f8355daa405b2dd779747526a4e2b5f195dcf0c21ebebff52500daa019c` |
| BF16 | 256 | 428,777 | `2f6602d5f8245e85e2dece1dacc0b651e13502faf12ca4397a138ef1a3338439` |
| E4M3 | 1024 | 1,592,042 | `3262b6c93b46553ee91663b818c2140dded8def3f698247072fcf5f8af98b137` |
| E4M3 | 384 | 608,998 | `9f5d1f281c7266c0f84f5b86e5ba730f7726c7271466bbbd5f531def72b4e402` |
| E2M1x2 | 512 | 889,593 | `b858b89d227958de8ebb7686a03b85575d7a7cb96c2da37d1dfcac3b20c6ad9f` |
| E2M1x2 | 128 | 299,760 | `edb4c921721453ce5a6bddedd9d2ea16e8bfb2e6be1d074b71c44c7ca4a31cca` |

`probe_v89_byte_identity.py` used `encode_linear(verify=True)` with four scale refits.
Qwen3 used the default recipes. Qwen4-35B-A3B used `served_recipe` at 19 rungs per tensor.
The table gives matching wire hashes for the two fused runs.
The layer prefix is `model.language_model.layers.0.`.

| Qwen4 input | Shape | E2M1x2 LUT | BF16 CHANNEL | E4M3 CHANNEL |
|---|---:|---:|---:|---:|
| `mlp.experts.gate_up_proj[0, :512, :]` | 512 × 2,048 | 6/6 | 5/7 | 6/6 |
| `linear_attn.in_proj_qkv.weight` | 8,192 × 2,048 | 6/6 | 1/7 | 0/6 |
| `lm_head.weight[:2048, :]` | 2,048 × 2,048 | 6/6 | 6/7 | 4/6 |

All 18 LUT wires matched after [issue 2960](https://github.com/RobTand/tessera/issues/2960).
Of 39 CHANNEL wires, 22 matched and 17 differed. All input hashes and wire lengths matched.
Compare `out-sparky/sparky_fused.json` with `out-celestia/celestia_fused.json` by `unit`.
On gfx1201, all 25 wires in `out-celestia/celestia_ref_subset.json` matched the fused run
(19 expert wires and six Qwen3 controls). The reference set
`TESSERA_WINDOW_FUSED_MAX_RATE=0`, `TESSERA_TCQ_FUSED=0` and `TESSERA_LUT_FUSED=0`.
Both runs retained Triton LUT elimination.

The saved `.tessera` planes show two one-ULP differences in the final FP16 row scales.
The table gives zero-based rows and the unsigned 16-bit words in DIAG_SV.

| Wire | Changed scale rows | GB10 word | gfx1201 word | Changed BODY bytes |
|---|---|---:|---:|---:|
| `expert.BF16_R512` | 259 only | 16179 | 16178 | 0/262,144 |
| `expert.BF16_R1536` | 199 only | 15954 | 15953 | 0/786,432 |
| `dense.BF16_R256` | 390 of 8,192 within 6240–7014 | varies | varies | 391/2,097,152 |

The dense example reached six ULPs. A one-ULP bound would be incorrect.
[Issue 3104](https://github.com/RobTand/tessera/issues/3104) tracks the FP32 row reductions
in `scale_channel.py:387,528–529`. The plane comparison locates the changed bytes.
It does not isolate which reduction first changed a scale.

## 2. Routed experts, throughput and board power

`probe_v89_moe_bench.py` ran PrismaQuant `a13aa2fceb`'s v88 `wire_shard` job
`wire-model.layers.0.mlp.experts-0-768.json` with the staging encoder.
Job SHA-256 was `0dfa00345d1504d02a2399f2b978456b9c477c11547e17380c634d5fea14f3e0`.
Both runs kept the source, calibration, Hessian and `hout_diags` checks.
They used private copies of the digest cache and bypassed the image qualification and Tessera runtime pin.
AMD also bypassed the Spark host and measured environment checks.

Each `out-<host>/<host>_moe_fused_0_64.json` covers 64 projections × 26 formats, or 1,664 wires.
Wall time includes `wire_shard` and device synchronization. The probe then read back each file and checked its hash.
Layer time extrapolates to 768 projections for 256 experts. Memory peaks use decimal GB.

| Host | Seconds | Wires/s | Minutes/layer | Allocated GB | Reserved GB |
|---|---:|---:|---:|---:|---:|
| celestia | 334.37 | 4.976 | 66.87 | 9.134 | 15.053 |
| sparky | 316.59 | 5.256 | 63.32 | 9.057 | 14.525 |

The rate ratio was 0.9468× from unrounded times.
The [earlier 0.38× comparison](tessera-gfx1201-hip-producer-2026-12-11.md)
used different slice sizes and revisions before fused HIP swaps. It cannot isolate the gain from the LUT change.
Each GPU ran 55,680 fused window calls (44,160 native and 11,520 Triton)
and 2,560 fused LUT fits with zero trips. All 1,664 wire lengths matched.
Only 395 hashes matched across GPUs despite equal weight, Hessian and output diagonal hashes.
See the [Hessian comparison](tessera-gfx1201-hessian-divergence-2026-09-13.md).

On celestia, the first two projections took 17.48 s fused and 633.55 s in the reference run, a 36.2× speedup.
All 52 wire hashes matched in `celestia_moe_fused_0_2.json` and `celestia_moe_ref_0_2.json`.

**Board energy.** Flux `ƒ89bGY4omL3` ran 16 projections (416 wires) in 89.61 s.
The files are `out-celestia-pwr/celestia_moe_fused_0_16.json` and `out-celestia-pwr/power-ƒ89bGY4omL3.log`.
The means below are arithmetic sample means. Energy integrates consecutive `power1_average` readings
by the trapezoid rule with their actual timestamps. The full span includes startup and teardown.
The active span runs from the first to the last sample with GPU busy at least 10%.

| Span | Samples | Seconds | Mean W | Peak W | Mean busy | kJ | Wires/kJ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 188 | 94.17 | 195.4 | 309.0 | 86.4% | 18.48 | 22.52 |
| Active | 168 | 84.08 | 216.8 | 309.0 | 96.3% | 18.25 | 22.79 |

Both ratios use all 416 wires. No GB10 power samples were taken.

## 3. The full output head still exceeds 16 GB

After [issue 2964](https://github.com/RobTand/tessera/issues/2964), `probe_lmhead_vram.py`
cleared the window plan cache before each full BF16 input of 248,320 × 2,048.
All three attempts failed in `out-celestia/celestia_lmhead.json`.

| Wire | Peak allocated GB | Peak reserved GB | Failed request GiB | Result |
|---|---:|---:|---:|---|
| BF16 R640 | 12.736 | 13.768 | 3.79 | OOM |
| BF16 R1024 | 15.964 | 16.410 | 3.79 | OOM |
| E4M3 R1408 | 12.784 | 13.818 | 3.91 | OOM |

A full int64 Viterbi state tensor alone needs 3.79 GiB.
The OOM messages give allocation sizes without a stack trace. They cannot identify all three allocation sites.
Keep whole output heads on Sparks. The routed slice fit on celestia. A full routed layer was not measured.

## 4. HIP instructions and producer tests

Flux `ƒ89b6xuQhkj` ran `tests/csrc/check_hip_producer_isa.py gfx1201 --triton-hsaco`
on the native extensions and cached Triton cost kernels.
In `flux-celestia-isa.log`, all 302 kernels passed with zero float FMA instructions,
zero other functions and zero failures. The 139 native kernels comprised 108 window, 17 TCQ and 14 LUT kernels.
Triton supplied 163. The audit container exited 0. A later diagnostic in the same job failed to import `tests.test_lut_fused`.

All four pytest runs used serial `--strict-cuda` on one GPU. Five files cover
`test_window_viterbi_cuda.py`, `test_lut_fused_cuda.py`, `test_lut_fused.py`,
`test_tcq_viterbi_cuda.py` and `test_tcq_fused.py`. The last run selected only the two LUT files.
Every run had zero errors and zero uncollected modules. Allocations count tests where torch recorded a new device allocation.
Each surface reports `source_identity.verification=unknown` because the exported tree lacks Git metadata.
The revisions here come from the driver logs.

| Flux job | Host | Revision | Files | Passed | Failed | Skipped | Allocations | pytest s | Container exit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| ƒ89b6tMWubM | sparky | 846ee3cfc | 5 | 2,184 | 0 | 0 | 2,155 | 139.63 | 0 |
| ƒ89MPDCo3So | celestia | 846ee3cfc | 5 | 2,176 | 2 | 6 | 2,152 | 96.92 | 1 |
| ƒ89hYwiSyYb | celestia | 3332755f2 | 5 | 2,178 | 0 | 6 | 2,152 | 58.59 | 0 |
| ƒ89hZ1uawm9 | sparky | 3332755f2 | 2 | 110 | 0 | 0 | 96 | 104.59 | 0 |

Both AMD runs reported the same six skips. Neither GB10 run skipped a test.

- 3 × `a ROCm torch has no external events: _tables completes the upload at creation, which test_tables_fallback_when_event_rejects_external covers`
- 2 × `cuobjdump not available`
- 1 × `a ROCm torch builds the HIP multiply, not the one GB10 runs`

The first AMD run reported `Failed: DID NOT WARN. No warnings of type (<class 'RuntimeWarning'>,) were emitted.`
at `tests/test_lut_fused_cuda.py:391` and `tests/test_lut_fused.py:399`.
Seed 6 produced different GPU inputs. The wrong one-block plan did not trigger the warning on AMD.
The fix generates both inputs on CPU and copies them to the GPU.
It keeps the one-block plan, warning and fallback assertions.
The first Spark measurement job lacked pytest. The five-file Spark result comes from `flux-sparky-s3b.log`.

| Surface JSON | SHA-256 |
|---|---|
| `out-sparky/surface-sparky.json` | `65398be74e3af38ee5ef6423cbb48ada8c44cb6aa339d720b9782c29aec5de15` |
| `out-celestia/surface-celestia.json` | `1b0b814cfccf6237c6e3384a191eb2221f636d254a29788725e84b9ae8df90e1` |
| `out-fix1-celestia/surface-celestia-3332755f2.json` | `266c8a5766ff1cb39fb8d04dc5d75cd9ac75a2b38e5ea5887113f37654b9a129` |
| `out-fix1-sparky/surface-sparky-lut-3332755f2.json` | `d56bc5ef70a72a0fcd75e61749c72fe4a8b4cabd8bfda7512673408991b7d617` |
