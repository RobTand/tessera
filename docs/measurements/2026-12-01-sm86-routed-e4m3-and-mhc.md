# RTX 3080 routed E4M3, dense E4M3 and mHC

On 2026-12-01, the packaged FP16-MMA routed and dense E4M3 kernels ran on one RTX 3080 with PyTorch 2.6.0+cu124. Both used FP8 inputs from the native quantizer in the vLLM 0.8.5 wheel. The software widen matched the FP16 bits from PyTorch for all 256 E4M3FN encodings in both packed positions. The two zeros retained their signs. Both NaNs produced 0x7fff. The probe compiled the conversion function from the production source.

## Error against the FP64 reference

Each ratio is the maximum of the absolute error divided by the test's bound at the same element. All ratios were below one. The routed test used 40 tokens with repeated or distributed expert IDs. The dense test used three tokens and four K splits.

| Output | Maximum absolute error | Maximum ratio |
|---|---:|---:|
| Routed gate, one expert | 31.983296586358847 | 0.9810380359887385 |
| Routed up, one expert | 31.563313314967672 | 0.9804587244075122 |
| Routed down, one expert | 354816597.2814026 | 0.899080731139008 |
| Routed gate, all experts | 31.923976209520333 | 0.9790225623008905 |
| Routed up, all experts | 31.917004638306025 | 0.9808956675697511 |
| Routed down, all experts | 242686233.91014862 | 0.9067425018219466 |
| Dense | 15.938303316502243 | 0.9683322040881258 |

The packaged mHC loader built its own library for compute_86/sm_86. A three-token partial tile produced the expected bits for 72 TF32 projections, three square sums and all four output tensors.

## Population and limits

The final strict-CUDA run exited 0. The synced source directory on trixie had no Git checkout. The population file `surface-final.json` records `source_identity.verification` as `unknown`. Three of the five passes came from `test_ampere_live.py` in the raw receipt directory. That file is outside the branch. The other two passes came from the repository tests for repeated and empty routed experts and repeatable dense output. Five tests passed and allocated memory on the RTX 3080. Eight stock mHC comparisons skipped with the reason `needs vLLM's stock mHC kernels (the serving image)`. Zero modules went uncollected. Stock vLLM parity on Ampere remains unverified. Two separate integration cases reached the Triton comparator, which refused the fp8e4nv type on this architecture. Their original assertions remain in place. [Triton comparison issue](https://github.com/RobTand/tessera/issues/1922)

Before the software widen, the sm_86 assembly failed with `Feature 'cvt with .e4m3x2/.e5m2x2' requires .target sm_89 or higher`.

All GPU runs used the device lock, a 2,100 MiB host-memory cap, one build job and one native math thread. The successful routed build peaked at 1,545,097,216 cgroup bytes. The final validation peaked at 786,886,656 cgroup bytes and 359 MiB of sampled device use. An earlier in-process rebuild hit the cap and exited 137. The successful rebuild released Python before Ninja compiled the kernel. The wrapper samples device use every 0.2 seconds.

Raw output, GPU population, resource logs, probe sources and commands are in `/mnt/shared/tessera-measurements/sm86-routed-mhc-cw494VJ2/`. The final population SHA-256 is `e7ba4f3049ad3d1ca9df143bac418dd01349c02708d55d8f1ab4887a663ac3ff`. Validation covered synthetic inputs. It did not measure throughput, served KL, or SASS identity on a newer GPU.

## CPU verification

BuildBuddy ran the CPU tests through Flux on amd64 with two xdist workers, work stealing, duration reporting and test-result caching disabled.

- Before the change, the selector failed with `AssertionError: assert 'e4m3mma' == 'e4m3'`. The FP4 target check failed with `Failed: DID NOT RAISE <class 'ValueError'>`. The mHC selector failed with `AttributeError: module 'tessera.serving.mhc_fusion' has no attribute 'build_flags'`. Client exit 1. [Before implementation](https://app.buildbuddy.io/invocation/fafe3b17-2fae-4729-86b1-0da6e8cd2998)
- The routed, dense, E2M1 and issue-reference targets passed. Two isolated mHC loader checks failed because their simulated build lacked a device capability. Client exit 1. [First implementation](https://app.buildbuddy.io/invocation/2eae2e32-d0b3-4087-8745-18fbe8331f0c)
- With a simulated capability in the loader fixture, all 35 mHC tests passed. Client exit 0. [mHC verification](https://app.buildbuddy.io/invocation/1a2ee3af-e872-452d-9357-4a46569ff6a2)

- At implementation head `d0377c6f`, the combined routed, dense, E2M1, mHC and issue-reference run passed all five targets. Client exit 0. [Combined implementation verification](https://app.buildbuddy.io/invocation/73e80e87-364b-4ef3-b708-28f2412547fd)

The CPU population used PyTorch 2.11.0+cpu with zero CUDA devices and zero uncollected modules. Routed and dense skipped 421 and 290 tests respectively with the reason `the lane is a CUDA kernel`. E2M1 skipped 42 with the reason `the block-scaled FP4 instruction is sm_121a`. The mHC CPU and issue-reference targets skipped zero.

## Dispatch review

Before the dispatch fix, the export test reported `Failed: export probed the GPU`. The explicit-token test reported `TypeError: library_for() got an unexpected keyword argument 'token'`. The sm_100, sm_103 and sm_110 FP4 cases each reported `Failed: DID NOT RAISE <class 'ValueError'>`. The sm_86 refusal incorrectly named sm_100 as a supported target. Client exit 1. [Pre-fix dispatch tests](https://app.buildbuddy.io/invocation/750b6955-9814-4adc-9a12-3a55d918b3eb)

The simulated Ampere load device also exposed a layout error. Both intake cases reported `AssertionError: assert ('piece_major' == 'legacy'`. Client exit 1. [Pre-fix intake tests](https://app.buildbuddy.io/invocation/e4c77f6e-b980-46d6-b4cd-d68a2837a031)
