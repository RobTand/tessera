# LFM2.5-8B-A1B matched-byte decode KL on GB10

T2 closed 82.2% of the static W4A4 to W4A16 mean KL gap on these 512 positions. It closed 49.6% of the dynamic T1 to W4A16 gap. W4A8 had lower mean KL than T2. T3 reduced mean KL by a further 0.00548.

The direct Transformers forward pass ran all 24 LFM layers. T1, T2 and T3 called the live multi-term NVFP4 CUDA kernel in IMG-N. End-to-end vLLM HTTP serving remains the next promotion step.

Eight WikiText chunks came from the supplied GLM corpus. The evaluator decoded them with the source tokenizer and encoded the text with the LFM tokenizer. Each arm used its own cache, a 128-token prefill and 64 single-token teacher-forced decode calls per prompt. Perplexity uses the observed next corpus token. KL uses the full vocabulary in FP64.

| Arm | Mean KL | Median | p95 | p99 | Max | Top-1 agreement (%) | Perplexity | Mean KL minus W4A16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 0 | 0 | 0 | 0 | 0 | 100 | 152.3611 | -0.1668477 |
| W4A16 | 0.1668477 | 0.1042528 | 0.5228198 | 1.024887 | 2.13294 | 78.32031 | 150.4019 | 0 |
| W4A8 | 0.1753292 | 0.1108795 | 0.570361 | 0.9936971 | 1.543506 | 76.17188 | 153.4243 | 0.008481567 |
| W4A8-2term | 0.1661823 | 0.1025107 | 0.4767118 | 1.11691 | 1.567003 | 77.92969 | 150.3127 | -0.000665354 |
| Static W4A4 | 0.3275368 | 0.2230872 | 0.9396502 | 1.541653 | 4.032294 | 73.4375 | 247.2618 | 0.1606892 |
| T1 | 0.2236145 | 0.1490963 | 0.6239006 | 1.228261 | 3.525944 | 73.24219 | 156.3858 | 0.05676685 |
| T2 | 0.1954848 | 0.1241179 | 0.6216074 | 1.181464 | 2.667511 | 76.95312 | 157.784 | 0.02863716 |
| T3 | 0.1900049 | 0.1165589 | 0.5802476 | 1.108636 | 1.851311 | 76.5625 | 154.1633 | 0.02315719 |

The W4 arms shared one vLLM NVFP4 encoding of each routed expert’s fused gate/up and down weights across all 22 MoE layers. W4A16 and the FP8 arms used FP32 matrix products of decoded weights and rounded the outputs to BF16. Static W4A4 used the projection benchmark’s fixed input multiplier of 896. The FP8 arms used per-token E4M3, with a second E4M3 pass over the residual for W4A8-2term. The excess KL includes changes in routing, cached state and arithmetic.

| Arm | Decode calls using multiple terms | Prefill calls using multiple terms |
|---|---:|---:|
| T1 | 0 / 45,056 | 0 / 4,855 |
| T2 | 45,056 / 45,056 | 1,780 / 4,849 |
| T3 | 45,056 / 45,056 | 957 / 4,848 |

Full GLM-5.3-Flash-BF16 requires 598.52 GiB for its safetensors alone. The single-Spark Flux pool has 108 GiB. This evaluation covered full LFM only.

GPU receipt and per-prompt results: `/mnt/shared/flux-jobs/tessera-nvfp4-kl-19QSvCOh/lfm2/receipt.json`. Flux job `f5qpHexjR9q`. The same directory holds the image identity, exit status and event log.

BuildBuddy receipts: `/mnt/shared/flux-jobs/tessera-nvfp4-kl-19QSvCOh/red` and `/mnt/shared/flux-jobs/tessera-nvfp4-kl-19QSvCOh/green`. The regression test first failed at the import with `ModuleNotFoundError: No module named 'experiments'`.
