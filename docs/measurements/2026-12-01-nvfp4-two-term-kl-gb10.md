# LFM2.5-8B-A1B matched-byte decode KL on GB10

On the same 512 positions, mean decode KL fell from 0.22361 with dynamic T1 to 0.19548 with fallback T2 and 0.15921 with chunked T2. W4A16 measured 0.16685 and W4A8 measured 0.17533. The prefill control below gives paired differences across the eight prompts.

The direct Transformers forward pass ran all 24 LFM layers. Static W4A4, T1, T2 and T3 called the live multi-term NVFP4 CUDA kernel in IMG-N. End-to-end vLLM HTTP serving remains the next promotion step.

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

The W4 arms shared one vLLM NVFP4 encoding of each routed expert’s fused gate/up and down weights across all 22 MoE layers. W4A16 and the FP8 arms used FP32 matrix products of decoded weights and rounded the outputs to BF16. Static W4A4 used the GLM projection benchmark’s fixed input multiplier of 896, without LFM calibration. Inputs with absolute value above 3 exceed the representable range (2688/896). The FP8 arms used per-token E4M3, with a second E4M3 pass over the residual for W4A8-2term. The excess KL includes changes in routing, cached state and arithmetic.

| Arm | Decode calls using multiple terms | Prefill calls using multiple terms |
|---|---:|---:|
| T1 | 0 / 45,056 | 0 / 4,855 |
| T2 | 45,056 / 45,056 | 1,780 / 4,849 |
| T3 | 45,056 / 45,056 | 957 / 4,848 |

Full GLM-5.3-Flash-BF16 requires 598.52 GiB for its safetensors alone. The single-Spark Flux pool has 108 GiB. This evaluation covered full LFM only.

GPU receipt and per-prompt results: `/mnt/shared/flux-jobs/tessera-nvfp4-kl-19QSvCOh/lfm2/receipt.json`. Flux job `f5qpHexjR9q`. The same directory holds the image identity, exit status and event log.

BuildBuddy receipts: `/mnt/shared/flux-jobs/tessera-nvfp4-kl-19QSvCOh/red` and `/mnt/shared/flux-jobs/tessera-nvfp4-kl-19QSvCOh/green`. The regression test first failed at the import with `ModuleNotFoundError: No module named 'experiments'`.

## Prefill control

Both chunked arms eliminated the observed excess mean KL on these prompts. Chunked T2 reduced KL by 0.03627 relative to fallback T2 with the same decode kernel. This isolates the effect of changing expert arithmetic during prefill. The experiment did not distinguish attention KV state from other cached model state. Eight prompts do not establish equivalence on a wider population. No equivalence margin or latency target was tested.

Each call below counts one expert batch, which runs both the gate/up and down projections. A route counts one input row in that batch. The fractions count live NVFP4 calls with at least two terms. W4A8-2term uses FP8 residuals. T1, fallback T3, W4A8, W4A8-2term and Static W4A4 come from the original receipt. All other arms ran together in the follow-up. The corpus digest, all input tokens, every packed expert plane digest, and all position records and route counts for BF16, W4A16 and fallback T2 matched the original receipt exactly.

| Arm | Mean KL | Excess vs W4A16 | Multi-term prefill calls | Prefill routes using multiple terms | Multi-term decode calls |
|---|---:|---:|---:|---:|---:|
| T1 | 0.2236145 | +0.0567668 | 0/4,855 | 0/90,112 | 0/45,056 |
| T2 | 0.1954848 | +0.0286372 | 1,780/4,849 | 7,415/90,112 | 45,056/45,056 |
| T2-chunked-prefill | 0.1592137 | -0.0076340 | 13,552/13,552 | 90,112/90,112 | 45,056/45,056 |
| T3 | 0.1900049 | +0.0231572 | 957/4,848 | 2,186/90,112 | 45,056/45,056 |
| T3-chunked-prefill | 0.1622835 | -0.0045641 | 24,479/24,479 | 90,112/90,112 | 45,056/45,056 |
| W4A8-prefill + T2-decode | 0.1660226 | -0.0008250 | 1,791/4,842 | 7,525/90,112 | 45,056/45,056 |
| W4A16 | 0.1668477 | +0.0000000 | 0/4,834 | 0/90,112 | 0/45,056 |
| W4A8 | 0.1753292 | +0.0084816 | 0/4,841 | 0/90,112 | 0/45,056 |
| W4A8-2term | 0.1661823 | -0.0006654 | 0/4,828 | 0/90,112 | 0/45,056 |
| BF16 | 0.0000000 | -0.1668477 | — | — | — |
| Static W4A4 | 0.3275368 | +0.1606892 | 0/4,839 | 0/90,112 | 0/45,056 |

Fallback T2 covered 8.23% of prefill routes and fallback T3 covered 2.43%. Both chunked arms covered 100% of prefill calls, prefill routes and decode calls. The hybrid used W4A8 for expert batches above eight rows and T2 for smaller batches, including all decode calls.

Each paired difference subtracts the second arm’s mean KL from the first arm’s mean KL on the same prompt. SE is the sample standard deviation of the eight differences divided by the square root of eight.

| Comparison | Mean paired difference | SE |
|---|---:|---:|
| T1 minus T2 | +0.0281297 | 0.0131865 |
| T2 minus T3 | +0.0054800 | 0.0072522 |
| T2-chunked-prefill minus T2 | -0.0362711 | 0.0074472 |
| T2-chunked-prefill minus W4A8 | -0.0161156 | 0.0072713 |
| W4A8-prefill + T2-decode minus W4A16 | -0.0008250 | 0.0052605 |
| T2-chunked-prefill minus W4A16 | -0.0076340 | 0.0067471 |
| T3-chunked-prefill minus W4A16 | -0.0045641 | 0.0053216 |

### BF16 cache and BOS checks

The original tokenizer call omitted BOS on every prompt. With uncached BF16 and identical targets at all 512 positions, adding the explicit BOS token (124894) reduced perplexity from 155.3077 to 45.1860. BOS omission explains much of the high absolute perplexity on this sample. All scored arms retained the original no-BOS inputs.

On prompt one, cached BF16 and a single uncached BF16 forward agreed on 59 of 64 top tokens. Mean KL from uncached to cached was 0.071388 and the largest absolute logit difference was 4.40625. Cached perplexity was 215.0951 and uncached perplexity was 230.9728. The KL table uses the cached BF16 teacher throughout. The cause of the cache difference remains open and is tracked in [the LFM2.5 BF16 cache discrepancy issue](https://github.com/RobTand/tessera/issues/1934).

### Reproduction

The exclusive IMG-N job used four GPU shares and 64 GiB on sparklina. Evaluator commit `8d58322c5444132e8b2845647195bfe45ce972f3` used torch `2.13.0+cu130`, Transformers `5.17.0` and vLLM `0.30.1rc1.dev336+gaf5b4857e.d20260929`. Flux job `f5r34SjHR1Z` wrote the scored receipt and BF16 diagnostics to `/mnt/shared/flux-jobs/tessera-prefill-kFGVTwjS/attested/receipt.json`. The first run (`f5r1tKvfK1y`) wrote all scores but exited 2 when the shell lost its script handle during cleanup. Its scratch directory was removed separately.

The chunk test first failed with `ImportError: cannot import name 'expert_batches'` for both chunk sizes. Flux jobs `f5r1bmpnR3u` and `f5r1sxKumtb` ran the failing and passing tests. [Failing BuildBuddy run](https://app.buildbuddy.io/invocation/aaf64561-b54e-4f35-b290-09657396b702) · [Passing BuildBuddy run](https://app.buildbuddy.io/invocation/08808660-bde0-4295-9c94-471093205d1a)

Flux job `f5r2nhB7yDR` reversed the KL direction on a separate test branch. The asymmetric case failed with `assert 0.27383777864339026 == 0.2525893102283056 ± 2.5e-07`. The final branch runs the correct direction. [Mutation run](https://app.buildbuddy.io/invocation/ae279982-ca2f-43d8-ae29-36fd1b79bb80) · [Final HEAD Bazel tests](https://app.buildbuddy.io/invocation/2f071d77-f8da-405a-9738-b6542398623b)
