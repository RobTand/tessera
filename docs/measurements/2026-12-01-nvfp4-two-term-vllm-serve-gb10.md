# LFM2.5-8B-A1B live vLLM serving on GB10

The BF16 startup check on 2026-12-02 used sparky, IMG-N digest
`sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a`,
and vLLM `0.30.1rc1.dev336+gaf5b4857e.d20260929`. Flux assigned all four
GPU shares to job `f5rRHEhv7nF`. The eager server loaded the 24-layer BF16
checkpoint. A loopback HTTP completion returned eight tokens and their top-five
logprobs with status 200. The job exited 0.

The run directory is
`/mnt/shared/flux-jobs/tessera-nvfp4-vllm-4Q4qCNlO`. Each job has its own
subdirectory. The startup check is in `teacher/`.

## CPU checks

The energy test uses a piecewise-linear power trace. The expected energy
between its two request timestamps is 150 J. The pre-fix assertion was
`assert 0 == 150 ± 1.5e-04`. Bazel exited 3, and Flux exited 1.
[Pre-fix BuildBuddy run](https://app.buildbuddy.io/invocation/3c003848-8461-4bdb-8254-6cf2f2b886d8)

The fixed energy test and the three issue-reference tests passed at `a5727e09`. The generated
BUILD files passed the consistency check. The native-extension contract target
also passed all 74 tests at `a5727e09`. After `route_counts.py` and its count tests were
added in `e6141015`, the final BuildBuddy run at `e119c8b6` (Flux job `f5rnDpNKyAP`)
passed all 3 selected targets (79 tests total, including the count tests). All Flux jobs
exited 0 on amd64. Each target reported
`NO CUDA -- torch 2.11.0+cpu reports no CUDA device` and
`0 test(s) skipped, 0 module(s) not collected`.
[Energy and issue-reference tests (`a5727e09`)](https://app.buildbuddy.io/invocation/be169e3f-a8a8-4803-8fcc-c48952dd2ac4)
· [Native-extension tests (`a5727e09`)](https://app.buildbuddy.io/invocation/a1be3c06-09ee-4b89-90e0-8f1c27e5f1d1)
· [Count, energy, and contract tests (`e119c8b6`)](https://app.buildbuddy.io/invocation/d3bcb485-3674-4e27-bd09-1320b204f5f6)

## Matched expert weights and workload

The three NVFP4 servers read the same 23 safetensors files (5,794,624,752
bytes). The export quantized the 32 routed experts in each of 22 MoE layers.
For each expert, gate and up used one weight divisor and down used its own.
The checkpoint used the static input divisor 896 from the prior LFM screen across all
2,112 input scales. That divisor was not calibrated, clips activations above 3, and no
calibrated static-scale control was measured. Stock W4A4 reads that fixed checkpoint
input scale, whereas T1 and T2 never read `*_input_global_scale` and instead compute a
dynamic per-row global scale inside the multi-term quantizer. The hook also casts each
expert output to BF16 before top-k accumulation, while stock accumulates inside the
fused backend. Thus T1 and stock differ in activation quantization and accumulation in
addition to the kernel, and the cause of any T1-versus-stock difference was not isolated.
Attention, ShortConv, the two dense layers and other model weights kept their
source precision. IMG-N selected FlashInfer CUTLASS for stock NVFP4.

The experiment hook took the row-major expert tensors after checkpoint load
and before the stock backend shuffled them. vLLM selected the top four
experts. The hook grouped rows by expert and split each group into chunks of at
most eight. It ran the selected term count on both gate/up and down. Its
Python routing, device-to-host synchronization and call logging were active
during the timing runs.

The input token IDs in `corpus_n8_s512.json` belong to the GLM tokenizer.
The client verified the WikiText source hash from that file and rebuilt the
eight 512-token chunks with LFM's tokenizer. Each dump started with a fresh
server. The client filled each prefix, primed the hybrid cache and scored one
token at a time over HTTP. The 256 scored responses each reported
`cached_tokens = prompt_length - 1`. The estimator uses the intersection of
the teacher and student top-20 token IDs and combines the remaining probability
mass in one bin. The partition can differ by student. The values below are
lower bounds on full-vocabulary KL.

| Eager student | Mean KL lower bound | Top-1 agreement | Mean teacher mass outside intersection |
|---|---:|---:|---:|
| Stock W4A4 | 0.195269 | 75.39% | 16.41% |
| T1 | 0.176663 | 76.17% | 14.59% |
| T2 | 0.074474 | 81.64% | 13.49% |

Paired across the eight chunks, T1 against stock does not separate from noise
(mean difference −0.0186, `t = −0.43`, 4/8 chunks lower on per-student partitions;
−0.0497, `t = −1.24`, 6/8 chunks lower on the common top-20 support across the teacher
and all three students), whereas T2 is lower than both T1 (−0.102, `t = −5.89`) and
stock (−0.121, `t = −3.32`) in all 8/8 chunks on both partitions.

## Live worker counts

The timestamp join used only events inside each HTTP request. A projection
call is one invocation of the gate/up or down GEMM on one expert chunk. Each
of the 256 scored requests had 22 one-row layer calls and 176 projection calls.
The two counts for prefix fill and priming include all unscored KL requests.
Server startup, throughput warm-ups and timed streams are outside these counts.

| Eager arm | Terms per projection | Prefix fill and prime projections | Scored decode projections |
|---|---:|---:|---:|
| T1 | 1 | 351,420 | 45,056 |
| T2 | 2 | 351,584 | 45,056 |

## HTTP streaming and energy

Each request had a 128-token WikiText prompt and 128 output tokens with EOS
ignored. The speed test followed the KL dump on the same server with prefix
caching enabled. Each concurrency had one warm-up batch and one measured
batch. Throughput covers the first request start through the last HTTP close.
TTFT is the mean request-to-first-token time. ITL is the mean interval between
successive streamed tokens within a request. Board watts come from NVML at
nominal 100 ms intervals. The client integrated power between the request
boundaries and divided the total output token count by joules.

| Eager server | M | Output tok/s | TTFT ms | ITL ms | Mean W | tok/J |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 1 | 56.11 | 78.28 | 17.34 | 21.28 | 2.637 |
| BF16 | 4 | 121.72 | 147.65 | 31.91 | 20.13 | 6.046 |
| Stock W4A4 | 1 | 85.96 | 33.10 | 11.46 | 23.09 | 3.723 |
| Stock W4A4 | 4 | 261.20 | 62.40 | 14.92 | 23.73 | 11.006 |
| T1 | 1 | 44.61 | 182.34 | 21.15 | 18.12 | 2.462 |
| T1 | 4 | 89.99 | 560.11 | 40.38 | 16.50 | 5.455 |
| T2 | 1 | 44.99 | 182.86 | 20.96 | 18.10 | 2.486 |
| T2 | 4 | 90.88 | 557.73 | 39.97 | 16.59 | 5.477 |

## CUDA graph runs

BF16 and stock completed piecewise and full CUDA graph capture. With the
graph-enabled BF16 teacher, stock scored 0.207828 mean KL lower bound and
73.44% top-1 agreement at 256 positions. Mean teacher mass outside the
top-20 intersection was 16.47%.

| Graph-enabled server | M | Output tok/s | TTFT ms | ITL ms | Mean W | tok/J |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 1 | 56.47 | 78.27 | 17.23 | 21.22 | 2.661 |
| BF16 | 4 | 122.00 | 149.54 | 31.81 | 20.05 | 6.086 |
| Stock W4A4 | 1 | 86.69 | 32.54 | 11.37 | 22.88 | 3.788 |
| Stock W4A4 | 4 | 265.81 | 62.63 | 14.65 | 21.79 | 12.200 |

Both experimental servers stopped during the first piecewise capture.
The first CUDA error in each server log was
`multi_term_nvfp4.cu:86: quantize_row ... Assertion ... x must be finite ... failed`.
Both Flux jobs exited 1 before the endpoint was ready. The source of the
nonfinite capture input is unknown and tracked in
[Issue 1950](https://github.com/RobTand/tessera/issues/1950). T1 and T2 have eager HTTP
measurements only.

## Receipts

All serving jobs used `slot/[core=4;memory=64;gpu=4]` on sparky in rootless
Podman. The allocation files record GPU shares 0 through 3. The SHA-256 of
`identity/checkpoint.sha256`, which lists the checkpoint shards, index and
config, is `3aa07720af110d46287d2e824fe54e3d414d5590620d8aca751c472e1ac7e909`.

| Arm | Eager Flux job | Graph Flux job |
|---|---|---|
| BF16 | `f5rUQHLsGf9` | `f5rXgfbU3kb` |
| Stock W4A4 | `f5raCemWH1R` | `f5rchmFf4ST` |
| T1 | `f5raDCeEqRR` | `f5rciTThais` |
| T2 | `f5raCxH3o3d` | `f5rci7YoECF` |

The arm directories contain `server.log`, Flux status and allocation files.
Completed runs also contain `kl-requests.jsonl`, `decode.json.npz`,
`decode.meta.json` and `http-m{1,4}.json`. Each HTTP JSON contains raw token
arrival times and NVML samples. The worker logs in `routes.jsonl` record time,
row count, term count and executed projection calls. The final comparison
receipts are in `compare-stock-eager/`, `compare-stock-graph/`,
`compare-t1-final/` and `compare-t2-eager/`.

One export job exited 127 because its script called `python`. The corrected
job used `python3`, exported the checkpoint and served a stock HTTP completion.
An early T1 count join read the trace before the serving job closed it and
failed. The final join used the closed trace and checked all 256 scored requests.

To repeat the count join after server exit, run
`python3 experiments/fp4_reeval/route_counts.py ARM_DIR MODEL_DIR TERMS`.
The CPU test exercises a positive join, a missing decode layer and a wrong
term count. Its pre-fix line was
`ModuleNotFoundError: No module named 'experiments.fp4_reeval.route_counts'`.
[Pre-fix count test](https://app.buildbuddy.io/invocation/639b1069-6408-46cd-93b9-09b98b18d868)
