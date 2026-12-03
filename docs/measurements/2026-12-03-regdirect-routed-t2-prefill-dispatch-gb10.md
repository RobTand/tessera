# GB10 paired T2 prefill dispatch receipt

This receipt records the isolated GB10 A/B sweeps behind the T2 `RT8`/`RT16` prefill byte model in `tessera.regdirect_routed`. [Issue #2202](https://github.com/RobTand/tessera/issues/2202)

## Hardware, software, and method

All measurements ran on single NVIDIA GB10 GPUs (`sm_121`, 48 SMs) using pinned commit `0aea67987368bb4ae8f358061d82c8212800a37c`.
Both campaigns used image `localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a`.
On both `sparky` and `sparklina`, `blocks_per_sm(mode, rt, False, True)` returned `2` at `RT1`, `1` at `RT8`, and `1` at `RT16` for modes `0` and `2`.

Every timed job reserved all four GPU shares (`gpu: 0-3`) exclusively on one Spark host.
Each pair ran in interleaved A/B/B/A order with 42 timed CUDA graph replays per arm and cache state.
Cold latency excluded the 128 MiB cache flush; cold-cycle energy included it.
Board energy integrated 30 Hz NVML readings across both brackets (`tok/J = total input tokens / total board joules`).
Full outputs passed `torch.equal` and SHA-256 parity across all measured pairs (496 prior pairs + 152 sweep pairs).
Independent FP64 expert-zero checks covered 6,376,448 prior values (56 misses, max abs `1.21e-36`) and 14,170,624 sweep values (183 misses, max abs `1.98e-36`).
Every accepted FP64 miss matched predicted FP32 `expf` overflow to signed zero.

Inputs were synthetic weights, balanced or Zipf-skewed synthetic routes, and isolated single-class projections.
These sweeps did not measure full-model traffic, host dispatch overhead, served KL, or served throughput.

## Flux jobs

All 52 contributing GPU jobs exited `0` (`flux_exit = 0`, `payload_exit = 0`) with exclusive whole-GPU allocations (`gpu: 0-3`).

### Crossover sweep (10 GPU jobs + analysis)

Artifact root: `/mnt/shared/flux-jobs/tessera-2202-crossover-sweep-20261203/`.

| Job | Flux ID | Host | Allocation |
|---|---|---|---|
| `lfm-0` | `ƒ66W27cdJnT` | `sparky` | `core: 5-8`, `gpu: 0-3` |
| `lfm-2` | `ƒ66W2bZ3moM` | `sparky` | `core: 5-8`, `gpu: 0-3` |
| `glm-0` | `ƒ66W2GqpqWw` | `sparklina` | `core: 5-8`, `gpu: 0-3` |
| `glm-2` | `ƒ66W2kufEwZ` | `sparklina` | `core: 5-8`, `gpu: 0-3` |
| `dense` | `ƒ66W2ueh1KV` | `sparklina` | `core: 5-8`, `gpu: 0-3` |
| `lfm_dense` | `ƒ66W33YoBQ3` | `sparky` | `core: 5-8`, `gpu: 0-3` |
| `qwen_dense` | `ƒ66W2RXtdLB` | `sparklina` | `core: 5-8`, `gpu: 0-3` |
| `routed-decode` | `ƒ66W3DrGBy1` | `sparklina` | `core: 5-8`, `gpu: 0-3` |
| `glm-fine-0` | `ƒ66XviyHW5d` | `sparky` | `core: 5-8`, `gpu: 0-3` |
| `glm-fine-2` | `ƒ66Z9uT5Xv7` | `sparklina` | `core: 5-8`, `gpu: 0-3` |
| `analysis-final` | `ƒ66jgKheaEb` | CPU | combined `cells.csv` and `receipt.json` |

### Prior knob A/B campaign (42 contributing RT/decode GPU jobs)

Artifact root: `/mnt/shared/flux-jobs/tessera-gb10-knob-ab-20261203/`.
All 42 jobs contributing RT/decode cells exited `0` with `R_lite` `gpu: 0-3`:
`ƒ64wW5GY4A3`, `ƒ64yWiwUYd5`, `ƒ657LRrrkVd`, `ƒ657LZXd335`, `ƒ65E4dUTGVD`, `ƒ65Eg7CJSYX`, `ƒ65EqEHW8g7`, `ƒ65FkTy2Msu`, `ƒ65G8EwaXyq`, `ƒ65G8NCd21m`, `ƒ65JoF7yQJB`, `ƒ65JxKrnEW3`, `ƒ65KBrCgGm5`, `ƒ65KRKMFro1`, `ƒ65LG4LJNqu`, `ƒ65MnX4gtM5`, `ƒ65NAsLzveK`, `ƒ65NQNLKcy5`, `ƒ65PUYYkev3`, `ƒ65PdhTDU47`, `ƒ65Rcdqx3yq`, `ƒ65Rzz8G6H5`, `ƒ65Sv6n5iz3`, `ƒ65TE5N8fLs`, `ƒ65UCxcgQ4o`, `ƒ65VRrRrWAT`, `ƒ65WVuSD2eB`, `ƒ65WorBWriB`, `ƒ65Z6KAYyQ3`, `ƒ65aTrSJ9zX`, `ƒ65b5NLAH19`, `ƒ65c52vk3eo`, `ƒ65cJdPL6HM`, `ƒ65dXMV8uHy`, `ƒ65e4RAL7V9`, `ƒ65euEx6JWs`, `ƒ65gaUKeQhm`, `ƒ65h7XmVjMq`, `ƒ65hLycTx2B`, `ƒ65hVya36XZ`, `ƒ65i36uEY23`, `ƒ65jLLmnY23`.

## Filter and three-way in-pair recount

The combined `cells.csv` holds 1,308 rows:

- 192 `value` rows (`A=0`, `B=4`, prefetch distance A/B): excluded (not width pairs).
- 12 unsupported `qwen_dense` down rows (`ks=192 > KS_MAX=128`): excluded (not measured).
- 1,104 measured paired T2 width rows: 204 `RT1/RT8` decode rows and 900 `RT8/RT16` prefill rows.

Under the three-way in-pair rule, a cell counts only when the pick is one of the two measured widths.
The metric must also have a strict winner.
That rule drops 528 `RT8/RT16` rows where `routes <= 4 * experts` selects `RT1`.
It leaves 576 tok/J cells and 573 strict-winner latency cells (3 latency ties).

Prior dispatch used `ceil(routes / experts)` (`<= 4 -> RT1`, `5..32 -> RT8`, `> 32 -> RT16`).
Shipped dispatch keeps `RT1` through `4 * experts` and `RT8` through `32 * experts`.
Above `32 * experts`, it selects `RT8` or `RT16` with the uniform-R4 byte model:

| Regime (3-way in-pair) | Prior lat | New lat | Prior tok/J | New tok/J |
|---|---:|---:|---:|---:|
| Decode `RT1/RT8` warm | 69/102 | 69/102 | 86/102 | 86/102 |
| Decode `RT1/RT8` cold | 57/100 | 57/100 | 95/102 | 95/102 |
| Prefill `RT8/RT16` balanced warm | 133/176 | 171/176 | 136/176 | 174/176 |
| Prefill `RT8/RT16` balanced cold | 133/175 | 171/175 | 143/176 | 169/176 |
| Prefill `RT8/RT16` Zipf skew warm | 6/10 | 6/10 | 9/10 | 9/10 |
| Prefill `RT8/RT16` Zipf skew cold | 6/10 | 6/10 | 8/10 | 8/10 |
| **Total** | **404/573** | **480/573** | **477/576** | **541/576** |

## Assumed-rate sensitivity

`PREFILL_COST_RATE = 4` is an assumed rate, not derived from weight planes.
The 480/573 and 541/576 totals are in-sample because R4 was selected from five options on these cells.
Of the 576 in-pair cells, 256 lie above `32 * experts`.
Those 256 cells include 244 half-split R3/R4 mix cells (`ks//2` steps at R3, then R4) and 12 uniform-R4 cells.
No byte-model cells were measured at uniform R2, R3, or R5.
Recounting the same 573/576 in-pair set under each assumed uniform rate and under per-cell real rates (per-segment `kseg_xs` preload in `/mnt/shared/flux-jobs/tessera-2202-crossover-sweep-20261203/model.py`):

| Assumed rate | Latency | tok/J |
|---|---:|---:|
| R2 | 460/573 | 511/576 |
| R3 | 468/573 | 519/576 |
| R4 (shipped) | 480/573 | 541/576 |
| R5 | 476/573 | 539/576 |
| Real rate per cell | 480/573 | 533/576 |
