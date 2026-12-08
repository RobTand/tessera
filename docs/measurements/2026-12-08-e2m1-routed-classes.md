# Routed E2M1 expert classes on GB10 (tessera#2726), 2026-12-08

This record covers more than one expert class on the CUDA routed E2M1 lane. It
covers T1 (`e2m1_group16_ue4m3_static`) and T2 (`e2m1_group16_ue4m3_dynamic_t2`)
over the cut-tail layout of #2694. These are kernel-level receipts. There is no
served KL here, and no vLLM serve loaded a multi-class stack on the GPU.

## Setup

- Host: `sparklina` (NVIDIA GB10, driver 595.112.07), image
  `spark-vllm-nccl230@sha256:f98fc178...`, torch 2.11.0+cu130 from the canary
  `/deps`. Every job ran under Flux with `-t10m`.
- Job directory: `/mnt/shared/flux-jobs/tessera-2726-gb10-fSSJSlQy`
  (`run.sh`, `probe.py`, `onebase.py`, a result directory for each step).
- Trees: head `20ae7686874d707a1292044c6fe1c1d71472136e` (`probe2` and
  `probe4` ran on `9dff1106f`, whose `src/` is the same except
  `t4_route_admission.py`). The pre-fix tree is `2e23f6f912f2`: the head's
  tests over the pre-fix `routed_fused_e2m1.py`, `export_serving.py`,
  `dispatch_spec.py` and `nvfp4_moe_route.py`.
- Shapes: Qwen4, E = 256, gate/up `[512, 2048]`, down `[2048, 512]`, top-8.
  Each class holds `E / classes` contiguous storage experts. The expert `e`
  of a rate reads wire `e % 8` of that rate.

## Correctness (`torch.equal` on the bf16 bits)

| Job | Arm | Checks | Result |
|---|---|---|---|
| `f7B1y7sj8W3` | 2 classes, q512 and q1024, T1 and T2 | 18 each | all equal, pricing delta 0 B |
| `f7B1yE329R9` | 4 classes, q384, q512, q768 and q1024, T1 and T2 | 30 each | all equal, pricing delta 0 B |

The checks:

- **Parity.** A token whose 8 experts lie in one class gets the same bits
  as from the one-class stack of that class's rate. This holds for the
  forward, `gate_up` and `down_routes`. At M = 1 the one token goes into
  each class in turn. At M = 512 each token draws its class.
- **Split.** The q512 stack split into as many same-rate classes gives the
  same bits as the one direct launch, at M = 1 and 512. Its routes cross
  every class.
- **Graph.** The mixed stack is captured once. Two replays with new routes
  give the same bits as eager, at M = 1 and 512.

`pytest --strict-cuda` (job `f7Au5Q7g6Bq`, on `93b67ca0d`):
- 385 passed and 3 failed in 6 files, with 240 tests allocated on the device.
- Two failures are the #2709 forward cases of `test_window_nvfp4_serving_t2.py`:
  `test_t2_routed_serving_bytes_and_replay`, and
  `test_written_t2_checkpoint_serves_at_manifest_price[dense]`.
- The third failure, `test_codes_aliased_with_another_shape_are_refused`, was
  caused by this branch and is fixed in `9dff1106f` (job `f7Awprfdo1h`: passed).
- On head, the class tests and that test give 7 passed with 7 tests allocated
  on the device (job `f7B1y1FkLWj`).

The pre-fix tree fails each new GPU test (job `f7Au5aykpxP`, 6 failed) with
`TypeError: FusedRoutedE2M1MoE.from_bundles() got an unexpected keyword argument 'expert_classes'`.

## Resident bytes

`export_serving.routed_stack_resident_bytes` gives the price.
`serving.storage.resident_storage_bytes` gives the declared CUDA storage:
the owner's tensors plus the route's int32 inverse. The allocator delta is
`torch.cuda.memory_allocated` across the build. It does not include the inverse.

| Arm | Priced | Declared + inverse | Delta | Allocator delta |
|---|---|---|---|---|
| 2 classes, T1 | 336,978,976 | 336,978,976 | 0 | 336,980,480 |
| 2 classes, T2 | 336,975,896 | 336,975,896 | 0 | 336,976,384 |
| 4 classes, T1 | 299,230,240 | 299,230,240 | 0 | 299,231,744 |
| 4 classes, T2 | 299,227,160 | 299,227,160 | 0 | 299,227,648 |

Every class keeps the cut tail. A gate expert holds 256 tuples, half a tile:
rate 3 holds 49,152 words (98,304 for a whole tile), rate 4 holds 65,536
(131,072), rate 6 holds 98,304 (196,608), and rate 8 holds 131,072 (262,144).

## One class: no regression (job `f7B1xu3VM2w`)

The same one-class stack was built by the constructor that both trees share,
and run in the order head, pre-fix, head. The forward's sha256 is the same on
all three runs at M = 1 and 512, for T1 and T2 at q512 and q1024. Median us per
forward, CUDA graph replay (head / pre-fix / head):

| Arm | M = 1 | M = 512 |
|---|---|---|
| T1 q512 | 75.8 / 74.9 / 75.7 | 1576.9 / 1578.0 / 1585.8 |
| T1 q1024 | 79.8 / 79.8 / 79.9 | 3141.2 / 3053.7 / 3054.9 |
| T2 q512 | 100.3 / 100.3 / 100.3 | 2244.7 / 2237.9 / 2235.9 |
| T2 q1024 | 104.4 / 104.4 / 104.4 | 3412.3 / 3434.2 / 3433.2 |

## Latency of classes (median us per forward, one layer)

Mixed arms against one-class arms at each rate (jobs `f7AwpyoGLdu` and
`f7Awq7R4ecf`, CUDA graph replay). At these shapes a cut gate/up column takes
32 x rate bytes, so q1024 is on the 256 B stride that #2704 measured as slow.

| Arm | T1 M = 1 | T1 M = 512 | T2 M = 1 | T2 M = 512 |
|---|---|---|---|---|
| one class q384 | 75.8 | 1471.6 | 102.4 | 2210.8 |
| one class q512 | 75.7 | 1583.7 | 101.2 | 2235.3 |
| one class q768 | 80.6 | 2167.6 | 106.5 | 2569.6 |
| one class q1024 | 79.9 | 3043.3 | 106.5 | 3466.6 |
| 2 classes q512 + q1024 | 83.9 | 2451.0 | 110.1 | 2887.7 |
| 2 same-rate classes, q512 | 83.8 | 1664.5 | 109.3 | 2315.1 |
| 4 classes q384 ... q1024 | 134.1 | 2276.7 | 169.8 | 2893.6 |
| 4 same-rate classes, q512 | 133.2 | 1768.1 | 167.9 | 2545.7 |

The same-rate split isolates the dispatch cost. It does not track the routed
work: job `f7B1xu3VM2w` split q512 into 1, 2, 3, 4 and 8 classes (graph replay).
At M = 1, "one class" sends all 8 routes into the first class; "spread" draws
them from all 256 experts.

| Classes | T1 M = 1, one class | T1 M = 1, spread | T1 M = 512 | T2 M = 1, one class | T2 M = 1, spread | T2 M = 512 |
|---|---|---|---|---|---|---|
| 1 | 75.7 | 75.7 | 1595.3 | 100.4 | 100.4 | 2236.0 |
| 2 | 121.8 | 124.8 | 1653.4 | 155.6 | 157.8 | 2338.3 |
| 3 | 177.2 | 178.1 | 1744.2 | 223.1 | 223.7 | 2434.2 |
| 4 | 231.3 | 232.3 | 1790.7 | 288.9 | 289.5 | 2536.4 |
| 8 | 399.2 | 258.2 | 1908.4 | 491.5 | 315.3 | 2759.3 |

What this shows, and what it does not:

- The cost of a class at M = 1 is not stable between jobs. In the earlier
  probe, 2 same-rate classes cost +8 us and 4 cost +57 us (T1). In this job
  they cost +46 us and +156 us.
- At 8 classes, empty class launches cost more than working ones: 399 us with
  7 empty classes against 258 us with none.
- The cause is not attributed. It is filed with these numbers. At M = 512 the
  cost is 4-5 % for 2 classes and 12-14 % for 4.
