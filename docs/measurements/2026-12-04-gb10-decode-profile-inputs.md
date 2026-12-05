# GB10 decode comparison for #2412

The CPU inspection started at 14:42 UTC on 4 December 2026 from Tessera `6d4371cfc`. The timing baseline comes from the earlier Wave 2C run at `e3675a99a` with LFM2.5-8B-A1B. The B8 rates were 296.494 output tok/s for `wave2b-wire-match` and 385.588 for `tessera-stock-nvfp4-t2`. Both used vLLM with decode graphs. This comparison has no EXL3 arm. [Wave 2C results](/mnt/shared/flux-jobs/competitive-scorecard-phase0-20261202/receipts/nvidia-sm121-wave2c-pact-t2/WAVE2C_RESULTS.md:19)

## What the switch changes

`_run_dense` packs the high and low E4M3 activation terms before it reads `TESSERA_DENSE_MODULE_LAUNCH`. With the default setting it calls `dense_forward_t2` once per role. With the switch set to `1` it calls `dense_forward_roles_t2` for the module and selects in-kernel reduction. The same switch also changes `dense_k_split` from the bandwidth model to the makespan model. A single-role value-family call reaches that selector even though it cannot take the merged E4M3 branch. A global switch change therefore needs a value-family control as well as E4M3 T1 and T2. [Serving entry](../../src/tessera/serving/native_window.py#L250) · [Split selection](../../src/tessera/routed_fused.py#L1739) · [Single-role call](../../src/tessera/routed_fused.py#L1861)

## Archived controls

In Flux job `ƒ6F1kwBNbyZ` the decode-step histograms recorded 981, 987 and 987 CUDA activities at B1, B4 and B8. Each had 23 separate `dense_reduce_t2_kernel` launches. The counts locate the work. The histograms contain no per-kernel durations. The payload and Flux exits were zero. [Job logs and inputs](/mnt/shared/flux-jobs/competitive-scorecard-phase0-20261202/receipts/nvidia-sm121-wave2c-pact-t2/jobs/wave2b-wire-match-attest-graph-q05Zwh/stdout)

| Input | SHA-256 |
|---|---|
| Fixed per-row token histories | `9e9abd89a560c0d44bd8ab421c5afd10fe8ee2ff25efe42a28c98bbe0f35b42c` |
| Worker decode histogram, B1 | `e5b1f180446082ede04cef472135de592b92c6728e8fe7ed6c87b5f351405270` |
| Worker decode histogram, B4 | `c44275940f7edef07128c8d962a64dc3bcfef393a5a2081f0e850185f5877846` |
| Worker decode histogram, B8 | `5f39202cd776bcdd93948adb4adbf6f030c90ad51a5ea501acbdbd374a0df919` |

## Matched run after #2405

1. Use one exclusive GB10 through Flux. Pin the checkpoint, source, image, graph mode, KV type, scheduler and token history. Start a new worker for each setting so each graph captures its own path. Repeat the archived B1/B4/B8 plan with 512 prompt IDs and 128 fixed continuation IDs per row. Interleave the two settings on the same board. [Histories](/mnt/shared/flux-jobs/competitive-scorecard-phase0-20261202/receipts/nvidia-sm121-wave2c-pact-t2/fixed/histories.json) · [Period plan](/mnt/shared/flux-jobs/competitive-scorecard-phase0-20261202/receipts/nvidia-sm121-wave2c-pact-t2/fixed/plan.json)
2. Use the same input tensors and encoded roles for both settings. Compare module outputs bit for bit in eager and replay, then compare served logits on the same token histories within each mode. Include single-role and merged modules, both E4M3 term counts, and the value-family control. Forced output IDs alone cannot detect a logits change. Check loaded operators and graph replay counts. [Existing fixup and module tests](../../tests/test_dense_fused_window.py#L1297)
3. Collect a graph-node trace and worker-boundary CUDA events for route preparation, BF16 projections, dense quantization, projection and reduction. Time separate uninstrumented requests for ITL p50/p95, output tok/s and rail tok/J. Record TTFT and M512/M2048 prefill to expose regressions outside decode. Compare both settings on the same source before comparing the stock T2 reference. Delete the switch and superseded path if parity holds and the matched measurements establish strict improvement over the affected scope.
