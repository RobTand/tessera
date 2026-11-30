# Native census planning

The CPU planner for tessera#689 reads an explicit JSON array and writes a `tessera.native_census_plan.v1` record.
It rejects unknown fields, invalid selectors, duplicate scopes and an existing output file.

```json
[
  {
    "route": "TESSERA_FP8",
    "grid": "E4M3",
    "q256": 880,
    "structure": "dense",
    "mode": "resident",
    "execution_mode": "eager",
    "regime": "decode",
    "tp_degree": 1,
    "requested_platform": "sm_121",
    "shape": {"M": 1, "N": 128, "K": 128}
  }
]
```

```sh
python tools/plan_native_census.py --requests requests.json --output plan.json
```

Use rank-local N and K. The planner does not derive TP geometry.
For routed scopes, also supply `shape.experts` and `shape.topk`.
The shared dispatch registry defines the M-to-regime rule and admissible launch pairs.
Each row ID binds the full scope, the raw contract SHA-256 and the canonical registry SHA-256, regardless of request order.
The dense reader range follows the reader's range and step rules. It does not admit routed scopes.

## What this does not prove

The planner does not submit work, initialize CUDA, load weights, execute kernels, time launches or publish cells.
Each plan records `status: not_executed`, `gpu_executed: false`, `qualification: not_measured` and `measurement: null`.
Requested platforms, image labels and admissible launch pairs do not identify an observed runtime or dispatch.
A CPU plan cannot extend a reader range, promote a cell, establish graph replay or certify served quality. New rungs need their own qualification.

## Current fused dense census scope

**A4 span-2 dense serving is retired.** The [NVFP4 route](../../src/tessera/serving/nvfp4_route.py#L202-L225) quantizes non-empty activations and calls `dense_forward_quantized` for each prepared role.
The [E2M1 window path](../../src/tessera/routed_fused_e2m1.py#L646-L686) calls `dense_forward_fp4` with the FP32 epilogue ratio and BF16 output. It does not call [`a4_dense_apply` or `a4_span2_gemm`](../../src/tessera/serving/native_a4.py#L59-L91).

**BF16 fused window-GEMM remains selectable.** The [BF16 route](../../src/tessera/serving/bf16_route.py#L859-L870) calls `native.apply` and reports the prepared launch pair.
[Preparation](../../src/tessera/serving/native_window.py#L648-L679) selects `LANE_FUSED` only when every role passes the fused predicate and native preparation succeeds.
[Apply](../../src/tessera/serving/native_window.py#L460-L476) then calls `tessera::fused_window_dense`. The Triton lane calls `_window_gemm_dense` for each role instead.
The [current BF16 decoder](../../src/tessera/serving/native_window.py#L162-L177) is `native_fused_window_dense_bf16`. This lane applies the FP32 row scale after the dot. It does not use the historical folded arithmetic.

Keep the issue open for this current-master scope only. Source inspection does not establish served execution.

**Scope:** One BF16 dense artifact at q256 1024 on sm_121 in IMG-N, TP1, eager and resident.
Use M=1 for decode and M=64 for batch. Record the rank-local shapes and confirm fused preparation.
Do not assign the run before PrismaBuild admits it. Bind the exact master source, runtime identity and encoded wire digest before execution.
Require served route-census records for the fused launch pair in both phases. Do not count a Triton substitution as a fused result.
Do not repeat the historical census or change the PrismaQuant pin. Exclude A4, routed experts, other rungs and graph modes.

## Timing evidence requirements

The CPU timing planner for tessera#688 rebuilds the plan against the current owner tables with `build_timing_requirements(plan)`.
It rejects stale hashes, altered scopes and supplied measurements before it writes `tessera.kernel_timing_requirements.v1`.
The manifest binds the canonical plan SHA-256 and each scope ID. It does not bind or authorize release inputs.
It requests at least three CUDA-event samples, torch.profiler, matched Netdata, observed runtime identity, wire identity, native preparation and route census.
Measurements remain null. This is not a `tessera.kernel_timing_receipt.v1` record. The manifest does not submit, place, shard or schedule work.
A GPU run must load the actual encoded wire, bind its bytes and runtime identity, verify geometry and native availability, and collect route-census evidence.
The coordinator/native-serving owner accepts GPU census evidence. T-8 owns the E4M3 census in tessera#750.
The coordinator/release owner accepts native timing evidence. The 304-row panel and tessera#685 comparison remain outstanding.
