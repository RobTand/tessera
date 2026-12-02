# Stock-layout NVFP4 T2 on GB10, 2026-12-02

The packaged Tessera plugin selected all 22 routed expert layers of `LFM2.5-8B-A1B` in IMG-N.
The eager and full CUDA graph runs generated the same six tokens for one prompt.
The largest absolute difference in sampled-token log probability was 0.190853.
These runs measured token parity and execution counts. They did not measure BF16-teacher KL, latency, or tokens per joule.

## Live execution

Both runs used commit `239b81ee99bcf783f6519cec5e357726b88c7b68` on `sparklina`.
The image digest was `sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a`.
The checkpoint was `/mnt/shared/flux-jobs/tessera-nvfp4-vllm-4Q4qCNlO/stock2/lfm-nvfp4`.
Each process loaded the installed `vllm.general_plugins` entry point with no Tessera environment variables or experiment hook.
The smoke worker enabled counters after model load and before capture.

The prompt contained four token IDs. Generation added six tokens.
Four prefill tokens and five decode tokens passed through each layer, each with four expert routes.
The expected count for each stage and term was therefore 36.
Counters below are request deltas. The snapshot before generation excludes startup and capture.

| Execution | Full graph replays | Layers | W13 high | W13 low | W2 high | W2 low | Flux job |
|---|---:|---:|---:|---:|---:|---:|---|
| Eager | 0 | 22 | 36 | 36 | 36 | 36 | `ƒ5zSyt5YBhH` |
| CUDA graph | 5 | 22 | 36 | 36 | 36 | 36 | `ƒ5zVMBAJcRm` |

Every layer reported `tessera::stock_nvfp4_routed_moe_t2`, `stock_nvfp4_multi_term_t2`, `e2m1_group16_ue4m3_dynamic_t2`, and two terms.
Both modes returned `[672, 1024, 57, 672, 1024, 57]`. Both Flux jobs exited 0 and released their fv1e drains.

## Consumer counters and assembly

The pre-fix strict-CUDA run had 28 failures on one NVIDIA GB10 with Torch 2.13.0+cu130 and two xdist workers.
It skipped zero tests and omitted zero modules. Fourteen tests allocated on the device.
`red/stdout` records these failure lines.

```text
ImportError: cannot import name 'stock_nvfp4_t2' from 'tessera.serving' (/work/src/tessera/serving/__init__.py)
TypeError: nvfp4_multi_term_routed_moe() got an unexpected keyword argument 'stage_counter'
Failed: DID NOT RAISE <class 'RuntimeError'>
```

The last line came from ten native lazy-negative input cases.
The separate CPU pre-fix run also failed to import the adapter in the stock-converter test.

The mutation removed the low-term row from each consuming projection and retained `num_terms=2`.
The high-term assertions passed. The low-term assertions failed with `0 == 2`, `0 == 8`, `0 == 32`, and `0 == 280`.
The four cases covered decode, the generic routed kernel, and both grouped kernels.
The mutation verifier accepted the four expected failures and exited 0.

The raw assembly run compiled CUDA source blob `b97ff28d66d02c237cedf311398ffea3ffbedec0` for SM121a.
`ptxas` reported zero warnings and zero bytes for stack frames, spill stores, and spill loads in all 76 kernels.
`cuobjdump --dump-sass` found zero `LDL` and zero `STL` instructions.
The 66 existing variants and ten counter-enabled variants appear in both tool outputs.
All 24 uninstrumented projection variants retained their Wave 6 instruction counts. Twenty retained identical instruction text.

## Test population and contract publication

The first full CUDA test run stopped at `expected 4 routed_proj_grouped_bk256 kernels, found 6`.
The updated test checks the term count, projection stage and instrumentation mode of each required specialization.
On commit `5f00ee0ed35db144fa835f2053791ba9439b8e02`, all 269 selected tests passed on one GB10 in strict-CUDA mode.
Torch 2.13.0+cu130 recorded device allocations in 216 tests. Two xdist workers ran with work stealing.
The controller recorded zero skips, zero uncollected modules, and agreement on the source digest.

The CPU graph check passed against base `7990e5fb7`. Every import component containing a `src/tessera` module had one member.
The directory census counted 116 modules and 168 sites. The generated Bazel files passed `--check`.

On the live-serving commit, the amd64 BuildBuddy run passed 14 of 16 targets.
The Torch and bytes-only native-extension census targets both reported the reachable, undeclared `tessera_multi_term_nvfp4` library.
The packaged serving-contract tests passed in both targets. [BuildBuddy log](https://app.buildbuddy.io/invocation/87023f11-1e85-46b5-abff-8c8d440b2d5c)

The initial registry experiment used Order 2 v72 snapshot `1abaa67aae10a1eb983c8f394a66594d6dfa9b29`.
A scratch checkout combined that snapshot, the Order 4 serving files, and the proposed entry in both v72 registries.
All 164 serving-contract and native-extension tests passed with Torch 2.10.0+cpu, zero skips and zero uncollected modules.
The standalone branch lacked that entry. The joined v73 build publishes it.

## Receipts

Flux saved the inputs, job scripts, job IDs, allocation records, logs and verdicts under
`/mnt/shared/flux-jobs/prismaquant-tessera-stock-t2-e051E2RZ/`.

| Evidence | Files relative to the receipt directory |
|---|---|
| Per-layer counts and sampled log probabilities | `live-eager/live.json`, `live-graph/live.json`, `parity/parity.json` |
| Pre-fix failures | `red/stdout`, `red/surface.json`, `cpu-red/stdout` |
| Low-term mutation | `mutation/mutation.patch`, `mutation/pytest.log` |
| Assembly and comparison with Wave 6 | `assembly/ptxas.log`, `assembly/sass.txt`, `asm-compare/diff.json` |
| Strict-CUDA tests | `final-gpu/surface.json`, `final-gpu/status.json` |
| CPU checks | `final-cpu/stdout`, `bb2/buildbuddy.log` |
| Proposed Order 2 registry entry and test | `v72-join/row.json`, `v72-join/run.sh`, `v72-join/surface.json` |

## Hook and plugin parity

Flux job `ƒ61U5ZAQbaP` ran the legacy hook and the installed v73 adapter on one IMG-N GB10.
Both used LFM layer 2 with 32 experts, four routes per token, hidden width 2048 and intermediate width 1792. Each forward used the same seeded BF16 inputs and route weights for gate/up, SiLU, down and router reduction.

Separate processes ran the original hook with `wave6.so`, the hook with the joined library and counters, and the installed adapter on the converted layer.
Both joined paths matched every reference BF16 output bit and reported the same counters.

| Rows | BF16 words compared per forward | Differing words | W13 [high, low] | W2 [high, low] |
|---:|---:|---:|---|---|
| 1 | 2,048 | 0 | [4, 4] | [4, 4] |
| 4 | 8,192 | 0 | [16, 16] | [16, 16] |
| 32 | 65,536 | 0 | [128, 128] | [128, 128] |
| 128 | 262,144 | 0 | [512, 512] | [512, 512] |

The parity reference loaded `wave6.so` (SHA-256 `08ac3a4d95e6bb849a3980900eeecc7dcf974132254b7844fcc2e5ffa3167a1f`, CUDA source `4dcff2fe652bfce113f0d8455ae6d611e0484c534dcfeae400d0ee433e7115ca`).
The Wave 6 graph serve used the legacy hook and library `16699ea98653314052800e4b43a503345cbf25a59c51a995d207d2f6c9116ce8` (CUDA source `0d9fcbb3ba1bf0acf8692a458ef0df9ad3ebe44b742cd7052402ceb6523c7f62`).
The served source replaced ten lines of epilogue comments with fourteen. The serve measured a mean top-20 KL lower bound of 0.079714 nats per position against BF16.
Stock W4A4 measured 0.209933 on the same 256 decode positions. The Wave 6 value was 62.0% lower. [Wave 6 and stock KL receipt](2026-12-02-nvfp4-wave7-prefill-gb10.md#live-graph-serving)

## Contract v73 verification

The eight SM121 NVFP4 probe vectors name library SHA-256 `01becc88d2ef5fbf0e5922801a80a200586feb22da9633edba695c480cfa21a7`.
The CUDA source SHA-256 is `3c345d38703fd8965d8bb98dd63dd1944c71307c26fe2856de831de319e38292`.
The Order 4 assembly audit used those same source bytes.

The v73 receipts are under `/mnt/shared/flux-jobs/prismaquant-tessera-2189-MSrSyDaU/`.
`extensions/` holds the loaded library. `emit/row-terms.json` holds the generated v3 vectors.
`parity/` holds the Wave 6, instrumented hook and packaged output hashes and counters.
`RESULTS.md` records the pushed commit, final populations and job verdicts.
The joined amd64 run includes both native-extension census targets. [Uncached v73 BuildBuddy invocation](https://app.buildbuddy.io/invocation/531ae62c-b597-4d2b-8972-93c5ee3e3b05)
