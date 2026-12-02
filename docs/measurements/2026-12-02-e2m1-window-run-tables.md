# E2M1 WINDOW run tables for contract v71

## Historical decode oracle

At the recorded commit, `experiments/t4_code/e2m1_decode_oracle.py` ran its own CUDA decode and MMA oracle on GB10.
The production library later adapted its decode helpers from that oracle.
The 60 L14 cases passed the byte, scale, reader and MMA comparisons.
They covered q128 through q1024 in steps of 64. Each integer rate selects one table. Each midpoint selects two adjacent rates.
The raw receipt also contains 60 L12 cases. Contract v71 uses the L14 results.

| Source | Value |
| --- | --- |
| Tessera commit | `f36419a47b16a07c1d4bb45d93b6c8314811f175` |
| Raw receipt | `/mnt/shared/tessera-measurements/t4-code-20260930/oracle3/e2m1_decode_oracle.json` |
| SHA-256 | `7c98c4cdd7adfa288c60e97a68edab864413f81b8f2a980fbe3e98e8a82269cf` |

## Production library on GB10

Flux ran `tessera_routed_fused_e2m1` on all eight single rates and all seven adjacent pairs.
For each table, the test encoded six L14 WINDOW weights for two experts. Each weight had 256 rows and 256 columns.
It checked the run descriptors passed to gate/up, SwiGLU, down and dense. The dense test used one and two K splits.

One-hot activations exercised every input column on each expert. The BF16 products matched the reader reference exactly.
Seeded random activations stayed within the BF16 rounding and FP32 accumulation bounds.
The SwiGLU check used the checked gate/up projections in expert order.
The four serving cells have separate R896 route receipts. This run measured kernel arithmetic.

| Source | Value |
| --- | --- |
| Tested Tessera commit | `524aaa4fd72702b34f7db321b8435825f1bbc549` |
| Flux job and host | `ƒ5zMKN6tYb9`, `sparky` |
| Image | `localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a` |
| Library SHA-256 | `1af37784cd77730758d65658c13a7dc1763a1ed932fd5a0b958b61458ff19dbf` |
| Pytest | `--strict-cuda -n 2 --dist worksteal`, 15 passed in 57.53 s |
| CUDA population | NVIDIA GB10, torch 2.13.0+cu130, 15 tests allocated, 0 skipped, 0 modules uncollected |
| Production receipt | `/mnt/shared/flux-jobs/prismaquant-tessera-1805-v2-SfKNHf9M/attestation/production.json` |
| Receipt SHA-256 | `aa4fb55d0d3593953bcf4f5e13eb7e8a9d3ba1a4b98afc8a885109e83c4b0c0c` |

The receipt binds the source, test population, library digest, JUnit results and logs.
The [handoff receipt](/mnt/shared/flux-jobs/prismaquant-tessera-1805-v2-SfKNHf9M/receipt.md) records the full test-file rerun on the branch head.
