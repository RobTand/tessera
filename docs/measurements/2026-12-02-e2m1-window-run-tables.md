# E2M1 WINDOW run tables for contract v71

The GB10 decode sweep tested one rung for each of the 15 run tables at L14.
It covered q128 through q1024 in steps of 64. Each integer rate selects one table.
Each midpoint selects two adjacent rates. The mix within a pair determines how many columns use each rate.

The L14 sweep recorded 60 cases. All passed the byte, scale, reader and MMA comparisons.
The raw receipt also includes 60 L12 cases. Contract v71 uses the L14 rows.

| Source | Value |
| --- | --- |
| Oracle | `experiments/t4_code/e2m1_decode_oracle.py` |
| Recorded Tessera commit | `f36419a47b16a07c1d4bb45d93b6c8314811f175` |
| Raw receipt | `/mnt/shared/tessera-measurements/t4-code-20260930/oracle3/e2m1_decode_oracle.json` |
| SHA-256 | `7c98c4cdd7adfa288c60e97a68edab864413f81b8f2a980fbe3e98e8a82269cf` |

The production FP4 launch instantiates all eight single rates and all seven adjacent pairs.
`test_every_pair_the_library_decodes_fits_sm121` checks shared memory for each table on gate/up and down/dense.
The four serving cells have separate route census evidence for R896. The sweep measures decode correctness.
