# #2426 Part 2: served full-vocabulary KL on four v82 `gfx1201` LFM2.5-8B-A1B arms

Commit `16f481d2bdab7ba823f5fa72a4031af598597da7` (clean detached checkout, read-only mount). Host `celestia`, AMD Radeon RX 9070 XT (`gfx1201`). Eager execution, FP64 full-vocabulary scoring (`schema: tessera.served-kl/1`), 8 windows, 4,088 positions per arm, `regime: batch`.
Image `192.168.1.107:5000/prismaquant/vllm-rocm@sha256:0461258dfe253a3e0baca9c62804a4b41a21ab445b2624b6fca0d51711e14000`.

| arm | contract family / activation contract | rung (`q256`) | mean KL (`T->S`) | mean KL (`S->T`) | NLL | PPL | top-1 | priced = served bytes | dispatches | fallbacks | checks |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| `bf16_r1024` | `TESSERA_BF16_K1` / `bf16_unquantized` | 1024 | 0.2065 | 0.2068 | 3.9412 | 51.483 | 0.7896 | `5026757816 = 5026757816` | 304 | 0 | 19/19 PASS |
| `fp8_t1_r1024` | `TESSERA_E4M3_K1` / `fp8_per_token_dynamic` | 1024 | 0.2332 | 0.2338 | 3.9416 | 51.500 | 0.7571 | `4991663288 = 4991663288` | 304 | 0 | 19/19 PASS |
| `fp8_t2_r1024` | `TESSERA_E4M3_K1` / `e4m3_per_row_unfloored_t2` | 1024 | 0.2000 | 0.1976 | 3.9069 | 49.746 | 0.7864 | `4991663288 = 4991663288` | 304 | 0 | 19/19 PASS |
| `nvfp4_t1_r896` | `TESSERA_E2M1_K2` / `e2m1_group16_ue4m3_static` | 896 | 0.4127 | 0.4119 | 3.9791 | 53.469 | 0.6974 | `3987577104 = 3987577104` | 304 | 0 | 19/19 PASS |

## Committed receipts

| arm | repository path | sha256 |
|---|---|---|
| `bf16_r1024` | `docs/measurements/served_kl/gfx1201-lfm25-2426-part2/bf16_r1024_kl_16f481d2b.json` | `a33d281caa7a457c2a8a9fab5cb63a4e69d6fac55616146a90f5274bd06d71ff` |
| `fp8_t1_r1024` | `docs/measurements/served_kl/gfx1201-lfm25-2426-part2/fp8_t1_r1024_kl_16f481d2b.json` | `8571da2ecca5bdc5907bea56a9b384667b647e16c99cf61fddc678831ad8c429` |
| `fp8_t2_r1024` | `docs/measurements/served_kl/gfx1201-lfm25-2426-part2/fp8_t2_r1024_kl_16f481d2b.json` | `8b36c3b3b5a24f5ce7a12e5f793c8f4c1f4b65a5e20db87fff47a0e9749333b7` |
| `nvfp4_t1_r896` | `docs/measurements/served_kl/gfx1201-lfm25-2426-part2/nvfp4_t1_r896_kl_16f481d2b.json` | `038b6869ba1fc7db6fe913685fd6525d96b84f62ae60422bb989bb8e9cc786e3` |

These four receipts promote the eight `gfx1201` `batch` cells (four arms x `{dense, routed_moe}`) in Contract v83 from `route_only` to `kl_full_vocab`. The eight `gfx1201` `decode` cells remain `route_only` because these receipts measure `regime: batch`.
