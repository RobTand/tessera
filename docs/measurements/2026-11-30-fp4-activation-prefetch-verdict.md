# FP4 activation prefetch: draft evidence disposition

**C5 and k4/#1216: incomplete/HOLD.** Keep #875 open and FP4 prefetch off by default.

| Item | Status | Evidence needed |
| --- | --- | --- |
| W1 | incomplete/HOLD | Fresh source and native build receipts for both arms. Include CPU controls and the staged-bank and scratch admission checks. |
| W2 | incomplete/HOLD | Full numerical, native GPU, and sanitizer receipts for the current source and banks. |
| W3 | incomplete/HOLD | Calibrated windows for selector 4 against its own FP4 selector 0 baseline. |
| Latency | incomplete/HOLD | Paired forward and reverse windows with profiler and Nsight Compute receipts. |
| Energy | incomplete/HOLD | Energy over the same paired runs from aligned power windows in Netdata on both Sparks. Include clock, temperature, CPU, and memory data. |

## W1 — CPU and build evidence only

The [combined CPU record](../../experiments/results/combined_native_874_875_739_cpu_evidence.json) lists these historical PrismaBuild compile receipts. Each build compiles kernel SHA-256 `bcdd43f61005bb03822ccc04c36d1fddc96a22da7ae98486692fa7e47372bb40` from a checkout snapshot of sealed source parent `8db1360ea9cd061cc717c2cc7dda58c94e4bc600`. Each build uses image `localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a`. The baseline build sets the FP4 selector to `0`. The candidate build sets it to `4`. Both set the value and MMA8 gate-up prefetch selectors to `0`. These compile gates do not run a bank on a GPU.

| CPU action | Receipt SHA-256 | Exact inputs: snapshot commit, snapshot SHA-256, action manifest SHA-256 | FP4 bank ELF SHA-256 |
| --- | --- | --- | --- |
| `ext-fp4-b0` compile | `a33c85f8e699b45ba9863eeb9cc390ff5ec999c32aafce9846a36fd01ac0ff02` | `218849c545406a3d4ea951dde9998021d8cdea27`, `cf4669b3421e2462402f63fc0fb80718c936b8b6e19191995fb902d72e943ca4`, `99e65c7de8619c6b9ccb719ad9bddc531a3c4eae65e67c5a4fe429f4a4be3ed0` | `42630354985b18b78bbf75c5977094f5785dd9963fe9927426e865c4f7212bff` |
| `ext-fp4-b4` compile | `2fbaeaa773f3490e19a203e20001c4f2414a48644670886c7f4e167c4746b20a` | `a5e910a225b4004bec03db9602ab375efda257ce`, `164a8a02dd82d5699c222887111c36e93f3cf584c0993fbc582e5b3a00778b30`, `b4e1a1e1118e76755dab57457a3fdcf8c0ddf5d1c41872d1ce9ce3907ff1e07d` | `05c2ab4049b1426869906aa8e46c4ec6f826ac6bc602bf4de4540becdba6d508` |

Exclude the historical CPU controls from the verdict. The combined record does not identify their checkout snapshot, selected tests, arguments, or fixture digests. This checkout lacks the control manifest and result payload. The W1 CPU controls stay incomplete/HOLD.

PR #929 prepared a different source and bank pair. Its [selector 0 build record](../../experiments/results/t4_875_composed_record0.json) and [selector 4 build record](../../experiments/results/t4_875_composed_record4.json) identify the exact kernel SHA-256, image, selectors, and ELF for each arm. The [bank registry](../../experiments/t4_code/prefetch_qualification.py) binds those records and finalizations by hash. These are build records, not campaign receipts. The [architecture inventory](../ARCHITECTURE.md#L2301-L2328) lists archived CPU preparation and staging actions. No local receipt closes the fresh W1 scope. The October 5 reopening rejected CPU and build preparation alone. PR #929 does not support closure.

## W2 — GPU execution evidence

The [archived finite campaign](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/4C-6/experiments/t4_code/pb_875_composed_finite_campaign.json) defines work, not results. Require the full paired FP4 matrix on the current banks. Include all uniform and adjacent rate tables, whole and rank cuts, routed oracle cases, and dense and split cases. Include the [full calibrated population](../ARCHITECTURE.md#L2277-L2285): routed modes and chain, TP1 and each legal TP2 cut with incoming states, route tails, all named token counts, and eager and graph runs. Retain exact hashes, FP64 bounds by data type, and graph and eager identity. Require the [full native population](../../experiments/t4_code/prefetch_qualification.py#L259-L282) on each arm. It includes FP4 native cases and terminal patterns. Do not accept skips. Require memcheck, racecheck, synccheck, and initcheck for both arms. A staged load or tool preflight does not qualify any GPU row. No local execution receipt covers the full W2 population.

## W3 — Instrument evidence

Use the same captured and calibrated FP4 bundle, routes, input scales, and global scales in both arms. Keep residency and quantization the same. Do not use E4M3 or T8 results as an FP4 baseline.

W3's measurement document is not available in this checkout. Keep that condition open. Use W3's document when it is available. The [routed MoE prefill note](2026-10-04-routed-moe-prefill-levers.md) does not establish this FP4 comparison. No local receipt establishes either outcome. Missing evidence is not a measured null or regression.

Before reporting any result, bind each number to its own PrismaBuild receipt hash. Record the exact source, bank digests, checkout snapshot, input manifest, workload, and environment for each receipt. For latency and energy, also record the calibrated window and the instrument data that support it.

## Source and decision limits

Source inspection confirms that [`routed_fused_window.cu:2175–2179`](../../src/tessera/serving/csrc/routed_fused_window.cu#L2175-L2179) defaults `TESSERA_ROUTED_FUSED_FP4_A_PREFETCH` to `0`. The assertion permits only `0` or `4`. This record changes no kernel code. It preserves FP4 bytes, residency, MMA and reduction order, and the quantizer. It does not transfer E4M3 PM/K32 indexing. It changes no menu, recipe table, runtime pin, census, serving adoption, or default.

Route agent tests and GPU work through PrismaBuild. This audit starts no GPU run or new campaign. The current lead owns assignment, review, and admission. Leave publication, closure, and workflow transitions to the TrustLadder decision owner. Rob has no physical action to take.
