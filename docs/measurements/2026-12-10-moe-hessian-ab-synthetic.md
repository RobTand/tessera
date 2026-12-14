# Routing-weighted per-expert Hessians: synthetic A/B screen (tessera#2910)

Code: `5f25ce83da2eba72301b67321a2ecfd31546b453` on `exl3v2/t2910-moe-routed-hessians` (base `e9e959e00`).
Host: M5 Pro, CPU, torch 2.15.0, 4 threads (`~/tessera-mac/t2910/final3`, from `git archive` of that commit; its rungs equal the `f101555dd` run, an earlier SHA of the same code before the R1 fixes and the history squash).
Command: `python -m tessera.moe_hessian_ab --layers 2 --routing {specialized,uniform,isotropic} --out out/<routing>.json` (and `--layers 1 --routing specialized --budget-bytes 2883584 --out out/budget.json`); defaults: 8 experts, width 256, inter 64, top-2, 4096 calibration and 4096 held-out tokens, `eps = 0.01`, E2M1 arity-1 grid, LDLQ block 32, `DEFAULT_LDLQ_SIGMA`, `scale_refit = 4`, rungs q256 320 / 448 / 512 (2.02 / 2.52 / 2.76 bpp).

This is a **synthetic screen**. It is not Qwen4, not a real MoE, and not served KL against a BF16 teacher. `kl` is a logit-KL proxy through a fixed random readout. Down projections are not quantized. Scores use held-out tokens. Both arms spend identical bytes per rung (the run refuses otherwise).

B / A (ratio of arm B to arm A; below 1 favours routing-weighted `H_e`), range over 2 layers x 3 rungs:

| routing | gate/up output error | layer output error | KL proxy |
|---|---|---|---|
| specialized (experts own distinct input subspaces) | 0.376 - 0.409 | 0.364 - 0.418 | 0.363 - 0.412 |
| uniform (every expert weighs every token equally; `H_routed = H_shared`) | 1.000 | 1.000 | 1.000 |
| isotropic (isotropic tokens, routing independent of them) | 1.018 - 1.022 | 1.006 - 1.026 | 1.005 - 1.030 |

The isotropic row is a **cost**, not a tie: with no specialization to find, each `H_routed_e` is estimated from about a quarter of the tokens and is noisier than `H_shared`; `eps = 0.01` does not repair that. Real MoEs sit between the specialized and isotropic rows, which is why the issue's served-KL gate on real layers still decides.

Uniform routing: every score and byte count of arm A equals arm B's exactly on all 6 rows (E = 8; `p = 1/E` is exact in binary at E = 4 and 8, so `H_routed = H_shared` to the bit).

Streaming (specialized layer 0, arm B): one pass, 8 experts, 6,029,312 accounted accumulator bytes; with `--budget-bytes 2883584` it ran 4 passes of 2 experts at exactly 2,883,584 bytes and every score was identical to the unchunked run. Per-batch float64 copies peaked at 3.3 MB (set by the batch size). In-process write-mode `open` / `os.open` / `torch.save` attempts: 0 in all 14 arm runs; each guard window covers the stream and the per-expert encode. `getrusage` `ru_oublock` delta: 0 in all 7 layer runs (macOS; indicative only). `ru_maxrss` is the process high-water mark in bytes (it includes the encoder and the scoring), read after each layer: specialized 510,771,200 and 510,771,200; uniform 503,054,336 and 503,054,336; isotropic 404,373,504 and 404,373,504; budget 505,528,320.

Limits. The specialized layer gives each expert a rank-24 subspace of width 256, near-disjoint from the others, so its 0.36 - 0.42 is a best case, not an estimate for a real model. No real MoE was run: `~/tessera-mac/models` holds Qwen3-0.6B (dense), and `~/tessera-mac/checkpoints/lfm25` holds exported Tessera directories and a `teacher_bf16_gfx1201` directory; this tree has no loader that captures a real model's routing. Qwen4 needs that loader and a device argument for the encoder (the harness encodes on the CPU). The byte figures are a ledger of this module's own tensors, not an allocator reading.

## 2026-12-13 correction and receipt changes (tessera#2917)

The code at `5f25ce83d` sampled `ru_maxrss` after encoding and **before** scoring either arm.
The earlier description of that sample was incorrect. The values above remain the original measurements.
New reports call that sample `ru_maxrss_after_encode` and sample `ru_maxrss` after the last held-out score.
Both values are process high-water marks in platform units (bytes on macOS, KiB on Linux).
The `ru_oublock_delta` interval still covers encoding.

The KL proxy multiplies the reference and arm logits by the same `temperature = target_std / ref_logit_std` before softmax.
`kl_scale` records all three values for each layer. The target standard deviation is 2.0.
The reference uses every held-out logit across tokens and vocabulary entries.
The new code combines float64 batch means and sums of squared deviations with Chan's formula.
It divides by the total element count minus one before taking the square root.
This gives the sample standard deviation without storing logits from all batches.

Each arm records `calibration_sha256`. The scale pass and every score share one `heldout_sha256`.
The hashes cover each ordered batch's input and routing tensor types, shapes and logical values.
The screen scores decoded payloads and compares `unit_bytes` by expert index and projection at each rung.
An arm A error of zero gives a null B/A ratio. The verdict compares the finite errors directly.
