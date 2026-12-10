# Routing-weighted per-expert Hessians: synthetic A/B screen (tessera#2910)

Code: `c76c54f8a16ff0e6fbf32c1f4c29133a591eae53` on `exl3v2/t2910-moe-routed-hessians` (base `e9e959e00`).
Host: M5 Pro, CPU, torch 2.15.0, 4 threads (`~/tessera-mac/t2910/final`, from `git archive` of that commit).
Command: `python -m tessera.moe_hessian_ab --layers 2 --routing {specialized,uniform,isotropic}`; defaults: 8 experts, width 256, inter 64, top-2, 4096 calibration and 4096 held-out tokens, `eps = 0.01`, E2M1 arity-1 grid, LDLQ block 32, `DEFAULT_LDLQ_SIGMA`, `scale_refit = 4`, rungs q256 320 / 448 / 512 (2.02 / 2.52 / 2.76 bpp).

This is a **synthetic screen**. It is not Qwen4, not a real MoE, and not served KL against a BF16 teacher. `kl` is a logit-KL proxy through a fixed random readout. Down projections are not quantized. Scores use held-out tokens. Both arms spend identical bytes per rung (the run refuses otherwise).

B / A (ratio of arm B to arm A; below 1 favours routing-weighted `H_e`), range over 2 layers x 3 rungs:

| routing | gate/up output error | layer output error | KL proxy |
|---|---|---|---|
| specialized (experts own distinct input subspaces) | 0.376 - 0.409 | 0.364 - 0.418 | 0.363 - 0.412 |
| uniform (every expert weighs every token equally; `H_routed = H_shared`) | 1.000 | 1.000 | 1.000 (arms bit-identical) |
| isotropic (isotropic tokens, routing independent of them) | 1.018 - 1.022 | 1.006 - 1.026 | 1.005 - 1.030 |

The isotropic row is a **cost**, not a tie: with no specialization to find, each `H_routed_e` is estimated from about a quarter of the tokens and is noisier than `H_shared`; `eps = 0.01` does not repair that. Real MoEs sit between the specialized and isotropic rows, which is why the issue's served-KL gate on real layers still decides.

Streaming (specialized layer 0, arm B): one pass, 8 experts, 6,029,312 accounted accumulator bytes; with `--budget-bytes 2883584` it ran 4 passes of 2 experts at exactly 2,883,584 bytes and every score was identical to the unchunked run. Per-batch float64 copies peaked at 3.3 MB (set by the batch size). In-process write-mode `open` / `os.open` / `torch.save` attempts during every stream: 0. `getrusage` `ru_oublock` delta: 0 (macOS; indicative only). Peak RSS of the process: 296 - 499 MB (includes the encoder and the scoring).
