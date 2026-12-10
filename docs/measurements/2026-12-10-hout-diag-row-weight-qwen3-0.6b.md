# Output-channel Fisher row weight on Qwen3-0.6B (tessera#2909)

**What this is.** A small-model screen of `row_weight` (`hout_diag`) against
`row_weight=None` at matched bytes. It is **not a serve**. The KL is
measured in Hugging Face Transformers with each decoder Linear replaced by the
weight that the stock reader (`unit_codec.read_unit_artifact`) decodes from the
written blob. No vLLM serve, no Tessera kernel and no GB10 were used. The
promotion gate of tessera#2909 (served KL on Qwen4-35B-A3B) is **not measured**.

## Setup

- **Host:** Apple M5 Pro, 64 GiB, under `~/tessera-mac/t2909/`. CPU encode
  (12 workers, 1 thread each), MPS fp32 for calibration and evaluation.
- **Code:** encoder tree `279bae774`. Its `src/` differs from `ebdb81ec4` in
  one line only: the `None` entry of a mixed weighted/unweighted
  `_channel_globals` batch. Every batch here is all weighted or all
  unweighted, so that line never runs. Driver: `experiments/hout_diag_ab.py`.
- **Model:** Qwen3-0.6B, BF16 safetensors. Teacher: the same weights in fp32.
- **Calibration:** wikitext-2-raw-v1 train, 128 sequences of 512 tokens
  (65,536 tokens). `H = E[x x^T]` per Linear. `hout_diag = E[(d log p(y|x) /
  d out_r)^2]` per Linear, with `y` drawn from the teacher's own predictive
  distribution (the true Fisher, one Monte Carlo label per token).
- **Recipe:** `encode_linears` with the exporter defaults: `wire_recipe` for
  the rung, `trellis_weighting="scale"`, LDLQ (`ldlq_sigma=1.0`, block 32) and
  the per-plane refit objective from `ActivationSource`. The two arms differ
  only in `ActivationSource(hout_diags=...)`.
- **Evaluation:** wikitext-2-raw-v1 test (held out), 64 sequences of 512
  tokens. KL(teacher || student) per token, averaged per sequence. The paired
  difference is per sequence. Stderr is the standard error of that mean.

## Result

All 196 decoder Linears at the four low rungs. Layers 0, 4, 8, 12, 16, 20, 24
(49 Linears) at the E4M3 control.

| Rung (recipe) | bpp | KL none | KL hout | ratio | dKL +- stderr | hout better | top-1 none -> hout |
|---|---|---|---|---|---|---|---|
| E2M1x2@448 (window, LUT) | 2.0146 | 1.32041 | 1.04120 | 0.789 | -0.2792 +- 0.0316 | 64/64 | 0.4810 -> 0.5361 |
| E2M1@512 (TCQ, LUT) | 2.7501 | 0.52144 | 0.46930 | 0.900 | -0.0521 +- 0.0042 | 58/64 | 0.6573 -> 0.6723 |
| E2M1x2@640 (window, LUT) | 2.7646 | 0.45679 | 0.38487 | 0.843 | -0.0719 +- 0.0042 | 62/64 | 0.6768 -> 0.7050 |
| E2M1x2@832 (window, LUT) | 3.5146 | 0.15786 | 0.14697 | 0.931 | -0.0109 +- 0.0018 | 53/64 | 0.8016 -> 0.8100 |
| E4M3@1152 (window L14, CHANNEL), 7 layers | 4.5708 | 0.01153 | 0.01003 | 0.870 | -0.0015 +- 0.0002 | 57/64 | 0.9446 -> 0.9474 |

At every rung the two arms write the same number of bytes in every unit
(`matched_bytes`), and the blobs differ (`blobs_differ`). Every blob passed the
exporter's round-trip verify and was decoded by the stock reader. The gain is
largest at the lowest rate and smaller at higher rates. The E4M3 control does
not regress.

The per-sequence numbers are in
`2026-12-10-hout-diag-row-weight-qwen3-0.6b.json`. That file is the `eval`
stage of the committed driver (sha256 `a5dd558f...c67f`), re-run over the
encodes that the pipeline wrote. It printed the same KL, top-1 and paired
values as the first evaluation, to every digit shown.

## What this does not show

- No served KL. No vLLM, no Tessera serving kernel, no GB10.
- One small dense model. Qwen4-35B-A3B (the issue's gate) and its routed
  experts are not measured.
- One calibration population and one Monte Carlo draw of the Fisher labels.
  No second seed.
- The E4M3 control covers 7 of 28 layers, because the window L=14 CPU encode
  is about 4x the cost of the E2M1x2 window.
- No attempt to damp or otherwise tune `hout_diag`. The raw estimate was used.
