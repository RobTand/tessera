# Output-channel Fisher row weight on Qwen3-0.6B (tessera#2909)

**What this is.** A small-model screen of `row_weight` (`hout_diag`) against
`row_weight=None` at matched bytes. It is **not a serve**. The KL is
measured in Hugging Face Transformers with each encoded Linear replaced by the
weight that the stock reader (`unit_codec.read_unit_artifact`) decodes from the
written blob. No vLLM serve, no Tessera kernel and no GB10 were used. The
promotion gate of tessera#2909 (served KL on Qwen4-35B-A3B) is **not measured**.

## Setup

- **Host:** Apple M5 Pro, 64 GiB, under `~/tessera-mac/t2909/`. CPU encode
  (12 workers, 1 thread each), MPS fp32 for calibration and evaluation.
- **Code:** encoder `src/` and driver equal commit `67b7f18d9` on
  `exl3v2/t2909-hout-diag-row-weight` (the code after the Codex R1 fixes).
  Driver `experiments/hout_diag_ab.py`, sha256 `2933f453...962a` at measurement time. Every
  encode task file binds its `setup` (model and calibration sha256, encoder source seal, rung)
  and `units`; evaluation binds the held-out `population` digest into `report.json`, and
  `paired` refuses to pair arms that differ in either.
- **Model:** Qwen3-0.6B, BF16 safetensors (sha256 `f47f7117...874b`).
  Teacher: the same weights in fp32.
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

| Rung (recipe) | Linears | bpp | KL none | KL hout | ratio | dKL +- stderr | hout better | top-1 none -> hout |
|---|---|---|---|---|---|---|---|---|
| E2M1x2@448 (window, LUT) | all 196 | 2.0146 | 1.32041 | 1.04750 | 0.793 | -0.2729 +- 0.0311 | 63/64 | 0.4810 -> 0.5343 |
| E4M3@1152 (window L14, CHANNEL) | 49 (layers 0, 4, ..., 24) | 4.5708 | 0.01153 | 0.01004 | 0.871 | -0.0015 +- 0.0002 | 58/64 | 0.9446 -> 0.9477 |

At both rungs, unit by unit, the two arms write the same priced plane bytes
(`matched_plane_bytes`) **and** the same serialised blob length
(`matched_blob_bytes`): 110,903,296 plane / 111,329,946 blob bytes at
E2M1x2@448, 62,906,368 / 63,012,411 at E4M3@1152. The blobs differ
(`blobs_differ`). Every blob passed the exporter's round-trip verify and was
decoded by the stock reader. The CHANNEL control does not regress.

The per-sequence numbers, setups and population digests are in
`2026-12-10-hout-diag-row-weight-qwen3-0.6b.json`.

## Earlier screen (history)

Before the Codex R1 fixes, an encoder at `279bae774` ran five rungs. Its
`src/` differs from `58f6a3713` only in a mixed-batch `_channel_globals` line
that no batch here reached, the cached-identity binding, a `for_unit` copy and
docstrings. It ran on the same calibration and
population, with a driver that recorded plane bytes only. KL ratios hout/none:
0.789 at E2M1x2@448 (2.01 bpp), 0.900 at E2M1@512 (TCQ, 2.75 bpp), 0.843 at
E2M1x2@640 (2.76 bpp), 0.931 at E2M1x2@832 (3.51 bpp) and 0.870 at the
E4M3@1152 control. Codex R1 checked those numbers. The R1 fixes change the
weighted encoder (float64 peak normalisation, exact weighted median, writable
binade), so only the two rungs above were re-run. The unweighted arm is
unchanged: its E2M1x2@448 and E4M3@1152 KL equal the earlier values to every
digit shown.

## What this does not show

- No served KL. No vLLM, no Tessera serving kernel, no GB10.
- One small dense model. Qwen4-35B-A3B (the issue's gate) and its routed
  experts are not measured.
- One calibration population and one Monte Carlo draw of the Fisher labels.
  No second seed.
- At the final encoder, two rungs: the TCQ body and the 2.75-3.5 bpp range
  were measured only by the earlier encoder. The E4M3 control covers 7 of 28
  layers, because the window L=14 CPU encode is about 4x the cost of the
  E2M1x2 window.
- No attempt to damp or otherwise tune `hout_diag`. The raw estimate was used.
