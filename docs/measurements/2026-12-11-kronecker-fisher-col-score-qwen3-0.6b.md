# 2D Kronecker-Fisher column importance score on Qwen3-0.6B (tessera#2948)

**What this is.** A matched-byte screen on Qwen3-0.6B comparing the 2D
Kronecker-Fisher column score (`H[j, j] * sum_i (hout_diag[i] / max(hout_diag))
* W_eff[i, j]^2`, tessera#2948) against the prior post-LDL diagonal score
(`D_b[j] * ||W_eff[:, j]||^2`, tessera#2727) for fractional-rate column
placement (`importance_rate_schedule`), with output-channel Fisher row weighting
(`hout_diag`, tessera#2909) **enabled in both arms**. It is **not a serve**.
KL is measured in Hugging Face Transformers with each encoded Linear replaced
by the weight that `unit_codec.read_unit_artifact` decodes from the written
blob. No vLLM serve, no Tessera serving kernel and no GB10 were used. Served
KL on Qwen4-35B-A3B is **not measured** here.

## Setup

- **Host:** `celestia` (AMD Radeon RX 9070 XT, `gfx1201`, ROCm `torch 2.12.1+rocm7.1`).
- **Code:**
  - Baseline arm (`ldl`): post-LDL `D_b[j] * ||W_eff[:, j]||^2` from `origin/master`
    (`980c6d76b`, tessera#2727), with `hout_diag` active in both arms.
  - Candidate arm (`hdiag_hout`): tessera#2948 (`encoder_fixture_id`
    `7622aa65cccf8745049772fe45e5ccb849fa5e6d90f8ed07b5bd8ec37e4b96ec`).
    - `E2M1x2@448` ran on encoder source `073a5a9f8` (source digest
      `fedac1e3...d8b7`); an explicit parity check verified **196/196 bit-exact**
      rate-schedule agreement between `073a5a9f8` and final audited `9ec261ed2`
      on the exact Qwen3-0.6B weights and calibration tensors.
    - `E4M3@832` ran directly on final audited `9ec261ed2` (source digest
      `58d0ecab...8bd`).
- **Model:** Qwen3-0.6B, BF16 safetensors (sha256 `f47f7117...874b`). Teacher:
  the same weights in FP32.
- **Calibration:** `wikitext-2-raw-v1` train (text sha256 `fc1dd287...0ee3`),
  64 sequences of 512 tokens (32,768 tokens, `fit_ids_sha256` `74353af5...8508`,
  saved `calibration.pt` sha256 `965d3fa0...85da`). `H = E[x x^T]` and true
  Monte Carlo Fisher `hout_diag = E[(d log p(y|x) / d out_r)^2]` per Linear
  (one teacher-sampled label per token).
- **Recipe:** `encode_linears` with `wire_recipe` (`trellis_weighting="scale"`,
  LDLQ `ldlq_sigma=1.0`, block 32, `verify=True`, `ActivationSource(hout_diags=...)`).
  The two arms differ **only** in the column importance score used to construct
  the `STORED` fractional-rate schedule.
- **Evaluation:** `wikitext-2-raw-v1` test (held out, text sha256 `bbf94c53...574a`),
  32 sequences of 512 tokens (16,384 positions, `ids_sha256` `63e3c8f1...d864`).
  KL(teacher || student) per token, averaged per sequence; paired delta and
  stderr computed across the 32 held-out sequences.

## Result

| Rung (recipe) | Linears | Plane / Blob bytes | KL `ldl` | KL `hdiag_hout` | Ratio | dKL +- stderr | Better seqs | Top-1 `ldl` -> `hdiag_hout` |
|---|---|---|---|---|---|---|---|---|
| `E2M1x2@448` (`wire`, L=12, `LUT`) | all 196 (layers 0..27) | `110,903,296` / `111,331,318` | `1.03265` | `0.96055` | `0.9302` (`-6.98%`) | `-0.0721 +- 0.0618` | `30/32` | `53.85%` -> `56.89%` (`+3.05%`) |
| `E4M3@832` (`wire`, L=14, `CHANNEL`) | 49 (layers 0, 4, ..., 24) | `45,703,168` / `45,809,491` | `0.04487` | `0.04109` | `0.9157` (`-8.43%`) | `-0.0038 +- 0.0008` | `27/32` | `88.58%` -> `89.48%` (`+0.90%`) |

- **Exact byte parity:** At both rungs, unit by unit, `matched_plane_bytes=true`
  and `matched_blob_bytes=true` (`0 B` delta in both priced plane bytes and
  serialized wire blob bytes), while `blobs_differ=true` and every encoded unit
  changed its `STORED` column rate schedule (`196/196` at `E2M1x2@448`, `49/49`
  at `E4M3@832`).
- **Encode wall time (`celestia`):** `1654.7s` (`ldl`) vs `1635.5s` (`hdiag_hout`)
  at `E2M1x2@448`, and `999.6s` vs `991.2s` at `E4M3@832` (removing the
  redundant post-LDL Cholesky pass in `compensate.py` does not add overhead).
- **Per-sequence data and digests:** recorded in
  `2026-12-11-kronecker-fisher-col-score-qwen3-0.6b.json`.

## What this does not show

- No served KL: no vLLM, no Tessera serving kernel, and no GB10 hardware were
  used.
- One small dense model (`Qwen3-0.6B`); `Qwen4-35B-A3B` and routed MoE experts
  are not measured here.
- One calibration draw (`wikitext-2-raw-v1` train, 32,768 tokens, one Monte
  Carlo Fisher draw) and one 32-sequence held-out eval split.
- The `E4M3@832` `CHANNEL` control covers 7 of 28 layers (`49` Linears); the
  remaining 21 layers stay unquantized BF16 in both arms.
- Unweighted `hdiag` (`hout_diag=None`) vs unweighted `ldl` was not run in this
  gate because `hout_diag` is active on the target Qwen4-35B production path;
  when `row_weight` is `None` or constant, the score reduces identically to
  `H[j, j] * ||W_eff[:, j]||^2`.
