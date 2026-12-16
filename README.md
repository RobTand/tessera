# Tessera

**Compress the weights. Keep the GPU's native math.**

Tessera is a trellis-coded weight format, encoder, exact-byte accountant, Rust wire engine, multi-architecture kernel suite, and out-of-tree vLLM serving plugin. It decouples **storage precision** from **compute precision**: weights are stored as compact trellis bit streams on a fine-grained `q256` fractional rate grid and decoded on-the-fly directly into the GPU's native matrix-multiply formats — **NVFP4, FP8, and BF16**.

The encoder runs the search once (Viterbi + Hessian-aware LDLQ error feedback + in-representation scale refitting); serving keeps the packed wire resident in GPU memory and decodes inside fused GEMV, GEMM, register-direct, and routed-MoE kernels without materializing full uncompressed weight tiles.

[Wire & Trellis Coding](#wire--trellis-coding) · [Formats & Activations](#formats--activations) · [Hardware Backends](#hardware-backends) · [Serving & vLLM Plugin](#serving--vllm-plugin) · [Measured Results](#measured-results) · [Getting Started](#getting-started) · [Layout](#layout) · [Rust Engines & CI](#rust-engines--ci) · [License](#license)

---

## Wire & Trellis Coding

The self-describing wire schema is **[`prismaquant.tessera.v1`](docs/schema/prismaquant.tessera.v1.md)**. Each encoded unit carries a canonical manifest and typed data planes describing its shape, grid, trellis body, rate schedule, scales, lookup tables, and SHA-256 content digests.

- **Window trellis (FP8 & BF16):** Uses a 14-bit sliding window (`L = 14`, 16,384-entry Gaussian-quantile lookup table snapped directly to legal FP8 E4M3 or raw BF16 codes) with per-row scales. Every state is reconstructible from a short local bit window, enabling parallel tile decoding without walking a full column.
- **Span-2 / window E2M1 trellis (NVFP4):** Encodes pairs of E2M1 nibbles with LUT16 / S6b / CHANNEL block scales, feeding native NVFP4/W4A4 matrix-multiply paths.
- **Exact fractional rates (`q256`):** Root rate `q256 / 256` is realized via a deterministic schedule of integer-bit columns (e.g., `q256 = 1088` is `4.25` body bits/weight: three 4-bit columns per 5-bit column).

For a scalar window stream with `R` bits per position and window width `L`:

```text
state[t] = ((state[t-1] << R) | bits[t]) & ((1 << L) - 1)
code[t]  = table[state[t]]
weight   = grid_value(code[t]) × row_scale × global_scale
```

- **Priced = written = served:** An integer byte accountant prices body bits, tables, scales, alignment, headers, and manifests together so allocators (such as [PrismaQuant](https://github.com/RobTand/prismaquant) PACT v2) budget exact wire and resident device bytes.
- **Fail-closed verification:** Canonical padding, plane extents, rate schedules, digests, and runtime contract compatibility are checked strictly at parse, export, and load.

---

## Formats & Activations

All three wire families share one schema, encoder framework, byte accountant, and serving plugin (current packaged contract: **[`runtime_contract.json`](src/tessera/serving/runtime_contract.json) v89**):

| Wire Family | Stored Construction | Compute Format | Reader Rate Range (`q256`) | Contract v89 Attested Rungs (`q256`) |
|---|---|---|---|---|
| **`TESSERA_E2M1_K2`** | E2M1 pair trellis + LUT16/S6b block scales | NVFP4 (**W4A4**) | `128..1024` (0.5–4.0 bpw body) | `128..1024` (15 rungs, step 64) |
| **`TESSERA_E4M3_K1`** | 14-bit window trellis, E4M3 table, row scales | FP8 (**W8A8**) | `256..2048` (1.0–8.0 bpw body) | `256..2048` (21 rungs, dense & routed) |
| **`TESSERA_BF16_K1`** | 14-bit window trellis, raw BF16 table, FP32 row scales | BF16 (**W16A16**) | `256..4096` (1.0–16.0 bpw body) | `256..3584` (31 rungs) |

### Two-Term (`T=2`) Activation Contracts

Contract v89 publishes four quantized activation operators across two checkpoint `quant_method` identifiers (`tessera` for `T=1` checkpoints and `tessera_activation_v1` when any module uses `T=2`; all members of a fused module share one activation contract):

- **NVFP4 (`TESSERA_E2M1_K2`):** `e2m1_group16_ue4m3_static` (`T=1`) and `e2m1_group16_ue4m3_dynamic_t2` (`T=2`)
- **FP8 (`TESSERA_E4M3_K1`):** `fp8_per_token_dynamic` (`T=1`) and `e4m3_per_row_unfloored_t2` (`T=2`)
- **BF16 (`TESSERA_BF16_K1`):** `bf16_unquantized`

---

## Hardware Backends

Tessera separates **contract-attested serving platforms** (verified with pinned serving images and route censuses in `runtime_contract.json`) from **kernel-measured or experimental backends**:

| Architecture / Platform | Backend & Kernels | Families & Scope | Qualification Status (Contract v89) |
|---|---|---|---|
| **NVIDIA Blackwell (`sm_121` GB10)** | Native CUDA: fused window GEMV, routed MoE fused (`e2m1`/`e4m3`/`bf16`), register-direct FP8 `T=2` *(opt-in research MLA override default-off)* | NVFP4 (T1/T2), FP8 (T1/T2), BF16; dense + routed MoE; eager attested, CUDA-graph screened; TP1 (`TP2` attested for `TESSERA_E4M3_K1`) | **Attested in contract v89** (`90` `sm_121` cells across dense & routed MoE; `sm_120` has `0` cells / unattested) |
| **AMD RDNA4 (`gfx1201`, RX 9070 XT)** | Native ROCm/HIP register-direct (`rdna_regdirect_{a4,e4m3,bf16}`, `rdna_quant`, `rdna_window`) | NVFP4 (T1), FP8 (T1/T2), BF16; dense + routed MoE; eager & HIP-graph screened | **Attested in contract v89** (`16` cells, v82/v83; LFM2.5 full-vocab KL promoted) |
| **AMD RDNA3.5 (`gfx1151`, Strix Halo)** | ROCm/HIP register-direct + WMMA (`bf16` + `e4m3_t2` activation receipts) | BF16 (`gfx1151.wmma.ones_complement.v1`) | Platform declared in contract v89; served cell census pending |
| **NVIDIA Ampere (`sm_86`, RTX 3080)** | CUDA FP16 MMA register-direct (`sm86_regdirect.cu`, R2–R5, zero-fallback `T=2`) | FP8/E4M3 → FP16 MMA dense & routed | Kernel-measured on RTX 3080 (Wave 1–4); not yet contract-attested serving cells |
| **Apple Silicon (`M5 Pro`, Metal 4.1 / MLX)** | MSL 4.1 via `mx.fast.metal_kernel` (`metal_kernels.py`, `metal_ops.py`: GEMV + NAX dense/routed) | NVFP4, FP8, BF16 window wire (zero re-quantization) | **Unattested / experimental** (`#2567`); synthetic kernel & crossover measurements only |

Every serving cell in `runtime_contract.json` records its exact runtime image digest, `evidence.grade` (`route_only` attests dispatch, not arithmetic quality; read both fields), and on non-`sm_121` cells its per-cell `arithmetic_identity` (alongside platform-level `arithmetic_identities`). Native dispatch fails closed — there is no silent full-tile dequantization fallback.

---

## Serving & vLLM Plugin

Tessera registers two out-of-tree vLLM plugins (`vllm.general_plugins`: `tessera` supporting `quant_method: "tessera"` and `"tessera_activation_v1"`; `vllm.endpoint_plugins`: `tessera_endpoint_witness`) requiring zero vLLM core patches.

- **Explicit residency mode:** Operators declare `TESSERA_SERVE_MODE` (`resident` or `streamed`, no implicit default).
- **Model coverage (construction-censused in contract v89):** `Qwen4MoeForConditionalGeneration` (plus `Qwen4ExpMTP` draft census), `Lfm2MoeForCausalLM` (including quantized tied vocabularies), `Glm5NextForConditionalGeneration` (hybrid attention + MoE), and `Qwen3ForCausalLM` — covering dense Linears, routed MoE stacks, quantized untied `ParallelLMHead` / `embed_tokens`, and TP sharding (EP is explicitly refused).
- **Offline residency planner:** Pure-stdlib peak-VRAM planner that checks per-rank capacity before load using the shared `serving_parts` byte accountant:

```bash
PYTHONPATH=src python -m tessera.residency_plan \
  --structure-spec structure.json --plan residency.json
```

See [`src/tessera/residency_plan.py`](src/tessera/residency_plan.py) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the complete schema and native layout rules.

---

## Measured Results

Results belong to a particular model, wire artifact, runtime image, and workload. **Tessera does not claim a universal accuracy, speed, or energy advantage.**

### End-to-End Serving Highlights

- **AMD Radeon RX 9070 XT (`gfx1201`, RDNA4) on `LFM2.5-8B-A1B` (Contract v82/v83, eager prefill / `batch` regime, 4,088 held-out positions, full-vocab FP64 KL vs BF16 teacher; [receipt](docs/measurements/2026-12-04-gfx1201-lfm25-v82-qualification.md)):**

| Arm | Family / Activation | `q256` | KL(T‖S) `gfx1201` | KL(T‖S) vs GB10 teacher | PPL |
|---|---|---:|---:|---:|---:|
| `fp8_t2_r1024` | `TESSERA_E4M3_K1` / `e4m3_per_row_unfloored_t2` | 1024 | **0.1972** | 0.1941 | **49.53** |
| `bf16_r1024` | `TESSERA_BF16_K1` / `bf16_unquantized` | 1024 | **0.2071** | 0.2116 | 51.93 |
| `fp8_t1_r1024` | `TESSERA_E4M3_K1` / `fp8_per_token_dynamic` | 1024 | 0.2326 | 0.2352 | 50.79 |
| `nvfp4_t1_r896` | `TESSERA_E2M1_K2` / `e2m1_group16_ue4m3_static` | 896 | 0.4225 | 0.4191 | 53.43 |

- **NVIDIA GB10 Blackwell (`sm_121`) Qwen4-35B-A3B** — [Contract v89](src/tessera/serving/runtime_contract.json) adds 16 TP1 resident eager cells for image `008bfe7b`. The [census](docs/measurements/census/qwen4-35b-a3b-v89/scope.json) covers BF16, E4M3 T1 and T2, and E2M1 T2. It includes mixed-rung fused modules and untied `ParallelLMHead` serving. Each export used Wire v2 (minor 9) with shared alphabets.
- **NVIDIA GB10 Blackwell (`sm_121`) Qwen4-35B-A3B (`v91` staging RC, frozen v89)** — [Contract v89](src/tessera/serving/runtime_contract.json) also adds 8 TP1 resident eager `route_only` cells for unpatched vLLM image `593d0337` covering the pruned `v91` menu (`TESSERA_BF16_K1` dense + routed MoE and `TESSERA_E4M3_K1` dense T1/T2, including live `E4M3` MX `scale_group_k` 128/256 probes), plus the untied BF16 `ParallelLMHead` serve and updated body/MTP construction entries ([census](docs/measurements/census/qwen4-35b-a3b-v91rc/scope.json)).
- **NVIDIA GB10 Blackwell (`sm_121`) Multi-Term (`T=2`) NVFP4 on `LFM2.5-8B-A1B`:** Native GPU-routed CUDA-graph `T=2` vLLM serve is recorded in [`2026-12-02-nvfp4-wave4-routed-vllm-gb10.md`](docs/measurements/2026-12-02-nvfp4-wave4-routed-vllm-gb10.md) (earlier eager-only baseline in [`2026-12-01-nvfp4-two-term-vllm-serve-gb10.md`](docs/measurements/2026-12-01-nvfp4-two-term-vllm-serve-gb10.md)); in [PrismaQuant](https://github.com/RobTand/prismaquant) Wave 2C (pinned to Contract v75), `T=2` dynamic activations cut uniform NVFP4 KL by **−31.1%** and paired with PACT v2 allocation for **1.22–1.73×** CUDA-graph decode speedup over BF16.
- **Ampere (`sm_86`) & Metal 4.1 (`M5 Pro`) kernel screens:** RTX 3080 register-direct FP16-MMA sweeps ([Wave 4 report](docs/measurements/2026-12-02-sm86-regdirect-wave4-rtx3080.md)) and M5 Pro MSL 4.1 synthetic crossover sweeps ([perf report](docs/measurements/2026-12-07-metal-m5pro-perf.md)) are kernel/synthetic measurements, not served whole-model KL claims.

### Historical Per-Tensor Screens vs EXL3 & Gridbook

Geometric mean output-error ratios across six 2048×4096 GLM-5.3-Flash expert projections (held-out capture rows, Tessera-8 with 12/14-bit window & FP8 activations, scale refit without LDLQ; **below `1.0×` favors Tessera**; historical tensor screens, not whole-model KL):

| Tessera-8 encoded bpw | vs EXL3 (16-bit act) | vs projected EXL3 (8-bit act) | vs projected EXL3 (4-bit act) | vs Gridbook FP8-CB (8-bit act) |
|---:|---:|---:|---:|---:|
| **3.009** (L=12) | **0.973×** | **0.958×** | **0.819×** | — |
| **4.020** (L=14) | **1.005×** | **0.946×** | **0.618×** | **0.751× (−24.9%)** |
| **5.020** (L=14) | 1.179× | **0.964×** | **0.434×** | **0.779× (−22.1%)** |

Per-layer rate allocation across families is gated: multi-rung plans must clear a served comparison against a byte-matched uniform control ([`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)).

---

## Getting Started

This checkout builds **`tessera-quant==1.89.0`** with contract v89. Import it as **`tessera`**.
Install from the checkout to use the encoder and serving plugin together.

```bash
git clone https://github.com/RobTand/tessera.git
cd tessera
pip install -e .            # encoder, readers, byte accountant, and plugin entry point
pip install -e '.[serve]'   # also install vLLM and JIT-build tooling (ninja via [native])
```

Route-specific compiler toolchains (`nvcc` for CUDA, `hipcc`/ROCm for RDNA, MLX on macOS for experimental Metal kernels) are documented in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). To serve an admitted Tessera checkpoint with stock vLLM:

```bash
TESSERA_SERVE_MODE=resident vllm serve /path/to/tessera-checkpoint
```

Exact attested serving container digests and platform-route pairs are pinned in [`src/tessera/serving/runtime_contract.json`](src/tessera/serving/runtime_contract.json).

---

## Layout

The core Python implementation lives under `src/tessera/`:

```text
encode.py               trellis search and scale refitting
compensate.py           Hessian-aware LDLQ error feedback
wire.py                 packed bit streams (backed by tessera-wire-rs)
container.py            serialization, parsing, and SHA-256 integrity checks
footprint.py            exact-byte accounting
decode.py               reference reconstruction and window replay
export.py               encoder recipes and checkpoint export
kernel_window.py        GPU window decoding
kernel_window_gemv.py   compressed matrix-vector multiplication
csrc/                   CUDA encoder/Viterbi/LUT kernel sources
serving/                vLLM plugin, CUDA/HIP serving kernels, and runtime_contract.json
```

Additional backend and planning modules live alongside these under `src/tessera/` (`export_serving`, `residency_plan`, `routed_fused`, `sm86_regdirect`, `rdna_regdirect`, `metal_kernels`, `metal_ops`).

---

## Rust Engines & CI

- **4 standalone Rust crates (`rust/crates/`):**
  - [`tessera-wire-rs`](rust/crates/tessera-wire-rs) — pinned `cdylib` (ABI 3, published in `runtime_contract.json`) accelerating S6b census, BODY pack/unpack, and window replay bit-for-bit ([benchmark](docs/measurements/2026-12-07-tessera-wire-rs-body-window.md))
  - [`tessera-alphabet-rs`](rust/crates/tessera-alphabet-rs) — Stage-C anchor forests, Gaussian sources, Lloyd levels, and grid digests
  - [`tessera-graph-rs`](rust/crates/tessera-graph-rs) & [`tessera-srcdeps-rs`](rust/crates/tessera-srcdeps-rs) — dependency-graph analysis for CI impact selection
- **Bazel + BuildBuddy & Mergify:** Hosted CI runs per-file Bazel targets on BuildBuddy across two lanes — `//tests:test_x` (CPU torch) and `//tests:test_x.bytes` (zero-torch parser/byte-layer boundary) — scoped by AST graph-impact selection ([`docs/bazel.md`](docs/bazel.md), [`docs/ci_gate.md`](docs/ci_gate.md)) and merged via a **Mergify** batch queue ([`docs/merge_queue.md`](docs/merge_queue.md)). GPU serving and hardware coverage are tracked per commit and device in [`docs/status/suite-populations.md`](docs/status/suite-populations.md).

---

## Further Reading

- [Architecture](docs/ARCHITECTURE.md): recipes, byte accounting, export, serving contracts, and promotion gates
- [Wire specification](docs/schema/prismaquant.tessera.v1.md): container layout, plane rules, and decoding
- [One-format design](docs/tessera-one-format.md) · [Serving & MoE contract](docs/tessera-serving-and-moe-contract.md)
- [Measurement records](docs/measurements): workloads, controls, receipts, and limitations
- [Suite population ledger](docs/status/suite-populations.md) · [Working rules](AGENTS.md)

**License:** [MIT with Attribution Addendum](LICENSE).

## License

Use, modify and redistribute Tessera for any purpose, commercial included.
Models you encode or serve with it are yours: license them however you like
and host them anywhere. The one condition is credit. A model or service you
publish that was made or served with Tessera must say, in its model card or
README:

> Made with Tessera by Robert Tand - https://github.com/RobTand/tessera

The terms are the MIT License with the Attribution Addendum in
[LICENSE](LICENSE) (`LicenseRef-Tessera-Attribution-1.0`). With the addendum,
the license is not plain MIT. Commits made before the addendum remain under
plain MIT.
