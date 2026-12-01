# Fused two-term E4M3 quantization on GB10

At one gate/up input row, fused preparation took 6.15 µs warm. Eager two-term took 57.35 µs and native single-term took 6.16 µs.
Fusion removed 51.20 µs (89.3%) from eager preparation. The two-term output matched the PyTorch reference byte for byte.

## Preparation

Each cell lists **native single-term / eager two-term / fused two-term**.
All three produce a zero sentinel row. Only the activation planes include the sentinel.
Input rows count activations. A down projection at top-k 8 has eight activation rows per token.

| K | Input rows | Warm µs | Cold µs | Warm board W |
| --- | --- | --- | --- | --- |
| 4096 | 1 | 6.16 / 57.35 / 6.15 | 9.02 / 71.79 / 7.02 | 12.81 / 13.31 / 14.01 |
| 4096 | 2 | 6.16 / 59.40 / 6.48 | 9.02 / 74.54 / 8.99 | 13.19 / 13.72 / 13.35 |
| 4096 | 4 | 6.16 / 61.44 / 6.15 | 8.75 / 76.19 / 7.30 | 13.30 / 13.83 / 13.36 |
| 4096 | 8 | 6.16 / 63.52 / 6.61 | 8.86 / 78.82 / 9.09 | 13.66 / 14.29 / 13.99 |
| 4096 | 16 | 6.16 / 71.67 / 6.78 | 9.12 / 86.37 / 9.15 | 14.70 / 15.09 / 15.21 |
| 4096 | 64 | 7.18 / 81.92 / 8.17 | 11.41 / 97.09 / 11.28 | 20.77 / 21.86 / 23.02 |
| 4096 | 256 | 10.25 / 236.90 / 12.29 | 19.46 / 221.84 / 17.86 | 36.93 / 27.96 / 42.56 |
| 1024 | 1 | 6.15 / 55.33 / 4.12 | 8.78 / 71.74 / 7.10 | 13.38 / 13.40 / 13.16 |
| 1024 | 2 | 6.16 / 57.72 / 4.21 | 9.28 / 74.91 / 7.15 | 13.12 / 13.64 / 13.26 |
| 1024 | 4 | 6.16 / 58.41 / 4.18 | 9.09 / 75.07 / 7.15 | 13.45 / 13.81 / 13.57 |
| 1024 | 8 | 6.16 / 59.40 / 5.14 | 8.90 / 75.20 / 6.99 | 13.89 / 14.36 / 14.31 |
| 1024 | 16 | 6.16 / 61.03 / 4.52 | 8.90 / 76.78 / 7.25 | 14.41 / 14.84 / 15.11 |
| 1024 | 64 | 6.16 / 61.48 / 5.70 | 9.50 / 78.67 / 7.34 | 16.83 / 17.23 / 18.60 |
| 1024 | 256 | 7.08 / 77.17 / 6.15 | 11.68 / 93.47 / 9.18 | 24.46 / 24.60 / 31.69 |

## One-token routed projection

Each combined graph executed preparation and the register-direct kernel on balanced top-k 8 routes with synthetic R896 weights.
The comparison used the same BF16 inputs, routes, weights and kernel geometry in all three arms.
The fused and eager combined graphs produced identical BF16 output on both projections.

| Projection | Warm µs | Cold µs | Warm board W | Tokens/J |
| --- | --- | --- | --- | --- |
| Gate/up | 167.92 / 232.77 / 166.38 | 184.91 / 247.02 / 184.21 | 45.90 / 37.38 / 46.46 | 129.7 / 114.9 / 129.4 |
| Down | 71.82 / 126.73 / 71.77 | 105.84 / 173.17 / 106.88 | 51.85 / 37.14 / 52.90 | 268.6 / 212.4 / 263.4 |

The additive projection sums the separately measured warm prepare and kernel times.
Native uses the single-term kernel. Fused uses the same two-term kernel as eager.
Each delta uses native as its baseline. The combined graphs measure the actual cost at this operator boundary.

| Projection | Native sum µs | Fused sum µs | Projected Δ µs | Projected Δ | Measured Δ µs | Measured Δ |
| --- | --- | --- | --- | --- | --- | --- |
| Gate/up | 169.044 | 168.922 | -0.122 | -0.07% | -1.539 | -0.92% |
| Down | 73.766 | 73.837 | +0.072 | +0.10% | -0.055 | -0.08% |

The native gate/up times differed by 1.29 µs between orders. The fused mean was 1.54 µs lower.
Neither order showed added gate/up overhead at this boundary.

## Method

The exclusive Flux job used sparklina, one NVIDIA GB10, PyTorch 2.13.0+cu130 and the pinned IMG-N container.
Each cell ran in forward and reverse arm order. The tables show the mean of those two statistics.
Each cold-L2 CUDA-event sample followed an untimed 256 MiB read. Each pass used the median of 15 samples. Compilation and graph capture preceded timing.
Warm time is the median batch mean over 64 replays per batch. Each arm warmed up for 1.1 seconds or more.
NVML sampled board power for at least 1.2 seconds per window, with 23 to 25 samples per window.
Tokens/J is the mean of each order's reciprocal warm energy per token. The measurements cover activation preparation and individual projections.

## Implementation and checks

The standalone CUDA entry point returns two E4M3 planes and their per-row FP32 scales.
`quantize_e4m3_two_term_packed(x, pad_zero_row=True)` returns codes of shape `[2, rows + 1, K]` and scales of shape `[2, rows]`.
No dispatcher calls this entry point yet. `prepare_input` still runs the eager path for two-term activations.
The fused entry point refuses non-contiguous inputs and inputs with zero rows. The eager path accepts both.
One block handles each input row. An extra block writes the zero sentinel into both planes.
The timed revision cached rows through 8192 columns. The revised kernel caches as many FP32 columns as fit beside the reduction in 48 KiB.
It reads each cached input once and reuses its shared memory for the residual. Wider rows reread input.
The aligned cached kernels emit 128-bit input loads. Their stores pack eight BF16/FP16-derived codes or four FP32-derived codes per instruction. Odd widths and misaligned views use the scalar path.
Both terms use correctly rounded division by the FP32 scale. Separate FP32 multiply and subtract preserve the reference residual.
A zero scale preserves the reference's signed-zero bytes. Nonfinite rows trigger a device assertion.

The timed implementation is `d3ec4dd9a21d379a9ee26704e067a8cb9c985f4a`. The reference is `c486e994`.
The receipt root is `/mnt/shared/flux-jobs/tessera-fused-quant-hQNqPmtT`.
The container digest is `sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a`.

| Check | Result and receipt |
| --- | --- |
| Strict CUDA and benchmark | Flux `f5qSAJnwj7V`, exit 0. Two worksteal workers. 163 passed, 154 allocated on device, 0 skips, 0 uncollected modules. See `final/surface.json` and `final/bench.json`. |
| Benchmark SHA-256 | `a31ddd1f84541f58dd85e1f098db9b583baa4713b1bfd7f8da1396145814b1d2` |
| BuildBuddy amd64 | Flux `f5qSb4WYDfm`, exit 0. CPU torch passed six validation tests. It skipped 157 with reason `requires an NVIDIA CUDA device`. No modules went uncollected. [Bazel invocation](https://app.buildbuddy.io/invocation/5683ed83-925f-4c65-8014-5e5c2beb5d9a) |
| BuildBuddy bytes | Same invocation. No torch, no collected cases, zero skips. The runner lists `test_graph_attest_d30_memory_guard.py` and `test_two_term_fp8_cuda.py` as uncollected. |
| CUDA graph and machine code | Flux `f5qSm8dfFXm`, exit 0. The padded 1 × 4096 BF16 graph had one kernel node, two blocks and 256 threads per block. See `graph/prepare.dot` and `graph/quant.sass`. |
| Generated BUILD files | Flux `f5qRP92tpg7` generated and verified the BUILD files. The final `--check` exited 0 in `f5qUPSXwTLT`. |
| Before implementation | Flux `f5qP9dmbXAo`, exit 1. `ModuleNotFoundError: No module named 'tessera.two_term_fp8_cuda'`. The three isolated nonfinite cases reported `AssertionError: Traceback (most recent call last):` at test line 106. |
| Before negative-view fix | Flux `f5qRks6SQej`, exit 1. All three widths failed the byte comparison at `test_two_term_fp8_cuda.py:40` with `AssertionError: assert False`. |

The original parity matrix crossed row counts 1, 2, 4, 8, 16, 64 and 256 with widths 16, 127, 128, 1024, 4096, 8192 and 12448.
Every shape ran with BF16, FP16 and FP32 input and both padding modes.
It also covered exact E4M3 values, subnormals, signed zero, negative-only rows, rounding ties, misaligned input and lazy negative views.
The revised matrix adds width 12449 to exercise the uncached scalar kernel for each dtype.
The graph replay test changed the input twice, compared all output bytes and checked the cumulative PyTorch allocation counter on each replay.
Served KL and end-to-end token throughput remain unmeasured.
