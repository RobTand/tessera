# NVFP4 activation residuals on GB10

One term gave 11.038% total projection error across nine GLM-5.3-Flash expert weights.
Two terms gave 7.676%. W4A16 gave 7.642%.
With four routes per expert, the second term reduced activation-only error from 7.988% to 0.766%.
This screen measures BF16 projection outputs. Model-level KL and end-to-end serving throughput remain unmeasured.

## Accuracy

The weights came from expert zero in layers 5, 20 and 42 of `/mnt/shared/models/GLM-5.3-Flash-BF16`.
Each layer supplied the last 256 of 8,192 captured BF16 expert-module inputs, rows 7936 through 8191.
The capture records the module input and omits router assignments. All 256 rows went through expert zero for this comparison.
The down input came from that expert's BF16 gate and up projections with the model's clipped SwiGLU.
The accuracy run used the full unsharded weights.

vLLM encoded each weight matrix once at its tensor-wide FP32 global scale.
Every activation arm used those E2M1 bytes and group-16 UE4M3 scales.
The stock W4A4 control used vLLM's unswizzled quantizer and the routed geometry benchmark's static multiplier of 896.
T1 through T4 used a separate multiplier for each row and term. The GEMM processed four captured rows per call.
The FP8 control used one dynamic E4M3 scale per row.
The BF16 and FP8 activation controls used FP64 dot products against the decoded weight and rounded the output to BF16.

The first error compares each BF16 output with the checkpoint's BF16 matrix product.
The second compares it with the W4A16 output. Each percentage is the Frobenius norm of the difference divided by the reference norm.
The pooled result sums squared norms across all projections before taking their ratio and square root.

| Activation | Total error (%) | Activation-only error (%) |
| --- | --- | --- |
| Static W4A4 | 11.1148 | 8.0940 |
| T1 | 11.0375 | 7.9883 |
| T2 | 7.6762 | 0.7663 |
| T3 | 7.6425 | 0.1534 |
| T4 | 7.6423 | 0.0463 |
| W4A8 | 7.9540 | 2.2374 |
| W4A16 | 7.6423 | 0.0000 |

Each cell below gives total error / activation-only error in percent.

| Layer | Projection | Static W4A4 | T1 | T2 | T3 | T4 | W4A8 | W4A16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | gate_proj | 12.820 / 9.194 | 12.824 / 9.197 | 8.951 / 0.872 | 8.913 / 0.167 | 8.913 / 0.050 | 9.269 / 2.567 | 8.913 / 0.000 |
| 5 | up_proj | 13.179 / 9.466 | 13.182 / 9.464 | 9.225 / 0.892 | 9.184 / 0.168 | 9.184 / 0.051 | 9.553 / 2.642 | 9.184 / 0.000 |
| 5 | down_proj | 12.873 / 9.053 | 12.852 / 9.026 | 9.189 / 0.862 | 9.154 / 0.167 | 9.153 / 0.050 | 9.503 / 2.575 | 9.153 / 0.000 |
| 20 | gate_proj | 12.185 / 8.753 | 12.204 / 8.777 | 8.534 / 0.834 | 8.497 / 0.162 | 8.496 / 0.049 | 8.839 / 2.456 | 8.496 / 0.000 |
| 20 | up_proj | 12.836 / 9.194 | 12.863 / 9.234 | 9.017 / 0.873 | 8.978 / 0.166 | 8.978 / 0.050 | 9.333 / 2.576 | 8.978 / 0.000 |
| 20 | down_proj | 12.844 / 9.006 | 12.836 / 8.996 | 9.203 / 0.859 | 9.167 / 0.167 | 9.167 / 0.049 | 9.516 / 2.566 | 9.167 / 0.000 |
| 42 | gate_proj | 9.385 / 6.858 | 9.376 / 6.851 | 6.454 / 0.668 | 6.424 / 0.144 | 6.424 / 0.043 | 6.698 / 1.923 | 6.424 / 0.000 |
| 42 | up_proj | 11.728 / 8.483 | 11.721 / 8.477 | 8.169 / 0.809 | 8.135 / 0.156 | 8.134 / 0.047 | 8.462 / 2.376 | 8.135 / 0.000 |
| 42 | down_proj | 16.455 / 13.026 | 14.413 / 10.252 | 10.212 / 0.975 | 10.170 / 0.179 | 10.170 / 0.053 | 10.549 / 2.849 | 10.170 / 0.000 |

The capture root was `/mnt/shared/dq-runs/glm53-bf16-pread-capture-1469b9b-20260901/act`. The accuracy receipt contains checkpoint shards, input slices and tensor SHA-256 digests. [stock/accuracy.json](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/stock/accuracy.json)

## Latency and energy

The timing inputs are seeded BF16 tensors. Each shape represents a projection for one expert.
An input row counts as one token for this projection. Gate and up use separate weights in the accuracy study.
The 2048 by 4096 timing represents a stacked TP2 gate and up projection. The 4096 by 1024 timing represents a TP2 down projection.
The timing excludes routing, SwiGLU and cross-rank communication.

Each cell uses a CUDA graph. The quantizer graph runs the fused quantizer only.
The GEMM graph reuses the packed activation. The combined graph runs both kernels.
T3 and T4 use four routes per tile. At eight routes the benchmark selects T1 before quantization.

Warm graphs reuse the same buffers for 32 calls per replay.
Cold graphs read 48 MiB before each call, twice the device's 24 MiB L2 size.
External CUDA event nodes exclude the flush from latency. Each direction reports the median of 21 event samples.
Forward and reverse refer to cell order.
NVML samples board power for at least 1.1 seconds after a 1.1-second warmup at each condition.
Tokens per joule equals completed projection rows divided by mean watts times sampled wall seconds.
Cold energy includes the cache flush and replay overhead. The available counter cannot isolate operator-only cold energy.

### Combined path at four routes

The values below average the two direction measurements. Time is in microseconds.

| N × K | Terms | Cold µs | Warm µs | Warm W | Warm tokens/J |
| --- | --- | --- | --- | --- | --- |
| 2048 × 4096 | 1 | 73.76 | 48.85 | 22.88 | 3580.2 |
| 2048 × 4096 | 2 | 79.74 | 62.20 | 22.47 | 2866.7 |
| 2048 × 4096 | 3 | 91.92 | 77.77 | 21.45 | 2396.4 |
| 2048 × 4096 | 4 | 105.26 | 93.67 | 20.61 | 2074.0 |
| 4096 × 1024 | 1 | 26.83 | 20.35 | 25.35 | 7760.4 |
| 4096 × 1024 | 2 | 31.06 | 26.05 | 24.61 | 6248.7 |
| 4096 × 1024 | 3 | 36.90 | 32.66 | 23.00 | 5330.5 |
| 4096 × 1024 | 4 | 43.12 | 39.43 | 21.86 | 4643.3 |

T2 beat W4A8 on both error measures in all nine projections. At four routes, T3 reduced pooled total error by only 0.034 percentage points beyond T2. At the same occupancy, T2 used 27.3% more warm time than T1 for gate/up and 28.0% more for down. T2 is the candidate for a matched-byte served-KL comparison at low route counts. These timings cover one expert projection and exclude cross-expert scheduling.

### 2048 × 4096 on sparky

Each scope lists µs / mean NVML W / tokens per J. The raw receipt includes all event samples and power sample counts. [gate-up/timing.json](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/gate-up/timing.json)

<details>
<summary>Forward order, cold cache</summary>

| Routes | Requested T | Used T | Quantizer | GEMM | Combined |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 12.22 / 15.74 / 293.6 | 61.28 / 17.33 / 215.1 | 71.49 / 17.77 / 201.6 |
| 1 | 2 | 2 | 18.24 / 16.50 / 266.5 | 75.62 / 17.51 / 201.2 | 73.73 / 17.97 / 196.3 |
| 1 | 3 | 3 | 22.40 / 16.79 / 256.1 | 63.30 / 17.98 / 203.2 | 79.71 / 18.58 / 185.3 |
| 1 | 4 | 4 | 28.48 / 17.23 / 245.4 | 63.49 / 18.51 / 197.7 | 87.74 / 18.59 / 179.2 |
| 2 | 1 | 1 | 12.32 / 17.43 / 512.8 | 65.38 / 18.28 / 399.0 | 73.57 / 18.41 / 379.8 |
| 2 | 2 | 2 | 18.27 / 17.14 / 517.8 | 77.63 / 18.18 / 386.8 | 73.92 / 18.43 / 383.4 |
| 2 | 3 | 3 | 22.34 / 16.89 / 517.7 | 67.42 / 18.33 / 393.9 | 81.89 / 18.49 / 370.2 |
| 2 | 4 | 4 | 28.51 / 17.13 / 495.1 | 69.73 / 18.41 / 388.1 | 89.95 / 18.65 / 356.6 |
| 4 | 1 | 1 | 12.35 / 17.40 / 1025.8 | 63.46 / 18.17 / 805.0 | 73.98 / 18.56 / 754.3 |
| 4 | 2 | 2 | 18.24 / 17.27 / 1023.8 | 81.79 / 18.57 / 742.2 | 79.71 / 18.67 / 734.2 |
| 4 | 3 | 3 | 22.46 / 17.14 / 1003.4 | 77.66 / 18.53 / 749.1 | 92.00 / 18.76 / 705.8 |
| 4 | 4 | 4 | 28.51 / 17.19 / 980.0 | 87.97 / 18.55 / 724.4 | 106.08 / 18.73 / 675.2 |
| 8 | 1 | 1 | 12.38 / 17.33 / 2073.3 | 69.47 / 18.29 / 1577.4 | 77.82 / 18.41 / 1523.9 |
| 8 | 2 | 2 | 18.27 / 17.22 / 2067.9 | 90.05 / 18.54 / 1452.3 | 94.02 / 18.61 / 1429.4 |
| 8 | 3 | 1 | 12.42 / 17.03 / 2134.3 | 69.41 / 18.34 / 1577.2 | 78.14 / 18.26 / 1537.9 |
| 8 | 4 | 1 | 12.45 / 17.13 / 2136.5 | 67.49 / 18.10 / 1620.7 | 77.63 / 18.31 / 1540.8 |

</details>

<details>
<summary>Forward order, warm cache</summary>

| Routes | Requested T | Used T | Quantizer | GEMM | Combined |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 6.08 / 12.19 / 13481.2 | 36.81 / 24.20 / 1122.8 | 42.68 / 22.88 / 1024.6 |
| 1 | 2 | 2 | 11.07 / 12.92 / 6991.5 | 41.40 / 24.30 / 994.8 | 51.99 / 22.03 / 873.4 |
| 1 | 3 | 3 | 16.01 / 13.09 / 4771.8 | 39.81 / 25.50 / 985.7 | 55.68 / 22.27 / 810.2 |
| 1 | 4 | 4 | 20.93 / 13.50 / 3539.6 | 41.41 / 25.93 / 931.7 | 62.28 / 21.63 / 744.1 |
| 2 | 1 | 1 | 6.13 / 13.54 / 24259.5 | 38.27 / 25.24 / 2072.5 | 44.23 / 23.36 / 1936.6 |
| 2 | 2 | 2 | 11.07 / 13.53 / 13365.6 | 43.40 / 24.60 / 1873.9 | 54.09 / 22.45 / 1641.1 |
| 2 | 3 | 3 | 16.00 / 13.50 / 9256.4 | 46.46 / 24.75 / 1740.3 | 62.21 / 21.88 / 1471.3 |
| 2 | 4 | 4 | 20.93 / 13.64 / 7006.1 | 51.26 / 24.60 / 1586.7 | 71.93 / 21.33 / 1303.0 |
| 4 | 1 | 1 | 6.10 / 13.97 / 47019.5 | 42.95 / 24.57 / 3791.0 | 48.83 / 23.16 / 3534.1 |
| 4 | 2 | 2 | 11.08 / 14.27 / 25308.3 | 52.02 / 24.55 / 3133.8 | 62.20 / 22.84 / 2819.2 |
| 4 | 3 | 3 | 16.26 / 14.32 / 17180.4 | 61.76 / 23.76 / 2727.2 | 77.78 / 21.91 / 2344.8 |
| 4 | 4 | 4 | 21.44 / 14.36 / 13019.6 | 72.06 / 23.09 / 2404.9 | 93.64 / 21.08 / 2025.9 |
| 8 | 1 | 1 | 6.10 / 14.78 / 88848.5 | 52.89 / 23.54 / 6426.6 | 59.14 / 22.48 / 6015.5 |
| 8 | 2 | 2 | 11.58 / 15.11 / 45704.5 | 72.26 / 22.58 / 4904.7 | 83.96 / 21.45 / 4446.3 |
| 8 | 3 | 1 | 6.10 / 14.75 / 89060.6 | 53.12 / 23.30 / 6465.0 | 59.13 / 22.30 / 6062.3 |
| 8 | 4 | 1 | 6.14 / 14.67 / 89556.1 | 52.93 / 23.26 / 6500.5 | 59.13 / 22.17 / 6098.0 |

</details>

<details>
<summary>Reverse order, cold cache</summary>

| Routes | Requested T | Used T | Quantizer | GEMM | Combined |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 12.19 / 17.27 / 263.7 | 63.26 / 18.42 / 203.1 | 71.68 / 17.78 / 201.1 |
| 1 | 2 | 2 | 18.27 / 17.25 / 258.1 | 74.05 / 18.19 / 194.5 | 77.63 / 17.76 / 198.4 |
| 1 | 3 | 3 | 22.37 / 17.16 / 252.7 | 63.33 / 18.42 / 200.0 | 80.29 / 17.90 / 194.8 |
| 1 | 4 | 4 | 28.48 / 16.93 / 251.9 | 63.33 / 18.33 / 200.9 | 85.86 / 17.87 / 191.5 |
| 2 | 1 | 1 | 12.32 / 17.03 / 532.7 | 61.60 / 18.24 / 405.2 | 73.57 / 17.80 / 399.5 |
| 2 | 2 | 2 | 18.21 / 17.16 / 518.7 | 75.78 / 18.25 / 385.6 | 75.55 / 17.99 / 396.4 |
| 2 | 3 | 3 | 22.37 / 17.20 / 508.9 | 67.42 / 18.56 / 394.5 | 81.92 / 17.98 / 382.8 |
| 2 | 4 | 4 | 28.48 / 16.77 / 509.2 | 69.60 / 18.32 / 394.4 | 89.89 / 17.64 / 377.9 |
| 4 | 1 | 1 | 12.32 / 17.12 / 1059.1 | 63.30 / 18.19 / 813.0 | 73.54 / 17.55 / 811.6 |
| 4 | 2 | 2 | 18.24 / 16.84 / 1068.7 | 79.65 / 18.06 / 775.9 | 79.78 / 17.75 / 792.0 |
| 4 | 3 | 3 | 22.46 / 16.82 / 1048.8 | 77.60 / 18.32 / 772.7 | 91.84 / 17.75 / 761.1 |
| 4 | 4 | 4 | 28.38 / 16.68 / 1034.2 | 85.82 / 18.26 / 755.1 | 104.45 / 17.78 / 726.9 |
| 8 | 1 | 1 | 12.32 / 16.67 / 2213.4 | 67.74 / 18.06 / 1623.5 | 77.73 / 17.91 / 1579.7 |
| 8 | 2 | 2 | 18.18 / 16.71 / 2155.3 | 89.92 / 18.22 / 1490.2 | 93.89 / 18.16 / 1475.0 |
| 8 | 3 | 1 | 12.35 / 16.91 / 2185.0 | 67.58 / 18.36 / 1597.0 | 77.63 / 17.78 / 1590.6 |
| 8 | 4 | 1 | 12.38 / 17.17 / 2145.1 | 67.58 / 18.39 / 1595.6 | 77.63 / 18.32 / 1545.9 |

</details>

<details>
<summary>Reverse order, warm cache</summary>

| Routes | Requested T | Used T | Quantizer | GEMM | Combined |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 6.08 / 13.29 / 12362.9 | 36.79 / 25.00 / 1087.9 | 42.69 / 23.20 / 1005.7 |
| 1 | 2 | 2 | 11.07 / 13.16 / 6861.8 | 41.43 / 24.74 / 975.9 | 52.36 / 22.39 / 858.9 |
| 1 | 3 | 3 | 16.06 / 13.21 / 4726.8 | 39.59 / 25.45 / 992.7 | 55.46 / 21.86 / 821.9 |
| 1 | 4 | 4 | 20.93 / 13.32 / 3587.7 | 41.41 / 25.14 / 961.4 | 62.28 / 21.19 / 759.2 |
| 2 | 1 | 1 | 6.13 / 13.43 / 24445.1 | 38.27 / 24.85 / 2103.7 | 44.22 / 23.19 / 1950.1 |
| 2 | 2 | 2 | 11.07 / 13.34 / 13546.8 | 42.95 / 25.20 / 1848.9 | 54.30 / 22.68 / 1631.0 |
| 2 | 3 | 3 | 16.00 / 13.33 / 9378.0 | 46.22 / 24.88 / 1739.9 | 62.17 / 21.83 / 1474.8 |
| 2 | 4 | 4 | 20.93 / 13.41 / 7127.6 | 51.15 / 23.91 / 1635.2 | 71.92 / 20.61 / 1348.3 |
| 4 | 1 | 1 | 6.10 / 13.77 / 47681.7 | 42.90 / 24.03 / 3881.2 | 48.86 / 22.60 / 3626.4 |
| 4 | 2 | 2 | 11.08 / 13.67 / 26401.1 | 51.47 / 23.77 / 3269.5 | 62.20 / 22.10 / 2914.2 |
| 4 | 3 | 3 | 16.26 / 13.62 / 18050.4 | 61.63 / 23.14 / 2805.0 | 77.77 / 20.99 / 2448.0 |
| 4 | 4 | 4 | 21.44 / 13.75 / 13599.9 | 72.13 / 22.15 / 2503.9 | 93.69 / 20.13 / 2122.1 |
| 8 | 1 | 1 | 6.14 / 14.36 / 91444.5 | 52.92 / 22.94 / 6593.1 | 59.13 / 21.94 / 6162.9 |
| 8 | 2 | 2 | 11.58 / 14.74 / 46836.8 | 72.38 / 22.20 / 4979.5 | 83.90 / 21.06 / 4526.6 |
| 8 | 3 | 1 | 6.14 / 14.39 / 91274.4 | 52.92 / 23.28 / 6496.0 | 59.20 / 22.21 / 6094.2 |
| 8 | 4 | 1 | 6.14 / 14.42 / 91082.5 | 52.86 / 23.20 / 6527.9 | 59.14 / 22.15 / 6104.1 |

</details>

### 4096 × 1024 on sparky

Each scope lists µs / mean NVML W / tokens per J. The raw receipt includes all event samples and power sample counts. [down-proj/timing.json](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/down-proj/timing.json)

<details>
<summary>Forward order, cold cache</summary>

| Routes | Requested T | Used T | Quantizer | GEMM | Combined |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 5.98 / 16.54 / 285.4 | 22.75 / 17.35 / 249.6 | 26.46 / 18.07 / 236.5 |
| 1 | 2 | 2 | 8.03 / 17.11 / 274.4 | 26.43 / 17.76 / 241.7 | 28.51 / 18.13 / 234.5 |
| 1 | 3 | 3 | 10.05 / 17.44 / 264.4 | 24.42 / 18.15 / 236.1 | 30.56 / 18.90 / 219.1 |
| 1 | 4 | 4 | 11.87 / 17.58 / 254.7 | 26.14 / 18.35 / 230.4 | 32.61 / 18.43 / 222.9 |
| 2 | 1 | 1 | 5.95 / 17.77 / 524.3 | 24.22 / 18.19 / 473.0 | 26.46 / 18.84 / 453.0 |
| 2 | 2 | 2 | 8.00 / 17.99 / 520.7 | 28.42 / 18.15 / 466.6 | 28.51 / 18.56 / 453.6 |
| 2 | 3 | 3 | 10.08 / 17.78 / 516.8 | 26.43 / 18.42 / 461.1 | 32.58 / 18.67 / 442.3 |
| 2 | 4 | 4 | 12.13 / 17.69 / 514.5 | 28.29 / 18.10 / 466.8 | 36.32 / 18.64 / 437.3 |
| 4 | 1 | 1 | 5.98 / 17.58 / 1060.6 | 24.42 / 18.15 / 934.6 | 26.88 / 18.57 / 906.1 |
| 4 | 2 | 2 | 8.03 / 17.71 / 1049.4 | 28.54 / 18.21 / 922.9 | 31.07 / 18.97 / 874.2 |
| 4 | 3 | 3 | 10.05 / 17.80 / 1031.2 | 30.56 / 18.32 / 910.2 | 36.93 / 18.48 / 874.9 |
| 4 | 4 | 4 | 12.13 / 17.29 / 1050.7 | 34.69 / 18.23 / 897.0 | 43.17 / 18.44 / 854.1 |
| 8 | 1 | 1 | 5.98 / 17.46 / 2138.0 | 26.53 / 18.09 / 1866.7 | 30.56 / 18.75 / 1782.5 |
| 8 | 2 | 2 | 8.00 / 17.71 / 2120.0 | 34.88 / 18.55 / 1762.5 | 39.01 / 18.62 / 1724.3 |
| 8 | 3 | 1 | 5.95 / 17.33 / 2181.9 | 26.46 / 18.07 / 1891.6 | 30.53 / 18.47 / 1826.3 |
| 8 | 4 | 1 | 5.95 / 17.55 / 2163.9 | 26.82 / 17.94 / 1913.1 | 30.53 / 18.13 / 1850.4 |

</details>

<details>
<summary>Forward order, warm cache</summary>

| Routes | Requested T | Used T | Quantizer | GEMM | Combined |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 2.56 / 12.91 / 30549.4 | 15.05 / 27.96 / 2374.6 | 17.59 / 25.61 / 2222.0 |
| 1 | 2 | 2 | 4.29 / 12.99 / 18044.9 | 15.63 / 28.59 / 2238.1 | 19.86 / 25.25 / 1991.9 |
| 1 | 3 | 3 | 6.02 / 13.08 / 12797.5 | 16.21 / 29.77 / 2073.1 | 22.21 / 25.08 / 1794.8 |
| 1 | 4 | 4 | 7.73 / 13.46 / 9639.7 | 17.25 / 28.82 / 2014.3 | 24.90 / 23.84 / 1684.8 |
| 2 | 1 | 1 | 2.56 / 13.65 / 57141.5 | 15.80 / 28.44 / 4458.9 | 18.31 / 26.70 / 4094.5 |
| 2 | 2 | 2 | 4.42 / 13.71 / 32994.8 | 17.47 / 28.74 / 3987.1 | 21.64 / 25.56 / 3609.5 |
| 2 | 3 | 3 | 6.47 / 13.82 / 22382.3 | 19.26 / 27.88 / 3732.4 | 25.73 / 24.38 / 3194.7 |
| 2 | 4 | 4 | 8.51 / 13.58 / 17349.4 | 21.76 / 27.02 / 3402.4 | 30.01 / 23.05 / 2893.1 |
| 4 | 1 | 1 | 2.56 / 13.98 / 111553.8 | 17.94 / 27.31 / 8165.8 | 20.36 / 25.58 / 7694.4 |
| 4 | 2 | 2 | 4.42 / 14.15 / 63968.3 | 22.01 / 27.09 / 6715.4 | 26.05 / 25.13 / 6117.0 |
| 4 | 3 | 3 | 6.47 / 14.17 / 43665.2 | 26.37 / 25.88 / 5863.2 | 32.65 / 23.36 / 5244.8 |
| 4 | 4 | 4 | 8.51 / 14.19 / 33209.0 | 31.04 / 24.47 / 5268.6 | 39.43 / 22.15 / 4583.0 |
| 8 | 1 | 1 | 2.56 / 14.55 / 214468.2 | 22.59 / 26.27 / 13496.0 | 25.02 / 24.78 / 12893.8 |
| 8 | 2 | 2 | 4.42 / 15.02 / 120502.9 | 31.06 / 24.61 / 10467.4 | 35.52 / 23.15 / 9745.0 |
| 8 | 3 | 1 | 2.56 / 14.53 / 214646.7 | 22.48 / 25.59 / 13909.6 | 25.03 / 24.65 / 12966.0 |
| 8 | 4 | 1 | 2.56 / 14.33 / 217772.2 | 22.65 / 25.55 / 13854.2 | 25.02 / 24.07 / 13272.9 |

</details>

<details>
<summary>Reverse order, cold cache</summary>

| Routes | Requested T | Used T | Quantizer | GEMM | Combined |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 5.95 / 17.11 / 279.9 | 22.46 / 17.67 / 247.9 | 26.46 / 17.24 / 250.4 |
| 1 | 2 | 2 | 7.97 / 16.96 / 279.0 | 24.58 / 17.83 / 243.9 | 28.45 / 17.28 / 248.4 |
| 1 | 3 | 3 | 10.05 / 17.10 / 275.4 | 24.38 / 17.83 / 244.9 | 30.40 / 17.40 / 244.6 |
| 1 | 4 | 4 | 11.84 / 16.92 / 276.1 | 24.38 / 17.69 / 244.9 | 32.61 / 17.36 / 242.7 |
| 2 | 1 | 1 | 5.95 / 17.10 / 559.9 | 23.90 / 17.87 / 488.2 | 26.46 / 17.37 / 496.9 |
| 2 | 2 | 2 | 8.03 / 16.99 / 558.5 | 26.08 / 17.69 / 490.2 | 28.45 / 17.46 / 488.1 |
| 2 | 3 | 3 | 10.05 / 17.13 / 548.1 | 26.37 / 18.06 / 479.9 | 32.32 / 17.37 / 486.1 |
| 2 | 4 | 4 | 12.10 / 17.01 / 546.8 | 26.59 / 17.84 / 483.0 | 34.98 / 17.43 / 476.2 |
| 4 | 1 | 1 | 5.98 / 16.87 / 1131.2 | 24.22 / 17.88 / 973.8 | 26.78 / 17.44 / 985.6 |
| 4 | 2 | 2 | 8.00 / 17.30 / 1096.4 | 28.48 / 18.07 / 947.5 | 31.04 / 17.67 / 954.0 |
| 4 | 3 | 3 | 10.02 / 17.00 / 1104.8 | 30.53 / 17.99 / 938.8 | 36.86 / 17.75 / 928.4 |
| 4 | 4 | 4 | 12.06 / 16.95 / 1096.1 | 34.62 / 18.14 / 916.5 | 43.07 / 17.54 / 916.5 |
| 8 | 1 | 1 | 5.95 / 17.33 / 2205.6 | 26.53 / 17.98 / 1912.7 | 30.53 / 17.63 / 1924.0 |
| 8 | 2 | 2 | 7.97 / 17.05 / 2223.9 | 34.72 / 18.11 / 1833.3 | 38.98 / 17.77 / 1836.8 |
| 8 | 3 | 1 | 5.82 / 17.45 / 2193.8 | 26.62 / 18.20 / 1882.6 | 30.53 / 17.73 / 1914.4 |
| 8 | 4 | 1 | 5.92 / 17.35 / 2204.5 | 26.43 / 18.02 / 1910.8 | 30.53 / 18.00 / 1883.7 |

</details>

<details>
<summary>Reverse order, warm cache</summary>

| Routes | Requested T | Used T | Quantizer | GEMM | Combined |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 2.56 / 12.81 / 30927.9 | 15.10 / 27.21 / 2435.1 | 17.57 / 25.21 / 2256.3 |
| 1 | 2 | 2 | 4.29 / 12.80 / 18325.5 | 15.62 / 28.51 / 2246.4 | 19.90 / 25.16 / 2002.7 |
| 1 | 3 | 3 | 6.01 / 12.73 / 13114.1 | 16.25 / 28.17 / 2186.9 | 22.26 / 23.86 / 1888.9 |
| 1 | 4 | 4 | 7.74 / 12.87 / 10096.5 | 17.27 / 27.53 / 2107.2 | 24.89 / 22.96 / 1749.0 |
| 2 | 1 | 1 | 2.56 / 12.81 / 60860.7 | 15.93 / 27.69 / 4542.8 | 18.30 / 25.45 / 4293.1 |
| 2 | 2 | 2 | 4.42 / 13.02 / 34746.1 | 17.28 / 27.63 / 4198.0 | 21.69 / 24.61 / 3756.3 |
| 2 | 3 | 3 | 6.46 / 13.01 / 23828.7 | 19.45 / 27.08 / 3801.9 | 25.73 / 23.39 / 3328.1 |
| 2 | 4 | 4 | 8.51 / 13.06 / 18039.2 | 21.45 / 25.86 / 3607.3 | 30.01 / 22.03 / 3024.8 |
| 4 | 1 | 1 | 2.56 / 13.44 / 115983.0 | 17.92 / 26.67 / 8372.2 | 20.35 / 25.13 / 7826.4 |
| 4 | 2 | 2 | 4.42 / 13.48 / 67117.2 | 22.02 / 26.59 / 6838.1 | 26.04 / 24.09 / 6380.5 |
| 4 | 3 | 3 | 6.46 / 13.57 / 45588.2 | 26.50 / 24.92 / 6059.0 | 32.66 / 22.63 / 5416.2 |
| 4 | 4 | 4 | 8.51 / 13.59 / 34672.5 | 31.04 / 23.87 / 5399.5 | 39.42 / 21.57 / 4703.7 |
| 8 | 1 | 1 | 2.56 / 14.20 / 219600.7 | 22.49 / 25.10 / 14179.9 | 25.03 / 23.85 / 13396.9 |
| 8 | 2 | 2 | 4.42 / 14.53 / 124558.3 | 31.11 / 23.86 / 10779.9 | 35.46 / 22.61 / 9970.6 |
| 8 | 3 | 1 | 2.56 / 14.22 / 219196.7 | 22.61 / 25.50 / 13882.6 | 25.03 / 24.10 / 13262.9 |
| 8 | 4 | 1 | 2.56 / 14.33 / 217676.1 | 22.48 / 25.22 / 14115.0 | 25.03 / 24.12 / 13250.3 |

</details>

## Correctness

The strict CUDA run used two pytest-xdist workers and work stealing. It passed 90 tests on one NVIDIA GB10.
Seventy-seven tests allocated on the device. There were zero skips and zero uncollected modules.
The tests compared every packed byte and FP32 global with the CPU encoder.
They covered T = 1, 2, 3, 4, M = 1, 2, 4, 5, 8, 16 and K = 256, 1024, 4096.
The impulse projections matched the BF16-rounded FP64 oracle exactly at every geometry.
The random dense tests require exact equality with the BF16-rounded FP64 oracle on the seeded inputs.
When the quotient of the weight and activation globals overflows or becomes subnormal, the epilogue computes the scaled product in FP64.
It rounds the product to FP32 before combining terms. Ordinary scale quotients use FP32 throughout.
Across 5,616 random outputs, 0 differed from BF16-rounded FP64.
The largest difference was 0 BF16 ULPs. The separate parity probe decodes the scale and payload bits independently.
A captured-graph replay rejected a NaN introduced after a successful finite replay.
[exact/surface.json](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/exact/surface.json) · [parity/rounding.json](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/parity/rounding.json) · [parity/invalid.log](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/parity/invalid.log)

The disassembly contains three unrolled `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` instruction sites per specialization.
Each 64-column step reads the same B fragment for every term count.
T1 and T2 have zero down-shuffles. T3 and T4 have one down-shuffle per output column register.
The quantizer keeps the residual in shared memory. The disassembly contains no local-memory load or store in the quantizer.
[verified/sass.txt](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/verified/sass.txt)

The first CPU run failed all 12 initial cases. The first strict CUDA run failed all 88 initial cases.
Both gave `ModuleNotFoundError: No module named 'tessera.multi_term_nvfp4'`.
The FP64-default regression failed with `assert all(torch.equal(p, v) for p, v in zip(before, after))`.
The small-scale regression returned `tensor([[0.]])` where the exact BF16 value was `9.1835e-41`.
An intermediate epilogue produced no MMA in SASS. Device exponent comparisons restored the instructions.
[red/stdout](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/red/stdout) · [edges/stdout](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/edges/stdout) · [asm/ext-final.sass](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/asm/ext-final.sass)

## Receipts

GPU jobs used the immutable image `localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a`.
Every scored job reserved all four Flux shares on its GB10. Its process check found an idle device at entry.
The kernel and reference source match between correctness revision `b05eb810350818ee813f4e5ad35ee3e3ba8c9f00` and measurement revision `f6db6464a2a33cee3e72e7affa322deb2fd1a89a`.
The CPU job checked the generated Bazel files before submitting the targets to BuildBuddy.
BuildBuddy ran five targets on its amd64 executor. The byte-baseline audit passed on all eight Bazel shards.
With CPU torch 2.11.0, the reference target passed 13 tests with zero skips and zero uncollected modules.
The CUDA target on CPU skipped 77 tests with reason `requires GB10 SM121 NVFP4 MMA`. It recorded zero uncollected modules.
Each bytes-only target recorded zero skips and two uncollected modules under `no torch in this interpreter (ModuleNotFoundError)`.
Those modules were `test_graph_attest_d30_memory_guard.py` and that target's own test file.
The four feature targets passed again after the exact equality assertion replaced the numerical bound.
[BuildBuddy with byte audit](https://app.buildbuddy.io/invocation/f69cd405-1288-4f31-9c25-02d619b3a7c9) · [BuildBuddy with exact assertions](https://app.buildbuddy.io/invocation/0ee8263b-bd0b-49be-808e-11687384458d) · [bb-final/buildbuddy.log](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/bb-final/buildbuddy.log)

| Job | Flux ID | Host | Exit | Result |
| --- | --- | --- | --- | --- |
| verified | f5qWBC4GNaj | sparky | 0 | [verified/status.json](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/verified/status.json) |
| exact | f5qc18tV6g7 | sparklina | 0 | [exact/status.json](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/exact/status.json) |
| gate-up | f5qWZuMEEXR | sparky | 0 | [gate-up/status.json](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/gate-up/status.json) |
| down-proj | f5qWa565Wto | sparky | 0 | [down-proj/status.json](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/down-proj/status.json) |
| stock | f5qWaF7EfMy | sparky | 0 | [stock/status.json](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/stock/status.json) |
| parity | f5qXQtHjzSb | sparklina | 0 | [parity/status.json](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/parity/status.json) |
| bb2 | f5qWB3ptMqh | dl380g10 | 0 | [bb2/status.json](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/bb2/status.json) |
| bb-final | f5qbzwzvNdD | dl380g10 | 0 | [bb-final/status.json](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/bb-final/status.json) |

| Artifact | SHA-256 |
| --- | --- |
| [exact/surface.json](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/exact/surface.json) | 49debb0dd4d909ea89d0a6936c1aaf932b673b5afb320bc3c4ac2e3385cf079f |
| [stock/accuracy.json](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/stock/accuracy.json) | 30c397765d88682019645b5c721eb1130f8cff14f14f5e531dddb08b388f86d1 |
| [gate-up/timing.json](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/gate-up/timing.json) | 2ad306bf710c70aeeafa4fe1e26ab68c7d6e0dd0e3337cccbbc3129a2e115669 |
| [down-proj/timing.json](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/down-proj/timing.json) | a122e573ffa3eadabbcf53ce327944885c7823abb0110180a7ab8945d1837b92 |
| [parity/rounding.json](/mnt/shared/flux-jobs/tessera-multi-nvfp4-QHnaZW9w/parity/rounding.json) | d1ee177d468479977f281bad260bedf2f35f0f0aa0b0f1fe4e4ce18cbf124b1b |
