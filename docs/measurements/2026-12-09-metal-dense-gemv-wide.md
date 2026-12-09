# M5 Pro dense GEMV vs P1 at M = 5 to 12 on wide units (tessera#2647)

Branch `tessera-2647-gemv-rows-crossover`. The probe ran at master
`e36768176` (`git archive`, no `.git`). The raw records are in
`2026-12-09-metal-dense-gemv-wide.json`.

Host: `roberts.macbook.pro.lan`, Apple M5 Pro, macOS 27.2.1, MLX 0.32.5.
Each block ran inside `metal_bench.gpu_block` (GPU lock, AC power, at least
90 % GPU idle residency before the block). Started 2026-12-09T13:20:51Z,
finished 2026-12-09T13:23:09Z.

## Method

The probe is `chain.py` from `2026-12-09-metal-dense-serving-regime.md` with two
changes: the shapes come from `SHAPES` and the P2 arm is gone (`chain2.py`,
sha256 `48616c48...`). One `mx.eval` per forward runs over a dependent chain
`x(M, H) -> up (R x H) -> down (H x R) -> ...` of at least 288 MiB of distinct
units. The time is per call. Both arm orders ran.

A block times an up unit (`R` rows, `K = H`) and a down unit (`H` rows,
`K = R`) together, so it cannot separate the two units. The rule changes a
unit only when both its `rows` and `cols` are at least 2048. In every measured
chain the up and the down unit then fall on the same side of the rule.

## Why these shapes

The serving-regime run (all `cols = 2048` on the up unit) showed the GEMV beating P1 at
`M = 5` to 8 on 2048 x 2048 and 8192 x 2048 in all families and both orders,
and losing or tying at 512 and 1024. These shapes test the boundary on shapes that run did not have: 1536 x 2048 (a
narrower unit), 4096 x 1024 (the same size as 2048 x 2048 but a 1024 side),
4096 x 4096 and 14336 x 4096 (K = 4096).

## Result

Median µs per call, `fwd / rev`. `rule` is `dense_path` on this branch.

| family | R x H | M | GEMV | P1 | P1 / GEMV | rule |
|---|---|---|---|---|---|---|
| TESSERA_BF16_K1 | 1536x2048 | 5 | 75.7 / 76.0 | 77.7 / 76.9 | 1.026 / 1.012 | p1 |
| TESSERA_BF16_K1 | 1536x2048 | 8 | 77.9 / 77.7 | 77.5 / 77.9 | 0.995 / 1.003 | p1 |
| TESSERA_BF16_K1 | 1536x2048 | 12 | 81.3 / 81.4 | 78.9 / 78.9 | 0.970 / 0.969 | p1 |
| TESSERA_BF16_K1 | 4096x1024 | 5 | 111.5 / 111.8 | 107.0 / 107.0 | 0.959 / 0.957 | p1 |
| TESSERA_BF16_K1 | 4096x1024 | 8 | 113.8 / 114.4 | 107.0 / 107.8 | 0.941 / 0.942 | p1 |
| TESSERA_BF16_K1 | 4096x1024 | 12 | 133.2 / 133.6 | 107.8 / 108.5 | 0.810 / 0.812 | p1 |
| TESSERA_BF16_K1 | 4096x4096 | 5 | 272.5 / 273.5 | 300.6 / 301.5 | 1.103 / 1.102 | gemv |
| TESSERA_BF16_K1 | 4096x4096 | 8 | 285.0 / 282.9 | 301.6 / 303.3 | 1.058 / 1.072 | gemv |
| TESSERA_BF16_K1 | 4096x4096 | 12 | 347.6 / 346.9 | 302.8 / 303.1 | 0.871 / 0.874 | p1 |
| TESSERA_BF16_K1 | 14336x4096 | 5 | 856.1 / 859.0 | 1067.1 / 1088.1 | 1.247 / 1.267 | gemv |
| TESSERA_BF16_K1 | 14336x4096 | 8 | 893.3 / 894.2 | 1069.1 / 1075.6 | 1.197 / 1.203 | gemv |
| TESSERA_BF16_K1 | 14336x4096 | 12 | 1394.3 / 1393.1 | 1077.6 / 1084.1 | 0.773 / 0.778 | p1 |
| TESSERA_E4M3_K1 | 1536x2048 | 5 | 56.6 / 56.6 | 63.3 / 62.9 | 1.120 / 1.112 | p1 |
| TESSERA_E4M3_K1 | 1536x2048 | 8 | 60.2 / 60.6 | 63.5 / 63.7 | 1.055 / 1.051 | p1 |
| TESSERA_E4M3_K1 | 1536x2048 | 12 | 66.1 / 65.9 | 64.8 / 64.6 | 0.980 / 0.979 | p1 |
| TESSERA_E4M3_K1 | 4096x1024 | 5 | 84.4 / 85.8 | 82.7 / 85.9 | 0.979 / 1.001 | p1 |
| TESSERA_E4M3_K1 | 4096x1024 | 8 | 88.1 / 88.0 | 82.9 / 83.4 | 0.940 / 0.948 | p1 |
| TESSERA_E4M3_K1 | 4096x1024 | 12 | 103.2 / 101.9 | 85.8 / 84.2 | 0.831 / 0.827 | p1 |
| TESSERA_E4M3_K1 | 4096x4096 | 5 | 205.3 / 205.5 | 218.5 / 220.9 | 1.064 / 1.075 | gemv |
| TESSERA_E4M3_K1 | 4096x4096 | 8 | 214.1 / 213.8 | 224.7 / 219.1 | 1.050 / 1.025 | gemv |
| TESSERA_E4M3_K1 | 4096x4096 | 12 | 307.1 / 308.0 | 223.1 / 221.7 | 0.726 / 0.720 | p1 |
| TESSERA_E4M3_K1 | 14336x4096 | 5 | 675.6 / 679.8 | 966.1 / 961.3 | 1.430 / 1.414 | gemv |
| TESSERA_E4M3_K1 | 14336x4096 | 8 | 713.2 / 716.8 | 967.1 / 960.9 | 1.356 / 1.341 | gemv |
| TESSERA_E4M3_K1 | 14336x4096 | 12 | 1048.4 / 1047.1 | 961.3 / 961.7 | 0.917 / 0.919 | p1 |
| TESSERA_E2M1_K2 | 1536x2048 | 5 | 70.8 / 71.1 | 75.7 / 76.2 | 1.069 / 1.071 | p1 |
| TESSERA_E2M1_K2 | 1536x2048 | 8 | 73.7 / 73.7 | 76.2 / 75.7 | 1.034 / 1.027 | p1 |
| TESSERA_E2M1_K2 | 1536x2048 | 12 | 81.6 / 82.3 | 77.1 / 79.5 | 0.945 / 0.966 | p1 |
| TESSERA_E2M1_K2 | 4096x1024 | 5 | 107.7 / 107.8 | 104.7 / 104.7 | 0.972 / 0.972 | p1 |
| TESSERA_E2M1_K2 | 4096x1024 | 8 | 110.4 / 111.7 | 105.2 / 109.0 | 0.953 / 0.976 | p1 |
| TESSERA_E2M1_K2 | 4096x1024 | 12 | 126.9 / 127.1 | 105.9 / 106.3 | 0.835 / 0.836 | p1 |
| TESSERA_E2M1_K2 | 4096x4096 | 5 | 272.5 / 272.4 | 296.4 / 295.7 | 1.088 / 1.086 | gemv |
| TESSERA_E2M1_K2 | 4096x4096 | 8 | 282.0 / 280.0 | 295.9 / 297.1 | 1.049 / 1.061 | gemv |
| TESSERA_E2M1_K2 | 4096x4096 | 12 | 384.4 / 383.7 | 297.7 / 298.0 | 0.774 / 0.777 | p1 |
| TESSERA_E2M1_K2 | 14336x4096 | 5 | 885.3 / 887.2 | 1059.9 / 1100.4 | 1.197 / 1.240 | gemv |
| TESSERA_E2M1_K2 | 14336x4096 | 8 | 969.2 / 964.8 | 1101.3 / 1105.5 | 1.136 / 1.146 | gemv |
| TESSERA_E2M1_K2 | 14336x4096 | 12 | 1353.3 / 1353.4 | 1068.3 / 1068.8 | 0.789 / 0.790 | p1 |

- Every cell the rule moves to the GEMV (`min(rows, cols) >= 2048`,
  `M <= 8`) is a GEMV win in both orders: 1.025 to 1.430.
- 4096 x 1024 is a P1 win or a tie (0.94 to 1.00) in every family. So the
  boundary is not the unit size (4096 x 1024 has the size of 2048 x 2048);
  a 1024 side keeps P1.
- 1536 x 2048 splits by family: E4M3 and E2M1 favor the GEMV by 3 to 12 %,
  BF16 ties (0.995 to 1.026). The rule keeps P1 there. This leaves gain on
  the table, but it does not move any cell to a losing path.
- At `M = 12` P1 wins every chain here (0.72 to 0.98).

Not measured: served end-to-end decode or prefill time, other Apple GPUs, and
units narrower than 2048 on one side and wider than 4096 on the other.
