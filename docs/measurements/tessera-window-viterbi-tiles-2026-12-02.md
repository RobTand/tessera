# Window Viterbi tile screen on GB10

On 2026-12-02, three exclusive Flux jobs compared the front-form kernel on master
(`7990e5fb7`) with the seeded best-form kernel (`c1ff278cf`) on sparky.
Each arm used the same synthetic inputs, L=14, and 1,792 rows.
The 32-column input contained one LDLQ block. The wide input contained 1,024 columns.
The Viterbi chunk held up to 512 columns.

| Call | R | Front (s) | Best (s) | Speedup | Work/J ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Viterbi, 32 columns | 4 | 0.00913 | 0.00457 | 2.00× | 1.51× |
| Viterbi, 32 columns | 5 | 0.00888 | 0.00487 | 1.82× | 1.15× |
| Viterbi, 32 columns | 7 | 0.01330 | 0.00707 | 1.88× | 1.33× |
| Viterbi, 32 columns | 8 | 0.01967 | 0.01213 | 1.62× | 1.51× |
| Viterbi, 1024 columns | 4 | 0.26633 | 0.06221 | 4.28× | 3.72× |
| Viterbi, 1024 columns | 5 | 0.26178 | 0.06114 | 4.28× | 3.41× |
| Viterbi, 1024 columns | 7 | 0.41486 | 0.06542 | 6.34× | 5.24× |
| Viterbi, 1024 columns | 8 | 0.61727 | 0.06900 | 8.95× | 7.68× |
| Batch-1 LDLQ | 4 | 1.18021 | 0.60386 | 1.95× | 1.71× |
| Batch-1 LDLQ | 5 | 1.14916 | 0.67438 | 1.70× | 1.80× |
| Batch-1 LDLQ | 7 | 1.71373 | 0.92063 | 1.86× | 2.71× |

The narrow screen tested 13 candidate tiles and the wide screen tested 6 candidate tiles;
the table rows above report the derived tile (one warp for 32 adjacent classes and one column
on narrow calls; four warps for 32 classes and eight columns on wide calls).
All screened tiles matched the front-form states and hexadecimal SSE.
The direct Viterbi screens used two ~0.5 s timed blocks per tile and group-relative front controls.
Because each 0.5 s narrow block spans only 1–2 power-sensor hold intervals, the narrow direct-Viterbi
screen Work/J values (e.g., R5 1.15×, R7 1.33×) are indicative only; the dedicated matched A/B runs
(`f5zmKfDB8wy` on sparky and `f5ztcYBVUxX` on sparklina) measure 1.73×–1.75× at R5 and 2.57×–2.63× at R7.

The LDLQ comparison used `encode_unit` with a 1,792 × 1,024 BF16 weight,
an E4M3 window table, a synthetic Hessian, and four scale-refit passes.
Each encode made 128 calls of 32 columns. The arms matched every state,
code, body bit, row scale and final SSE. The comparison used three timed blocks per arm.

Each table entry gives the median block time per call. Each energy ratio uses
total calls divided by total joules in both arms. A power sample preceded and followed every block.
The runs measured encoder work. Served KL was outside their scope.

The raw receipts include all candidate tiles, power samples, timestamps,
and state digests. The narrow job was `f5zPGe3yrFq`, the wide job was
`f5zPJv8HsMZ`, and the LDLQ job was `f5zVcJd7YK1`.
