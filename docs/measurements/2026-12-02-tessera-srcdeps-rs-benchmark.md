# tessera-srcdeps-rs: full-repository scan, before and after (#2239)

This record gives the cost of the repository scan that the directory-read
census runs (`source_dependencies.scan_files`, 1269 tracked Python files).
It compares the Python reference with the Rust port in
`rust/crates/tessera-srcdeps-rs`. All values are measured. Nothing is
estimated.

## Receipt

| Item | Value |
|---|---|
| Commit measured | `1af319f7aad8fea7b217fd9681877cec6faaf143` (pinned, sealed launch) |
| Base (before) | `253b5fdc796b5d38b65e632b96d41d604831e812` (`master` at branch point) |
| Flux job | `f649QCydtAB`, receipts in `/mnt/shared/flux-jobs/tessera-2239-bench3` |
| Host and shape | dl380g10, x86_64, 4 cores (8 logical CPUs: `0-3,40-43`), 6 GiB |
| Toolchain | rustc 1.99.1, CPython 3.12.11 (`/home/rob/venvs/pq-cpu312`) |
| Runner | `/mnt/shared/flux-jobs/tessera-2239-flux.sh bench3 bash /mnt/shared/flux-jobs/tessera-2239-bench.sh` with `BASE=253b5fd… RUNS=5`; both scripts are fleet tooling outside the repository, and the job directory keeps `payload.sh` |
| Runs | 5 per arm, interleaved, each with its epoch window in `stdout` |

`/usr/bin/time` gives wall time, CPU time (user + system) and peak RSS. The
table gives the median of each, and the range of the wall time. For a Python
process that starts the binary, the peak RSS is the larger of the two
processes, not their sum. The Rust arms run with `TESSERA_SRCDEPS_RS` and
`TESSERA_SRCDEPS_RS_SHA256` set, so they include the pin check and the sealed
copy; the Python arms run with both unset.

## Result

| Arm | What runs | Wall (median, range) | CPU | Peak RSS | Host CPU busy |
|---|---|---|---|---|---|
| base-python | the census on the base commit | 20.80 s (20.07-23.01) | 20.72 s | 841 MiB | 75.0 % |
| branch-python | the census on this commit, both variables unset | 21.79 s (19.93-24.89) | 21.65 s | 844 MiB | 77.3 % |
| branch-rust | the census on this commit, port pinned | 1.64 s (1.34-1.76) | 3.57 s | 494 MiB | 72.2 % |
| binary-jobs1 | the binary alone, 1 worker thread | 2.44 s (2.29-3.45) | 2.42 s | 494 MiB | 72.7 % |
| binary-jobs8 | the binary alone, 8 worker threads | 1.14 s (1.07-1.49) | 3.10 s | 494 MiB | 72.8 % |

- The census through the port is 12.7 times faster in wall time (20.80 s to
  1.64 s). It uses 5.8 times less CPU time (20.72 s to 3.57 s) and 41 % less
  peak memory (841 MiB to 494 MiB).
- On one thread, the binary uses 8.6 times less CPU time than the Python
  reference (2.42 s against 20.72 s).
- The Python route on this commit costs the same as the base, inside the
  run-to-run range.
- All 17 census runs (15 timed, 2 profiled) give the same census:
  `modules=117 sites=169`. That count is before the vendored-scanner
  exemption, which the census test then applies. All 10 binary runs give the
  same reply bytes
  (`sha256 2ce61549ea47b9f7a62728908f17b985d65e8797c9f71f8806f7d16ec209f151`).
  The reply holds absolute paths, so this hash is valid only for this job's
  checkout.
- The binary's peak RSS is the lowered trees of all 1269 files, which the
  batch holds at the same time because source execution is a fixed point over
  every file.
- The last column is the mean of Netdata's `system.cpu` total over the
  seconds of each arm's runs. Other work ran on the host during the job. This
  record does not separate the effect of that load on the times from other
  causes; the earlier runs below have no host telemetry to compare with.

Earlier runs, kept as history: `ecd0461` (job `f63ZnFZjuvX`) gave 20.22 s to
1.34 s wall and 841 MiB to 493 MiB; `1ce1f3a` (job `f63skGMtP7u`), before the
pinned launch, gave 19.62 s to 1.38 s wall, 19.56 s to 3.36 s CPU and 841 MiB
to 493 MiB.

## In-process profile (cProfile)

One profiled census per side, in the same job: `before.prof` (base, Python)
and `after.prof` (this commit, port pinned), with the top 15 functions by
cumulative time in `before.cumulative.txt` and `after.cumulative.txt`.

| Side | Function calls | Profiled time | Largest costs |
|---|---|---|---|
| before | 40,586,711 | 36.68 s | `ast.parse` ×1269 12.56 s; `source_execution_modules` 11.32 s; `_Scanner.scan` ×1269 10.21 s; `_children` 7.23 s; `_nodes` 6.91 s |
| after | 322,310 | 1.94 s | `scan_files` 1.5136 s: `_rust_scan` 1.4863 s, of which `subprocess.run` 1.4601 s waiting for the binary |

In `after.prof`, `_rust_binary` (path walk, checks, read and SHA-256 of the
binary) has 0.0120 s cumulative time, and `_sealed` (the sealed copy, called
inside `_rust_scan`) has 0.0017 s. `_check_reply` has 0.0068 s. The profiled
times include the profiler's own cost, so they are higher than the timed runs.

## Host telemetry (Netdata)

`curl -s -o netdata-system.cpu.json
"http://127.0.0.1:19999/api/v1/data?chart=system.cpu&after=1796262475&before=1796262792&points=317&format=json"`
covers the job from `t_run` to `t_cleanup` of `status.json`, one point per
second, untruncated. The file is in the job directory
(`sha256 f3f153c71d3bd431390019ea83935ad8aa11451a62e0171964af55432b923973`,
317 rows). Over the job window, the sum of the `system.cpu` dimensions on
dl380g10 was 76.3 % on average and 95.7 % at most.

## Parity on the same commit

The verification job `f64CQBiVbyR` on the same commit ran the census parity
tests:
`parity: files=1269 rust_sha256=dbe5c6e15379def95042f66729a017125fd4c4cb0c5f645614e9f26d5b379a3c
python_sha256=dbe5c6e15379def95042f66729a017125fd4c4cb0c5f645614e9f26d5b379a3c`.
The hash is over repository-relative paths, so any checkout of this commit
gives the same value. The visit-order test (calls and scope bindings of every
file) also passed. The port declined no file. The hash covers the
repository's own files, so it changes with every commit that changes a
scanned file; on each commit both sides give the same value.

## What this record does not measure

- `tools/bazel/evidence.py` calls the Python functions directly. Its cost did
  not change and is not measured here.
- Only x86_64 was measured. The arm64 Sparks were not measured.
- Bazel does not build the crate, so a Bazel or BuildBuddy test run uses the
  Python route and skips the parity tests.
