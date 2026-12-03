# tessera-srcdeps-rs: full-repository scan, before and after (#2239)

This record gives the cost of the repository scan that the directory-read
census runs (`source_dependencies.scan_files`, 1269 tracked Python files).
It compares the Python reference with the Rust port in
`rust/crates/tessera-srcdeps-rs`. All values are measured. Nothing is
estimated.

## Receipt

| Item | Value |
|---|---|
| Commit measured | `ecd0461373b0c36d035b9ceaf499d09ae927af14` |
| Base (before) | `253b5fdc796b5d38b65e632b96d41d604831e812` (`master` at branch point) |
| Flux job | `f63ZnFZjuvX`, receipts in `/mnt/shared/flux-jobs/tessera-2239-bench1` |
| Host and shape | dl380g10, x86_64, 4 cores (8 logical CPUs: `11-13,18,51-53,58`), 6 GiB |
| Toolchain | rustc 1.99.1, CPython 3.12.11 (`/home/rob/venvs/pq-cpu312`) |
| Command | `BASE=253b5fd… RUNS=5 bash rust/crates/tessera-srcdeps-rs/bench.sh` in `flux.sh bench1` |
| Runs | 5 per arm, interleaved; the table gives the median and the wall-clock range |

`/usr/bin/time` gives wall time, CPU time (user + system) and peak RSS. For a
Python process that starts the binary, the peak RSS is the larger of the two
processes, not their sum.

## Result

| Arm | What runs | Wall (median, range) | CPU | Peak RSS |
|---|---|---|---|---|
| base-python | the census on the base commit | 20.22 s (18.40-20.88) | 20.19 s | 841 MiB |
| branch-python | the census on this commit, `TESSERA_SRCDEPS_RS` unset | 19.59 s (17.61-21.40) | 19.50 s | 843 MiB |
| branch-rust | the census on this commit, `TESSERA_SRCDEPS_RS` set | 1.34 s (1.25-1.46) | 3.24 s | 493 MiB |
| binary-jobs1 | the binary alone, 1 worker thread | 2.25 s (2.17-2.54) | 2.23 s | 493 MiB |
| binary-jobs8 | the binary alone, 8 worker threads | 1.07 s (1.02-1.35) | 3.03 s | 493 MiB |

- The census through the port is 15 times faster in wall time (20.22 s to
  1.34 s). It uses 6.2 times less CPU time (20.19 s to 3.24 s) and 41 % less
  peak memory (841 MiB to 493 MiB).
- On one thread, the binary is 9 times faster than the Python reference in
  CPU time (2.23 s against 20.19 s).
- The Python route on this commit costs the same as the base. The
  `scan_files` refactor added no measurable cost.
- Every arm gives the same census: `modules=117 sites=169`. That count is
  before the vendored-scanner exemption, which the census test then applies.
  Every binary run gives the same reply bytes
  (`sha256 a38ac599d8bb7b01f4121bfeadf20f6c53ddf9092c73f7389d95a1a775156169`).
- The binary's peak RSS is the lowered trees of all 1269 files, which the
  batch holds at the same time because source execution is a fixed point over
  every file.

## Parity on the same commit

The same job ran the census parity tests:
`parity: files=1269 rust_sha256=9182a54176d1dd56993f847032b84ea93d526e9a23c81a9c32345692adeef5f3
python_sha256=9182a54176d1dd56993f847032b84ea93d526e9a23c81a9c32345692adeef5f3`.
The hash is over repository-relative paths, so any checkout of this commit
gives the same value. The visit-order test (calls and scope bindings of every
file) also passed. The port declined no file.

## What this record does not measure

- `tools/bazel/evidence.py` calls the Python functions directly. Its cost did
  not change and is not measured here.
- Only x86_64 was measured. The arm64 Sparks were not measured.
- Bazel does not build the crate, so a Bazel or BuildBuddy test run uses the
  Python route and skips the parity tests.
