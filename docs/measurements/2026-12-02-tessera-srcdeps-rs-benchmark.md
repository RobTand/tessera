# tessera-srcdeps-rs: full-repository scan, before and after (#2239)

This record gives the cost of the repository scan that the directory-read
census runs (`source_dependencies.scan_files`, 1269 tracked Python files).
It compares the Python reference with the Rust port in
`rust/crates/tessera-srcdeps-rs`. All values are measured. Nothing is
estimated.

## Receipt

| Item | Value |
|---|---|
| Commit measured | `1ce1f3a6a6e0610dcad09118892d88f49405a14b` |
| Base (before) | `253b5fdc796b5d38b65e632b96d41d604831e812` (`master` at branch point) |
| Flux job | `f63skGMtP7u`, receipts in `/mnt/shared/flux-jobs/tessera-2239-bench2` |
| Host and shape | dl380g10, x86_64, 4 cores (8 logical CPUs: `15,17-19,55,57-59`), 6 GiB |
| Toolchain | rustc 1.99.1, CPython 3.12.11 (`/home/rob/venvs/pq-cpu312`) |
| Command | `BASE=253b5fd… RUNS=5 bash rust/crates/tessera-srcdeps-rs/bench.sh` in `flux.sh bench2` |
| Runs | 5 per arm, interleaved |

`/usr/bin/time` gives wall time, CPU time (user + system) and peak RSS. The
table gives the median of each, and the range of the wall time. For a Python
process that starts the binary, the peak RSS is the larger of the two
processes, not their sum.

## Result

| Arm | What runs | Wall (median, range) | CPU | Peak RSS |
|---|---|---|---|---|
| base-python | the census on the base commit | 19.62 s (17.69-21.77) | 19.56 s | 841 MiB |
| branch-python | the census on this commit, `TESSERA_SRCDEPS_RS` unset | 18.86 s (18.16-21.40) | 18.75 s | 843 MiB |
| branch-rust | the census on this commit, `TESSERA_SRCDEPS_RS` set | 1.38 s (1.25-1.58) | 3.36 s | 493 MiB |
| binary-jobs1 | the binary alone, 1 worker thread | 2.32 s (2.25-2.73) | 2.31 s | 493 MiB |
| binary-jobs8 | the binary alone, 8 worker threads | 1.05 s (0.98-1.15) | 3.04 s | 493 MiB |

- The census through the port is 14 times faster in wall time (19.62 s to
  1.38 s). It uses 5.8 times less CPU time (19.56 s to 3.36 s) and 41 % less
  peak memory (841 MiB to 493 MiB).
- On one thread, the binary uses 8.5 times less CPU time than the Python
  reference (2.31 s against 19.56 s).
- The Python route on this commit costs the same as the base, inside the
  run-to-run range. The `scan_files` refactor added no measurable cost.
- All 15 census runs give the same census: `modules=117 sites=169`. That
  count is before the vendored-scanner exemption, which the census test then
  applies. All 10 binary runs give the same reply bytes
  (`sha256 07353f7a25b1c1068f5d083a8742e3905a83af1cfba1d0743d4f9913415cb9f1`).
  The reply holds absolute paths, so this hash is valid only for this job's
  checkout.
- The binary's peak RSS is the lowered trees of all 1269 files, which the
  batch holds at the same time because source execution is a fixed point over
  every file.
- An earlier run on `ecd0461` (job `f63ZnFZjuvX`) gave the same result:
  20.22 s to 1.34 s wall, 841 MiB to 493 MiB.

## Parity on the same commit

The verification job `f63qatkvyqh` on the same commit ran the census parity
tests:
`parity: files=1269 rust_sha256=61dd254ea9b9b6a143b13e95c62887664e9f1d01b820509c8d743bfb7f94e0a5
python_sha256=61dd254ea9b9b6a143b13e95c62887664e9f1d01b820509c8d743bfb7f94e0a5`.
The hash is over repository-relative paths, so any checkout of this commit
gives the same value. The visit-order test (calls and scope bindings of every
file) also passed. The port declined no file.

## What this record does not measure

- `tools/bazel/evidence.py` calls the Python functions directly. Its cost did
  not change and is not measured here.
- Only x86_64 was measured. The arm64 Sparks were not measured.
- Bazel does not build the crate, so a Bazel or BuildBuddy test run uses the
  Python route and skips the parity tests.
