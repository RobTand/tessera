# tessera-wire-rs: which wire ops the Rust engine serves (#2255)

Date: 2026-12-03. Host: dl380g10 (Intel Xeon Gold 6230, **no SHA extensions**), Flux, one core per run.
Python: 3.12.11 (`/home/rob/venvs/pq-cpu312`). Rust: 1.99.1. Library: `libtessera_wire_rs.so`,
SHA-256 `dce8a9072c57046001c67cdc7cdd31d974a5a00385ceab02e48808c5056e6559`, built from `6065a5cfa`.
The rebase onto `5f34dadca` (`ba0220ee0`) changed no file in the crate, so the same build applies.

These are CPU wall-time measurements of host code. They are not a served result, and no wire byte moves.

## Method

One script (`bench.py`, kept with the receipts) times each op through its public API: best of 5 repeats,
median recorded beside it. It also writes `cProfile` output for three consumers, `getrusage`, and
`/usr/bin/time -v`. The payload reads Netdata `system.cpu` (`/api/v1/data?chart=system.cpu&after=-120&format=json`)
before and after the run. Three runs:

| Run | Flux job | Tree | Engine | CPU set |
|---|---|---|---|---|
| before | `f63ZRS5nrdD` | `5c2a34429` (master) | Python | 10,50 |
| after, unset | `f63md5XY6AB` | `6065a5cfa` | Python (default) | 34,74 |
| after, rust | `f63mcw1rDKM` | `6065a5cfa` | Rust, pinned | 10,50 |

Receipts: `/mnt/shared/flux-jobs/tessera-2255-{base-LAao3c9p,afterunset-tOxAYitV,after-MuX5D2e5}/`
(`bench.json`, `bench.json.profile.txt`, `bench.stderr`, `netdata-{before,after}.json`).

**Host load was not equal.** Netdata mean user CPU over the 120 s window was 40-42% for the before run and
62-68% for both after runs (system 10-11%, iowait under 1% in all three). Ops that this change does not touch
(`hashlib` 64 MiB: 177 ms before, 197 ms after-unset, 191 ms after-rust) read about 10% slower in the after
runs. Compare the two after runs with each other for the effect of the engine, and read the before column as a
less loaded host.

## Results (best wall time)

| Op | Before | After, unset | After, rust | Rust vs unset |
|---|---:|---:|---:|---:|
| `scale_codec.classification_census(0)` | 1131.8 ms | 1220.2 ms | 3.71 ms | x329 |
| `scale_codec.legal_set_digest(0)` | 1111.6 ms | 1234.2 ms | 0.555 ms | x2224 |
| `calculator.terminal_rate(512, 4096, 4096)` | 5.12 ms | 5.60 ms | 3.72 ms | x1.51 |
| `calculator.terminal_rate(512, 4096, 16384)` | 20.25 ms | 23.03 ms | 14.58 ms | x1.58 |
| `container.parse` (7.36 MB artifact, 4096x4096) | 39.2 ms | 42.1 ms | 41.8 ms | Python both |
| `container.serialize` (same) | 61.3 ms | 70.3 ms | 61.7 ms | Python both |
| `container.verify_plane_region` (same) | 36.7 ms | 38.7 ms | 38.2 ms | Python both |
| `canonical.digest` 100 B / 1 MiB | 2.17 us / 2.89 ms | 2.3 us / 3.35 ms | 2.1 us / 3.17 ms | Python both |
| `canonical.encode_uint` / `decode_uint` | 1.01 / 1.16 us | 1.0 / 1.2 us | 1.0 / 1.5 us | Python both |
| `trellis.body_bits` | 0.175 us | 0.17 us | 0.19 us | Python both |
| `trellis.replayable_codes()` | 6.0 us | 7.2 us | 6.8 us | Python both |

Whole-script resource use: peak RSS 130,720 / 130,736 / 130,984 KiB; user CPU 62.7 / 71.8 / 42.8 s
(before / after-unset / after-rust). CPU time equals wall time for every op the engine serves (one thread).

Profile, `terminal_rate(512, 4096, 16384)`: before, 49,152 `body_bits` calls; after-rust, 66 `body_bits_sum`
calls (8 ms of 67 ms under the profiler). The rest of the time is Python validation that stays in Python:
16,384 `completion_capacity` calls, `bresenham_rate_schedule` and the calculator's own generator.
Profile, `legal_set_digest`: before, 65,536 `classify_group` calls and 4.4 s under the profiler; after-rust,
one `_call` and one OpenSSL SHA-256.

## Why the other ops stay in Python

**The `ctypes` floor.** A call to libc `abs` through `ctypes` costs 0.42 us; `memcmp` with two `bytes` and a
length costs 0.72 us. `body_bits` (0.175 us) costs less than the floor. `encode_uint` and `decode_uint` (1.0-1.2
us) would need an output buffer and two or more arguments, which is at or above their own cost.
`replayable_codes` builds `ConvCode` objects, which only Python can build. `canonical.digest` at 100 B (2.2 us)
would pay a configuration read, five arguments and a 32-byte buffer for at most a few tenths of a microsecond.
These are **bounds from the floor, not measured native ops**: no native version of them was written.

**SHA-256 throughput** (Flux job `f63a8tYN4Q7`, 64 MiB buffer, same host, receipt
`/mnt/shared/flux-jobs/tessera-2255-shaprobe-TWVO5QLH/probe.txt`):

| Implementation | MiB/s |
|---|---:|
| CPython `hashlib` (OpenSSL) | 324.5 |
| `ring` 0.17 | 277.4 / 301.1 |
| `sha2` 0.10 | 152.6 / 154.8 |

`container.parse`, `serialize` and `verify_plane_region` spend their time in SHA-256 (two streams over the region,
already on two threads, with the GIL released). A native batch verifier would hash more slowly on this host, so
none is shipped. The same applies to `canonical.digest` on large payloads and to the plane hashes in
`layout.build_planes`. A host with SHA extensions could change this; that was not measured.

## Parity and RED evidence

`tests/test_wire_rs_parity.py`, 40 tests, runs in every session and skips nothing. With the library it compares
5 clips of the full 65,536-word census, 4,000 seeded `body_bits_sum` cases (1,742 in the engine's domain, all
served; the rest are refused and run the reference), and 5 `terminal_rate` shapes against the forced-Python
path. It counts the engine calls that returned OK: 0 when unset, every in-domain case when set.

Flux job `f63mckzh4rB` (`/mnt/shared/flux-jobs/tessera-2255-mutants-czs883oF/summary.txt`):
- Pre-fix (`5c2a34429` plus this test file): `E ImportError: cannot import name '_wire_rs' from 'tessera'`.
- Control (unmutated, with the library): 40 passed.
- 12 mutants, each RED: the 480 NaN pattern made legal (4 failed); BODY bits off by one per symbol (5);
  subnormal shift off by one (4); pin format unchecked (8); a defect status read as a refusal (1); symlinks
  followed (1); no regular-file check (1); configuration change ignored (1); `rust` mode without a library
  accepted (2); input eligibility checked before configuration (8); layout hook dropped (4); `bool` clip served (1).

Targeted suites (Flux job `f63gnLdc3no`, `6065a5cfa`, x86, 4 workers): 20 files, 504 passed / 91 skipped in
both modes (unset and rust). The skip reasons, verbatim: "the encoder is a CUDA path", "the kernel lane is a CUDA
path", "needs a CUDA device", "could not import 'triton'", and one "box artifact absent" in `test_slice_unit.py`.
No test in `test_wire_rs_parity.py` skips. This is a CPU population; it covers no CUDA-gated test.

## Not measured

- Hosts with SHA extensions, aarch64 (GB10), and the RDNA boxes.
- Any served result: this change moves no byte, so served KL is not in question.
