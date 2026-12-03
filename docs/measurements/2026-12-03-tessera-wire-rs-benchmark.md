# tessera-wire-rs: which wire ops the Rust engine serves (#2255)

Date: 2026-12-03. Host: dl380g10 (Intel Xeon Gold 6230, **no SHA extensions**), Flux, one core per run.
Python: 3.12.11 (`/home/rob/venvs/pq-cpu312`). Rust: 1.99.1. Final library (ABI 2): `libtessera_wire_rs.so`,
SHA-256 `3e18c300fee2764b01169a731e8f63a4a6768db71a0779f309b38790bfcf8378`, built from `c91346b03`.

These are CPU wall-time measurements of host code. They are not a served result, and no wire byte moves.

## Outcome

- **Native:** the class of all 65,536 S6b words behind `scale_codec.classification_census` and
  `legal_set_digest`. Today only tests call these two functions.
- **Python, faster than before:** the BODY plane's bit count. `trellis.body_bits_total` is a closed form, and
  `layout` uses it. A native version was built, measured slower than the closed form, and removed.
- **Python, unchanged:** every SHA-256 path (`container`, `canonical.digest`, `layout.build_planes`), the varint
  codec, `trellis.body_bits` and `replayable_codes`. There is no native batch verifier.

## The A/B (one job, one CPU set, sequential)

Flux job `f646BrdontF`, CPU set 19,59. Order: master (`5f34dadca`), final unset, final rust, then all three again.
Receipts: `/mnt/shared/flux-jobs/tessera-2255-ab2-uGR98ony/` (`{base,unset,rust}{1,2}.json`, `.log` with
`/usr/bin/time -v`, `netdata-{before,after}.json`). Netdata `system.cpu` mean over 120 s: user 56.5% / 58.4%,
system 14.1% / 11.0%, iowait 2.6% / 1.0% (before / after the job). Best of 5 repeats; both passes shown.

| Op | master | final, unset | final, rust |
|---|---:|---:|---:|
| `classification_census(0)` | 1196.0 / 1171.7 ms | 1048.3 / 1086.5 ms | 4.19 / 3.80 ms |
| `legal_set_digest(0)` | 1115.0 / 1110.0 ms | 1139.6 / 1088.4 ms | 0.584 / 0.558 ms |
| `terminal_rate(512, 4096, 16384)` | 22.40 / 21.69 ms | 11.35 / 11.30 ms | 13.08 / 11.43 ms |
| `terminal_rate(512, 4096, 4096)` | 5.11 / 5.58 ms | 2.87 / 2.88 ms | 2.90 / 2.89 ms |
| BODY sum, 16,384 columns: per-column generator | 3.25 / 3.32 ms | 3.52 / 3.35 ms | 3.66 / 3.28 ms |
| BODY sum: closed form (`body_bits_total`) | - | 0.122 / 0.122 ms | 0.126 / 0.123 ms |
| control: `hashlib` 16 MiB | 48.2 / 48.2 ms | 47.3 / 52.5 ms | 50.8 / 45.5 ms |
| control: 4,096 `canonicalise_group` | 10.0 / 10.4 ms | 9.5 / 10.5 ms | 14.2 / 10.0 ms |

Peak RSS 50,224 / 50,960 / 50,932 KiB; wall time of one pass 38.7 / 38.1 / 25.0 s.

The native BODY sum (ABI 1, `twr_body_bits_sum`) measured **1.04 / 1.02 ms** for the same 16,384-column schedule
(Flux job `f63seoRouzP`, `/mnt/shared/flux-jobs/tessera-2255-ab-fqMVjxCL/`): faster than the generator, but 8x
slower than the closed form, because the eligibility checks and the `array` marshalling cost more than the sum. It
was removed.

## Profiles

`cProfile` of `terminal_rate(512, 4096, 16384)`:
- master (Flux `f63ZRS5nrdD`, `/mnt/shared/flux-jobs/tessera-2255-base-LAao3c9p/bench.json.profile.txt`):
  197,285 calls, 49,152 of them to `body_bits`.
- final, rust (Flux `f646C1p3M43`, `/mnt/shared/flux-jobs/tessera-2255-after2-Iyehsa87/bench.json.profile.txt`):
  99,113 calls, none to `body_bits`. The rest is Python validation that this change leaves alone: 16,384
  `completion_capacity` calls, `bresenham_rate_schedule` and the calculator's own generator.

`cProfile` of `legal_set_digest(0)`: master, 8,174,570 calls in 4.4 s (65,536 `classify_group`, Fraction
arithmetic); final rust, 40 calls: one `_call` and one OpenSSL SHA-256.

## Why the other ops stay in Python

**The `ctypes` floor** (Flux `f63ZRS5nrdD`): a call to libc `abs` costs 0.42 us; `memcmp` with two `bytes` and a
length costs 0.72 us. `body_bits` (0.175 us) costs less than the floor. `encode_uint` and `decode_uint` (1.0-1.2 us)
would need an output buffer and two or more arguments, which is at or above their own cost. `replayable_codes` builds
`ConvCode` objects, which only Python can build. `canonical.digest` at 100 B (2.2 us) would pay a configuration read,
five arguments and a 32-byte buffer for at most a few tenths of a microsecond. These are **bounds from the floor, not
measured native ops**: no native version of them was written.

**SHA-256 throughput** (Flux `f63a8tYN4Q7`, 64 MiB, same host, receipt
`/mnt/shared/flux-jobs/tessera-2255-shaprobe-TWVO5QLH/probe.txt`):

| Implementation | MiB/s |
|---|---:|
| CPython `hashlib` (OpenSSL) | 324.5 |
| `ring` 0.17 | 277.4 / 301.1 |
| `sha2` 0.10 | 152.6 / 154.8 |

`container.parse` (7.36 MB artifact: 39.2 ms on master, 41.9 ms final), `serialize` and `verify_plane_region` spend
their time in SHA-256, already on two threads with the GIL released. A native verifier would hash more slowly on
this host. **Hosts with SHA extensions and aarch64 (GB10), where `container.parse` is hot, were not measured.**

## Parity and RED evidence

`tests/test_wire_rs_parity.py` (39 tests) and `tests/test_body_bits_total.py` (2 tests) run in every pytest
session and skip nothing. The census parity compares 5 clip exponents of the full 65,536-word table with the
Python reference and counts the engine calls that returned OK: 0 unset, all of them with the library. The closed
form is compared with the per-column sum on 4,000 seeded cases, by type, value and error. The fuzz found one real
divergence before the commit: with `nan` beside `10**4300` at zero positions, `sum(rates)` raised where the
per-column products do not. The closed form now defers to the per-column sum there.

Flux jobs `f646BiFXrT9` and `f648E9ee6VV` (`/mnt/shared/flux-jobs/tessera-2255-{mutants2-Fn0rlCps,m13-NfCxtilx}/`):
- Pre-fix (merge base `5f34dadca` plus the two test files):
  `E   ImportError: cannot import name '_wire_rs' from 'tessera'` and
  `E   ImportError: cannot import name 'body_bits_total' from 'tessera.trellis'`.
- Control (`c91346b03`, with the library): 41 passed.
- 16 mutants, each RED: 480 NaN pattern legal; subnormal shift off by one; pin format unchecked; a non-OK status
  accepted; symlinks followed; no regular-file check; configuration change ignored; `rust` mode without a library;
  eligibility checked before configuration; `bool` clip served; closed form off by one per column; closed-form
  overflow not deferred; ABI unchecked; missing symbol not wrapped; census ordinals swapped.

Targeted suites (Flux `f63xHmXziij`, `c91346b03`, x86, 4 workers): 25 files, 656 passed / 106 skipped in both modes
(unset and rust). Skip reasons are the files' CUDA paths ("the encoder is a CUDA path", "the kernel lane is a CUDA path", "needs a CUDA device", "no CUDA device"),
"could not import 'triton'", and one "box artifact absent". This is a CPU population; it covers no
CUDA-gated test.

## Not measured

- Hosts with SHA extensions, aarch64 (GB10), and the RDNA boxes.
- Any served result: this change moves no byte, so served KL is not in question.
