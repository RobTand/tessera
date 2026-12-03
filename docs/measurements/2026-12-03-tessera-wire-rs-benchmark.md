# tessera-wire-rs: which wire ops the Rust engine serves (#2255)

Date: 2026-12-03. Host: dl380g10 (Intel Xeon Gold 6230, **no SHA extensions**), Flux, one core per run.
Python: 3.12.11 (`/home/rob/venvs/pq-cpu312`). Rust: 1.99.1. Final library (ABI 2): `libtessera_wire_rs.so`,
SHA-256 `b04d36a53957b8ed93c8f2cdbbf3f163840003e28d4f8e3852e9ad9b5097e02f`, built from `abd0f16be` (Flux
`f658QeMEgXH`). The crate has not changed since that commit.

These are CPU wall-time measurements of host code. They are not a served result, and no wire byte moves.

## Outcome

- **Native, opt-in by `tessera._wire_rs.enable()`:** the class of all 65,536 S6b words behind
  `scale_codec.classification_census` and `legal_set_digest`. Today only tests call these two functions.
  `scale_codec` holds a registration hook and imports nothing native, because `tessera.serving` reaches it
  (`tests/test_serving_native_extensions.py`).
- **Python, faster than before:** the BODY plane's bit count. `trellis.body_bits_total` is a closed form for exact
  `int` schedules, and `layout` uses it. A native version was built, measured slower, and removed.
- **Python, unchanged:** every SHA-256 path (`container`, `canonical.digest`, `layout.build_planes`), the varint
  codec, `trellis.body_bits` and `replayable_codes`. There is no native batch verifier.

## The A/B (one job, one CPU set, sequential)

Flux job `f65F5SrvgVu`, CPU set 14,54. Measured sources: master `5f34dadca` ("master") and branch `19580a821`
("final"). Order: master, final with no engine, final after `enable()` (it returned `True`), then all three again.
Receipts: `/mnt/shared/flux-jobs/tessera-2255-ab4-ZwjZS39S/` (`{base,unset,rust}{1,2}.json`, `.log` with
`/usr/bin/time -v`, `netdata-{before,after}.json`). Best of 5 repeats; both passes shown.

Netdata `system.cpu`, 120 one-second samples each:

| Window (UTC) | user | system | iowait |
|---|---:|---:|---:|
| 04:04:44-04:06:43 (before the first arm) | 49.8% | 16.7% | 8.91% |
| 04:08:07-04:10:06 (overlaps the second, third and later arms) | 43.7% | 12.7% | 1.37% |

| Op | master | final, no engine | final, `enable()` |
|---|---:|---:|---:|
| `classification_census(0)` | 1326.3 / 1078.9 ms | 1513.2 / 1134.8 ms | 3.61 / 3.74 ms |
| `legal_set_digest(0)` | 1090.1 / 1037.6 ms | 1172.7 / 1038.0 ms | 0.438 / 0.544 ms |
| `terminal_rate(512, 4096, 16384)` | 20.46 / 21.22 ms | 12.84 / 13.07 ms | 13.74 / 13.67 ms |
| `terminal_rate(512, 4096, 4096)` | 5.85 / 5.32 ms | 3.36 / 3.28 ms | 3.22 / 3.33 ms |
| BODY sum, 16,384 columns: per-column generator | 3.29 / 4.87 ms | 3.52 / 3.09 ms | 3.21 / 3.19 ms |
| BODY sum: `body_bits_total` | - | 0.767 / 0.733 ms | 0.707 / 0.724 ms |
| control: `hashlib` 16 MiB | 47.5 / 54.9 ms | 49.5 / 49.8 ms | 47.1 / 47.2 ms |

Peak RSS, maximum of the two passes per arm: master 49,604 KiB, final with no engine 49,596 KiB, final after
`enable()` 49,584 KiB.

`body_bits_total` checks that every element is exactly `int` before it takes the closed form (review R13 v1). That
check is most of its 0.71-0.77 ms; the bare closed form measured 0.12-0.15 ms in the same job.

Earlier A/Bs on the same host gave the same ordering. Flux `f64YggMsaHD` (`e26466b97`, library `7566a94e`): census
3.73 / 6.67 ms native. Flux `f646BrdontF` (`c91346b03`, when the environment alone selected the engine): census
4.19 / 3.80 ms, `legal_set_digest` 0.584 / 0.558 ms. Receipts are under `/mnt/shared/flux-jobs/tessera-2255-ab{3,2}-*/`.

The native BODY sum (ABI 1, `twr_body_bits_sum`) measured **1.04 / 1.02 ms** for the same 16,384-column schedule
(Flux `f63seoRouzP`, tree `9c2257628` with the library built from `6065a5cfa`,
`/mnt/shared/flux-jobs/tessera-2255-ab-fqMVjxCL/`). It was
removed.

## Profiles

`cProfile` of `terminal_rate(512, 4096, 16384)`:
- master (Flux `f63ZRS5nrdD`, `5c2a34429`, `/mnt/shared/flux-jobs/tessera-2255-base-LAao3c9p/bench.json.profile.txt`):
  197,285 calls, 49,152 of them to `body_bits`.
- `c91346b03` (Flux `f646C1p3M43`, `/mnt/shared/flux-jobs/tessera-2255-after2-Iyehsa87/bench.json.profile.txt`):
  99,113 calls, none to `body_bits`. The rest is Python validation that this change leaves alone: 16,384
  `completion_capacity` calls, `bresenham_rate_schedule` and the calculator's own generator.

`cProfile` of `legal_set_digest(0)`: master, 8,174,570 calls in 4.4 s (65,536 `classify_group`, Fraction
arithmetic); with the engine (`c91346b03`), 40 calls: one `_call` and one OpenSSL SHA-256.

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

`container.parse` (7.36 MB artifact: 39.2 ms on `5c2a34429`), `serialize` and `verify_plane_region` spend their time
in SHA-256, already on two threads with the GIL released. A native verifier would hash more slowly on this host.
**Hosts with SHA extensions and aarch64 (GB10), where `container.parse` is hot, were not measured.**

## Parity and RED evidence

`tests/test_wire_rs_parity.py` (78 tests) and `tests/test_body_bits_total.py` (4 tests) run in every pytest
session and skip nothing. The census parity opts in with `enable()`, compares 5 clip exponents of the full
65,536-word table with the Python reference, and counts the engine calls that returned OK: 0 with no library, all of
them with one. The closed form is compared with the per-column sum on 4,000 seeded cases, by type, value and error,
plus an `int` subclass with its own `__rmul__` and a lazy schedule that raises after its first rate.

**Pre-fix failures.** On `fbbc40b65`, when `scale_codec` imported `_wire_rs` (Flux `f64J2FuTvto`),
`test_every_native_load_reachable_from_serving_is_declared` failed with
`cannot statically read the module name at [{'module': 'tessera._wire_rs', 'line': 118, 'name': None}]`, and
`test_collection_probe` failed with it. On `4e8be9364` with this branch's tests (Flux `f658QVzSjNX`), 13 tests failed:
`test_issue_refs` (`RobTand/tessera#2255` resolves to nothing); the two interrupt tests (`OSError: [Errno 9] Bad file
descriptor` during the walk, a leaked leaf at the final parent close); the sealed-memfd test (dlopen saw a
`mkdtemp` path); both read-fault tests (bare `OSError: [Errno 5] injected fault`); the NUL test (bare
`ValueError: open: embedded null character in path`); four registration tests (`DID NOT RAISE TypeError`); the `int`
subclass test (`assert 16 == 56`); and the lazy-schedule test (`AssertionError: drew a second rate`).

**Mutants** (Flux `f65F5JRgmW7`, `19580a821`, `/mnt/shared/flux-jobs/tessera-2255-mutants4-GGyjqHjE/summary.txt`):
- Pre-fix (merge base `220aa4b9c` plus the two test files): `ImportError` for `_wire_rs` and `body_bits_total`.
- Control (with the library; parity, closed form and serving-extension files): 179 passed.
- 30 mutants, each RED. Engine: 480 NaN pattern legal; subnormal shift off by one; census ordinals swapped. FFI
  (`cargo test`): alignment, address wrap and `isize::MAX` bound each unchecked. Bridge: pin format unchecked; a
  non-OK status accepted; final component or a parent directory followed through a symlink; no regular-file check;
  configuration change ignored; `rust` mode without a library; eligibility before configuration; `bool` clip served;
  ABI unchecked; missing symbol unwrapped; first load outside the lock; `enable()` registers nothing; `scale_codec`
  imports `_wire_rs` (the serving scan fails); memfd not sealed; memfd closed after the load; leaf leaked when the
  final parent close raises; the walk closes the new directory; NUL accepted; read fault unwrapped; a non-callable
  engine registers. Closed form: off by one per column; taken for `int` subclasses; taken for iterators.

The `MaybeUninit` output change has no pre-fix failure line: it fixes the unsafe contract, not observable behavior.

**Targeted suites** (Flux `f658QeMEgXH`, `abd0f16be`, x86, 4 workers): 13 files (parity, closed form, serving
extensions, collection probe, issue refs, doc claims, scale codec, Bazel build, layout extents, calculator, graph
impact, directory-read census, byte baseline), 373 passed / 2 skipped in both modes (no library, and with the
library configured). Skip reason, verbatim, both: "TESSERA_SRCDEPS_RS names no tessera-srcdeps-rs binary". This is a
CPU population; it covers no CUDA-gated test.

## Not measured

- Hosts with SHA extensions, aarch64 (GB10), and the RDNA boxes.
- Any served result: this change moves no byte, so served KL is not in question.
