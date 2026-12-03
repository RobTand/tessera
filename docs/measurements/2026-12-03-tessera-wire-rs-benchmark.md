# tessera-wire-rs: which wire ops the Rust engine serves (#2255)

Date: 2026-12-03. Host: dl380g10 (Intel Xeon Gold 6230, **no SHA extensions**), Flux, one core per run.
Python: 3.12.11 (`/home/rob/venvs/pq-cpu312`). Rust: 1.99.1. Final library (ABI 2): `libtessera_wire_rs.so`,
SHA-256 `7566a94e41d856543fbb5ec2a1c15f12921fc98479d2429e228b3a072fb5c004`, built from `e26466b97` (Flux
`f64QGF81Ars`; the same bytes as the build of `16a5f3886`, whose crate is identical).

These are CPU wall-time measurements of host code. They are not a served result, and no wire byte moves.

## Outcome

- **Native, opt-in by `tessera._wire_rs.enable()`:** the class of all 65,536 S6b words behind
  `scale_codec.classification_census` and `legal_set_digest`. Today only tests call these two functions.
  `scale_codec` holds a registration hook and imports nothing native, because `tessera.serving` reaches it
  (`tests/test_serving_native_extensions.py`).
- **Python, faster than before:** the BODY plane's bit count. `trellis.body_bits_total` is a closed form, and
  `layout` uses it. A native version was built, measured slower than the closed form, and removed.
- **Python, unchanged:** every SHA-256 path (`container`, `canonical.digest`, `layout.build_planes`), the varint
  codec, `trellis.body_bits` and `replayable_codes`. There is no native batch verifier.

## The A/B (one job, one CPU set, sequential)

Flux job `f64YggMsaHD`, CPU set 0,40. Order: master (`5f34dadca`), final tree with no engine, final tree after
`enable()` (it returned `True`), then all three again. Receipts: `/mnt/shared/flux-jobs/tessera-2255-ab3-LYLb3ZkQ/`
(`{base,unset,rust}{1,2}.json`, `.log` with `/usr/bin/time -v`, `netdata-{before,after}.json`). Netdata
`system.cpu` mean over 120 s: user 60.6% / 68.4%, system 13.7% / 13.6%, iowait 0.6% / 1.0% (before / after the job).
The host was busy, so the passes differ by up to 30%; read both. Best of 5 repeats.

| Op | master | final, no engine | final, `enable()` |
|---|---:|---:|---:|
| `classification_census(0)` | 1292.5 / 1198.3 ms | 1274.4 / 1186.2 ms | 3.73 / 6.67 ms |
| `legal_set_digest(0)` | 1224.9 / 1149.0 ms | 1332.4 / 1508.3 ms | 0.889 / 1.012 ms |
| `terminal_rate(512, 4096, 16384)` | 20.39 / 26.78 ms | 11.30 / 11.36 ms | 14.30 / 10.98 ms |
| `terminal_rate(512, 4096, 4096)` | 5.60 / 5.92 ms | 4.28 / 3.78 ms | 3.35 / 3.43 ms |
| BODY sum, 16,384 columns: per-column generator | 3.67 / 4.15 ms | 3.34 / 3.90 ms | 4.43 / 3.60 ms |
| BODY sum: `body_bits_total` | - | 0.135 / 0.148 ms | 0.130 / 0.148 ms |
| control: `hashlib` 16 MiB | 49.5 / 51.4 ms | 54.8 / 49.6 ms | 52.7 / 60.9 ms |

Peak RSS 50,256 / 50,260 / 50,296 KiB.

An earlier A/B on a quieter host gave the same picture (Flux `f646BrdontF`, `c91346b03`, when the environment alone
selected the engine; `/mnt/shared/flux-jobs/tessera-2255-ab2-uGR98ony/`): census 1196 / 1172 ms to 4.19 / 3.80 ms,
`legal_set_digest` 1115 / 1110 ms to 0.584 / 0.558 ms, `terminal_rate` 16,384 columns 22.40 / 21.69 ms to
11.35 / 11.30 ms with no engine.

The native BODY sum (ABI 1, `twr_body_bits_sum`) measured **1.04 / 1.02 ms** for the same 16,384-column schedule
(Flux `f63seoRouzP`, `/mnt/shared/flux-jobs/tessera-2255-ab-fqMVjxCL/`): faster than the generator, but 8x slower
than the closed form, because the eligibility checks and the `array` marshalling cost more than the sum. It was
removed.

## Profiles

`cProfile` of `terminal_rate(512, 4096, 16384)`:
- master (Flux `f63ZRS5nrdD`, `/mnt/shared/flux-jobs/tessera-2255-base-LAao3c9p/bench.json.profile.txt`):
  197,285 calls, 49,152 of them to `body_bits`.
- `c91346b03` (Flux `f646C1p3M43`, `/mnt/shared/flux-jobs/tessera-2255-after2-Iyehsa87/bench.json.profile.txt`):
  99,113 calls, none to `body_bits`. The rest is Python validation that this change leaves alone: 16,384
  `completion_capacity` calls, `bresenham_rate_schedule` and the calculator's own generator.

`cProfile` of `legal_set_digest(0)`: master, 8,174,570 calls in 4.4 s (65,536 `classify_group`, Fraction
arithmetic); with the engine, 40 calls: one `_call` and one OpenSSL SHA-256.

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

`container.parse` (7.36 MB artifact: 39.2 ms on master), `serialize` and `verify_plane_region` spend their time in
SHA-256, already on two threads with the GIL released. A native verifier would hash more slowly on this host.
**Hosts with SHA extensions and aarch64 (GB10), where `container.parse` is hot, were not measured.**

## Parity and RED evidence

`tests/test_wire_rs_parity.py` (68 tests) and `tests/test_body_bits_total.py` (2 tests) run in every pytest
session and skip nothing. The census parity opts in with `enable()`, compares 5 clip exponents of the full
65,536-word table with the Python reference, and counts the engine calls that returned OK: 0 with no library, all of
them with one. The closed form is compared with the per-column sum on 4,000 seeded cases, by type, value and error.
That fuzz found one real divergence before the commit: with `nan` beside `10**4300` at zero positions, `sum(rates)`
raised where the per-column products do not. The closed form now defers to the per-column sum there.

`tests/test_serving_native_extensions.py::test_every_native_load_reachable_from_serving_is_declared` failed on
`fbbc40b65`, when `scale_codec` imported `_wire_rs` (Flux `f64J2FuTvto`):
`cannot statically read the module name at [{'module': 'tessera._wire_rs', 'line': 118, 'name': None}]`.
`tests/test_collection_probe.py`, which reruns it, failed with it. Both pass from `e26466b97`.

Flux `f64QG9bmqzP` (`/mnt/shared/flux-jobs/tessera-2255-mutants3-X7HUevHy/summary.txt`), on `e26466b97`:
- Pre-fix (merge base `5f34dadca` plus the two test files):
  `E   ImportError: cannot import name '_wire_rs' from 'tessera'` and
  `E   ImportError: cannot import name 'body_bits_total' from 'tessera.trellis'`.
- Control (with the library; parity, closed form and serving-extension files): 158 passed.
- 23 mutants, each RED. Engine: 480 NaN pattern legal; subnormal shift off by one; census ordinals swapped.
  Bridge: pin format unchecked; a non-OK status accepted; final component followed through a symlink; parent
  directory followed through a symlink; no regular-file check; configuration change ignored; `rust` mode without a
  library; eligibility checked before configuration; `bool` clip served; ABI unchecked; missing symbol not wrapped;
  first load not under the lock; `enable()` registers nothing; `scale_codec` imports `_wire_rs` again (the serving
  scan fails). Closed form: off by one per column; overflow not deferred. FFI (`cargo test`): alignment unchecked;
  address wrap unchecked; `isize::MAX` bound unchecked.

Targeted suites (Flux `f64QGF81Ars`, `e26466b97`, x86, 4 workers): 27 files, 780 passed / 106 skipped in both modes
(no library, and with the library configured). Skip reasons: "the encoder is a CUDA path", "the kernel lane is a
CUDA path", "needs a CUDA device", "no CUDA device", "could not import 'triton'", and one "box artifact absent". No
test in the three files above skips. This is a CPU population; it covers no CUDA-gated test.

BuildBuddy, exact SHA `e26466b97` (Flux `f64Qf9ZMdfu`, parent invocation `bf7bcfd0-e044-441b-b11c-7cd2f91057b1`,
test child `4d1a08e8-d4ef-49bd-9208-d624b813e498`): `--nocache_test_results --noremote_accept_cached`, 18 targets
(parity, closed form, serving extensions, collection probe, scale codec, layout extents, calculator, graph impact,
directory-read census, each with its `.bytes` lane): "Executed 18 out of 18 tests: 18 tests pass."

## Not measured

- Hosts with SHA extensions, aarch64 (GB10), and the RDNA boxes.
- Any served result: this change moves no byte, so served KL is not in question.
