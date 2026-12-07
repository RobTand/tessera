# tessera-wire-rs: BODY unpack and pack, and window replay (ABI 3)

Date: 2026-12-07. Host: dl380g10 (Intel Xeon Gold 6230, **no SHA extensions**), Flux, CPU only.
Python: 3.12.11 (`/home/rob/venvs/pq-cpu312`), torch 2.10.0+cpu, one torch thread. Rust: 1.99.1.
Library: `libtessera_wire_rs.so`, SHA-256 `76fce69457b4f2c116afc000991d29fc147236c4880205fd7974540883092aa2`,
built from `eae50a743` (Flux `f6xhDrPJcwq`).

These are CPU wall-time measurements of host code. They are not a served result, and no wire byte moves.

## What decided the scope

A profile of HEAD `0cdef1aa0` (Flux `f6xPcrkdYqM`, CPUs 14,54, tl3/tessera image, torch 2.11.0+cpu, one thread) on the
#2661 corpus (ten 0.28-0.82 MB units, `/mnt/shared/flux-jobs/t2661/blobs`) and on synthetic BODY planes:

| Stage | Units | 8192 x 14336 plane (44-59 MB) |
|---|---:|---:|
| `slicing.slice_unit`, half the rows and columns | 0.10-0.21 ms | - |
| `container.parse` / `container.serialize` | 2.2-5.1 / 1.8-4.6 ms | - |
| `wire.unpack_body` | 2.4-12.0 ms | 2.18-2.19 s |
| `wire.pack_body` | 5.7-36.9 ms | 3.17-4.56 s |
| `decode.replay_window` and the table gather | (in `reconstruct`, 9.6-27.9 ms) | 2.74-2.85 s and 0.49-0.56 s |

Framing and slicing are not a cost. Parse and serialize spend their time in SHA-256, where `hashlib` beats Rust on
this host (`2026-12-03-tessera-wire-rs-benchmark.md`). `container._verify_plane_region` already hashes the planes on a
second thread while the main thread hashes the region; one SHA-256 stream cannot be split, so the region digest is
the floor and more threads cannot lower it. The BODY plane and the window replay are the CPU cost, so those are the
engines.

## The A/B (one job, one process per arm, alternating)

Flux `f6xmAMeaK6X`, `eae50a743`, CPUs 0-9,40-49 (20). Receipts: `/mnt/shared/flux-jobs/tw-rs/bench-mTpvMX/`
(`ab-1.json`, `ab-all.json`, `bench-*.log`, `/usr/bin/time -v` in `bench-*.time`). In each process every op runs with
the hooks unregistered (Python) and then registered (Rust), twice; best of 7 on units, best of 1 on the synthetic
planes, of the two passes. Every Rust output equals the Python output: `bytes` equal, or `torch.equal` with the same
dtype and shape, on every row of both arms. Arm "1" sets `RAYON_NUM_THREADS=1`; arm "all" leaves it unset, so Rayon
sizes its pool from the affinity mask (20).

Synthetic planes: seeded uniform BODY bits at one rate, `pack_body` of them, then `unpack_body` and the window replay
of the unpacked bits. They are not encodes: a CPU encode of a unit this size takes minutes.

| Op, Python -> Rust | 1 thread | 20 CPUs |
|---|---:|---:|
| `unpack_body`, 117.4 MB plane (16384 x 14336, rate 4) | 4229 -> 1567 ms | 4193 -> 207 ms (566 MB/s) |
| `pack_body`, same plane | 6082 -> 1810 ms | 5856 -> 277 ms (424 MB/s) |
| window replay and gather, same bits (L 12) | 6703 -> 417 ms | 6461 -> 50 ms |
| `unpack_body`, 44.0 MB plane (8192 x 14336, rate 3) | 2043 -> 508 ms | 2086 -> 59 ms (750 MB/s) |
| `pack_body`, same plane | 4185 -> 824 ms | 4018 -> 125 ms |
| window replay and gather, same bits (L 8) | 3448 -> 187 ms | 3130 -> 29 ms |

The ten corpus units, 20 CPUs (1 thread in brackets):

| Op | Speedup range |
|---|---:|
| `unpack_body` | 2.0-8.0x (0.98-2.61x) |
| `pack_body` | 3.2-23.6x (1.0-5.1x) |
| `reconstruct_unit` | 1.55-5.0x (1.55-4.29x) |
| `read_unit_artifact` | 1.35-2.86x (1.29-2.41x) |

`read_unit_artifact` gains less because dequantization, the scale planes and SHA-256 stay in Python. Peak RSS was
6.7-6.8 GB in both arms; the Python reference of the large plane holds most of it.

The engine is the second version. The first (library `c2aa641e`, Flux `f6xWV38Dtfh`) decoded one column at a time
with strided writes and lost to numpy on the units (`unpack_body` 0.44-0.81x). The second advances a 256-column tile
row by row, reads each field as one 8-byte big-endian word, and packs 64-column tasks whose bit ranges are ORed
together. In that job the "all CPUs" arm also ran on one thread, because the tl3/tessera image sets
`RAYON_NUM_THREADS=1`.

## Parity and RED evidence

`tests/test_wire_rs_engines.py` compares each engine with the Python reference on seeded inputs: mixed and zero
rates, span 1-3, rows that are not a multiple of eight super-symbols, a 130-column schedule whose second pack task
starts mid-byte, shard start states, `uint8` and `int32` codes, and windows that cross the engine's 256-row bands.
It also encodes, parses, decodes, slices and re-serializes one small unit for every `tessera_wire` family in the
serving contract plus a TCQ span-2 unit, and requires byte-identical blobs and equal tensors with and without the
engines. Every test counts the engine calls that returned OK: none without a library, every eligible one with it.

**Mutants** (Flux `f6xmAGntfZ1`, `eae50a743`, `/mnt/shared/flux-jobs/tw-rs/mutants-BHcnpr/`): the control library
passes 31 of 31; each of seven one-line mutants fails the file. Unpack cursor off by one (10 failed); unpack and pack
label width swapped (10 each); pack chunks overwrite instead of OR (1); pack range unchecked (1); window warm-up one
row short (12); window start state ignored (11). The warm-up mutant in the first run (`f6xbikeeN4f`) survived. It was
equivalent: the engine warmed one row more than the closed form needs. The engine now warms `ceil(L / R) - 1` rows,
and the shorter warm-up is a real defect that the tests catch.

The new test file imports `tessera.native_hooks`, which master does not have, so it cannot run there; that was not run.

**Targeted suites** (Flux `f6xmA6u9TVZ`, `eae50a743`, x86, `-n 8`, `RAYON_NUM_THREADS=1`): 21 files, both arms
1072 passed / 16 failed / 128 skipped. Arm "rust" registered the engines for the whole session; it served 1,699 engine
calls (632 `unpack_body`, 606 `pack_body`, 442 `window_codes`, 19 census) and declined 7. The 16 failures, in
`tests/test_audit_byte_baseline.py`, are `ModuleNotFoundError: No module named 'triton'` in both arms; the same file at
master `0cdef1aa0` fails the same 16 tests the same way (Flux `f6xmABtF3So`). Device: "torch 2.10.0+cpu reports no
CUDA device"; `cuda_surface.executed` 0. The skip reasons are CUDA or GPU paths (124), two
`TESSERA_SRCDEPS_RS` skips and two absent box artifacts. This is a CPU population; it covers no CUDA-gated test.

**Every test the diff selects, with the engines on** (Flux `f6y5FoQS1Zh`, `7c446fc5c`, `-n 8`): the graph tool's
selectors for the changed files name 465 of 611 test files. One arm ran all of them with the engines registered for
the whole session: 10,595 passed, 212 failed, 104 errors, 4,898 skipped, and 9,348 engine calls served (7 declined).
Every failure and error is `No module named 'triton'` or `'jsonschema'`, which `pq-cpu312` lacks, or a kernel
attribute that exists only with triton. The engine-off arm of that set is the merge gate's run. The directly touched
Bazel targets (`test_wire_rs_engines`, `test_wire_rs_parity`, `test_wire_framing_fastpaths` and their `.bytes`
lanes) executed and passed, 6 of 6, uncached, on BuildBuddy (parent `2af98193`, child `98e6f073`, `7c446fc5c`); that
executor has no library, so they ran with the engines off.

**Cargo** (Flux `f6xhDrPJcwq`): `cargo fmt --check`, `cargo clippy --locked --all-targets -- -D warnings`, and
`cargo test --release --locked` (13 passed), offline.

## Review R1 fixes (library `681581c9`)

Codex R1 found two P0 and four P1 defects. The library is now
`681581c93d2f01036e44a1607b614234bc3e9f49a0b185e6e772910df62e7120` (Flux `f6yMr4GyRfu`, crate tree
`ae83cf83`; 18 cargo tests).

- **Slices before the overlap check (P0).** The C ABI made `&[T]` and `&mut [T]` and only then checked for overlap.
  It now turns every pointer into a checked byte range and proves the output disjoint from each input first.
- **The marshalled rates were not checked against the plane (P0).** The bridge now marshals its own snapshot of a
  `tuple` or `list` of exact `int`s, bounded as Python ints, and checks it is `(cols,)`.
- **Unaligned CPU tensors raised `WireEngineError` (P1).** Every array is now C-contiguous and aligned, copied when it
  is not.
- **Shapes the reference reads differently were served (P1).** 2-D tables and start states now decline, and a rate
  beyond `int64` declines instead of raising `OverflowError`.
- **Rayon's global pool (P1).** A forked child waited forever on its parent's workers. The engines now use their own
  pool (`pool.rs`): bounded by the usable CPUs, rebuilt in a forked child, sequential when it cannot be built.
- **Empty geometry and unchecked strides (P1).** Zero rows return at once, and the band strides and pack bit totals
  are checked.

**Pre-fix RED** (Flux `f6yNHVTcoLb`: source and library at `235af9ffb`, tests from `98fd9f46b`): 7 failed, 130
passed. `test_a_rate_list_that_does_not_match_the_plane_declines` and `test_unaligned_cpu_tensors_are_served`:
`WireEngineError: ... returned status 3`. `[rate_huge]`: `OverflowError` where the reference raises `GrammarError`.
`[table_2d]`: a tensor where the reference raises `RuntimeError`. `[start_2d]`: the engine served a call the reference
reads differently. `test_a_declined_census_runs_the_reference`: zeros returned for a declined census.
`test_a_forked_child_runs_the_engines`: `subprocess.TimeoutExpired` after 120 s, the child waiting on its parent's
pool.

**After** (Flux `f6yP5uwWUX1`, 20 files, `-n 8`): both arms 1052 passed / 102 skipped; the engine arm served 1,025
calls and declined 8. **Mutants** (Flux `f6yP69yRgEK`): control 41/41; all eight mutants RED, the new one a pool that
ignores its owner's process ID (the fork test times out). **A/B** (Flux `f6yP6L24oyq`, 20 CPUs): every output
identical; on the 117 MB plane unpack 4230 -> 245 ms, pack 6050 -> 293 ms, window 6877 -> 56 ms; `read_unit_artifact`
1.44-3.67x. With one Rayon thread, unpack of that plane took 2629 ms (1567 ms in the first A/B); this shared host also
moved the Python baseline between jobs, and the cause was not isolated.

## Default-on, both architectures (libraries `02d61b7a` x86_64, `03aa4984` aarch64)

Both libraries are built from `68fede12a` (crate source SHA-256 `c9a1e88d`), published read-only under
`/mnt/shared/rust-bins/<machine>/tessera-wire-rs-68fede12a/`, and pinned in `tessera.native_wire.PINNED`. With no
engine variable set, each machine loads its own pin.

**Builds.** x86_64: Flux `f6yhgURC6sZ` (dl380g10). aarch64: Flux `f6yrUARFKJF` (sparklina, CPU only, 4 cores, 8 GiB,
crates vendored from the dl380g10 cache). Both: `cargo fmt --check`, `clippy -D warnings`, 19 tests, release build.

**Tests, two arms each** (arm "default": nothing set; arm "python": `TESSERA_WIRE_ENGINE=python`):
- x86_64, Flux `f6z45A7t8j9`: 389 passed in each arm. Every default worker loaded the pin (98 calls served); no
  python worker loaded one.
- aarch64, Flux `f6zEhfSr8ej` (sparky, Python 3.12.3, torch 2.11.0+cu130, no GPU): 488 passed, 97 skipped in each
  arm, every skip a CUDA path. Every default worker loaded the pin (741 calls served); no python worker loaded one.
- Mutants, Flux `f6z11EZHGB1` (x86_64): control 48/48; all eight RED.

**A/B, default pin against Python, every output identical:**

| | x86_64, 20 CPUs (`f6z1194Xvas`) | aarch64, 4 CPUs (`f6z113LShTd`, sparky) |
|---|---:|---:|
| unpack, 117 MB plane | 8225 -> 207 ms | 1657 -> 86 ms |
| pack, same plane | 6506 -> 398 ms | 2626 -> 176 ms |
| window replay, same bits | 7125 -> 67 ms | 1141 -> 39 ms |
| `read_unit_artifact`, 10 units | 1.27-2.95x | 1.23-3.59x |
| `read_unit_artifact`, 1 Rayon thread | 1.29-2.44x | 1.25-3.17x |

The aarch64 job declared 8 GiB and peaked at 8.7 GB RSS (`/usr/bin/time -v`), in the Python arm of the 117 MB plane:
the declaration was short by about 0.7 GB.

## Found on the way

`trellis.body_bits` and `pack_body` give a zero-rate BODY column `span - 1` label bits per super-symbol at
`span > 1`; `unpack_body` reads none (#2679). No parsed artifact can carry a zero rate, so it is P3. The engines
decline that input, so they take no side.

## Not measured

- aarch64 and GB10: no aarch64 Rust target is installed on the build host. The crate has no architecture-specific
  code.
- Hosts with SHA extensions, and the RDNA boxes.
- A whole-model load or export; the units here are single layers.
- Any served result: this change moves no byte, so served KL is not in question.
