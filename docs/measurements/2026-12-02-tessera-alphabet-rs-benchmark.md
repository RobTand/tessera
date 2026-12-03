# tessera-alphabet-rs: before/after benchmark and parity receipts (#2238)

Date: 2026-12-02/03. Code commit: `0b40ec12eaea04c0a8a482081e44e24d40b6ba16`. Base (master):
`253b5fdc796b5d38b65e632b96d41d604831e812`. Every run below is a Flux job on dl380g10 (x86_64). Each job ran from a
`git archive` or a `git clone` of these exact commits. The head commit of the branch adds only this file and a
prose correction in `docs/ARCHITECTURE.md`.

## What was measured

`rust/crates/tessera-alphabet-rs/bench/alphabet_bench.py` has three arms:

| Arm | Tree | Engine |
|---|---|---|
| `master` | base commit | none (the module has no bridge) |
| `off` | code commit | `TESSERA_ALPHABET_RS` unset (Python reference) |
| `on` | code commit | `TESSERA_ALPHABET_RS` names the release cdylib (sha256 `904d9752…adb8`) |

Each workload runs in a new process. The child measures its own wall time for the workload (import excluded, except
in the `import` workload). The parent reads the child's CPU time (user + system, whole process) and its peak RSS from
`os.wait4`. The tables give the median of 5 runs. The interpreter is CPython 3.12.11 (`/home/rob/venvs/pq-cpu312`),
the minor version that Bazel uses. Each Flux job had 2 cores and 4 GiB. Run 1 (`f63UL6Dj7Zy`,
`Cpus_allowed_list: 7-8,47-48`) shared the host with an 858-target BuildBuddy run. Run 2 (`f63ntHnu4Zd`,
`34-35,74-75`) ran after that run ended, but other users' jobs still loaded the host. Results:
`/mnt/shared/flux-jobs/tessera-2238-bench-Q2s36rgK/bench.json` and `.../tessera-2238-bench2-zHPbYyw7/bench.json`.

Run 1:

| Workload | Wall master (s) | Wall off (s) | Wall on (s) | Speed-up | CPU master (s) | CPU off (s) | CPU on (s) | RSS master (MiB) | RSS off (MiB) | RSS on (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| `import tessera.alphabet` | 0.2229 | 0.2172 | 0.2227 | 1.0x | 0.256 | 0.249 | 0.257 | 31.0 | 31.4 | 32.6 |
| `build_forest`, default source, every rung of E2M1, E2M1x2, E4M3 | 4.8324 | 4.5586 | 1.0054 | 4.8x | 5.058 | 4.789 | 1.239 | 33.4 | 33.8 | 32.8 |
| `build_forest`, `linear_encoding` call shape (one explicit Gaussian, E2M1 + E4M3) | 7.0125 | 6.9298 | 0.6511 | 10.8x | 7.240 | 7.171 | 0.918 | 33.4 | 33.7 | 32.7 |
| `lloyd_max_grid(16)` | 1.1829 | 1.2699 | 0.2161 | 5.5x | 1.425 | 1.550 | 0.467 | 31.1 | 31.4 | 32.8 |
| `grid_digest` of an unregistered BF16 copy | 0.0363 | 0.0371 | 0.0201 | 1.8x | 0.277 | 0.284 | 0.266 | 31.1 | 31.4 | 32.3 |

Run 2:

| Workload | Wall master (s) | Wall off (s) | Wall on (s) | Speed-up | CPU master (s) | CPU off (s) | CPU on (s) | RSS master (MiB) | RSS off (MiB) | RSS on (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| `import tessera.alphabet` | 0.2511 | 0.2520 | 0.2533 | 1.0x | 0.293 | 0.288 | 0.298 | 31.1 | 31.5 | 32.6 |
| `build_forest`, default source | 4.9975 | 4.8897 | 1.0448 | 4.8x | 5.267 | 5.139 | 1.422 | 33.4 | 33.8 | 32.6 |
| `build_forest`, `linear_encoding` call shape | 7.7889 | 8.0018 | 0.6260 | 12.4x | 8.035 | 8.283 | 0.891 | 32.9 | 34.0 | 32.9 |
| `lloyd_max_grid(16)` | 1.4610 | 1.4903 | 0.2198 | 6.6x | 1.864 | 1.800 | 0.503 | 31.4 | 31.4 | 33.2 |
| `grid_digest` of an unregistered BF16 copy | 0.0372 | 0.0645 | 0.0370 | 1.0x | 0.323 | 0.450 | 0.370 | 31.1 | 31.5 | 32.6 |

The CPU columns include interpreter start and import (about 0.25 s). The engine speed-ups of the three forest and
Lloyd workloads repeat in both runs: 4.8x and 4.8x, 10.8x and 12.4x, 5.5x and 6.6x. The `grid_digest` speed-up does
not repeat (1.8x, then 1.0x).

The `off` arm (the reference behind the bridge) has no consistent cost. In run 1 its `lloyd_max_grid16` median (1.270 s) is above
master's range (1.176–1.220 s), but its own runs span 1.173–1.338 s. In run 2 they overlap (master 1.183–2.086 s), and its
`grid_digest` runs (0.043–0.070 s) are above master's (0.036–0.040 s). The workload that differs changes from run to
run, and the noise on this host is larger than the effect. These runs do not resolve a cost below about 30 ms. The
engine adds about 1.5 MiB of RSS, which is the loaded cdylib.

## Where the time goes

Before: cProfile of the same forest set on the base commit (Flux `f636WnoeLpf`, CPython 3.14.4). The `ppf` bisection
of `GAUSSIAN_SOURCE` (13.6 M `math.erf` calls) took 47% of the time and `_lloyd_levels` took 44%. All other work took
9%.

After: cProfile with the engine (Flux `f63YraNe3Ub`). Of 1.016 s, 0.953 s is inside the engine calls, and 0.829 s of
that is `GROUP_SCALED_SOURCE` (11 calls, 16,384 × 64 `erf` each). Bit parity fixes that bisection, so it is the floor
for this design. Each `build_forest(samples=None)` call computes the source again. A cache would be a separate
Python change, and this commit does not make it.

## Parity receipts

`tests/test_alphabet_rs_parity.py`: 119 cases. Each case compares engine and reference by type and bit pattern, and
asserts that the engine accepted every call.

| Run | Interpreter | Result |
|---|---|---|
| Flux `f63FhM6X4PR` (with the suites below) | CPython 3.12.11 | 119 passed |
| Flux `f63NHswq2w1` | CPython 3.14.4 | 119 passed |
| Flux `f63FhVTK1YB`, base tree + this test file (RED) | CPython 3.12.11 | `ImportError: cannot import name '_alphabet_rs' from 'tessera'` |

Crate mutants (Flux `f63FhVTK1YB`, each built from the code commit with one change):

| Mutant | Parity file |
|---|---|
| uncompensated `sum()` | 41 failed |
| `bisect_left` for `bisect_right` | 6 failed |
| last minimum on a tie (`<=` in `first_min`) | 16 failed |
| scalar candidate tie goes to the mass-balanced partition | 2 failed |
| k-d axis tie goes to the last axis | 13 failed |
| big-endian digest values | 8 failed |
| `x * x` for libm `pow(x, 2.0)` | 119 passed: equivalent on these inputs |
| `sort_unstable_by(total_cmp)` for the stable `<` sort of the group-scaled source | 119 passed: equivalent on these inputs (no signed zero reaches that sort) |

The engine keeps libm `pow` and the stable `<` sort, because CPython does the same. On these inputs they agree with
the simpler forms. The parity file does not prove that they agree on all inputs.

`cargo build --release`, `cargo clippy --all-targets -- -D warnings` and `cargo test --release` (6 unit tests) pass
(Flux `f63FhM6X4PR`, rustc 1.99.1). The cdylib imports `erf@GLIBC_2.2.5`, `exp@GLIBC_2.29` and `pow@GLIBC_2.29`
(GOT relocations). It calls them through the GOT, so LLVM did not inline or fold them.

## Existing suites with the engine loaded

The suites ran on 105 test files that import `tessera.alphabet`, plus the parity file, with `TESSERA_ALPHABET_RS` set.
The run used a `git clone` checkout at the code commit (Flux `f63f8Gh1H1Z`, CPython 3.12.11, torch 2.10.0+cpu,
`-n 8 --dist worksteal`). Result: 2193 passed, 24 failed, 820 skipped, 9 errors. The parity file alone: 119 passed,
0 skipped. Device: "torch 2.10.0+cpu reports no CUDA device". `cuda_surface.executed`: 0. No modules were left
uncollected. `source_identity` is `verified` at `0b40ec12` (2245 files). Most skip reasons are CUDA paths ("needs a
CUDA device", "the lane is a CUDA kernel", ...), and 16 skips are absent box artifacts.
`tests/test_audit_byte_baseline.py` passed with the engine loaded.

The 33 failures and errors are in 6 files: `test_d41_e2m1_geometry`, `test_per_unit_rung_loader`, `test_rdna_window`,
`test_compact_loader`, `test_rdna_regdirect_bf16` and `test_routed_fused_window`. All 33 fail the same way with the
engine unset (Flux `f63mZHgAbLK`), and on master (Flux `f63mZTLZurf`). Causes: `No module named 'triton'` (19), and
Triton kernels that are absent from `tessera.kernel_a4` and `tessera.kernel_a4_wire` (14). An earlier run from a
`git archive` (Flux `f63FhM6X4PR`) failed 92 tests. 59 of them pass from a clone, because some tests stamp a git
commit, which an archive cannot give. All 92 failed the same way with the engine unset (`f63NBhrrW6K`) and on
master (`f63SrXJFK8b`).

## BuildBuddy (engine not loaded)

BuildBuddy runs without `TESSERA_ALPHABET_RS`, so it proves the fallback and the Bazel graph, not the engine. The run
asked for the 858 of 1100 test targets whose Bazel closure contains `//src/tessera:alphabet` (`//tests:all` minus
the other 242). Parent invocation `014d5421-7934-45fd-b95a-7e2342a0157c`, child
`cef613fd-ac12-4f83-a710-ee51c63718d8`, commit `0b40ec12`. The free tier stopped the run at 1 h, after 524 targets:
522 passed and 2 failed.

- `//tests:test_serving_native_extensions` fails: `cannot statically read the module name at [{'module':
  'tessera._alphabet_rs', 'line': 44, 'name': None}]`. The serving contract requires a declaration in
  `runtime_contract.json` for every native load that `tessera.serving` reaches. `tessera.serving` reaches the
  whole producer side, through `tessera.serving.window -> tessera.kernel_window -> tessera.alphabet ->
  tessera._alphabet_rs`. The `ctypes.CDLL` of the engine is such a load, and its name comes from the environment.
- `//tests:test_collection_probe.bytes` fails, because it runs the file above in a subprocess.

This is a real defect of the change, not an environment failure. It is open. The fix needs a decision: declare the
library in `runtime_contract.json` and load it by a static name, or keep the loader out of the package import graph.

## Brief items kept in Python

The brief also named the descendant-plane packing and decoding. `AnchorForest.alphabet_plane`,
`descendant_plane`, `decode`, `reachable` and the forest validation stay in Python. The planes are read back in
`unit_codec.py`, outside `alphabet.py`. Measured per call with the engine loaded (Flux `f63ezPqUbGT`, `timeit`, best
of 5):

| Item | E2M1, R=1 | E4M3, R=1 |
|---|---|---|
| `descendant_plane()` | 4.8 µs | 16.9 µs |
| `alphabet_plane()` | 4.5 µs | 4.0 µs |
| `decode(0, (1,))` | 1.4 µs | 1.8 µs |
| `reachable(0, 1)` | 1.3 µs | 1.7 µs |
| `AnchorForest(...)` validation | 6.0 µs | 52.4 µs |
| ctypes call with no work | 0.20 µs | 0.20 µs |
| ctypes call that marshals the codes in and out | 0.7 µs | 3.6 µs |

A forest build calls these once per forest. With the engine, the 17 builds of `forest_default` take 1.0 s together,
so these items are not on the hot path. The plane refusals stay in their Python homes (AGENTS.md rule 4).

## What was not measured

- The CUDA-gated surface. No GPU run had the engine loaded.
- The 334 BuildBuddy targets that the 1-hour stop cut off, and the 242 targets whose closure does not contain
  `alphabet`.
- aarch64 (the Sparks). The cdylib was built and measured on x86_64 only.
- Served KL. No wire byte changes, so the change has nothing to price.
- CPython 3.10 and 3.11. There the bridge refuses to load, because `sum()` is not compensated.

## Addendum 2026-12-03: opt-in engine at `476c458f8cc1b64692c07e091f871ab52b00c60a`

This section supersedes the sections above where they differ. Since `f4c581d1`, the engine is opt-in.
`alphabet` no longer imports `tessera._alphabet_rs`, and a caller installs the engine with `_alphabet_rs.enable()`.
The loader requires the path and its `TESSERA_ALPHABET_RS_SHA256` pin. In every run below, the engine arm opted in
explicitly: the benchmark calls `enable()`, and the suite run uses a pytest plugin that calls `enable()` in every
xdist worker. `476c458f` also checks every FFI buffer before it makes a slice. The release cdylib now has sha256
`9ed09e04b9eada26…`. The branch merges master `bb86d0d19af7d20e8aeda0661a6235b446219103`.

### Run 3 (Flux `f64b3W1sHdh`, `Cpus_allowed_list: 38-39,78-79`, window 1796265799–1796266051)

| Workload | Wall master (s) | Wall off (s) | Wall on (s) | Speed-up | CPU master (s) | CPU off (s) | CPU on (s) | RSS master (MiB) | RSS off (MiB) | RSS on (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| `import tessera.alphabet` (on: + pinned `enable()`) | 0.3805 | 0.2962 | 0.4764 | — | 0.427 | 0.352 | 0.563 | 31.1 | 31.3 | 31.3 |
| `build_forest`, default source | 7.3334 | 6.9461 | 1.3758 | 5.3x | 7.734 | 7.385 | 1.951 | 33.4 | 33.7 | 32.2 |
| `build_forest`, `linear_encoding` call shape | 11.3455 | 10.8797 | 0.9442 | 12.0x | 11.660 | 11.139 | 1.353 | 32.8 | 33.1 | 32.4 |
| `lloyd_max_grid(16)` | 2.2912 | 2.3420 | 0.3019 | 7.6x | 2.774 | 2.756 | 0.928 | 31.1 | 31.7 | 31.7 |
| `grid_digest` of an unregistered BF16 copy | 0.0483 | 0.0689 | 0.0388 | 1.2x | 0.412 | 0.600 | 0.625 | 31.0 | 31.3 | 31.8 |

Netdata on dl380g10 recorded these values for the exact window. The chart intervals are not all the same:
`system.cpu`, `system.ram`, `system.io` and `system.processes` have 1 s points (253), the three pressure charts
have 2 s points (126), and `system.load` has 5 s points (51). Each JSON file gives its interval in `update_every`.
The raw `/api/v1/data` responses are in `2026-12-02-tessera-alphabet-rs-netdata/`, one untruncated JSON file per
chart, fetched with `curl -s -o`.

| Chart | Mean | Min | Max |
|---|---|---|---|
| `system.cpu`, busy % (sum of all dimensions) | 83.0 | 68.4 | 95.2 |
| `system.cpu`, iowait % | 2.89 | — | 10.29 |
| `system.load`, load1 (80 hardware threads) | 83.17 | 71.32 | 93.69 |
| `system.cpu_some_pressure`, some 10 s % | 5.61 | 1.75 | 12.12 |
| `system.io_some_pressure`, some 10 s % | 5.57 | 0.06 | 14.62 |
| `system.memory_some_pressure`, some 10 s % | 0.04 | 0.00 | 0.42 |
| `system.processes`, running | 73.94 | 51 | 137 |
| `system.ram`, free MiB | 145549 | 139232 | 155284 |

Over all 15 workload-and-arm cells, run 3's wall medians are 1.33x (`grid_digest`, `master`) to 2.14x (`import`,
`on`) those of run 1. The `import`/`on` cell of run 3 includes `enable()`, and the same cell of run 1 does not. These
runs do not establish the cause of the difference between runs. The engine speed-ups are 5.3x (4.8x in run 1),
12.0x (10.8x and 12.4x) and 7.6x (5.5x and 6.6x). In run 3, the `import` row of the `on` arm (0.476 s) is 0.18 s
above the `off` arm (0.296 s). In that row `enable()` reads, hashes and copies the 0.6 MiB library and `dlopen`s it.
That time was not profiled further. The `grid_digest` speed-up again does not repeat, and the `off` arm again shows
no consistent cost.

### Parity, loader and RED at `476c458f`

| Run | Result |
|---|---|
| Flux `f64MpgTJgYP`, CPython 3.12.11, engine loaded | 241 passed, 0 skipped: parity 119, loader 27, `test_serving_native_extensions` 88, `test_collection_probe` 7 |
| Flux `f64MvwGYvWs`, CPython 3.14.4 | 146 passed (parity 119, loader 27) |
| Flux `f64MpgTJgYP` | `cargo build --release`, `cargo clippy --all-targets -- -D warnings` and `cargo test --release` (9 tests) pass |
| Flux `f64Mvn4qP4j`, crate mutants | as above: 6 of 8 fail the parity file, and the same 2 are equivalent on its inputs |
| Flux `f64Mve9FDhq`, RED: loader tests on `4323b1d6` | `ImportError: cannot import name 'PATH_ENV' from 'tessera._alphabet_rs'` |
| Flux `f64Mve9FDhq`, RED: the ABI aliasing test on the old `lib.rs` | `assertion left == right failed, left: 0, right: 1`: the old ABI accepted an output that overlaps its input |

The pre-fix failure of `test_serving_native_extensions` is BuildBuddy child `cef613fd` at `0b40ec12` (quoted in
the section above), and the `.bytes` lane in the run with parent `66be8bac` at `8db526b6`.

### Suites with the engine loaded at `476c458f`

The suites ran on 107 test files that import `tessera.alphabet` or the loader, with the plugin installing the
engine (Flux `f64MppxzZPD`, `git clone`, `-n 8`). Result: 2221 passed, 24 failed, 847 skipped, 9 errors.
`source_identity` is verified at `476c458f`. `cuda_surface.executed`: 0. No modules were left uncollected. The 33
failures and errors are the same tests as at `0b40ec12`, where they also failed with the engine unset and on master.

### BuildBuddy at `476c458f` (engine not loaded)

The run used 222 targets: both lanes of the 107 files above, plus `test_serving_native_extensions`,
`test_collection_probe`, `test_issue_refs`, `test_audit_doc_claims` and `test_graph_impact`. The command had no
`--` before the targets, so no executor flag was read as a target pattern. Parents `64894417…` and `f7137e3d…`,
children `1386c2ee…` and `c3d528aa…`: `bazelExitCode` OK and SUCCESS, `--nocache_test_results`. "Executed 113 out of
113 tests: 113 tests pass" and "Executed 109 out of 109 tests: 109 tests pass". `test_serving_native_extensions` and
`test_collection_probe` pass in both lanes. The 576 targets that the first run did not reach ran at `8db526b6`
(parents `c2adf7ea`, `b6814c93` and `66be8bac`). Every failure there was resolved later: `test_issue_refs` by the
snapshot refresh, and the serving pair by this change. The full 1100-target population has not run at
`476c458f`.

## Addendum 2026-12-03 (2): review R9 v1 changes, at `aa479aae17abcf4253edff5637a977db0da53494`

The changes after `da778a1b` follow the review findings:
- `cargo fmt`;
- outputs written through `MaybeUninit`;
- a validated engine slot, scoped per context;
- integers declined that the ABI cannot carry;
- a load path with one cleanup per descriptor, a NUL refusal, a sealed memfd, and a libc `memfd_create` for builds
  without `os.memfd_create`.

The release cdylib now has sha256 `ab3b20c4fe836ebe381c75f7a5ebf3a25644e8cc062aa43f47460c06369279c4`.

### Run 4: the previous engine against the new one (Flux `f64y73vZgLf`, `Cpus_allowed_list: 5-6,45-46`, window 1796268717–1796268830)

The run has three arms in one window: `master` (`253b5fdc`, no engine), `prev` (`da778a1b` with its own cdylib
`9ed09e04…`) and `new` (`134b5366` with `ab3b20c4…`; the later commits change no code). Both engine arms opt in
with `enable()`, so their `import` row includes the pinned load. Medians of 5 fresh processes, CPython 3.12.11:

| Workload | Wall master (s) | Wall prev (s) | Wall new (s) | new / prev | prev runs (s) | new runs (s) |
|---|---|---|---|---|---|---|
| `import` (+ `enable()` for prev, new) | 0.2476 | 0.2333 | 0.2145 | 0.919 | 0.2189–0.2555 | 0.2100–0.3006 |
| `build_forest`, default source | 5.2730 | 1.0225 | 0.9846 | 0.963 | 0.9917–1.0574 | 0.9406–0.9912 |
| `build_forest`, `linear_encoding` call shape | 8.0524 | 0.6688 | 0.6281 | 0.939 | 0.6339–0.6961 | 0.6197–0.6781 |
| `lloyd_max_grid(16)` | 1.2733 | 0.1994 | 0.2048 | 1.027 | 0.1987–0.2020 | 0.2040–0.2094 |
| `grid_digest` of an unregistered BF16 copy | 0.0363 | 0.0195 | 0.0193 | 0.994 | 0.0192–0.0208 | 0.0191–0.0198 |

On the forest builds, the new engine's runs are at or below the previous engine's. On `lloyd_max_grid(16)`, every new
run (0.2040–0.2094 s) is above every previous run (0.1987–0.2020 s). The medians differ by 5.4 ms (2.7%), and this run does
not explain it. The CPU times are in `bench.json` of the job. Speed-ups against master in this
window: 5.4x, 12.8x and 6.2x.

Netdata for this window is in `2026-12-02-tessera-alphabet-rs-netdata-run4/`, one untruncated JSON file per chart.
The intervals match run 3: 1 s points for `system.cpu`, `system.ram`, `system.io` and `system.processes` (114
points), 2 s for the three pressure charts (57), and 5 s for `system.load` (23).

| Chart | Mean | Min | Max |
|---|---|---|---|
| `system.cpu`, busy % (sum of all dimensions) | 66.0 | 28.7 | 92.7 |
| `system.cpu`, iowait % | 3.15 | 0.50 | 15.46 |
| `system.load`, load1 (80 hardware threads) | 103.35 | 68.25 | 133.88 |
| `system.cpu_some_pressure`, some 10 s % | 4.81 | 0.12 | 12.11 |
| `system.io_some_pressure`, some 10 s % | 3.99 | 2.19 | 5.68 |
| `system.memory_some_pressure`, some 10 s % | 0.28 | 0.00 | 0.99 |
| `system.processes`, running | 58.86 | 22 | 132 |
| `system.ram`, free MiB | 171540 | 167782 | 177776 |

### Receipts at `134b5366` (code) and `aa479aae` (BUILD order)

| Run | Result |
|---|---|
| Flux `f64rNcfHmrw`, CPython 3.12.11, engine loaded | `cargo fmt --check`, `cargo build --release --locked`, `cargo clippy --all-targets -- -D warnings`, `cargo test --locked` and `--release` (9 each) pass; pytest 282 passed, 1 skipped ("this CPython build has no os.memfd_create; the libc case covers it") over parity, loader, engine slot, `test_serving_native_extensions`, `test_collection_probe`, `test_issue_refs` and `test_audit_doc_claims` |
| Flux `f64rNjznDju`, CPython 3.14.4 | 166 passed, 0 skipped (parity, loader, engine slot; both memfd paths) |
| Flux `f64oWvXFEb9`, RED: these tests against `da778a1b` with its own engine | 10 failed, 6 errors: the engine-slot file does not import (`ENGINE_METHODS`); NUL and non-`str` requests, the interrupted walk, the file copy and the sealed memfd fail in the loader file; the size_t and uint32 cases reach the old ABI in the parity file. One of the 10 failures, a `bool-size` case, was
invalid: the reference raises for it on any code. `134b5366` replaced it |
| Flux `f64oWvXFEb9`, RED: `cargo fmt --check` on `da778a1b` | exit 1, `Diff in …/src/engine.rs:118` |
| Flux `f64oMAEwZRq` and `f64oQzsuhyH`, at `e8b46ec9` | 16 errors and an aborted engine-on suite: `AttributeError: module 'fcntl' has no attribute 'F_SEAL_SEAL'` on the 3.12 build, fixed in `8d76bd80` |
| Flux `f64rU8TQrZ5`, suites with the engine loaded (110 files, `git clone`, `-n 8`) | 2262 passed, 25 failed, 917 skipped, 9 errors; source identity verified at `134b5366`; `cuda_surface.executed` 0; nothing uncollected. Every failure also fails with the engine unset or on master: the earlier 33 (`triton`), and `test_compact_loader`'s two (`f64xqDztMMZ` engine unset, `f64xqP5BxPy` master `6bc74373`, identical) |
| Flux `f64wZxceta3`, merged with master `6bc74373` | `build_files.py --check` and `graph_impact_tessera.py check` pass on the committed tree before any regeneration; the generator then changes nothing; SCC max 1 → 1 |
| BuildBuddy parent `2afc37d7` at `134b5366` | "Executed 36 out of 36 tests: 36 tests pass" (both lanes of parity, loader, engine slot, serving-native, collection-probe, issue-refs, doc-claims, byte-baseline audit, and the alphabet, digest-cache, graph-impact, fit-caps, payload-grid, k-tuple, forest-roster, E4M3-ladder and hardware-byte files) |

The crate mutants were not rerun after `cargo fmt` moved their match strings.

## Note 2026-12-03: the benchmark moved

The benchmark harness now lives at `tools/alphabet_rs_bench.py`. All runs above used it at its earlier path,
`rust/crates/tessera-alphabet-rs/bench/alphabet_bench.py`; its content did not change. It moved because the merge
gate refuses a changed Python file that no Bazel target holds, and `rust/` is outside every Bazel package.
