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
