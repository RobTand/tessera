# tessera-graph-rs: parity and benchmark (#2254)

`rust/crates/tessera-graph-rs` computes the dependency evidence, the import
graph, the Tarjan check, the BUILD texts and the graph-impact figures that
`tools/bazel/evidence.py`, `graph.py`, `build_files.generate` and
`graph_impact_tessera.measure_tree` compute. `tools/bazel/graph_rs.py` selects
it when `TESSERA_GRAPH_RS` and `TESSERA_GRAPH_RS_SHA256` are set. This report
records what was measured, how, and what was not measured (AGENTS.md rules 7
and 9).

The issue names `tools/impacted_tests.py`. That file does not exist: the hosted
gate's selector was deleted, and Bazel now selects tests (ARCHITECTURE.md,
"Test selection is Bazel's"). The impacted-test traversal is now the test
closures and `selectors` in `tools/bazel/graph.py`. `graph_impact_tessera.py`
publishes them in its figures, and `--replay` reads them. This report proves
parity on those.

## Setup

- Host: dl380g10, Flux instance from `/mnt/shared/flux-migration/INSTANCE`.
  Each job requested `slot/[core=N;memory=M]` with `--requires=host:dl380g10`.
- CPython 3.14.4, rustc 1.99.1, cargo 1.99.1. Ruff pinned at
  `ce5f7b6127a5d684e96fd0f8e387f73c41c7a1b0` (the same rev as PrismaQuant's
  `pq-graph-rs`, so `cargo --offline --locked` uses the local Git cache).
- Measured code: commit `a4e6e7fb0`, tree
  `ad24b06d07399a20414c0817e12744f13e4932db`, on `origin/master` `220aa4b9c`.
  The pushed branch adds changes to the Python bridge after it: `_sealed`
  retries `memfd_create` without `MFD_EXEC` on kernels before Linux 6.3, every
  descriptor of the loader and of the sealed run is owned from the statement
  that opens it, and `reach_median` is checked by identity. These changes do
  not touch the crate or what either engine computes. The branch
  is also rebased onto a later `origin/master`, which changed only data the
  engines read. The final verification of the pushed commit, named in the
  review reply, repeats the build, the tests and the output parity there.
- Binary: `cargo build --release --offline --locked` of that tree, SHA-256
  `07792e21a0c72d91b0c7f1aa805e49d9ad2a8aa1d0f7af0b9dc1d1b8298280a2` (job
  `f658meYNYu5`, `build-9J9uEx`). The benchmark, parity, history and test
  receipts in the sections below used this binary, which predates #2198. The
  section "After #2198" gives the binary and receipts of the current crate.
- The harness scripts are outside the repository, in
  `/mnt/shared/flux-jobs/tessera-2254/` (`bench.sh`, `manifest.py`, `hist.py`,
  `diff.sh`, `oracle.py`, `astdump.py`, `red2.sh`, `final.sh`). Each job
  directory there holds its `jobid`, payload, logs and exit status.

## Results

Job `f6594pWG5Ew`, directory `bench-elffJR`, 4 cores
(`Cpus_allowed_list: 24-27,64-67`), 10 GiB, `RAYON_NUM_THREADS=4`. Each command
ran 3 times per engine in a clean clone, with `origin/master` set to
`220aa4b9c`. GNU `time` recorded wall, user, system and peak RSS. The table
gives medians. All 24 runs exited 0.

| Command | Engine | Wall runs (s) | Wall (s) | User (s) | Sys (s) | Peak RSS (KiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `build_files.py --check` | Python | 32.66, 30.98, 32.78 | 32.66 | 32.24 | 0.23 | 60,124 |
| `build_files.py --check` | Rust | 1.21, 1.40, 1.49 | 1.40 | 3.79 | 0.17 | 41,792 |
| `graph_impact_tessera.py` (report) | Python | 30.82, 30.70, 34.98 | 30.82 | 30.48 | 0.22 | 69,352 |
| `graph_impact_tessera.py` (report) | Rust | 1.23, 1.59, 1.46 | 1.46 | 3.66 | 0.19 | 60,916 |
| `graph_impact_tessera.py check --base 220aa4b9c` | Python | 37.90, 35.26, 40.86 | 37.90 | 2.75 | 0.08 | 36,352 |
| `graph_impact_tessera.py check --base 220aa4b9c` | Rust | 6.24, 5.47, 5.54 | 5.54 | 2.54 | 0.09 | 58,324 |
| `graph_impact_tessera.py --replay 20` | Python | 32.11, 33.80, 37.72 | 33.80 | 33.42 | 0.30 | 68,596 |
| `graph_impact_tessera.py --replay 20` | Rust | 1.62, 1.46, 1.70 | 1.62 | 3.86 | 0.30 | 59,372 |

- `--check` is 23.3 times faster in wall time, and its user CPU time decreases
  8.5 times.
- `check` measures the head and the base in two pool processes. GNU `time`
  does not count those processes, so the CPU and peak RSS columns of the
  `check` rows show only the parent.
- In Rust mode, `check` also includes `git archive` and the extraction of the
  base tree.
- Earlier runs of earlier binaries gave 29.95 to 36.08 s for Python `--check`
  and 1.49 to 1.81 s for Rust (jobs `f64M32tFFVq`, `f64ayewhMJP`,
  `f64krubkdXD`). A 2-core run of the Python engine on `5c2a34429` (job
  `f63XMxk7ekF`, no Netdata recorded) took 25.63 s for `--check`.

**Host load (Netdata).** The job read `system.cpu` from the local Netdata:

    http://localhost:19999/api/v1/data?chart=system.cpu&after=AFTER&before=BEFORE&format=json

`AFTER` and `BEFORE` are the Unix times at the start and end of each phase.
The chart has one row per second. The table gives the mean of the sum of all
CPU dimensions ("busy") and of `user`, over the rows of each phase. Every
query exited 0, and the raw replies are in the job directory, in
`netdata-*.json`.

| Phase | `after` | `before` | Rows | Busy | User |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python `--check` | 1796270014 | 1796270111 | 98 | 77.9% | 64.9% |
| Python report | 1796270111 | 1796270207 | 97 | 76.2% | 62.1% |
| Python `check` | 1796270207 | 1796270321 | 115 | 75.3% | 60.6% |
| Python `--replay 20` | 1796270321 | 1796270425 | 105 | 83.4% | 60.5% |
| Rust `--check` | 1796270659 | 1796270663 | 5 | 79.6% | 55.7% |
| Rust report | 1796270663 | 1796270668 | 6 | 77.8% | 55.3% |
| Rust `check` | 1796270668 | 1796270685 | 18 | 80.5% | 54.8% |
| Rust `--replay 20` | 1796270685 | 1796270690 | 6 | 80.8% | 57.9% |

The host ran other jobs during every phase. The Python engine uses one thread,
so the load of the host can change its wall time.

**In-process profile (cProfile).** `python3 -m cProfile` ran in the same job:

- Python `--check`: 89.23 s under the profiler. The 1,290 `Evidence.read`
  calls took 85.52 s; `Evidence.__init__`, which makes most of them, 85.67 s.
  `source_dependencies._Scanner.visit` took 20.84 s, `ast.walk` 16.40 s,
  `file_imports` 14.31 s, and 70.0 M `isinstance` calls 13.80 s.
- Rust `--check`: 1.478 s under the profiler. `graph_rs.run` took 1.092 s, of
  which 1.068 s was waiting in `select.poll` for the engine. The
  `git ls-files` inventory took 0.209 s.
- Rust report: 1.850 s. `graph_rs.run` took 1.413 s, of which 1.056 s was
  waiting for the engine and 0.325 s was `strict_json`, which checks every
  key and string of the reply. The inventory took 0.167 s.

## Output parity

`manifest.py` computed SHA-256 digests of every output, with each engine. The
two manifests are byte-identical. The stdout and exit status of the four timed
commands are identical between engines.

| Output | SHA-256 (both engines) |
| --- | --- |
| `generate` `BUILD.bazel` (root) | `afd5bfab00b6cc1321e35b66a8c8f425e9162d580a48d745ad4959fca8c0f6c3` |
| `generate` `experiments/BUILD.bazel` | `635b5b2a91d560b53863f4d4c1a1cf59f8001a9d9a464e25e01b571b3ab1f64c` |
| `generate` `src/tessera/BUILD.bazel` | `11f353b25c971b1870d78d5eee7c1d757b233d3d97b1d9104289fc6b485bb3e3` |
| `generate` `tests/BUILD.bazel` | `e1b7aa212f2db37501662b8fc30417e105249fdcf145d7bb31bb4758e48ee886` |
| `generate` `tools/BUILD.bazel` | `e036f67a0848eed6eccd81ab275b30bde34146c3a6975fdfda2c1346f4875085` |
| `generate` `tools/bazel/lanes.bzl` | `65c4570c85cb84a21db3efd6ceea281a1e98fb6173c4254a4972d1eb9daa8bd4` |
| `measure_tree` figures (`sort_keys` JSON) | `5f3e06d74389d6637f1a8978b749c7edd15547e2f643f9bec87a279e7ac9728a` |
| `selectors` (`sort_keys` JSON) | `c2f16027e031530a51bf3823ff8c7a5f6456e52849e1b944c779af2527ae7873` |
| `replay(root, live, 20)` (`sort_keys` JSON) | `722b55a58240b0c02724cbdf1982c661eb480bf2d24b620922271503cbe4a929` |

Python sets give `selectors` an insertion order that changes with
`PYTHONHASHSEED`. Rust writes it sorted. No reader depends on that order, so
the digest is over `sort_keys` JSON.

**Lower layers.** Job `f6591gBGQ7H` (`diff-0k7Bi4`) compared the same binary
below the outputs, in a clean clone of the measured tree:

- the CPython `ast.walk` dump and the Rust dump of each of the 1,290 `.py`
  files: 0 differ;
- every module's `Facts`, every shell script's `(modules, files)`,
  `measure_tree` and `generate`: same.

There, Python took 30.6–35.7 s and Rust 1.5–2.0 s per command.

**History.** Job `f6591psLBvX` (`hist-Epe9UY`) ran the measured code on the
trees of the 12 most recent first-parent merges, from `220aa4b9c` back to
`84904dc97`. Each tree came through the same `git archive` path as
`measure_commit`. `measure_tree` and `generate` were byte-identical on 12 of
12 trees. Python took 24.5–31.6 s and Rust 1.6–2.6 s per tree.

**Tests.** With the engine selected, `tests/test_graph_rs.py` runs the same
comparisons, plus a corpus of syntax edge cases checked against live CPython:
adjacent t-strings, f-string debug text and format specs, raw, bytes and
implicit concatenation, relative imports, `TYPE_CHECKING`, `match`, PEP 695
generics, `except*`, CRLF sources and a symbolic link in the tree.

## After #2198

#2198 (`c69fa5506`) made `build_files.generate` cap a test file's
`shard_count` by `shard_count.component_limit`, a static count of the file's
pytest fixture components, and put measured `node_seconds` into a sharded
file's `--budget`. The generated `tests/BUILD.bazel` changed, so the crate
ports both (`shard.rs`, `render.rs`). It counts `range()` lengths with exact
integers of any size, refuses a sign on a bool as `ast.literal_eval` does,
saturates the fixture total, and parses JSON floats exactly
(`serde_json`'s `float_roundtrip`, which adds no crate).

- Binary of the current crate: SHA-256
  `32ecd6788fc9999cd2257c07482709e39d8fe2f6f3e8ee19b94a0063f62569f0` (job
  `f66FK3vMtxo`, `build-addT6c`).
- Before the port, the binary `07792e21…` wrote a `tests/BUILD.bazel` other
  than Python's on the merged tree (job `f66C4qTNBeF`). After the first port,
  generate and every manifest output were the same as Python's on the merged
  tree, and on a copy where all 566 test files shard (job `f6681HvtGTy`,
  `v6-hT221w/stdout`).
- Five edge cases of the cap failed with that first port's binary
  `1ef8a8c6…`: endpoints past 2**128, a step of 2**127 - 1, `range(+True, 3)`,
  three `range(2**63 - 1)` matrices beside an `xdist_group`, and
  `node_seconds` 0.9999999999999999, which it wrote as 1.0 (job
  `f66H1WjdPoV`). `tests/test_graph_rs.py` checks each against Python, with
  `range(True, 3)` as the control.
- The review reply names the final verification of the pushed commit: the
  Rust gates, the tests in both modes and the parity on the merged and the
  stress trees.

## Not measured

- **Syntax that only one parser accepts.** Ruff and CPython can accept
  different syntax. For a module file, a parse failure in either engine stops
  that engine. For an embedded snippet (a string that contains `import `), a
  parse failure switches to the line-by-line fallback without an error, so a
  snippet that only one parser accepts gives different facts. No file in this
  tree or its last 12 merges showed that difference.
- **Lone surrogates.** CPython keeps a `"\ud800"` escape as a lone surrogate,
  which a Rust string cannot hold. The engine refuses such a file by name and
  does not scan it. Python scans it.
- **CPython limits.** Python raises `RecursionError` on very deep expressions,
  and its resolver then returns "unknown". Rust has a 256 MiB stack per thread
  and resolves them. No file in this tree or its last 12 merges reaches that
  depth.
- **Inputs that crash Python.** `Path.glob('/')` raises an exception that
  Python does not catch. Rust does not copy that crash.
- **FIFOs and other non-regular files in the file list.** Python blocks or
  fails when it reads one. Rust refuses it without blocking. Both engines read
  through a symbolic link. `repository_files` and `measure_commit` never list
  a file that is not regular.
- **Unicode `\w`, `\s` and `\b`.** Python's `re` and the Rust `regex` crate
  differ on a few rare code points.
- **The CI gate.** The gate does not select Rust, and no Bazel or hosted-gate
  run used it. So a change to a ported Python file fails no gate. Two such
  changes landed during this work: `fe8646365` added
  `stock_activation_overrides` to the contract reader in `evidence.py`, and
  `220aa4b9c` (#2239) changed how `source_dependencies` treats a bare
  `iterdir()` call and a NUL in a link walk. The crate ports both, and the
  receipts above cover them.
- **The other box.** Only dl380g10 (x86_64) ran these measurements.
