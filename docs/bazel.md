# Bazel

Bazel runs the merge gate's test population on BuildBuddy, one target per test file and hosted lane (#1589), and one `rust_test` per crate ([Rust crates](#rust-crates)):

- `//tests:test_x` runs `tests/test_x.py` with the CPU torch wheel, like the hosted gate's torch lane.
- `//tests:test_x.bytes` runs it with no torch, like the no-torch lane. A file that needs a package the lane lacks isn't collected, which is what `tests/conftest.py` decides on the hosted gate too.
  When the file's module-level code always needs a package only the torch lane installs (an unconditional import or `importorskip`, in the file or in every repository module it imports that way; a name resolves only from the repository root, `src/` and `tests/`, and never when it names a standard-library or bytes-lane package), the target is `manual` and tagged `bytes-uncollectable`, so the gate starts no sandbox for it. `tools/bazel/build_files.py` derives that list (`bytes_uncollectable`) into the generated `tools/bazel/bytes_lane.bzl`, and `--check` refuses a stale list (#2806).

The hosted gate's own files stay the sources of truth:

- `tools/ci/gate_requirements.txt` and `tools/ci/gate_torch_requirements.txt` pin the packages.
- `tools/ci/gate_quarantine.json` holds the node-level quarantine.
- `tools/ci/gate_flaky.json` names recorded retry nodes. Its referenced test files are shared data inputs because the collection plugin validates every file before collecting an assignment.
- `tools/ci/gate_budget.json` sets per-test budgets.
- `tools/ci/gate_durations.json` gives file times by lane and node times where measured.

Bazel disables pytest plugin autoload. It loads `gate_collect` and `pytest_timeout` explicitly. The hosted xdist runner also loads `xdist.plugin`.

When Bazel sets `TEST_UNDECLARED_OUTPUTS_DIR`, the runner loads a pytest plugin for TL3b.
It writes `test.outputs/tl3b_outcomes.json` with the selected nodes' native outcomes, reasons, timings, and raw pytest exit code.
An empty shard records pytest exit 5. A missing snapshot marks the receipt incomplete.

Bazel and hosted xdist keep consumers of a module fixture or an `xdist_group` mark together.
A test that uses two fixtures or marks joins their consumers into one component.

The generator requests one shard per 40 seconds of file time, rounded up, with a maximum of eight.
It caps this count at each upper bound on independent components that it has.
The source gives one bound. The generator counts test methods and functions, literal parameter lists, shared fixture requests and group marks. Dynamic collection gives no source bound.
The collector gives the other bound. `component_count` in `gate_durations.json` holds the number of components that the collector counted for that lane and file ([ci_gate.md](ci_gate.md#timing-tables)). Only a positive integer is a bound.
This bound prevents empty shards for a file that is one component and whose source does not show it, such as a file that imports its module fixture.
Node quarantine removes the two bounds, because the removal of a node can divide a component.

Each sharded target receives its own scheduling data with its budget argument.
The collector sums node estimates for each component and assigns the longest component to the least loaded shard first.
Equal costs use collection order. Equal loads use the shard with fewer components, then the lower shard index.
The generator reads node times from that lane and file in `gate_durations.json`. `tools/ci/gate_refresh.py` refreshes them from Bazel `test.xml` ([ci_gate.md](ci_gate.md#timing-tables)).
Unmeasured nodes use the median of the available times for that file.
If only slow-node budgets are available, the collector uses the node limits and the default limit as cost estimates.
Without node estimates, it assigns components in turn. The runner checks each node against its original budget.

The generator sets the Bazel timeout class of a target from three times the largest of these values: the file time, the default budget, each slow-node budget of the file, and each measured node time of the file in that lane.
The generator does not divide the file time by the shard count. A Bazel timeout stops one shard. A component stays in one shard, and each shard pays the start cost of the file again, so one shard can take most of the file time.
A measured `worst_shard_seconds` never lowers a class. It applies only when three times the largest value above is more than 3600 s, and all of these are true: the target has more than one shard, no node of the file is quarantined, the `component_count` is an integer of at least the shard count, and the measurement had at most the target's shards. Its time must be finite nonnegative seconds. Then the target gets `eternal` if three times the largest of the worst shard sum, the budgets and the node times is at most 3600 s. In all other cases, a largest value above 1200 s stops the generator.
The file time is the bound on a shard that does not change with the layout. A file time above 100 seconds gives `long` (900 seconds), and a file time above 300 seconds gives `eternal` (3600 seconds).
The runner still stops each node at its own limit.

## Running tests

Run Bazel through the approved shared `bbrun.py` client. It keeps credentials in request headers and adds the pool headers itself: the `selfhosted-amd64` or `selfhosted-arm64` pool by `--arch`, or BuildBuddy Cloud with `--cloud`, with no fallback. It refuses a command that carries its own routing flag. Use a pushed commit on an approved scratch ref that triggers no workflow; delete the ref after the run is terminal.

```sh
python3 -I /home/rob/prismaquant/tools/ci/bbrun.py test \
  --repo https://github.com/RobTand/tessera \
  --commit FULL_COMMIT_SHA --branch bbrun/tessera-tests \
  --arch amd64 --full-history --timeout 15 -- \
  bazel test --config=remote --jobs=16 \
  --nocache_test_results --noremote_accept_cached \
  //tests:test_alphabet //tests:test_alphabet.bytes
```

- Prefer targeted tests. Keep development runs at one Tessera invocation in flight with `--jobs=16` after all configs. Full sweeps require the migration lead's slot.
- For arm64, use `--arch arm64` and `--config=remote-arm64` together. Without `--cloud`, BuildBuddy refuses each action while the `selfhosted-arm64` pool has no executor.
- For BuildBuddy Cloud, which keeps the actions off dl380g10, put `--cloud` before the `--`; this needs coordinator approval. The client then adds `--remote_exec_header=x-buildbuddy-platform.use-self-hosted-executors=false` and `--remote_exec_header=x-buildbuddy-platform.Pool=default`. Do not write these headers in the command. A Cloud test log shows paths below `/buildbuddy-execroot/`; a path below `/bbs/r/` shows the dl380g10 executor.
- Read the invocation's terminal verdict, logs and final required-key scan. An uncached proof also requires TestRunner execution metadata on dl380g10 for amd64 or sparky/sparklina for arm64. Target summaries alone do not establish execution.
- Use local Bazel only for short queries, with `--max_idle_secs=300`. Development tests use the approved BuildBuddy route above, admitted Flux jobs or GitHub-hosted CI. Under the recorded migration exception, new Tessera work must not start using PrismaBuild again.

Per-test budget overruns appear in `budget_warnings` and the gate summary.
They do not change the test verdict or start another attempt. Hard TIMEOUTs
and assertion failures fail on their first attempt. The static budget-growth
check remains enforced.

## How the build is generated

Every `BUILD.bazel` except `tools/bazel/BUILD.bazel` is generated by `tools/bazel/build_files.py`, from the dependency evidence in `tools/bazel/evidence.py`. Gazelle can't express Tessera's imports:

- tests import other test modules;
- tests put experiment directories on `sys.path`;
- code runs tools and shell scripts by path;
- the packaged `runtime_contract.json` names the modules it loads.

The evidence records real imports only, test paths as data, and path strings only where code runs or reads them. A module launched as `python -m tessera.x` counts as its path. A table of module names (`dispatch_spec.py`'s route builders, `ext.py`'s loaders) is imported only where a module imports by a computed name: that module's own table, or one held by a module it imports. Elsewhere it is no input. A package `__init__`'s function-level imports, such as the vLLM hook `tessera.serving.register`, are inputs of the modules that import the package or one of its attributes, not of its submodules: importing `tessera.serving.lane` runs the package's body, never `register`.

- **One library per module.** Generation reports all multi-module import cycles and stops.
- **Data for the files a module reads.** A native loader gets the sources it names and their local quoted includes. The contract validator gets `runtime_contract.json` and each native source in its extension and stock override tables. It also gets the loader module files that the JSON names for `find_spec` checks. The packaging checks get the full package-data inventory from `pyproject.toml`.
- **A test target's own inputs:** the programs its code launches, the shell scripts it runs and what they name, and `tools/bazel/test_inputs.bzl`. That table covers reads through a root a caller passes, each with its reason.

A test that reads an undeclared repository file finds it missing on the remote executor and fails; it doesn't pass silently.

The C++ that CPU tests compile at run time (torch's `cpp_extension`, Inductor's CPU kernels) uses the `toolchains_buildbuddy` gcc toolchain, pinned to the executor image. The runner hands its compiler to each test as `CC` and `CXX`. No test in the cloud gate needs CUDA.

## Adding a test file

1. Add `tests/test_<name>.py`.
2. Run `tools/bazel/generate.sh`.
3. Commit the `BUILD.bazel` changes it writes.

The same applies after you add a module or an import, or a fixture a test reads. `tests/test_bazel_build.py` fails when a generated file is stale, when a gate file lacks a target in a lane, or when a target the cloud gate leaves out has no reason.

## Rust crates

`MODULE.bazel` adds `rules_rust` with the Rust 1.88 toolchain for amd64 and arm64 executors.
`tools/bazel/BUILD.bazel` calls the `ts_crate` macro of `tools/bazel/rust.bzl` once for each crate in `rust/crates/`.
The macro declares the cdylib or binary of the crate, and a `rust_test` for its unit tests.
The gate population includes every `rust_test`. A change to a source file of a crate selects the `rust_test` of that crate, and each test that gets `//tools/bazel:rust_bins`.

The crate sources are files of the root package, so each crate lists them. A missing file fails the compile.
Each `Cargo.lock` has its own `crate_universe` hub (`@crates_<name>`), which keeps the exact pins and features of each crate.
`tessera-graph-rs` and `tessera-srcdeps-rs` lock the same Ruff revision, but one hub for the two would build `tessera-srcdeps-rs` with the `serde_json` features of `tessera-graph-rs` (`float_roundtrip`, `preserve_order`).
No target reads a `Cargo.toml` or a `Cargo.lock`: the hubs do. Thus a change to one of them runs every test (`tools/bazel/gate_fallback.py`).
`MODULE.bazel.lock` records the digest of each of these files, and `.bazelrc` sets `--lockfile_mode=error` for every command. A command that needs a crate hub then refuses a lock that does not match them; a query that loads only the packages of this repository does not. After a change to one of them or to `MODULE.bazel`, regenerate `MODULE.bazel.lock` with `bazel mod deps --lockfile_mode=update` in a Flux job.

`//tools/bazel:rust_bins` holds the four artifacts and a manifest of their runfiles paths and SHA-256 digests.
A test with a `rust` list in `tools/bazel/test_inputs.bzl` gets them as data.
For each crate in that list, `tools/bazel/runtime.py` sets the variable that names the artifact and the `_SHA256` variable that pins it: `TESSERA_ALPHABET_RS`, `TESSERA_GRAPH_RS`, `TESSERA_SRCDEPS_RS` and `TESSERA_WIRE_RS_BUILT`.
A test gets only the engines that it compares, so the Python reference of one engine does not run through a different engine.
`native_wire` loads only its pinned library and has no variable for a second build. Thus `tests/_wire_rs_fixtures.py` loads the library that `TESSERA_WIRE_RS_BUILT` names with `native_wire.load`, as the engine of the test process. `PINNED` stays the published pin, so the serving contract validates.

The runner sets `TESSERA_RUST_ENGINES=required` for every test. With it, a parity test that has no engine fails. Without it, as in a local run, the test skips.

## Full shard plans

For fallback and post-merge runs, `tools/ci/full_shard_plan.py` reads the live
Bazel query at the tested commit. The query uses `--lockfile_mode=error` so a
stale module lock fails the plan. The planner partitions all eligible rules
and tests into six disjoint shards per architecture. Both architectures use the
`seconds` map in `tools/ci/full_target_durations.json`.
`gate_partition.py` assigns the longest tests first. For unmeasured tests, it
uses the nearest-rank p90, or one second if the inventory is empty or its p90
is zero. Non-test rules go to the shard with the fewest rules.
Each shard records the sum of its estimated test seconds. The 25-minute wall
time target requires a gate measurement.

The planner hashes the complete plan for both architectures into `plan_digest`.
Each Remote Bazel runner repeats the query, writes only its shard to a fresh
temporary `--target_pattern_file`, and returns its `plan_digest`. Git holds no
shard lists or manifest. The controller rejects a shard if its `plan_digest`
differs from the initial plan or the combined population is incomplete or
overlaps. PR runs use a 45-minute limit. Post-merge runs use 55 minutes.

A change to `tests/conftest.py` goes directly to the six full amd64 shards.
Every CPU test reads this file. Other PRs use the bazel-diff selection unless another fallback rule applies.

The PR gate fits a small selection into the planning run. A larger selection uses up to six concurrent runs.
Each shard can take at most one sixth of the eligible amd64 test count, rounded up.
The gate also divides the selected test seconds by one sixth of the full population's estimated seconds.
It rounds each count up and uses the larger one, limited by six and the number of selected tests.
An individual test stays on one runner. The planner balances the tests by duration and assigns each impacted build rule once.
The initial runner and each selected shard combine their assigned tests and build rules in one Bazel command.
For mixed assignments, `--build_tests_only=false --test_tag_filters=-manual` builds manual tests and excludes them from execution.
A failed command lists its assigned build rules. A build-only selection uses `bazel build`.
Selected shards accept cached results. Full shards run uncached.

Each PR controller permits up to six concurrent runs with `--jobs=16` each. Post-merge runs stay serial.
Development runs keep their separate limit of one invocation per repository.
Mergify uses `mode: serial` with `batch_size: 4`, `max_parallel_checks: 2`, and `max_checks_retries: 1`.
It checks up to two drafts of up to four PRs each and retries failed checks once.
Two parallel batch checks can run up to twelve Remote Bazel shards. Workflow concurrency still groups runs by PR.

Bazel and Boundary use the same base and head from `remote_gate.py git-refs`.
The command uses Git and the Python standard library to read the Mergify batch base from a Git note or draft body.
Boundary checks the full set of changes in that batch.
The workflow removes `Mergifyio/gha-mergify-ci` and `scopes-upload`, which could fail with HTTP 618 when they downloaded the CLI.

Excess action demand queues on the executors. Six shards (Rob, 2026-11-06) were sized to aim for a slowest shard of at most 25 minutes
under the former 30-minute queue timeout. If six shards exceed the
45-minute PR limit, report each shard's completed/total targets, wall time and
scheduling-wait share. Do not raise the 45-minute PR limit or rerun a timed-out gate.

TL3 keeps BuildBuddy priority if a fallback batch lands while TL3's queue is backed up.

## Where tests run

Most tests run on BuildBuddy's remote executors. An executor has a few CPUs of a larger host, no network, no `.git`, and every input staged as executable. `tools/bazel/nonhermetic.bzl` names the tests that need more, each with its reason:

- **`runner`:** the test runs on the Remote Bazel runner itself, in its git checkout, which must hold full history. Its result is never cached. The runner is amd64, so the arm64 pass (`--config=remote-arm64`) leaves these out.
- **`gpu`:** every node needs a CUDA device. The target is `manual`, so the cloud gate leaves it out. The CUDA-gated route is `tools/merge_suite.py`'s GPU arm on Flux, with `--strict-cuda`, aarch64, one whole GPU and rootless Podman. The [CPU gate documentation](ci_gate.md) cites its one-test strict-CUDA transport canary receipt. The lane is not yet qualified. Until it is, the CUDA-gated surface has no qualified route.
- **`requires-network`:** the remote executor gets a network.

## Configurations

- `--config=remote`: BuildBuddy cache, remote execution on the pinned Ubuntu 24.04 image, and build events.
- `--config=remote-arm64`: the same, on BuildBuddy's linux/arm64 executors.
- `--config=ci`: CI build metadata, and the per-test receipts that parity reads. Each command, with or without a configuration, refuses a stale `MODULE.bazel.lock`.

The approved client supplies authentication. Never place credentials in a command line, test environment or uploaded event file.

Artifact uploads use Python 3.14's standard-library zstd decoder and the byte-identical vendored scanner. Native runners select a pinned CPython 3.14.0 build 20251014 archive by `uname -m` (`x86_64` or `aarch64`), verify its SHA256 from Astral uv 0.9.5 metadata, and cache the extraction in a private directory. Before reuse, the runner verifies the cached archive and compares the installed tree with it. It then replaces the gate process in place. This needs no pip and gives no key to a child. Other machines fail closed. Bazel's test interpreters remain unchanged. The gate and seeded-breaks harness share one scan-and-publish boundary: scan fixed `gate-artifacts` staging, then publish it to the runner's automatic upload directory. Both entrypoints select the same scanner runtime. Hosted scans use `gate-output`. Any file still reported as not scanned is excluded with a diagnostic, and the remaining set must pass a clean second scan. Secret hits and unknown scanner diagnostics fail and clear the upload set.

Native history hydration requires the standard Remote Bazel clone's object-pack directory at `.git/objects/pack`; an unexpected Git pack location fails closed before marker cleanup. Directory reads use explicit checkout anchors and cleanup consumes the already enumerated path list. The unnamed-directory-read ratchet holds at 116 modules and 168 sites. Its only exemption is the exact path and SHA256 of the byte-identical vendored third-party scanner, not repository code. A changed byte or another path counts again.

The repository directory-read census is isolated in `test_directory_read_census` on the uncached runner lane. It verifies that every eligible tracked Python source appears in its measured graph before checking the 116-module/168-site ceiling. Scanner unit tests keep their remote placement.
