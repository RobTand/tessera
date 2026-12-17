# Merge gate

The merge gate runs on Bazel through BuildBuddy (#1589); [docs/bazel.md](bazel.md) describes the build.
`.github/workflows/gate.yml` keeps the required check names: `pr-gate` on ordinary pull requests, needed to queue, and `gate` on Mergify's batch drafts, needed to merge. It has three working jobs.

Mergify checks up to four PRs per batch (`batch_size: 4`) and up to two drafts at once (`max_parallel_checks: 2`).
PRs touching `tools/ci/gate_quarantine.json` match the `quarantine` queue rule (`batch_size: 1`) ahead of `default` so quarantine-only policy checks are never combined with code PRs in one batch.
In `mode: serial`, each draft includes all batches ahead of it.
Mergify retries failed checks once (`max_checks_retries: 1`).

Bazel and Boundary run `remote_gate.py git-refs`, which uses Git and the Python standard library.
For an ordinary PR, the base is the first parent of GitHub's merge commit and the head is that merge commit.
For a batch draft, the head is the draft commit and the base is Mergify's `checking_base_sha`.
The resolver reads the Git note first, then the first YAML block in the draft body.
It fails the job if neither source gives a valid base.
Both jobs use that base to check all PRs in the batch.
The workflow replaces `Mergifyio/gha-mergify-ci` and removes `scopes-upload`, which failed on HTTP 618 during CLI downloads.

- **Bazel.** It starts `tools/ci/bazel_gate.py` on a Remote Bazel runner through `tools/ci/remote_gate.py`.
  - bazel-diff v70.0.2 selects the impacted targets.
  - A change to Bazel's own inputs (`MODULE.bazel`, its lock, `.bazelrc`, the root `BUILD.bazel`, `tools/bazel/**`, the `Cargo.toml` or `Cargo.lock` of a crate), to `tests/conftest.py`, to `gate.yml` or to the gate scripts tests everything.
    For `tools/bazel/test_inputs.bzl` and `tools/bazel/bytes_lane.bzl`, bazel-diff selects the rules whose inputs or tags changed; an edit that changes no rule hash tests everything. A change to the full shard planner selects every test.
  - A Python file no target holds fails the gate: the BUILD files are stale. Any other file no target reads selects nothing.
  - Detection that can't establish what to test fails the gate; it never passes empty.
  - The initial PR runner and each selected shard combine their assigned tests and build targets with `bazel test --build_tests_only=false --test_tag_filters=-manual`. Bazel builds explicitly named manual tests and excludes them from execution. A nonzero exit fails the gate even if every selected test reports `PASSED`. The failure message lists the requested build targets. If the selection contains only build targets, the gate runs `bazel build`.
  - The selected tests run on amd64 remote executors, and the runner lane on the runner's own checkout.
  - After checkout, the PR runner starts the input and graph-impact checks alongside shard planning or inline Bazel execution. Three Python checks verify generated BUILD files, the lock export and population parity in parallel. The gate prints their output in command order. Graph impact reads the base with `git archive` and fails a deepening change. Post-merge overlaps the input checks with the full plan.
    The gate exempts promoted staged sources from existing-source fanout growth and exempts their new consumers from existing-test reach growth.
    A base source is staged if no production source in another package reaches it. Tessera excludes `experiments/` from production.
    A new edge from a base production caller in another package enters a staged source. Promotion can follow edges between staged sources downstream of that entry.
    Every existing test that gains a source must already reach an entry caller through base imports or launched programs.
    The gate subtracts `data_only_reach` at this check. Test selection, fanout, reach budgets and peer coverage use full reach.
    One same-package base peer must cover all existing tests that now reach the source. A source already in a test's reach still counts toward its budget.
- **Boundary.** On a hosted runner with only the no-torch pins, it keeps the proofs the no-torch lane made beside its tests: the byte layer imports without torch, an empty denylist refuses, the wheel and sdist ship what they must, and the standalone-boundary and encoder-boundary allowlists only shrink (`tools/ci/gate_boundary.py`). `tools/ci/gate_policy.py` adds the base-relative policies below: budgets never grow, and quarantine grows only in a change of its own, with open owners.
- **Post-merge.** A user timer on dl380g10 (`record-backstop.timer`, owned by the Fleet lead) starts it with `workflow_dispatch` 3 minutes after 03:17, 09:17, 15:17 and 21:17 UTC, when master moved since the last finished record, green or red; it runs no test on the host (since 2026-11-17: GitHub's schedule came hours late or not at all; before 2026-11-16 the record ran on every push). If a slot has no record 30 minutes later, the CI-speed watch reports it, and a lead starts one with `gh workflow run gate.yml -R RobTand/tessera --ref master`. Six disjoint shards per architecture cover `//...` on amd64 and arm64, excluding manual/GPU targets (including `bytes-uncollectable` `.bytes` targets, which cannot collect a test without torch) and the amd64 runner lane on arm64. Its window starts at master's head of 7 hours ago. It records `POST_MERGE_RECORD` with every PR merged in the window; for each failure it says whether the window's selection would have caught it. An architecture that executes no test is an error. A red record is bisected by hand over the window's merges; for one merge, `remote_gate.py main --base <head before the merge> --head <merge> --prs <PR> --failed <labels>` runs only that merge's own selection and records its verdict (`detection-miss` or `selected-but-failed`).

**Impacted PR runs.** The initial runner checks generated inputs and graph impact once.
It also runs the selected tests and builds if they fit one shard.
The count limit is the eligible amd64 test count divided by six, rounded up.
The time budget is one sixth of the estimated test seconds for that population.
Each estimate uses the full run's per-target timings and its default for unknown labels.
The larger of the two budgets' required shard counts sets the number of runs, up to six and the number of selected tests.
The planner assigns the longest tests first and respects the count limit. Each impacted build rule goes to one shard.
Each runner verifies its assignment against a SHA-256 digest of the base, head and ordered shard hashes.
The controller checks each test and build label against its planned shard before merging the results.
A failed test, build, input check or runner fails the gate. Budget warnings retain the test label.
Selected shards use the normal PR cache settings.

**Full runs.** Fallback and post-merge selection return a plan with six shards per architecture. Each shard is a separate Remote Bazel run.
The PR gate uses a 45-minute limit. The post-merge workflow requests 55 minutes and runs the shards in order.
PR controllers can use up to six concurrent runs with `--jobs=16` each.
Development runs keep their limit of one invocation per repository.
Mergify gives each draft check 60 minutes and requires `gate` to pass before merge.
Two parallel batch checks can run up to twelve Remote Bazel shards.
Excess demand queues on the executors. Six shards (Rob, 2026-11-06) were sized to aim for a slowest shard of at most 25 minutes under the former 30-minute queue timeout. If six shards exceed the 45-minute PR limit, report each shard's completed/total targets, wall time and scheduling-wait share. Do not raise the 45-minute PR limit or rerun. Per-PR/per-SHA workflow concurrency remains, without a shared job group or scheduler. TL3 keeps BuildBuddy priority when a fallback batch lands while its queue is backed up; no scheduler is added.

The controller polls immediately. Pending responses on polls 1 through 5 start three-second waits. Later pending responses start five-second waits. After an API error, the controller waits up to 15 seconds within the deadline. It retries three consecutive errors. A successful poll resets the count.

A runner's first disconnected status opens a single reconciliation window of up to 10 seconds, within the original deadline. Each shard polls independently at two-second intervals during reconciliation. The controller reads execution status for the same invocation ID. A single completed `RemoteBazelRun` execution with a nonzero RPC status or command exit code fails the shard immediately. A partial status for the same ID restores normal polling. A later disconnect continues the same window and does not open a new one. A complete status for the same ID proceeds to receipt verification. If reconciliation expires, the shard fails as disconnected. Reconciliation submits no new runs.

Each full run uses `tools/ci/full_shard_plan.py` at the tested HEAD. The planner queries Bazel and balances measured tests longest-first across six shards per architecture. Both architectures use the maximum observed amd64 target runtimes in `full_target_durations.json`. These measurements include startup and exclude scheduling wait. New tests use the inventory's nearest-rank p90, or one second when the p90 is zero or the inventory is empty. Non-test rules go to the shard with the fewest rules.

Each runner writes its sorted labels to a fresh temporary file and passes it to Bazel with `--target_pattern_file`. Git holds no shard lists or manifest. Each shard reports the `plan_digest` for both architectures. The controller requires the initial digest, the tested HEAD, and six disjoint results that cover every planned rule and test per requested architecture. The merged record keeps every invocation ID. Missing results, build errors and hard timeouts fail the run. Full runs disable remote cache reads and local test-result caching.

**Cancellation.** The controller records each BuildBuddy invocation ID in `$RUNNER_TEMP/remote-shards.txt` when BuildBuddy queues the run. A failed PR shard stops its pending siblings, including submissions that receive an ID during cleanup. A red PR result keeps every admitted ID and the failing shard's diagnostics. Post-merge runs still collect all shard verdicts. After a failed or cancelled gate step, the job reads the record. It looks up each runner and requests cancellation for unfinished Bazel children before the runner. A cleanup error identifies the run and preserves the gate verdict.

When a same-repository PR or Mergify draft closes, `cancel-closed-gate.yml` cancels pending, queued and in-progress `gate.yml` PR runs for its head branch and commit. It checks the head repository and uses the PR number when GitHub supplies it. A run created after the close is outside that request.

**History.** Before the first Bazel query in every runner, the client hydrates all origin branches, tags and blobs with the approved bbrun full-history preflight. It verifies the tested HEAD is unchanged, that no reachable objects are missing, and that no shallow or promisor metadata remains. Fetch disables automatic GC and maintenance. Cleanup accepts an already-removed promisor marker; other failures retain their stage and type without Git diagnostics or exception messages. Interrupts propagate.

**Final verdicts.** Required checks require the complete Bazel job to succeed, including its final keyed artifact scan. A post-merge selection error remains a `gate-error` while every full shard still executes. Unknown selection is not published as a measured detection miss. Any failed generated-input or parity check sets `gate-result.json`'s final `verdict` to `fail` and exits nonzero. Its existing `inputs` strings retain the check command, exit code and last 8192 diagnostic characters. Selected tests, failed-test labels, budget warnings and full population plans remain available.

**Budgets.** Per-test budget overruns appear in `budget_warnings` and summaries without changing a verdict. The gate reads only the warning files that the build events of its own Bazel invocation name, because `bazel-testlogs` on a runner also holds the outputs of older runs. Bazel records assertion failures and hard TIMEOUTs on the first attempt. The budget-growth check remains enforced.

**Secrets.** No child the gate starts on the runner, other than Bazel, gets `BUILDBUDDY_API_KEY`, `MERGIFY_TOKEN`, `GITHUB_TOKEN` or any `*_API_KEY` or `*_TOKEN`. `tools/ci/check_no_secret_leak.py` must pass before any artifact upload.

CUDA-gated tests are not covered: every Bazel test runs with `CUDA_VISIBLE_DEVICES` empty, and the 30 files whose every node needs CUDA are tagged `gpu` and left out. Their route is `tools/merge_suite.py`'s GPU arm on Flux, with `--strict-cuda`, aarch64, one whole GPU and rootless Podman. The transport has the canary evidence below, and the lane is not yet qualified. Until it is, the CUDA-gated surface has no qualified route.

The strict-CUDA transport canary's coordinator is `ƒGTy24paUP`, child
`fGU3RLzvBq`. Its record directory is
`/mnt/shared/flux-migration/pq-tessera/jobs/unit4-tessera-strict-cuda-canary-01/`.
`population/receipt.json` records strict-CUDA mode on one NVIDIA GB10 with
torch 2.11.0+cu130: 1 passed, 0 failed, 0 skipped, no skip reasons and no
uncollected modules. `strict-cuda-proof.json` records one allocating CUDA test,
container removal and no cleanup errors. `fresh-resume.stdout` reports a green
GPU population and names `resumed.receipt.json`. This is a one-test transport
canary, not qualification of the CUDA-gated surface.

The populations, budgets and quarantine rules below come from the hosted gate that Bazel replaced. They carry over into the Bazel runner (`tools/bazel/python_runner.py`).

## CPU populations

Both lanes start with the selected test files. The bytes lane has no torch.
`tests/conftest.py` reports files it cannot collect because their third-party
dependencies are absent. It also proves byte-layer imports, the empty-denylist
refusal, the shrink-only boundary allowlist, and the built wheel and sdist.
The torch lane must report torch and zero uncollected modules. The runner
enforces this, and setup asserts a CPU torch installation.
The torch lane installs CPU torch 2.11.0 and Triton 3.8.0 from pinned
requirements. Triton is needed to import native owners for CPU metadata tests;
it does not make these runs CUDA qualification. The runner sets
`CUDA_VISIBLE_DEVICES` to the empty string and one native math thread
(`tools/bazel/runtime.py`). It disables pytest plugin autoload
(`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`) and loads `gate_collect` and
`pytest_timeout`. Each target runs one file. The collector groups connected
consumers of module-scoped fixtures (within each file) and explicit
`xdist_group` marks into components, so each shared fixture builds once, and
it gives whole components to the target's Bazel shards ([bazel.md](bazel.md)).

Every target writes its `--surface-json` population outside the checkout to
keep the measured source clean, and records each node's outcome, the skip
reasons and the file's count of fixture components in `test.outputs/inventory.json`.
The population reports device presence, CUDA allocations, uncollected modules,
and verbatim skip reasons. CUDA-gated tests skip on these runners. A CPU pass
does not prove the CUDA population. The Flux GPU arm described above is not yet
qualified. Until it is, the CUDA-gated surface has no qualified route.

## Timing tables

`tools/ci/gate_durations.json` gives each test file's time in each lane. For refreshed files it also gives node times and, where a refresh supplied an inventory, the count of fixture components. The generator reads them to set shard counts, timeout classes and shard balance ([bazel.md](bazel.md)).
`tools/ci/gate_refresh.py --manifest MANIFEST.json` refreshes the files that a manifest names from Bazel `test.xml` files. The manifest gives, for each `test.xml`, its tested commit, BuildBuddy invocation, test label and shard, so one refresh can take runs of more than one commit.
A file's lane time is its largest summed JUnit time over the runs, with every shard included. Quarantined nodes are left out. A node time is the largest time of that node over the runs. A file that ran in one shard keeps its node times: its new file time can give it more shards, and a slow node must then hold the timeout class.
For a file that ran in more than one shard, `worst_shard_seconds` gives the largest summed time of one shard over the runs, with the same exclusions, and the largest shard count of those runs. A refresh of a file in one shard removes the entry. A `component_count` must be below 2^64, because the Rust BUILD generator reads it as an unsigned 64-bit integer.
The tool refuses a run that is missing a shard, that failed, timed out or crashed, that holds another file's cases, or that has a time that is not finite nonnegative seconds. It refuses an invocation whose runs name two tested commits. It records the commit, invocations, shards and `test.xml` digests under `bazel_source`.
A run in the manifest can also name the `test.outputs/inventory.json` of the same run as `inventory`. The collector counts the fixture components of the whole file before it removes the nodes of other shards, and the runner records the count there. Thus each shard of an invocation gives the same count, and one inventory of an invocation is sufficient.
A file's `component_count` is the largest count over its invocations. The tool refuses an inventory of another file or lane, a count that is not a positive integer, and two different counts in one invocation. A file that collects no test has no positive count: give its run without `inventory`.
A refresh replaces the entries of a file. Thus a refresh without an inventory removes the old count of that file. The tool records the digest of each inventory under `bazel_source`.
Files that no manifest names keep their earlier hosted estimates and the provenance of those estimates.
The tool does not change budgets: `tools/ci/gate_policy.py` refuses budget growth.
The loaded runs of 2026-12-12 showed a node time move by a factor of 1.7 between two runs, so a refresh takes more than one loaded run.

## Per-test budgets and quarantine

`tools/ci/gate_budget.json` enforces an 80-second default, derived by rounding up
twice the largest measured cold planning consumer, 39.884 seconds. That shared
initialization can be charged to different consumers on different workers;
the previous 20-second default failed otherwise passing qualification attempts.
The retained observations name each consumer, architecture, run, and attempt.
Exceptions for cases above the default use twice the largest
observed case duration, rounded up. The default and exception list cannot
grow against the event's base commit. Enforcement uses the runner's 1.5 tolerance.
The gate now runs on the self-hosted amd64 pool, where a loaded run is slower
than the hosted runners that gave the first exceptions. One recalibration
(Rob, 2026-12-12, [the loaded pool budget issue](https://github.com/RobTand/tessera/issues/3017))
applied the exception rule to the loaded fallback runs 48951981390,
48958800444 and 48965488194: nine cases above the default got an exception,
and four exceptions below twice their largest loaded time grew to it.
One of the four, the 216-second exception, uses 107.664 seconds from run
48943480693, an impacted selection of 15 tests and not a loaded fallback
run; the three fallback runs alone give 206 seconds.
`slow_source` in the table names the run, tested commit, BuildBuddy
invocation, shard, `test.xml` digest and seconds of each largest time. With
the 1.5 tolerance, the node timeout of each of these cases is at least three
times its largest loaded time. The default stays at 80 seconds: its named consumers
took at most 20.982 seconds in those runs.
[The recalibration change](https://github.com/RobTand/tessera/pull/3033) landed
that growth under a one-time exception in `tools/ci/gate_policy.py`.
The change for [the removal issue](https://github.com/RobTand/tessera/issues/3036)
deleted that exception. The growth rule has no exception in code.
An unavailable base commit gives no verdict. These are hang limits, not a
fine-grained cost ratchet. The tolerance is a runner constant. The default pytest timeout is 300 seconds;
when a measured slow-node budget times 1.5 exceeds that cap, the collector
uses that exact allowance for the node. The global timeout cannot stop a
measured exception before its allowed budget. Final JUnit budget checks
still enforce the unchanged JSON limits and tolerance.
The Bazel runner sends every slow-node budget of a file to the collector.
The collector refuses a budget that is not an exact collected node of that
file. It compares before it removes other shards and quarantined nodes. A
file that collects no test in a lane, such as a torch file in the bytes
lane, is not compared in that lane.
Bootstrap limits include cold-worker observations from both architecture
assignments of the fixed partition. Timings include setup and teardown through
xunit1 JUnit. Scheduling group
suffixes are removed from test names before budget and evidence lookup;
parameter values retain their original identity.

`tools/ci/gate_quarantine.json` records exclusions and their owning issues.
The policy compares lane, target and owner against the PR base. Entries can
only shrink, including narrowing a whole file to an exact node with the same
owner. Growth or changing an owner requires a PR touching only the quarantine
file and optional Markdown or reStructuredText docs. Rename checks include both
the source and destination paths. When the base has no policy,
the initial reviewed policy bootstraps with the gate. An unreadable base gives
no verdict. The plan checks owners using its job token with `issues: read`;
closed issues and PR numbers fail policy. GitHub unavailability gives exit 75.
Collection validates every exclusion against exact collected node IDs or whole
files and removes items by equality, never pytest's prefix-based `--deselect`.
The torch lane validates entries from modules unavailable to the bytes lane.

`tools/ci/gate_flaky.json` maps exact pytest node IDs to an open deflake issue
and a reason. The planner reuses the quarantine owner client and job token;
closed or missing issues and PR numbers fail policy. It includes marked files
in every selection, so collection refuses missing nodes even on unrelated
changes. `gate_collect.py` runs a marked failing item at most twice, with
normal fixture teardown between attempts. Unmarked failures are final.
Every retry emits `GATE_FLAKY_RETRY` with its node, issue and reason in pytest
output and the shard's job summary. The report crosses xdist to its controller,
which writes the summary once. JUnit records the final outcome and retry issue,
and includes both attempts' time in the node's budget.
Remove a mark in the deflake fix before closing its issue; a remaining mark
with a closed owner fails the next plan.
Never rerun a gate to obtain a pass. This single item retry requires an
explicit mark with an open owner; it does not retry a failed gate or shard.

The three projection artifact mutation cases are excluded under open issue
[the projection fixture issue](https://github.com/RobTand/tessera/issues/1566). Their module-scoped
safetensors fixture contaminated later consumers in the first hosted canary;
the consumer tests remain active. One shape accounting node depends on a host-local
PrismaQuant checkout, owned by [the portable accounting test issue](https://github.com/RobTand/tessera/issues/1567).
The six A4 CPU wire proofs previously excluded under
[the portable A4 fixtures issue](https://github.com/RobTand/tessera/issues/1568)
are restored and run against committed portable representative A4 span-2
fixtures in `tests/fixtures/a4_wires/` (while preserving `TESSERA_A4_WIRE_DIR`
and shared box-artifact overrides).
The historical Stageprev receiver-name proof required the published PB source
tree, recorded under [the observer contract issue](https://github.com/RobTand/tessera/issues/1562).
That operative scenario and its dedicated tests are now archived under
[archive/flux-migration/4C-7/](https://github.com/RobTand/tessera/tree/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/4C-7).
All matched-reach tests remain active. A worker group derived from fixture scopes builds
their shared grid fixture once. The fixture also reuses standard-normal inverse-CDF
samples across sigma searches, then applies the original scalar multiplication.
Bit-for-bit tests compare it with the encoder's source at every tested width.
Its patch is scoped to fixture construction; production code is unchanged.
The five consumers previously excluded under [the fixture cost issue](https://github.com/RobTand/tessera/issues/1569)
are restored. Grouping alone passed ARM but still timed out on hosted x64;
standard-sample reuse removes that repeated inverse-CDF work.
The remaining tests in those modules stay active. The T4 prepare-inputs tests
validate their declared inputs with Tessera's own reader instead of being quarantined. Hosted failures must be investigated and assigned
an open issue before exclusion. No exclusion claims CUDA coverage.

## Branch protection

`ci.yml` provides the required `branch rule` check on pull requests, including edits.
Authenticated Mergify batch drafts bypass its PR naming step.
`pure` runs before `publish` on `v*` tag pushes. It also runs when a fork PR opens, reopens or receives new commits.
Fork PRs lack the BuildBuddy secret. For same-repo PRs and Mergify drafts, `gate.yml` runs the no-torch proofs in `Boundary` and the selected bytes tests in `Bazel`.
Newer PR code runs cancel older runs in the same PR group. Each PR edit runs in its own per-run group (`github.run_id`) so a body edit cancels neither an active code check nor an overlapping `branch rule` edit run.

## Qualification

The fixed-master inventory, hosted canaries, measured durations, budget
exceptions, and quarantine owners retain their source SHAs and historical
PrismaBuild action keys from rollout. New evidence identifies its Flux job,
BuildBuddy invocation or GitHub-hosted run and includes the terminal verdict
and logs. Initial hosted measurements enable
budget enforcement; three passing full canaries are still required before
qualification is complete.

Boundary-proof failures produce final failure records before pytest starts.
Passing records require both timing evidence and a controller population with
no CUDA execution. The benchmark import probe added by current master is
quarantined at one exact torch node under its open P2 owner because the probe
and benchmark import are outside the gate repair footprint.
The quarantine planner checks that every excluded node has
an owning issue that remains open. Reruns swap the architectures by shard index
so each file can be qualified on both architectures.

`tools/ci/gate_evidence.py --manifest RUNS.json --output REPORT.json` reads
retained JUnit repeats and their CPU populations. `--durations-output` writes
the per-lane median file times. `--budget-default-seconds` sets the measured
bootstrap default; `--budget-output` builds a bootstrap exception
list from hosted observations, using twice each measured maximum rounded up.
Every source JUnit digest is retained. The manifest records lane, repeat,
JUnit path, surface path, and the job or hosted run and artifact. Historical
manifests retain their PB action keys.

Each xdist worker publishes a collection receipt. Every assigned file must
appear in that receipt or in the population's explicit missing-dependency
list. Collected helper modules with no test items remain accounted for. An
all-skipped or all-deselected assignment can pass with pytest exit 5 only when
those collection and population checks complete. It never claims a CUDA pass.

The first four-job trial used two shards per lane. Its ARM torch job alone
took 585 seconds after a 67-second plan, already beyond the ten-minute gate
target before aggregation. Four shards per lane reduced the cost. A later full trial passed in 581
seconds with file-based worker scheduling; grouped consumers let independent
cases share workers instead of serializing each file. Final-head canaries
measure this scheduling change.

`--canary-manifest CANARIES.json` also accepts retained GitHub metadata as a
list of objects with `run` and `jobs` fields. `run` is the REST workflow-run
response, and `jobs` is its jobs array. The report measures from run creation
through completion of the final `gate` verdict step, including scheduler delays.
It retains the job-level completion timestamp as well. On 2026-11-01, GitHub
reported job completion about one hour later than the completed verdict and
cleanup steps. The report uses the verdict step and each shard's `Complete job`
step when present, falling back to job timestamps for older metadata. A
step timestamp before the run origin or job start belongs to a different clock.
In that case the report uses job completion as a conservative upper bound and
names that timing basis. It never subtracts a guessed clock offset. A
rerun entry must also supply `requested_at`, the UTC timestamp retained when
its REST rerun request was sent. GitHub keeps the original `created_at` on
reruns, so it cannot measure later attempts. Without that timestamp, a rerun
has no wall-time verdict. The report
reports p50 and nearest-rank p90 for completed passing runs. With three
qualifying samples, p90 is the maximum. It and retains failed
runs separately. Per-shard times separate dependency installation, the test
step, and other job work. Missing timing evidence stays null. A timing report
with fewer than three passing full canaries does not complete qualification.

The quarantine schema accepts only `lanes` and `issues`, with exactly the
`bytes` and `torch` lists and one owner per listed target. The planner parses
that file once; growth checks, open-owner checks and deselection use those
same records. Extra keys, including the former test-only `entries` shape,
are policy failures. The comparison uses the event's base tip. A stale PR
that still carries an entry removed on master must merge master before it
can pass. A Mergify batch containing quarantine growth and another PR's
code fails the quarantine-only rule; land the growth separately first.

The final required-key scans run under Python 3.14 to decode compact zstd execution logs. If the pinned scanner still reports a file as not scanned, the upload wrapper excludes that file and requires a clean second scan. A secret hit remains fatal even when an incomplete scan takes precedence in the core's exit code. The vendored scanner bytes are unchanged. Native artifacts are scanned in the fixed checkout staging directory before publication; hosted artifacts are scanned in `gate-output`.
