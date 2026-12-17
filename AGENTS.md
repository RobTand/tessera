# Tessera — working rules

Tessera is a wire format, an encoder, decoders, kernels and a vLLM plugin. It
ships bytes that another process must read back exactly, so almost every rule
here is a restatement of one idea: **the thing that is priced must be the thing
that is served.**

`docs/ARCHITECTURE.md` is the current system map. `README.md` is the one-page
statement of what the wire is. This file is the normative contract for anyone —
person or agent — changing the code.

## Core principles

1. **Priced == written == served.** A footprint number, an encoder's cost, the
   bytes on disk and the tiles the kernel executes are one object. A change that
   moves any one of them moves all four or it is a confound. `tests/
   test_audit_byte_baseline.py` is the proof harness; a change that touches
   rendering, planes or layout adds its condition to that matrix or it is
   untested by construction.

2. **No heuristics where an explicit exists.** Derive a threshold from the
   objective, or from a dtype's precision. Never from intuition, and never from
   a round number. An iteration cap is a backstop, not an answer: a descent ends
   at its own fixed point, and the fixed point is what the code tests for.

3. **Pin the rule, not the roster.** A test that restates today's list of
   formats, rungs, planes or lanes passes on the day the list is wrong. Derive
   the expected set from the code that owns it. Pin a roster only when the
   roster *is* the decision.

4. **One rule, one home.** A refusal stated in three modules is three rules that
   will drift. The module that owns the grammar owns the message; everyone else
   calls it. `grammar.require_column_groups` is the shape of this.

5. **Refuse where the bytes are decided.** A width, plane or rate nothing can
   serve is refused at write, by name, with the reason — not at load, as a bare
   reshape error in someone else's process. Fail closed, and say which field.

6. **A claim about another runtime is attested, never asserted.** What vLLM
   executes is read from the contract the plugin publishes, not from prose. A
   `rationale` field explains; it is never the value a gate reads.

7. **A claim needs a receipt, and a screen is not a result.** State no number
   you did not produce. Weight-space and H-weighted numbers are screens; served
   KL against a BF16 teacher at matched bytes is the metric that promotes.
   Say which one you have, and say plainly what you did not measure.

8. **A test must be shown failing before the fix.** A test that passes on the
   unfixed code is worthless. Record the pre-fix failure line.

9. **Measurement is first-class, and telemetry counts as measurement.** Profile
   before and after; the delta is the claim. On GB10 `gpu_utilization` is
   non-diagnostic under load — it reads 96% for a stalled kernel and a saturated
   one alike, and `utilization.memory` is a fake hard 0. Read power against the
   ~140 W envelope and rank by work per joule.

10. **`docs/ARCHITECTURE.md` stays current in the same commit** as any change to
    the wire, the recipe table, the serving lane, the plugin contract or a gate.
    Dated files under `docs/measurements/` are append-only history and never a
    substitute.

11. **Fix the finding where you found it -- file only what you cannot.** A
    defect you noticed and neither fixed nor filed dies with your context. But a
    ticket is not the only record and it is usually the worse one: whoever
    tripped over the defect understands it better than any fresh agent will, and
    that understanding evaporates the moment the task returns. A filed one-liner
    costs a brief, a worktree, a fresh-context ramp-up, a report and a merge, to
    re-derive what somebody already knew. (Rob, 2026-09-03, on a dozen tickets in
    an hour: *"we're just proliferating issues right now that may make sense to
    fix in the context of the way in which they were discovered."*)

    **Default: fix it, on your branch, in a separate commit** (rule 12). That
    buys a readable diff without paying the ticket tax.

    **File instead when the fix is not yours to make:**
    - it needs a decision only Rob prices -- a default moves (except a
      strictly-better uplift that a lead promotes under the standing discretion
      below), bytes move, an `encoder_profile_id` moves, a wire changes, a
      promotion gate is involved;
    - it needs a measurement you are not set up to take -- a serve, a second
      population, the other box;
    - it lives in another agent's live branch (read theirs, never edit theirs);
    - it is large enough to swamp the diff of the task you came for.

    Two bounds, so this is not a licence to widen scope: it covers what you
    **trip over** doing the task you came for, never a hunt for adjacent work;
    and every off-task fix is listed in the report, one line each, so nothing
    lands unannounced.

    **When you do file, timeliness still binds.** Same working session, **before
    starting the next task** -- not at the end of the day, not in a handover, not
    in a summary. A finding held in context for "later" has already failed. The
    bar is **"I believe this is wrong"**, not "I have proved it and scoped the
    fix"; over-filing beats losing a finding, and fixing beats both. State the
    uncertainty rather than withholding until certain.

    **Say which it was.** An issue filed under this rule records whether the
    filer could have fixed it and chose not to, and why. That is how a real
    ticket is told from a deferred one-liner, and without it the backlog stops
    describing the work.

    What an issue owes is otherwise little: the **evidence at `file:line`** (read
    the line; do not repeat a claim), what breaks and under what inputs, a
    **severity**, and what would fix it -- or, when the fix is a judgment call,
    the options and who decides.

    **Severity.** `P0` -- can ship or serve a wrong artifact. `P1` -- a gate that
    cannot catch its own defect, or a wrong or underived number a decision reads.
    `P2` -- provenance, observability, or a claim beyond its evidence. `P3` --
    cleanup with no decision riding on it. `P2+` sits between `P1` and `P2`: an
    important `P2` gap with no `P0`/`P1` consequence, carrying a documented
    urgency trigger -- it blocks an already-required, named near-term acceptance
    or handoff from getting trustworthy evidence, the evidence it needs is at a
    concrete retention or deletion deadline, or measured recurring waste
    threatens an approved campaign's admitted resource window. Name the milestone
    or deadline, or the measurement and its causal effect; a generic blocker or
    "this matters" is not `P2+`, and a demonstrated `P0` or `P1` stays where it
    is -- `P2+` never downgrades it. Two orthogonal labels:
    `measurement-needed` when a GPU or served A/B decides it, and
    `needs-decision` when the answer is a trade only Rob prices.

    **The priority lives on the issue, where anyone can see it.** Every owned
    issue that is filed, reopened or materially re-triaged leads its title with
    exactly one prefix -- `[P0]`, `[P1]`, `[P2+]`, `[P2]` or `[P3]` -- and,
    where the repo label exists, carries that one priority label and no other;
    nonpriority labels coexist untouched. A prose severity, a local ledger or a
    status label is not the canonical encoding. Where the matching label is
    absent, the title prefix stays canonical until a maintainer with label
    authority adds it -- do not substitute `P2` for `P2+` and do not create
    labels without authority. Missing, doubled or mismatched prefix and label
    block handoff and closure until the owner fixes them, and while two readings
    stand, route at the higher one. Reprioritizing leaves a comment: old prefix,
    new prefix, what changed, why, who reviewed it. This applies from here
    forward -- no mass relabelling or retrospective reprioritization of
    historical issues. Severity stays independent of whether the issue is
    blocked, waiting on a measurement, or waiting on a decision.

    **One exception, narrower than it was.** A finding in prose -- a doc, comment
    or docstring -- is *fixed on sight* and never filed: reading the cited line
    IS the verification, so a stale sentence is a one-line commit. (The former
    second exception, that a delegated worker neither fixes nor files, is
    withdrawn. Workers have `gh`, workers fix, and a worker that files says why
    it did not fix.)

12. **Never widen a commit; widen the branch.** One commit does one thing, so a
    reviewer can take it or drop it on its own -- that is the whole content of
    this rule, and it was never a reason to leave a defect unfixed. A second fix
    on the same branch, in its own commit with its own test and its own pre-fix
    failure line, is exactly right (rule 11). A second fix folded into the first
    commit is what makes a diff unreadable, and that is the only thing forbidden
    here.

13. **Layer 1 decodes; Layer 2 searches.** Tessera keeps only what a reader or
    a serving kernel needs to rebuild `W` or `y = Wx`: the wire, `pack_*` and
    `decode_*`, the kernels, pricing and the plan. Encoder search, LDLQ,
    Viterbi, calibration, Hessian capture, scale fitting, clipping,
    distribution selection and allocation belong in PrismaQuant, also for a
    new codec. `tests/encoder_boundary_allowlist.txt` freezes the Layer 2 code
    that is still here: delete its lines, never add one (`docs/ARCHITECTURE.md`,
    "Layer 1 and Layer 2: the encoder boundary").

## Code design principles — Rob, 2026-09-30

When two principles collide, pick the one that cuts future cost in THIS codebase.

HARD RULE: refactor to the principle FIRST, then change behavior.

1. Separation of Concerns — one kind of work per part (UI / domain / persistence / infra). Root principle.
2. Encapsulation / Information Hiding — small stable contract; hide internals.
3. High Cohesion + Loose Coupling — change-together lives together; independents talk narrow.
4. DRY — one authoritative representation of each piece of *knowledge* (not every similar line). Avoid over-DRY.
5. KISS — simplest design that works; complexity is the long-term tax.
6. Single Responsibility — one reason to change.
7. Depend on Abstractions — policy doesn't depend on details; both depend on contracts.
8. YAGNI — no speculative features, frameworks, or "later" hooks.
9. Composition over Inheritance — assemble pieces; don't grow fragile hierarchies.
10. Open/Closed (with discipline) — extend at stable boundaries; only where change showed up twice.

Honorable: Law of Demeter · fail fast / illegal states unrepresentable · optimize for deletion · Unix do-one-thing + compose.

Treat as constraints. Violate slogans when judgment says so.

## Deterministic test authoring

- **Separate verifier units from producer integration.** Verifier-only tests
  construct independent in-memory receipts with matching serve scope. Require
  the real verifier to accept the positive control before mutating it and
  checking rejection against that scope. Integration tests retain real producer
  execution, raw-population fixtures and all existing integration assertions;
  isolating a verifier test is not permission to replace integration coverage.
  Producer coupling was demonstrated in the graph-receipt investigation
  (#1535); the historical timeout mechanism remains unconfirmed.
- **Drive boundaries, exercise real policy.** Use controlled process, signal
  and clock models to cause observable state transitions while real policy
  executes. Expectations must be independently known observable outcomes, not
  self-comparisons, constant success, copied implementation expectations or
  configured mock returns standing in for the result. The retained D30 rewrite
  (`69b6ac4d7a205fd3a1c379699466168896c1783d`,
  `tests/test_graph_attest_d30_memory_guard.py`) is the example:
  `CleanupProcesses` drives process membership and return codes while real
  `Envelope.run` / `_terminate` exercises owned descendants versus an unrelated
  group, cooperative exit without KILL, full grace, absolute-deadline
  truncation, signal ordering and cleanup evidence. Reference that retained
  implementation; do not infer that it is already on the current base.
- **Wait for state, not host time.** Use explicit readiness events or bounded
  condition polls with generous failure bounds, never readiness sleeps. Inject
  clocks for time-policy assertions; elapsed host time is not a correctness
  oracle. Timeouts bound failure, not the expected result. Tests must not depend
  on host load, CPU count, test order or incidental filesystem identity.
- **Own test state.** Seed random state, isolate filesystem state with
  `tmp_path`, and use fake network transports rather than network calls when
  the network is not the integration boundary under test. Preserve real
  integration boundaries and their assertions where they are the objective.
- **Bound resources, never weaken evidence.** Declare CPU and memory budgets
  through existing configuration mechanisms, bounding worker counts and native
  math/build threads within those budgets; do not add launchers or
  deployment-specific constants. Resource admission limits are not
  CPU-count-dependent expected results. Retry-until-green, skips, quarantine
  and weaker assertions are not flake repairs. The one exception is the merge
  gate's quarantine list (`docs/ci_gate.md`): a test that already fails or
  flakes on `master` may be listed there only with an open issue that owns its
  fix, so the queue keeps moving while the cause is fixed. All existing integration,
  submission, xdist, device-population and operational evidence requirements
  remain in force.

## Before finishing

- Run independent selected tests concurrently. Use pytest-xdist with
  `--dist worksteal` and record `--durations` so slow files or cases are
  visible. Bound the combined worker count by the CPUs and memory available
  to the run, and keep native math/build threads at one per worker. A shared
  GPU does not by itself require serial pytest: independent processes isolate
  their Python state and CUDA contexts. Serialize tests that actually share
  mutable external state, or timing measurements that require an idle device.
  Missing pytest-xdist is a test dependency to install in the scoped test
  environment, not a reason to leave the machine idle. The controller's
  `--strict-cuda --surface-json` aggregate retains the device-allocation and
  missing-artifact checks under xdist.
- Targeted tests for every touched module, plus the byte-baseline audit if
  anything about rendering, planes or layout moved.
- **Never compute the master baseline suite to prove your branch is clean.**
  Run the test files your diff touches; for each that fails -- and only those
  -- run that one file against a pristine master checkout. That answers the
  only question a baseline was ever asked ("was this already broken?") in
  seconds instead of a full suite. A delegating coordinator states the known
  baseline in the brief; fifteen agents recomputing one number in parallel put
  a 121 GB box into swap on 2026-09-03.
- **The full suite is the coordinator's, run once on the merge result -- not
  yours, run in isolation.** A branch owes its own targeted evidence: run the
  Bazel test targets that your diff touches with `bbrun` on the self-hosted
  amd64 executor, inside a Flux job (never run a test on a fleet host).
  Bazel's remote cache skips the tests whose inputs did not change. Add the
  pre-fix failure line for every test you added. It does not owe a whole-tree run.
  Fifteen branches each proving the whole tree green *in isolation* is
  fifteen runs that cannot see the one risk that matters -- what the branches
  do to each other -- while making every one of them slow enough to matter:
  under that load a suite went from minutes to a projected ninety on
  2026-09-03, and the merge queue stalled behind runs that were answering the
  wrong question. Integration risk is caught at the integration point, once.
- **A suite count is meaningless without its device population, and the
  CUDA-gated surface is covered by nothing automatic.** Master was red on three
  CUDA-gated tests while GitHub Actions, the x86 pool suite and a local CPU run
  all read green; not one of the three could collect or run them (tessera#112).
  Every run now says which population it covered -- device, skip count,
  uncollected modules, and the skip reasons verbatim -- so read that block
  before believing a pass count, and quote it whenever you record one. A run
  that must cover the CUDA-gated surface says `--strict-cuda` (or
  `TESSERA_STRICT_CUDA=1`; any spelling that is neither truthy nor falsy is
  refused by name). It has three legs, because device presence alone was read
  as more than it said (tessera#152): it refuses a device-less session before
  anything runs; it refuses, at the end, a run in which no test allocated on
  the device, measured from torch's own allocator counter and published as
  `cuda_surface.executed`; and it refuses a run that skipped because this box
  does not hold a checkpoint or serve log a gate needs, which
  `tests/box_artifacts.py` resolves and names (tessera#146). A GPU box that
  lacks those roots must be given them -- each skip reason names its
  environment variable -- or it cannot claim the surface. **That surface is 467 tests** on
  `d11dc01`, measured on one commit by both arms: the device-less x86 arm's
  own histogram there names 467 skips whose verbatim reason is a CUDA or GPU
  path, and the GPU arm on the same commit skipped 13, none device-shaped.
  Quote that, not the issue's 450-480, which subtracted two runs of two
  commits on two boxes. Quote the run mode with it -- the GPU arm ran serially
  (the cu130 venv has no xdist) and was green at 1910 / 0 / 13; the x86 arm ran
  `-n 8` and was **red** at 1406 / 5 / 499, all five failures in
  `tests/test_cuda_surface.py` and caused by `-n`, not by the device. That red
  is the point: it is the first regression on this branch that any signal
  caught, and only the population caught it -- the same files run serially, and
  as a targeted subset on the same box, were green.
  `--surface-json PATH` writes the same population as a table, which is what a receipt should read; under `-n` each
  worker writes its own `surface.<arm>.<workerid>.json` share and only the
  controller writes the population, so a shard can never be read as a run.
  `tools/merge_suite.py` submits the scoped CPU arm through the qualified
  native Flux profile. It starts from an empty environment with explicit
  artifact roots, `PYTHONPATH=src`, and bounded math/build threads. Containers
  use native rootless Podman with immutable local images and scoped dependencies.
  The CUDA-gated route is `tools/merge_suite.py`'s GPU arm on Flux, on aarch64
  with one whole GPU and rootless Podman. The [CPU gate documentation](docs/ci_gate.md)
  cites its one-test strict-CUDA transport canary receipt. The lane is not yet
  qualified. Until it is, the CUDA-gated surface has no qualified
  route. A CPU result cannot establish a CUDA population.
  `--record` appends each arm to the ledger,
  including arms not submitted. Read the mode, device, skip reasons and
  uncollected modules beside every count.
  Each arm saves its launch, native jobspec and job ID before waiting.
  `--resume <receipt dir>` submits nothing and binds that ID's terminal status
  to one population snapshot by command, actual source, path, digest and counts.
  Missing query or cleanup evidence cannot prove green. A native nonzero ending
  or published failure stays red even with missing sibling evidence or a late
  teardown exception. Unknown submission must be reconciled, never retried
  blindly. Historical PB evidence keeps its original meaning.
  The detached source is measured over actual tracked paths, modes and bytes,
  with no declared verifier or executor-generated tracked metadata. Entry,
  publication and xdist-worker source agreement remain required. The named
  native interpreter, standard library and installed dependency contents are
  sealed at submission, entry and exit. A Git HEAD label alone proves none of
  those facts. Only the coordinator launches a full merge population.
- The pre-fix failure line for every test added.
- `docs/ARCHITECTURE.md` updated in the same commit if a normative claim moved.
- Every side-finding fixed in its own commit, or filed with the reason it
  was not fixed. Prose is always fixed on sight, never filed.

## Import graph, Bazel selection, and CI hygiene

- **NEVER introduce an import cycle, including through a lazy function-local import.**
  `tools/bazel/evidence.py` counts function-local imports as graph edges.
  All `src/tessera/` modules are singleton SCCs (`#1801`, `#1912`, `#1915`, `#1914`, `#1917`).
  `tests/test_graph_impact.py` refuses any cycle in `src/tessera/` and refuses any
  rise of `scc_max` above the baseline; open issue `#1916` (PR `#2154`) makes
  `tools/bazel/build_files.py` refuse every multi-module SCC and ratchets
  repo-wide `scc_max` to `1`.
  Use a downward DAG:
  1. Extract shared types, constants, schemas, and contracts into a leaf module below both callers.
  2. Pass callbacks/providers downward (dependency injection) instead of importing an orchestrator, CLI, or registry back from a leaf.
  3. Never build barrel re-exports in `__init__.py` that pull higher-layer modules back into lower-layer consumers, and never import helpers from one `test_*.py` into another (extract shared test fixtures into `tests/_<helper>.py`).
  4. Run `python3 -B tools/bazel/build_files.py --check` and `python3 -B tools/ci/graph_impact_tessera.py check` before committing any new import or module split.
- **No `iterdir()` / directory walks in test or staging helpers.** Enumerate explicit relative file tuples instead of `iterdir()`, `glob()`, `rglob()`, or `os.walk()`; unnamed directory reads break `tests/test_directory_read_census.py` and can slip past scoped PR gates onto `master` (`#2119`).
- **Use `scale_refit=0` in CPU test fixtures that test wiring/discovery/IO rather than refit quality.** Keep default refits (`DEFAULT_SCALE_REFIT = 4`) on CUDA loader tests, joined controls, and the `test_audit_byte_baseline.py` proof harness; set `scale_refit=0` only via test-local patches or CPU-only branches (`#2026`, `#2101`, `#2102`).
- **Fail closed in static AST/scope dependency scanners.** In `src/tessera/_dev/source_dependencies.py` and `tools/bazel/evidence.py`, never narrow a wildcard unless every binding in scope is statically proven — account for PEP 572 comprehension walrus targets (enclosing non-comprehension scope), order-independent `nonlocal`, `global`, and star imports (`#2006`), and never use `exact=True` on non-narrowing directory-glob lookups.
- **Promote strictly better uplifts directly to default-ON and strip old cruft immediately (Rob, 2026-12-02).** Leads (coordinating agents) have Rob's standing discretion to promote strictly-better uplifts (bit-exact or strictly dominating speed / served KL against a BF16 teacher at matched bytes, with live receipts) directly to default-ON, and MUST strip the old cruft and delete the feature/env flag as soon as the uplift is enabled — do not pollute production code with feature flags (`/home/rob/.agent-instructions/docs/small-software.md`); escalate only genuine multi-objective trade-offs. The discretion covers only the default move; every other item that rule 11 keeps for Rob stays with Rob.
- **Keep `FALLBACK` PRs isolated from ordinary Mergify batches and keep `BUILD.bazel` / `graph_impact_baseline.json` in sync.** Do not mix incidental edits to paths in `tools/bazel/gate_fallback.py` (`FALLBACK`) or modules imported by `tests/conftest.py` into ordinary PRs (they force full-suite fallback or whole-suite selection across the entire Mergify batch). After any import-graph gain or module move, run `python3 -B tools/bazel/build_files.py` and `python3 -B tools/ci/graph_impact_tessera.py --write-baseline`, check `merge-tree` + `build_files.py --check` against latest `origin/master`, and keep non-feature diffs net-negative (`/home/rob/.agent-instructions/docs/small-software.md`) or state the concise structural reason.

## AMD RDNA kernels and dual-GPU verification

- **Never trust Python/`pytest` exit codes alone after ROCm init on `void` (`gfx1151`).** `torch 2.12+rocm7.13`'s libkineto `earlyExit()` (registered via `rocprofiler_configure`) calls `_exit(0)` during teardown and rewrites nonzero exit codes to `0` (`#2129`). Export `ROCPROFILER_REGISTER_ENABLED=0` to prevent registration, and still have every ROCm test wrapper read `--surface-json` and assert `counts["failed"] == 0 and counts["error"] == 0` (and standalone harnesses verify an explicit JSON verdict file).
- **Keep `--surface-json` outside the git checkout (e.g. `/tmp`).** Writing xdist shard directories inside the checkout races `git status --porcelain` in `measured_source()` and turns `source_identity.verification` into `"unknown"`; `tests/conftest.py` enforces this in `pytest_configure` before session start by refusing any path resolving inside the checkout (`#2131`).
- **Share one Split-K contract and enforce native ISA gates.** Construct every `SplitCostSpec` via `make_split_cost_spec` (`rdna_regdirect_common.cuh`) and fail closed on non-positive `rho_den`, invalid `partial_width`, or zero capacity/LDS (`#2096`, `#2064`, `#2063`). Verify wave32, zero static LDS, zero spills, and `0 DT_NEEDED` hipBLASLt via `tests/csrc/check_rdna_*.py`.
- **Gate RDNA numeric checks by architecture.** Require bit-exact `torch.equal` on `gfx1201` and on non-cancelling (`mass == |dot|`) elements without a `-0` product on `gfx1151`; derive all `gfx1151.wmma.ones_complement.v1` signed-cancellation and `-0` neighbor bounds from the single shared `rdna_wmma_bounds_one` oracle in `tests/csrc/rdna_wmma_bounds.h` (`#1873`, `#2124`, `#2141`).
- **Serialize and isolate dual-GPU runs (`void` `gfx1151` + `celestia` `gfx1201`).** Confirm idle device (`kfd_processes=0`), clean checkout (`status_entries=0`, `src_hip_files=0`), and verified `source_identity` parity on both GPUs; use `/home/rob/.cache/tessera-amd-work` on `celestia` (never `/home/rob/tessera`), and never extrapolate latency, VGPR occupancy, or PPT GFLOP/J from one RDNA arch to the other.

## Native and Triton kernel boundary invariants

Any entry point that passes raw tensor storage (`data_ptr()`, Triton pointers, or
device index tables) across a Python/CUDA/Triton boundary must enforce its full
ABI contract before launch — including before zero-token early returns and before
any in-place write or `zero_()`:

- **Exact scalar dtype, never `element_size()`.** Check exact PyTorch dtypes
  (e.g. `at::kFloat8_e4m3fn`), never byte width, so `float8_e5m2`, `int8`, or
  `bool` cannot silently enter E4M3 kernels (`#2113`).
- **Contiguity, rank, device, and exact extents on every plane.** Validate every
  linearly indexed tensor and SoA plane (including flat and rectangular word/run
  tables and permutation vectors) at preparation and native entry (`#2110`, `#2113`).
- **Vector-load alignment on every wide-loaded buffer.** Check `data_ptr() % align == 0`
  (16 B for `uint4`, 8 B for paired 32-bit loads) on every operand loaded with
  vector instructions, and clone misaligned prepared buffers into aligned storage
  (`#2111`, `#2113`).
- **PyTorch lazy negation (`is_neg()`).** Raw-pointer reads and writes ignore the
  lazy-negation bit. Either refuse `is_neg()` in eligibility/native gates or call
  `.resolve_neg()` on read-only inputs (after checking storage overlap on the
  original views), and always refuse `is_neg()` on output, workspace, and clock
  buffers (`#2111`, `#2112`).
- **Disjoint outputs before mutation.** Check byte-range non-overlap between
  caller-supplied outputs/workspaces and every live input or prepared weight plane
  before calling `zero_()` or launching a kernel (`#2110`, `#2112`).
- **Validate device-indexed tables before launch.** Bound-check permutation and
  offset tables (`kperm`, `perm`, `word_off`, `run_off`) once at preparation/load
  so out-of-range GPU gathers/scatters fail closed by name (`#2090`, `#2110`, `#2113`).
- **64-bit address arithmetic.** Widen row, token, expert, and packed-word indices
  to `int64` (`tl.int64` / `int64_t`) before multiplying by strides (`rows`, `cols`,
  `2^L`, word offsets) whenever `index * stride` can reach `2^31` (`#2110`).
- **Compile-artifact and cross-boot proof discipline.** Before promoting a CUDA
  kernel optimization, verify zero compiler warnings, raw `ptxas` `0` stack/spill
  bytes, and raw SASS (`cuobjdump --dump-sass`) `0 LDL` / `0 STL` on the final
  binary (`#2035`). When attributing cross-boot serving logit drift, trace
  per-layer tensor hashes through attention and KV cache rather than inferring
  causality from a single-boot MoE comparison (`#2018`).
