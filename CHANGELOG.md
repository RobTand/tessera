# Changelog

## 2026-12-02 Checkpoint activation selection (contract v74, #2185)

All members of a fused module must use the same activation operator.
The exporter writes `tessera_activation_v1` when a selected operator requires it.
T1-only checkpoints keep `tessera`. The plugin registers both names.

## 2026-12-02 Stock NVFP4 routed T2 on SM121 (contract v73)

Contract v73 publishes the IMG-N compressed-tensors override, its four inspected module hashes and its native source hash.
The eight NVFP4 row-term vectors name the retained SM121 library.

## 2026-12-02 Frozen two-term activation contract (v72, #2176)

The `activation_operators` table defines four quantizers. The `supported_quant_methods` list names their checkpoint methods.
Legacy FP8 uses rank-local K. Both two-term quantizers use full logical K for each term.
The `cell_kernel_key` includes the activation contract and `graph_mode`.
The `activation_quantizers` schema moves from v2 to v3. It retains the static tables and adds GB10 row-term vectors.
The empty `stock_activation_overrides` registry defines how a stock checkpoint can select a runtime-qualified override.

## 2026-12-02 E2M1 WINDOW rung coverage (contract v71, #1805)

WINDOW readers now publish `allowable_rungs`. The E2M1 reader accepts q128 through q1024 on its span-1 LUT16 L14 wire.
The four E2M1 serving cells retain their R896 route census.

## Issue #1575: benchmark import context

The benchmark does not require a standalone file-spec import.
`experiments/t8r_speed/bench_t8r.sh` runs the benchmark as a script.
`bench_t8r.py` documents script usage and imports its sibling by name.
The probe adds the script directory to the import path.
The reported missing-helper failure was not reproduced by the current probe.
The CPU check passed the no-vLLM probe and skipped the real-vLLM probe.
This CPU result does not qualify CUDA.

## 2026-11-16: restore default-off decode-once E4M3 prefill, issue #1736

Leave TESSERA_E4M3_DECODE_ONCE unset to keep the packed window pair at every M.
Explicit 1 retains the experimental eager resident lane and its compiled-forward refusal.
No contract cell, launch pair set, kernel or MIN_M changes.

## 2026-11-16: qualify IMG-N routed E4M3 scope, contract v70, issue #1699

Name the current class pair at the four existing rungs in decode and batch.
Keep historical identities. The TP2 census records both ranks at all four rungs.
The full 82-file CPU proof passes: 1,887 tests pass and 24 skip. Both generated-file checks pass.
Grade remains `route_only`.
See `docs/measurements/2026-11-16-img-n-v70.md`.

## 2026-11-15: re-qualify eight stub route cells, contract v68, issue #1683

Mint E2M1 R896 on IMG-G and BF16 on IMG-N for TP1 eager resident decode and batch.
Use scoped execution receipts for the measured current pairs. Historical receipts retain their identities.
No kernel, pin, default, quality, smoke or TP2 claim changes.
R4 job `ƒ2j483KUNKZ` adds the exact 11-vector IMG-G activation receipt.
Receipt: `experiments/results/glm53_requal_v68_activation_quantizers.json`.
SHA-256: `fb2904a0397db6c6a5e1213ea8982a01f6fae1a715800043f1cf34be4f0bc987`.
Evidence: [measurement](docs/measurements/2026-11-15-cell-requalification-v68.md).
## 2026-10-22 — keep PQ2459 preflight tests dependency-aware (issue #1124)

Skip only the sealed-parser preflight cases when tensor dependencies are absent.
Keep both backend-dispatch cases runnable in the Torch-free hosted pure job,
and include this module in the existing missing-Torch body regression.
Published fixture bytes, source archive, pins, and qualification state are unchanged.
Verification is appended to [the repair evidence](docs/measurements/pq2459-cached-routed-repair-20261022.md).

## 2026-10-22 — initialize cached-routed fixture export plans (issue #1124)

Build the existing supplemental plan for cached-routed exports before preflight or backend dispatch.
Preserve routed recipes, select the eleven dense supplements, and pass other tensors through.
Dense-only and routed-reference modes, published fixture bytes, pins, and qualification state remain unchanged.
Regression coverage and receipts are recorded in [the repair evidence](docs/measurements/pq2459-cached-routed-repair-20261022.md).

## 2026-10-10 — pure-check correction for PQ2459 fixtures (issue #1124)

Name the pinned serve image through the contract field in scope.json, not a copied digest.
Qualify the authorization note references as RobTand/prismaquant#2459 and rebind the packet scope digest.
Wire bytes, cells, entry points, and qualification state stay unchanged.

## 2026-10-09 — additive PQ2459 fixture inputs (issue #1124)

Publish the eight-cell fixture input packet for PrismaQuant #2459.
The packet binds actual wire bytes from three additive artifacts to family, structure, q256 rung, and rank-local shape.
The A8S release artifact stays unchanged, and CPU fixtures qualify no cell.
The eager tr3_batch, speed_batch, and speed_decode entry points name every permitted M value and c1/c4 concurrency.
PrismaBuild CPU preflight verifies the actual parsers, sealed token reads, fixture geometry, and scorer imports.
The dense supplement encodes eleven actual source tensors on CUDA under the accepted 9eef9fea6 producer source.

## 2026-10-11 — refuse tokenizer array roots (issue #1134)

Require dictionary roots before the endpoint witness normalizes ByteLevel flags.
Reject malformed `tokenizer.json` arrays even when their pairs form the same object.
Keep the four allowed flag differences and nested Unigram vocabulary arrays unchanged.
CPU and offline CLI proof grant no current endpoint or served-quality qualification.

## 2026-10-11 — restore the intake import probe state, issue #1031

The guard probe removes the cached intake module before it checks the activation import.
It restores the prior consumer and every vLLM binding after the probe.
It checks the exact activation refusal instead of any skip.
CPU allocation tests require both vllm.config and the fused MoE activation module.
The six CPU configuration refusal cases use the shared configuration module without a vLLM guard.
No GPU or served-output qualification follows from these CPU tests.

## 2026-10-10 — graph-only census separation (issue #1062)

--compiled now names a non-eager engine, not a Torch trace. A run with compilation mode NONE loads and measures CUDA graphs only. Its records keep concrete capture shapes. The census checks those shapes as concrete and no longer requires M star. A real Torch trace still requires shape-polymorphic M star records in both driven phases. Every graph-only census states capture time only and grants no logical row credit. Replay runs no Python. Phase, owner, route, decoder, dtype and cell checks run on both paths. The receipt attests capture_time_shapes_unattested for graph-only runs. No admission follows from this change.

## 2026-10-10 — isolate vLLM stub state in the test co-run (issue #1015)

Guard the three remaining vLLM consumers on the submodule they import, not on the bare package.
A leaked bare vLLM stub now skips those files instead of failing them with `'vllm' is not a package`.
The benchmark regression checks import-state preservation with and without real vLLM.
The existing ddd2137 repair moves the benchmark installer from import time to its command entry point.
Both dispatch fixtures restore the prior bindings after a setup import or installer fails.
The setup regression checks real configuration imports and exact module and package bindings.
No serving default, qualifier, wire, or timing rule changes.

## 2026-10-10 — admit the served L14 WINDOW in the opt-in packed reader (issue #1166)

Admit the served fourteen bit WINDOW beside the research twelve bit WINDOW in `prepare_a4_wire_compact`.
Read both widths from the recipe owner (`export.E2M1X2_SERVED_WINDOW_BITS`, `export.E2M1X2_SUBCAP_WINDOW_BITS`).
Prove byte identity with `materialize_stock` for whole served units and row cuts on CPU.
Hold encoded bytes, serve defaults, pins, recipes, gates and kernels fixed.

## 2026-10-09 — complete the endpoint verifier contract (issue #1128)

Require explicit endpoint, alias, artifact bytes, tokenizer facts, launch attempt, and complete rank expectations in the public CPU CLI.
Return one JSON verdict for success or refusal, with a nonzero refusal status.
Add a separate offline operation that proves recorded observations against actual source bytes.
Keep the live API and its listener ownership checks unchanged.
Offline success makes no claim about the current endpoint.
Preserve byte integrity, lane gates, and D32.
Reuse the accepted issue 1056 producer and its published GPU witness.

## 2026-10-09 — pull request branch rule 12

The hosted `pure` check requires a branch issue number that matches an issue link in the pull request body (#1125).
The check accepts `tessera-<issue>` and `tessera-<issue>-<word>`.
Branches with `ig/` or `release` prefixes remain exempt.
Pull requests created before `2026-10-09T17:00:00Z` remain exempt. The cutoff itself requires the check.
The workflow checks body edits as well as new commits.
CPU tests cover matches, refusals, exemptions, the cutoff, malformed suffixes, repository scope, and shell syntax as data.

## 2026-10-09 — remove successful caller authentication files

Remove the temporary stderr file after successful producer authentication.
Retain the stderr file when authentication fails.
The real CPU caller smoke exposed one retained file per successful call before this correction.

## 2026-10-09 — restore the issue 1056 integration gate

Integrate current master into the existing issue 1056 branch.
Retain both change histories and the accepted PR1070 publication semantics.
Use master's stricter directory-read ceiling without a new producer allowance.

## 2026-10-09 — bind task endpoints to actual serving observations (issue #1056)

Connect the producer to vLLM's loader, worker RPC, and opt-in HTTP plugin.
Replace detached worker files and caller launch identities with actual runtime observations.
Bind successful loader inputs to source tensor ranges and resulting resident state.
Bind the loaded tokenizer backend, vocabulary mapping, and special IDs to their source bytes.
Reject cached replies, incomplete coverage, mixed requests, changed state, and replacement listeners.
Keep original load callbacks and correctness checks unchanged.
An unobserved in-place reload invalidates the witness, not the valid serve.
Publish complete immutable JSON receipts through the accepted publication boundary.
The standalone verifier needs no serving imports or rank lifecycle work.
The structured scope is runtime byte binding only.
No identity seal, supplier-table change, scientific qualification, or D50 consumer release follows.

## 2026-10-09 — issue 790 measurement corrections

Both measurement launchers return the child exit status after final diagnostics.
The caller verification uses the existing PrismaQuant descriptor owner for every projected unit.
It compares the expected and actual full-shard digests.
The corrected report retains original action evidence and source identities, and states the missing census acceptance observations.
The revised launcher keeps the caller's seal policy unchanged.
Permanent CPU tests cover same-size byte changes and omitted consumed shards.

## 2026-10-09 — state the E2M1 adapter evidence scope

Restore four adapter contract tests beside the current master regressions (#1082).
Describe the current served E2M1x2 recipe as WINDOW L14 over LUT16.
Keep historical span-two TCQ measurements separate from D41 allowability evidence for that served recipe.
Correct the adapter's stale L12 and served-TCQ descriptions.
Name the preparer-refusal test for the served WINDOW cases it checks.
No decoder, CUDA source, wire, recipe default, gate or serving pin changes.

## 2026-10-09 — authenticate the snapshot input in the identity packet

Pin both snapshot input copies to the digest and byte count from the sealed request (#1095).
Reject separate and joint changes to those fields.
Keep the published producer commit, serving commit, contract digest and source digest unchanged.
The packet proves construction scope only, not GPU qualification.

## 2026-10-09 — hosted pure producer dependency (issue #1018)

The hosted pure job installs jsonschema 4.25.1 for the real immutable producer.
It installs no Torch package. The meaningful producer test and both validation steps stay active.

## 2026-10-09 — absent rank-shape coverage (issue #1018)

A release unit without tensor_parallel_shapes returns a geometry wait instead of KeyError.
Existing declared shapes and their timing records remain unchanged.

## 2026-10-09 — structure-scoped release coverage (issue #1018)

Coverage uses each unit's kernel kind or the existing structure names.
Routed units cannot borrow dense cells. Legacy dense, shared, and attention categories keep their owner mapping.
Unknown structures wait for geometry.

## 2026-10-09 — pure class publication metadata (issue #1018)

The input-table metadata path resolves grids through the alphabet, not the tensor-backed control.
Version one conversion and actual raw-input normalization keep their existing behavior.
The hosted pure regression remains active. No tests skip the import error.

## 2026-10-09 — base-image R768 qualification (issue #1080)

Contract v66 admits R768 and table [3] on the two base routed E4M3 cells.
The committed TP2 receipt proves the exact class decoder on both ranks in decode and batch.
Lane schema v12 gives each launch its own census rungs and derived run-table scope.
PrismaQuant refuses v12 by name until its reader admits the schema and applies the per-launch rungs.
Issue prismaquant#2511 tracks that reader. The PrismaQuant pin stays at v11 until the reader lands.
Historical pairs retain their original scope. Runtime twins, kernels, decoders, pins, and defaults stay unchanged.
R640 and R1280-R2048 remain refused. No D41 receipt allowance, KL result, or speed result follows.

## 2026-10-09 — record the T4 menu GPU validation (issue #1133)

Add the PrismaBuild receipt for the T4 performant menu validation (parent issue #1103).
The policy checks pass on x86 and on a GB10 worker. The dense and routed menus stay [896].
The 21 native A4 execution tests pass on a GB10 worker in a PrismaBuild-local container image.
The legacy pool GPU venv still cannot lower block-scaled FP4 MMA for sm_121, so its native tests error.
The receipt keeps metadata checks, native execution coverage and the limits apart.
No test, tool, source, wire, recipe, gate or serving change follows.
No performance, serving or approved-cell measurement claim follows.

## 2026-10-08 — canonical class publication (issue #1018)

Extend the existing producer with immutable class timing records and exact declared-cell scope matrices.
Retain original samples, action bindings, build identities, failures, and quality observations.
Report measured sample variability and explicit unavailable confidence intervals.
Non-finite time conversions refuse.
Keep hard correctness refusals separate from historical sample variation.
Keep the T4 menus empty and bind the producer's paired-value semantics.
Supplier prose does not control admission. Physical arity and the empty menu remain correctness checks.
Preserve unavailable T8 rates and the R1280 pricing anchor.
Bind new table bytes in the candidate index. Leave the active index unchanged.

## 2026-10-08 — classify unnamed directory reads and name finite loop bases

Classify all 169 selector sites and record runtime-base modules with test consumers.
Retain literal tuple, list, and set elements as loop-variable alternatives.
Lower the measured ceiling from 115 modules and 169 sites to 114 modules and 168 sites.
Keep scalar sequence arguments unresolved and preserve the accepted runtime-base limit.
Keep refused bases, source loaders, external box paths, and temporary test fixtures on their existing selection paths.

## 2026-10-08 — retain deadline failures after a delayed process reap

Record the final bounded reap timeout without replacement of the original work error (#1053).
Keep the absolute deadline, TERM grace, signal ownership and reap bounds unchanged.
Await asynchronous child death within the existing elapsed limit.

The deterministic regression exposed the expired 0.01-second wait before the fix.
The real-child case passes alone and in twelve shards with two workers each.
Twenty-four CPU burners shared four admitted CPUs with those shards.
These CPU-only checks do not qualify the CUDA surface.

## 2026-10-09 — keep stageprev 793 tests free of host paths

Remove the redundant published-root override from the observer test (#1078).
Keep all API, manifest identity, refusal and GPU HOLD checks unchanged.
The box-artifact path gate and the published-SDK observer both pass.

## 2026-10-09 — migrate the GB and D1 producer caller into the repository

Migrate the historical outside caller to `experiments/submit_gb_d1_producer.sh` for tessera#944.
Preserve its scientific inputs and resource bounds and add the explicit producer source to all three submissions.
Use the wrappers in the current checkout, not the separate frozen GB and D1 checkouts.
Require both selector variables by name and authenticate before any submission through the existing exporter owner.
Keep the historical caller unchanged as retained proof.
The six caller refusal regressions failed before the fix with the caller absent.
Capture all three submission commands and both selectors after authentication, in dev and certified modes.
Use a test-owned `PBRUN` client; the default remains the published PrismaBuild client.
The submission test first refused the fixed client path before the override existed.
The caller, launcher, and wrapper receipt suites pass on the processor through PrismaBuild.

## 2026-10-08 — retire arithmetic attributes from register-direct consumers

The grouped owner now has one FP32 row-scale epilogue.
Register-direct consumers no longer read or pass the removed arithmetic field.
The e4m3 family, 14-bit window, byte-table and rate guards stay unchanged.
The four caller regressions and actual checkpoint-backed hook construction pass.
No CUDA source, numerical rule or table changes.

## 2026-10-08 — keep the projection fixture inside the FP32 domain

Map synthetic BF16 table words into the normal unit binade.
Keep all sign and fraction bits; production grids stay unchanged.
The derived domain regression failed before the fix.
Both eager and graph device forwards pass on the finite bank.

## 2026-10-08 — use canonical factors in the projection oracle

Use the current BF16 native decoder and keep its exact launch-pair check.
Decode raw values and FP32 row scales through one factor owner.
Form the FP64 dense reference without a per-weight BF16 or FP32 cast.
Keep the exact indexer reference on the canonical FP32 product.
Only the explicit stock control casts a derived BF16 tensor.
The three dtype-sensitive regressions failed before the correction.

## 2026-10-08 — isolate the final real pricing-shape case

Request the existing import-isolation fixture for the one missed real-root pricing case.
Preserve exact charged shape checks and the strict foreign-source refusal.
The actual foreign-cache smoke and all seven changed controls passed.
Keep the pristine-master failed-file baseline separate from the corrected source.

## 2026-10-08 — cite the actual BF16 withdrawal version

Correct the contract docstring from v59 to the separate T16 v62 withdrawal.
The published table, executable controls and tensor arithmetic stay unchanged.

## 2026-10-08 — describe the raw BF16 native owner

Remove the stale folded label from the current native-owner paragraph.
Keep dated historical prefetch receipts unchanged.
This prose correction changes no runtime, byte price, default or qualification.

## 2026-10-08 — combine released defaults and kernel-build scope with T16 epilogues

Retain the approved eligible piece-major and decode-once E4M3 defaults.
Keep raw BF16 values and FP32 row-scale epilogues unchanged.
Preserve adopted v61 history beside T16 v62 withdrawal under active v64.
No old BF16 cell, receipt or qualification returns.
Delete the obsolete historical whole-contract copy pin; key, build, id, launch and overlap controls remain.
The current serving and MoE status header cites v62.

## 2026-10-08 — keep TP2 fixture proofs on the native class owner

Use native-valid geometry and the current intake contract.
Remove retired decoder, load-plane shape and cumulative-allocation pins.
Preserve the real rank-local numerical and integrity checks.
Prove the zero-copy handoff through exact BODY storage identity.
Do not restore compact or materializing serving fallbacks.

## 2026-10-08 — read installed-export geometry from the fixture owner

Call the authoritative fixture geometry function for the real installed exporter.
Remove the stale constant reference.
Keep the production geometry gate unchanged.

## 2026-10-08 — use the current decoder owner in historical census replay

Read the unqualified native decoder from the serving owner.
Refuse historical folded BF16 records without a missing-qualified-pair error.
Keep the historical receipts and current admission gates unchanged.

## 2026-10-08 — migrate released class callers to the canonical table API

Remove the retired arithmetic keyword from the released class fixtures and experiment builders.
Keep raw BF16 lookup values separate from FP32 row scales.
The class parity and changed-route controls use the same native owner.
No serving default or qualification changes.

## 2026-10-08 — keep benchmark imports free of runtime state

Initialize the optional vLLM stand-ins and serving-mode default inside the benchmark entrypoint.
Benchmark imports do not publish a false runtime or change the caller environment.
Keep a local stub flag for every existing admission and metadata check.
The import-boundary regression failed before the fix and passed after it.
No serving default, qualifier or timing rule changes.

## 2026-10-08 — preserve the T16 cutover in native class dispatch

Merge the released mandatory native class owner without a compact serving fallback.
Keep raw BF16 values separate from FP32 row scales through each dot.
Remove the newly merged arithmetic selectors and use the BF16 class decoder identity.
The census reads actual retained class tensors instead of retired compact planes.
All current BF16 operations remain unqualified. Historical receipts stay unchanged.

## 2026-10-08 — keep one owner for fixture geometry

Read the miniature geometry from the caller configuration.
Use the same geometry for export and its declared runtime partitions.
Remove the second census from the routed pricing fixture.
The production geometry gate stays unchanged.

## 2026-10-08 — compare native scalar retention bytes

Flatten scalar and nonscalar retained tensors before their uint8 views.
Keep the bit-exact comparison across repeated real forwards.
The native owner and its retained buffers stay unchanged.

## 2026-10-08 — declare the research span-two boundary wire

Use the explicit TCQ recipe for the span-two numerical boundary bank.
Keep the native serving WINDOW default unchanged.
The actual serialized-wire oracle passes all seven TCQ rates.

## 2026-10-08 — remove the historical phase-error wording pin

Remove the comparison with a retained list of error sentences.
Keep the functional phase-shape and historical receipt checks.
The phase plan and production refusal rules stay unchanged.

## 2026-10-08 — combine the T4 and T16 serving withdrawals

Keep the released v64 contract and the T16 v62 history entry.
Retain native T4 WINDOW identities and raw BF16 decoder names.
Both old serving cell sets stay withdrawn.
All historical receipt bytes stay unchanged.

## 2026-10-08 — declare miniature export geometry

Reuse the shared fixture size generator in exporter tests.
Declare the tiny attention and MLP partitions instead of the real model dimensions.
Keep the same geometry in the installed exporter fixture.
The production geometry gate stays unchanged.

## 2026-10-08 — isolate the portable preflight test

Run the portable construction preflight through its real CLI in a fresh process.
Keep the refusal for an initialized CUDA process unchanged.
The test retains its configuration and KDA geometry checks.

## 2026-10-08 — remove a document-position test

Remove the test that treats the first architecture paragraph as a fixed residency section.
Keep the residency planner behavior tests and the general issue-reference audit.
No planner behavior or document citation is changed.

## 2026-10-08 — complete the routed T16 experiment callers

Use raw BF16 values and separate FP32 row scales in the routed oracle.
Read both current decoder names from their telemetry owner.
Keep the historical stock control outside the numerical reference.
The census reports compact facts or the fused owner’s retained facts.
Pass that owner from the actual census consumer instead of reading retired planes.
The numerical regression shows the old reference failure on real serialized wires.

## 2026-10-08 — migrate direct BF16 projection buffers

Read canonical FP32 value-scale products for direct consumers.
Keep the indexer cache in FP32 and cast the MLA cache once to BF16.
Remove the retired folded decoder and arithmetic selector.
The resident-byte rule and the consumer buffer shapes remain unchanged.

## 2026-10-07 — isolate explicit pricing roots in tests

Reuse the existing package isolation rule for both real pricing roots.
The affected tests restore the previous module graph after each test.
Keep the runtime foreign-source refusal and all byte-accounting assertions unchanged.

## 2026-10-07 — initialize real IR providers in vLLM hash tests

Use the vLLM priority owner before the real configuration hash. It imports
the platform kernels and restores the prior context after each check.
The tests keep actual provider UUIDs and do not mock registry entries.

## 2026-10-07 — use the public dense bundle view

Make the BF16 epilogue test read the public prepared-bundle view. The test
keeps its derived numerical bound and no longer reads an obsolete part field.

## 2026-10-07 — remove a LUT refusal wording pin

Keep the mixed-layout refusal test and its error class. Remove the message
fragment assertion. The layout check and its diagnostic remain unchanged.

## 2026-10-07 — use canonical BF16 serving oracles

Replace the remaining folded dense reference with raw values and separate
row scales. Reuse the shared FP64 definition and derived bounds. Remove
obsolete arithmetic-field assertions and restore the missing reader import.
The retained GEMV bound also uses the shared owner. Product code is unchanged.

## 2026-10-07 — finish the T16 API callers

Remove the obsolete family keyword from the independent FP8 stock call.
Make E4M3 decode-once use its existing bundle family without the removed
arithmetic field. The numerical rules and family refusal remain unchanged.
CPU smoke covers the caller contract. GPU verification remains separate.

## 2026-10-07 — remove a redundant BF16 coverage assertion

Keep the direct BF16 cell withdrawal check. Remove the empty-loop assertion
that follows it. Clarify that the rung rule describes capability, not
served-cell attestation. No product code or numerical expectation changes.

## 2026-10-07 — require the real vLLM configuration module in hash tests

Check the configuration module before tests call its runtime API. A root
stub module does not prove that the runtime dependency is available.
The tests still compare actual vLLM hashes when that dependency is present.

## 2026-10-07 — isolate the external-path test fixture

Create the external directory through the pytest factory. The directory
stays outside the scanned tree and receives a unique test-owned path.
This prevents collisions when pytest removes successful temporary paths.
The source dependency scanner and its safety rule do not change.

## 2026-10-07 — T16 FP32 row-scale epilogue cutover

Replace folded per-weight BF16 math with raw BF16 values and separate
FP32 row scales. Dense and grouped kernels apply each row scale after
the FP32 dot. Routed gate/up, activation and weighted-route boundaries
retain their BF16 conversions. The token reducer uses a fixed route order.
The runner owns shared output.

Remove folded materializers, arithmetic selectors and decoder aliases.
Migrate serving adapters, selected research math and numerical oracles.
Remove obsolete folded BF16 stock controls. Current numerical oracles
retain raw values and row scales through each dot.
The canonical encoder and reader already use the FP32 effective-weight
product; their profile and wire bytes do not change. The plain BF16
stock checkpoint remains a derived control.

Contract v62 withdraws eight old BF16 cells, their rung/wire attestations
and the BF16 TP2 qualification. Historical receipts remain unchanged.
The new BF16 decoder identities need a new served census. Changed T16
D41 classes need measurements on the merged build before allocation.
Preserve external paths through their active measurement lifetimes.

## 2026-10-08 — rank identity in the graph witness (issue #1062)

The witness reads each rank and world size from the real receipt fields.
Duplicate ranks and incomplete worlds cannot establish aggregate phase evidence.
Array order does not change rank identity.
A valid single-rank receipt uses its top-level records.
Capture shapes still establish no current graph rows or admission.

## 2026-10-08 — separated witness observations (issue #1062)

Supersedes the prior witness entry. Eager and capture observations stay separate. Equal shapes credit no graph rows. Zero launches yield no phase credit. Both ranks must join under rank scope. Schema moves to tessera.graph-phase-witness/2. Exit 0 names complete evidence, never admission.

## 2026-10-08 — graph-phase witness over eager control and capture (issue #1062)

The tool joins an eager control receipt and a graph capture receipt. Prefill rows stand stated when both sides name the same concrete shape. Capture never states decode rows. Replay runs no Python. The block carries facts and problems. It carries no admission verdict.

## 2026-10-08 — refresh the register-direct branch after the class build merge

The register-direct branch now includes the accepted master base after pull request 1024 merged.
The bundle adapter reads the tile row constant from its shared geometry owner.
The byte audit retains both the fragment checks and the projection checks.
The register-direct CUDA source, numerical checks, tolerances and default-off selection stay unchanged.
This refresh does not establish a new graphics processor measurement or serving qualification.

## 2026-10-08 — truthful graph witness contract (issue #1062)

The census refused a CUDA-graph-only R768 serve as compiled. The serve used mode NONE with FULL_DECODE_ONLY. Its records kept concrete M64 capture shapes. Replay runs no Python. The latest record cannot attest current logical rows.

--compiled now refuses mode NONE before any load. Real Torch compilation still requires shape-polymorphic M star records. Phase, owner, route, decoder, dtype and cell checks stay unchanged. No new admission follows from this change.

## 2026-10-08 — replay-free native matrix selection

The existing driver accepts explicit maximum-batched-token, prompt-length and concurrency triples.
Duplicate and unsupported rows refuse before preparation.
Selection retains only the required arms and their declared profiles.
Each selected cell uses the unchanged timing client, warmup, ten trials and prompt draw.
Raw timing files remain separate; the aggregate records the selected population.
The seven missing 4096 cells do not replay the 2048 arm or its profiles.
The no-selection eighteen-cell invocation stays unchanged.
Both ranks retain the existing lifecycle, image, caps, guards and 5400-second window.
No default, numerical rule, serving gate or identity seal changes.

## 2026-10-08 — public structure-spec harvest proof on a committed fixture

The structure-spec harvest tests run the real rung-allowability CLI on a small
committed fixture with two rungs over the four GLM TP2 shapes. The fixture
carries no timings, so every joined measurement stays pending; the tests prove
coordinate selection and never claim a GPU timing. The serialized no-flag table
matches the equivalent structure-spec table on every mathematical, geometry,
measurement, quality and admission field, ignoring only timestamps and explicit
provenance fields. An altered dimension and a mismatched mode each leave the
affected cells out of the table while the unrelated valid cells stay joined.
Production code, parser controls, defaults, pins and wire bytes stay unchanged.
## 2026-10-08 — explicit A8S graph MNBT matrix harness

The opt-in `ship-graph-mnbt-matrix` mode measures the authorized 18-cell matrix.
It compares maximum batched tokens 2048 and 4096.
The prompt lengths are 512, 2048 and 8192; concurrency is 1, 4 and 8.
Both arms use tensor parallel size two, graph decode without speculative tokens, and the accepted A8S artifact.
All three levers remain explicitly ON, independent of the default-only source change.

The prompts repeat the single-request prompt across concurrent slots; prefix cache use stays disabled.
The CPU smoke checks real inputs; permanent tests check protocol and population refusals without external data.
The harness retains both-Spark power, Torch profiles and raw latency data.
Priority is zero after the PACT band handoff; GPU exclusivity remains explicit.
Every old mode, key and controller client stays unchanged.
The default maximum batched tokens stays at 2048.

## 2026-10-08 — enable eligible routed layout and dense/shared decode defaults

Piece-major routed layout is default-on for uniform R4 E4M3 MMA stacks.
Other allowable rates and mixed stacks retain legacy placement when the flag is unset.
Explicit mixed-stack requests still refuse. The strict flag owner preserves a fixed process choice.

Decode-once E4M3 is default-on for resident dense and shared projection modules with an eager forward.
Compiled and streamed modules keep their existing packed path by default.
Explicit decode-once requests still refuse compiled forwards. Explicit 0 opts out of either default.

Byte checks, reader guards, arithmetic, residency accounting and serving qualification holds remain unchanged.
Maximum batched tokens remain 2048. KDA defaults, runtime pins and current measurement source remain unchanged.
## 2026-10-08 — T4 route tests declare their Torch dependency

The CPU route-admission tests use export and telemetry code that requires Torch.
The module now skips when Torch is absent, as the existing dependent tests do.
Every assertion and production import remains unchanged.

## 2026-10-08 — correct three class-cutover consumers

The E2M1 routed launch reads its superblock prefix from `_Routing.superblocks(BM)`.
The removed `item_off` field made every nonempty E2M1 routed launch raise before the native call.
The T8R benchmark builder maps router IDs to storage IDs through one device inverse, as the plugin does.
The plugin and the builder share `expert_classes.storage_expert_ids` for that gather.
The bench and stageprev numeric observers watch the load-bound uniform launch and refuse a multi-class owner.
Stageprev reads run tables from the class projections. The CUDA width test spies on the bound module.
The E2M1 refusal test reads the E2M1 module's own lane switch.
No kernel, wire, price, contract entry, tolerance or default changes.

## 2026-10-08 — validate every native owner panel route

Owner panel tests derive the selected-library pair set from the registry.
They validate both uniform and mixed WINDOW entries at each tested family and tensor-parallel cut.
The tests no longer unpack an assumed single pair.
Consumer checks still refuse retired materializers, selected-reference launches and foreign family or cut records.
The reported single-pair failures preceded this correction. No native implementation or serving contract changes.

## 2026-10-08 — use the checkpoint dimensions in producer fixtures

Producer fixtures now derive output partitions from the dimensions that generate their checkpoint tensors.
The installed Python entrypoint uses the same declaration as the exporter tests.
Shared gate/up tensors retain their 256 rows, instead of a stale 64-row declaration.
The geometry gate and all authentication, receipt and joined-byte checks remain.
The reported failures preceded this correction. No production code or runtime contract changes.

## 2026-10-07 — remove an incidental architecture-paragraph assertion

The offline planner tests no longer require an issue citation in the first architecture paragraph.
That wording assertion caused the hosted pure failure after the current pricing description changed.
Rank byte counts, capacity refusals, both table widths and standard-library-only CLI checks remain.
No production code or native price changes.

## 2026-10-07 — repair native prices in the offline planner

The planner no longer imports the retired routed-part helper or offers a compact price branch.
A routed projection declares `table_dtype`; selected table storage and launch descriptors are always included.
The pure byte accountant accepts the table entry width. The exporter derives that width from its selected native library.
The planner keeps its standard-library-only path. Stack inverse maps and class counters remain explicit inventory allocations.
The import failed before this correction. Both table widths, exact-fit rank prices and tensor-free CLI paths now have checks.
No native kernel, wire format, runtime contract entry or serving default changes.

## 2026-10-07 — reconcile native pricing with the current master

The exporter reads `TILE_ROWS` from `window_geometry` and prices each verified unit manifest.
It retains the native plane model, selected tables, expert inverse and class counters.
Both pricing test sets and both byte-audit matrices remain.
The TP2 export proof uses native-valid rank shapes and preserves the separate MTP allowance.
Historical preparation figures stay controls, not current serving prices.
No contract entry, wire rule, allowed rung or kernel default changes.

## 2026-10-07 — remove an incidental plugin assertion

The plugin test no longer requires an opaque-operation spelling for a uniform owner.
Its real wire load, inverse map, reference bits and changed-route replay checks remain.
The old assertion stopped six GPU cases before their bit checks. No production code changes.

## 2026-10-07 — observe the uniform production launch

The paired-K32 numeric observer now records the actual uniform binding.
It ignores other owners and restores the launch before profiling or after a refusal.
The CPU regression calls the production owner and detects missing roles, changed bits, invalid reduction and wrong profiles.
The test failed before the correction because the old observer did not expose either native role.
Normal serving keeps its direct launch and no class-table work. No kernel default or qualification changes.

## 2026-10-07 — cover every routed execution entry

The route-kind proof now uses every current admissible entry, including uniform launches.
It derives the entry set from the registry, not a fixed two-entry list.
Module counts, observed pairs, module names and foreign-entry refusals remain checked.
The proof does not promote a serving cell.

## 2026-10-07 — select the uniform census fixture entry

The uniform census fixture now selects its actual lane-free native entry.
It does not require a one-entry route registry.
The routed and mixed census tests retain their population and qualification checks.
Production code, artifact bytes and qualification cells stay unchanged.

## 2026-10-07 — use direct uniform native launches

The uniform native owner binds one complete stack at load and uses the old direct CUDA launch.
Its forward does not read class tables or class-prefix starts, and it does not create dispatch streams.
Each projection counter resets before every eager launch and captured replay.
The inverse remap, decoder arithmetic, retained tensor storage and byte price stay unchanged.
Mixed layers keep the generic two-stream dispatcher and its kernel interface.
The uniform execution pair stays experimental and cannot borrow historical qualification.
The oracle and benchmark consumers accept the actual uniform or mixed entry.

## 2026-10-07 — compare uniform production entries

The matched D41 panel calls master and PR production adapters in separate source-isolated processes.
Both arms use identical weight and input bytes and the existing CUDA-event timer.
F/R orders pair both production wrappers, with eager and changed-input graph checks.
The panel reports both arm spreads and uses their larger relative F/R spread as the conditional fast-path boundary.
Raw old-pure template timings remain diagnostics, not production acceptance evidence.

## 2026-10-07 — measure uniform class dispatch

The class benchmark accepts uniform schedules derived from its mixed control rungs.
It times the production one-class dispatcher against the measured old pure path.
Uniform results use a direct old-pure comparator. Mixed results retain their declared interpolation.
The numerical checks keep both routing generations and remove duplicate uniform cases.

## 2026-10-07 — report retained class storage

The D41 class benchmark retires load-only planes and the unused inverse before timing.
`resident_bytes` now counts the production native owner and its inverse.
`preparation_storage_bytes` records preparation storage separately. The two values overlap.

## 2026-10-07 — stop class workloads after launcher exit

The D30 guard now checks the owned process group, not only the launcher.
Surviving group members receive SIGKILL after the bounded SIGTERM grace.
The guard uses the same stop path after a memory read fails or the launcher exits.
Process-group proof does not qualify the Docker relay in PrismaBuild issue 1599.

## 2026-10-07 — routed class execution boundary corrections

Build route prefixes for every bound-kernel width from the same device counts.
The routing front end supports BM8 without a local override.
The current execution registry owns class identities and census expectations.
Historical WINDOW qualification records stay separate. The new operations remain unqualified.
Remove the duplicate custom-op layout argument and preserve byte checks across tensor view shapes.
Record the generic dispatcher source hash in the D41 report.
The offline Step4 consumer now reads that registry and filters operations by residency.
Historical R5 records retain their original operations during receipt replay.
Each class timing row records its declared admission scope.
The temporary ordinary GPU-exclusive scope is not quiet-host certification.

## 2026-10-07 — refuse unsupported native expert bias

The native WINDOW builder now refuses a biased expert configuration before load.
The decoder executes no expert bias. A constructor regression proves the refusal.

## 2026-10-07 — mandatory routed expert-class cutover

Routed exports always write class-ordered storage, a slot-to-global expert map
and complete class profiles, including identity metadata for uniform layers.
Plans and source provenance retain original-global coordinates; wire names
and scheme rung matrices use storage coordinates. Native geometry and fused
gate/up schedules are refused before encoding, including requested fit-TP cuts.

E4M3 and folded BF16 WINDOW loading and execution use one native class path,
with one device inverse, zero-copy class views, two load-time streams/events
and device-derived changing-route counter starts for captured replay. Remove
the old stock/materializing WINDOW fallback and feature selection; the EP map
remains untouched. Residency prices retained storage and selected table dtype,
including the inverse and per-class counters. Add actual framework consumer
proof and a production dynamic-routing D41 entry with honest pure comparators.

CPU export/read and source approval do not qualify GPU serving or quality.
No serving pin, allowable-rung/contract row or seal moves, and ongoing
measurement source/artifact pins are not replaced.
## 2026-10-08 — position-independent issue reference checks

Remove the residency test that assumes a fixed architecture paragraph position.
The same deletion exists at the PR1024 head. The global issue-reference gate stays unchanged.

## 2026-10-08 — shared geometry in the native footprint fixture

The native E2M1 footprint fixture uses its existing `window_geometry.TILE_ROWS` import.
The manifest byte comparison stays unchanged. No kernel module alias is added.

## 2026-10-08 — native T4 accounting callers

The offline planner and manifest refresh use explicit WINDOW role metadata.
The planner requires window bits and the shared row tile, with no TCQ fields or Torch import.
The refresh tool verifies span-one LUT WINDOW wires and preserves source bytes through hard links.
Both callers retain the shared native accountant and its shape and byte checks.

## 2026-10-08 — native projection byte audit integration

The projection audit selects the served recipe before it prices native tensors.
All three weight families use the same 256-column fixture.
T4 WINDOW roles use the shared row geometry and retain no TCQ trellis tables.
The audit records source columns, so direct buffer checks derive bytes from the actual tensor shape.
The source, wire, native resident and direct buffer checks stay separate.

## 2026-10-07 — independent eager snapshot for T4 graph evidence

The graph helper copies the eager result before warmup, capture and replay.
Persistent output buffers cannot change this reference snapshot.
The CUDA regression uses a stateful buffer to expose the old false equality.
The 192 prior mode-0 graph claims remain withdrawn.
New graph receipts compare independent eager snapshots.
GPU-exclusive timing rows are diagnostics, not quiet-host or measurement-class qualification.


## 2026-10-07 — real vLLM hash test setup

The hash tests use a fresh interpreter, so another test's fake package cannot supply the runtime.
The real interpreter imports the platform IR kernels before it computes a config hash.
The test keeps all configured provider priorities and checks both mode and dispatch identities.

## 2026-10-07 — native fused T-4 served lane

Contract v63 records the native T4 serving cutover.
Contract v64 withdraws the current FP4 activation attestations.
Versions v61 and v62 stay reserved for PR1046 and PR1028.
Source approval does not qualify native arithmetic, D41 or serving cells.

Dense and routed E2M1x2 exports use the named WINDOW L14 recipe over LUT16.
The pure widths 1..8 cover q128..q1024, including the full-width cap.
Serving exports, cached-unit records and control prices use the same recipe.
Research defaults and explicit TCQ encodes stay unchanged.
CPU tests replay the actual serialized bytes and check plane and full-file charges.
The byte audit includes all pure classes and both structures.
The shared rate guard checks expert strides and gate/up strides before encode.
The down projection can use a separate rate when all experts agree.
Dense and routed owners share the native fused E2M1 library.
The dense route quantizes activations once and writes each role into the final output.
Resident tensor owners expose the actual prepared tables, scale planes and descriptors.
The current activation container stays empty until a new serving cell has its own evidence.
The qualification harness checks actual serving paths, numeric references and CUDA graph equality.
It retains physical byte counts and raw timing samples for later D41 review.
The real-unit screen uses bounded GLM tensor ranges and explicit research TCQ.
The native receipt collector uses the route's resident tensor interface.
The input manifest declares one bounded phase for the selected GLM units.
The step-4 preflight builds the required native FP4 extension and records its path and digest.
Its dispatch qualifier uses the current WINDOW entry points.
Historical TCQ fixtures remain outside the published contract.
A feasible common-budget screen completes its comparison without an exact byte match.
The receipt keeps the exact-match flag and the actual byte slack separate.
The measurement encoder drains retained Viterbi plans after each unit.
This bounds residency across byte-plan probes without a new encoder default.
The T8 planner uses a high-rate reference only to estimate fixed serialized overhead.
Actual encoded bytes still decide the selected rate and every exact-match claim.
The D41 measurements and the real-unit screen remain pending.
This change does not assert measured route eligibility or quality.

## 2026-10-07 — projection audit geometry import

Read TILE_ROWS from tessera.window_geometry in the projection byte audit.
Keep the byte matrix, pricing rules, and contract v60 unchanged.

## 2026-10-07 — isolated source-boundary test paths

Keep outside-link fixtures inside each test's private scratch directory.
The scanned repository remains a separate subdirectory and the filesystem boundary guard stays unchanged.

## 2026-10-07 — Torch-free construction preflight

Read configuration shapes and producer declarations without a Torch import.
Use metadata-only fixtures for input width and reachability checks.
The real CPU Linear construction path still requires Torch and vLLM.

## 2026-10-07 — explicit GLM projection exports

Use one dense owner rule for KDA, MLA inputs, and DSA key and head weights.
Read KDA layer identity from the source construction config.
Keep standalone MLA queries outside the KDA group.
Read output partitions from the construction receipt.
Apply the stock NoPE row padding only to the declared key input member.
Keep original BF16 tensors, vision biases, and the qkv source prefix.
Select router and vision projections only through explicit plan entries.
Refuse stock twins that the stock constructor cannot load.
Price direct consumer buffers through the runtime adapter's shared byte rule.
Extend the existing byte audit with NoPE padding and direct buffer cases for all three commissioned weight families.
The audit records the wire price, native resident price, and direct buffer price separately.
It checks each direct price against the decoded buffer and records both exact sums.

Install selective routes for explicitly declared projection units.
Keep every unselected BF16 module on its original stock method.
Read the KDA replication indices from the real layer.
Retain the DSA FP32 head cache and the MLA BF16 split matrix.
Share their activation and decoded weight contracts with PrismaQuant.
Do not change a serving pin, kernel, or default.
Remove obsolete empty Tessera configuration assertions from stock passthrough tests.
Keep the geometry-demotion copy check and the exact BF16 control.

Record input width variants without a false reachability refusal.
Keep true quant-config and output-partition disagreements as refusals.

Use a Torch rendezvous URL for the real two-host TP2 artifact proof.
Record source and image identities without an identity refusal.

Publish the selected current-image construction receipt as the active GLM entry.
Retain the previous GLM receipt as unchanged history.
Declare the actual node count and node rank for native TP2 members.

## 2026-10-07 — projection construction and load checks

Add a small-artifact projection smoke tool with a portable CPU dry run.
The device path loads real wires through stock vLLM projection classes.
It compares eager and CUDA graph outputs with decoded FP64 references.
The dtype and operation-count bounds include the dense cast, bias, and rank reduction.
Byte views implement the stock and graph checks. No fixed numeric tolerance applies.
The checks include stock BF16 controls, FP32 indexer gates, absorbed MLA BMM,
router output dtype, vision biases, and replicated KDA roles.
Device results remain separate from CPU input proof.
The construction census now retains every instance, input width, parameter shape,
and replicated shard identifier. It disables unused prefix caching explicitly.
The same census entry point provides a portable preflight that reads real config
shapes and producer imports without model construction. Its output is not a census.
The constructor check uses real vLLM Linear classes on the supported CPU platform.
Stock, T-8, and T-16 construction views use fresh processes in one admitted action.
The selected views retain actual quantization method calls and explicit output partitions.
The existing action guard accepts an explicit job policy without a new dispatcher.
It records the measured CPU peak and the unmeasured GPU overhead separately.
The new policy adds a three-GiB margin and aborts below two GiB.
It sends SIGTERM, then SIGKILL after ten seconds. PrismaBuild owns scope cleanup.
The old measurement policy and its callers remain unchanged.

## 2026-10-07 — T-16 routed cells: served-census pin restored

Contract v59 restores the four TESSERA_BF16_K1 routed cells to R1024 with run table [4].
Independent review refused widening on sweep rows, prototype speed, and quality screens without served receipts.
It refused bit 8 on the rate-8 down anomaly.
No rung joins these cells without a served receipt.
The sweep results stay as research evidence.
The served re-census stays open.
This source change claims no graphics processor qualification.

## 2026-10-07 — issue 1018: producer policy correction

Both table producer paths preserve applicable reader correctness findings as holds.
Partial timing cells wait before class reconstruction and retain explicit failure states.
Class inheritance filters held and refused donors before it selects timing anchors.
The producer restores measured R896 scope under the D41 half-bit decision.
R896 uses its recorded per-cell cost and receives no pure-rung speed credit.
The correction leaves the active index, consumer policy, and campaign blocker clock unchanged.
Issue 1018 stays open. This source change claims no graphics processor or serving qualification.

## 2026-10-06 — issue 688: #685 baseline-band comparison consumer

Add the #688 acceptance consumer for the third acceptance line: the four
routed rows must reproduce the #685 after-run medians within their IQR.
`tessera.serving.panel_baseline` (schema
`tessera.shape_time_baseline_comparison.v1`, reviewer CLI
`tools/tessera_panel_baseline.py`) reconstructs the preserved bench's
nearest-sample quartile rule verbatim and proves it against every recorded
cell of a preserved table before comparing anything: the recorded band is
the band the historical bench wrote, never a rebuilt or interpolated one.
Rows compare only on a matched (structure, module, family, grid, rate) key
with agreeing rank-local geometry, and agreement is never presumed: a row
with no geometry of its own is a nonpassing `geometry_missing` verdict in
the JSON receipt (the CLI still exits 0), never a borrow of the reference
shape. A median outside the recorded band is likewise a `gap` verdict
carrying both numbers (CLI 0), not a reproduction and not a refusal.
Malformed geometry, duplicate comparison rows, a timing cell
that is not a JSON object, and a cell without a numeric `samples_ms`
array are named `ValueError` refusals (CLI exit 2), not silent passes or
tracebacks; the reviewer CLI binds, pins and proves one owned read per
file. Dense panel rows project from a validated
`tessera.shape_time_panel.v1` receipt;
routed rows refuse projection by name until the panel schema grows one.
Historical runtime-identity drift stamps and continues under the landed
development-mode split; byte integrity, execution scope, grammar and
comparison-key checks stay refusals. The verdict is about the comparison
only: it is not a measurement, an admission, a price or a pin, and the
full #688 native acceptance stays open.

## 2026-10-08 — external arithmetic-audit evidence reads

The corrective FP4 audit reads retained device outputs outside the checkout.
Its dense and grouped glob calls add two explicit exceptions to the directory-read budget.
The module budget and all numerical, byte and shape gates stay unchanged.

## 2026-10-08 — issue 1007: complete stock-reference arithmetic bound

Characterize the actual rendered division, stored ratio, single-precision
library multiplication, and double-precision magnitude contraction on each physical device.
Compose these terms with the native atom contract and actual output multiplication.
Evaluate every higher-order factor with exact rational arithmetic.
Round the magnitude, allowance, and measured discrepancy outward.
Use the complete contract in the original dense and grouped correctness callers.
Retain exact inputs, native outputs, byte oracles, traces, and negative controls.
Refuse unsupported globals, reference shapes, kernels, overflow, and physical devices.
Use the normative CUDA 13.0 double FMA contract for the four-term tensor block.
Derive its whole-dot magnitude budget from K double result roundings.
Require the actual shape and consistent contraction length before every stock operation count.
Refuse unsupported block models, including the 48-bit truncation alternative.
Retain failure-first controls and processor audits of both devices' original outputs.
Run optional processor tests inside the existing owned memory guard.
Keep arithmetic qualification false before both required reviews.
Exclude unproved fused activations, router weights, split sums, token reductions, and two-device arithmetic.

## 2026-10-07 — issue 1007: targeted native four-bit arithmetic probes

Add exact native probes for products, scale order, alignment width,
rounding, subnormal values, and the intermediate domain. Retain rational
references and expected alternative models beside every native output.
Add a named-device refusal and an atom-derived diagnostic bound.
Probe the actual scalar multiplication and bfloat16 output conversion separately.
Refuse transfer to an untested physical device and uncharacterized complete comparisons.
Keep arithmetic qualification false before both required reviews.
Preserve the conditional source, thresholds, original failures, and measurement paths.

## 2026-10-07 — issue 1007: explicit packed T4 arithmetic assumptions

Refactor the bound owner before the contract correction. Preserve its
conditional allowance and all live measurement thresholds. Refuse illegal
reader lengths and invalid gamma inputs. The v4 receipt states unit
roundoff, actual tile counts, and each unproved arithmetic assumption.
Complete the conditional derivation in the existing serving contract.
Separate quantization error, fused epilogues, split lengths, and bfloat16
boundaries. Keep native arithmetic unqualified because PTX does not supply
the required local-error, reduction-depth, subnormal, or intermediate-domain contract.

## 2026-10-06 — issue 1005: actual T4 geometry reader coverage

Add a default-off measurement reader for actual mixed-rate span-two TCQ and
dense twelve-bit WINDOW E2M1 pairs. Preparation reuses existing packed BODY,
forest and WINDOW plane owners. Native FP4 compute decodes inside the mainloop;
the stock-byte renderer is diagnostic only. CPU quality explicitly selects
the served structure and records each recipe and exact encoder bytes.
The wrapper uses the existing development-mode stamp for image identity drift,
while image absence and representation/byte bounds still refuse. Wider research
WINDOW widths are not this reader's scope. Original forwarding and wording-only
adapter assertions are replaced with actual code/scale-byte controls, including
mixed boundaries, zero-width points, out-of-scope windows and canonical row-cut
history. Incoming TCQ register indexing advances with the local pair and stays
bounded before shifting. Grouped preparation shares a TCQ label lookup only
when the actual current table shape, dtype and bytes agree across experts,
independently of generator names or profile identities. No stored bytes,
serving defaults, recipes, pins, canonical table or admission gate change.
Remove the obsolete wrapper-text identity assertion and refresh offline issue
references; actual image-identity mode and byte-boundary controls remain.

## 2026-10-06 — issue 1002: bounded seeded control and piece-major phases

Replace the five-arm 90-minute diagnostic with two explicit native gang
phases: two fresh OFF blocks first, then matched OFF and piece-major alone.
Each phase is priority -10, at most 1800 seconds including cleanup, with no
campaign release wait. All eleven seeded L2048 outputs remain mandatory.
Serving nondeterminism is recorded without suppressing later measurement;
actual OFF timing selfvariation is preregistered, not an invented quality
tolerance. Piece-major collects the existing profile and power evidence.
Original memory/isolation guards and the strict 33-output ship gate remain.
Both diagnostic blocks use the existing eager route counters. Native members
declare complete staged inputs; the existing reader lease holds full-file
descriptors through model lifetime with no bulk origin fallback, then releases
only after exact owned physical cleanup.
Default-off, quality, adoption, ship and pin decisions are unchanged.
Fresh same-entry CPU preflight and exact-head review precede changed GPU work.
Split staged-digest, filename and preregistration provenance into existing D32
stamps; keep actual ranges, byte integrity, timing/protocol, caps and cleanup
as refusals. Add real-file development/certified boundary regressions and
remove permanent observer-AST and command-echo-only tests.

## 2026-10-06 — issue 995: exact-field native span-two reads

Native A4 SELECT and POINT reads load a second byte only when the meaningful
field crosses the first byte. Zero-width POINT fields do not load. Big-endian
extraction, code lookups, GEMM and scale/epilogue algebra are unchanged, as are
wire bytes, prepared allocations, shape admission and serving gates. The
boundary regression compares decoded states, packed codes and scale bytes with
exact field and stock wire decoding; it compares no GEMM output, and its native
part needs CUDA and skips without it. Detecting an unused out-of-bounds read
requires compute-sanitizer with the caching allocator disabled, not numerical
parity alone. D41 native
rows require fixed-build remeasurement before allocation; old timings remain
historical. No serving default or runtime pin moves.

## 2026-10-05 — issue968: explicit MNBT8192 ship-window selector

Add `WINDOW_MODE=ship-eager-4096-8192` and the exact eager4096/eager8192
plan to the existing D30 managed-rank harness. Both arms retain the same
A8S/socket/TP2/resident/c1 bindings, rank1 client, profilers, ownership,
review gates and D30 guards/caps. Neither the graph-control default nor the
Window4 eager2048/eager4096 pair is extended. CPU selection, refusal and
subprocess-lifecycle tests qualify source behavior only, not 8192 memory fit,
quality, performance, shipping or pin admission. Parent and D5 exact-head
review precede any admitted 8192 model leg.

## 2026-10-05 — D32 (PR961): managed-window run-identity seals stamp and continue

Rob's standing D32 direction (sealing off until further notice) reaches the
graph-attest Window4 producers. Dev mode is ON unless `PRISMAQUANT_DEV_MODE`
is exactly `0`; the run-identity comparisons in
`experiments/graph_attest_702` go through the existing
`tessera.dev_mode.seal_check` and, on a mismatch, print one `[DEV-MODE]` line
and continue with the stored data instead of refusing: `require_producer`
keeps its signature and returns the stored expected producer digest without
Git or digest computes in dev, `producer_sha` reports the stored
`PRODUCER_SHA256` (or `NOT_COMPUTED`) instead of hashing, and the
`inputs`/`prepare`/`submit`/`preflight`/`run_rank` provenance, source-hash
and frozen-control drift comparisons stamp rather than refuse. The
restamped memory-policy value comparison against the running policy is a
seal: it stamps in dev and refuses certified. The exact-HEAD checkout
comparison is now a seal too (certified keeps the refusal); still refusing in
both modes: the exact executing-code parent/D5 review, the `inputs.json`
`GRAPH_WINDOW_INPUT_SHA256` and memory-policy SHA own-byte integrity, PB
claims/nonces/action keys/owned
scope, the OOM floor and disk admission, the manifest resource/safety fields
and every format gate. Dev mode adds no release gate: no recompute, archive,
re-seal, re-pin or identity-proof packet is required or performed for
identity drift, and no format pin or serving default moves. Regressions in
`tests/test_graph_attest_producer_identity.py` and
`tests/test_graph_attest_headroom_preflight.py` demand the dev
stamp-and-continue behavior (failing on the pre-change refusals) and the
verbatim certified refusals; every pre-existing OOM/headroom/lifecycle/
own-byte/foreign-safety assertion is retained. `docs/ARCHITECTURE.md` and
`experiments/graph_attest_702/RUNPLAN-artifact.md` are re-stamped in the
same commit.
Corrective review restores the live TP2 rank-agreement check (image, source
digest and config digest) as a plain refusal in both modes. These compare the
two executing gang halves, not a run against recorded identity. Real-protocol
CPU regressions cover each mismatch in default dev, explicit dev and certified
modes for graph and eager windows, requiring neither server to launch.

## 2026-10-05 — issue959: D30 Window4 107 GiB admission and dual-rank memory abort

Window4 per-host `MemAvailable` admission moves from the historical 114 GiB
predicate to 107 GiB on both hosts — the retained conservative hybrid model/KV
estimate 98 plus the explicitly unmeasured graph/host allowance 6 plus reserve
3 — with the 104 GiB host / 102 GiB GPU-subset caps unchanged. The 98 is
derived, not measured: the larger of the 94.4/96.1 GiB hybrid estimates plus
the 1.625 GiB KV uplift from 384 MiB to 2 GiB per rank, rounded conservatively
up, and those hybrids come from the graph arm's MemAvailable ready drop and the
eager L512/c4 transient-KV assumption, not from measured 384 MiB peaks. Engine
RSS and context sizes were never recorded and stay unknown; cgroup charge,
MemAvailable and GPU-used quantities overlap, so no naive sum of them is a
measured decomposition. The 900-second bounded headroom wait and the
model-start recheck are unchanged against the 107 GiB bar. The old 114 GiB
predicate and its sampled 16 GiB floor are historical only: the b5 run recorded
under them stays immutable. Historical derivation is documented in
`/home/rob/fleet/inventory/kernels-window4-headroom-equation-packet-20261005.json`
(SHA-256 `1a28bff770790a09b0df4573d46acf31e44aa12c6118cf31b9a32a279ffdb4f8`).
A new 1 Hz whole-box guard fails both exact-owned ranks
when either host samples strictly below 2 GiB. The local comparison precedes
shared queue/journal work; exact-owned TERM starts before peer publication and
the immutable first FAILED marker is published before any termination grace.
Termination/publication errors remain secondary to the original trigger.
SIGKILL follows 10 seconds if needed, shortened only by the finite deadline;
cleanup-only inspect/signal operations retain a fixed five-second rescue budget
after expiry without renewing model work. The rendezvous itself is not
terminated, and both ranks record a failed-cleaned acknowledgement so an early
failed-rank exit cannot cause a native withdrawal that shortens the peer's
10-second grace. A sampled guard is not continuous immunity.
The failed-cleaned wait checks whether the peer still owns its claim, exits on
peer death and reserves five seconds for broker stop; missing custody remains
explicit and is never reported as physical handoff.
`window_driver.py --prepare` emits `rdv/memory-policy.json` once and binds its
SHA into the submitted inputs; each rank emits
`rdv/memory-samples-rank<N>.jsonl` and `rdv/memory-summary-rank<N>.json` —
baseline, minimum, raw samples and counters kept so a future window can measure
the 6 GiB allowance, not a measured RSS decomposition — and the Envelope
outcome carries the termination list with container termination evidence.
Protected sysctl, ARC, cache and service settings are untouched. No
performance, fit or pin claim is minted, and old
producer approvals do not transfer: pool review must check both the derivation
and the guard against the exact new producer head before one fresh native
gang. The failing-before behavior regression and the admitted CPU physical
guard smoke are required by the issue and live with its source and test
slices; this entry records the contract they enforce.
## 2026-10-05 — issue964: the serving source pin stamps instead of refusing (D32)

The native shape-time pipeline's run-identity gates no longer refuse a serve
whose running Tessera tree differs from the frozen expected context. The
worker's before-device code identity and frozen-software comparison, the
installed CPU preflight's recorded commit and observed software context, and
the panel/observation validators' observed-vs-frozen runtime now go through
the new stdlib `tessera.dev_mode.seal_check` (the twin of
`prismaquant.dev_mode`, prismaquant#1147): dev mode is ON unless
`PRISMAQUANT_DEV_MODE` is exactly `0`, a mismatch prints one `[DEV-MODE]`
line naming both values and the run continues with the stored data, and
certified `0` raises each site's verbatim refusal. The GLM MTP draft shard
narrowing (`mtp_draft_shards.install`) treats its inspected loader source
digest the same way: default dev mode stamps one `[DEV-MODE]` line per
module and still installs the narrowing (the 164 GiB whole-checkpoint
fallback becomes the certified-mode decline); an unreadable source and a
rebound loader signature still fail closed in both modes. A dev-mode
installation proof verifies intact installed bytes at the commit the running
tree claims instead of the pinned one, so the receipt stays honest without
re-imposing the stamped pin. Still refusing in both modes: which CASE
executed (execution mode, residency, TP geometry, requested serve flags --
comparability, not run identity), the installed `runtime_contract.json`
bytes against their own pinned digest, preflight module byte bindings,
every evidence/bound-bytes check, foreign runtime origins and
import-environment isolation, mid-run stability re-observations, and the
fail-closed VCS commit resolution that names what ran. Regressions in
`tests/test_native_timing_panel.py` and `tests/test_native_shape_time_application.py`
demand stamp-and-continue on a source-pin difference (failing on the
pre-change refusal) and the verbatim certified refusal; `tests/test_dev_mode_seal_check.py`
pins the helper. `docs/ARCHITECTURE.md` is re-stamped in the same commit.

## 2026-10-05 — issue953: bounded preflight headroom wait (Window4)

`LocalArm.preflight` now waits up to 900 seconds for the unchanged 114 GiB
`MemAvailable` predicate to become genuinely true before each arm, in graph
and eager modes alike, instead of refusing on the first synchronous sample.
The wait polls on the existing `run_rank` cadence, checks the live guard on
every poll and again immediately before declaring ready, and is capped by the
existing window envelope (cleanup reserve and any tightened peer absolute
window), so a shortened deadline still refuses before any model work. Expiry
raises the original unchanged refusal text; the 16 GiB physical floor and
guard cancellation still refuse inside the wait; the model never launches
below 114 GiB. One terminal wait report per call — threshold, 900-second
bound, initial/last GiB, wall/monotonic times, every exact sample, and reason
`ready`/`headroom_timeout`/`lifecycle_cancelled`/`deadline`/`error` — is appended
to `rdv/headroom-preflight-rank<rank>.jsonl` and persists through refusal,
cancellation, deadline or unavailable readings (unknown values stay unknown).
The model-start boundary rechecks the same 114 GiB bar after source checks
and the peer barrier, recording a per-arm synchronous sample before container
work; an earlier ready wait never authorizes a below-threshold launch.

Deterministic regressions (`tests/test_graph_attest_headroom_preflight.py`)
drive the real common preflight path on a shared fake clock: below-to-ready
for both ranks in both modes, 900-second expiry with the original refusal and
no model command, cleanup-reserved, tightened-peer and already-expired
deadlines, guard peer cancellation, the 16 GiB floor inside the wait, and
guard latency past the bound without a negative sleep. The below-to-ready
regression fails on the pre-change behavior, which refused instantly with no
wait report. `docs/ARCHITECTURE.md` is re-stamped and
`experiments/graph_attest_702/RUNPLAN-artifact.md` documents the wait in its
resource contract.

No threshold, floor, cache/KV/shape, artifact/runtime/client semantic, cap or
admission predicate changes. The unchanged 104/102 GiB demand caps mint no
114 GiB admission, the wait produces no performance or fit evidence, and no
approval of the historical frozen producer's source transfers to the new
producer head.
