# Tessera plan-to-serve architecture

## Quantized input embeddings

An object plan entry for an untied `model.embed_tokens.weight` selects a vocabulary gather.
The exporter requires an offered `VocabParallelEmbedding` in the construction census and an explicitly untied head with the same vocabulary and hidden dimensions.
It refuses `--shared-candidate-pricing` for a quantized embedding before it writes the checkpoint.
The Qwen3 receipt covers this input. Without a quantized entry, the exporter copies the source embedding.
The sidecar declares `embedding_gather` and one `embed_tokens` role in a standard fused container.

Each rank keeps the bits for its original vocabulary rows and the WINDOW history at its cut.
Each lookup reads the window ending at the requested tuple. T4 selects the row within the E2M1 pair and applies the LUT16 group scale.
T8 and T16 apply the channel scale. The reader checks the BODY bit count, the LUT scale count and each index in a short LUT before taking a rank slice.
The gather casts the result to the embedding output dtype.
vLLM masks nonlocal IDs and reduces rank outputs. The loader's forward hook checks the global range and resolves lazy-negative ID views before the compiled mask reads them. Padding has no wire rows.

The manifest counts the serialized container and each rank's resident tensor bytes. Pricing rounds the vocabulary up to a multiple of 64 and divides it evenly across TP ranks.
Before allocation, the loader checks the live model's tie setting, padded vocabulary size, partition width and original row interval.
Resident tensors hold the packed columns, bit offsets, rates, lookup values and scales.
The endpoint receipt lists each buffer on a populated rank. A padding-only rank holds zero gather bytes.
The stock twin stores the dequantized embedding under its original weight name.
Gather has its own route record. The census checks declared structure against observed kind before launch lookup or fallback for body and MTP draft records.
An omitted structure defaults to dense. Dense records must match the declaration name exactly.
A `routed_experts` child gets credit from a `routed_moe` declaration only when the record kind is `moe`.
A mismatch or unsupported structure gives the record zero cell coverage and makes launch agreement false.

## Tied quantized vocabulary (RDNA and CUDA)

For LFM2 MoE with `tie_word_embeddings: true`, an object plan entry for
`model.embed_tokens.weight` selects one `tied_vocab` container. The
`model.embed_tokens` sidecar declares the projection activation contract.
The checkpoint stores one `wire_bytes` tensor. W4A4 also stores its calibrated
FP32 `trellis_input_global_scale`.

The pinned vLLM constructor offers the output head to the quantizer and calls
its `tie_weights` method. That method removes the input embedding's initial
BF16 parameter and returns the embedding module. Both names now refer to
the same module. Each rank loads the container once, cuts its rows, preserves
the WINDOW history, prepares its platform's planes and releases the staging tensors.
For BF16 and E4M3 on RDNA, the loader copies the packed tile words to CPU.
It unpacks codes in chunks and copies the completed fragment planes to the GPU.
This path requires PP1, resident mode, an unextended vocabulary and no padding.

`--target-platform` selects the planes. On RDNA (gfx1201, gfx1151) the owner is
the register-direct dense module, and the gather is
`tessera::rdna_regdirect_gather_*`. On CUDA (no target or `sm_*`) the owner is
one fused dense role: `FusedVocabulary` for BF16 and E4M3, `E2M1Vocabulary` for
E2M1. The projection is `tessera::fused_window_dense`
(`_t2` for two-term FP8, `_e2m1` for W4A4). The gather is
`tessera::fused_window_gather` or `tessera::fused_window_gather_e2m1`. It reads the
same words, table, start state, run pair, descriptors and scales, with no Triton
planes and no decoded copy. Each gather value is the table entry times the row scale. For E2M1 it is e2m1
times the UE4M3 group scale times the wire's weight global. The value is rounded once to BF16.
An ID outside the shard writes a zero row and reads no plane. The gather runs in one launch
that reads IDs only on the device, with no host synchronization and no device assertion, and
replays under CUDA graph capture. Live NVIDIA GB10 (`sm_121`, `torch 2.13.0+cu130`, `--strict-cuda`)
runs verified 26/26 `@cuda` gather parity (BF16, E4M3 T1/T2/f16, E2M1 one-run and two-run, TP1/TP2),
CUDA graph capture/replay, and misplaced-operand refusal cases in `tests/test_audit_byte_baseline.py`
(`ƒ6Z2yc7VEqm`, `sparky`, `cuda_surface.executed=31`, 0 skipped, 0 uncollected) and 23/23 tie, load,
gather, projection, pricing, and swap tests in `tests/test_tied_vocab_serving.py`
(`f6ZBpyyzr9d`, `sparklina`, `cuda_surface.executed=5`, 0 skipped, 0 uncollected); end-to-end
served KL and throughput on a full CUDA checkpoint remain unmeasured (see `tessera#2558`). The tied method quantizes one-term E4M3 with
the high term of the CUDA two-term quantizer (unfloored per-row E4M3) and passes the codes and scales
to the role, so the role is admitted as prequantized and the load does not need vLLM's FP8 quantizer.
The loader refuses a cached library binary without the gather entry.

The exporter refuses at plan time a CUDA shard that the fused lane cannot serve
(`fused_dense_shape_reason`, `e2m1_shape_reason`, rates other than one rate or two
adjacent rates in 1..`FUSED_RATE_MAX`, and E2M1 on a target without block-scaled FP4 MMA).
For W4A4 it refuses an input global scale whose weight-to-input ratio is not a finite positive FP32
value. The scheme of a CUDA shard records the priced
`native_library` (`value`, `e4m3`, `e4m3mma` or `e2m1`), and an RDNA scheme has none. The loader
refuses a checkpoint priced for the other platform, and an E4M3 device that selects a different table width.
`serving_parts.dense_resident_bytes_resident_mode(..., tied_vocab=True)` prices the
owner per rank: the routed unit and launch-table terms for BF16 and E4M3, and the
dense E2M1 role plus its 4-byte weight global. `tests/test_audit_byte_baseline.py`
checks that price against the owner's storage and the gather against the stock
twin, on both platforms at TP1 and TP2.
The input hook validates global IDs before vLLM masks them. vLLM reduces the
rank-local gathers and joins the vocabulary logits.

The endpoint records unique storage bytes across parameters, buffers and
prepared planes. The tied record identifies both owners and counts retained
BF16 table bytes. The served-KL audit (`tools/tessera_served_kl.py`) requires both
operations on the same allocations. It knows only the RDNA route pairs, so it cannot
audit a CUDA tied vocabulary yet. These observations do not qualify a runtime contract cell.

Run `python -m tessera.vocab_swap SOURCE BF16_SAFETENSORS NEW_DIRECTORY --entry JSON`
to change the vocabulary of a monolithic serving checkpoint. A source-precision
body derives its ignore list from the same tensor ownership rules as a full export. Supply
`--input-global-scale VALUE` for W4A4. The exporter reopens the result and
checks each body tensor's name, dtype, shape and SHA-256 payload digest before
publishing the directory. The serving manifest records these digests.

## Standalone RDNA window projections

`tessera.rdna_window` consumes compact channel and group-16 LUT window units on gfx1201.
The gfx1151 target is compile-only.
On gfx1151, `tests/test_rdna_window.py` checks the public operations against the `gfx1151.wmma.ones_complement.v1` bound.
On gfx1201, the test requires bit parity.
There are no gfx1151 performance measurements.
Its Python entry points cover dense projections, routed gate/up, SwiGLU, routed down and both token sums.
`token_sum` runs a grid-stride 128-thread kernel and clamps its X grid to `min(MaxGridDimX, UINT32_MAX / 128)` (`33,554,431`) via `sum_grid_x`.
The vLLM plugin has a separate serving contract. These entry points have no served quality receipt.

The reader uses 512 codes per tile. Each column at rate R occupies 16R dwords per tile.
A group of 16 original K columns uses 33 int32 descriptor words.
Without tile seeds, the reader takes history from the preceding word or the initial state.
An optional seed plane replaces initial states and adds one dword per column per tile.
For uniform R, this adds 1/(16R) of the body bytes.
`resident_bytes` prices a unit before allocation. Preparation clones each mutable plane. A zero initial state costs zero bytes.
`prepared_bytes` counts each backing allocation once. Preparation verifies all tile predecessors.
It checks a supplied `table=` against the composed table byte for byte.
It retains an exact-size allocation by reference and copies a view backed by a larger allocation.
Native RDNA window and register-direct entry points refuse every lazy-negative view (`is_neg()`) before launch or empty-batch return.
Window `prepare_window` refuses every negative plane, including E4M3 `native` and `codes_of_state`.
BF16 and A4 repacking refuse a negative shared table bank.
A4 repacking also refuses negative unit `codes`, while BF16 repacking resolves a negative unit table.
Projection, dump, and token-sum wrappers resolve contiguous floating-point negative views via `tessera.lazy_neg.resolve_neg_float` (sharing the `float8_e4m3fn` bit-`0x80` sign-flip rule in `tessera.lazy_neg.resolve_neg` with `tessera.sm86_regdirect`).
`resolve_neg_float` leaves non-floating-point and non-contiguous negative views unchanged.
They fail closed before launch, in the Python wrapper or at the native entry point.

Four wave32 waves compute 64 output columns in K steps of 16 for every batch size.
Each wave reads adjacent wire words. Wave shuffles supply the two words for each lookup.
The waves write decoded weights to an LDS panel with separate banks for distinct WMMA operands.
Each lane reads activations from global memory. A block reuses each decoded panel for one, two or four 16-row tiles.
Gate/up uses at most two tiles. Routed calls select the tile height from the largest expert row count.

One grouped projection launch covers all active experts. The route plan gives the prefix of active blocks for each tile height.
HIP reports workgroup processors (WGPs) on both targets. Each WGP has two CUs and 128 KiB of LDS.
The grid budget allows at least two blocks per WGP and uses the block's LDS allocation to calculate higher counts.
Dense projections allow at least eight blocks per WGP when enough tasks exist.
A persistent block keeps the current expert's descriptors and tables in LDS across tasks.
Distinct L14 BF16 gate/up tables cannot both fit beside the panels. The up lookup then reads from global memory.

Each K part gets its own slice when all FP32 partials fit in 16 MiB.
The byte count includes all routed rows and both gate/up projections.
For larger buffers, the token count, task count and K depth set the slice count. A block uses LDS carry when its slice contains multiple parts. The reduction reads four adjacent FP32 outputs per lane.
It applies scales, the gate or route weight, and BF16 rounding after it combines the slices.
The K partition boundaries and pairwise FP32 sum depend on N and K. They stay fixed across batch sizes and route counts.
E4M3 uses native FP8 WMMA on gfx1201 and exact FP16 widening on gfx1151.
Both A4 modes use original K order and apply the weight/input global ratio once after accumulation.
`a4_mode="grouped"` scales each 16-product dot with a FP32 FMA.
`a4_mode="folded"` folds each UE4M3 scale into the FP16 operand before WMMA.
Those scaled E2M1 operands are exactly representable in FP16. The WMMA accumulation order can differ from NVIDIA FP4 MMA.

Re-stamped 2026-12-02 for Ampere E4M3 Triton window operands ([issue 1922](https://github.com/RobTand/tessera/issues/1922)).

On NVIDIA CUDA devices below compute capability `(8, 9)` (including Ampere `sm_80` and `sm_86`), the compact Triton dense (`tessera.window_gemm`) and grouped (`tessera.window_gemm_grouped`) E4M3 kernels compile with `FP8_AS_F16=True`.
Activations pass as `uint8` views with no `fp8e4nv` kernel argument.
Both kernels decode E4M3 operands to exact `float16` values through the process-cached 256-entry per-device table (`e4m3_fp16_lut`, built by `e4m3_to_fp16_table`) ([issue 2050](https://github.com/RobTand/tessera/issues/2050)).
The lookup preserves signed zeros, all 14 subnormals, normals up to `+-448`, and `0x7F`/`0xFF` NaNs before `tl.dot(..., out_dtype=tl.float32)`.
FP16 MMA accumulation order can differ from native E4M3 MMA.
For Triton E4M3, `tessera.serving.backend.uses_fp16_e4m3_operands` calls `tessera.e4m3_operands.platform_uses_fp16_e4m3_operands` on NVIDIA CUDA devices.
The predicate compares the device capability with `E4M3_MMA_MIN_SM`. Its result selects both `FP8_AS_F16` and the contract v77 decoder stamp ([issue 2049](https://github.com/RobTand/tessera/issues/2049)).
Below `sm_89`, the dense module (`PreparedDenseNativeModule`) stamps `native_window_gemm_f16` and the compact route (`NativeWindowMoE`) stamps `native_window_moe_compact_f16`.
From `sm_89`, including GB10, the module stamps `native_window_gemm` and the route stamps `native_window_moe_compact`.
On those devices, both Triton kernels use native `tl.float8e4nv` operands and pass a dummy LUT pointer without allocating a LUT.
HIP and non-CUDA devices skip the NVIDIA capability query.
The dense and grouped Triton kernels use 64-bit row, expert and packed-word offsets.
A caller-supplied output must occupy a separate byte range from each input and prepared tensor.
Grouped SoA preparation checks the dtype, device and contiguous storage of each plane.
Word counts must fit each expert's slice. Run offsets must partition the flat table or match the expert stride in a rectangular table.
Grouped SoA preparation refuses invalid `window_bits`, and `prepare_window_gemm` refuses `perm` shapes other than `(cols,)`.
`prepare_window_gemm` and grouped SoA preparation refuse invalid run records and permutation entries through `tessera.window_gemm.require_runs_and_perm` ([issue 2137](https://github.com/RobTand/tessera/issues/2137)).
Each run needs a rate in `1..window_bits`, `0 <= col0`, `0 <= ncols` and `col0 + ncols <= cols`.
Its word span `word0 + 16 * rate * ncols` must fit in the expert's `tile_words`.
Each `perm` entry must be in `[0, cols)`.
`PreparedWindowGemm` and `PreparedGroupedWindowGemm` keep the same dataclass tensor fields on every platform.
`prepare_window_gemm` and `PreparedGroupedWindowGemm` validate `(block_m, block_n, block_k)` through `tessera.window_geometry.require_block_sizes` ([issue 1826](https://github.com/RobTand/tessera/issues/1826)).

Re-stamped 2026-12-01 for Ampere window dispatch and mHC build targets.

On Ampere, routed and dense E4M3 window kernels widen E4M3FN operands to FP16 before MMA. Automatic selection uses native E4M3 MMA from sm_89. Block-scaled E2M1 requires sm_120a or sm_121a.
The mHC loader targets the active CUDA device from sm_80 and keeps the sm_121a target on GB10.

Re-stamped 2026-12-03 for routed native library pricing ([issue 1933](https://github.com/RobTand/tessera/issues/1933)).

Offline export uses the native E4M3 MMA price by default.
Use `--target-platform sm_86` to price two-byte routed lookup tables for Ampere.
With automatic selection, `--target-platform sm_121` prices one-byte tables.
The producer plan accepts the same target. The exporter records an explicit target in the manifest.

Each FP8 or BF16 routed stack records its priced `native_library` in the manifest and the serving scheme.
Partition identities bind the target and each stack's library before workers split the layers.
The loader checks the device library before decoding the first wire and before building the native tables.
A mismatch stops the load.

Legacy FP8 schemes without a library require the one-byte `e4m3mma` reader.
Set `TESSERA_FUSED_E4M3_MMA=f16` at export and load to select the two-byte `e4m3` reader explicitly.

Re-stamped 2026-11-17T12:42:09Z for retained native library loading.
`TESSERA_LOAD_BUILT` names a build.json directory. Unset preserves native JIT.
Set loads native extensions without compilation, locks or directory creation.
Triton still compiles. This identity record covers native extension libraries only.
The routed, E2M1, window-GEMV, register-direct and two-term FP8 loaders can load retained libraries.
The MLA-prefill, mHC, multi-term NVFP4, RDNA quant, RDNA window and sm86 register-direct loaders refuse builds in retained mode.
Missing libraries, wrong platforms and raw SHA-256 mismatches refuse before loading.
The shipped inode reader checks executable mappings. Retained mode also works from the wheel.
`NATIVE_LIBRARY_RECORD_DIR` names an existing writable directory outside the build tree.
Each process appends names, hashes and check results to `pid-<pid>.jsonl`, without environment values.
Exact file equality binds canonical code and cubin identities, including the masked nvcc PID token.
Validators must pin build.json to the accepted receipt. Different mount paths are permitted.
No arithmetic qualification or serving-cell admission changes.

Re-stamped 2026-11-16 for #1699. Contract v70 names the IMG-N routed E4M3 class decoder.
The two eager resident cells retain R896, R928, R1024 and R1088.
The TP2 census records both ranks and all four rungs.
The full 82-file CPU proof passes: 1,887 tests pass and 24 skip. Grade remains `route_only`.

Re-stamped 2026-11-16 for #1717 arithmetic receipt and measured-scope checks.
`validate_serving_contract(..., require_arithmetic=True)` requires
`evidence.arithmetic {receipt, sha256, scope}` on each `cell_is_device_backed` cell.
There was no existing switch for this rollout. The new keyword defaults to
`False`; the 18 current cells have no arithmetic receipt. Enable it only when
receipts or withdrawals cover all served cells. This change does not enable it.
The PQ+Tessera lead will set `require_arithmetic=True` in
`load_serving_contract` by 2026-11-19 05:30Z. That later PR must add receipts
for the 12 cells in scope and withdraw or narrow the rest in the same commit.
The switch refuses the whole contract until every served cell is covered.
The wheel checks receipt grammar. `test_tree_arithmetic_receipts` opens each
summary under `docs/measurements/numerics/`, including subdirectories, and refuses every record whose
verdict is not PASS. For each named summary it checks its SHA-256, image,
rule SHA-256 and the cell's scope. It checks that the tool identity is present and has
the required syntax; it does not compare that identity with tool source. It reads the rule from
`docs/measurements/numerics/pass-rule.md`. The lead must add the frozen rule
there before the first summary. No frozen rule exists in this change.

Summary schema `tessera.numerics_summary.v1` has `rule_sha256`,
`receipt_sha256`, `tool {commit, tree_sha256}`, `image_digest`, and `records`.
Each record has `cell`, `symbol`, `decoder`, `cut`, `rungs_pass`,
`rungs_withdrawn`, `verdict`, and `measured`. Each `measured` entry is
`{rung, rows, cols, k_split, last_tile_partial, superblock_width}` for a PASS
unit. The first four values are positive integers. `last_tile_partial` is a
boolean. `superblock_width` is null for dense and a positive integer for
routed. The tuples are distinct, and their rungs must equal `rungs_pass`. The required cell
arithmetic `scope` is `measured_m_configurations_only`: arithmetic is attested
at those measured M configurations and, by D3, at by-rule rungs outside the
census with the same run table. All others are unattested. This check
validates the record form. It does not gate on the M configurations a model
launches. Cuts are `TP1` and `TP<size>/rank<rank>`.
The closed-world TP ceiling sets the required cuts. A record aggregates all M
configurations. Any non-PASS configuration withdraws its rung for that pair
and cut. An UNATTESTED unit's rung goes into `rungs_withdrawn`. A record verdict must
be PASS; any other verdict refuses the check. A withdrawn rung cannot borrow proof
from its run table. Each measured rung needs its own PASS. A PASS rung also
covers the same pair and cut at by-rule rungs outside the pair's census
rungs when they have the same rate-rule run table. The full receipt stays in the job
directory; `receipt_sha256` binds that receipt. The tree check verifies the
summary, not the full receipt or the tool source outside this tree.

Re-stamped 2026-11-16 for #1716. Contract v69 removes the routed E2M1 start-state predicate; the kernel reads whole units and shards through has_init.

Re-stamped 2026-11-16 for tessera#1717 evidence wording.
`device_qualified` with `evidence.grade: route_only` means the route dispatch
was observed on the device; arithmetic is not attested. The validator refuses
the contract when a served cell has no `evidence.arithmetic` and the caller
sets `require_arithmetic=True`. The default is `False` until the receipts
arrive. Read both fields in each returned cell.
The v68 cells all grade `route_only`. Contract cell data does not change.

Re-stamped 2026-11-15 for deletion plan PR 4. This change deletes 41 unused files.
Linked deleted sources below are historical. Git retains their contents.

Re-stamped 2026-11-15 for deletion plan PR 3. This change deletes 49 unused files.
Linked deleted sources below are historical. Git retains their contents.

Re-stamped 2026-11-15 for deletion plan PR 2. This change deletes 5 unused files.
Linked deleted sources below are historical. Git retains their contents.
Keep the construction census, its launcher, and the construction-block updater for Rob's PR 8 decision.

Re-stamped 2026-11-14 for archive deletion. No kept code, test, BUILD file or workflow reads them.
Producer metadata owns the shared route table. Serving adds loader builders and GEMM symbols when it imports that table.
Git retains their source and receipts at commit `62c88591a92516002cbcc0e3e81918be2c0b22a9`.

Unused root-Docker experiment entries were deleted. No permitted fleet path
ran them. Their private wrappers, tests and Bazel inputs were deleted too.
The serving-image builder and direct GLM construction driver were among these
entries. The Docker guard and its tree tests were deleted.
Entries with retained callers remain, including `step4_capture_launch.run_phase`,
which the current shape-time producer imports. Direct execution on a fleet
host is prohibited. Do not run a kept `docker run` wrapper in a Flux job until
the serving work deletes it or moves it behind the one reviewed wrapper. The rootless Podman launcher and its moved wrappers remain.
Measurement notes under `docs/measurements/` retain the historical commands.

`experiments/t8r_speed/build_ext.sh` uses the rootless launcher in CPU-only mode.
It keeps the consumer's source and extension mounts, persistent HOME,
launcher-owned TMPDIR and single-thread build bounds. Its `python3 -c` program
precedes the library arguments. An empty library selection fails before the
native-build record is written. `FLUX_SCRATCH` overrides `/tmp/flux-vanilla`.
Single-thread build duration is unmeasured. Size its admitted walltime from
measurement before use.
`serve_lock.sh`, `run_gemv_bench.sh` and `graph_attest_nightly/census-nightly.sh`
only query Docker. `t16_census/census_stub.sh` delegates container lifetime to
the Podman launcher. Its TP2-window check is before launch.

Re-stamped 2026-11-10 for the owned GPU container launcher. The `run` entry
in `tools/_flux_gpu_jobspec.py` accepts a digest-pinned container request
inside a Flux GPU job. `runtime_image.sh` selects the executing image store
with `TESSERA_CONTAINER_ENGINE`; the resolver CLI accepts `--engine podman`
and checks that store's RepoDigests with the existing digest rule.
The launcher requires exactly one `CUDA_VISIBLE_DEVICES` index or device UUID
and passes that device to rootless Podman through CDI. Submission leaves CUDA
selection to Flux and derives `XDG_RUNTIME_DIR` from the current uid.
Payload `-e` and `--env` cannot set launcher-owned `TMPDIR`,
`CUDA_VISIBLE_DEVICES`, or any thread-bound name in `_flux_shape.THREADS`.
`t4_code/run_in_image.sh` changed `OMP_NUM_THREADS` from the affinity count to
the launcher's fixed 1. `mhc/mhc_probe.sh` now ignores caller `MAX_JOBS` values
(previous default 2) and uses the launcher's fixed 1. Both are intentional
single-thread bounds, recorded in the wrapper headers and controlled-runtime tests.
Temporary files use owned scratch; output, HOME and persistent cache mounts
remain the wrappers' explicit locations. The launcher uses disabled nested
cgroups, no network and a writable container root for NVIDIA hooks. A unique
name is registered before creation; TERM and exit remove only that container.
The container carries `flux.jobid=<decimal job ID>` for ownership discovery.
SIGKILL cannot run cleanup: the rootless Podman record and owned scratch may
remain. Cancellation through non-exec wrappers and the fleet's signal delivery
still need a real GPU cancel receipt with fleet-master approval. The Docker
housekeeping path does not establish cleanup of rootless Podman records.
Runtime and filesystem validation precede owned scratch creation, and creation runs inside the signal cleanup scope.
INT and TERM defer interruption across each Podman fork and process-handle
assignment, so cleanup can reap a creator interrupted before it registers the
container. Child processes retain unblocked signals.
GPU scratch requires ext4 under `/tmp/flux-vanilla/<ASCII job ID>` and is removed
on ordinary exit. CPU-only controls also accept xfs and btrfs. Submitted
environments set `FLUX_F58_FORCE_ASCII=1`. The launcher
and suite payload convert incoming IDs once with `flux job id --to=f58plain`
and use that exact scratch leaf. Native submission receipts retain the returned
ID spelling; container receipts use the normalized ID. Suite and wrapper
payloads sample their own cgroup `memory.peak`
after cleanup and record `memory_peak_bytes` beside declared memory.
`declared_memory_gib` is an integer or null, parsed from `FLUX_MEMORY_GIB`
at container entry. `memory_peak_bytes` is the cumulative job cgroup peak,
not an individual container's peak; sequential containers in one job share
that measurement scope.
Read failures are recorded as a null peak with a reason and do not change the numerical verdict.
The shared reader preserves colons in the unified cgroup path, field 3 onward.
the generated GPU payload calls the launcher's `memory-receipt` subcommand,
which uses the same `memory_peak_receipt` reader as container receipts.
An unknown submission retains its unknown state and publishes a named
`evidence_errors` entry with exit 2; it is never retried automatically.
missing membership files and malformed peak values are observational failures too.
The receipt records host and container affinity, status and cleanup.
The foreground vLLM plugin runner uses this route, with an offline install from a scratch copy of the read-only source. Long-lived serving launchers remain pending size, duration and network qualification.
The regdirect benchmark and pytest entry also use the shared launcher. Their D30 host watchdog still signals the owned CID, through Podman. The pytest entry reuses the fused-test wrapper's offline runner staging.
The routed and dense oracles, mHC probe, routed census, fused census and
fused-test wrapper now call this launcher. The T8R benchmark also uses this route. Its closed direct comparison mode
refuses the legacy per-container memory/CPU flags because disabled nested
cgroups cannot enforce that contract; it needs separate qualification.
`BENCH_DIRECT_VLLM=1` refuses before output-directory or ownership-evidence
staging, so repeated refused attempts leave no stale owner token.
The T4 arithmetic action and its image identity seam resolve the Podman store.
The T4 script runner, MLA mask
and profiling rows, and GLM mHC split runner use the same route. The fused-test wrapper retains owned tmpfs payload mounts and an
explicit CPU-only control, with no CDI device and an empty CUDA device list.
Flux job context variables are not an admission token. The submitting caller
must reserve the aggregate resources and collect native terminal evidence.


Re-stamped 2026-11-10 for SHAPE v1 runtime Flux instance resolution. The
operator-owned `INSTANCE` manifest supplies the client prefix and run;
`flux-uri.sh` resolves the local broker, with an explicit `FLUX_URI` override.
The live resource shape decides admission. Config,
resource-model and version observations are receipt evidence. Saved job IDs
bind the rank-zero broker starttime observed at submission. Source, runtime,
allocation, affinity, execution and publication gates remain enforced. CPU
transport evidence does not qualify GPU or scientific results.

Each test starts with every `FLUX_*` environment variable removed by an
autouse fixture. Tests set their own connection and admission variables;
the enclosing Flux job's broker URI and job identity are not test inputs.

Re-stamped 2026-11-10 for the Flux migration at `d6b30853`.
`experiments/ts91_chain.sh` and
`experiments/submit_gb_d1_producer.sh` use `tools/_flux_gpu_jobspec.py` to
submit and collect through `--submit`, with an explicit preview mode. Their
retained 45/60-minute requests and the 48 GiB D1 request are refused under
the current 10-minute, 32 GiB cap. The renderer remains available for review.
The gate writes `tessera.gate_result.v2` and `tessera.gate_aggregate.v2`.
Job metadata uses `tessera.job_meta.v2`; graph arms use `tessera.graph_arm.v2`.
These job and arm records carry `flux_job_id`. Readers use `pb_action` only
for legacy records; old receipts retain their original meaning.
The CUDA-gated route is `tools/merge_suite.py`'s GPU arm on Flux, on aarch64
with one whole GPU and rootless Podman. The [CPU gate documentation](ci_gate.md)
cites its one-test strict-CUDA transport canary receipt. The lane is not yet
qualified. Until it is, the CUDA-gated surface has no qualified route.


`.mergify.yml` defines two queue rules in serial mode. The first, `quarantine`, handles PRs that change `tools/ci/gate_quarantine.json` (`batch_size: 1`). The `default` rule handles the rest (`batch_size: 4`).
Original PRs need the `queue` label and passing `branch rule` and `pr-gate` checks. Each batch draft includes earlier batches and requires `gate` to pass.
Mergify checks up to two drafts at once (`max_parallel_checks: 2`). Both rules set `checks_timeout: 60 minutes` and retry failed checks once (`max_checks_retries: 1`).
Tessera retired the TL3 approval path.

The hosted `branch rule` check enforces branch rule 12 for pull requests.
The branch must match `tessera-<issue>` or `tessera-<issue>-<word>` and link that issue in the body.
The suffix follows `[a-z0-9][a-z0-9-]*`. The script reads local references and GitHub issue URLs from the event JSON.
Branches with `ig/`, `tl/` or `release` prefixes are exempt. TrustLadder releases from `tl/release-<operation>` branches. Pull requests created before `2026-10-09T17:00:00Z` are also exempt.
The workflow checks new commits and body edits. The cutoff itself requires the check.
The script uses only the Python standard library and never treats pull request fields as shell source.

`ci.yml` runs `pure` before publishing a `v*` tag and on fork PRs when they open, reopen or receive commits.
Same-repo PRs and Mergify drafts use `Boundary` for the no-torch proofs and `Bazel` for the selected bytes tests in `gate.yml`.

The hosted gate compares quarantine with its PR base. Growth requires a change limited to quarantine and documentation; the initial policy is reviewed with the gate. The plan rejects files outside its tracked test population. Runtime collection matches whole files or exact nodes, and authenticated owner checks refuse closed issues and PRs. GitHub unavailability gives no verdict.

The class guard integration test waits for explicit workload readiness and retains the production TERM grace; its cooperative handler records TERM before exiting. A deliberate handler pause covers slow scheduling without imposing a shorter cleanup policy.

Documentation-only gate changes run the fast standalone, packaging and provenance tier, except wire schema documentation which still forces full. The reverse-import selector excludes only three named kernel-generated proc records from unknown repository reads; arbitrary external paths and proc aliases retain conservative consumers. Unknown data reads respect the same proven lazy import guards as unknown source loaders; explicit changed-module edges remain conservative. Selector edits force the full gate.

The Bazel and Boundary jobs use `tools/ci/remote_gate.py git-refs` to select the base and head commits. Torch lanes require CPU torch and zero uncollected modules at the runner and aggregate boundaries.

The Bazel build described in `docs/bazel.md` derives one target per test file and CPU lane from dependency evidence (#1589). BUILD generation rejects every multi-module import cycle and names its members. It shares the hosted pins and collection policy, including file inputs validated by the flaky-node table. Repository-wide Git checks use the uncached amd64 runner lane; hermetic actions use the amd64 pool or BuildBuddy hosted arm64 executors.

Final gate summaries report each CPU lane’s pass, failure, skip and uncollected counts, verbatim skip reasons, device details and zero CUDA allocation. CPU passes do not cover CUDA.


Re-stamped 2026-11-08 from the G01 native container implementation and admitted
CPU population/lifecycle proofs. GPU, full-suite and production qualification
remain required. Rank-zero broker generation binds cross-host collection.

Re-stamped 2026-10-09 for the migrated GB and D1 producer caller (tessera#944).
Re-stamped 2026-10-09 for the canonical T4 performant menu (issue #1103).
CEO decision dec-1009-095820-aebb approves dense [896] and routed [896] as performance-only TCQ menus.
The menu binds build native_span2-sm_121-f01b61f906b7d7fe and table v0003 (SHA-256 35e1f829...dad3c6).
The recipe is TCQ span2 lut16 with seed 0 and no sigma value. The activation contract is e2m1_group16_ue4m3_static.
Seven bits apply to each paired code. The body rate is 3.5 bits per scalar weight, before metadata fees.
`performant_rungs` returns (896,) for both T4 structures and keeps T8 and T16 menus unchanged.
`admit_rung` allows only measured q896 cells in the exact twenty-cell scope with approved shapes and M values.
Admission also binds routing, mode, epilogue, kernel path, decoder, execution scope, and input distribution.
Other builds, rungs, recipes, shapes, routes, modes, epilogues, paths, or cell rosters wait.
A wrong scope field waits with its own reason. An unknown scope waits with performance_admission_not_established.
Correctness holds, source refusals, and the kernel_not_serving_qualified refusal stay in force.
The old build keeps its reader-bounds hold and failed cells. No WINDOW L12 or L14 admission follows.
Re-stamped 2026-10-09 for the hosted producer dependency (issue #1018).
Hosted pure installs the existing jsonschema dependency required by the real producer.
Torch stays absent. The producer keeps its structural and semantic validation.

Re-stamped 2026-10-09 for absent rank-shape coverage (issue #1018).
A release unit without tensor_parallel_shapes returns an explicit geometry wait.
No shape, rank cut, timing, or qualification is invented for an absent field.

Re-stamped 2026-10-09 for structure-scoped release coverage (issue #1018).
Release units match only their actual kernel kind or existing structure mapping.
Routed units never borrow dense timing cells. Legacy shared and dense units keep their dense scope.
Unknown structures retain missing-geometry waits.

Re-stamped 2026-10-09 for the pure metadata boundary correction (issue #1018).
Version two and version three input-table metadata use the alphabet's pure grid owner.
The existing version one conversion and actual raw-input normalization retain their owner paths.
The meaningful hosted pure test stays active. No measurement or qualification changes.

Re-stamped 2026-10-11 for the graph-gap evidence claim (tessera#1152).
Contract v67 cites the open graph gap in every decode cell (tessera#1152).
Each decode cell carries one `graph_equality` record naming `2026-09-30-glm-nightly-cells-and-graph-equivalence.md`.
The record is decode-only, carries no top-K number, and grades `route_only`.
No decode cell claims a compiled KL or a compiled scope.
Batch cells and eager scopes are byte-identical.

Contract v66 admits R768 and table [3] on the two base routed E4M3 cells (tessera#1080, PR #1045).
The base-image TP2 receipt proves decoder `native_routed_window_classes_e4m3mma` on both ranks in decode M1 and batch M64.
Qualification covers only `sm_121`, the base image, eager execution, resident service, and R768.
The current execution registry remains experimental outside that receipt scope.
Historical decoder identities keep their original census rungs and run tables.
Lane schema v12 adds optional `executes[].rungs_q256`. Absence means the cell's full scope.
Each launch covers its census rungs and the allowable rungs of their derived run tables.
The validator derives each launch scope from its execution receipts. The census checks the record's actual rung.
PrismaQuant refuses lane schema v12 by name until its reader admits the schema.
That reader must also apply `executes[].rungs_q256`. A reader that ignores the key reads the class pair at every rung and the historical pairs at R768.
Issue [prismaquant#2511](https://github.com/RobTand/prismaquant/issues/2511) tracks that reader. Rob and the CEO approved lane schema v12 on 2026-10-09 (tessera#1080).
The PrismaQuant serving and export pin names an exact Tessera commit and contract digest. It stays at lane schema v11 until that reader lands and its tests pass.
This contract reaches serving and export only when a later pin bump adopts it.
The runtime twins retain their master scope and refuse R768. R640 and R1280-R2048 remain refused.
No kernel, decoder implementation, pin, or default changes. This receipt proves no KL or speed.
Receipt: `experiments/results/glm53_r768_stub_base_tp2_eager_census.json`.
Configuration: `experiments/results/glm53_r768_stub_base_config.json`.

Re-stamped 2026-10-08 for the canonical class publication (issue #1018).

The existing class interface publishes retained timing samples and exact performance scope.
Each measured value names its original action, source, binary, paired seed, and clock window.
Pass ranges, sample standard deviations, and paired drift describe the retained samples.
No confidence interval exists without a retained independent estimate.
Raw samples must agree with finite paired-pass times.
Class-derived values name every eligible donor and do not become measured values.

The immutable producer adds class timing records and a complete declared-cell scope matrix.
Historical sample variation stays separate from hard correctness flags.
Missing shapes, recipes, activations, and token rows still wait.
An absent tensor-parallel shape has an explicit wait marker, not an empty successful population.
T4 uses one code for two scalar weights. Its qualified dense and routed menus hold only approved q896.
Supplier prose does not control admission. The producer checks physical arity and the approved menu.
T8 R640 has no supported publication. R1280 stays a pricing anchor, not a performance option.
Older T16 timings retain their actual build and do not qualify the new decoded-weight epilogue.

New index entries bind each immutable table to its byte digest.
The producer stages the candidate index without a change to the active index.
Timing supplies no numerical, native, or serving qualification.
Re-stamped 2026-10-08 for the grouped arithmetic consumer cutover.
The grouped owner has one FP32 row-scale epilogue and no arithmetic selector.
Register-direct consumers read row scales from scale_all and keep the family, window and table checks.
The real hook constructs both TP cuts from checkpoint wires without the obsolete keyword.
No serving or D41 admission follows from this source repair.

Re-stamped 2026-10-07 for the T16 row-scale epilogue cutover (contract v62).
T16 keeps raw BF16 table values and FP32 row scales separate. The encoder
and canonical reader define each effective weight as their FP32 product.
Dense and grouped kernels accumulate the raw-value dot in FP32, then apply
the row scale before the output conversion. Routed gate/up outputs, the
activation and each weighted route preserve their BF16 conversion boundaries.
The token reducer adds routes in a fixed order. The runner owns shared output.

Re-stamped 2026-12-01 for Triton window GEMV deferred scaling and grouped block/offset bounds.
The Triton window GEMV sums unscaled FP32 partials before it applies the row
scale. Each K split owns at least one column chunk. The compact grouped GEMM
requires each N block to divide the wire tile height. When it stacks units,
it stores each word count in int32 and each starting offset in int64.

The native window GEMV and decoder reject lazy-negative tensor views by argument name.
The dense and grouped Triton window GEMMs check the original operands before the empty-batch return or an output write.
The direct sparse MLA launcher checks query, cache, indices, output and log-sum-exp tensors before it passes their addresses to the DSO.
It requires contiguous BF16 query and output tensors of shape `[tokens, 32, 512]` and contiguous int32 index rows.
The Python launcher also requires a contiguous uint8 cache of shape `[pages, 64, 656]`.
The C ABI requires 64 rows per cache page, 656 bytes per row, and no bytes between pages.
It rejects null query, cache, index, output, and log-sum-exp pointers.
Query, cache, and output addresses require 16-byte alignment.
The copy kernel requires 4-byte index alignment. The masked-tile kernel requires 16-byte index alignment.
The FP32 log-sum-exp output requires 4-byte alignment and 32 adjacent heads per token. Its row pitch must be at least 32 elements.
Caller-owned output buffers must be disjoint from live inputs and from each other.
A contiguous window GEMV output can occupy gaps between the elements of a strided activation.
The native decoder also permits output in gaps between entries of a strided run table.
Before launch, it checks each run's rate, column range, packed word range and vector alignment.
It checks that all tiles fit in the word buffer and skips empty launches.
The device traps if a permutation entry falls outside the output columns.

Re-stamped 2026-10-08 for the graph witness rank correction (issue #1062).

The witness joins the explicit rank and world size from each receipt row.
It refuses duplicate ranks, incompatible worlds and missing participant evidence.
A valid single-rank receipt uses its top-level records.
Eager observations stay separate from capture observations.
Neither equal capture shapes nor graph replay counts establish current graph rows.
The witness supplies diagnostic evidence, not serving admission.

Re-stamped 2026-10-08 for the separated witness observations (issue #1062).

Eager and capture observations stay separate. Eager shapes can state eager rows. Capture shapes state observations only. Equal shapes credit no graph rows. Zero launches yield no phase credit. Both ranks must join. Replay runs no Python. The block states facts. It carries no admission verdict.
Re-stamped 2026-10-08 for the register-direct base refresh after pull request 1024 merged.
The register-direct bundle adapter reads `TILE_ROWS` from `tessera.window_geometry`, its shared owner.
The byte audit retains both the fragment checks and the projection checks.
The CUDA source, numerical checks, tolerances and default-off selection stay unchanged.
The retained graphics processor evidence does not establish serving qualification.

Re-stamped 2026-10-10 for the graph-only census separation (issue #1062).

--compiled names a non-eager engine. A real Torch trace takes the shape-polymorphic arm and requires M star evidence on every record in each driven phase, checked per rank before aggregation. Children of one declared owner may have different names across phases; neither disjoint names nor partial overlap exempts a record. Mode NONE means CUDA graphs only: records keep concrete capture shapes, the census checks them as concrete, and every graph-only census states capture time only with no logical row credit. Replay runs no Python. Phase, owner, route, decoder, dtype and cell checks run on both paths. No default, pin or admission changes.

Re-stamped 2026-10-08 for replay-free native matrix selection (issue #1061).

The native driver accepts repeated `--matrix-cell MNBT:L:C` arguments in the matrix mode.
Each row names maximum batched tokens, prompt tokens and concurrency.
The driver refuses duplicate rows, unsupported coordinates and selection in another mode.
Without selection, the full eighteen-cell invocation stays unchanged.

Selection retains only the required arms and their existing declared profiles.
The unchanged timing client executes each selected cell once on the admitted server pair.
Each cell retains one warmup, ten trials and the frozen prompt draw.
Raw cell files remain separate; the aggregate records the explicit population, not its Cartesian product.
Both ranks receive the same selection through the existing native lifecycle.
Scope differences remain correctness refusals; no identity seal or scheduler is added.

For the seven missing 4096 cells, selection omits the 2048 arm and its completed profiles.
Earlier failed actions and their eleven measured rows remain partial evidence.
The real entry CPU smoke names seven timing calls, the 4096 profiles and both serve ranks.
It reads bounded samples from the actual artifact and imports both existing instruments.
The 5400-second bound, caps, guards, image and numerical rules stay unchanged.

Re-stamped 2026-10-08 for the explicit A8S graph MNBT matrix (issue #1057).

**Archived driver.** The PrismaBuild-admitted graph-attest window driver (rank, window, queue-watcher, submit and recipe modules, their plans and gate tests) moved to [archive/flux-migration/R-CONTESTED/](https://github.com/RobTand/tessera/tree/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED); the passages below describe that archived driver as history. Only `experiments/graph_attest_702/managed_window.py` (the process-group `Envelope` with `TERM_GRACE_SECONDS = 10.0`) and `receipt.py` stay live. The D30 memory policy is archived with the driver; its TERM grace remains live. A Flux GPU window path belongs to the GPU-qualification work (4E).

The opt-in mode `WINDOW_MODE=ship-graph-mnbt-matrix` selects [archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/plan-graph-mnbt-matrix.txt](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/plan-graph-mnbt-matrix.txt).
The arms compare maximum batched tokens 2048 and 4096.
Both arms use the accepted A8S artifact, resident service, socket transport and tensor parallel size two.
They use graph decode without speculative tokens and retain the existing graph compilation flags.
All three levers are explicitly ON, independent of the default-only pull request.

Each arm measures prompt lengths 512, 2048 and 8192 at concurrency 1, 4 and 8.
Each cell has one warmup and ten timed trials, with 128 completion tokens per request.
The prompts repeat the existing single-request prompt across the concurrent slots in each trial.
Prefix cache use stays disabled.
The CPU dry run checks the real input population and prompt geometry.

The harness retains Torch profiles and both-Spark Netdata power records.
Missing profiles, power or effective path evidence cannot establish a workload rule.
The default stays at 2048.
Every old harness mode stays unchanged.
The matrix uses priority zero after the PACT band handoff and retains GPU exclusivity.

Re-stamped 2026-10-08 for the approved eligibility-scoped serving defaults.
Piece-major routed layout remains default-on where its reader admits it.
Maximum batched tokens remain 2048. KDA defaults, pins and current measurement source remain unchanged.

Re-stamped 2026-10-07 for native routed prices in the offline planner.

The cutover removes folded materializers, arithmetic selectors and decoder aliases.
The BF16 decoder suffix is `_bf16` for dense and native routed class operations.
Uniform and mixed routed owners use the released mandatory native class path.
That path keeps raw BF16 values and FP32 row scales separate through each dot.
A plain BF16 stock checkpoint remains a derived control, not a Tessera compute path.
The E4M3 decode-once helper uses the existing bundle family without an arithmetic selector.

The routed-pair oracle reads raw BF16 values and separate FP32 row scales.
Its FP64 reference applies the scale after the dot and reads decoder names from telemetry.
Historical stock profiles remain controls, not the numerical reference.

The routed census reads the native owner’s retained class inventory.
Its consumer passes that owner explicitly. Each class reports its real tables, words, scales, runs and descriptors.

Contract v62 withdraws eight historical folded BF16 cells, their wire/rung
attestations and the BF16 TP2 qualification. It does not relabel receipts.
Contract v68 re-qualifies four BF16 cells on IMG-N from the current BF16-only stub census.
BF16 dense rungs: 5 measured (832, 880, 960, 1024, 1088); 769-1279 admitted by the run-table rule (v52). Routed R1024 uses the current class decoder.
The changed T16 D41 classes need new measurements on the merged build before the next allocation uses them.
Four E2M1 cells on IMG-G cover R896 with the native fused E2M1 dense and routed pairs.
Option S scopes those pairs to the measured images, eager resident execution and census rungs; global lane derivation excludes receipt-bound pairs.
The global experimental execution registry is unchanged. Old folded and TCQ receipts do not qualify these pairs.
The receipts prove TP1 stub dispatch in decode and batch, not quality, speed, compiled execution or TP2.
R4 at mint commit `3d5799c7` supplies the IMG-G E2M1 activation quantizer entry.
Its 11 native operator vectors are committed without value edits.
Re-stamped 2026-11-15 for tessera#1683. See `docs/measurements/2026-11-15-cell-requalification-v68.md`.
The projection byte audit selects `served_recipe` before native resident accounting.
Its 256-column fixture satisfies the native T4 input-width rule and also covers T8 and T16.
Native T4 roles carry arity, half width, window bits and the shared row tile.
They retain no TCQ trellis tables. The audit preserves the wire and direct buffer checks.
Direct buffer assertions use the recorded source rows and columns, not an incidental fixture width.

Re-stamped 2026-10-07 for issue #1036.
The repository owns the serving Dockerfile, image job and source patch files under `images/serving`.
The Qwen4 image patch matches GDN constituent names at the parameter separator.
An already fused QKVZ or BA parameter keeps its checkpoint name and carries no constituent shard ID.
The routed fused, routed register-direct, and window GEMV extensions use the C++ standard that the installed Torch build selects.
An exporter holds an exclusive claim in each output directory until it finishes.
An uncached whole export checks both the wire and stock-twin directories before it writes checkpoint data.
It refuses a manifest for the opposite export role, an existing index, or a shard outside the single-file replacement case.
The exporter writes each destination's role manifest and skips both role manifests when it copies auxiliary files.
An unindexed single-shard export can replace its matching shard by atomic rename.
Local routed methods require one expert-ID row per token, including empty batches.
Each row has `experts_per_token` IDs and one weight per ID.
They zero padded inputs, IDs, and weights before the native expert lookup.
vLLM supplies the row mask. Active rows retain their router IDs.
The image job prints its job description; `--submit` submits through `tools/_suite_flux.py`.
The job requests central processors only. This change starts no image build.
Cells use kernel build and module kind for portable lookup.
The compatibility map preserves historical cell identifiers and image-only calls.
Legacy build names identify recorded toolchain scopes. They do not prove native binary equivalence.
By default, a supplied build selects the portable key. An image-only query requires the recorded image.
Cells qualified on a patched Qwen4 image must set `runtime.exact_image_only` to `true`
and `runtime.must_understand` to `["exact_image_only"]` in lane schema v12.
These cells require the recorded manifest for every lookup. A supplied build must also match.
Exact-image cells on different manifests can share a build within the same execution scope.
A portable cell in that scope reserves its build across all images.
Registry ports use decimal integers from 1 through 65535 without leading zeros.
Readers must refuse a runtime that marks a field they do not understand.
Existing defaults, pins, wire bytes, rungs, evidence and paired-rank checks remain unchanged.
No new device qualification or performance claim accompanies this change.
Both validators reject overlapping image-only and kernel-build scopes.
The image job invokes an owned rootless BuildKit container with the `docker` CLI.
The builder writes a Docker archive to the explicit shared output directory.
The producer mounts no host Docker socket. Flux admits the CPU job, and its payload removes the container it owns.
The source reader names its repository root. The directory-read ceiling remains unchanged.
The imported patches retain the GNU Affero General Public License version three and the historical license notice.
The Dockerfile copies both upstream license files into the image.
The contract history records this change as the assigned version 61. This request references issue 1036 and does not close it.

Re-stamped 2026-10-07 for shared window geometry in the offline planner (#1037), against base `19275e1e5`.
`tessera.residency_plan` computes rank-local peaks from concrete tensor shapes, data types, placements, and allocation lifetimes.
It includes explicit copies, padded shards, temporary buffers, and rank reserves.
Native dense and routed layouts use the `serving_parts` byte accountant with `backend="cuda"` by default.
The planner reads an optional `backend` from each native allocation's `storage` object.
The byte accountant accepts exact `'cuda'` or a supported RDNA platform token from `rdna_regdirect_launch.RDNA_REGDIRECT_PLATFORMS` (`'gfx1151'`, `'gfx1201'`), while CUDA-only fused-table helpers (`routed_window_unit_resident_bytes`, `routed_fused_table_bytes`, `routed_fused_unit_bytes`, `routed_window_part_resident_bytes`, `lut_stack_resident_bytes`, `fragment_geometry`) stay CUDA-only. The planner reports invalid values at the allocation's `storage.backend` field. RDNA allocations require `tile_rows == resident_pricing.RDNA_TILE_ROWS` (`64`), 16-aligned group-constant column rates in `1..8`, and `window_bits == NATIVE_WINDOW_BITS` (`14`), pricing exact Wave32 register-direct bytes (`resident_pricing.rdna_regdirect_stack_bytes` / `rdna_dense_resident_bytes` / `rdna_routed_stack_resident_bytes`, including the `rows * 4` FP32 `row_scale`/`scale_b` buffer for dense BF16/FP8, `0` retained static input scale tensor for RDNA NVFP4, and `4 * experts` `_expert_inverse` for routed BF16/FP8). For `residency_plan` `routed_window` allocations on RDNA, optional `projection_group` (`'down'` default, or `'gate_up'`) sets `P=1` or `P=2`, and `shape[-2]` is always the per-projection row count (`inter` for `gate_up`, not vLLM's stacked `2 * inter`). Dense one-term BF16/FP8 modules on RDNA whose column rates fail K=16 group eligibility fall back to `LANE_TRITON` at load and are priced by `serving_parts.dense_resident_bytes_resident_mode` under the `TILE_ROWS=512` window-GEMM layout so `priced(platform) == served(platform)` holds on both RDNA lanes.
A routed projection declares its native `table_dtype` and includes composed tables, run pairs and block descriptors.
The planner charges one table per expert and projection. That is an upper bound: the exporter and the runtime hold equal tables once (tessera#2560).
Raw grid, permutation and offset planes have no retained native charge.
Stack inverse maps and class counters use separate inventory allocations, once per stack.
The byte accountant reads scalar entry widths and needs no tensor runtime.
Native layouts and the compact loader use `window_geometry.TILE_ROWS` for row padding.
`resident_pricing.NATIVE_WINDOW_BITS` sets the 14-bit window for the planner and native dense and routed prices.
This width matches `routed_fused.WINDOW_BITS` and `kernel_roster.WINDOW_BITS_SUPPORTED`, which the roster reads from `window_gemv.cu`.
Native pricing rejects other widths for BF16, FP8 and NVFP4 dense units, routed units and fused tables.
The `torch_window` reference decoder accepts other widths.
`residency_plan` refuses `window_bits != NATIVE_WINDOW_BITS` on `<field>.window_bits` for `dense_window`, `routed_window`, and `dense_a4` before byte pricing, and uses `window_geometry.require_window_geometry` to refuse rates wider than the declared window.
The planner refuses a different declared row tile before byte pricing.
The planner reports named capacity refusals before load.
The planner adds no load hook. The shared geometry move preserves loader arithmetic, defaults, pins, and wire bytes.
The README states its input and output contracts.
The planner `dense_a4` storage kind declares `window_bits`, `tile_rows`, `arity`, `half` and per-column rates.
It rejects obsolete TCQ fields and uses the same window geometry owner as the loader.
The manifest refresh verifies the encoded WINDOW roles before it updates native resident bytes.
The T4 path requires span one and the LUT plane; the shared accountant retains native shape checks.
The source manifest and safetensors bytes remain unchanged. This metadata refresh does not attest serving.


Re-stamped 2026-11-14 for the merged public producer metadata boundary.
`tessera.metadata` owns the smoke record grammar, smoke status and attribution
rules, and lane requirement decisions. `METADATA_API_VERSION` is
`tessera.producer-metadata.v1`. The module imports only the standard library
and the pure `tessera.structure` names. It imports no serving, encoder, kernel,
Torch or vLLM module. `serving.contract` and `serving.scheme` import these same
function objects; producer consumers can use them without importing serving.
`parse_smoke_record(record, *, control, where)` preserves null records and
returns independent record, row-list and row-dictionary objects. Refusals retain
the existing field paths and diagnostics. A null record leaves the smoke's
asserted status unchanged. The API marker identifies callables and grants no
serving admission. This extraction changes no runtime contract bytes, wire,
default, qualification, scope or gate decision. Consumer pins still require
an explicit reviewed producer commit and packaged contract digest.

Re-stamped 2026-10-16 for the additional pure producer route queries.
`metadata` owns the complete ordered route declarations used by `serving.scheme`,
plus the direct-consumer activation and resident-byte rules used by the runtime
adapter. `route_family_for_grid` returns the first declared family for a grid and
refuses an unknown grid by name. Serving retains its separate ambiguous-grid
refusal in `route_for_grid`; both queries read the same table. The route table,
family order, direct buffer sizes and activation contracts are unchanged.

`tessera.image_metadata` owns launcher declaration replay, its environment
field names and `RuntimeImageError`. Replay reads the supplied environment
without consulting Docker or a live pin. The live launcher and CLI in
`serving.runtime_image` import the same parser and exception class. The five
refusal reasons, their ordering and copied exception payload are unchanged.

Dense checkpoint naming also lives in `metadata`: `fused_module` returns an
owner and ordered source members, `role_name` names a source leaf, and
`glm_fused_groups` projects the ordered GLM leaf groups without exposing regexes.
The explicit-config and source-name fallback rules retain their existing order.
`serving.dense_ownership` retains output partition geometry and reads the same
public role-name owner; the exporter and construction census use the public
naming functions directly.

`tessera.projection.direct_consumer_weight` owns the encoded-unit decoder for
direct indexer and MLA weights. Importing the module loads only metadata; a
decode call imports Torch and the producer codecs, never serving. FP8 and BF16 decoding retain master's canonical FP32 products and final cache dtype. Runtime bundle decoding, cache construction and vLLM callbacks
remain in `serving.projection_routes`. The adapter reads its actual pure rules
from `metadata`; producer callers import the decoder and byte rules directly
from their public owners. No serving compatibility decoder is retained.

Re-stamped 2026-10-07 for dec-1007-074543-94b8 (D41 schema for the register-direct kernel); updated 2026-12-03 for #1906.
The v2 and v3 tables accept decoder kind `register_direct`, owned by `tessera.regdirect_routed`.
Its execution scope is `register_direct_fragment` and its word ring is `register`.
A cell states fragment-order units from `tessera.fragment_wire` at the 14-bit window (`tessera.fragment_rates.FRAGMENT_WINDOW`): 32 lanes, per-rate `history_lanes` derived from `tessera.fragment_rates.history_lanes` (12 for R2, 8 for R3 through R5, matching `unit_words`), and 32 R words per unit across `FRAGMENT_RATES` (`(2, 3, 4, 5)`). `tessera.fragment_rates` is the pure-Python leaf owner shared by `fragment_layout`, `fragment_wire`, and `rung_allowability`.
It states one rate or two adjacent rates, the k-step width, prefetch depth, superblock routes, K parts and compiler resources.
The decoder is routed only.
A table scope may give a shape its own rung step in `grid_steps_q256`, as a multiple of the table step.
k-step rungs step 2 q256 at K=4096 and 16 q256 per TP2 rank of a K=1024 down projection.
A rung owes exactly the cells whose shape grid it lies on. Version one tables cannot carry per-shape grids.
An unscoped `admit_rung` waits at a rung where a declared shape has no measurement (`declared_shape_not_measured_at_rung`).
A dominance proof needs a measured higher-rung counterpart for every lower cell; otherwise the table is refused.
The published schema files `docs/schema/allowable-rung-table.v2.schema.json` and `.v3` track the Python schemas, descriptions aside.
A build with `metadata.serving_qualified` false admits nothing: `admit_rung` returns `wait`, reason `kernel_not_serving_qualified`.
The allocator may not use such a table until the kernel passes G3 v2 and an end-to-end serve. PACT may read it only as a labelled speed scenario.
Timing publication (`rung_speed`, and the `timing` of each `publication_scope` rate) reports `menu_admitted` for a measured cell.
That flag derives from the same canonical scoped admission the sibling `admission` and `qualified_menu` use, for the same rung, cell and build, including the `kernel_not_serving_qualified` refusal.
It is not policy-menu membership, and a measured timing may be published while `admission` waits (for example a foreign build).
It is not numerical, native or serving qualification; those `*_qualification_inherited` flags stay false.
Derived (inherited) timing, and tables without v3 scoped semantics, publish `menu_admitted` false.
Held, failed, unsupported and pending results keep their refusal status and carry no `menu_admitted` key.

## Opt-in Rust wire engine (tessera-wire-rs, #2255)

`rust/crates/tessera-wire-rs` is a standalone crate (empty `[workspace]`, committed `Cargo.lock`, no dependencies).
It builds a cdylib with a C ABI. `tessera._wire_rs` loads it with `ctypes`. The Python modules stay the default, the
fallback and the differential oracle (`tests/test_wire_rs_parity.py`). No wire byte, plane layout or digest changes,
and no public API changes.

**Opt-in is a call, not an import.** `tessera.serving` reaches `scale_codec`, and nothing that serving reaches may
load a library its runtime contract does not declare (`tests/test_serving_native_extensions.py`). So `scale_codec`
does not import `_wire_rs`. It holds a hook, `register_census_engine`, which is `None` by default. A caller opts in
with `tessera._wire_rs.enable()`. That call reads the configuration, loads and verifies the library, and registers
the engine. It returns `False` when no library is configured. Without that call, the environment variables below have
no effect.

The engine serves one path: the class of all 65,536 S6b words behind `scale_codec.classification_census` and
`legal_set_digest`. In the same-core A/B of Flux job `f65F5SrvgVu` (`19580a821`, library `b04d36a5`), the census took
1.08-1.51 s in Python and 3.6-3.7 ms native, and `legal_set_digest` 1.04-1.17 s and 0.44-0.54 ms. Today only tests
call those two functions.
Everything else in `container`, `canonical`, `scale_codec`, `trellis` and `layout` stays in Python, because nothing
native beat the best Python on the CI executor (`docs/measurements/2026-12-03-tessera-wire-rs-benchmark.md`):
- Every SHA-256 path: `container.parse`, `serialize` and `verify_plane_region`, `canonical.digest`, and the plane
  hashes in `layout.build_planes`. `hashlib` (OpenSSL) hashes faster than `ring` and `sha2` on the executor, which has
  no SHA extensions, so there is no native batch verifier. Hosts with SHA extensions and aarch64 were not measured.
- `canonical.encode_uint`/`decode_uint`, `trellis.body_bits` and `replayable_codes`: one call costs less than, or
  about the same as, the `ctypes` call floor.
- The BODY plane's bit count. `trellis.body_bits_total` sums `body_bits` over a rate schedule in closed form
  (`body_bits` is affine in the rate). It takes the closed form only for a `tuple` or `list` whose elements and extents
  are exactly `int`, and the per-column sum for anything else. On a 16,384-column schedule it took 0.71-0.77 ms,
  against 3.1-4.9 ms for the per-column sum and 1.02-1.04 ms for the native sum this branch measured and removed. The
  layout uses it.

**Selection.** `TESSERA_WIRE_ENGINE` is `auto` (default), `python` or `rust`. `TESSERA_WIRE_RS_LIB` is the absolute
path of the library, and `TESSERA_WIRE_RS_SHA256` is its pinned digest. `enable()` and each engine call read the
configuration before they examine any input. A configuration fault raises `_wire_rs.WireEngineError`: an unknown
mode, `rust` without a library, a library without a well-formed pin, a pin without a library, a path that is not a
normalized absolute path (relative, a leading `//`, an empty, `.` or `..` component), a symlink at any component, a
non-regular file, a digest mismatch, bytes that do not load, a wrong ABI, a missing symbol, or a configuration that
changed after the first call in the process. The loader opens the path one component at a time with `O_NOFOLLOW`,
reads the file once through that descriptor, hashes it, and `dlopen`s a copy of the verified bytes from a `memfd`
sealed with `F_SEAL_SEAL`, `F_SEAL_SHRINK`, `F_SEAL_GROW` and `F_SEAL_WRITE`. The process keeps that `memfd` open, so
glibc cannot match a later `dlopen` of a reused `/proc/self/fd/N` name to it. A lock serializes the first load. `WireEngineError` is not a
`TesseraError`, so a loader that catches domain refusals cannot absorb it.

**Parity contract.** For a clip exponent outside the engine's exact domain (not an exact `int`, or outside `int32`),
the bridge returns `None` and the Python reference runs and raises with its own message. Every engine status but OK
(bad argument, caught panic) raises `WireEngineError`. The `extern "C"` function runs inside `catch_unwind`. Before it
writes, it checks that the pointer is not null and is aligned, and that the extent is at most `isize::MAX` bytes and
does not wrap the address space. All of this arithmetic is checked, not saturating. The parity tests run in every pytest session. They count what the engine served: 0 when no
library is set, and every in-domain call when one is.

## Standalone Rust alphabet engine (tessera-alphabet-rs, #2238)

`rust/crates/tessera-alphabet-rs` is a standalone crate (empty `[workspace]`, committed `Cargo.lock`, `sha2` the
only dependency). It builds a cdylib with a C ABI. The reference stays in `alphabet.py`. It is the default, the
fallback and the differential oracle.

**Opt-in registration contract.** `alphabet` holds a process-wide engine slot, `_ENGINE`, which is `None` by
default. Only `alphabet.set_alphabet_engine(engine)` sets it, and the function returns the engine it replaces.
`alphabet.use_alphabet_engine(engine)` overrides the slot for one `with` body. A `ContextVar` holds the override, so
each thread and each asyncio task sees only its own, and the reset token restores exactly what the body replaced.
Both functions refuse, with `TypeError`, an object that is not `None` and does not answer every name in
`alphabet.ENGINE_METHODS`. Each dispatch reads the active engine once. `alphabet` never
imports `tessera._alphabet_rs`, and no other package module imports it either. The loader imports `alphabet`, so the
dependency points down. `tessera.serving` reaches `alphabet` and the whole producer side, but it cannot reach the
loader. A serving process therefore never maps the library, and `runtime_contract.json` does not change
(`tests/test_serving_native_extensions.py` checks this). A producer, a benchmark or a test opts in explicitly:
`_alphabet_rs.enable()` installs the engine process-wide, `use_alphabet_rs()` scopes it to a `with` body through
`use_alphabet_engine`, and `load()` returns it without installing it. The library is named by `TESSERA_ALPHABET_RS`, and its SHA-256 by
`TESSERA_ALPHABET_RS_SHA256`. Both can also be passed as arguments.

**Load contract (fail closed, by field).** The path and the pin are both required, and they are validated before
any file is opened:
- the pin must be 64 lowercase hex digits;
- both must be `str`;
- the path must be absolute, with no leading `//`, no surrounding whitespace and no NUL byte;
- the path must have no empty, `.` or `..` component.

The loader opens every directory of the path with `O_DIRECTORY | O_NOFOLLOW`, and the leaf with
`O_NOFOLLOW | O_NONBLOCK`. A symlink anywhere on the path is refused, and so is a FIFO at the leaf. The leaf must be
a regular file (`S_ISREG`). Each descriptor is closed by its own `finally`, so an exception at any point,
`KeyboardInterrupt` included, leaves none open. The loader reads and hashes the leaf once from that descriptor, and
the digest must equal the pin. It writes those bytes to a `memfd` and seals it (`F_SEAL_SEAL`, `F_SEAL_SHRINK`,
`F_SEAL_GROW`, `F_SEAL_WRITE`), then `dlopen`s `/proc/self/fd/<memfd>`. No file is written, so a `noexec` temp
directory does not matter, and after the seal the checked bytes cannot be changed. The memfd is closed on any
exception before the load returns. Otherwise the engine keeps it, in a cache that holds one engine per digest and
never removes one. A lock guards the load. The loader refuses a library whose ABI version
differs. It also refuses an interpreter whose `sum()` is not compensated (CPython older than 3.12).
`tests/test_alphabet_rs_loader.py` covers each refusal without a built library.

**FFI contract.** Every entry point checks every buffer before it makes a slice:
- the pointer is not null and is aligned (`align_offset`);
- the byte length is computed with a checked multiplication and stays at or below `isize::MAX`;
- the end address is computed with a checked addition;
- every output is disjoint from every input and from every other output.

Outputs are written through `&mut [MaybeUninit<T>]`, so caller storage that is not initialized is never read or
referenced as `T`. On the Python side, every integer argument must be an exact `int` that fits its C type
(`size_t`, or `uint32_t` for the depth). Any other value, including a `bool`, is declined before ctypes can wrap
it, and the reference runs. A buffer that fails a check returns `REFUSED`, and a panic returns `PANICKED`. No panic
unwinds into Python.

The engine owns the CPU-bound Stage-C work. That work was more than 90% of a forest build in the profile.
- `GAUSSIAN_SOURCE` (the erf bisection) and `GROUP_SCALED_SOURCE`.
- `_lloyd_levels`, and through it `lloyd_max_grid`.
- The scalar `build_forest` body below the cap: the contiguous and mass-balanced candidates, the Lloyd routing of
  `_partition_cost`, `_order_block` and the `_emitted_cost` choice.
- `_build_forest_kd` for k-tuple grids.
- The SHA-256 payload of `grid_digest`.

Python keeps these items:
- the grid objects and their validation, `value_order`, `tuple_grid` and the registry;
- the `require_*` refusals and the registered-digest cache;
- the tree-partition forest;
- `AnchorForest` validation, `reachable`, `decode`, `alphabet_plane` and `descendant_plane`.

The kept items are not on the hot path. On E4M3, `descendant_plane()` takes 17 µs per call and `AnchorForest`
validation takes 52 µs. With the engine, the 17 forest builds of the benchmark take 1.0 s together. A ctypes
round trip that marshals the codes in and out takes 3.6 µs. The plane refusals stay in their Python homes
(AGENTS.md rule 4) in every case. No wire byte, plane layout or digest changes.

**Parity contract.** The engine returns the reference's bits, or it refuses and the reference runs. It reproduces the
compensated `sum()` of CPython 3.12 and later and `float_pow`'s special cases. It calls `erf`, `exp` and `pow` from the
libm of the same process, and the exponent of `pow` is opaque to LLVM. It uses Python's first-extremum `min`/`max`,
stable `<`-only sorts and `bisect_right`. It refuses an element that is not an exact `float`, a non-finite value, and
any `x ** 2` that CPython could raise on (overflow or underflow). An opt-in that cannot load the pinned library
raises. It never falls back silently.

**Evidence.** `tests/test_alphabet_rs_parity.py` runs each case with the engine and with the reference, and compares
type and bit pattern. It also asserts that the engine accepted every call. The cases are: every rung of every
registered grid that has a forest body, the call shape of `linear_encoding`, 40 random seeds, k-tuple grids of
arity 2 (both partitions) and 3, Lloyd fits, both sources, every registered digest and refused inputs. Without the
library the file skips with that reason, so BuildBuddy proves only the fallback and the loader refusals. The engine population runs on Flux.
Crate mutants (plain sum, left bisect, last-minimum ties, last-maximum axis, big-endian digest) fail the file.
`pow(x, 2.0)` against `x * x`, and stable `<` against `total_cmp` sorting, show no difference on these inputs. The
Python reference makes these choices, so the engine keeps them. Measured before and after:
`docs/measurements/2026-12-02-tessera-alphabet-rs-benchmark.md`. Open items: nothing ships the cdylib yet. To make
the engine available, a build or packaging step must provide the library and its pin, and a producer must opt in.

## Experimental multi-term NVFP4 projection

`tessera.multi_term_nvfp4` packs one to four activation terms into a Blackwell 16-row MMA tile.
The fused quantizer reads each active BF16 row once. Each term encodes the FP32 residual with E2M1 nibbles and one UE4M3 scale per 16 values.
Each term and row has its own FP32 quantization multiplier.
The activation storage per row is `T * (K/2 + K/16 + 4)` bytes.
At K = 1024, 1792, 2048 and 4096, full-width CTAs (`512/896/1024` lanes, 8 lanes per 16-element group, 32-bit `bfloat162` loads when 4-byte aligned) handle small batches (`rows <= 32`) in `quantize_pairs`. For larger batches (`rows > 32`), non-SwiGLU 16-byte-aligned inputs dispatch to `quantize_vec8` (`K/8` lanes, `uint4` loads, `uint32_t` packed stores, and lane-pair 4-division E2M1 decode LUT sharing across the 2 lanes per 16-element group), while unaligned non-SwiGLU inputs and larger-batch fused-SwiGLU fallback rows use high-occupancy `quantize_pairs` (`224/256` lanes). Other widths use a shared FP32 residual row.

Two terms fit eight routes per expert. Three and four terms fit four routes.
Larger static buckets in `nvfp4_multi_term_gemm` use term zero. The kernel accepts dense weights and equal-sized expert buckets with row-major scale bytes.
`nvfp4_multi_term_routed_moe` adds a zero-sync, CUDA-graph-capturable GPU-routed MoE path (`build_group_worklist`, expert-sorted intermediate activations, single-stream `routed_proj` for decode, `routed_proj_grouped_bk256` / `routed_proj_grouped` for prefill, in-register or quantizer-fused SwiGLU, and deterministic FP32 slot-order `reduce_topk` / `reduce_topk_inv_vec8`) that executes all `T` terms on every active route for `1 <= M <= 65535`, with a direct `M=1` specialization that skips the worklist launch.
Static host dispatch (zero device-to-host sync) selects `routed_proj_grouped_bk256` when `!fast_m1`, `T <= 2`, `K % 256 == 0`, `N % 256 == 0`, all four weight planes are 16-byte aligned, `T * M * top_k <= INT_MAX`, and `2 * M * top_k >= experts * capacity(T)` (i.e., `M >= 32` for `T=2` and `M >= 64` for `T=1` on LFM `E=32, k=4`): each 8-warp CTA owns a `BN=64` output tile (`MW=4, NW=2, NPW=4`) and up to `12` chunks (`96` `T=2` routes or `192` `T=1` routes) in a single-pass `BK=256` pipeline (`38,400` B SMEM, `2` CTAs/SM, `0` spills on GB10) that overlaps `ld.global.cs.L2::256B` weight streaming into registers with `4x` `ldmatrix.x4` `OMMA.SF.16864` steps while staging L2-resident `A` via 1-stage `cp.async.ca`; `w13` loads matching `HALF_BN=32` gate and up rows, applies bit-exact `silu_mul_bf16_exact` in registers, and writes `[R, N]` BF16 (halving intermediate traffic), while `w2` writes contiguous expert-sorted `route_out[pos]` consumed by `uint4`-vectorized `reduce_topk_inv_vec8` via `inv_routes`. Narrower 128-multiple or 4-byte-scale-aligned shapes with `K % 128 == 0`, `N % 128 == 0`, 16-byte-aligned weight code planes, and `2 * M * top_k > experts * capacity(T)` fall back to Wave 5's `BK=128` 2-stage `routed_proj_grouped` (`39,936` B SMEM, `2` CTAs/SM).
An optional `[M]` CUDA `is_padding` mask keeps active (`False`) rows fail-closed on nonfinite inputs while skipping and zeroing padded (`True`) capture/replay rows (addressing the uninitialized `causal_conv1d_fn` `NULL_BLOCK_ID=0` capture buffer in [issue 1950](https://github.com/RobTand/tessera/issues/1950)), and an optional `int64[4]` CUDA `call_counter` atomically attests `[active_calls, active_tokens, active_token_terms, all_padded_calls]` inside both eager and full CUDA graph replays.
The MMA accumulates each term in FP32. `nvfp4_multi_term_gemm` and `T >= 3` routed projections apply global scales and sum terms in FP64 before rounding to BF16; `T <= 2` routed projections use mathematically bounded FP32-fast / FP64-boundary-fallback epilogues (`epilogue_t1_exact`, `epilogue_t2_exact` on decode/`BK=128`, and directed-rounding interval `epilogue_t2_interval` on `BK=256` prefill) that stay bit-for-bit identical to direct FP64 rounding while avoiding SM121's 1/64 FP64 throughput ceiling.
`nvfp4_multi_term_gemm` leaves activation and clipping to the caller; `nvfp4_multi_term_routed_moe` supports `"silu"` and refuses unsupported activations by name.
The JIT targets sm_120a or sm_121a according to the input device.

The reference rounds FP64 directly to BF16.
If a CPU or GPU FP64 reduction leaves a residue at exact cancellation, the comparison checks the integer packed dot and rational global scales.
The [Wave 1 measurement](measurements/2026-12-01-nvfp4-multi-term-reevaluation.md) covers the original implementation. The [Wave 2 GB10 measurement](measurements/2026-12-01-nvfp4-multi-term-wave2-gb10.md) compares both kernels on the same shapes and adds an eight-expert captured-token test. The [Wave 3 GB10 measurement](measurements/2026-12-01-nvfp4-multi-term-wave3-gb10.md) reports same-host timings for packed FP4 conversion and bulk L2 prefetch. The [Wave 4 GB10 measurement](measurements/2026-12-02-nvfp4-wave4-routed-vllm-gb10.md) records the root cause and fix for [issue 1950](https://github.com/RobTand/tessera/issues/1950), unified single-stream `routed_proj` microbenchmarks, and matched eager and CUDA-graph live vLLM HTTP quality, throughput, energy, and GPU counter attestation on `LFM2.5-8B-A1B`. The [Wave 5 GB10 measurement](measurements/2026-12-02-nvfp4-wave5-prefill-reuse-gb10.md) reports same-ID single-layer prefill microbenchmarks (`3.22×` at `M=512, T=2`), `ptxas`/SASS, dispatch, epilogue mutation, and strict-CUDA receipts, and matched Graph and Eager live vLLM HTTP serving (`128+128` and uncached `512+128`) with GPU counter attestation and live side-by-side Wave 5 vs Wave 4 bitwise MoE parity (`0/17,314` mismatched forwards). The [Wave 6 GB10 measurement](measurements/2026-12-02-nvfp4-wave6-prefill-gb10.md) reports Phase 1 ablations, same-host single-layer prefill microbenchmarks (`1,072.5 µs` realistic / `1,114.2 µs` synth at `M=512, T=2`; `1,005.4 µs` at `M=512, T=1`, beating Stock `1,041.5 µs`), `ptxas`/SASS zero-spill audit (`66` kernels), Rule 8 pre-fix and `epilogue_t2_interval` mutation receipts, and matched same-host (`sparklina`) Graph and Eager live vLLM HTTP serving (`128+128` and uncached `512+128`), KL, Wave 6 vs Wave 5 parity, and GPU counter attestation.

Wave 6 remains the GB10 serving kernel. At 512 captured rows, only layers 21 and 22 beat both Wave 6 controls by more than their maximum gap at both term counts and scales.
The ten repeated slowdowns were smaller than the 3.74 µs p90 control gap.
For 128+128 at one and four requests, candidate TTFT exceeded the slower Wave 6 serve by 0.34 and 2.09 ms.
The Wave 6 serves differed by 1.11 and 3.03 ms, respectively. One batch per cell cannot resolve a serving regression at that scale.
The earlier Wave 6 serve beat the candidate on tokens per joule in all four batches. The cause of the served decode output differences remains unknown. [Wave 7 measurements and verification](measurements/2026-12-02-nvfp4-wave7-prefill-gb10.md#measurements-after-the-driver-update)

Dense WINDOW NVFP4 loads its native libraries during weight preparation.
Each dense layer exposes one functional Torch operator for its activation contract.
The operator quantizes the input once and writes each role into its output columns.
Its fake implementation preserves the symbolic token count during compilation.

Routed WINDOW NVFP4 T2 uses the runtime mask only when `VLLM_MOE_SKIP_PADDING` is enabled and expert rows retain local token order.
The mask must contain one contiguous boolean entry per input row on the input device.
Padded rows still execute on expert 0 with zero activations and zero routing weights. Active rows retain the native finiteness check.

### Stock-layout NVFP4 routed serving

The general vLLM plugin installs the T2 adapter on the inspected IMG-N weight converter.
At load it checks the stock method, runner, device, parallel sizes, activation and weight layout.
The adapter accepts single-device BF16 SiLU experts on SM121 with shared gate/up global scales.
It retains the original packed parameters and views the linear scales as bytes.
It calculates both weight multipliers and binds the native library before graph capture.
Ineligible layers use the original stock converter with their original parameters.

The routed operator is `tessera::stock_nvfp4_routed_moe_t2`.
Its decoder is `stock_nvfp4_multi_term_t2`. It uses two `e2m1_group16_ue4m3_dynamic_t2` terms.
Stock NVFP4 T2 uses the same validated runtime mask as WINDOW T2 when `VLLM_MOE_SKIP_PADDING` is enabled.
The forward uses the router's weights and indices on the current stream.
The stock NVFP4 T2 adapter and all native `tessera_activation_v1` two-term routes share the `ShortConv.forward_cuda` guard.
Tied-vocabulary projections also install it for `e4m3_per_row_unfloored` and `e4m3_per_row_unfloored_t2`.
CUDA IMG-N and the pinned gfx1201 ROCm serve image contain the same inspected `short_conv.py` (SHA-256 `228494efab185ee17374f762874f4c8b9a26aac9decfa8c906ce38446e0de51a`).
During profiling, the guard copies returned states into the caller's output. During serving, ShortConv writes that output directly.

An observer can enable per-layer counters before capture. The reducer reports calls and token counts.
The two projection kernels report `[w13_hi, w13_lo, w2_hi, w2_lo]` for active logical routes.
One output tile counts each active logical route. Its low counter tests the consuming kernel's low-term predicate (`act1 >= 0`).
The stock T2 serve retains the device assertion on nonfinite active rows in `multi_term_nvfp4.cu`.
The uninstrumented kernels omit the votes and atomic additions.
The [GB10 promotion receipt](measurements/2026-12-02-stock-nvfp4-t2-promotion.md) records each layer's counts during eager execution and full graph replay.

## Register-direct routed FP8 kernel

`tessera.regdirect_routed` owns the register-direct routed T-8 kernel (`serving/csrc/regdirect_routed.cu`).
`tessera.fragment_layout` packs decoded tensor codes. `tessera.fragment_wire` unpacks disk BODY planes before calling the same packer.
Each warp decodes its own MMA A fragment from the fragment wire and never stages decoded weights in shared memory.
The E4M3 kernel uses a 14-bit window and row scales. It supports R2 through R5 and any two-rate k-step mix. `tessera.fragment_rates` owns `FRAGMENT_RATES`, `FRAGMENT_WINDOW` and `history_lanes`. R2 uses 12 history lanes. R3 through R5 use eight.
The resident FP8 routed loader selects this kernel when the checkpoint declares
`e4m3_per_row_unfloored_t2` on NVIDIA SM121 at TP1. Legacy FP8 and BF16 use their LUT adapters.
The loader validates the fragment geometry and refuses shared-add folding.
Its dispatch receipt records the activation ID, `num_terms=2`, the symbol `tessera::routed_regdirect_classes` and the decoder `native_routed_regdirect_e4m3_t2`.
Contract v76 publishes the fragment and quantizer libraries. The existing E4M3 MMA library supplies token sum.
Qualification requires G3 v2 and a matched served comparison.
`tessera.regdirect_binding.build_layer` reads the class build's full storage-ordered bundles.
It returns `parameters["regdirect"]`, one tuple of tensors per mode in `PAYLOAD_FIELDS` order, and a tensor-free `RegDirectClassKernel`.
The layer owns the read-only fragment planes and the zero page. Each split-K class launch allocates private partials and counters on its stream.
CUDA graph capture retains those allocations for replay. The last CTA resets its counter after all threads finish reading the partials.
The binding plugs into `routed_class_dispatch` unchanged and does not use the claim counter.
With `two_term_act=True`, the binding quantizes each BF16 row and its FP32 residual to E4M3.
For eligible NVIDIA CUDA inputs, `tessera_two_term_fp8_quant` writes both terms, their scales, and the zero padding row in one launch.
The binding makes strided views contiguous when needed. The packed quantizer reads the sign of a lazy negative view.
The binding refuses CPU, HIP and empty inputs.
Each term uses an unfloored FP32 scale (`max(|row|) / 448`). The binding requires BF16 input to produce both terms.
In decode and prefill, each eight-column MMA tile holds four routes. Columns 0 through 3 read high codes. Columns 4 through 7 read their partners' low codes.
T2 selects geometry in `regdirect_routed.geometry(..., two_term_act=True)`.
Shape-less `route_tiles` serves single-term activations only.
Up to `4 * experts` routes select decode (`rt=1`), where `k_parts` sets the K split.
With one expert and 5 through 32 routes, the item count is exact for both widths.
RT1 must use fewer source bytes than RT8 for every supported single rate and every two-segment rate profile.
The score multiplies CTA rounds by the largest K part's wire, activation, and split-K scratch traffic. A tie keeps RT8.
With multiple experts, geometry cannot observe route skew. Above `4 * experts` and through `32 * experts`, it keeps RT8.
Above `32 * experts`, a byte model chooses `rt=8` or `rt=16` (`parts=1`).
It counts `rd_prefill` wire and staging bytes per task times rounds, using balanced items, `blocks_per_sm`, and assumed uniform rate R4.
It models one single-class launch per layer. The sweep tested only uniform R4 and an R3/R4 mix above `32 * experts`.
A cell counts only when the pick is one of the two measured widths and the metric has a strict winner.
The prefill rule kept RT8 for all dense inputs with 5 through 32 routes on the isolated GB10 sweep. [PR 2306](https://github.com/RobTand/tessera/pull/2306)
That change raised latency wins from 404/573 to 480/573 and tok/J wins from 477/576 to 541/576. [Prefill receipt](measurements/2026-12-03-regdirect-routed-t2-prefill-dispatch-gb10.md)

The table compares the prefill rule with the dense rule on the same cells.
The dense rule wins 520/573 latency comparisons and 515/576 tok/J comparisons.

| Regime (3-way in-pair) | Prefill rule latency | Dense rule latency | Prefill rule tok/J | Dense rule tok/J |
|---|---:|---:|---:|---:|
| Decode `RT1/RT8` (warm / cold) | 69/102 · 57/100 | 89/102 · 77/100 | 86/102 · 95/102 | 80/102 · 75/102 |
| Prefill `RT8/RT16` balanced (warm / cold) | 171/176 · 171/175 | 171/176 · 171/175 | 174/176 · 169/176 | 174/176 · 169/176 |
| Prefill `RT8/RT16` Zipf skew (warm / cold) | 6/10 · 6/10 | 6/10 · 6/10 | 9/10 · 8/10 | 9/10 · 8/10 |

The prefill study selected R4 from five options on the same cells, so its totals are in-sample.
The table below shows the effect of the assumed rate on the prefill study totals.
The per-cell calculation uses the measured R3/R4 mix on 244 cells and R4 on 12 cells.

| Assumed rate | Latency | tok/J |
|---|---:|---:|
| R2 | 460/573 | 511/576 |
| R3 | 468/573 | 519/576 |
| R4 (shipped) | 480/573 | 541/576 |
| R5 | 476/573 | 539/576 |
| Real rate per cell | 480/573 | 533/576 |

The dense decode sweep measures isolated projection latency and checks outputs against an independent FP64 reference.
The sweep did not measure served KL or end-to-end serving throughput.
See the [dense GB10 measurement](measurements/2026-12-03-regdirect-t2-dense-latency-dispatch-gb10.md) for power, accuracy, and route-skew controls.
Route prefixes count logical routes. Only split-K decode uses scratch, with eight physical columns per projection.
The last CTA sums each term in part order before the lanes exchange partner dots.
The epilogue rounds the high product to FP32 and combines the low product with an FP32 FMA before weight scaling.
A finite zero contribution from the low term preserves the sign of the high product.
Both activation modes use the same resident weight planes. Each T2 projection quantizes its own input, including the BF16 SwiGLU result before down.
The native launch refuses lazy negative views of borrowed tensors. [GB10 measurements](measurements/2026-12-02-regdirect-routed-zero-fallback-t2-gb10.md)
Each expert must spend exactly its class rung. Export and loader admission require integer rates for the encoder's Bresenham schedule.
They name the group and q256 when a fractional rung would split a fragment k-step.
`kernel_window_gemv.unpack_tile_words` is the inverse of the tile-order repack that the bundles hold.
The opaque operation `tessera::routed_regdirect_classes` takes nine planes per mode and accepts the two original scratch lists for call compatibility.
Input weighting requires one route per token. The SwiGLU clamp preserves NaNs in both BF16-rounded projections.
The native launch checks tensor devices, buffer sizes, strides, alignment, and writable overlap before submitting work. Hot `forward()` performs zero host synchronization and zero device-to-host copies in eager or CUDA-graph mode (addressing [issue 2044](https://github.com/RobTand/tessera/issues/2044)). GB10 eager, R2–R5 sweep, and `ptxas` receipts live in `docs/measurements/2026-12-02-regdirect-routed-r2-r5-no-eager-sync.md`. Python `validate_planes` is the single host validator for CPU and CUDA payloads, sharing `validate_rate_offsets` and `validate_kperm` with `tessera.sm86_regdirect.prepare`. It checks plane dtypes, shapes, contiguity, devices, packed rates, exact prefix-sum offsets, wire/history lengths, and `kperm` column-group permutations ([issue 2090](https://github.com/RobTand/tessera/issues/2090)), raising `GrammarError` uniformly. It refuses CUDA graph capture with `GrammarError` before copying any tensor to host. `FragmentStack.__post_init__` and `regdirect_op.bind` call `validate_planes` unconditionally once per payload. Direct native `forward()` callers must call `validate_planes()` themselves because `forward()` does not validate rates, offsets, or `kperm` on the host. Device kernels dispatch over `R in {2, 3, 4, 5}` and check rates, `ksa`, `expert_word0`, and `expert_hist0` once per expert transition. With post-loop `CUDA_KERNEL_ASSERT` guards, all 24 SM121 kernels compiled with 0 stack bytes, 0 spill stores and 0 spill loads. Their SASS contained zero `LDL` and `STL` instructions. [GB10 compiler audit](measurements/2026-12-02-regdirect-routed-zero-fallback-t2-gb10.md#decode-only-split-k) · [Issue #1907](https://github.com/RobTand/tessera/issues/1907). Device assertions catch out-of-bounds reads only; in-bounds wrong offsets execute. Device kernels omit a `kperm` check because checking `kperm` in `load_expert` spills registers on `sm_121` ([ptxas receipt](measurements/2026-12-02-regdirect-routed-kperm-ptxas.md)).
Only the first route superblock of an active expert writes its decoded weight dump.
The adapter retains both fragment payloads and their stream resources. `moe_route.py` owns the int32 inverse expert map.
Each payload owns packed words, incoming history, int16 column-group permutations, byte tables, FP32 weight scales and a 4096-byte zero page.
Each expert adds two int64 offsets and one int32 rate per payload.
The two projection weights share one gate/up fragment stream. The exporter prices those allocations once.
The loader releases the construction bundles after binding. Both term counts use the same fragment representation.

## Standalone Ampere register-direct

`tessera.sm86_regdirect.prepare` owns eight fragment-stack planes.
They hold wire words, expert word offsets, boundary history, expert history offsets,
packed rates, column permutations, E4M3 lookup tables and FP32 row scales.
Preparation checks the mode, both rates, the rate boundary, offsets, permutations, dtypes, shapes, alignment and contiguity.
Each expert can use any two fragment rates from R2 through R5 in either order.
Each R2 slot stores 12 history lanes. R3, R4 and R5 store eight lanes per slot.

Let E count experts, P projections, N output rows and G column groups per expert.
Each slot at rate `r` contributes `r * (256 * ceil(N/128) + history_lanes(r))` words.
Let W sum these words across all slots and experts.
The eight allocations occupy `4*W + 20*E + 2*E*G + 16384*E*P + 4*E*P*N` bytes.
`resident_bytes` sums their actual tensor sizes. The byte audit compares this sum with the price for each fragment rate and both projection groups.

`forward` accepts NVIDIA sm_80+ and has live validation on sm_86.
It uses FP16 Tensor Core MMA with FP16 or E4M3 activations. Each block owns
128 output rows. Single-term route tiles cover 8, 16 or 32 positions at RT = 1, 2 or 4.
Dense FP16 down can use 64 positions at RT = 8 without a K split. It does
so when the smaller tiles need multiple waves and the larger tiles fill at
least one CTA per SM in one resident wave. Each lane stages its own FP16
fragments and the CTA writes its output directly.
The planner uses the SM count, kernel occupancy and route-item count to choose K parts.
CUDA expert IDs build stable sorted routes and both tile tables on the current stream.
The CUDA planner supports up to 512 experts and checks each ID before indexing the histogram.
An out-of-range ID stops the kernel with a trap, so the CUDA context fails closed.
Python refuses `expert_ids` on another device or without alignment to its dtype, by field name.
Tile buffers have fixed sizes for each input shape. Each graph replay updates their device counts.
The projection reads those counts and applies the `geometry` K-split rule without a host copy.
It is the host-route kernel template with a device plan. Its launch bound asks for one resident block, the weakest bound.
Without that bound, ptxas capped three device-plan specializations at 64 or 128 registers and spilled.
Host routes keep their bound and code. Both use the compiled occupancy, with no fixed block count.
Dense RT = 4 gate/up widens single-term E4M3 input once into an FP16 scratch tensor.
The widening kernel also clears the split arrival counters.
The epilogue still applies the FP32 activation scale.
Other E4M3 prefill kernels widen each tile in shared memory. FP16 uses a shared tile at RT = 2 and vector loads at RT = 4.
Preparation selects the R3/R4 kernel when all active slots use those rates.
Dense split RT = 4 gate/up uses one block per output tile and K part on this path.
The four-rate kernel also uses this split schedule for widened dense E4M3.
Dense split FP16 gate/up uses this schedule for every rate pair at RT = 1 and RT = 2.
The planner uses the full-K kernel capacity to choose the part count.
The four-rate kernel uses a widened table for RT = 4 FP16 down and paired E4M3 down.
When a CPU route table assigns one route per active expert, FP16 gate/up can stage its permuted input row with its lookup table.
Each worker then processes tiles from one expert. Rows that exceed the shared memory limit use direct loads.
At RT = 2, FP16 and down kernels prefetch one wire slot. Other kernels
prefetch two slots. Routed down blocks widen the lookup table into FP16 shared memory.
The other projections keep byte tables and select the finite fast path
after checking the bytes. Single-part blocks reuse their lookup table across
successive tiles of the same expert. The last block for a split tile sums
FP32 partials in part order. Batch size and device can change the part
count and the rounding of inexact sums. Callers can specify the part count.

E4M3 callers select `e4m3_per_row_unfloored_t2` by supplying both `x_lo` and `a_scale_lo`.
Every eight MMA columns hold four high terms and their four low terms.
An item covers up to 4, 8 or 16 routes at RT = 1, 2 or 4.
Dense and expert-sorted batches use both terms for every active route, including tails.
Routed eager calls build the paired route table on first use. If the paired tile width differs,
CUDA graph capture requires a prepared table. `routes(..., paired=True)` prepares it.
The native launch and capacity query refuse paired FP16 and require FP16 for `single_ks`.
Both terms read the same decoded weights. Split-K stores two FP32 planes per projection and reduces each in split order.
The epilogue multiplies the high dot by its row scale, then adds the scaled low dot with one FP32 FMA.
A finite zero low contribution preserves the sign of the scaled high dot.
The weight scale follows the sum. Gate/up rounds both projections to BF16 before its NaN-preserving SwiGLU clamp.
Down applies the sorted route weight before BF16 rounding and scatters to flat route order.
Single-term and two-term calls share one `Weights` object. [RTX 3080 two-term measurements](measurements/2026-12-02-sm86-regdirect-zero-fallback-t2.md)

The launcher resolves negative input views before passing storage pointers to CUDA.
The module runs as a standalone kernel. [RTX 3080 timing and occupancy](measurements/2026-12-02-sm86-regdirect-wave4-rtx3080.md#final-branch-measurements)

## Standalone RDNA register-direct W4A8

`tessera.rdna_fragment_wire` repacks disk BODY codes for `TESSERA_E4M3_K1` at load time.
It sorts original 16-column groups by rate within each expert. Rates range from 1 to 8 and window widths from 10 to 14.
Each projection stores 32R dwords per 64×16 tile. Lane `u + 16h` stores row `16b + u` and column `8h + j` in field `8b + j`.
Fields start at the low bit. Word q is at `32q + lane`.
Each wave starts from 16 `int16` column states. Four waves use 128 seed bytes per tile, group and projection, including tails.

`tessera.rdna_regdirect.resident_bytes` prices words, seeds, permutations, rate prefixes, expert offsets, physical tables and FP32 row scales.
For E experts, P projections, G groups, N rows and T = ceil(N/64), it charges
`128*T*P*(sum(R[e,g]) + E*G) + 4*E*(2*G+1) + 8*(E+1) + Et*Pt*2**L + 4*E*P*N` bytes.
Sum rates across experts and groups. Et and Pt count physical tables along each axis.
A layer can pass Et=0 when an earlier layer already counted its checkpoint-wide table.

The kernel uses the Wave32 primitives and JIT loader in §5.3.2.
On `gfx1201`, each lane loads eight E4M3FN activation bytes. WMMA takes FP8 operands.
On `gfx1151`, each lane loads the full 16-byte activation row. WMMA takes FP16 operands.
The workgroup widens the weight table to FP16 once. It adds a 512-byte activation table only when four blocks still fit in each 64 KiB CU (eight per WGP), so the extra 512 bytes never lower the smaller of the kernel's wave limit (`>= 8` blocks/WGP) and its per-CU WGP LDS limit.
One weight table permits this through L12, and two through L11. Wider tables use register conversion for activations.
At L14, forward requests 16,384 or 32,768 dynamic LDS bytes on `gfx1201` and 32,768 or 65,536 on `gfx1151`.
DUMP uses the original byte tables on both targets. The K loop has no workgroup barriers.
Adjacent blocks share the N tiles of one expert's M tile. Each block reads its table once, 16 bytes per thread per iteration.

Single-term down uses 16, 32, or 64 activation rows per tile. Single-term gate/up uses 16 or 32.
Paired down uses 8, 16, or 32 activation rows per tile. Paired gate/up uses 8 or 16.
Each wave decodes one weight fragment for all the activation rows in its tile.
For more than 16 routes, eager routing reads the largest expert count once when it constructs the route table.
Graph capture uses the average expert count to keep the launch width fixed across replays.
The projection and term count select the width from that table. The kernel skips empty WMMA subtiles.
It dispatches once per contiguous rate run. Each half-wave reads one 16-byte seed vector at a common address.
The lane's shift discards seed bits outside the window.
At R4, three 16-lane shifts build the histories for all eight columns. Within each R4 run, forward prefetches the next group's wire and activations.
A four-subtile `gfx1151` tile prefetches the first subtile and loads the other live subtiles at WMMA.
The one-subtile R4 kernel uses streaming wire loads on `gfx1201` and cached wire loads on `gfx1151`.

The kernels compile in WGP mode (no `-mcumode`) and use zero static LDS.
All three standalone RDNA register-direct kernels (W4A8, W4A16 and W4A4) use `rdna_regdirect_common.cuh` for Split-K planning and dispatch.
The header owns WGP occupancy (`blocks_per_wgp`), tile geometry (`tile_range`, `slice_block`, `work_range`, `m_tiles`), canonical per-layer Split-K partition sizing (`canonical_parts`, `valid_canonical_parts`, `carry_planes_for`, `carry_planes_folded`), and the shared balanced binary FP32 slice reducer (`tree_reduce_slices`).
It builds Split-K cost specs and selects a slice count with `make_split_cost_spec` and `choose_splits`.
The three kernels share `plan_splits` and `routed_live_splits`.
Their launchers share `reducer_vec_width` and `is_gfx1151`.
Because `hipOccupancyMaxActiveBlocksPerMultiprocessor` returns the per-WGP wave/register cap (`alu_blocks`) at zero dynamic LDS while dividing non-zero dynamic LDS by the 64 KiB per-block/per-CU limit (`sharedMemPerBlock`) rather than the WGP's 128 KiB LDS, the launcher queries HIP at zero dynamic LDS and applies `blocks_per_wgp(alu_blocks, cu_lds, dynamic_lds_bytes) = min(alu_blocks, 2 * floor(cu_lds / dynamic_lds_bytes))` (failing closed to zero on non-positive inputs); atomic-counter hardware residency probes confirm exact agreement on all probed power-of-two/`8704` B sizes (`gfx1151`: `1024/8704/16384/32768/65536` B -> `16/14/8/4/2` blocks/WGP; `gfx1201`: `1024/4096/8192/16384/32768/65536` B -> `16/16/16/8/4/2` blocks/WGP; intermediate smaller sizes are ALU-capped by inference, and `16896` B is conservative at `6` vs `7` blocks/WGP measured on both GPUs).
The launcher caches the resident block capacity for the device, kernel and allocation.
When no per-block carry scratch is needed (`carry_planes_for == 0`), W4A8 plans one 128-thread block per tile up to `UINT32_MAX / 128` (33,554,431) X blocks per slice, and above that tile count uses `min(max(items, workgroups), 33,554,431)` blocks when `items <= 33,554,431`.
When per-block binary-tree carry is active (`carry_planes_for > 0`), W4A8 keeps one block per tile while carry scratch fits inside the hardware LLC working-set budget (`default_llc_bytes(wgps) = 1.5 MiB / WGP`), capping larger grids to `clamp_grid_x(max(items, max(routed ? workgroups : workgroups / splits, llc_blocks)), 128)` so carry scratch stays bounded while preserving full WGP occupancy (including when routed live collapse drops `splits` to `1`).
When `items > 33,554,431`, planning sets `blocks = 0`, `run()` fails closed with the item count, and `launch()` returns `hipErrorInvalidConfiguration`.
W4A16 sets `cap = min(max(workgroups / splits, items), 33,554,431)` when `items <= 33,554,431`.
It plans one block per tile for dense grids with `tiles < 2 * cap` and `tiles <= 33,554,431` (capped to `max(cap, llc_blocks)` when `carry_planes_folded > 0` so dense carry scratch stays inside `default_llc_bytes`), and for routed or DUMP grids with `tiles < cap`.
Other W4A16 grids use `cap` blocks; for `items > 33,554,431`, planning sets `blocks = 0`, `run()` fails closed with the item count, and `launch()` returns `hipErrorInvalidConfiguration`.
On nonempty tiles, all three register-direct producer `launch()` entry points check `valid_producer_grid` and verify that `parts` matches `canonical_parts(rows, groups)` (`1` for DUMP) and satisfies `valid_canonical_parts(parts, groups, splits, dump)` (returning `hipErrorInvalidConfiguration` for `blocks == 0`, `blocks > 33,554,431`, `splits` outside `{1, 2, 4, 8, 16, 32}`, or non-canonical/invalid `parts`), and require a non-null 16-byte-aligned `carry` buffer whenever active carry planes are nonzero (`carry_planes_for` on W4A8; `carry_planes_folded` on W4A16 and W4A4, returning `hipErrorInvalidValue`). W4A8 and W4A16 also return `hipErrorInvalidConfiguration` for `items == 0` or `items > blocks`, while W4A4 returns `hipErrorInvalidValue` for nonpositive rows, `hipErrorInvalidValue` on dense launches whose `routes` or `items * row_tiles` disagree with `shape.tiles`, and `hipErrorInvalidConfiguration` on persistent launches with item counts outside `1..INT32_MAX`. Before the empty-grid return (`!shape.tiles`), W4A4 `launch()` enforces only mode and route-count-independent invariants, deferring `GateQuant` `codes`/`scales` pairing and routed token-sum buffer pointer checks (`offsets`, `sorted`, `route_weight`, `out`/`inverse`) until `shape.tiles > 0` so zero-route launches with non-null sliced preallocated outputs succeed (`#2184`).
Every grid-stride Split-K reducer and route-sum launch clamps their X grid to `UINT32_MAX / threads` (`33,554,431` for 128 threads, `134,217,727` for 32 threads).
They share `hip_max_x_blocks` and `clamp_grid_x` in `rdna_wmma.cuh` with `reducer_grid_x` and `sum_routes_grid_x` in `rdna_regdirect_common.cuh`.
The three register-direct backends share one token sum, `sum_routes_kernel<V>` in `rdna_regdirect_common.cuh`. `sum_routes_vec_width` picks `V = 8` (16 B accesses) when `width % 8 == 0` and `routed`, `shared` and `out` are 16-byte aligned, `V = 4` for `width % 4 == 0` and 8-byte alignment, else `V = 1`. A block covers `128 * V` columns of one token, so the token index is wave-uniform and costs one scalar division per block (the ISA shows it on the scalar unit) instead of two 64-bit divisions per element. Every column sums its routes in order in FP32, rounds to BF16, then adds `shared` and rounds again, for every `V`. Each `V` has zero spills, scratch and static LDS, and a full-width global load and store, checked by `tests/_rdna_sum_routes_isa.py` on both targets.
The three register-direct backends also read vocabulary rows from a dense one-expert, one-projection stack, so one resident table can serve both an embedding gather and an `lm_head` projection with no second copy. `gather_rows` in `rdna_regdirect_common.cuh` owns the loop, the ID check and the int64 offsets: one 32-lane block per (token, original K group) item, items flattened into a clamped X grid, int32 or int64 IDs, and an ID outside `[0, rows)` zeroes its output row and reads no plane. `gather_args`, `gather_window`, `a4::gather` and `gather_check_indices` refuse IDs, outputs and planes by dtype, exact shape, minimum word count (`32 * tiles * groups` for W4A16/W4A8, `16 * tiles * groups` for W4A4), device, lazy negation, 16-byte output/seed alignment, overlap, `expert_offsets` interval (plus effective `words + expert_offsets[0]` 16-byte alignment for W4A4), sorted `rate_offsets` in `1..8` matching the word span, and bijection `kperm` directly from live storage on every non-capturing call (including empty batches), retaining no host cache (no alias staleness, version-counter `inference_mode` failures, FIFO eviction, or unbounded growth). During HIP graph capture/replay (where host D2H checks are illegal), `gather_validate_slot` inside all three `gather_rows_kernel`s resolves each original K group's unique sorted slot via a wave-uniform ballot over `kperm` and verifies `kperm` element bounds (`[0, groups)`), `rate_offsets[0] == 0`, nondecreasing rates in `1..8` across all groups, exact `expert_offsets` word span (`tiles * total_rate * words_per_slot_rate == eo1 - eo0` inside `words_numel`), and effective 16-byte W4A4 alignment before reading `words`, zeroing any invalid 16-column output slice so neither out-of-bounds reads, wrong-width decodes, nor unwritten output columns can occur even under post-capture mutation. Each backend supplies only its decode. W4A16 and W4A8 run their own `wire_bits` and `decode8` over the 16 rows of the requested row's wave block; the two lanes of that row store eight BF16 values. W4A4 lanes 0 to 3 each read one K quartet at the K-loop's O(1) `position<L, R>`. A value is the table value (BF16, or exact E4M3FN) times the FP32 row scale, or E2M1 times (UE4M3 scale times `weight_global`) as `scales_from_lut` reads it, rounded once with `round_bf16`. `tessera.vocab_gather` shares metadata validation (including minimum word count) across eager, empty and `register_fake` paths and matches the native zero-row out-of-range rule on CPU without mutating tensor attributes or reading version counters. One-role `PreparedRdnaWindowDenseModule` (including `two_term=True` E4M3 modules) and `PreparedRdnaA4DenseModule` isolate private non-inference index planes at construction (`inference_mode` safe, zero extra `packed_bytes()`), refuse modules with more than one role, and pass the exact resident tensors that `apply` reads to `tessera::rdna_regdirect_gather_bf16`, `_e4m3` or `_e2m1` in one Wave32 launch on HIP graph replay with no device assertion kernels. `tests/_rdna_gather_isa.py` checks every gather kernel on both targets for wave32, zero spills, scratch and static LDS, no WMMA, LDS or scalar 8/16-bit global store, and vectorized output stores.
All four RDNA projection kernels (`rdna_window.cu`, `rdna_regdirect.cu`, `rdna_regdirect_bf16.cu`, and `rdna_regdirect_a4.cu`) share one authoritative `round_bf16` (round-to-nearest-even with canonical quiet NaN `0x7fff`), `widen`, and NaN-preserving `swiglu_bf16` epilogue in `src/tessera/serving/csrc/rdna_wmma.cuh` (`#2161`).
Both dense and routed launches select a power-of-two K-slice count via `choose_splits` subject to at least eight K groups per slice (`groups / splits >= 8`, up to `max_splits`).
All three register-direct kernels (W4A8 `rdna_regdirect`, W4A16 `rdna_regdirect_bf16`, and W4A4 `rdna_regdirect_a4`) fix one deterministic canonical power-of-two K-partition count per layer via `canonical_parts(rows, groups)` (`#1864`): the largest power of two in `1..32` satisfying `parts <= groups / 8` and `ceil(rows / 64) * parts <= 256` (depending solely on `(rows, groups)`, independent of batch size `M`, routing, term count, or GPU capacity).
Host planning passes `max_splits = parts` to `plan_splits`, so every executed slice count `splits` (including routed live collapse via `routed_live_splits`) divides `parts` with `per_slice = parts / splits` canonical parts per slice.
`choose_splits` minimizes an exact integer-scaled objective in K-group units combining wave-quantized producer work `G * ceil(T * s / C) / s`, LDS-scaled per-wave LUT copy/barrier/epilogue overhead `c_wave * ceil(T * s / C)` (`c_wave = 4 + lds_bytes / 4096`), the reducer launch floor `c_launch / P` (`c_launch = 4`), and cache-aware partial write+read traffic `partial_width * (mult / rho_den) * (ntiles * routes * s) / W`, where `partial_width` is `1` for 4 B FP32 partials and `2` for 8 B paired `float2` partials (set by `make_split_cost_spec` from the selected term count).
When the partial buffer `4 * partial_width * s * P * routes * rows` fits in the last-level cache working-set budget (default `1.5 MiB` per WGP: `30 MiB` inside the `32 MiB` MALL on 20-WGP `gfx1151`, `48 MiB` inside the `64 MiB` Infinity Cache on 32-WGP `gfx1201`), partials use `mult = 1` and `rho_den = partial_cost_den(gfx11)` (`12` on `gfx1151`, `6` on `gfx1201`); overflowing that budget applies `dram_mult = 4`. The fitted constants (`rho_den`, `c_wave`, `c_launch`, `dram_mult`, `cache_bytes`, `max_splits`) and their dual-silicon calibration and large-M ABBA sweeps are recorded in [RDNA Split-K Cost Model Measurements](measurements/2026-12-02-rdna-splitk-cost-model.md).
Across dense batches (`M = 1..512`) and routed batches, the Wave 6 planner avoids overshooting resident capacity into an unimproved partial wave and unlocks cache-resident Split-K and wave-tail splitting when output tiles divide resident capacity unevenly: against pre-Wave-6 `master`, the 58-case single-term W4A8 A/B (`M = 1..128`, prior to adding `partial_width`) measured `1.0808×` speedup geomean (`+2.54%` GFLOP/J) on `gfx1201` and `1.0318×` speedup geomean (`+1.56%` GFLOP/J) on `gfx1151`, the 8-case large-M ABBA sweep (`M = 192..512`) measured `1.085×` speedup geomean on `gfx1201` and `1.029×` on `gfx1151` (with two remaining large-M outliers recorded in the measurement doc), and paired `partial_width = 2` pricing is supported by `1.080×` on `gfx1151` `2t/gu/L14/M8`.
The Wave 6 measurements used the earlier W4A8 grid rule.
Routed launches (`choose_splits<true>`) return `1` whenever `tiles >= capacity` both because heterogeneous routed experts already fill every WGP and because `tiles < capacity` bounds `waves <= s <= 64`, enabling an exact division-free doubling recurrence so `choose_splits<true>` (called via `routed_live_splits`) emits no integer division instructions (the no-division guarantee is scoped to `choose_splits<true>` / `routed_live_splits`, not `tile_range` or the split reducers).
When all routes fit one M tile (`routes <= bm`), the host reserves slices using the single-expert minimum tile count and both the projection (`kernel`, `kernel_paired`) and reduction (`reduce_splits`, `reduce_splits_paired`) kernels invoke `routed_live_splits` (guarded by `splits > 1` so single-slice routed launches skip the collapse path) on the live expert prefix bounded by the planned reservation; for `routes > bm`, the host plans on the upper tile bound and device kernels still collapse from the live prefix.
W4A8 does not fold idle Y-slice blocks back into the X walk, as W4A16 and W4A4 do through `slice_block`. Its routed `launch_shape` gives each host tile its own X block up to the LLC carry cap, and the host item bound (`active + (routes - active) / bm`) covers the live M tiles. So after a live collapse, no live block owns a second tile, and a folded block would find no work. `tests/test_rdna4_qwen4_roofline.py` checks this for every Qwen4-35B-A3B routed shape (E=256, top_k=8, decode and prefill), eager and capture width, window, device and ALU residency. The LLC cap can break it for other shapes, for example 64-row tiles with 64 distinct experts on 32 output tiles.
In W4A8, each producer block accumulates every canonical K-part `[floor(G * part / parts), floor(G * (part + 1) / parts))` from zero and combines its `per_slice` parts in a balanced binary FP32 pairwise tree (`__fadd_rn`) using thread-coalesced 1-D per-block carry scratch (`carry_planes_for(parts, splits, routed)` planes; for dense launches, zero carry bytes and zero extra work when `splits == parts`, while routed launches with planned `splits > 1` still reserve carry scratch for potential live split collapse).
A single live slice writes the output directly. With multiple slices, `reduce_splits` and `reduce_splits_paired` combine the `splits` slice partials with the exact same balanced binary FP32 pairwise tree (`__fadd_rn`, via fixed-width pairwise blocks and unroll-disabled chunk loops at high slice counts for zero spills) before scales, SwiGLU and BF16 rounding.
Because the K-partition boundaries and balanced binary FP32 reduction tree depend only on `(rows, groups)`, W4A8 produces bitwise-identical BF16 outputs across all dense batch sizes, routed expert distributions, live split collapses, and device capacities on a given target architecture (`#1864`; baseline drift reproduction, ISA/VGPR/spill tables, and `gfx1201` ABBA latency/power receipts in [RDNA W4A8 Deterministic Split-K Measurements](measurements/2026-12-03-rdna-w4a8-deterministic-splitk.md)).
The single-term reducer processes four adjacent columns together when the row width (`% 4`), output alignment (8 B), and partial-buffer alignment (16 B) permit it (`reducer_vec_width`); the paired reducer vectorizes four adjacent columns when the row width (`% 4`) and output alignment (8 B) permit it, while paired split launches require 8 B (`alignof(float2)`) partial-buffer alignment.
Device tests compare every power-of-two slice count up to `32` (single-term and paired) against an independent balanced-binary-tree reference and verify bitwise Split-K parity across dense batch sizes, routed spreads, and forced slice counts (initial `#1864` live verification ran on `gfx1201`, with `gfx1151` verified via compile-only ISA/VGPR/spill checks while `void` was offline).
On `gfx1201` the exact-product fixtures require bit parity.
Before the device matrix runs, the HIP test probes one WMMA atom on the current GPU with signed cancellation (both single- and multi-negative terms), all-negative products and negative-zero products at zero and nonzero mass.
On `gfx1201` all four probe cases require exact FP32 words on every lane.
On `gfx1151` the all-negative and zero-mass cases require exact FP32 words, cancellation must exhibit at least one nonzero residual and stay within two FP32 epsilons per unit of absolute product mass, and both test suites use that probe's host oracle.
For signed cancellation it bounds the error from the absolute product sum, the longest chain of 16-K WMMA atoms and the FP32 adds that combine the live slices.
A negative-zero product can move a nonzero-mass dot by one adjacent FP32 value.
The tests propagate the endpoints through the real scales, BF16 rounding and SwiGLU.
They report exact and banded comparisons separately, with the largest ULP distance.
Isolated products, positive inputs, DUMP and ordered route sums require bit parity on both targets.

`route` sorts routes. Gate/up writes sorted BF16 rows after SwiGLU. Down writes weighted BF16 rows in flat route order.
`token_sum_shared` rounds the ordered route sum to BF16 before adding the shared expert. `dump` decodes each expert independently.
`forward` also accepts optional paired residual inputs `x_lo` and `a_scale_lo` (tracking issue https://github.com/RobTand/tessera/issues/1995).
Python fails closed before extension build or launch if only one of the pair is supplied, if `x_lo` does not match the shape, dtype, device and contiguity of `x`, or if `a_scale_lo` and `a_scale` are not matching contiguous FP32 `[rows]` or `[rows, 1]` tensors on `x.device`; C++ additionally checks that `x_lo` and `a_scale_lo` match `x` and `a_scale` in shape, dtype, device and contiguity with `a_scale.numel() == a_rows`.
With one activation term, forward selects `kernel` and `reduce_splits`.
With two terms, forward selects `kernel_paired` and `reduce_splits_paired`.
Each WMMA subtile puts the high term in rows 0 through 7 and the low term in rows 8 through 15.
Both terms use the same decoded weight fragment, including in expert tails and wider tiles.
`WmmaLayout<11>` and `WmmaLayout<12>` define the row partner in `rdna_wmma.cuh`.
The kernel reads the low term from the partner before it masks lanes for the output write.
For paired Split-K, each slice stores a `float2` per projection, route, and output column.
The reducer sums each term in the same balanced binary FP32 pairwise tree (`#1864`). The epilogue rounds the low-term product and the sum separately.
It skips the low-term addition if both operands are finite and either operand is zero.

`tessera.serving.rdna_target`, `tessera.serving.rdna_window_dispatch`, and `tessera.serving.rdna_a4_dispatch` (with `tessera.serving.rdna_dispatch` as a convenience facade for direct callers) wire the RDNA register-direct kernels (`rdna_regdirect_bf16`, `rdna_regdirect`, `rdna_regdirect_a4`) and `rdna_quant` activation paths into the dense and routed serving routes (`native_window`, `bf16_route`, `fp8_route`, `moe_route`, `nvfp4_route`, `nvfp4_moe_route`) for probed `gfx1151` and `gfx1201` devices (ignoring `TESSERA_PLATFORM_TOKEN`) via eight functional custom ops with fake implementations (`tessera.rdna_regdirect_launch`) and three vocabulary gather ops. Contract `v79` publishes the four disjoint RDNA HIP libraries (`tessera_rdna_quant_`, `tessera_rdna_regdirect_e4m3_`, `tessera_rdna_regdirect_bf16_`, `tessera_rdna_regdirect_a4_`) in `ext.NATIVE_EXTENSIONS` and `runtime_contract.json["native_extensions"]`. Contract `v82` (#2422) attests all eight launch pairs on `gfx1201`: they leave `dispatch_spec.EXPERIMENTAL_LAUNCHES`, `platforms.gfx1201` backs `TESSERA_E4M3_K1` (T1 and T2) and `TESSERA_E2M1_K2` and names its serve image, and sixteen eager TP1 resident cells name the pairs (see "Contract v82" below). Leaving the set has no platform axis, so the default launch query lists the pairs on `gfx1151` too; `gfx1151` stays unbacked for the quantized families, has no cells, and a cell there naming a pair is refused because the scoped receipts match on platform; `e4m3_operands.decoder_matches_platform` restricts RDNA decoders to `RDNA_REGDIRECT_PLATFORMS`. Dense one-term RDNA modules whose wire fails `rdna_unit_refusal` fall back to `LANE_TRITON` with `lane_reason`; dense two-term, routed stacks, unsupported targets, two-term W4A4, and `TESSERA_E4M3_DECODE_ONCE=1` / `TESSERA_ROUTED_PIECE_MAJOR=1` fail closed. Checkpoint wires remain architecture-portable across CUDA and RDNA: `metadata.routed_native_library` is not vendor-locked to RDNA tokens, RDNA intake (`moe_route._RankLocalPackedIntake`) re-packs cleanly from portable wires without rejecting NVIDIA `native_library` values, and per-platform RDNA resident pricing lives in pure-stdlib `tessera.resident_pricing` (`rdna_regdirect_stack_bytes`, `rdna_dense_resident_bytes`, `rdna_routed_stack_resident_bytes`), wired through `serving_parts.dense_resident_bytes_resident_mode`, `export_serving.routed_stack_resident_bytes`, `export_serving --target-platform gfx1151|gfx1201`, and `residency_plan` so `priced(platform) == served(platform)` holds for both CUDA and RDNA. An export reads activation operators and lane cells only on the platforms it is priced for (`export_serving.priced_platforms`: the RDNA target itself, or the CUDA platforms; `scheme.attested_cells` defaults to the CUDA platforms), so another platform's cells never admit its rungs or appear in its `attested_by`; an RDNA target with no routed cells (`gfx1151`) therefore refuses a routed export at write. Flux submits the CPU tests to BuildBuddy.
**Shared routed tables on RDNA (tessera#2560).** `rdna_target.pack_routed_stacks` packs the `w13` and `w2` stacks of both RDNA routed owners.
It keys each unit by the SHA-256 of the bytes its launch reads: BF16 values, the E4M3 bytes `native[codes_of_state]` (`rdna_regdirect.served_table`), or the E2M1 codes. This is the `unit_codec.served_table_sha256` key.
It applies `table_plan.rdna_routed_table_plan` to the keys. The `w13` bank is `[1 or E, 1 or 2, 2^L]`, the smallest rectangle of (gate, up) pairs. The `w2` bank is `[1 or E, 1, 2^L]`.
`w2` reads the `w13` tensor itself only when that tensor is exactly the down rows: one table per row and the same held rows. A gate/up pair bank is never sliced, because the packers refuse a view into a larger allocation.
The kernels read `table_experts == 1` as row 0 for every expert, and one table per expert as `NT = 1`.
A shared gate/up bank halves the table LDS of the gate/up launch at `L = 14`: BF16 64 KiB to 32 KiB, E4M3 32 KiB to 16 KiB on `gfx1201` and 64 KiB to 32 KiB on `gfx1151`, E2M1 32 KiB to 16 KiB (16.5 KiB at four M tiles).
`resident_pricing.rdna_routed_stack_resident_bytes` takes the rule as its `table_plan` argument and reads the `table_sha256` of each layout. It refuses a stack that does not key every gate, up and down projection of every expert.
`export_serving.reprice_routed_tables` reprices an RDNA manifest by its declared platform, as it does a CUDA one.
When all tables of a layer are equal, a 256-expert layer holds one table instead of 768: 958.75 MiB (BF16) or 479.375 MiB (E4M3, E2M1) over 40 layers.
`tests/csrc/check_rdna_regdirect.py` checks 50 single-term and DUMP kernels, 35 paired kernels, eight Split-K reducers and the five gather kernels.
`check_rdna_regdirect.py`, `check_rdna_regdirect_bf16.py` and `check_rdna_regdirect_a4.py` also audit the three route kernels (`route_pack_kernel`, `topk_route_pack_kernel`, `topk_select_kernel`) through `tests/csrc/rdna_route_isa.py`: each is present once, Wave32, with no static LDS, private bytes or spills.
Its device mode checks the output on the selected GPU.
`tests/csrc/check_rdna_regdirect_two_term.py` checks paired output across tile widths, graph capture, and row placement.
The checker requires bit parity on `gfx1201` and uses the WMMA probe bound for signed cancellation on `gfx1151`.
It reports exact and bounded comparisons separately and uses the native two-term quantizer for the routed benchmark.

## Standalone RDNA register-direct W4A4

The entry points in `tessera.rdna_regdirect_a4` run both standalone and via
`tessera.serving.rdna_a4_dispatch` on probed `gfx1151`/`gfx1201` devices (dense and
routed T1 W4A4; two-term W4A4 refuses on RDNA, and `runtime_contract.json` `v79`
still keeps `TESSERA_E4M3_K1` and `TESSERA_E2M1_K2` unbacked at the platform gate until served ROCm
censuses qualify them). The module prepares `TESSERA_E2M1_K2` from one
`WindowLutUnit` or an expert-by-projection stack. Each original K=16 group
has one rate in 1..8. Both projections of a gate/up expert use the same
schedule. A stable sort moves complete groups. All 16 columns retain their
original positions within the group.

A 64-row tile holds 32 pairs. At rate R, each column has exactly R dwords
of MSB-first pair codes. The resident order within a group is
`[four-column quartet, dword, column in quartet]`. An incoming int16 state
per column supplies history across tile boundaries. Each wave owns 16 rows.
Adjacent lanes look up complementary K quartets for the same row pair and
exchange the results in registers. The even weight row uses the high nibble.
On the activation side the even K column uses the low nibble.
`gfx1201` uses the resulting eight FP16 values directly. `gfx1151`
exchanges the two K halves for its duplicated operand.

Both operands fold E2M1 values and their group-16 UE4M3 scales in FP16.
Each projection applies its FP32 `weight_global / input_global` ratio after
K accumulation. Gate/up rounds both projections to BF16 before SwiGLU.
Down applies the route weight before BF16 rounding. `token_sum_shared`
rounds the ordered route sum to BF16 before the shared add.

`dense_gate_up_quant` and `routed_gate_up_quant` round SwiGLU to BF16 in registers.
They return packed E2M1 codes `[routes, rows/2]` and UE4M3 scale bytes `[routes, rows/16]` as uint8 tensors.
Dense output follows input row order. Routed output follows sorted route order.
Both calls require two projections, complete groups of 16 output columns and a finite, positive FP32 `output_global`.
Each half-wave quantizes one group with the same rounding functions as `e2m1_group16_ue4m3_static`.
With multiple live slices, the reducer applies those functions after summing the FP32 partials.
Both calls use the BF16 producer's split plan to preserve its arithmetic order.

`routed_down_sum` returns BF16 `[tokens, rows]`. A planned one-slice launch uses flat BF16 route scratch and the ordered sum kernel.
With multiple planned slices, the producer writes FP32 partials and the inverse route permutation.
It writes slice zero even when the live route prefix selects one slice.
Each reducer thread owns a token and one or four output columns.
It rounds each weighted route to BF16, adds the routes in top-k order and rounds the sum to BF16.
The reducer then adds the optional shared BF16 row and rounds the result to BF16.

Each block copies its physical tables to dynamic LDS in aligned 16-byte units.
The weight scale LUT stays in wave registers. The K loop selects the word stride
and history conditions once per rate run. Gate/up issues the word, history and
scale-index loads for both projections in the same K step. It unpacks the
activation once and updates each projection's own FP32 accumulator. Gate/up
reuses the last live input row for padding and writes only live rows. Down
skips a whole 16-row tile when it contains no live rows.
Only the current word load in single-M-tile compute kernels on `gfx1201` uses
the non-temporal hint. Both devices cache history loads. Each lane unpacks eight
activation nibbles. On `gfx1151`, the two half-waves exchange their FP16 quarters to
assemble all 16 values in K order.
The ISA audit checks Wave32, zero static LDS, zero private bytes and zero
register spills. It reports SGPR and VGPR use for each compiled kernel and reducer.
Each `dense_kernel` must use at most as many VGPRs as its persistent counterpart.
The audit checks for unsigned multiply-high and rejects integer division in `dense_kernel`, verifying the integer-division pattern against every persistent compute kernel as a positive control.

Dense and routed down use 16, 32 or 64 activation rows per tile. Automatic
gate/up dispatch uses 16 or 32. A C++ caller of `launch` can pass
`LaunchShape.mt = 4` for dense gate/up with one or two code tables.
The BF16 and quantized `MT=4` gate/up kernels decode both weight operands.
They stream one activation operand at a time through both projections.
Eager routing adds width `bm` when `peak > bm // 2`. The largest
expert then needs more than one tile at half that width. Graph capture chooses
a fixed width from the route and expert counts. Eager calls and graph replays
both compute the live prefix on the device. The input word plane needs 16-byte
alignment. A routed call must supply a prefix for a supported width.
An invalid expert ID in eager mode raises a grammar error. During ROCm graph
replay it trips a device assertion. The error can surface at the next stream
synchronization, and the process may need to restart before further GPU work.

The resident block capacity (`split_capacity`) uses `blocks_per_wgp` from `src/tessera/serving/csrc/rdna_regdirect_common.cuh`: `wgps * min(alu_blocks, 2 * floor(cu_lds / dynamic_lds_bytes))`, reading `multiProcessorCount`, `sharedMemPerBlock`, and `gcnArchName` per device from HIP and querying zero-LDS occupancy per kernel.
Compute kernels stage 512 bytes of FP16 activation scales when the code tables
total at most 8 KiB or when MT=4 uses one table. At L=14 with one table and
64 KiB per CU, MT=1 and MT=2 use 16,384 bytes (eight blocks per WGP).
MT=4 uses 16,896 bytes (six blocks). Two tables use 32,768 bytes (four blocks).
Dump kernels allocate only their code tables.

Dense down halves a 64-row tile (`mt = 4 -> 2`) when its unsplit grid falls below
four blocks per WGP. Split-K slice selection uses the shared calibrated cost model
in `src/tessera/serving/csrc/rdna_regdirect_common.cuh` (`make_split_cost_spec` with
`paired = false` and `choose_splits<Routed>`, using full resident `split_capacity`
and `partial_cost_den(gfx11)`). When all routes fit one activation tile (`routes <= bm`),
the host plans a routed call for one active expert; for `routes > bm`, the host plans
on the upper tile bound. The projection kernel and all Split-K reducers
(`reduce_splits`, `reduce_splits_quant`, and `reduce_splits_token_sum`) invoke
`routed_live_splits` (guarded by `splits > 1`, or launched only when planned splits exceed one for `reduce_splits_token_sum`, calling division-free `choose_splits<true>`
with the host `make_split_cost_spec` parameters capped at `max_splits = planned_splits`) on the live expert prefix.
`tessera.rdna_regdirect_a4` stages and SHA-256 hashes `rdna_regdirect_common.cuh`
and `rdna_quant.cuh` alongside `rdna_regdirect_a4.{cu,cuh}` and `rdna_wmma.cuh`. Unified single-pass
dual-silicon 58-case ABBA A/B sweeps against the pre-unification heuristic
measured `1.0734×` speedup geomean (`+4.16%` `PPT` GFLOP/J) on `gfx1201` and
`1.0313×` (`+0.14%` `PPT` GFLOP/J) on `gfx1151`, with repeated `gate_up/M128`
(`gfx1151`) and small-`M` `down/M8`, `gate_up/L12/M16` (`gfx1201`) outliers
recorded in [RDNA W4A16 & W4A4 Split-K Measurements](measurements/2026-12-02-rdna-splitk-bf16-a4.md).

When no per-block carry scratch is needed (`carry_planes_folded == 0`), each K slice launches one block per tile up to `hip_max_x`, the HIP X-grid work-item limit of `UINT32_MAX / 128` (33,554,431 blocks); beyond that limit, blocks stride at `min(max(1, split_capacity / splits), 33,554,431)`. When per-block binary-tree carry is active (`carry_planes_folded > 0`), W4A4 keeps one block per tile while carry scratch fits inside `default_llc_bytes(wgps)` (preserving `dense_kernel` on all serving shapes within LLC capacity) and caps larger grids to `clamp_grid_x(max(max(1, split_capacity / splits), llc_blocks), 128)`, falling back cleanly to the persistent `kernel`.
`use_dense_grid` and `use_dense_kernel` select `dense_kernel` for positive, unrouted compute grids up to `hip_max_x` with one block per tile.
`launch_shape` passes that `use_dense_grid` decision to `device_shape`'s occupancy callback so `device_shape` queries the BF16 producer for `use_dense_grid` (before any LLC carry grid cap falls back to the persistent kernel).
`launch` requires a null sort pointer, activation row mode zero, and top-k of one for unrouted compute.
Unrouted down also requires a null route weight pointer. For `dense_kernel`,
`launch` checks that the tile count equals the product of the activation tile and output tile counts.
`dense_strip_421` visits groups of four activation tiles, then a pair and a
single tile if needed. Each block loads the code tables and executes one tile.
Dual-GPU ISA baseline identity (`60/60`), 25-case bit-exact ABBA latency (`1.0944×`
geomean on `gfx1151`, `1.06253×` on `gfx1201`), `0/25` plan changes in the 25 measured shapes,
and `PPT` work-per-joule receipts (`+13.984%` on `gfx1151`, `+8.46%` on
`gfx1201`) were measured on pre-rebase `ae5554341` against `d36310214` and are recorded alongside
the post-rebase receipts (`7d06acb60` base, `gfx1201` live and `gfx1151` compile-only) in
[RDNA W4A4 Dense 4-2-1 Strip Kernel Measurements](measurements/2026-12-02-rdna-w4a4-dense-421.md).
Persistent blocks use `work_range` to stride over activation and output tiles.
Each persistent block loads a new code table when its physical expert changes.
Each block stages the activation-scale table once when its kernel uses the table.
When a kernel has no scale table (`has_scale_table` is false), `gfx1201` decodes each activation scale with one hardware
`v_cvt_f32_fp8` and an exact FP32-to-FP16 narrow, not the integer decode. Every finite E4M3FN byte gives the same
FP16 bits; both NaN bytes give an FP16 NaN. `gfx1151` keeps the integer decode.
The device reads the live prefix before any shared-memory barrier. Surplus Y
groups supply more X blocks per live slice via `work_range`. Each launched workgroup
accumulates its `per_slice = parts / splits` canonical K-parts from zero and combines
them in the same balanced binary FP32 pairwise tree (`__fadd_rn`) via thread-coalesced
16-byte per-block carry slots indexed by unique linear block ID `blockIdx.y * gridDim.x + blockIdx.x`
(`carry_planes_folded(parts, splits, routed)` planes: zero for dense launches when `splits == parts`,
and `planned_splits * log2(parts)` for routed launches so folded surplus Y blocks never collide).
A planned single slice needs no Split-K partial buffer. A live single slice writes BF16 or quantized projection output directly.
When `routed_down_sum` plans multiple slices, it writes slice-zero partials and runs the
token reducer even when only one slice remains live.
The reducer uses four columns when the row width (`rows % 4 == 0`), output pointer (8 B),
and partials pointer (16 B) permit aligned vector access. It uses one column otherwise.
All three W4A4 Split-K reducers (`reduce_splits`, `reduce_splits_quant`, and `reduce_splits_token_sum`) combine the live slice partials with the shared `tree_reduce_slices` balanced binary FP32 pairwise tree (`AllowSingle = true` on `reduce_splits_token_sum` so collapsed single-slice routes pass through with zero `+0.0f` bias) before scaling, SwiGLU, quantization, or token summation.
Because the canonical K-partition boundaries and balanced binary FP32 reduction tree depend only on `(rows, groups)`, W4A4 produces bitwise-identical BF16 and E2M1/UE4M3 outputs across all dense batch sizes, routed expert distributions, eager vs graph-captured tile widths, live split collapses, and device capacities on a given target architecture (baseline drift reproduction, ISA/VGPR/spill tables, and `gfx1201` ABBA latency/power receipts in [RDNA W4A16 & W4A4 Deterministic Split-K Measurements](measurements/2026-12-03-rdna-bf16-a4-deterministic-splitk.md)).

For E experts, P projections, G groups, T = ceil(rows/64), and physical table
axes Et and Pt, `resident_bytes` charges
`64*T*P*(sum(R[e,g])+E*G) + 4*E*(2*G+1) + 8*(E+1) + Et*Pt*2**L + 20*E*P`.
The first term covers words, seeds and packed scale indices. The last term
covers each projection's 16 scale bytes and FP32 global. Pricing and packing
default to one table per expert and projection. To share identical tables, pass
the Et and Pt from `physical_table_counts(source_tables)` as `table_experts`
and `tables_per_expert` to both calls. The packer checks each shared axis.
A supplied table bank sets the physical axes at pack time. Use its axes for
pricing and Et=0 for subsequent stacks that reuse it. `A4Fragment.to()` moves
each plane independently. To share a bank across stacks on another device,
pass `device=` and `tables=` to the packer with the bank already on that device.
`prepared_bytes(*stacks)` counts physical backing allocations across stacks.
`dump` returns E2M1 nibbles in original column order. The coordinator schedules
live runs on both devices with `tests/csrc/check_rdna_regdirect_a4.py`. It audits
the ISA and runs `tests/csrc/test_rdna_regdirect_a4.hip`. That test decodes all 256 scale bytes on the device and compares them with the host table. In every two-projection
non-dump K-loop the audit divides the WMMA count by `P*MT` to get the K steps. It requires
at least `8*(P+MT)` `v_perm_b32` (two per FP16 pair word) and at most `P` scale
`ds_bpermute`s per step; `gfx1151` allows `4*(P+MT)` more for half-wave copies.
On `gfx1201`, when `has_scale_table` is false, it also requires at least `MT` `v_cvt_f32_fp8` per step.
One-projection loops are not audited: with several M tiles their shortest WMMA loop is
the one-WMMA M loop. DPP moves exchange the code bytes of a row pair. RDNA3.5 WMMA can leave a signed
residual when products cancel. Its standalone test checks signed dots against
a separate WMMA kernel that reads materialized FP16 operands and reduces canonical
parts in the exact balanced binary FP32 tree. Both targets
compare decoded nibbles and nonnegative test outputs exactly. Split-K parity
uses nonnegative inputs on `gfx1151` and includes signed inputs on `gfx1201`.
Forced dense `MT=4` Split-K tests on `gfx1151` also use signed inputs checked
against `reference_dots` in canonical binary-tree order.

## Standalone RDNA register-direct W4A16

`tessera.rdna_regdirect_bf16` accepts value-family `WindowGemvUnit` weights for `TESSERA_BF16_K1`.
It uses the W4A8 fragment wire described above, including the incoming state of a row cut.
The table holds BF16 words and each output row has a separate FP32 scale.
With the same symbols, `resident_bytes` charges
`128*T*P*(sum(R[e,g]) + E*G) + 4*E*(2*G+1) + 8*(E+1) + 2*Et*Pt*2**L + 4*E*P*N` bytes.
Packing and pricing default to E × P physical tables. `physical_table_counts` finds the
smallest shareable axes from BF16 words. Pass those counts as `table_experts` and
`tables_per_expert` to both calls. Packing checks that every word on a shared axis matches.
To reuse an existing bank across stacks, pass `tables=stack.tables` on the target device
and price subsequent uses with `Et=0`.
`prepared_bytes(*stacks)` counts each backing allocation once.

Each lane loads eight consecutive BF16 activations from global memory.
On `gfx1201`, the half-waves exchange two dwords for the BF16 WMMA operand.
On `gfx1151`, both half-waves use the same 16 BF16 values.
The probe in `tests/csrc/check_rdna_wmma_arith.py` measures the `gfx1151.wmma.ones_complement.v1`
model on Strix Halo. Signed BF16 products can leave an FP32 residual when they cancel.
The register-direct and window tests share the oracle in `tests/csrc/rdna_wmma_bounds.h`.
The Python helper `tests/_rdna_wmma_bounds.py` compiles and loads the C export in `tests/csrc/rdna_wmma_bounds.cpp`.
The oracle bounds signed cancellation before row scaling and BF16 rounding using the longest WMMA chain.
The native HIP harnesses and the Python FP8 checks pass the slice count.
The Python BF16 and window tests use the `splits=1` envelope (`S <= G` keeps `t(S) <= t(1)`).
A negative-zero product can move each endpoint by one FP32 value when the product mass is nonzero; same-sign `gfx1151` results without a `-0` product stay exact.
Tests require exact results on `gfx1201` and exact dumped table words on both targets.
The coordinator schedules live checks on both targets with `tests/csrc/check_rdna_regdirect_bf16.py`.
Its `--compile-only` mode checks the ISA and register spills.
The kernel decodes each weight fragment into registers and reuses it across the activation tiles.
At rate four, three DPP shifts collect earlier row codes for eight columns.
At the other rates, each column doubles its prefix with DPP row shifts of 1, 2, 4 and 8 lanes while the shift times the rate is below 14; no rate decodes history through `ds_bpermute`.
Byte permutes select each column's codes. The decoder combines these with the incoming wave seed to form the table index.
The compute loop loads the next rate-four group before it consumes the current group.
The 64-row tile prefetches its first activation fragment and loads the other three at use.
Only the 16-row compute tile on `gfx1201` uses non-temporal rate-four word loads.
A dense module with several roles allocates one BF16 `[M, total]` output. The W4A16 and W4A4 launch of each role
writes its own columns through `Params::out_stride` (0 means packed rows), so no role output is concatenated.
LFM2.5 `short_conv.in_proj` serves three 2048-row roles this way.
A module with one role, such as `short_conv.out_proj` or an LM head, calls `dense` with no output.
`dense(out=)` and the native `run()` of both families refuse an output that holds a byte of an activation, scale, route
or weight plane, before a plane is cloned or the kernel runs. The native check walks the output's rows, so a plane in the
gap between two rows of a wider output is not a hit.
The K loop has no workgroup barrier or LDS weight panel.
LDS holds only the physical tables. At L=14, one table needs 32,768 bytes and two need 65,536 bytes.
At L=12, one table needs 8,192 bytes.
These allocations fit 4, 2 and 16 workgroups respectively in 128 KiB per WGP, or half those counts per 64 KiB CU.
Each thread caches the device's WGP count, CU LDS limit (`sharedMemPerBlock`), `gfx1151` architecture flag, and zero-LDS HIP occupancy for each kernel, computing resident `split_capacity` via `blocks_per_wgp` from `src/tessera/serving/csrc/rdna_regdirect_common.cuh`.
Each block owns one M tile and loads its expert's table once for its assigned output columns.

Down uses 16, 32 or 64 activation rows per tile. Gate/up uses 16 or 32 (`m_tiles` in `rdna_regdirect_common.cuh`). The kernel skips empty 16-row activation tiles.
Both dense and routed launches select power-of-two Split-K slices via the shared calibrated cost model in `src/tessera/serving/csrc/rdna_regdirect_common.cuh` (`make_split_cost_spec` with `paired = false` and `choose_splits<Routed>`, using full resident `split_capacity`, `table_bytes` dynamic LDS, and `partial_cost_den(gfx11)`).
All three RDNA bindings build the routing tables through `routed_class_dispatch.rdna_route`.
On ROCm, one Wave32 workgroup (`route_pack_kernel` in `rdna_regdirect_common.cuh`, `ext.route_pack` on each binding) writes offsets, `flat_sorted`, FP32 `rw_sorted`, the 8/16/32/64 prefix plane, `valid` and the peak in one launch.
It is a stable counting sort: each wave counts its contiguous route segment per expert in its own LDS row, wave 0 scans the bins, and each wave then gives equal keys in one 32-lane chunk consecutive slots in lane order.
The table tensors equal the torch tables (`_rdna_route_planes`) bit for bit (with `peak` as `int32`); CPU tensors, non-HIP CUDA, FP64 weights, and more than `route_pack_max_experts` (16,383, the LDS bound) experts use the torch tables.
An optional `expert_inverse` [E] int32 maps each expert ID to its storage ID inside the sort; an out-of-range storage ID counts in the sentinel bin like an out-of-range ID.
Eager routing above 16 routes validates all IDs and reads the largest expert count once per routing table.
Stream capture and eager routes of at most 16 use the average count and check the IDs on the device.
`routed_class_dispatch.rdna_topk_route` (`topk_route` on each binding) starts from router logits [T, E] (FP32, BF16 or FP16): sigmoid or softmax FP32 scores, an optional FP32 selection-only bias, `top_k <= 16` successive maxima (a number beats NaN, a larger score wins, then the lower expert; +0 equals -0), the chosen scores summed in rank order for renormalization, then `routed_scaling_factor`.
On ROCm, `topk_route_pack_kernel` does the selection and the same `route_pack_waves` sort in one launch while the tables fit the 64 KiB workgroup LDS (`topk_route_waves`: `4 * W * (E + 1) + 6 * routes` bytes, one wave per token up to 32; E=32 top_k=4 fits up to 2,725 tokens). Larger tables run `topk_select_kernel` and `route_pack_kernel` with the same picks, so both paths write the same bytes, and `_rdna_topk_route_planes` is the torch reference in the same FP32 order.
In both kernels, one wave scores each of the first 256 experts once per token and keeps the selection key and score in registers (`route_held_chunks = 8`, three VGPRs per lane per chunk) for all `top_k` ranks. Experts past 256 are scored again at each rank. Scores are deterministic, so the picks do not change.
Its IDs lie in `[0, E)` by construction; any supplied storage permutation triggers a device bounds check, while identity order passes no permutation.
Pinned vLLM Inductor kernel `triton_poi_fused_add_sigmoid_unsqueeze_0` widens BF16 logits to FP32 before sigmoid and bias addition.
The RDNA kernel uses the same FP32 score precision in both eager and compiled modes (preserving eager/HIP-graph bit parity); eager PyTorch `grouped_topk` rounds sigmoid to BF16 before adding the bias, which can change the selected expert.
On `gfx1201` LFM2.5 `bf16_r1024`, live 8-window eager served KL against the BF16 teacher at exact matched bytes (`5,026,757,816 B`, 4,088 positions) improved from `0.207061` on `master` to `0.206518` (`Δ = −0.000543`).
After weight loading, the vLLM method looks up the layer name in `compilation_config.static_forward_context`.
The runner must own this exact expert layer. Its router must have the exact pinned class `GroupedTopKRouter`, `FusedTopKRouter` or `FusedTopKBiasRouter`.
The method checks the router's score, bias, scale, renormalization and pick count against the layer. The plain router applies unit scale.
Grouped routing requires one group and at least two experts. The RDNA kernels support at most 16 picks and 16,383 experts.
Hash tables, vision sentinels, replay, capture, fused shared experts, EPLB, EP, LoRA and input weighting keep routing in vLLM.
For each family, modular and monolithic calls use the same published operator and projections. Route telemetry names that operator.
The published operator checks mapped IDs when the caller supplies a storage permutation. Identity order needs no permutation.
The one-group `GroupedTopKRouter` path with at least two experts ignores `VLLM_MOE_SKIP_PADDING`.
For `FusedTopKRouter` and `FusedTopKBiasRouter`, only an explicit false setting enables monolithic routing. Other settings keep padding handling in vLLM.
Empty batches check the routing metadata and return without a kernel launch or a served event.
The runner owns shared experts and TP reduction.
These policies can select different tile widths and slice counts while preserving bitwise-identical FP32 summation order.
Gate/up and down reuse these prefixes.
When all routes fit one M tile (`routes <= bm`), the host plans for one live expert; for `routes > bm`, the host plans on the upper tile bound.
Both the routed projection kernel and `reduce_splits` invoke `routed_live_splits` (guarded by `splits > 1`, calling division-free `choose_splits<true>` with the host `make_split_cost_spec` parameters capped at `max_splits = planned_splits`) on the live expert prefix.
Blocks from surplus Y groups then share the output columns of each active slice via `slice_block` and `tile_range` from `rdna_regdirect_common.cuh`, indexing their per-block binary-tree carry slots by unique linear block ID `blockIdx.y * gridDim.x + blockIdx.x` (`carry_planes_folded(parts, splits, routed)` planes: zero for dense launches when `splits == parts`, and `planned_splits * log2(parts)` for routed launches so folded surplus Y blocks never collide).
`tessera.rdna_regdirect_bf16` stages and SHA-256 hashes `rdna_regdirect_common.cuh` alongside `rdna_regdirect_bf16.{cu,cuh}` and `rdna_wmma.cuh`. Unified single-pass dual-silicon 58-case ABBA A/B sweeps against the pre-unification heuristic measured `1.0495×` speedup geomean (`+2.10%` `PPT` GFLOP/J) on `gfx1201` and `1.0495×` (`+2.50%` `PPT` GFLOP/J) on `gfx1151` ([RDNA W4A16 & W4A4 Split-K Measurements](measurements/2026-12-02-rdna-splitk-bf16-a4.md)).
A single live slice writes output directly after reducing its `per_slice` canonical parts in the balanced binary FP32 pairwise tree (`__fadd_rn`). With multiple slices, `reduce_splits` combines the slice partials with the shared `tree_reduce_slices` balanced binary FP32 pairwise tree before applying the epilogue.
It processes four columns together when row length (`rows % 4 == 0`), output alignment (8 B), and partial-buffer alignment (16 B) permit.
Because the canonical K-partition boundaries and balanced binary FP32 reduction tree depend only on `(rows, groups)`, W4A16 produces bitwise-identical BF16 outputs across all dense batch sizes, routed expert distributions, eager vs graph-captured tile widths, live split collapses, and device capacities on a given target architecture ([RDNA W4A16 & W4A4 Deterministic Split-K Measurements](measurements/2026-12-03-rdna-bf16-a4-deterministic-splitk.md)).
The general matrix tests use dyadic operands for exact per-element dots, while dedicated deterministic Split-K tests exercise non-associative FP32 cancellation across `parts = 4` and `parts = 32` (`P ∈ {1, 2}`, every power-of-two `splits` from `parts` down to `1`).
Gate/up writes sorted BF16 routes. Down writes BF16 outputs in flat slot order and applies route weights when requested.
The shared-expert sum adds its BF16 input after the routed sum rounds to BF16.
This module has standalone entry points. It has no serving registration.

## Register-direct fragment layout

The CPU fragment repack is available in `tessera.fragment_wire` for the register-direct routed build; it accepts rates in `FRAGMENT_RATES` (R2 through R5).
Each original 32-column group has one rate.
The repack sorts these groups by rate and preserves their order within each rate.
Down pairs successive groups of one rate, so each rate needs an even group count.

A data unit holds 32 lanes and R words per lane.
Word i of lane L is at unit word i*32+L.
Lane L has g=L>>2 and t=L&3.
Pair q=p*8+j contains the codes of two successive rows at column 8t+j of group p.
Each pair starts at bit q*2R in the MSB-first lane stream.

Both projection groups use eight 16-row units per 128-row tile.
For gate/up, p selects the projection and both projections use the same 32 columns.
For down, p selects one of two 32-column groups in the same 16 rows.
Gate/up uses one int16 permutation entry per slot; down uses two entries at s*2+p.
The permutation restores the original column order.

Each k-step has one compact history unit before tile zero.
R2 stores six incoming rows in the last 12 lanes (20 through 31).
R3 through R5 store four incoming rows in the last eight lanes (24 through 31).
The lane count gives the word stride.
An explicit TP-cut state takes precedence over the initial state.
All unit and history offsets include the expert's absolute word base.

The final tile contains zero codes outside the declared rows.
The reference decode returns native E4M3 bytes, with gate rows before up rows.
It does not apply row scales.
The byte audit covers encoded BODY bits, fragment words, history size, and decoded bytes for every rate in `FRAGMENT_RATES` (R2 through R5).
The kernel uses the `FRAGMENT_RATES`, `FRAGMENT_WINDOW` and `history_lanes` rules from `tessera.fragment_rates`.
`validate_planes` rejects invalid rates, splits, prefix offsets, permutations and buffer sizes. It also rejects graph capture during validation.
`FragmentStack` and `regdirect_op.bind` validate each payload. Direct callers must validate before calling `forward()`.
The hot path runs without host synchronization. Device assertions check for out-of-bounds reads after the loop.
The loader builds the resident fragment planes from the checkpoint's WINDOW wires.

Re-stamped 2026-10-07 for the producer correction in issue #1018.
The canonical `fleet.rung_allowability.v3` interface keeps the historical census.
`performant_rungs` and `admit_rung` use the actual dense or routed structure and kernel build.
R896 joins the measured menu for T8 and T16 under the D41 half-bit decision.
`rung_speed` uses the recorded per-cell cost, not a pure-rung cost.
Queries wait when actual shape, recipe, activation, or token-count evidence is absent.
Present pending cells wait before class reconstruction. Failed and unsupported cells retain their states.
Both producer paths apply source-specific reader findings to correctness holds and preserve prior flags and observations.
Class inheritance selects safe donors before it selects anchors. Held or refused donors never supply times.
Class-derived times never change measurement status or numerical and serving qualification.
`geometry_class_identity` retains family, arity, recipe, build, path, shape, activation, and token count.
`rung_quality` derives quality from whole-anchor chords, not per-rung sample gates.
The existing producer stages immutable versions through `index.v3-candidate.json`.
This correction leaves the active index and the campaign blocker clock unchanged.
Issue #1018 stays open. Historical version one and version two semantics remain explicit.
No decoder, kernel, format, runtime pin, consumer policy, or serving route changes.

Re-stamped 2026-10-06 for issue #1018: the geometry entry accepts explicit
dense shapes (`name:rows:columns`) so the missing real shared-expert and
dense layer zero-to-two projections can use the existing harness and its
uncompressed BF16-weight comparator. A BF16 activation label alone is never
that comparator. The near-eight-bit pure R2048 work retains the real
configuration read through the existing PrismaBuild residency reader.
Full-source shared roles are 2048 by 4096 and 4096 by 2048; dense roles are
12288 by 4096 and 4096 by 12288. Tensor parallel size two splits the gate/up
output rows and down input columns; gate/up role timings are not a fused
module, collective or served proof. No format, native route or ship gate moves.
D41 retains the whole-bit menu and half-bit rungs at their measured costs.
This producer correction restores R896 for T8 and T16 only where actual scoped measurements exist.
Routed T16 keeps whole-bit R256 through R2048. Dense T16 keeps whole-bit R256 through R3584.
T4 keeps its historical native times but waits for performance admission.
Quality uses whole-anchor chords, not per-rung sample gates.
This work starts no graphics processor campaign and makes no serving or speed qualification claim.

Re-stamped 2026-10-28 for issue #1372: the default-off D41 T4
quality producer `bench_geometry_e2m1.quality` emits each rung's canonical
`rung_quality.quality_scope` from the grid, q256 and recipe actually encoded.
Applicable dense/routed kernel kinds require exact served-recipe equality;
the requested structure and original sample metadata and hashes remain explicit.
A matching rung alone cannot bind historical TCQ or L12 quality to served L14.
This CPU unweighted weight-space screen is not served KL or serving qualification.
Existing unscoped populations are not retagged by this producer correction (#1372).

### PQ2364 T4 coverage before measurement

Issue #1468 freezes the D41 cell scope in
[coverage.json](reports/t4-pq2364/coverage.json). Inclusive q256 intervals use
step one. `D49` lists the pure rungs within each recipe's domain. The cell
roster comes from the D41 publisher and separates balanced routing from
recorded routing. The WINDOW L14 timing plan uses the exact case keys from
`t4_fused_qualify.requested_keys`. The producer uses resident weights, seeded
routes, and rank-local TP cuts. Recorded routing, streamed dense weights,
mixed rungs, and distributed TP have separate dispositions.

For each applicable producer case, compare T4 and T8 at equal full-container
bytes. The pair must agree on geometry, TP rank, inputs, weights, and routing.
The T8 baseline must have successful serving and graph results and valid raw
samples. The producer requires T4 time divided by T8 time to be at most 1.5
for both eager and graph timing.

[reuse-plan.json](reports/t4-pq2364/reuse-plan.json) binds historical TCQ
timings to the corrected build, original action, input read set and actual
plane census. A timing applies only to the source, binary set, recipe, cell and
protocol on its receipt. The published q896 menu keeps its existing
performance-only scope. The old reader failures and held measurements remain
unavailable. Historical dense WINDOW L12 requires a matching production
launch. The packed diagnostic and production WINDOW L14 have separate launch
identities. Sampled CPU weight-space SSE is screen evidence. Qualification
still requires independent arithmetic, native, quality and serving evidence
for the applicable scope.

Run `python -m experiments.t4_code.t4_coverage --out docs/reports/t4-pq2364 --check-coverage
/mnt/shared/tessera-measurements` on the admitted CPU runner. The check
reconstructs both files and reads the primary receipts. W2 uses the missing
D49 cells to plan a pilot. The check authenticates the auxiliary receipts
with the reviewed SHA-256 digests and verifies each cubin against its table
entry. Inputs and output paths must use regular files and directories without
symbolic links. The retained timing proxy gives about 41.2 GPU minutes for
the 672 D49 producer keys. Use a new pilot to estimate the current build.
A planned campaign above 120 GPU minutes requires CEO
approval. Obtain fresh D1 disk evidence before the pilot. Refresh the D1
evidence before publication if it expires.

PR #994 and issue #1082 landed the D41 adapter source and tests. Issues #1372
through #1375 own the source proof, quality, geometry and publication work.
Use matching production WINDOW receipts from #1326 and #1327. Issue #1122
accepts a finite stock-reference arithmetic domain on GB10. The fused
epilogue, reduction and TP2 require their own receipts. W2 must bind those
acceptance receipts to the proposed cells. The PQ2364 consumer takes the
published menu after that work.

Re-stamped 2026-10-06 for issue #1005: the default-off D41 T4
`--packed-reader` measures mixed span-two TCQ, research twelve-bit WINDOW
and served fourteen-bit WINDOW recipes. `compact_prep.prepare_a4_wire_compact`
keeps TCQ BODY bytes packed and uses the existing forest label/code owners;
WINDOW preparation uses `lane_planes.pack_window_planes`, including its
incoming history, column alignment and trailing slack. The separate
`kernel_a4_wire` decoder reads actual rate and bit-start tables, reconstructs
code bytes inside the native FP4 mainloop and uses the existing activation
quantizer and LUT scale arithmetic. Diagnostic stock-byte rendering is never
a compute fallback. CPU preparation is compared against `materialize_stock`;
`--correctness` runs bounded GPU code/scale-byte and dense/grouped arithmetic
oracles before geometry. Incoming TCQ history advances with the local pair
index; canonical serialized row cuts are checked against stock code/scale
bytes on CPU and in the GPU diagnostic. Before a grouped TCQ launch shares its
first label lookup, preparation compares every other actual current table
by shape, dtype and bytes. Unequal tables refuse in both development and
certified modes; generator names and profile identity are not the criterion.
Both A4 readers probe native FP4 MMA on the target CUDA device.
They cache the result by device index, compute capability, Triton build name and version.
The uniform span-two reader includes every point bit in the tile index limit.
Grouped span-two dispatch requires one output row per token identifier.
The grouped wire reader requires contiguous expert offsets and route identifiers.
The grouped kernels compute each stacked expert base with a 64-bit product.
Dense and grouped A4 kernels use 64-bit row offsets for activation codes, activation scales and output.
In `kernel_a4_wire`, `_a4_wire_gemm_kernel` also widens its scale-nibble group-by-row product to 64 bits, and `_wire_dump_kernel` widens its element index, code and scale extent bounds, and nibble index to 64 bits.
The quality helper takes `--quality-structure` and
records each actual served recipe and encoder byte count independently.
This reader admits served fourteen-bit WINDOW and research twelve-bit WINDOW.
Other WINDOW widths remain refused. The D41 image wrapper resolves actual Docker facts and
routes digest/pin identity drift through `tessera.dev_mode.seal_check`: default
development mode stamps and continues; explicit certified mode retains the
identity refusal. Unavailable images, invalid shapes/rates and packed-byte
bounds remain refusals in both modes. The actual resolved image declaration
is carried into the measurement container; this does not alter serving policy.
Serving does not import this reader. No encoded bytes, serving recipe, format
menu, pin, default or admission gate changes. Existing uniform reader
measurements and immutable allowability tables remain unchanged.

Re-stamped 2026-10-07 for issue #1007 and the packed T4 arithmetic contract.
The bound owner separates scalar validation from arithmetic terms before the
contract correction. The conditional allowance and measurement paths do not
change. The bound interface now refuses lengths outside the reader's 128-column blocks.
It also refuses invalid operation counts and precision terms.
The v4 receipt exposes unit roundoff, actual tile count, and every unproved
native, reference, normalization, magnitude, and intermediate-domain assumption.
Both arithmetic qualification fields remain false.

The complete derivation is in
[`tessera-serving-and-moe-contract.md`, section 17](tessera-serving-and-moe-contract.md#17-packed-t4-arithmetic-contract-2026-10-07-issue-1007).
It separates represented-operand arithmetic from quantization error.
It covers signs, cancellation, exact zero, scale domains, legal lengths,
overflow, subnormal behavior, and the fused library's bfloat16 boundaries.
The native specification states at least single precision for accumulation.
It does not supply the local inequalities or internal reduction depth that the gamma theorem needs.
The positive float64 magnitude contraction also has an explicit conditional model.
Finite diagnostics cannot replace these missing facts. Byte-exact code and
scale checks remain independent. No serving default, threshold, pin, or row changes.

Re-stamped 2026-10-07 for the targeted native four-bit arithmetic probes.
`experiments/t4_code/fp4_arithmetic_attest.py` issues the actual block-scaled
E2M1 instruction through a standalone CUDA probe. It retains exact input
bytes, output bits, rational references, alternative models, source, and compiler context.
`tessera.arithmetic_models` is the pure-stdlib leaf module owning the per-instruction accumulation error registry (`ARITHMETIC_MODELS`), the shared platform-token rules (`GFX_ARCH_RE`, `cuda_capability_token`), the single shared RDNA receipt validator (`validate_rdna_wmma_receipt`, also imported by `tests/csrc/check_rdna_wmma_arith.py`, enforcing exact top-level, kernel, and probe field sets plus optional `expected_source_sha256` verification), and `require_silicon_arithmetic_receipt`; `tessera.fp4_arithmetic` re-exports those symbols and owns `derive_model_bound` (forwarding optional `expected_source_sha256`), the device refusal, and the atom-derived diagnostic bound.
NVIDIA Blackwell `sm_121` retains its 36-bit 64-product block-scaled FP4 atom model (`sm_121.mma.mxf4nvf4.v1`, `ATOM_ERROR = 65*2^-35 + 2^-23`) untouched alongside the existing `derive_attested_fp4_bound` and packed-stock helpers; `require_silicon_arithmetic_receipt` binds `sm_121` receipts to `device.compute_capability == [12, 1]` and positive CUDA `driver`/`runtime` integers.
AMD RDNA silicon models live beside it under `tessera.rdna-wmma-arith-receipt.v1`: `gfx1201.wmma.rne.v1` separates 2x8-group FP8 WMMA (`gfx1201.wmma.rne.v1:fp8_fp8`, `group_error = 9*2^-24 + 2^-23`, `atom_error = (1 + group_error)^2 - 1`) from 4x4-group folded-FP16 and BF16 WMMA (`gfx1201.wmma.rne.v1:folded_f16`, `gfx1201.wmma.rne.v1:bf16`, `group_error = 5*2^-24 + 2^-23`, `atom_error = (1 + group_error)^4 - 1`, 25 alignment bits, symmetric RNE, and exact 3,360-triple cancellation masks), while `gfx1151.wmma.ones_complement.v1` models RDNA 3.5's asymmetric one's-complement negation bias and unnormalized `e_a + e_b` alignment (`gfx1151.wmma.ones_complement.v1:folded_f16`, `:f16`, `:bf16`, `atom_error = 2*2^-23`) (#1841).
Because `tessera.rdna-wmma-arith-receipt.v1` carries no `float32_multiply` or `bfloat16_conversion` boundary probes, `derive_model_bound` refuses `output_scale` and non-`float32` `output_dtype` on RDNA models.
The six required properties and the operand-layout controls must pass.
The device gate also requires kernels parent review and independent review.
All emitted reports keep `arithmetic_qualified` false before those reviews.
The probe suite does not change serving defaults, pins, row admission,
the conditional reader allowance, or any live measurement path.
Section 17.7 of the serving contract gives the model, derivation, and limitations.
The actual scalar output operations have separate targeted probes.
The qualifier refuses an untested physical device. Each device has its own evidence.

Re-stamped 2026-10-08 for the corrected complete stock-reference comparison.
Targeted device probes cover rendered-activation division, stored-ratio formation,
single-precision library multiplication, and positive double-precision magnitude contraction.
The CUDA 13.0 PTX contract supplies double FMA precision for the four-term tensor block.
Its whole-dot magnitude budget is K roundings, not an inferred 53-bit alignment screen.
The complete bound has no fitted multiplier or empirical floor.
Every stock bound and qualification call requires its actual shape before all operation counts.
The owner refuses inconsistent contraction lengths, unknown shapes, kernels, and block models.
The original dense and grouped correctness callers use this complete stock API.
The corrected API also passes retained-output audits from both physical devices without a device replay.
Arithmetic qualification remains false before both required reviews.
Complete fused-network and two-device arithmetic qualification remain outside this claim.
Section 17.8 gives the normative derivation, corrective controls, and retained device receipts.

Re-stamped 2026-10-10 for issue #1182 and the packed-stock acceptance gate.
`tessera.fp4_arithmetic.require_derived_stock_qualification` refuses any allowance
outside a derived packed-stock bound receipt for the measured device. A fixed
tolerance carries no bound schema or device evidence and never qualifies.
`check_packed_stock_arithmetic` runs this gate on its derived receipt before it
compares. Qualification requires whole 64-column atoms. Packed-stock receipts
also require whole 128-column blocks. The verifier reconstructs the FP64 kernel
contract and the exact stock bound. These receipts keep both qualification flags false.

Re-stamped 2026-10-06 for issue #1002 and the CEO 09:50 bounded diagnostic
directive. Two explicit opt-in scopes extend the existing managed rank
lifecycle: `WINDOW_MODE=investigate-eager-control-2048` runs only two fresh
both-rank all-OFF blocks; `WINDOW_MODE=investigate-eager-piece-major-2048`
then runs a fresh matched OFF comparator and piece-major alone. Each native
gang is priority -10 and bounded to 1800 seconds total, including the existing
180-second cleanup reserve. Peer admission is bounded to 120 seconds within
that same lifetime. No D42 or campaign release wait precedes publication.
The resident A8S/socket/TP2/eager/L2048/c1, maximum batched tokens 4096 and
one speculative draft token contract is unchanged. Every block retains all
eleven responses (one warmup and ten timed), 128 completions, initialization
seed zero and explicit request seeds zero through ten. Decode-once and KDA
split stay OFF throughout the piece-major phase.
An OFF/OFF mismatch is retained as serving nondeterminism, not a blanket
prohibition on lever measurement. Actual matched OFF request durations and
observed selfvariation are recorded before ON; these finite observations
are not a confidence interval or numerical quality-equivalence proof. The
unchanged streamed client has no requested numerical quality observation:
decoded text, termination and usage cannot supply a logits-based tolerance.
Piece-major OFF and ON use the existing separate profile instrument and
both-Spark Netdata power collection; missing profiles, power or effective
path evidence cannot establish a performance/default-on claim.
Native member rows declare their complete actual input manifest and the
existing stage/RAM-auto/shared-residency options. The local rank reuses
`DeclaredInputs` (digest-checked reads of a declared `tessera.declared_inputs.v1` record on the shared mount) to hold complete-file descriptors;
Docker mounts those descriptors read-only over the original artifact paths.
There is no bulk origin fallback or new cache. Held descriptors are closed only
after exact owned containers and GPU descendants are physically empty. Both
diagnostic scopes enable the existing eager route-trace counters.
The existing graph observer is extended only in these diagnostic scopes to
count the actual `routed_fused_forward` word-layout boolean, library, mode,
token count and block-row value. It reuses the existing histogram, serving
predicate and writer; runtime source, kernel arithmetic and ship defaults
are not changed.
Recorded artifact digest, data-manifest filename and preregistration runtime
labels use the existing D32 seal helper: development mode stamps and continues.
Actual current paths/ranges/population, protocol/timing facts, complete-file
type/length, SDK byte integrity, resource caps and owned cleanup still refuse
invalid input in every mode; mixed dictionaries do not turn those facts into
provenance stamps.
The 107 GiB start gate, 900-second headroom wait, 104 GiB host/102 GiB GPU
subset caps, strict one-Hertz below-two-GiB guard, exact owned cleanup, byte
integrity and paired-rank comparability remain unchanged. The same entry
point must pass a fresh CPU PrismaBuild preflight after source/argument
changes. The existing full 33-output ship gate, quality gates, defaults and
serving pin do not change. See [archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/RUNPLAN-artifact.md](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/RUNPLAN-artifact.md).

Historical v1/v2 policy, re-stamped 2026-10-06 for issue #989: `tessera.rung_allowability` is the
pure-standard-library, non-serving owner of measured-rung table and index
semantics. `validate_index(index)` and `validate_table(table)` return the
input or raise `ValueError`; `admit_rung(table, *, format, kernel_build_id,
rung, scope=None)` returns `allow`, `wait`, `hold`, `excluded`, `unsupported`
or `failed` with a reason. Missing measurements wait. A measured rung requires
all declared kind/shape/M cells, actual compiler/geometry evidence and a
completed CPU screen of sampled expert weights. Exclusion requires supported
adjacent-higher dominance at every paired cell; quality anomalies hold
independently. D41 keeps balanced routing at every requested M and the existing
recorded routing at M=2048/4096 in its full 20-cell scope. Immutable earlier
16-cell scopes stay historical; missing recorded cells leave rows pending.
Tables and schemas are mirrored at `/mnt/shared/fleet-ceo/rung-allowability/`
with safe index-root-relative version paths. The table does not mint runtime
cells or replace export/serving gates; no serving pin or kernel default moves.
A changed decode path or build leaves its affected rows pending until those
cells are remeasured before the next allocation. Untouched rows may inherit
explicit measurement lineage; this is evidence coverage, not a new identity
seal, freeze, re-seal ceremony or permission to reuse changed-path timings.

Re-stamped 2026-10-06 for D41 body-aware metadata: new tables use
`fleet.rung_allowability.v2` and new indexes use
`fleet.rung_allowability.index.v2`. The same non-serving canonical API
explicitly reads immutable v1 history with its exact original fused-WINDOW
semantics. V2 records body, decoder owner and execution scope per actual
cell, because routed E2M1 sub-cap recipes are TCQ while dense recipes are
WINDOW. Raw fused WINDOW keeps positive window/stage/slot and exact compiler
facts. Compact WINDOW and TCQ record an explicitly absent WINDOW word ring,
not positive placeholders. Native TCQ records real plane shapes/bytes,
memory/span/arity, history lookup and native block/scale geometry; Triton
register/spill/shared counts do not become fabricated ELF stack/local bytes.
Native TCQ requires the exact seven owner planes with element-size/shape byte
identity. Every non-POINT plane is nonempty; POINT is empty if and only if
the actual field width is zero. Version-two quality is bound to the actual encoder format, grid,
arity, rung, structure and recipe; missing scope remains unmeasured.
Unknown bodies/owners or missing facts refuse. Quality, anomaly, paired-mean,
coverage and adjacent-higher witness rules are unchanged. Current index
selection advances only after the consumer explicitly supports v2; earlier
schemas, tables and T8 versions are never rewritten. This metadata correction
requires no GPU timing rerun and grants no serving/default/pin promotion.
Reattesting existing quality scores reads the supplied stored bytes. Their
recorded output pathname is run identity: the existing D32 `seal_check` stamps
and continues in dev mode, preserving the original refusal in certified mode.
Executed producer/grid/rung/recipe and exact encoder-byte checks remain
numerical validity refusals in both modes; no archive or score recomputation
is triggered by relocating stored data.

Re-stamped 2026-10-06 for issues #989 and #750: the D41 geometry harness
also parses the scalar BF16 producer axis at true q256 step one (256–4096).
Its finite BF16 table follows the exporter's actual 14/15/16-bit window recipe,
with BF16 activations without activation scales and FP32 row-scale epilogue math.
Above the fused specialization's bounds it measures the existing public
compact projection constructors and records their independent serving-intake
rate refusals. These are measurement scopes, not newly qualified serving
cells. The terminal WINDOW recipe is not replaced with a BF16 passthrough
reference. Missing timings, compiler resources or actual sampled expert
quality leave the versioned table rows pending; no T8 timings are inherited.

Re-stamped 2026-10-08 for issue #1014: the impacted-test selector retains the
accepted unnamed-base limit (#148).
A directory read with no nameable base states no dependency when its module executes no source.
The selector reports each such site under `unnamed_directory_reads`.
The text receipt prints the same sites.

`docs/reports/unnamed-directory-reads-1014.md` classifies all 169 sites that
`select()` reported in 115 modules on base `83a1f38c4965`.
The classes contain one nameable base, 103 runtime bases, 28 external box reads,
37 temporary test reads, and no recognizer false positives.
The report records reverse module and test counts for all 35 runtime-base modules with test consumers.
An imported module's source path remains runtime state, not proof of this checkout's path.

Literal tuple, list, and set elements now supply separate loop-variable alternatives.
This correction names the conftest's three import roots without a parameter guess or a scalar sequence conversion.
After that correction, `select()` reported 114 modules and 168 sites.
The equality-population repair adds one class-2 runtime-base read:
`graph_equality.load_arm(directory, arm)` enumerates caller-supplied receipt
evidence to reject extra raw cases as well as missing ones. Its base is not a
fixed checkout path. The selector continues to report the site without guessing
a dependency; the census test accounted for that justified increment
by raising its ceilings to 115 modules and 169 sites (current limits are 116 modules and 168 sites; see the Bazel gate section below). The census report records the new
site separately from its historical baseline.
The merge-base smoke on master `572539ad224c` confirmed the same census and all 35 runtime-module consumer counts.
The report records its PrismaBuild action and source evidence.
Refused bases and source loaders retain their conservative selection.
External box globs and temporary test fixtures do not gain unrelated tests.
No wire, recipe, serving contract, numerical rule, or performance default changes.

Re-stamped 2026-10-06 for PB1496: the impacted-test selector no longer treats a
`.md`, `.txt` or `.rst` change as proof that an unknown loader did not read it.
A module that executes source and opens a path the resolver cannot name may read
any file, so its consumers are selected for a prose-only diff, and a conftest
that reaches one forces the full population, as a non-inert suffix already did.
On this tree a docs-only diff selected 79 tests before and about 355 now.
Selector infrastructure only: no wire, recipe table, serving lane, plugin
contract, numerical path, residency or performance default moves.

Re-stamped 2026-10-06 for PB1496 (glob): the impacted-test selector treats
`Path.glob`, including its `**` spelling, as a directory-wide read like
`rglob`, so an added, deleted or renamed member of a globbed directory selects
the tests that read it. Before, a deleted member of a glob that reads its
matches, an added, deleted or renamed member of a names-only glob, and every
change under the recursive spelling gave verdict `none`. Review of the same
change added the aliased spellings and the patterns that leave the receiver
(`../data/*.md`, a link to another directory). Selector
infrastructure only: no wire, recipe table, serving lane, plugin contract,
numerical path, residency or performance default moves.

Re-stamped 2026-10-05 for issue984: opt-in
`WINDOW_MODE=ship-eager-levers-4096` adds eager4096_off/eager4096_on at the
same MNBT4096, through the existing pair-table/row validator from issue980.
Both ranks receive explicit decode-once, KDA-split and piece-major values;
OFF disables all three, ON must enable at least one. The existing Window4,
4096-to8192 and graph pairs, defaults and D30 guards/caps are unchanged.
The new eager pair hashes decoded UTF-8 output plus length termination for
all 33 frozen requests per arm (one warmup and ten timed requests at each of
L512/2048/8192). ON writes an exact full-population comparison and refuses
any mismatch before its profiles. This is neither token-ID/logit equality
nor a KL/quality/ship gate. Frozen 2db flag-reader CPU controls establish
selector reachability, not executed CUDA kernels or served activation;
actual ON profiles must still demonstrate the selected paths.
Parent Sol and D5 exact-head review precede any served gang.
See [archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/RUNPLAN-artifact.md](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/RUNPLAN-artifact.md).


Re-stamped 2026-10-05 for issue980: opt-in `WINDOW_MODE=ship-graph-2048`
selects [archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/plan-graph-ship.txt](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/plan-graph-ship.txt): graph2048_off
then graph2048_on at the SAME MNBT2048, A8S/socket/TP2/resident/c1 and the
unchanged release graph compilation flags. Each row explicitly declares
decode-once, KDA-split and piece-major env; the first disables all three,
the second enables at least one. No caller environment supplies a missing
lever, and both ranks receive that row's exact values. The single pair
owner now covers eager and graph benchmarks without extending their rosters.
Graph arms reuse the frozen October5 L512/2048/8192 timing population and
manifest-declared profile order, rank1 client, both-rank profile verification
and both-box power collection. Their window/invocation schemas and graph
labels are distinct from eager, and this c1 benchmark is not the c4 graph
equality/replay receipt. Graph-control, Window4, ship-eager and all D30
107 GiB/900s/1 Hz dual-rank strict <2 GiB/104 host/102 GPU caps stay unchanged.
Exact producer parent/D5 and runtime reviews still precede any gang.
CPU selector qualification grants no graph compatibility, lever publication,
performance, quality, ship or serving-pin claim; runtime route refusals remain.
See [archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/RUNPLAN-artifact.md](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/RUNPLAN-artifact.md).

Re-stamped 2026-10-05 for issue968: the separate opt-in
`WINDOW_MODE=ship-eager-4096-8192` selects only
[archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/plan-eager-ship-8192.txt](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/plan-eager-ship-8192.txt), eager4096 then eager8192.
It reuses the existing A8S/socket/TP2/resident/c1 timing/profile lifecycle,
rank1 client, artifact/client controls and exact executing-code parent/D5 reviews.
The graph-control default and Window4's eager2048/4096 pair remain unchanged.
The D30 107 GiB start predicate, 900-second wait, 1 Hz strictly-below-2 GiB
dual-rank abort, 10-second kill grace, 104 GiB host and 102 GiB GPU-subset caps
are unchanged. CPU selector/protocol qualification is not 8192 fit, throughput,
quality, ship admission or a serving-pin claim; only a later admitted leg can
measure those. The independent merged-code 4096 leg need not wait for this selector.
See [archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/RUNPLAN-artifact.md](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/RUNPLAN-artifact.md).

## Routed expert-class storage and execution

Every routed scheme now requires `expert_ids[storage_slot] = original_global_id`
and `expert_classes`: sorted nonempty contiguous `[start,end)` partitions of the
whole expert population, carrying the complete gate/up/down rung profile. The
map is an integer bijection, with original ids ascending within each class.
Uniform layers write the identity map and one class. There is no old-artifact
reader, implicit map, version shim or default-off WINDOW serving path.

`expert_classes.py` owns map/profile normalization and class construction.
The producer accepts stack plans with `unit_q256` keyed by canonical original
projection name without `.weight`. It writes class-ordered checkpoint wires
and storage-indexed group rung matrices. Export-record `tensor`, `source_tensor`,
`source_slice.expert` and `expert` retain original-global coordinates;
`storage_expert` and `wire` name emitted storage. For NVFP4 routed stacks,
`export_serving.py` derives donor `input_global_scale` lookup keys from the
logical `expert` coordinate and writes each sidecar `input_global_scale`
tensor beside its storage `wire`. Explicit-plan validation maps
stored declarations back to the original plan. Source tensor slicing and each
unit payload/container remain unchanged.

Before any encode, native WINDOW geometry is checked by the runtime-owned shape
predicate on the source and every requested fit-TP rank. Gate/up must have the
same derived serving schedule and tile geometry; down may differ. Existing
servable one/two-run schedules are retained. Invalid geometry or gate/up
pairing is refused by field; only an explicit unservable screen can continue,
with its refusal recorded. Research inputs cannot bypass native geometry.

E4M3 and BF16 WINDOW serving use one `FusedRoutedWindowMoE` native owner.
The loader consumes storage-named wires into the exact rank-local
flat axis, builds one int32 original-to-storage inverse at load, and remaps
router ids once per invocation without reordering weights or top-k positions.
The layer's EP `expert_map` remains EP-owned and is not rewritten.
The native WINDOW builder refuses expert bias before it binds or loads the layer.

Each class projection must hold every padded tile for every expert.
BF16 and E4M3 tiles cover 512 weight rows. E2M1 tiles cover 512 pairs of weight rows.
The loader checks expert starts before it writes the priced int32 word offsets.
Experts with the same run counts and strides can place high-rate columns at different positions.
Each expert supplies its own permutation.

Class projection views alias retained words, scales and initial-state planes.
Composed tables, run pairs and descriptors are prepared once.
The adapter retains two int32 zero seeds per class. Each mixed-class invocation takes private counter storage.
For mixed layers, each replay sets its class counters from the live route prefix.
No host route-count read occurs. Fixed full-SM grids use two load-time streams, with fork/join events, an empty scale tensor and a per-adapter host lock (`_DispatchResources.lock`).
`dispatch_class_projection` holds that lock across host submission from the `ready` record through the `finished` caller waits ([issue 1812](https://github.com/RobTand/tessera/issues/1812)).
It adds no device sync and allocates no streams or events, preventing concurrent host threads from overwriting shared `ready` or `finished` events.
Gate/up joins precede activation quantization. Down joins precede the fixed-order token reduction.
`routed_window_op` registers `tessera::routed_window_classes`. Its dispatch resources
and routing tables live in `routed_class_dispatch`. The registry retains no weights.

For one class, the loader binds the complete stack to the direct old native launch.
Each direct launch takes its claim counter from the routing (`_Routing.claim`), which the native worklist zeroed in the same stream.
A routing serves one launch per mode. A second claim of a slot is refused by name, because a spent counter claims no items.

**Native route worklist (tessera#2412).** On CUDA, the LUT window, E4M3, value and E2M1 bindings build the routing tables with one launch, `route_worklist` in `routed_fused_window.cu`.
The launch writes the offsets, the stable expert sort of the routes, their fp32 weights, every declared width's item prefix and two zeroed claim counters.
It replaces the per-layer chain of fills, `scatter_add_`, CUB scans, the stable sort, gathers and copies, and the two seed copies of the uniform launch.
One CTA counts each expert, scans the offsets and each width's prefix with one warp each, then places the routes chunk by chunk with `__match_any_sync` ranks.
Each thread loads its route of the next chunk before it places the current one, so a chunk takes two barriers and no global load waits between them (tessera#2550).
The torch body of `_routing_tables` is the bitwise reference: `tests/test_route_worklist.py` compares every plane, `rw_sorted` through its int32 view, in eager and in graph replay.
CPU routes, HIP and bindings without the entry (register-direct, RDNA) take the torch body. `tessera::routed_window_classes` (the mixed-class custom op) also keeps it.
The worklist serves up to `WORKLIST_EXPERTS_MAX` = 1228 experts: the shared memory a block takes without an opt-in, at 40 bytes per expert. A layer with more experts takes the torch body.
The uniform forward does not read class tables or class-prefix starts, and it does not fork dispatch streams.
The mandatory artifact metadata and inverse remap remain. The decoder and resident byte price do not change.

The paired-K32 numeric observer wraps the loaded uniform binding used by the production owner.
It records gate/up and down-route outputs only for that binding.
It restores the launch before profiling, independent reference execution, or any error return.
The CPU regression calls the production owner with controlled native primitives, not the retired dispatch seam.
That CPU proof does not qualify CUDA arithmetic, serving or a paired build.

`routed_class_dispatch.py` schedules the live work intervals on the dispatch streams.
A load-time kernel binding supplies superblock rows, work units per
superblock, activation operands and the native launch. The factor includes
output tiles and K parts; the dispatcher never derives it from a kernel tile
constant. The launch receives full device prefix/route vectors and absolute
expert bounds. Its claim counter is optional. Kernel payloads may describe
one or several classes, including per-expert rates and absolute word offsets.
Packing permutations, K-part scratch, sentinel activation rows,
grid and shared memory belong to kernel code.
The route builder reads every requested mode and span width from the bound kernel.
It builds each device prefix from one count vector before the stream fork (on CUDA, in the native worklist launch).
The prefix owner has no 64/128 restriction; a BM8 binding needs no routing override.

The common execution registry names the mixed class operation and the uniform Python entry for both WINDOW families.
All current pairs remain experimental and have no served qualification cell.
The uniform entry retains the current class decoder label, distinct from each historical qualified pair.
Historical compact and fused receipt identities have a separate qualification table.
Both tables use the same axis filter. A historical receipt cannot qualify a current class or uniform operation.
The offline Step4 consumer reads the same current execution registry.
It checks actual operations and module populations, not served qualification cells.
Historical R5 replay uses the qualification registry. It does not rewrite archived operations.

The D41 class benchmark replaces its preparation owner with the retained native owner before timing.
`resident_bytes` counts that owner and the production inverse by backing allocation.
`preparation_storage_bytes` names the load owner and its original inverse separately.
Preparation and production storage overlap; their values must not be added.
Raw old-pure uniform rows are diagnostics, not the production acceptance control.
The matched D41 panel compares the pinned master production adapter with the PR production adapter.
It calls `PackedWindowMoeBundles.adapter`, `native_call` and `FusedRoutedWindowMoE.__call__` in separate source-isolated processes.
Weight and routed-input bytes must match. The PR boundary retains its identity inverse before the native call.
The event timer is `bench_t8r.time_events`; input copies and source construction are outside its samples.
The panel covers uniform R512/R768/R1024 at M1/M2048, eager/graph, and both F/R arm orders.
It reports both arm spreads. The conditional fast-path criterion uses their larger measured relative F/R spread.
The source snapshot advertises the pinned master ref; each arm retains a separate extension bank and project declaration.
These rows qualify no rung, serving behavior or kernel default.

The D30 class harness checks the owned process group after launcher exit.
It sends SIGTERM, waits up to five seconds, and sends SIGKILL if group members remain.
Its final cleanup uses the same path after a memory read fails.
Process-group proof does not qualify Docker workload termination. PrismaBuild issue 1599 owns the shared signal relay.

Mixed layers bind `_LutClassKernel` and call the unchanged CUDA decoder on two streams.
Uniform layers bind `_UniformWindowKernel` and use the direct native launch on the caller stream.
Register-direct remains a separate build. Its mixed dispatcher interface does not change.
It can supply M+1 activation buffers with a zero final row and scratch indexed by absolute work unit.
A later single-launch dispatcher can replace this dispatcher only after its speed matches or exceeds it.

Successful native-owner retirement drops preparation-only offset/rate/code
metadata. Residency charges actual distinct backing storage: selected table
dtype, retained rank-local planes, run pairs/descriptors, 4 bytes per expert
for the inverse and 8 bytes per class for counters. Source approval and CPU
export/read/accounting checks are not GPU serving or quality qualification.
Uniform eager/captured bit parity, changed-routing replay and full-plugin
loading are device proof obligations. No serving pin, allowable-rung/contract
row or seal is promoted here; live measurement source/artifact pins stay fixed.

Standalone CPU stock and selected decoders remain reference controls, not a plugin fallback.
The production D41 harness calls the native owner and records the mapped production boundary.
Only mixed layers use the opaque operation.
Heterogeneous timing comparators are explicit pure-control interpolations, never claimed mixed single launches.

Re-stamped 2026-10-05 for D32 dev-mode run-identity seals in the managed
window (Rob: sealing off until further notice). Dev mode is ON unless
`PRISMAQUANT_DEV_MODE` is exactly `0`; the run-identity comparisons in
`experiments/graph_attest_702` go through the existing
`tessera.dev_mode.seal_check` and, on a mismatch, print one `[DEV-MODE]`
line and continue with the stored data instead of refusing:
`require_producer` keeps its signature and returns the stored expected
producer digest without Git or digest computes in dev, `producer_sha`
reports the stored `PRODUCER_SHA256` (or `NOT_COMPUTED`) instead of hashing,
and the `inputs`/`prepare`/`submit`/`preflight`/`run_rank` provenance,
source-hash and frozen-control drift comparisons stamp rather than refuse.
The restamped memory-policy value comparison against the running policy is a
seal: it stamps in dev and refuses certified. Unchanged in both modes: the
exact executing-code parent/D5 review (submit compares every executing-code
root's HEAD with the reviewed head), the `inputs.json`
`GRAPH_WINDOW_INPUT_SHA256` and memory-policy SHA own-byte integrity, PB
claims/nonces/action keys/owned
scope, the OOM floor and disk admission, the manifest resource/safety fields
and every format gate. Dev mode adds no release gate: no recompute, archive,
re-seal, re-pin or identity-proof packet is required or performed for
identity drift, and no format pin or serving default moves. Regressions:
[archive/flux-migration/R-CONTESTED/tests/test_graph_attest_producer_identity.py](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/tests/test_graph_attest_producer_identity.py) and
[archive/flux-migration/R-CONTESTED/tests/test_graph_attest_headroom_preflight.py](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/tests/test_graph_attest_headroom_preflight.py). See
[archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/RUNPLAN-artifact.md](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/RUNPLAN-artifact.md).

The optional graph-control `BATCH_KL` recipe declaration is retained in window
inputs and forwarded to both native action environments for rank startup's
configuration comparison. Submission recovers the exact declaration string from
both prepared manifest rows, independent of the submitting shell, and checks it
against the parsed inputs without weakening the full manifest seal. At the
existing live `LocalArm.probes` seam,
collection currently refuses: no owner-supported live TP2/MTP1 target-model
attachment handoff is available.
It does not invoke an isolated scorer, launch another serve or disable MTP.
Collector exceptions use the native coupled-abort and owned-cleanup lifecycle.
After graph-receipt creation, [archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/window_driver.py](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/window_driver.py) `--bind-batch-kl ROOT
--graph-receipt PATH` (with the existing plan argument) writes a separate
`batch-kl-manifest.json`. The binder rehashes retained raw/result bytes, compares
all three arms against prepared inputs and both native members, and requires
replay managers for both native ranks before rerunning the existing
equality/per-rank replay gate. A completely omitted rank cannot evade that gate
at this binding boundary. Regressions reuse the normalized fixture in
[archive/flux-migration/R-CONTESTED/tests/test_graph_attest_batch_kl_binding.py](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/tests/test_graph_attest_batch_kl_binding.py). This is binding validity, not
scientific KL qualification; the graph receipt and its exclusions remain unchanged.
Production remains unqualified until the existing scorer owner supplies the
missing capability. The reconciled handoff disposition, configuration and
normal workflow are in [archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/RUNPLAN-artifact.md](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/RUNPLAN-artifact.md).

Both live TP2 ranks must agree on image, source digest and config digest before
either local launch, in dev and certified modes alike. This is execution
comparability, not recorded-versus-running identity; mismatched gang halves
fail both ranks without starting a server or emitting probes. Regression:
[archive/flux-migration/R-CONTESTED/tests/test_graph_attest_window_scenarios.py::test_mismatched_rank_preflight_refuses_before_either_launch](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/tests/test_graph_attest_window_scenarios.py).

Re-stamped 2026-10-05 for issue959 (D30 Window4 107 GiB admission and dual-rank
memory abort). The Window4 per-host `MemAvailable` admission predicate moves
from the historical 114 GiB to **107 GiB on both hosts** — the retained
conservative hybrid model/KV estimate **98 GiB**, plus the explicitly
unmeasured graph/host allowance **6 GiB**, plus reserve **3 GiB** — while the
old 114 GiB predicate and its sampled 16 GiB floor belong only to the immutable
b5 run recorded under them. Historical derivation is documented in
`/home/rob/fleet/inventory/kernels-window4-headroom-equation-packet-20261005.json`
(SHA-256 `1a28bff770790a09b0df4573d46acf31e44aa12c6118cf31b9a32a279ffdb4f8`).
The 98 is derived, not
measured: the larger of the two 94.4/96.1 GiB hybrid estimates plus the
1.625 GiB KV uplift from 384 MiB to 2 GiB per rank, rounded conservatively up;
those hybrids come from the graph arm's MemAvailable ready drop and the eager
L512/c4 transient-KV assumption and are not measured 384 MiB peaks. Engine RSS
and context sizes were never recorded; cgroup charge, MemAvailable and GPU-used
quantities overlap, so no naive sum of them is a measured decomposition. The
104/102 GiB per-arm caps, the 900-second bounded headroom wait and the
model-start recheck are unchanged, now against the 107 GiB bar. A new 1 Hz guard
samples whole-box `MemAvailable` while the window runs: strictly below 2 GiB on
either host fails both exact-owned ranks. The local comparison precedes shared
queue/journal work; exact-owned TERM starts before peer publication and the
immutable first FAILED marker precedes any termination grace. Secondary stop
or persistence errors never replace the original trigger. SIGKILL follows
10 seconds if needed; a shortened deadline still dispatches exact-owned KILL
through a bounded five-second cleanup-only control, never renewed model work.
The rendezvous itself is not
terminated, and both ranks record a failed-cleaned acknowledgement so an early
failed-rank exit cannot cause a native withdrawal that shortens the peer's
10-second grace. A sampled guard is not continuous immunity.
The acknowledgement loop rechecks the peer claim, exits on peer death and keeps
a five-second broker-stop margin. Missing physical custody remains explicit.
[archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/window_driver.py](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/window_driver.py) `--prepare` emits `rdv/memory-policy.json` once and binds its
SHA into the submitted inputs; each rank emits
`rdv/memory-samples-rank<N>.jsonl` and `rdv/memory-summary-rank<N>.json` —
baseline, minimum, raw samples and counters kept so a future window can measure
the 6 GiB allowance, not a measured RSS decomposition — and the Envelope
outcome carries the termination list with container termination evidence.

`Envelope._terminate` retains the original work failure when its final
`Popen.wait` times out after SIGKILL (#1053).
Each termination record includes `reap_timeout_seconds`, `reap_timed_out`,
`returncode` and `ended_unix`, including a delayed reap.
The existing reap bound remains 0.01 to one second, limited by the absolute deadline.
A null return code does not prove process exit.
Signals still target only the process group that the Envelope created.
The PB worker retains final responsibility for physical scope cleanup.

The real-child regression awaits asynchronous death within its unchanged 9.5-second elapsed limit.

Protected sysctl, ARC, cache and service settings are untouched. This mints no
performance, fit or pin claim; old producer approvals do not transfer, and pool
review must check both the derivation and the guard against the exact new
producer head before one fresh native gang. See
[archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/RUNPLAN-artifact.md](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/RUNPLAN-artifact.md).

Re-stamped 2026-10-05 for worker surface-share publication before completion.
The ordinary session-finish hook writes the named worker share after finalizing
its source identity and before xdist reports that the worker finished. The
controller still publishes the aggregate from terminal summary; schema version
three, population roles and retention of earlier runs are unchanged.

Re-stamped 2026-10-05 for issue953 (CEO-authorized bounded preflight headroom
wait, Window4). `LocalArm.preflight` now calls a shared `LocalArm.headroom`
step before every arm, graph and eager alike: it waits at most 900 seconds for
`MemAvailable` to reach the unchanged 114 GiB predicate, polling on the
existing `run_rank` cadence with the live guard checked every poll, capped by
the existing `Envelope.remaining` lifetime (cleanup reserve and any tightened
absolute window). A ready wait rechecks envelope and bound after the guard; an
expired bound raises the original unchanged refusal text, and the 16 GiB floor
still refuses inside the wait. One terminal wait report per call (threshold,
bound, initial/last GiB, wall/monotonic times, every exact sample, and reason
`ready`/`headroom_timeout`/`lifecycle_cancelled`/`deadline`/`error`) is appended
to `rdv/headroom-preflight-rank<rank>.jsonl`, persisting through refusal,
cancellation and deadline; a failed reading retains unknown values rather
than inventing availability. The actual model-start boundary rechecks the
same 114 GiB bar after source checks and the peer barrier, recording its
per-arm synchronous sample before any container work. No threshold, floor,
cache/KV/shape, artifact, runtime, client or container semantic moves. The
unchanged 104/102 GiB per-arm demand caps and every existing
admission predicate stay exactly as they were: this wait is a bounded
predicate-satisfaction wait, not a new admission mechanism, and it mints no
114 GiB admission, no performance or fit evidence, and no transfer of the
historical frozen producer's source approval. Deterministic regressions live
in [archive/flux-migration/R-CONTESTED/tests/test_graph_attest_headroom_preflight.py](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/tests/test_graph_attest_headroom_preflight.py); the below-to-ready
regression fails before the change, which refused below threshold instantly
with no wait report. See [archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/RUNPLAN-artifact.md](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/RUNPLAN-artifact.md).

Re-stamped 2026-10-05 for issue946: the merged PR943 finite local-rank recipe
adds only the distinct `window4-eager-2048-4096` A8S/socket/TP2/c1 benchmark mode.
The default c4/MNBT2048 eager/graph/eager equality population and refusal stay
unchanged. Window4 binds the public2dbac191/v56 runtime, corrected reviewed PQ2264
candidate, full authenticated A8S inventory and exact October5 EXL3 client and
profile bytes. One published two-half exclusive campaign retains ownership,
deadline, physical floor and cleanup. PACT prices run while the recipe qualifies;
PrismaBuild priority10 host election fences lower-priority prices when the pair
is published, without a caller-manual drain or retired D28 supply-cap gate.
The complete census refuses another managed pair/invalid ownership, not prices.
Real CPU cgroup sampling/pinned-image parser checks and per-rank profile
verification precede actual fit/speed evidence. Those require served requests,
per-rank memory, matching
profiles and both-Spark Netdata coverage. No default, serving pin, format,
scientific gate, graph receipt, ship artifact or performance claim is promoted
by this source change. See [archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/RUNPLAN-artifact.md](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/RUNPLAN-artifact.md).

Re-stamped 2026-10-05 for local disk admission of the container suite cache.
The shared container owner refuses known network filesystem types before
building a container command, creating its cache or launching it. The
merge-suite coordinator calls the same rule before submitting either arm.
The native mount-provenance owner resolves the deepest mount covering the
cache's nearest existing parent. Same-path mount stacks follow mount and
parent identities to their visible top, so a network mount above an automount
is named correctly. An unresolved `autofs` mount refuses as unstable local
storage; absent, malformed or unresolvable provenance still fails closed.
CPU tests inject exact mount entries read from the fleet; no native build
or graphics processor result is newly measured.


Re-stamped 2026-10-05 for the bounded CPU controls in tessera#442: the
ordinary expert constructor reads the live tensor-parallel degree and rank;
only an explicit research declaration invokes the research parallel refusal.
The standalone operator harness keeps its independent selected-owner rule.
No serving behavior, runtime cell, wire, default or qualification changes.

Re-stamped 2026-10-04 for the serve-comparison intake identity publication
(#885, with its accepted #872 dependency). The operational seam that a serve
comparison's inputs bind to an actual exported artifact is published under
`tools/`: `comparison_arm_identity.py` owns the export/comparison identity
(the audit roster authenticated by SHA and bound to the exact artifact path;
config, index and serving-manifest content and byte agreement; the exact
export commit and contract version; serialized shard, metadata and full-file
bytes kept as separate currencies), `comparison_input_intake.py` binds a
comparison manifest to that derived identity from two distinct owned arm
files before anything is written, and `serve_comparison_gates.sh` carries the
orchestration gates: the artifact gate consumes the frozen binding and
authenticates the actual loaded arm/audit bytes BEFORE any resource is taken
(never a hardcoded or stale export identity), and the #872 generation gate
requires the complete paired decoded-text/length-finish population before an
arm may SHIP. Fieldless historical manifests keep their explicit
pathname-only model check; a malformed or drifting new binding never falls
back to it. A differing export source/contract needs an explicit reviewed
exception reason, which is a deviation record and never admission authority.
All of this binds input/model identity only: quality, native, admission,
image, serve authorization, serving defaults and pins keep their existing
owners, the frozen EXL3 panel and its serialized-safetensors size currency
are unchanged, and no cross-artifact EXL3 comparison is introduced. Decoded
UTF-8 + length-finish equality is the generation instrument's only claim;
token-ID/logit equality and teacher-forced KL remain separate gates. The
publication is correctness-only source; it records no new deployment,
current-artifact, serving or quality evidence.

Re-stamped 2026-10-04 (`fix/impacted-nonpython-directory-inputs-20261004`,
#923): the impacted-test selector treats directory-wide reads as edges to the
base directory, so a changed, added or deleted member of an enumerated
directory (`rglob`, `iterdir`, `os.listdir`/`scandir`/`walk`) selects the
directory's readers; a conftest's enumeration is probe-excluded collection
machinery. This repairs the TS921 omission in which a docs/ARCHITECTURE.md
change silently dropped `tests/test_issue_refs.py`. Selector infrastructure
only: no wire, recipe table, serving lane, plugin contract, numerical path,
residency or performance default moves.

The closed `tessera.routed_mma8_dual_b_numeric.v1` schema (Refs #739) reuses
`bench_t8r`'s real numeric owner for newly built common-source E4M3 MMA banks.
It binds integer compile0/1 and explicit64/128-route width, M1/M2048,
legacy/piece-major layouts, source/harness/readset/routing/ELF hashes and exact
mode0/1/2/final bits. Each compile choice runs in a distinct process and native
root; the actual frozen Python/native choice must match before arm preparation.
Only the numeric phase is admitted: no old numericV4 receipt, timing/profile,
NCU or repeated720-event population can stand for changed-source proof. These
CPU schema/refusal controls are not CUDA numerical/performance/energy authority.

Re-stamped 2026-11-09 (Flux migration 4C-7): the stageprev 793 operative approval scenario (claim contract, prerequisites, preparation, its packets and dedicated tests) moved to [archive/flux-migration/4C-7/](https://github.com/RobTand/tessera/tree/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/4C-7) and is not executed. The kept `stageprev_probe`, `ab_stageprev_accept` and `stageprev_793_expected.json` with their independent tests keep the numeric acceptance obligations; the PB claim-method introspection is not ported.

Re-stamped 2026-10-04 (`v6/ts696-stock-runner-guard-20261004`, #696):
the GLM53 NoPE runner-identity owner rejects the known stock V2 runner in
eager execution as well as CUDA graphs. Its generic slot mapping can read
past the kpool-tail block table; an eager configuration does not remove that
read. The already measured vllm-project/vllm#57317 backport and existing nonstock eager/V1
admission retain their prior boundaries. Compilation, graph, drafter and
eager-equivalence receipts remain independent. This is a correctness-only
gate fix: no runtime image, public pin, serving cell, wire, numerical path,
residency or performance default is promoted.

CPU paired-K32 proofs (#857) execute the production admission expression,
`pair_of`, `paired_k32_scope`, `launch_pair`, allocation owners, `check_slot`
and consumer loop extracted from `routed_fused_window.cu`, using host-only
tensor, launch, fragment, MMA and barrier shims. Pairing remains default-off
and import-frozen: unset or exactly `0` disables it, exactly `1` enables the
E4M3 MMA build define, and every other string is refused by selector name.
Other library families receive no paired define. Admission requires an enabled
paired build, FP8 E4M3 MMA, routed unsplit mode 0 or 2, legacy resident addressing, one R4 run,
slot8, BMT128, K at least192 and divisible by64, and input rows at least512.
The entry and dispatch proofs cover disabled builds, piece-major exclusion
and existing width/family refusals. At default independent experimental
controls the paired gate/up and down allocations are 76,240 and 59,664 bytes;
the original allocations remain 57,552 and 40,976. The device-capacity shim
checks the tensor's device and refuses one byte below the selected allocation.

The consumer proof compares each scalar accumulator's K32 trace with the
ordinary schedule and with increasing logical chunk indices, including all
consumer lanes and row-block boundaries. Two microsteps share each alternating
A/B pair slot and one FULL/EMPTY handoff. The producer proof retains alternating
words/history slots, copy retirement, producer-reader and decoded-slot reuse,
final-copy drain and delayed descriptor/scale epilogue reads across items.
Its K128/two-pair failure control retains the reason for the K192 minimum.
Both #855 terminal branches execute under delayed-consumer controls at paired
quantum counts, including odd/even parity and zero work; releasing the other
EMPTY parity alone cannot publish the sentinel. The FP4 branch is a protocol
control, not a paired FP4 specialization. `_ext` executes with compiled-metadata
fixtures in both selector mismatch directions. Torch-dependent Python proofs
use an `importorskip` fixture; compiler-only proofs still run without torch.

Temporary unsafe source mutations produced these retained failure excerpts
under `pytest -s`; the production files were unchanged:

```text
unsafe disabled-build mutation: entry=1, dispatch=0, expected=0
unsafe piece-major-entry mutation: entry=1, dispatch=0, expected=0
unsafe piece-major-dispatch mutation: entry=0, dispatch=1, expected=0
unsafe live-allocation mutation: guard admitted insufficient capacity: 1 1 76240
unsafe live-allocation mutation: guard admitted insufficient capacity: 1 1 59664
unsafe consumer order mutation: accumulator K32 order changed
unsafe consumer early-empty mutation: EMPTY before final accumulator reader
unsafe compiled-selector validation mutation: DID NOT RAISE GrammarError
unsafe terminal 0/missing-wait, paired quanta=3: FULL reused before delayed consumer reset
unsafe terminal 1/missing-wait, paired quanta=3: FULL reused before delayed consumer reset
unsafe terminal 0/unused-wait, paired quanta=0: first-use terminal waited on nonexistent chunk
unsafe terminal 1/unused-wait, paired quanta=0: first-use terminal waited on nonexistent chunk
```

These are CPU source/protocol and loader checks. They do not establish CUDA
compilation or correctness, speedup, serving admission, runtime pinning,
default promotion or an energy result. Fragment/MMA tags prove order and
ownership rather than numerical output; metadata fixtures prove loader behavior
rather than the identity of a compiled CUDA bank. Decoding, MMA instructions,
epilogue, wire bytes and resident representation remain unchanged. Native builds
and GPU qualification require separate receipts from the coordinator.

Re-stamped 2026-10-04 for paired compiled-bank choice identity (#919).
The paired 0/1 selector is strict and import-frozen, like the independent
MMA8 B-fragment selector. Environment edits after import cannot retarget a
cached native module; comparison choices use separate processes and banks.
The default is still zero and no kernel math, layout, source proof or serving
adoption is promoted by this source fix.

Re-stamped 2026-10-04 for placement-independent paired box attribution
(#918). Both routed diagnosis and paired sampling use one stable two-Spark
endpoint owner; localhost is never relabelled as Sparky on another worker.
No raw values, requested windows, cadence labels or historical evidence are
rewritten; energy and work/J still require actual attribution review.

Re-stamped 2026-11-10 for paired custom-op Flux execution context (#917).
The paired batch and its `experiments/t8r_speed/bench_t8r.sh` wrapper check
for `FLUX_JOB_ID`; that environment variable alone does not attest GPU approval.
The wrapper runs a foreground rootless Podman container through
`tools/_flux_gpu_jobspec.py run` and passes the context value into it. It
does not submit a Flux job. Its historical closed direct modes are refused
because disabled nested cgroups cannot enforce their per-container memory
and CPU contract. Source/native/input/certificate checks remain, while
historical direct evidence retains its original scope. The transport canary
does not qualify these comparison workloads.

Re-stamped 2026-10-04 for the current-base paired-K32 harness/control
composition (#862 integration-conflict repair). The default-off paired-K32
experiment's harness and control files return on this composed base, ported
surgically from the accepted 9604 tuple and adapted to the current PM33
argument ABI and the #915 SDK/mapped-FD owners. The T8R owner regains its
explicit closed-world paired numeric mode (pinned A8SE L10 TP2rank0 balanced
M1/512/2048, retained intermediate and final raw words, token0/experts0..7
materializing fp64 reference, separate K192 down-boundary and K128 fallback
synthetic one-CTA controls) and its fixed timing mode that reuses the
accepted numeric receipt under ABBA flag order with unprofiled CUDA events,
separate profiles and raw board-power windows. The direct mode it requires
holds original regular nofollow FDs through the existing input owner, and
the historical finite owned-CID container mode required 16GiB host memory,
no extra swap, two CPUs and 240s per arm. That direct admission is now
closed pending containment qualification on the rootless route. Both wrappers pass the
strict selector `TESSERA_ROUTED_FUSED_PAIRED_K32` through unset versus
explicitly empty unchanged, so malformed values reach the strict Python
gate; the compile flag stays default-off. The paired scope is unchanged:
legacy resident addressing only, routed E4M3 MMA modes0/2, R4 slot8,
BMT128, K divisible by64 and at least192, input rows at least512, never
dense or split. Every direct current native caller keeps the 33-argument
legacy forward with explicit false; piece-major paths read the actual
`piece_major`. The acting controller keeps strict binding: the historical
accepted a5… numeric receipt and its 41414 native outputs stay bound to
their original source/native/readset tuple, timing reuse refuses a changed
current translation unit or readset by name, and no new source or ELF is
silently labeled with the old certificate. No new dispatcher, controller,
cache, math/order/wire/layout/default/census/pin promotion is introduced;
no GPU, numeric, performance, energy or serving claim is made here, and
parent verification runs the actual checks. Historical context:
`measurements/2026-10-02-paired-k32-compile.md` and the #857/#889 stamps
remain immutable history.


Re-stamped 2026-12-01 for `/proc/self/map_files` native mapping identity (#1666).
Native mapping checks match the path and execute bit in `/proc/self/maps` and
`os.stat` the unpadded `/proc/self/map_files/<start>-<end>` entry against the
held descriptor's `(st_dev, st_ino)`. Only `PermissionError` falls back to the
held-FD mount device and inode rule; a missing entry fails closed. Receipts
record `fd_mount_fallback` in `mapping_rule` if any accepted entry uses the
fallback, and `map_files` otherwise. Without `CAP_CHECKPOINT_RESTORE`, a
process always hits `PermissionError` and uses `fd_mount_fallback`, leaving
the unprivileged btrfs residual open (tracked separately).

Re-stamped 2026-11-10 for merge-batch input declarations (#915).
The published manifest/lease SDK controls are archived. Live consumers use
`tessera.declared_inputs.v1` through the repository's declared-input reader.
Portable numeric, history and cleanup controls do not establish native mapping
or GPU qualification.

The native routed and dense window projection launches refuse PyTorch negative
views on all input, output and workspace tensors. Each refusal names the buffer.

Re-stamped 2026-10-04 for the token-sum output-device input gate (tessera#859).
Both native bindings require their output on the routed tensor's CUDA device
before even the zero-token return. The shared-add lever remains default-off;
native causal controls and its full CUDA/TR3/served gates remain independent.

Re-stamped 2026-10-02 for the shared-add inspected-stock guard. Shared

Re-stamped 2026-10-02 for the empty-RoPE inspected-stock guard. Shared
`serving.stock_interface` supplies source/signature facts; this lever's source
pins and expected parameters remain local and unchanged. Unreadable source,
missing method, signature or import failures decline before rebinding. The
lever remains opt-in and its CUDA/TR3/served gates remain independent.

Re-stamped 2026-10-03 for the controlled PM/T4/T16 common native composition
(#868/#875/#874; independently scoped source/cohort child #897). The current PM `piece_major` argument stays after the two
word counts in every caller; direct legacy geometry callers pass false.
E2M1 routed/dense readers retain both legacy-layout refusals. Default-off
BF16 and FP4 activation hints use independent selectors and the same native
build/source owner; E2M1 variants resolve the published value source. Actual
wrappers preserve unset versus explicitly empty choices for all three families,
so malformed values reach the strict Python gate instead of silently selecting
baseline zero. Each
CPU build retains a source/image/selector/ELF/finalization record in its own
extension directory. A changed common translation unit requires fresh matched
family builds and numeric/sanitizer evidence: neither the original 51f6 T16
54-pair proof nor the original T4/PM banks qualify this combined ABI. Routine
builds declare real local scratch through the published PB ledger and keep
compiler objects, HOME and temporary state on the shared measurement volume;
observed worker floor and immutable-image compatibility remain admission gates.
No default, serving cell, price, PACT or energy claim is promoted. The combined
`bcdd43f6` cohort now has one published CPU control action (207 passed, 43
explicitly skipped CUDA/bank cases) and seven fresh CPU-native build actions,
all returncode zero, one attempt each, in the explicit `5be13705` image. Exact
ELF, source-owner, finalization, image and CAS identities are retained in
`experiments/results/combined_native_874_875_739_cpu_evidence.json`. This is not
an active runtime-image owner or placement recipe: the byte-preserved observed
receipt belongs to the established results namespace (#903), while acting
code and generated execution recipes retain the canonical runtime-image owner.
This is not
a GPU or performance pass. The current T16 synthetic producer binds only the
new value0/value4 ELFs; the old `51f6` protocol remains historical, not new proof.
The T16 `native-preflight` operation reads the complete fresh bank through the
public staged SDK and loads each actual value DSO once through the existing
`NativeCallback`, retaining both original FD pathnames until final teardown. It
checks exported family/geometry/distance, before/mapped/post hashes, unchanged
serving builder/cache and closes FDs before releasing the reader. This explicit
CPU diagnostic does not call kernels, replace the serving gate/cache, or claim a
CUDA fence, serving admission or numeric/sanitizer qualification. The fresh
admitted CPU preflight `85bfd750` completed once with three new negative gates
passing and actual distance0/distance4 DSO mappings retaining matching hashes
before load, in executable mappings and after inspection. The original serving
builder/cache stayed unchanged; both load FDs and the reader were released.
Exact current-bank sealer, staged270-unit/108-history proof, native-FD receipt
and the original unapproved GPU numeric/sanitizer proposal are retained in
`experiments/results/value_prefetch_874_combined_safety_protocol_v2.json`. Its
`5aba4096` source48a6 identity remains historical; it does not authorize the
corrected source. The same54-cell corrected-source successor, composing the
parent-accepted4392 T4 prerequisite lineage and the actual #902 release proof,
is [archive/flux-migration/4C-6/experiments/configs/value_prefetch_874_combined_safety_protocol_v3.json](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/4C-6/experiments/configs/value_prefetch_874_combined_safety_protocol_v3.json).
It preserves the exact bank/ELF/image/readset and numeric16/GPU8/600 plus
memcheck32/GPU24/1800 bounds. Parent901/normal/all-used-filesystem/scientific
authorization gates remain held; no old protocol or ELF is restamped.
Post-acquire sanitizer setup is inside the same reader-release
`finally` as staging and tool execution (#902); filesystem refusal propagates.
The admitted sourceb9b155b3 causal CPU action1b7076bb passed three selected
controls (two real filesystem refusal lease models and tool subprocess failure),
with twelve deselected and no CUDA. Exact receipt, source, scope and complete
OOM0/processes-live0 telemetry are retained in
`experiments/results/value_prefetch_902_cpu_cleanup_evidence.json`; specific
cleanup correction acceptance is not whole901/source/GPU acceptance. After the
complete accepted T4 prerequisite composition, action97c689fb source0a132caf
passed all six specifically changed initial normal-feedback cases, with zero
skips/uncollected tests/CUDA allocations. Its exact source, CAS receipt,
telemetry and one managed completion-client ending are recorded in
`experiments/results/combined_feedback_901_cpu_evidence.json`. This narrow
causal gate pass is not the full normal suite or scientific GPU authorization.

The #875 composed qualifier binds exactly the two finalized production FP4
banks from common source `bcdd43f6`, immutable image `5be13705`, and the actual
PB compile actions `b70ff504`/`b45dfd00`. Each arm declares its compile record,
no-pending-work finalization and ELF in that order (six whole-file inputs),
plus the nine immutable sanitizer members only when needed. Production PyInit
names remain `tessera_routed_fused_e2m1` / `tessera_routed_fused_e2m1_apf4`;
both resolve the existing value source owner and load once from held SDK FDs
through the existing NativeCallback and full E2M1 ABI checker. No raw banks,
second loader/cache, recompilation or old-image proof bridge is introduced.
The old source4e/image61 finite recipes are retired from the acting tree. Their
unchanged source/metadata history remains at commit `5bbd050e` and in the old
NAS publication checkout; replicas and accepted historical proofs are retained.
Observed producer-record fixtures live under the existing `experiments/results`
receipt boundary with exact original bytes. Active image selection comes from
the hashed actual compile record, never a copied default pin; the default is
still owned by runtime_contract.json and is not changed by this experiment.
New composed source/image/readset/capacity identities require their own parent
review and actual CPU stage/mapping evidence before the separately held GPU
synthetic-safety admission gate. No 15-GPU-payload submissions have been made; metadata
CPU action `3d65783a` separately passed 18 no-retag capacity controls.
Actual notified current-cohort CPU preparation `274f5db4` passed 27 controls,
zero skips/CUDA allocations, and sealed the six native / fifteen tool+native
members. Distinct current image-owner source1b90 controls `d8e19943` also
passed 27 with zero skips/CUDA allocations. Each receipt and exact snapshot
parent is recorded separately in the composed qualification contract; neither
is current held-native-FD/tool execution or GPU/scientific qualification.
Current source1b90 CPU rows `9ac5effb` / `e1cd2861` independently completed
rc0, one attempt each on SL/image5be: both production FP4 banks loaded once
from actual held stage FDs with matching executable inode maps and all four
before/load/mapped/post-fence hashes; the tool row read nine staged members
and ran Compute Sanitizer2025.3.1 --version with GPU visibility disabled.
They do not exercise GPU tensors, sanitizer findings, performance or serving
admission, and do not supply PB1483 operative all-used-filesystem floor proof.
Source/CPU engineering acceptance permits only the complete owned consumer
three-way composition into the common branch; normal source/pure CI and mainline
approval remain separate. Closing #906 does not close #875 family qualification.

The default-off build-scoped `TESSERA_ROUTED_FUSED_MMA8_GATE_UP_B_PREFETCH`
experiment (Refs #739) schedules both independent B column-group fragment loads
before the first MMA on routed E4M3-MMA mode0, one-run R4 only. Both64/128-route
widths and legacy/piece-major words retain the accumulator K/G/mi/even/odd order.
Producer decode/history, barriers, shared allocation, wire/layout/Params,
mode1/2, dense/two-run and other families retain their scheduling paths.
The exact0/1 choice is frozen at Python module import, emitted only into MMA8
compile flags, and checked against the loaded native export. Off/on arms require
distinct processes/build directories; changing an environment variable after
import does not retarget the cached extension. Fresh native build/SASS, changed
source numerical and matched before/after profile/Netdata/work-per-joule evidence
are required: source/CPU controls alone make no speed/energy claim. Neither this
flag nor PM is promoted as a default, serving cell or pin.

The default-off build-scoped `TESSERA_ROUTED_FUSED_MMA8_A_RING` experiment
(Refs #739) moves the E4M3-MMA chunk loop's activation load off its last
register move. With the flag at 1, on the routed two-run launches only, each
A-staging producer `cp.async`es its 16 raw E4M3 bytes two chunks ahead into its
own slot of a per-word-stage ring, in the commit group of that chunk's words.
The one-run launches keep `prefetch_a` and the dense and shared launches keep
the register load: there the measured ceiling left nothing the ring could buy.
On the T8R release stacks, measured on master `13e41726` (before #927), the
two-run R1088/R832 routed layers took 0.93-0.94 of master's time at M = 512,
0.90 at 2048 and 0.93-0.94 at 8192, against a no-load ceiling of 0.92-0.94,
0.88 and 0.90. Every timed cell was bitwise equal. Those numbers do not carry
to the current kernel: since #793 (`STAGE_PREV = PREV_STAGED && !TWO`) the
two-run loop also waits on a global previous-word load, which the measured
tree had staged. The ring's gain there is unmeasured; flag 1 on the current
kernel has GPU correctness tests (747 passed at each flag value) but no timing.
The served T-8 routed layers are all one-run R1024, where the ceiling behind
`prefetch_a` is 0.97-0.99 at M <= 2048, so the flag does not move served prefill
at the current chunk size. Receipt: [the activation
ring](measurements/2026-10-04-mma8-activation-ring.md). `store_a` reads the slot
back and writes the same fragment-order A tile, so every MMA and output byte is
the register path's. The ring is WORD_STAGES raw tiles after the A tiles:
`a_region_bytes` grows by 6,144 B at 64 routes and 12,288 B at 128, so
`SMEM_FIXED_MMA8` follows the flag. Every E4M3-MMA launch still fits three word
stages. At 0 the layout is master's and the SASS is master's up to commuted
`IADD3` operands. The choice is frozen at import like the dual-B flag's, emitted
only into MMA8 compile flags, and checked against the loaded export. The value
and `f16` libraries are untouched.

The separate f16 prefetch decision gate remains inconclusive for a fully
version-attested supported compiler tuple. Retained SM121 disassembly contains
`CCTL.E.PF1` hints; a zero literal `prefetch` text count did not prove removal.
See the [append-only evidence correction](measurements/2026-10-10-f16-ptxas-probe.md).
This static evidence grants no cp.async implementation, qualification or pin
change. A usable supported retained-hint alternative must stop that implementation
before starting and return the gate to TrustLadder for owner replanning.

Re-stamped 2026-10-08 for the default-on routed R4 piece-major resident layout (Refs #739 and #750).
Rob approved this default. An unset TESSERA_ROUTED_PIECE_MAJOR selects only a uniform R4 stack with the E4M3 MMA reader.
Explicit 0 retains legacy placement. Explicit 1 still refuses a non-uniform stack before intake.
All other allowable rates and mixed stacks remain usable with the flag unset.

BF16, forced f16 and ineligible units retain legacy placement.
The flag uses the existing strict, process-stable flag owner.

Intake freezes the choice before load. Each eligible unit enters WindowUnitAxis.put once after the piece-major permutation.
The permutation maps [tile][column][64-row piece][word] to [tile][64-row piece][column][word].
Serialized bytes, word counts, scales, column permutation and tensor-parallel history states remain unchanged.
The owner carries the layout through its signature and finished arrays. Finalization copies no word plane.

A prepared piece-major stack refuses an incompatible reader or fallback.
Dense readers, GEMV argument extraction and E2M1 WINDOW readers still require legacy words before metadata removal.
Native piece-major dispatch remains limited to routed E4M3 MMA, one-run R4, modes 0/1/2.
CPU checks and compilation alone do not qualify GPU numerics, graph behavior or serving.
No qualified cell, precision menu, runtime pin or measurement source changes.

The finite PM experiment extends the existing benchmark, DeclaredInputs and
NativeCallback owners. A versioned protocol binds the authenticated A8SE L10
ranges, the captured M2048 expert IDs (M1 uses only their first row), frozen
source, harness bytes and one matched MMA ELF. Actual mode0/1/2 intermediates
and final output bits must agree before a content-bound numeric receipt can
admit ABBA timing. This vLLM-backed batch operator checks `FLUX_JOB_ID`;
its closed direct containment mode remains unqualified on rootless Podman.
The one-test Flux GPU transport canary does not qualify PM numeric or timing
results. `piece_major_pb_action.py` binds the
sealed timing packet and explicit coordinator GPU GO inside an exclusive
measurement attempt, importing the existing containment owner rather than
launching a second dispatcher. Held original FDs retain the existing outer/inner
checks, native load/fence checks and close-before-publication behavior. CPU
checks and builds use admitted Flux jobs or the approved remote test routes.
CPU-only PM preparation reuses `piece_major_protocol` to verify the current
source closure (including the kernel), harness, native bank and origin bytes,
captured routing and input manifest before publishing its identities. The
finite TP rank/size are shared with the benchmark owner, not inferred from a
result label. Artifact identity binds its root, group and authenticated readset
manifest; actual wire range validation remains the existing held-input owner's
job at execution. Preparation verifies the bound prior numeric receipt before
recording reuse. It does not execute native code, qualify FP8/BF16 or T4,
authorize a GPU GO, or establish served correctness or performance. T4 remains
a separate qualification, never inherited from E4M3 R4 results.
Seeded activations and uniform routing weights
are geometry
controls, not served decode or quality measurements. Every timed arm retains
raw events, Torch profiler traces and power windows; both-host Netdata and
clock review are required, and energy remains HOLD. Defaults and serving cells
are unchanged.


The separate `tessera.routed_piece_major_repeatability.v1` experiment admits
only M2048, three predeclared balanced ABBA/BAAB block pairs, 10 warmups and
30 raw events per cell. Each independently started block first executes fixed
60-second unscored alternating resident forwards. It requires the original
numeric proof and content-bound passing mechanism-profile receipt, with exact
input/source/native identities; it does not repeat numeric or Torch/NCU
qualification. All raw events, temperatures, reported-SM/throttle observations
and errors remain: no outlier deletion, adaptive plateau or result-based retry.
Host-polled timestamps are not native-update proof and clocks remain explicitly
unqualified; these are descriptive repeatability observations, not fixed-clock
causality, served speed or energy. Existing Netdata owners retain fresh both-host
action, conditioning and event windows, including coarse/empty coverage and
per-series errors. Six science-defined finite block actions use supported PB
campaign admission, exclusive same-Sparky resources and existing exact-CID
containment; no application dispatcher or source/controller main bypass is
added. The obsolete historical benchmark exemption does not authorize batch
execution. No default, cell, pin or precision menu is promoted.

Re-stamped 2026-10-02 for the uninstalled SP mHC tile pipeline primitive
(tessera#858, children of #783/#803; §5.1.3). Its CPU fixtures cover token
ownership, event dependencies and failure retirement. Actual TP2 NCCL
exactness, performance, energy and serving qualification remain unmeasured;
no installation hook, default, wire, runtime pin or contract cell changes.

Re-stamped 2026-10-03 for default-off folded BF16 activation prefetch (#874).
The existing value-library owner accepts only distance0/default or opt-in4,
freezes selection in its cache, and uses a separately named retained library
with exported-distance attestation. One-run routed BM64 modes0/1/2 retain
their ABI, layout and accumulation order; dense/two-run and other families
are controls. Source `849b039b` has accepted 54-pair synthetic-only exact
numeric and full-matrix memcheck evidence, not calibrated original-model
performance, serving, energy or PACT evidence. Frozen protocol/native/readset
identities remain in [archive/flux-migration/4C-6/experiments/configs/value_prefetch_874_protocol.json](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/4C-6/experiments/configs/value_prefetch_874_protocol.json).
Current-base CPU owner controls `75e8d128`:43 passed, one explicit retained-bank
skip, zero uncollected modules/CUDA allocations. The synthetic-readset fixture
now uses its temporary root, not an undeclared box path. Issue874 remains open.

Readset validation: `value_prefetch_numeric.validate_readset`
and `prefetch_qualification.validate_readset` use only Tessera's own
`declared_inputs.validate_whole_phase_readset` over the
`tessera.declared_inputs.v1` record (no PrismaBuild SDK and no published parser).
Each locally validates its producer's single whole-bank phase (respectively
`whole-synthetic-bank` and the T4 `PHASE` constant): plain JSON, exactly
one correctly named phase, and an integer (not boolean) cumulative frontier
equal to positive `total_bytes`; an empty phase is valid only after every byte
is covered. They return the exact `[0, total_bytes)` range and require the
ordered reads to equal the declared entries. This is not a general manifest
parser. T4 still requires unique offset-zero qualified whole-file members in
exact normalized order, with its existing optional sanitizer-tool prefix and
artifact checks. These controls do not qualify native/GPU numerics; the
frozen identities, image/source bindings and default-off behavior remain
unchanged.

Re-stamped 2026-10-02 for successful native routed-owner retirement (#869).
The selected fused owner retains immutable projection views of the words,
scale and initial-state planes plus its composed native tables, run pairs,
descriptors and counters. The resident route replaces its compact preparation
owner only after native selection succeeds. Caller-held compact bundles and views remain intact.
The required class route refuses an unsupported or unavailable native lane; it has no compact serving fallback.
Retired projection views refuse compact execution and recomposition. Wire bytes, arithmetic and native dispatch do not change.
CPU lifetime controls establish ownership, not GPU allocator savings or
served throughput; the fullserve admission bounds remain unchanged pending
matched before/after device and host measurements.
Runtime routed-owner accounting charges the backing storage of declared
planes once, including aliased BF16/native lookup views and the launch
counters. The selected native table's actual dtype determines its charge;
FP8 byte tables and 16-bit tables are not interchangeable byte estimates.
An externally held slice still owns its whole allocation, so an owner's
declaration does not establish process-wide reclamation. Export-time
preparation estimates and fullserve bounds are unchanged by this runtime
ownership report.

Re-stamped 2026-10-04 for actual-published SDK inspection in CPU controls
(#915). Published pbrun/claim-owner checks run in fresh test processes with
the actual resolved public source first; the suite's consumer-pinned SDK is
not mutated or reclassified as current tooling. Exact SDK4/source/manifest
and class-scope refusal predicates remain strict; no claim or GPU launch
is invoked and no SDK5/runtime adoption is inferred.

Re-stamped 2026-10-02 for SP collective-writer admission (tessera#863,
§5.1.3). A pass that would activate SP refuses before activation when its
ordinary PyNccl writer is missing, disabled, suspended or unknown. Both
ranks agree once on the existing TP CPU group at SP activation, under the
inspected MP communicator lifecycle. Boundary checks are local; profile,
small, declined and captured passes retain their stock path. CPU
fixtures reproduce the unwritten-output path and refusal. No wrong-output
GPU observation or guard latency/energy qualification is claimed.

Re-stamped 2026-10-02 for the private MLA pass-buffer experiment (#853).
The existing MLA loader now shares one build owner with the CPU experiment
row. It retains the final DSO and verifies source, selector, flags, compiler,
header, image declaration and artifact identity before reuse. A required
retained build cannot silently compile; runtime loading still requires SM121.
Cold builds share a directory lock across selectors. Each builder publishes its
manifest after it retains the recipe and executable. Readers verify their hashes.
The Python launcher serializes host calls per query device and variant because
the retained DSO shares the configuration flag across handles.
The generic loader retains the original schedule by default. The existing
default-off `TESSERA_RESEARCH_MLA_MASK_SKIP` backend explicitly selects the
pass-buffer schedule and emits `mg_mask_skip_pass_buffers`; no new flag or
stock/default route is introduced. The wrong-pass mutant stays experiment-only.
The bounded operator gate passed 17 exact
output/LSE cases and two causal mutants; pooled-mask old-L0 comparisons reduced
operator time 18.97% at 2048@8192 and 13.50% at 2048@2048. Full-model serving,
random-mask performance and energy remain unqualified. See
`experiments/mla_prefill/P0_BUFFERS_PACKET.md`; excluded direct-Docker objects
are not qualification evidence.

Re-stamped 2026-10-02 (Refs #856): external shape-panel replay preserves
the original request, producer, worker job and GPU evidence while creating
a separate CPU replay job bound to the current checker worker. The existing
installed preflight and full panel validator own both joins. The current worker
uses `tools/_install_identity.verify_install` for installed-distribution proof.
`runtime_origins.install_verifier` binds that implementation's path, byte count
and SHA256, validated by preflight and panel. The old published verifier path
and `record_verifier` request field are removed. No fleet alias,
original input rewrite, serving pin change or new GPU measurement is involved.

Re-stamped 2026-10-09 for tessera#1136: the #688 panel admits dense TP1/TP2
and routed TP2 scopes, and refuses all other scopes by name.
`serving.timing_panel` is a passive stdlib validator for one E4M3 FP8
eager/resident operator or expert stack per receipt, requiring canonical
wire/container checks (a per-shard wire index for a routed stack),
independent runtime identity with an explicit TP rank, a positively matching
backed cell, its named native extension lane and wire predicate, and bound
raw measurement evidence. Dense wires build through
`serving.lane.build_tessera_method`; routed stacks build through the
production route named by `scheme.MOE_BUILDERS` at TP2, never the research
packed path. It shares `fused_frame` framing with the existing fused reader.
Samples determine a true median and inclusive quartiles; energy remains
HOLD while cross-host clocks are unqualified. New package source changes
its source digest if deployed as a runtime. The repository producer owns
its stdlib schema separately from an isolated subprocess using an accepted
installed runtime, whose original cell source remains strict. This code
publishes bounded operator measurements, never cells or runtimes, and cannot
restamp original b40/contract-v45 evidence. The repository application
`tools/tessera_shape_time_panel.py` preflights that context and uses the
public native create/load/finalize/apply path, fresh route telemetry and
existing CUDA-event/box instruments. It independently observes imported
runtime and producer source, fences final publication against drift and
reports committed progress only after durable artifact publication. The
application has one qualified execution/replay at q896/M512/N=K256/TP1 under
b40/raw0869/f8; no full-menu, quality, compiled, serving or cell qualification
follows. See `measurements/2026-10-02-native-dense-first-receipt.md`.
Re-stamped 2026-11-10 for the review fixes to Flux migration 4C-11b: the installed-distribution proof is
`tools/_install_identity.verify_install`, stdlib-only repository code in the producer
source-tree and tool identities (one owning distribution, non-editable Git install at the
reviewed commit, RECORD byte equality, imported module owned by the RECORD, no unrecorded
file). The worker records `install_verifier {path, bytes, sha256}` in
`runtime_origins`; both preflight and panel validate it. The PB-published
verifier and the `record_verifier` request field are gone. The
panel is `tessera.shape_time_panel.v2`, the request `...dense_shape_time_request.v2`, the
worker job `...native_shape_worker_job.v2` and the preflight
`...installed_contract_preflight.v2`. These schema IDs did not change when
`install_verifier` became required. Older v2 panels and preflights without that
binding are refused by the current validators. Committed progress is
the `tessera.durable_progress.v1` line.
The installed runtime first runs a CPU-only, CUDA-disabled contract preflight.
Its own unchanged strict validator checks the same owned contract bytes after
RECORD, imported-root, commit and software/source checks. The successful phase
is bound to the original request SHA, job SHA, worker/validator bytes, actual
exit status and raw contract digest. Entry/exit identities must agree. Only
that actual process result issues the private external-validation object;
a bool, copied extension roster or serialized claim is insufficient. The
producer then uses the existing planner's extracted private pure core, retaining
its explicit registry hash. Local public planning and panel validation still
strictly validate against their own package. External final panel validation
requires the verified installed object and bound phase evidence; CLI replay
reruns CPU preflight in a separate current-worker job bound to the original
request, producer and wire roles. The first b508 pilot
failed at producer-owned validation before CUDA, so it supplied no timings.
The same CLI emits a versioned, input-bound handoff
`tessera.shape_time_observation.v1` when `check` is given an externally
supplied `--expected-panel-sha256`, `--observation-out` and an original
producer root. It hashes the same panel bytes it parses, re-runs the existing
`validate_external_panel` on the actual installed CPU preflight, and only then
publishes the admitted scope, observed lane/cell, raw samples and warmups,
fixed claims, the sealed original measurement producer and a distinct replay
validator identity, every evidence/preflight binding and the
`sample_unit=single_apply` operator projection. The observation is a data
handoff, not a new validator, runtime contract or pin.
The versioned native phase uses existing containment, TP1 context and
single-apply event sampling; actual package/module origins, raw contract
and source identities are checked at entry before device setup and exit.
Legacy cells without a code pair retain external exact-runtime binding;
partial or mismatched pairs refuse. The repository worker reuses the
published stdlib VCS/RECORD checker and refreshes cached package hashes.
A host-only clean-checkout seal supplies the independent producer commit
and existing source-tree/tool closures; the Gitless container verifies
those bytes and records `commit_source=sealed_checkout`. Installed runtime
metadata remains separate. The first ELF receipt requires the actual
prepared fused lane and observes existing process mappings before/after
sampling; it refuses Triton preparation and never builds a library for
evidence. Measurement requires the sealed request digest; the producer
hashes and parses one owned byte buffer before any native phase. See
[the bounded receipt contract](design/native-shape-timing.md).

Re-stamped 2026-10-06 (Refs #688): the #685 baseline comparison consumer
lands as a separate stdlib module, `serving.panel_baseline` (schema
`tessera.shape_time_baseline_comparison.v1`) with the reviewer CLI
`tools/tessera_panel_baseline.py` (CPU-only; it executes no measurement).
Its one normative rule: the recorded band is the band the historical bench
itself wrote -- nearest-sample quartiles with Python's half-to-even round,
reconstructed verbatim and proven against every recorded cell of a
preserved table before anything compares, never the panel's interpolated
`timing_summary` quartiles. Rows compare only on a matched
(structure, module, family, grid, rate) key with agreeing rank-local
geometry validated before anything is serialized: a row with no geometry of
its own is a nonpassing `geometry_missing` verdict in the JSON receipt (the
CLI still exits 0), never a borrow from the reference. A median outside
the recorded band is likewise a `gap` verdict carrying both numbers (CLI
0), not a reproduction and not a refusal. Duplicate comparison
rows, malformed rank-local geometry, and a
baseline cell whose timing is not an object carrying a numeric `samples_ms`
array are named refusals (CLI exit 2), never silent passes or tracebacks.
The reviewer CLI binds, pins and
proves one owned read per file. The consumer rides the
landed D32 runtime split: historical runtime-identity drift in a validated
panel stamps and continues in development mode, while byte integrity
(pinned table and panel digests), table grammar, execution scope and
comparison-key checks remain refusals. A comparison verdict is about the
comparison only: it is not a measurement, an admission, a price or a pin,
and no #688 native acceptance closes with it.

Re-stamped 2026-10-02 for shared inspected-stock interface facts. The current prefill
guards reuse `serving.stock_interface` and keep their own pins and parameters.
Empty-RoPE and shared-add adaptations remain separate experimental follow-ups. Complete digest tuples stay indivisible.
Unreadable source/attributes/signatures decline to stock, with no installation
framework, format, default, runtime pin or serving qualification change.

Re-stamped 2026-10-02 for the opt-in single routed gate/up diagnosis (#826).
The existing T8R benchmark can replay one historical real-ID distribution
against the A8SE wires through PB public pinned readers, binding the same
owned outer bytes to publisher cached-inner digests plus exact role/rows and
canonical TSRFUSE1 reframing before the unchanged rank-local intake. A PB-only
sealer records outer-frame hashes for the final GPU readset; it never treats
a cached inner-unit digest as an exported outer-frame digest.
Only served mode0/RL4/one-run/BMT128 is profiled; the teacher-forced mode1
interface is excluded. Seeded activation/uniform downstream weights remain
a declared proxy; no full-model quality/speed, serving/default/pin change
or gate promotion is delivered. A >=30s steady power loop and both-box
Netdata supplement the one-kernel profile; energy remains held until actual
coverage and instrument agreement. Raw timing samples are retained and the
reported median uses the conventional odd/even sample median (#836).
A missing counter instrument may be recovered without repeating timing/power.
The separate retained-native counter population uses the existing build callback
and a public SDK-held native-code FD with pre/post hashes and module-origin
checks; this trusts the experimental native artifact owner and does not qualify
an immutable original tensor provider. Production source and defaults stay fixed.
See docs/measurements/2026-10-02-routed-gate-diagnosis.md.

Re-stamped 2026-10-02 for Netdata cadence attribution (Refs #840).
The box-power owner reports native collection cadence from the returned DB
metadata, returned bucket duration separately, and returned tier/node/instance
metadata. Missing native cadence stays unknown; bucket size cannot establish
sensor cadence. Numeric samples, whole-group bounds and coverage are unchanged.
This metadata correction does not qualify sensor agreement or energy.

Re-stamped 2026-10-02 for the KDA experiment's scientific-independent
admission/publication seam (Refs #814). `experiments/kda/conv_gate.py`
owns the unchanged PTX string, case/mode roster and raw-word gates;
`conv_progress.py` owns durable publication. The GPU driver re-exports
and uses those owners, and the bank auditor imports the gate directly.
Pure CI exercises raw admission and directory durability without Torch;
actual driver/stock controls use the existing scientific dependency
population. A source identity binds the driver and both owners and
refuses changes before every publication/return, including NCU,
numerics-only and partial progress. The actual driver root and both
imported module/function origins must match the owned source files;
cached foreign owners cannot certify their own unrelated checkout.
This refactor changes no numerical
inputs, CUDA bytes, profiler math or runtime execution; historical GPU
receipts remain at their original sources and are not restamped.

Re-stamped 2026-10-02 for resumed interpreter attribution (Refs #837).
Resumed runtime metadata comes from the uniquely authenticated producer's
effective pytest command, using the existing deadline/container parser. An
unbound population or a console pytest entry point leaves `python` unknown;
configured arm defaults do not establish the interpreter a past run used.
Source, exit, image and serving gates remain unchanged.

Re-stamped 2026-10-02 for the standalone integration-tool boundary
(Refs #832). The explicit pricing-root owner and the sealed container-runner
owner live under repository `tools/`, outside the installed `tessera` package.
The converter, accounting gate, runner and receipt reader reuse those owners;
the authenticated snapshot names the moved runner owner. No standalone
allowlist, pricing rule, source-binding requirement or serving contract moves.

Re-stamped 2026-10-02 (tessera#816, CPU encoder compatibility): window
Viterbi's optimized CPU buffers explicitly use the input's device and float32
dtype, so a meta default-device context cannot move CPU work. A non-float32
global default dtype retains the original torch reference chain, whose branch
costs are computed in float32 before promotion into the cost front. Exact
state/SSE controls cover float16, bfloat16, float32 and float64 defaults plus
meta placement. Gradient-bearing inputs with autograd enabled also retain
the functional reference; no-grad calls keep the optimized CPU path. No
recipe, contract, native source, serving route or production pin changes; these CPU controls do not qualify exported containers or GPU
serving, and no new throughput claim is made.

Re-stamped 2026-10-06 for the default-off fused mHC override (contract v58, renumbered at composition
because master published v56 for #931 and v57 for #967; Refs #783). `TESSERA_GLM53_MHC_FUSED=1` rebinds
`Glm5NextDecoderLayer.hc_fused_post_pre` (new `stock_kernel_overrides` kind
`model_method`) so that a split-k mHC site runs the stock post kernel,
DeepGEMM's TF32 pre-norm GEMM and the TileLang pre kernel as one kernel
(`csrc/mhc_fused.cu`) that reproduces their arithmetic, at the split
`compute_num_split` answers at call time (exact SP's forced split included).
The stock byte model is 144 KiB per token per site; 80 KiB is the theoretical
external-memory floor if the GEMM and pre rereads hit L2. Cache locality and
actual DRAM traffic have not been measured. The stock small-batch path, an
incompatible method or dispatch interface, and a layer whose op is not on
`forward_cuda` stay stock. Recorded source and predicted library-path
differences stamp and continue in development mode under D32; actual
interface, shape, launch and safety checks remain active. The fused path requires
16-byte alignment for vector inputs. A PyTorch negative view on any input sends
the call to the stock method. The direct launcher refuses negative views on inputs
and on the clock buffer before launch. The launcher configures shared memory on
the residual device. An optional clock buffer on that device must hold five
contiguous, 8-byte-aligned int64 timestamps per tile. Required identity
`bitwise_vs_stock` uses integer-view comparisons in
`experiments/mhc/mhc_fused_probe.py` and `tests/test_mhc_fusion_cuda.py`.
The stock TFLOAT32 tensor-map conversion was measured on GB10 as nearest,
ties to even (sixteen sparse sign/parity/below/tie/above controls, PB
`23f83a454a3c`). The fused asynchronous copy retains FP32, then rounds
significands to that rule before FP32-accumulating TF32 MMAs; the former
`cvt.rna.tf32.f32` used the wrong halfway rule. Native controls compare
projection and squared-sum workspaces and all outputs at TF32 halfway inputs. Earlier
sixty-case receipts used value equality and did not establish signed-zero identity.

The corrected kernel passed the complete sixty-case integer-view probe on GB10
(PB `403c665b2ebd`, source SHA256 `0ebf0f43304f01439204855a6bfa6ae7e7e6b20aee6fd05814aa428978c29a30`),
including tile variants, deterministic reruns and graph replay. Eight random
FP32/TF32-halfway native tests also passed; their containing action remained
failed after a population-path error and an insufficient GPU-memory declaration.
Subsequent host-only alignment, clock-buffer, and per-device shared-memory opt-in
hardening moved `csrc/mhc_fused.cu` to source SHA256 `2fd0fc12`; on that source,
only the 8 GB10 integer-view tests in `tests/test_mhc_fusion_cuda.py` re-ran
(Flux `f5nT2pyjsKu`), and neither the sixty-case probe nor graph replay was re-run.
Both the code table and packaged contract remove the obsolete value-equality
receipt labelled bitwise. The metadata correction changes no kernel or default.
Calls stock runs at split > 1 stay stock. The retained site
microbenchmarks imply estimated sums of 2.5881 and 3.1111 ms per rank over
44 attention and 45 feed-forward sites; these are not measured served chunk
savings (`docs/measurements/2026-10-04-mhc-fused-783.md`).
No production pin, route cell, default, artifact or ship gate moves. Design:
`docs/design/mhc-fusion-783.md`.

Re-stamped 2026-11-16 for issue #1736: restore default-off decode-once E4M3 dense and shared projections.
With TESSERA_E4M3_DECODE_ONCE unset, resident modules keep the packed window lane at every M.
Explicit 1 attaches a decoded copy for an eager resident forward and refuses a compiled forward.
Explicit 0 disables the copy. The pair remains experimental; no contract cell names it.

The saved construction-time compile mode remains authoritative after the current configuration context exits.
Streamed modules retain the existing packed path without a decoded copy.

Each role uses its own Triton window decoder with unit scales on an FP8 identity.
The decoded values and row scales retain the E4M3 epilogue contract.
PreparedDenseNativeModule.attach_decoded retains its family, shape and single-attachment checks.
The module serves M >= e4m3_prefill.MIN_M (256) through torch._scaled_mm.
Smaller inputs use the existing window lane. The compiled-forward backstop remains a refusal.

The copy adds one byte per weight and the fp32 row scale to named_tensors and resident accounting.
The route records launch_pair_for(M) only for a module with a decoded copy.
Its compile-cache dispatch fact remains <window op>|<decode-once op>.
Every other module records its fixed launch pair without a token-count read.

The launch remains in EXPERIMENTAL_LAUNCHES under contract v56 (Refs #931).
The existing served-census and quality holds remain. Prior operator evidence: docs/measurements/2026-10-04-e4m3-decode-once-prefill.md.

Re-stamped 2026-10-02 for the default-off eager sparse-MLA prefill override
(contract v55, Refs #812). `TESSERA_RESEARCH_MLA_MASK_SKIP=1` registers a
subclass for the stock `FLASHINFER_MLA_SPARSE_SM120` enum through the plugin.
Its stock name, conversions and residency path remain inherited. Only eager
pure-prefill BF16 queries, 32 heads, latent 512/no RoPE, page 64 packed FP8
arbitrary-scale KV and 2176 indices can select the qualified MG masked-tile
kernel. The query, packed KV cache and indices must each start at a 16-byte
boundary. A lazy negation flag on any of these inputs selects stock because
the native kernel reads the underlying storage. FlashInfer's own resolved
plan must say FP8/MG/direct. Mixed, decode,
staged, unsupported and CUDA stream-capture calls use stock. Dispatch and
telemetry check capture on the query device. The backend and
policy sources plus the complete sparse-MLA header tree are hash-bound to
image5be13705. Eager host dispatch counts use the existing per-rank telemetry;
graph replay counts are not claimed. Actual per-rank post-timing CUDA events
must establish eager/FULL_DECODE_ONLY prefill execution before a served claim.
The stock Q power-of-two scale rounding and arithmetic order remain intact.
The opt-in native call uses the pass-buffer schedule; decode, mixed and
capture guards remain unchanged. Its runtime GPU fixture exercises the actual
cached factory with a retained DSO and refuses compilation. Before importing
Tessera, both runtime and registration tests import all three declared vLLM
prerequisites: `flashinfer_mla_sparse`, `flashinfer_mla_sparse_sm120` and
`index_group` under `vllm.v1.attention.backends.mla`; registration also guards
`vllm.v1.attention.backends.registry`. A missing requested module or parent causes a
dependency-specific module skip; unrelated transitive import failures remain
collection errors. These collection guards do not establish numerical or
capture validation. Full-model and
actual vLLM-runtime validation are separate gates: the two-case eager/stock-
capture fixture passed on the retained candidate; full-model serving remains
unqualified.
No production runtime pin, route cell, default, artifact or ship gate moves.

Re-stamped 2026-10-01 for the stock-kernel overrides block (contract v54).
A new top-level block, `stock_kernel_overrides`, publishes where the plugin,
behind an opt-in flag, replaces a kernel of the stock runtime with its own,
and an install path acts only on its own published entry. The block was empty
at v54, so that revision installed no override and no route, cell or served byte moves. The
native-load scanner reads both blocks. See §4.5i.

Re-stamped 2026-10-02 after root review of the stock screen's progress
publication (tessera#814 / PR #830). Partial and final JSON data are
fsynced before atomic rename, their containing directory is fsynced,
and only then does the PB progress helper receive measure or publish.
A directory-sync failure prevents advancement. The historical GPU
baseline is unchanged and is not restamped to this later harness fix.

Re-stamped 2026-10-02 for the experimental stock FlashKDA measurement
harness (Refs tessera#735). `tessera.kda_stock_screen.v1` records native
workspace allocations, exact stock binary/harness identities, actual
prepare/recurrence profiles, resident graph windows and full raw host
telemetry from both Sparks. Missing or ambiguous kernel roles refuse.
The bounded FP32-state H32 baseline establishes no fused candidate,
serving speedup or qualified energy result. See §5.1.3 and
[the stock profile](measurements/2026-10-02-kda-stock-native-profile.md).

Re-stamped 2026-10-02 for `tessera.kda_conv_screen.v2` (tessera#814),
reviewed by Astra after the original ex2 output witness proved impossible
in the measured operation order. Four required mutations change actual
output or state; ex2-ftz instead requires an active raw exponential
difference and identical downstream denominator/FP32/BF16 bits. The
control refuses absent, malformed, vacuous or stale source/compiled
evidence. The original v1 failure remains history. No serving contract,
route or default changes. See §5.1.3 and
[the bound control and proof](measurements/2026-10-02-kda-ex2-equivalence.md).

Re-stamped 2026-10-02 for the KDA convolution screen's fail-closed admission
(the initial v1 contract, tessera#814). The experimental PTX reference follows the pinned stock
prefill's width-minus-one history at the beginning of the physical cache,
and compares actual q/k/v output and the entire convolution state as raw
BF16 bits. Required mutants must differ from the unmutated candidate;
a shared mismatch against stock is no mutation witness. A failed or
vacuous screen returns nonzero and stops later timing parts. No serving
override, runtime contract, format, route or default changes. See §5.1.3
and [the recovery evidence](measurements/2026-10-02-kda-screen-recovery.md).

Re-stamped 2026-10-02 for guarded module re-exports in the impacted-test
selector (Refs #808). The dependency owner derives a finite import condition
only from a fully recognized, immutable-name `__getattr__` forwarding hook.
Changed files retain the conservative import union. Only UNKNOWN propagation
may exclude that proved conditional edge; direct named calls retain named
demand plus Python's implicit `__path__`, while object/namespace escapes,
stars, explicit hook and file loads retain the union, including ordinary
re-exports. Ordinary imports and package initialization remain unconditional.
The source-read capability and UNKNOWN origin contract are unchanged;
no serving interface, runtime, wire, pin, lane or promotion gate moves. See §1.1.

Re-stamped 2026-10-02 for bounded Netdata phase evidence (Refs #819).
`experiments/box_power_window.py` requests unaligned data and accepts only
whole returned groups within the requested phase. It retains the raw response,
requested and returned windows, rejected groups and actual accepted coverage;
a straddling group is unknown for this phase and is never interpolated into
its power statistics. This repairs provenance, without claiming that the
coarse sensor values or any historical energy comparison are qualified.

Re-stamped 2026-11-08 for the G01 native container boundary, from
`tools/_suite_container.py`, `_suite_flux.py` and `merge_suite.py`. The runner
uses `/usr/bin/podman` directly, rootless with no pull, finite networking and
mounts, explicit entrypoint/environment and the actual assigned cpuset.
The original Flux jobspec, saved ID, exact source and allocation replace PB
helper/claim/closure/CAS and PATH Docker-shim authority. Source plus its Git
metadata, dependencies, data and application artifact roots mount readonly;
distinct output and native job-ID cache roots are the only writable binds.
CID registration precedes creation. Failed start and interruption cleanup reap
only that captured CID, retain errors and independently check absence. Native
clean is not physical cleanup evidence. Host runtime and actual in-container
interpreter/stdlib/dependency/source entry/exit seals are separate facts.
Direct container entry authenticates the actual original native wrapper digest,
started nonterminal state, allocated R/affinity and current sdexec process unit;
it also requires the saved broker lifetime to match the live instance. Saved launch JSON and
a caller-supplied job ID alone cannot authorize it.
The host-only wrapper seal does not require pytest or xdist; native CPU suites
and actual in-container runtime seals still require both. Malformed container
cleanup evidence cannot mask the payload failure or prevent scratch cleanup
evidence from being written.
Container evidence binds inspected image content and CID, allocated affinity,
publication and exact native terminal evidence. CPU proofs do not qualify CUDA.
Rootless x86 explicitly uses user 0:0; ARM uses keep-id with user 1000:1000.
Neither route inherits image USER defaults. The optional finite image-host
dependency binds placement and actual R to that host's immutable local image.
No wire, serving route, runtime pin or artifact changes.

Re-stamped 2026-10-02 for explicit PrismaQuant accounting-source binding
(tessera#825). The plan converter and accounting gate use one repo-tooling
import owner, `tools/_accounting_source.py`. It binds the requested root
to the canonical origin of both `prismaquant` and its `tessera_formats`
module before reading prices. A foreign cached module or an unavailable
explicit accountant refuses; no module is evicted and no pricing logic is
copied. Same-origin cached modules retain the original accounting function.
Different source versions need separate processes or one qualified compatible
root; an unspecified accountant remains explicitly absent. No wire, serving
route, runtime pin, numerical pricing rule or production default changes.

Re-stamped 2026-10-02 for the dense split launch's legality bound
(tessera#805). The E4M3 and value dense launch now refuses a K split that
leaves an item fewer than two K chunks, and `dense_k_split` searches only up
to that bound (`dense_split_max`, `K / 64`). This is the bound the E2M1
launch already enforces on the same producer/consumer protocol. Two
consecutive one-chunk items in one CTA let the producers rewrite a
descriptor slot before the consumers read it, which leaves a partial
unwritten. On GB10 no GLM-5.3 role's split exceeds the bound, at any M or
rate, so no GLM-5.3 launch changes. Few-row, small-K roles take a smaller
split; for example, 128 x 256 at M = 1 now takes 4 splits where it took 8.
No route, cell, rung or schema changes. See §3.3 (the dense identity).

Re-stamped 2026-10-04 for the legacy dense host-dispatch ownership contract
(tessera#913). Shared native validation borrows plane arrays and Tensor
handles; each legacy role passes one-element views of its live parameters,
not newly allocated vectors. Split choices, device scheduling, kernel math
and defaults are unchanged; no latency or energy improvement is claimed.

Re-stamped 2026-10-01 for the dense module launch as an opt-in setting
(tessera#778, Refs #750). `TESSERA_DENSE_MODULE_LAUNCH` (`routed_fused.
ENV_DENSE_MODULE`) selects the E4M3 dense launch shape, read per call. Since
2026-12-04 (#2412) the launch shape, not the setting, selects the K split
model, so the value family does not move with the setting:
- **Unset or `0` (the default).** One launch per role, with
  `dense_k_split_bandwidth`. This is the model and range from before
  tessera#778, with the split reduced by `dense_reduce_kernel` and bounded by
  `dense_split_max` (`K / 64`, tessera#805).
  It is the per-role path that ran before, on both families.
- **`1`.** On the E4M3 libraries, one `dense_forward_roles` launch per
  module, with the split reduced in the kernel and priced with
  `dense_k_split_makespan`, whose range ends at `dense_fixup_split_max`. The
  value library keeps its per-role launch and the bandwidth model.

Any other value is refused by name.

The two settings split K differently at decode (M <= 192 on the GLM-5.3 MLP
shapes) and so give different bits there. The default holds until #778's
decode measurement on the served artifact clears the module launch. The named
merge-gating PB action `1acf652f` was withdrawn with zero attempts because
it was submitted non-exclusive; it is not a completed timing result. Earlier
kernel tests and the pre-rebase calibration retain their historical source
scope, not qualification of the current default-off head.

The `STAGES + 1` chunk floor binds only the in-kernel fixup (its library
check, and `dense_forward_roles`). The one-role launch keeps its old range.
The window that range leaves, items of two K chunks or fewer for roles of at
most 128 rows at small M, is tracked in tessera#805.

`routed_fused.dense_k_split` is the dispatcher every launch asks, so a forced
split still binds. No route, rung, cell, served byte or contract field
changes.

Re-stamped 2026-10-10 for issues #1020 and #1182 and the bench geometry preflight.
`bench_dense_module.require_module_geometry` refuses a module outside its pinned
contract before timing. The KDA floor (128 rows per replicated role) and the
local total (12576 rows) come from the pinned construction census
(`docs/measurements/construction/2026-10-07/glm53-flash-4layer-selected-t8.json`:
`output_sizes` with `replicated_shard_ids` [4, 5], halved over TP2 except the
replicated pair), never the table under test. `require_pinned_kda_contract`
refuses a `MODULES['kda_in']` entry outside that census, so a short table
cannot approve itself. `bench_geometry.py` derives its dense totals from the
same contract and refuses aliased short totals. The short KDA proxy shape is
removed.

Re-stamped 2026-10-01 for the GLM-5.3 release serve's compilation mode
(tessera#774). The T-8 release serve passes
`--compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY"}'`
with breakable CUDA graphs off, so its custom ops and IR norms resolve as
eager's do (graph cause 1, tessera#702). Served at TP 2 on image `5be13705`:
L8192 c1 prefill 1558.5 to 1657.8 tok/s (+6.4%), and the per-rank chunk's
elementwise kernels 97.3 to 29.0 ms. The eager TR3 panel is bit-identical
(0.027885896312391557), and decode under graphs past `max_model_len` 2048
remains outside eager equivalence (cause 2). No route, launch, rung, cell or
schema changes. See §5.1.2 and
[the receipt](measurements/2026-10-01-glm-release-serve-mode-none.md).

Re-stamped 2026-10-01 for the T-8 dense census (contract v53, Refs #750). One
census stub of u1 stub B's source, `t8d1`, carries its 16 dense modules as
`TESSERA_E4M3_K1` at one rung of every run table the rule admits, [1] to [8]
and the pairs between them. It served on the GLM image at TP 1, eager,
resident, with every dense module on the fused dense pair on the E4M3
instruction in both phases. The two GLM-image E4M3 dense cells gain the census
rungs, so their derived run tables are all 15 tables the rule admits, and they
cover every rung of 256..2048. No `executes` list, route or routed cell moves.
Receipt: [the T-8 dense census](measurements/2026-10-01-t8-dense-census.md).

Re-stamped 2026-09-30 for the LM head as a Tessera route (tessera#750 WP3).
`TesseraConfig.get_quant_method` now hands a `ParallelLMHead` its family's
dense method when the checkpoint declares the head (`serving.head_route`). A
checkpoint that declares no head gets `None` as before, and vLLM serves the
head BF16. vLLM calls the dense method on the head as it does on a Linear:
`create_weights` receives the layer's TP coordinates, one output partition of
`num_embeddings_per_partition` rows and `num_embeddings_padded` as the output
size, so the shard plan cuts each rank's vocabulary rows. A declared head can
use the T8, T16 or T4 dense method (#1334). The method applies the rank's
bias to its logits. T4 also loads the checkpoint's static activation scale.
The route refuses padded and extended vocabularies, non-dense declarations
and tied heads. It binds the head's prefix for the route trace.
The fd4a15126 MTP draft shares the prepared target head object. The dense
method must declare at least one resident tensor, and every declared tensor
must be on the input embedding's device.

The exporter accepts an explicit T8, T16, or T4 plan for a censused untied
head. PrismaQuant's head allocation decision remains with the owner of #750.
The exporter, part validator and assembler check head geometry against the family's reader rules.
The base T16 reader accepts any positive column count.
Each required lane must also support the head's columns and the output rows on each rank.
For a head with required lanes, one qualified dense cell must cover the rung.
The cell's platform must support all required lanes for the head's activation contract.
Partition validation and assembly map the source, target and emitted wire to their runtime owners.
All three owners must agree. The manifest and config must name the canonical LM head target.
Validation and assembly also reject tensor keys that map to the same runtime parameter.
Both operations check each selected head with the compact reader, even when the part requires no lanes.
The compact and reference readers check grid compatibility and RELEASE counts in the shared metadata parser.
The T16 and T4 head tests
check sampled-row logits on both TP2 ranks. T16 uses decoded weights as its
reference. T4 uses the stock W4A4 product with vLLM's FP4 activation quantizer.
Performance qualification requires the 77440 × 4096 TP2 rank shape, eager and graph replay,
matched-byte D41 timing, and measured power and work per joule.

Re-stamped 2026-09-30 for one dense launch per module on the E4M3 libraries
(tessera#750 WP2). `routed_fused.dense_forward_roles` launches all of a merged
Linear's roles at once and reduces a K split in the kernel, bitwise the
two-launch result (`MULTI = DENSE && FP8` in `routed_fused_window.cu`; the value
family and every routed launch keep their code, and their SASS differs from
before by at most one commuted `IADD3`). A split the kernel reduces itself
keeps every item at least `STAGES + 1` K chunks long (`dense_fixup_split_max`), which
keeps the producers from rewriting the descriptor and row-scale slot of an
item still in its fixup. The module launch is opt-in
(`TESSERA_DENSE_MODULE_LAUNCH=1`, the 2026-10-01 stamp below). No route, rung,
cell, served byte or contract field changes.

Re-stamped 2026-09-30 for the dense K split's makespan model (tessera#750
WP2), opt-in under `TESSERA_DENSE_MODULE_LAUNCH=1` (the 2026-10-01 stamp
below). `routed_fused.dense_k_split_makespan` prices the wave count: `S * items`
equal items on `sms` SMs end when an SM with `ceil(S * items / sms)` of them
finishes, and each item pays a measured fixed cost
(`DENSE_ITEM_FIXED_BYTES`). A 4096-row role at decode (32 items) splits three
ways instead of two, and a 64-item role (`q_b`) splits three ways instead of
running two waves unsplit. No launch, route, rung or served byte changes;
the split changes only the fp32 summation order, inside the derived bound.

Re-stamped 2026-09-30 for the fused window kernel's E2M1 family (Refs #750).
`routed_fused_window.cu` gains a fourth library, `tessera_routed_fused_e2m1`,
on the block-scaled FP4 instruction (sm_121a). It is producer-side until a
route admits the E2M1x2 window body: no contract version, `native_extensions`
entry, launch row or cell changes, and the three existing libraries' SASS is
instruction-identical to master's (value 101/101, E4M3-f16 107/107,
E4M3-instruction 137/137; PB `0ab25e95` against `ac4fb3e4`). See the fused
lane's section.

T4 activation-prefetch experiment (2026-10-02, #875):

* TESSERA_ROUTED_FUSED_FP4_A_PREFETCH=4 selects an explicit default-OFF
  producer compile variant (unset/0 retains baseline). It uses the existing
  build owner with an isolated JIT name/directory, checks the exported distance,
  refuses invalid selection and refuses changes after the library is loaded.
* One-run routed modes0/1/2 use the existing shared L1 hint four FP4 K64 chunks
  ahead. Packed A codes and linear per16 UE4M3 scales use exactly issue_a's
  addresses, bounded by the live route row and remaining chunks. The existing
  two-ahead cp.async schedule, wire, quantizer, residency, MMA/reduction order
  and scales do not change. Dense and adjacent two-run launches remain controls.
* Scope stays producer-only: the served T4 TCQ span2 route is not relabeled as
  fused WINDOW. Intake still refuses wrong family/window/run order, K not a
  multiple of64 or below256, hidden rows not a multiple of256, intermediate
  rows not a multiple of128, incompatible gate/up tile strides and insufficient
  device shared memory. Producer rates1..8 and all adjacent pairs remain;
  WINDOW oracle q128..1024 step64 is not a promoted public recipe gamut.
  TP2 cuts and carried states are unchanged; no new distributed, MLA absorbed
  BMM, embedding-gather or quantizer ABI is implied.
* Applicability: mixed-run decode, descriptor rings, staged stream history and
  terminal FULL drain already exist on FP4. Dense split admission still keeps
  at least two K64 chunks per item (dense_split_max = K/128); this experiment
  does not relax the descriptor lifetime guard or add one-chunk items.
  E4M3 paired-K32 is structurally different: FP4 already executes native
  m16n8k64 with per16 block scales. E4M3 piece-major indexing cannot be copied
  into FP4's tuple/nibble, padded16-column group geometry. #807's measured
  negative gives no T4 speed credit. Only the activation L1 memory hint transfers;
  its distance and benefit remain hypotheses requiring a T4 baseline measurement.
* First numeric gate is the staged driver
  experiments/t4_code/prefetch_qualification.py consume, which reuses the exact
  native1 0/4 ELFs through the existing DeclaredInputs/NativeCallback owners.
  Whole-bank consumers require reads in declared entry order. The shared
  declared_inputs.validate_whole_phase_readset assertion validates the
  `tessera.declared_inputs.v1` record (every entry's path, offset, bytes and
  sha256, unique ranges, entry_count and total_bytes) before inspecting
  annotations.phases. It requires plain JSON and one nonempty native1-whole
  range using cumulative frontiers, accepting trailing empty phases
  and ignoring advisory phase bytes. T4 additionally binds exactly three native files
  (or those files plus the nine qualified sanitizer files), offset zero,
  unique ordered whole-file members and registry/read-order agreement. Both validators return
  normalized phase ranges while the shared assertion validates read order.
  Numeric repair reports retain those ranges under JSON phases. These metadata checks open no declared native files;
  snapshot SDK tests are not deployed-SDK or GPU numerical qualification.
  Both libraries load ONCE in one process from distinct held SDK FDs, not
  original-path reopens; direct diagnostic mapping is NOT serving _ext admission.
  The existing producer ABI rule is shared by _ext and diagnostic consumers.
  Both FDs and modules remain alive until the entire matrix is fenced; all
  owner cleanup attempts precede SDK lease release, even after bind/hash/setup
  failure. Original failures retain cleanup diagnostics rather than disappearing.
  Full nonquick scope: 15 uniform/adjacent rate tables at whole and rank-1 cuts
  (30 tensor cases), 60 paired routed oracle checks and 450 paired dense/split
  checks, exact hashes, fp64 dtype bounds and graph/eager identity. Native
  consumer execution additionally requires all48 GPU cases (42 FP4 cases and
  six terminal patterns); skipped or changed populations fail qualification.
  The qualification container does not ship pytest. Its wrapper uses the existing
  routed-fused test-runner convention: `TEST_RUNNER_SP` supplies only pytest,
  `_pytest`, pluggy, iniconfig, packaging and `py.py`, copied under the action
  output and appended to `PYTHONPATH`. Torch, Triton and vLLM remain the image
  versions. Native-arm CPU mapping checks the pytest import before mapping the
  retained banks; portable x86 dry runs and the actual arm64 container smoke
  are separate evidence, neither a GPU or serving qualification.
  Nonfinite outputs/references/bounds refuse (actual false-pass RED: PB62e3e5ee).
* GPU wrappers run inside admitted Flux jobs through the owned rootless Podman
  launcher. Producer submitters also submit and collect by default, with an
  explicit preview mode and size/duration refusals. The one-test transport
  canary and fresh D1 disk checks do not qualify this scientific matrix. Use the
  same real captured/calibrated T4 bundle bank, input/global scales, residency,
  recorded routing and quantizer in both arms. Full matrix: modes0/1/2 and
  chain, all admitted uniform/adjacent rates, TP1 and each legal TP2 cut with
  incoming states, route tails, M1..8/512/2048/2049/8192, eager and graph.
  Preserve baseline/candidate source and native ELF hashes. Measure in-process
  forward/reverse paired windows with profiler and NCU; align both Spark
  Netdata power/clocks/temperatures/CPU/memory to every window. No T8 baseline
  or cross-precision credit, speed/energy claim, cell/menu/pin/default change.
  No GPU qualification or speed/energy evidence is claimed yet.
* Actual CPU/native preparation (not GPU proof): PB86450d1c on DL380 returned
  rc0, 96 passed/66 CUDA-gated skips. Consumer tests exercise distinct compiler
  flags/names/build identities, exported ABI refusal, cached reuse and post-load
  mutation refusal. The corrected actual-Torch-DSO inode controls passed on
  healthy Sparklina (PBaf6ea8c3: three passed, no skips); prior96/66 is reused.
  After the ABI guard was factored, PB93b12d52 passed five consumer controls;
  PB77830261 passed nine shared callback/real two-DSO FD-lifetime controls.
  PBd5837c31 compiled/loaded both retained native1 ELFs with GPU visibility off;
  PB8b96ac6b proved both executable mappings match their hashed file inodes.
  PBe242d198: master50127b9 to default-OFF is exact SASS for all422 kernels
  (value101, E4M3-f16107, E4M3-MMA137, E2M177). PB8b342b0f: opt-in changes
  exactly24 FP4 one-run routed instantiations (modes0/1/2, rates1..8), leaves
  all53 FP4 dense/mixed/utility and345 other-family controls exact, and reports
  zero STACK/LOCAL allocation (FP4 maximum128 registers).
* Persisted actions (archived 2026-11-09, 4C-6) are [archive/flux-migration/4C-6/experiments/t4_code/pb_875_composed_cpu_prepare.json](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/4C-6/experiments/t4_code/pb_875_composed_cpu_prepare.json),
  [archive/flux-migration/4C-6/experiments/t4_code/pb_875_composed_cpu_stage.json](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/4C-6/experiments/t4_code/pb_875_composed_cpu_stage.json) and the complete15-row
  [archive/flux-migration/4C-6/experiments/t4_code/pb_875_composed_finite_campaign.json](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/4C-6/experiments/t4_code/pb_875_composed_finite_campaign.json). The source/image/cohort/readset,
  full numeric/native/sanitizer population and real local-scratch contract
  is [archive/flux-migration/4C-6/experiments/t4_code/pb_875_composed_qualification_contract.json](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/4C-6/experiments/t4_code/pb_875_composed_qualification_contract.json). The GPU packet stays
  unpublished until the exact current source/SDK-stage/parent/admission
  tuple is accepted; no old source4e/image61 allowance or CPU pass transfers.
  Old packet bytes remain available in commit `5bbd050e` and the old NAS
  checkout, not as obsolete runnable recipes in this tree. Supported PB
  publication owns fanout, admission and cleanup; never substitute a dispatcher
  or replay a failed row without a real source fix and supported supersession.
  Historical source4e native/sanitizer rows bound the original native1 readsets;
  those accepted CPU identities below do not attest the current composed rows.
  Historical public manifest/phase sealing actually passed in
  PBa67d342f: three files/3780084 bytes, and12 files/31445460 bytes, original
  native entries unchanged. After supported admission recovered, existing rows
  PBc8c24e35/PB5c429a8a acquired/read/released both exact SDK readsets on DL380
  through prismabuild-stage:dl380g10 (rc0, actual pin/ref IDs and per-range
  digests). PB33b17d47 on Sparklina loaded both held staged ELFs through
  /proc/self/fd, checked the owner ABI and executable inode before/after load
  and teardown (rc0), using the same DL stage and immutable image. These are
  diagnostic code-owner proofs, not serving _ext admission or GPU execution.
  These already-published rows exercised their frozen pre-teardown-fix driver;
  PB14164463 separately passed all nine updated ownership/envelope controls.
  Each sanitizer (memcheck/racecheck/synccheck/initcheck) carries
  --error-exitcode86 and bounded time/resources; its authenticated tool bytes
  are materialized through the existing SDK reader, not a guessed host toolkit.
  PBcef66493 established the original toolkit hashes, Compute Sanitizer2025.3.1
  and pytest9.1.1 on the pinned image. PBb80eeff7 on healthy Sparklina actually
  acquired/read/released the SDK lease and ran the staged authenticated tool
  (Compute Sanitizer2025.3.1.0, rc0); this is CPU compatibility only, not a
  memcheck/racecheck/synccheck/initcheck pass. The image alone lacks the tool.
  Compile preparation reuses cuda_home_shadow.sh
  for missing vendor headers rather than adding the incompatible whole wheel
  include directory. Failed missing-header/nvdisasm/ownership attempts are
  not reported as passes; successful cubins/ELFs are retained, never rebuilt
  merely to recover disassembly.
* Real speed/quality qualification still needs a compatible captured/calibrated
  T4 WINDOW readset. Historical T4 TCQ banks are not substitute inputs for this
  producer kernel. Before any timed row, require root isolation/admission and
  healthy storage floors. Both Sparks expose power_draw (Watts), sm/mem clocks
  (MHz), temperature (Celsius) and frame-buffer used/free/reserved (bytes) in
  nvidia_smi contexts; save aligned raw intervals on both hosts, not utilization
  percentages or an unqualified T8 cross-precision comparison.

Re-stamped 2026-09-30 for the T-16 dense census (contract v52, Refs #750). Two
census stubs of u1 stub B's source carry their 16 dense modules as
`TESSERA_BF16_K1` at one rung of every run table: `t16d1` covers [1] to [8] and
the pairs between them, and `t16d2` covers [8,9] to [14]. Both served on the GLM
image at TP 1, eager, resident, with every dense module on the fused dense pair
in both phases. The two GLM-image BF16 dense cells gain the census rungs, so
their derived run tables are all 27 tables the rule admits, and they cover every
rung of 256..3584. No `executes` list, route or routed cell moves; routed T-16
stays at `[4]`. Receipt: [the T-16 dense
census](measurements/2026-09-30-t16-dense-census.md).

Re-stamped 2026-09-30 for the staged stream history on the E4M3 instruction
(Refs #750). In `routed_fused_window.cu`, each half's decode needs the 32
stream bits before its first word. On the E4M3 instruction's library
(`PREV_STAGED`), that word now rides the word stages' own copies into a
768 B per-stage shared-memory slot. It no longer rides a global load into a
register one chunk ahead, where the loop's last move waited one global
latency per chunk. `SMEM_FIXED_MMA8` becomes 47,312 B for gate/up and
30,736 B for down and dense, and the rate-8 gate/up launch takes 59,600 B.
The value and E4M3-on-`f16` libraries keep the register path; their SASS
holds master's instructions up to operand and instruction order. No
contract, rung, route or `executes` entry changes, and every timed output
is bitwise master's. On the A8S release artifact's R1024 routed stack, the
routed launches take 10.4% less time per call at M = 512 on recorded L512
routing, and 8.5% less at M = 2048 on recorded L8192 chunks. Receipt: [the
staged stream history](measurements/2026-09-30-staged-stream-history.md).
Current #793 candidate narrows the five history-staging sites to
`STAGE_PREV = PREV_STAGED && !TWO`, retaining the allocated history region,
shared-memory sizing, descriptor ring and both #855 terminal guards. Mixed
launches use the original register-history path; single-run MMA8 and all
other families retain their existing arithmetic/schedule. This source remedy
is not mixed-rate numerical/performance acceptance and changes no pin or
serving default. The current acceptance owner requires a declared nonempty
case/rate/source population and rejects missing or duplicate cases; numeric
qualification never certifies timing. See #793 / PR #794.

Re-stamped 2026-09-30 for the value library's dense launch at rates 9 to 14
(contract v51, Refs #750 item 4). `routed_fused_window.cu`'s `RATE_MAX` is 14
on the value library and 8 on the E4M3 ones, and it now bounds the dense
launch only; `ROUTED_RATE_MAX` (8) bounds both routed launches. The dense
launch holds the 28-word slot of rates 13 and 14 at three word stages
(80,144 B), and `decode_rows` reads up to five words per lane. Its rate-1..8
window keeps v49's statements, so those kernels' SASS does not move. The
two-table gate/up launch cannot hold rate 9's slot even at two stages
(101,840 B), so `tessera_routed_fused_value` publishes `column_rates` 1..14 beside
`column_rates_routed_moe` 1..8. `compact_prep.prepare_window_compact` takes the
caller's bound: 14 for a dense unit (`DENSE_WINDOW_RATE_MAX`), 8 for a routed
one. Rates 15 and 16 are excluded by geometry: their 64 KB and 128 KB tables
leave the one-table block one word stage and none. v51 also gives
`TESSERA_BF16_K1` an `allowable_rungs` rule: run tables [1] to [14] and every
adjacent pair, range 256..3584 (above rate 14 the wire widens its table), nothing
excluded yet. The rule is family-wide, but coverage is per cell: the routed
launches read 1..8, so no routed cell can carry a table above [8]. The dense BF16
cells now cover every rung of 769..1279; the routed ones still cover 1024 alone.
No cell's rungs reach rate 9, so a dense census at those rates is still needed
to cover them. Receipts: [dense rates 9 to
14](measurements/2026-09-30-t16-dense-rates-9-14.md) and [the T-16 run
tables](measurements/2026-09-30-t16-run-tables.md).

Re-stamped 2026-09-30 for allowable rungs as a rule (contract v50,
`lane_eligibility.schema` v11, tessera#750). A window-grammar rung mixes at
most two adjacent column rates, its run table (`grammar.rate_set`), and the
fused kernels are instantiated per run table. The mix fraction and the
placement of the upper-rate columns are runtime data. The kernel oracle
therefore attests a variant, and `formats[].allowable_rungs` states which rungs
that admits: `window_rate_set` over `range_q256`/`step_q256`, the attested
`run_tables`, measured `excluded_run_tables` and `excluded_q256`, the one
`wire` every allowable rung is cut on, and `evidence`. Only `TESSERA_E4M3_K1`
publishes a rule; its run tables are every rate 1..8 and every adjacent pair.
A cell's new `run_tables` field is derived: the run tables of its census rungs
that the rule admits. A cell covers a rung that is a census rung, or one the
rule admits in one of its run tables (`contract.cell_covers_rung`). The routed
export gate (`scheme.refuse_unserveable_wire`), the census join
(`census.cell_launch_agreement`) and the manifest's `attested_by` read that
one predicate. The routed and dense resident E4M3 cells now cover every rung
of 769..1279. `attested_rungs_q256`, `attested_wire` and `rungs_q256` still
list the census rungs. Receipt: [the run-table oracle and geometry
sweep](measurements/2026-09-30-t8-run-tables.md).

Re-stamped 2026-09-30 for the 16-bit routed gate/up launch at rates 7 and 8
(contract v49, Refs #750). `routed_fused_window.cu` instantiates each launch
at `word_stages(mode, slot_words)`: three word stages where the slot fits
sm_121's 101,376 B opt-in block, else two. The value and E4M3-f16 libraries'
two-table gate/up launch now holds the 16-word slot of rates 7 and 8 at two
stages (99,792 B), so both libraries' `column_rates_routed_moe` moves from
1..6 to 1..8, the E4M3 instruction's value. Every other instantiation keeps
three stages and its SASS (value 69/69, E4M3-instruction 137/137, E4M3-f16
98/99 up to one commuted `LOP3`). No cell's rungs reach rate 7 or 8, so no
cell's derived `executes` changes; a routed census at those rates is still
needed to attest them.

Re-stamped 2026-09-30 for the GLM cells on the vLLM nightly (tessera#702,
contract v48). One TP1 eager route census of u1 stub B on image `5be13705`
(eugr nightly 155ce16b plus the nccl230 layer, vLLM `0.30.1rc1.dev336`), with
the NoPE plugin off and the image's own `FLASHINFER_MLA_SPARSE_SM120`
attention, recorded all 21 Tessera modules in both phases on the launch pairs
the `f8dbe1a0` receipt of the same stub recorded. Eight eager cells are minted
on that image, the E4M3 and BF16 dense and routed scopes in both regimes, on
exactly the rungs the stub carried (q256 1024 in all four). Their ids carry the
derived runtime suffix. Before v48, no cell named the image the GLM-5.3 release
serves on. The cells are eager only: no CUDA-graph serve of GLM-5.3 on this
image computes eager's arithmetic. vLLM's default compile mode switches the
norm operators. With `mode NONE` the graph serve still departs, from context
5 on: a FULL capture freezes the GLM indexer's logits-and-top-k branch,
because vLLM captures at `max_seq_len = max_model_len`, while eager takes the
short-context causal fill. The two sum the same tokens in a different order.
The same serve at `max_model_len 2048` (= `index_topk`) is 48/48
eager-equivalent, which confirms the branch; no release-sized context is.
Tessera's launches are identical in both. No route, launch, rung, grade or schema changes. See
[the receipt](measurements/2026-09-30-glm-nightly-cells-and-graph-equivalence.md).

Re-stamped 2026-09-30 for the GLM MTP draft interface on the vLLM nightly
(tessera#749). `serving.mtp_draft_lifetime` now reads a table of inspected
interfaces, each identified by the sha256 of every module it touches:
fd4a15126 (`glm5next.nvidia.mtp`, unchanged) and nightly-20260929
(`glm5next.common.mtp`, digests read from image `5be13705`). The nightly builds
`SharedHead(defer_lm_head=True)`, so only the draft `embed_tokens` is
intercepted there. A serve whose sources match no interface declines: the draft
loads the stock way, and one WARNING names each interface's reason. A recognized
interface that misbehaves still refuses. The nightly's `Glm5NextMTP` declares
no `hf_to_vllm_mapper` and strips `model.language_model.` inside `load_weights`,
so `TesseraConfig._module_lookup` adopts that rule as the draft's module view
(`weights_mapper.PrefixRename`), only on the recognized interface and only
after the body view exists. Served on a TP1 MTP stub (image `5be13705`): the
install line logs, the draft resolves and generates, and vLLM's load figures
are identical with and without the interception (25.26 GiB loaded, 9.44 GiB
cached cleared), so the saving is not observable at that scope. TP2
full-model peak is unmeasured, and the conservative fit allowance stands. See
[the receipt](measurements/mtp-draft-vocabulary-lifetime-2026-09-30.md#nightly-interface-tessera749).

Re-stamped 2026-09-30 for additive source profiles (Refs
RobTand/prismaquant#1762). `serving_source_profiles()` and
`cached_unit.encoder_source_profiles()` expose labelled legacy values beside
`tessera.package_source.v2`. The new digest begins with that ASCII profile
name and NUL, then hashes records in UTF-8 name-byte order: unsigned u64be
name length, name bytes, unsigned u64be content length, raw content. Embedded
NUL is accepted, including native raw-string source. The serving owner keeps
its existing eight suffixes and `src`-relative names; the encoder keeps its
five suffixes and package-relative names. For each unchanged selected file
map, both old scalar recipes are byte-identical. The encoder's formerly
unnamed recipe is labelled `tessera.encoder_source.v1`; the serving legacy
recipe remains `tessera.package_source.v1` with its existing tag.

Serving profiles share the existing startup-source memo and return isolated
copies. Encoder profiles must match the original cached scalar seal, or the
optional metadata call refuses an edited package. Existing cached wire
identities and runtime-contract code stamps remain legacy: these APIs do not
rewrite records, move a pin, requalify cells or change a serving gate. A
consumer adopting v2 must explicitly compare matching named profiles;
PrismaQuant adoption is deferred to a later reviewed pin. CPU source-framing
receipts are not GPU, numerical or serving qualification.

Re-stamped 2026-09-30 for opt-in shared-candidate resident pricing (Refs #567).
Whole-artifact exports may add `shared_candidate_resident_pricing` v1 with
explicit trellis groups, module membership, exact int64 component layouts and
private bytes. Legacy per-module prices and totals are unchanged. Dense startup
observation/check v2 binds actual live storages to this process/rank/device and
allocation generations; partition v2 adds `shared_candidate_resident` exactly
once per qualified group. Report v4 carries the process witness. Requalification
requires a unique original ownership-view roster matching every allocation,
exact agreement with the ledger's independently derived `ready_for_workload`
checkpoint, and group membership covering the complete NVFP4 module roster.
The subset table allocation site is `_encode_tables._subset_table`.
Missing, stale, ambiguous or aliased proof refuses; unknown candidates never cost zero.
The weak observation index retains no tensors and changes no cache lifetime,
wire bytes, tables, numerical path, serving gate or pin. CPU contracts only;
CUDA residency and served/image qualification remain unmeasured. See
[the contract](design/shared-candidate-pricing-boundary.md#opt-in-tessera-composition).

Re-stamped 2026-09-30 for the GLM MTP draft vocabulary lifetime (tessera#645).
During target construction, `TesseraConfig.get_quant_method` installs the
source-guarded `serving.mtp_draft_lifetime` integration for the stock V1 and
V2 GLM MTP loaders. Only the inspected runtime sources are supported. With
PP=1, TP=1/2, no LoRA and plain unquantized vocabulary modules of the checked
shape/dtype/device/layout, draft construction uses parameter-free vocabulary
placeholders. The draft loader skips only its exact per-layer embedding/head
weight names; norms and all non-vocabulary parameters retain stock loading.
The target is never exposed to draft loading or post-processing. Stock MTP
sharing replaces every placeholder with the exact target module before the
loader returns; disagreement refuses. Context-local interception restores on
exceptions and leaves unrelated loads/threads and stock forward math unchanged.
CPU stand-ins measure allocation/lifetime and identity, not a qualified image:
full GLM TP2 peak/watchdog, image digest and MTP acceptance remain unmeasured.
The existing conservative duplicate fit allowance is retained until that
qualification; CPU bytes are not extrapolated to the historical per-rank peak.
See [the CPU receipt](measurements/mtp-draft-vocabulary-lifetime-2026-09-30.md).

Re-stamped 2026-09-29 for CPU timing-evidence requirements (Refs #688).
The census planner can describe the missing per-scope CUDA-event/profiler,
Netdata, wire/runtime-identity and native-preparation evidence. It rejects
stale or populated plans and emits null measurements, not a timing receipt.
The GPU timing panel remains held; no performance or qualification is claimed.
See [the CPU interface](design/native-census-planning.md#timing-evidence-requirements).

Re-stamped 2026-09-29 for the CPU census planning slice (Refs #689).
`tools/plan_native_census.py` binds explicit rank-local scopes to the packaged
contract and shared dispatch registry, with stable scope IDs. Its versioned
plans are explicitly unexecuted and unqualified, not device receipts or cells.
No GPU execution, runtime admission, reader range, wire, or numerical behavior
changes. See [the planning interface](design/native-census-planning.md).

Re-stamped 2026-09-30 for the fused window kernel's two-run descriptor ring.
A two-run chunk's block descriptors now reach shared memory by `cp.async`
with the word stages' copies, four chunks ahead, into a ring the word copies
and the previous-word loads map from; it replaces the 768 B column-map ring
and the down and dense launches' global descriptor reads. Every two-run chunk
loop waits on its global loads only at its end. No contract field, rung,
route or `executes` entry moves, and every output is bitwise equal to
master's (`docs/measurements/2026-09-30-descriptor-ring.md`).

Re-stamped 2026-09-29 for the fused window kernel's per-pair instantiation,
the two-run column map and the first chunk's load settle. Each run pair is
now its own `routed_fused_kernel<FP8, MODE, DENSE, SPLIT, RL, TWO>`, which the
host picks from the launch's `tile_words` (`pair_of`), instead of one kernel
per mode switching on the pair per item; the gate/up launch of a two-run
stack reads its column map from a 768 B shared-memory ring
(`Layout<MODE>::OFF_MAP`) instead of mapping each column again in every
producer thread; and the producers consume the first chunk's global loads
before the chunk loop, so the loop waits for the next chunk's loads where
they move into place rather than before the decode. No contract field, rung,
route or `executes` entry moves, and every output is bitwise equal to
master's (`docs/measurements/2026-09-29-two-run-column-map.md`,
`docs/measurements/2026-09-29-per-pair-kernel.md`).

Re-stamped 2026-09-29 for the shared-candidate pricing boundary (Refs #567).
Retain conservative per-unit pricing until a downstream consumer supports the
shared term. A unitless candidate is uncharged and makes the derived partition
unavailable; it is not a zero-byte resource. Replay-cache hits can share tensors,
but cache keys alone do not prove one allocation across lifetimes or ranks.
That boundary-only slice changed no schema, composition, wire, runtime gate,
or numerical behavior. The explicit opt-in composition above extends it;
legacy receipts keep this boundary. See [the boundary](design/shared-candidate-pricing-boundary.md).

Re-stamped 2026-09-29 for the E2M1 K1 production boundary (tessera#477).
Arity-one E2M1 remains research-only: the existing serving export gate refuses
its absent reader range before encoding, and an explicit research override
records the refusal rather than admitting the artifact. The production menu
requires attestation; generic research encoding is not serving qualification.
No reader range, family mapping, recipe, wire bytes, default, or runtime gate
changes. See [the decision](design/e2m1-k1-production-boundary.md).

Re-stamped 2026-09-29 for the NoPE verdict carrier (tessera#698). When route
tracing is enabled, the existing backend startup report also records its
compilation mode, resolved CUDA-graph mode, and eager-equivalence verdict in
`backend_execution_identity`. A later disagreement is exposed in
`backend_execution_identity_conflict`, without replacing the first identity;
no report means JSON null, not equivalent. The additive `dispatch_coverage`
header states that Python dispatches are counted, torch.compile tracing is
not counted, and CUDA-graph replays are not counted. Python execution during
startup or graph capture can still contribute counts. An empty histogram is
therefore not proof that no kernel ran. No backend arithmetic, admission,
quality claim, runtime-contract cell, or trace schema/version changes.

Re-stamped 2026-09-29 for compiled dense census expectations (tessera#638).
FP8 and BF16 census helpers derive both eager and compiled expectations from
`scheme.ROUTE_LAUNCHES`, without the retired materialised GEMM/GEMV combined
pair. The prepared native bundle's pair is still what dense dispatch emits
for every M and residency. This changes census validation only: no kernel,
serving arithmetic, lane admission, or runtime-contract cell changes. CPU
regressions execute the actual dispatch body with prepared-bundle doubles;
they are not device or compiled-kernel measurements.

Re-stamped 2026-09-29 for the fused window kernel's mixed rates (contract
v45, tessera#694, item 2 of #690). The one persistent kernel behind the fused
routed (v42) and dense (v43) identities now runs every rate its run table
already encoded: `Params::slot_words` sizes the word stages per launch from
the pair's larger rate (`routed_fused.slot_words_for_pair`, `2r + 2 * (r odd)`
words per column and 64-row half, rounded up to 4), a `Layout<MODE>` template
places the fixed shared-memory region ahead of the word ring, and the launch
requests `smem_bytes(mode, slot)` dynamically. The device decides which rates
a structure reaches: sm_121's 101,376 B per block holds the two-table gate/up
launch at slot 8 (rates 1-4) and 12 (rates 5-6) at three word stages, and
at slot 16 (rates 7-8) only at two (`routed_fused.word_stages`, contract v49;
at v45-v47 the 16-bit libraries stopped at rate 6), and the one-table
down/dense launch at every slot, so `ROUTED_LANE_RATES` is 1..8 and the dense
identity reaches 1..8 (1..14 on the value library since v51: its one-table
dense launch holds the 28-word slot of rates 13 and 14 at three stages,
80,144 B, while both routed launches stop at `ROUTED_RATE_MAX` = 8). The fused
`native_extensions` entries publish `lane.requires.column_rates = [1..8]`
(`[1..14]` on `tessera_routed_fused_value` since v51) and a NEW structure-scoped field,
`column_rates_routed_moe` (`[1..6]` at v45, `[1..8]` since v49), which
`scheme.decide_lane_requirements` decides only over a `routed_moe` structure
fact and refuses by name without one (`_lanes_a_rung_reaches` and the export
plan gate pass the cell's structure; the validator holds the field to an
ascending subset of `column_rates`; a v44 reader refuses the field, the
fail-closed direction). An odd rate's 64-row half is 8-byte aligned at odd
half indices, so the producer copies every half in 16-byte `cp.async` pieces
from the aligned pair before it and the decoder reads it at the slot's third
word, loading a word past a lane's eight fields only where a field reaches
into it; one correctness fix rode along (the previous window word is loaded
for every 8-row group whose window starts inside the half's first word, not
the first group alone). The producers enter the chunk loop once per item
through a switch on the stack's run pair, and each pair is a compile-time
instantiation; built for rate 4 alone, the E4M3 gate/up launch compiles to
3,376 sm_121 SASS instructions against the v44 kernel's 3,368. (Since the
two-run column map, the pair is a kernel template parameter the host picks,
not a per-item switch: see "Mixed rates (contract v45)" in section 3.3.) Measured on
layer 3 of GLM-5.3-Flash (288 experts, M 1 to 2048), the E4M3 R1024 routed
stack runs 2.9% to 6.3% faster than master, and the R832, R960 and R1088
stacks run 2.0x to 3.9x faster than the compact adapter they replace but at
1.50x to 1.71x of R1024's time, short of #694's 1.5x. The export prices each
fused unit's table, run pair and block descriptors
(`serving_parts.routed_fused_unit_bytes`). No cell's `executes`, rungs or
flags move. A TP1 eager census of stub B on the GLM image served all 21 of
its modules on the fused kernel in both phases: the five routed stacks (E4M3
at q256 896, 928, 1024 and 1088; BF16 at 1024) on the fused routed pair, and
the sixteen dense modules on the fused dense identity at every rung from 832
to 1088 (`experiments/results/glm53_u1_stub_b_fused_mixed_tp1_eager_census.json`).
The fixture names the four E4M3 window ids as re-measured at v45. E2M1 stays on
`a4_span2`. See §3.3 "Mixed rates" and
`docs/measurements/2026-09-28-mixed-rate-fused-window.md`.

Re-stamped 2026-09-28 for drafters in the research GLM53 NoPE backend
(tessera#695). Speculative method `dflash` is refused by name in every
execution mode: the pinned vLLM cannot load a DFlash drafter for GLM5-next. Its
V2 runner calls `set_eagle3_aux_hidden_state_layers` for dflash, and neither
GLM5-next class implements `SupportsEagle3`; and `_get_kv_cache_groups_glm5_next`
returns None for the DFlash2 drafter's sliding-window layers. An in-image test
reads both facts off the runtime. A drafter under CUDA graphs is no longer
refused wholesale: `glm53_nope._SPECULATIVE_GRAPH_RECEIPTS` admits a drafter
graph path by receipt, keyed by method, draft tokens, whether later draft
steps reuse the first step's sparse indices (`index_share_for_mtp_iteration`),
compilation mode, CUDA-graph mode and the serve's `max_model_len`, whose value
the captured indexer branch follows (a receipt measured at one
`max_model_len` does not speak for another). The table is empty, so every drafter
still serves eager, and the refusal names the configuration and what is
measured. `eager_equivalence_gap` now checks the drafter's graph families for
padding: target verification and the drafter's first step, at whole requests
of 1 + k tokens; the drafter's later steps, at one token per request; and
mixed batches. With a drafter, the reference is an eager serve of the same
speculative configuration. Eager drafters other than dflash keep their
admission on any runner. See §5.1.1. The step-1 measurements on the
four-layer stub add no receipt
(`docs/measurements/2026-09-28-glm53-drafter-graphs-695.md`); admission is
measured on the release artifact.

Re-stamped 2026-09-28 for CUDA graphs in the research GLM53 NoPE backend
(tessera#508). `glm53_nope._config_reason` no longer requires
`--enforce-eager`. Under compilation mode NONE it admits CUDA-graph modes
FULL_DECODE_ONLY, PIECEWISE and FULL_AND_PIECEWISE, and under VLLM_COMPILE it
admits FULL_DECODE_ONLY, on one measured V2 model runner: the pinned image's
`v1/worker/gpu/model_runner.py` with vllm-project/vllm#57317 backported (sha256
`1c30b8c0...`, image
`localhost/prismaquant/spark-vllm-nccl230@sha256:c2e75e03cfc52c15489b40fe58e65acb7347f6fa3ddf2e81afda86760698147b`,
whose vLLM differs from the stock image `f8dbe1a0...` in that file alone). The
stock runner is refused by name: its generic slot mapping reads the kpool
tail's block-table row by absolute position, and past the table in a long
prefill. In a stock eager serve with PyTorch's caching allocator off,
compute-sanitizer counts 128 invalid reads at `block_table.py:344` on one
3649-token prompt and the engine dies; on the backport it counts none. Also
refused by name: STOCK_TORCH_COMPILE, graphs under DYNAMO_TRACE_ONCE,
piecewise graphs under VLLM_COMPILE, the V1 runner, and any graph mode with a
speculative config. Admission and the eager-equivalence claim are now separate
verdicts: `glm53_nope.eager_equivalence_gap` says whether an admitted
configuration runs eager's arithmetic, and every serving process prints the
verdict once on stderr. A capture list that pads some batch sizes withholds
the claim (vLLM's mHC TileLang op picks its split-K by token count; a batch of
5 replayed in the 8-token graph moved top-20 logprobs by up to 0.98081 nats on
an identical prefix), and so does a compilation mode whose default op settings
replace eager's (custom_ops `none`, IR ops `native`; vLLM's GLM5-next model
has no `@support_torch_compile`, so VLLM_COMPILE and DYNAMO_TRACE_ONCE compile
nothing). Capturing every size from 1 to the largest restores the claim for
about 0.02 s of capture and no graph-pool bytes per added size on the
four-layer stub. Not attested: the full model at TP2, a drafter, the quality
of a serve without the claim (it needs its own served KL), and any contract
cell under compiled execution. The contract version and its cells are
unchanged. See §5.1.1 and
`docs/measurements/2026-09-28-glm53-nope-graphs-508.md`.

Re-stamped 2026-09-28 for the fused window kernel's DENSE identity (contract
v43, the dense follow-up to tessera#640). The q256 1024 dense and shared-expert
window Linears -- E4M3 and BF16 -- are served by a SECOND launch identity by
default: the same persistent CUDA kernel in its `DENSE` instantiation (E = 1,
identity routing, no epilogue activation; `tessera.routed_fused.dense_forward`),
which splits K into fp32 partials that a fixed-order reduce sums when fewer
work items than SMs exist (`dense_k_split`, a bandwidth model in the SM count
and the byte counts, S = 1 in prefill) and rounds once to bf16
(`tessera::fused_window_dense`, decoders `native_fused_window_dense` /
`native_fused_window_dense_bf16`). The integration is per Linear, not per
MLP: vLLM applies the activation between the two Linears it owns, so each
module's roles run as one op into column slices of one output and the census
module count is unchanged. `native_window.prepare_dense_native_module` decides
the lane once per module (`routed_fused.fused_dense_window_supported`: rate 4
in every column, rows a multiple of 4 -- a role's last 128-row block may be
partial since the N-tail, tessera#750 WP2 -- columns a multiple of 32 and at
least 128, the family's arithmetic, the attested native quantiser) and keeps
the Triton window GEMM otherwise or under `TESSERA_DENSE_FUSED=0`; the module
answers its own `launch_pair`, which `fp8_route` and `bf16_route` stamp
(`DENSE_LAUNCHES`, two pairs). The pair rides the existing
`tessera_routed_fused_{e4m3,value}` lanes in `scheme.ROUTE_LAUNCHES`, so
`_validate_cell_executes` derives it for every window dense cell whose rungs
the lane reaches (q256 1024): the four GLM-image dense cells, re-earned by a
TP1 eager census of stub B on the GLM image
(`experiments/results/glm53_u1_stub_b_fused_dense_tp1_eager_census.json`), and
the two pinned-image E4M3 dense cells, re-earned on the pinned `vllm-openai`
image in BOTH residencies rather than withdrawn
(`qwen3_0_6b_uniform_r1024_fused_{resident,streamed}_eager_census.json`,
112/112 modules on the fused pair, `tests/test_dense_fused_census_cells.py`):
withdrawing them would have moved `versions.default_serve_image` onto a build
no registry serves. Served-path oracle: 51 cases (TP1, both TP2 ranks, both
residencies, both lanes), 0 violations of the dtype-derived bound,
deterministic, streamed bitwise equal to resident. PACT bench on sparklina:
the q1024 E4M3 dense/shared groups 2.6-3.7x faster at M <= 8 and 2.5-3.5x at
M = 512/2048, BF16 R1024 1.7x and 2.2-2.5x; every other group within noise.
See §3.3 and `docs/measurements/2026-09-28-dense-fused-window.md`.

Re-stamped 2026-09-28 for the fused routed window MoE lane (tessera#640,
contract v42). The routed E4M3 and BF16 expert stacks are served by a NEW
launch identity by default: one persistent warp-specialised CUDA kernel
(`serving/csrc/routed_fused_window.cu`, `tessera.routed_fused`) that fuses
gate, up and the SwiGLU epilogue, runs the down projection into route-sorted
rows that a fixed-order per-token sum reduces (deterministic), claims
(expert, column-block, route-superblock) work items through a device counter
zeroed inside the captured region, and decodes each weight once per tile.
`native_window_moe.PackedWindowMoeBundles.adapter` takes it for every stack
the published predicate admits (rate 4 everywhere, window 14, no decoration)
and keeps the compact Triton adapter otherwise or under
`TESSERA_ROUTED_FUSED=0`; each adapter answers its own `launch_pair`, which
`moe_route` stamps. `native_extensions` gains two entries for the one source
(`tessera_routed_fused_e4m3`, `tessera_routed_fused_value`) and two
LANE-BEARING rows enter `scheme.ROUTE_LAUNCHES`, the first since v31, so a
cell derives the fused pair only at a rung the extension's own
`lane.requires` admits (q256 1024). A TP1 eager route census of the rate-4 u1
stub B on the GLM serving image recorded the fused pair on its q256 1024
stacks and the compact pair on its mixed-rate stacks, and the four window
routed cells (`tessera_{e4m3,bf16}_k1_routed_moe_sm121_{decode,batch}_resident`)
name the fused pair beside the compact pair on that receipt; flags, rungs
and every other cell are unchanged, and `scheme.EXPERIMENTAL_LAUNCHES` is
empty again. See §3.3 and `docs/measurements/2026-09-28-routed-fused-640.md`.

Re-stamped 2026-09-28 for the source-verifier seam (tessera#599, step 3).
`tessera._dev.suite_source` no longer parses PrismaBuild's snapshot, action or
closure records. A test population leaves an executor-generated file out of
its source hash only when a verifier, declared in `TESSERA_SOURCE_VERIFIER`,
vouches for it. Tessera still checks each vouched-for file against the commit.
`tools/merge_suite.py` now uses the no-verifier path and hashes all tracked
files. The seam remains available for other declared source verifiers. `src/tessera` now names a client only through the
`prismaquant.tessera.v1` wire-ID literals.

Re-stamped 2026-09-28 for the serving code identity (contract v41). A cell's
`runtime` block accepts an optional pair that names the Tessera code its
evidence was taken on: `tessera_commit` (40-hex, for a person) and
`serving_source_sha256` (for a program). The digest is
`tessera.serving.source_identity.serving_source_sha256()`, algorithm
`tessera.package_source.v1`: the paths and bytes of every source file in the
package (each `.py` file and each native source under `tessera/`), with paths
taken relative to the directory that holds `tessera/`. It is the whole package
rather than a computed serving closure: the closure measured 82 of 93 modules,
computing it means following string-named route builders through
`import_module`, and a digest that can be short is the defect the field rules
out. It reads files as bytes and never parses them, so
`tessera._dev.source_dependencies` sees a plain read, not a loader. An editable serve
records no commit, so the digest is what a consumer compares; the route-trace
header carries the same digest of the tree the serve started on
(`serving_source_sha256`, added under `identity_version` 1 because no known
field changed). The validator requires both fields or neither
(`contract.cell_runtime_code`, `RUNTIME_CODE_KEYS`). No cell carries them in
v41: none of the fourteen records the tree its evidence was taken on, and a
digest is only stamped when evidence is taken, never onto old evidence.
`tests/test_serving_source_identity.py` holds the digest to every source file
and checks that it moves on a serving, a lazily imported and a native source
edit.

Re-stamped 2026-10-05 for dev-mode source-pin stamps (CEO D32). The
run-identity comparisons that consumed this digest — the native shape-time
pipeline's before-device code identity and frozen-software context
(`tools/tessera_shape_time_worker.py`), the installed CPU preflight's
recorded commit and observed software context, and the panel/observation
validators' observed-vs-frozen runtime — go through
`tessera.dev_mode.seal_check`, the stdlib twin of `prismaquant.dev_mode`
(prismaquant#1147): dev mode is ON unless `PRISMAQUANT_DEV_MODE` is exactly `0`; on a
mismatch it prints one `[DEV-MODE]` line naming both values and the run
continues with the stored data, and certified `0` raises the site's verbatim
refusal. The worker loads the stamp policy from the producer checkout by
path under a private module name, never from the measured runtime, so a
legacy installed candidate without the helper still gets default-dev
semantics. A dev run also demands no clean tree, no Git identity and no
installation proof: the VCS provenance facts stamp (a tree with no derivable
identity retains the stored commit), no source digest is computed, the
installed contract against the frozen expected pin seals like every other
cross-pin comparison, and the panel seals the installed-record proof and the
preflight origin pair the same way. Only the
recorded RUN identity seals: execution semantics -- execution mode,
residency, TP geometry and requested serve flags, which say which case
actually executed -- refuse on any mismatch in both modes. The GLM MTP
draft shard narrowing (`mtp_draft_shards.install`) seals its inspected
loader source digest the same way: dev mode stamps and still installs the
narrowing; the whole-checkpoint fallback is the certified-mode decline. Unchanged in both
modes: the installed `runtime_contract.json` bytes against their own pinned
digest, the preflight module byte bindings, every evidence/bound-bytes
check, foreign runtime origins and import-environment isolation, mid-run
stability re-observations, and the fail-closed VCS commit resolution that
names what ran (`observed_commit`).

Re-stamped 2026-09-27 for the producer reuse authority (tessera#599, step 2).
Tessera no longer reads a client's records by itself. A rooted cached-unit
bundle (`tessera.cached_units.v2`) binds documents its producer wrote: the
catalog extension, the candidate overlay, each encoder-source adoption, the
reseal proof and the served-activation policy. `CachedUnitBundle(authority=...)`
now takes the producer's `tessera.cached_unit.ReuseAuthority`, which judges
those documents through four calls (`check_document`, `adoption_proof`,
`proof_authorizes` and `served_activations`). Tessera keeps everything it
owns: roots, producer packages, the exact path and SHA-256 bindings, adoption
coverage, the proof roster, the `tessera.cached_unit_warning.v1` record and the
served-activation comparison. A rooted bundle with no authority refuses with
`MISSING_REUSE_AUTHORITY`, and composition forwards the authority to every
child. Likewise, a Hessian reference binds its producer's canonical
calibration cache, so `ReferenceHessians`, `ReferenceHessianCollection` and
`ActivationSource.from_capture` take `canonical_capture=(schema, source)` and
refuse without it. `--producer-authority PATH` loads a producer's authority
file (a module defining `PRODUCER_AUTHORITY`) and hands both to the driver's
intake. Every driver that opens a producer capture declares it through
`tessera.producer_authority`, which holds its one help text and one set of
refusals: the exporter, `export_glm53_tessera.py`,
`glm_routed_owner_inputs.py`, `bf16_reach_roster.py` and
`tools/glm_cpu_cached_pack_probe.py`. The GLM CPU launcher passes an optional
`producer_authority` binding through. Contract v40 publishes the option as
data: `producer_interface.reuse_authority` names the option, the attribute,
the protocol and the drivers, and `tests/test_producer_authority_drivers.py`
derives the driver list from the tree. A producer passes the option only when
its pinned checkout's contract carries the block; an older driver does not
know the option. PrismaQuant's authority lives in its own
tree (`prismaquant/tessera_reuse_authority.py`) with its schema tests, so a new
client record version no longer needs a Tessera change. Legacy `.pt` captures
and v1 bundles need no authority. Bytes, wires, contract cells, serving
defaults and routes do not change (v40 is additive), and accept/refuse decisions are unchanged
for a caller that supplies PrismaQuant's authority.

Re-stamped 2026-09-28 for the #691 review fixes on the #687 schema. The
contract's `producer_interface.reuse_authority.drivers` (v43) lists the
supported exporter `src/tessera/export_serving.py` ALONGSIDE the legacy shim
`experiments/export_tessera_serving.py`, admitted explicitly by
`tests/test_producer_authority_drivers.py` via its re-export, so a producer
that has not moved its driver keeps passing `--producer-authority` to a path
that takes it. One validator owns the plan entry shape:
`serving_parts.validate_explicit_plan` and `export_serving.project_expert_plan`
route through `tessera.serving_plan.validate_serving_plan` (the probe's
accepted-here/refused-there sidecar disagreement is gone). Plans may declare
`"schema": "tessera.serving_plan.v1"` at the top level. The validator
accepts omission and rejects all other values, including `null`. The
exporter records the declaration as `plan_schema` beside the published
plan. For an explicit plan, the part manifest and sealed options must carry the same
`plan_sha256` string of 64 lowercase hexadecimal digits or both omit the field.
Legacy explicit-plan parts can declare `tessera.serving_plan.v1` in the manifest
when the sealed options omit `plan_schema`. Without a plan, `plan_sha256` and
`plan_schema` must be absent or `null` in both records.
The `producer_annotations` object replaces the `prismaquant_*`
annotation names. The exporter copies the object without reading it.
The exporter derives its code root instead of counting parents (installed-wheel
`export_identity` digests the package) and stamps the install's
`direct_url.json` commit when git cannot, refusing instead of `unknown` when
neither answers. `experiments/moe_plan_baseline.py` drives the real module,
not the shim's namespace. No cell, rung, route, format row or served byte
changes.

Re-stamped 2026-09-28 for the supported exporter and the published serving
plan (tessera#687). `experiments/export_tessera_serving.py` moved into the
package as `tessera.export_serving` (entry point `python -m
tessera.export_serving`; the old path is a shim), the stock-twin config
symbols its stock arm used moved with it to `tessera.stock`, and
`tessera.serving_plan` publishes the `--plan-json` schema
`tessera.serving_plan.v1` (per tensor `"PASSTHROUGH"`/`"BF16"` or
`{"grid","q256"}`; per `<moe>.experts` stack `{"grid","q256","source_layout"}`;
the two `prismaquant_charged_bits*` producer annotations are copied through
and never read). `family_for` and `module_scheme_key` moved to the same
module so a producer runs the fused-group check without importing
`experiments/`. `producer_interface.reuse_authority.drivers` names the
exporter at its new package path (contract v43) and the equality test scans
`experiments/`, `tools/` and `src/tessera/`. No cell, rung, route, format row
or served byte changes.

Re-stamped 2026-09-27 for concurrent window rate calls (tessera#668). At a
mixed-rate window rung, a window span yields all of its rate calls as a tuple,
and the batched LDLQ driver runs them on per-thread CUDA side streams
(`TESSERA_WINDOW_RATE_STREAMS=0` runs them serially). Bytes, contract cells,
serving defaults and routes do not change. §3.1b carries the measured deltas.

Re-stamped 2026-09-27 for the v3 catalog extension in rooted cached units
(tessera#670): `CATALOG_EXTENSION_SCHEMAS` adds
`prismaquant.joint_catalog_extension.v3`.

Re-stamped 2026-09-27 for the served recipe in the package (tessera#662).
`tessera.export.served_recipe(grid, q256, structure)` moved out of
`experiments/export_tessera_serving.py` into the package, and
`tessera.structure` now owns the structure names that `tessera.serving.scheme`
re-exports. The cached-unit identities take the structure:
`encoding_input_identity` and `unit_input_identity` stamp
`served_recipe(grid, q256, structure)`, and `_check_wire` admits the spelling
of each structure its schema serves. A dense receipt admits `dense` only; a
projected receipt admits every structure. Without a structure, the stamp is
the research `wire_recipe` spelling, byte for byte, so no existing receipt and
no K1 or E2M1x2 q896 wire moves. The only new stamp is a routed E2M1x2 stack
below the cap, which now records and adopts the span-2 TCQ wire the contract
attests. The exporter's cached intake passes `routed_moe` for a projected
unit. It refuses a historical producer that takes no structure only at a rung
where the structure changes the wire. No contract cell, serving default or
route changes.

Re-stamped 2026-09-27 for compact serving-manifest serialization (tessera#635).
New main, stock-twin, merged-part and fresh residency-refresh manifests use
`checkpoint_identity.write_serving_manifest`: UTF-8 JSON with `separators=(",", ":")`,
no indentation, and the existing insertion order. Parsed values, wire payloads,
contract cells and serving gates do not change. Readers accept old pretty JSON
and new compact JSON; shell lane display parses JSON instead of whitespace.
File attestations still hash actual disk bytes; canonical cached-unit identities
remain canonical. Existing artifacts and their bound digests are never rewritten
for whitespace alone. The real-artifact size comparison is recorded in
`docs/measurements/compact-serving-manifest-2026-09-27.md`.

Re-stamped 2026-09-27 for the approved M3 TP2 observer integration
(tessera#650; PrismaQuant#1463). The clean `e3f75d880` producer protocol is
integrated without its uncommitted profiler-health work. Integer TP1 retains
its exact v2 report bytes; integer TP2 emits per-rank v3, a shared rank-world
roster and a whole off-step observation, with null placement obligation and
`certifies_placement: false`. Other worlds refuse. CPU fixtures are protocol
and refusal evidence only; no runtime cell, serving default or placement
admission changes, and Tessera does not import PrismaQuant.

Re-stamped 2026-09-26 for manifest-kind full-engine route qualification
(tessera#648, PACT M3). The step-4 launcher retains the manifest's explicit
`routed_moe` structure as trace kind `moe`; absent structure retains the
serving manifest's legacy `dense` meaning. Mixed families are partitioned
by kind, not guessed from prefixes. Qualification checks each kind's exact
native symbol/decoder, activation contract, residency, module count and named
roster independently. Unknown kinds, crossed identities, unnamed routed
modules and fallback launches refuse. Dense-only callers keep the previous
count/names interface. Preflight reads `scheme.route_launches` for each
present kind; CPU tests bind the JSON-only qualifier's table to that owner.
This fixes a producer false refusal, not a runtime-contract cell: contract
v39, serving defaults and release gates are unchanged. A successful dispatch
qualification alone establishes neither fixed-resource completeness nor a
runtime provenance relation; those remain independent consumer gates.

Re-stamped 2026-09-26 for the GLM-image E2M1 cells and the rung widening
(tessera#604, second half; contract v39). Eight TP1 eager resident route
censuses of eight-layer GLM-5.3-Flash stubs on the GLM serving image
`localhost/prismaquant/spark-vllm-nccl230@sha256:f8dbe1a0...` recorded all 21
Tessera modules of each stub served in both regimes, `problems: []`, on wires
cut from the union encode campaign with no new encode
(`docs/measurements/tessera-glm-u1-census-2026-09-26.md`,
`experiments/results/glm53_u1_stub_d_tp1_eager_census.json` and its seven
siblings, replayed by `tests/test_glm_u1_census_cells.py`).

WITHDRAWN, each for a launch this build cannot make:
- the routed `TESSERA_E2M1_K2` pair on image `a5424378...`, which named
  `(vllm.fused_moe.modular_kernel, torch_materialize_stock)` at q256 128..896
  (`nvfp4_moe_route` always builds the native grouped stacks);
- the dense `TESSERA_E2M1_K2` pair on the serve-image pin, which named
  `(torch._scaled_mm, native_span2)` (`nvfp4_route.apply` runs
  `tessera.kernel_a4.a4_span2_gemm` on every forward).

Both launch rows leave `scheme.ROUTE_LAUNCHES`. LOST, with no replacement:
E2M1 dense on the pin image (and its 2026-09-02 batch KL lower bound), E2M1
dense at streamed residency, E2M1 in compiled mode, and routed E2M1 at q256
128..768.

MINTED on the GLM image: `tessera_e2m1_k2_{dense,routed_moe}_sm121_{decode,batch}_resident`
at q256 896 on `(a4_span2_gemm, native_span2_gemm)` and
`(a4_span2_grouped_gemm, native_span2_grouped)`. Both A4 pairs leave
`scheme.EXPERIMENTAL_LAUNCHES`, which is now empty. The routed ids reuse the
withdrawn scope's spelling.

`TESSERA_E2M1_K2` keeps `tensor_parallel.max_world_size: 2`. Its v29
world-size receipt ran the materialising route v39 withdraws, so the native
span-2 route and its rank-cut admission
(`lane_planes.require_native_select_plane_admission`) were checked separately.
A TP2 eager resident route census of the all-E2M1 stub D ran on the GLM image
across sparky and sparklina (ray executor, census tool at 62f9e1ce5). Every
one of the 21 modules on each rank served on the two native A4 launches, with
`problems: []`. Dense modules were cut on both axes, and each routed stack's
intermediate was halved to 1024, the down projection's row extent. Every
rank-local extent is a multiple of 32. The receipt is
`experiments/results/glm53_u1_stub_d_tp2_eager_census.json`, replayed by
`tests/test_glm_u1_tp2_census.py`. This census is a route receipt only. The
KL-bearing `world_size_receipts` entry is still v29's.

WIDENED on the same image and launches as v38: dense E4M3 to
832/864/896/928/960/1024/1088, dense BF16 to 832/864/880/896/928/960/1024/1088,
and routed E4M3 to 832/864/896/928/944/960/1024/1088. Routed BF16 stays at 1024.
The format rows' attested rungs and `attested_wire` stamps widen to match.
Several rungs rest on a single module or stack: dense BF16 864/880/896/928 and
dense E4M3 864/896/928 on layer 7's shared-expert `down_proj`, and routed E4M3
rungs other than 832 on one stack each.

`activation_quantizers.platforms.sm_121` gains the GLM image's table, which is
byte-identical to the `a5424378` one.

Still not attested: compiled execution, TP > 1 beyond the E2M1 route census
above, streamed residency, quality and timing. The native routed kernels
measure 1.2-5.9x slower than vLLM's stock fused MoE on the same wires
(tessera#640); that is a performance finding, not a change to any cell.

Re-stamped 2026-09-26 for dense native TP2 receipt preparation (tessera#637).
The research harness uses the existing routed NCCL context and peer-resource
exchange, the dense loader's rank-local cuts, and complete row-parallel apply
including vLLM's all-reduce. CPU contract tests are not a two-device receipt;
no GPU timing, served-quality, contract-cell or runtime-pin admission is implied.
PrismaQuant's independent dense panel freezer still needs a world-aware input
contract (prismaquant#1429); its table world-equality gate remains unchanged.

Re-stamped 2026-09-26 for the TP2 full-engine observer producer contract
(tessera#399). The existing TP1 resource report v2 and timing observation v1
retain their scope. An explicit TP2/eager/resident run now binds each actual
worker rank to its physical GPU UUID and a `VLLM_HOST_IP` verified on that
worker's local interface. Resource report v3 is one rank per envelope but
carries `observations.rank_world` with both raw capture paths/digests. Its raw
plan also retains the exact artifact source object and per-file stat seals
from two matching SHA-256 passes through one no-follow descriptor. The second
pass rejects content changes hidden by equal size and timestamps during hashing.
For the roughly 24 GB served weights, full attestation now reads and hashes
roughly 48 GB instead of 24 GB. At the measured local sequential read-and-SHA-256
rate of 0.408 GB/s, that is about 118 seconds instead of 59 seconds, adding
59 seconds. This rate came from three passes over a generated 2 GiB local tmpfs
file, with creation excluded; slower storage can increase the cost. The second
full hash is deliberate and must not be optimised out. A possible future
refinement is `statx` `STATX_CHANGE_COOKIE` (`i_version`), where the kernel supports
it, as an extra cheap change signal.
Later metadata checks reuse the seals without rehashing the 24 GB weights when
the shared file identities remain stable. The read-only KV v2 record binds
rank/device/host and configured capacity.
Timing capture v2 prices routed apply plus the actual late final all-reduce as
two disjoint owner segments, leaving intervening shared and transform work
in direct fixed gaps. Timing observation v2 cites both ranks' raw arms,
profiles, host logs, plan, run and explicit impact policy and retains samples
and rank vectors; its proposed coordinate is the slowest rank's median of
per-sample direct gap sums. Missing peer, policy, trace/collection evidence or
stream join refuses timing. The current post-stop CUPTI drop query resets on
read and omits Kineto callback consumption and global/NCCL queues, so timing
v2 remains unavailable until a cumulative collection-health witness exists.
Report v3 also carries a raw-recomputable whole
off-step Torch live peak including resident bytes, explicitly only a witness
for the captured assignment. Candidate-specific placement still needs
independent ownership/invariance and external allocation reasoning. CPU
protocol fixtures establish contract behavior only; no TP2 GLM observer
capture or fixed-resource admission is claimed.

Re-stamped 2026-09-26 for the bounded full GLM-5.3-Flash TP2 serve
(tessera#626). With both routed-window staging fixes on merged Tessera
`f790bcc1aaa039388f6218ae3ef70155a8a9e6fa`, the unchanged 120-shard
checkpoint reached READY and generated three short text replies in resident,
eager TP2. This diagnostic used rank 0/API on sparklina, rank 1 on sparky,
stock `--language-model-only`, 0.5 GiB KV per rank and maximum length 1,024.
Both hosts passed the 24 GiB MemAvailable READY gate, but sparky briefly fell
27,520 kB below that margin during a 1,023-prompt-token plus one-output-token
request. The request completed and the 16 GiB watchdog did not fire. This is
bounded evidence of short text generation and exact-context admission, not
continuous 24 GiB slack, long-context capacity, multimodal, graph, MTP or
served-quality qualification. See
`docs/measurements/tessera-glm53-full-tp2-text-serve-2026-09-26.md` for the
configuration, responses, both-host telemetry and controlled teardown. No
serving default, contract cell, wire, arithmetic or runtime pin changes.

Re-stamped 2026-09-26 for the GLM MTP draft namespace adapter
(tessera#631). The checkpoint keeps its original
`model.language_model.layers.<N>.*` names and cached-unit identities. Stock
`Glm5NextMTPModel` maps those names to `model.layers.<N>.*` and constructs the
decoder under `model.layers.<N>.mtp_block.*`. Tessera resolves that additional
segment only during `get_quant_method`, when vLLM's current speculative
configuration identifies the exact MTP draft architecture and its declared
layer range. The outer HF config supplies the architecture and the draft
model's `hf_text_config` supplies its layer geometry. The mapped declaration
is a lookup key; the actual module prefix
continues to own the loader and route record. Missing draft context, another
architecture, an out-of-range layer or two declarations for one module remain
refusals. This establishes name resolution, not a served MTP route, output
quality or runtime measurement; the selected BF16 R1024 MTP draft remains
unmeasured even though a non-MTP routed cell covers that rung.

Amended 2026-09-28: the pinned GLM image hands the draft decoder layer its bare
prefix, so its Linears reach `get_quant_method` as `model.layers.<N>.*` while
`named_modules` still inserts `mtp_block`. The adapter resolves both spellings
against the draft's mapped view, under the same guards, and refuses when both
spellings of one module are declared. The served PACT balanced export refused
at engine start on `model.layers.45.mlp.shared_experts.gate_up_proj` before this.
Stock MTP reuses the target quantization config object while its own model
class applies a second source-name mapper. Tessera retains immutable original
declarations and separate mapped views, so the draft mapper reads checkpoint
names rather than the body's already mapped names; body lookups continue to
use the target's view. An MTP lookup is admitted only when exactly one view
owns its derived draft module name.

The route census may additionally request the stock one-token GLM MTP
speculative mode (tessera#631). It partitions the checkpoint's original
declarations by its `num_hidden_layers`/`num_nextn_predict_layers` range:
the existing target census still reads the body through `LLM.apply_model`,
while a bounded `LLM.collective_rpc` asks each worker's own
`get_draft_model()` for its mapper, route records, lane refusals and rank
identity. It returns no model object. Draft route attributes are cleared before
each actual draft `nn.Module` forward through census-only pre/post hooks, so
a warmup or earlier call cannot pose as the observed dispatch. The hook keeps
the first and latest scalar route records per observed regime and a call count;
it retains no tensors and is removed after the arm, including on generation
failure. Requested prompt count is not an observed M, and target prefill is not
draft prefill. The draft block in the additive receipt preserves original source
targets beside actual `.mtp_block` module names and checks every rank.

Amended 2026-09-28 (tessera#681): with `num_speculative_tokens = 1` no forward
is one row. Each generation step verifies k+1 = 2 tokens on the target, and the
draft's one forward per step runs over the same two, so a decode phase keyed to
the contract's one-row `decode` regime cannot be satisfied. The served GLM-5.3
BAL TP2 census `u4-BAL-20260928T0540Z-2c-r5` was refused on 533 problems while
every route was correct. `census_phase_plan` now derives this run's phase table
from the speculative config and leaves `contract.CENSUS_PHASE_REGIMES`
unchanged. Prefill expects M = the prompt, and the generation phase expects
M = k+1, which is the batch regime and so the batch cells. Every body and draft
record is checked against that exact M. A target at M1 means the draft was not
engaged, and an M1 draft call is inconsistent with k = 1; both are refused.
The draft's prefill phase is the observer's first multi-row call and its
generation phase is the latest, and the two must be distinct calls at those Ms.
The receipt stamps `decode_regime_served: false`, `num_speculative_tokens`,
`generation_step_m`, `phase_regimes` and `phase_expected_m`. The one-row
attestation therefore belongs to a census taken without a draft, whose
behaviour is unchanged. `validate_census_observations` holds every check the
census makes on its recorded observations, so a stored receipt can be replayed
without an engine; `tests/test_route_census_mtp_step.py` replays the r5
records from a trimmed fixture. This is observation capability, not a new cell
or a model-fit claim.
Draft decoder coverage requires the family-owned native launch in each
observed phase, including `native_window_moe_compact_bf16`. A fallback record
cannot qualify the draft just because its route publishes that pair.
The stock `--language-model-only` engine argument is forwarded only when
explicitly requested and recorded as text-only scope in the receipt. An
explicit `--max-num-batched-tokens` census cap likewise reaches the stock scheduler
and receipt only when supplied, permitting the bounded full-body serve's
token/memory scope to be reproduced. A successful raw native route at an
unlisted rung has cell agreement `null`:
that observation can support review of a new cell, while the production
admission gate continues to refuse until the cell and runtime pin are published.

Re-stamped 2026-09-27 for explicit cached-adoption proof admission and
multi-rung served-activation policies (tessera#644). `CachedUnitBundle` defaults
to strict proof authorization; a caller may explicitly select permissive mode,
which retains structured per-unit warnings through composed cohorts and export
receipts. All identity, bound-document digest and wire checks remain hard
failures. The v2 served policy takes its A4 rung scope from its format list;
v1 retains its single-rung behavior. No runtime contract cell, kernel, launch,
wire byte, recipe or serving qualification changes.

Re-stamped 2026-09-26 for independent cached-unit cohort composition
(tessera#630). `tessera.cached_units.v3` binds original v1/v2 child manifests
by canonical absolute path and file SHA-256. Their complete, disjoint unit
rosters must equal the selected producer plan and each child must identify the
same whole checkpoint. A v1 child binds its one historical encoder package by
original source seal; a v2 child retains its own producer roster, migration
adoptions, catalog authority and served-activation policy. The exporter uses
each child's original files and identity factory, and records each child
binding and policy separately. No wire bytes, encoder recipe or serving lane
changes.

Re-stamped 2026-09-26 for canonical Hessian reference collections
(tessera#625). `ActivationSource.from_capture` accepts a
`*.collection.references.json` document through the existing `--hessian`
argument. The closed collection binds two or more existing v1 reference
documents by absolute path and SHA-256, requires their calibration provenance
to agree and their committed unit sets to be disjoint, and declares the exact
union roster and its `tessera.hessian_capture.v1` content seal. Each child
retains its own canonical capture/census binding and byte bounds. The owner
serves one unit through that child's existing checked reader; cached-unit
identities still derive source, H, recipe and encoder facts independently of
their receipts. The collection binding and consumption receipt name each
child separately, including its verified reads and commitment-only uses.
The single-reference document, binding and receipt retain their v1 spelling.
No serving lane, wire, encoder recipe or runtime pin changes.

The reusable JIT output lease lasts until its last holder exits or calls
`exec` (tessera#1161). When workers share `TORCH_EXTENSIONS_DIR`,
the first worker can reuse a completed build. Other workers create private
directories atomically and compile their own copies. Only a successful build
clears its marker. Retries use a fresh directory if a marker remains. Test
harnesses can remove their cache root after all workers exit.

The mHC and multi-term NVFP4 loaders reserve their output paths before linking (tessera#2205).
When a caller supplies an mHC build directory, the loader creates its guard and workspaces inside that directory.
The mHC loader checks the path that the compiler returns against the library path in its reserved workspace.

The original `_tessera_guarded_v1` directory holds the shared build flock
(tessera#600). That flock serializes torch's `load` and permits stale baton
cleanup. A forked child closes its inherited build guards and retains the
output lease for its inherited mappings. The retained MLA builder checks its
build manifest under its own lock.

Native operator research receipts may freeze an execution-only panel before
joint distortion completes. Dense and whole-MoE raw schemas carry original
wire, source, calibration, tensor, routing and runtime identities but no cost
or probe digest. Later PQ binding retains the raw receipt verbatim and joins
only the same measured execution to actual final joint rows. Compact dense
and grouped owners expose retained tensors to the receipt census; resident
bytes deduplicate their CUDA storages alongside registered module state.
Legacy materialisation is not an automatic substitute for compact acquisition.
A source router protocol records its actual epsilon (GLM `1e-20`, LFM `1e-6`).


Allocation, export and serve for Tessera checkpoints: who proposes rungs,
who prices bytes, and what has to be served before an allocation ships.
Numbers below are citations, not claims -- each points at the measurement or
the code that owns it.

Re-stamped 2026-09-26 for the second routed window staging path
(tessera#626). The same per-stack scratch dict now reaches
`window_repack_stream_cuda`, so its existing `_plane_words` helper reuses
the word-reversal source and destination buffers. After the earlier BODY
transfer fix, an exact full-export replay still grew CUDA reserved memory by
20 MiB per callback near callback 33,000; its allocator snapshot located the
missed `_plane_words` call. With the word staging connected, reserved memory
was flat from callbacks 33,000 to 33,200 on both TP ranks while active packed
intake bytes were unchanged. The matched counters and both-box host evidence
are in `docs/measurements/tessera-glm-window-loader-scratch-2026-09-26.md`.
The bounded replay stopped at callback 34,000; it did not itself prove
full-model READY or generation. The separate later text-only diagnostic serve
is recorded above. Wire bytes, arithmetic and contract v38 did not change.

Re-stamped 2026-09-26 for the routed window loader's BODY staging
(tessera#626). The compact expert intake now gives both the window repacker
and TP row-history reader one reusable, caller-owned device buffer per routed
stack, cleared at finalize. Under vLLM's `max_split_size_mb=20` context the
prior fresh transfer left a 20 MiB allocator slab per wire; at a matched
2,500-callback boundary, CUDA reserved fell from 49.75/61.81 GB to 15.54 GB
on the two TP ranks while active packed intake stayed 5.61 GB. The exact
before/after counters, both-box Netdata and the boundary's limits are in
`docs/measurements/tessera-glm-window-loader-scratch-2026-09-26.md`. This is
a load-memory change; the wire, arithmetic, contract v38 and cell claims do
not move. The separate later text-only diagnostic serve is recorded above.

Re-stamped 2026-09-26 for the GLM-image window cells (tessera#604, contract
v38). One route census of a GLM-5.3-Flash stub (one dense and three MoE
layers) on the GLM serving image
`localhost/prismaquant/spark-vllm-nccl230@sha256:f8dbe1a0...`, TP 1, eager,
resident, recorded all nine Tessera modules served in both regimes with
`problems: []` (`experiments/results/glm53_x_stub_tp1_eager_census.json`,
`docs/measurements/tessera-glm-x-census-2026-09-26.md`). Eight cells are
minted on that image: dense `TESSERA_E4M3_K1` and `TESSERA_BF16_K1` at
`q256` 832/1024/1088, routed `TESSERA_E4M3_K1` at 896 and routed
`TESSERA_BF16_K1` at 1024, decode and batch, all `route_only`. The folded
dense GEMM pair and both compact window MoE pairs leave
`scheme.EXPERIMENTAL_LAUNCHES`; only the two A4 pairs stay. The FP8 routed
`torch_materialize_stock` launch leaves `scheme.ROUTE_LAUNCHES`, because this
build always publishes the compact reader and so cannot make it. The two
`eugr/spark-vllm@0afec8d4` routed E4M3 cells that named it are WITHDRAWN, and
with them the only packaged smoke record and the LFM batch KL bound: an
evidence downgrade, stated as one. The format rows gain the new rungs and their
`attested_wire` stamps. Not attested: compiled execution (tessera#508), TP > 1,
streamed residency, quality, timing. `tests/test_glm_x_census_cells.py`
replays the receipt against the table. The routed `TESSERA_E2M1_K2` cells are
untouched.

Historical record: contract v37 (2026-09-25, tessera#614) folded the row scale
into each BF16 weight before the dot. That build used
`native_window_gemm_folded` and withdrew the earlier v34 epilogue cells.
The v37 decision matched the earlier pricing render. Contract v59 replaces
that render and removes its selectors and materializers. Neither the earlier
epilogue receipts nor the folded receipts qualify the new decoder identities.

The historical profile reported a +5.0% median cost across the GLM dense
shapes: +7.3% at M=1 and +3.5% at M>=512. These numbers describe that build
only (`docs/measurements/tessera-window-gemm-folded-profile-2026-09-25.md`).

Historical record: contract v36 (2026-09-25, tessera#609) added the BF16
production expert builder on the compact native window lane. Its
`native_window_moe_compact_folded` pair used the earlier per-weight BF16
conversion and initially had no served cell. `moe_route.census_expected`
included experimental pairs so a census could identify that dispatch.
Contract v59 replaces the arithmetic and decoder identity; old receipts
remain historical evidence only. The compact
lane no longer registers the stock fp8 expert tiles at `create_weights` (zero
size for both families), which at GLM-5.3 scale was about 10.9 GB per layer
that nothing read.

Re-stamped 2026-09-25 for the third per-image fp4 table (tessera#607,
contract v35). The routed `TESSERA_E2M1_K2` cells execute on
`localhost/prismaquant/spark-vllm-nccl230@sha256:a5424378...` (the
`eugr/spark-vllm@0afec8d4` build with NCCL 2.30.7), and that image had no fp4
activation table of its own, so an fp4 cell on it had nothing to be priced
under (v33 rule: one table per executing image). The generator ran inside it
on a GB10 and emitted 11 vectors byte-identical to both published sm_121
tables. Additive: one list entry; no cell, rung, route or launch moves.

Re-stamped 2026-09-21 for the dense window-GEMM census (tessera#545,
contract v34). The launch `fp8_route.apply` and `bf16_route.apply` have made
since `1b767a207` -- `tessera::window_gemm_dense` / `native_window_gemm` -- is
now SERVED on the record: four route censuses on the `sm_121` platform's own
`serve_image`, eager, on a GB10, each recording all 112 declared modules on
that pair in BOTH the decode and the batch regime, in both residency modes,
for `TESSERA_E4M3_K1` at `q256 1024` and `TESSERA_BF16_K1` at `q256 1792`,
`problems: []`
(`docs/measurements/tessera-window-gemm-census-2026-09-21.md`). Four cells --
`tessera_{e4m3_k1,bf16_k1}_dense_sm121_{decode,batch}` -- are minted and the
pair LEAVES `scheme.EXPERIMENTAL_LAUNCHES`; the two changes are one change,
because `_validate_cell_executes` derives `executes` from `route_launches`
with `include_experimental=False`. This is what the 2026-09-17 re-stamp below
said would earn the withdrawn cells back, and it earns back only this launch:
the A4 pairs are deferred with the NVFP4 lane (tessera#575) and the compact
window MoE has no served receipt. SCOPE, not absence: `execution_modes`
`["eager"]` alone -- compiled dense launch agreement is unsupported by the
census tool -- grade `route_only` on all four because no KL arm was run, smoke
`not_recorded`, one rung per family, `sm_121` only (the gfx1201 BF16 cells v31
withdrew are NOT restored), TP 1. ADDITIVE for a lane reader; not additive for
a reader that derives `executes` from `scheme.route_launches` itself.

Re-stamped 2026-09-22 for `SourceDigestCache.adopt` (§ source digest cache):
a public adoption entry point replaces callers writing entries through the
cache's private `_record`/`_entry_path`/`_key`. No default moves.

Re-stamped 2026-09-19 for the HIP `_mul` spelling (tessera#481,
§3.1): `window_viterbi._mul_asm` selects the AMDGCN spelling on a ROCm build,
still unverified -- wsl-gpu offline -- so `fused_available()` keeps refusing
HIP and no default path moves.
Re-stamped 2026-09-19 for the per-image activation table (tessera#555):
contract v33 carries the fp4 table under a second image -- the GLM-5.3
campaign serving image, published to the LAN registry for a digest -- because
two builds of one operator are two objects and the RobTand/prismaquant#719
image gate refuses a
cell executing under an unattested one. The campaign runtime emits
byte-identical vectors to the stock table, so the lane's patches do not move
the quantizer; the platform entry is now a list of one attestation per image
(activation-quantizer schema v2). NUMBERING NOTE: drafted as v32; PR #560
leg 2 landed its v32 first (routed reader widen), so this change is v33.

Re-stamped 2026-09-19 for the manifest resident fix (tessera#557): the
exporter prices every resident row -- the BF16 `row_scale`, the NVFP4
`trellis_input_global_scale`, and the memoised trellis tables the NVFP4 load
pins per trellis -- so the mixed3 capture re-derived over the fixed figures
closes `worker_startup` (112 of 112 units, 0 unpriced bytes; PB action
`46163222517b`). Per-module pricing of the shared tables is exact for one
NVFP4 unit per trellis and refuses by exact inequality otherwise; the shared
term that prices them once is still owed. The tessera#548 shared rows keep
every resource term null on the mixed3 captures.
Re-stamped 2026-09-18 for contract v32's full-domain routed E2M1_K2 rates
(tessera#506, leg 2). The `TESSERA_E2M1_K2` reader range widens from the
single rung [896, 896] to the trellis domain [128, 896] step 128, and the two
`routed_moe` cells (`tessera_e2m1_k2_routed_moe_sm121_{decode,batch}_resident`)
widen with it, so a routed E2M1x2 export at any in-domain rung passes the
export serving gate without `--allow-unserveable` and names both cells in
`attested_by`; off-domain rungs (64 below the grammar, 1024 above the cap,
off-step 448/700 inside it) stay refused. The attestation is the seven-rung
green load receipt (PB action
`a186d7bc6f1f111d856ee734d7c3359eb957d116ec82ba92a087961d748c2092`: every rung
loads byte-identical through `TesseraNvFp4MoEMethod` on GB10, resident), with
the rung-896 control (`de8bc7dada4e...`) and the CPU encode receipt behind it;
the v32 changelog entry names all three receipts and states the cell scope.
Served ROUTED stacks below the cap carry the span-2 TCQ spelling
(`served_recipe` promotes the research WINDOW default to TCQ for
`STRUCTURE_ROUTED_MOE` only, because the routed path decodes TCQ only; a
dense module keeps WINDOW below the cap and is refused at export --
tessera#560 D2b) --
necessary, measured-worse (1.36-1.43x vs 1.06-1.10x EXL3 at 2.5-3.5 bpp,
`docs/tessera-one-format.md` §4), and stamped per rung in `attested_wire`.
Both cells stay `route_only` with smoke `not_recorded`.
Re-stamped 2026-09-18 for the v2 full-engine resource report (tessera#558,
the PrismaQuant D37 ship-gate leg). `tessera.full_engine_resource_report.v2`
carries the reservation witness beside the allocated composition:
`derived.reserved_peak_bytes` (the maximum `memory_reserved_bytes` over the
resident-after-load startup samples), `derived.reservation_slack_peak_bytes`
(reserved minus allocated at that same sample) and
`derived.reservation_witness` naming the source record, with
`observations.allocator_config` binding the `PYTORCH_CUDA_ALLOC_CONF` the
reservation is a function of. The worker samples
`torch.cuda.memory_reserved()` beside `memory_allocated()` at arm and refuses
a reserved sample below the allocated one; the capture configuration's
`environment` block must name the allocator policy (including `"unset"`) or
`prepare` refuses, so `configuration_sha256` moves when it does; a claimed
witness without the binding is refused at assembly, and an unbound capture
without a claim assembles with nulls, so v1-era artifacts stay readable. No
priced term moves: the witness is published beside the seven-term composition
the consumer recomputes, and every domain gate is unchanged. The scope states
what the number is not: one load-point sample per rank, not a run-long
reserved series. Consumer-side acceptance (prismaquant#718) must read v2
before the gate can enforce the reserved extent. See Sec. 2.4 and
`docs/design/full_engine_resource_report.md`.

Re-stamped 2026-09-18 for the full-engine derivation layer (tessera#399,
§2.4): allocation ownership by declared rule (`owner_views`), all six partition
domains checked, `derived.admission` / `fixed_resources` / `timing_terms`
derived rather than hard-set, the timing observation record, and report schema
v2. Two named holds keep every resource term null on the mixed3 captures: the
tessera#548 shared rows and the exporter's manifest resident figure, which
omits the BF16 `row_scale` and the NVFP4 global scale.

Re-stamped 2026-09-17 for the window-GEMV cell withdrawal (tessera#538,
contract v31). The `lane_eligibility` cells that named the dense window-GEMV
dispatch are REMOVED, and `scheme.ROUTE_LAUNCHES` no longer carries its three
dense launches. `1b767a207` left `fp8_route.apply` and `bf16_route.apply`
making exactly one launch each -- `tessera::window_gemm_dense` /
`native_window_gemm`, raising rather than falling back -- so the eight cells
(`tessera_e4m3_k1_dense_sm121_*`, `tessera_bf16_k1_dense_{sm121,gfx1201}_*`)
published arithmetic the build cannot make. They are withdrawn rather than
re-tagged: every receipt behind them predates that commit, so naming the
native GEMM in them would claim a measurement that never ran, and that launch
sits in `scheme.EXPERIMENTAL_LAUNCHES` precisely because no cell attests it.
CONSUMER-VISIBLE AND NOT ADDITIVE: dense `TESSERA_E4M3_K1` at `q256 1024` and
`TESSERA_BF16_K1` at `q256 1792` are no longer `device_qualified` on `sm_121`,
and `gfx1201` keeps its platform entry with no cells and a null `serve_image`.
Dense EXPORT is not blocked: `scheme.refuse_unserveable_wire` bounds a dense
module by the format row's `reader_rate_range_q256`, and only a `routed_moe`
stack reads `scheme.attested_cells` -- no routed cell moved. What changes is the
attestation a consumer reads: on those two dense rungs it now reads absence,
which resolves unattested. The gate that missed this is closed in
the same commit: each route module owns its `DENSE_LAUNCH` at the emit site and
`tests/test_serving_contract.py::test_the_dense_launch_table_is_the_launch_apply_makes`
asserts the table equals it, so the table can no longer outlive the dispatch it
describes. The lane schema does not move; a v10 reader resolves the withdrawn
combinations as absent, which is the answer it already defines for them. See
§3.3 and §4.5.

Re-stamped 2026-09-17 for the reading of contract v29's single-rank KL
(tessera#514, §3.8). The world-size receipt's 4.26x A4 excess over the BF16
control at the median |d logprob| is a divergence between two worlds of one
quantized checkpoint, not error the sharded path adds: against the BF16
reference the A4 stub's KL is the same at TP1 and TP2 (0.07471 vs 0.07484,
ratio 1.0017, 95% CI [0.990, 1.014]), the TP2 delta re-draws 18.9% of the
quantization noise, and its added-error share is 0.7% (CI [-1.6%, +3.0%]),
all from the receipt's own four payloads
(`experiments/results/glm53_a4_stub_tp2_reference_kl_514.json`,
`docs/measurements/tessera-glm53-a4-stub-tp2-excess-resolved-2026-09-17.md`).
On the pinned image's own operators a TP2-sized perturbation flips about 1%
of E2M1 codes and 2.5% of E4M3 codes and leaves each quantizer's error
variance unchanged to 0.5%, while its own power grows 72-87x through the E2M1
quantizer and 26x through the E4M3 one -- which is why a TP-vs-TP comparison
on a quantized checkpoint grows and the reference KL does not. Nothing in the
contract moves; the receipt keeps `route_only`.

Re-stamped 2026-09-17 for the census's engine budget and its decoder claim
(§4.5g). A receipt said nothing about what the engine was allowed to spend, and
the tool could not bound the KV cache at all: `--gpu-memory-utilization` is a
fraction of the DEVICE's total and vLLM fills whatever it leaves with KV, so on
a serve whose allocator is capped below that fraction the KV fill is what
reaches the cap. Measured on sparklina over
`denseA8A16-layers0-1-20260917`: the a4cap plugin verified the requested 24.0
GiB fraction exactly (0.197327678710216 of 130593964032 B), vLLM computed 17.26
GiB of KV from a 121.63 GiB device, and the model's own attention kernel OOM'd
23.30 GiB into the 24.00 GiB cap. The tool now takes
`--kv-cache-memory-bytes` (bound the cache inside the fraction),
`--max-num-seqs` (the concurrent-sequence limit, which a bounded KV budget also
bounds through the Mamba block cache that vLLM builds from it) and
`--require-decoder` (name the launch the arm exists to measure, so a route's
materialised fallback cannot pass), and publishes `memory_budget`, `scheduler`
and `decoder_coverage`. Every one of those is ADDITIVE WITHIN
`tessera.serving.route_census/2`, so a command line written before the
arguments builds the engine it always did and writes the receipt it always
did. No wire, route, launch row, cell, rung, grade, qualification or packaged
contract moves.

Re-stamped 2026-09-17 for the GLM routed owner's runtime path (§2.5). The
whole-owner receipt at `experiments/bench_native_moe_operator.py` no longer
carries a hardcoded family, rung, tensor-parallel degree or route: the owner's
format name is resolved through `scheme.route_for_grid` to a family, grid,
body, plane and activation contract (`owner_wire`), the sidecar the loader
validates is built from that wire at the module's own geometry
(`owner_scheme`), the serving document's `tensor_parallel_size` must equal the
geometry's (`resolve_serving_config`), the execution record is the geometry's
own (`owner_execution`), and the panel's route must be a pair the plugin's
launch table admits for that family at that world (`owner_launch_pairs`). A
world above one is bound from a live `torch.distributed` group
(`bind_owner_rank`) with an explicit tcp rendezvous, and the operator requires
the runtime's own final all-reduce at that cut. The LFM owner's record, wire
and sidecar are unchanged field for field.

A request may also split the source out of the tensor file -- one CPU
`source_path` read per member, renders/phase/bias on the device -- and the
source and render proof tensors are released before the timed region (§2.5).

A member's name is the producer's own spelling -- the role's
`<owner>.<expert>.w1` or the projection's `<owner>.<expert>.gate_proj`,
resolved through `MOE_SHARD_PROJECTIONS` -- and its source container is the
module's width at every world while its render is this rank's cut
(`member_unit_spellings`, `check_member_geometries`; §2.5).

The operator receipt also names its own context, so a factory observation is
never read as an engine one: it is
`standalone_factory_context_not_full_engine`, with no KV cache to charge
(`operator_context_scope`; §2.5).

The runner that owns that reduction is carried beside the routed layer
(`WholeOwner`) rather than registered inside it, and the callsite a receipt
names is derived from the module the probe wraps and the method it counts, so
the printed site cannot drift from the object whose calls were counted.

Re-stamped 2026-09-16 for the routed window lane's intake predicate
(`moe_route.compact_window_lane`).  The construction-time identity and the
loader ownership were one question asked in two places, and their shared rule
admitted the compact lane only at `tp_size == 2` for BF16: a research-selected
BF16 stack at TP1 was constructed non-native and walked into the materialising
branch and vLLM's backend oracle.  One function now answers both call sites,
the A16 arm admits TP1 and TP2 under the research-selected config, and a family
this builder does not serve answers False instead of being admitted.  TP1/TP2
here is what `_require_research_parallel_contract` ACCEPTS -- config
acceptance, and separately the lane's own DEVICE proof, not a qualification.
Construction-level evidence: PB action `0a02b919…` (14 passed, CPU, no
device), with the pre-fix failure recorded as `moe_route.py:738` ->
`select_unquantized_moe_backend`.  Device evidence for the component: the
historical stock-oracle crosscheck ran the A16 folded-BF16 arms at TP1 and both
TP2 cuts on the fixture's own layer-4 containers on a GB10 (sm_121) in the
pinned image, all arms bounded, and measures the dispatch rather than inferring
it -- `native_calls=2 selected_path_calls=0 monolithic_calls=0`, no
selected-expert decode resident, both `apply_router_weight_on_input`
placements, against a decoded reference that is never the native path's own
bundles.  The same command fails at construction on base `fc66925`
(`prefix-fail.log`).  That is a component proof: it shows the lane is reached
and agrees with the stock oracle on real wires at TP1 and TP2.  It is NOT a
TP1 serve -- no whole model has been served at TP1, so no end-to-end TP1
serving, routed-cell, rung or performance claim is made -- and only the
container's own 48 GiB cgroup cap was enforced in that run; the physical
memory floor was observed, not armed.  The routed cells still name the stock
dispatch and the pair stays in `scheme.EXPERIMENTAL_LAUNCHES`.
Re-stamped 2026-09-16 for the served-cell selection the export gate reads
(tessera#456, tessera#135). `scheme.attested_cells` selected every
`lane_eligibility` cell of a `(family, structure)` pair, so a cell stating the
weaker fact the validator permits -- `qualification: compile_only` beside
`route_status: unbacked` -- was read as a receipt, and its `rungs_q256` admitted
a routed stack no device had ever run, with the same ids written into the
manifest's `attested_by`. The selector now requires a device-backed cell
(`contract.cell_is_device_backed`) and refuses a cell whose `qualification` or
`route_status` is outside the published sets instead of answering either way for
it; `refuse_unserveable_wire` names the cells it excluded, so "no cell" and "a
cell that is not a receipt" are two sentences. No published cell moves: every
cell in `runtime_contract.json` is `device_qualified` and
`backed_with_serve_flag`, so no shipped rung is newly refused.

Re-stamped 2026-12-04 for torch 2.14 on the fused LUT swap passes (tessera#2472).
`lut_swap_refusal` now admits fits on torch 2.14 (`2.14.0+cu130` in
`spark-vllm-nccl230@sha256:f98fc1787...`) as well as 2.11 and 2.13. On GB10
(Flux `ƒ6QU4DemjrF`), `experiments/tessera486_sum_order_probe.py` matches
`torch.sum` bitwise in 906 of 906 cases (611 order-sensitive across 151 sizes
from 128 to 33,333,331), and `tests/test_lut_fused.py` passes 94/94 under
`--strict-cuda` (Flux `ƒ6QUYifUy3u`, `cuda_surface.executed=82`).

Re-stamped 2026-09-15 for torch 2.13 on the fused LUT swap passes
(tessera#486, tessera#519). `lut_swap_refusal` now admits fits on torch 2.13,
the GLM census image's release, as well as on 2.11. 2.13's `Reduce.cuh` keeps
2.11's CUDA float32 `sum` order, and in the census image the replica matches
`torch.sum` bitwise in 906 of 906 cases. There the census wires re-encode byte
for byte with all 160 fits on the fused passes, at 0.452 s a unit against
1.182 on the reference
(`docs/measurements/tessera486-lut-torch213-2026-09-15.md`).

Re-stamped 2026-12-04 for the fused LUT elimination. `encode._fit_lut` reads
its bracket from the device once (the live count, the grid counts below and up
to the live range, finiteness and whether the live range is within the grid's
top value of zero) and compacts the live halves without a boolean index. On
CUDA, with finite targets and weights inside that range,
`lut_fused.eliminate_fused` runs every round of the greedy backward elimination
in one launch and makes no explicit host read (no sync count has been
measured); `lut_eliminate_refusal` names what it does not take, and
`_lut_eliminate_reference` (the unchanged loop) runs then and on the CPU. The
kernel sorts the live targets once, so each entry owns one run of them, and per
round it re-sums only the two neighbours of the dropped entry. The per-target
term and the `argmin` are the reference's. The per-entry sum is not in the
reference's order, because the reference has none: torch 2.13's CUDA
`index_add_` adds with atomics (`Indexing.cu`: `index_add_cuda_impl` launches
`indexFuncSmallIndex` or `indexFuncLargeIndex` with `ReduceAdd`, which calls
`fastAtomicAdd`), so two drops whose losses agree to rounding can already
change between two reference runs. The fused order is fixed, so equal inputs
give an equal table. Table bytes can therefore differ from a given reference
run where two losses tie to rounding; approved for promotion by Rob on
2026-12-04. On GB10 (`sm_121a`, `torch 2.14.0+cu130`, `triton 3.8.0`),
`cuobjdump --dump-sass` confirms 48 registers, 16 B shared memory, 0 spills,
and 0 `FFMA`/`LDL`/`STL` instructions (`ƒ6QUYifUy3u`, `ƒ6QmGVRsDpT`); all 22
tests in `tests/test_lut_eliminate.py` pass under `--strict-cuda`, and live
interleaved ABBA across Qwen4 LDLQ units (`ƒ6QUYifUy3u`, `ƒ6QrD5KK3Ww`) measured
0/292 byte diffs against the reference with +3.3–3.5% throughput gain on
`E2M1x2` at `B=16/32`.

Re-stamped 2026-09-15 for the fused LUT swap passes (tessera#486, stage 2).
`encode._fit_lut`'s swap refinement now takes `lut_fused.swap_passes_fused`
on a CUDA device whenever `fused_available()` holds and `lut_swap_refusal`
names nothing: float32 targets, weights, table and grid on one device, 128 to
33,333,331 live halves, torch 2.11, 2.13 or 2.14 and the native caching allocator.
The passes make one host sync a pass instead of one a trial.
`TESSERA_LUT_FUSED=0` runs `_lut_swap_passes_reference`, the unchanged loop,
on every fit. The contract is identity with that loop: the same bytes, the
same table floats and the same accept/reject sequence, exact ties included,
because every trial cost is the float torch's CUDA `sum` returns
(`tests/test_lut_fused.py`). A tripwire holds the replica to torch on every
fit and hands a fit it disagrees on back to the reference. On the same
binary the encoder does 3.93x the work per second and 4.49x the work per
joule at `B=32`, and the GLM census wires re-encode byte for byte
(`docs/measurements/tessera486-fused-lut-2026-09-15.md`).

Re-stamped 2026-12-05 for batched CUDA C++ LUT swap passes, batched
elimination, and batched `_LutFit` coordination (tessera#2472, Wave-4 PR 4).
`encode_units` enables `_batch_lut=(count > 1 and _LUT_LANDING == "table")`:
`_pack_scales_lut_steps`, `_refit_scales_lut_steps`, and
`_refit_scales_lut_metric_steps` yield `_LutFit` descriptors to
`_drive_in_step`, which dispatches them together through `_run_lut_fits` (also
the single implementation behind single-unit `_fit_lut`). When `count > 1`
units share one CUDA device and `entries` (non-exact, non-empty; heterogeneous
or mixed-device batches split to per-unit calls before stacking any device
scalars), `_run_lut_fits` folds bracket and finiteness metadata into 1 stacked
host read on refits (2 on initial fits with deferred `global_scale=None`,
reading the stacked exponents first). Admitted same-device, same-`n` CUDA
eliminations (each checked by `lut_eliminate_refusal`) run through
`lut_fused.eliminate_fused_batched`: one `dim=1` stable `torch.sort` and one
`(B,)` Triton `_eliminate_batched` launch across SMs sharing `_eliminate_body`
with `_eliminate` (mixed-`n` or stream-capturing calls fall back to serial
`eliminate_fused`; refused or unordered units run `_lut_eliminate_reference`).
Admitted CUDA swap passes run through `lut_fused.swap_passes_fused_batched`
(and single-unit `swap_passes_fused` / `position_costs`) backed by the
producer-only CUDA C++ extension `src/tessera/csrc/lut_fused.cu` compiled on
demand via shared `window_viterbi._load_cuda_extension` with
`-O3 -fmad=false -std=c++20` (no production feature flag). `_can_use_cuda`
selects CUDA C++ when `TESSERA_LUT_FUSED_TILE` is unset, `1 <= entries <= 128`,
`trials <= 65535 * 8`, the current stream is not capturing, and the extension
loads (CUDA available, non-HIP, build succeeds); otherwise -- including
`TESSERA_LUT_FUSED_TILE` set, HIP/ROCm, `build_failed` (emitting a
`RuntimeWarning`, including an unusable `TORCH_EXTENSIONS_DIR`), out-of-range
`entries`/`trials`, or active stream capture -- `_can_use_cuda` returns `None`
and callers fall back to the Triton path (`position_costs` completes under CUDA
graph capture through its Triton kernels; `_swap_passes_triton` and
`swap_passes_fused_batched` remain eager because each pass reads its
convergence flags on the host). Inside `lut_fused.cu`, `position_costs_cuda`,
`init_unused_batched_cuda`, and `swap_pass_batched_cuda` also fail closed on
active stream capture before any allocation or kernel launch, check tensor
ranks/dtypes/devices, and validate device-side `inuse`/`cand`/`unused` tables
before running pass kernels (writing quiet `NaN` to `first_cost[0]` when
validation flags a unit so first-pass checks never read unwritten memory).
`swap_passes_fused_batched` groups admitted CUDA units by
`(device, plan.lanes, ext)`, executes each pass's per-position distance, block/stage
reductions, and float64 accept across active units in `swap_pass_batched_cuda`
with 1 stacked host flag read per pass (plus 1 final-check read for units
reaching `swaps`), and preserves the per-unit first-trial and running-cost
tripwire so only tripping or non-finite units fall back to
`_lut_swap_passes_reference` while remaining units keep their fused results.
On GB10 (`sm_121a`, exact code commit `e74be6e092a9e421a31390be37f99a6d3c1794bb`,
Flux `ƒ6XQoh3y34j` on `sparky`, `waitstatus=0`, `payload-exit=0`,
`cleanup=absent`): pre-fix REDs confirmed (`12/12` failed on `339c6576f`; `2/2`
R1 validation/mixed-device tests failed on `1a30186c2`; `2/2` R2 duplicate-cand
and unusable-cache-dir tests failed on `4cce2edfd`), `nvcc -Xptxas=-v -Wall
-Wextra` reports `0` compiler warnings, and `cuobjdump --dump-sass` confirms all
16 CUDA C++ entry functions plus Triton `_eliminate_batched` (`48` regs,
`1024` B smem) have `0` stack, `0` spills, and `0` `FFMA`/`LDL`/`STL`
instructions; the `--strict-cuda -n 4 --dist worksteal` suite passes `231/231`
(`torch 2.11.0+cu130`, `cuda_surface.executed=142`, `0` skipped, `0`
uncollected, `source_identity.verification="verified"`, `gw0..gw3` agree); and
interleaved A1/B1/B2/A2 ABBA (`339c6576f` vs `e74be6e09`) holds
`encoder_fixture_id` unchanged (`03bbc5b1c56d...`) and 7/7 SHA-256 bit-exact
wire parity with end-to-end timing ratios of `1.130x` (`E2M1x2_896_moe_down_B16`,
`_fit_lut` `1.95x`, `1.09x` work/J), `1.138x` (`moe_down_B32`, `_fit_lut`
`1.85x`, `1.08x` work/J), `1.174x` (`moe_up_B16`, `_fit_lut` `2.01x`, `1.11x`
work/J), `1.067x` (`E2M1x2_512_moe_down_B16`, `_fit_lut` `1.58x`, `1.00x`
work/J), `1.000x` (`dense_B1`, `_fit_lut` `1.05x`, `1.00x` work/J), `1.100x`
(`E2M1_768_moe_down_B16`, `_fit_lut` `1.97x`, `1.04x` work/J), and `1.127x`
(`moe_down_B16_blk8`, `_fit_lut` `2.07x`, `1.07x` work/J). Uncached CPU
BuildBuddy (`--config=remote --full-history` at `e74be6e09`, parent
`76ee05fa-ea4d-404c-ae36-35b33da23ffb` / child
`03d76860-6624-4519-a10d-2207463d04a6`) passed `8/8` targets with
`artifact scan: PASS`.

Re-stamped 2026-12-05 for the LUT swap passes' code gate (tessera#2475).
`tests/test_lut_fused.py::test_the_default_tile_spills_at_no_lanes_a_plan_can_take`
compiles the Triton `_blocks` at every `LANES` that `sum_plan` gives an admitted
fit (32 to 512), and `_stage` at every `LANES` that splits a sum across blocks,
at `_TILE_DEFAULT`, with 16-byte-aligned and unaligned pointers, for `sm_121a`
on a CPU (`triton.compile` with `GPUTarget("cuda", 121, 32)`,
`ptxas-blackwell -v --fmad=false`, `cuobjdump --dump-sass`). It refuses any
stack frame, spill, `LDL`, `STL` or `FFMA`. The `@cuda` launch test it replaces read only Triton's spill count, did
not reach `LANES=256` or `_stage`, and skipped on the CPU gate.
`lut_fused.cu`'s `require_disjoint` sorts a call's operand spans once, where it
checked every pair: an output must still miss every other output and every
input, inputs may share, and a refusal still names both spans. On dl380g10's
CPU, one check over the operands of a 16-unit pass took 459.8 us before and
5.6 us after, and of a 32-unit pass 1830.8 us and 10.8 us.
Each position's distance `min_{j != pos} |s - tab_j|` is one batched kernel,
`dist_batched_kernel`, over the table as it stands; `position_costs_cuda` uses
it too. At a position, the entries below it are the ones the pass has
settled and those above it are untouched, so the set is the one the
`suffix`/`prefix` kernels read, and a minimum's value does not depend on its
order. Those two kernels and their `entries * n` and `n` scratch buffers per
unit are gone. Per pass and unit that is one launch less, and the distance
moves `2n` floats a position where it moved `5n` a position plus `entries * n`
once: a third as much at 16 entries. The arithmetic goes the other way: a pass
now takes `entries * (entries - 1)` subtract-abs-min steps an element, where
`suffix` and `prefix` took about `3 * entries` (240 against 48 at 16 entries,
and quadratic up to 128). On GB10 (Flux `ƒ6coGUzRheF` below), the direct
`swap_passes_fused_batched` benchmark ran `1.055x` to `1.390x` faster at head
`1299c4d7e` than at the overlap-only commit `70d654645`. The head arm also
contains `6aff2d8db`, so this run does not separate the two commits.
The host still sums torch's own `_lut_cost` of every unit's table at the start
of each pass, and hands those floats to `swap_pass_batched_cuda`.
`validate_pass_batched_kernel` makes each one the pass's base and, after an
improving pass, adds the tripwire bit when the replica's last running cost
differs from it. That replaces six per-unit host launches a pass (`to`, `!=`,
`to`, `add_`, `copy_`, `zero_`); the first-trial and final-pass checks are
unchanged.
Receipts, 2026-12-05. The pre-fix arm `c2dced3b5` (this test with
`_TILE_DEFAULT = (16, 4)`) failed uncached on BuildBuddy (parent
`7f50869b-9dff-4c4d-ae5c-3c1f434f62ac`, child
`d1f0bb06-5eba-42b0-a1ea-c1b3903f1afc`): `_blocks` at `LANES=512` had a
1168 B stack frame, 1660/1452 B of spill stores/loads, 292 `LDL` and 319 `STL`
with aligned pointers, and 728 B, 1160/1056 B, 255 `LDL` and 277 `STL`
unaligned (the numbers tessera#2475 reported). At `6aff2d8db` the uncached run (parent
`7a51306b-7f3a-421c-b40d-6001fdbe3c43`, child
`95f0d8d7-1a7e-44c7-868a-ead52f93c1a5`) passed 8 of 8 targets
(`test_lut_fused`, `test_lut_fused_cuda`, their `.bytes` lanes,
`test_audit_byte_baseline.bytes`, `test_bazel_gate`,
`test_directory_read_census`, `test_graph_impact`) with `artifact scan: PASS`.
Its population is CPU only: `torch 2.11.0+cpu`, 83 `test_lut_fused.py` tests
skipped ("the fused LUT swap passes are a CUDA path and need triton"), all 16
`test_lut_fused_cuda.py` tests skipped ("requires CUDA and Triton"), and each
`.bytes` lane collected no module (no torch). The new test took 36.9 s of its
80 s budget. On dl380g10 (Flux `ƒ6cJrXR2Vkj` at `6aff2d8db`, Triton 3.8.0, `ptxas` 13.3) the
12 default-tile compiles have at most 89 registers (`_blocks`, `LANES=512`) and
0 stack, spill, `LDL`, `STL` and `FFMA`. Flux `ƒ6cY18mMQTZ` held the sorted
overlap check to the pairwise one on 20,000 random operand sets: both refused
the same 9,108, with 0 disagreements. The timings above are Flux
`ƒ6cHSPJnPDR`; `ƒ6cY18mMQTZ` measured 861.2 to 9.1 us and 3231.0 to 11.5 us on
a busier host. `nvcc` 13.0 with the JIT's flags plus `-Wall -Wextra`, for
`sm_121a` and `sm_121`, built every kernel in `lut_fused.cu` with 0 stack,
spill, `LDL`, `STL` and `FFMA` and no warning master's build lacks, at the
sorting commit `70d654645` (Flux `ƒ6cYvQZvc3y`: all 16 kernels' SASS identical
to master's), the distance commit `1e7d08db8` (`ƒ6cYvQbQbLK`) and `6aff2d8db`
(`ƒ6cYvQYScmd`). At `6aff2d8db` each of the 12 kernels it keeps from master
(`blocks_batched_kernel` and `stage_batched_kernel` at five widths,
`init_unused_batched_kernel`, `accept_batched_kernel`) has master's register
count, instruction count and opcode sequence; only operands moved, with the
descriptor's layout. `dist_batched_kernel` takes 28 registers and the new
`validate_pass_batched_kernel` 21 (20 before).
Live GB10 receipt (2026-12-05, Flux `ƒ6coGUzRheF` on `sparky`,
`/mnt/shared/flux-jobs/tessera-2475-gb10-verify/r1-2301`, `NVIDIA GB10`,
`torch 2.14.0+cu130`, `triton 3.8.0`, `cleanup=absent`, `flux-exit=1`,
`payload-exit=1`, `status.json` `waitstatus=256`/`result=2`, all from
`phase-pr4c=1` only; `phase-build=0`, `phase-tests=0`, `phase-abba=0`;
`head.tar` archived at `1299c4d7e`, whose `src/` and `tests/` are
byte-identical to PR HEAD and `lut_fused.cu` sha256 is `d003865a6840...`):
(1) Live GB10 `cuobjdump --dump-sass` and `--dump-resource-usage` on the
JIT-built `tessera_lut_fused` extension confirmed all 14 kernels have `0`
`FFMA`, `0` `DFMA`, `0` `LDL`, `0` `STL`, and `0` stack (`dist_batched_kernel`
28 regs, `validate_pass_batched_kernel` 21 regs, `blocks_batched_kernel<32..512,8>`
72–80 regs, `stage_batched_kernel<32..512>` 16 regs, `accept_batched_kernel`
40 regs, `init_unused_batched_kernel` 30 regs).
(2) `--strict-cuda -n 4 --dist worksteal` across `tests/test_lut_fused.py`,
`tests/test_lut_fused_cuda.py`, and `tests/test_lut_eliminate.py` passed
`118 / 0 / 0` (`0` skipped, `0` uncollected, `cuda_surface.executed=103`,
64.07 s, `surface-lut.json` sha256 `d387450b3800...`;
`source_identity.verification="unknown"` because the detached `git archive`
tree omits `.git`). `test_the_default_tile_spills_at_no_lanes_a_plan_can_take`
passed on GB10 (6.41 s, not skipped). The two new `@cuda` tests in
`tests/test_lut_fused_cuda.py`
(`test_a_pass_starts_from_torchs_running_cost_and_holds_the_base_to_it`,
`test_outputs_are_disjoint_across_units_and_inputs_may_share`) passed on GB10
in `ƒ6coGUzRheF` with no separate pre-fix GB10 mutation run.
(3) 6-arm interleaved 3-way ABBA (`A1/O1/H1/H2/O2/A2` comparing `base 47e10913b`,
`overlap 70d654645`, and `head 1299c4d7e`, `abba_summary.json`) held `10/10`
cases 100% SHA-256 bit-exact across all six arms. Direct
`swap_passes_fused_batched` batch times (`ms/batch`, `O/A`, `H/O`, `H/A`):
`n=4096 B=1` `1.316 -> 1.358 -> 1.247` (`0.969x` / `1.089x` / `1.055x`),
`n=4096 B=16` `5.804 -> 5.517 -> 4.685` (`1.052x` / `1.177x` / `1.239x`),
`n=4096 B=32` `12.344 -> 11.116 -> 9.320` (`1.111x` / `1.193x` / `1.325x`),
`n=65536 B=1` `1.644 -> 1.663 -> 1.577` (`0.988x` / `1.055x` / `1.042x`),
`n=65536 B=16` `12.744 -> 12.733 -> 10.517` (`1.001x` / `1.211x` / `1.212x`),
`n=65536 B=32` `25.758 -> 25.520 -> 18.357` (`1.009x` / `1.390x` / `1.403x`).
End-to-end `encode_linears_planes` with the served `E2M1x2_896` recipe on
synthetic seeded weights and Hessians (`moe_down` 512x2048, `dense` 4096x2048;
`ms/unit` and `Mp/J`, `base -> overlap -> head`, ratios `H/A`, all 100% wire
SHA-256 identical): `moe_down B=1` `184.592 -> 184.468 -> 184.682 ms/u`
(`H/A 1.000x`, `0.2862 -> 0.2843 -> 0.3110 Mp/J`, `H/A 1.087x`, inside the
spread between the two base arms `0.3026` and `0.2698` so not an efficiency
gain), `moe_down B=16` `59.478 -> 59.297 -> 59.066 ms/u` (`H/A 1.007x`,
`0.2969 -> 0.2969 -> 0.2937 Mp/J`, `H/A 0.989x`), `moe_down B=32`
`59.220 -> 59.330 -> 58.854 ms/u` (`H/A 1.006x`,
`0.2939 -> 0.2894 -> 0.2889 Mp/J`, `H/A 0.983x`), `dense B=2`
`858.475 -> 857.365 -> 857.666 ms/u` (`H/A 1.001x`,
`0.2382 -> 0.2385 -> 0.2393 Mp/J`, `H/A 1.005x`). (Note: an unrelated bonus probe
phase `phase-pr4c=1` in the same job exited on a harness `TypeError` calling
`ActivationSource` without `provenance`; all three `tessera#2475` phases exited `0`.)

Re-stamped 2026-09-15 for contract v29's tensor-parallel attestation
(tessera#506, tessera#514). `tensor_parallel.units[].max_world_size` is 2 for
`TESSERA_E2M1_K2`, `TESSERA_E4M3_K1` and `TESSERA_BF16_K1`, and each unit names
`world_size_receipt: glm53_a4_stub_tp2_sm121`, an entry of the new
`tensor_parallel.world_size_receipts`
(`docs/measurements/tessera-glm53-a4-stub-tp2-world-size-2026-09-15.md`): two
two-rank serves of the GLM-5.3-Flash 4-layer stub, one committed route trace
per rank, all three routes on every rank, and the single-rank KL table (A4
TP2 vs TP1, a BF16 control, an A4 TP1 floor; the A4 excess over the control
is 4.26x at the median |d logprob| and 1.11x at the p99). The grade stays
`route_only`. `contract.py`'s outright refusal of any value other than 1 is
now `_validate_tensor_parallel`: a unit above 1 without a receipt at its world
whose traces executed it is refused by name. The #330 silence ends with the
world of one: `tensor_parallel.kv_head_replication` publishes the loader's
rule, checked against `dispatch_spec.KV_REPLICAS_ATTRIBUTE` (§3.8).

Re-stamped 2026-09-14 for the fused coset TCQ trellis (tessera#486).
`encode.viterbi_columns`'s `auto` now takes `tcq_fused.viterbi_columns_fused`
-- three Triton launches a call, `_minima`, `_forward` and `_traceback` -- on
a CUDA device whenever `fused_available()` holds and `tcq_fused_refusal` names
nothing: float32, float16 or bfloat16 targets and weights, arity 1 or 2.
Every other call keeps the captured-graph rule, `TESSERA_TCQ_FUSED=0`
restores that rule everywhere, and an explicit `impl="fused"` raises on a
call the fused path refuses. The contract is identity with `_TCQPlan.run`,
which is unchanged: the same anchors, the same body field and the same `sse`
float, exact ties included (`tests/test_tcq_fused.py`). `encoder_fixture_id`
does not move, and stored GLM-5.3 census `TESSERA_E2M1_K2_R896` wires
re-encode byte for byte. §3.1b carries the measured deltas.

Re-stamped 2026-09-14 for contract v28's routed E2M1_K2 cells (tessera#506,
leg 1). `lane_eligibility` publishes
`tessera_e2m1_k2_routed_moe_sm121_{decode,batch}_resident` at q256 896, eager
and resident, on the image a two-rank serve of the GLM-5.3-Flash 4-layer stub
ran (`docs/measurements/tessera-glm53-a4-stub-tp2-served-2026-09-14.md`), so a
routed E2M1x2 export at q896 passes the export serving gate without
`--allow-unserveable` and names both cells in `attested_by`. (Contract v32,
tessera#506 leg 2 -- the 2026-09-18 re-stamp above -- widens both cells to the
full trellis domain [128, 896] step 128, so every in-domain rung now passes on
the same terms.) Both cells grade
`route_only` with no smoke record. `tensor_parallel` does not move: every
family's `max_world_size` stays 1, although the same receipt is a two-rank
route census of all three families (§3.8).

Re-stamped 2026-09-14 for the NATIVE span-2 select-plane admission
(tessera#492).  A rank's rows are a whole number of the kernel's select
columns only when they are a multiple of ``arity * 8 * span``: the span-L
trellis packs one select bit per super-symbol, eight to a byte, in one flat
byte array and resumes no column on a half-byte.  ``slicing.shard_granularity``
reports the finer ``arity * span`` boundary -- what ``slice_unit`` cuts
exactly -- so one super-symbol per column is a LEGAL cut that then died in the
PACKER ("not a multiple of 16"), after the wire had been cut, naming bytes
instead of the cut.  ``lane_planes.select_plane_codes_per_byte`` is now the one
number the packer measures against and the admission asks for, and
``lane_planes.require_native_select_plane_admission`` -- called from
``prepare_span2_planes``, the native seam -- refuses the cut by name and by
rows.  It stays OUT of ``serving.sharding``'s cutter deliberately: the
``when_unavailable`` torch-materialised reference decodes codes rather than
these planes, so that cut is one the stock decode still serves, and a refusal
at the cutter would take it away.  The retired ``ops.prepare_tessera_module``
resolved the decoder BEFORE it packed a role for exactly this reason; since the
A4 retirement the admission lives at the native seam alone and the stock
reference asset in the tests decodes the same cut
(``tests/test_lane_planes_refusals.py``, CPU).  The window body has no requirement at all --
``pack_window_planes`` carries a per-column offset table and starts every
column on its own byte -- and is unchanged.

Re-stamped 2026-09-14 for the routed NVFP4 expert route (tessera#492):
`scheme.MOE_BUILDERS` names a second family, `TESSERA_NVFP4` dispatches a
`routed_moe` stack to `tessera.serving.nvfp4_moe_route`, the loader cuts an
expert container to its rank on the group's shard plan (contract v26 moves
`loader_axes.row` from the sharded-off-the-table value to one the span-2
select pad reads), and contract v27 adds the additive `structures` list to
every format row so a consumer can tell a dense-only format from one with an
expert route. A builder is a dispatch fact, not a served qualification; the
qualification arrived later, in contract v28: the two `routed_moe` cells
`tessera_e2m1_k2_routed_moe_sm121_{decode,batch}_resident` publish q256 896,
eager and resident, from a two-rank served census of the GLM-5.3-Flash 4-layer
stub, both `route_only` with no smoke record (tessera#506, the re-stamp above;
contract v32, tessera#506 leg 2 -- the 2026-09-18 re-stamp at the top --
widens both cells to the full trellis domain [128, 896] step 128).
A routed E2M1x2 export at an in-domain rung therefore passes the export serving gate
without `--allow-unserveable` and names both cells; a routed stack at a rung
outside the domain still needs the override. `route_only` is a route census, not a full-model
quality or native-kernel qualification (§5.7 has the route, §7 the cells).

Re-stamped 2026-09-14 for the research packed-expert load's expert axis
(tessera#501). `PreparedWindowAxis` and `PreparedModuleAxis`
(`serving/window.py`) allocate each stacked tensor of a packed expert owner
once, at a part's first placement, and copy every later expert into its slot,
so the TP2 rank-local intake and the TP1 research prepare drop each per-expert
owner as soon as it is placed. `PreparedWindow.stack` and the FP8/BF16
`Module.stack` are built on them, with the same refusals and byte-identical
batches. Before this, vLLM's finalize-after-complete-load kept every
per-expert owner of the model alive to be stacked, so the model's routed
experts were held twice around each finalization, in E small allocations per
tensor. Wire, pins, packaged cells and serving gates are unchanged.

Re-stamped 2026-09-14 for committed Hessian identity and the parallel
cached-unit intake (tessera#497). Cached intake against a `*.references.json`
capture establishes each unit's `calibration.hessian` identity from the
document's sealed per-unit commitment (`ReferenceHessians.commitment`, counted
in the receipt as `committed_units_served`) instead of reading and digesting
the canonical H payload, which nothing on the cached path consumes. This is
exact: `__getitem__` refuses any payload whose `tensor_identity` differs from
that commitment, so on every accepting run the digested value is the
committed value; the commitment is bound by the document's `capture_sha256`
(recomputed from every commitment at load) and its row proofs. Every other
identity field is still derived by the producer that wrote the receipt
(`cached_unit.CachedUnitIdentity` wraps the historical or current identity
factory); the first cached unit is derived both ways and the committed form
must equal the consumed form before any other unit is served, and that
witness fixes the unit-independent `calibration.settings`. The export
manifest's `cached_units.hessian_identity` block (mirrored beside a part's
`identity`, not inside it) states `established: committed | digested`, the
reference document/capture digests, the witness and the served count; a
legacy `.pt` capture is always `digested`, and `--cached-hessian-identity
digested` keeps the reading path. The per-unit expert work (source slice,
cached wire read, digests, historical and current verification, framing) runs
on a thread pool (`--cached-intake-threads`, default one per available CPU)
bounded by `--cached-intake-window-bytes` (default 8 GiB), committed on the
shard loop's thread in its order, so the written bytes, records and refusals
are those of the serial loop. Neither flag is an identity input. Wire bytes,
serving gates and the cached-unit verifier are unchanged (§3.2).

Re-stamped 2026-09-14 for serving-part source stamps (tessera#495). A
`--partition` export no longer hashes the whole source checkpoint:
`export_partition.identity.source` is `checkpoint_identity.source_part_identity`
over only the shards that part reads tensors from, under
`schema: tessera.source-part.v1`. `merge_serving_parts` hashes `--source`
once and holds every part to that pass through
`checkpoint_identity.prove_source_part`: `config_sha256`, `auxiliary_sha256` and
`tensors` must be equal, every stamped shard must be a source shard with the
same sha256, and the stamped shards must be exactly the shards the part's
`source_tensors` live in. Parts must agree on every other identity field.
The merged `export_identity.source` is the whole identity the merge took. A
cached-unit partition proves its stamp against the bundle manifest's
whole-checkpoint `source` the same way; the whole-arm export keeps its single
`source_identity` pass and equality. Parts written before this change carry
the schema-less block and are refused by name.

Re-stamped 2026-09-14 for concurrent source and merge hashing (tessera#499).
The shards one stamp names, including the merge's whole-source pass, are
hashed concurrently, one thread per shard up to the CPUs the process may run
on (`checkpoint_identity.sha256_files`); the document and the order of its refusals
are the serial pass's. The merge's check of every part's `output_sha256`
starts each part's output shards on a pool of the same bound
(`checkpoint_identity._HashAhead`) and takes each digest where the serial loop
hashed that file, so the checks run and refuse in the serial order and a
mismatch names the same file. A partition export also builds the per-process
`encoder_fixture_id` memo on a helper thread during the source hash; the id
and its refusal still come from the caller's own call.
An opt-in source digest cache (`tessera.source_digest_cache`,
`--source-digest-cache DIR` on the partition exporter and on
`merge_tessera_parts.py`) lets a source shard's digest stand for a recorded
full read while the shard's inode, size, `mtime_ns` and `ctime_ns` are
unchanged. They are taken with `open` plus `fstat`, and `st_dev` and the path
are recorded but not keyed. A fresh hash that sees the fingerprint change
raises. A digest is recorded only for a shard whose newest timestamp is 300 s
older than the hash start. Corrupt entries and two reads that disagree are
refused. Only source shard bodies go through it; config, auxiliary files,
output shards and identity inputs are always hashed. The stamped `source`
document is unchanged. Reuse is recorded beside the identity:
`export_partition.source_digest_receipt` on a part, `source_proof` on a merge
(`mode: stat-bound` when any digest was reused). A ctime-preserving rewrite,
or bit rot on a reused read, goes undetected, so write access to the cache
directory is trust base. A publication that needs a second read merges without
the flag.
`SourceDigestCache.adopt` is the one other way into the cache: an owner that
already holds a verified full-read digest and the fingerprint that read was
fenced by (PrismaQuant's retained source-hash proof) records it without a
second read. Adoption re-takes the fingerprint with `open` plus `fstat`,
including `st_dev`, and refuses a change; applies the same 300 s quiescence
rule; and records the owner's `writer.kind` beside an `adopted` block. A
disagreeing digest is refused as two disagreeing reads are.

Re-stamped 2026-09-13 for the opt-in historical cached-producer intake (§3.2).
`--cached-producer-package` plus `--cached-producer-source-sha256` binds the
original package's full source once when reading an existing cached bundle;
its identity factory derives the original source projection/H/settings and
its verifier authenticates the unmodified receipt and blob. Every imported
historical file is checked against that source seal in an isolated namespace
that cannot import serving. The current Tessera cached-unit verifier parses
the same original blob, while current planning and the research-selected
decoder gate retain authority over the exported route. The export receipt
records historical producer source/namespace separately from current export
Git identity and the original wire SHA. No cache mode, serving qualification
or default changes. The bounded original E4M3 and BF16 proof is in
`/home/rob/dq-runs/glm-campaign-takeover-20260913/export/historical-selected-wires-proof.json`;
it is an intake/decoder proof, not a complete served artifact.

The selected BF16 research owner keeps raw BF16 tiles and FP32 row scales
separate. It uses the window parser, TP shard plan and rank-local packed
intake. Its Torch path applies FP32 row-scale epilogues and preserves the
BF16 gate/up, activation and route boundaries. The runner owns shared output.
The existing eager TP/EP/DP/PCP/SP guards remain in force.

The exporter accepts reader-range rungs through its explicit research gate
and stamps `serving_gate.research_selected_decoder_only`. This does not grant
served qualification. Numerical, memory and latency serves need new evidence.
The earlier folded stock controls remain historical records in
`docs/measurements/bf16_selected_moe_native_2026-09-13.md` and
`docs/measurements/bf16_selected_moe_chunk_memory_2026-09-13.md`.

Re-stamped 2026-09-13 for what the fp4 activation quantizer EMITS (#484):
contract v25 adds a top-level `activation_quantizers` block publishing, per
platform and activation contract, the codes and block-scale bytes the pinned
runtime produced for a fixed set of probe inputs. The inputs are this
repository's and the outputs are the kernel's; the table is generated by
`experiments/attest_activation_quantizer.py`, never hand-authored. Additive:
no format, cell, rung, route, launch, grade, KL entry, qualification, TP/EP
bound or served byte moves, and `lane_eligibility.schema` does not move. Only
`sm_121` and only `e2m1_group16_ue4m3_static` are attested; absence is a
refusal, not a default. See §4.5h.

Re-stamped 2026-09-13 for the first AMD cells (#460): contract v24 publishes
two `TESSERA_BF16_K1` dense cells on `gfx1201`, decode and batch at rung
`q256 1792`, and `platforms.gfx1201.serve_image` stops being null. The lane
schema does not move -- adding cells is additive for a v10 reader, and that is
now the stated rule for a version bump. Both cells grade `kl_lower_bound` from
a bound scored in their own regime against the unquantized model on the same
ROCm image, both name the one launch the rate grammar leaves at this rung
(`torch.mm` / `torch_window`), and both carry a smoke word derived from a
fourteen-row record with a BF16 reference arm. `gfx1151` still has no cell.
Receipt: `docs/measurements/tessera-gfx1201-bf16-k1-served-2026-09-13.md`.
See §4.5f.

Re-stamped 2026-09-16 for the **multilevel integration**: the A4 native lanes
and the routed window native lane are one tree, and the A4 whole-weight
expansion is retired in the same tree (its own commit). The two lines bring no
divergent copy of anything they share — the compact reader, the scheme dispatch
table, the census tokens and the residency model are single. Checked, not
asserted: relative to the A4 baseline `d98c8dc`, the only source movement in
the A4 route is 27 deleted lines (`decode_expert_tile`, its `__all__` entry and
the `nvfp4_route` re-export); `native_a4.py`/`kernel_a4.py` are byte-identical,
and the window lane's files are byte-identical to their authoring branch
`30fb2bf`. Nothing about activation semantics moves with the integration: the
packaged `activation_quantizers`, every `lane_eligibility` cell, `formats` and
`tensor_parallel` are byte-identical to the A4 baseline, and the only contract
movement is the retired `native_extensions` entry with its version bump (29 ->
30). Each family keeps the quantizer, scale grouping and accumulation order its
own route already published — no route order was changed to satisfy a kernel
test. The routed window lane joins as an EXPERIMENTAL pair, and a mixed
A4/A8/A16 served census is still pending. See §3.3.

Re-stamped 2026-09-16 for the A4 whole-weight-expansion retirement. The A4
lanes decode the compact loader's packed planes in-kernel; the superseded
expansion — `serving/ops.py` (span-2 decode custom ops, `PreparedTesseraModule`,
the pure-torch fallback and the load-time reference cross-check),
`serving/csrc/tessera_nvfp4.cu`, the `tessera_nvfp4_` native-extension entry,
`nvfp4_moe_route.decode_expert_tile` and the `nvfp4_route` re-export — is
deleted. The independent oracle (`materialize_stock`/`scaled_fp4_quant`/
`torch._scaled_mm`) is preserved under tests (`tests/nvfp4_reference.py`) and
experiments; the useful window GEMV and the shared toolchain/extension table
remain. The packaged `native_extensions` now describes exactly the one library
that is still loadable (`tessera_window_gemv`), `contract_version` moves 29 ->
30 with a changelog entry, and no cell, rung, platform, grade or historical
receipt moves: the A4/experimental pairs stay experimental launches. See §3.3
and §5.2.

Re-stamped 2026-09-16 for the dense native window lane. The FP8 and BF16
dense routes load through the compact reader and serve a packed bitstream
GEMM (`tessera.window_gemm`, one functional custom op
`tessera::window_gemm_dense`; `serving/native_window.py`), stamping the new
`native_window_gemm` decoder and the `tessera::window_gemm_dense` symbol,
with the launch table (`scheme.ROUTE_LAUNCHES`) carrying the pair for both
routes. The materialising preparations and the torch window decode stay as
the reference path and are not reached from a serve. This is an experimental
lane: no runtime-contract cell, rung, grade, qualification or ship gate
moves, and the packaged contract is not promoted. See §3.3.

Re-stamped 2026-09-16 for the dense prefill closure. The dispatched dense set
is the packed pair ALONE, at every M and in both residencies, held by
reachability rather than by a shape (`tests/test_dense_prefill_native_closure.py`)
and by a device crosscheck that drives the production load path at prefill
shapes on TP1 and both TP2 cuts (`tests/native_dense_prefill_cross_check.py`).
`scheme.ROUTE_LAUNCHES` still listed the retired rows -- the materialised tile
and the two window-GEMV launches -- for both window routes at the time, so the
packaged cells' derived `executes` were wider than the dispatch. That
divergence was closed on 2026-09-17 by contract v31 (tessera#538): the rows and
the cells that derived from them went together. See §3.3.

Re-stamped 2026-09-17 for the dense crosscheck's fixture set. The harness's
`FIXTURES` are keyed by tree and carry the payload family beside the key, so
the canonical-census GLM layer-0 exports (`a8`/`a16`, `merged-b426d18893`) can
be driven beside the small modules the lane landed against instead of
replacing them; the shared measurement tree is a declared
`tests/box_artifacts.py` root (`TESSERA_MEASUREMENTS_DIR`) rather than a path
inside the test file. Nothing about the wire, a route, a launch row, a cell,
a rung, a grade, a qualification or the packaged contract moves. See §3.3.

Re-stamped 2026-09-13 for the census's world (#470): `tools/tessera_route_census.py`
takes the topology it is run at (`src/tessera/serving/topology.py`), runs its
per-module checks on every rank instead of `apply_model(...)[0]`, and sums the
ranks into the histogram the attestation reads
(`census.join_rank_histograms`). Above one rank the receipt gains an additive
`topology` block and a `ranks` list of `tessera.rank-census/1` records; at one
rank it is byte for byte what it was, and the blocks' absence is what says
world size 1. The unused root-Docker two-box driver was deleted.
No contract version, cell or default moves. See §4.5g.

Re-stamped 2026-09-12 for the build's backend layer (#452): the two JIT
loaders no longer ask `torch.cuda.get_device_capability()` what to compile for.
`src/tessera/serving/backend.py` answers `cuda` or `hip` from
`torch.version.hip`, mints the platform token (`sm_121` from a capability,
`gfx1201` from `gcnArchName` with its feature suffixes stripped), and hands
each loader the flags its compiler takes -- the unchanged `-gencode` on nvcc,
one explicit `--offload-arch` on hipcc. The token, never the capability, keys
the build directory and the NVFP4 build identity, because gfx1201 and NVIDIA
sm_120 both report `(12, 0)`. No AMD serving claim originates here: this
branch changes no contract value, and the platform axis it reads is #456's.
See §5.3.1.

Re-stamped 2026-09-12 for the AMD certification harness (#459):
`tools/tessera_attest.py` and `docs/strix-halo-tester-protocol.md` define how
a receipt from hardware this project does not own may become a
`lane_eligibility` cell -- identity from torch's `gcnArchName`, the scope rule
as a value on the receipt, and `device_qualified` withheld for any platform
the run did not measure. Tooling and protocol only: no contract version, no
cell, no default moves, and no AMD cell exists. See §4.5d.

Re-stamped 2026-09-11 for the encoder's boundary feed. PrismaQuant measured the GLM census on sparky at `b81c038ea327`.
The fused window Viterbi adds fp32 chunk sums in order on the device and reads the requested SSE once.
With `want_sse=False`, the call makes no host read.
The encoder uploads each block's rate indices through pinned memory without a stream sync.
The capture seal takes the per-unit digest before consumption.
It uses a plain mapping during sealing or a bound `ReferenceHessians` on a helper thread.
At consumption, the seal accepts the digest only if the tensor is the same object and its current fingerprint matches the recorded fingerprint.
`TESSERA_SEAL_PREFETCH=0` selects the inline control. These changes leave the wire bytes unchanged.
`tests/test_encode_host_sync_contract.py` and `tests/test_seal_prefetch.py` check these contracts. See §3.1 and §2.2.

Re-stamped 2026-09-09 for the OCP MX scale plane (#443, bullets 1 and 2):
schema minor 8, `ScalePlaneKind.MX`, one E8M0 per 32 weights on SCALE_BASE
over the E4M3 grid, priced at exactly a quarter bit per weight and
materialised as the MXFP8 pair the reference decode equals bit for bit. A
research plane, unrouted: no `ROUTES` row, no kernel, no contract cell, no
recipe selects it, and every exporter and lane refuses it by name. See §3.9.

Re-stamped 2026-09-08 after the bounded native TP2 intake A/B at
`fd17e7cfaa97`: one repeated 288-expert owner on two GB10s allocated zero
construction wire-bank bytes, reduced each rank's measured intake peak from
about 3.6 GB to 1.9 GB, and retained exact checked outputs and stock final NCCL
collectives. See [the append-only measurement](measurements/glm-rank-local-intake-20260908.md)
for source identities, profiles, both-box telemetry and limits. This is a
loader ownership result; full-engine memory/KV/generation and diverse-expert
quality gates remain unmet by this fixture.

Re-stamped 2026-09-08 for the research TP2 intake device-lifecycle correction
on top of `383d2a40b`. Incremental intake resolves its device from the live wire
loader anchor on each callback, preserving the ordinary finalizer's promotion
to the current CUDA device when staging was constructed elsewhere. The first
accepted projection fixes ownership to that device; a later device change
refuses before mixing packed owners. The native A/B used CUDA construction
throughout and does not claim a CPU/meta-to-CUDA native measurement.

Re-stamped 2026-09-08 for rank-local research TP2 wire intake (#435),
against base `2890976db`. Stock vLLM constructs all owners on its target
CUDA device before loading any weights and finalizes modules only after the
complete load. The explicit research TP2 path therefore registers zero-byte
wire parameters carrying the existing custom loaders. Every callback validates
its original full container, derives the existing rank-local role slice and
places that packed role on its group's expert axis (`PreparedModuleAxis`,
since tessera#501; before it, the role's own owner was retained and stacked at
finalization). Finalization checks original lengths against the declared
maximum stride and joins the axis's parts; it copies no packed plane.
Transient source/parse/reference storage is bounded to the current projection. TP1 and ordinary
materialized intake keep their existing behavior. This removes the all-model
full-wire staging allocation. The bounded CUDA ownership result is recorded
above; complete-model automatic loading and whole-engine fit still require
native measurements. Producer bytes, the
public wire ABI, research opt-in and qualification gates are unchanged.

Re-stamped 2026-09-08 for calibrated packed complete-cache intake (#433),
against base `f6faf7e59fa6`. The CLI accepts `--hessian` with a packed expert
plan only under `--cached-units`; exact existing per-unit source/projection/H
receipt checks govern intake (§3.2). Encoder package bytes, wire recipes and
serving qualification are unchanged.

Re-stamped 2026-09-08 for the explicit packed research checkpoint bridge
(#430), against base `b9cda5b03efe`. The optional
`quantization_config.research_selected_moe` object uses the closed
`tessera.research_selected_moe.v1` schema and requires exactly `schema`,
`max_experts_per_chunk` (positive integer), `decode_backend` (`torch|triton`)
and `expected_tensor_parallel_size` (integer 1 or 2). `tessera.moe_execution`
owns this grammar; `serving.moe_route.ResearchSelectedMoeConfig` remains an
import-compatible re-export. Ordinary checkpoint reconstruction parses the
object into the existing packed selected-expert builder. Omission preserves
the ordinary materialized route and its compile identity. Explicit `null`,
malformed fields, non-resident mode, no declared routed target, and routed
targets outside TESSERA_FP8/E4M3 or TESSERA_BF16/BF16 refuse. Existing eager,
stock TRITON modular
backend, TP/EP/DP/PCP/SP, finalization and reduction guards still apply.
The execution digest joins the existing compile identity only when present;
it does not qualify a runtime cell. Ignored source-precision expert stacks
and dense routes retain their existing behavior.

The producer's `--research-selected-moe-json` input is read once. Its exact
UTF-8 bytes, SHA-256 and parsed object travel in the export manifest and sealed
partition options; the parsed object travels in the checkpoint. Partition
merge checks all three carriers against that same input before publishing
the complete checkpoint. A part with no routed module may carry the global
declaration, but the complete export must have a compatible routed target.
Stock twins and requests that select no routed stack refuse before encoding.
The declaration changes execution metadata, not wire bytes or encoder inputs;
`quant_method=tessera` and the sole serving knob
`TESSERA_SERVE_MODE=resident|streamed` remain unchanged. The packed research
path requires `resident`. Whole-engine memory, generation, quality and
performance still require actual measurements; the exporter's ordinary
materialized-resident byte estimates do not certify a packed-engine fit.

The bounded native lifecycle harness now accepts explicit
`configuration_source: checkpoint_json` with a byte-bound checkpoint config.
It compares the JSON quantization declaration with the original wire fixture,
resolves `tessera` through stock vLLM's registry, and requires the ordinary
`TesseraConfig` through model construction. Existing Python control modes and
load/finalization/stock-parity/TP2 runner guards are retained. The bounded
TP1 control passed on 2026-09-08 with ordinary JSON-selected config, all 864
projection loads, and exact decode/empty stock parity on the original repeated-
expert fixture. Installed runtime source `07ad344c3275` and the separate
`6c0e77e66e3d` control harness are independently bound in
`measurements/glm-packed-checkpoint-control-20260908/`. This does not establish
whole-engine automatic checkpoint discovery, text generation, TP2 fit, quality
or performance. No runtime cell is promoted.

Producer/cache identity remains separate from serving implementation identity.
`cached_unit.encoder_source_sha256` hashes producer code suffixes
`.py/.cu/.cuh/.cpp/.h`, including serving code in that producer package, and
cached reuse keeps that exact seal. The producer projection binds the source
checkpoint and geometry, not a producer Git label. `runtime_contract.json`
is excluded from that code seal, so a reviewed contract-only publication can
retain cached encoded units. `serving_parts.export_identity` does include the
contract JSON, so every part of a new export must agree on the newly reviewed
export identity. Serving reads the standard exported wire/schema and execution
declaration; it does not compare its source hash to the producer's. Keep a
later serving-code fix in its serving checkout rather than replacing the
frozen producer. PrismaQuant's export preflight additionally requires the
installed contract and producer checkout's packaged contract to equal its
reviewed pin; a contract-only publication and synchronized pin can satisfy
that gate without rewriting cached-unit identities. Admission/qualification
changes still require their own reviewed evidence.

Re-stamped 2026-09-08 for the opt-in bounded canonical Hessian handoff.
`ActivationSource.from_capture` accepts `*.references.json` with a closed
`tessera.hessian_capture.references.v1` contract. It binds the exact complete
canonical capture manifest and census, full-census counts, per-unit tensor
commitments and each priced row's existing v1 capture seal. The aggregate seal
uses the unchanged `tessera.hessian_capture.v1` grammar. Metadata intake verifies
commitments; it does not claim unconsumed H payloads have been verified.
Each unbound tensor lookup verifies the bounded source file and the Hessian
bytes through a held descriptor, then returns a detached H. In the default
`committed` mode for cached-wire input identity, the reader reads and digests
one witness unit and checks its identity against the commitment. It then uses
the stored commitments for the remaining units. An unbound reader retains
metadata and descriptors.

The reference and the census record non-negative integer counts. At zero count,
the census and source file must record a finite `max_abs` equal to zero. The
source file must hold contiguous float32 tensors of shapes `[0, columns]` for
inputs and `[columns, columns]` for the Hessian. Each Hessian element must be
`+0.0` exactly. The reader checks each zero-count commitment against the
digest of that tensor before it supplies the commitment to the capture seal
or cached-wire intake. When the reader opens the reference, it checks that the
number of bytes to hash fits in the canonical regular file. LDLQ regularizes the
all-zero Hessian to `(1 + sigma_reg) * I`. The diagonal-power refit uses uniform
weights for an all-zero Hessian.

Re-stamped 2026-09-26 for disjoint reference composition (tessera#625).
`ReferenceHessianCollection` opens and holds each existing reference owner,
verifies the exact child document SHA-256 and common calibration context,
then seals the union of their per-unit H commitments using the unchanged
capture digest grammar. The collection file names the complete sorted union;
omitted, duplicated or invented units refuse before any H payload read.
`ActivationSource` keeps using commitment sealing and verifies bytes when a
unit is actually consumed. A collection close closes every child. Per-child
read/commitment receipts prevent a witness from one reference being reported
as verification of the others. `--priced-inputs` admits an explicit collection
binding with the collection document digest and every child's canonical
binding; the existing single-document binding remains byte-identical.
The explicit load policy bounds each JSON, source file and H; one lookup may
own one capped source mapping, an H copy and the existing H-sized hash staging,
in addition to caller/encoder owners. Legacy `.pt` captures remain eager.
Re-stamped 2026-09-09 for resident binding (tessera#440).
`ReferenceHessians.bind_resident(mapping)` makes one owner serve tensors the
caller already holds, and `ActivationSource.from_capture(path,
resident_hessians=...)` opens and binds one. It binds where the bytes come
from, never what they must be: the commitments, census, provenance and held
descriptors are unchanged, and the roster must equal the committed roster
exactly. Binding is one-shot and irrevocable, ended by the owner's `close()`;
`from_capture` closes an owner it opened if anything before its return raises,
because a caller cannot register an owner it was never handed. The mapping is
snapshotted, so a later replacement in the caller's dict does not retarget the
owner, and nothing is copied.

A bound lookup checks the current owner and the cheap facts a commitment
describes -- a device in `RESIDENT_DEVICES` (`cpu` or `cuda`), float32,
committed shape, contiguous, exact storage ownership -- plus finiteness on a
positive-count unit's first lookup. The first lookup of a zero-count unit
verifies its canonical file, and each lookup checks for exact `+0.0` in the
resident Hessian. The owner returns the caller's exact object. The population this
serves is captured on CUDA on GB10 and is bound and served there, unstaged;
what binding removes is the whole population's seal, not the per-unit host copy
the consumption digest still takes. It does not re-digest. The authenticating comparison against the
commitment is unmoved: `ActivationSource._require_sealed_unit` takes it at
every unit the encoder consumes and `tensor_digest.tensor_identity` on the
identity path, so an H edited in place after binding is refused before it
shapes a byte. Since 2026-09-11 that per-unit digest need not run on the
encode thread at consumption: sealing a bound source starts a daemon helper
that walks `resident_mapping()` (a read that observes nothing) in roster
order, stages each CUDA unit through a pinned buffer on its own stream and
digests it, keeping the digest beside the tensor's signature and an exact
integer fingerprint of the bytes hashed. At consumption the unit's bytes are
re-read on the device (`activation_source.device_fingerprint`, one pass and one round
trip) and the memo is accepted only when signature and fingerprint both
match; otherwise the unit is digested inline as before. Either way the
comparison against the commitment is the same comparison. Sealing a bound
source reads `committed_units()`. On a cache miss for a zero-count shape,
the sealing thread hashes synthetic zero bytes for that shape.
`receipt()` reports `resident_bound` and `resident_units_observed` separately
from `verified_units`, because observed-after-checks and read-and-compared are
two claims. `close()` drops the owner's references to the population as well as
its descriptors, so its hold ends with its lifetime; `resident_bound` survives
as the historical claim, and the caller's own mapping is not touched.

Re-stamped 2026-12-05 for one read of a unit across all planes and rates.
When a caller invokes `ActivationSource.for_unit` repeatedly for the same unit
across multiple planes or rates, `(H, ldl, ldl_block)` depend only on the unit,
its width, the device and the rotation -- never on the plane, the grid or the
rate. Thus `ActivationSource._unit_metric` holds one unit in a single slot. It
holds a unit only when the owner is an unbound `REFERENCE_OWNER_TYPES` instance
and `_read_and_verify` returned a private clone verified against the
commitment; this is decoupled from `TESSERA_SEAL_PREFETCH` (when prefetch is
disabled via `TESSERA_SEAL_PREFETCH=0`, the miss still runs the inline seal
digest before holding the verified metric). It never holds a plain mapping's
tensor, a resident binding's tensor (including a binding made after a disk
read) or a `with_diagonals` metric: the caller owns those tensors, or the
weight changes the metric. A call for a different unit, width, device or
rotation clears the slot before reading, so the slot holds at most one `H` and
one LDL factor (retaining `2 * 4 * n^2` bytes for an `n x n` float32 Hessian
with LDLQ on, or `4 * n^2` bytes with LDLQ off, until the next unit/miss or the
source's lifetime ends). On a miss, `H_reg` is freed immediately after
`block_ldl`; `for_unit` clones `ldl` when held and clones `H` only when an
objective exposes `"hessian"`. On a miss, the slot also records whether the
captured Hessian is all zero. It checks the full matrix only if every diagonal
entry has zero magnitude bits. For a nonzero diagonal, transient miss peak is
`3 * 4 * n^2` without a `"hessian"` objective or `4 * 4 * n^2` with one,
and an encode that writes into returned kwargs cannot mutate the held slot. On
CUDA hits, the current stream waits on the producer event and records itself on
the held tensors before reading or cloning. The body refusals of `for_unit` run
on a hit, and the key check still refuses a closed owner or a replaced metadata
file; the miss already checked the seal digest and tensor shape for that slot
key. One contract changes: a hit does not re-read the unit file on disk. The
held bytes are the committed bytes verified at read time, so they are the bytes
that shape the wire; a unit file edited on disk under a held unit is refused at
the next real read of that unit. `loaded_entries` counts physical reads, so a
held unit adds one read rather than one per call; `verified_units` names the
unit as before. The wire bytes do not change.
`tests/test_activation_source_multirate_cache.py` checks this contract on CPU
against a plain-mapping oracle with `torch.equal`. BuildBuddy receipts (amd64
CPU, `torch 2.11.0+cpu`, no CUDA device, `--nocache_test_results
--noremote_accept_cached`, `artifact scan: PASS`): pre-fix RED `5fe6e1a1`
(outer `a6f6c6d6`) on `ec4eaef37` fails 17/17 cases; at fix `a56222b2f`,
`757bfe79` (outer `1e14b6a3`) passes 17/17 with 0 skipped and 0 GPU
allocations, and `267c1f90` (outer `2b9f70ff`) passes 18/18 uncached targets
(`test_activation_source_multirate_cache`, `test_hessian_reference_capture`,
`test_hessian_reference_collection`, `test_hessian_reference_fifo`,
`test_hessian_resident_binding`, `test_hessian_digest_once`,
`test_seal_prefetch`, `test_export_serving_activation`,
`test_cached_producer`, `test_reuse_authority_boundary`,
`test_producer_authority_drivers`, `test_compensate`, `test_encoder_identity`,
`test_refit_trailing`, `test_bazel_gate`, `test_audit_byte_baseline.bytes`,
`test_directory_read_census`, `test_graph_impact`; other `for_unit` callers
outside that list, the generated no-torch `.bytes` target, and CUDA tests did
not run here).
The claim here is a count of reads and factorizations; wall time, peak memory
and GPU execution are not measured here (while a disk-backed encode runs, the
held slot plus returned clones retain up to `4 * 4 * n^2` bytes with a
`"hessian"` objective versus `2 * 4 * n^2` on base). The cached-input identity
path holds its own verified unit; see the next paragraph.

The cached-input identity holds one verified unit (2026-12-05, tessera#2576).
PrismaQuant's `wire-shard` loop asks `export_serving.cached_input_identity` for
one unit at each of its 12 to 16 formats. Before this change, each call read the
unit's canonical `.pt` (file SHA-256, `torch.load`, clone, `tensor_identity`)
and then digested the returned H again in `encoding_input_identity`. Now, with
no historical producer (`producer=None`), `encoding_input_identity` gets a
reference owner's H identity from `ReferenceHessians.verified_identity(name)`;
a `ReferenceHessianCollection` sends the call to the child that owns the unit.
On an unbound owner, the first call for a unit reads and verifies it through
`__getitem__` and returns the document's commitment, which that read proved
equal to the `tensor_identity` of the bytes. The owner then holds the unit's
name, not a tensor (and clears it under lock on `bind_resident()` or any miss). A later call
for the same unit runs `require_current()`, so a closed owner or a replaced
metadata file is refused, and returns the commitment with no read and no
digest. The shape refusal in `encoding_input_identity` runs on every call. A
call for another unit drops the hold before its read, so a refused read leaves
nothing held. The check and the read run under the owner lock, so concurrent
callers of one unit share one read. A resident binding holds nothing and a
plain mapping has no owner: each call digests the caller's tensor, as before.
The receipt names the unit under `verified_units`, `committed_units_served`
does not move, and `loaded_entries` counts physical reads, so N formats of one
unit add one read, not N. One contract changes, the same one as the `for_unit`
hold: a held unit's file is not read again, and an edit to it is refused at the
next real read of that unit. The identity bytes do not change:
`tests/test_cached_unit_identity_reuse.py` compares each dense and routed
identity with a plain-mapping oracle by its JSON bytes, and checks the
refusals on a hit, the collection, the resident and plain cases and concurrent
callers. The identity hold and the `for_unit` hold are separate, so a unit that
a campaign both encodes and identifies costs two physical reads, one in each.
The claim is a count of reads and digests; wall time is not measured.
BuildBuddy receipts (amd64 CPU, `torch 2.11.0+cpu`, no CUDA device,
`--nocache_test_results --noremote_accept_cached`, `artifact scan: PASS`):
pre-fix RED `ecb494fa` (outer `cb707844`) on `346b244b7`, which is master
`47e10913b` with only the test file and BUILD entries of the fix, fails 10/10
cases on read counts (for example `assert 6 == 1` for 3 formats, dense and
routed, and `assert 12 == 1` for 4 concurrent callers). At fix `d759786c2`,
`35218b70` (outer `749bc587`) passes 10/10 with 0 skipped, 0 modules not
collected and 0 GPU allocations; the no-torch `.bytes` target collects
nothing. `3135bba3` (outer `c9afbdb9`) passes 33 of 34 uncached targets: the
new test and its `.bytes` target, `test_cached_producer`,
`test_hessian_reference_capture`, `test_hessian_reference_collection`,
`test_hessian_reference_fifo`, `test_hessian_resident_binding`,
`test_hessian_digest_once`, `test_activation_source_multirate_cache`,
`test_seal_prefetch`, `test_export_serving`, `test_export_serving_glm_head`,
`test_export_serving_phases`, `test_served_recipe_receipt`,
`test_cached_unit_reader_gamut`, `test_cached_cohort_composition`,
`test_rooted_cached_bundle`, `test_reuse_authority_boundary`,
`test_producer_authority_drivers`, `test_priced_inputs_snapshot`,
`test_merge_guard`, `test_source_profiles`, `test_glm_routed_owner_inputs`,
`test_glm_cpu_export_progress`, `test_glm_routed_owner_publication`,
`test_tessera_producer_plan`, `test_standalone_boundary`,
`test_full_engine_worker`, `test_t8_partition_launcher`, `test_bazel_gate`,
`test_directory_read_census`, `test_graph_impact` and
`test_audit_byte_baseline.bytes`. Their `test.log` population blocks (read
through the BuildBuddy API) show 0 device allocations, 0 modules not collected
on the torch lane, and these skips, verbatim: `encoder is a GPU job` (43,
`test_merge_guard`), `the production scanner uses Python 3.14` (2),
`TESSERA_SRCDEPS_RS names no tessera-srcdeps-rs binary` (2), `needs CUDA` (2),
`needs a device` (1) and `the installed-source control requires a noneditable
Git package` (1). Both no-torch `.bytes` targets collect no test, so the byte
baseline audit did not run; this change moves no rendering, plane or layout.
The 34th, `test_export_serving_activation`, timed out at 300 s in that run. It
uses a legacy `.pt` capture, which this change does not hold. As the only
target in its invocation (executor load not measured), it passes 19/19 in 243
s at the fix (`c4abc94f`, outer `3c2d572b`) and times out at 300 s on master
`47e10913b` (`cffd8208`, outer `2c19fa12`); tessera#2585 owns that timeout.
CUDA tests did not run here.

A reference-backed source records `hessian_role` and `path` in the
`activation_aware.hessian` block a plain-mapping source does not, and its
`reference_binding()` is not null. The merge guard compares every field of that
block, so parts encoded either side of such a switch do not merge; a producer
switches at a fresh checkpoint. `capture_sha256` itself is unchanged, because
`HESSIAN_IDENTITY` and `CAPTURE_CONTEXT` name neither field.

The producer's closed `tessera.priced_export_inputs.v2` adds the canonical
manifest/census binding; v1 cannot accept references with the same old seal.
This changes producer source identity, so old encoded-wire identities are not
reused under the new source hash. It does not change wire bytes, serving pins,
format admission or device qualification. CPU contract tests establish input
correctness only; no native throughput/residency measurement is claimed.

Device BODY unpacking (2026-09-07, base `a29dbec6`) retains the shared
`wire.unpack_body` length/padding checks. CUDA destinations reconstruct
byte-sized fields directly from packed words through `kernel_wire` when the
optional Triton dependency is installed; CPU, wider-field and Triton-free
requests retain the NumPy path. `kernel_bits` owns the existing
MSB-first packed-word readers shared with `kernel_window`. This changes reader
execution and source identity, without changing wire bytes or serving gates.

Producer-side packing, unpacking, and batch verification fast paths (2026-12-05,
tessera#2472): `kernel_wire.unpack_body_cuda` caches `(rates, rows, span,
device)` schedules with cross-stream event ordering and `record_stream`
tracking; uniform-rate byte-sized CUDA BODY packing routes through
`kernel_wire.pack_body_uniform_cuda` (one flag clear, one Triton kernel, and one
D2H transfer with bundled out-of-range detection, falling back to the host path
when Triton is absent or any value is out of range); `wire.pack_uniform` and
`wire.unpack_uniform` handle 4- and 8-bit standard integer CUDA planes on-device;
zero-width `wire.unpack_levels` allocates directly on the target device after
packed-slack validation; `wire.require_legal_scale_base` short-circuits on empty
tensors; `decode` caches pure-Python shift-register checks, rate-column slices/
indices, forest block tables, and replay tables (`_replay_tables_ready`, also
used by `kernel` and `lane_planes` CUDA consumers) with CUDA event and
`record_stream` tracking, shares super-symbol geometry validation through
`trellis.require_body_super_symbols`, and runs `memory <= 8` span-L replay
select registers in `uint8`; `unit_codec._read_container_artifact` accepts an
optional per-batch `memo` caching profile/grid resolution and immutable copies
of verified ALPHABET/DESCENDANT forests; and
`linear_encoding.encode_linears_planes` shares that memo and coalesces
same-dtype CUDA round-trip checks into one host sync while preserving strict
unit-order error precedence. On GB10 interleaved ABBA (`db5908b48` vs
`28a591b43`, Flux `ƒ6VVSqsKjT5`, `sparky`, bit-exact SHA-256 across all 7 MoE
shapes), `E2M1x2_896` `moe_down` drops `514.54 → 442.44 ms` (`1.163×`) at
`B=16` and `934.31 → 782.62 ms` (`1.194×`) at `B=32`, and `moe_up` drops
`385.98 → 336.56 ms` (`1.147×`) at `B=16`. Wire bytes and serving gates do not
move.

Re-stamped 2026-09-07 for the complete original-unit export intake (#401):
`--cached-units` extends the existing closed bundle to dense and routed units;
wire recipes, runtime contracts and serving gates are unchanged (§3.2).

**Provenance:** Research packed TP2 role slicing and both-rank native runner
controls re-stamped 2026-09-08 against `3ddb55c55820`; bounded Hessian FIFO
refusal against `3e35660b01f0`. Explicit research construction only; no
runtime-cell change. Native evidence is in
`docs/measurements/glm-tp2-hessian-integration-20260908/`.

**Provenance:** `v0.1.0` plus repository tooling updates (2026-09-07):
CUPTI v1 argument-collector configuration validation against base `7e61578c`;
existing Mamba CpuGpuBuffer owner traversal against base `ec54aa42`;
Argument-bound host mappings, native workspace ownership and loaded full-engine
runtime identity against base `049b726e`; installer digest and loaded module
file/spec-origin joins against base `8918caa7`;

Row-sliced dense owner counted once in the census planned-tensor roster
against base `5ac9b72`;
Mixed dense/routed campaign census coverage (PrismaQuant #253) against base `6faa5ce`;
Dense header-only translator compatibility against base `6faa5ce`;
Direct main/twin shard readability #366 and layer-config routed-stack handoff
#363 against base `828ba1f`;
PrismaBuild snapshot v2 source verification #361 against base `76ea29c`;
smoke aggregation checkout-origin guard verified against base `9da0e62`;
selector traversal budget #353, directory-glob boundary #354, and refused
data-read suffix coverage #355 verified against base `8dc165b`;
base `8dc165b` (wire minor 7), encoder-evidence scope correction #198,
RELEASE cut capability correction #350; legacy merge publication #351/#352;
CI at `df1bc20`,
packaging metadata at `cd3190a`; contract v22 (the smoke status word is derived
from a `smoke.record` and checked, #327; routed-MoE smoke recorded,
prismaquant#198), lane-eligibility schema v9; whole-unit RELEASE rewrite
placement guard #349 and cut-specific refusal diagnostics (2026-09-05). Re-stamp this
line with any change to the wire, the recipe table, the serving lane, the
plugin contract or a gate (AGENTS.md principle 10).

Re-stamped 2026-09-05 on `codex/audit4-input-handoff` for the producer's
priced-input snapshot intake (PrismaQuant #231; §2.3). Wire, encoder recipes
and runtime contract remain at the versions above.

Re-stamped 2026-09-06 on `tessera/375-owned-container-cleanup` for
owned-container cleanup and explicit container thread bounds in the serve
wrappers (#375; §4.4). Wire, encoder recipes and runtime contract remain at
the versions above.

Re-stamped 2026-09-06 on `main-campaign/tessera385-batched-ldlq` for the
encoder's batch axis, shared-setting presence checks and the window plan rule
(#385; §3.1b). Wire, encoder
recipes, `encoder_fixture_id` and runtime contract remain at the versions
above.

Re-stamped 2026-09-07 on `codex/native-operator-receipts-376` for the
original-wire native dense research receipt and explicit operator resource
bound (#376; §2.4). Serving defaults, wire and release gates are unchanged.

Re-stamped 2026-09-07 on `codex/full-engine-resource-ledger` for the
raw engine allocation recorder, opt-in stock worker startup integration,
resolved KV group/spec and selected capacity assertions, persistent runtime
buffer/workspace references, complete native-apply observation, selected
original-wire checkpoint binding, direct retention of native Torch snapshot
values with exact history-prefix hashes (against base `81999058`), shared frame
values/canonical row chunks and lossless compact capture v2 (against base
`150280b8`), flat-field canonical JSON batching against base `78f9c763`,
an explicitly incomplete first-native-prefix qualification, and separate same-run timing partitions with
explicit incomplete admission boundaries (§2.4). No full-engine fixed-resource price or runtime qualification
is established by the raw ledger. Reconciled with the merged native-MoE,
original-unit export and byte-decoder architecture at base `a29dbec6`.

Re-stamped 2026-09-07 on `codex/native-moe-receipts` for the complete routed
owner research receipt (#395; §2.5), including captured routing transport and
existing vLLM workspace ownership. Re-stamped on `0693cf18` for the optional
paired source-execution descriptor and independent qualification digest.
Re-stamped 2026-09-07 for the explicit first-model KV capacity configuration
and native factory binding; packaged defaults and release gates are unchanged.

Re-stamped 2026-09-07 on `codex/reader-byte-unpack` for byte-sized narrow
field decoding in `wire._from_bits` (§3). Wire grammar and
`encoder_profile_id` remain unchanged; the reader source digest changes.

Re-stamped 2026-09-08 for payload-free layout pricing (#420), against base
`01d48d8d`: `layout.build_plane_extents` and `build_terminal_extent` return
validated extents without allocating payloads or assigning content identities.
`PlaneDescriptor` and `TerminalRecord` inherit the same geometry and validation;
writers add the actual payload digests and retain their canonical serialization.
`calculator.terminal_rate` uses these extents. Wire bytes, encoder recipes,
serving defaults and release gates retain their existing contracts.

Re-stamped 2026-09-08 for the explicit research selected-window Triton backend
against base `2083062de7`; production eligibility, pins and wire are unchanged.

Re-stamped 2026-09-08 for the explicit packed selected-expert lifecycle
against base `2083062d`. `build_tessera_moe_method` accepts an explicit
`ResearchSelectedMoeConfig`, originally Python-only and now also reconstructed
from the versioned checkpoint block described above. The serving environment,
packaged cells and release gates do not select it. Its original TP1 path requires eager TP1/EP1/DP1
and the stock Triton FP8 backend. The actual expert loader initially owns wire
buffers only, then replaces them with packed owners built on an expert axis
(`PreparedModuleAxis`, the mechanism under `PreparedTesseraFp8Module.stack`,
each expert placed as it is prepared since tessera#501); each apply decodes the requested experts in bounded chunks, constructs
the stock global-to-compact map and uses a temporary stock kernel and scales.
No persistent full FP8 pool or kernel scale references survive the call. Empty
input returns an empty output. Missing/duplicate/late wires, invalid IDs and
parallel or compiled configurations refuse. This research lifecycle does not
establish full-model residency, trained-expert quality or production eligibility.

Re-stamped 2026-09-13 for the opt-in GLM5-next stock-vLLM CUSTOM attention
backend (Tessera #489, §5.1.1); no runtime cell is promoted.

## 1. Scope

Re-stamped 2026-09-07 for the selected-expert research control (#415):
`PreparedWindow.stack` and `PreparedTesseraFp8Module.stack` reuse the existing
packed-window reader with an owned expert axis. An explicit device-ID tensor
selects fresh decoded FP8 tiles in bounded expert chunks; no decoded pool is
retained. This is an eager research entry point: dynamic expert cardinality,
temporary memory and stock global-to-compact expert mapping require separate
measurement. The production MoE route still requires resident mode. Wire
layout, packaged cells, release pins and serving gates are unchanged.

This doc covers the path from a PrismaQuant rung assignment to a served
Tessera checkpoint: `experiments/plan_from_layer_config.py` (assignment to
plan, off the supported path since tessera#687 -- the producer writes the plan),
`tessera.export_serving` (`python -m tessera.export_serving`; plan to checkpoint),
`tools/tessera_route_census.py` (checkpoint to route), and `tessera.control`
plus the installed `python -m tessera.uniform_control` gate that judges the result.
The wire itself is `docs/schema/prismaquant.tessera.v1.md`; the menu the
allocator sees is `docs/tessera-one-format.md` §5.

### 1.1 Integration suite placement

`tests/test_no_tautological_tests.py` checks the Python sources listed in the
generated `tests/BUILD.bazel`. In a Git checkout, it also checks the Python
sources listed by Git. Both Bazel lanes include the inventory and test tree.
The guard fails if the BUILD inventory is empty or an expected source is
missing, unreadable, or fails Python compilation.
It also fails if SB156 skips an expected `test_*.py` or `*_test.py` file.
SB156 parses these files without importing them and reports its findings as
`path:line: test: rule`.
The scanner in `tests/_tautology.py` is the byte-for-byte copy of PrismaGraph's
SB156 integration at `62ebb239081588e1c18d5599cbe6614352541b7a`.

Re-stamped 2026-11-08 for parent startup-isolation review. Native wrapper,
deadline, container host/inside launcher and pytest invocations all use Python
`-s`. The original native argv authenticates that flag. Runtime measurement
uses the same no-user-site mode and explicit source path; no-user-site and
no-bytecode settings are also present in the allowlisted environment. Private
startup regression fixtures never access or repair the user's site.

Presentation defaults are resolved before preflight: quiet appears once and
durations defaults to ten unless explicitly supplied. Repeated valued options
refuse. Preflight and submission parse the same final presentation controls.

Resume collects the saved native ID before reading optional population bytes.
Malformed, wrong-type or unreadable population/stdout errors remain separate;
a conclusive native failure stays red, and unusable success stays incomplete.

The default paired invocation applies image/dependency/cache options only to
the GPU arm. Explicit CPU-only invocation with GPU image options refuses.
Both final arm intentions are preflighted before any native submission.

Re-stamped 2026-11-08 for G01 parent CID ownership correction. Cleanup retains
the captured CID when its file disappears, refuses conflicting replacement,
and reports uncaptured partial creation as unknown scope, never removal.

Re-stamped 2026-11-08 from the G01 composed command regression. The finite
container grammar shares canonical target validation with merge_suite, accepts
only tool-owned `-o addopts=` config clearing and binds distinct JUnit/surface
outputs inside the declared writable root. Worker, plugin and target shadows
refuse at the composed command boundary, including nonadjacent overlaps.

Re-stamped 2026-11-08 from `tools/merge_suite.py`,
`tools/_suite_flux.py` and `tools/_suite_runtime.py`. CPU transport qualification
is unit3; G01 adds native rootless container authority. Full-suite, CUDA and
production qualification remain separate.

`tools/merge_suite.py` submits its CPU population through native Flux. New CPU
submissions require `--python /path/to/scoped/bin/python`, with no default
interpreter path. Resume needs no new interpreter input
because it reads saved command evidence. Experiment CPU preflight adapters also
require an explicit interpreter: `bench_t8r.sh` reads `BENCH_CPU_PYTHON`,
`regdirect_stage1/run.sh` reads `CPU_PY`, and [extents_cpu_python.sh](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/experiments/extents_cpu_python.sh),
`glm_control_pytest_python.py` and `t4_code/fp4_arithmetic_action.sh` read
`TESSERA_CPU_PYTHON`. The
operator-owned `/mnt/shared/flux-migration/INSTANCE` supplies the client prefix
and run. `/mnt/shared/flux-migration/flux-uri.sh` resolves the URI at runtime;
an explicit caller `FLUX_URI` overrides it. Client PATH and library paths come
from the current manifest prefix, with an explicit client argument or
`FLUX_CLIENT` override. Manifest and resolver failures refuse by name,
including resolver stderr. INSTANCE-derived PATH and LD_LIBRARY_PATH belong
only to the Flux client process. Jobs keep `/usr/local/bin:/usr/bin:/bin`
and receive no LD_LIBRARY_PATH, so C-extension and Torch Inductor builds
use system compilers rather than the client install's dependency toolchain. No local rank table reconstructs a socket.
No run name, socket, deployment config path, client version path or digest
constant selects or qualifies the instance. Before submission, the live
`resource.R` graph, execution rank resources and architecture properties,
and online ranks must contain one eligible host with the requested cores,
GiB memory leaves and GPUs. The stock `slot/[core=N;memory=M]` shape adds
`gpu=1` inside the slot for GPU work. Neither startup nor allocation reads
core class. The allocation check still counts cores, memory leaves, GPUs,
node architecture, explicit image host and affinity. It also checks distinct
`R_lite.children.core` IDs, their graph rank and nodelist agreement, and
`children.gpu=0` for a GPU request. Efficiency cores remain valid, including
on a Spark GPU allocation, as SHAPE section 6 requires. No fixed CPU number
or core class decides acceptance; the observed affinity remains preserved.

`tools/_flux_gpu_jobspec.py` renders SHAPE section 4 requests with one task,
using the pure duration, thread and shape grammar in `tools/_flux_shape.py`.
The CPU export renderer uses that same grammar without importing the suite
transport or container lifecycle.
The GPU command includes a
job name, cwd, null input and separate shared output/error paths. It requires
a positive explicit-unit walltime and an owned directory below `/mnt/shared`,
seeds HOME and the suite thread limits, and prints `RENDERED, NOT SUBMITTED`
on stderr. Requests above 10 cores or 32 GiB require
`--fleet-master-approved <approval reference>`. GPU placement has no implicit
host pin. The renderer never submits or changes a caller's declared size.

`launch.json` records the selected URI and client, SHA256 of the exact
`flux config get` and `resource.R` query bytes, canonical JSON SHA256 of the
scheduling model, rank-zero broker starttime,
and broker Flux version in `qualification`. These digests are evidence, not
admission gates. Saved-ID collection, waiting and container entry compare the
rank-zero `broker_starttime` with the value recorded at submission before
querying a job ID. Another or restarted instance refuses by name. Config
reloads and client upgrades do not invalidate a job ID in the same instance.
Historical receipts retain their `profile` and digest fields and remain
readable without a profile table. Each job is bounded to
four cores, 16 GiB and thirty minutes. Every job starts with an empty
environment and an explicit allowlist, with native math/build threads bounded
to one. The native original jobspec explicitly limits CMake, Make and Ninja
as well as OMP/MKL/OpenBLAS/Torch/NumExpr/MAX_JOBS; it relies on no inherited
build limits. The x86 interpreter capability selects x86, without a host pin.
The native container intention renders one whole GPU, which selects a Spark
without an added host constraint. Arm-only CPU requests use `aarch64`.
GPU render-only wrappers also require an owned shared output directory and
render explicit cwd, stdin, stdout and stderr paths; they never submit.
The same bounded cores and memory apply to native suite submissions, inside
SHAPE sections 3-4 and CAPS v2 limits of 10 cores and 24 GiB on dl380g10.
Public GPU execution requires an immutable local image and scoped dependency
seal. This G01 slice qualifies only internal no-GPU container transport; the
CUDA branch still requires a separately approved device canary. Strict-CUDA
population, allocation, artifact and serving gates are unchanged.
`--gpu-tag sparky|sparklina` declares an explicit local-image host dependency;
empty or `aarch64` allows eligible architecture-wide placement. Cross-host
submission and saved-ID collection always bind rank zero's broker starttime,
since individual brokers have distinct starttimes in the same instance.

The source is a clean detached shared checkout. The launch records its actual
tracked path/mode/byte identity through `suite_source.measured_source`, without
a generated closure stamp or verifier. The payload checks the source before
and after execution. Pytest's own entry/publication span and worker agreement
checks remain independent. Temporary files use job-ID local scratch, removed
on exit and retained in the payload evidence. A missing cleanup record is
incomplete evidence, never proof that a native `clean` event fenced readers.
The payload owns its child process group. Exceptions stop that group before
scratch cleanup; process and scratch cleanup errors remain in the payload record.
Interrupted payloads publish cleanup without waiting for exit content seals.
They retain an unverified runtime state and a conclusive native failure, so
cancellation cannot become green or consume Flux's cleanup window hashing dependencies.
Signals arriving during exit seals unwind those seals into cleanup as well.
Repeated interruption signals are ignored until cleanup evidence is published.

Each arm saves immutable launch intent, the native jobspec and the exact
returned ID before waiting. ASCII `f` and Unicode `ƒ` f58 spellings are
normalized for native record comparisons; scratch uses the payload's actual
`FLUX_JOB_ID`. An unknown acknowledgement is never retried
implicitly. Resume uses that ID only, checks the broker generation and original
jobspec, and retains status, eventlog, allocation, stdout/stderr and JUnit.
The native runtime seal hashes the named interpreter, standard library and
installed package bytes at submission, entry and exit, bounded by the declared
finite launch budget. It records directory
aliases and measures their resolved contents once, including cyclic aliases. This extends the existing
scoped container dependency seal to host runtimes without importing the suite
dependencies. Admission verifies the qualified config and live resource graph,
as well as recording the broker generation. Selection records resolved base/head
and measured source, and each shard binds the immutable selection digest.
Resource-controlled pytest options, config overrides and appended targets refuse.
Explicit targets use canonical paths and cannot overlap directory, node or
parameter selections, so aliases cannot repeat an effective target.

It reads one population snapshot and binds its exact path, digest, verified
source and summary counts to that same job. Query failure is unknown; a
nonzero native ending remains red after an early clean publication. Historical
PB receipts are not reinterpreted as native evidence. No scheduler, service,
result cache, CAS or queue reader is introduced.

The sealed inner command also uses `tessera._dev.suite_deadline`, launched through
`tools/suite_deadline.py` with the arm's named Python. `--timeout-s` must be
positive and finite; expiry signals its owned process group with TERM, then
KILL after a five-second grace. The leader remains unreaped during the grace,
so its PID cannot be reused and a resistant child is killed even if the leader
exits on TERM. The supervisor explicitly owns/restores SIGCHLD disposition;
inherited auto-reaping cannot erase child failure status or that PID anchor.
Before changing any handler it snapshots the exact caller TERM, INT and CHLD
dispositions. Installation shares the protected execution/cleanup lifecycle:
partial setup restores those snapshots even when a setter mutates then raises,
and TERM/INT during setup returns the usual 143/130 without launching a child.
Setup rollback attempts every restoration without masking the original failure.
The grace sleep accepts a call-local clock provider. Lifecycle tests inject
that provider instead of patching the process-wide `time.sleep`, so unrelated
serving telemetry threads retain their real sleep. `Popen.wait(timeout=...)`
continues to own the process-wait clock; its test double returns or raises
directly without reading a real clock.
Every wait after KILL is bounded by that same grace: a leader that cannot be
reaped (a D-state process on a wedged GPU) is reported on stderr and the
attempt exits 137, so the deadline that bounds the run is itself bounded.
Normal command status passes through; expiry remains non-green
even if a TERM handler exits zero. Supervisor TERM/INT kills and reaps its
owned group before returning a nonzero status. This is a per-attempt deadline,
not a bound on queueing/retries, detached sessions/containers, or descendants
left after a command completes before its deadline. Host `timeout` binaries
are not trusted as interchangeable: the dl380g10 uutils 0.8.0 probe returned
137 while leaving a same-group child in state S; both Sparks had GNU 9.4.
Historically the deployed pbrun sealed `--timeout-s` as `execution_timeout_s`; its pool
applied the effective action budget and records requested/effective values
and any ceiling clamp (verified 2026-09-07 against the published client and
pool). A worker's outer nonzero status is still not evidence of the inner
numeric 124/137: retain the inner logs and command deadline/grace per arm.

Each population retains the actual Git snapshot commit and separately records
`tessera.suite_source.v1`: SHA-256 over every tracked source path, executable
mode, and actual file/symlink bytes, checked against the snapshot blobs.

**The source-verifier seam (tessera#599 step 3).** A checkout an executor
materialized can carry a file the executor generated, such as a closure stamp.
Such a file is left out of the hash only when a declared *source verifier*
vouches for it, and never because of its name. Tessera defines the seam and
names no executor:

- `TESSERA_SOURCE_VERIFIER` declares the verifier as a shell-quoted argv.
  `suite_source.measured_source` runs it with the checkout root and its HEAD
  commit appended.
- The verifier exits 0 and prints one JSON object whose `generated` list names
  each generated file, with at least `path`, `bytes` and `sha256`. The entries
  are recorded as given in `excluded_metadata`. An empty list means that
  nothing was generated.
- Tessera checks each listed file itself before leaving it out: a normalized
  relative path, a regular file with those bytes and that digest, and equal to
  its blob at the commit.
- The seam fails closed. A declared verifier that cannot run, exits non-zero,
  prints anything else, or lists a file that fails those checks yields
  `unknown`. With no verifier declared, nothing is left out, so arms that
  carry different generated files never agree on a source.

`tools/merge_suite.py` declares no source verifier. Every tracked file is
source, including stamp-looking files. A dirty or changed tree yields unknown.
That hash is of a **span**, not of an instant: `tests/conftest.py` captures the
identity above its first import of the code under test and the publication is
bound to it, so a checkout fast-forwarded cleanly mid-run publishes `unknown`
rather than attesting a tree nothing tested. Under `-n`, each worker reports
its own entry-bound identity through xdist's `workeroutput` and the
controller's population is `unknown` unless every executing process agrees with
it -- the controller runs no tests, so its own hash describes its filesystem
until they do. Each process measures that identity **once, in
`pytest_sessionfinish`**, and it is a plain hook implementation rather than a
wrapper: pluggy runs every non-wrapper implementation inside all of a hook's
wrappers, so it completes before xdist's `WorkerInteractor.pytest_sessionfinish`
wrapper resumes and sends `workerfinished`. Publishing it from
`pytest_terminal_summary` instead -- which pytest reaches from the terminal
reporter's own, outer, session-finish wrapper -- was too late by exactly one
wrapper resume, so the controller read the seed `pytest_sessionstart` had left
in `workeroutput` and published a worker as agreeing while that worker's own
share said `unknown` (#291). The measurement no longer depends on
`--surface-json` either, and the share and the population now carry the same
record rather than two hashes taken at two instants. With `--surface-json`, the
same plain session-finish hook also completes the worker share write before
`workerfinished` can be sent. Writing that file from terminal summary was still
too late: the controller could observe completion and tear down a worker before
its share reached disk, even while the aggregate and final identities were
correct. Terminal summary writes only the controller or serial population now;
every worker writes exactly once, including workers with no assigned tests.
The schema, named worker-share paths and `_keep_any_previous` retention rule
are unchanged.

The pytest harness (`tests/conftest.py`) refuses any `--surface-json` destination
that resolves inside the checkout before session start, keeping report files out
of source measurements, and rewrites the configured option to its canonical
resolved path. When a worker or controller cannot verify its source, the
population preserves that process's entry-bound refusal reason when available.

An entry identity remains
a seed and never establishes agreement: only an entry-BOUND record -- one
carrying a `measurement_span`, which `suite_source.is_entry_bound` is the one
home for -- counts, and a worker that supplies only the seed, or no identity at
all, is named and refused. The controller-side hook that collects those reports
(`pytest_testnodedown`) is xdist's, so the conftest declares it optional: a
run without xdist -- such as the Bazel test lane -- loads the conftest and sees an empty
worker set, as a serial run always did, instead of pluggy refusing the file at
collection (#290). The `tessera.suite_source.v1` receipt string is unchanged: the
span and worker fields are additive, and `verified` became harder to earn, never
easier.
The merge receipt keeps raw commit agreement and effective-source agreement
separate; legacy populations cannot establish the latter. Population pass
counts alone still do not establish a same-source merge check.
The merge **verdict** now reads those fields rather than reporting them beside
an unrelated conclusion: a green exit requires, per arm, a recognised surface
schema, the `population` role, readable counts with something passed, and --
for an arm submitted under `--strict-cuda` -- a device, an armed gate, a
`tessera.test_surface.v3` population, a positive `cuda_surface.executed` and no
`box_artifact_skips`; and, across arms, `commits_measured.effective_source.agree
== true`. Different verified source is refused, unknown provenance is
incomplete, and a pre-v3 population cannot answer the execution question, so it
is not green. Each arm's own result stays readable in the receipt's
`arm_results`, which is deliberately not the merge verdict and never sets the
exit status.

**Submission-time master provenance.** Before dispatching any arm or shard,
`merge_suite.py` uses the shared merge-suite helper
to write `submission-master.json` beside the run artifacts. This records the
checkout commit, resolved master ref/head and their comparison before any client
can outlive the submitter. Ref precedence remains `master`, `origin/master`, then
`refs/remotes/origin/master`; this is a local observation, not a fetch or a claim
of remote-master freshness. Assembly and a fresh-process `--resume` read that
same observation rather than probing master again. Receipts retain its subject
as `population.checkout_commit_at_submit`, separately from the current checkout
`population.commit`. A ledger row inherits the comparison only when its own
established measured commit matches that submission checkout; different or assumed
measured commits report unknown even if they match the checkout at assembly.
Missing submission evidence (including legacy directories with old submit-labelled
receipts) leaves the submit-time head and comparison unknown; current refs and old
receipts cannot reconstruct submission history. A failed checkout/master probe
also leaves the comparison unknown. Dry runs do not persist this file. The observation is only
provenance: it adds no identity seal or result gate and does not replace source
validation or the measured commit reported by each population.

A resumed receipt reads the known Flux ID's terminal status. It does not
search for candidate producers. The original jobspec must equal the saved
command/resources/environment, and the population must match the launch's
verified source. The effective pytest `--surface-json` path, announced SHA-256
and terminal summary must match the one publication snapshot read into the
receipt. `tests/conftest.py` resolves the path before session start and
announces the resolved path, so a resume binds only when the launch names a
canonical path. Missing or conflicting evidence leaves the exit unobserved. Published
failures remain conclusive; their absence cannot prove a successful ending.

On ROCm 7.13, libkineto can replace a nonzero pytest exit status with zero
after HIP initialization (#2129). Test runners set
`ROCPROFILER_REGISTER_ENABLED=0` before they start pytest and preserve a
value the caller sets. Each attempt gets a private report directory. The
entrypoint records the return value only after `pytest.main()` returns.
This includes pytest's unconfigure hooks. Success requires exit 0 from both
the process and the entrypoint, and
integer zeros for both failure counts in the controller report. The CPU gates
require a JUnit report with zero executed testcases to accept matching exit 5.
A positive failure count in a new controller report stays final if the other
count is missing. A closed JUnit failure or error element also stays final if
the rest of the report is truncated. Native receipt directories retain each
attempt's reports and worker shares. The parent publishes the controller report
at the path named in the launch and announces the digest of the published bytes.

The standalone attestation CLI locks a sibling file and creates a staging
directory for the attempt. The kernel releases the lock when the parent exits.
The parent forwards termination to the probe process group and gives it time
to stop. It then kills any remaining group members before it reaps the leader.
The parent checks the new receipt and cancellation before the atomic rename.
After that check, termination signals cannot cancel publication.

That publication line has **one home**, `tessera._dev.surface_publication`:
`tests/conftest.py` writes it from there and `tools/merge_suite.py` reads it
with the same module. Until tessera#331 each spelled the sentence itself, so
the producer and the consumer were in a contract neither knew about --
measured on `f86b811`, one word changed in `tests/conftest.py` left
`_binding_refusal` refusing every action, every arm of every resumed receipt
`not observed`, and `tests/test_merge_suite.py` green at 85 passed, because the
only tests of the join wrote both sides. What #294 left open is closed with it:
the line now carries the **SHA-256 of the bytes the run published**, and an
attempt binds only when the population this receipt holds still hashes to what
the attempt announced. A second attempt that overwrote the population with one
of *identical counts* -- a different device, different skip reasons, the same
buckets -- is refused on bytes, which the counts leg cannot see. Historical receipts captured before #331 bound lines without a digest on
path and counts alone. Those retained records keep that historical meaning.
New native receipts require the exact announced digest and cannot adopt those
old records as native execution evidence. `tests/test_merge_suite.py` drives one real
`pytest --surface-json` run's stdout through the reader, so the join is
exercised by output no test wrote.

**One publication, read once** (tessera#340). A pathname is not a publication:
it is a name a pool retry can point at different bytes at two instants, and a
resume read it twice -- `_attach_surface` parsed the population the verdict
then consumed, and the digest leg re-opened the same name to authenticate an
attempt. Nothing established that the two reads saw one file, and a requeue is
exactly what makes them differ. Attempt A publishes a verified population and
crashes after its terminal summary; a resume loads A; retry B replaces the file
with a population of equal counts whose source came out `unknown` (a dirty
checkout) and exits 0. The resume hashed B's bytes, accepted B's announced
digest, kept **A's** verified source and producer stamp on the record, adopted
B's exit 0, and returned `green on 1 population(s)` -- a source-verification
bypass assembled out of two honest reads. So the surface file is read exactly
once, by `_read_publication`, into a `_Publication` carrying its path, its
bytes, their digest and their parse; `_attach_surface` returns that one
snapshot and `_resume` hands it to the binding. `_native_binding_refusal` never
opens a path, and there is no constructor that takes a payload someone
else parsed, so the invariant is structural rather than remembered. The record
publishes `surface_sha256` -- which publication it is about -- and the file is
free to change afterwards: what the receipt states is a true statement about
the publication it read, and a later reader can check which one that was.
**Test selection is Bazel's.** bazel-diff selects the targets
that a change reaches ([CPU gate documentation](ci_gate.md)). The inputs of
each target come from `tools/bazel/evidence.py`, which reads imports, launches
and path loads through the non-executing resolver
`tessera._dev.source_dependencies`. Tests that run the handwritten evidence tool
declare its resolver in `tools/bazel/test_inputs.bzl` for both test lanes.
A table of module names supplies import edges only to a caller that resolves names at runtime.
The evidence tracks `python -m` launches by module path.
It records the loader modules that `runtime_contract.json` names as data of the contract validator.
A package `__init__`'s function-level
imports are inputs of the modules that import the package or one of its
attributes, not of its submodules, so the vLLM hook `tessera.serving.register`
does not join every serving submodule in one cycle. A remote test action holds only its
declared inputs, so an input that the evidence misses fails the test; it does
not pass it. The hosted-gate test selector `tools/impacted_tests.py`, its
shard runner `tools/selected_population.py` and their tests are deleted; Git
history keeps them. The module docstring of the resolver and
`tests/test_source_dependencies.py` keep its boundary rules (#325, #338, #339,
#353, #923, #1010, #1011).
**The repository scan has a Rust port; Python stays the reference (#2239).**
`source_dependencies.scan_files` is the batch that the directory-read census
runs: every tracked module, scanned together, because a helper that executes
source in one file changes the verdict of its callers. The port runs only
when two variables are set together: `TESSERA_SRCDEPS_RS`, the absolute,
normalized path of the binary of `rust/crates/tessera-srcdeps-rs`, and
`TESSERA_SRCDEPS_RS_SHA256`, its SHA-256 as 64 lowercase hex digits.
`scan_files` checks them before it looks at the batch. It opens the path one
directory at a time and follows no link. The file must be regular and
executable by the caller, and the bytes read once from that descriptor must
hash to the pin. Those bytes are copied into a sealed `memfd`, and the sealed
copy runs, so a change to the file after the check cannot reach the scan. The
port gets the batch as JSON, and its reply must be strict UTF-8 JSON in schema
version 1 exactly: no duplicate key, no `NaN`, and either a row of the exact
field types for each requested path or a decline of requested paths. The binary
parses with ruff at Python 3.12 and lowers the tree to the CPython `ast`
shape, with children in `_fields` order, because the scan's results depend on
visit order. When it cannot answer a file exactly, it declines the whole
batch and the Python reference scans it. Such a file is not a regular file,
has a parse error, nests brackets deeper than CPython's tokenizer allows (200
bracket tokens, counted as CPython counts them), has a tree deeper than 200,
asks the filesystem about a path with a NUL, uses a glob bracket expression,
or is another case that `tree.rs` or `scan.rs` names. Any fault in the
configuration, the run or the reply raises an error that names
`TESSERA_SRCDEPS_RS`; only a valid decline falls back to Python. The census
tests compare the port with the reference on every tracked Python file, for
the results and for the order of calls and bindings.
`tests/test_source_dependencies.py` compares them on adversarial fixtures.
Bazel does not build the crate, so these tests skip there. A Flux job builds
the binary, sets both variables to it and runs them; the runner scripts are
fleet tooling and stay out of the repository. The measurement record
`docs/measurements/2026-12-02-tessera-srcdeps-rs-benchmark.md` names the
scripts and the receipts of each run.
`tools/bazel/evidence.py` calls the Python functions directly and does not use
the port.
**An opt-in Rust engine computes the same evidence (#2254).** The crate
`rust/crates/tessera-graph-rs` ports `evidence.py`, the parts of
`source_dependencies` that the evidence reads, `graph.py`, the Tarjan check,
`build_files.generate` with the shard cap of `shard_count.component_limit`,
and `graph_impact_tessera.measure_tree`. The crate is
standalone: it has its own empty `[workspace]` and its own `Cargo.lock`. It
parses with Ruff and rebuilds the tree that CPython 3.14's `ast` builds, with
the same node kinds, the same walk order and the same joined string parts. It
refuses a file that spells a lone-surrogate string escape such as `"\ud800"`:
CPython keeps that surrogate, and a Rust string cannot hold it. The
Python code stays the default and the oracle. Set `TESSERA_GRAPH_RS` to the
absolute path of the release binary and `TESSERA_GRAPH_RS_SHA256` to its
digest to select Rust. `tools/bazel/graph_rs.py` checks this configuration
before it lists any file, with the loader of the `TESSERA_SRCDEPS_RS` bridge
(`source_dependencies.pinned_binary`): an absolute, normalized path whose
every component opens without following a link, a regular file that the caller
may execute, and bytes that hash to the pin. Those bytes run from a sealed
`memfd`. A nonzero exit, a reply that is not strict UTF-8 JSON, and an answer
outside the schema, nested fields included, raise `GraphRsError`; nothing
falls back to Python. Python still lists
the files and writes or checks the BUILD files, and `core.check` still decides.
`tests/test_graph_rs.py` compares the two engines byte for byte on this tree
and on syntax edge cases. The CI gate does not select Rust, so no gate fails
when one of the ported Python files changes: port each such change to the
crate, and run that test with Rust selected. See the [parity and
benchmark report](measurements/2026-12-03-tessera-graph-rs-benchmark.md).
A delegated runner-fix task records
its targeted regression evidence while the coordinator owns the final full
dual-population integration run.

## 2. The pipeline

An allocator proposes one rung per Linear. The converter translates that
assignment into the exporter's `--plan-json`, refusing what one checkpoint
cannot serve (non-Tessera quantised choices, fused groups split across two
families) and stamping coverage and accounting into `<plan>.provenance.json`.
The exporter encodes what the plan names and the manifest states what is on
disk; the census checks every module serves on its declared family.
Construction and route censuses share one runtime-mapper adapter: the current
`get_rename_mapper` name-only view takes precedence over the earlier
`get_unstacked_mapper`; a directly exposed mapper is replayed as-is. An
existing wrapper method that fails is not silently ignored.

The shared producer fusion rule names LFM dense `feed_forward.w1/w3` as the
constructed `feed_forward.w13`, for both quantized targets and explicit BF16
passthroughs. Routed `feed_forward.experts.N.w1/w3` remain projection leaves
owned by the MoE stack; no dense alias applies to them. This naming comes from
the pinned LFM construction receipt, not a fallback in the serving plugin.
`tessera.metadata.fused_module` is the one statement of that roster --
q/k/v, every non-routed gate/up including `mlp.shared_experts`, and `w13` --
and the converter's `fused_key` delegates to it rather than restating two of
its rows (tessera#211), so the plan-time fused check and the export-time one
read one rule.

One A-side value binds the same roster. A W4A4 module's
`trellis_input_global_scale` is the **minimum** of its members' donated
`input_global_scale`s (`tessera.fused.shared_input_global_scale`, the join's
one home): the route hands the value unmodified to vLLM's native quantiser,
which stores each group-16 block scale as `e4m3(block_amax/6 x scale)` clamped
at 448, so the value is capacity/amax -- inverse in the activation range --
and the min member scale is the largest calibrated amax, the range the fused
GEMM's one input tensor actually spans. A max-join picks the smallest
calibrated range and silently clips every wider member's peak activations;
the exporter took the max until RobTand/prismaquant#196 flagged the
divergence against PrismaQuant's `unify_fused_sibling_input_global_scales`
(min-scale = max-amax, the same join *direction* at calibration time;
PrismaQuant's join applies no divergence bound of its own). The stock twin
carries the joined value on every member for the same reason: vLLM reduces
whatever the members carry into one scale per fused module -- warning, not
refusing, when they differ -- and the twin exists to execute the A side this
export serves. The join accepts only members that agree to within one bf16
ULP (`fused.FUSED_INPUT_SCALE_ULP` = `torch.finfo(torch.bfloat16).eps` =
2^-7). That bound is **declared policy, not a derivation** (#283): what it
rests on is that the route casts every A tensor to bf16 before the
quantiser sees it, so two spellings of ONE calibrated amax agree to within a
step of that lattice (a single rounding moves an F32 value by at most half
a step; one full step is the line drawn one doubling outside anything one
measurement produces). It describes no calibrator: PrismaQuant captures the
shared input once and writes one value on every member, so its donors
arrive with spread 0 and never meet the gate; members captured from
different sample subsets have a spread bounded by nothing, and that is the
donor the gate exists to refuse. Tessera is stricter here than PrismaQuant's
join by choice -- it serves one measured distribution or none. A spread
beyond the bound is two calibrations (mixed draws, mixed policies, or a
group never calibrated jointly) and is refused where the bytes are decided
rather than joined into a distribution nobody measured; the fix is a joint
recalibration (one amax over the members' shared input, which is what both
repos' calibrators already emit), not a wider bound. Changing the policy
means changing the constant and this paragraph in one commit.

**Every exporter that writes a fused A-side scale calls that one helper.**
`experiments/export_stock_compressed.py`, the sanctioned standalone CLI for the
stock compressed-tensors arms, copied each donor member's `input_global_scale`
through unchanged and joined the *weight* globals only, so a donor whose
siblings differ at all -- inside the accepted bound -- served an activation
quantizer chosen by vLLM's `.max()` reduction instead of by the rule above
(tessera#305: donor `[4.0, 4.015625, 4.0]` was written through verbatim, and
the runtime's max picked 4.015625 where the helper answers 4.0). It now
resolves one value per fused group through `shared_input_global_scale` and
writes that value on every member, so `priced == written == served` holds for
the A side of this arm as it already did for the serving exporter's twin. The
join is resolved from the **planned** fused roster before the output directory
is created, which is what makes it correct for siblings that straddle source
shards: an earlier output shard can no longer publish an unjoined member
before a later shard delivers the rest of the group (#212's completion
schedule is unchanged), and a donor beyond the declared bound is refused
beside the other pre-encode refusals rather than at the shard boundary that
completes the group. An unfused NVFP4 Linear is its own vLLM Linear with its
own input tensor and keeps its own donor value. The per-unit
`input_global_scale` in `tessera_stock_manifest.json` records what was
actually written, so the join is read off the receipt rather than inferred
from the donor.

The assignment translator accepts Tessera shorthand and dictionary entries through
one full-match rung reader (#363). It uses the exporter's body, router and expert
classification, including nested language-model prefixes. Its provenance continues
to account for each logical expert unit at its exact allocated rung, while the
export plan names the runtime's whole expert stack. A stack must be entirely BF16
or entirely one exact Tessera grid/rung; partial selections and differing rungs
are refused before output. BF16 routers are recorded as immutable passthroughs
and omitted from exporter overrides; a quantized router assignment is refused.

When the allocation carries `tessera_expert_projection`, the translator verifies
its checkpoint identity, request, producer answer and logical-unit binding against
the producer's current `project_expert_plan` before using it. Packed source slicing
and logical geometry therefore remain producer-owned. Unpacked stacks can use the
exporter's direct membership classification; an unallocated packed stack is an
explicit BF16 stack. Selected stacks re-enter the ordinary exporter planner before
the plan is written. With no selected expert stacks or carried projection, the
translator needs only tensor headers; it does not require `config.json` for a
dense allocation or its selection warning. Uniform-control output uses the same stack handoff; routed stacks (which cannot
preserve an explicit per-stack allocation under role broadcast) and selections
outside decoder layers (such as vision units or `lm_head`) refuse
`broadcast-by-role` and direct the caller to `--cover as-allocated`.

The direct exporter and stock-twin writer apply the same read-permission policy
as serving-part assembly (#366): each newly written safetensors shard gains
owner/group/other read bits, with no new write or execute bits. A temporary file
beside the destination receives the complete payload and final permissions before
an atomic rename publishes it. A failed write or permission finalization leaves
any previous shard intact and removes the temporary file. This policy touches
only the new output shard; source checkpoints and historical artifacts retain
their original bytes and modes.

### 2.1 Whole-layer export parts have one checked assembly

`tessera.export_serving --partition INDEX/COUNT` gives a complete decoder
layer to `layer % COUNT`; non-body tensors belong to index zero. Every worker
validates the same full plan before selecting its work, so a fused module and
an expert stack cannot be divided between workers. Each worker reads and writes
only its owned source tensors. A part has `tessera_part_config.json`, never a
loadable `config.json`; it is not a checkpoint until assembly.

`merge_tessera_parts.py` recognizes these serving parts separately from the
older shard-split wire exports. Before creating its output it requires every
partition exactly once, exact source-tensor ownership and coverage, identical
source/config/tokenizer hashes, encoder source and behavior fixture hashes, full plan/options and
dispatch-pinned runtime digest, and an index matching the hashed output files.
Partition validation and assembly require a nonempty `roles` list for each
dense module and routed expert stack before they accept its wire outputs.
Assembly copies the containers unchanged under unique shard names, unions the schemes
and ignores, derives totals from the combined module records, and writes the
final `config.json` last. Each assembled weight shard gains owner/group/other
read bits so a root-squashed serving container can read it; no write or execute
bits are added. Default copy assembly leaves the private source-part modes and
all payload bytes unchanged. The runtime digest here names what the dispatch was
asked to run; PrismaBuild's campaign receipt supplies the execution evidence.

Part validation checks the owned entries in the sealed `identity.options.plan`
against the emitted roles and config groups. It also compares any published
`plan` with the sealed plan by JSON type and value. Assembly checks the full
plan against the complete source inventory. Planned expert-stack names must
match the manifest and config stack names. Each stack must cover every expert
and every source projection. Implicit dense defaults have no complete plan
roster. `ts5_sidecar_check.py` repeats the same
validator before serving, using the merged `export_identity.options.plan` or
an explicit `--plan-json` that must agree with it; its routed-MoE summary must
name the same population too. Existing version-one parts remain readable and
their containers do not change.

The direct (non-partitioned) export runs the same validator against its own
emitted roles and declared schemes before it writes `config.json`, and every
path that used to demote an explicit quantized target to BF16 passthrough in
silence now refuses before the first encode, naming the tensor and the field:
a shape the grid cannot cut, a `--layers` smoke bound that excludes a planned
tensor, a fused group whose explicitly planned members cannot share one
scheme, and `--passthrough-unrouted` reaching a module the plan names.
Implicit `--grid`/`--q256` defaults keep their deliberate passthrough
fallbacks, and an explicit `PASSTHROUGH`/`BF16` entry is still a passthrough
(tessera#211).

`--plan-json` names a mutable file and an export is long, so the exporter
reads it exactly once, into one `PlanSnapshot`, and never consults the path
again: planning, a partition's sealed `identity.options.plan`, the
pre-publication validator and the manifest's `plan` block all read that one
snapshot, and its sha256 over the exact bytes read is printed with the plan.
A planner that regenerates or atomically replaces its output part-way through
an export is therefore neither adopted nor able to fail the run half-written
-- the plan that drove the encode is the plan that is published. Reading the
path four times let a tensor written as an E4M3 q1024 wire be published as
`PASSTHROUGH`, and the validator accepted that because it reread the
replacement too (tessera#301). The snapshot is also shape-checked at argument
time, before the first encode, to the same entry grammar the validator
applies. An explicit `PASSTHROUGH`/`BF16` entry is now a NEGATIVE obligation
that gate enforces in both callers: a quantized emitted role, or a `routed_moe`
module, under such an entry is refused by tensor name. That closes the last
direction in which a published plan and the roles beside it could disagree.

### 2.2 The older shard-split wire exports: the capture seal is a snapshot

`export_checkpoint_streaming` parts (`tessera_config.json` plus an index over
the part's own shards) are assembled by the legacy branch of
`merge_tessera_parts.py`, whose `check_configs` guard compares every encoding
field the exporter declares and, for an activation-aware part, the capture's
identity: the three `HESSIAN_IDENTITY` token fields, the model and sequence
layout by name, and `activation_aware.hessian.capture_sha256` (tessera#214) --
`ActivationSource`'s digest of the identity fields, the `CAPTURE_CONTEXT`
provenance and the per-unit H content through `tensor_digest.tensor_identity`.

That seal is memoised (the cache intake asks for `config_block` per unit),
but the source owns neither the mapping nor the tensors: both are the
caller's, and `for_unit` reads them live. So the seal is a **snapshot proved
at consumption**, not a cached claim (tessera#302). It is taken on the first
read by either path -- `capture_sha256` or `for_unit`, whichever comes first
-- and kept with the identity fields it covered and one content digest per
unit. Every H `for_unit` hands the encoder is then digested (that unit only,
the same `tensor_identity` construction the cache intake pays for it) and
refused by name when it is not the H the seal covered -- an in-place edit, or
an entry swapped in the mapping. A disk-backed reference unit asked for again
at another plane is served from the one read that `for_unit` holds, which was
verified when it was read (the 2026-12-05 re-stamp under "Routed
expert-class storage and execution").
The digest may be one the seal already took:
a plain mapping keeps, per unit, the digest it computed while sealing beside
the tensor's signature and an exact fingerprint of its bytes, and a unit whose
bytes fingerprint the same at consumption is served without a second stage
and hash (`tests/test_seal_prefetch.py`; `TESSERA_SEAL_PREFETCH=0` keeps the
inline digest). The publication path re-checks only what is cheap: the
identity fields and the unit roster; a `seqlen` edited after the seal, or a
unit added or dropped, refuses `config_block` rather than stamping a seal
beside fields it does not describe. The capture is never re-digested whole,
and an unchanged source keeps its memo. The digest's construction is
unchanged from the #214 exporter, so parts already on disk still merge with a
re-export from the same capture. What the seal certifies is exactly the H
each unit's bytes were encoded against; a source whose capture changed is
rebuilt, never reused.

**The assembly is proved, not assumed** (tessera#300). The encoding guard
above says two parts were cut the same way; it cannot say they were cut from
the same checkpoint or to the same plan, and the merge used to take both from
filenames: the set of source shard names against `--source`'s index, and the
union of whatever `plan` dicts the parts carried. A part cut from another
checkpoint with the same filenames merged, and a plan entry no part had
implemented was published over a raw bf16 tensor. The legacy parts now carry
the contract `tessera.serving_parts` already holds a serving part to:

* **Source.** `export_checkpoint_streaming` stamps `tessera_config.json`
  `source` with `checkpoint_identity.source_part_identity` of what it read -- the
  `source_identity` fields (`config_sha256`, `auxiliary_sha256`, the whole
  `tensors` inventory as the shard headers reproduce it, and `files`) with
  `files` hashed for the shards this run read, under
  `schema: tessera.source-part.v1`. The stamp is taken before the first
  encode and costs one pass over the part's own input; an index that names a
  tensor no shard holds, a filter over absent shards, or a plan naming a
  tensor no shard of the source holds is refused there. The in-memory
  `export_checkpoint` reads no checkpoint and writes `source: null`.
  `source` is a `tessera_config.json` receipt field and not on the artifact
  wire: no blob, manifest or `runtime_contract.json` shape moves.
* **The merge proves it.** `merge_tessera_parts.check_assembly` takes the
  same identity of `--source` once (the whole-source pass
  `merge_serving_parts` already pays) and holds every part's stamp to it,
  shard by shard, by content; the union of the parts' shards must be the
  source's shard list. A part with no stamp, or `source: null`, is refused by
  name -- "unsealed", re-export with a current exporter -- rather than merged
  on the strength of its filenames; there is no unverified path.
* **One plan, fulfilled.** Every part stamps the whole plan it was cut to and
  the parts must agree on it (two plans are two exports). For each part, the
  tensors it owns -- the inventory restricted to its shards -- must appear in
  its index and in its actual shard headers exactly as the plan says: blob
  present and raw name absent for a planned tensor, raw for the rest, each in
  the shard it came from; `rungs_q256` must be the slice's rungs. Every
  planned blob is then parsed (`tessera.container.parse`, the reader's own
  fail-closed acceptance) and its manifest must name that tensor
  (`unit_id`), that rung (`root_q256`, per code: the plan's per-position rung
  times the grid arity) and the source tensor's geometry. All of it before a
  byte is copied or a config written; the merged config's `source` is the
  whole-source identity the parts were proved against.

**A completed output is immutable, and its bytes are sealed** (tessera#337).
Everything above proves what went *in*, or is name-, header- and
manifest-shaped. None of it bound the bytes on disk to the export that sealed
them, and `export_checkpoint_streaming` reused a completed output directory:
it wrote each shard over its old file and replaced the index and config only
after the last one succeeded. A retry that failed part way therefore left NEW
shards beside the OLD index, config and `source` seal — which still verified,
because it describes the input — and valid replacement blobs for the same
named unit at the same rung and shape passed every check the merge had. The
merge accepted that mixture and republished it under the original checkpoint's
identity: measured on CPU with real E2M1x2 q896 encodes, a two-shard export
whose retry failed on its second unit exited 0 and decoded to
`[9.0, 1.03125]` against the `[1.03125, 1.03125]` its own published config
prices. Two things close it, and the second is why the first is not enough:

* **Immutability, at the exporter.** An `out_dir` that already holds a
  `tessera_config.json` is refused by name (`FileExistsError`) before the
  source is read, a unit encoded or a byte replaced, so the previous complete
  artifact survives a retry untouched and a retry names a fresh destination.
  A directory holding no config was never a complete artifact — an earlier run
  died before sealing it — and is still written into: that run either
  completes it or leaves it unsealed, which the merge and reader already
  refuse. The in-memory `export_checkpoint` has no such window (it replaces
  its one file whole or not at all) and is unchanged.
* **The output seal, at the merge.** Every part's `tessera_config.json`
  carries `output`: `checkpoint_identity.output_part_identity` — one sha256 per
  shard *this run wrote*, under `schema: tessera.output-part.v1`, taken as
  each shard is finished rather than in a second pass, so it seals what the
  run wrote and not what is on disk when the config lands.
  `check_assembly` hashes the part's shards and holds them to that stamp,
  after the source proof and **before** it opens a blob — the bytes are proved
  to be the sealed bytes before anything interprets them. A part with no
  `output` block is refused like an unsealed one, because `source` cannot
  vouch for the output and a receipt that does not exist proves nothing. This
  is the mechanism `merge_serving_parts` already had
  (`export_partition.output_sha256`, verified before a byte is copied), which
  is why the modern serving-part path was never exposed: it also refuses a
  destination that exists at all. `output` is a `tessera_config.json` receipt
  field and not on the artifact wire, and it is `CONFIG_PER_PART_FIELDS`, so
  `check_configs` neither compares it across parts (two honest parts stamp
  different digests) nor mistakes it for a driver's key. The merged
  checkpoint's `output` is the union of the parts' verified seals, over files
  copied unchanged.
* **The merge's own publication, same rule.** `--out` may already hold a
  complete checkpoint — a re-run of the merge, or one of the parts, which the
  self-copy skip in `main` exists for — and shards land there one at a time
  with the index and config written only after the last one. A transfer that
  died part way would leave new bytes under the old checkpoint's seal: the
  same mixture, published rather than merged. The seal cannot be preserved
  (the shards are being replaced in place), so `tessera_config.json` and the
  index are removed *before* the first transfer and an unfinished merge leaves
  an **unsealed** directory, which the reader and this merge's own `load`
  refuse by name. Reusing a merge destination installs the current verified
  source's auxiliary files and removes obsolete JSON, text, Jinja and model
  auxiliaries. Each installed auxiliary is hashed against the source receipt;
  the index and completion config are published only after all auxiliary
  transfers succeed, so a failed tokenizer/config copy cannot seal partial
  replacement (#351). Weight and auxiliary transfers use private sibling
  staging and replace destination entries, so an existing symlink or hardlink
  cannot redirect a write into a verified input. Staged and installed bytes
  must match the verified digests before publication (#352). Copy and move
  modes retain self-assembly into a part directory; an output directory that
  aliases the BF16 source is refused before any mutation. A failed move
  installation restores its staged shard to the input path; if restoration
  also fails, the error names the retained staging file for recovery.

**What an operator does differently:** re-exporting into a checkpoint directory
that already exists now refuses. Export to a fresh directory and swap, or
delete the old one first. And parts exported before this stamp — including any
cut between tessera#300 and tessera#337 — are refused by the legacy merge until
re-exported; nothing about them is known to be wrong, but nothing can say which
bytes survived in their output directories, which is the whole finding. The
151 GiB GLM export predates tessera#300 and was already refused as unsealed, so
this adds no cost there.

### 2.3 Priced inputs remain bound across the process handoff

`tessera.export_serving --priced-inputs BUILD --priced-inputs-sha256 SHA`
accepts the preflight's build anchor and the SHA-256 returned directly with
its publication. Both flags are required together. `PricedInputsSnapshot`
reads the bytes once, checks their digest against the argument, and reads the
closed `priced_inputs` block: schema `tessera.priced_export_inputs.v1`,
`hessian_capture_sha256` (a capture seal or explicit null), and
`input_global_scales` (the exact selected F32 scalar values, keyed by
`<module>.input_global_scale`). Other build-envelope fields remain the
caller's provenance. A missing/malformed block refuses.

The gate compares that expected seal to the actual loaded `ActivationSource`
and the expected values to the scalar map copied from the actual safetensors
read, before output directories or shards are created. Each scalar must have
one element. It reuses the existing capture seal, so every dense or cached
expert H consumption remains checked by its owner. The capture file and scale
file can be republished at the same paths: replacement before intake refuses
if it changes a priced input; replacement after intake cannot change the
owned tensors and float values used by the encode. The build expectation is
also protected against replacement by its argument digest. Standalone exports
without an external allocation binding retain their existing behavior.

### 2.4 Native dense receipts bind one actual operator, not an engine

`experiments/bench_native_operator.py` prepares one dense resident/eager TP1
or explicitly partitioned TP2 operator through the existing create/load/process lifecycle from the retained
original unit wire. Preparation verifies actual source values and the wire's
bytes-only decode against the supplied PrismaQuant PWC render. It emits
untimed native tensor, scheme, runtime image, binary and arithmetic identities
for a separately frozen panel. Both prefill and decode must match the panel's
input, activation QDQ, output and observed serving route before any CUDA-event
timings. Panel tolerances are explicit. Tensor and execution-state drift
around the numerical gate, timing and resource invocation refuses the receipt.
The standalone CLI initializes vLLM's actual context and loads weights
under `no_grad`, preserving the loader's tensor version-counter seals. CUDA
UUIDs join Torch to the driver's observed UUID; native binary identities retain
canonical paths as well as hashes, including distinct same-basename libraries.

TP1's execution/request contract is unchanged. TP2 adds explicit
`execution.tensor_parallel_cut_axis="output"|"input"` and the routed driver's
`distributed` block (`world_size`, `rank`, TCP `init_method`, `timeout_seconds`).
Both ranks retain the same whole wire/scheme; existing loader sharding receives
half N for column parallel or half K for row parallel. Panel shapes, source
and rendered identities, inputs and QDQ are rank-local. Row-parallel reference
outputs are the reduced whole output; column-parallel outputs are local halves.
Every warmup, numerical, resource, timing and profiler invocation uses the same
complete apply: the native dense method followed by exactly one
`vllm.distributed.tensor_model_parallel_all_reduce` for row parallel, none for
column parallel. This is the routed `_maybe_reduce_final_output` boundary, not
a claim to execute that MoE callsite. Row outputs must agree across ranks, and
both ranks must pass numerics before either enters timing. Resource receipts
reuse the routed `resources.self`/`peers` identities. Rank 0 (sparklina in the
PACT two-Spark plan) supplies the dense table row and its actually observed
GPU UUID; rank 1 retains its own UUID and auxiliary receipt, never a relabelled
rank-0 identity. No launcher or format/rate allowlist is added. This CPU-tested
path still owes both-device profiling/telemetry and real per-rung receipts.

The optional fresh-process CUPTI collector in
`experiments/native_operator_resources.py` observes allocations before CUDA
initialization and records supported allocation/free APIs, device/context,
bytes, intervals, successful activity configuration and every dropped-record
query. A warmed stable Torch allocator permits a conservative scratch bound:
Torch's incremental live-allocation peak plus the external native allocation
peak, including temporary allocations freed before return. These independent
peaks include output storage; they are a bound, not a simultaneous exact peak.
Resident buffers are counted by unique GPU storage. Missing or dropped
records, changed allocator reservations, unknown ownership and unsupported
async, pooled, managed or imported allocation domains remain incomplete.
Preexisting CUDA module/static allocations retain their raw context IDs in a
separate startup ledger; they do not become operator scratch or a complete
fixed-resource price. Decision CUDA-event samples run after the allocation
collector stops. `--profile` replays the frozen panel in a separate process
with Torch's CPU/CUDA profiler and returns a distinct profiling schema, so
profiling and allocation collection never compete for CUPTI ownership.

`complete_operator_bound` never establishes full-model fixed allocations,
allocator slack, KV cache, CUDA graph pools, routed-expert execution or served
quality. Those require their own engine receipts before a PrismaQuant runtime
price or release admission. `experiments/qualify_native_operator.py` is a
synthetic BF16 instrumentation fixture and cannot stand in for a real PWC row.

`experiments/full_engine_resources.py` provides a separate worker-side raw
capture surface, `FullEngineResourceRecorder`, reusing that CUPTI collector.
It pairs synchronized Torch allocator snapshots/history with named storage
owners and unit invocation boundaries. Its constructor requires an explicit
`max_checkpoints` budget covering planned boundaries and terminal capture;
closing checkpoints remain reserved. Per-attempt host elapsed time and
encoded history-prefix size disclose the observer's resource-pass cost, with no
GPU timing interpretation. Torch's returned Python snapshot is retained directly.
`experiments/full_engine_snapshot_codec.py` interns exact repeated frame arrays,
reuses canonical row chunks for unchanged history rows, and streams the same
expanded JSON bytes through SHA-256. Changed rows and timestamp revisions keep
their original exact prefix checks. Logical prefix size, encoded/reused row
counts, shallow cache storage and process RSS/high-water observations distinguish
logical bytes from physical observer overhead; PB aggregate peak is separate.
Capture v2 writes a hash-bound frame dictionary and explicit frame references.
The parser verifies and expands it to the exact legacy v1 JSON values; legacy
v1 captures remain readable. The ledger's `capture_sha256` remains the expanded
v1 canonical digest, while `artifacts.capture.json.sha256` binds the actual
compact file bytes. Finalization size, encoding/write time and parser time are
retained separately. The former full-snapshot JSON round trip is absent;
its historical size field is `null` in new captures.
The CPU parser deduplicates aliases,
replays address generations through completed frees, and preserves outputs
whose lifetime crosses a unit boundary. Raw history/checkpoint, segment and
CUPTI evidence must reconcile; unknown owners, external/static allocations,
missing records and potentially truncated history stay incomplete. Capture
failures and exact raw-file hashes remain in the receipt.

`--qualify-first-native-prefix` is a separate resource-observer qualification:
it retains startup and the first complete native invocation, closes collection,
and lets the remaining stock request execute unobserved. Its workload identity
and scope explicitly declare the prefix; capture errors retain the missing
full-unit invocations and its incomplete status. It cannot substitute for a
full capture. Ordinary full-mode identities and checkpoint budgets are unchanged.
Adjacent snapshots retain exact revisions to earlier history fields. The
parser reconstructs each original prefix byte-for-byte from recorded
`time_us` revisions and recognizes Torch's marker appended after snapshot
return; changes to ownership, streams, pools or stacks still refuse. It does
not use revised timestamps for timing. Requested allocation/storage bytes
remain distinct from rounded allocator block sizes observed at checkpoints;
the replayed live peak is explicitly requested bytes, excluding rounding.
This does not qualify the Torch/CUPTI ownership or timing join.

`experiments/capture_full_engine_resources.py` adds an opt-in, intrusive
source-BF16 or hash-bound original-wire reference observation pass using the stock runtime's supported `worker_cls`
configuration. Its early Python process bootstrap starts CUPTI before Torch
and records allocator history before CUDA initialization; each spawned process
owns its collector, and fork-inherited or late worker captures refuse. vLLM
initializes CUDA before constructing the worker class, so the worker identity
binds at the constructor against the recorded pre-CUDA history: the claim
verifies the collector that recorded that initialization is still live, while
a snapshot before the binding or CUDA activity the recorded history cannot
cover still refuses. The
worker subclass calls the stock device, model-load, KV-allocation, execution
and sampling methods, adding synchronized checkpoints and bounded forward
hooks for explicitly selected canonical units. `--all-units` resolves every
canonical dense unit and routed-expert group to its actual quantization
method `apply` boundary. The expert boundary excludes routing; monolithic or
ambiguous methods refuse. Shared method instances dispatch by actual layer
identity, and patches are restored after observation. Dynamic input and output
tensor references preserve backings crossing each boundary. For original-wire
references, native parameters and buffers, including scale storage, are candidate
owners; tensors also registered outside canonical native modules remain fixed.
Every Tessera route declares its unregistered prepared inputs through
`tessera.serving.residency`. FP8/BF16 dense routes use
`PreparedDenseNativeModule`. The NVFP4 dense route holds
`DenseE2M1Role` objects; its routed route holds `FusedRoutedE2M1MoE`.
Each object exposes `named_tensors()`, and the quant method yields those
references through `resident_tensors(layer)`. The census uses only this
declaration. It assigns each backing allocation to the canonical native
module and charges shared storage once. This observer adds no model buffers,
device movement, or tensor copy.
The native operator receipt uses the same route interface.
It hashes resident tensor contents before and after each measurement.

Re-stamped 2026-10-10 for issue #1182 and the measurement acceptance gate.
`bench_native_operator.accept_measurement` accepts a timing-admissible receipt only
with every phase measured, every tensor digest present, and every transfer byte
count tracked. The bench runs this gate before it publishes a timing-admissible
receipt. Each gap refuses by name.

Storage alias conflicts retain the existing refusal. An object a route does
not declare (the research per-expert `PackedWindowUnits`) is not walked, so its
bytes stay uncharged in the report rather than attributed by guess. Dense export
footprints now derive native packed storage from each role's verified rates,
window width and runtime tile geometry: padded packed words, family tables,
row scales, rate-run records, initial states and column permutations, plus the
route's concatenated row-scale buffer. Native layout is required; the expanded
FP8/BF16 tile formula is available only for an explicitly named `torch_window`
reference decoder. Native A4 similarly prices its actual span-2 select (including
column-history and trailing padding), label and point planes, packed LUT scale
nibbles, role lookup tables and epilogues, plus the module A-side scale and
existing per-trellis shared cache charge. This does not resolve the multi-unit
shared-trellis attribution question (#567). No tensor is decoded or encoded
merely to price its storage.
These
observations repair missing native ownership, not assignment-independent charge
admission: unclassified allocations still require the existing cross-assignment
evidence.
Conflicting storage aliases still refuse rather than receiving a chosen label. The invocation budget is armed
by an explicit RPC after engine initialization,
so stock startup warmup cannot consume the requested workload's observations.
Raw scheduler token counts and new/cached request state identify those steps.
Model parameters, buffers and the runner's shared attention/recurrent KV
tensor views supply raw storage owners. Source-BF16 candidate ownership applies
to canonical weight tensors, while
router state remains fixed even when registered again beneath the expert
module. Historical conflicting category labels remain unknown in the raw
ledger, with each supplied owner label retained and no admission.
Bounded traversal of explicitly selected runner state and already initialized
workspace/cache managers retains tensor aliases, including host/UVA views and
retired FlashInfer cache buffers, plus the existing `vllm.v1.utils.CpuGpuBuffer`
references used by Mamba alignment state. It does not call properties or create buffers.
These references are shared owners whose candidate/workload dependence remains
unresolved. CUPTI exit callbacks retain actual host/device pointer arguments,
allocation extents and explicit null frees. Successful callbacks must join their
API and reciprocal memory records. The shared capture validator requires the
exact successful setup/teardown operations for the declared argument schema;
unknown schemas and missing, duplicate, failed or additional operations refuse.
Old activity-only captures receive no such
exemptions. CPU and CUDA mappings join one live pinned-host allocation and
count its physical backing once, while unsupported/pageable-host storage remains
unmatched. A pinned extension reads Torch's existing mutex-protected BLAS
workspace maps. An explicit native allocation-site rule may identify shared
storage only through exact observed source and mapped-library bytes, ordered
allocation frames, and a still-live allocation generation matching an active
Torch block. It claims no native getter, historical byte constant, or fixed
assignment-independent charge.
`--reference-proof` verifies the export statement, original-wire member census,
source identity, original blobs, and closed checkpoint file hashes before
selecting the reference model. It binds the loaded checkpoint separately from
the source model and keeps exporter/PB provenance admission explicit and
unimplemented. The launcher binds the canonical source census, selected assignment,
selected engine settings, observer settings, workload, device UUID and installed
runtime manifest, and verifies the stock core before and after the pass.
Worker observations also hash the actual mapped shared objects, including
generated native binaries, and retain any unreadable-path errors. Post-init
runtime observations preserve the native runtime census under `base`, separately
record actual engine execution/configuration and observer library identities,
and freshly recompute Tessera's encoder source hash. A distinct loaded-package
record binds actual module paths, `sys.path`, and every installed package file
to the installer roster after verifying its originally planned evidence digest.
Every loaded Tessera module must have a verifiable file and import-spec origin
resolving to the same installed roster entry and actual file hash; missing or
changed paths, origins and bytes refuse. The raw ledger preserves its
original core-manifest digest and separately records the measured-runtime hash.
An explicit calibration input may supply the canonical int64[512,512] fixture's
first row unchanged as a TokenPrompt; the actual generated-token decode remains
distinct from a native boundary decode proxy.
The received and runner-resolved KV configurations retain all dataclass fields,
concrete spec types, typed dtypes, group page sizes and kernel block sizes.
Explicit capacity-policy values and missing fields are recorded alongside them;
descriptor sizes are never summed into physical storage. Automatic capacity
remains assignment-dependent and cannot supply a fixed planner KV charge.
The standalone `full_engine_kv` helper can inspect an ordinary stock worker
through its supported RPC without constructing the resource observer. It records
actual storage views and deduplicated backings, distinguishes resident recurrent
pages from block-table width, and checks an externally supplied capacity
expectation. The resource worker preserves those observations before refusing
a mismatch. Passing capacity checks is neither served-concurrency validation
nor full-model resource admission.
`--observation-mode kv` makes that read-only inspection an actual pass:
a stock engine, a stock worker and one RPC that attaches nothing and takes no
synchronized snapshot, writing a record whose pass evidence says
`read_only: true`. The intrusive pass writes its own KV record too, with
`read_only: false`, and the report's join binds the two to one run identity and
one configured capacity while never comparing their pointers. `--rank` and
`--world-size` travel in the plan identity, so a per-rank charge binds to the
rank that measured it; `--receipt` supplies the routed-owner receipt whose own
`resources.resident_bytes` the startup sample is checked against.
Observer settings and incomplete raw captures cannot qualify a served model.

Its distinct raw-ledger schema — `tessera.full_engine_raw_resource_ledger.v1`
for a replay without the ownership derivation, `…v2` for one with it
(tessera#548: non-null `owner_views` and one boundary row per
`(unit_id, invocation, kind)`) — never emits a
fixed-resource object or timings: `fixed_resources` and `timings` remain null
there, `admission` is null beside a `pricing_scope` naming the partition report
as the one place admission, fixed resources and timing terms are derived
(`derived.admission`, `derived.fixed_resources`, `derived.timing_terms`,
tessera#399), and `full_model_fixed_resources_complete` remains false even when
the restricted raw ledger reconciles. Neither a whole-engine peak nor supplied operator
medians are converted into fixed costs. Runtime provenance, complete external
and host/UMA ownership, stream/timing attribution, and an explicitly bound
shared attention/recurrent cache-capacity policy require further engine
qualification. No application default or serving gate reads this raw ledger.

`--observation-mode timings --all-units` uses a separate stock worker without
allocation collection. Its runtime record leaves resource-only instrumentation
fields null even when those assets are available in the launch plan.
After one identical warmup, it interleaves profiled control
and partition requests, resets prefix state for every request, and requires the
unchanged 512-token calibration prompt and identical generated tokens. Native
`apply` boundaries record CUDA events on the engine main stream. Every adjacent
fixed gap is measured directly using the same event sequence; no independently
measured operator median or kernel-duration sum is subtracted. Zero-token stock request-cleanup calls retain explicit CPU observation ranges
without consuming a prefill/decode step. Any GPU operation outside those two
measured steps still refuses the partition. A separate
observer stream joins the main completion event and stock asynchronous output
copy event without introducing a wait into the engine streams.

`full_engine_timings` recomputes the recorded partition from the profile: every
canonical unit must execute once in each 512-token prefill and one-token decode,
stream IDs are queried against the actual current CUDA context (including
the default stream), every GPU operation must have a unique launch and step
scope, native operations
must remain on the measured main stream, and only the explicitly joined copy
stream may carry other work. Copy work overlapping native units refuses. The
sum must recompose the whole interval within only binary32 representation
rounding. Raw files survive an incomplete partition and the launcher then fails.
`observed_same_run_partition` describes observed coverage, not profiler health,
observer overhead qualification or a fixed timing price. `timings` and
`admission` stay null in the timing run record. `experiments/
full_engine_timing_observation.py` builds one
`tessera.full_engine_timing_observation.v1` record per timing pass from the
arms, the launcher's host compute-process census and the worker's NVML census
at arm and finish, with seven named checks (`single_worker`, `identical_tokens`,
`arms_complete`, `step_shape`, `stream_coverage`, `gpu_operation_counts_agree`,
`device_exclusivity`) and `partition.established` only when all pass; its terms
are per phase and per sample, observer overhead (partition minus control whole
step) is disclosed per sample and never subtracted, and the partition report's
`timing_partition` domain closes on that record alone (tessera#399).

`experiments/full_engine_resource_partition.py` derives the resource partition
from that raw ledger without relaxing any of its gates. It restates the ledger's
six `qualification_gaps` as six named **domains** — `worker_startup`,
`history_join`, `external_closure`, `provenance_admission`, `cache_capacity`,
`timing_partition` — each carrying `closed`, `open` or `refused` with its own
evidence or its own reason. `refused` means the evidence exists and contradicts
the model; `open` means it was never observed. Both block.

All six domains have an implemented closure check (tessera#399, 2026-09-18) —
`history_join` reads `unattributed_external_records`, `external_closure` reads
`external_native_peak_bytes`, `worker_startup` recomputes its equalities from
`worker_startup_records` or, for a dense artifact, from
`owner_views.dense_startup_check`, `cache_capacity` recomputes them from
`kv_observations`, `provenance_admission` recomputes the
`runtime_provenance_relation`'s named equality checks (identity digests,
configuration, core manifest and file count, image id, plugin installer
evidence, module identity, collector and workspace libraries) and refuses a
relation whose `complete` disagrees with its own checks, and `timing_partition`
closes on exactly one timing observation naming the ledger's served object
(configuration, model, assignment, canonical units, runtime manifest — the
timing pass declares its own workload, whose digest travels with the terms),
`partition.established` and every check passed — and all six go `refused` on
unresolved ledger `issues`. `qualify_domains` takes the ledger and nothing
else, so no caller can close a domain by supplying an artifact nobody reads; a
domain that closed because an argument was truthy would be `qualified: true`
under another name. `worker_startup` needs two independent sides: the replay
refuses a capture whose recorder attached after CUDA initialization, which
proves that half, and the sample itself must have been taken in the engine's
own worker process after `lock_workspace()`, with the ledger's `fixed`-owned
never-freed rows summing to exactly the routed-owner receipt's own
`resources.resident_bytes`. A dense artifact's second side is its own
`tessera_serving_manifest.json`: the ledger's candidate-owned resident rows per
unit must **equal** the manifest's `resident_bytes_resident_mode`, and a
disagreeing unit lists its rows by census owner or site rather than being
absorbed (tessera#557: the manifest prices the tile, the per-row scales, the
NVFP4 A-side scalar and the load-pinned trellis tables, and the mixed3
capture re-derived over those figures closes; per-module pricing of the
shared tables is exact for one NVFP4 unit per trellis). A routed FP8/BF16
stack uses the required native class route. The exporter prices each unit from its verified manifest geometry and rates.
Retained storage consists of words, weight scales, init, selected composed tables, run pairs and block descriptors.
The stack holds each composed table once (tessera#2560). `table_plan.routed_table_plan` is the rule:
a projection whose experts serve one table holds a `[1, 16384]` row, any other holds `[E, 16384]`,
and a projection whose held table equals an earlier one's reads that tensor.
`routed_fused.shared_tables` applies it at load to the bitwise integer views of the composed tables.
The exporter applies it to each unit's `table_sha256`, the digest of the bytes that unit serves
(`unit_codec.served_table_row`: bf16 values, or the E4M3 bytes `native[codes]`).
`resident_pricing.lut_stack_resident_bytes` takes the rule as its `table_plan` argument, so the pricing module stays a leaf.
The kernel loads a `[1, 16384]` table once per CTA, and gate and up that read one tensor hold one shared-memory table.
The E2M1 stack holds its code tables by the same rule: `FusedRoutedE2M1MoE.from_bundles` passes the bundles' `codes_all` through `shared_tables`.
Its unit price (`routed_window_unit_resident_bytes`) no longer includes the 16 KiB code table;
`resident_pricing.held_table_bytes` charges the held code tables once per stack, as it does the LUT tables.
The inverse map costs 4 bytes per expert. Class counters cost 8 bytes per class.
Raw runs, permutations, offsets and grid planes belong to preparation and have no retained native owner.
The TP1 total and `totals.per_rank` use the same accountant on each actual rank cut.
The legacy MTP draft embed/head duplicate remains a separate line item.
CPU allocation controls do not qualify native wire repack, a serving image or GPU arithmetic.
The CPU proof does not remove the conservative fit allowance. `cache_capacity` may
only close on a **read-only** pass's record: the intrusive resource pass marks
its own record timing- and admission-ineligible, and that record serves as the
capacity witness the two passes are compared with instead.

Every composition term names the domains it depends on, and a term whose domains
are not all closed is null and listed in `scope.unavailable_terms`. Nothing is
filled: no whole-engine residual, no independent-median subtraction and no
tolerance becomes a fixed charge. Transient maxima come from a simultaneous
allocation/free sweep over the declared interval — a sum of per-allocation
maxima is not a peak, and neither is a difference of two independent peaks. An
allocation whose observed category is `shared`, `unknown`, absent or plural is
unclassified and named in `unclassified_allocations` unless a declared
ownership rule (`experiments/full_engine_ownership.py` `RULES`: the census,
history order before model load, the allocation site's package — plugin route
module, vLLM, image, observer — and the tessera#548 abstention for shared rows
after load) gives it exactly one owner; the rule and the site travel with the
row in `owner_views`, an `observer` row is charged to nothing, and ownership is
never inferred from a pointer or from what is left over. **One unclassified
allocation nulls every term**, whatever the domains say — such a row has neither
owner nor lifetime, so it could belong to any term. An allocation freed with no
unit interval containing either end is unclassified for that reason: charging it
needs a declared step boundary the capture does not yet emit, and both available
guesses (once per step, or never again) would be fills. That missing input is
recorded in the schema document, and it is why a real capture will derive
nothing until the capture emits it. The scalar scope stays TP1,
one device, resident, eager, GPU allocations only, and one complete assignment
with one row per unit.

`compose_scalar_budget` applies the consumer's conservative composition
`fixed_resident + sum(candidate_resident) + fixed_activation +
max(candidate_activation) + fixed_scratch + max(candidate_scratch) + fixed_KV`,
and returns null while any term is unavailable. That composition can exceed the
measured instantaneous peak because independent maxima need not coincide; that
is disclosed conservatism, not permission to charge one extent twice. The frozen
producer schema is `docs/design/full_engine_resource_report.md`; the consumer
that must independently recompute it is PrismaQuant's, per its
`docs/design/runtime_fixed_resource_admission.md`.
**Every owed observation now has a producer, and the envelope says what still
holds terms null.** `worker_startup_records`, `kv_observations`,
`runtime_provenance_relation`, `timing_captures` and `owner_views` each carry a
record when a pass observed it and an explicit null or empty list with the
refusal's reason when it did not — named rather than absent, so a consumer can
tell "not observed" from "not carried"; `observer_qualification` is still
carried as null. On the 2026-09-18 mixed3 captures `history_join`,
`external_closure`, `provenance_admission`, `cache_capacity` and
`timing_partition` close; the `pending_548` shared rows (358) stay unclassified
by rule and the dense manifest disagreement refuses `worker_startup`, so the
resource terms are null and `derived.timing_terms` is carried — a partially
expressible `derived`. Every id in a domain's `evidence` must name a member
`observations` carries, and assembly refuses otherwise; `derived` does not
restate `partition`'s `domains`.

`derive_partition` takes the ledger and nothing else. It once accepted a
caller-supplied `domains` mapping so the arithmetic was testable, recording
which it used in `partition["domains_source"]`; recording was not enough,
because the object that escaped was the fully populated partition and the only
refusal lived in an assembler that path never reached. The parameter is gone and
`_compose_terms` carries the arithmetic, returning values rather than an
artifact. `domains_source` stays, always `derived`, as the assertion the
consumer reads and refuses any other spelling of.

**A composition below the observed simultaneous live peak raises.** With nothing
unclassified and nothing uncharged, every observed byte sits in some term, so
the composed budget must cover `torch_observed_live_peak_bytes`; below it is an
undercount, not conservatism. **An allocation is charged to the outermost unit
on its scope stack** — the same interval the replay read `unit_invocation` and
`lifetime_scope` from. Unit intervals may nest (only *crossing* is refused), so
charging the innermost put simultaneously live rows in two per-unit buckets that
the composition's `max` then chose between; outermost intervals cannot overlap.
A reader refuses a non-positive or boolean size, and a free ordered before its
own allocation, **before** any arithmetic: that sweep would drive the running
sum negative and return a peak that hides live bytes.

**A classified allocation that no term charges also nulls every term.** The
classifier produces nine `(owner, lifetime)` cells and the composition charges
seven, so a KV backing with a transient lifetime, or a candidate allocation with
no unit, is classified and billed to nothing — a silent undercount. An overcount
wastes headroom; an undercount hands a serving gate a budget smaller than the
engine needs, which on unified memory is an OOM. Such rows are named in
`partition.uncharged_allocations` and counted in `scope.uncharged_allocation_count`.

`assemble_full_engine_resource_report` builds that seven-member envelope,
deriving `identity`, `observations`, `partition` and `derived` from the ledger
and refusing `reference`, `workload` and `execution` by name rather than
defaulting them. Each is also checked against this schema's field set, a member
whose every field is null is refused (a dict of nulls is truthy, so emptiness
was never the test), and a declared execution coordinate other than
`{graph_mode: eager, residency: resident, topology: tp1}` is **refused rather
than projected over** — the partition stamps one composite topology, and a
report whose scope contradicts its own declaration is what that stamp used to
produce. `fixture_provenance` is carried from the capture through the
ledger into `identity`, so an artifact derived from a synthetic fixture cannot
read as a measurement. `derived.admission` is a derived verdict —
`admitted` only when no domain is open or refused and every term is
expressible — and on every real capture to date it is `refused` with its reason
(the tessera#548 rows; the dense manifest disagreement); the report schema is
`tessera.full_engine_resource_report.v2`, which the PrismaQuant consumer pinned
to v1 refuses until its own change teaches it, and no serving gate reads this
partition.

### 2.5 Whole routed receipts preserve the actual expert owner

`experiments/bench_native_moe_operator.py` prepares the complete 32-expert
E4M3 K1 R1024 owner from all 96 original PWC wires. Expert and gate/up/down
role order is explicit. It uses stock vLLM's LFM `FusedMoEFactory`, the actual
captured selection bias, and versioned serving settings, then invokes the
existing resident modular `quant_method.apply` at eager TP1/EP1. The captured
input, top-k IDs and post-normalization routing weights are immutable inputs;
the router itself is outside this operator. Any dtype transport must reproduce
the original captured bytes on exact roundtrip. BF16 routing weights are not
renormalized to satisfy a sum-equals-one assumption.

The selected first-model integration configuration is now
`experiments/configs/lfm25_first_model_fixed_kv_20260907.json`, with explicit
`kv_cache_memory_bytes=412286976`. Its stock-helper capacity projection covers
eight 4096-token requests using 2097 shared pool blocks, including one null
block and hybrid/recurrent padding. Actual resolved specs, layout and unique
physical storage must be asserted in a fresh engine capture before resource
admission. The preceding automatic-capacity configuration and its captures
retain their original identities. The native standalone factory validates and
binds the explicit byte value into `CacheConfig`; it does not allocate KV or
certify capacity. Full-engine stock vLLM bypasses `gpu_memory_utilization` only
for KV sizing when explicit bytes are supplied: the retained 0.35 value still
controls the startup free-memory check. Any configuration change requires new
request/preflight/panel identities rather than reusing old fixed-resource data.

Preparation warms both actual phases before freezing lazy libraries, resolved
backend configuration, expert tensor identities and the existing
`vllm.WorkspaceManager` allocation. The workspace is then locked. Its portable
layout and byte count are bound separately from runtime binaries, and its
process storage pointers must remain stable during measurement. A panel binds
every member's source, render, wire and joint operator identity through the
consumer's existing `RuntimeBinding`; no scalar group cost or summed leaf
latency is produced here. An explicit `probe_scope` retains a first-sequence
integration screen and its parent/subset calibration identities when the joint
probe uses only that subset; native captured tensors keep their own identities.
The optional paired `source_execution` and
`source_execution_qualification_sha256` fields preserve the source model's
module configuration selectors and an independent qualification digest (or
explicit null). They are part of the full panel hash. The native producer
validates their closed grammar; the PrismaQuant consumer owns the source
backend/proof join. Adding them changes no captured routing or tensor bytes.

Both phases must pass the predeclared activation-QDQ and whole-output gates
and observed native route before either phase receives CUDA-event samples.
The producer reuses the dense allocation collector and conservative scratch
analysis, and collects decision timing only after the collector stops.
Layer-resident storage and shared-workspace storage remain separate fields.
Even complete operator scratch evidence leaves full-engine fixed allocations,
KV capacity and cross-operator workspace composition unresolved. Separate
Torch-profiler replay and explicit artifact publication retain evidence; this
research boundary does not promote a runtime cell or qualify a release.

**The owner's own route, rung and cut.** A whole routed owner holds one format,
and that format is the only place its recipe is read. `owner_wire` splits
`TESSERA_<grid>_K<arity>_R<q256>` and resolves the grid through
`scheme.route_for_grid`, so `TESSERA_E2M1x2_K2_R896` (A4,
`TESSERA_NVFP4`/WINDOW/LUT), `TESSERA_E4M3_K1_R1024` (A8, `TESSERA_FP8`/WINDOW/
CHANNEL) and `TESSERA_BF16_K1_R1024` (A16, `TESSERA_BF16`) are the same code
path at their own recipe rather than three branches. The sidecar handed to the
loader is `scheme.validate_tessera_moe_scheme` over that wire, at the MODULE's
geometry: a Tessera checkpoint is tensor-parallel agnostic and every rank loads
the whole container, so `w13` declares `2N` rows and `w2` `N` columns whatever
the serving world is, while the cut is the loader's. `create_weights` is what
refuses a partition width that is not exactly `intermediate_size // tp`.

**One shared source on the host, and no proof tensors inside the timed region.**
A routed owner's source containers are the whole unit per member, and the
harness reads them for two CPU facts only: the wire's sealed
`identity["source"]` and the member's declared geometry.  A request may
therefore name a separate ONE-file `source_path`, read with `safetensors`'s own
reader one member at a time on the CPU, while `tensors_path` carries the
renders, the captured routing bias and the phase tensors on the device; the
legacy monolithic request names only `tensors_path` and is unchanged key for
key, which is the LFM lane.  The wire decode runs on the TARGET the render
lives on, not on whichever device the source happened to be read into.  Once
every member is qualified, the source and render proof tensors are released
(`release_verification_tensors`) before the timed region and the owner's own
bytes are re-checked after the release, so a benchmark pays for the phases, the
bias and the loaded owner rather than for the 13.5 GiB source and 6.75 GiB of
renders it only had to prove.

**A member name is the producer's, and each width belongs to its own claim.**
The harness's grammar spells a member by its ROLE
(`<owner>.<expert>.w1`), while a checkpoint whose source tensors are named by
projection writes `<owner>.<expert>.gate_proj`.  Both name one member, and the
producer's spelling is the one kept: the wire record's own `identity.unit` is
checked against the member's unit at preparation, so a member renamed to the
harness's vocabulary could no longer be verified against the wire it names.
`member_unit_spellings` therefore admits either name and resolves the role
through `MOE_SHARD_PROJECTIONS`, the table the loader already uses, rather than
a second spelling table.  The member's `shape` and its `source_weight` record
are the SOURCE container's -- the module's width at every world, which is what
the wire identity binds -- while its `rendered_weight` record and the panel's
`runtime_binding.member_shapes` are this rank's own cut.
`check_member_geometries` refuses a rank-local source or a module-wide render
before CUDA; at a world of one the two geometries are the same list, so the LFM
TP1 owner's records are unchanged field for field.

The two checks meet in one place: the shared source is read on the host, so the
device requirement is the RENDER's alone (`_require_source_tensor` accepts the
host copy the shared file yields), while `check_member_geometries` still binds
the container to the module's width and the render to this rank's cut.

**The operator receipt names a standalone factory context, not an engine.**
This harness prices ONE routed owner built with the factory under test: it has
no engine scheduler and owns no KV cache, so `fixed_KV`, the engine's own fixed
resident/activation/scratch terms and served capacity cannot be charged from
its receipt.  `resolve_serving_config` stamps the scope
(`standalone_factory_context_not_full_engine`), `operator_context_scope`
refuses a config that relabels it, and the receipt's `resources` block carries
both the scope and that refusal as `engine_scope`.  The stock-engine capture
(`experiments/capture_full_engine_resources.py`, `experiments/full_engine_kv.py`,
`experiments/full_engine_worker.py`) owns those observations; the two are
separate producers and neither's numbers may be composed with the other's.

**One serving document feeds both legs (tessera#657).**  Re-stamped
2026-09-27: `resolve_serving_config` resolves two exact closed
`tessera.first_model_serving_config.v1` shapes.  The legacy operator shape
keeps its own field set and `kernel_config == {"moe_backend": "auto"}`
unchanged; the shared full-engine shape the TP2 observer freezes adds the
engine-selection fields (`attention_backend` CUSTOM, `kv_cache_dtype`
fp8_ds_mla, `language_model_only`, `trust_remote_code`) and, for a two-rank
world, the named topology fields (`nnodes` 2, `node_rank` 0,
`distributed_executor_backend` mp, `master_addr`, `master_port`) -- each
validated and bound to the declared cut, never generically ignored.  The
declared `moe_backend` is executed through the resolved `KernelConfig`, and a
backend the factory cannot construct refuses by name; the harness never
falls back to `auto`.  Scope, world equality, family coverage and exit codes
are unchanged for both shapes.

**The standalone harness selects its owner explicitly.** Its
`owner_needs_selected` rule requires the versioned `research_selected_moe`
block for an FP8 owner above one rank; this is a harness restriction, not a
single-rank limit in the ordinary expert constructor. That constructor reads
the live `moe_parallel_config.tp_size` and `tp_rank`. The request block must
declare this owner's own `expected_tensor_parallel_size`. A family with its
own expert builder keeps it. For `TESSERA_NVFP4` the selected block refuses to
name a target it does not serve, so attaching one to an A4 owner is a refusal
rather than a wider admission. `TESSERA_BF16` is priced on its production
builder since tessera#613 (the compact lane, FP32 row-scale epilogue math):
the served checkpoint carries no block, so the harness refuses one by name
rather than price a different object. The
`test_bf16_production_and_research_owners_are_bit_identical` check compares
uniform owners at TP1 and both TP2 cuts. It does not qualify old operator
prices after this kernel change. A world above one needs an explicit
`distributed` block (world size, rank, a `tcp://` rendezvous, a timeout);
`bind_owner_rank` then reads the live group and refuses a mismatch, an
uninitialized world, or a rank outside it, rather than assuming rank 0. At
`tp_size > 1` the operator additionally requires the runtime's own late
all-reduce (`MoERunner._maybe_reduce_final_output`; the factory is built with
`reduce_results=True` and `verify_native_configuration` refuses a config that
skips it), so the routed output a rank returns is the whole module's, not that
rank's partial sum over the intermediate dimension. Comparing the returned
tensors across ranks is what makes that checkable rather than asserted.

**What is CPU-contract and what is device work.** The resolvers, the sidecar,
the serving document's cut, the distributed declaration, a real two-rank
`bind_owner_rank` on gloo, and the frozen panel's route are all exercised on
CPU (`tests/test_native_moe_tp_owner_runtime.py`). The historical binding driver
is archived at [archive/flux-migration/R-MIXED/_pb_native_moe_tp_owner/binding_arms.py](https://github.com/RobTand/tessera/blob/62c88591a92516002cbcc0e3e81918be2c0b22a9/archive/flux-migration/R-MIXED/_pb_native_moe_tp_owner/binding_arms.py).
The CUDA layer construction, the
native decode, and the measured whole-operator apply are NOT: they need the
pinned sm_121 image and a two-box `tcp://` rendezvous, and they are the GPU
qualification step that follows. A CPU pass here is a statement about what the
harness resolves, never a device result.

**What the receipt carries for a per-rank consumer.** `operator.member_map`
names, per member, the container shape the artifact holds, the rank-local shape
this rank loads, the cut axis, the shard range and the world — read off the
same `_packed_group_shard_plan` the loader cuts with, so the map cannot
describe a cut nobody makes, and `_check_prepared` refuses a rank-local shape
the panel's own `runtime_binding.member_shapes` does not declare.
`runtime.collective` states which reduction this owner REQUIRES
(`tensor_model_parallel_all_reduce` at
`vllm.model_executor.layers.fused_moe.runner.moe_runner:_maybe_reduce_final_output`,
the module the probe wraps with the method it counts) and what the layer's own
config says about skipping it.  That is a requirement, not
evidence: the expert method returns routed output only, so `apply_whole` hands
the partial to the runtime's own `_maybe_reduce_final_output`, and
`observe_output_collective` counts real calls at the name the runner module
imports (`moe_runner.py:15`; the reduction is at `:477`), requiring exactly one
call per priced apply above a world of one and none at a world of one.
The runner is carried BESIDE the layer (`WholeOwner`), never as an attribute of
it: the runner already holds the layer as its `routed_experts` child, so a
parent reference on the child would register a cycle that `.to()`, `.train()`
and `state_dict()` would walk, and `verify_owner_topology` refuses one.
`receipt.latency_scope` is built from that COUNT, never from the config flag,
and names the per-phase counts it saw. `receipt.resources` carries `rank`,
`world_size` and every other rank's
bound (`per_rank_resource_identity`, gathered with `all_gather_object`) before
any timing may be attached, so a world above one cannot publish one process's
allocation as the operator's. No field is a placeholder zero.

## 3. Bytes: priced == served

Every artifact the exporter writes has exactly one legal length: the encoder
declares one terminal per unit, at the depth it used. Since schema minor 7
(2026-09-05, tessera#144) the wire *can* carry a shorter rung on that encode:
the D5 plane order puts COMPLETION behind every plane a decode needs and
ahead of RELEASE only, and COMPLETION is cut by depth level, so a shallower
completion rung is a byte prefix (`docs/schema/prismaquant.tessera.v1.md`
§1h; `tests/test_audit_container_accounting.py` lays one on the exporter's
bytes and reads it back), and the reader reads every plane at the terminal's
count -- a shorter S6b refinement, completion depth or release plane means
what schema §3c item 3 says, every other plane is whole or refused by name
(`unit_codec._refuse_partial_planes`). Whether the exporter writes a ladder is a separate
decision, and on today's recipe table (every default rung at `completion=0`)
there is no rung to shorten: no release note may claim truncatable artifacts,
and nothing has measured that truncation is worth bytes anywhere
(`docs/reports/tessera-terminal-ladder-2026-09-04.md`). Every artifact this
tree writes is minor 7; minors 0–6 read unchanged (`tests/test_ladder_wire.py`
holds the reader to eleven pre-change artifacts under `tests/data/legacy/`),
and the encoder identity moved with the terminal records.

The sidecar's charged bits and the export manifest's `wire_bytes * 8` agree
per unit, checked by `experiments/check_wire_against_plan.py`. A plan that
leaves a body Linear unnamed does not get a passthrough: the exporter falls
back to its `--grid`/`--q256` default, so the converter names every unpriced
Linear `"BF16"` explicitly.

The CPU wire reader reconstructs fields of one through eight bits with
`numpy.packbits` into byte storage, then widens each decoded value once to
`int64`. Wider fields retain the integer shift/reduction path. This bounds
intermediate allocation without changing MSB-first ordering, public result
dtypes, or the existing truncation and dirty-slack refusals.

### 3.1 Which encoder cut the bytes is on the artifact

Three identities travel with a Tessera checkpoint and they answer different
questions. `encoder_profile_id` binds the **arguments** a reader must
reproduce — code, grid, span, body, plane, window width, reach spellings — and
is input-only by decision: it "contains nothing an encode alone can produce".
`CONTAINER_VERSION` versions the **container** around the bytes. Neither can
see an **encoder** change: same arguments, different bytes out. That gap
merged two differently-encoded halves once already (issue #78), and closing it
is issue #101.

Because the profile id is a *digest* of those arguments, two of them — the
convolutional code and the payload grid — have no field of their own, and the
reader recovers them only by recomputing the digest over a closed search
(`trellis.replayable_codes` × `alphabet.SERIALISABLE_GRIDS`). So the roster the
reader searches is what the writer may publish, and since tessera#295 that is
one predicate with one home: `build_unit_artifact` refuses a TCQ body whose
`ConvCode` is outside `trellis.require_replayable_code` — by memory order and
octal generators, at the serialization boundary — instead of writing bytes that
fail closed in whatever process later loads them. `ConvCode(memory=3,
generators=(0o17, 0o15))`, the published memory-3 pair with its taps
transposed, is a legal rate-1/2 code the encoder and `reconstruct_unit` both
serve, and it was writable and unreadable at the same version. Every pair the
reader searches — each memory order's published default and the superseded
memory-3 `(0o5, 0o7)` — still writes and reads back, research encode/decode of
any legal pair is untouched (only *publishing* is gated), a WINDOW body binds
no code and is not checked, and no wire field was added: the eleven legacy
artifacts under `tests/data/legacy/` re-serialise to identical bytes.

The producer and the fixture encoder use the same linear encoding functions
in `linear_encoding`. The identity resolver supplies the stamp when
`unit_codec` builds the manifest. During a fixture build it supplies
`None`. Control pricing reads the same `wire_recipes` table as the encoder.
Hessian captures and cached units share the tensor digest in `tensor_digest`.

The third identity is `tessera.encoder_identity.encoder_fixture_id`, and it is
**derived from behaviour, not declared**: a fixed, tiny fixture set is encoded
at fixed arguments and the result is hashed, so the value moves exactly when
the encoder's output moves and never when a comment or a refactor does. It is
a sibling of the profile id and never an input to it. It rides in the manifest
from schema minor 6 (minor 7 carries the same field) and in
`tessera_config.json`; `merge_tessera_parts.py`
compares the stamped value across parts. `encoder_identity.resumable` states
the rule for whether a cached unit may be reused. The explicit expert-cache
intake below calls it and pays the memoized CPU fixture once; merge guards
continue to compare recorded identities without computing it. The untagged spelling —
the encoder the field was born against — writes no field and no minor, so
every artifact already on disk is byte-identical across the bump. The wire is
`docs/schema/prismaquant.tessera.v1.md` §1g, which also states what the fixture
set is blind to.

Ordinary fixtures inherit `encode_linear`'s effective trellis-weighting default
by omitting the override. The hand-assembled release fixture, which cannot go
through `encode_linear`, reads `export.DEFAULT_TRELLIS_WEIGHTING` at fixture
build time. A future exporter default change therefore reaches the identity
through both paths; this correction changes neither today's fixture bytes nor
the identity, fixture roster, hash domain or compatibility baselines.

The CPU identity still encodes every witness. Issue #364 reduces its cold
startup by computing the CHANNEL spread objective's nearest scalar distance
from the two sorted neighbours, in float64, rather than materializing the
sample-by-alphabet matrix. The objective, candidate spreads, tie behavior and
fixture contributions are unchanged; no persistent identity cache or device
substitution is involved. The measured before/after and exact contribution
comparison are in `docs/measurements/encoder-identity-startup-2026-09-06.md`.

Issue #87 is the first post-identity encoder move: a CHANNEL row raised to the
body's reach now lands that lower bound upward instead of rounding below it by
one fp16 ulp. The behaviour-derived identity moves as a consequence, so a
default artifact written by this encoder carries `encoder_fixture_id` and uses
the already-defined minor-6 envelope (minor 7 since tessera#144, which
carries the same field); minor 6 is the identity-bearing
container, not a new reach-floor field or a wider reach schema. An untagged
artifact names the pre-#87 encoder and `encoder_identity.resumable` refuses it
under the new encoder. Tests that assert an older record minor explicitly ask
`build_unit_artifact` for that born-against spelling, while a byte-for-byte
rebuild inherits the parsed artifact's identity.

Issue #116 adds the exact half-ulp boundary that #87 deliberately left to
issue #115: an unraised E4M3 row whose RMS scale is inside the body's reach in
float arithmetic while its nearest fp16 word is one word below that bound.
Because the identity was already live, adding that witness may not re-label
unchanged arm-A artifacts. Its encoded arm-A contribution therefore has a
measured historical digest and is neutral while it matches; if the encoded
contribution differs, its self-delimiting bytes join the identity hash. The
historical digest is never bumped. This is content identity rather than a
monotonic version: rolling the encoder back to the exact baseline makes the
witness neutral again, and the full identity rolls back only when the other
fixture outputs do too. New shipping structures still add ordinary fixtures
and re-base the identity; baseline-neutral witnesses are only for newly found
blind spots inside a structure the live identity already claimed to cover.

The E2M1x2 identity fixtures cover the research WINDOW L12 recipe at q768 and
the research TCQ recipe at q896. The served q896 witness uses `served_recipe`
to encode the A4 WINDOW L14 wire with LUT16 scales. Its §1g
`compatibility_baseline` records the SHA-256 of its encoded contribution at
`22c6bf7e`. The witness contributes zero bytes at that baseline. A change to
the L14 table alone changes the fixture ID.

The LUT refit's `refit_gauss_seidel` and `refit_coupled_landing`
admission gates share one pass-count-aware active-metric rule. Inner refits
use `refit_metric`; the last uses `refit_metric_trailing`, inheriting the
base when unset. With `scale_refit=1` only the trailing metric is active: an
unused coupled base cannot admit either flag when that trailing metric is
separable. Gauss–Seidel and coupled landing's `True`/`"every"` mode require
at least one active metric that couples blocks; coupled landing's
`"trailing"` mode requires that the trailing metric itself couples. Thus
plain or separable inner refits followed by a coupled trailing refit remain
valid, while a coupled base followed by a separable trailing refit admits
`"every"` but not `"trailing"`. These options remain LUT-only and refuse
no-metric and zero-refit requests. `scale_refit=0` still means one trellis
pass without refitting; the execution schedule and numerical refits are
unchanged by this admission rule.

Issue #360 fixes cancellation in the CHANNEL refit's acceptance guard. The
quadratic loss difference is evaluated as
`(new - old) * (A * (new + old) - 2 * B)`, rather than subtracting two
separately rounded losses. A representable improvement smaller than one ulp
of those losses must still be accepted. The objective, candidate landing,
invalid-correlation hold and optional reach-floor rule are unchanged. Historical
artifacts remain readable; a fresh encode can now take an improving FP16 scale
step that the old guard incorrectly held. A portable 16×256 seed-zero Gaussian
witness adds this previously missed boundary to the behavioral identity; its
old ARM contribution is baseline-neutral, and the corrected contribution moves
the identity so cached units from the prior encoder are refused. The measured
scope is recorded in
`docs/measurements/channel-refit-cancellation-2026-09-06.md`.

### 3.1a A served receipt names the encoder that wrote its artifact

Runtime evidence remains evidence about the bytes actually served. It does
not establish that a later encoder writes those bytes, even with the same
recipe and source. Schema v8 makes this distinction readable in
`evidence.artifact`: null means no encoder-reproduction comparison is
recorded; a record names the historical artifact and full encoder commit,
then the comparison commit, single unit, payload relation, weight-SSE
relation and measurement receipt. The validator checks the closed record
and returns it through `cell_evidence`. The comparison is permanently scoped
to that commit and unit, never implicitly to the latest tag.

The four dense E4M3 cells name
`gbfam/qwen3-0.6b-tessera-e4m3-reach-gridbook`, built at `8070ec6`.
The measurement and reproduction command are in
`docs/measurements/encoder-evidence-scope-2026-09-05.md`. Other cells carry
null because this comparison did not measure their artifacts. Weight SSE
is a screen: it never changes the evidence grade, supplies a served KL, or
proves that historical KL is a bound on a fresh encode. The existing KL
entries retain their historical artifact scope. This is a pre-release
contract correction; no released-schema migration is provided.

### 3.1b The encoder has a batch axis, and it is the same encoder

`encode.encode_units` (tessera#385) encodes `B` same-shape units through one
LDLQ schedule. Each unit keeps its own scale plane, its own LDL feedback
(`residual @ ldl_factor`, at the same shapes, strides and alignment as alone),
its own scale refit and its own `sse`. The per-unit body is a generator that
yields each trellis pass (`_Pass`) and receives that pass's decoded units
back; `_run_pass` runs the `B` passes of a round as one, over tensors stacked
on a leading unit axis (tessera#2472). Each LDLQ block's elementwise
arithmetic, gathers and scatters are one launch for the batch and compute each
unit's elements as the unit's own op would. Two steps stay per unit: the LDL feedback (one `mm` into 512-byte `_pitched`
slabs for contiguous bases, `@` when autocast is active, and `empty_like` slabs
when a base is non-contiguous), and the completion choice above level 0. Where a unit would call `viterbi_window` or `viterbi_columns`
on its `[rows, n]` column slice, the batch makes one `[rows, B*n]` call on the
`B` slices joined along the column axis. Both trellises are per column --
branch metric, min-scan and traceback -- so each unit's columns of the joined
answer are the columns its own call would return, and the blob each unit gets
out is **byte-identical** to the blob `encode_linear` writes for it alone.
`encode_unit` is this driver at `B=1`, so there is one implementation and not
a fast path beside a reference (at `B=1`, `_run_pass` uses zero-copy views
rather than stacking copies). Intermediate scale-refit passes yield
`_Pass(need_planes=False)` so `_run_pass` skips allocating, scattering,
casting, and copying back the full output planes (`anchors`, `body_bits`,
`codes`, and `completion_bits`); mixed-rate ranges still allocate a temporary
`block_codes` tensor to gather codes before decoding, final level-0 passes also
skip `completion_bits` and use `torch.empty` for overwritten planes, and
uniform level-0 TCQ ranges decode directly via a single composed
`s.tcq_anchor_vectors(rate)` gather. When the scale block divides `cols`
(`cols % scale_block == 0`), `_encode_unit_steps` passes compact
`[rows, cols // sr]` block scales (`_Pass.scale_repeat = sr`); `_drive_in_step`
refuses unequal `scale_repeat` across a batch via `_Pass.same_pass_as`
(`GrammarError`), mixed scale or weight dtypes expand per unit with
`repeat_interleave(sr, dim=1)` before stacking (`encode.py:4059-4065`), and
when scale and weight dtypes match, `_run_pass` divides aligned LDLQ slices
(`ldl_block % sr == 0`) by broadcasting a reshaped view of the compact scales
to produce `targets` without pre-expanding the full scale tensor, or expands
the stacked tensor once with `repeat_interleave(sr, dim=2)` when
`ldl_block % sr != 0` (`encode.py:4098-4102`). `_drive_in_step` caches the stacked
`base` across passes keyed by `(id(p.base), p.base._version)` with strong refs
so in-place mutations invalidate immediately, bypassing the versioned cache
whenever any `p.base` is an inference tensor (`is_inference()`) so
`torch.inference_mode()` and pre-built inference weights stay safe.
`ActivationSource` checks each new LDL factor for identity diagonal blocks before caching it.
Single and batched encodes skip this check for a registered factor while its block size, tensor metadata and version still match.
`encode_units` checks each distinct untrusted factor in the batch. Matching-dtype LDL updates write via
`torch.sub(..., out=residual[:, :, start:stop])`
(`tests/test_pass_memory_perf.py`; `experiments/audit_byte_baseline.py` adds
the joined `batch-e2m1x2-896-64c-b2-ldlq` LUT+TCQ+LDLQ multi-refit matrix row).

CHANNEL initialization reads all positive row-scale medians together. The initial
landing and each refit with a reach floor check one combined failure flag.
Units with the same power-of-two global share the elementwise fp16 landing.
Each unit keeps its own matrix multiply and row reductions for the refit quadratic.
The LDLQ feedback also keeps its single-unit matrix dimensions, strides and alignment.
Changing the BLAS entry point or stacking rows can change the fp32 summation order.

LUT initialization and table refits share the exponent and bracket reads on CPU
and CUDA. MX checks the weights for finiteness once per batch and shares its
body alphabet and reach across units. MX and S6b refits need no host scalar.

The batch writer packs BODY columns together and restores each unit's trailing
padding. CUDA staging copies the scale fields, window tables and completion checks
to the host on the producer stream. Framing and verification retain unit order.
Verification decodes the actual bytes on the weight's device. Consecutive
units with identical WINDOW alphabet bytes reuse one checked device table on
the same stream. The writer and metadata reader check their own WINDOW table
and MX scale words. The reader checks LUT indices against short tables.
Verification replays the checked words without another host read.
Standalone reconstruction checks tensors supplied by its caller.
Parsed units returned to callers own their tables.

A window span's rate calls reach
`_run_group` together (tessera#668). At completion level 0 -- every rung at
its body cap -- each anchor reaches one code, which the pass reads without a
completion choice. On GB10 interleaved ABBA against `fc7580c91` (Flux `ƒ6TR92Phyq1`, `sparky`,
bit-exact SHA-256 across all 6 MoE shapes, tessera#2472), `E2M1x2_896`
`moe_down` drops from `886.1 → 514.9 ms` (`1.72×`, `55.4 → 32.2 ms/u`) at
`B=16` and from `1719.1 → 927.3 ms` (`1.85×`, `53.7 → 29.0 ms/u`) at `B=32`,
and `moe_up` drops `412.0 → 385.9 ms` (`1.07×`) at `B=16`. `encoder_fixture_id`
does not move. On top of `d983ef2dc`, skipping intermediate full-plane writes,
caching stacked `base`, and keeping compact block scales (Wave-4 PR 3,
`7f2c945b2`, Flux `ƒ6WZoH4aXXd`, `sparky`, `131/131` `--strict-cuda` `verified`,
`encoder_fixture_id` `03bbc5b1c56d55e1...` unchanged and `47/47` cross-commit
CPU `audit_byte_baseline` rows `0` changed across `encode`/`layout`/`release`/`batch`,
plus 7-shape interleaved CUDA ABBA with 100% SHA-256 wire parity) further lowers
`E2M1x2_896` `moe_down` `511.85 → 478.86 ms` (`1.069×`, `_run_pass`:
`246.32 → 217.28 ms`, `1.134×`) at `B=16`, `930.75 → 872.13 ms` (`1.067×`,
`_run_pass`: `396.61 → 345.44 ms`, `1.148×`) at `B=32`, `moe_up`
`385.35 → 357.70 ms` (`1.077×`, `_run_pass`: `170.89 → 143.44 ms`, `1.191×`) at
`B=16`, `E2M1x2_512` `moe_down B=16` `995.99 → 969.56 ms` (`1.027×`),
`E2M1x2_896` `dense B=1` `1527.94 → 1513.01 ms` (`1.010×`), `E2M1_768`
`moe_down B=16` `609.24 → 561.95 ms` (`1.084×`), and `E2M1x2_896` `moe_down
B=16` `ldl_block=8` `514.16 → 490.78 ms` (`1.048×`); `encoder_fixture_id` does
not move.
`tests/test_batched_encode_identity.py` pins blob equality unit by unit at
BF16_K1@1792, E4M3_K1@1024, E2M1_K2@896, the mixed-rate E4M3@1042 and the
mixed-rate BF16_K1@1088 with LDLQ on at the default refit schedule, and every
`EncodedUnit` field on CPU across both bodies, all four scale planes, arity 1
and 2, completion level 0 and above, span 1 and 2, and the reach floor.

The batched entry points are `export.encode_linears_planes` /
`export.encode_linears`: one recipe, one rate schedule and one set of forests
for the batch, per-unit inputs either as sequences (`ldl`, `refit_metric`,
`refit_metric_trailing`) or as `per_unit`, one `ActivationSource.for_unit`
mapping per weight, whose non-tensor keys (`ldl_block`, `refit_reach_floor`,
`refit_gauss_seidel`) must agree across the batch, including presence: each
shared key is present in every mapping or omitted from every mapping. A
disagreement is refused by key before fixture computation. A producer hands a
list of same-shape, same-rung units -- an
expert stack's projections are the natural batch -- and gets each unit's
`ExportedUnit` in order.

What the batch buys is measured, not assumed, and it differs by body. The
coset trellis (`_TCQPlan`, the E2M1_K2 cap rung) was launch-bound at
`ldl_block` columns a call, so joining `B` blocks divided its launch count by
`B`. Since tessera#486 its `auto` path is `tcq_fused.viterbi_columns_fused`,
then three Triton launches a call at any width and, since tessera#2472, a
CUDA C++ trellis of two launches at the shipping shape and one elsewhere. On
the LFM fixture at `B=8`, the
encoder's device kernels fell from 608 to 103.9 per unit-column and its
device time from 1.101 to 0.280 ms per unit-column. On the same binary,
throughput rose 1.96x at `B=32` and 3.07x at `B=8`, for 1.82x and 2.47x the
parameters per joule. Host launches and syncs did not move (103.9 and 11.45
per unit-column). That stage left the encoder at 35-37 % of the 140 W
envelope, with fused `B=8` within 4 % of fused `B=32`, and bound by
`_fit_lut`'s swap loop, which made one host sync per trial
(`docs/measurements/tessera486-fused-tcq-2026-09-14.md`). Since tessera#486's
second stage those passes run fused (`lut_fused.swap_passes_fused`): one host
sync a pass, and the reference loop's bytes and table floats. On the same
fixture, device kernels and host launches fell 78 %, to 22.9 per
unit-column, host syncs from 11.45 to 1.69 and device time from 0.280 to
0.137 ms. On the same binary, throughput rose 3.93x at `B=32` and 3.49x at
`B=8`, for 4.49x and 4.79x the parameters per joule, and the GLM
routed-expert units encode 2.49x faster. The encoder draws 27-30 % of the
envelope, so the host is still the bound, and fused `B=32` has 1.18x the
throughput of fused `B=8` (`docs/measurements/tessera486-fused-lut-2026-09-15.md`).
The fused window Viterbi computes tile offsets and stride products in signed
64-bit arithmetic. A column's traceback stride is `steps * low` elements (e.g.
at `L=16, R=4`, column 256 × 8,388,608 bytes reaches `2^31`).
The fused CUDA window Viterbi carries one fp32 cost per predecessor class and column.
The L2 budget holds two buffers of `2^(L-R)` floats per column. Only the last step writes all state costs.
Each class keeps its first predecessor unless a later cost is strictly smaller.
A non-finite branch or winning path invalidates its column (#2150).
The fused kernel assigns negative infinity to an invalid branch. Each minimum carries the error to the final column check.
An unreachable state can have a positive infinite predecessor cost.
With `want_sse=True`, a non-finite cost or chunk sum raises `NonFiniteWindowCost`.
CPU and CUDA can round a chunk sum differently for identical winning costs.
With `want_sse=False`, each state in an invalid column is -1. The call sets the optional device flag when it encounters an invalid column.

The scan maps adjacent classes to warp lanes. Its tile shrinks when the work per SM is less than one warp.
It packs columns when the batch has enough columns for every SM.
On a 48-SM GB10, a 32-column R7 call uses 128 programs. A wide call can fit 512 columns per batch.

The table compares the master front-form with this default on GB10 at L=14 and 1,792 rows.
Each LDLQ encode used one 1,024-column unit, 32-column blocks and four refit passes.
All states and SSE matched. Each timing block had power samples at both ends.

| Call | R | Front (s) | Best (s) | Speedup | Work/J ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Viterbi, 32 columns | 4 | 0.00909 | 0.00457 | 1.99× | 1.61× |
| Viterbi, 32 columns | 5 | 0.00891 | 0.00495 | 1.80× | 1.75× |
| Viterbi, 32 columns | 7 | 0.01329 | 0.00707 | 1.88× | 2.57× |
| Viterbi, 1024 columns | 7 | 0.41418 | 0.06543 | 6.33× | 5.39× |
| Batch-1 LDLQ | 4 | 1.17705 | 0.60245 | 1.95× | 1.70× |
| Batch-1 LDLQ | 5 | 1.14727 | 0.67483 | 1.70× | 1.78× |
| Batch-1 LDLQ | 7 | 1.71445 | 0.91948 | 1.86× | 2.71× |

Flux `f5zmKfDB8wy` recorded these sparky default-path runs (kernel/encoder code identical to `420532479`), confirmed on sparklina by `f5ztcYBVUxX` at `420532479` (LDLQ 1.97×/1.71×/1.86× speed and 1.74×/1.81×/2.74× Work/J; wide R7 6.34× speed and 5.49× Work/J).
[Tile screen and method](measurements/tessera-window-viterbi-tiles-2026-12-02.md)

The encoder computes the column index once per block and rate from the schedule.
This avoids a `torch.nonzero` sync per block per pass.
The former six-batch rule forced wide LDLQ calls to capture hundreds of graphs per pass.
By default, `_plan_for_call` keeps a persistent plan on the second call for a shape, including wide shapes.
`TESSERA_WINDOW_GRAPH=0` keeps every call eager. A value of `1` requests a persistent plan on the first call.
Each thread keeps up to 64 plans. Before allocation, it drains the least recently used plans to fit the 4 GiB window scratch budget.
If a single plan exceeds that budget, the cache holds it alone.

The pass never waits on the device between chunks (2026-09-11). On the GLM
census the joined call ended every chunk in `float(final.sum())` and every
unit began its next LDLQ block with a pageable index upload, each a stream
sync: the host sat in `cudaStreamSynchronize` 80-85 % of a pass while the GPU
ran 87-90 % busy and every batch started from an empty queue. When a caller requests the SSE, the fused Viterbi adds each chunk's fp32 sum to a float64 device scalar.
It reads that scalar once, returning the reference float bit for bit.
With `want_sse=False`, the CUDA trellises skip the chunk sums and host read.
`viterbi_columns` (TCQ) takes the same `want_sse`, and `_run_pass` passes `False`.
The batch driver gives each concurrent rate a separate error flag.
The caller's stream waits for each rate and combines its flag with the batch flag.
The encoder checks the batch flag when it reads the first unit's reconstruction SSE, before it returns any codes.
If a refit refuses the pass first, the encoder checks the flag before it reports the error.
`columns_of` uploads the indices through pinned memory. Columns that form one
run, as at every uniform-rate rung, are a `slice` instead: no index tensor, gather or scatter.
Block launches queue behind each other, and the host runs ahead until the pass's refit reads its floats.
`tests/test_encode_host_sync_contract.py` pins zero waits without SSE, one wait with SSE, and equal LDLQ sync counts at two and eight blocks.
`tests/test_window_viterbi_cpu.py` checks the reference path on `meta` tensors.

**A window span's rates run concurrently (2026-09-27, tessera#668).** At a
mixed-rate window rung -- BF16_K1 at q256 1088 or 1152, where every 32-column
LDLQ block holds R4 and R5 columns -- `trellis_pass` used to yield one call per
rate and wait for its answer before it built the next, so each block's R4 and R5
Viterbi ran back to back on one stream. That chain is the bound: on the PACT G2
expert shapes the GPU is busy 99 % of a pass, each block step runs about 4 970
kernels with a median of 11 us, the host waits in a full launch queue, and the
GPU draws 57 % of the 140 W envelope. A window span now hands every rate call
over at once. `_run_pass` joins each rate across the batch and `_run_group` runs
the rates on per-thread side streams forked from the caller's stream and joined
back to it, with `record_stream` ordering the allocator's reuse. The same
tensors reach the same plans and kernels, so the bytes do not move.
`TESSERA_WINDOW_RATE_STREAMS=0` is the serial control. On GB10 a 16-unit batch
encodes 18.5-22.4 % faster at 1.18-1.23x the units per joule, and the
serial control is within 1 % of `master`; the GPU draws 59 % of the envelope and
the mean SM clock falls from about 2 400 to 2 260 MHz
(`docs/measurements/tessera668-window-rate-streams-2026-09-27.md`).
`tests/test_window_rate_group.py` pins the grouped rate calls and the streams'
bytes against the serial control's.

**A default window chunk fits a byte budget (2026-12-05, tessera#2566).** A
weights-only export gives `viterbi_window` all columns of a tensor in one call.
At `lm_head [248320, 2048]` the fixed default of 512 columns asked for a
65.1 GB traceback, and the export ran out of memory on GB10. `chunk=None` is now
`window_cost.window_chunk(steps, 2^L, row_bytes)`: 512 columns, or the most
columns whose scratch fits `WINDOW_CHUNK_BYTES` (4 GiB), and at least one. One
column's scratch model is `steps * (row_bytes + 8) + 4 * 2^L` bytes: the
traceback as the path that runs stores it, the int64 state column and one fp32
cost front (`_viterbi_window_cpu` also holds working fronts and tournament
buffers, under 2% of the traceback at `lm_head`). The reference and Triton use
`uint8` through R = 8 and `int32` above it. In the fused plan, `_back_row` supplies the element count
and dtype for both allocation and chunk sizing. Native CUDA stores two
predecessors per byte through R = 4, one per byte through R = 8, then one
per `int16` at R = 9..14. The native binding checks the row shape and dtype.
An explicit `chunk` is validated by `window_cost.require_window_chunk` (refusing non-positive or
non-int values with `GrammarError`) and otherwise used as given. States do not
change at any chunk. A call whose 512 columns fit the budget keeps chunk 512,
and its `sse` float does not change either: at L = 14 and arity 1 that is up to
4048 steps at R = 3, 8064 at R = 4 and 16005 at R = 5 on the reference, and 8064
at R = 3 and 16005 at R = 4 on the a1 kernel. At R <= 4 or R >= 9, the
reference and native traceback sizes can give different chunk boundaries.
The boundaries affect rounding of the SSE sum. Each column keeps its states.
At `lm_head`, the reference and Triton take 8, 16, 33, 65, 126 and 239 columns
at arity 1 and R = 3 to 8, and 33, 66, 130, 253 and 476 columns at arity 2 and
R = 4 to 8; the a1 kernel takes 16, 33 and 33 at R = 3, 4 and 5. Each chunk
holds at most 4.20 GB of traceback. The issue's GB10 Hessian smoke (q256 1088,
R = 4 and 5, 32-column LDLQ blocks) stays in one chunk per call; a 32-column
R = 3 call on that shape now runs as two. `WINDOW_CHUNK_BYTES` bounds per-chunk Viterbi scratch only; non-scratch pass
tensors (source weights, targets, joined per-rate slices, branch weights, output
states and persistent plans' input/weight copies) are outside this budget, so
whole-pass peak memory on a 24 GB board is not established here. A narrower
chunk runs fewer columns of a tall call in parallel and can leave short tail
batches when the capped chunk does not divide `_layout`'s batch width.
`tests/test_window_chunk.py` checks the chunk at both entry points and for each
fused kernel, non-positive chunk refusals, the fused plan layout, and the
states, `sse` and non-finite columns across capped chunks on CPU and CUDA.
BuildBuddy CPU receipts (amd64, `torch 2.11.0+cpu`, no CUDA device,
`--nocache_test_results --noremote_accept_cached`, `artifact scan: PASS`):
pre-fix RED `d223a5a1` (outer `29796c44`) on `dd1c27560` fails 59/59 CPU cases
with 11 CUDA skips; Commit 2 pre-fix RED `19c5722a` (outer `7be9a141`) on
`1a59d78b2` fails 4/4 `encode-*` non-positive chunk cases for the defect
(`0`/`False` zero range step, `-1` did not raise, `1.5` `TypeError`) and 4/4
`fused-*` cases because the CPU box lacks CUDA; at fix `45b14ae3d`, `2f613305`
(outer `864ef348`) passes 59/59 CPU cases with 11 CUDA skips and 0 GPU
allocations, and `fa1686c9` (outer `5bd6ff7d`) passes 16/16 uncached window,
audit, doc, census and graph targets. Live GB10 CUDA receipts (`NVIDIA GB10`,
`torch 2.14.0+cu130`, Flux `ƒ6c85a8dr9V` and `ƒ6cNTW7gqao`):
`tests/test_window_chunk.py --strict-cuda` passes `70/70` (`0` skipped, `11`
tests allocated on GPU, `7.83 s` / `7.85 s`, `surface-pr4a.json` sha256
`f61aa14965ff09ed4accf92b6fcfaf1287e84fd1e0fe896192c9eb638802a06b`); direct
weights-only `viterbi_window(..., chunk=None, impl="fused")` on Qwen4 `lm_head`
(`248320` rows, `L = 14`, `E4M3` table, `ƒ6cNTW7gqao`) runs `[248320, 2048]` at
`R = 4` (`default_chunk = 33`) in `32.891 s` with `9.653 GiB` peak allocated
VRAM and finite SSE, and `[248320, 256]` at `R = 5` (`default_chunk = 33`) in
`3.432 s` with `4.681 GiB` peak allocated VRAM and finite SSE. Full
`encode_linear` whole-pass peak memory on a 24 GB board remains unmeasured.

**Producer-only CUDA C++ fused window Viterbi (2026-12-04, tessera#2472).** For the
shipping `L = 14` window rungs (`R in 2..14` at arity 1 and `R in 3..8` at
arity 2 when `encode` supplies an authoritative 256-entry `IndexedWindowTable`
holding private cloned `uint8` codes and `[256, 2]` float32 grid vectors, from
which both the CUDA kernel and any reference/Triton fallback derive their
table without exposing mutable storage or reading `_version`), `window_viterbi`
JIT-builds and dispatches to `src/tessera/csrc/window_viterbi.cu` (compiled
with `-O3 -fmad=false -std=c++20`, explicit IEEE-754
`__fsub_rn`/`__fmul_rn`/`__fadd_rn` intrinsics, `0` FFMA / `0` spills verified
by `cuobjdump --dump-sass`). Each launch carries all steps, the final step,
first-minimal argmin reduction, winning cost writeout, and in-CTA traceback
inside one CTA per column group while reading and bounds-checking
`(goff, loff, m)` from `plan.ctl` (trapping fail-closed on out-of-range
descriptors) so persistent CUDA graph capture and replay stay identical.
Every rate with `2^R <= 16` nibble-packs 4-bit backpointers at both arities
(halving traceback VRAM and DRAM writes). Arity 1 at `R in 2..5` selects one launch specialization per `(R, BC)` (`A1Spec` in
`window_viterbi.cu`), overlays the final-step reduction scratch on the class
minima so static shared memory is exactly `BUFS * BC * LOW * 4` bytes, and
hoists the uniform per-CTA exact-BF16 check outside the unrolled fan loop
(`std::true_type`/`std::false_type`): `R in {3, 5}` stage exact-BF16 tables
(32 KiB dynamic shared memory via per-specialization `cudaFuncSetAttribute`,
verified per-CTA via `__syncthreads_and` with zero host sync, falling back to
vectorized FP32 loads on non-BF16 tables), giving `R = 3, BC = 2` (512 threads,
full fan unroll, 16 + 32 = 48 KiB, `__launch_bounds__(512, 2)`) and
`R = 5, BC = 4` (256 threads, double-buffered 16 + 32 = 48 KiB,
`__launch_bounds__(256, 2)`) two resident CTAs per GB10 SM (100 KiB SMEM);
`R = 4` reads the FP32 table directly via `__ldg` and double-buffers class
minima for one barrier per step at `BC = 4` (256 threads, 32 KiB,
`__launch_bounds__(256, 3)`) and `BC = 2` (256 threads, 16 KiB,
`__launch_bounds__(256, 4)`). `_cuda_bc` widens `R = 4` to `BC = 4` using a
plan-width grid-sizing rule (`width >= 4 * _A1_R4_BC4_MIN_CTAS_PER_SM * sm_count`,
i.e. at least `2 * sm_count` full four-column groups — 384 columns on GB10's
48 SMs — with surplus CTAs exiting early on partial tail batches),
keeping `BC = 2` at narrower plan widths (e.g. 256 columns on `E4M3_896` B=16)
to double CTA count and co-reside cleanly alongside `R = 3`. On GB10 interleaved
ABBA against `8dee80127` (Flux `ƒ6TK86xheKh`, `sparky`, bit-exact SHA-256 across
all 6 shapes, `0` FFMA / `0` spills across all 22 compiled symbols,
tessera#2472), `E4M3_896` B=16 drops `1416 → 1312 ms` (`1.079×`),
`E4M3_1280` B=16 drops `1297 → 1218 ms` (`1.065×`), `E4M3_1024` B=16 drops
`1216 → 1155 ms` (`1.053×`), and `BF16_1024` B=16 drops `1558 → 1499 ms`
(`1.039×`), with a `+1.9%` (`2427 → 2474 ms`) side-stream SMEM co-residency
trade only on `E4M3_896` B=32 (`width = 512` mixed `R = 3 + R = 4`).
Arity 2 stages the
16 KiB `uint8` code table and 2 KiB `float2` 256-entry grid vectors in shared
memory. Joined passes (`encode._Pass.same_pass_as`) require identical
`window_table_key` provenance before sharing a batch. Because `tessera.serving`
was decoupled from `tessera.encode` via `tessera._encode_tables`, this
extension is unreachable from `tessera.serving` and carries no
`runtime_contract.json` entry. The fused path uses Triton when the native shape
or toolchain is unavailable, the JIT build fails, or a caller sets a Triton
measurement override (`TESSERA_WINDOW_BEST_TILE` or `TESSERA_WINDOW_SCAN_UNROLL`).
The CUDA test suite checks `_cuda_ext_status` and fails on `build_failed`.

**Dense L = 14 at R = 9..14 (tessera#2651).** In the fused path,
`viterbi_wide_kernel` assigns 256 threads to one, two, or four columns.
A group of `256 / LOW` threads finds each class minimum. Each lane adds the
previous FP32 cost before it compares states, including at `R = 14`, where
all states share one class. Equal costs select the lowest state index.
Groups reduce within a warp, then combine warp winners when the group spans
warps. The final step reduces across the block. Each block stages a 32 KiB
table if every FP32 entry has an exact BF16 representation and reads the
original FP32 values otherwise. The indexed E2M1 pair has eight payload bits.
On eligible CUDA inputs, `impl="auto"` selects native C++ at L = 14 for
`a1` at R = 2..14 and indexed `a2_u8` at R = 3..8. If the native kernel is
unavailable, auto selects Triton through `WINDOW_FUSED_MAX_RATE = 11` and
the torch reference above it. An explicit `TESSERA_WINDOW_FUSED_MAX_RATE`
sets the auto cap for both backends. Explicit `impl="fused"` ignores the cap.

**GB10 measurements (2026-12-07, tessera#2651).** Both Flux jobs ran on `sparky`
(NVIDIA GB10, 48 SMs, `sm_121a`, torch `2.14.0+cu130`, nvcc `13.0.r13.0`).
Both jobs used tree `51a66d828`, and `e229badbd` kept `window_viterbi.cu` and
`test_window_graph.py` identical while changing only Python `impl="auto"` routing behavior.
They used serving image `192.168.1.107:5000/prismaquant/spark-vllm-nccl230@sha256:8bcb14650818f5daccea56b97d8d25193f1d7ecd2d4acbd3b79fb9be39ae5799`.
The receipts are under `/mnt/shared/flux-jobs/lead8-gb10-20261207/`.

Flux `ƒ6qFGWouy6X` measured `viterbi_window(impl="fused")` on 4096 × 2048
inputs with the BF16 shipping table. At every rate below, states and SSE
matched the weighted 4096 × 256 reference probe at 0 ULP. The first 256
columns of each full-width native result also matched the probe states.
The speedup estimate scales the reference probe time by eight.

| R | BF16 q256 | Weighted (s) | Unweighted (s) | Mean W | J | Mparams/J | Reference probe (s) | Estimated speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1024 | 0.1260 | 0.1445 | 12.75 | 1.61 | 5.220 | 4.433 | 281.4× |
| 9 | 2304 | 0.2269 | 0.2696 | 51.4 | 11.66 | 0.719 | 4.476 | 157.9× |
| 10 | 2560 | 0.2206 | 0.2749 | 51.1 | 11.27 | 0.745 | 4.512 | 163.6× |
| 11 | 2816 | 0.2106 | 0.2554 | 50.4 | 10.62 | 0.790 | 4.557 | 173.1× |
| 12 | 3072 | 0.2099 | 0.2536 | 51.0 | 10.70 | 0.784 | 4.566 | 174.0× |
| 13 | 3328 | 0.2122 | 0.2478 | 51.5 | 10.93 | 0.767 | 4.689 | 176.8× |
| 14 | 3584 | 0.1771 | 0.1949 | 47.3 | 8.38 | 1.001 | 4.661 | 210.6× |

The JIT build took 36.435 s. `cuobjdump --dump-sass` found 108 functions
and 142,832 instructions with zero FFMA, LDL or STL instructions.
At R = 14 the reference and native paths (graph off and on) selected
`[1023, 0, 0]` with SSE `0x1.fffc000000000p+31`. The branch-only control selected `[1023, 1023, 1023]`.
With four refits and `verify=True`, auto caps 14 and 0 produced identical
256 × 256 BF16 artifacts at q256 2560 (115,842 B), 3072 (132,226 B) and 3584 (148,610 B).
`p1_pr2655_results.json` records these results. The job then exited 1 because its image lacked pytest.

Flux `ƒ6qGbRzWpwH` measured full `encode_linear` calls on 4096 × 2048 BF16
weights with four refits, `verify=True` and auto cap 14. The last column uses
the end-to-end timings from tessera#2651. Cancellation gives a lower bound at R = 12.

| R | BF16 q256 | Encode (s) | Mean W | J | Mparams/J | tessera#2651 encode (s) |
|---:|---:|---:|---:|---:|---:|---|
| 4 | 1024 | 0.5565 | 31.5 | 17.51 | 0.479 | 0.68 |
| 9 | 2304 | 1.0822 | 46.0 | 49.76 | 0.169 | — |
| 10 | 2560 | 1.0652 | 48.2 | 51.33 | 0.163 | 2.74–5.89 (2.6–5.5×) |
| 11 | 2816 | 1.0389 | 48.2 | 50.02 | 0.168 | — |
| 12 | 3072 | 1.0415 | 48.9 | 50.91 | 0.165 | >330 (≈317× at cancellation) |
| 13 | 3328 | 1.0646 | 46.6 | 49.63 | 0.169 | — |
| 14 | 3584 | 0.9344 | 43.1 | 40.26 | 0.208 | 184.28 (197×) |

The same job ran `test_window_viterbi_cuda.py` and `test_window_graph.py`
serially with `--strict-cuda`. All 1,667 tests passed in 28.54 s on one NVIDIA GB10.
The suite reported zero failures, skips and uncollected modules. CUDA allocations occurred in 1,660 tests.
`p1b_pr2655_results.json` and `job-p1b-pr2655-pytest/receipt.json` record exit 0,
an empty `evidence_errors` list and 3.41 GB peak memory.
`p1_pytest_surface.json` has SHA-256 `45380ef33558c53416ec8e8b085a1d66a3e6e2eba2a2d669bb0e0a6a82ea9bf7`.
The GPU suite reported unknown source identity because the mounted source had no Git metadata.

**The whole L = 14 ladder in CUDA C++ (2026-12-05, PR 4B, tessera#2472).** Qwen4
Stage 1 (`wire-shard`) encodes `E2M1_K2` at `R in {4, 5, 6, 8}` and `E4M3_K1` /
`BF16_K1` at `R in {2, 6, 7, 8}`. Those rates used the Triton `_run_best` kernel.
On GB10 the `R = 4` `E2M1x2_512` MoE down shape spent `740.30 ms` of its
`892.23 ms` instrumented encode in `_run_pass` (83.0%, the whole trellis pass
including LDL feedback -- an upper bound on the Viterbi time;
`/mnt/shared/flux-jobs/tessera-2472-w5-profile-20261205`). `viterbi_fan_kernel`
(`FanSpec`, `FanOf`) covers arity 2 at `R in {3, 4, 5, 6, 8}` and arity 1 at
`R in 6..8`, while arity 2 `R = 7` keeps base `1223fc248`'s `viterbi_r7_a2_u8_kernel`
verbatim inside `viterbi_a2_u8_fused` (live GB10 ABBA on `ƒ6c85a8dr9V` showed
generic `FanSpec<2, 7>` regressed `E2M1x2_896` to `0.907x` B16 / `0.951x` B1;
keeping `viterbi_r7_a2_u8_kernel` restored `0.998x` B16 / `0.996x` B1 on
`ƒ6cNTW7gqao`). In `viterbi_fan_kernel`, a thread owns `K` classes of `BC`
columns and one of `BF` fan partitions. `THREADS` (256 at `BC = 4`, else 512)
sets the split: `K = LOW / THREADS` when `LOW >= THREADS`, else
`BF = THREADS / LOW` and `K = 1`. Partition minima combine in ascending order
with a strict `<`, so the first minimal predecessor wins. Class minima are
double-buffered only when `BF = 1` and both buffers fit. A `static_assert` holds
static shared memory at or below 48 KiB per spec, with no dynamic shared memory.
Arity 1 at `R = 2` is a new `A1Spec` of the unchanged `viterbi_a1_kernel` (1024
threads, `K = 4`, FP32 `__ldg`, 32 KiB). `_select_cuda_kind` routes `a1` at
`R in 2..14` and `a2_u8` at `R in 3..8` (`_CUDA_RATES`), and `_cuda_bc` caps `BC`
at 2 for `R <= 3`. On CPU, `tests/test_window_viterbi_cuda.py` reads the
`(kind, rate, bc)` arms from `window_viterbi.cu` and requires routing and
`_cuda_bc` to reach exactly those arms; `tests/test_window_viterbi_fast.py`
forces the original 2 GiB traceback guard onto Triton and adds a 2.15 GiB CUDA
`R = 2` (`2056` rows) traceback guard.
Receipts:
- x86 dual-arch compile gate (`9b2c32f7a`, pre-R=7 restore, `.cu` sha256
  `58f1f553…`, identical `.cu` to `a493a4f6a`, Flux `ƒ6baAQbz8ym` on `dl380g10`,
  `/mnt/shared/flux-jobs/tessera-w5-pr4b-kernels/final-9b2c32f7a/`, nvcc
  13.0.88, `-Wall -Wextra`, `sm_121a` + `sm_121`, vs base `1223fc248`
  `ƒ6bPs3NUNfh` which exited 1 intentionally with 114 pre-existing torch-header
  warnings and no baseline): 72/72 kernels with `0` stack, `0` spill bytes, `0`
  LDL, `0` STL, `0` FFMA, `0` new warnings; 16/16 `a1 R in 3..5` kernels
  SASS-identical to base (`136 s` / `137 s` per arch vs `61 s` base).
- BuildBuddy CPU (amd64, `torch 2.11.0+cpu`, `--nocache_test_results
  --noremote_accept_cached`, `artifact scan: PASS`; logs for the RED and the
  prior GREEN under `/mnt/shared/flux-jobs/tessera-w5-pr4b-kernels/bb/`
  (`red.*`, `final.*`); the final GREEN reads from the BuildBuddy API
  (`GetInvocation`/`GetTarget`/`GetLog`)): pre-fix RED `590a492b`
  (outer `5ac1cbc3`) on `f52b558` failed 3/3 new CPU contract tests; prior
  GREEN `73075e90` (outer `c3b7904f`) on `4e7dd48a2` passed 10/10 targets
  (`test_window_viterbi_cuda` 5 passed / 1073 CUDA skips); final GREEN
  `f16a108d` (outer `c6446a27`) on `e2263bd59` (the final code/test tree with
  restored `R = 7` and F1/F8) passed `12/12` uncached targets
  (`test_window_viterbi_cuda`, `test_window_viterbi_fast`, `test_window_graph`,
  `test_window_viterbi_best_form`, `test_window_rate_group`,
  `test_window_best_tile`, `test_encode_host_sync_contract`, `test_window_body`,
  `test_audit_byte_baseline.bytes`, `test_graph_impact`,
  `test_directory_read_census`, `test_bazel_gate`; CUDA-gated cases skip on CPU).
- Live GB10 full ladder (`NVIDIA GB10`, `torch 2.14.0+cu130`, `triton 3.8.0`,
  Flux `ƒ6c85a8dr9V`, `a0afba964`, `.cu` sha256 `58f1f553…`,
  `/mnt/shared/flux-jobs/tessera-w5-pr4b-ready/r1-ladder-2135/`): `36/36` launch
  shapes eager + CUDA graph bit-exact; live `cuobjdump --dump-sass` PASS (`0`
  FFMA, `0` LDL, `0` STL); `ABBA_MODE=ladder` 20/20 rows `100%` SHA-256
  bit-identical (`E2M1x2_512` `2.908x` B16 [`3.189x` Mp/J] / `2.343x` B1
  [`2.220x` Mp/J], `E2M1x2_640` `1.743x` / `1.383x`, `E2M1x2_768` `2.068x` /
  `1.687x`, `E2M1x2_1024` `2.422x` / `2.061x`, `E4M3_512` `1.131x` / `1.516x`,
  `E4M3_1536` `1.941x` / `2.200x`, `E4M3_2048` `1.613x` / `1.651x`,
  `BF16_1792` `1.633x` / `1.650x`, `E4M3_1024` control `0.998x` / `1.006x`);
  `bc_probe` (`a2_u8`, `512x512`) `BC = 4` beats `BC = 2` by `1.244x`–`1.382x`
  across `R = 4..8`; `--strict-cuda` 8-file matrix `1364` passed (`0` skips,
  `1305` GPU allocations). Flux job `ƒ6c85a8dr9V` exited 1 overall due to
  `phase-build.rc=1` (parallel `TMPDIR` nvcc race; fixed to serial build for
  `ƒ6cNTW7gqao`), `phase-matrix.rc=1` (the new F1 test's `device="meta"` mock
  `ValueError`), and `phase-bonus.rc=1` (unrelated PR 4A/4C bonus scripts, not
  PR 4B).
- Live GB10 `r7-restored` confirmation (Flux `ƒ6cNTW7gqao`, `10734f443` --
  byte-identical `src/` and `tests/` to `e2263bd59`, `.cu` sha256 `ba941ca2…`,
  `/mnt/shared/flux-jobs/tessera-w5-pr4b-ready/r7-confirm-2206/`): GB10 JIT
  build `27.2 s` base / `32.7 s` head (`phase-build.rc=0`); `36/36` launch
  shapes eager + CUDA graph bit-exact; live GB10
  `test_cuda_ext_sass_has_zero_ffma_and_zero_spills` PASS in `1.70 s` (`0` FFMA,
  `0` LDL, `0` STL); `E2M1x2_896` ABBA `0.998x` B16 (`59.55 ms` vs `59.67 ms`,
  `1.003x` Mp/J) / `0.996x` B1 (`184.22 ms` vs `184.94 ms`, `0.983x` Mp/J over
  25–44 W arm power, bit-identical); `bc_probe` `R = 7` `2.759 ms` BC=4
  (`1.273x` vs BC=2); F1 2 GiB Triton + CUDA tests `2/2` passed in `9.57 s`
  (`surface-f1.json`, `0` skips, `2` GPU allocations). Flux job `ƒ6cNTW7gqao`
  exited 1 overall only on `phase-bonus.rc=1` (the unrelated PR 4C `pr4c_cuda`
  bonus script); `phase-build`, `-smoke`, `-abba` and `-f1` returned `0`, and
  the `bc_probe` row ran in that bonus phase and completed. Both GB10 jobs ran
  from git-archive tar extracts without `.git`, so `surface-head.json` and
  `surface-f1.json` record `source_identity.verification: "unknown"`; these
  receipts bind by `head.sha` and by the JIT module each run loaded, named by
  `sha256(.cu, torch, python)[:12]`: `tessera_window_viterbi_sm121_49a6307894e9`
  (`a0afba964`, `.cu` `58f1f553…`) on `ƒ6c85a8dr9V`,
  `tessera_window_viterbi_sm121_2d7618957796` (`10734f443`, `.cu` `ba941ca2…`)
  on `ƒ6cNTW7gqao`, and base `tessera_window_viterbi_sm121_64abe3771a98` in
  both.
- **Not measured / not re-run:** no pre-fix GPU mutation failure line exists
  for the new 2 GiB CUDA test
  `test_the_cuda_traceback_offset_survives_a_two_gigabyte_predecessor_buffer`
  (the test did not exist at CPU RED commit `f52b558`, and its only GPU failure,
  on `r1-ladder-2135`, was the `device="meta"` mock rather than an int32 wrap
  mutation). After restoring verbatim base `viterbi_r7_a2_u8_kernel`, the x86
  dual-arch `sm_121` compile gate (base `viterbi_r7_a2_u8_kernel` passed
  `sm_121` on `ƒ6bPs3NUNfh` and live GB10 `sm_121a` JIT + SASS passed on
  `ƒ6cNTW7gqao`) and the remaining 1362 cases of the 8-file `--strict-cuda`
  matrix (36/36 launch shapes + SASS + F1 2/2 re-ran on `ƒ6cNTW7gqao`) were not
  re-run. The `--strict-cuda` byte-baseline audit did not run on CUDA in either
  cited GB10 job; only the CPU `test_audit_byte_baseline.bytes` target ran
  (`f16a108d`).

**Producer-only CUDA C++ coset TCQ Viterbi (2026-12-05, tessera#2472).**
`tcq_fused.viterbi_columns_fused` now JIT-builds
`src/tessera/csrc/tcq_viterbi.cu` through the window kernel's loader,
`window_viterbi._load_cuda_extension`, with the window kernel's flags
(`-O3 -fmad=false -std=c++20`, explicit `__fsub_rn`/`__fmul_rn`/`__fadd_rn`)
and runs the whole trellis -- best point per subset, Z/4 fold, front, first
minimal final state and traceback -- with no host synchronization. That
loader, shared with `lut_fused`, names the module and its build directory from
the `.cu` bytes, the compute capability, `torch.__version__` and the Python
major.minor, so no process loads a library built under another
`torch.__version__` or Python major.minor from a shared `TORCH_EXTENSIONS_DIR`,
and it changes `PATH` only under one process
lock (`tests/test_cuda_ext_cache_key.py`, tessera#2527).

- The shipping E2M1x2@896 shape (`S = 64`, `P = 64`, `J = 1`, span 2,
  arity 2) takes two launches. `tcq_viterbi_hot_minima_kernel` gives one
  256-thread CTA to each (super-step, tile of 32 adjacent columns), one column
  a lane, so its loads of the targets and weights and its stores are
  warp-wide runs of adjacent columns. Each thread scans the 64 points of one
  subset at one offset in ascending order with a strict `<`; warp 0 folds the
  two offsets over Z/4 and writes, per (super-step, column), the four folded
  costs (16 bytes) and the eight points with the four fold labels (8 bytes).
  `tcq_viterbi_hot_kernel` then runs the front one warp a column (two states
  a lane, `__syncwarp` only, branch bits by ballot) and, after one
  `__syncthreads()`, the traceback one lane of warp 0 a column, so the CTA's
  adjacent columns load and store together. Its branch bits (8 bytes per
  super-step and column) stay in 32 KiB of dynamic shared memory: 16 columns
  a CTA up to 512 steps, 8 columns up to 1024 steps, and caching-allocator
  global scratch above. Both kernels stay under the 48 KiB a launch gets
  without `cudaFuncSetAttribute`. The minima grid has one row per
  super-step, so the hot path takes up to 65535 super-steps and the general
  kernel takes more.
- `tcq_viterbi_general_kernel` takes every other shape in one launch of one
  256-thread CTA per column: arity 1 and 2, span 1 to 3, power-of-two `S` in
  `[4, 256]`, power-of-two `P` in `[1, 256]`, and `J` in `[1, INT_MAX // 2]`.
  It folds the four super-labels
  across lanes `0..3` via warp shuffle into a 4-float shared buffer with a
  second barrier, so all 12 specializations compile with zero register
  spills. Its branch bits, points and fold labels use dynamic shared memory
  up to 40 KiB per column and caching-allocator global scratch above that.

Every index-returning minimum keeps the lowest index on an exact tie, `+inf`
included, and the kernels write the winning cost per column, so `sse` is
torch's sum as before. The contract is unchanged: the anchors, body field and
`sse` float of `_TCQPlan.run`, against the reference and the Triton path
(`tests/test_tcq_viterbi_cuda.py`, which counts the extension's calls so a
failed build cannot pass through Triton, takes the hot shape across each
branch-bit regime edge, and pins `0` FFMA, `LDL` and `STL` across all 17
compiled CUDA entry functions in `cuobjdump --dump-sass`). The Triton path
answers when `nvcc`/`ninja` is absent, the build fails, the shape is outside
the Python gate's range (`span <= 3`, `S` in `[4, 256]`,
power-of-two `P` in `[1, 256]`), or a Triton knob (`TESSERA_TCQ_FUSED_SUPERS`,
`_TILE`, `_UNROLL`) or a spy on `_CACHE["k"]` is set. `tcq_fused._tables` builds and bound-checks its tables on
CPU outside inference mode before uploading to CUDA; `prepare_tcq_tables`
refuses stream capture and performs D2H validation copies on first prepare. On
builds supporting `torch.cuda.Event(external=True)`, `_tables` records an
external readiness event on the producer stream so cross-stream eager and
captured consumers order after the upload without a host sync; on builds where
`Event(external=True)` raises `TypeError` (verified by simulating that
`TypeError` under `torch 2.11.0+cu130`), `_tables` synchronizes the one-time
upload at creation outside capture, cross-stream capture fails closed on any
still-pending non-external upload, and one eager call outside capture completes
the recovery. Primary CUDA C++ graph captures retain native table allocations
for the `cudaGraph_t` lifetime via `cudaGraphRetainUserObject` and a lock-free
retired stack auto-drained on non-capturing launches (eager launches call
`recordStream`); captured Triton fallback graphs retain only the compact table
tensors and readiness event `(dsub, anchor, prev, subset, ready)` for the
process lifetime in `_CAPTURED_TRITON_REFS` keyed by `id(tabs.dsub)` (leaving
`cuda_tables` collectible so eviction + recapture cannot collide or drop an
earlier graph's tables). `tcq_fused` stays outside `tessera.serving`'s import
closure, so this extension has no `runtime_contract.json` entry. On GB10
(`sm_121a`, `961b91505`, `sparky`, `waitstatus=0`, `payload-exit=0`,
`cleanup=absent`; Flux `ƒ6WzrzhdKE7`: Commit 1 `459a81df7` standalone `207/207`
`--strict-cuda` `verified`, all 5 pre-fix REDs + 9 mutations RED including
legacy-recovery sync and auto-drain, raw `nvcc -Xptxas=-v -Wall -Wextra`
`COMPILER_WARNING_COUNT=0` and `17/17` kernels `0` stack / `0` spills / `0`
`FFMA`/`LDL`/`STL`; Flux `ƒ6X5PKueaW3`: Commit 2 `961b91505` `486/486`
`--strict-cuda -n 4 --dist worksteal` `verified` with `463` CUDA-allocating and
`0` skips; BuildBuddy CPU 7/7 `1f94a766` / `41f6704f`), interleaved ABBA against
`28a591b43` (`ƒ6X46QEfm9Z`, `ALL_SHA256_EXACT=True`) improves `E2M1x2_896`
`moe_down B=16` `518.93 → 449.29 ms` (`1.155×`, `vc: 105.79 → 40.86 ms`,
`2.59×`, `10.65 → 9.35 J`, `1.14× work/J`), `moe_down B=32` `939.74 → 878.27 ms`
(`1.070×`, `vc: 118.69 → 51.81 ms`, `2.29×`, `20.52 → 19.12 J`, `1.07× work/J`),
and `moe_up B=16` `389.01 → 315.30 ms` (`1.234×`, `vc: 106.59 → 33.45 ms`,
`3.19×`, `7.89 → 6.54 J`, `1.21× work/J`).

**Per-distinct-rate framing, validation, and unpack fast paths (Wave-5 PR 1,
2026-12-05, tessera#2472).** On valid exact-`int` `tuple`/`list` schedules
(checked by `grammar._is_exact_int_seq`), `grammar.completion_widths`,
`grammar.completion_limit_from_elements`, `grammar.completion_level_counts`,
and `grammar.validate_rate_schedule` evaluate Python-level capacity and rate
checks once per distinct rate instead of per column (C-level type checks,
`set`/`Counter` construction, and uniform `min`/`max` scans remain linear over
columns; on `GrammarError`, the linear scan re-runs so first-offending-element
diagnostics stay exact, and non-exact-`int` inputs take the linear path);
`grammar._bresenham_sequence` (`@lru_cache(maxsize=512)`, with
`(lower,) * n_columns` when `n_upper == 0`) caches the pure-integer Bresenham
sequence while keeping live validation in `bresenham_rate_schedule`.
`layout._counts_for`, `layout._superblock_counts`, and
`layout.build_plane_extents` route default completion widths through
`completion_widths`, and `layout.build_terminal_extent` evaluates
`completion_capacity` once per distinct rate on valid exact-`int`
`(rates, completion_bits)` (checking uniform `min`/`max` or distinct
`(rate, completion)` pairs and falling back to the single ordered
`enumerate(zip(...))` refusal loop on any failure or non-exact-`int` input).
`wire.unpack_body` computes total bits via `trellis.body_bits_total`, checks
`field_widths` before `torch.device(device or "cpu")` on every schedule (over
`set(rates)` when `rates` is an exact-`int` `tuple`/`list` and `span` is an
exact `int`), checks CUDA sign bounds over `set(rates)` on that exact-`int`
path, and keeps fallback sign checks lazy behind the CUDA dispatch conditions
(`target.type == "cuda"`, `widest <= 8`, `span == 1`). Wire bytes,
`encoder_fixture_id()`, `runtime_contract.json`, and the `src/tessera/` import
graph (`U 13.2% → 13.2%`, `SCC max 1 → 1`) are unchanged. On GB10 (`sm_121a`,
code commit `f489ff678`, `sparky`, Flux `ƒ6Y5etMes4b`, `waitstatus=0`,
`payload-exit=0`, `cleanup=absent`; pre-fix REDs for all 3 test functions:
`PREFIX_BASE_RC=1` on `65c247b3c` 2 failed / 1 passed, and `PREFIX_R1_RC=1` on
`333020a38`, `PREFIX_R2_RC=1` on `bc3021a72`, and `PREFIX_R3_RC=1` on
`24d8d3e80` for `test_unpack_body_fallback_preserves_width_device_and_sign_order`;
`456/456` `--strict-cuda -n 4 --dist worksteal` `verified` with
`files_verified=2461`, `cuda_surface.executed=64`, `0` skips, `0` uncollected;
BuildBuddy CPU 14/14 uncached `0e44a653` / `5ad744a5`, `artifact scan: PASS`),
interleaved ABBA against `65c247b3c` (`ENCODER_FIXTURE_ID_EXACT=True`,
`ALL_SHA256_EXACT=True` across all 5 shapes) cuts `E2M1x2_896` `moe_down B=16`
encode `343.52 → 320.51 ms` (`1.072×`, `-23.01 ms`, `20.1 → 20.6 W`,
`1.04× work/J`; `parse_meta 38.57 → 19.20 ms` `2.01×`,
`parse_art 51.20 → 24.45 ms` `2.09×`), `moe_down B=32` `658.58 → 606.32 ms`
(`1.086×`, `-52.26 ms`, `24.1 → 25.4 W`, `1.03× work/J`;
`parse_meta 77.18 → 38.30 ms` `2.02×`, `parse_art 102.29 → 48.55 ms` `2.11×`),
`moe_up B=16` `238.31 → 229.19 ms` (`1.040×`, `-9.11 ms`, `17.2 → 18.8 W`,
`0.95× work/J`; `parse_meta 17.87 → 12.96 ms` `1.38×`,
`parse_art 24.46 → 17.16 ms` `1.43×`), `E2M1x2_512` `moe_down B=16`
`940.91 → 924.61 ms` (`1.018×`, `-16.30 ms`, `47.1 → 49.1 W`, `0.98× work/J`;
`parse_meta 15.20 → 8.49 ms` `1.79×`, `parse_art 26.24 → 12.97 ms` `2.02×`),
and `E2M1x2_896` `dense B=1` `713.76 → 706.83 ms` (`1.010×`, `-6.93 ms`,
`20.0 → 20.2 W`, `1.00× work/J`; `parse_meta 8.13 → 5.65 ms` `1.44×`,
`parse_art 11.00 → 7.91 ms` `1.39×`).

**The fused window body is an NVPTX path, and a ROCm build takes the
reference (2026-09-13, #472).** `window_viterbi._build`'s `_mul` is
`tl.inline_asm_elementwise("mul.f32 …")`, written that way so the NVPTX
backend cannot contract the multiply into the add that consumes it; the
Triton JIT has no register class for the `"f"` constraint on AMDGPU and
aborts the process with `couldn't allocate output register for constraint
'f'`. That is a backend fatal, not a Python exception, so a caller cannot
catch it. `fused_available()` therefore answers `False` whenever
`torch.version.hip` is set -- the device *type* cannot answer this, because a
ROCm build spells HIP as `torch.cuda`, the same reason the platform table
above keys on `backend` rather than `device.type`. The encoder then runs the
reference Viterbi with no environment variable in the decision. Measured on
gfx1201 (RX 9070 XT, ROCm 7.2.4 / Triton 3.7.0) against GB10 on one
`TESSERA_BF16_K1_R1792` unit: the weights-only wire is byte-identical across
the two ISAs. Re-measured 2026-09-13 with **both boxes on this same commit**,
each taking its own default path (#472's disposition, PrismaBuild
`1b83796224a4` on wsl-gpu and `03754b58a001` on sparklina): blob
`873af26a17ebcec669295a2d...`, 2 788 066 bytes, `cmp`-identical, and
`encoder_fixture_id()` `03bbc5b1c56d55e1...` on both. The reference path costs
wall clock and nothing else: 30.1 s warm on gfx1201 against 3.14 s warm on an
otherwise idle GB10 -- **9.6x**, or 104 k against 1.00 M parameters per second
on a 3 145 728-parameter unit. The 3.5x first recorded here came from sparky,
whose PrismaBuild box window read 79.9 W mean GPU power during that encode
against 37.3 W on the idle sparklina for the same unit -- that box was carrying
other GPU work, and the idle figure is the one to plan with. Receipts, and why
no power reading exists on the AMD box:
`docs/measurements/tessera-gfx1201-master-pair-2026-09-13.md`. A Hessian-aware
wire is **not** byte-identical across them, and the reason is upstream of the
encoder: see `docs/measurements/tessera-gfx1201-hessian-divergence-2026-09-13.md`.
A HIP `_mul` is lane work under #481, and porting it requires re-running the
fused-vs-reference bit-identity check *on* gfx1201 rather than inheriting the
GB10 result. (#460 minted contract v24's AMD cells and closed with #474; the
kernel port was never part of it, so it carries its own issue.) Status
2026-09-19: the HIP spelling exists -- `window_viterbi._mul_asm` answers
`("v_mul_f32 $0, $1, $2;", "=v,v,v")` on a ROCm build and the NVPTX pair
otherwise, selected at build time -- but wsl-gpu was offline (stale offer,
`DESKTOP-P5UOGNJ invalid timestamp`), so no gfx1201 compile or identity
receipt exists and `fused_available()` still refuses HIP. The guard's removal
is gated on that receipt, not on the spelling; a wrong guess in the spelling
can only break the deliberate verification run, never a default encode.

### 3.2 Exact campaign unit intake (explicit, not a serving qualification)

`python -m tessera.producer_plan` reads source headers and an explicit
stack plan, then calls the exporter's existing expert planners. Its JSON names
the physical source tensor, logical tensor, source slice, expert, canonical
role and both unit/group dimensions. PrismaQuant can invoke this producer tool
without importing the serving runtime or restating its expert grammar. Source
tensor names retain their actual suffix; logical tensors include `.weight`,
and allocation/cache keys remove exactly that suffix via `ActivationSource`.
The public installed-package API is `tessera.producer_plan.producer_projection`
and its JSON contract remains `tessera.expert_projection.v1` (Refs #871).
The experiment entry point is removed, not shimmed: an installed producer needs
neither this repository's `experiments/` directory nor PrismaQuant/PrismaBuild
checkouts. Producer source/package selection remains explicit; this packaging
cutover does not qualify a serving runtime or change a consumer's runtime pin.
The real-geometry API/CLI regression binds its subprocess to the parent-loaded
producer package root before changing cwd (Refs #881). Source-tree runs select
their snapshot; installed qualifiers select their installed package, with no
experiment/sibling roots inherited and child refusal stderr retained.

The producer tool hashes source shard bodies by default. Its optional
`--source-digest-cache DIRECTORY` passes an existing trusted `SourceDigestCache`
to `source_identity` and writes that cache's receipt under `source_digest_cache`
in the projection JSON. Without the flag, the output is unchanged. The cache
library owns directory, fingerprint, quiescence, mutation and corrupt-entry
checks; config, auxiliaries and complete header coverage are still read.
A reuse receipt names previously fenced shard digests, not a fresh body read
by this process, and confers no serving or campaign qualification.
The CPU regression in `tests/test_tessera_producer_plan.py` compares the
serialized public projection byte-for-byte across uncached, cold-cache and
fresh-instance cache-hit calls, and checks that only shard-body hashing is
elided. CLI receipts deliberately remain separate from that projection.

`tessera.cached_unit` seals original dtype/shape/weight bytes, the actual
per-unit Hessian plus capture identity and full activation settings, resolved
recipe, encoder behavior/source identities, and the whole blob digest.
Its `encoding_input_identity` is shared by dense and projected campaign
callers; `unit_input_identity` adds the producer's explicit expert projection.
Both take the unit's serving `structure` and stamp
`export.served_recipe(grid, q256, structure)`; without one they stamp the
research `wire_recipe` spelling unchanged (tessera#662).
Both use the same unit-record construction and wire verifier. Expert export
requires the projected identity; dense export uses the common encoding identity.
Both require exact field equality against freshly supplied source and capture.
For immutable bytes, the verifier keeps the parsed container while its
`AcceptedUnit` handle lives. The accepted-wire reader checks the handle and
the bytes object against private verifier state. It isolates the checked
metadata from caller changes and shares the immutable plane bytes. The reader
discards the binding if decode fails. Dense export releases the handle when
decode ends, including on failure.
`ObservedWire` computes SHA-256 and binds the digest to the exact immutable
bytes object. The verifier can reuse this digest and still checks the receipt,
identity, container, and planes. Both capabilities keep their bindings private
to the loaded Tessera namespace. They trust Python code in the process that
can inspect closures, replace functions, or change shared enum constants
such as scale kinds.
`tessera.export_serving --cached-expert-units MANIFEST` requires exact
coverage of the planned experts and the full source checkpoint seal. It
checks those receipts against the actual source slices and capture, validates
wire geometry/rates/profile/reach/encoder identity and complete plane extents,
and wraps accepted blobs in
`pack_fused` unchanged. Their original unit-id spelling is preserved. A
missing selected rung, including an interpolated rate with no measured blob,
refuses; this intake has no encode fallback. `--cached-units MANIFEST` uses
that same bundle and verifier for the complete planned dense-plus-expert roster.
It frames each verified dense original into its declared fused role and records
its original blob SHA.
Whole dense units keep their original keys and receipts.
Each row slice uses `tensor.weight[start:stop]` as its cache key and wire unit ID.
The start row is inclusive and the stop row is exclusive.
The slice receipt binds the parent tensor, row counts, offset, sliced weight, parent Hessian, grid, and rung.
A static activation contract also binds the served module's fp32 input scale.
Scale-free slices omit this field and skip the donor scale comparison.
The exporter refuses padded source roles and requires a fresh output directory.
The two cache flags are mutually exclusive.
The paired `--cached-producer-package PATH` and
`--cached-producer-source-sha256 SHA` option is available only with one of
these cache modes. It derives `expected_identity` from the original producer
package loaded under a source-sealed namespace, so harmless subsequent
serving changes cannot rewrite or invalidate a historically correct encoder
source receipt. The original producer verifies source/H/settings/recipe and
wire, then the current package verifier checks the same bytes and current
planning still applies its full serving/research decoder gate. Unknown,
incomplete, modified or escaping producer sources refuse; no source seal
field is overridden and no fallback re-encodes a missing unit.

For packed expert plans, `--hessian` is accepted only with complete
`--cached-units` intake. The existing producer projection supplies each logical
expert tensor and source slice; its exact logical H key, column geometry,
actual source/H bytes and full calibration settings must match the cached
receipt. The physical stack key is never an H fallback. Bounded canonical
references use `ActivationSource.from_capture`; since tessera#497 the cached
intake takes each unit's H identity from the document's sealed commitment
after one witness unit is authenticated both ways (`--cached-hessian-identity
committed`, the default), and `digested` authenticates one source payload per
logical H lookup without retaining earlier H tensors. The manifest's
`cached_units.hessian_identity` block says which. Legacy
`.pt` captures retain their eager reader. A missing dense or expert cache entry
refuses complete coverage; no unit is re-encoded. Packed-H exports without
`--cached-units`, including expert-only cache mode, continue to refuse before
encoding. This CLI exception changes no producer package source seal.

These are producer evidence and tests only. They do not promote a recipe,
open an eligibility cell, or replace the source-matched served measurements
required for the PrismaQuant campaign bridge.

### 3.3 The native decode is held to the reference — in tests, since the A4 retirement

**Historical (until 2026-09-16).** The NVFP4 route was the one route whose
decoder reached generation unchallenged: the FP8 and BF16 routes have always
decoded once at load and refused on inequality with
`tessera.decode.materialize_*`, while the span-2 route prepared the module and
returned (tessera#130). From then until the A4 retirement,
`ops.prepare_tessera_module` decoded the module once through the same native op
the forward ran and held both uint8 planes to what
`tessera.stock.materialize_stock` writes for the same roles on the moved LUT
tables and the shared global (`_torch_fallback_tile`) — `torch.equal`, no
tolerance, because the reference is bit-exact. A difference refused the module
at load naming the vLLM prefix, the role, how many bytes of how many differed,
and the first differing tile (row, role row, group-16 column block)
(`_require_reference_agreement`, `src/tessera/serving/ops.py`).

**What replaced it.** The A4 lanes decode the compact loader's packed planes
in-kernel (`tessera.kernel_a4`: `a4_span2_gemm` dense,
`a4_span2_grouped_gemm` routed), and the whole-weight expansion —
`serving/ops.py`, `csrc/tessera_nvfp4.cu`, the decode custom ops, the
pure-torch fallback and the load-time cross-check — is retired. Holding a
decoder to the reference moved from a load cost to a **test obligation**:
`tests/nvfp4_reference.py` keeps the stock pair as a test asset (no serving
code), and the A4 lane suites plus
`tests/test_span2_start_state.py`/`tests/test_lane_planes_refusals.py` hold
the native decode and `slice_unit`'s row property to it under PrismaBuild.
The retired production functions have no production callers or package
imports; the independent oracle (`tessera.stock.materialize_stock` +
`scaled_fp4_quant` + `torch._scaled_mm`) stays under tests and experiments,
which is where it was already the A4 owner's contract. Loading no longer
spends a per-module reference decode, which is what
`NATIVE-ACCEPTANCE`'s startup clause required.

**The dense FP8 and BF16 routes now serve a compact native lane, and that
lane does NOT decode the reference at load.**  The startup cost §3.3 measures
elsewhere is exactly what `NATIVE-ACCEPTANCE` forbids on a routed load: the
compact reader (`unit_artifact.parse_unit_metadata`) validates structure,
digests, canonical padding, sub-byte slack, profile, rates, geometry, plane
ranges and the shard record, and `compact_prep` repacks the rank-local planes
from the packed bits -- no expanded parent, no `materialize_*` call.  The
window BODY repack (`compact_prep._repack_window_compact`) has two executors of
the documented tile-word layout: `kernel_wire.window_repack_stream_cuda` on
CUDA (held against the bit-level oracle at `tests/test_compact_loader.py`'s
rates) and, on `device="cpu"`, the torch-free NumPy
`window_repack_cpu.repack_window_stream_cpu` (tessera#2567, held against an
independent bit-level oracle across rates 1..14 in
`tests/test_window_repack_cpu.py`), so `prepare_window_compact` and
`prepare_window_lut_compact` run on any CPU host with torch and NumPy without
importing `triton` or `vllm`.  The reference decoders stay in the tree and are the
**test oracle**: the dense
lane's equivalence (decoded codes/scales, both families, M tails, TP cuts
with history, actual wires) is held by PB-run tests
(`tests/test_window_gemm.py`, `tests/test_compact_loader.py`,
`tests/test_serving_native_window.py`), by the reachability proof that no dense
serve can reach a materialiser -- `create_weights` /
`process_weights_after_loading` / `apply` are the roots and no retired symbol
is reachable from them (`tests/test_dense_prefill_native_closure.py`) -- and by
a device crosscheck of the production load path at prefill shapes, M
0/1/8/9/17/64/129/512 on TP1 and both TP2 cuts, against the retained
reference product (`tests/native_dense_prefill_cross_check.py`, run directly
in the pinned image because it drives vLLM).  The crosscheck's fixtures are
keyed by TREE rather than by family, because one family has more than one
artifact: the small modules the lane landed against and layer 0 of the
canonical-census first-artifact exports (`a8`/`a16`, `merged-b426d18893`,
gate_up `24576x4096` with `gate_proj`/`up_proj` at 12288 rows each and down
`4096x12288`, both at `q256` 1024) stay selectable side by side, and each tree
is read through its single index-mapped shard rather than whole.  The retained
`prepare_tessera_fp8_module`/`prepare_tessera_bf16_module` preparations keep
their own load-time agreement for the reference path.  The lane stamps
`native_window_gemm_f16` for FP8 below `sm_89` and `native_window_gemm` for FP8 from `sm_89`.
For BF16, it stamps `native_window_gemm_bf16`, which identifies the FP32 row-scale epilogue.
The census uses these stamps to distinguish the native arithmetic paths from each other and from `torch_window` and `window_gemv`.

**The launch table was wider than the dispatch for these two routes, and is
not any more (tessera#538, contract v31).**  The window-GEMV specialisation is
still in the tree and still has its own tests, but nothing in
`src/tessera/serving/` prepares or dispatches it (`fp8_gemv.prepare_fp8_gemv` /
`streamed_apply`, `bf16_route.prepare_bf16_gemv`), so its materialising prefill
branch -- decode a `[rows, columns]` tile per forward past `GEMV_MAX_M`, then
`torch._scaled_mm` / `torch.mm` -- is reachable from a test and from nothing
else.  `scheme._window_launches` published that branch and the materialised
tile as launches of both window routes, and the packaged `lane_eligibility`
cells derive `executes` from that table, so a reader keying reproducibility on
`executes` read a wider set than the binary can make.  The affected cells were
the four `tessera_e4m3_k1_dense_sm121_*` and the
`tessera_bf16_k1_dense_{sm121,gfx1201}_{decode,batch}` -- which is why the
2026-09-13 re-stamp above, `torch.mm` / `torch_window` for the two AMD cells,
describes the dispatch as it stood before this lane landed.

Both went on 2026-09-17: `ROUTE_LAUNCHES` carries only the native GEMM for
`TESSERA_FP8`/`TESSERA_BF16` dense, and the eight cells are withdrawn.  The
dense attested launch set for those two routes was then EMPTY -- the one launch
they make was experimental -- which is why the answer was a withdrawal and not
a re-tag, and why `validate_serving_contract` refused any dense cell either
route might be given before a census of the native GEMM existed.  WHAT THAT
COST, stated rather than buried: those rungs stopped being `device_qualified`,
so a consumer reading the contract for what the runtime executes there read
absence. It was not an export refusal -- the dense branch of
`scheme.refuse_unserveable_wire` reads the format row's reader range, not the
cells -- and saying otherwise would be the same kind of unread claim this issue
is about.  WHY THE DRIFT WAS INVISIBLE: the
table was checked against `fp8_gemv.census_expected` and `decode_is_gemv`, a
second table in a module `fp8_route` does not import, so the check agreed with
a dead lane.  The tie is now to the live `apply` through each route's
`DENSE_LAUNCH`.

**The cells came back on 2026-09-21 (tessera#545, contract v34), for the one
launch and nothing else.**  Four censuses on the `sm_121` `serve_image` put all
112 declared modules on `tessera::window_gemm_dense` / `native_window_gemm` in
both regimes and both residencies, for `TESSERA_E4M3_K1` at `q256 1024` and
`TESSERA_BF16_K1` at `q256 1792`
(`docs/measurements/tessera-window-gemm-census-2026-09-21.md`), so the pair left
`scheme.EXPERIMENTAL_LAUNCHES` and four dense cells
(`tessera_{e4m3_k1,bf16_k1}_dense_sm121_{decode,batch}`) name it.  The dense
attested launch set for those two routes is a singleton again.  WHAT IT DOES
NOT SAY: `execution_modes` is `["eager"]` -- the census tool does not support
compiled dense launch agreement, whose trace combines launches as `a+b` -- the
grade is `route_only` on all four because no KL arm was run, and the gfx1201
BF16 cells stay withdrawn because no ROCm census of this launch exists.  The
#104 guard could not be spelled as a lane here, since the native GEMM carries
`lane: None`; the arms ran `--require-decoder native_window_gemm` instead, and
the ambiguity #104 exploited does not exist on a route whose admissible set is
one launch.

Historical record: contract v37 withdrew the v34 BF16 epilogue cells after
the old folded arithmetic entered the dense route. Its
`native_window_gemm_folded` identity described one BF16 conversion per weight
before the dot. The earlier profile and receipts remain historical records
in `docs/measurements/tessera-window-gemm-folded-profile-2026-09-25.md`.

Contract v59 returns to raw-value dots and FP32 row-scale epilogues under
new BF16 identities. Dense and grouped paths share that arithmetic. Their
one-expert identity check compares actual kernel outputs. A new served census
must qualify these identities; no old receipt transfers automatically.

**The ROUTED window lane serves the same way, and is likewise a candidate.** A
routed stack reaches the compact intake through ONE predicate,
`moe_route.compact_window_lane`: `TESSERA_E4M3_K1` (FP8) takes it at every
world size, and so does `TESSERA_BF16_K1` since tessera#609, with or without
an explicit research-selected config (whose own TP1/TP2 contract,
`_require_research_parallel_contract`, is config acceptance and not device
qualification). Both families apply row scales in the FP32 epilogue.
Without the shared compact reader nothing takes the lane: FP8 keeps its
materialising branch and a production BF16 stack is refused by name at
construction, because there is no materialising BF16 expert path.  A family
this builder does not serve is answered False rather than admitted through
this lane.  The lane
runs one
`scheme.parse_compact_tessera_expert_blob` per projection -- into a
preallocated per-expert axis (`native_window_moe.WindowUnitAxis`) and applies
the two-stage grouped kernels (`window_gemm_grouped`, wrapped by
`native_window_moe.NativeWindowMoE`: gathered routed rows in, activation, down
projection, routing weights, routed output only). The loader's BODY transfer
is staged through one reusable CUDA buffer per routed stack for both the
repacker and rank-local row-history read; the buffer is released when that
stack finishes loading (tessera#626). This is the same caller-owned
`_plane_u8` mechanism the A4 intake uses, with the same-stream copy/consume
order and no change to prepared packed planes. The repacker also passes that
scratch owner into `window_repack_stream_cuda`, whose `_plane_words` helper
reuses the word-reversal source and destination buffers. The activation is `silu`
with the model's SwiGLU clamp (`swiglu_limit` / vLLM's `gemm1_clamp_limit`)
reproduced on the fp32 accumulators -- gate saturated at `+limit`, up branch at
`+-limit`, the arithmetic vLLM's own `silu_and_mul` performs; `swiglu_alpha`,
`swiglu_beta` and another activation still refuse. The compact route stamps
`native_window_moe_compact_f16` for FP8 below `sm_89` and `native_window_moe_compact` for FP8 from `sm_89`.
For BF16, it stamps `native_window_moe_compact_bf16`.
All three stamps use the `tessera.native_window_moe.NativeWindowMoE.__call__` symbol.
Contract v38 qualified the older compact pairs on a TP1 eager census.
Contract v59 withdraws the BF16 cells and their rung stamps after the
epilogue cutover. The E4M3 receipts remain unchanged. The new BF16 identity
has a TP1 census in v68 on IMG-N, but no TP2 qualification. The shared-expert combination
remains the runner responsibility (`SharedExpertsOrder.NO_OVERLAP`).

**Since 2026-09-28 the routed window stack has a SECOND adapter behind the
same attribute, and it is the default (tessera#640, contract v42).**
`PackedWindowMoeBundles.adapter` asks `routed_fused.fused_routed_window_
supported` whether the loaded stack is one the fused lane serves -- every
column at a rate in `ROUTED_LANE_RATES` (1..8 since contract v49; 1..6 at
v45-v47, tessera#694; rate 4 everywhere before it), `window_bits` 14, window body, channel plane, no
decoration, the E4M3 quantizer native, `intermediate % 64 == 0`, `hidden % 128
== 0`, the predicate `native_extensions[].lane.requires` publishes
(`column_rates` for the wire, `column_rates_routed_moe` for this launch) -- and builds
`tessera.routed_fused.FusedRoutedWindowMoE` when it is, the compact
`NativeWindowMoE` otherwise, logging the refusal reason at INFO.
`TESSERA_ROUTED_FUSED=0` keeps the compact adapter for every stack. The fused
lane is ONE persistent, warp-specialised CUDA kernel
(`serving/csrc/routed_fused_window.cu`, JIT-built once per window family as
`tessera_routed_fused_{e4m3,value}`): 256 producer threads decode the window
words into raw BF16 values (value family) or exact E4M3-to-F16 values.
Both families keep the row scale for the FP32 epilogue. B tiles reside
in shared memory, eight consumer warps run `mma.sync m16n8k16`, and work
items -- (expert, 128-column block, 64-route superblock) triples -- are
claimed through a device counter the caller zeroes in-stream, so the grid is
the SM count, no host synchronisation happens, and a CUDA graph captures the
forward (the counter reset is inside the captured region). Gate and up read
each routed activation once and the SwiGLU epilogue (bf16 gate/up, fp32
clamp and `silu * up`, one bf16 rounding -- the stock placement) writes the
`[routes, I]` activation directly; the same kernel then runs the down
projection into route-sorted bf16 rows, weighted by the routing weight, which
`token_sum_kernel` reduces per token in a FIXED order. The reduction is
therefore deterministic -- two runs are bitwise equal, which the compact
adapter's `tl.atomic_add` and the A4 lane's `index_add_` do not guarantee --
and `tests/test_routed_fused_window.py` holds two runs and a twice-replayed
graph bitwise equal to eager. Every weight is decoded once per tile and
reused across up to 64 routes; the compact Triton kernel re-decodes per
`block_m`. The lane stamps its OWN identity, never the compact one:
`(tessera.routed_fused.FusedRoutedWindowMoE.__call__,
native_routed_fused_window)` for FP8 and `(..., native_routed_fused_window_bf16)`
for BF16. `moe_route` reads each adapter identity, and the forward uses its own
`torch.profiler` range (`tessera_routed_fused_window`), never the compact
adapter's. Both pairs sit in `scheme.ROUTE_LAUNCHES` as the first
LANE-BEARING rows since v31: each names the extension it needs, so
`_validate_cell_executes` derives the fused pair only at a rung the
extension's own `lane.requires` admits (`contract._lanes_a_rung_reaches`,
which since v45 reads the cell's structure: a routed cell reaches the lane only
where every rate of the rung is in `column_rates_routed_moe`, a dense cell
wherever every rate is in `column_rates`). The compact rows and opt-out described here belong to the former dispatcher.
The required native class route replaces that dispatcher; the census receipts below keep their historical scope.
A TP1 eager resident route census of the rate-4 u1 stub B on the GLM serving image
(`experiments/results/glm53_u1_stub_b_fused_tp1_eager_census.json`, replayed
by `tests/test_glm_u1_census_cells.py`) recorded the fused pair on the q256
1024 E4M3 and BF16 stacks and the compact pair on the three mixed-rate E4M3
stacks, both regimes, `problems: []`; on that receipt the four window routed
cells name the fused pair beside the compact pair, with `requires_serve_flags`
unchanged, and `scheme.EXPERIMENTAL_LAUNCHES` is empty again. A build that
cannot compile the extension is the published `when_unavailable` case:
`adapter()` builds it at construction, and a build failure is logged and
answered with the compact adapter, so the substitute the table names is the
one the code makes. The oracle, profile, NCU, census and bench receipts are
recorded in `docs/measurements/2026-09-28-routed-fused-640.md`.
The E2M1 family now has its own native serving owner, described below.
Historical span-2 measurements do not qualify that replacement route.

Contract v64 withdraws the current FP4 activation attestations.
The v61/v62 gaps remain reserved for PR1046 and PR1028.
Source approval remains separate from native arithmetic, D41 and serving qualification.

**Native fused E2M1 serving (contract v63, Refs #750).** The NVFP4 route admits E2M1x2
WINDOW L14 over LUT16, with group-16 UE4M3 scales. Dense and routed exports
use the same served recipe. Pure pair widths 1 through 8 correspond to
q128 through q1024. The research recipe and explicit TCQ encoding stay
available, but the production route has no TCQ compatibility path.

Contract v71 requires each WINDOW reader to publish `allowable_rungs` (#1805).
The E2M1x2 rule admits q128 through q1024 in steps of one on its span-1 LUT16 L14 wire.
A pair encodes two weights, so the column rates bracket q256 / 128.
The four IMG-G cells cover only R896, where the run table is `[7]`. Their grade is `route_only`.
[E2M1 decode sweep](measurements/2026-12-02-e2m1-window-run-tables.md)

**Per-platform arithmetic identities (contract v78, #1841).** Each `lane_eligibility.platforms` key is bound to its declared device architecture via the shared `arithmetic_models` token rules (`cuda_capability_token` requiring `major >= 1`, `0 <= minor <= 9`, and `key == f"sm_{major}{minor}"` for CUDA; `GFX_ARCH_RE` requiring `gfx[0-9a-f]+` and `key == gcn_arch` for HIP), and may publish `arithmetic_identities` mapping every payload family to distinct registered IDs from `tessera.arithmetic_models.ARITHMETIC_MODELS` (re-exported by `tessera.fp4_arithmetic`) valid for that `(platform, family)` (refused for unknown, cross-platform, cross-family, or unbacked entries). In contract v78+, every non-`sm_121` cell (exempt platform derived from `ARITHMETIC_MODELS[NVIDIA_SM121_MXF4NVF4].platform`, whose key is fixed to `cuda` `[12, 1]` by `_validate_platform_entries`) must declare a platform-backed `arithmetic_identity` and an explicit `evidence.arithmetic.silicon_receipt` (`schema`, `arithmetic_identity`, `receipt`, `sha256`), validated unconditionally by `validate_serving_contract` and verified against the referenced receipt payload on disk by `check_arithmetic_receipts` (which skips only cell-referenced silicon receipts in the summary-records scan, raises a named `ValueError` on missing `records`, and refuses closed on any RDNA `silicon_receipt` unless the caller supplies `expected_rdna_source_sha256`, which `tests/test_cell_evidence.py::test_tree_arithmetic_receipts` passes from `tests/csrc/check_rdna_wmma_arith.source_sha256()`).

**Activation operators (contract v72).** The `activation_operators` registry describes two
operators for each quantized family. A format lists compatible IDs in `activation_contracts`.
The v72 reader also checks each activation field that an older document supplies.
The format's singular `activation_contract` field selects the legacy default. A platform lists its implemented IDs by family.
The operator registry and `supported_quant_methods` describe compatibility.
A serving qualification claim requires a matching cell.
The BF16 route passes its input through unchanged. The registry lists only quantized operators.
The identity pass-through has the ID `bf16_unquantized`.

| Weight grid | Legacy activation under `tessera` | Two-term activation under `tessera_activation_v1` |
| --- | --- | --- |
| E2M1x2 | `e2m1_group16_ue4m3_static` | `e2m1_group16_ue4m3_dynamic_t2` |
| E4M3 | `fp8_per_token_dynamic` | `e4m3_per_row_unfloored_t2` |

**Checkpoint selection (contract v74).** A quantized entry in
`tessera.serving_plan.v1` can set `activation_contract`. Fused q/k/v and gate/up
members must agree. Each routed stack selects one operator for both GEMMs.
Before encoding, the exporter checks the resolved ID against each platform's
`activation_contracts` for the payload family. If no platform lists the ID, export
requires `--allow-unserveable`. The manifest records the target, operator ID and
reason in `serving_gate.unserveable_overrides`.
The exporter writes the resolved ID into the module manifest and the config group.
The loader supplies the family's legacy ID when an older scheme omits the field.
The compile identity includes the SHA-256 digest of the sorted mapping from checkpoint targets to activation operators.

A checkpoint that selects either T2 operator uses the vLLM quantization method
`tessera_activation_v1`. T1-only checkpoints use `tessera`. vLLM registers both
names with `TesseraConfig`. A reader registered only for `tessera` rejects a T2
checkpoint. The resident WINDOW NVFP4 methods accept the dynamic T2 ID on CUDA sm_121.
The resident dense WINDOW FP8 method accepts `e4m3_per_row_unfloored_t2`.
Resident routed FP8 uses this operator at TP1 on SM121 and requires `native_library=tessera_regdirect_routed`.

Cached export verifies the same original weight and calibration identities for
both choices. Changing only the activation contract reuses every dense
`.wire_bytes` and expert `.wire` payload. Static NVFP4 writes one FP32
`trellis_input_global_scale` per dense module and one `input_global_scale` per
expert projection. Dynamic NVFP4 omits these tensors and their donor requirements.
If the source checkpoint contains a scale with the same name, the exporter
takes the static value from the calibrated donor or omits the dynamic sidecar.
For the same weight layout, each dense rank keeps one FP32 weight multiplier per
role and saves the shared 4-byte activation scale. Each routed rank keeps its
weight globals and saves two FP32 activation scales plus three FP32 ratios per
expert. The manifest prices the same tensors that the serving methods retain.

Legacy FP8 computes its row scale over the K columns on each TP rank.
Both T2 operators take a full logical K row and quantize its FP32 residual for term two.
Each active row receives both terms. A K-sharded implementation needs the full-row peak
for each term, including values on remote ranks. NVFP4 returns packed low-nibble-first
codes, linear group-16 UE4M3 scales and one FP32 quantization multiplier per term and row.
FP8 returns E4M3FN codes and unfloored FP32 dequantization scales.
`two_term_fp8.dequantize_e4m3_two_term` reconstructs the FP32 row for PACT's input error.
Projection replay keeps both terms separate.

The dense FP8 WINDOW route selects `e4m3_per_row_unfloored_t2` from resident checkpoint metadata.
Each rank must see all input columns. An output-row shard can start inside the wire.
The loader refuses input-column shards, decode-once prefill, and roles that the fused library cannot serve.
The functional op `tessera::fused_window_dense_t2` quantizes one BF16 input for all roles.
Both E4M3 libraries compile the same row quantizer source as the standalone extension.
The native E4M3 MMA library reports `native_fused_window_dense_e4m3mma_t2`.
The FP16 instruction library reports `native_fused_window_dense_t2`.

Each 16-row MMA tile holds eight logical rows. Its two halves accumulate the high and low dots against the same weights.
Split-K stores both FP32 dots and sums each in split order.
The epilogue scales the high dot, adds the scaled residual with one FP32 FMA, and applies the weight scale before BF16 rounding.
A finite zero residual contribution preserves the high product's signed zero.
T1 and T2 retain the same weight tensors for a given library. The dense manifest omits the fused table, start flag, run pair and block descriptors.
Both T2 launch pairs remain experimental pending served quality and throughput measurements.

The normative NVFP4 T2 epilogue for two active terms is
`__double2bfloat16(double(d0)*double(w)*(1.0/double(a0)) + double(d1)*double(w)*(1.0/double(a1)))`.
Here `d0` and `d1` are term dots, `w` is the weight scale, and `a0` and `a1` are activation multipliers.
An absent term contributes zero. The FP32 interval path must produce the same BF16 bits.

The `tessera.activation-quantizer.v3` block retains v2 static tables.
Each T2 operator has one receipt per platform and backend, across images.
CUDA receipts bind an `sm_<digits>` platform to the measured `compute_capability` and a CUDA operator.
ROCm receipts bind a `gfx<hex>` platform to the measured `gcn_arch` and a ROCm operator.
The ROCm FP8 T2 operator is `tessera.rdna_quant.e4m3_per_row_unfloored_t2_packed`.
A ROCm v3 receipt can set both `generated.image` and `generated.vllm` to
`null` when the platform's `serve_image` is `null` and every contract uses
`row_terms_v1`. Each platform can have one bare-metal receipt. Image-backed
receipts require an image digest and a vLLM version.
For ROCm receipts, `generated.driver` records the `amdgpu` driver version or
the host kernel release.
`generated.generator_sha256` is the SHA-256 of
`experiments/attest_activation_quantizer.py`. The measurement helpers are in
`experiments/activation_row_terms.py` and `experiments/static_nvfp4_attestation.py`.
The digest does not cover these modules.
Use `verify --verdict-json PATH` to record the verification status, exit code,
scope, vector count, matches, and differences. The status is `pass` for a
match, `fail` for a mismatch, or `error` if verification cannot complete.
The `row_terms_v1` vectors encode inputs as flat row-major four-digit BF16 words.
Each term carries contiguous logical `codes_hex` and one eight-digit `row_scale_f32_bits` word per row.
NVFP4 adds `group_scales_hex`. Each vector names the backend, op and SHA-256 of the loaded library.
Verify with the retained library. Rebuilding in the same image can change the SHA-256.
Order 2 retained its libraries under `/mnt/shared/flux-jobs/prismaquant-tessera-order2-cLYRKw81/extensions/`.
Order 4 retained the v73 NVFP4 library under `/mnt/shared/flux-jobs/prismaquant-tessera-2189-MSrSyDaU/extensions/`.
Contract v75 publishes bare-metal ROCm FP8 T2 (`e4m3_per_row_unfloored_t2`) receipts for `gfx1151` and `gfx1201`, and retained both compiled libraries under `/mnt/shared/flux-jobs/rocm-v3-attestation-20261202/libs/`.
The generator publishes single rows, their ordered batch and the batch with padding at both ends.
It also compares reversed, split and padded batches with the single-row outputs.
A GB10 produced eight NVFP4 vectors and nine FP8 vectors. The `gfx1151` and
`gfx1201` captures each produced the same nine FP8 vectors, with bit-identical
terms across all three devices. For the BF16 row starting with ±2⁻¹³³, the
FP8 high scale has bits `00000092` and the first two codes are `7efe`.
The low scale has bits `00000000` and the first two codes are `0080`.
A device-vector receipt qualifies the quantizer at its measured scope. Serving cells require separate launch evidence.

Cell lookup resolves an omitted activation ID to the family default and an omitted graph mode to `none`.
A graph request requires `full_replay`. Nondefault operators and full replay add their names to the cell ID.
Contract v73 publishes the stock NVFP4 T2 override in `stock_activation_overrides` (#2189).
The table mirrors `ext.STOCK_ACTIVATION_OVERRIDES`.
Each entry names the checkpoint's `stock_quant_method`, activation operator, stock target, loader and evidence.
The `qualified_runtime` object names the measured platform, immutable image and SHA-256 of each inspected Python module.
The installer checks the four source files. Weight preparation checks the device. The image reference identifies the measured environment.
The stock method, operator, runtime and library prefix together identify an override.
An optional library specifies its source, prefix, basename glob and match rule. Its optional `library.source_sha256` holds the lowercase SHA-256 of the source.
Distinct activation scopes can share the same library declaration.
The validator checks for filename collisions across all three library registries.

The required library is `tessera_routed_fused_e2m1`, built from
`serving/csrc/routed_fused_window.cu` for sm_121a. It uses the block-scaled
FP4 instruction `mma.sync.kind::mxf4nvf4.block_scale.scale_vec::4X`
with E2M1 operands, UE4M3 group scales, and FP32 accumulation.
T1 preparation copies the activation global and checks that each FP32 weight global / activation global ratio is finite and positive.
Each routed E2M1 launch creates its own zero counter on the caller's stream; the adapter retains no persistent counter table.
The BF16, E4M3 and E2M1 SwiGLU clamps preserve NaN in either projection.
The decoder reads the packed WINDOW words directly; no whole-weight stock
tile or generic FP8/BF16 substitute exists on this route.

Dense T1 intake prepares `DenseE2M1Role` objects. The forward quantizes the
activation once, then calls `dense_forward_quantized` for each role.
Dense preparation checks the column order within each rate run. Each role writes into its own output view, including empty batches.
The roles retain separate LUTs and share one frozen four-byte activation global for quantization and all epilogue ratios.
The shared `scheme.e2m1_shape_reason` rule checks whole and rank-local
geometry before costly preparation. K is a multiple of 64 and at least
256. Dense rows are a positive multiple of 32. Routed gate/up rows are a
multiple of 128; down rows are a multiple of 256. Gate/up must share a tile
stride, but their column permutations can differ. Each projection has one
expert stride; the down projection can use an independent rate.

The resident WINDOW routes select `e2m1_group16_ue4m3_dynamic_t2` from the checkpoint.
Dense T2 quantizes the full input once and shares both terms across the module's roles.
It emits `tessera::fused_window_dense_e2m1_t2` with decoder `native_fused_window_dense_e2m1_t2`.
Routed T2 emits `tessera::routed_fused_window_e2m1_t2` with decoder `native_routed_fused_window_e2m1_t2`.
Both methods require CUDA sm_121 and full logical K on each rank.
Dense output-row cuts retain full K. Dense input-column cuts and routed TP down cuts require a cross-rank collective.
The loader refuses those cuts. Contract v74 has no qualification cell for either T2 launch.

The WINDOW library implements the T2 projections for dense and routed weights.
Dense T2 serving quantizes BF16 rows with `tessera_multi_term_nvfp4` through `src/tessera/serving/nvfp4_quant.py`. Routed T2 serving uses the WINDOW quantizer in `routed_fused_e2m1.py`. Both use the FP32 residual for the second term.
Each term has one FP32 multiplier per input row and one UE4M3 scale per 16 columns.
The BF16 dense and routed wrappers compute the multipliers over the columns on their rank.
A caller that quantizes over full logical K passes the same row multipliers to each rank with its slice of codes and group scales.
Eight logical rows occupy one 16-row MMA tile. Each low term occupies the physical row eight positions after its high term.
Both partners use the same decoded weight tile and the existing activation ring.
A 64-row superblock holds 32 logical routes. A partial superblock executes both terms for each active row.
The rate-8 gate/up launch still requests 93,648 bytes of dynamic shared memory.

The consumer multiplies each FP32 dot by its role's weight global and the reciprocal of its term's row multiplier in FP64.
It processes one accumulator fragment at a time to keep the FP64 epilogue in registers.
It adds the terms before direct BF16 rounding. Weighted down applies the route weight before rounding the route.
Split-K stores an FP32 pair per output and reduces both partners in split order before scaling.
Routed T2 quantizes the BF16 SwiGLU output again before down. Token reduction keeps its fixed route order.
Optional INT64 counters record the high and low terms consumed by the epilogue in `scaled_term`.
Dense counts each logical row. Routed counts each route once at the gate write and once at down.
The bit-exact and dense random parity tests check term staging and partner-row copies.
T2 requires finite positive weight globals and refuses static activation scales.

The native dense and routed entries derive the exact word slot from K and the tile word count.
Each expert's word slice must hold every padded tile. A tile contains 512 BF16/E4M3 weight rows or 1,024 E2M1 weight rows.
Each kernel specialization requests shared memory on the device that executes it.
All operands share that device. Vector loads and stores require aligned pointers, including 16-byte alignment for the run tables.
Writable buffers must have disjoint contents.
The work counter must hold all work items and one terminal claim per CUDA block.
An empty native dense launch makes its terminal claims and omits the split reduction.

The extension and launch rows publish the actual Python entry points.
Old TCQ cells and T4 attestations remain withdrawn. Contract v68 adds one new IMG-G T4 attestation.
Dispatch support does not prove a serving cell, D41 eligibility, performance,
or end-to-end quality. The shared qualification harness owns independent
numerical references, required populations, raw timings, and graph checks.
The current mainloop still decodes weights per 64-route superblock; this
cutover does not claim decode-once speed or the projected twofold FP4 gain.

The graph helper copies each eager output before warmup, capture and replay.
The reference snapshot must remain independent of any persistent output buffer.
The prior 192 mode-0 graph claims remain withdrawn.
New graph receipts compare independent eager snapshots.
GPU-exclusive timing rows do not establish quiet-host or measurement-class qualification.

Each current launch row declares its activation contract. Step 4 compares each module group with the launches for its declared activation contract. Older manifests use the family default.

The step-4 preflight builds the required E2M1 extension and checks its ABI before it starts an engine.
It records the actual library path and SHA256.
The dispatch qualifier admits the native WINDOW dense and routed entry points, not the retired TCQ pairs.
Historical TCQ fixtures replay original receipts outside the published contract.
Neither a build proof nor a historical replay attests the current serving owner.

The weight-space screen uses a common upper-byte budget for each unit.
A feasible TCQ candidate completes that comparison even when its byte count differs.
The receipt reports the actual byte counts, exact-match flag and remaining byte slack.
A missing feasible candidate leaves the comparison incomplete.
The measurement encoder drains the window Viterbi cache after each serialized unit.
This releases its traceback buffers without a different recipe or a new encoder default.

The dense BF16 and E4M3 kernels keep the original item order when all activation bytes and one packed N-block fit in L2.
One N-block uses `BN * tile_words * 4 / 512` bytes.
Each superblock uses `A_sb` packed activation bytes across all its terms.
When the operands exceed L2, each group contains `clamp(floor(L2 / (2 * A_sb)), 1, dense_nsb)` consecutive superblocks.
Each group visits all N-blocks, then its superblocks within each N-block, with the K split innermost.
The last group uses its actual superblock count.

**The dense identity (contract v43).** A dense Linear is the E = 1, top-1,
unweighted case of the routed lane, and since v43 the same kernel serves the
q256 1024 dense and shared-expert window modules of both families through a
`DENSE` template instantiation (`routed_fused_kernel<FP8, MODE, DENSE, SPLIT, RL, TWO>`
in `serving/csrc/routed_fused_window.cu`; host entry
`tessera.routed_fused.dense_forward`). Two things differ from the routed
case. First, decode has too few work items -- an item is 64 rows of `x` by 128
rows of the module, so a 4096 x 2048 down projection at M = 1 is 32 items on
48 SMs -- so the dense entry splits K: S work items per (row block, M block)
each write an fp32 partial of their K range and `dense_reduce_kernel` sums the
S partials in a fixed order before the one epilogue (`(acc * a_scale) *
w_scale` for E4M3, `acc * w_scale` for BF16) and the
one bf16 rounding; `dense_k_split(m, rows, cols, sms)` is the integer minimiser
of `wire * sms / min(S * items, sms) + 2 S M N 4` over `1 .. min(K/64,
ceil(sms/items))` and returns 1 as soon as every SM has an item, so prefill is
the unsplit kernel. `K/64` is `dense_split_max`, the launch's legality bound,
not a tuning choice: the producers write an item's descriptor slot when they
claim it, two items ahead of the consumers at most, and the consumers read the
slot once, at item start. So every split item keeps two K chunks
(`floor(nk / S) >= 2`), and the library refuses a larger split by name. This
is the E2M1 launch's bound on the same protocol (tessera#805). It binds on
few-row, small-K roles only, and on no GLM-5.3 role on GB10. Two runs are
bitwise equal in both regimes and a captured

one bf16 rounding. `dense_k_split(m, rows, cols, sms, fixup=)` is the split
every launch asks for. The launch shape selects the model, because each
model's range is its own launch's legality bound (#2412):
- **A split the reduce kernel sums (`fixup=False`: every one-role launch, both
  families).** `dense_k_split_bandwidth`: the integer
  minimiser of `wire * sms / min(S * items, sms) + 2 S M N 4` over `1 ..
  min(dense_split_max(K), ceil(sms/items))`, with `dense_split_max = K/64`
  (tessera#805), which returns 1 as soon as every SM has an item. This is the
  model from before tessera#778.
- **A split the kernel sums itself (`fixup=True`: the E4M3 module launch).**
  `dense_k_split_makespan`: the integer minimiser of the launch's
  makespan, `ceil(S * items / sms) * sms * (item * ceil(nk / S) / nk + c) +
  2 S M N 4` over `1 .. min(dense_fixup_split_max(K), sms)`.
  - `item` is the wire bytes of one 128-row block over K, and `c =
    DENSE_ITEM_FIXED_BYTES` is the measured per-item cost.
  - tessera#750: the last wave's idle SMs cost a whole wave, so 32 items split
    three ways, not two.

`dense_fixup_split_max(K) = (K / 32) / (STAGES + 1)` is the range of a split the
kernel reduces itself, inside every launch's `dense_split_max` bound. Every
such item keeps at least three K chunks, because
the producers run at most `STAGES` = 2 chunks ahead and write an item's
descriptor and row-scale slot (two slots, alternating) when they claim it, so a
shorter item two back could still be in its fixup. The library refuses a larger
split there, a forced one included.

The one-role launch, reduced by `dense_reduce_kernel`, takes only the
`dense_split_max` bound (`K / 64`, tessera#805): two K chunks per item, which
closes the short-item window the bandwidth model used to reach for roles of at
most 128 rows at small M.

**Superblock width (tessera#2586).** `routed_fused.superblock_rows` sets the
width of an unsplit E4M3 dense launch. On the E4M3 instruction's library
(`e4m3mma`), `auto` takes 128-row superblocks (`BM_WIDE`) wherever they cut
the superblock count: `ceil(R / 64) > ceil(R / 128)`, where `R` is the packed
rows of `x` (`M`, or `2M` with two terms). That starts at M = 65 with one
term and at M = 33 with two. The producers then decode each weight tile once
per 128 packed rows, not once per 64. A split launch keeps 64 rows, because
`dense_k_split` prices 64-row items. The f16 instruction's library (`e4m3`)
keeps 64 rows under `auto`. `TESSERA_ROUTED_FUSED_WIDE=0|1` forces one width,
and both widths give the same bits.
- Receipt: GB10 `sparklina`, Flux job `ƒ6cpJAnUhNw`, source `41a1ee44b`
  (master `1223fc248` and one commit that changes only the routed
  `route_worklist` kernel),
  `/mnt/shared/flux-jobs/tessera-sm121-lbopt/gb10/jobs/densewide-41a1ee44b-Eg2GR7/densewide.json`,
  sha256 `43d660041e6a5b0e24ca0110c9ec6c5fd2b07c0759ef694c460f67a8e3f29b3f`.
  It times one role of 2048 columns at rate 4 and 4096 or 32768 rows, with
  one and two terms, at M = 1, 16, 32, 33, 48, 64, 65, 128, 512 and 2048,
  under `TESSERA_ROUTED_FUSED_WIDE=0` and `=1`, and compares the two outputs.
  All 80 pairs are bitwise equal. In 70 of them, the two runs used 64 and 128
  rows. In the other 10 (M = 1, and M = 16 with one term and 4096 rows), K
  was split (S = 2 or 3), so both runs used 64 rows.
- `e4m3mma`: on all 22 rows where the wide tile cuts the superblock count, the
  wide tile is faster than the narrow tile by more than the spread of seven
  trials, 1.04x to 1.89x.
- `e4m3`: the wide tile is 0.87x with two terms at M = 65 and 4096 rows
  (3 against 2 superblocks, 96 against 64 items, two waves of 48 SMs at each
  width). `e4m3` is the default library only on Ampere, which the receipt
  does not cover.
- Not measured: other devices, K other than 2048, other role row counts and
  launches of more than one role.

Prefill shapes, whose items fill whole waves or whose partials outweigh the
idle tail, run the unsplit kernel under either model. Two runs are bitwise equal in both regimes and a captured
forward replays (the work counter is zeroed inside the region; the partial is
a graph-pool allocation). Second, the integration is per Linear: vLLM applies
the activation between `gate_up_proj` and `down_proj` in code Tessera does not
own, so an MLP-level fusion would have saved one bf16 round trip (about 1% at
M = 2048) for a model-forward patch and a changed census module count; instead
`native_window.PreparedDenseNativeModule` runs the module as one op
(`tessera::fused_window_dense`, a custom op like `window_gemm_dense`) into one
`[M, rows]` output, each role in its column slice. By default it launches each
role, and its reduce when split. The shared host validator borrows each plane
through `c10::ArrayRef`; the legacy entry passes a view of its live Tensor
parameter, without creating an owning vector or copying a Tensor handle.
The module entry borrows the vectors already owned by its pybind call (#913).
Under `TESSERA_DENSE_MODULE_LAUNCH=1`, one
launch on the E4M3 libraries takes the module's roles (at most `MAX_ROLES` = 8 per launch,
`routed_fused.dense_forward_roles`): their 128-row blocks are one item list that
`dense_k_split(..., blocks=)` prices as a whole, and a K split is reduced in the
kernel -- the last split of a tile to arrive (a per-tile arrival count) sums the
S partials in split order and applies the epilogue, bitwise the reduce launch's
result. The GLM KDA input module is then two launches (the counter fill and
the kernel) instead of 13. The value library launches each role, and its
reduce when split, under either setting. The lane is decided once per module at weight
load by `_decide_lane` over `routed_fused.fused_dense_window_supported` (every
column of every role at a rate in 1..8 -- rate 4 only before v45 -- rows a
multiple of 4 (`DENSE_ROW_QUANTUM`; a multiple of 128 before the N-tail,
tessera#750 WP2, so the GLM KDA input module's 32- and 64-row roles kept the
whole module on the Triton lane), columns a multiple of 32 and at least 128, window 14, the
identity column order, the family-specific table representation, a
bundle prepared with the native quantizer, and a
word-stage slot the device's shared memory holds); a refusal names its reason
(`lane_reason`, logged), `TESSERA_DENSE_FUSED=0` keeps the Triton lane for
every module, and a build failure of the library after admission is the
published `when_unavailable` substitution. For 1 to 16 input rows, the
Triton dense fallback uses BM 16 and caps BN at 32; larger batches use the
prepared BM and BN, and both schedules keep the prepared BK (GB10 parity and
ABBA timing/power receipt: `docs/measurements/tessera1447-window-gemm-small-m-2026-12-01.md`,
tessera#1447). The module
answers its own `launch_pair` (`(tessera::fused_window_dense, native_fused_window_dense)` or
`native_fused_window_dense_bf16`), which `fp8_route.apply` / `bf16_route.apply` stamp, and both
routes publish it beside the Triton pair as `DENSE_LAUNCHES`; the compile
identity (#91) names whichever op the module runs. The pair sits on the
existing `tessera_routed_fused_e4m3` / `tessera_routed_fused_value` lanes in
`scheme.ROUTE_LAUNCHES` (a lane's decoder string stays the routed one; the
dense decoders live on the rows), so `_validate_cell_executes` derives it for
every window dense cell whose rungs the lane reaches and refuses a cell that
omits it. The historical v43 census covered six cells. Four GLM-image dense
cells used a TP1 eager census of stub B on image X. Contract v59 withdraws
the BF16 half. The retained receipt is
`experiments/results/glm53_u1_stub_b_fused_dense_tp1_eager_census.json`.
`tests/test_glm_u1_census_cells.py` replays it. Its three q256 1024 dense
modules (layer 5 shared down E4M3, layer 5 shared gate/up BF16, layer 7 shared
gate/up E4M3) recorded the fused pair and its thirteen mixed-rate dense modules
the Triton pair, both regimes, `problems: []`. The two pinned-image E4M3 dense
cells (`tessera_e4m3_k1_dense_sm121_{decode,batch}`, attested on
`qwen3-0.6b-uniform-R1024`) had no receipt on which the pair had run; rather
than withdraw them -- which would have moved `versions.default_serve_image`
and `platforms.sm_121.serve_image` onto a `localhost/` build no registry
serves -- the artifact was served again on the pinned `vllm-openai` image in
both residencies with the fused lane as the dispatch
(`qwen3_0_6b_uniform_r1024_fused_{resident,streamed}_eager_census.json`, 112 of
112 modules on `native_fused_window_dense` in both phases, cell agreement
true, replayed by `tests/test_dense_fused_census_cells.py` together with the
fail-before on v42's `executes`). The pinned image lacks the CUDA headers the
JIT build includes through ATen; `experiments/cuda_home_shadow.sh` fills that
gap from the CUDA wheel's headers for the census container and is a no-op
where `/usr/local/cuda/include` is complete. The served-path oracle
(`experiments/dense_fused_oracle.py`, `tests/test_dense_fused_window.py`),
profiles, NCU, census and bench receipts are recorded in
`docs/measurements/2026-09-28-dense-fused-window.md`.

**Mixed rates (contract v45, tessera#694).** The kernel's run table was never
rate-4-only -- a column block is a pair of runs `(r_lo, n_lo, r_hi, n_hi)` and
`decode_rows<FP8, R>` exists for R in 1..8 -- but its word ring was sized for
rate 4 and its shared-memory layout was fixed, so the predicate admitted rate 4
alone. Since v45 the word stages are sized per launch: `Params::slot_words`
carries `slot_words_for_rate(r) = 2r + 2 * (r odd)` words per (column, 64-row
half) rounded up to 4 for the larger rate of the pair (`routed_fused.
slot_words_for_pair`), a `Layout<MODE>` template places the tables, B and A
stages, scales, descriptors, the claim counter and the two-run block-descriptor
ring ahead of the word ring, and
`smem_bytes(mode, slot) = SMEM_FIXED[mode] + WORD_STAGES * 2 * BK * slot * 4`
is the dynamic shared memory the launch requests (91,600 B fixed for the
two-table gate/up modes, 58,640 B for down and dense; `SLOT_WORDS_MAX` 16).

**Shared tables (tessera#2560).** The gate/up launch keeps the gate table at
offset 0 and the up table after the word stages. The up table's offset is a
constant of each instantiation. When the host passes one tensor as both
`table0` and `table1` (same `data_ptr` and shape), the launch omits the up
table: `launch_smem_bytes(..., shared=True)` is 32,768 B less on the 16-bit
libraries and 16,384 B less on the E4M3 instruction. The E2M1 library does
the same with its 16 KiB code tables (`fp4::smem_bytes(mode, slot, shared)`).
Each launcher opts its specialization in at the two-table size, because the attribute is set once per device and a shared launch can come first.
Every library publishes `SHARED_TABLE_LAYOUT = 1`, and both loaders refuse a library without it.
Each table reloads only on its own expert stride, so a shared gate table stays loaded while a per-expert up table reloads.
The word stages keep the two-table size, so sharing does not change the
pipeline depth, `SMEM_FIXED` or the admitted rates. A table can be `[1,
16384]`: every expert reads row 0 (expert stride 0), and a CTA loads it on its
first item only. A `[E, 16384]` table loads again at each expert change, as
before. The host derives both facts from the tensors, so the bindings and the
custom op take the same arguments. `tests/test_routed_shared_tables.py`
compiles the kernel's layout code on the host and pins the Python mirror to it.
The two extra words at an odd rate are the copy path: a column's words
start 16-byte
aligned and a 64-row half at rate r is 8r bytes, so an odd rate's half is
8-byte aligned at odd half indices, and the producer copies every half in
16-byte `cp.async` pieces (from the aligned word pair before it when it is
misaligned, with one 8-byte tail when it is not) instead of the 8-byte copies
the first cut of this version made; the decode reads the half from the slot's
third word there, and loads a word past a lane's eight fields only where a
field reaches into it, so no launch reads past a half. Each run pair
(`r_lo`, one run or two) is its own kernel instantiation,
`routed_fused_kernel<FP8, MODE, DENSE, SPLIT, RL, TWO>`: the host reads the
pair off the launch's `tile_words` (`pair_of`: `tile_words / 16` is the sum
of the column rates, `K * r_lo + n_hi` with `0 <= n_hi < K`, and adjacency
leaves no other pair with that sum), launches only pairs `launch_decodes`
admits and refuses any other by name, and the kernel traps on an expert whose
run table is not the pair it was built for. The slot size, the copy pattern,
the window shifts and, for one run, the column map are constants, and each
pair gets its own register allocation: 94 to 112 registers per
instantiation, no spills, and the E4M3 rate-4 gate/up kernel compiles to
3,352 sm_121 SASS instructions at 98 registers, its table lookups folding the
table base into the load's immediate. The chunk loop carries the previous
window word and the activation chunk in registers and loads chunk kc + 1's
at the top of iteration kc; the first chunk's loads are consumed before the
loop (an XOR with a zero ptxas cannot fold), because loads that write the
loop-carried registers directly make ptxas guard those registers with the
loads' scoreboard on every iteration, which the next chunk's loads share:
the decode's first instruction then waited for the next chunk's global
loads, as master's kernel did. The wait placement is ptxas's (checked on the
image's CUDA 13.0.88; a toolchain change must re-check it). On the T8R expert
stacks this runs the rate-4 R1024 stack 3 to 10% faster than master at M 1 to
2048 and keeps the two-run stacks 5 to 9% faster
(`docs/measurements/2026-09-29-per-pair-kernel.md`). Until this change one
kernel per mode held every pair's loop behind a per-item switch, at 118 to
128 registers against the 128-register cap, and a change to one pair's loop
moved the others' code: the two-run
column map below cost the unchanged rate-4 gate/up loop 11% more executed
instructions (`docs/measurements/2026-09-29-two-run-column-map.md`). The
library now holds 67 instantiations per family instead of five, and nvcc
compiles each family's source in about 35 s instead of 28 s on sparky. A two-run chunk
branches warp-uniformly on the run per half, and maps each column from its
32-column block descriptor (`BDESC_INTS` 12 int32 per projection per chunk).
The descriptors travel with the word stages' copies: the producer threads
that issue no words (six for gate/up, three for down and dense) copy chunk
kc + 4's descriptors in 16-byte `cp.async` pieces with chunk kc + 2's words,
into a ring of `DRING_STAGES` 4 chunks (384 B for gate/up, 192 B for down and
dense), and the first two chunks' descriptors are stored before the loop, so
the word copies and the previous-word loads map their columns from shared
memory. Every two-run chunk loop then waits on its global loads only at its
end, after all of its table lookups (sm_121, CUDA 13.0.88), and on the T8R
expert stacks the two-run stacks run 31 to 38% faster than with the global
reads, R1088 at 1.13 to 1.18 times R1024's time per call. The one-run loops
keep their load order (the previous word, then the activation chunk): issuing
the activation chunk first cost the one-run R1024 stack 2 to 7% at M = 1 and 2
with no change in instruction count. Before, the
gate/up launch read each descriptor from global memory once per (chunk,
half, column) and kept a packed map in a 768 B ring, and the down and dense
launches read it from global memory in both places: a dependent global load
on the producer's chunk loop whose wait sat ahead of the next copy or the
decode (`docs/measurements/2026-09-29-two-run-column-map.md`,
`docs/measurements/2026-09-30-descriptor-ring.md`). The host checks that each
descriptor tensor is 16-byte aligned. The E4M3 instruction's
library no longer carries the previous window word in a register either: the
word rides the word stages' copies into a per-stage shared-memory slot
(`PREV_STAGED`, 768 B), because the loop's last move waited one global
latency per chunk on its load
(`docs/measurements/2026-09-30-staged-stream-history.md`). Two rates of a
pair must be adjacent -- `grammar.rate_set` emits no other pair -- so
`run_pair` refuses a wider one by name and no instantiation reads one. The
device decides the rates: sm_121 grants 101,376 B per block
(`cudaDevAttrMaxSharedMemoryPerBlockOptin`), so the gate/up launch holds slot
8 (97,744 B; rates 1-4) and slot 12 (100,816 B; rates 5 and 6) at three word
stages, while the one-table down launch holds every slot (70,928 B at 16).
Slot 16 (rates 7 and 8) needs 103,888 B at three stages, so since contract v49
each instantiation takes `word_stages(mode, slot)` -- three where the slot
fits, else two -- and the 16-bit gate/up launch runs slot 16 at 99,792 B with
the word copy issued one chunk ahead instead of two (`cp_async_wait<0>`, then
the producer barrier, then the next chunk's words; the descriptor ring keeps
its four stages). `ROUTED_LANE_RATES` is derived from exactly that inequality
at the instantiation's own stages -- 1..8 -- and the dense identity, which
runs each role in its own launch and so has no two-table gate/up mode, reaches
1..8, and 1..14 on the value library since contract v51 (`DENSE_RATE_MAX`). A
part with less opt-in shared memory than sm_121 refuses the slots it cannot
hold, and the predicate names the launch, the slot and the bytes; it may
JIT-build the extension to ask the device (a first call on a cold cache pays
nvcc). One correctness fix rode along: the previous window word was loaded for
the first 8-row group only, but a field's 14-bit window reaches 13 bits before
it, so at rate 1 the groups whose window starts inside the half's first word
(`8 * j * rate < 32`) read a stale word; every such group now loads it.
Because one lane serves both structures and the contract's `executes` list is
the census's admissible set, the two fused entries publish
`lane.requires.column_rates_routed_moe` (`[1..6]` at v45, `[1..8]` since v49)
beside `column_rates = [1..8]`: `scheme.decide_lane_requirements` decides it
only over a `routed_moe` structure fact and refuses by name without one,
`_lanes_a_rung_reaches` and the export plan gate pass the cell's structure,
and the validator holds the field to an ascending subset of `column_rates`.
The field is not additive for a v44 reader or for PrismaQuant's mirror of the
roster (`lane_eligibility.LANE_REQUIREMENT_FIELDS`, `tessera_render.
planned_wire_facts`, which must also carry the structure fact), which is why
the version moved. The export follows the lane: `routed_fused.
fused_routed_unit_shape_refusal` builds the packer's run table from a unit's
manifest rates and asks `run_pair` and the part's own launch, and every unit
it admits is priced with its table, run pair and block descriptors
(`serving_parts.routed_fused_unit_bytes`, 112,224 B per GLM-5.3-Flash expert
per rank at TP2, 32.3 MB per MoE layer). The timing, oracle and GPU test
receipts are in `docs/measurements/2026-09-28-mixed-rate-fused-window.md`:
routed R1024 runs 2.9% to 6.3% faster than master, and mixed rates (R832, R960
and R1088) run 2.0x to 3.9x faster than the compact adapter but at 1.50x to
1.71x of R1024. A TP1 eager census of stub B on the GLM image recorded every
routed stack and every dense module on the fused kernel
(`experiments/results/glm53_u1_stub_b_fused_mixed_tp1_eager_census.json`,
replayed by `tests/test_glm_u1_census_cells.py`). E2M1 fused stays parked; the
E2M1_K2 routed stacks stay on the A4 span-2 grouped path.

### 3.4 Declared weight transforms are refused at the materialisation boundary

Segment-2a diagonals and the branch rotation are transforms the encoder
prices and the wire carries; `reconstruct_unit` undoes them *after* the
codes-times-scale product. Every materialiser that stops at that product used
to drop them silently -- a rotated E4M3 window wire passed the whole FP8
preparation gate (both decoders dropped the same transform and agreed), and
the fitted-diagonal NVFP4 fixture's stock dequant was 3.29 max abs off the
reconstruction (tessera#233). `decode.require_untransformed` is now the one
home for the refusal, called by `materialize_fp8`, `materialize_bf16` and
`stock.materialize_stock`, so every consumer that decodes through them --
the dense FP8/BF16 routes' load-time reference decodes, the routed-MoE
expert decode, the NVFP4 route's stock reference and torch fallback, the
stock twin exporter -- refuses a transformed unit at load, naming the field
(`unit.diagonals` / `unit.rotation`). The kernel lanes' packers keep their
own refusals of the same fields (`lane_planes`, `kernel_window`,
`kernel_window_gemv`). Untransformed wires -- every shipping export default
-- are byte-for-byte unaffected; `tests/test_transform_refusals.py` drives
the refusal through each consumer on real wire bytes. The sidecar scheme
(`config_groups[..].scheme`, the fields `scheme._parse_container` compares
the wire against) carries **no rotation or diagonals field, on purpose**:
the field would be needed for `priced == written == served` only if a route
applied a transform at serve time, and none does -- the served set of
transforms is exactly {none}, every consumer reads `unit.rotation` /
`unit.diagonals` off the wire itself (`require_untransformed`, the lane
packers, `wire_facts_of_parsed`) and refuses anything else by name, the
exporter has no rotation input and materialises every member's stock twin
through the same refusal, and the lane predicate publishes both classes as
refused (`lane.requires`, contract v20) -- so a sidecar copy would be a
second statement of a fact the wire already carries, with one legal value,
and a `fused_module.fields` entry PrismaQuant pins for nothing. The day a
route applies an input rotation the sidecar must name it (`shared` in
`FUSED_MODULE_FIELDS` -- a fused module's members share one `x`), the
contract bumps, and `require_untransformed` learns that consumer; not before.

The **slicing capability API** owes the same answer, and since tessera#304 it
gives it. `slicing.can_shard` is defined as "`slice_unit` will accept that
cut", so the refusals that are properties of the *unit* rather than of the cut
-- an `R_in`-only rotation, whose column blocks a cut would break into pieces
that decode to plausible wrong weights, and a scale block that straddles two
output rows -- live in one predicate, `slicing._unsliceable_reason`, which
`can_shard` returns `False` from and `slice_unit` raises verbatim. Neither is
expressible as a granularity: they refuse *every* cut, the identity slice
included, so `shard_granularity` reports the arithmetic granularity of a unit
the predicate has already admitted. tessera#235 aligned the two on block
geometry and left rotation answered only in the cutter, so `can_shard` reported
a rotated artifact cuttable on both axes while `slice_unit` had always refused
it -- a capability answer a producer or operator could not act on. The
predicate takes the three facts every view carries (rotation state, block
width, column count), so an `EncodedUnit`, a `ParsedUnit` and a `Manifest` get
one answer. This shared refusal preserves otherwise admissible unrotated cuts
and their reconstruction. If rotated slicing is ever implemented, both paths
move together and its complete reconstruction semantics are proved with them.

RELEASE also constrains the **requested column window** (#350), through one
`slicing._release_cut_reason` shared by `can_shard` and `_slice_release`.
A released parent with a partial trailing superblock, such as 384 or 640
columns at a 256-column superblock, is refused for full-width row cuts and
the identity cut: its retained width is neither a union of complete
superblocks nor inside one. It remains possible to cut complete superblocks
or the final partial block on its own, so `unsliceable_reason` stays `None`.
The capability check applies this restriction after granularity, on the
column width each rank would retain; encoded, parsed and manifest views
read the same rule. An unreleased parent keeps its row-cut capability.
`slicing.shard_cut_reason`, also exposed through `layout`, carries that
cut-specific obstruction to both serving refusal sites. A retained partial
tail is named in the cutter's own words, without offering a TP divisor that
cannot change the row cut's retained width. The ordinary granularity message
still names another divisor where one can work; whole-unit obstructions keep
their existing `unsliceable_reason` message. A cut reason alone does not
replace the complete `can_shard` admission check.

**And the refusal carries the reason, not a remedy that cannot exist** (#329).
Aligning the predicate moved the rotated population from `slice_unit`'s raise
to the serving seam's, and the seam could only talk about granularity: a
rotated unit at TP=2 was refused with "16 rows, granularity 1 … serve with a
`tensor_parallel_size` that divides it", where 2 divides 16, the granularity
is 1, and no degree above 1 will ever serve that unit.
`slicing.unsliceable_reason` now exposes the sentence beside the boolean —
same argument shapes, same `_slicing_facts` reading, so "`can_shard` said no" and
"here is why" are one reading of one unit — and `sharding._cannot_cut` is the
single home of both refusal texts: the cutter's sentence with **no divisor
offered** where the unit refuses every cut, the granularity message with one
where the split is what does not fit. `_shard_unit_for_rank` and
`check_shard_granularity` raise the same string for the same unit rather than
each re-deriving a story at its own raise site.

A shard's **RELEASE count vector** is the one thing about it no reader
derives, and since tessera#336 it survives the round trip. A whole unit's
per-superblock counts are `grammar.release_quota` of its plane extent -- that total
at a uniform release density -- which the reader regenerates and the wire
therefore does not carry. A shard's are the *restriction* of its parent's,
which no quota reproduces, so they travel as the RELEASE descriptor's
`PER_SUPERBLOCK` counts. `unit_codec._as_unit` restored a shard's origin
and start state and left that vector at its empty default, so a parsed shard
written out again declared its total at `WHOLE_PLANE` granularity and the
reader respread it: on the committed 16x512 S6b fixture cut to rows [8, 16) a
descriptor of `(19, 17)` was rewritten as `(36,)`, read back as the quota
`(18, 18)`, and 19 of 4096 weights moved by up to 0.10546875 -- with **both**
artifacts parsing clean, which is what made it a wrong-artifact defect and not
a crash. The reader now restores the vector at the terminal's own boundary
(`unit_codec._shard_release_counts`: a terminal is a prefix of the declared
extent, so what it selects is the descriptor's vector with every superblock
past the cut at zero, never the larger full-extent copy), and the writer
derives the counts from the `release_index` it is about to write and refuses,
by name, a shard whose declaration disagrees with that placement or that
carries releases and declares no counts at all
(`unit_codec._release_counts_on_the_wire`) -- refused where the bytes are
decided, rather than respread by whoever reads them. One rule at both ends:
the reader refuses the same byte string, so a released shard written at
`WHOLE_PLANE` granularity by the unfixed path is rejected at acceptance and
has to be re-exported from its parent. Nothing valid moves: a shard of a
parent that released nothing keeps the whole-unit spelling -- an empty plane
at `WHOLE_PLANE` granularity -- and a shard `slicing.slice_unit` cut already
declared its counts, so its bytes are what they were.

A shorter **whole-unit** RELEASE terminal keeps the original plane's ranked
prefix, which need not have the quota of the smaller selected total (#349).
The first decode continues to rank against that original extent. Rewriting
the returned unit would describe only the selected total, so the writer now
compares the held position counts with `grammar.release_quota` and refuses by
name when they differ. Keep the original terminal bytes or re-encode releases
at the intended total in that case. A prefix whose bins still match remains
writable: within each superblock, ranking is a stable total order and its
top-n prefix is independent of the other blocks. Canonical whole-unit and valid
shard writes keep their existing bytes; zero-release terminals remain writable.
The span-2 kernel lane has one more plane it does not read: COMPLETION. A
TCQ column at body rate `R` under the grid's cap may spend up to `cap - R`
further bits per position choosing among its anchor's descendants, and
`reconstruct_unit` applies them; the planes `lane_planes.pack_unit_for_kernel`
emits stop at the anchor (`build_subset_values` reads `blocks[*][0]`,
`gemv_from_packed` forwards no completion field), so a unit written one level
deep packed to exactly the bytes of the same unit with its plane zeroed while
the two reconstruct 319 weights apart on a 32x32 fixture (tessera#296). The
packer now refuses the plane by name (`_require_no_completion_plane`), and
the rule is the *written* depth from the one home that sizes the plane --
`grammar.completion_widths` over `completion_limit` -- not the limit field
and not the words: the plane is on the wire whatever it holds, and a parsed
full-depth unit reads its limit back as `None`
(`completion_limit_from_elements`), which a limit check alone would pass.
Full-rate units (`R == cap`, the shipping span-2 wire) have no completion
axis and pack unchanged at any limit; the window branch is untouched because
a window body has no completion axis by grammar. `prepare_span2_planes`, the
native lane's entry (`lane_planes`), packs through the same function
and inherits the refusal. Decoding the plane in the kernel is a
`measurement-needed` follow-up, not part of this refusal.
`tests/test_lane_planes_refusals.py` holds the reproduction (CPU).

### 3.5 Channel diagonals are FP16 words from the moment they exist

The segment-2a pair (`diagonals.Diagonals`, the DIAG_SU/DIAG_SV planes at
one FP16 word per channel) has one stored representation, and it is
established before anything uses the factors: the tensors the encoder
balances with (`apply_diagonals`), the metric transport rescales with
(`transport_metric`, tessera#231), `sse` is reported against, the unit
carries, the writer packs and the reader multiplies back
(`undo_diagonals`) are the same FP16 words. `require_invertible_diagonals`
is the one home of the rule and every consumer above calls it -- the
writer's call at `unit_artifact.build_unit_artifact` is a call, not a
second spelling -- refusing by field name a pair that is not `float16`, or
whose words are zero, negative or non-finite. Two defects closed there:

- **Fitted factors** used to be cast straight to FP16, so a finite source at
  1e-8 fitted `sv=0` and one at 1e5 fitted `sv=inf`, and the forward divide
  clamped what the inverse multiplied back (tessera#229). `fit_diagonals`
  now gives an exactly-zero row or column the identity factor (its factor
  is pure gauge), spends the rank-1 gauge `(sv*c, su/c)` landing both
  factors inside FP16's normal range only when the direct cast would not
  invert -- so every already-representable fit is byte for byte what it
  was -- and refuses, naming the field, a spread no single scalar can land.
- **Supplied factors** used to be validated as `factor.float()`, so a
  positive finite FP32/FP64 pair passed encode and write on its own values
  while `wire.pack_fp16` cast it on the way to the bytes: `sv=1e5` wrote an
  artifact whose stored word was infinity and `sv=1e-8` one whose word was
  zero (both refused by the same rule at read -- the writer emitted what its
  reader will not load), and `sv=1.0004` wrote `1.0` and served weights
  2.8e-05 off the ones priced (tessera#286). The pair is now **required to be
  FP16 words**, not landed at the boundary: the validated object is then the
  canonical form itself, so no consumer can drift by reading the caller's
  tensor instead of a return value -- which is exactly the shape of the
  defect -- and a caller holding wider factors casts them once, gets the
  words it asked for, and is refused by name if those words do not invert.
  The one place a wider value is ever rounded for the wire is
  `fit_diagonals`, which does it with the gauge rather than a plain cast.
  No shipping caller supplies anything but a `fit_diagonals` result or a
  slice of a parsed unit, both already FP16, so no artifact byte moved.

`tests/test_diagonals.py` holds the fitted extremes, the invalid-FP16
refusals, the wider-dtype refusals through every consumer for both fields
(overflow, underflow and a mere rounding, FP32 and FP64), and the rule that
whatever the encoder accepts reconstructs identically before and after the
wire.

### 3.6 The Triton kernel lane is the oracle side, and it may copy a strided activation

Triton reads physical storage. The GEMV and GEMM oracles resolve the activation's lazy negative sign before launch.
The fused LUT, TCQ and window encoders also give Triton the logical values of borrowed inputs.
Window and A4 readers reject lazy negative packed metadata by field name.
A4 checks the source fields before label conversion and device copies.
Batch and incremental expert stacking check the same seven source planes before copying any field.
The incremental axis also checks a joined LUT before replacing its slot.
The five public window operators register a fallthrough for PyTorch's Negative dispatch key.
Their opaque implementations receive the original views during full-graph execution.
They resolve activations before casts, value tables before kernel reads, and row scales before multiplication.
Direct FP8 tile decode also checks its packed code table.
Selected-expert decode retains the groups it validates for every launch chunk.
Wire packers check the destination against the original input views before word preparation.
A destination may use a gap between strided input elements. It cannot overlap any occupied byte.
They give Triton contiguous words, column offsets and permutations after the overlap check.
Borrowed word buffers must include both slack words used by the final unaligned read.
They reject a lazy negative destination even for an empty pack.
They check reused word scratch before clearing or writing either buffer.
The compact A4 loader checks all seven factory slots before it stages input bytes or writes any slot.
The compact loader checks the sign of its scratch buffer before copying each source plane.
Reused BODY and scale staging views must leave the cached byte-reversal index intact.
The window destination must be disjoint from the bytes that either staging view will write. Each rate group writes its own slice, including padding.


`tessera.kernel` is Tessera's own decode-in-the-mainloop kernel: the Triton
GEMVs and the prefill `tessera_gemm`. It is the *oracle side* of the NVFP4
port and not a serving lane -- `serving/ext.py` states that no tile-language
kernel appears on the serving path and nothing there imports it, and the
repository's own import graph agrees: no module under `src/` or `tools/`
reaches `tessera.kernel`; its importers are the kernel benchmarks under
`experiments/` and the tests (`tests/test_kernel_shape_guards.py` pins that
from the Bazel evidence graph, `tools/bazel/evidence.py`, not from a list). That placement is
what decides one guard the lane deliberately does not have (tessera#266):
`tessera_gemm` **copies** a non-contiguous `x` with `contiguous()` rather
than refusing it, as the GEMVs do through `kernel._dense_activation`. On a
served lane a silent copy is a hidden allocation -- memory and bandwidth the
pricing does not see -- and would be refused by name; here every caller
hands the wrapper a fresh contiguous batch, the copy is free, and a refusal
would only move the same `contiguous()` into the benchmark. The docstring
says so. The day a route or the encoder imports `tessera.kernel`, that test
fails naming the importer, and the copy becomes a refusal. `_gemm_kernel`
computes its activation, output, and scale-plane stride products in 64 bits
(`offs_m` and `k // half` widened to `tl.int64` before multiplication), and the
legacy sliced, nvfp4_sliced, wide, and tuple GEMV kernels widen their `g * rows` scale-plane
products to `tl.int64`.

### 3.7 A registered grid whose forest has no wire has no forest

The ALPHABET and DESCENDANT planes carry a TCQ forest one *plane element* per
code, and that element is a byte (`PayloadGrid.code_bytes`). So a registered
grid wider than 256 codes has no TCQ wire at all — which is why the recipe
table gives BF16 a window recipe at every rung, and why `wire_recipe`'s
`body=BodyKind.TCQ` override (`_resolve_recipe`, honoured on any grid) was the
one path that could ask for a forest nothing could write. It asked
expensively: the scalar builder's `_mass_balanced_blocks` materialises
`anchors x grid.size` candidate pairs and holds two such containers at once,
so BF16 costs **65.7 GiB at R=11 and ~130 GiB at R=12** — measured per cell in
`docs/measurements/build-forest-memory-2026-09-05.md`, which is what
tessera#285's unattributed 73 GB kill was. `E2M1x2`, the only *shipping* grid
the same filter selects, peaks at 34 MB at every rate: arity > 1 routes to
`_build_forest_kd`, which builds no cross product, so there is nothing to
stream on the path anything actually uses.

`alphabet.require_forest_grid` now refuses at the top of `build_forest`,
naming the grid, its code count and the plane that cannot carry it, before the
first allocation. It is **derived, not listed**: membership of
`SERIALISABLE_GRIDS` (the closed set of wire commitments, and what
`wire_recipe` dispatches on) intersected with `_forest_plane_failure` (the one
spelling of the plane-width rule, which `AnchorForest._refuse_unserialisable`
also reads, so the refusal at the build and the refusal at the plane cannot
disagree). Today that intersection is exactly BF16;
`tests/test_forest_grid_roster.py` derives the same set from
`export.recipe_table` so the two homes are pinned together. E4M3 is outside it
— its shipping recipe is the window body too, but 256 codes fit the planes, so
its TCQ body stays reachable by override. Unregistered grids are outside it
whatever their width: `_refuse_unserialisable`'s promise that "encoding,
decoding and measuring on any grid stay open" is what keeps a free 1024-code
tuple grid buildable, and narrowing that would close a research surface rather
than close #285.

### 3.8 A tensor-parallel rank serves the slice its layer's contract names

The artifact is TP-agnostic: every rank loads the whole container, and
`serving.sharding.plan_shard` decides which rows or columns of each role
this rank serves before `shard_parsed_roles` cuts them (`slicing.slice_unit`)
and the route's kernel runs on the slice. Priced == written == served holds
across ranks only if the plan is exact: a rank serving rows another rank also
serves, or rows no rank serves, is a module priced once and served as
something else, and nothing downstream can see it -- the decoder returns the
arrangement it was handed and the sidecar agrees with the wire it was written
beside.

**The plan is read off the LAYER, never inferred from the tile.** vLLM's
`create_weights` hands a dense method the layer object, this rank's tile
(`input_size_per_partition`, `output_partition_sizes`) and the module's global
shape (`input_size`, `output_size`); `LinearBase.__init__` sets the layer's own
`tp_rank`/`tp_size` (`0, 1` under `disable_tp`, a sub-group's coordinates for
`DCPGroupColumnParallelLinear`) and `QKVParallelLinear` states its
`num_kv_head_replicas`. `plan_shard_for_layer` takes all of it. The global
shape against the tile selects among exactly three vLLM relations -- equal
(served WHOLE: `ReplicatedLinear`, or any Linear at one rank), the output
times `tp_size` over the whole input (an OUTPUT cut: ColumnParallel and its
merged/QKV forms), the input times `tp_size` under the whole output (an INPUT
cut: RowParallel) -- and a layer whose shape is none of them is refused with
both shapes. The wire is then held to that statement: served whole it must
be the module, cut on the input its width must be `input_size`, cut on the
output each role's rows must be the member's COMPLETE extent under the
layer's declared replication, `out_partition_i * (tp_size // replicas_i)`,
with the rank's shard at index `tp_rank // replicas_i`. Replication is never
inferred from a role holding fewer shards than there are ranks; it is the
layer's own `num_kv_head_replicas`, read verbatim, ones when the attribute is
absent, and refused by name when it is declared on a layer that is not three
members (`MinimaxM3QKVParallelLinearWithIndexer`'s four partitions are not
planned), does not divide the world, or appears on a module served whole or
cut on its input. TP coordinates are the layer's, not the process's:
`vllm.distributed` is not consulted, and a layer without `tp_rank`/`tp_size`
is refused rather than defaulted to one rank.

Two defects closed there. **A whole wire the size of one rank's tile** (a
`[64, 256]` wire loaded into a ColumnParallel layer of `256x256` at TP=4)
agrees with the tile on every local number, and reading only the tile handed
it back as a replicated whole module on every rank -- four ranks each
computing the same 64 rows for a layer whose all-gather expected 256 distinct
ones (tessera#303). It is now refused by role name, with the wire's rows and
the extent the layer's contract requires, before any `wire_bytes` parameter
is registered; a `ReplicatedLinear` of the same tile shape declares
`output_size == 64` and is served whole as before. **KV replication by
divisibility** accepted any role whose row count divided into fewer shards
than ranks and called it replicated; a wire holding 256 rows of a role the
layer says is 512 is now "rows [256, 512) exist on no rank", and the same
shape with replication declared plans each rank's head from the declaration.
`tests/test_serving_sharding.py` holds the planner's arithmetic for every
relation, the boundary rule of #234 on both whole paths, and every refusal
above; `tests/test_serving_tp_axes.py` drives the undersized wire, a
correctly shaped TP=4 control, a `disable_tp` Linear inside a TP=4 process,
GQA/MQA replication read off the layer, and a coordinate-less layer through
the FP8, NVFP4 and BF16 routes' `create_weights` on vLLM base-class
stand-ins.

**The artifact says so itself, and the loader reads it** (#328). TP-agnosticism
is a property of the *wire a unit was written at*, not a standing promise about
every Tessera artifact: the shard record and the `INITIAL_STATE` plane arrived
at container schema minor 4, and below that minor the wire cannot carry a
window of a unit at all. So the exporter stamps what its bytes admit rather
than what degree they were built for — `schema_minor`, and `tp_agnostic`
**derived** from it by `slicing.tp_agnostic_at_minor`
(`SLICEABLE_SCHEMA_MINOR`), which is the one home of that rule and lives with
the cutter, not in the exporter's comment. Both keys go into
`tessera_config.json` (`export._write_config`) and into the loader-visible
`quantization_config` (`tessera.export_serving`,
`serving_parts.merge_serving_parts`), because those are two different configs
and only the second is what vLLM hands the plugin. Part validation and assembly
require a Boolean `tp_agnostic` and a non-negative integer `schema_minor` when
the keys are present. Assembly requires all parts to agree on these declarations.

`TesseraConfig._require_a_cutter` now asks two questions, not one:
`sharding.require_a_cutter` (does this **build** carry `slicing.slice_unit`?) and
`sharding.require_a_cuttable_artifact` (do these **bytes** admit a cut?). The
resolution rule, in `sharding.artifact_tp_agnostic`, is **fail closed**: a
declared `tp_agnostic` is taken verbatim; a config that records only
`schema_minor` is answered from it through the same one home; a config that
records neither gets `None` and is **refused above one rank, by name**, with a
re-export as the remedy. `tp_size` is deliberately not read — the constant
`1` every artifact written before 2026-09-05 carries was stamped under a
comment asserting the artifact was TP-*specific*, was inverted the next day by
schema minor 4, and was read by no loader, so treating it as an answer would
turn a stale stamp into a permission. At `tensor_parallel_size=1` nothing is
cut and nothing is refused, which is every serve this plugin has run.

What that costs: an artifact already on disk declares neither key, so it is
refused above one rank until it is re-exported. Its **bytes do not change** —
only what its config says about them — and when this gate landed no
multi-rank serve had been run, so nothing that had served stopped serving.
(The two-rank serves that raised `max_world_size` to 2 in contract v29 ran a
checkpoint exported after it, which declares both keys.) On the merge side the two keys are
`SHARED_WHEN_WRITTEN` in `merge_tessera_parts.py`, not required fields: legacy
parts still merge with each other (their `tp_size` is compared as a driver
field, no exporter writing it any more), fresh parts are compared on the new
names, and a legacy part mixed with a fresh one is refused as two exporters.
**No artifact on disk becomes unmergeable.**

Two declarations, and they are about different things. What the **artifact**
says about being cuttable is a fact about its own bytes, it is derived from
them, and the loader is now held to it (above). What the **contract** says
about the replication rule is a claim about another runtime, and the answer
there was to say nothing (below, #330). The two do not overlap and neither
weakens the other: an artifact may declare itself cuttable at any world size
while `max_world_size` names only the world a receipt served, because "these bytes admit a cut" and "a
served receipt covers this world" are the attempted/attested distinction this
whole section is built on.

**What the contract publishes about a world above one: the receipt that
covers it, and the replication rule the loader applies there (v29, #330).**
`runtime_contract.json`'s `tensor_parallel` block publishes `max_world_size`
-- an attestation, the largest world a served receipt covers -- beside
`loader_axes`, what this build's loader does with each shard axis. Since v29
every family is at 2, and a unit above 1 must name a
`world_size_receipts` entry: `contract._validate_tensor_parallel` refuses it
by name otherwise. The entry is machine-readable where a gate could read it:
per serve the image, tree, hosts, flags (which must ask for the receipt's
world) and one route trace per rank; the units those traces executed (the
unit must be among them, and `tests/test_serving_contract.py` derives the list
from the committed trace files through `PAYLOAD_FAMILY_BY_ROUTE`); the KL
against a single-rank arm as three arms -- the Tessera checkpoint TP2 vs TP1,
a no-Tessera control TP2 vs TP1, a single-rank floor -- with the quantized
arm's excess over the control derived from the metrics, not typed; and the
grade, which may only be `route_only`, because every arm compares a
checkpoint with itself at another world size and never with its reference.
The receipt is `docs/measurements/tessera-glm53-a4-stub-tp2-world-size-2026-09-15.md`
(the A4 excess over the BF16 control is 4.26x at the median shared-id
|d logprob| and 1.11x at the p99, tessera#514). **Read that excess as a
divergence, not as added error.** On a quantized checkpoint a TP2-vs-TP1
comparison re-draws quantization noise: the TP2 partial-sum rounding is a
BF16-ulp perturbation that flips activation codes near decision boundaries,
and a flip re-draws that element's error without changing its distribution.
Against the BF16 reference the A4 stub's KL is the same at both worlds
(0.07471 vs 0.07484, ratio 1.0017, 95% CI [0.990, 1.014]); the TP2 delta is
a re-draw of 18.9% of the quantization noise with an added-error share of
0.7% (CI [-1.6%, +3.0%]), and it is uncorrelated with the BF16 control's
delta. The number that gates a served world is the KL against the reference
at that world, which `route_only` already defers to served validation
(`experiments/results/glm53_a4_stub_tp2_reference_kl_514.json`,
`docs/measurements/tessera-glm53-a4-stub-tp2-excess-resolved-2026-09-17.md`).
The traces cut E2M1_K2 on
both axes, E4M3_K1 on rows and BF16_K1 on columns; the other axis of each is
`loader_axes`' word and no trace's.

The rest of this paragraph is the decision v29 closed, kept because the gate
it describes still runs. Until v29 the block named no replication rule at
all. The rule the loader enforces is vLLM's own: `QKVParallelLinear` sets
`num_kv_head_replicas = tp_size // total_num_kv_heads` and its
`weight_loader` reads `shard_rank = tp_rank // num_kv_head_replicas`, and
Tessera READS that off the layer (`dispatch_spec.KV_REPLICAS_ATTRIBUTE`,
`layer_replicas`) rather than letting the artifact declare it -- the same
TP-agnostic stance as the rest of this section, and the reason the wire never
learns the topology. Publishing the rule in the contract would turn it into a
claim a consumer PINS (PrismaQuant pins this contract) and Tessera must then
keep, so that a vLLM change becomes a contract break rather than a loader
bug. While `max_world_size` was 1 on every family that claim would have
described a path no receipt covered, and a rule asserted above its evidence
is the same defect as a number asserted above its evidence -- only in the
direction nobody checks for. So the contract stayed silent, and the silence
was gated rather than commented: `tests/test_serving_contract.py`
(`_unpublished_replication_above_one`) fails whenever `max_world_size` is
above 1 while the `tensor_parallel` block nowhere names
`dispatch_spec.KV_REPLICAS_ATTRIBUTE`, deriving the attested world from the
packaged contract and the name from the loader's own constant rather than
typing either, and naming the two exits -- publish the rule, or put the
attestation back. v29 took the first exit. `tensor_parallel.kv_head_replication`
publishes `attribute: num_kv_head_replicas` and
`shard_index: tp_rank // num_kv_head_replicas`, and
`contract._validate_kv_head_replication` checks both against the loader's
constant, requires the block whenever a unit is above 1 and refuses it while
every unit is at 1. It carries `exercised_by_receipt: false`: the receipt's
stub declares 64 key/value heads, so a world of two replicates nothing, and
no attention module in it is a Tessera module. The rule is published as what
the loader DOES, the same kind of claim as `loader_axes`, and a served
replicated layer is still unmeasured. (The adjacent question of what the
ARTIFACT's own `tessera_config.json` says about TP is #328, answered above in
this section: it declares `schema_minor` and a derived `tp_agnostic`, and the
loader gates on them. That declaration is about the bytes and is
derived from them, so it is exactly the kind of statement this paragraph
declines to make about vLLM's replication rule, which is neither.)

### 3.9 The MX scale plane is priced, written and decoded, and served by nothing

Schema minor 8 (2026-09-09, #443 bullets 1 and 2) adds `ScalePlaneKind.MX`
to the scale-plane record: one E8M0 byte per 32 consecutive weights of one
output row on SCALE_BASE and no other scale plane, over the E4M3 grid alone.
A weight is `e4m3(code) * 2^(E - 127)` in fp32, exactly, which is the OCP
MXFP8 tile a block-scaled tensor core consumes. The normative statement is
`docs/schema/prismaquant.tessera.v1.md` §1i; this section says where it sits
in the plan-to-serve chain and what it deliberately does not do.

**What is one home.** The terminal flags a plane kind declares
(`manifest.scale_plane_terminal_flags`) and the column stride a cut must
land on (`manifest.scale_block_columns`) were each spelled in two or three
places before this plane; both now have one home beside `ScalePlaneKind`,
read by the writer, the byte-matched control and all three slicing readers.
The grid rule is `alphabet.require_mx_grid`, read by the encoder, the
writer, the reader and the materialiser. The block-width rule is the
existing `grammar.require_scale_groups`, which the encoder, the writer and
the reader already shared for S6b.

**What is priced.** `calculator.terminal_rate(with_scale_base=True,
with_scale_refine=False)`: the T-po2 terminal, a quarter bit per weight
over the body before padding. `footprint.plane_byte_report` now itemises
every plane's content, padding and total bytes beside the side bytes and
reports `scale_bpp`, `payload_bpp`, `wire_bpp` and `total_bytes`, so "the
actual total" is a number the accountant states rather than one a reader
adds up. `tests/test_mx_plane.py` pins `priced == written == served` across
rates, shapes and alignment padding: the declared `exact_bpp`, the
accountant's rate, the physical plane region, the artifact length and the
materialised pair's byte count are one number.

**What is decoded.** `decode.materialize_mxfp8` gives `(tile uint8 [rows,
cols], scales uint8 [rows, cols / 32])` and `decode.mxfp8_dequantize` of it
equals `reconstruct_unit` bit for bit, with nonuniform per-block scales,
boundary blocks at row edges, expert selection through `fused` and
`moe_layout`, and rank slicing on both axes (column granularity 32). That
pair is the reference a native kernel is held to, in the sense §3.3 gives
the FP8 route.

**What is refused, and where.** At encode: any grid but E4M3, segment 2a
diagonals, nonfinite weights, a group other than 32, a 2-D refit metric. At
write: a refinement plane, a global, a wrong-length base plane, the reserved
E8M0 word, an off-block width. At read: a header below minor 8, a terminal
whose counts disagree with the kind, a geometry whose group is not 32, a
resolved grid that is not E4M3. At every consumer that would otherwise fall
through to another plane's layout: `stock.materialize_stock`,
`lane_planes._pack_window_unit`, `decode.materialize_fp8`,
`decode.unit_half_scales`, `export._plane_name` (so `WireRecipe.to_config`,
`ActivationSource` and `_write_config`), and `export_checkpoint` before a
byte is written. `serving.scheme.ROUTES` has no MX row, so a sidecar naming
the plane is refused with "has no FP8 tile" by the existing route check.

**What the encoder learned.** The initial word per block is chosen by
measured round-to-nearest error between the two candidate binades, against
the values the body can reconstruct; on the window table both binades win
on different blocks, and on the bare E4M3 grid the measured choice
coincides with `ceil` because a float grid has the same relative precision
in every binade. The refit is the exact least-squares step landed on the two
bracketing powers of two, monotone by construction, and on Gaussian E4M3
units it is close to a no-op: the least-squares optimum after a trellis pass
sits within a few percent of the power of two the pass used (0 of 128
blocks outside `[1/sqrt 2, sqrt 2]` at 16x256). An all-zero block takes
the floor word `0x00` and does not reconstruct to exactly zero under a
window body: the trellis's shared history leaves codes there, and the floor
word bounds them at `448 * 2^-127`, finite. Both are recorded as negative
results, not asserted as contracts.

**What is owed (#443 bullets 3-7), none of it here.** A native block-scaled
decode and kernel (`csrc/` is untouched); a `runtime_contract.json` cell,
family, lane-eligibility and attested rung for the plane (untouched); a
`ROUTES` row and a plugin route that materialises the pair on load (the
MoE and FP8 routes remain CHANNEL-only); a checkpoint config spelling, a
recipe-table entry and a `DEFAULT_REFIT_OBJECTIVE` row; a served quality
A/B against the CHANNEL plane at matched bytes and a residency measurement;
the window-table source model at a power-of-two block scale, which today
reuses the amax-bounded source at the 32-weight block. Nothing in this tree
changes a production default: every recipe still writes minor 7.

## 4. Allocation and the uniform gate

A candidate on Tessera's rate axis claims that *choosing* rungs beats
spending the same bytes at one rung. The sections below are that claim's
checks, in pipeline order.

### 4.1 The allocator proposes; nothing here re-prices quality

The converter carries the DP's rungs through member by member, including
per-member (mink) rates inside fused groups. No single group rate is derived
(`min` / average / `max` would be taste, not arithmetic). The converter
prices bytes only.

### 4.2 Unservable assignments are refused at plan time

A fused module whose members took two families has no single route to decode
it, so the converter refuses rather than writing rungs the exporter is about
to discard as BF16 (`--allow-fused-disagreement` writes the plan that will
serve and records the demotion).

### 4.3 Every plan carries its uniform control, unserved

The sidecar prices the one-rung plan that weighs what the candidate weighs
(`tessera.control.uniform_control`, issue #3). It records rather than
refuses, and it says plainly that neither arm was served: a built control is
not a passed gate.

### 4.4 The export writes only wires the pinned runtime decodes

`check_recipe` gates the default and every plan override against the
packaged `runtime_contract.json` before the first encode (issue #41).
Overridden refusals land verbatim in the manifest.

The bound is the *structure's* (issue #135). A dense module is held to the
format row's `reader_rate_range_q256`, which is the route's own decoder. A
routed-MoE stack is served by `moe_route` into a fused-MoE kernel the
contract attests as its own structure, so `scheme.refuse_unserveable_wire`
takes `structure` and, for `routed_moe`, first refuses a route
`MOE_BUILDERS` has no builder for (`refuse_a_family_with_no_expert_route`,
the one home for that rule at plan, gate and load) and then reads the
union of `rungs_q256` over the DEVICE-BACKED `lane_eligibility` cells of that
structure (`scheme.attested_cells`) rather than the row's range -- since lane
schema v11 the rungs those cells COVER, their census rungs and the allowable
rungs of their run tables (`contract.cell_covers_rung`). A cell is
selected on the facts it states about itself -- `qualification` and
`route_status` (`contract.cell_is_device_backed`) -- because the validator
permits a cell to attest a toolchain and no serve (`compile_only` beside
`unbacked`, v10/#456); such a cell is named in the refusal instead of being
counted, since counting it was how a compiled-but-unserved route would have
admitted rungs no device ran. The exporter reads
the source's shapes before the plan so it knows which plan entries are
stacks, refuses a stack at a rung only the dense route reads by the cells'
ids, stamps `structure` on every `serving_gate` override, and writes
`attested_by` -- the routed_moe cell ids whose rungs hold the stack's rung
-- on the stack's manifest record. Until then a routed stack at any E4M3
rung in `[256, 2048]` passed the gate and reached the encode while the
routed cells attest exactly q256 1024.

### 4.4a "The pinned runtime" is a digest, and a harness refuses without it

The pin is one string, `runtime_contract.json`'s
`versions.default_serve_image` (schema v6, #131; `versions.attested_on.image`
before it), and it is a digest reference
(`vllm/vllm-openai@sha256:...`), not a tag: a tag is a name upstream can
repoint, so two boxes can hold two builds under it while every receipt
records the same four words (issue #100). `tessera.serving.runtime_image`
is the only reader; every wrapper in `experiments/` that starts a container
gates on it *before* taking the serve lock and refuses -- exit 2 plus a JSON
record naming the `docker pull` that fixes it -- rather than warning. The
check is membership in docker's `RepoDigests`, never `.Id`, which is the
manifest digest under the containerd snapshotter and the config digest under
overlay2: the same image reads two ids on the two GB10s. Both KL wrappers
stamp the resolved digest into the build sidecar's `identity`; the local id
rides in `provenance`, so a cross-box pair does not fingerprint itself apart.
An explicit digest reference on any repository must be present in that
image's `RepoDigests`, and its requested digest is the stamp even when the
local image has other aliases. Missing or mismatched explicit images refuse
before a census or serve (#126). Floating tags outside the default pinned
repository remain resolved and stamped without being compared to that
unrelated pin; they cannot supply an exact-runtime census context. Scoped
lane images do not change the existing dense default. The record also names
the reference it resolved to, and `experiments/tessera_plugin_run.sh` exports
that reference and the record itself into the container it starts, under the
two variable names the module owns -- so a tag on the command line becomes a
digest inside the run rather than travelling as a name that identifies nothing.

`experiments/serve_lock.sh` is the one lock protocol for every serve and every
GPU-only probe.  Acquisition publishes one symlink at the host-local
`serve.lock` pathname; its target binds PID, `/proc` start ticks and a random
nonce, so publication has no directory-to-owner gap and PID reuse is not
ownership.  All new-protocol observe/reap/publish transitions run under a
host-local `flock` guard, so two dead-owner reapers cannot unlink each other's
replacement token.  Release first matches that exact target.  A dead token is
reaped only after the PID/start pair no longer names its publisher and Docker
reports no running container.  During the rolling transition, the same
pathname also excludes legacy directory-lock clients; old directories retain
their stricter hour-old, dead-owner, no-container recovery rule. Publication
treats the pathname as the exact destination (`ln -T`), so an existing legacy
directory cannot turn acquisition into successful creation of a link inside it.
Legacy owner liveness is `/proc/<pid>` existence: denial of permission to signal
a process is never treated as evidence that it has died.

`experiments/owned_container.sh` owns what a wrapper may reap and the CPU
budget it hands a container (#375). A container's name is a mutable label
anyone can hold; its id is the identity Docker assigns at creation. So the
helper launches with `docker run -d --cidfile`, which puts the 64-hex id on
disk between creation and start, and addresses every later `logs`, liveness
probe and `rm -f` by that id -- a name already in use is refused (exit 2),
never removed, because the party entitled to clear it is whoever took it. A
`tessera.owner` label carries the serve lock's own `pid:start:nonce` token for
a human reading `docker ps`; it is never what the reaper matches on.
`moe_greedy_smoke_pair.sh` reaps through it on EXIT and on INT/TERM/HUP, so a
signal during startup no longer leaves a serve alive under a released lock;
SIGKILL runs no trap and is a stated limitation. The id is taken from a cidfile
rather than from a `docker create` whose id is handed to `docker start`,
because PrismaBuild's docker shim refuses `docker start` outright
(`tools/docker`, `_starts_unowned_container`, exit 125): a container started
that way carries none of PB's ownership labels, so the create/start spelling
cannot run inside an admitted action. The same helper passes the launcher's own
affinity mask through as `--cpuset-cpus` and states `OMP_NUM_THREADS`,
`MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MAX_JOBS` at its size: a host
export does not cross into a container, a `--cpus` quota changes no CPU count a
library can read, and `_NPROCESSORS_ONLN` still reports all 20 host CPUs inside
a cpuset (`experiments/container_limits_probe.sh`, sparky, PB action `00869be43ebc`).

`serve_and_dump_kl.sh` reaps its named container on every exit, including an
unexpected shell failure. Successful removal is remembered so normal exit
preserves the collected log. The wrapper releases its serve lock only after
removal succeeds; failed cleanup retains ownership and refuses certification.

`experiments/serve_metrics.sh` owns the speculative-decoding refusal for every
wrapper that dumps logprobs (`serve_and_dump_kl.sh`, `decode_regime_kl.sh`,
`tessera_plugin_served.sh`): spec-decode makes `/v1/completions` return the
draft model's numbers, so a serve publishing `vllm:spec_decode` may not be
measured. The check fetches the **complete** `/metrics` response to a file and
greps the file — never `curl | grep -q`, which cannot detect the condition it
owns, because `grep -q` exits at the first match, curl then fails its write,
and under `set -o pipefail` the `if` reads false and the wrapper dumps anyway
(tessera#247, the same early-consumer-exit already fixed in the startup-log
gate). A transport failure, a non-200 and an empty body each refuse: a serve
that cannot be asked is not a serve without spec-decode. The response the gate
read is kept beside the serve log as the evidence for that verdict.

### 4.4b The export writes only where the runtime routes it

A wire is only worth writing on a Linear the runtime hands to this plugin, and
on GLM most attention is not one: `LinearBase.__init__` takes
`UnquantizedLinearMethod()` in the `quant_config is None` branch **without**
calling `get_quant_method`, so a projection built with `quant_config=None` is
invisible to every quantization plugin — it cannot refuse, warn, or see the
prefix (issue #99). `runtime_contract.json`'s `construction` block (contract
v11) publishes, per architecture, which Linear patterns the runtime offers a
quant config; the rows are generated from the census receipts under
`docs/measurements/construction/`, which `tools/tessera_construction_census.py`
observes by building the model the way the loader does with a probe quant
config. The export refuses a planned module that is not `offered`, names the
prefixes, and offers two escapes: `--passthrough-unrouted` (source precision,
the safe direction) and `--allow-unrouted` (write it anyway, stamped into the
manifest's `serving_gate`).

A row is a *normalised* pattern over many modules, so the census does not let
one member speak for the rest: it keeps the first answer and records the exact
prefixes that differed under `disagreements`. Those rows now travel into the
block, their patterns are struck from `offered`, and `classify_construction`
answers `disagreement` for every member of such a pattern (issue #204). A
4-layer cut of a 92-layer model observes four members of each pattern, so a
pattern that answered both ways clears none of them — reading the first
member's `True` as a clearance is how a wire lands where the runtime builds
BF16. No committed receipt carries a disagreement, so the key is absent from
every current row.

**The census also attests each Linear's geometry** (tessera#377). A row records
`output_sizes` — vLLM's `ColumnParallelLinear.output_sizes`, the per-member
list a merged/QKV Linear is built with, `[output_size]` otherwise — and the
entry carries it under `output_sizes` (per pattern; a disagreeing pattern is
struck, as from `offered`). `contract.output_partitions` reads it by
checkpoint module name through the same mapper replay. After the construction gate, `dense_ownership.partition_members` pairs each source tensor with consecutive, complete runtime partitions in order.
A tensor in one partition keeps its role name and can have explicit padding.
A tensor across multiple partitions gets one role per partition, named `<leaf>.<index>`.
Row offsets count from the first row of the source tensor.
The exporter refuses sliced tensors with padding and source boundaries that cut a partition.
This is what LFM2's `short_conv.in_proj` needs — one checkpoint tensor built as
`MergedColumnParallelLinear(output_sizes=[dim]*3)` — and what
`sharding.plan_shard` refused at load when the exporter declared one role
against three partitions. The manifest stamps `geometry_attested` per module
and `serving_gate.geometry` (attested / unattested / row-sliced modules). A
receipt that predates the field attests nothing: roles stay per source tensor
and the manifest says so. The LFM receipt
(`docs/measurements/construction/lfm25-8b-a1b-eugr-0281rc1.json`) was re-taken
on the pinned EUGR image on 2026-09-06 and attests `short_conv.in_proj` as
`[2048, 2048, 2048]`, `self_attn.qkv_proj` as `[2048, 512, 512]` and the dense
`feed_forward.w13` as `[7168, 7168]`; the GLM and Qwen receipts predate the
field. The census stamps the image the launcher declared (`--runtime-image`,
checked by `runtime_image.declared_reference` exactly as the route census
does); an operator-typed image string is refused. `plan_shard`'s refusal is
unchanged; it is the gate that caught this.

The census answers "which patterns" in the *runtime's* namespace and a
producer names modules in the *checkpoint's*, so the two are joined by
`contract.vllm_module_name` -- the one place this repo computes what vLLM
would do rather than reading what it did. The algorithm is code
(`WeightsMapper._map_name_with_shard`), not a table, so it cannot be derived
from the receipt: the receipt publishes the rename table and vLLM keeps the
loop. Principle 14 is therefore met by attestation rather than derivation, in
three parts (issue #108):

* **The replay is faithful and its scope is named.**
  `contract._MAPPER_FIELDS_REPLAYED` is `orig_to_new_{substr,prefix,suffix}`,
  applied in vLLM's order with vLLM's semantics -- a substring rule replaces
  *one* occurrence, and the prefix and suffix loops fall *through*, each rule
  seeing what the last one rewrote. All three differed before #108, and none
  can fire on the two committed censuses, which is why it went unseen.
* **Every other field refuses, by name.** `_require_replayable_mapper` raises
  on any non-empty field outside that set -- `orig_to_new_renaming` (a list of
  transformers objects, not replayable from JSON), `orig_to_new_regex`, a
  populated `orig_to_new_stacked` (which `get_unstacked_mapper` empties, so a
  populated one says the census fell back to the raw mapper and the receipt's
  own field name is wrong), and whatever vLLM adds next. The refusal fires at
  export, where the bytes are decided.
* **The census admits every field, so the refusal has something to see.**
  `tools/tessera_construction_census.py::_weights_mapper_table` reads
  `dataclasses.fields` off the runtime's own mapper instead of a hardcoded
  four-name roster, which used to drop `orig_to_new_regex` and
  `orig_to_new_renaming` on the way into the receipt -- so a producer reading
  that receipt would have mapped the name as though the rule were not there.
  The receipt shape is unchanged for a mapper using only the replayed fields,
  so the two committed censuses stand as taken.

The attestation itself is `test_vllm_module_name_agrees_with_the_real_weights_mapper`
in `tests/test_serving_name_mapping.py`: inside the pinned image it runs the
committed receipt tables *and* synthetic tables built for the three
divergences through both the real `WeightsMapper` and `vllm_module_name`, name
by name, and fails on any disagreement. Receipt:
`docs/measurements/construction/vllm-module-name-attestation-2026-09-04.md`.

### 4.4c A LANE inside a route is gated too, and by the rung

`check_recipe` asks whether the *route* publishes a decode for these bytes.
That is not the same question as whether a named *lane inside* the route can
read them, and the second one had no producer side at all until issue #104.
The window GEMV (`kernel_window_gemv`) repacks each column's code stream at
that column's own rate and has a 16-row lane only where 16 codes of R bits are
one 64-, 32- or 16-bit chunk (`chunk_width_supported` in
`csrc/window_gemv.cu`), so it reads `SUPPORTED_RATES = (1, 2, 4)` and nothing
else -- R = 3 would need 6-byte lanes. A rung is a *root* rate that
`grammar.bresenham_rate_schedule` realises
by mixing the two rates bracketing it -- so q256 1006 (root 3.93) is columns
at rate 3 and columns at rate 4, and **every** unit of such a checkpoint
refuses the lane at load, module by module, through a substitution the route
reports as a served module. All six allocated checkpoints held on the
build box at the time carried a rate outside the set, so no artifact we held
could exercise the lane at all; those checkpoints are box-local and are not
in this repository.

The legacy GEMV and both debug decoders check the prepared unit before they
pass tensors to the extension. They require legacy word order and apply the
published column-rate, window-width and start-state rules. The native GEMV
also traps on both CUDA and HIP if an item has no kernel for its rate and
rows per lane, or if `item.ncols` is negative or exceeds `max_cols`.

The native GEMV requires 16-byte alignment for the value table and item descriptors.
GEMV and window decode require contiguous, 8-byte aligned int32 words for their paired loads.
Window decode requires a contiguous CUDA int32 permutation vector with one entry per output column.
Value-unit preparation copies a misaligned table into aligned storage.

The GEMV applies the FP32 row scale once. When one item covers all columns,
the kernel scales its completed sum. When items split the columns, they add
unscaled FP32 partials into the caller's zeroed output and a small in-place
kernel on the same stream scales each reduced row sum.

**The set has one home, and it is the kernel** (issue #145).
`csrc/window_gemv.cu` declares `TESSERA_GEMV_RATES(X) X(1) X(2) X(4)` and
`TESSERA_GEMV_WINDOW_BITS 14`; every rate dispatch in the file is *generated*
by expanding that list, and every window width -- template argument,
`TORCH_CHECK` and its message -- is that macro. `tessera.kernel_roster` (parse
only, torch-free, so a producer without torch can read it) parses the
declaration off the same path `kernel_window_gemv._ext` hands to
`cpp_extension.load`, and `SUPPORTED_RATES`, `WINDOW_BITS_SUPPORTED`,
`serving.ext.WINDOW_GEMV_LANE.requires` and hence the contract's published copy
are all that one parse. A rate therefore exists in the kernel and in the
eligibility gate, or in neither. Before #145 they were three literals tied to
each other by tests and to the kernel by nothing -- and already reading
differently: `switch (it.rate)` spelled rates 4 and 2 as case labels and
reached rate 1 through a `default`, so the source parse the issue proposed
would have answered `(2, 4)`. `tests/test_kernel_roster.py` pins that no
second spelling comes back: no rate switch hand-writes a case, no window width
is a literal, the parse fails closed on a source it cannot read
(`KernelSourceError`, never an empty roster), and the packaged contract's
`requires` is checked against the parse directly rather than through the two
Python spellings between them.

The predicate is therefore published (`runtime_contract.json` v12,
`native_extensions[].lane.requires`) and, since contract v20, it is the
lane's **whole** predicate (#264): beside the rates, window, body and plane
it states the decoration classes the loader refuses by name -- RELEASE
overrides, diagonals, rotation, a TP shard's start state
(`slicing.slice_unit` stamps `INITIAL_STATE`; the kernel supplies
`state_{-1} = 0` itself) and the grid's arity. Four published conditions
against nine refused was #104's failure mode one class over: a TP row
shard read `READABLE`, exit 0, at preflight while every module fell back
at load. One loader clause stays unpublished on purpose --
`prepare_from_parsed`'s scalar-256-native grid check is an entry-point
fact of the E4M3 table build, and the same extension reads BF16 window
wire through `prepare_value_unit` (a scalar grid of 65536 codes), so
publishing it would call wire unreadable that the lane serves. Excluded
from the contract is not homeless, though: that clause's three legs -- a
`native` byte map, 256 codes, arity 1 -- live in
`alphabet.PayloadGrid.hardware_byte` and
`alphabet.require_hardware_byte_grid`, and the window GEMV loader, the
Triton lane's `window_code_table`, `decode.materialize_fp8` and
`fp8_route.prepare_tessera_fp8_module` call it rather than spell it (#277).
The lane predicate's own
decision has ONE home, `scheme.decide_lane_requirements`: the plan-time
gate, the byte-time report, the loader and `bf16_route`'s gate all decide
a unit through it over the published block, so the predicate and the
loader agree by construction, and a requirement the contract grows is
*refused* by any gate that has not learned it -- on the plan side too,
which used to skip unknown fields. The block is read on both sides:

- **Plan time.** `tessera.export_serving --require-lane LANE` checks each
  selected recipe before encoding. The extension must back the family and
  structure. For an LM head, a dispatch launch must also match the activation
  contract and, if specified, the target platform. The wire check uses the
  recipe's grid arity and per-code column rates. An explicit plan checks only
  the recipes it uses. The manifest records the flag as `requires_lanes`.
- **Part validation.** Validation and assembly require each part's
  `requires_lanes` list to match the sealed `require_lane` option after
  removal of duplicate names. Assembly writes that verified list.
  Both check the parsed head wire against its declared scheme and dense reader.
  They apply the reader's cut check to every rank at the recorded TP size.
  They check the stored rates even when the required lane list is empty.
  The fused CUDA readers require one run or two adjacent rate runs.
  The Triton T8 and T16 readers accept every run that their compact repack supports.
  The mandatory RDNA readers require a constant rate in each 16-column group.
  The lane predicate uses the wire's actual rates, window width, body, scale
  plane, grid arity, release overrides, diagonals, start state, and rotation.
- **Serve time.** `tools/tessera_route_census.py --require-lane` (or the
  artifact's own `requires_lanes`) makes an arm in which the lane took zero
  modules in every phase a REFUSAL, and writes a `lane_engagement` block
  (`tessera.serving.census`) whose `all_required_engaged` is `true`, `false`
  or `null` -- the third meaning nobody said what to require. A load-time
  lane refusal is a value on the layer (`telemetry.note_lane_refusal`), so
  the receipt says *why* the lane took nothing instead of leaving it on
  stderr.
- **Serve time, one field over.** `--require-decoder` is the same refusal for
  the launch rather than the lane: every Tessera module in both driven phases
  must report the named decoder, and a named decoder that took zero modules is
  refused from the other side. Without it the per-module check only asks that a
  record's `(symbol, decoder)` pair be one its route OWNS -- and a route that
  still publishes a materialised fallback owns that pair too, so a green
  receipt can describe a serve in which the native decoder never ran. The
  `decoder_coverage` block is written whether or not anything was named, so a
  reader can tell "nothing was required" from "everything required was
  measured".
- **After the fact.** `tools/tessera_lane_preflight.py` answers the same
  question from the bytes of a checkpoint somebody else built, over every
  unit, and exits non-zero. It decides each unit through
  `scheme.lane_wire_report` — the byte-side twin of the plan-time gate, over
  the facts `scheme.wire_facts_of_parsed` keeps off the parse — so the same
  four published requirements are read on both sides. It checked only the
  rates until issue #206, which made the offline checker weaker than the gate
  it exists to double-check: a unit at rate 4 with an L=12 window on a LUT
  plane was published `READABLE`, `reachable: true`, exit 0. A requirement the
  contract grows and that reader has not learned raises rather than passing,
  and a directory holding no `.wire_bytes` is a refusal rather than
  `READABLE 0/0`. Its report is `tessera.lane_preflight/2`, which carries the
  requirements each verdict was decided against and the refusals by name.

The rate axis was **not** narrowed to fit the kernel: it is 2-D and
continuous by design, and pinning the format to three values so one lane can
be exercised would pay a permanent quality cost for a measurement
convenience. The kernel's constraint is the kernel's; the checkpoint comes to
it (`docs/measurements/tessera-gemv-lane-reachable-2026-09-03.md`). Scope:
`TESSERA_BF16_K1`'s attested rung is q256 1792 -- root 7 exactly -- so that
family's streamed GEMV lane is unreachable at its own attested rung for the
same reason, and no BF16 receipt covers it.

The lane belongs to **both** window routes, and the published table says so
since contract v14: `bf16_route.prepare_bf16_gemv` repacks through
`kernel_window_gemv.prepare_value_unit` exactly as `fp8_gemv` does and
branches its `apply` on the same `layer.tessera_gemv`, so
`native_extensions[tessera_window_gemv].routes` lists `TESSERA_FP8` and
`TESSERA_BF16`. It listed one until then, which said a BF16 serve is
unaffected by whether the `.so` mapped -- the exact claim a consumer keys a
serve fingerprint on.

**Item tables are shared between replicas, and a replica is a repack layout**
(tessera#297). A `WindowGemvUnit` plans its item tables at preparation --
`plan_items` reads the run table back to Python, which the compiled forward
cannot -- and `with_plan(share_from=)` lets a fleet of identical units plan
once by handing a replica the donor's `items_by_mt`. An item is `(tile, rate,
col0, ncols, word0, ...)`: word offsets into *this unit's* repacked words,
derived from the repack's run table `(rate, col0, ncols, word0)`, its tile
count and its device -- none of which `Plan` (the launch shape) says
anything about. The licence to borrow used to be `share_from.plan == plan`
alone, so a same-shape donor at another rate (rate 4 where the recipient is
rate 2: `word0` strides 64 words per column against 32) installed
descriptors addressing words the recipient does not own, and the kernel read
past its body. `Repacked.layout` now names exactly what `plan_items` reads --
`tiles`, `columns`, `runs`, `word_layout`, `device` -- and `with_plan` reuses a donor's
tables only under an equal layout, refusing a mismatch by the component that
differs (`GrammarError`, before any launch). The codes, the column
permutation (items address permuted columns; `perm` is applied to `x`) and
the row count within the last tile are deliberately not in the layout: they
change no descriptor. A donor under a *different* plan is, as before, simply
not shared from -- the unit plans itself, correctly, and the caller saved
nothing -- so that arm stays a convenience and not a refusal.
`experiments/bench_kernel_window_gemv.py`'s cold-unit replicas (one repack,
cloned words) have equal layouts and keep sharing.
`tests/test_kernel_window_gemv.py` holds the proof's rate-2/rate-4 pair on
CPU and a device check that a shared replica answers within the bound of its
independently planned twin over a nonconstant table.

### 4.4d The expert stack is a STRUCTURE, not a module

**Research TP2 ownership.** `ResearchSelectedMoeConfig` defaults to
`expected_tensor_parallel_size=1`; an explicit value of `2` must agree with
the runtime's actual TP size. Each rank validates every original full expert
wire during its loader callback, then uses `plan_shard` and `shard_parsed_roles` to cut gate
and up independently along their output rows and down along its input columns.
The existing packed FP8/window owners retain those local roles and preserve
nonzero row-cut initial states. Construction allocates zero-byte wire loader
anchors; finalization joins and stacks already local prepared roles and checks
the complete original length/stride contract, without a full padded wire bank. There is no checkpoint rewrite or persistent
full decoded expert stack. Global expert IDs and router weights are unchanged;
the method returns the rank's partial output, leaving shared-expert combination
and the final all-reduce to stock vLLM. EP, DP, PCP, SP, EPLB, runtime padding,
deferred finalize, and disabled final reduction are refused. This remains
eager research construction, now selectable through the explicit checkpoint
block in `TesseraConfig`; whole-engine fit requires its own receipt. In particular,
stock FP8 activation quantization after SwiGLU is rank-local, so the native
comparator is stock TP2 on independent full-weight slices, not a bit-exact TP1
FP8 output. See `docs/design/glm-packed-moe-tp2-research.md` for the source-bound
slice and memory contracts. The native research harness distinguishes direct
runner entry (one internal trained-gate call) from the pinned GLM wrapper
entry (wrapper plus runner, two gate calls), observes the effective router
logits, and retains failure diagnostics before checking counts. Native07 completed both ranks on unchanged stock vLLM: direct decode,
controlled all-288-expert selection, clamp stress and empty inputs have exact
selected tiles/scales and zero output difference against independent stock
TP2. The nonempty trained-gate runner and GLM-wrapper controls each observed
one method call, one shared-expert call and one final reduction; rank partial
and combined outputs matched stock TP2 exactly. The expert-wire fixture
repeats original projections, while the trained gate and shared expert come
from layer 3; trained routing reached 8, 167 and 21 distinct experts. This
does not establish diverse-expert full-model quality, whole-engine fit or
throughput. See `docs/measurements/glm-tp2-hessian-integration-20260908/`.

**Research selected decode.** `PreparedWindowBatch.decode` and
`PreparedTesseraFp8Batch.decode` accept an explicit `backend="torch"|"triton"`.
`ResearchSelectedMoeConfig.decode_backend` forwards that explicit choice through
the research lifecycle; the prepared layer's research decoder label names
that same explicit backend. The default remains the eager Torch reference. The CUDA-only Triton selection
uses `kernel_window.decode_selected_windows` to read the owner's existing
rate-group packed planes, gathers, shifts, column mapping and expert alphabets
straight into one fresh `[selected, steps, columns]` output. The alphabet dtype,
expert order/repeats and initial-state pad are preserved. The chunk bound limits
launches; chunks do not retain separate output buffers. There is no alternate
wire decoder owner, repack, or persistent decoded expert pool. Device IDs are
checked asynchronously and kernel reads are masked independently against
invalid experts. Scalar layout fields and tensor fingerprints are checked
before backend import or launch; changed preparation metadata is refused.
This is an eager research API, without a graph-capture claim
or a new production-eligible runtime cell.


A Tessera scheme carries `structure`, and it selects the vLLM method rather
than decorating it. `dense` is one `tessera.fused` container per `LinearBase`.
`routed_moe` is a `RoutedExperts` stack: one container per expert per
PROJECTION -- the granularity the checkpoint's tensors, the runtime's shard
ids (`w1`/`w3`/`w2`) and `tessera.moe_layout`'s cells all already have -- and
the sidecar declares the expert count plus the two GROUPS the fused-MoE kernel
reads (`w13` = gate then up in one matrix, `w2` = down), each with its own
geometry, roles and rungs. Per group it declares a `wire_stride`, not a
`wire_bytes`: the manifest writes `global_scale` as an exact varint ratio, so
a blob's length follows its data and differs expert by expert at one shape and
rung, and what a rectangular parameter can promise is the row width. The
blob's true length rides beside it and
`moe_layout.unpack_moe_wires` refuses a stride that is not the maximum its
lengths imply -- the one check that catches a sidecar disagreeing with the
bytes.

`scheme.MOE_GROUP_PROJECTIONS` derives canonical role names from the runtime's
shard order and is shared by the exporter and reader. The scheme refuses any
other role names or order, even when the blobs agree with the sidecar; `w13`
also requires equal gate/up row counts, because the runtime splits its tile
at `N`. Matching total `[2N, K]` geometry alone does not prove that boundary.

`tessera.serving.moe_route` decodes those containers into exactly the
parameters vLLM's own per-channel FP8 MoE path reads (`w13_weight [E, 2N, K]`
and `w2_weight [E, K, N]` in `float8_e4m3fn`, `w13_weight_scale [E, 2N, 1]`
and `w2_weight_scale [E, K, 1]` in fp32) and then IS
`CompressedTensorsW8A8Fp8MoEMethod` at `strategy: channel`: the same
`select_fp8_moe_backend`, `convert_to_fp8_moe_kernel_format`,
`make_fp8_moe_quant_config` (`per_out_ch_quant` and `per_act_token_quant` both
true) and `make_fp8_moe_kernel`. It writes no kernel. That the runtime's
fused-MoE kernels *accept* a per-channel weight scale on sm_121 is read off
the runtime's own `is_supported_config` predicate, never asserted
(`experiments/results/moe_decode_target_probe.json`: MARLIN, HUMMING, TRITON
and BATCHED_TRITON accept `(kFp8StaticChannelSym, kFp8DynamicTokenSym)`).

The wire parameter carries its OWN `weight_loader`, because
`RoutedExperts.weight_loader` dispatches on the substrings `weight`/`scale`
and would return `False` for `w13_wire` -- writing nothing, silently
(`docs/measurements/tessera-moe-wire-loader-2026-09-03.md`). What
`load_weights` calls is `param.weight_loader`, so the parameter is the seam.

Which families have a production expert route is `scheme.MOE_BUILDERS`, and
`TesseraConfig.get_quant_method` dispatches a `routed_moe` stack to its
family's builder off that table exactly as a Linear is dispatched off
`ROUTES`. Three families have one. `TESSERA_FP8` is the route above, and
`TESSERA_BF16` shares it (tessera#609): the same `moe_route` builder on the
compact lane, with raw BF16 values and FP32 row-scale epilogue math.
`TESSERA_NVFP4` uses `tessera.serving.nvfp4_moe_route` and the native
E2M1 WINDOW owner. The shared compact validator reads one framed unit per
expert projection and checks its actual metadata before a rank-local cut.
Gate/up rows and down columns follow the group's TP plan.

One `WindowUnitAxis` per group stores projection inputs in preallocated
structure-of-arrays storage. Each prepared unit copies into its expert slot;
its temporary storage is not retained as a separate expert pool.
The finalizer builds `FusedRoutedE2M1MoE` and releases the intake owner.
It retains separate gate, up, and down weight globals. It preserves the
checkpoint's reciprocal input-scale reduction. The runtime runner retains
shared experts and TP reduction; the native owner preserves router-weight
placement and its fixed-order output sum.

The dense and routed owners declare every retained tensor by reference.
Resident prices include code tables, packed words, scale planes, incoming
state, run metadata, descriptors, epilogue ratios, and static input scales.
The routed E2M1 owner retains no persistent counter table; each launch allocates its own work counter.
They do not charge a materialized whole weight or obsolete TCQ tables.
Historical A4ExpertAxis destination and shared-LUT receipts remain history;
they do not describe the current WINDOW owner.
The stock modelopt parameters remain zero-size loader anchors. Their
loaders reject stock checkpoint bytes instead of allocating an expanded
expert pool. The calibrated static input scale is required for every
expert projection. A missing or invalid scale refuses finalization.
The native owner uses one input scalar for gate/up and one for down, with
the checkpoint's existing reciprocal reduction and rounding sequence.

The method is modular by its own definition. It does not own a stock MoE
kernel or experts class. The runner retains its shared-expert behavior.
The native owner executes fused gate/up, the intermediate activation
quantization, routed down, and the fixed-order token sum. The actual
entry point is `tessera.routed_fused_e2m1.FusedRoutedE2M1MoE.__call__`.
Its trace decoder is `native_routed_fused_window_e2m1`. Those names are
dispatch facts, not current serving attestations. The row table, graph
packet, and full-model quality receipts must earn their own qualification.

A builder is a
dispatch fact and not a served qualification: the
`routed_moe` cells for this family are `lane_eligibility`'s to publish from a
container receipt. Contract v28 publishes two, at q256 896, eager and resident,
on the two-rank stub serve's image; contract v32 (tessera#506 leg 2, the
2026-09-18 re-stamp at the top) widens both to the full trellis domain
[128, 896] step 128, so an NVFP4 stack at an in-domain rung exports without
`--allow-unserveable` and only an off-domain rung needs the override.
Compressed BF16 expert wires use the compact row-scale epilogue path,
with or without a research-selected block. Contract v59 withdraws all
historical BF16 routed cells. A production BF16 expert export needs the
explicit unqualified override until a new served census supplies cells.
Plain source BF16 passthrough uses
`quantization_config.ignore`. Both production routes refuse, by name:
expert parallelism and EPLB (the stride invariant needs every expert's blob
and the parameter is `[E, ...]` by global id), a residency other than
`resident`, a non-gated MoE, and any expert/hidden/intermediate size that
disagrees with the sidecar; the FP8 route additionally refuses tensor
parallelism inside an expert outside the research-selected path, where the
NVFP4 route cuts it at load. When a checkpoint carries
`research_selected_moe`, only the stacks that block serves
(`ResearchSelectedMoeConfig.applies_to`: FP8/E4M3, BF16/BF16) take the
selected owner; an NVFP4 stack beside them takes its production builder, and
a block that names no stack it serves is refused at config parse.

**The exporter writes it.** A `--plan-json` entry keyed `<moe>.experts` -- the
STACK, not one of its leaves, because vLLM builds one method for the stack --
gives every expert of it one rung; `tessera.export_serving` then writes one
container per expert per projection under `<moe>.experts.{e}.{proj}.wire`,
derives each group's `wire_stride` as the maximum over that group's blobs, and
declares the `routed_moe` scheme through
`scheme.validate_tessera_moe_scheme` -- the reader is the gate, so the writer
is held to it before the config is written rather than at load. Everything the
route would refuse at load has a plan-time twin (`plan_expert_stack`): a family
with no expert route, an expert population that is not exactly the source
config's declared `0..E-1` -- an interior gap, a missing tail expert, or a
truncated contiguous prefix alike, because `E` comes from config.json
(`_stack_config_geometry`, the same contract the packed path has always proved
against; tessera#213), a missing projection, geometry that differs across
experts or from the config's `hidden_size`/`moe_intermediate_size`, and rows
or columns the route cannot cut. A dense Linear failing the last of those is
passed through when it was implicitly planned; a stack cannot be, because vLLM
builds one method for the whole of it. The construction
gate covers the stack too, through the census's `offered_non_linear` row --
a `RoutedExperts` stack is not a `LinearBase`, so it is recorded there and a
classifier reading only `offered` called it `absent`. An unplanned stack is
untouched: source precision, named in `ignore` at the FusedMoE prefix.
`experiments/moe_write_readback_check.py` writes a stack on the CPU and reads
it back through the plugin's own functions -- scheme validation, per-container
parse, `unpack_moe_wires`, `prepare_tessera_moe_experts` -- and it is where the
stride stops being an argument: at one shape and one rung the blobs of a group
differ in length, because the manifest's `global_scale` is an exact varint
ratio whose width follows its value. On the GPU,
`experiments/moe_route_load_probe.sh` takes the same bytes further: its
`positive_exported` arm loads what the exporter wrote through
`RoutedExperts.load_weights` and executes it through vLLM's own fused-MoE
kernel, matching the arm the probe encoded itself digit for digit while the
bytes on disk differ.

The unpacked source grammar has two attested spellings for that same route.
GLM owns the stack at `mlp.experts` and calls its source leaves
`gate_proj`/`up_proj`/`down_proj`; LFM2.5 owns it at
`feed_forward.experts` and calls them `w1`/`w3`/`w2`. The exporter normalizes
both to the scheme's canonical roles but keeps the source spelling in each
emitted wire name, so the model's own `FusedMoEFactory(ckpt_names=...)` mapping
supplies the shard id to the wire parameter's loader. Two source spellings for
one canonical role are refused rather than resolved by checkpoint order.

The LFM construction row is derived from
`docs/measurements/construction/lfm25-8b-a1b-eugr-0281rc1.json`, taken on the
exact EUGR 0.28.1rc1 image recorded in that receipt. It offers
`model.layers.*.feed_forward.experts` as a non-Linear `RoutedExperts` stack;
the `short_conv.conv1d` projection is never offered and remains source
precision. This records construction eligibility only: the dense runtime
attestation remains on its own pinned image, and this row does not promote a
routed-MoE quality cell.

The PACKED 3-D source layout is accepted only under an explicit plan
convention. `out_first_chunked` is `gate_up [E, 2N, K]` with gate then up and
`down [E, K, N]`; `in_first_interleaved` is `gate_up [E, K, 2N]` with gate/up
alternating and `down [E, N, K]`. The exporter checks those exact shapes
against `config.json`, slices canonical per-expert gate/up/down matrices, and
stamps the convention as `source_layout` on the routed-MoE scheme and each
manifest role. It does not infer either fact from dimensions: when `hidden_size
== 2 * moe_intermediate_size` gate/up is square, and no dimension states
chunked versus interleaved. A missing or unknown convention is refused before
encoding. Old schemes default to `unpacked_per_expert`, the only source layout
their writer supported.

Contract v16 adds exactly two `routed_moe` cells: E4M3/q1024, resident, eager,
sm_121, on the exact EUGR image, for decode and batch. The full LFM2.5 receipt
has all 22 planned stacks / 2,112 projection containers and observes M1 decode
and M64 prefill on the modular TRITON route. Its source-bound usable BF16
teacher comparison covers 4,096 prefill positions: top-1024 KL lower bound
0.0831613565, top-1 agreement 85.1074%, with the recorded tail/upper-bound
limitations. This is not full-vocabulary KL or decode-quality evidence, and
no new numeric quality threshold is implied. Exact identities and results are
in `docs/measurements/tessera-lfm-campaign-2026-09-04.md` §§7–8.

**What is NOT claimed.** The eight dense cells and their default image remain
unchanged. Compiled/streamed MoE, other MoE rungs/images, TP>1 and expert
parallelism remain unattested. The historical three-stack GLM cut's unusable
reference still cannot support a quality verdict. Construction capability is
not itself attestation; the full LFM artifact, census and quality receipts
supply the narrower served claim.

The full-model LFM teacher campaign uses
`experiments/ts5_lfm_teacher_bound.py`: the encoder's sealed source identity
must match hashes of the BF16 source both before and after its read-only
serve. Its receipt binds those checks to the exact image, corpus, tokenizer,
eager prefill mode, dump and build sidecars, and reference-usability result.
The earlier revision-labelled teacher remains historical evidence; checking
its dump hash now does not retroactively establish loaded-weight identity.
This is provenance for the quality measurement, not a new quality threshold.
The separate census/student stages in `ts5_lfm_served_bound.py` likewise
compare every merged shard and sidecar with the checked assembly seal before
and after execution, mount the exact model directory read-only, and preserve
the raw census or matched teacher/student comparison alongside their hashes.
The default artifact and seal remain `full-model` and
`merge-action-r1/artifact-seal.json` under the campaign directory. Explicit
`--model` and `--seal` overrides must be supplied together; the seal's
`checkpoint` must exactly name the selected model before the driver resolves
the path. The driver uses that resolved path for identity checks, the read-only
mount and the student launch. The receipt records both selected paths and the
seal hash. Selecting a new pair never edits the original pair.
Each stage owns one exclusive GPU reservation through verified cleanup.
The teacher and plugin-student wrappers pass `TESSERA_KL_TOPK` to both the
server's logprob limit and the dump request's explicit `--top-k`; a nondefault
support request must not silently fall back to the dump tool's default.
The teacher and served-stage drivers share `experiments/ts5_stage_cleanup.py`.
Container ownership begins only immediately before their launch call; a
prelaunch name collision is observed but never removed by the refusing action.
Cleanup stops telemetry first, joins it for at most two seconds, and shares
one 90-second deadline across all Docker/GPU subprocess waits, within the
120-second outer cleanup grace. Failed inspections or an exhausted deadline
produce an unsafe cleanup receipt; they never count as an empty process list.
An explicit positive `--attempt` selects fresh output, container and local
census paths after a failed stage. Automatic retries retain the same attempt
and refuse its existing directory; no previous receipt is overwritten.

### 4.4e The selected producer: what its receipt proves, and what it never claims

A partition producer that claims a genuine lineage is **selected**, not
trusted: it names its interpreter in `TESSERA_PRODUCER_PYTHON` and its source
in `TESSERA_PRODUCER_SOURCE` (the checkout's `src/tessera`), and
`tessera.export_serving.authenticate_producer_python()` -- called first in
the exporter's `main`, before any source or output operation -- refuses every
non-genuine spelling by exact variable name and returns the receipt the
artifacts seal.  With no selection the exporter is exactly what it was.

The receipt (`tessera.producer_python.v1`) is a proof, not a claim; each
field is earned or there is no receipt:

- **The interpreter**, by exact absolute path against `sys.executable` --
  never by the resolved binary alone, because different environments share
  one resolved executable -- and by the executable file's own sha256, beside
  `sys.prefix` and the process's observed Python and torch versions.
- **The code**, twice over: the source reference must be a clean Git
  checkout at a 40-hex HEAD that `git merge-base --is-ancestor` proves
  descends from the genuine ancestor
  `b770727c50eef822132518bdc4fd6efe84359c9e`, with no modified or untracked
  file under the package (a dirty clone cannot claim its HEAD commit) -- and
  the expected payload's bytes are read from the HEAD tree's OBJECTS (one
  `git archive` pass), the packaging config included, because a status check
  alone can be concealed from (assume-unchanged, skip-worktree); the
  payload is that HEAD tree **projected to exactly what a wheel built from
  the committed packaging config ships**
  (`tessera.source_profiles.shipped_payload_paths`, derived from
  `[tool.setuptools.packages.find]` and `[tool.setuptools.package-data]` --
  `tessera._dev` is repository tooling and no wheel carries it).  The actual
  payload is the tessera the selected interpreter **imported**, and it must
  be that interpreter's installed distribution --
  `importlib.metadata` restricted to the imported holder, `locate_file`
  demonstrating the payload, and every already-loaded `tessera.*` module --
  the actual executing exporter included, whether canonically imported or
  Python's `-m` `__main__` -- originating in that payload, bound by
  module-relative name, so an installed `__init__` beside a shadowed
  submodule is a refusal and a PYTHONPATH or experiments-shim shadow is
  refused even when its bytes are equal.  The two payload digests
  (`tessera.package_source.v2` framing) must match, the shipped roster must
  match file for file, and `serving/runtime_contract.json` must match byte
  for byte besides -- the source profiles cover code, not data.  A transient
  install-vs-checkout drift is a refusal, not a tolerance.
- **No environment claim substitutes for any of it**: `TESSERA_GIT` is never
  read on this path.  A selected producer stamps its receipt's verified
  `git_head` as the manifest's commit -- a wheel built from a local source
  archive has neither `.git` above it nor a direct_url commit, and the
  receipt's exact Git payload proof is the stronger authority.  The
  unselected exporter keeps `git_hash`'s existing git/`TESSERA_GIT`/install
  fallbacks unchanged.

The partition stamp carries the receipt **inside** `export_partition.identity`,
so the merge's existing exact comparison refuses joins across producers,
across scale bindings, and across a part written before receipts existed --
no schema bypass, no compatibility shim, no waiver.  `runtime_image` stays
what it always was: the reader/runtime image the parts are destined to serve
on, pinned by the dispatch command -- never a claim about the process that
wrote the part; a selected host producer executes its own venv, and its
environment is the receipt, not the image.

A fused module can consume weights from two source shards and write its wire to one output shard.
The exporter writes only shards with output tensors.
It derives each checkpoint's byte total and each partition's shard hashes from the output index.

The staged action also refuses an exhausted remaining deadline before
starting either correctness or probe work; zero is never passed to GNU timeout.
Both export wrappers require `PART_BOUND_S` in 1..2700; zero refuses rather
than disabling GNU timeout. Completion and verified skip call the source-aware
`serving_parts.validate_serving_part`, reusing assembly's single
`_prove_part_contents` owner for exact source ownership/stamped shards, complete
index, actual tensor headers and output seals/shards. Both paths reject duplicate
keys in the part manifest and in the part and source configs and indexes. The proof
compares JSON values by type and value, including nested values. It matches the
model config to the source and the research MoE metadata to the sealed identity.
The direct exporter also rejects duplicate keys in the source config, source
index, and input plan.
It requires a nonblank string in `quantization_config.format` and a list of
strings in `quantization_config.ignore`. A part cannot ignore a target it declares.
Assembly also checks for conflicts between parts. Missing sealed payloads
retain the serial file-open refusal; extra/unindexed shards still refuse
directory coverage before publication. Integer partition/batch
carriers must agree across the top-level and sealed identity records.
Current calibration, authority, scale and plan snapshots must equal the
exporter's consumed identities before
an exclusive atomic marker publication; validation/publication failure is
nonzero even when the exporter returned zero. Reused source digests retain
the existing cache's explicit proof receipt, never an empty-seal completion.
The exporter computes the raw plan SHA-256 from the same `read_bytes`
snapshot it parses as UTF-8. It records the digest and schema declaration
in the manifest and the part identity options. Part validation and assembly
check those fields against the sealed values by JSON type and value. If an
older part lacks a sealed schema, the manifest may omit it or declare the
supported schema. Assembly requires agreement on the schema and shared
identity across parts. Completion also checks the current digest, schema,
and plan entries against the consumed values. Two plans with equal
allocations and different bytes have different identities.

The default unit-profile driver authenticates and records this receipt in its
own process before source or CUDA access. Provisioning constrains environment
names to one parent-relative component and exclusively reserves a fresh venv
and owned temporary build directory; no pre-existing build path is removed.
The committed packaging parser preserves Python 3.10 through the declared
conditional `tomli` dependency, not an implicit interpreter-version cutover.

The repository caller `experiments/submit_gb_d1_producer.sh` forwards both producer selectors unchanged into all three job requests.
It preserves the historical scientific inputs and resource bounds.
It uses the wrappers in the current checkout, not the separate frozen GB and D1 checkouts.
The caller requires both selectors by name and never derives them from the current directory.
The exporter owner authenticates the producer before constructing the commands.
`tools/_flux_gpu_jobspec.py` submits and collects the three Flux GPU requests
by default through this caller; `SUBMIT=render` prints them for review.
`experiments/ts91_chain.sh` also submits by default and previews with `FLUX_SUBMIT=0`.
The retained 45/60-minute and 48 GiB requests exceed the launcher's current
submission limits and are refused. Transport evidence does not qualify the
producer workload or its numerical results.
The preflight imports torch and hashes the installed package, so run it in an admitted job.

`SUBMIT=0` authenticates the producer without submission or GPU work. Run this CPU entry as a Flux CPU job.
All caller refusals are correctness refusals in dev and certified modes.
The caller adds no receipt or provenance convention.
The historical caller stays unchanged at `/home/rob/tmp/resubmit-gb-d1.sh`.

### 4.4f The joined fresh encode: a machine schedule, sealed anyway

`--encode-batch N` (default 1) hands N same-shape units of one stack to
`encode_linears_planes`, whose per-unit blobs are byte-identical to the
one-unit encode.  The grouping owner (`export_serving.plan_joined_encodes`
over `fresh_expert_units`, executed by `JoinedExpertEncode`) groups by
`(stack, rows, cols)` across source names within each shard -- a real census
checkpoint names every expert projection as its own tensor, so per-name
grouping would join nothing -- takes each key's units in shard order `N` at
a time, and commits results in the original shard/name/unit order; down and
up orientations simply flush as different keys.  No scheduler, no cache;
temporary batch outputs only.

Because the only defence of "moves no byte" is a test that ran, the knob is
sealed anyway: the effective value is recorded in the manifest
(`encode_batch`, plus the observed per-call width histogram
`encode_batch_observed`) and carried in a part identity's options, so parts
batched differently refuse to merge.  A width-N throughput claim cites the
observed histogram, never the requested knob alone. Merged artifacts sum the
observed-width counts across every part, and omit the whole-run histogram
when any legacy part supplies no observation. A count that is not exactly a
non-negative integer (a boolean, a fraction, a string, a negative) refuses the
merge by name, naming the part and `encode_batch_observed`, rather than being
summed into a histogram the part's input does not establish. So does a histogram
that is not an object, or a key that is not a canonical decimal width from 1 up
to that part's own `encode_batch` (`"08"`, `"0"`, a negative, a non-number, or a
width above the knob), because such a key would read as a width it does not
name. The byte-proof harness
(`experiments/audit_byte_baseline.py`) carries a `batch` matrix over the
joined entry at the rungs the routed census selects, so a change that moves
only joined-call bytes is seen; `tests/test_audit_byte_baseline.py` proves
each row is the digest of one real joined call.

The bounded original-source probe uses that same fresh prepare/encode/finish
owner, without publishing a partial census checkpoint. It uses the same
`expert_work_units` stack binding as the exporter, preserving actual planned
names, membership and order rather than requiring a fixture-only carrier. Its sequential anchor
and joined leg exclude the same source-read interval. Every scheduled batch
is anchored on its exact original units, including tail and shared-setting
widths; a skipped identity cohort cannot enter the timed population. Timed
digests and observed widths are retained and compared again against that
same-unit qualification before any measurement is accepted. Both in-process
profiles precede consumption of the remaining action deadline. The probe
captures each shape/effective-width cohort once, referencing that capture
from later matching batches, and budgets one observed owner batch after
the profile packet instead of spending all timing capacity on duplicate profiles.
The matched owner/anchor helpers retain CUDA as their default while allowing
real CPU tensor execution for behavioral byte/timer tests; the native driver
still refuses a missing GPU. A partial schedule names the remainder and reports only completed qualified work; it
does not publish complete-stack minutes. A completed schedule prices each
measured shape against the declared whole-stack population, never an
imbalanced prefix or an unmeasured effective-width population.
Neither this packet nor a new producer adopts a native reader or serving pin.

### 4.5 The census attests the route, not the quality -- and engagement, not agreement

`experiments/ts5_moe_served.sh` requires success from all three arms: the
teacher dump, the student comparison, and the route census. Successful KL
arms cannot turn a failed census into a successful campaign action.
The census mounts the resolved checkpoint at `/model:ro` and writes to `/census`.
Before serving, `experiments/ts5_sidecar_check.py` reads the indexed shards
(or all safetensors files for an unindexed checkpoint), requires exactly one
wire per declared expert and role under its canonical or runtime shard name,
and refuses a repeated tensor name across shards before aggregating their
headers. It recomputes each group's maximum wire length from those headers. A missing
projection cannot pass merely because another wire has the declared stride.

Routed layers record the rank-local rows, columns, expert count, and ordered projection names for both w13 and w2.
The route census checks these fields against each checkpoint group at the observed tensor-parallel size.

The route census emits `tessera.serving.route_census/2` with its measured
`runtime={image,execution_mode}`. Its `tessera.cell-launch-agreement.by-structure/1`
aggregate contains `tessera.cell-launch-agreement/3` per-structure blocks under
that context. Each record resolves its rung through its declared owner; a MoE
stack has one rung only when every group and role agrees. Dense cells cannot
cover routed experts, and absent MoE cells remain explicitly unattested. A
routed record retains its exact observed backend suffix; matching also accepts
the route-owned base symbol when a cell publishes that entry point. An
explicitly backend-specific cell still requires that exact backend.
Compiled dense per-cell agreement remains unsupported because its trace combines
launches across shapes. A compiled routed-MoE record can agree only when the
record and the runtime-scoped cell each name one launch. Unsupported records
are counted as unattested and retained verbatim in the receipt.

An eager record attests the regime its forward RAN, not the one its phase is
named after. The phase label is what the census asked for; `M` is what the
machine did, and resident FP8 publishes one launch pair for both regimes, so an
eight-row forward filed under the decode phase used to be counted as covered,
agreeing decode evidence (issue #207). `scheme.eager_regime_problem` owns that
rule — `regime_of_m` for the map, `parse_eager_shape` for the spelling — and
both readers call it: `census.cell_launch_agreement` refuses a covered eager
record whose shape is absent, unparseable, or of the other regime, and the
census's own `phase_shape_problems` now reads every record against its own
phase instead of asking only whether the two phases differed somewhere. A
refused record is counted unattested and its problem makes the block disagree.

Lane eligibility schema v5 additionally requires each cell's `runtime` scope:
an exact `image` manifest reference and a nonempty, distinct `execution_modes`
list (`eager`, `compiled`). Image and execution mode participate in overlap
and lookup alongside platform, family, structure, token-count regime and
residency. A missing context or mismatched image/mode is unattested; the global
serve-image pin (`versions.attested_on.image` at v5, `versions.default_serve_image`
since v6) is never an implicit cell fallback. Its existing
dense pin remains unchanged. The eight dense cells preserve both measured
execution modes on that pin; the migration receipt records the historical
headers and their contemporaneous global image binding separately, because
those older census files did not each record a digest. Existing cell IDs stay
stable, with an optional hash of canonical runtime scope to distinguish
disjoint variants; IDs must be unique, and explicit fields decide eligibility.

Lane eligibility schema v6 (contract v17, #131 and #133) makes a cell name
its own evidence instead of borrowing a global. `versions.attested_on` is
gone: it did double duty -- the toolchain the contract was written against
and the runtime the cells were measured on -- and was false for the two
`routed_moe` cells (measured on the EUGR image under vLLM
`0.28.1rc1.dev397+gfd4a15126.d20260904`, not `vllm/vllm-openai` under
0.28.0). Each cell's `runtime` now carries `vllm` and `torch` as its own
receipt records them, beside the v5 `image` and `execution_modes`
(`contract.RUNTIME_SCOPE_KEYS` / `RUNTIME_VERSION_KEYS`;
`cell_runtime_versions` requires the closed object, `cell_runtime_scope`
stays the census's lenient join reader), and the validator refuses two
toolchains under one digest. `versions` is closed to `{tessera,
plugin_entry_point, default_serve_image}` and every field is checked;
`default_serve_image` is the pin of §4.4a and must be an image some cell
attests. Every cell also carries a required, closed `evidence` object --
`{grade, artifact, kl: [{kind, top_k, regime, execution_modes, receipt}], smoke:
{status, receipt, attribution, control, record}}` (`contract.EVIDENCE_KL_KINDS`,
`EVIDENCE_SMOKE_STATUSES`, `EVIDENCE_GRADES`, `EVIDENCE_RECEIPT_ROOT`,
schema v7's `EVIDENCE_SMOKE_ATTRIBUTIONS`, `EVIDENCE_CONTROL_REFERENCES`,
`EVIDENCE_CONTROL_OUTCOMES`, and schema v9's `EVIDENCE_SMOKE_INTERFACES`,
`EVIDENCE_SMOKE_FORMS`, `EVIDENCE_SMOKE_RECORD_KEYS`,
`EVIDENCE_SMOKE_ROW_KEYS`) -- so a gate can read what
grade of evidence a cell rests on, never prose. The premise this corrects:
every served KL in this repository, dense and MoE alike, is a `kl_tool`
top-1024 teacher/student-intersection lower bound, so no cell grades
`kl_full_vocab`; what separates the cells is the regime the bound was
scored in, the execution modes, the smoke on record, and the population. A
`kl` entry must be in the cell's own regime (a prefill bound written into a
decode cell is refused -- the confusion #133 is about), and `grade` is
derived from the entries and checked, like `executes`: `route_only` when
nothing attests quality in the cell's regime, else `kl_lower_bound`, else
`kl_full_vocab`. Contract v67 (tessera#1152) adds a third kind,
`graph_equality`, for the decode compiled path. It is not a KL bound.
The record cites the open graph gap and attests no equality, compiled KL, or compiled scope.
A CUDA-graph serve replays decode batches, so the kind
is decode-only and refused elsewhere. It carries no top-K number and never
raises the grade. On the shipped table every decode cell
is `route_only` and cites the open gap
(`2026-09-30-glm-nightly-cells-and-graph-equivalence.md`) as one
`graph_equality` record, and no decode cell claims a compiled KL. Two cells were not `route_only`:
`tessera_e4m3_k1_dense_sm121_decode_streamed`
(`tessera-decode-regime-kl-2026-09-03.md` eager,
`tessera-compiled-decode-kl-r6-2026-09-04.md` compiled) and, from contract v24,
`tessera_bf16_k1_dense_gfx1201_decode`
(`tessera-gfx1201-bf16-k1-served-2026-09-13.md`, eager) -- and both were scored
against the dense window-GEMV dispatch, so contract v31 withdrew their cells
with it (tessera#538). The bounds are not retracted and their receipts stay in
the tree; what was retracted is the claim that this build executes what they
measured. Since that withdrawal no cell publishes an asserted smoke word
either: the `record`-derived ones are the `routed_moe` cells (contract v21) and
the two gfx1201 cells that were the first dense cells to carry one.
`qualification` is not overloaded with the grade.

A smoke can also name the **control** it was compared against (schema v7,
contract v18, #195), because `status` alone was deciding admission and could
not carry the decision. Under v18 both `routed_moe` cells recorded
`repetitive`, and the BF16 **source**, given the same prompt on the same pinned
image, eager, returned the identical completion character for character
(`docs/measurements/moe-evidence-debt-2026-09-04.md` §7), so the repetition was
the model and the prompt. That fact lived in prose while PrismaQuant's pin
refused the whole routed-MoE lane on `status` -- right under the rule it was
given, wrong about the runtime. So `smoke.control` is `null` or the closed
`{reference, outcome, receipt}` of a reference run
(`reference: bf16_source`; `outcome: identical_completion |
different_completion`, which says the completions match or differ and never
that the reference was healthy), and `smoke.attribution` is **derived** and
checked the way `grade` is derived from `kl`. Since schema v9 it is derived
from `smoke.record` where a smoke has one and from `control` where it does not
(the two may not both be present); the v7 control branch reads: no control
`unattributed`, `identical_completion` `shared_with_reference`,
`different_completion` `not_shared_with_reference`. A consumer refuses on
`status == "repetitive"` **and** `attribution != "shared_with_reference"`,
never on `status` alone.

The control turned out to be half the fix (prismaquant#198): a reference
that degenerates too removes the evidence *against* the route without adding
any *for* it, and a status-only consumer went on refusing -- rightly, since
principle 5's "generates correctly" leg had no positive record for routed
MoE. Contract **v21** supplies the record
(`docs/measurements/moe-smoke-recorded-2026-09-05.md`): the same student and
its source, one arm at a time on the same pinned image, eager, resident,
seven prompts in two request forms, every completion kept on both arms. Raw
continuation -- the v17 prompt and three passages ending mid-sentence -- ends
in a cycle on the **source** on all eight (prompt, form) pairs and on the
**student** on seven of the eight (the exception, campaign P2, does not cycle
but wanders): the checkpoint is the instruct model and a raw continuation is
not its trained interface. Both halves of that: a sentence stating the shared
degeneration while leaving out the student's residual is the prose form of the
defect #327 is about. Every count here is the cells' own `smoke.record` rows,
and `tests/test_cell_evidence.py` asserts them off the record.
Through the checkpoint's own `chat_template.jinja` (byte-identical on both
arms) three questions carrying the same content read `recorded` on **both**
arms in **both** forms -- no cycle, an on-topic answer, the model's own EOS --
under a rule the receipt states and `tests/test_moe_greedy_smoke_rule.py`
pins (repetitive iff the completion *ends* in a cycle of at least two full
periods; `not_recorded` iff the completion is empty, because nothing is not a
completion for a verdict to be true of, and two empty arms would otherwise
manufacture a positive record out of two non-answers, #327; the v17
observation is its positive control). Every completion the receipt scored is
non-empty (L is 16, 64 or 292-512 on all fourteen rows), so no verdict in it
moves; a pair joined after the rule changed says under which rule each arm ran
(`rule_at_run`). v21 retired the v18 control from the cells: its outcome
vocabulary attributes a *symptom*, and a recorded smoke has none for it to
attribute (the arms' recorded completions are not identical -- greedy coherence
is claimed, closeness is not, and that is the batch cell's KL entry). No grade,
rung, route or byte moved; the decode cell still grades `route_only`.

The smoke instrument's shared `aggregation()` import also checks that the
resolved contract module is its own checkout's
`src/tessera/serving/contract.py`. An incomplete checkout cannot borrow an
importable host installation's aggregation. Both the preflight and the join
enforce this origin check; the wrapper runs the preflight before either
serve, so a provenance mismatch refuses before spending GPU work.

Lane eligibility schema **v9** (contract v22, #327) makes the status word
**derived**, because v21 left the word itself unowned. The per-completion rule
was stated and pinned, but the **aggregation** -- which set of completions
makes a cell read `recorded` -- was stated exactly once, in a dated
measurement file, in the existential form *at least one prompt reads
`recorded` on both arms in the campaign form*. Nothing said why "some" rather
than "all"; nothing derived it; no test computed it
(`tests/test_cell_evidence.py` verified the word by substring-matching two
markdown lines, so re-running the smoke with a different
result changed no test); and the condition was satisfiable by an **empty**
completion. A rule that decides a field a serving gate reads does not live in
append-only history (AGENTS.md rules 2, 4 and 10). Its own justification did
not fit the rows that satisfied it either: `campaign` labels a *sampling
shape*, and the three prompts carrying the positive record are chat turns
through an *interface* the v17 campaign never sent. And because v21 retired the
control in the same release, a consumer could not tell the two `routed_moe`
cells -- whose smoke cycles on seven of fourteen completions -- from the two
dense BF16 cells whose smoke never cycled at all: after v21 both carried the
identical `{recorded, unattributed, null}`.

**`smoke.record`** is what a word is now read off: `null`, or the closed
`{instrument, rule, reference, rows}`. `instrument` is the repository path to
the code that owns the per-completion rule; `rule` is that code's own statement
of it, quoted verbatim, so the rule is readable at the pin (the wheel does not
ship `experiments/`, and a tree test pins the two equal); `reference` is `null`
or a name from `EVIDENCE_CONTROL_REFERENCES`; `rows` is a non-empty set of
distinct `(prompt, form)` pairs, each `{prompt, form, interface, status,
reference_status}` with verdicts from `EVIDENCE_SMOKE_STATUSES`, `interface`
from `EVIDENCE_SMOKE_INTERFACES` (`raw_completion` | `chat_template`) and
`form` from `EVIDENCE_SMOKE_FORMS` (`campaign` | `pure_greedy`). No number
lives in a cell here either: `L`, the period and the periodic suffix stay in
the receipt and the record carries the verdicts read off them.

**The aggregation**, in one home (`contract.derive_smoke_status`, restated here
and nowhere else), beside the `grade`-from-`kl` and `attribution`-from-`control`
derivations:

* `repetitive` when some row cycles on this cell's arm and the reference does
  not. A degeneration the reference does not share is this route's, and that is
  the whole content of the word.
* else `recorded` when some row reads `recorded` on this arm **and** on the
  reference (on this arm alone when no reference was run) -- the positive
  record principle 5's "generates correctly" leg asks for.
* else `repetitive` when any row cycles at all: every cycle is shared, but
  nothing positive was recorded, so there is no record to publish.
* else `not_recorded`: nothing came back.

The threshold is neither "some prompt" nor "all prompts"; it is derived from
what the word is a claim **about**. `status` is a claim about this *route*, so
an observation the unquantised reference reproduces is not this route's --
the same principle schema v7's `control` was added for, applied per
`(prompt, form)` instead of once per cell. `attribution` carries what that
leaves behind, still derived and still checked, now off the record: no
reference arm or no cycling row `unattributed`, every cycling row matched by a
cycling reference row `shared_with_reference`, otherwise
`not_shared_with_reference`. `status` is stored, derived and checked exactly as
`grade` is, so a re-run of the smoke that came back differently fails a test
rather than leaving a stale word standing.

On the shipped table **no status word moved**: both `routed_moe` cells still
publish `recorded`, and it is now the word their own record derives -- 14 rows,
6 reading `recorded` on both arms, 7 cycling on the student, all 7 of those
cycling on the BF16 source too, 0 cycling on the student while the source
answered. What moved is `attribution` on those two cells, `unattributed` ->
**`shared_with_reference`**, derived and checked. That is the field that makes
the residual `repetitive` observation machine-readable, it is what separated
these cells from the two dense BF16 cells (`recorded`, `unattributed`, no
reference arm) until contract v31 withdrew those, and it gives the consumer
rule above a real cell to read again.
Every row names the **interface** it was taken on, so a consumer reads what the
measurement actually found: through the checkpoint's own `chat_template.jinja`
both arms answer with their own EOS; under raw continuation both arms --
student *and* BF16 source -- end in a cycle. That could not be carried at v8:
v8's `smoke` has one slot for a word that is interface-dependent, and v8's
`control.outcome` vocabulary was written for a one-prompt smoke, so on a
fourteen-completion record a bare `identical_completion` cannot say *which*
prompt -- true about the observation and misleading about its meaning, the
exact defect v18 existed to stop.

**An asserted status.** `record` is nullable, and a cell whose record is `null`
publishes an **asserted status**: a word a person read off a receipt, which no
validator can check and which `contract.smoke_status_is_derived` reports
`False` for. Two cells were in that state -- `tessera_bf16_k1_dense_sm121_decode`
and `..._batch`. Their receipt (`tessera-bf16-route-served-2026-09-02.md` :83)
predates the instrument and records one greedy continuation from four census
arms of the same route: one prompt, no per-completion scoring, no reference
arm, so there was no per-`(prompt, form)` table to transcribe and nothing here
invented one. What would have given them a derived status is a **measurement**,
not an edit: `experiments/moe_greedy_smoke.py` run against a serve of that
artifact with its own tokenizer, and a BF16 reference arm beside it. Contract
v31 withdrew both cells with the dispatch they attested (tessera#538), so no
cell publishes an asserted status today and the rule above is the whole of the
claim. The remaining cells that ran no smoke have nothing to record.

v9 is **not additive**: a v8 reader must not read a v9 document, because
`record` is a key its closed `smoke` object does not know and -- the reason the
version exists -- because a v8 reader goes on treating a status word as
asserted prose when it is now the checked output of a stated rule. No rung,
route, activation contract, launch, grade, KL entry, qualification, TP/EP bound
or byte moved.

*History: the two LFM-evidenced routed E4M3 cells this paragraph describes
were WITHDRAWN at contract v38 (tessera#604), because they named the
materialised FP8 launch this build cannot make. Their receipts stay in the
tree.* Rob decided #133 on 2026-09-04: both `routed_moe` cells keep
`device_qualified`, with the evidence debt recorded rather than closed. Read
the two cells as qualified on **one artifact, one residency mode, one
execution mode, one regime** -- an LFM2.5-8B-A1B E4M3/q1024 checkpoint served
resident and eager on the pinned EUGR image -- whose only quality number is
the batch cell's top-1024 lower bound of 0.0832 (upper bound 1.179); the
decode cell grades `route_only` and rests on the census. That is not thinner
than the dense cells on the `grade` axis, where each MoE cell sits exactly
where its regime's dense cells sit; it is thinner on three axes the table
shows less plainly: the MoE cells attest `eager` only where the dense cells
attest `eager` and `compiled`, they require `TESSERA_SERVE_MODE=resident`
because streamed routed MoE has no route, and the population is one model
with no field to say so. The measurements that would thicken it, ranked with
their costs and with the field each one changes, are in
`docs/measurements/moe-evidence-debt-2026-09-04.md`; the cheapest that moves a
`grade` is a decode-regime top-1024 bound on the artifact that already
exists. That one was blocked and is not any more (tessera#192): on a hybrid
conv/SSM serve the decode sweep could not reach M = 1 at all, because vLLM
runs its prefix cache in `mamba_cache_mode=align` there and only a prefix the
serve has already *answered* is resumable, so a sweep that visits each length
once resumed one stride behind and forwarded `stride+1` rows. `kl_tool
--decode-prime` lifts it by issuing each scored prefix once unscored first;
the teacher half is dumped and fingerprinted on the cells' own digest
(`docs/measurements/hybrid-decode-prime-2026-09-05.md`). The student dump and
the compare are still owed, so no `grade` moves yet. Receipt existence is
`tests/test_cell_evidence.py`'s (the wheel ships no docs); the LAWS tables
are that file and `tests/test_serving_contract.py`.

A cell's `predicates` list narrows the cell to units for which every
`{fact, op, value}` row holds, and the validator refuses anything outside the
closed grammar (`contract.CELL_PREDICATE_FACTS`: `payload_family`, `k`,
`n_sub`, `rate_q256`, `role_split`, `in_features`, `out_features`;
`CELL_PREDICATE_OPS`: `equals`, `in`, `multiple_of`, `at_least`, `at_most`;
values typed per op; one row per `(fact, op)`). Until #134 the field was
required and never read, so `["anything"]` validated. Every published cell
carries `[]`: each is unconditional over its scope. A consumer that cannot
resolve a predicate refuses the cell, never skips the rule, and that refusal
is now a gate rather than a sentence: `contract.refuse_unevaluated_predicates`
raises on any cell whose `predicates` is non-empty, and both consumers of a
cell call it -- `scheme.attested_cells` (so the export gate and
`refuse_unserveable_wire` with it) and `census.cell_launch_agreement`. Neither
selects on a predicate, so the first narrowed cell would otherwise have been
read as unconditional. Publishing one is a consumer change, not a document
change.

The census requires `--runtime-image` as an exact digest reference, checked
before loading vLLM, and since #132 that flag is a CROSS-CHECK rather than the
source of the scope: the launcher resolves the image through docker's
`RepoDigests` and exports the resolved reference and its record into the
container, the census compares its argument against that record, and a run
where the two disagree -- or where the launcher declared no image at all --
refuses before the first model load. There is no opt-out, because a receipt
stamped `operator_asserted` is the same defect wearing a field name. Nothing
inside a container can ask the daemon what it is running, so this is the
LAUNCHER'S DECLARATION and is named one throughout: a host process can export
the same pair by hand, so calling it an attestation would claim more than the
mechanism delivers, and a misnamed claim about another runtime is worse than
an absent one (principle 6). The receipt therefore records the mechanism in
`runtime_image_declaration` (`source`, the two variables, and the record
verbatim) and its absence marks a receipt written before this gate. Making it
unforgeable needs something the launcher cannot write from outside -- a digest
file mounted read-only, checked against the pin -- and until that exists the
honest name is the whole of the guarantee. Its
existing `--compiled` flag determines both the recorded execution mode and
`LLM(enforce_eager=...)`. The plugin wrapper injects its resolved image after
caller-supplied Docker environment arguments; census callers pass that
container value instead of reconstructing an image from the global pin.
Historical tag callers must supply an exact digest for new censuses. Offline
replay reads only the receipt's explicit runtime context: missing context
remains unattested, and a mode contradicting the receipt's `compiled` field is
refused.

`tools/tessera_route_census.py` records, per residency mode, that every
module serves on its declared family. The join is made in MODULE space: the
route records come off `named_modules()`, the declared targets come off
`config_groups` in the checkpoint's namespace, and the model class's own
`hf_to_vllm_mapper` is replayed over the targets before the two are matched --
the same translation `TesseraConfig.apply_vllm_mapper` makes at load, and
without it a mapped architecture joins nothing. A clean census with exact
bytes is necessary and, by tessera#1, not sufficient. It is also not sufficient
*within* a route: the per-module check is a check on agreement, and the
streamed FP8 route's decode regime legitimately admits both the GEMV pair
and the materialised one, so a serve in which the lane prepared for nothing
passes it module by module (§4.4c). Hence `lane_engagement`: an arm that
requested a route and got zero units on it is a failed census, in a field a
gate reads. The verdict is over the census, not over each phase: a lane owns
a *regime*, not a serve -- the window GEMV decodes M <= 8
(`kernel_window_gemv.GEMV_MAX_M`), so the census's prefill forward takes the
torch decode by design, and only zero modules in *every* phase is the void
the field exists to catch. The per-phase counts stay in the block, and
`all_required_engaged` is three-valued so "nobody said what to require" never
reads as "everything required was engaged".

**A routed expert stack joins by containment, and is graded by its structure.**
vLLM builds one quant method for the declared stack prefix and attaches it to
the `RoutedExperts` child it constructs underneath, so the route record lands
at `<layer>.mlp.experts.routed_experts` while the checkpoint declares
`<layer>.mlp.experts`. An exact-name join reads that as two faults at once --
a served module nothing declared, and a declared module nothing served: eight
problems over three stacks on the first served MoE census -- three records and
one roll-up line in each of the two phases -- every one of them that single
cause. So a record whose `kind` is `moe` joins to the one declared
target that CONTAINS it, and to none if two do -- ambiguity is reported, never
resolved by picking the longer prefix -- while a dense record still joins only
to itself (`join_records_to_declared`,
`tests/test_route_census_module_space.py`).

The structure then decides what that record is graded against. A stack serves
under `TESSERA_FP8` -- same family, same wire, same activation contract -- and
a different dispatch: one launch at every M, with no GEMV lane and nothing
for a compiled forward to combine. Since contract v38 that launch is the
compact window MoE adapter; the materialised launch through vLLM's modular
fused-MoE kernel left the table because this build cannot make it. Resolving the expectation from the FAMILY alone hands the
stack the dense route's pair set and refuses a serve that did exactly what the
route intends, so it comes from the route that owns the dispatch
(`moe_route.census_expected`, the same ownership rule as
`fp8_gemv.census_expected`). Both derive from `dispatch_spec.ROUTE_LAUNCHES`. The scheme reader and the contract
validator share the dispatch and tensor-parallel declarations in `serving.dispatch_spec`.
The producer plan and validator read the routed unit assignment from `structure`. The table's
`structures` axis keeps dense and routed launches distinct. Existing launch
lookups default to dense; routed FP8 admits only its resident compact-adapter
launch, in both regimes. The contract's launch derivation passes each cell's
structure to the same lookup. Its symbol is compared without the backend suffix
the record carries (`...modular_kernel:TRITON`): `select_fp8_moe_backend` is
vLLM's predicate over the kernels on the box, so which backend ran is kept in
the receipt's histogram and is never pinned by an expectation of ours.
The suffix comparison lives in dependency-free
`scheme.moe_census_symbol_base`; the runtime route re-exports that helper.
Receipt agreement therefore needs neither torch nor a vLLM import, including
when comparing routed-MoE records in the pure CI population.

`census.STRUCTURE_BY_RECORD_KIND` maps a record's `kind` to the
`lane_eligibility` structure whose cells could cover it (`moe` ->
`routed_moe`). Contract v15 counted those records but left all unattested.
Contract v16 covers only the measured LFM scope in §4.4, using the owner-to-rung
join and explicit runtime context; the historical GLM receipt does not borrow
the EUGR image attestation. The validator derives the positive
`lane_eligibility.structures` set from those receipt-bearing cells, while
`scheme.STRUCTURES` is only the upper bound on what dispatch can execute. Thus
adding a future dispatch structure cannot attest it by omission from a
hand-maintained "unserved" denylist: without a served cell, naming it in the
structure axis is refused. The axis is a non-empty, duplicate-free string list
and equals the cells' first-occurrence projection exactly; set-equivalent
duplicate or reordered spellings are not a second form of the same contract.

`experiments/ts5_census_check.py` gates a complete dense, routed-MoE or mixed
campaign receipt. Its common plan, merged config and serving manifest must
describe exactly one nonempty quantized population. Dense plan entries name
source weight tensors; their ordered manifest roles join them to the fused
serving owners validated by the shared exporter ownership rule. A
row-sliced owner (#377) declares one role per attested output partition of
ONE source tensor, so the planned-tensor roster counts source tensors, not
roles: counting roles refuses the manifest the runtime builds exactly. Routed
entries name complete stacks, including every expert projection. The existing
`serving_parts.validate_explicit_plan` checks source-leaf/rung coverage and
explicit `BF16`/`PASSTHROUGH` obligations; a `BF16` grid object remains a
quantized wire, distinct from those passthrough strings. Dense scheme
validation checks ordered fused roles, per-role rungs, geometry and container
size. Exact config/manifest owner and planned matrix rosters are required,
with separate routed-summary and whole-population counts. Counts come from
these declarations rather than a campaign roster. The gate retains the
`export_identity.options.plan` binding requirement: a direct export carrying
only `manifest.plan` needs an independently truthful identity seal before this
gate can admit it.
Both driven phases must contain exactly one served record per planned owner,
under the explicit serving-image digest, eager execution and resident mode.
The checker replays construction mapping and ownership, validates launch pairs
and activation contracts even when no cell exists, and requires distinct,
nonempty eager shapes at every owner using the census's shared shape check.
Shapes use telemetry's canonical `M<n>:N<n>:K<n>` spelling; `scheme.regime_of_m`
must map each observed M to the phase it claims. The campaign also compares
N/K with that owner's validated dense or expert tile geometry, so arbitrary strings or
two batch-shaped observations cannot claim decode/prefill coverage.
It preserves actual backend suffixes. Host/container checkpoint paths may
differ: the raw census records `checkpoint_sidecars`, SHA256s of the exact
`config.json` and `tessera_serving_manifest.json` bytes read inside its process,
and the campaign checker requires equality with both supplied file hashes.
Before vLLM loads the model, the census captures the current PrismaQuant
`model_sha` scope, the canonical `weight_content_sha256` over exact top-level
safetensors bytes, and the raw `tessera_serving_manifest_sha256`. The CLI supplies the
weight manifest schema. Before it accesses the checkpoint, the API requires a
non-blank schema string without surrounding whitespace. The census validates
the manifest structure even with `--no-manifest-lanes`. Before copying files or
parsing JSON, the census limits `tessera_serving_manifest.json`, `quant_config.json`,
and `weight_content_manifest.json` to 128 MiB each. It limits `config.json` and
other load configs to 16 MiB each. It resolves the source path once.
vLLM loads the checkpoint in place only when that directory is a read-only mount point.
On Linux, the kernel mount table must contain the exact checkpoint path.
The census checks ownership and rename permissions on all ancestors, including
read-only directories. The census launchers bind the resolved checkpoint at `/model`.
The census checks file change times to detect writes through a writable alias.
For other checkpoint directories, it copies each load file into a private 0700 directory.
It uses FICLONE when available. Otherwise, it copies the recorded number of bytes
and checks for end of file. It checks source file stats before and after the copy
and hashes the private files.
Set `TESSERA_CENSUS_LOAD_VIEW_DIR` to select the private directory's parent.
The defaults are `PQ_LOAD_VIEW_DIR` if set, then the checkpoint's parent.
The parent must be outside the checkpoint.
The census includes every top-level `.safetensors` file and refuses nested
weight containers and symlink entries. The private load view omits root
`shipcard.json` and route-census evidence files unless they have a weight suffix.
The model digest excludes root route-census evidence from its auxiliary files,
including evidence names that end in `.gguf`.
Before load, the census rejects config redirects in the checkpoint root and
the selected tokenizer directory. It maps a local `--tokenizer` into the
verified view. After load, it checks vLLM's resolved model and
tokenizer paths and any resolved speculative model against that view.
Each worker must report the same checkpoint directory, boot ID and mount
namespace as the driver. The census refuses requested multi-node runs
until remote workers can attest their loaded checkpoint.
The census checks the load path for unsafe renames. After the driven phases,
it checks the load files and resolved source again. It records the requested
checkpoint path and removes any temporary view on exit. It writes
`checkpoint_identity` in `tessera.serving.route_census/2` only if the checks pass.
The identity binds bytes to the census and the campaign still checks the
tensor and wire layout.

Set `PRISMAQUANT_ROOT` to a checkout with `prismaquant.serve_checkpoint` when
running `experiments/tessera_plugin_served.sh` for a PrismaQuant ship gate.
The container mounts that checkout read-only and mounts the checkpoint at
`/model:ro`. The launcher uses a private load view for a read-only bind mount
on a writable filesystem. The wrapper forwards a non-empty host
`PQ_LOAD_VIEW_DIR`. A value in `TESSERA_LANE_DOCKER_EXTRA` takes precedence.
The container defaults `PQ_LOAD_VIEW_DIR` to `/var/tmp` and uses `TMPDIR=/ext`
for general temporary files.
The load-view filesystem needs space for the checkpoint when a reflink is
unavailable. The launcher sets `PQ_CHECKPOINT_LOAD` for vLLM after it verifies
the load view. Run ship-gate validation while the serving container is live.
The wrapper retains the serve lock if container cleanup fails. It can reap
its named container when it proves the atomic lock owner is dead and Docker
reports that container as the only running container.
The initial check permits genuinely unattested owners. `--require-attested`
replays the same raw records against the **current** packaged contract and
requires every planned owner of **each structure** covered in both phases,
ignoring stale embedded agreement. The ordinary result preserves real
per-structure unattested counts; covered routed owners cannot attest dense
owners, nor the reverse. Exact runtime image scope remains unchanged and no
new cell is published by this gate. The result fingerprints its inputs and
current contract. This is a
population/dispatch receipt gate, not a wire audit or the separate served-KL
quality gate, and publishes no cells itself.

### 4.5g One rank is not a world

`LLM.apply_model` returns one result per worker and the census read element
`[0]`, so every census described rank 0 and its receipt read identically at
world size 1 and at world size 8. No Tessera artifact therefore has a per-rank
route histogram, and no `lane_eligibility` cell can name a world size from a
receipt (#470).

Three values close that, and none of them changes a single-rank receipt.

`src/tessera/serving/topology.py` declares the topology arguments
(`--tensor-parallel-size`, `--distributed-executor-backend {mp,ray}`,
`--nnodes`, `--node-rank`, `--master-addr`, `--master-port`), the same group
PrismaQuant's gold coordinator exposes, and validates them into engine kwargs
BEFORE the first model load: a census is two loads of 85-160 s, so a topology
mistake found after them is a mistake found at the cost of the run. An unset
argument is absent from the kwargs rather than defaulted, so a command line
written before the group existed reaches `LLM(...)` with the kwargs it always
did. The census runs at node rank 0 (it is the process that holds the model and
reads every worker back), `nnodes` must divide `tensor_parallel_size` (pipeline,
data and context parallel stay 1 here), and a multi-node census names its
backend, plus the master address and port unless it is `ray`, which takes the
rendezvous from the cluster the driver joined. The world the census OBSERVES is
counted from the ranks that answered and must equal the world it requested.

`census.phase_histogram` and `census.join_rank_histograms` are how the ranks
become one receipt. Every rank builds a module for every declared target and
names it identically, so a union would report one served module as one module
however many ranks served it: the counts ADD, per phase and per route key, and
the shapes are a set union because a column-parallel shard's `N` is its own.
The join refuses ranks that drove different phases or one phase at two regimes,
and refuses a phase whose routes do not add up to its module count. At one rank
the join is the identity.

`census.rank_census_record` is the missing half of a route record: a route
record says what a module executed, never which rank's shard executed it, on
which node, on which platform token, in which image. `tessera.rank-census/1` is
`{schema, rank, local_rank, world_size, node, device, platform_token,
runtime_image, histogram, lane_refusals, records}`; the platform token and
image are per rank because a two-box serve can straddle two of either, and a
receipt carrying only the head's would name a scope half the world never had.

The receipt keys are ADDITIVE WITHIN `tessera.serving.route_census/2`, not a
schema bump, and that is deliberate: the acceptance rule for this change is a
TP1 census byte-identical to the one the tool wrote before it, and a bumped
schema string would change every single-rank receipt. So `topology` (what was
asked for, beside `observed_world_size`) and `ranks` (one record per rank)
appear exactly when the world has more than one rank. Their absence is the
discriminator and it means world size 1. Above one rank every problem string is
prefixed with the rank that wrote it, and module names are namespaced
`rank{r}/{name}` where engagement and agreement counts would otherwise collapse
across ranks; `--expect-modules` is checked per rank, since every rank builds a
module for every declared target.

The same convention carries the engine's shape three keys further:
`memory_budget` (the fraction, and the KV byte bound when one was named),
`scheduler` (the concurrent-sequence limit when one was named) and
`decoder_coverage` (the decoders named by `--require-decoder`, the count each
took per phase, and the problems when one took none). They are written
unconditionally so the receipt states the budget it was taken under instead of
leaving it to whoever typed the command; the first two are empty or
fraction-only on an unbounded command line, and `decoder_coverage.required` is
`[]`, which is how a gate tells "nothing was required" from "everything
required was measured".

The deleted `experiments/tessera_plugin_served_tp.sh` drove two boxes: a ray head here, a
ray worker over ssh on the other, one engine at tensor parallel 2. It refuses
before it starts anything if the other box holds no checkout at the same
absolute path or holds a different commit -- ray ships no code, so rank 1
imports the plugin from that box's own disk -- and each box resolves the pinned
image against its own daemon, so each rank records the image its own box
declared. The fabric is named rather than guessed (`NCCL_SOCKET_IFNAME`,
`NCCL_IB_HCA`), ray's memory monitor is off because on unified memory it reads
the GPU's allocation as host pressure and reaps the worker mid-load, and the
containers run on the host network with `/dev/infiniband` passed through. Both
boxes' serve locks are held for the run.

### 4.5b What the contract says a serve EXECUTES, and the join that checks it

A `lane_eligibility` cell says: on this platform, for this payload family and
structure, at these rungs, in this regime and residency, under this exact image
and execution mode, the plugin executes **these launches** on a route with
this status. The launch half is
`executes` -- a list of `{symbol, decoder}` -- and it arrived with
`lane_eligibility` schema **v4** (contract v13, issue #111). Before it, a
cell published the A-side contract and the rungs, and the launch appeared
only inside the cell's `id`: the E4M3 family said `..._decode_scaled_mm_w8a8`
for both regimes and no cell named the window-GEMV lane at all. That was
accidentally true while the lane was unreachable (§4.4c) and false the moment
a rate-constrained artifact was served -- the R1024 census records
`tessera_window_gemv::gemv` on 112 of 112 modules in the decode regime
(`docs/measurements/tessera-lane-eligibility-executes-2026-09-04.md`).

The following are rules rather than measured values:

- **The value is derived, never asserted.** `contract.validate_serving_contract`
  builds each cell's `executes` from `scheme.ROUTE_LAUNCHES` -- the torch-free
  table the routes' own `fp8_gemv.census_expected`, `bf16_route.census_expected`,
  and `moe_route.census_expected` are built from, and the home of
  `WINDOW_GEMV_SYMBOL` -- narrowed by the cell's structure, regime, by the
  residency the cell's `TESSERA_SERVE_MODE` flag names, and by
  the lanes each rung reaches under `native_extensions[].lane.requires`. So a
  cell naming the GEMV cannot outlive `SUPPORTED_RATES` -- which is the
  kernel's own declaration (§4.4c): drop rate 4 from `TESSERA_GEMV_RATES` and
  the document stops validating (`tests/test_lane_reachability.py`).
- **The regime is *this* contract's, and two vocabularies say "decode".** Here
  `decode` is the one-row forward and `batch` is every M > 1
  (`contract.CENSUS_PHASE_REGIMES`, which is also what stamps a census
  record, except under the one-step MTP draft, whose generation phase is
  stamped `batch` because it runs M = 2); the kernel's `decode` is `M <= GEMV_MAX_M` and spans eight token
  counts. Reading the second into a cell is how the batch cell first published
  the prefill launch alone -- true of the 64-row shape the census drives, false
  of the 2-to-8-row forwards the same regime covers, where the lane serves its
  own `gemv` exactly as it does at one row. So the E4M3 batch/streamed cell
  executes **both** launches and the decode/streamed cell executes the GEMV
  alone, and neither is conditioned on a rate.
  `tests/test_serving_contract.py::test_the_launch_tables_regimes_are_the_routes_own_dispatch`
  derives both regime sets from the routes' own `decode_is_gemv`, over every M
  the dispatch distinguishes rather than the two anyone drove.
- **The residency is a condition, not a label.** Both window routes set
  `layer.tessera_gemv = None` in `resident`, so the lane exists in `streamed`
  alone and one rung's decode regime has two answers. The E4M3 family
  therefore carries four cells, and two cells of one `(platform, family,
  structure, regime, runtime image, execution mode)` must cover **disjoint**
  residencies -- otherwise a
  consumer resolving "what runs here" gets whichever cell it read first. A
  cell `id` is now its scope and never a launch, because an id that names a
  launch is a second, unparsed spelling of `executes`.
- **The census closes the loop.** Deriving `executes` proves the document
  agrees with the code; only a serve proves the code agrees with the machine.
  `census.cell_launch_agreement` joins every served route record to the cell
  covering its `(platform, family, structure, regime, residency, rung)` under
  the measured image and execution mode. Since #457 the **record itself**
  carries the platform: `telemetry.ROUTE_FIELDS` gains `platform`,
  `emit_route` stamps the probed token (`backend.platform_of_this_process`,
  resolved once per process -- never `TESSERA_PLATFORM_TOKEN`, which is a
  build-only override), and a record whose platform differs from the block's
  is a disagreement rather than a match. Before that field the platform was
  the tool's own argument, read off the box it ran on, and a `gfx1151` serve
  wrote byte-identical records to an `sm_121` serve of the same artifact --
  so either could be joined to the `sm_121` cell and reported as agreement.
  A record written before the stamp carries no `platform` and is joined as it
  always was; absence is not disagreement. Since #573 the **record also
  names the executed kernel schedule where the dispatch names one**:
  `telemetry.ROUTE_FIELDS` gains optional `kernel_schedule`, threaded from
  each dense/MoE `emit_route(...)` call site (unlike `platform`, which is a
  process constant stamped centrally). `None` is unobserved -- every receipt
  in the field predates the stamp, so absence can never be a disagreement --
  and a present value is the nonempty string the dispatch executed (a CUTLASS
  tag where the mainloop has one; the op node itself on the fused native
  routes, e.g. `tessera::window_gemm_dense`). A present-but-empty or
  non-string value is a producer defect the consumer refuses; nothing is
  emitted with a placeholder. `telemetry.ROUTE_FIELDS` also includes `num_terms`.
  The activation contract supplies the term count. Routed FP8 T2 records 2.
  Contracts without a declared term count record `None`. The census join and every `lane_eligibility`
  cell are unchanged: the schedule rides the observation for a gate to read,
  it does not move attestation.
  The census reads the platform from `backend.platform_of_this_process()`.
  The earlier capability-based key mislabeled gfx1201 as NVIDIA `sm_120`.
  `contract.platform_expectation` returns no launches for a family the contract marks as unbacked on the stated platform.
  It also removes Triton E4M3 launches whose decoder stamp the operand predicate does not select for the stated platform.
  It excludes fused `e4m3mma` launches below `sm_89`.
  It excludes `native_routed_regdirect_e4m3_t2` on every stated platform except `sm_121`.
  It excludes WINDOW NVFP4 T2 launches outside `sm_121` and E2M1 T1 launches outside `sm_120` and `sm_121`.
  These filters also apply when the contract does not name the platform.
  Missing or mismatched runtime context prevents attestation. The gate refuses a covered launch disagreement.
  The route census writes that context with the block. Compiled dense agreement remains unsupported
  because its trace combines launches as `a+b`; a compiled routed single-launch
  observation may be compared with its explicitly scoped cell.
  `experiments/ts111_replay_cell_agreement.py` replays a receipt offline under
  its recorded runtime context. The historical R1024 replay (a box-local run log, not
  a tracked receipt) recorded 112 of 112 in both
  phases and 112 refusals under the pre-#111 negative control; a source receipt
  missing explicit runtime context now remains unattested under v5.

`TESSERA_BF16_K1` gains `executes` and **no** GEMV cell -- its attested rung
1792 is root 7, outside `SUPPORTED_RATES`, so the derivation returns the torch
window decode under `torch.mm` without being told to. The day a reachable BF16
rung is attested the same derivation produces its GEMV cell.

Schema v4 is **not** additive: a v3 reader must not read a v4 cell, both
because `executes` is a key it does not know and because the E4M3 decode
answer it would have read off one cell is now two. As read on 2026-09-04,
PrismaQuant's parser pinned `tessera.lane-eligibility.v3` exactly
(`prismaquant/tessera_runtime_contract.py:120` at its `1eb88c4e`) and refuses
unknown cell keys, so it fails closed (loudly, not silently) against v4 and
the v5 this tree publishes until that repository widens it
(RobTand/prismaquant#189 carries the v5 reader). Schema v6 (contract v17,
#131/#133) is not additive either -- `runtime.vllm`/`runtime.torch` and
`evidence` are new required cell keys and `versions` is renamed -- so the
RobTand/prismaquant#189 reader must widen once more; the v3 pin fails closed against v6 exactly
as against v4 and v5, and a reader that took `versions.attested_on` through
`.get` (`tessera_runtime_contract.py:1168` at `1eb88c4e`) now reads `None`
there and must move to `default_serve_image` and the per-cell toolchain. Schema v7 (contract v18, #195) is not additive for
the same reason and one more: `evidence.smoke` gains the required
`attribution` and `control` keys, and a v6 reader goes on deciding off
`smoke.status` a decision that `status` alone no longer carries -- which is
the failure the version exists to announce. RobTand/prismaquant#192, which
carries the pin, moves its predicate to `attribution`.
Schema v8 (contract v19, #198) requires `evidence.artifact` (§3.1a).
Pre-release readers must accept that scope explicitly; older closed readers
refuse the new schema rather than silently discarding it.

### 4.5h What the contract says a serve EMITS, and why a name was not enough

A cell's `executes` says which launch runs. It does not say what that launch
computes. For the two quantized routes those are different questions, and the
fp4 one went unanswered until contract **v25** (#484).

`activation_contract` publishes `e2m1_group16_ue4m3_static`. Read it
carefully: E2M1 grid, groups of 16, a UE4M3 block scale, a static global. Every
one of those is a *shape*. None of them says how a value becomes a code --
which way an exact midpoint of the code lattice breaks, whether an over-range
block scale saturates to 448 or becomes an E4M3 NaN, whether the element path
carries an intermediate coarser than F32. The document carried no `round`,
`rcp`, `saturate`, `clamp` or `amax` anywhere. And the answer is not ours to
give: `nvfp4_route.apply` hands the frozen copy of the artifact's
`trellis_input_global_scale` (shared by the prepared roles) to
vLLM's compiled `torch.ops._C.scaled_fp4_quant` (`native_ops.native_fp4_quant`),
so the rounding belongs to the pinned runtime.

A consumer that has to price the A side therefore had to re-implement the
quantizer and treat its own model as a runtime fact. RobTand/prismaquant#567 is
that bill arriving: with the global scale and every group's block scale
bit-identical on both sides, the emitted codes disagreed on 3.43 % of elements,
each by exactly one E2M1 step, and nothing in this document could say which
side was right.

**`activation_quantizers` is the answer, and it is generated.** A top-level
block, keyed by platform, then by activation contract, carrying probe groups
and the codes and block-scale bytes the kernel emitted for them. One platform
holds a LIST of attestations, one per image it publishes (tessera#555, schema
v2): the rounding decision belongs to the runtime's compiled operator, and a
consumer admits an fp4 cell only under the attestation whose image is the one
executing.
The required object can have `platforms: {}` when no current activation
attestation exists. An empty root collection publishes no arithmetic claim.
Any claimed platform must still have a nonempty image list. Any claimed
image must still have nonempty contracts. The validator rejects a contract
that no current cell executes. Historical T4 activation receipt bytes are
preserved separately; they cannot qualify the replacement WINDOW route.

- The **inputs** are the repository's. `serving/activation_attestation.py`
  constructs them as BF16 bit patterns and `validate_activation_quantizers`
  refuses a published row whose input is not the one the spec builds. An edited
  input would make the row an assertion again.
- The **outputs** came from the operator and nowhere else, through
  `experiments/attest_activation_quantizer.py`, which the block names so a
  reader knows what to re-run. That script asks
  `nvfp4_route.blocked_scales` for the plane permutation rather than restating
  the hardware's swizzle, and proves the inverse by re-swizzling what it
  recovered.
- Every check the validator makes is *"a nearest encoding, or one of two tied
  nearest"* -- never *"this encoding"*. Which side of a tie the kernel takes is
  precisely the fact being published, so a checker that decided it would delete
  the reason the table exists. `tests/test_activation_attestation.py`
  `test_either_side_of_a_tie_is_accepted` holds that line.
- **Absence is not a default.** A platform or a contract with no entry
  publishes no attestation at all, and a consumer gate must refuse the route
  rather than fall back to its own model of the arithmetic.

**What sm_121 answered**, in the image `versions.default_serve_image` pins,
vLLM 0.28.0 / torch 2.13.0+cu130 on a GB10 at driver 595.84: round-to-nearest
with ties to the **even encoded index**, identical at all four probed used
scales (1.0, 1.5 at two global scales, 1.75 -- three of the four have inexact
F32 reciprocals): `0.25 -> 0`, `0.75 -> 1.0`, `1.25 -> 1.0`, `1.75 -> 2.0`,
`2.5 -> 2.0`, `3.5 -> 4.0`, `5.0 -> 4.0`. One BF16 ulp off a midpoint resolves
to the exact-nearest code every time, so the element path carries no
intermediate coarser than that. The block scale ties to zero at `2**-10` and
**saturates** to 448 at 512 rather than emitting NaN.

That is a **negative result** for the leading hypothesis about
prismaquant#567, and it is published as one: on every boundary this table
reaches, the kernel does what PrismaQuant's oracle models. The 3.43 %
divergence is not a tie-break, not a saturation convention and not a coarse
element intermediate.

**What it does not reach.** Every probe is exact on both sides by
construction, because a table whose inputs are inexact could not be checked
without the checker owning the runtime's own arithmetic -- the thing being
avoided. So the table attests behaviour at exactly representable global and
block scales, and says nothing about a non-dyadic used scale, which is what a
served artifact carries. Closing that needs a bulk differential measurement,
not a contract table.

**What the campaign image answered** (tessera#555, contract v33): the GLM-5.3
serving image
`192.168.1.107/prismaquant/glm53-nope-sm121@sha256:6941847351647ca714bbe7115ce6f627131bf78fc7eff86ddb98b11e6d25b46e`
(vLLM 0.28.1rc1.dev397+gfd4a15126.d20260904, torch 2.13.0+cu130, GB10, driver
595.91.07) emits all 11 probe vectors byte-identical to the stock table, so
the campaign's sparse-MLA/PDL/autotune patches -- Python source only -- do not
move `scaled_fp4_quant`. The image reached the registry by pushing sparklina's
local `glm53-nope-sm121:w7`; the contract names the registry digest, never the
tag. Until a GLM fp4 route-class cell names this image in its runtime scope,
the attestation stays unreferenced -- published so the gate has something true
to read, not as an admission.

### 4.5i What the contract says a serve REPLACES in the stock runtime

`native_extensions` publishes the libraries a Tessera route decodes its wire
through. Since contract v54 a second top-level block, `stock_kernel_overrides`
(`ext.STOCK_KERNEL_OVERRIDES`), publishes the other thing the plugin can do to
a serving process: replace a kernel of the stock runtime, such as an attention
backend's prefill call or a stock unquantized linear, with its own. Such a
replacement reads no Tessera wire and belongs to no route. Its claim is that it
computes the stock kernel's output bit for bit.

Each entry is closed and validated by `contract._validate_stock_kernel_overrides`:

| Field | Value |
|---|---|
| `kind` | What is replaced. Each kind has its own closed `overrides` fields: `attention_backend` names `backend` (the vLLM `AttentionBackendEnum` member) and `kernel` (the stock kernel whose call it intercepts); `model_method` (v58) names `method` (the stock model method rebound, by dotted path) and `kernels` (the stock kernel sequence the replacement computes, `+`-joined in launch order). |
| `enabled_by` | The `TESSERA_*` flag that installs it. One flag per entry. |
| `default` | `off`, the only value. An unset flag installs nothing, so a serve that did not ask is the stock serve. |
| `loaded_by` | The `tessera.serving` module that installs it. |
| `library` | The native library it maps, under the `native_extensions` legibility rules (`_validate_library`), or `null`. |
| `required_identity` | `bitwise_vs_stock`, the only value. |
| `evidence` | The gates the identity has passed, `{gate, receipt}`. Empty until one has. |

The packaged contract is the install path's permission, not the install
path's own constants. `contract.stock_kernel_override_refusal` returns `None`
only when the contract publishes an entry under the flag and the entry names
the same kind, stock object, loader and library prefix the install is about to
use. Otherwise it returns the reason, which is the install line's text, and
nothing installs.

Across both blocks, no published glob may match a library name another entry's
load path can produce, so a residency fingerprint names one library per mapped
`.so`. `tests/test_serving_native_extensions.py` scans every native load
reachable from `tessera.serving` against both blocks, and matches a `CDLL`,
`LoadLibrary` or `load_library` call by its path's basename. A consumer that
fingerprints native residency from `native_extensions` alone does not see an
override's library; it must read this block too.

### 4.5e Per-operator presence, and the two reasons a quantized route refuses

`native_ops.py` binds the two quantized routes to vLLM's own registered CUDA
quantization operators. Until #455 it asked one question -- is
`cutlass_scaled_mm` registered? -- and answered three with it. That reading is
wrong on any build that compiles a subset of them, which is every ROCm build:
the FP8 quantizer can be present while CUTLASS is absent, and the sentinel
reported the FP8 quantizer missing. Tessera calls no operator
`cutlass_scaled_mm` names -- both quantized routes multiply through
`torch._scaled_mm` -- so the sentinel was reading an unrelated kernel's
presence as evidence about the two it does call.

There are now three predicates, one per operator: `has_fp8_quant()`,
`has_fp4_quant()`, `has_cutlass_mm()`. `_load_native_ops` treats the presence
of **any** of the three as "the operator library is registered", which is the
only honest reading of what that guard is for -- the import exists to register
the namespace, and a namespace with operators in it has been registered
whatever subset a build compiled.

Above the ABI probe sits a different refusal, and the order matters:

- **The load's refusal (#457).** Earlier still than the two below, and on a
  path the quantized routes cannot skip: `lane.build_tessera_method` and
  `moe_route.build_tessera_moe_method` call
  `backend.require_platform_backs(family, context)` before they import the
  route module or vLLM's fused-MoE helpers. Those two builders are what
  `TesseraConfig.get_quant_method` calls, so an `TESSERA_E4M3_K1` or
  `TESSERA_E2M1_K2` artifact on `gfx1151`/`gfx1201` is refused before a
  weight is created, before `process_weights_after_loading`, and before any
  HIP kernel is touched. It is the same function and the same message
  `native_ops` raises -- one reader of the platform table, so the two cannot
  word one refusal differently.
- **The contract's refusal.** `lane_eligibility.platforms[<key>].executes`
  says, per payload family, what this platform executes -- an activation
  contract, or `null` for "this family has no native route here". A `null`
  entry refuses **before** the ABI probe, because on a HIP box the FP8
  operator may well be registered and an ABI message would then be about a
  kernel that exists. The message names the backend, the platform key, the
  family and the contract word `unbacked`.
- **The ABI probe.** Unchanged: the pinned vLLM build must register the one
  operator this route calls.

The read is a tri-state, not a boolean, and the third state is the one that
keeps this honest. `contract.platform_execution_contract(family, platform)`
returns `backed` (the entry names a contract), `unbacked` (the entry is
present and `null`) or `unstated` -- the platform is not declared, or its
entry carries no `executes` key at all, which is every contract written
before the platform axis exists. **`unstated` refuses nothing.** A null entry
is an attestation: somebody looked and the route is not there. A silence is
not, and refusing on one would turn it into a claim about a runtime nobody
read. `contract_version` 22 published `platforms` entries with no `executes`
key at all, so while that document was the shipped one every family on every
platform read `unstated` and this module refused nothing it had not refused
before. The axis itself arrives in contract v23 (#456, §4.5f), and the
shipped v23 document is read the same way: `sm_121` names a contract for all
three families, so nothing on an NVIDIA box refuses here; `gfx1151` and
`gfx1201` publish `null` for `TESSERA_E2M1_K2` and `TESSERA_E4M3_K1`, so on
those two the quantized routes refuse with the contract's own word, ahead of
the ABI probe, and the BF16 route does not
(`tests/test_serving_native_ops_presence.py::test_the_packaged_contract_refuses_only_where_it_attests_an_absence`).
A platform the document does not name still reads `unstated`
(`::test_an_undeclared_platform_is_unstated_against_the_shipped_document`).
That refusal has been run on the hardware, not only in a fixture:
`docs/measurements/platform-refusal-gfx1201-2026-09-12.md`.

The BF16 route reaches none of this. It is W16A16: it quantizes nothing, so
it calls no quantizer, and the plugin can therefore load and serve
`TESSERA_BF16_K1` on a vLLM build that registers no quantization operators at
all. That is a static property of the source, pinned by
`test_the_bf16_route_never_reaches_native_ops`, which walks the imports the
files actually write. It is deliberately a narrower walk than
a test selector's graph: a selector must never under-select, so it
adds every reading an import could carry -- the bare package prefix of a
relative import included -- and through that prefix every module in
`tessera.serving` reaches every other one, because importing any of them runs
the package initializer. A generous graph is the right instrument for
choosing which tests to run and the wrong one for a negative claim. Being in
the same process is not a call: `native_ops` is imported on a BF16-only serve
through that initializer, and what makes it harmless is that its module scope
imports only `ext` and reads `torch.ops` nowhere -- both pinned by
`test_importing_native_ops_touches_no_native_operator`.

### 4.5f The platform axis (lane-eligibility schema v10, contract v23)

Until schema v10 `lane_eligibility.platforms` was a set of **keys**, and the
only thing read of it was whether a cell's platform was declared
(`contract.py`'s `cell["platform"] not in block["platforms"]`). A cell is a
**receipt**, so that made "has this been served here" the only sentence the
table could form. There is no way in v9 to say the sentence an RDNA3.5 or
RDNA4 box needs said — *this family has no native route on this device* —
because saying it would have required a serve that by construction cannot
happen. Silence had to stand in for it, and a silence is not an attestation.

A v10 entry says it, per family:

```
"platforms": {
  "sm_121":  {"backend": "cuda", "compute_capability": [12, 1],
              "serve_image": "vllm/vllm-openai@sha256:61fc8a…",
              "executes": {"TESSERA_E2M1_K2": "e2m1_group16_ue4m3_static",
                           "TESSERA_E4M3_K1": "fp8_per_token_dynamic",
                           "TESSERA_BF16_K1": "bf16_unquantized"}},
  "gfx1151": {"backend": "hip", "gcn_arch": "gfx1151",
              "wavefront": 32, "lds_bytes": 65536, "serve_image": null,
              "executes": {"TESSERA_E2M1_K2": null, "TESSERA_E4M3_K1": null,
                           "TESSERA_BF16_K1": "bf16_unquantized"}},
  "gfx1201": { … the same, gcn_arch gfx1201 … }
}
```

**Tessera-16 is the AMD lane.** `TESSERA_BF16_K1` (W16A16) is what RDNA3.5 and
RDNA4 serve; E4M3 and E2M1 are `null` on both because the pinned runtime has
no native route for those bytes on those devices. `gfx1150` is compiled for
and gets no entry until someone intends to serve on it — adding one later is a
one-entry change.

The rules, all of them derived rather than transcribed:

- **`backend` is `cuda` or `hip`, and exactly one architecture key follows
  from it** — `compute_capability` for CUDA, `gcn_arch` for HIP. The device
  *type* cannot answer this: ROCm's torch reports `device.type == "cuda"` for
  an AMD device. A `gcn_arch` carries no feature suffix: `gfx1201:xnack-` is a
  build target's decoration, not a second platform.
- **`executes` names every family in `formats[]`.** A family left out is not
  "unbacked" — it is a question the document declined to answer about a
  platform it declares, and a consumer cannot tell the two apart. `null` is
  how unbacked is said. A non-null value must equal that family's own route
  contract from `scheme.ROUTES`: a platform entry does not get to name a
  contract the dispatch does not run.
- **A cell on a `null` entry is refused.** An unbacked platform states the
  fact in `executes`; it does not mint cells. The two together would be the
  document contradicting itself, and it could not say which half was wrong.
- **`qualification: compile_only` may only carry `route_status: unbacked`.** A
  compile receipt proves a toolchain fact; a backed route needs a device.
  This moves nothing shipped: every v22 cell is `device_qualified` and
  `backed_with_serve_flag`. The reader's half of the same rule is
  `contract.cell_is_device_backed`, and `scheme.attested_cells` applies it: the
  export gate and a manifest's `attested_by` read device-backed cells only, so
  a cell that states the weaker fact is named in a refusal rather than counted
  as a receipt (re-stamp above, 2026-09-16).
- **A platform's `serve_image` is one of its own receipts** — an image at
  least one of *its* cells attests, and `null` exactly when it has no cells.
  `versions.default_serve_image` must be some platform's `serve_image`.

That last rule is deliberately **weaker than the design asked for**, and the
reason is measured rather than a preference. The design said every cell's
`runtime.image` equals its platform's `serve_image`; the shipped document
falsifies it, because `sm_121` already carries two attested images — the eight
dense cells on the vanilla pin and the two `routed_moe` cells on a second
build. Taken literally the stronger rule refuses the contract in this
repository. `test_the_default_serve_image_is_the_dense_cells_image` is the
per-platform form of the same claim, and
`test_the_serve_image_rule_is_the_weaker_one_the_data_supports` records the
measurement so nobody re-tightens it from the design text.

**v23 shipped no AMD cell; v24 ships two, on gfx1201.** A cell is a device
receipt, so the two AMD entries differ by who ran. `gfx1201` receipts were taken
on a Radeon RX 9070 XT under WSL2 (#460), so that platform now carries two
`TESSERA_BF16_K1` dense cells -- decode and batch, rung `q256 1792` -- with
their own image (a private-registry ROCm vLLM digest), their own
`runtime.torch` (a `+rocm` build), and their own evidence, and its
`serve_image` is one of those cells' own image as v10 requires. Nothing about
the entry itself moved, which is what v23 said would happen. `gfx1151` still
carries no cell precisely because nobody here owns the hardware: what a Strix
Halo receipt has to contain, and the scope line it carries, is §4.5d and
`docs/strix-halo-tester-protocol.md`, and a receipt arriving turns that entry
into cells without touching the entry itself.

**What the gfx1201 cells attest, and what they do not.** Both name
`executes [{torch.mm, torch_window}]` and nothing else, derived from
`scheme.ROUTE_LAUNCHES`: rung 1792 is rate 7 and the window-GEMV lane reads
rates `(1, 2, 4)`, so it refuses in both residencies and the route's
materialised path serves. One cell per regime rather than one per
`(regime, residency)` -- the sm_121 dense BF16 precedent -- because
per-residency KL was measured in both regimes and came back bit-identical, so
the residency is not an axis these receipts distinguish. Both grade
`kl_lower_bound` from a top-1024 teacher/student-intersection bound scored in
the cell's own regime. The v23 measurements retained only the top-1024
logprobs (`moe-evidence-debt-2026-09-04.md` §4). `qualification: device_qualified` is
qualified under the receipt's own scope line -- gfx1201 under WSL2 proves the
HIP code path, says nothing about gfx1151 numerics, and makes no performance
claim. No routed-MoE cell: the BF16 MoE builder path was not exercised on HIP.

The gfx1201 receipt uses the registry alias without a port from the daemon's `RepoDigests`.
The image parser also accepts a numeric registry port in an exact reference such as `host:5000/team/image@sha256:<64 lowercase hex>`.
The launcher checks the requested reference against the local image's `RepoDigests`.
The sm_121 image is the default.

**Byte-identity.** A version bump may add a cell; it may not edit a
receipt. `tests/fixtures/lane_eligibility_cells_v22.json` records the
SHA-256, byte length and cell count of the **ten sm_121 elements** lifted out by
exact offsets -- the whole `cells` array until v24 appended two on gfx1201, and
re-spanned there without re-measuring any cell, because hashing the array would
make every later platform's arrival read as an edit to sm_121's receipts. And
`tests/test_contract_platform_axis.py::test_the_ten_sm121_cells_are_byte_identical_to_v22`
hashes the same span of the shipped file — whitespace and key order included
— rather than a re-serialization that could normalize away a real edit. It
is a digest and not a copy of the array for a reason that is itself a rule
here: the array holds the runtime image pin, and
`tests/test_runtime_image_pin.py::test_the_pin_is_the_contract_field_and_nothing_else_holds_it`
refuses a second copy of that digest in any file that acts. A hash pins the
same bytes without holding the pin.

#### What every existing reader keeps reading

| Reader | v22 field | v23 |
|---|---|---|
| PrismaQuant's serve-image pin (`PIN_CONTRACT_FIELD`) | `versions.default_serve_image` | unchanged value — the sm_121 image; a pin bump is commit + contract sha only |
| PQ `lane_specs/tessera.json` `served_activation_quantization.executes`, and the test deriving it from the packaged contract | derived per family from `formats[]` | unchanged for sm_121; a per-platform derivation from `platforms[*].executes` is the producer-side addition |
| PQ `tessera_export_lane.require_executes_derived_from_contract` | `formats[]` | unchanged |
| PQ `serving_profiles.route_status_for(fmt, platform)` | filters cells by platform | unchanged code. A platform key with **no cells** returns `unattested` / `no_cell` — it returns, it does not raise. Two preconditions the v23 entries satisfy: the key must exist in `platforms`, and the v9 platforms parser reads **keys only**, so `backend` / `executes` / `serve_image` under an entry are invisible to it |
| PQ's lane-schema pin (a closed set of accepted schema names) | `…lane-eligibility.v9` | **PQ refuses v23 by schema name until its reader admits v10.** This is the designed fail-closed, not a compatibility break: the schema set exists so that a grammar change cannot be read by the old grammar. `contract_version` itself is not part of PQ's pinned answer, so the version bump alone would not have refused — the schema name is what does, and that is the point |
| PQ `lane_eligibility.ServingContext` / `cell_matches_serving_context` | platform, structure, residency, image digest, mode | unchanged |
| PQ `tessera_menu.route_admission` → activation agreement | compares a priced route's `(act_bits, act_group_size)` to the cell's contract projection | unchanged. With no AMD cells in v23 the check returns on agreement-by-absence and admission is decided by `route_status_for` — fail-closed |
| `contract.cell_runtime_scope` / `cell_runtime_versions` | `runtime {image, execution_modes, vllm, torch}` | unchanged shape; `torch` reads a `+rocm` build on the v24 HIP cells |
| `tests/test_contract_versions_block.py` `VERSIONS_KEYS` | closed set of three | unchanged — platform images live under `lane_eligibility.platforms`, not `versions` |
| `kernel_roster.py` | two `#define`s | unchanged |

The plugin's own reader is the tri-state of §4.5e: `backed`, `unbacked`,
`unstated`. An unlisted platform is `unstated` on the plugin side and refuses
nothing; `null` is `unbacked` and refuses. PrismaQuant, by contrast, refuses
the whole document by schema name until its reader is widened — two different
fail-closed behaviours, both deliberate, and neither one a silent pass.

### 4.5a A served KL names which FORWARD it scored

`tools/tessera_served_kl.py` scores eager RDNA batch forwards against FP64
log-probabilities from a BF16 teacher. Row j predicts prompt token j+1.
The teacher manifest or its digest-bound capture receipt supplies the gate and model hashes.
The scorer projects all scored rows together. Each target's FP32 logprob
must agree with vLLM's prompt logprob. The scorer projects the final row
alone and requires agreement with the greedy sampler.
A `tessera.served-kl/1` receipt records both checks,
the dispatch counts per window and priced module, the resident byte audit, the student weight shard hashes,
and the number of scored windows.
Each scored window must cover every priced module. Every dispatch must report a served RDNA route on the requested platform.
The scorer hashes the student config, serving manifest, optional weight index, and shards before and after vLLM loads the model.

`kl_tool.py dump` has two regimes and they are two metrics. `--regime
prefill` is the default and is every served number this repo quoted before
2026-09-03: it scores prompt positions, so each one comes out of one
many-row forward over the chunk. A lane that serves only small M --
`fp8_gemv` routes `M > GEMV_MAX_M` to the materialised path -- therefore
never executes on a scored forward, and a two-arm A/B over such a kernel
returns a *bit-identical* null in both arms, which reads exactly like a
strong positive result (tessera#83's served leg, tessera#102).

`--regime decode` feeds each chunk's prefix incrementally with the serve's
prefix cache on, so every scored position is an M = 1 forward; the claim is
checked against the serve's own `usage.prompt_tokens_details.cached_tokens`
(hence `--enable-prompt-tokens-details`) and refused when it does not hold.
On an attention-only model that is enough. On a hybrid conv/SSM model it is
not, and the refusal fires on every position: the recurrent state is resumable
only from where a request *ended*, so a sweep that visits each prefix length
once resumes one stride behind itself. `--decode-prime` (off by default, so
the receipts below reproduce request for request) issues each scored prefix
once unscored -- warm-up shaped, no `logprobs`, so it cannot be mistaken for a
scored forward -- before scoring it, and the scored request then forwards one
row. Priming the *shorter* prefix instead does not work, and a serve started
with `--mamba-cache-mode all` is not an alternative: vLLM 0.28.1 accepts the
flag and logs `falling back to 'align' mode`. Both measured in
`docs/measurements/hybrid-decode-prime-2026-09-05.md`.
The teacher must be re-dumped in the same regime, and `compare` refuses a
cross-regime pair outright -- there is no override, because the two regimes
run different kernels over different position sets.

The BF16-reference gate derives its target population from that corpus's
contract before it reads quality. With `prepends_bos: true`, the injected BOS
conditions the first corpus token and every token in every chunk is scored;
without it, each chunk's unconditioned first token is omitted. The derived
count must equal the contract's `scored_positions` and the dump's position
count. It is never inferred from the dump shape: a malformed pair cannot pick
the interpretation that lets itself through.

The same contract owns the decode-to-prefill row mapping.
`experiments/decode_regime_subset.py` publishes the prefill regime restricted
to the decode regime's positions, which is the only reading in which the two
regimes differ by the executed forward alone; a chunk's prefill row stride is
therefore read as the contract's `scored_positions / n_chunks` -- `seqlen`
with a prepended BOS, `seqlen - 1` without -- and never spelled `seqlen - 1`
(tessera#249). It was spelled: on a BOS corpus every chunk after the first
folded its positions into the preceding chunk, in bounds, under the
matched-position claim. `--seqlen` is now a cross-check on the contract rather
than the mapping's source, and the three payloads must agree on contract
digest, tokenizer bytes and chunk geometry -- with both prefill arrays sized
as the contract says and the prefill student the same artifact as the decode
student -- before any of them is indexed.

`TESSERA_ROUTE_TRACE=<absolute path>` (off by default, eager only -- under
compile it declines and counts nothing, which is enforced since #113 rather
than described) makes the
serve write a launch histogram keyed by route **and problem shape**, which is
what lets a receipt show that its scored forwards were the shapes it claims:
the fallback arm reports `torch._scaled_mm` in both regimes, so the shape is
the discriminator and a symbol-only record cannot tell two lane states from
one wearing two names. `experiments/decode_regime_kl.sh` takes both regimes
off one serve with a trace snapshot per stage;
`docs/measurements/tessera-decode-regime-kl-2026-09-03.md` is the receipt. It
measures the gap: over byte-identical bytes with the GEMV lane on in one arm
and refused in the other, the prefill regime reads `KL >= 0.000000` at 100.00%
top-1 agreement while the decode regime reads `KL >= 0.012111` at 91.02%, and
the trace shows why -- 28 672 `tessera_window_gemv::gemv` launches on the
decode dump's scored forwards, zero on the prefill dump's. Both arms of that
receipt served `--enforce-eager`; the wrapper takes `TESSERA_LANE_EAGER=0` for
a compiled serve, where the trace declines and the attestation is
`compile_identity`'s per-arm AOT key plus the mutual KL itself. When
`TESSERA_KL_PROFILE_DIR` is set, the wrapper also enables vLLM's torch
profiler, starts it immediately before the decode dump, stops it before the
prefill dump, and writes `window_gemv_trace_summary.py`'s kernel summary. That
is the compiled arm's runtime launch evidence; it is not inferred from the
compile-time route trace. Its launch gate counts the manifest's source-role
**units**, because every scored decode position launches the GEMV once for each
role. Its fallback refusal gate separately counts module containers, because
preparation refuses once per container. Thus the #113 population's 256 scored
positions over 112 modules / 196 units requires exactly 50,176 GEMV launches
in a lane arm and 112 preparation refusals in a fallback arm; collapsing those
two manifest axes is a failed gate, not a tolerance. Profile export and parsing
are also distinct phases on GB10: the wrapper stops the decode-only profiler,
takes the matched prefill dump, reaps the serve, then parses the exactly-one
`rank0` model-worker trace under a 900-second timeout and a 64-GiB
`MemAvailable` headroom gate matching the action's declared allocation (not a
hard parser memory cap), and records peak parser RSS. It hashes the
complete profiler-file roster and stream-scans every excluded trace, refusing
if one contains `window_gemv`; an API-process trace is excluded by evidence,
not by filename alone. Parsing before reap drove the shared UMA pool to 3.6 GiB
available in #113 r4 even though the parser itself peaked at 20.1 GiB RSS. The
extension inventory hashes the module directory named by
`ext.WINDOW_GEMV_MODULE_NAME`, not unrelated private temporary directories under
the same container TMPDIR. A postprocessing continuation preserves the original
campaign identity and records each stage's actual source; its gate allows only
controller/test/documentation changes and refuses any serving, plugin, encoder
or wire difference. Its late completion power sample is labelled recovery-time.
Recovery refuses when either stage-seal marker exists but fails verification;
only a stage whose two seal markers are absent can be postprocessed and sealed.
The first arm taken for #113 read: compiled, the
same two arms had mutual `KL >= 0.012585` at
88.67% in the decode regime and `0.000000` at 100.00% in the prefill one --
and that decode number is **below** the same-artifact rebuild delta measured
beside it (`KL >= 0.019423`, arm A re-served, one lane state, two builds), so
**only the eager pair is currently a lane-attributable KL difference**; a
compiled serve on this stack stamps `inductor_deterministic: false`
(`docs/measurements/tessera-compiled-decode-kl-2026-09-04.md` §7).

The fresh #113 r6 population now completes the compiled measurement with two
lane builds, two fallback builds and one same-dispatch compiled BF16 teacher
on Sparklina (`tessera-compiled-decode-kl-r6-2026-09-04.md`). Actual profiler
evidence verifies 50,176 GEMV launches per lane arm and zero per fallback arm,
with 112 fallback preparation refusals. Cross-arm decode KL lower bounds are
0.017367–0.017437 (A as reference), versus 0.006155 for the A rebuild and zero
for the B rebuild. However, cross-arm prefill is also nonzero (0.019502), so
this is not an isolated M=1 GEMV quality effect. The teacher lower-bound ordering
flips between A1 (0.437342), A2 (0.442105) and B1/B2 (0.438400); these are
top-1024 bounds with substantial unobserved mass, not full-vocabulary KL or a
quality winner. #113 closes as a completed measurement, without changing a
promotion gate. R6 reaps the serve before rank0 parsing; the two sampled memory
intervals stayed above 21 GiB available, and peak parser RSS was 4.34 GiB.

**The eager decode-regime gap is now fully accounted for, and it was half a defect
and half accumulation order** (#110) -- the issue offered those as alternatives
and the answer was both. One real term was found, fixed,
and re-served: the streamed lane handed the
kernel `(a_q.float() * a_scale).to(bfloat16)`, folding the per-token fp32
activation scale into a bf16 operand, where `torch._scaled_mm` multiplies the
fp8 codes and applies both scales in its fp32 epilogue. An E4M3 code is exact
in bf16; the code times an fp32 scale is not, so the fold cost 1.6e-03 relative
rms per Linear output -- one bf16 rounding -- against a MEASURED fp32 reduction
error of 1.7e-07, some 10 000x below it. The
lane now applies `a_scale` to the fp32 output, which is the rule `bf16_route`
already held for the weight side. Every other candidate is closed by an
artefact: the arms are one inode, prefill (where both take the materialised
path) reads exactly 0.000000 over 4088 positions, and the serve logs differ only
in the 112 intended refusals -- same attention backend, FlashInfer autotune
`Saved 0 configs` in both, the same lone JIT compile in both -- so the `M <= 8`
branch is the only place a difference can live, and inside it the fold is the
only term above 1.6e-07. Priced as the deterministic rounding it is, on the
served position set and in the served decode regime, the fold reads
`KL >= 0.007160` at 95.70% top-1 against the measured 0.012111 at 91.02%: the
same size, within 1.69x. An earlier Gaussian screen read 1/38 of that, and a
one-variable matched pair says why: same regime, same arm, same 256 positions,
same relative rms, the route's per-token E4M3 activation quantiser in the loop
or out of it, reads `KL >= 0.007788` against `KL >= 0.000113` -- **68.9x** from
that variable alone. The screen had priced a W8A8 term on a trajectory carrying
no W8A8 activation rounding. The residual 1.69x is the emulation's weight
operating point: degrading the weights toward the served arms' distance from
BF16 (`--weight-bits 4`, same regime, arm and chunks) reads `KL >= 0.012073`
against 0.012111 served, a factor of 1.48 in the right direction. The emulation
is still CPU, HF rather than vLLM, with an fp32 residual stream, so the served
re-run after the fix is what decides.

**That re-run has landed** (pool action `6c90ba1b`, 2026-09-04; same two arms
through one inode, same corpus, and `vllm/vllm-openai@sha256:61fc8a896b0a...`,
the digest #102 served on). The arms now read `KL >= 0.005947` at 96.88% top-1
where they read `KL >= 0.012111` at 91.02%: **2.04x on the bound, 2.88x on the
top-1 flips.** Three controls hold it up -- the untouched arm B reproduces #102
at `KL >= 0.000000` / 100.00%, and so does the prefill regime the fix does not
touch, over 4088 positions -- and against the BF16 teacher the fixed arm A moves
from `0.436065` onto arm B's `0.432477` (reading `0.432401`), so the fallback
was the accurate arm and the lane has joined it. **The residual `0.005947` is
now attributed, and it is not a difference between the arms** (pool action
`6921120b`): serving arm A a SECOND time, changing nothing, and comparing the
two decode dumps reads `KL >= 0.005985` at 95.31% top-1 -- the same size as, and
slightly larger than, the arm-vs-arm figure. What makes that an attribution
rather than a coincidence of magnitudes is that the decode regime reproduces
exactly on the *other* arm: arm B is served in the same regime -- same decode
attention kernel, same scheduler, same KV-block allocation, same 256 scored
M = 1 forwards -- differs from arm A in the GEMM alone, and a serve a day after
#102's reads `0.000000` at 100.00%. So the decode pipeline minus this kernel is
exact across serves, and the spread has one place left to live. Prefill, where
the GEMV never executes on a scored forward, is a second and weaker null in the
same direction (`0.000000` over 4088 positions, across arms and across serves),
and a cold inductor cache changed nothing. It was also predicted from fp64 first: at `M = 1` the lane
matches `torch._scaled_mm` on 99.90-100.00% of bf16 output words and matches
*itself on a rerun* on the same 99.90-100.00%.

**So the lane's reproducibility floor is a number a receipt can cite:
`KL >= ~0.006` at `~95%` top-1 in the decode regime**, on 256 M=1 positions of
one 0.6B checkpoint. A served decode difference at or below it is noise; the
`0.012111` #110 filed was above it, and that excess was the fold. Read the
lane's "bit-exact" receipts as claims about the **decoded tile** only, never
about the GEMM over it -- the tile is bit-exact 196/196 and the GEMM is
reproducible only to that floor.
`docs/measurements/tessera-gemv-a-side-2026-09-04.md` section 6d is the receipt.

### 4.5c A served KL also names which BUILD it scored, and completeness is derived at read time

A compiled vLLM artifact *replayed* is bit-identical; the same graph *rebuilt*
is not (0.017117 KL / 95.65% top-1, 120 of 196 autotuned Triton kernels
retuned). So each served dump carries a `<dump>.build.json` sidecar written by
`tessera.serving.build_identity`, and `require_same_build` /
`require_distinct_build` / `require_same_dispatch` refuse a pair whose arms
cannot support the comparison. The fingerprint is over the *content* of the
compile-cache slot -- the autotune choices -- not over vLLM's cache key, which
held both of those two divergent builds.

**Whether a sidecar may certify is decided by the reader, not by the sidecar.**
`build_identity.incomplete_reason` is the one home of that rule: the stamper
fills `complete` from it and every gate re-derives from the record's own fields
(`identity.vllm_version`, `identity.compiled_forward`, `identity.aot`,
`provenance.enforce_eager`, `provenance.cache_root`, `provenance.backbone`).
The stored `complete` is a cached verdict, issued under whichever rule was in
force on the day of the stamp, so it is kept for humans and read by nothing;
`compare` reports `stored_complete_disagrees` when the two differ, in either
direction, so the override is never silent. The reason is what an operator
acts on: the repairs differ, and a record that predates a field says which
re-stamp it needs. Tightening the rule therefore does not need a schema bump --
`tessera.serve_build_identity/2` stands -- and a record stamped under an older
rule reads honestly as incomplete instead of certifying on a verdict nobody
would issue today.

### 4.5d Certifying a platform nobody here owns

A cell says a route status was observed on a platform. Every platform in the
packaged contract today is `sm_121`, a box this project runs on. The AMD lane
is not: Strix Halo (`gfx1151`) hardware exists nowhere in this fleet, and the
gfx12 part that is reachable (`gfx1201`, under WSL2) executes gfx12 code
without saying anything about an APU's numerics or its speed.

So the evidence for an AMD cell has to arrive from somebody else's machine,
and what it is allowed to claim has to be readable off the file rather than
remembered by whoever mails it. `tools/tessera_attest.py` is that file's
writer: it reads the device's identity from torch's `gcnArchName` -- never
`amdsmi`, `rocm-smi` or vLLM's ROCm platform helpers, none of which can
answer under WSL2 -- stamps the scope rule as a value
(`header.scope`, `header.scope_sentence`, `header.perf_claim`), and withholds
`device_qualified` whenever the platform the receipt claims is not the
platform the run measured. The reference set is `TESSERA_BF16_K1` at rungs
896 and 1024, and an artifact outside it is refused rather than measured.

The harness owns the steps that are local to the device -- the loader-path
extension build, the packed decoder against the `torch_window` reference
through `bf16_route.prepare_tessera_bf16_module`, the GEMV against the
decoded tile, package power through `amd-smi` when a driver exists. It does
not recompute a census or a KL: those belong to
`tools/tessera_route_census.py` and the KL harness, and the receipt ingests
theirs by path and SHA-256 so the evidence travels with the claim. Census
ingestion copies `schema`, `lane_engagement`, `problems` and `runtime`
(including its nested `image` and `execution_mode`); KL ingestion copies
`schema`, `kl`, `corpus` and `regime`. Both fail with status `failed` and a
reason naming every absent requested top-level key. Presence, not truthiness,
is required: explicit nulls and empty containers are copied unchanged.
`docs/strix-halo-tester-protocol.md` is what a tester is sent;
`tests/test_attest_receipt.py` holds the scope rule, the refusal and the
receipt schema on CPU, with a stubbed device.

The first receipt it wrote is in the tree at
`docs/measurements/attest-gfx1201-wsl2-2026-09-12.json`: a gfx1201 run under
WSL2, `qualification` null, `perf_claim` false. It occupies the middle row of
the scope rule, which is to say it proves the identity and header path works
on real AMD hardware and nothing else.

No AMD cell exists yet. The harness is how one could be written, not evidence
that one may be.

### 4.6 The stock twin isolates the wire from the kernel

`--stock-twin` writes the same wires materialised for vanilla vLLM, so a
served comparison is one encode under two servings rather than two encodes.

Both stock exporters require a construction census for each architecture in
the source `config.json`. Stock targets accept prefix and substring renames
to strings. The exporters refuse other populated mapper fields. GLM stock
constructors suppress quantization for attention, vision and router Linears.
The exporters refuse those targets, any numbered routed expert member, and
any `lm_head` (`ParallelLMHead`) output head target. Stock MoE dispatch and
`ParallelLMHead` stock quantization still need separate attestations, and
bare `lm_head` has no dotted checkpoint path.

Each stock group lists sorted, unique, bare dotted checkpoint paths. All
members of a fused Linear must use the same stock kind or all stay at source
precision. The exporters check each kind before encoding and include its
complete fused owners in the config. They refuse a group with a sole target
ending in `Attention` because vLLM skips that group.

IMG-N Flux job `f5psTXXyhC3` exercised stock target and ignore matching on
vLLM `0.30.1rc1.dev336` with compressed-tensors `0.17.0`. Job `f5q3uNBRQFR`
ran `tests/test_serving_name_mapping.py`. A GLM prefix rename and an LFM
substring rename selected `CompressedTensorsW4A4Fp4` at the exact mapped path.
Checkpoint-space `re:` targets missed both paths. Pre-fix RED checks confirmed
the added refusal and packed-group assertions failed before the follow-up fix
(BuildBuddy `d982fee6-7ad6-4b00-b1ce-8d1a66504caa` and
`ef005945-b6f6-4247-9588-28b1a090ad8d`; IMG-N Flux job `f5qKvLg9xGF`).
Flux job `f5qPA7MGAEs` checks GLM `gate_up_proj` and LFM `w13` against the
packed-module tables in IMG-N. These checks cover scheme selection. The LFM
census used EUGR `0.28.1rc1`, which these jobs did not probe. Resolve the
open LFM `ShortConv` conflict on the intended image before a stock serve.

### 4.7 The verdict is served KL against the byte-matched control

`python -m tessera.uniform_control verify` asserts the match on the bytes that
shipped and, given both KLs, states whether the candidate beat its control.
`tessera.control.control_block` carries that verdict beside the bpp.
The CLI is packaged rather than loaded from `experiments/` (Refs #886). Its
`plan --model` branch uses the public exporter's `quantizable` source classifier
for the unchanged dense/unpacked logical population, not the retired experiment
converter. The public handoff remains `tessera.uniform_control.v1`; neither
integer accounting/slack/KL rules nor shipping/serving admission changes.
An installed producer needs no PrismaQuant checkout to plan or verify a control.
Historical measurement drivers remain bound to their historical revisions.

**The verdict is published only over evidence the gate validated**
(tessera#225). `ByteMatch` is where the four numbers a match reads have their
domains — whole positive bit totals for both arms, an exact positive
parameter count, and a tolerance that is a fraction of the candidate's own
bits in `[0, 1)` — and each is refused by field name before anything is
divided; `assert_byte_matched(0, 800, 1)` used to return an accepted match
reporting a perfect `relative_slack` of 0 for an arm of no bytes. And a
*measured* verdict now requires `control.match.byte_matched` to have held,
because its own sentence is "against the byte-matched uniform": an unmatched
pair — which `uniform_control(..., assert_match=False)` builds deliberately,
to report the E2M1x2 coset hole rather than paper over it — stays
representable as the unserved block, an explicitly unqualified diagnostic,
and cannot become a victory. Both KLs are validated as finite and
non-negative for the same reason the totals are: the verdict divides them.

**The division has one home, and a value JSON can carry** (tessera#288).
`tessera.control.kl_verdict` divides the two KLs for `control_block` and for
`verify` alike — the CLI no longer spells its own — and the verdict reports
`candidate_over_control` beside `candidate_over_control_status`. The status is
`finite` and the value is a number whenever the quotient exists in `float`;
otherwise the value is `null` and the status names which case produced it:
`undefined` for 0/0, `unbounded` for a positive candidate over a zero control,
and `overflow` for a quotient that is real and finite but larger than `float`
holds. Zero is a KL `require_kl` accepts on purpose — it means the two
distributions agree — so the gate owes it an answer rather than a refusal, and
0/0 is undefined rather than positively infinite. Both sites used to write
`float("inf")` for any zero control, which made the CLI emit the token
`Infinity` — not JSON — and exit 0; every receipt this gate writes now passes
`json.dumps(..., allow_nan=False)`. `beat_control` is untouched by all of
this: it is a strict comparison of the two KLs and never divided.

### 4.8 Dominated rungs are screened by bytes, proved by decode

The rate axis is not monotone in bits on small units
(`tessera.control.rate_menu`, issue #43), so the menu a selector is offered
is the screened frontier, and the pruning is recorded rather than silent.

### 4.9 Rung monotonicity in the L1 currency is measured false

The additive-Fisher L1 surrogate (`0.5 · h_trace · output_mse`) does not
rank Tessera rungs the way served KL does: on the seven units the
allocator priced it scored the allocation 0.889 (re-measured; 0.856 as
interpolated) where serving the same seven units reads 1.93x against it,
and the six moves above R1006 it scored a 1.30x net win serve as a 1.19x
loss (`docs/measurements/tessera-allocated-served-2026-09-02.md` §6, §7).
Any cost path that ranks rungs in that currency on the assumption that
quality rises monotonically with the rung must refuse or warn rather than
quietly rank.

### 4.10 REQUIRED: the continuous Tessera menu ships only validated-surrogate-selected

Tessera#1 is not a marginal mis-ranking: at 4.0 bpp the surrogate-selected
allocation serves 2.00x worse KL than the byte-matched uniform arm (2.33x
at 3.0, 2.88x at 5.0), and 95% of the whole-body gap in log terms sits on
the seven units the surrogate itself priced
(`docs/measurements/tessera-allocated-served-2026-09-02.md` §5, §7). The
bytes were exact to the unit, the census was clean, and the surrogate
scored the losing moves a win. A default that is measured to invert the
answer is not a default.

So the menu's recipe **requires** `SELECTION_MODE=validated-surrogate`:
a plan at more than one (grid, rung) embodies a rung selection, and it
ships only after the served byte-matched uniform-control gate passes
(§4.7). Surrogates generate, real KL selects; this menu is the case where
the generate step and the select step disagree badly enough to matter,
because its candidates differ by **rung** rather than by **format**.

`COST_MODE=aura` is not an accepted substitute until someone measures AURA
on a rung sweep: its KL-adjoint objective may or may not fix the
mispricing of the gain above R1006, and that must be measured, not
assumed. Until then `validated-surrogate` is the honest requirement.

In this tree the requirement is enforced where the allocation enters it:
`experiments/plan_from_layer_config.py` stamps every sidecar with the
`selection` block (`tessera.control.selection_requirement`, derived from
the plan's own distinct rungs, never from a roster) and warns on
stdout when a mixed-rung plan has no served verdict. A uniform plan
embodies no rung selection and has nothing for the gate to check.

### 4.11 REQUIRED: a per-plane promotion is won by units, not by the geomean

The LUT refit objective was promoted on a 1.38% six-unit geomean that won
on 2 of 6 units, while the served KL quoted for the pick measured the
other arm (tessera#65,
`docs/measurements/tessera-ldlq-lut-plane-served-2026-09-02.md`). So a
per-plane promotion now clears five legs in
`tessera.control.assert_plane_promotion`: the GLM six-expert gate exactly
as the 2026-09-02 receipt wrote it, a geomean that beats the incumbent, a
strict majority of the receipt's own units, a served KL on the promoted
arm that beats **the incumbent's own served KL at matched bytes**, and the
`landing` the per-unit ratios were taken at (below). The
geomean is derived from the per-unit ratios, so it cannot arrive without
them, and a served number for a different arm is not evidence. `served_bar`
takes no default for the same reason the other three legs are ratios: it is
the arm being replaced, so it moves whenever a promotion lands. (The
receipt's 0.640 is the *stock* wire and was the incumbent only for "levers
vs no levers"; as a default it would have passed a candidate serving 0.60
over an `h^1.0` incumbent at 0.5310.)

**Before any leg, the evidence has to be evidence** (tessera#224). The gate
validated each per-unit ratio as positive finite and then merely
`float()`-converted the other four numbers, so an ordered comparison stood in
for a domain check and mathematically invalid evidence promoted: a served KL
of `-inf`, a `glm_ratio` of `-inf`, a `served_bar` of `+inf`, an infinite GLM
cross-check against an infinite bar. Each number is now checked against the
domain its own definition gives it and refused by field name — a ratio of two
errors is finite and strictly positive (zero is a division artifact and the
geomean reads it in logs), a KL divergence is finite and non-negative, and the
two are spelled apart rather than sharing one word that fits neither. The
`glm_bar` override **tightens the pinned `GLM_GATE` and never relaxes it**:
comparing only against the caller's own bar let `glm_ratio=1.5` promote under
`glm_bar=2.0`, the coordinator's cross-check answering to the arm it checks.
**The legs live where the domains do: on the object** (tessera#287).
`PlanePromotion` is public and `dataclasses.replace` rebuilds it, so
`promotion_block`'s "only a promotion this gate accepted reaches here" is a
claim about the *type* or it is a claim about one caller. #224 put the domains
there and left the five legs in `assert_plane_promotion`, which left the
sentence false for evidence whose every number is valid: `replace(accepted,
glm_ratio=1.2)`, `served_kl=0.7` against a 0.6 bar, `served_arm` naming another
arm, `landing="none"`, or a unit set that loses every unit with a consistent
geomean beside it — all five built, and `promotion_block` published each as
`promoted=True`. The five legs are now one function,
`control._require_promotion_legs`, and `PlanePromotion.__post_init__` calls it
after the domains and the derived pair: the factory derives `geomean` and
`wins` from the unit ratios and builds the object, and the object refuses
itself, so the factory, a hand-built promotion and a replaced one are one door
rather than three. Direct construction stays supported — that is what the
public class is for — and a legitimate hand-built promotion still builds; what
it can no longer do is publish a leg it failed. The `geomean` and `wins` it
publishes must still be the pair the promotion's own unit ratios make, and
`served_kl` is therefore never `None` on an object that exists.

No default moves by this, and `tests/test_plane_promotion.py` is what makes
that checkable rather than asserted: it runs the receipt's own six-unit
record through the gate, watches `hessian` refuse at 2 of 6, and pins
`DEFAULT_REFIT_OBJECTIVE["lut16"]` to the `h^1.0` that refusal leaves
standing. Flipping that default without a promotion this gate accepts turns
the suite red.

#### Before the legs: the screen's own recorded proofs are read, not printed

A promotion gate reads a screen document, and that document records the
evidence that can invalidate the experiment that produced it:
`drift_control_identical` (the same arm run first and last in one process
reconstructed the same weights), `landing`/`serialisable`/
`sink_vs_wire_bit_identical` (the sink the arms were scored off IS the wire
that ships), and, on a trailing arm, `matched_pair`'s `codes_identical`,
`bytes_equal`, `inner_objectives_equal` and `inner_refits_identical` (the two
arms differ in the last scale plane and in nothing else).
`experiments/refit_trailing_pair.py` wrote and printed all of it;
`experiments/refit_trailing_pair_gate.py` read none of it, so a screen whose
control DIFFERS, or whose trailing arm changed its packed codes, still reached
`assert_plane_promotion` on its ratios alone and could print PROMOTED
(tessera#250). `experiments/refit_trailing_screen.py` is now the one home for
that reading, and both the producer and the gate call it: a failed control or
a mislabelled landing refuses the whole document, in **both** populations,
before a ratio is computed; a failed matched-pair leg refuses the arm that
claims the pair. A proof that is absent refuses exactly as a proof that is
false does.

**Which arms owe the matched-pair proof is derived from the receipt, not
listed.** A trailing pair is an arm whose recorded refit schedule carries the
control's inner objectives with the trailing one swapped -- `1,1,1,2` against
`1,1,1,1` -- and whose `refit_diagnostics` records no coupled landing, because
#50's coupled landing re-assigns blocks and is *expected* to move the codes
the next trellis pass sees. Naming `B-Jac`/`B-GS` would pass on the day the
roster is wrong and would let a receipt exempt an arm by deleting its proof.
`plane_moved=false` is recorded and deliberately not required: an arm whose
lever reached nothing is an ineffective arm, which is a result and not a
broken comparison.

**The evidence that derives it is established before the obligations are.**
`schedule` and the refit's coupled-landing diagnostics decide what an arm is,
so they are evidence exactly as the proofs are, and a receipt that does not
record them has not shown an arm to be exempt -- it has failed to say what the
arm is. Reading them with a `.get()` and answering "not a trailing pair" made
*deleting one field* a way past every matched-pair check, over an explicitly
recorded `codes_identical: false` -- the very failure the validator exists to
catch (tessera#299). Unknown is now refused by name and never exempts:
`classify_trailing_pair` returns the reason a receipt could not be classified
beside its answer, an arm whose `schedule` is absent, empty or unparseable and
an arm whose `refit` records no per-call diagnostics are both refused as
unclassified, and any matched-pair leg such an arm *did* record is still read,
so a recorded failure cannot be cleared by removing the field that classifies
the comparison. The control's schedule is the one exception in scope: it is
the baseline every other arm in the unit is classified against, so losing it
exempts all of them at once and refuses the whole document, exactly as a
failed drift control does. A complete receipt is unaffected -- the committed
coupled-landing screens still exempt `B-GS+CL` on the diagnostics they record.

#### The fifth leg: a screen taken off the wire does not promote

On the LUT plane a per-block scale lands on one of sixteen E4M3 entries, and
`tessera.encode.lut_landing` can remove that landing to read issue #50's
ceiling. **The arms reorder when it does.** Six dense Qwen3-0.6B units,
E2M1x2 `q256=896`, LDLQ 1.0/32, held-out `out` geomeans (tessera#85): on the
wire Gauss-Seidel 0.9627 beats Jacobi 0.9864 beats `h^1.0` 1.0000; with the
landing removed Jacobi 0.7057 beats Gauss-Seidel 0.7274 beats `h^1.0`
0.7843. So every on-wire arm score on this plane is a **joint** measurement
of the refit and the table fit, and the receipts reported it as a property
of the refit.

Two consequences, and only one of them is a refusal.

* **Refused.** `assert_plane_promotion` takes `landing`, defaulting to
  `tessera.encode.LUT_LANDING_WIRE` -- the state every encode runs in -- and
  refuses anything else by name. The landing-disabled column holds the most
  attractive numbers ever measured on this plane -- Jacobi at 0.7057 against
  the on-wire default -- and a six-unit record at that level with a unit
  majority clears all four of the older legs; the gate had no way to ask what
  its ratios were ratios *of*. (#85 publishes geomeans, not per-unit
  `landing=none` ratios, so `tests/test_landing_ordering.py` demonstrates that
  with a synthetic record at that level, geomean 0.708, and says so.) The
  claim is
  caller-asserted exactly as `served_arm` is, and knowable for the same
  reason: non-wire ratios exist only inside a `lut_landing` context, whose
  sink already reports `serialisable=False`.
* **Recorded, not refused.** `tessera.control.landing_ordering` puts the two
  orderings side by side and derives `same_best`, `same_order` and the
  inverted arm pairs as values (`tessera.landing_ordering.v1`), with no
  tolerance -- a "disagree by more than x%" would be a threshold from
  intuition. A disagreement does **not** block a promotion: what ships is the
  landed wire, so the on-wire ordering is the correct measurement of the
  shipped object rather than a confound in it. "Gauss-Seidel plus this
  landing beats Jacobi plus this landing" is true and is the sentence a
  default selection needs; what #85 corrects is the attribution, and an
  attribution error is fixed by reporting the pair. Refusing on it would also
  pin one measurement -- one wire, one `(sigma, block)`, six weight-space Qwen
  units, no serve -- as a standing rule about the plane, which is the
  roster-not-rule failure AGENTS.md rule 3 names. The disagreement is a
  **re-run trigger** for the day a better landing lands (issue #50). That
  landing has since landed and did **not** cash the ceiling: the coupled
  landing wins the Qwen screen (0.8037x) and **fails** the GLM six-expert
  cross-check at 1.0160x, so it stays opt-in and the default is unmoved
  (`docs/measurements/tessera-coupled-landing-glm-2026-09-04.md`).

The pair is not free and is not readable off `refit_diagnostics`. That
instrument's `continuous` leg is a within-call quantity by its own contract --
for a 1-D metric it records the separable parabola, equal to the weighted
error only up to a constant -- and the arms being ranked are 1-D (`h^1.0`)
against full-H (Jacobi, Gauss-Seidel). The diagnostics give the *size* of the
landing leg within one arm; the ordering across arms costs one extra
`lut_landing("none")` encode per arm (`experiments/lut_landing_ceiling.py`,
no serve and no KL). `tests/test_landing_ordering.py` pins both halves.

### 4.12 The LDLQ block is derived from the unit, and the default is a floor nobody has to defend

`ldlq_block` sets LDLQ's error-feedback granularity, and until tessera#60 it
was one round number (`export.DEFAULT_LDLQ_BLOCK = 32`) applied to every unit
of every model. It is measurably the wrong shape of knob:
`compensate.block_penalty(H_reg, block)` prices what a block costs against
full feedback in closed form, and at `b=32` that is **9.8%** of full feedback
on dense Qwen attention against **0.14%** on GLM experts -- a factor of 70
between two populations one constant has to serve (and 14.7% on `q`/`k`/`v`
specifically against `o_proj`'s 1.4%, a factor of ten inside one model;
`compensate.block_penalty` and `tessera-dense4-gap-2026-09-03.md`).

`ActivationSource.ldlq_block` therefore takes either the width it always took
or a **budget**, `{"max_penalty": ratio}`, and `ActivationSource.block_for`
derives each unit's block from that unit's own Hessian through
`compensate.choose_ldl_block` at `floor=1` (the `encode_unit(ldl=...)` path's
floor, per tessera#95; the 16 that `choose_ldl_block` used to inherit is
`compensate.compensated_targets`' constraint, not this path's). At budget 1.02
one export gives `q`/`k` b4-b8, `down_proj` **b64** -- coarser than today's
default -- and GLM experts **b256 or coarser**, eight times cheaper than the
constant they run today. That is the thing a global flip cannot do.

**The default does not move, and the reason is a serve, not a preference.**
The weight-space case for a smaller constant was strong -- 6 of 6 units, a
geomean crossing parity -- and it mostly did not carry. Bracket `b32 -> b8 ->
b32`, one session, one teacher, byte-identical files, drift control
`0.000e+00` on both metrics (tessera#60,
`docs/reports/ldlq-block-served-ab-2026-09-04.md`): weight space predicted
0.9373x, served all-position realised **0.9806x** -- a carry fraction of
**0.31** -- and on confident positions **1.0003x**, no carry at all. A
weight-space geomean on this axis is over-optimistic by about 3x.

The budget is opt-in for the same reason: it is priced, not promoted. Nothing
in the default path calls it, `DEFAULT_LDLQ_BLOCK` is untouched, and the wire
is unchanged -- proved by two exports at a served arm's verbatim arguments
hashed on raw safetensors byte ranges (`HEAD~1` vs `HEAD`, and `HEAD` vs the
bracket's arm at `82cdf513`), both byte-identical, both `--layers 1`.
`tests/test_ldlq_block_budget.py` splits 4 regression guards (which pass on
the pre-change tree, as guards must) from 16 that fail there.

**What the same bracket settles about the dense 4-bit route** (tessera#12,
`docs/measurements/tessera-dense4-gap-2026-09-03.md`): at equal residency --
three files of 870,290,032 bytes, one corpus, one teacher -- the 4.0-bpp
Tessera wire serves at 0.5099719526 against PrismaQuant NVFP4 GPTQ+JSO's
0.5105764372, **0.9988x, parity**. The 1.254x deficit the route was measured
at is gone; a 0.12% margin on one 4,088-position corpus is not a lead and this
doc does not read it as one. Attribution matters more than the endpoint: the
2026-09-02 LDLQ + `h^1.0` refit work closed most of it, the merges between
that artifact and `82cdf513` closed a further 2.1% with no recipe change, and
the block is worth 1.94% against its own session's control. Quoting the
published incumbent instead of re-running it would have credited the block
with twice its size.

## 5. Packaging and release

The distribution is `tessera-quant`; the import name is `tessera`
(`pyproject.toml`). What the wheel carries, how the plugin registers once
installed, and what the two CI jobs prove are gates in their own right, so
they are recorded here with the rest.

### 5.1 The plugin is delivered by an entry point

`pyproject.toml` declares one entry point in the `vllm.general_plugins`
group, `tessera = tessera.serving:register`. vLLM loads every plugin in that
group at start-up; `register` imports vLLM lazily and registers
`quant_method="tessera"` (`src/tessera/serving/__init__.py`). Nothing the
operator passes selects the plugin: the checkpoint's `quantization_config`
names the method, and the residency knob is `TESSERA_SERVE_MODE`
(`resident` or `streamed`, `src/tessera/serving/lane.py`). The entry point
has to resolve without vLLM present, because the producer imports the same
package on a box that has none; `tests/test_packaging.py` holds it to that.

### 5.1.1 Research GLM5-next NoPE attention on stock SM121

`TESSERA_RESEARCH_GLM53_NOPE=1` asks the same entry point to register
`TesseraGLM53NoPEBackend` as vLLM's public `AttentionBackendEnum.CUSTOM`.
Selection additionally requires `--attention-backend CUSTOM --kv-cache-dtype
fp8_ds_mla --kernel-config '{"enable_flashinfer_autotune":false}'`.
This experimental attention extension is separate from checkpoint quantization
selection and changes no stock backend registration. Another plugin's CUSTOM
registration is refused. The flag is parsed and latched inside `register()` by
`flags.latched_bool`: unset/empty and `0` keep it disabled, `1` enables it, and
surrounding whitespace is stripped. Other spellings raise; changing the latched
setting requires a process restart. Without the environment setting, normal
plugin loading is unchanged.

**Execution modes are admitted by receipt** (`glm53_nope._execution_reason`,
tessera#508). Eager, and compilation modes NONE, VLLM_COMPILE and
DYNAMO_TRACE_ONCE without CUDA graphs, run on any runner except the known
stock V2 runner (`_STOCK_RUNNER_SHA256`), which is refused in every mode.
CUDA graphs run on
vLLM's V2 model runner, and only on the runner source they were measured on: `v1/worker/gpu/model_runner.py` with vllm-project/vllm#57317
backported (`_GRAPH_RUNNER_SHA256`, image
`localhost/prismaquant/spark-vllm-nccl230@sha256:c2e75e03...`). Under mode
NONE that admits FULL_DECODE_ONLY, PIECEWISE and FULL_AND_PIECEWISE; under
VLLM_COMPILE, FULL_DECODE_ONLY. The gate judges the graph mode vLLM will run
(`_graph_mode`): this backend's metadata builder supports uniform batches
only, so a FULL request becomes FULL_DECODE_ONLY, or FULL_AND_PIECEWISE when
attention is a splitting op. Every other combination is refused with its
reason: the known stock V2 runner in every mode, including eager (its generic
slot mapping reads the kpool tail's
block-table row by absolute position, and past the table in a long prefill),
STOCK_TORCH_COMPILE (it fails to start), graphs under DYNAMO_TRACE_ONCE
(measured without graphs only), piecewise graphs under VLLM_COMPILE (they need
vLLM's breakable graph, which forces mode NONE), the V1 runner, and a
drafter graph path without a receipt (tessera#695). Drafters are admitted
under CUDA graphs only through `_SPECULATIVE_GRAPH_RECEIPTS`, keyed by method,
draft tokens, sparse-index sharing across draft steps, compilation mode,
CUDA-graph mode and the serve's `max_model_len` (a FULL capture builds its
attention metadata at it, so the indexer branch the captured graphs freeze --
and with it eager equivalence -- follows it); the table is empty, so drafters
serve eager. Speculative
method `dflash` is refused in every mode, eager included: the pinned vLLM
cannot load it for GLM5-next (no `SupportsEagle3` on either GLM5-next class,
and no KV cache grouping for sliding-window drafter layers).
`docs/measurements/2026-09-28-glm53-drafter-graphs-695.md` has the step-1
drafter measurements on the four-layer stub, which add no receipt.

**Admission does not claim equality with eager.**
`glm53_nope.eager_equivalence_gap` answers that separately, and every serving
process prints the answer once on stderr. Eager itself is not repeat-exact on
this model (FlashInfer's fused MoE finalize reduces with atomics), so "equal"
means that every completion of the equality suite is one an eager serve also
produced. With a drafter, that eager serve runs the same speculative
configuration: verification runs 1 + k query tokens per request, so a serve
without the drafter is a different computation. The claim is withheld, with the measured figure, for two reasons.
The first is a capture list that pads batch sizes: the V2 runner replays a
batch of n tokens in the smallest captured graph of at least n, and vLLM's mHC
TileLang op picks its split-K by token count (`mhc_fused_post_pre_tilelang`),
so a padded replay runs another valid reduction order. Capturing every size
from 1 to the largest removes it, at about 0.02 s of capture and no graph-pool
bytes per added size on the four-layer stub. The second is a compilation mode
whose default op settings differ from eager's: VLLM_COMPILE compiles nothing
for this model (it has no `@support_torch_compile`) but switches `custom_ops`
to `none` and the RMSNorm IR ops to `native`. A configuration without the
claim runs correctly, but its quality needs its own served KL-vs-BF16 instead
of inheriting eager's. The claim is a log line, not a contract field, and no
contract cell attests compiled execution.
`docs/measurements/2026-09-28-glm53-nope-graphs-508.md` has the receipts.

The extension requires SM121 and GLM5-next text geometry: latent rank512,
NoPE256, RoPE0, index_topk2048 and index_kpool4. Context parallelism is refused.
It pins vLLM `0.28.1rc1.dev397+gfd4a15126.d20260904`, FlashInfer0.6.18 and the
SHA256 of the reused stock source files from image
`eugr/spark-vllm@sha256:0afec8d4f79f44685a1ddf758659d33aef3b0f3ec9068e5a7cd1108d30e5581c`.
Runtime source guards are compatibility checks, not device qualification.

Stock vLLM still constructs metadata, maps sparse indices, writes the packed
656-byte FP8 KV records, and loads the model. Tessera supplies the writer's
required zero64-wide RoPE field, which the native FlashInfer NoPE reader ignores.
Its forward path preserves physical cache page strides through a zero-copy
64-token native page view, supplies compacted valid counts and actual kpool
capacity, and explicitly zeroes empty-query outputs. Padding invalid indices to
4096 before stock compaction selects its deterministic single-program row path;
truncating the compacted output back to2176 retains every valid candidate.
The underlying FlashInfer kernel remains stock. Both autotune paths are disabled
through stock `kernel_config`, without warmup or platform source edits.

`experiments/glm53_nope_check.py --stock` reproduces the original cache-write
refusal. The default arm compares native attention against FP32 softmax over identically
decoded FP8 cache and query values, including empty, sparse-hole,2048 and
expanded2049 candidate rows, and checks repeat/capture equality. Stock split-K
and MG query quantization uses power-of-two scales; SWAPAB prefill uses arbitrary
FP32 scales. The check records the selected variant and separately reports
deviation from unquantized BF16 queries. `--heads 32 --repeat 13 --padded` covers
the TP2-shaped prefill kernel and hybrid page strides. This does not
measure full-model quality or qualify routed MoE, TP2, or a runtime contract cell.

### 5.1.2 The GLM-5.3 release serve's compilation config

The GLM-5.3 release serve uses CUDA graphs for decode only, in compilation
mode NONE:

```bash
VLLM_USE_BREAKABLE_CUDAGRAPH=0 vllm serve <artifact> \
  --compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY"}' ...
```

Without `"mode":"NONE"`, vLLM keeps `VLLM_COMPILE` on a model it never
compiles. That mode resolves `custom_ops` to `none` and the norm IR ops to
`native`, so every custom op in the served prefill runs its eager fallback.
Mode NONE resolves them as an eager serve does, which the eager TR3 scorer
measures. Breakable graphs stay off, as in every graph serve the receipts
below measured; no GLM-5.3 serve with them on has a receipt.

What this does not establish:

- The graph serve's own prefill logits are unscored. The receipts are the
  stub's sbG3/sbG4 arms (cause 1 is the operator resolution alone) and the
  unchanged eager TR3 panel.
- Decode replays FULL graphs captured at `max_seq_len = max_model_len`. On
  image `5be13705` that is eager-equivalent only at `max_model_len <= 2048`
  (cause 2, tessera#702), and the release serve runs 8448. Since tessera#702
  the plugin captures one class of graphs per side of `index_topk` and pins
  unpadded capture sizes; see §5.1.2a.

Receipt: [the release serve's mode NONE](measurements/2026-10-01-glm-release-serve-mode-none.md).

### 5.1.2a A GLM-5.3 graph serve computes what its eager serve computes

`src/tessera/serving/glm53_graphs.py` (tessera#702). Every cell, census and KL
receipt was measured eager, so a Tessera GLM-5.3 CUDA-graph serve must run
eager's arithmetic, or be refused. Three measured causes, three remedies:

| Cause | Where | Remedy |
|---|---|---|
| 1. Operators: compile mode resolves `custom_ops ['none']` and `native` norms | frontend, before vLLM resolves defaults | `pin_eager_operators`: fill unset `custom_ops` with `all` and the two norm IR priorities with what `KernelConfig.set_platform_defaults` resolves at mode NONE |
| 2. The GLM indexer's host branch `max_seq_len <= index_topk`, frozen by a capture at `max_model_len` | worker, graph capture and replay | per-`max_seq_len`-class capture: one set of FULL graphs per side of every `index_topk` (`graph_equivalence.branch_capture_bounds`), each captured at its own upper end; a replay takes the class holding the `max_seq_len` its step's metadata was built with |
| 3. Padded replay: default capture sizes replay a batch of 5 in the size-8 graph | frontend | `pin_unpadded_capture_sizes`: where the serve named no sizes, capture every decode count `n * (1 + k)` |

Causes 1 and 2 are pinned from the Glm5Next entry of vLLM's
`MODELS_CONFIG_MAP` (registered by `register()`), which runs before vLLM fills
either default; a value the serve set itself is never overwritten. The worker
then judges the resolved config with `eager_gaps` (the one rule: operator gap,
padded decode counts from `graph_equivalence.padded_families`, breakable
piecewise graphs) and refuses a serve with any gap, by name, from
`TesseraConfig.get_quant_method`. Cause 2 installs only on the inspected
interface (`GRAPH_MODULES`, eight vLLM files digest-pinned to image
`5be13705`) and only for structures read: PP, DP and context parallelism 1,
no LoRA, MTP with at most one speculative token, at most 64 decode rows per
graph and `max_model_len <= 32768` (`persistent_topk`'s sampled and radix
paths are not split). Anything else refuses. An eager serve, and a graph serve
at `max_model_len <= index_topk`, need no class split.

**The receipt.** `src/tessera/graph_receipt.py` is the one home of the
`tessera.graph_equals_eager.v2` receipt, its rule and `verify(receipt,
serve)`. It sits outside `tessera.serving` so a producer (PrismaQuant's
ship-card check) can import it without the serving plugin. An arm is equal
when every choice of both tessera#508 equality passes is bit-identical to a
choice from an eager run of the same batch. Each captured FULL descriptor also
requires a successful replay in the same rank, process, owner, and capture
bound. `verify` re-applies the rule and matches the serve's
image, model config digest, Tessera source digest, compilation config,
speculative tokens, `max_model_len`, `max_num_seqs`, TP size and fabric
exactly; nothing is extrapolated. The fabric (v2, CEO decision
dec-1005-003356-6ba2) is what every rank's NCCL banner reported: `socket` or
`roce` at TP 2 or more, `none` for a one-rank serve. An all-reduce over
sockets and one over RoCE are two serves, so a receipt on one attests no card
on the other. A v1 receipt (no fabric) stays readable, but `verify` refuses it
for a card. Contexts above `index_topk` are a screen only: there eager does
not reproduce itself.

`src/tessera/graph_equality.py` owns the import-safe authoritative case geometry
and derives the per-case and total choice counts; the runner exposes its `CASES`
without startup I/O. The producer validates every summary and raw case against
that protocol, including prompt/generation geometry, unique choice indices and
digests. Each summary and raw case must be a regular file in its own arm
directory. The producer rejects symbolic links and repeated device and inode
pairs across all authoritative files. It checks duplicate basenames across arm
directories for byte equality.
Both eager and graph populations must be complete, with exactly the distinct
`<arm>` and `<arm>-r2` passes. Arm roles, arm names and expanded pass names must
not overlap. The shared receipt gate rechecks those identities and complete
integral counters independently of receipt-declared totals, `equal`, `verdict`
or `attests` claims.

Completeness does not require eager repeat-exactness or full membership in the
other eager arms: graph membership still pools eager outcomes across cases and
passes with identical whole-batch signatures (ordered prompt tokens and generation
lengths). The runner requests top-20 logprobs in text-keyed maps, where distinct
token IDs can decode to the same key; the gate therefore accepts nonempty finite
maps with up to 21 keys (including a possible extra sampled token), not a minimum
of 20 distinct keys. Membership and digests still compare the recorded maps
exactly, without reconstructing lost IDs. Nonmember tokens or top-logprob outcomes
still refuse. Long-context screens cannot repair incomplete equality evidence.
This CPU-testable receipt contract does not confer compiled qualification,
replace artifact byte-integrity checks or add an identity seal; runtime pins,
serving defaults and fabric comparability remain unchanged. It does not expand
the batch/decode evidence boundary.

#### Graph replay evidence

The optional `GA_DISPATCH_LOG` observer retains `pid`, `captured`, `counts`
and `tessera_classes` diagnostics and adds `owner_evidence`. This mapping uses
process-local `<ManagerClass>@<instance-hex>` keys consistently for capture and
replay. Each current owner contains `capture_complete` (boolean), `capture_error`
(null or an error string), `captured` (descriptor records), `replays` (successful
host-return records) and `replay_failures` (failed-call records). Each record
includes the pinned vLLM descriptor fields `mode`, `tokens`, `num_reqs`,
`uniform_token_count`, `max_query_len`, `num_active_loras`, and `num_ubatches`.
It also includes `max_seq_len`, which is null for an unsplit graph or holds the
applied branch bound. Outcomes add a positive integer `count`. A failure adds
`error` and has a null bound if branch selection did not occur.

`graph_receipt.replayed_everything` fails closed on failures (tessera#2433).
An owner qualifies only if its `replay_failures` list is empty and its
`replays` cover every captured descriptor exactly once. One recorded failure
makes the arm not equal and `verify` refuse the receipt. The failed descriptor
can be captured, a later success can cover it, or it can be uncaptured evidence;
none of these cases qualifies. The producer keeps success and failure counts per
descriptor with no order, so a success cannot be shown to follow a failure. A
failure during the attested attempt disqualifies that attempt.

`graph_receipt.verify` returns a refusal reason, and never raises, for every
consumer input: a `serve` that is not a mapping, one that omits a scope field,
or one with an invalid `tensor_parallel_size` or fabric. The schema string
`tessera.graph_equals_eager.v2` did not change when replay coverage became
per rank, process and owner (`bd8cb49d9`). A v2 receipt built before that
change records only the `managers` and `classes` aggregates and no
`graph.processes`. The rule now finds no replay evidence in it, so it is not
equal and `verify` refuses it. Its eager measurements stay readable, but it
attests no serve. Re-run the graph arms to produce a receipt.

Inventories describe actual descriptor/bound tuples, not a Cartesian product.
The completed outer capture's final graph maps are authoritative; intermediate
inner inventories cannot add graphs removed by a model override. The legacy
`captured[owner]` token list is the union across the complete inventory, not
merely the last selected bound's graph map. `counts` remains dispatch-selection
diagnostics; neither it nor class totals prove successful tuple coverage.

Before entering underlying recapture work, the observer replaces the current
owner generation, clears its inventory and replay credit, and publishes
`capture_complete=false`. Base, model and serving per-bound wrappers compose
into one outer transaction. Any inner incomplete/failed branch or outer check
failure keeps it non-qualifying, even if other branches or earlier generations
succeeded. Replay outcomes join the owner generation at entry, so an old
in-flight return cannot credit a replacement generation. Success eligibility is
also fixed at entry: a replay entering during the outer capture transaction
cannot earn replacement-generation credit, because old maps may still be
installed after invalidation. This exclusion holds even if capture completes
before the replay returns; failures remain separate diagnostics. It does not
serialize capture/replay execution or assert device concurrency safety. The
base replay reports the selected graph bound. The target manager must also
return successfully from its outer replay method before the observer gives
credit. Exceptions remain in separate failure records. Dispatch-only,
dummy (including nested dummy), and out-of-serving-scope calls earn no success
credit. The observer excludes the temporary inventories from memory profiling.
It preserves original returns and exceptions and records unreadable serving
capture inventories as capture errors.

Fork children reset inherited histories, locks and thread-local scope before
their first event and establish their own background publisher. Snapshot
construction and atomic replacement share one ordered writer transaction:
atomic rename alone would not prevent an older snapshot from overwriting a
newer recapture invalidation. The publisher retries live writes after an I/O
failure. The pinned worker wrapper publishes a final snapshot after worker
shutdown returns successfully. It reads the rank from the worker and closes
the observer under its state lock. A pending capture or replay prevents
final publication. A failed final write leaves only provisional evidence.

Before each graph launch, generate a fresh UUID hex value. Record it as
`dispatch_attempt` in the current manifest and the arm's engine arguments.
Pass the same value as `GA_DISPATCH_ATTEMPT` to every worker in that arm.
For TP1, use the `<arm>.dispatch` prefix. For TP2 or more, configure a distinct
`<arm>.rank<rank>.dispatch` prefix per worker, also on one node. The producer
rejects an untagged shared prefix for TP2 or more.

The producer checks the declared arm role against every recorded launch command.
It rejects missing separators and empty commands. Commands must agree on the
model, tensor parallel size, sequence limits, and speculative configuration.
The producer normalizes underscores and short aliases before it checks scope
options. It rejects abbreviations of scope option names. Use whole JSON objects
for compilation and speculative settings. The producer refuses config files
because it cannot read their effects from the recorded command.
Only the archived `serve_args` option fragment can use separate model and
speculative metadata. Each `serve_rank<N>` record must start with `vllm serve`
or the path to `vllm` followed by `serve`.
The producer checks their `--compilation-config` values against `compilation_json`.
Graph arms require both values. The producer checks the worker rank and
process ID against the filename and the attempt against the launch records.
The verifier requires a final, nonempty history from that attempt for each
rank in the measured `tensor_parallel_size`. It rejects mismatched ranks,
duplicate histories, incomplete captures, and invalid counters. Only
successful matching replay tuples give coverage credit.

Successful host returns establish replay coverage for the recorded decode
descriptors. Long-context traffic can supply replay coverage. Its membership
results stay in the screen, outside the numerical equality verdict.

Implementation and review evidence:
[owner outcomes](measurements/graph-owner-outcomes-implementation.md).

Receipts: [graph equals eager on the release image](measurements/2026-10-04-glm-graph-equals-eager.md).

### 5.1.2b A task endpoint binds its served alias to loaded bytes (tessera#1056)

`src/tessera/endpoint_witness.py` owns the versioned JSON contract and its refusals.
The schema is `tessera.endpoint_runtime_witness.v1`.
The structured qualification scope is `runtime_byte_binding`.
This scope grants no numerical, performance, or D50 task qualification.
The accepted PR1070 boundary remains immutable publication with byte-integrity checks.
This producer changes no supplier table, active index, or qualified menu.

The serving plugin connects the producer to actual vLLM operations:

- `register()` installs the observers when `TESSERA_ENDPOINT_WITNESS_ROOT` is set.
- The loader observes source files that its own `_prepare_weights` selects.
- Observers wrap the original weight callbacks and preserve their return values and correctness checks.
- Each successful callback binds its actual tensor bytes to a file, tensor name, byte range, and target.
- The loader records parameter bytes and declared Tessera resident tensors after preparation.
- Each live engine RPC checks those resident digests, dtypes, and shapes again.
- The HTTP plugin observes its own socket address, process lifetime, and model registry.
- The HTTP plugin observes the initialized server tokenizer through `engine_client.get_tokenizer()`.

Enable the HTTP plugin with `VLLM_PLUGINS=tessera,tessera_endpoint_witness`.
Set `TESSERA_ENDPOINT_WITNESS_ROOT` to the public receipt directory on every serving node.
The inspected runtime is vLLM `0.30.1rc1.dev336+gaf5b4857e.d20260929`.
The HTTP boundary uses its public endpoint-plugin interface.
It adds no separate engine transport and starts no rank.

`GET /tessera/endpoint-witness?request_id=NONCE` obtains fresh observations without publication.
`POST` on the same route publishes one complete receipt.
The client supplies a fresh request nonce, not an artifact fact or launch identity.
The producer passes that nonce through the actual engine RPC to every rank.
The client rejects a cached reply that does not observe its request.
The producer returns the public receipt path beside the self-contained JSON body.
The immutable filename is `endpoint_runtime_witness.v1.<full-body-sha256>.json`.
A temporary file, fsync, and exclusive hard link prevent partial publication and overwrite.
The publisher rechecks the source bytes before publication.

Coverage has an explicit limit.
It covers successful weight-loader input bytes before rank-local cuts or format conversion.
The union of observed ranges must cover every tensor payload in the selected safetensors files.
The receipt also binds the complete file bytes, header, dtype, shape, and tensor roster.
Each rank reports the same source files and its own resulting resident state.
The resident observation covers registered parameters and each quant method's declared resident tensors.
Each device transfer uses at most eight MiB of tensor bytes.
Unloaded files beside the checkpoint do not become evidence.
These observations do not replace decoder agreement or scientific comparability checks.

Tokenizer evidence includes the loaded backend, vocabulary mapping, special IDs, and actual local source bytes.
The backend and mapping must agree with `tokenizer.json`.
The backend and `tokenizer.json` roots must be JSON objects.
The verifier refuses array roots before ByteLevel normalization.
Nested Unigram vocabulary arrays remain supported.
The comparison ignores the ByteLevel flags that no token ID depends on.
These are a pre-tokenizer's `trim_offsets` and every flag on a ByteLevel decoder.
transformers rewrites them when it loads the file, and the pinned vLLM image shows exactly these four differences.
A pre-tokenizer's `add_prefix_space` and `use_regex` stay exact.
This tolerance is a correctness rule for the byte join. It grants no D50 qualification.
Re-stamped 2026-10-11 for the strict tokenizer root boundary (issue #1134).
Special IDs must agree with the source tokenizer configuration.
A vocabulary length or client tokenizer record supplies none of these facts.
Unsupported loaders, missing observations, incomplete coverage, and in-place reloads leave the evidence incomplete.
The observer does not replace a valid serve with an observation failure.
The endpoint reports such failures as HTTP 503 with the named reason.

The observation lifetime is the request interval.
All rank and tokenizer observations carry its nonce and fall within that interval.
Load observations must fall within each observed worker process lifetime and precede the request.
The launch attempt identifies the actual frontend process by host, boot ID, PID, and kernel start ticks.
It does not come from a probe argument, manifest, lease, container label, or publication receipt.
The live verifier requires a new request to the same endpoint.
It compares the listener owner, alias, complete world, loaded inputs, resident state, and tokenizer state.
A replacement listener with the same alias cannot reuse an old receipt.
A stopped listener or changed state cannot supply current endpoint evidence.

`tools/probe_endpoint_witness.py --base-url URL --artifact-dir PATH` invokes the live producer.
`tools/verify_endpoint_witness.py` requires the receipt, actual source directories, and all consumer expectations:

```sh
python tools/verify_endpoint_witness.py RECEIPT --served-dir ARTIFACT \
  --expect-endpoint URL --expect-alias ALIAS --expect-attempt ATTEMPT \
  --expect-ranks 0,1 --expect-artifacts artifact-files.json \
  --expect-tokenizer tokenizer-facts.json
```

Use `--tokenizer-dir PATH` when the tokenizer source has a separate directory.
The artifact expectation file maps every observed source filename to exactly `sha256` and `bytes`.
The tokenizer expectation file contains exactly `files`, `backend`, `vocab`, and `special_ids`.
Its `files` map names all observed tokenizer sources, each with exactly `sha256` and `bytes`.
Its other fields specify the complete backend, token-to-ID mapping, and special IDs from the consumer contract.
Supply consumer expectations independently of the presented receipt.
An alias, file size, or vocabulary length cannot replace these facts.
Absent expectations, conflicting facts, and incomplete rank sets refuse before any endpoint request.

Add `--offline` to prove only the recorded launch against actual artifact and tokenizer bytes.
Offline mode performs no endpoint request, inference, serving import, or rank operation.
`verify_recorded_witness` owns this separate operation; `verify_witness` still requires a live listener.
Both operations retain the complete receipt, file digest, tensor range, and tokenizer byte checks.
Offline success proves no current listener ownership, current loaded state, or current endpoint availability.

The CLI writes exactly one `tessera.endpoint_witness_verdict.v1` JSON object to stdout.
This applies to success, verification refusal, and argument errors; `--help` displays normal usage text.
The object contains `mode`, `verdict`, `reason`, `proof_scope`, and `current_endpoint_verified`.
Success uses `verdict="valid"`, `reason=null`, and one explicit proof scope:

- Offline: `recorded_runtime_byte_binding`, with `current_endpoint_verified=false`.
- Live: `current_runtime_byte_binding`, with `current_endpoint_verified=true`.

Refusal uses `verdict="refused"`, a named reason, `proof_scope=null`, and `current_endpoint_verified=false`.
Success exits with status zero; refusal exits with status four.
Both commands use only the standard library and the pure receipt modules.
The consumer imports no Tessera serving module and performs no rank lifecycle work.
File digests prove byte integrity. Request nonces reject cached replies.
Neither mechanism requires a recorded run identity, approved source stamp, or identity seal.
Consumer expectations check runtime facts, not recorded source identities or producer pins.
They supply no observation and do not replace the byte-integrity proof.
D32 remains unchanged; byte-integrity and runtime correctness checks refuse in every dev mode.
Input manifests, aliases, leases, launch arguments, and publication receipts alone qualify nothing.


### 5.1.3 GLM-5.3 prefill overrides

`src/tessera/serving/glm53_prefill.py` changes the pinned vLLM's stock
GLM-5.3 (Glm5Next) prefill at serve time. `TesseraConfig.get_quant_method`
installs it (`src/tessera/serving/config.py`). No vLLM or FlashInfer source
file is edited. Each change checks the sha256 of every module it reads against
an inspected interface (`_INTERFACES`: image `5be13705`, vLLM
`0.30.1rc1.dev336+gaf5b4857e`). On any mismatch, or on a serve shape it was
not measured on, it declines to the stock code with one warning. These
interface/shape declines do not suppress configuration errors: invalid flag
values raise `ValueError`, and changing a latched setting raises `RuntimeError`
requiring a process restart.

| Variable | Default | What it changes |
|---|---|---|
| `TESSERA_GLM53_SP_MHC` | `off` | `force` or `auto` rebinds `Glm5NextDecoderLayer.forward` so that each TP 2 rank keeps the mHC state for half the batch's tokens. Every mHC call on an SP pass runs at the full batch's pre-norm split-k (`SplitForcer`), which is what makes it bitwise. `auto` measures `T*` per serve, and that measurement is known to be wrong at small token counts. |
| `TESSERA_GLM53_SP_MHC_SPEC` | unset | `1` allows SP with speculative decoding. Without it, a speculative serve declines SP. |
| `TESSERA_GLM53_MHC_FUSED` | unset | `glm53_interface` supplies the model check and source pins shared with prefill. `1` installs `mhc_fusion` (contract `stock_kernel_overrides`, kind `model_method`): `Glm5NextDecoderLayer.hc_fused_post_pre` runs one fused post/GEMM/pre kernel per mHC site that stock runs at split 1, the split read at call time, so it composes with `TESSERA_GLM53_SP_MHC`. It must be bitwise to stock, and it stays default-off until the GPU gate and a served A/B land (#783). Unlike the rows above, an install whose contract entry has drifted raises instead of declining. |
| `TESSERA_GLM53_KDA_CONV_SPLIT` | `off` | `on` rebinds `Glm5NextLinearAttention._forward` to run the KDA prefill's short conv once per q/k/v slice, so FlashKDA's three `.contiguous()` copies become no-ops. The rebind compiles the stock method's own source with one block replaced, and only when that block occurs exactly once. `glm53_prefill.py` reads and digest-checks the file; `src/tessera/serving/method_rebuild.py` compiles the text and reads no file. The #808 selector follows that helper call, so the generic source parameter remains unknown. The frozen `202d1f07` receipt established a static predecessor path through layout's lazy slicing import; the guarded-re-export analyzer now distinguishes direct layout names from slicing demands. Runtime callable reachability and source origin remain unproved. |

SP mHC and KDA conv split each use `serving.flags` to latch the first valid setting.
These latches operate independently of the installation caches.
SP accepts `auto`, `off` and `force`. KDA accepts `on` and `off`.
Both selectors ignore case and trim surrounding whitespace.
Each selector defaults to `off` only when its environment variable is absent.
An empty or whitespace-only value is invalid.
An invalid read raises `ValueError` and leaves the latch unchanged.
A change to the normalized mode requires a process restart.
This includes unsetting an enabled flag.
Callers of `latched_mode` that omit the default must supply an explicit selector.

The module docstring records the decline rules and the exactness argument.
The SP source read set includes the CUDA communicator, AG/RS route rule,
PyNccl, parallel state, Torch utilities, MP executor, GPU worker and engine
core. The qualified backend is `mp`. Ordinary SP requires an active,
available TP2 PyNccl writer with `disabled=False` and `_suspended=False`;
custom or symmetric-memory SP routes are outside this inspected qualification.
`SpCollectiveGuard` agrees local availability through a MAX on the **existing
TP CPU group** only when the existing state/split/threshold decision would
activate SP. The optional `auto` threshold benchmark also checks availability
before attempting its SP measurements. Profile/small/declined/captured passes
keep their stock path. An unavailable writer at activation refuses both ranks
before sharding. Subsequent boundary checks only inspect local status and
the admitted writer identity, with no CPU collective per RS/AG. This prevents the pinned stock
reduce-scatter wrapper from returning its unwritten `torch.empty` allocation
when PyNccl silently returns on `disabled`.

This scope follows the inspected lifecycle: PyNccl writes `disabled` only in
construction/destruction; suspend/resume modify `_suspended` without toggling
`disabled` (`pynccl.py:584–603`). `WorkerProc.worker_busy_loop` executes one
RPC at a time (`multiproc_executor.py:1032–1050`). Engine pause drains pending
work and synchronizes the device before sleep; the GPU worker synchronizes
before communicator suspension (`gpu_worker.py:271–293`), and wake resumes
communicators before the engine resumes scheduling (`core.py:957–978`).
An unsupported disable/suspend/owner replacement inside an admitted model
RPC refuses locally before enqueue; concurrent out-of-contract field mutation
and cross-rank failure containment are not qualified by the CPU fixtures.
No vLLM lifecycle method is modified. Capture enters no SP control exchange
and retains the stock all-reduces. The active SP writer's tensor
arguments, results and NCCL reduction order are unchanged; the added CPU
activation control has unmeasured latency and energy overhead.

The #863 completion merges master `15d9378e1d` without changing the
qualified serving module, `test_glm53_prefill.py`, or the pinned PyNccl
lifecycle fixture. Their SHA256 bindings retain the accepted CPU
qualification (`2e52573116e3`, receipt `0efd4bd14bba`: 92 tests).
PrismaBuild action `bf74cc45d85b` (receipt `fe82ab9cfd28`) additionally
executed 28 writer-guard tests on the merged source: either-rank
disabled-writer refusal before sharding, active writer arguments/order,
stock non-SP fallback, and pinned suspend/resume method slices with CPU
NCCL stand-ins. It passed on dl380g10 with Torch 2.11.0+cpu, native
threads one, zero skips and zero CUDA allocations. Independent review
then removed the wiring-only fake-tensor/collective call-echo test; the
27 retained writer-guard cases and production contract are unchanged.
The earlier count is historical, not a claim of 28 retained behaviors.
Refusing an unsupported candidate must not bypass this ordinary-SP
admission guard and return to the unsafe stock SP writer.
This is source/CPU qualification only, not actual NCCL execution,
capture replay, concurrent teardown containment, or a performance claim;
defaults and GPU qualification remain unchanged.

Every flag that rebinds a stock method or changes a stock default stays off by default until a served
TR3 A/B against stock, on the same pin and in the same window, shows identical
KL. For SP mHC and the conv
split that A/B is the VAL787 window (arms VS, VK and VB against V0).

`src/tessera/serving/sp_tile_overlap.py` contains an **uninstalled** SP tile
pipeline primitive (#858). `SpTilePlan` gives each rank its half of every
global token tile, pads only the final tile and reconstructs gathered tiles
in original global order. The initial residual shard and all carried mHC
state must use that ownership for an entire pass; stock contiguous rank
halves are incompatible. `SpTileOverlap` enqueues all tile reduce-scatters
on one communication stream, then each tile's all-gather after its mHC
completion event. Compute waits for each reduce-scatter and for final side
retirement. Allocations are registered before enqueue; partial enqueue or
consumer errors join the side stream, following #804/#847's lifetime rule.
The output-slice adapter uses the three explicit stock post/prenorm/pre
kernels at the full batch's `SplitForcer` value, including a one-row tail.
This extends #802's exact tiled body without admitting its negative isolated
timing result as a performance qualification.

`experiments/mhc/sp_tile_probe.py` prepares the finite actual-vLLM TP2 screen
at 512/2048/2049 tokens, a global tile of 1024, and both mHC sites. It uses
the stock distributed context and inspected PyNccl SP route
through the same active-writer refusal used by ordinary SP: unavailable,
disabled, suspended or unknown PyNccl owners decline before enqueue. It checks
all four outputs and global token identities, retains a wrong-layout control, and
records ABBA timing, both-rank Torch traces, raw power and each host's Netdata.
Its CPU stream fixtures do not qualify CUDA/NCCL arithmetic or a serving
speedup. The old #804 all-reduce overlap runs with SP off; it cannot accelerate
the SP-force A8SE baseline. Any future serving wiring needs a separate,
default-off guarded hook plus this real TP2 screen and matched serving gates.

`experiments/mhc/mhc_probe.py --parts kdaptx --numerics-only` is the
convolution reference screen for potential future FlashKDA fusion. It is
not a serving override. It compares actual q/k/v output and the whole
convolution state bit for bit, including spare/speculative columns and
unused cache slots. The logical prefill history is `KERNEL_WIDTH - 1`,
regardless of physical cache length; for width four, stock reads and
writes columns 0..2. Contract `tessera.kda_conv_screen.v2` requires FMA,
division, physical-tail-read and physical-tail-write mutations to differ
from the unmodified candidate in actual output or state. Ex2-ftz remains
required as a separate observable: an actual subnormal FP32 exponential
must differ, while the rounded `+1` denominator, FP32 SiLU and BF16 output
remain bit-identical. Actual raw words, summaries, finite-input scope and
current PTX/build flags/compiled module/SASS digests are checked. Missing,
malformed, stale or vacuous control evidence fails; the entire convolution
matrix must also observe no ex2 output/state difference. Admission requires
the complete 24-case roster from the same `KDA_PTX_CASES` definition the
producer uses, matched geometry/sequence lengths/history masks, typed
raw-word comparison counts and equality flags, q/k/v slice totals and
case-derived aggregate summaries. Any failure
stops later parts. The original v1 failure is preserved, not re-labelled.
Banked cases are reused only when relevant device text and test inputs
are unchanged; the artifact audit seals expected JSON and old-module
digests, requires the compared new module to equal the control's compiled
identity, requires every mode in `KDA_PTX_MODES` exactly once in each cubin
(no extra/missing mode), and checks the installed stock source. The screen
explicitly does not cover recurrent output or final recurrent state, and
cannot admit a fused serving implementation by itself. `kdafwd` is a
separate stock-kernel timing screen; its results require PrismaBuild's
measurement admission and both in-process and host telemetry.
Its `tessera.kda_stock_screen.v1` output binds the installed stock module
and executed harness by SHA-256, queries native workspace bytes, and
refuses missing or ambiguous prepare/recurrence identities. It retains
full gzip torch-profiler traces through the published PB helper,
separates allocation/warmup, profile, settle and steady graph intervals,
and reports cumulative completed calls only after synchronization.
Before either measure or publish progress advances, the corresponding
complete JSON is file-fsynced, atomically renamed and directory-fsynced.
The existing residency policy provides distinct resident copies. Each
window retains fast NVML samples and full unfiltered Netdata responses,
returned views and exact intervals from both Sparks. Energy remains
unqualified until coverage agreement is established. FP32 recurrent
state is the pinned model's native default; BF16 state and H=1 are
explicit diagnostics, and H=1 prepare still launches multiple CTAs.
The measured T512/T2048 H32 stock baseline is recorded in
[the stock profile](measurements/2026-10-02-kda-stock-native-profile.md);
it does not admit a serving change or substitute for recurrent-quality
validation of a future fused candidate.

### 5.1.4 Opt-in: fold the MoE shared-expert add into the token sum (tessera#799)

Each stock MoE layer ends with `result = shared_output + fused_output`
(`MoERunner.forward`), a bf16 `[T, H]` add. On a 2048-token GLM-5.3 prefill
chunk at TP 2 it is 42 adds of about 195 us. The fused routed window's last
kernel, `token_sum`, already stores the routed output, so it can add the shared
output as it stores.

With `TESSERA_GLM53_FOLD_SHARED_ADD=1`, `TesseraConfig.get_quant_method`
installs `serving.glm53_shared_fold`:

- Both `token_sum` and `token_sum_shared` require an output on the routed
  tensor's CUDA device and refuse a negative-view output, even for zero tokens.
  They check the output for overlap with each original input. They resolve
  negative views on routed and shared inputs before reading their values.
- `token_sum_shared` (`routed_fused_window.cu`) stores
  `bf16(f32(shared) + f32(bf16(sum_j f32(routed_j))))`. That is the stock
  path's two roundings in the same order, with the same `cvt.rn.bf16.f32`
  instruction ATen's bf16 store uses, so the output is bitwise equal.
  `token_sum` and every other kernel are unchanged.
  `FusedRoutedWindowMoE.__call__` takes a keyword-only `shared=`.
- The routed method's `_apply_native` calls the adapter through
  `native_call`. It passes `shared=` only when the shared experts ran on the
  current stream before the routed call (`NO_OVERLAP`), the routed input is
  unpadded, and the shared output is a contiguous, 16-byte-aligned bf16
  `[T, H]` tensor. It records the fold.
- The rebound `MoERunner._maybe_apply_routed_scale_to_output`, called once just
  before the add, consumes the record and returns `(None, fused)`, so the
  runner takes its no-shared branch. A record that does not match the tensors
  the runner holds raises rather than add the shared output twice.

The install declines unless both stock sources (`runner/moe_runner.py`,
`runner/shared_experts.py`) have an inspected sha256 (image `5be13705`) and
the serve runs compilation mode `NONE`. Each runner is checked on its first
forward and keeps the stock add on a routed scale other than 1.0, a reducing
routed kernel, a routed transform, unpadded output, naive dispatch/combine,
prefill context parallelism or dual-batch overlap. Each process logs one
install line (`installed`, `declined` with the reason, or `off`), plus one line
for the first folded call and one for the first kept call.

The flag is off by default. No route, contract or artifact changes.

`experiments/t8r_speed/shared_fold_check.py --out DIR --base-source PATH`
qualifies the fold against the retained original pre-fold
`routed_fused_window.cu`; it does not infer a baseline from this checkout's
parent. Missing or unreadable `--base-source` produces a named refusal,
a failed receipt and a nonzero exit before GPU execution. The harness and
CPU controls use the same numeric and SASS decision functions.

Numeric qualification requires exactly one case per `routed_fused.LIBRARIES`
entry, T in `{1, 2, 3, 4, 5, 6, 7, 8, 512, 2048, 2049}`, and data form
`served_scale` or `adversarial`, at H=4096 and top-k=8. Every case executes
stock/fold/stock/fold, compares int16 views exactly to the first stock output,
and checks the targeted answers on every adversarial execution. Missing,
duplicate, unexpected or errored cases fail. The CUDA unit matrix covers
every routed library at T in `{1, 2, 4, 2048}` with both data forms.

SASS qualification uses `experiments/t4_code/sass_dump.py`'s kernel-name
normalization and comparison report for every library it declares, including
E2M1. Every original kernel must be classified `identical`: equal ordered
instruction sequences after addresses and encodings are stripped. Multiset
agreement, changed or removed kernels, absent libraries, empty original
coverage, failed commands and malformed reports fail. Each library must add
exactly one kernel whose demangled unqualified function name is exactly
`token_sum_shared_kernel`; other additions fail. This stricter decision is
local to the shared-fold harness.

`DIR/shared_fold_check.json` retains numeric runs, SASS command results,
provenance and timing screens, records both source SHA-256 digests, and adds
`qualification.passed` and `qualification.failure_reasons`. Exit zero requires
complete numeric coverage and successful SASS qualification; omitted evidence
fails. The `sass-before/`, `sass-after/` dumps and `sass-compare.json` are
retained beside the receipt. Profiler and CUDA-event timing remain `[S]`
screens and establish no served saving or energy benefit. Matched TP2 served
arms must still establish baseline-identical TR3 KL, removal of eligible
separate adds in per-rank profiler traces, and measured latency and work per
joule on both hosts. Default-on adoption remains Rob's separate decision.

### 5.1.3 Opt-in: skip the zero-width RoPE query cat (tessera#796)

GLM-5.3 attention has `qk_rope_head_dim == 0`. The stock
`FlashInferMLASparseSM120Impl.forward_mqa` still joins `(q_nope, q_pe)` with
`torch.cat`, which copies all of `q_nope`.

With `TESSERA_GLM53_SKIP_EMPTY_ROPE_CAT=1`, `TesseraConfig.get_quant_method`
rebinds that method (`serving.glm53_empty_rope`). The rebind passes `q_nope`
itself exactly when the query satisfies `isinstance(q, tuple)` and has length
two, both parts satisfy `isinstance(part, torch.Tensor)`, their ranks are equal
and positive, the second part's final dimension is zero, and their leading
shapes, dtypes and devices match. `q_nope` must also be contiguous and its data
pointer divisible by 512. Every other query reaches the stock code by identity.

The only permitted rebind is
`vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120.FlashInferMLASparseSM120Impl.forward_mqa`,
on stock module source SHA-256
`102ca08793d567f95598eefeb34c3f6ec50b3b9d704f162d1402b97b12b5777b`
(inspected image `5be13705`) with parameter sequence
`self, q, kv_c_and_k_pe_cache, attn_metadata, layer`. Unavailable imports,
classes or methods, unreadable or unknown sources, and uninspectable or changed
signatures decline without rebinding. Installation is idempotent; the wrapper
retains `__wrapped_stock__` and calls stock exactly once, preserving the other
arguments, result and exceptions.

Each process logs one installation line: `installed`, `declined` (with the
reason) or `off`, retaining source/image provenance on installation. The first
tuple query reports `cat skipped` or `cat kept (reason)` once; earlier
non-tuple queries do not consume that report.

The flag is off by default. It uses `latched_bool`: after whitespace stripping,
`1` enables it; unset, empty and `0` disable it. Other spellings raise
`ValueError` naming the flag; changing its normalized value after latching
raises `RuntimeError`. No route, contract or artifact changes.

The GPU qualification probe `experiments/t8r_speed/empty_rope_cat_check.py`
requires the stock `concat_and_cache_mla` producer and successful CUDA
completion before recording cache provenance. Import, writer and completion
failures propagate; synthetic cache bytes never replace a failed stock writer
(tessera#887). Its five cases are prefill positions 0–2047 and 6144–8191, and
decode batches 1, 2 and 4 at position 8191, with 32 heads and latent width 512.
Each runs cat/direct/cat/direct against the same stock-produced cache and
compares every output through an `int16` view to the first cat output. The
helper must return `q_nope` itself on every call. Each case and `all_bitwise`
are recorded in JSON; any case failure makes the exit status nonzero.

CPU controls verify eligibility, propagation and receipt refusal/aggregation;
they do not establish GPU arithmetic or the matched served TR3/cat-trace gate
required by #796. Those need the qualified GPU receipt and matched TP2 served
arms against the same BF16 teacher and artifact bytes. Timing must be measured
before and after on the delivered source; this unit guarantees no saving.
Default-on promotion requires a separate decision after served evidence.

### 5.2 What the wheel ships besides Python

The wheel ships the runtime contract and the native sources under
`tessera/serving/csrc/`. The package-data table in `pyproject.toml` names
`runtime_contract.json`, `csrc/*.cu` and `csrc/*.cuh`.
Bazel gives packaging checks that full inventory. Each native loader gets its
named sources and their local headers. The contract validator gets the JSON
and the sources it checks in the extension and stock override tables.

The plugin and producer read the same `runtime_contract.json` through
`contract.contract_path()`. The window GEMV loader resolves its published
source through `ext.native_source_path`, so the published `source` and the
compiled file are one inode (#134). The standalone RDNA quantizers compile
`csrc/rdna_quant.cu` with `csrc/rdna_quant.cuh` and `csrc/rdna_wmma.cuh`, and
the package source digest covers all `.cu` and `.cuh` sources.

`tests/test_packaging.py` refuses either half of the package-data table on its
own: a glob that matches no file, and a runtime data file no glob covers.
`tools/check_wheel.py` checks that a built wheel contains every file those
globs select, installs it with no dependencies into an empty directory with the
source tree off the path, and verifies the plugin entry point, runtime contract
and published native extension sources; CI runs it on every push and the
publish job runs it on the bytes it is about to upload.

**What the wheel deliberately does not ship.** `src/tessera/_dev/` is the
repository's own tooling -- the merge-suite deadline helper
(`_dev/suite_deadline.py`), the suite source identity, which consults a
declared source verifier (`_dev/suite_source.py`), and the import-graph analyser that
`tools/bazel/evidence.py` uses (`_dev/source_dependencies.py`). It lives under
`src/` because `tools/` imports it by module name, and until #151 it
therefore installed into every consumer's `site-packages`. One line of
packaging config drops it -- `[tool.setuptools.packages.find] exclude =
["tessera._dev*"]` -- so the modules are named by a pattern the build reads,
not by a roster kept beside it. `exclude` is intent, and a rename, a
namespace sweep or a stale `build/` tree reinstates a package silently, so
the proof is on the artifact: `tools/check_wheel.py` reads that same config
and refuses any wheel or sdist member whose dotted package matches, and
`tests/test_packaging.py` refuses a pattern matching no package (which would
excuse the artifact by excluding nothing) and any shipped module that names
`tessera._dev` (which would install an ImportError no checkout can see).
`suite_source`'s receipt schema string, `tessera.suite_source.v1`, is a wire
identifier already stamped on receipts under `/mnt/shared` and read back by
`tools/merge_suite.py`; it did not move with the module.

The **sdist is the source that rebuilds that wheel, and nothing else**. It
is deliberately not a runnable test suite: a testable sdist is a claim this
tree cannot back, because the suite reads `tools/`, `docs/` and
`experiments/` and pins per-box absolute paths (#153), so it runs from a git
checkout and only from one. `MANIFEST.in` states that decision and `prune
tests` carries it out -- without it setuptools' directory sweep shipped 149
test modules and left out the `conftest.py` that collects them (#151).
Neither half of that is left to a sweep again: `tools/check_wheel.py`,
given the sdist beside the wheel, derives the expected contents *from the
wheel's own namelist* -- every source the wheel ships, under `src/`, plus
the build inputs -- and refuses anything else, in either direction, and
`tests/test_packaging.py` refuses a `MANIFEST.in` directive naming a path
that has moved (which would silently stop excluding anything). Measured on
this tree at `4f2f95a`: the sdist rebuilds a wheel with an identical
72-entry namelist (66 payload paths plus six `dist-info` entries), and holds
76 paths by the count `check_wheel` prints (the archive's own root entry and
the regenerated `egg-info` excluded), none of them a test module.

Three extras: `serve` installs a stock `vllm>=0.28` so the entry point has a
host, `kernels` installs Triton, and `native` installs the `ninja` both of
them need to build the packaged `.cu` sources -- named once there and
referenced by the other two (`tessera-quant[native]`), so a consumer cannot
install a runtime that reaches the JIT build without its builder. A PyPI
vLLM is a **working install, not an attested one**: every cell in the
contract is pinned to an image digest (§3), and a serve on any other runtime
gains no claim from it.

### 5.3 The JIT build and what degrades without a compiler

The native extensions are built by torch at first use from the packaged
`.cu` sources and need an `nvcc` and a `ninja` on the box
(`src/tessera/serving/ext.py`, "TOOLCHAIN"). The `ninja` is declared -- the
`native` extra, which `serve` and `kernels` both reference. The `nvcc` is
not installable from PyPI and is therefore a documented requirement, stated
in the README beside the install commands and here; `ext.py` records where
each is looked for.

**Which toolkit compiles is one answer, adopted, not two reports.**
`cpp_extension.load` builds `<cpp_extension.CUDA_HOME>/bin/nvcc`, and torch
freezes that module global at *import*, so a resolver that only returns a root
describes a compiler nothing will run. `ext._resolve_cuda_home` therefore
adopts what it selects into both mechanisms -- the environment and that frozen
global -- and `ext._nvcc_for_build()` reads the global back, so the toolkit
reported by `toolchain_report`, the one hashed into the build identity (§ the
`nvcc` field, issue #242) and the one the compile runs are the same root by
construction. An explicit `CUDA_HOME`/`CUDA_PATH` still wins over the search,
and it wins by adoption too: before issue #298 an explicit root chosen *after*
torch's import was reported as selected while the previously frozen toolkit
did the compiling. It is adopted whether or not it holds an `nvcc` -- only
the resolver's *return* is gated on completeness, so an incomplete explicit
root reports "no toolkit" (fail-closed, `complete: false`) and any build that
proceeds anyway fails under the root the operator named, rather than
succeeding under the toolkit that choice displaced; displacing a usable
toolkit that way is said on stderr, by name.

#### 5.3.1 Two toolchains, one source, and the platform token

A ROCm torch reaches the same packaged `.cu` files through the same
`cpp_extension.load`, which hipifies the runtime and torch spellings and
leaves the rest alone. What does not translate is the build's own vocabulary,
and `src/tessera/serving/backend.py` is the one place that speaks both
dialects. It is a build and discovery concern only: `device.type` is still
`"cuda"` on ROCm, so every `!= "cuda"` refusal in the tree keeps meaning what
it meant, and nothing here is a second serving code path.

- `backend()` is `"hip"` iff `torch.version.hip` is set -- the same fact
  torch's own `IS_HIP_EXTENSION` keys on, so the two cannot disagree.
- `platform_token()` is `sm_121` from the compute capability on CUDA and
  `gfx1201`/`gfx1151` from `get_device_properties(d).gcnArchName` on HIP, with
  the `:sramecc+`/`:xnack-` feature suffixes stripped. **The capability is
  never the key on HIP**: gfx1201 reports `(12, 0)`, which is NVIDIA sm_120's
  tuple, so a build directory, a build identity or a contract lookup keyed on
  it would be a key two platforms share. The token is also the key
  `lane_eligibility.platforms` already uses. It never comes from
  `vllm.platforms.rocm.get_device_name()`/`get_device_uuid()`, which need
  `amdsmi` and raise wherever it has no driver; identity comes from torch.
- `offload_flags(token)` is the unchanged `-gencode` pair on CUDA and one
  explicit `--offload-arch=<token>` on HIP -- explicit, because torch's
  default is every architecture in the ROCm wheel. `-lineinfo` and `-Xptxas`
  stay on the CUDA branch. `-gencode` is not a flag hipcc ignores: the #459
  certification run on gfx1201 (WSL2, 2026-09-12) drove the old loader and got
  `clang++: error: unknown argument: '-gencode'` before the build reached a
  kernel question at all, which is this section's first measurement rather
  than its first report
  (`docs/measurements/attest-gfx1201-wsl2-2026-09-12.md`, step
  `extension_build`).
- `pin_build_arch(token)` sets `PYTORCH_ROCM_ARCH` to that same token on HIP.
  Measured on wsl-gpu (torch 2.11.0+rocm7.2.4, HIP 7.14): an explicit
  `--offload-arch` in `extra_cuda_cflags` does **not** displace the one torch
  writes into the ninja file's `cuda_cflags` from that variable, so a stale
  `PYTORCH_ROCM_ARCH=gfx1201` put gfx1201 and gfx1151 on the same compile
  line, and unsetting it falls back to the wheel's whole architecture list.
  One token, stated twice, is the only arrangement in which the two cannot
  disagree.
- `TESSERA_PLATFORM_TOKEN` overrides the probed token for **build** purposes:
  the flags, the build directory and `toolchain_report()`. It is how a gfx1201
  box compiles for gfx1151, which is the RDNA3.5 build gate. A loader that
  built under it **refuses to hand the module to a caller**, naming both
  tokens: the build is the gate, the library is not servable there. Telemetry
  always carries the probed token.
- `toolchain_report()` is the existing `nvcc` resolver on CUDA and its
  `ROCM_HOME`/`hipcc` twin on HIP, both reporting `backend`, `compiler`,
  `platform_token` and `complete`.
- The certification harness reads the same function. `platform_token_of` in
  `tools/tessera_attest.py` is `backend.gcn_arch_token`, and its
  `cuda_platform_token` is `backend.capability_token`: a receipt claims a cell
  for a platform string and the build keys a directory on one, so two parsers
  for one identity is how a receipt comes to certify a platform the build
  never targeted.
- The contract is read **once, by one reader**. `platform_backs(family,
  token)` is `serving/contract.py`'s own `platform_backs` (#455 put the
  platform axis's grammar there), so the build and the serve cannot answer it
  differently. That function answers the *refusal* question: `False` only for
  an attested `unbacked`, and `True` for a platform the document has not
  reached, because a silence is not a refusal. `platform_attests(family,
  token)` is the affirmative one -- `True` only for the contract's `backed`
  state -- and it is the one a producer-side claim must ask. On the packaged
  `contract_version` 23 (#456) it answers `True` for `TESSERA_BF16_K1` on
  `gfx1151` and `gfx1201` and `False` for the other two families there: the
  AMD lane is Tessera-16 WnA16 only, and **the document is what says so**, not
  this module.

On HIP torch writes the hipified `.hip` beside the `.cu` it was handed, inside
the checkout. Both loaders pass `keep_intermediates=False` so torch removes it
after the build, and `.gitignore` carries
`src/tessera/serving/csrc/*.hip` for the build that died before the cleanup
ran. It is a build intermediate and never a tree artifact.

The HIP window GEMV sizes both shared input buffers from the widest item
in the prepared table (`x_tile_cols`). For a unit planned at `M >= 5` with a
BF16 table, `MT=8` and 128 columns ask 57,856 bytes, so `M = 5..8` runs in one
padded launch on a 64 KiB LDS device; a wider item table (such as a unit
planned at `M = 1` with 256 columns) still splits `M = 5..8` into two `MT=4`
launches.

The retained loader checks HIP targets against the exact `--offload-arch=<token>`
argument and CUDA targets against a whole `code=<token>[a]` token through
`backend.retained_flags_match`. When system ROCm lives under a root whose
`include/` contains `math.h` (such as `/usr` on Debian/Ubuntu),
`ensure_toolchain_on_path` points `cpp_extension.ROCM_HOME` at a small private
shim linking `bin/hipcc` and only the ROCm header subdirectories (leaving
`ROCM_PATH` unset) so PyTorch does not pass `-isystem /usr/include` and break
`#include_next <math.h>`.

The window, TCQ, and LUT encoders share the same Triton `_build_mul()` helper.
HIP selects `v_mul_f32` with vector registers while default HIP encodes keep
the reference path until full `gfx1201` qualification lands.

What this does **not** establish: that any Tessera family serves on any AMD
device. The backend layer makes the build honest about which compiler and
which architecture; whether a route is backed is decided by the contract
(principle 9), and every AMD receipt states its own scope -- a gfx1151 build
on a gfx1201 box is a compile gate, and a gfx1201 run under WSL2 proves the
code path, never gfx1151 numerics or any performance number.

#### 5.3.2 Standalone RDNA WMMA primitives and activation quantizers

`src/tessera/serving/csrc/rdna_wmma.cuh`, `rdna_quant.cuh`, `rdna_quant.cu` and
`src/tessera/rdna_quant.py` provide standalone Wave32 RDNA3.5 (`gfx1151`) and
RDNA4 (`gfx1201`) WMMA/LDS primitives and activation quantizers
(`fp8_per_token_dynamic`, `e2m1_group16_ue4m3_static`, `e4m3_per_row_unfloored_t2`). The shared loader in
`rdna_quant.py` checks the build policy and `SUPPORTED_RDNA_ARCHS` before JIT.
It stages the source and headers under the build lock. Torch hipifies these copies
and keeps its build files for warm-cache loads. The installed files stay read-only.
The quantizer uses HIP device attributes and the current PyTorch HIP stream.
Its binding needs no hipBLASLt headers.
Its 256-thread row kernels refuse row counts (including any padding row) above `min(MaxGridDimX, UINT32_MAX / 256)` (`16,777,215`).

`fp8_per_token_dynamic` reads eight aligned inputs per lane and writes eight code bytes.
It keeps up to 8,192 inputs per row in registers. Longer rows make two passes.
Offset rows and partial vectors use scalar accesses. Four adjacent lanes quantize each E2M1 group.
Lane `t` reads bytes `8t` through `8t+7` from the wave base. A full wave writes 64 packed bytes.
With a 128-byte-aligned base, the wave reads two 128-byte lines.
A whole group per lane would space 16-byte loads 32 bytes apart and touch eight lines per instruction.

`e4m3_per_row_unfloored_t2_packed` accepts contiguous BF16, FP16, and FP32 inputs.
One HIP block quantizes each row twice. Each scale is the FP32 round-to-nearest value of `amax / 448`.
The kernel converts the input directly when the scale rounds to zero, including signed zero.
For the low term, the kernel subtracts the rounded FP32 high-term product in a separate FP32 operation.
The kernel refuses nonfinite inputs or residuals. It applies a lazy negative view at load time.
It caches up to 12,288 columns in 48 KiB of LDS. Wider rows use three passes.
The packed form returns E4M3FN codes `[2, rows + pad, K]` and FP32 scales `[2, rows]`.
The optional sentinel row contains zero codes in both terms.
`e4m3_per_row_unfloored_t2` returns views of the two code planes and their scales.

`tests/csrc/check_rdna_wmma_arith.py` hashes the HIP code object and checks its instructions, registers and spills.
All 32 lanes consume the WMMA result before lane zero writes it. The checker rejects an EXEC mask before WMMA in instruction order.
On `gfx1201` it loads that object to measure FP8 subnormals, NaNs, folded FP16 products, rounding, alignment and K-group cancellation.
The JSON receipt retains the observed cancellation mask for each instruction and exponent.
On `gfx1151` the probe records the FP16 and BF16 cancellation residuals, including the sign of the accumulator bias.
Strix Halo aligns the products by the sum of the two operand exponents before it normalizes the product.
With cancelling terms, `36 × 1` gives `-2^-19` and `6 × 6` gives `-2^-20`.
The receipt records both factors and the negative term's K index alongside each dot cancellation result.
On `gfx1151`, the probe pins the 11 exact dot/accumulator cancellation outputs, the asymmetric rounding ties, exact cancellation-A words at `(0,1,2)` and `(0,15,8)`, and folded FP16 products; the 35-gap alignment and `2^-10`/`2^-14`/`2^-18` cancellation traces are recorded under the `2^-22 * sum(|terms|)` bound rather than checked for exact retention because the `-2^-8` one's-complement residual from `256 × 256` exceeds `2^-10`.
Each live receipt names the device and its arithmetic model. Compile-only receipts contain code object evidence for the selected target.
The checker names the quantizer input types in each receipt. It uses the production types when Torch headers are available.
`experiments/bench_rdna_suite.py` measures HIP event times and integrates board power over counted calls under a GPU allocator limit.

The standalone driver (`tests/csrc/test_rdna_primitives.hip`) verifies every
BF16 bit pattern (all 65,536 values), codebook edge values, the 32-bit
bank-free LDS panel layout (contiguous 64- or 128-bit row reads require a
different layout), and all 4,096 one-hot WMMA coordinates confirming both
operands share the same K coordinate mapping per target. On NaN inputs,
`fp8_per_token_dynamic` propagates NaN through the row scale and codes, whereas
`e2m1_group16_ue4m3_static` (and the fused `GateQuant` epilogue in
`rdna_regdirect_a4.cu`) matches pinned vLLM's `torch.ops._C.scaled_fp4_quant`
on `sm_121` (#1845; receipt in `docs/measurements/2026-12-03-rdna-e2m1-nan-parity.md`):
group `amax` ignores NaNs (`nan_ignoring_max` / `wave_fmax_f32`) so a mixed
group takes the non-NaN scale (`0x00` for NaN plus zeros/underflow, `0x7e` for
NaN plus overflow/Inf) and an all-NaN group emits UE4M3 NaN (`0x7f`), while
every NaN element (and every element of an all-NaN group) encodes to E2M1
nibble `7` (`+6.0`, matching PTX `cvt.rn.satfinite.e2m1x2.f32`). Both engines
are tested against the shared `VLLM_SM121_NAN_PROBES` table.

When a build is unavailable the outcome is per extension
and per residency, and it is a value the route record stamps, never a
boolean:

- `substituted` -- A named substitute decoder ran. Its arithmetic differs from the native owner.
  The old resident NVFP4 route allowed a stock substitute; the native WINDOW route does not.
- `refused` -- No serve exists. The native NVFP4 route requires its extension and fails closed without it.

The decoder that actually ran is the `decoder` field on every route record
(`telemetry.py`), which is how a fingerprint tells a native serve from a
fallback one. A census (`tools/tessera_route_census.py`) that reads
`substituted` on a module is reporting a serve the contract does not attest.

### 5.4 Hosted checks and their populations

`.github/workflows/ci.yml` provides `branch rule`, `pure`, and tag-only
`publish`. `.github/workflows/gate.yml` adds `pr-gate` on PR pushes and
`gate` on authenticated Mergify batch drafts. Both run the tests bazel-diff
selects on BuildBuddy, through Bazel (#1589): one target per test file and
hosted lane, bytes-only and torch CPU, on amd64 per pull request and on amd64
and arm64 in the post-merge record. A hosted boundary job keeps the no-torch proofs
and the budget and quarantine policies. Neither covers CUDA-gated tests.

Bazel and Boundary use `remote_gate.py git-refs` to check the same tree and base.
The command uses Git and the Python standard library. For a batch draft, it reads
Mergify's `checking_base_sha` from a Git note or the draft body. Boundary thus
checks the changes in every PR in the batch. The workflow removes
`Mergifyio/gha-mergify-ci` and `scopes-upload`, which could fail with HTTP 618
during CLI downloads.

Bazel and hosted xdist group tests by their module fixture requests and `xdist_group` marks.
Fixture groups are local to each file. A common mark can join tests across files on hosted xdist.
The BUILD generator caps each lane's shard count when the source bounds the number of independent components.
Bazel assigns whole components by decreasing estimated node time when the file has node measurements or slow-node budgets.
The generator sends the target's per-lane JUnit times from `gate_durations.json` in its budget argument.
Both runners disable pytest plugin autoload. Bazel loads the collector and timeout plugins. The hosted runner also loads xdist.
When Bazel requests test outputs, a pytest plugin records the selected nodes for TL3b.
The runner publishes `test.outputs/tl3b_outcomes.json` before it applies the JUnit and budget rules.
[The gate reference](ci_gate.md) describes selection, its fail-closed rules,
budget warnings and the secret rules; [docs/bazel.md](bazel.md) the
build. The remote client hydrates all origin history and blobs before the
first Bazel query, verifies the exact tested HEAD and a complete object graph,
and removes partial-clone metadata. Fetch disables automatic GC and maintenance;
cleanup tolerates only an already-removed marker. Other errors retain a safe
stage and type, and interrupts propagate. A shallow or missing-object checkout
fails before test execution. Budget overruns warn without changing the first
verdict; assertions and hard TIMEOUTs fail without a rerun.

After checkout, three Python checks run alongside Bazel. They check generated
BUILD files, the lock export and population parity. The gate prints their output
in command order. The PR gate also checks graph impact against a Git archive of
the base. A staged source has no cross-package production ancestor in the base.
Promotion starts at an added edge from a base production caller in another package.
It can continue through staged sources. Tessera excludes experiment callers.
One same-package base peer must cover all existing test consumers. Every test
that gains the source must already reach an entry caller through base imports
or launched programs. Both graph engines measure `data_only_reach` as a sparse
subset of each test's full reach. The gate excludes those files at the entry
caller check. Test selection, fanout, reach budgets and peer coverage use full reach.
The gate exempts that fanout and reach growth and reports the promoted sources.

The initial PR runner and each selected shard use one Bazel command
for their assigned tests and build targets. Bazel builds explicitly named manual
tests and excludes them from execution. Each selected test must report a pass.
On a nonzero Bazel exit, `inputs` lists the requested build targets. A build-only selection
uses `bazel build`.

The controller polls immediately. Pending responses on polls 1 through 5 start
three-second waits. Later pending responses start five-second waits. Three
consecutive API errors each allow a 15-second wait within the deadline.
A successful poll resets the error count.
The first disconnected status opens one reconciliation window per invocation.
It ends at 10 seconds or the original deadline, whichever comes first. Each
shard polls independently at two-second intervals during this window. A single
completed `RemoteBazelRun` execution with a nonzero RPC status or command exit
code fails the shard immediately. A partial status for the same invocation ID
restores normal polling. A complete status for the same ID goes to receipt
verification. An expired window fails the shard as disconnected.

`tools/ci/full_shard_plan.py` queries Bazel at the tested HEAD for fallback and
post-merge runs. It partitions eligible rules and tests into six shards per
architecture. `gate_partition.py` balances tests longest-first using
`full_target_durations.json`. Both architectures use the maximum observed
amd64 target runtimes, including startup and excluding scheduling wait.
Unknown targets use the nearest-rank p90, or one second if the p90 is zero or
the inventory is empty. Non-test rules fill the shard with the fewest rules.

The planner computes a SHA-256 `plan_digest` over both architectures, including
shard membership, estimated test seconds, and each pattern file's SHA-256.
Each Remote Bazel runner rebuilds the plan from the live query, writes its
shard to a fresh temporary `--target_pattern_file`, and returns the
`plan_digest`. The controller requires every shard's `plan_digest` to match the
initial plan.
PR runs use 45 minutes and post-merge runs use 55 minutes.
Since 2026-11-16 the post-merge record runs every 6 hours when master moved, and on manual dispatch,
over a 7-hour window of merges; a red window is bisected per merge with `--failed`.
A change to `tests/conftest.py` takes the full amd64 fallback because every CPU test reads it.
Impacted PRs use the initial runner until the selected tests exceed one full shard's count or estimated duration.
Larger selections use up to six duration-balanced shards with the PR cache settings.
The plan binds the base, head and ordered assignments to one digest. Each impacted test and build label belongs to exactly one shard.
The controller checks that coverage before it merges the verdicts.
If a selected runner fails before reporting its assignment, the controller reports its error with the requested shard index.
Each runner uses `--jobs=16`. Post-merge shards run in order.
The controller records each queued BuildBuddy invocation ID. A failed PR shard stops its pending siblings.
After gate failure or workflow cancellation, the job reads those IDs and cancels unfinished Bazel children before their runners.
Closing a same-repository PR or batch draft cancels its active hosted gate runs for the closing head.
Mergify uses `mode: serial` and checks up to two drafts (`max_parallel_checks: 2`).
Each draft includes earlier batches. A default batch has up to four PRs (`batch_size: 4`).
PRs that change `tools/ci/gate_quarantine.json` match the preceding `quarantine` queue rule and form one-PR batches (`batch_size: 1`).
Mergify retries failed checks once (`max_checks_retries: 1`). Each check has a 60-minute timeout.
Two parallel batch checks can run up to twelve shards. Excess demand queues on executors.
Six shards (Rob, 2026-11-06) were sized to aim for at most 25 minutes per shard under the former 30-minute queue timeout. If six shards exceed the 45-minute PR limit, report completed/total targets, wall time and
scheduling-wait share per shard. Do not raise the 45-minute PR limit or rerun. Agent/development admission stays
operationally limited to one run per repo. No shared GitHub job group is added.
`plan_digest` binding and complete, disjoint six-shard result unions
fail closed on plan drift or missing shards. The combined post-merge record keeps
all invocation IDs and per-architecture budget warnings. Post-merge detection
errors remain gate-errors while full coverage completes; unknown selection
is not counted as a measured detection miss. Required checks need the complete
Bazel job, including the final keyed scan, to succeed. Failed generated-input
or parity checks set the final runner verdict to `fail` and exit nonzero.
The generated BUILD check requires Git to track each declared output, including
`tools/bazel/lanes.bzl`, and checks its contents. It uses the header in the Git
index to find retired outputs. It also rejects untracked files with that header.
The existing `inputs` strings retain each failed command, exit code and last
8192 diagnostic characters, while prior test evidence and full plans remain.
Detection errors also record a final `fail` verdict.

The gate and seeded-breaks harness share the scan-and-publish boundary and
select the same scanner runtime before execution. Runner steps scan a fixed
checkout staging directory in-process with the
runner's key before publishing it to the automatic artifact directory. A
missing key fails without publishing. Python 3.14 provides the standard-library
zstd decoder for native and hosted required-key scans. Native bootstrap needs
no pip: it selects the x86_64 or aarch64 CPython 3.14.0 build 20251014 archive
from Astral uv 0.9.5 metadata. The runner keeps the pinned archive and its
extraction in a private cache for that machine and SHA256. Before reuse it
authenticates the archive and checks installed files, permissions and links
against its contents. It publishes a complete extraction before replacing
the process in place. Scanner and bazel-diff downloads retry transient errors
up to three times, including HTTP 408, 429 and 5xx responses. A checksum mismatch fails immediately. Unknown machines fail closed. No installer child receives
a key. The byte-identical
vendored scanner remains unchanged. Unscannable files are excluded with a
diagnostic and the remaining set must pass a clean second scan; secret hits
and unknown diagnostics clear the directory and fail. Raw BEP and command logs
are deleted and fail the step. Both diagnostic logs remain subject to the scan.
The directory-read census has an isolated, uncached runner target. It checks
that its graph contains every eligible tracked Python file before applying
the ceiling, so partial remote runfiles cannot silently reduce the population.
Scanner unit tests remain remotely executable. Remote contract tests that read
BUILD files declare those files explicitly in `tools/bazel/test_inputs.bzl`;
the generator excludes BUILD files from inferred source inputs. Both test lanes
share the declaration. The census limits are 116 modules and 168 sites.
The pinned scanner exemption requires an exact path and hash. Only `BBRUN_FINAL_SCAN=1` defers scanning to the
shared client's final scanner step; `remote_gate.py` does not set that marker.
Runner and hosted scans require the BuildBuddy key. The hosted workflow uploads
artifacts only after the scan passes. Fork PRs log why the workflow skips these steps.

The hosted gate it replaced had an evidence command that computes
hosted wall time through the final verdict step and separates setup from tests,
retaining job timestamps alongside step timestamps when their clocks disagree.
When steps precede workflow creation, job completion supplies a conservative
upper bound without applying an inferred clock correction.
Scheduling group suffixes do not change budget or evidence test identities.
Recorded slow-node budgets also set their runtime timeouts when their
1.5-times allowance exceeds the default 300-second pytest cap; the JSON
limits and final budget checks are unchanged.

`tools/ci/gate_flaky.json` grants one retry to exact nodes owned by open
deflake issues. The hosted planner checks owners with the quarantine client
and always selects marked files for exact collection validation.
`gate_collect.py` reports every retry with its node and issue in output and
the shard summary, including under xdist. JUnit retains the final outcome
and both attempts' timing. Closed or missing owners and nonexistent nodes
fail the gate. Remove each mark with its deflake fix; never rerun the gate
to obtain a pass.

**`pure`** installs the pinned packages from `tools/ci/gate_requirements.txt` in an interpreter without torch.
It runs the bytes-only tests (whatever
`tests/conftest.py` can collect without torch, reported with the modules it
could not -- the collector reads a module's *import*, so a test body that
reaches torch inside a torch-free module says `pytest.importorskip("torch")`,
and `tests/test_collection_probe.py` runs the two modules that once did not
with torch hidden, #309), an import of the byte layer that asserts torch never entered the
process, the empty-denylist refusal (build item 11), and the wheel and sdist check
above. It proves the parser's dependency boundary and what both
distributions contain.
It does not run a CUDA kernel, a decoder against a served artifact, or the
merged suite. The scoped CPU suite in §1.1 uses native Flux. G01 proves a
no-GPU rootless container population; GPU transport still requires qualification.
Historical population records
remain in `docs/status/suite-populations.md`, and a serving claim also needs
a served receipt (§3).

**`publish`** runs only on a `v*` tag and only after `pure` is green. It
refuses a tag that does not name the version in `pyproject.toml`, builds the
sdist and wheel, runs `tools/check_wheel.py` on both, and uploads with
`pypa/gh-action-pypi-publish` under an OIDC token (`id-token: write`); there
is no API token in the repository.

The trigger is a bare `v*` tag match, and a tag is not a review gate -- so
before the job builds anything it refuses a commit that is not reachable from
`origin/master` (`.github/scripts/require_tag_on_master.sh`, under a
`fetch-depth: 0` checkout, because a shallow clone answers reachability from
whatever history it happens to hold). Every other outcome is a refusal too: a
shallow checkout, or a branch the runner could not read.

The job also runs in the GitHub `environment` named `pypi`, which is what
gates the OIDC token: the ancestry script decides *which commit* may publish,
and the environment is where a person decides *whether to*, before the
credentials exist. Half of that gate is not in this repository and cannot be.
The environment is created in repository settings and protects nothing until a
required reviewer is added to it; its deployment rule has to admit tags, since
"protected branches only" refuses a tag-triggered run; and PyPI's Trusted
Publisher must name the same environment, because the environment is one of
the claims the token exchange matches. So this section claims only the
workflow key -- `tests/test_ci_workflow.py` asserts it is job-level, which is
the half a test in this tree can read. Whether the protection exists is #17's
question and Rob's alone, and until it is answered this key buys the ordering,
not the review.

Every `uses:` in the file names a commit SHA, with the version it was in a
trailing comment. A tag or a branch (`@v4`, `@release/v1`) is a ref another
account can move, so what a job runs is decided after review, by someone
else; a SHA is the code that was reviewed. `tests/test_ci_workflow.py` holds
that rule over every workflow rather than over a list of actions.

### 5.5 The version has one declaration

`pyproject.toml`'s `[project] version` is the only place the version is
written. `tessera.__version__` reads it rather than restating it: out of a
checkout from that file, out of an installed wheel from
`importlib.metadata` -- the checkout first, because installed metadata on
`sys.path` can describe a different tree than the one being imported
(`src/tessera/__init__.py`). `tessera.serving.__version__` re-exports the
same object, so the string vLLM's compile-cache key folds in
(`serving/compile_identity.py`) and the census publishes cannot disagree
with the distribution, and a version neither reader can produce is refused
rather than guessed.

Three copies remain that no code here can derive: the `Documentation` URL's
tag, the release tag README.md pins its own links to (it says so, because
relative links do not resolve from a PyPI page), and the contract's
`versions.tessera` / `versions.plugin_entry_point`, which are bytes a
producer's receipts bind to. None is left to review.
`tests/test_packaging.py` fails when either disagrees with the declaration;
`tools/check_wheel.py` reads the declaration too -- it restates neither the
version nor the entry point -- and refuses a built wheel whose `Version`
metadata, whose entry-point value, or whose installed `__version__` is not
the declared one; and the publish job's tag check reads the same table
(§5.4).

### Mixed historical cached-unit producers

`tessera.cached_units.v3` is a closed composition of independently completed
v1/v2 cached-unit cohorts. It has exact fields `schema`, `source`, and
`children`; each child descriptor has `manifest: {path, sha256}` and
`producer_package: null | {path, sha256}`. The child manifest path is absolute,
canonical and byte bound; duplicate paths, symlinks and recursive children
refuse. Each child passes its unchanged v1/v2 bundle gate against the parent's
whole checkpoint identity. Child unit sets are disjoint and their union is the
entire current producer plan. For a v1 child, the package seal must equal the
single original encoder source seal across all its records. For a v2 child,
`producer_package` is null because its own manifest already binds all packages,
catalog authority, encoder adoptions and served-activation policy. Conflicting
bindings of one producer seal refuse. Export derives each source/H/recipe
identity through that unit's original sealed producer, then verifies the
original blob and current serving eligibility as before. Its manifest records
each child binding, producer roster, authority and served policy separately;
the parent does not claim one catalog migration or one served policy for all
cohorts. This authorizes reuse of independent evidence, not a new recipe or
runtime qualification.

`tessera.cached_units.v2` closes a selected whole-source roster over explicit
canonical wire roots and exact historical producer package hashes. Unit
receipts and wire bytes remain unchanged. Every selected encoder departure
from the checkpoint seal carries its bound catalog adoption. By default its
migration proof must authorize that adoption. The caller-only keyword
`encoder_source_proof_mode="permissive"` (export CLI
`--cached-encoder-source-proof-mode permissive`) instead stamps each missing or
non-covering proof in `bundle.warnings`: `tessera.cached_unit_warning.v1`, with
unit, code, reason and the submitted proof binding. Unknown modes refuse;
`strict` is the default. The mode is never inferred from the environment or
bundle contents. Composition forwards it to every child and retains each
warning; export serializes both the mode and warnings in its cached intake
receipt. Identity equality (unit, source, calibration, encoder fixture and
projection), named-document SHA-256, blob bytes/digests and shapes still refuse
in both modes. Unrelated unused proof authority still refuses. The
producer authenticates the catalog extension and proof semantics before
publication, and it supplies the reader for them: the caller's
`ReuseAuthority` (above; tessera#599) judges each bound document, adoption,
proof and served policy, and Tessera names no client schema. Tessera rechecks
each document's exact path and SHA-256 binding, then uses each exact
historical package's input-identity factory, followed by the unchanged strict
cached-wire verifier. Duplicate leaf names are permitted only
in distinct roots. Symlink roots/files and partial or surplus ownership refuse.

A separately bound served-activation policy records selected A4 executed-group
scales. The authority reads the policy's scope and returns the served
activations it requires of the adopted units (for PrismaQuant's policies, each
adopted `E2M1x2` unit at a listed rung, with its executed-group scale); the
bundle's `served_activations` must equal that exactly, and no other served
entry is accepted. The rung list is policy data, not a reader gamut roster. These runtime input values do not rewrite the historical wire's
calibration identity. Export checks the actual fp32 scale file against those
values. Neither the bundle nor these checks establish serving qualification.
The v1 single-root/global-producer route is unchanged.

Whole cached export also accepts `--source-digest-cache`. It uses the same
SourceDigestCache fingerprint, quiescence, mutation and corrupt-entry checks
as partition export. Whole-source identity still verifies the complete index
and every shard header, always hashes config/auxiliary files, and compares the
same unchanged identity object with the selected bundle. Missing source hashes
are computed through the existing affinity-bounded parallel hasher. The cached
export receipt records which hashes were read or reused; no cache entry is
inferred from a filename or a prior digest without its original stat fence.

### Dense encode handoff

Run the exporter with `--encode-dense-only` and a fresh output directory.
This phase uses the serving plan's dense role slices and padding. It writes
the original role wires and publishes `manifest.json` after the wire
files and their directory entries are durable. The manifest uses the
existing local cached-unit bundle schema. Each receipt binds the exact role
geometry, the wire's `branch.unit_id`, the source and Hessian inputs, the
recipe, and the producer. It also binds the plan and input-scale snapshots.
The producer can reuse verified shard digests with `--source-digest-cache`.
Both dense handoff phases refuse plans that select `embedding_gather`.

After the producer exits, run the exporter with `--device cpu`,
`--dense-cache PATH/manifest.json`, and a fresh serving output directory.
For a plan with experts, also supply `--cached-expert-units`. The exporter
checks that both bundles cover their planned units and verifies each
original wire before packing it. Each routed wire must carry the logical
projection tensor as its `branch.unit_id`, including the `.weight` suffix.
A format-only ID cannot identify a routed projection and the exporter
refuses it. The CPU phase runs encoder identity fixtures on CPU and adopts
the checkpoint wires without encoding checkpoint weights.
Both phases compare the planned tensor-to-shard map and config with the
sealed source. The exporter stages each shard it reads in a private file.
It checks the digest of the bytes it copies and compares the staged shapes
with the shapes it planned. Expert intake and the pack loop read the same
staged shard. The exporter releases each staged shard after use, so scratch
space must cover the shards in use and those read ahead by expert intake.
Whole cached export checks copied auxiliary file digests before it publishes
the serving config. Each cached run claims its output directories before it
writes. If you supply `--stock-twin`, use a distinct, fresh directory for
the twin. If packing fails, use the same handoff with fresh output
directories.

The GLM CPU campaign launcher (`tools/run_glm_cached_cpu_export.py`) is a
reuse-only wrapper around this same exporter. It requires digest-bound actual
assignment, PACT result, export plan, selected-manifest receipt, H reference,
priced scales and routed selection. It does not interpret or certify PACT:
campaign review must accept that result's scope before submission. Durable
progress is one `tessera.durable_progress.v1` JSON line per unit, printed by
`tessera._dev.durable_progress.emit` only after the unit's file and directory are
fsynced; no external progress helper is read. The command renderer only emits a
reviewable Flux jobspec (`prismaquant.reviewable_cpu_export_submission.v2`: stock
`slot/[core=8;memory=48]` shape, host, environment allowlist and command). It
cannot submit a job. Rendering requires `--walltime` with a positive explicit
unit and `--fleet-master-approved <approval reference>` for requests above
10 cores or above 24 GiB on dl380g10, including this 48 GiB row. The approval
reference is retained in the jobspec. The renderer keeps the plain shape until
SHAPE section 5 publishes the qualified export shape; rendering does not
establish topology compatibility or authorize submission.
The renderer derives its interpreter as
`/home/rob/venvs/pq-cpu312-tessera-<commit-prefix>/bin/python` from the clean
checkout commit and records its existence on the placement host as a precondition.
The launcher forbids encoding, retains all exporter gates, requires fresh output
and journals cumulative progress only after verified source digests or output
shards are durable. Its 8-CPU/48-GiB proposal is a geometric admission ceiling,
not a measured full-model peak or a serving qualification claim. Final output
belongs on mothership's local ZFS; staging SSD capacity is not output
space for this workflow.

Native operator runtime records may carry a versioned
`tessera.native_operator_source_bundle.v1` under their source identity. It
hashes both dense and routed harnesses and both resource-analysis and collector
sources from the actual producer tree. Dense and MoE records retain their own
schemas, execution declarations, collectives, and loaded library maps. This
bundle allows a downstream explicit common-runtime projection; it does not
assert that independent processes loaded equal compiler output or ran on the
same device. Those facts remain separately measured and compared.

The explicitly selected MoE owner also accepts a standalone operator context
with no ModelConfig only when the actual vLLM CompilationConfig declares both
CompilationMode.NONE and CUDAGraphMode.NONE. Model-backed serving retains its
explicit `enforce_eager=True` requirement. This enables the real native factory
without fabricating a model configuration, and does not admit compiled or
captured selected execution.

## Explicit GLM projection owners

The dense owner rule identifies the KDA six-member input, the MLA low-rank input, and the DSA key and head-weight pair.
The source config identifies KDA layers and standalone MLA queries.
The construction receipt supplies output partitions; the exporter does not derive them from weight shapes.
KDA roles four and five keep their full source rows on each tensor parallel rank.

The stock NoPE loader pads only kv_a_proj_with_mqa output rows.
The exporter preserves its source range and records the added zero rows separately.
BF16 passthrough keeps every original tensor and bias unchanged.
An explicit plan can select the router and vision Linear units without a default change.
The selected vision qkv target keeps the stock prefix.

## Explicit output head selection

The plan names the exact source weight of a `ParallelLMHead` from the construction receipt.
The exporter maps the full weight key to the offered runtime owner.
For a head, the exporter uses the offered class and prefix.
For a decoder Linear or MoE module, it also checks the receipt's selected targets.
For GLM and Qwen4, `lm_head.weight` maps to `language_model.lm_head.weight`.
The exporter writes `language_model.lm_head.wire_bytes` and uses the runtime owner in `config_groups`.
The manifest records the source name, shape, grid, rung, and container bytes.
MTP draft accounting uses the source precision size.

Export, part validation, and merge require explicit `tie_word_embeddings: false` and one shard for the selected source weight.
All three reject other source keys that map to the selected head's parameters.
This includes a source activation scale that maps to the same parameter as the T4 scale from the donor.
The exporter and partition validator also reject GLM MTP draft weights that share the selected head.
The partition validator uses `tensor` as the source key for each dense role and rejects a different `source_tensor`.
At validation and merge, the sealed plan must select the emitted grid and rung under the head's exact source key.
Part validation checks that every head selected by the sealed plan has its exact source key in the whole checkpoint.
Each part must emit exactly one role for each selected head that it owns.
The source key must map to the offered head's ".weight" parameter.
Part validation and merge use the compact runtime reader to check the head scheme against the written container.
They check the ordered roles, geometry, and byte counts against the manifest before creating the merge directory.
For a T4 head with a static input scale, both read `trellis_input_global_scale` from its indexed shard.
The tensor must have dtype `F32`, shape `[1]`, and a finite positive value equal to the numeric manifest `input_global_scale`.
Export, part validation, and merge divide each role's wire weight global by the static input scale in FP32.
The ratio must be finite and positive, as required by the static E2M1 loader.
The manifest must declare a dense head. If it omits `structure`, validation uses `dense`.
The head scheme must also match the sealed selection and manifest role for the grid, rung, family, and activation contract.
Routed expert roles can use `source_tensor` to name the packed source tensor.
The shared admission rule checks the source header against the config's vocabulary and hidden sizes.
It checks that the planned or parsed wire has the full source shape and no vocabulary padding.
It applies the reader's shape rules to the full hidden width and the rank-local rows at `fit_tp_size`.
The rule checks the dense recipe, requested lanes, and runtime qualification before encoding or creating the merge directory.
Admission requires a qualified dense cell for the head's family, rung, and activation contract.
If you set `--target-platform`, the cell must match that platform.
An `exact_image_only` cell qualifies a head only when `--partition-runtime-image` equals the cell's digest-pinned image reference.
`--allow-unserveable` cannot override these checks for a head.
Decoder `--layers` limits apply independently of the head selection.
An omitted head or a plan entry of `"BF16"` or `"PASSTHROUGH"` keeps the source weight.
A T16 stock twin writes the decoded BF16 weight under the source key.
The exporter refuses T8 and T4 stock twins for heads before encoding because IMG-N lacks stock quantization attestation.
Issue #2448 tests producer admission, export, part validation, and merge on CPU. Live Qwen4 head qualification on GB10 is pending.

## Direct weight consumers

The direct consumer byte rule belongs to tessera.metadata.
The DSA head tail uses its stock FP32 cache.
The MLA absorbed path uses one decoded BF16 matrix and the stock split helper.
Their decoded buffers increase resident prices; they do not become compressed BMM routes.
The exporter refuses compressed stock twins for constructors that suppress quantization.

The plugin installs a selective LinearBase constructor hook before model construction.
The hook supplies TesseraConfig only for an explicit target whose constructor has no quant_config.
Every unselected BF16 module keeps its stock method, prefix, bias, and dtype.
The KDA shard planner reads replicated_shard_ids from the actual layer.
It does not infer replication from a shape total.

The direct consumer contract separates the head operation from its unused dense output.
The indexer head uses FP32 inputs and weights without activation quantization.
The MLA split helper uses a BF16 matrix; the dense prefill path keeps its family contract.
The producer reads direct_consumer_activation_contract from tessera.metadata.
The producer decodes direct weights through tessera.projection.direct_consumer_weight.
T-16 direct weights use canonical FP32 value-scale products. The direct consumer selects its final cache dtype.

The projection diagnostic uses raw BF16 values and separate FP32 row scales for its FP64 dense reference.
Its exact indexer reference uses the canonical FP32 product, as the direct buffer does.
Only its explicit stock control casts a derived BF16 tensor.
The device screen checks the current BF16 decoder and exact native launch pair.
Its bitwise, finite-value, derived-bound and changed-input graph checks remain mandatory.

Qwen4 GDN packs Q, K, V, and Z into one Linear. The first three partitions share one checkpoint tensor.
GDN packs B before A. PLE packs key before value.
The shared expert uses the dense gate/up and down owners.

Contract v82 mints the first served `gfx1201` cells since v31 (#2422).
There are sixteen cells: four activation arms times two structures times two regimes.
The arms are `TESSERA_BF16_K1` (`bf16_unquantized`, q256 1024), `TESSERA_E4M3_K1` (`fp8_per_token_dynamic` and `e4m3_per_row_unfloored_t2`, q256 1024), and `TESSERA_E2M1_K2` (`e2m1_group16_ue4m3_static`, q256 896).
All cells require the measured ROCm image manifest, TP1, resident mode, eager execution and `graph_mode` none.
Cell launch agreement binds credit to observed `world_size` against platform-scoped `tensor_parallel.world_size_receipts`, leaving TP2+ unattested on TP1-only cells; `validate_census_observations` validates complete, consistent rank identities before granting body or draft credit.
The validator requires each scoped receipt and its cell to declare the same kernel build or both omit it.
Census plans validate the platform token and omit incompatible decoders and unbacked families; RDNA decoder matching admits one-term dense Triton fallbacks only under census (`include_experimental=True`) and excludes CUDA-only dense and routed launches (`TESSERA_E4M3_DECODE_ONCE=1` is refused on RDNA, including Triton fallback).
The census checks the launch against the checkpoint operator for each body and draft target, including rungs without cells.
Each cell names one RDNA register-direct pair. Eight rows in `contract._SCOPED_EXECUTION_RECEIPTS` bind the pairs to four eager LFM2.5-8B-A1B route censuses; `tests/test_gfx1201_v82_census.py` replays them.
The live `tessera.numerics_summary.v2` receipt (`e8f364884ec674c3138d7bf201b0dbc9110deeee058663ab6b5efd991a12fd9a`) records 32 passes across 16 cells.
The v2 verifier accepts the cell's full image reference or its exact manifest digest.
Its raw receipt (`113b6ae7aab29079d943bda5c15c11a901d7dbacb2b68d2734088b901a63c116`) records 60 passing cases.
The producer (`cdb5b4f7fd8ae5332727634047036088fbd0fe7fbf6e0d18d0d2eba21efc2395`) measured serving source `edaf3523ed4928faa771d73f9a58f7154c7ee594c55528ca186733fcc089ff13`.
The native C++ planner reports each dense, gate/up and down launch. Measured `k_split` values are 1, 2, 4, 8 and 16.
Routed `superblock_width` values are 8, 16, 32 and 64. The qualification report below lists them by operator and projection.
The independent CPU E2M1 quantizer matched all six input checks and all three fused checks byte for byte.
All three routed down-projection sums passed the propagated end-to-end FP64 interval check.
Every cell grades `route_only`. The retained KL measurements used `qualify_gfx1201_arm.py` from the run directory and a BF16 teacher on the same image. The repository scorer added for #2426 did not produce those receipts.
The `gfx1201` activation-quantizer attestation is now the in-image receipt, which is bit-identical to the bare-metal one on every vector. It covers `e4m3_per_row_unfloored_t2` only; the other two quantized operators have no ROCm attestation, which the validator does not require.
No `full_replay` cell is minted: the route census does not attest HIP-graph replay.
Receipts and served latency are in [gfx1201 served cells on LFM2.5-8B-A1B](measurements/2026-12-04-gfx1201-lfm25-v82-qualification.md).

Contract v80 records Qwen4 text-only construction at TP1 on GB10.
Stock QSA merges the indexer into QKV (`vllm/models/qwen4_exp/nvidia/qsa.py:919-932`). E4M3 QKV with a BF16 indexer keeps separate owners in all ten indexed-attention layers.
For receipts with explicit targets, the dense and routed construction checks require the exact runtime name.
All forty routed stacks use 256 experts. The packed source stores gate before up along the output axis.
PLE replicates its key/value projection at layer 1.
The v80 construction census loaded no weights and executed no forward pass.

Contract v81 qualifies the Qwen4-35B-A3B text body at TP1 on GB10.
The qualification uses the exact image in the [census scope](measurements/census/qwen4-35b-a3b-v81/scope.json).
It covers resident weights, eager execution, expert parallelism off, and graph mode `none`.
Seven censuses loaded the checkpoints and observed 191 dense owners and 40 routed stacks in both prefill and decode.
The cells record the measured activation contracts, launch pairs, and run tables with evidence grade `route_only`.

Contract v83 widens the Qwen4-35B-A3B TP1 GB10 cells across their measured multi-rung ladders on the same exact image, flips `fused_module.mixed_rung_receipt` to `true`, records live quantized untied `ParallelLMHead` serves (`M1` decode and `M4` batch with zero post-forward CUDA residency drift) across all three payload families, and promotes the eight `gfx1201` `batch` cells to `kl_full_vocab` (#2426 Part 2).
Three multi-rung container censuses in [v83 census scope](measurements/census/qwen4-35b-a3b-v83/scope.json) observed verdict `served`, zero fallbacks, and zero lane refusals in both prefill and decode: `TESSERA_BF16_K1` (`bf16_unquantized`) dense across all 27 run tables `[1]..[14]` (`q256` 256..3584, 1.0–14.0 bpp) and routed MoE across all 15 routed run tables `[1]..[8]` (`q256` 256..2048, 1.0–8.0 bpp); `TESSERA_E4M3_K1` (`e4m3_per_row_unfloored_t2`) dense across all 15 run tables `[1]..[8]` plus `q256` 1088 (`q256` 256..2048, 1.0–8.0 bpp) and routed MoE across the four measured single-rate integer fragment tables `[[2], [3], [4], [5]]` (`q256` 512, 768, 1024, 1280); and `TESSERA_E2M1_K2` (`e2m1_group16_ue4m3_dynamic_t2`) dense and routed MoE across all 15 run tables `[1]..[8]` (`q256` 128..1024, 0.5–4.0 bpp).
Each of the three censuses also served live mixed-rung fused dense modules (`layers.0.mlp.shared_expert.gate_up_proj` and `layers.3.self_attn.qkv_proj` in per-role `q256` list form) and mixed-rung `w13 != w2` routed MoE stacks on their native decoders in both prefill and decode.
Four repository-scorer FP64 full-vocabulary served-KL receipts on `gfx1201` LFM2.5-8B-A1B ([v83 #2426 Part 2 summary](measurements/served_kl/gfx1201-lfm25-2426-part2/SUMMARY.md)) promote all eight `gfx1201` `batch` cells from `route_only` to `kl_full_vocab`, while the eight `gfx1201` `decode` cells remain `route_only`.
`tests/test_qwen4_v83_replay.py` replays the multi-rung ladders, mixed-rung fused dispatches, live `ParallelLMHead` serves, and `#2426` Part 2 full-vocabulary KL receipts against `runtime_contract.json`.

The serving image initializes the standard CUDA GDN attention output with `torch.zeros` before the core call (#2503).
The output buffer starts at zero for warmup and padding rows.
The core writes the active rows before the output projection.
The image records the GDN attention change and the name mapper change in separate diffs under `/opt/tessera`.

The constructor census records stock and selected views separately.
The census accepts a checkpoint's quantization configuration through `--selection-json`.
Its standalone receipt records live dense and routed targets.
The census lists calls on removed modules separately.
Only actual get_quant_method calls establish an offered selected route.
The receipt records the trust setting, language scope, and available runtime revisions.
A meta census proves construction, not a loaded forward or CUDA graph execution.
The current CPU sparse backend cannot construct the full GLM model.
That refusal does not qualify a GPU route or permit a substitute backend.
The census records input width variants separately from reachability disagreements.
An output projection can have different input widths on KDA and MLA layers without a routing disagreement.
The TP2 smoke accepts a Torch rendezvous URL for native gang members on distinct GPU hosts.
Runtime identities remain observations. Only mode and artifact input mismatches stop the peer arithmetic check.
The active construction entry names one selected receipt for each architecture. Historical receipts remain unchanged.
The current GLM entry derives from actual T-8/T-16 constructor calls on the current image.
The topology specifies two nodes with one rank and one CUDA device per node.

Defaults, serving pins, kernels, and the T-16 decode-once interface remain unchanged.

The initial gate quarantine also excludes the single no-vLLM benchmark import probe whose newly added bare piece-major helper import fails under file-spec loading. Its open P2 owner tracks the import-context repair outside the gate footprint; other cohort isolation tests stay active.

Native suite target admission compares all bounded target pairs. A sibling
whose name sorts between a directory and its child cannot hide an overlapping
selection. Parent regression evidence is in the 2026-11-08 Flux migration record.

The native suite container entrypoint wires the Flux transport and runtime
observer into the container lifecycle. The container implementation receives
its source/admission transport, receipt writer, runtime observer and job-ID
normalizer explicitly. It imports neither the transport nor runtime observer;
collection still validates the same source, allocation, container and cleanup
bindings.

## Apple Silicon Metal planes (unattested, tessera#2567)

`metal_planes` and `metal_reference` prepare and check the window wire's planes for a Metal kernel.
They run on any host with torch and NumPy. Nothing executes on a GPU, and `runtime_contract.json` makes no claim about Metal.
No module under `src/tessera/` imports either one, and neither imports `mlx`, `triton`, `vllm` or `routed_fused`.
Preparing planes loads none of `mlx`, `triton`, `vllm`, `tessera.kernel_wire` or `tessera.routed_fused`; `tests/test_metal_planes.py` blocks each and checks `sys.modules`.

The planes are the bytes of the CPU preparers, not a new quantization.
`prepare_metal_unit`, `prepare_metal_fused`, `prepare_metal_routed` and `prepare_metal_tied_vocab` read the wire with `parse_compact_wire` / `parse_compact_expert`.
They prepare it with `prepare_window_compact` or `prepare_window_lut_compact` on `device="cpu"`.
`MetalPlanes.words` is `Repacked.words` byte for byte. The scales, the permutation, the run table and the incoming window state are those preparers' fields.
A wire is served only if its `(grid, body, span, plane, window_bits)` is in a `tessera_wire` format of the serving contract (`served_metal_formats`), and its post-decode transforms are refused by `lane_planes.require_no_post_decode_transforms`.
The default rate bound is the contract's `max_rate` for the family; a routed stack uses `WINDOW_GEMM_RATE_MAX`.
`validate_metal_planes` also ties `code_arity` and `run_tables` to the family's contract entry, and `validate_metal_routed_stack` enforces `WINDOW_GEMM_RATE_MAX`.

Each distinct decode table is held once, in `MetalTableBank`, under `unit_codec.served_table_sha256`.
The row is `served_table_row` unchanged: `uint8` for E2M1x2 and E4M3, `int16` bf16 bits for BF16. It is read-only and 16-byte aligned.
A routed stack holds its tables by `table_plan.routed_table_plan`, as the CUDA lane does (tessera#2560).
Its experts' words are one allocation per projection, each expert on a 16-byte boundary (`word_offsets`).
A tied vocabulary is one `MetalPlanes` for both `gather_rows` and `lm_head`.
`validate_metal_planes` and `validate_metal_routed_stack` refuse, by field, a wrong dtype, rank, contiguity, alignment, extent, permutation, run table, incoming state, table key, table shape or scale-plane form (`channel` vs `lut16`).
`validate_metal_routed_stack` also refuses a stack whose gate, up and down differ in family, matching the CUDA lane's `routed_fused.fused_routed_window_supported` (`FUSED_MODULE_FIELDS` makes family a module fact).
`MetalFusedUnit` refuses duplicate role names or roles that differ in family or `cols`, which `FUSED_MODULE_FIELDS` also makes shared. Each role keeps its own rows and rung.
`metal_resident_bytes` counts each distinct byte of storage once; it is a count of what the arrays hold, not the exporter's price.

`metal_reference` is the oracle for a kernel. It shares no arithmetic with `decode`, `compact_prep` or the repack.
`decode_metal_weights` replays each column's window from the stream, and `gather_metal_rows` computes only the requested rows from the last `ceil(L / R)` codes, as a `gather_rows` kernel will.
Both equal `decode.reconstruct_unit` bit for bit (`tests/test_metal_reference.py`), `-0.0` included, over the three served families, mixed rates, row and column cuts with a non-zero incoming state, and more than one tile.
`tests/test_metal_widened.py` adds every BF16 rate above `WINDOW_GEMM_RATE_MAX` (9 to 14), in uneven Bresenham pairs that cross a tile boundary, fused modules with a rung per role, and routed stacks whose `w13` and `w2`, gate and up, or expert strata take different rungs. In each case one bank row serves every rung of a family.
`dense_a16_reference`, `routed_swiglu_a16_reference` and `higham_gemv_bound` give the `W_tessera A16` product in float64 and its error bound.
Planes and oracle are screens of the weight values. They say nothing about served KL or about Metal execution.

`metal_pull.pull` links one Hugging Face revision, pinned to its 40-hex commit SHA, into a directory of symlinks to the shared blob cache. It selects no tier: a custom budget is prismaquant's `CheckpointCatalog.select` (prismaquant#5869).
It refuses, before any link, a fetched path that is not a regular file, a file whose size differs from the revision's listing, an index shard that the revision does not hold or that is not a local filename, and a non-empty output directory holding a different pull.
The manifest's `optional_heads` declares the heads. A requested head that is absent is refused. Any declared head that was not requested is skipped by the caller's `head_of(tensor)` rule, shard by shard on an indexed revision, so requested heads and mixed shards are kept; without an index and `head_of`, the pull is refused. The linked index and manifest remain unchanged and still name any skipped shards, so readers take `skipped_files` from the pull receipt.
It imports no `torch`, `numpy`, `mlx` or `huggingface_hub`; only the CLI `main` imports `huggingface_hub`, and the receipt records the requested ref and its SHA.

`metal_models` is the pure load plan for a Tessera checkpoint on Apple Silicon. It imports no `mlx`, `torch` or `numpy`, and it never reads the family name or `q256`.
`plan_load(manifest, weight_map, translate, ple)` reads `tessera_serving_manifest.json` as the exporters write it: a module with no `structure` (or `"dense"`) is a dense container at `<module>.wire_bytes`, `routed_moe` lists each expert's `wire` keys, and `tied_vocab` is the one vocabulary wire.
`translate` and `ple` are the model's own name rules (`mlx-lm`'s `sanitize`), so the plan has one home for them.
Roles that share a source tensor become one `DenseSwap`, in row-offset order, and must tile contiguously from row 0 with `rows > 0` and `padding_rows == 0` (Qwen4's `in_proj_qkv.0/.1/.2` rejoin into one 8192-row linear).
Every other tensor is a passthrough for `sanitize`, a dropped key (vision, MTP; a shard holding only dropped keys is never opened), or one of the n-gram shards, which must be `0..S-1` with no gap or repeat.
The activation scales that `wire_input_scale_key` names are listed as `ignored_scales`: A16 does not read them.
A non-mapping `modules`, a non-local shard filename (`_leaf`), a wire tensor the manifest does not declare (even under a dropped prefix), a declared wire or routed `<parent>.gate.weight` router the weight map lacks, a wire claimed twice, an expert set that is not `gate_proj`/`up_proj`/`down_proj` for each of `0..E-1`, non-contiguous or padded dense roles, and two swaps of one module are refused by name.
`check_coverage` runs before `load_weights(strict=True)`: the swapped model's parameters must equal the sanitized passthrough by key and shape, and each dense swap's rows must equal the replaced linear's `out_features`.

`metal_ngram` serves Qwen4's n-gram (PLE) table from the checkpoint's own bytes: one read-only `mmap` per file and one `uint16` view per shard, each addressed by its own header byte range, so a mixed file is read the same way as a pure one.
It is 0 B GPU-resident. `checkpoint_files.tensor_header` is the one safetensors header reader; `table_from_checkpoint` takes `expected_dim` from its caller and refuses by tensor name a non-local shard filename, a missing tensor, a dtype other than BF16, a shape other than `[r, expected_dim]`, unequal shards or bytes outside the file, and `gather` refuses a row outside `0..rows-1` before it reads.
Both modules are leaves; `metal_serve` (not yet written) will bind them to `mlx`.
