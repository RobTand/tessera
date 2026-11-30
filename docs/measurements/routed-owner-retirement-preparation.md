# Routed-owner retirement: preparation receipt for #869

## Scope and prior evidence

PR #927 (`52d6c44a`) completed owner retirement. This experiment does not change
retirement or the required native route. It does not add a compact fallback.
This receipt contains no measured CUDA savings.

- [Retirement CPU controls](native-routed-owner-retirement-20261002.md) record
  the ownership and storage checks. Use these checks as controls, not as
  allocator evidence. That receipt lists the remaining GPU evidence gaps.
- [Rank-local intake](glm-rank-local-intake-20260908.md) supplies a precedent
  for two-rank lifecycle counters, native-use checks and Netdata joins. Its
  comparison removes padded wire banks. It does not isolate owner retirement.
- [A8SE intake diagnosis](2026-10-02-routed-gate-diagnosis.md) identifies an
  authenticated 864-member wire population. Reuse its approved readset if the
  owner confirms the selected layer and member hashes. Match the cached-inner
  digests to the harness member inputs. Do not use outer-frame digests for
  those inputs. The proxy routes are not independent phase references.
- [A8SE L10 timing](2026-10-02-piece-major-pb-timing.md) records a layout
  comparison for TP2 rank 0. It does not supply two-rank retirement counters.
- `experiments/configs/glm53_routed_owner_tp2_20260917.json` supplies a TP2
  factory context. The configuration alone does not identify a matched pair.

## Matched pair for authorized collection

Select one complete real A8SE L10 owner. Use the same original member bytes
and rank-local geometry in both arms. Freeze one independent panel per rank
before collection. Use the same panel for that rank in both arms. Retain its
wire and capture digests, its prefill and decode tensors, and its QDQ and
output references. Use the harness checks for actual native route, output,
QDQ and the final TP2 collective. Keep the runtime image, source, binaries and
rank-to-device assignment equal between arms. Freeze the panels for the
current harness source. Older receipts bind a different harness digest.
The exact admitted artifacts and panels are not available in the CPU box.

Use `experiments/bench_native_moe_operator.py` in fresh TP2 processes for both
arms. Give each launch a distinct `--owner-retirement-run` value. Use that
value on both ranks. Set `--owner-retirement-arm retained` for the control.
Set `--owner-retirement-arm retired` for the treatment. Both arms call the
same native constructor. Both arms execute the selected owner. Only the
control keeps one tensor alias per preparation-only allocation. No arm keeps
the original bundles to execute them. The control models retained storage,
not the historical serving executable.

Keep the same CUDA allocator backend and allocator environment in both arms.
Leave `PYTORCH_ALLOC_CONF`, `PYTORCH_CUDA_ALLOC_CONF` and
`PYTORCH_NO_CUDA_MEMORY_CACHING` unset for the proposed pair. Do not empty the
CUDA cache, change its policy or reuse a rank process between arms. Keep the
input transport, warmup and iteration counts, resource collector settings,
and host limits equal. Use the same idle-start criteria on both Sparks.

| Point | Boundary on each rank |
| --- | --- |
| `before_load` | Runtime context ready. Request tensors not yet loaded. |
| `pre_selection` | Immediately before `native_owner()`. The route has composed the adapter. The preparation bundles still hold their compact planes. |
| `after_selection` | Production finalization has returned. The harness has dropped its temporary wire list. Native warmup has not started. |
| `after_verification` | Warmup and source verification are complete. The harness has dropped proof tensors and member inputs. The priced apply and profiler have not started. |

The sidecar synchronizes the local CUDA device before each sample. It records
allocated bytes, reserved bytes, real time, RSS and peak RSS. A null RSS value
means the process did not report it. The sidecar counts each declared
backing allocation once at selection. The preparation count includes the
already-composed adapter. The selected count includes its retained tables.
These counts do not measure the CUDA allocator. Neither `resident_bytes()`,
peak apply workspace nor a count of source-derived planes measures savings.
Report allocated and reserved differences separately for each rank and point.
Inspect the pre-treatment points for drift before interpreting the differences.
In particular, unchanged reserved bytes do not contradict lower allocation.

The selection wrapper drops its temporary tensor maps before the post-selection
sample. It writes only scalar counts and identities. The existing verification
path retains phase inputs and references in both arms. It releases source and
render tensors before the final sample. Keep debugger, logging and verification
closures from capturing tensor objects or the preparation bundles. Do not take
a tensor-retaining profile in the comparison processes. Use the existing
`--resource-library` collector for apply observations with identical settings
in both measured arms. Run `--profile` only as a separate replay of each arm
if matching profile evidence is not already available. Join its phase trace
hashes through the profile receipt. Do not substitute replay counters for
unprofiled lifecycle counters.

## Evidence join and custody

Retain each `*.owner-retirement.json` with the harness publication, receipt and
any memory trace. Record the sidecar hash in the retained run record.
Match `receipt_sha256` to the published harness receipt.
Retain both rank records for each arm. Join both Spark telemetry streams on
launch ID, hostname, rank and GPU UUID. Use PID, process ID and the sample
`unix_ns` values to locate the correct process and time window. Verify clock
alignment and retain raw telemetry hashes and window boundaries. The setup hash
covers the `shared_source` flag and allocator settings. Use the hash to match a
replay to its unprofiled arm. Check the transport for each phase separately. Check profile and telemetry
coverage separately. `compare()` checks a same-rank allocator pair. It does
not certify both-Spark coverage, process isolation or a profile replay.

Handoff to the current lead: ask the #1143/#1359 owners for the matched-byte
records referenced by #1411. Ask the #1142/#1205 owners for the source-bound
R1152 records referenced by #1410. The local issue snapshot has titles, not
proof of #869 acceptance. The local measurement records above do not contain
an authenticated retained/retired pair with these lifecycle points. The
[local #690 gate note](2026-10-09-690-gpu-gate.md) records a closed gate,
not a run result. The outside claims remain unverified. Reuse matching receipts and collect only
gaps after lead approval. Do not start a duplicate campaign.

Route all agent tests and GPU work through PrismaBuild. Use bounded
workstealing workers, one native thread, duration reporting and `TMPDIR`
scratch. Do not submit a nested PrismaBuild job, use a private interpreter,
install packages or read historical Git inside checks. The current lead owns
assignment, review and admission. Historical serving exemptions and retired
dispatch workflows give no authority to run.

## CPU preparation check

`tests/test_routed_owner_observation.py::test_rank_record_at_each_lifecycle_boundary[0]`
and `test_rank_record_at_each_lifecycle_boundary[1]` check the published rank records:

- At each of the four points, check synchronization before both allocator reads. Match both byte counts to that rank and point.
- Check 11 preparation bytes and 7 selected bytes. The selected view charges its full backing allocation.
- Match RSS, peak RSS and time to each sample. Match the memory trace and both phase profile hashes to their sources.
- Match the run, host, process, PID, TP rank and GPU UUID. Check the operator, runtime, panel and receipt identities.

`tests/test_routed_owner_observation.py::test_failed_selection_preserves_preparation_bytes`
calls `native_owner()` through `Observation.selection`. The third descriptor raises
`RuntimeError` in the retained arm or `GrammarError` in the retired arm.
Each case checks the original bundles and their tensor names, objects and values,
including the gate codes.

The admitted CPU box ran the three control files and the new fixture file.
Pytest reported 71 passes and eight fixture failures in 67.18 seconds.
Seven cases lacked the observation module. The failure injection missed the
constructed projection in the eighth case. The run had no skips.
After the fixture correction and sidecar implementation, the same four files
passed: 79 tests in 67.76 seconds, with no skips or collection gaps. The run
used two workstealing workers, one native thread, duration reporting and
`TMPDIR` scratch. It included the routed pricing assertions.
A repeat run passed 79 tests in 68.16 seconds. It had no skips or collection gaps.
Before the fixture revision, all 80 tests passed in 80.63 seconds under the same constraints.
The CPU check on `faafa81d` passed all 81 cases in the four files: 11 ownership,
10 resident protocol, 50 pricing and 10 observation cases. That revision tested
selection failure without the observation wrapper.
PyTorch 2.11.0+cpu reported no CUDA device. These runs supply CPU evidence only.
