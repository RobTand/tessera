"""The same-run noncandidate timing observation of one timing pass (tessera#399).

A timing pass (``capture_full_engine_resources --observation-mode timings``)
runs the canonical two-step workload -- a cold 512-token prefill and a
one-token decode -- once per sample under two arms: ``control`` (the stock
engine, profiled) and ``partition`` (the same engine with every canonical
native apply bracketed by CUDA events on the main stream). The recorder
(``full_engine_timings``) already derives, per partition-arm step, the whole
step's elapsed time between a start event and a join of the main stream's end
event with the stock output copy event, every unit's elapsed time, and the
fixed gaps between consecutive units; its profile analysis proves from the
Kineto trace that every GPU launch of the step lies in that step, on the main
or the copy stream, and that the units' launches are on the main stream.

This module reads every arm of one pass and derives the observation the
resource report carries as ``timing_captures``: the partition's terms per
phase (fixed gap sum, per-unit elapsed, whole step), sample by sample and
never aggregated, and the qualification each term rests on -- stream
coverage, identical tokens across the arms, one worker, the canonical step
shape, equal GPU-operation counts between the arms of a sample (collection
health), a device-exclusivity witness from the worker's NVML census and the
launcher's host samples, and the disclosed observer overhead (partition
minus control whole-step time, never subtracted). ``partition.established``
is true only when every check passed; a witness that could not be taken is
a failed check, not a pass.
"""
import argparse
import hashlib
import json
from pathlib import Path

if __name__ == "__main__" and not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.full_engine_timing_witness import (
    _check, _parse_vitals, count_gpu_operations, host_exclusivity, worker_exclusivity,
)

OBSERVATION_SCHEMA = "tessera.full_engine_timing_observation.v1"
RUN_SCHEMA = "tessera.stock_engine_raw_timing_run.v1"
ARM_CAPTURE_SCHEMA = "tessera.full_engine_timing_capture.v1"
PARTITION_STATUS = "observed_same_run_partition"
PHASES = ("prefill", "decode")

#: The run-identity digests the resource report binds this observation to.
RUN_IDENTITY_DIGESTS = ("configuration_sha256", "model_sha256", "runtime_manifest_sha256",
                        "workload_sha256", "assignment_sha256", "canonical_units_sha256")


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_timing_observation(capture_dir, *, launch_dir=None):
    """Derive the observation from one timing pass's capture directory."""
    capture_dir = Path(capture_dir)
    plan = json.loads((capture_dir / "observer-plan.json").read_text())
    if plan.get("world_size", plan.get("identity", {}).get("world_size")) == 2:
        from experiments.full_engine_timing_world import build_tp2_timing_observation
        return build_tp2_timing_observation(capture_dir, launch_dir=launch_dir)
    run = json.loads((capture_dir / "run.json").read_text())
    if run.get("schema") != RUN_SCHEMA:
        raise ValueError("unsupported timing run schema: " + str(run.get("schema")))
    arms = []
    for entry in run["arms"]:
        # ``armed`` and ``workers`` are collective_rpc results: one entry per
        # worker, and this observation covers exactly one worker.
        if len(entry["workers"]) != 1 or len(entry["armed"]) != 1:
            raise ValueError("a timing arm reports exactly one worker")
        entry = dict(entry, armed=entry["armed"][0])
        directory = Path(entry["workers"][0]["directory"])
        if not directory.is_absolute() or not directory.exists():
            directory = capture_dir / directory.relative_to(directory.parents[1]) if len(directory.parents) > 1 else capture_dir / directory.name
        capture = json.loads((directory / "capture.json").read_text())
        if capture.get("schema") != ARM_CAPTURE_SCHEMA or capture["arm"] != entry["arm"]:
            raise ValueError(f"arm capture at {directory} is not the {entry['arm']} arm it is listed as")
        partition = json.loads((directory / "partition.json").read_text())
        profile = json.loads((directory / "profile.json").read_text())
        arms.append({"arm": entry["arm"], "sample": entry["sample"], "directory": str(directory),
                     "tokens": entry["tokens"], "armed": entry["armed"],
                     "capture": capture, "partition": partition,
                     "capture_sha256": _digest(directory / "capture.json"),
                     "gpu_operations": count_gpu_operations(profile, capture)})
    samples = sorted({arm["sample"] for arm in arms})
    by_key = {(arm["arm"], arm["sample"]): arm for arm in arms}
    checks = {}

    # One worker process across every arm.
    pids = {arm["armed"]["pid"] for arm in arms}
    checks["single_worker"] = _check(len(pids) == 1, pids=sorted(pids))

    # Identical generated tokens: warmup and every arm.
    tokens = {tuple(arm["tokens"]) for arm in arms} | {tuple(run["warmup_tokens"])}
    checks["identical_tokens"] = _check(len(tokens) == 1, tokens=run["warmup_tokens"])

    # Both arms present for every sample, in the planned count.
    complete = all((name, sample) in by_key for sample in samples for name in ("control", "partition"))
    checks["arms_complete"] = _check(complete and len(samples) == plan["timing_samples"],
                                     samples=samples, planned=plan["timing_samples"])

    # The canonical step shape on every arm: prefill(512) then decode(1).
    shapes_ok = all([(step["phase"], step["scheduled_tokens"]) for step in arm["capture"]["steps"]]
                    == [("prefill", 512), ("decode", 1)] for arm in arms)
    checks["step_shape"] = _check(shapes_ok)

    # Stream coverage and recomposition: the recorder's own analysis of every
    # partition arm, and every GPU operation of every step on a joined stream.
    partition_arms = [arm for arm in arms if arm["arm"] == "partition"]
    statuses = {arm["partition"]["status"] for arm in partition_arms}
    issues = [issue for arm in partition_arms for issue in arm["partition"]["issues"]]
    checks["stream_coverage"] = _check(bool(partition_arms) and statuses == {PARTITION_STATUS} and not issues,
                                       statuses=sorted(statuses), issues=issues)

    # Collection health: the two arms of a sample saw the same number of GPU
    # operations in each step, and none outside the steps.
    counts_ok, count_detail = True, {}
    for sample in samples:
        control, partition = by_key.get(("control", sample)), by_key.get(("partition", sample))
        if control is None or partition is None:
            counts_ok = False
            continue
        row = {"control": control["gpu_operations"], "partition": partition["gpu_operations"]}
        count_detail[str(sample)] = row
        if (row["control"]["by_step"] != row["partition"]["by_step"]
                or row["control"]["outside_steps"] or row["partition"]["outside_steps"]):
            counts_ok = False
    checks["gpu_operation_counts_agree"] = _check(counts_ok, by_sample=count_detail)

    # Device exclusivity: the worker's NVML census and the host's samples.
    spans = [(arm["capture"]["observer_span"]["started_unix_ns"] / 1e9,
              arm["capture"]["observer_span"]["finished_unix_ns"] / 1e9) for arm in arms]
    host = host_exclusivity(_parse_vitals(None if launch_dir is None else Path(launch_dir) / "host-vitals.log"), spans)
    worker = worker_exclusivity(arms)
    checks["device_exclusivity"] = _check(host["passed"] and worker["passed"], host=host, worker=worker)

    # Observer overhead, disclosed per sample and phase, never subtracted.
    overhead = {}
    for sample in samples:
        control, partition = by_key.get(("control", sample)), by_key.get(("partition", sample))
        if control is None or partition is None:
            continue
        for c_step, p_step in zip(control["capture"]["steps"], partition["capture"]["steps"]):
            overhead.setdefault(p_step["phase"], []).append(
                {"sample": sample, "control_whole_step_ms": c_step["whole_step_ms"],
                 "partition_whole_step_ms": p_step["whole_step_ms"],
                 "difference_ms": p_step["whole_step_ms"] - c_step["whole_step_ms"]})

    established = all(check["passed"] for check in checks.values())
    terms = None
    if established:
        terms = {}
        for phase in PHASES:
            rows = [(arm["sample"], step) for arm in partition_arms for step in arm["capture"]["steps"]
                    if step["phase"] == phase]
            rows.sort()
            units = {}
            for _sample, step in rows:
                for unit in step["units"]:
                    units.setdefault(unit["unit_id"], []).append(unit["elapsed_ms"])
            terms[phase] = {
                "samples": [sample for sample, _step in rows],
                "whole_step_ms": [step["whole_step_ms"] for _s, step in rows],
                "fixed_gap_sum_ms": [sum(step["fixed_gaps_ms"]) for _s, step in rows],
                "fixed_gaps_ms": [step["fixed_gaps_ms"] for _s, step in rows],
                "candidate_ms": units,
                "control_whole_step_ms": [row["control_whole_step_ms"] for row in overhead.get(phase, [])],
                "unit_order": [unit["unit_id"] for unit in rows[0][1]["units"]] if rows else [],
            }
    failed = [name for name, check in checks.items() if not check["passed"]]
    return {
        "schema": OBSERVATION_SCHEMA,
        "run_identity": {name: plan["identity"].get(name) for name in RUN_IDENTITY_DIGESTS},
        "rank": None, "world_size": None,
        "plan_sha256": run["plan_sha256"],
        "process_id": next(iter(pids)) if len(pids) == 1 else None,
        "timing_samples": plan["timing_samples"],
        "canonical_unit_ids": partition_arms[0]["capture"]["canonical_unit_ids"] if partition_arms else None,
        "arms": [{key: arm[key] for key in ("arm", "sample", "directory", "capture_sha256", "gpu_operations")}
                 | {"partition_status": arm["partition"]["status"],
                    "steps": [{key: step[key] for key in ("step_id", "phase", "scheduled_tokens", "whole_step_ms",
                                                          "main_stream_id", "copy_stream_id")}
                              | {"fixed_gap_sum_ms": sum(step["fixed_gaps_ms"]),
                                 "units": {unit["unit_id"]: unit["elapsed_ms"] for unit in step["units"]}}
                              for step in arm["capture"]["steps"]]}
                 for arm in arms],
        "qualification": checks,
        "observer_overhead": overhead,
        "partition": {
            "established": established,
            "reason": None if established else "failed qualification: " + ", ".join(failed),
            "terms": terms,
            "scope": ("same-run noncandidate partition of the canonical two-step workload: per phase, "
                      "fixed_gap_sum_ms is the CUDA-event time on the main stream outside every native "
                      "apply (before the first, between consecutive ones, after the last up to the join "
                      "of the main end event with the stock output copy event) and candidate_ms the "
                      "per-unit apply elapsed; whole_step_ms recomposes as their sum within binary32 "
                      "rounding; samples are listed, never aggregated; observer overhead is disclosed, "
                      "not subtracted"),
        },
        "scope": ("derived from every arm of one timing pass under the qualification above; "
                  "established only when every check passed, and a witness that could not be taken "
                  "is a failed check"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", type=Path, required=True, help="the timing pass's capture directory")
    parser.add_argument("--launch-dir", type=Path, help="the launcher output directory holding host-vitals.log")
    parser.add_argument("--output", type=Path, required=True, help="where to write timing-observation.json")
    args = parser.parse_args()
    observation = build_timing_observation(args.capture_dir, launch_dir=args.launch_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(observation, sort_keys=True, indent=1) + "\n")
    print(json.dumps({"artifact": str(args.output), "sha256": _digest(args.output),
                      "established": observation["partition"]["established"],
                      "reason": observation["partition"]["reason"],
                      "qualification": {name: check["passed"] for name, check in observation["qualification"].items()}},
                     indent=1), flush=True)
    return 0 if observation["partition"]["established"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
