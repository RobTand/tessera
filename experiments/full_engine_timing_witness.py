"""GPU operation counts and exclusivity checks for engine timing captures."""
import bisect
from datetime import datetime, timezone
from pathlib import Path


def _check(passed, **detail):
    return {"passed": passed is True, **detail}


def count_gpu_operations(profile, capture):
    """Per step, the GPU operations the trace attributes to that step's range.

    The same launch join the recorder's analysis uses, restricted to counting:
    a GPU operation is in a step when its unique runtime/driver launch lies
    inside that step's CPU range on the same thread. It is computed for both
    arms so their counts can be compared; the control arm has no unit ranges
    and no partition analysis of its own.
    """
    ranges = {name: [] for name, row in capture["ranges"].items() if row["kind"] == "step"}
    launches, gpu = {}, []
    for event in profile["traceEvents"]:
        if (event.get("ph") == "X" and event.get("cat") == "user_annotation"
                and event.get("name") in ranges):
            ranges[event["name"]].append(event)
        category = event.get("cat", "")
        if category in {"cuda_runtime", "cuda_driver"} and "correlation" in event.get("args", {}):
            launches.setdefault(event["args"]["correlation"], []).append(event)
        if category in {"kernel", "gpu_memcpy", "gpu_memset"}:
            gpu.append(event)
    counts = {capture["ranges"][name]["step_id"]: 0 for name in ranges}
    unattributed = 0
    for operation in gpu:
        paired = launches.get(operation.get("args", {}).get("correlation"), [])
        if len(paired) != 1:
            unattributed += 1
            continue
        launch = paired[0]
        matched = [capture["ranges"][name]["step_id"] for name, rows in ranges.items()
                   if len(rows) == 1 and launch.get("pid") == rows[0].get("pid")
                   and launch.get("tid") == rows[0].get("tid")
                   and rows[0]["ts"] <= launch["ts"] <= launch["ts"] + launch["dur"] <= rows[0]["ts"] + rows[0]["dur"]]
        if len(matched) == 1:
            counts[matched[0]] += 1
        else:
            unattributed += 1
    return {"by_step": counts, "outside_steps": unattributed, "total": len(gpu)}


def _parse_vitals(path):
    """``[(unix_seconds, compute_apps or None)]`` from the launcher's host-vitals log."""
    samples = []
    if path is None or not Path(path).exists():
        return samples
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            stamp = datetime.strptime(parts[0], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
        apps = None
        for item in parts[1:]:
            if item.startswith("compute_apps="):
                value = item[len("compute_apps="):]
                apps = [] if value == "" else value.split(";")
        samples.append((stamp, apps))
    return samples


def host_exclusivity(samples, spans, cadence_s=5.0):
    """The host-sampled device-exclusivity witness over the arms' spans.

    A sample is inside a span when its second-resolution stamp falls within
    the span widened by one cadence on each side, so the samples around a
    short arm are read rather than none. The witness passes only when every
    such sample lists exactly one compute process and it is the same process
    throughout. A log without the ``compute_apps`` field cannot witness.
    """
    stamps = [stamp for stamp, _apps in samples]
    inside, pids = [], set()
    for begin, end in spans:
        lo = bisect.bisect_left(stamps, begin - cadence_s)
        hi = bisect.bisect_right(stamps, end + cadence_s)
        inside.extend(samples[lo:hi])
    if not samples or any(apps is None for _stamp, apps in samples):
        return _check(False, reason="host-vitals log carries no compute_apps field", samples=len(inside))
    if not inside:
        return _check(False, reason="no host sample falls within one cadence of any arm span", samples=0)
    counts = sorted({len(apps) for _stamp, apps in inside})
    for _stamp, apps in inside:
        pids.update(apps)
    return _check(counts == [1] and len(pids) == 1, samples=len(inside), compute_app_counts=counts,
                  compute_apps=sorted(pids), cadence_s=cadence_s,
                  scope=("host nvidia-smi compute-process census at the launcher's cadence over the arms' "
                         "spans widened by one cadence; a foreign process alive only between samples "
                         "is not seen"))


def worker_exclusivity(arms):
    """The worker's NVML census at every arm and finish: exactly one process, constant."""
    counts, pids, missing = set(), set(), []
    for arm in arms:
        exclusivity = arm["capture"].get("exclusivity")
        for moment in ("at_arm", "at_finish"):
            census = (exclusivity or {}).get(moment)
            if not isinstance(census, dict) or census.get("available") is not True:
                missing.append(f"{arm['arm']}/{arm['sample']}/{moment}")
                continue
            counts.add(census["count"])
            pids.update(row["pid"] for row in census["processes"])
    if missing:
        return _check(False, reason="NVML census unavailable at: " + ", ".join(missing))
    return _check(counts == {1} and len(pids) == 1, process_counts=sorted(counts), pids=sorted(pids),
                  scope=("NVML compute-process census in the worker at arm and at finish of every arm; "
                         "the pid namespace is the driver's, so count and constancy are the witness"))
