"""Observe the routed owner in the standalone native harness."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import time
from uuid import uuid4

from experiments.bench_native_operator import identity_sha256
from experiments.full_engine_resources import process_memory_observation

POINTS = ("before_load", "pre_selection", "after_selection", "after_verification")
COUNTERS = ("allocated_bytes", "reserved_bytes")
ARMS = ("retained", "retired")


def _allocations(owner):
    allocations = {}
    for _, tensor in owner.named_tensors():
        storage = tensor.untyped_storage()
        allocations[(tensor.device, storage.data_ptr(), storage.nbytes())] = tensor
    return allocations


class Observation:
    def __init__(self, arm):
        self.arm = arm
        self.aliases = ()
        self.storage = {}
        self.points = {}
        self.process = str(uuid4())

    @contextmanager
    def selection(self, bundles_class, sample):
        original = bundles_class.native_owner

        def select(preparation):
            if self.storage:
                raise ValueError("Expected one routed owner selection.")
            sample("pre_selection")
            before = _allocations(preparation)
            selected = original(preparation)
            after = _allocations(selected)
            compact = before.keys() - after.keys()
            self.storage = {"preparation": sum(key[2] for key in before),
                            "selected": sum(key[2] for key in after),
                            "compact_only": sum(key[2] for key in compact)}
            if self.arm == "retained":
                self.aliases = tuple(before[key] for key in compact)
            return selected

        bundles_class.native_owner = select
        try:
            yield
        finally:
            bundles_class.native_owner = original

    def sample(self, point, cuda, device):
        if len(self.points) >= len(POINTS) or point != POINTS[len(self.points)]:
            raise ValueError("Unexpected observation boundary.")
        cuda.synchronize(device)
        stamp = time.time_ns()
        values = {"allocated_bytes": cuda.memory_allocated(device),
                  "reserved_bytes": cuda.memory_reserved(device)}
        host = process_memory_observation()
        self.points[point] = {**values, "unix_ns": stamp, "rss_bytes": host["rss_bytes"],
                              "peak_rss_bytes": host["high_water_bytes"]}

    def publish(self, path, prepared, result, publication, *, run, allocator_backend, iterations, shared_source):
        runtime = prepared["runtime"]
        distributed = prepared["distributed"]
        setup = {"operator_sha256": identity_sha256(prepared["operator"]),
                 "runtime_sha256": identity_sha256(runtime), "panel_sha256": result.get("panel_sha256"),
                 "observer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 "rank": distributed["rank"], "world_size": distributed["world_size"],
                 "host": socket.gethostname(), "gpu_uuid": runtime["gpu"]["uuid"],
                 "iterations": iterations, "shared_source": shared_source,
                 "allocator_backend": allocator_backend,
                 "allocator_env": {key: os.environ.get(key) for key in (
                     "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_NO_CUDA_MEMORY_CACHING")}}
        setup_sha256 = identity_sha256(setup)
        identity = None
        if result["status"] == "timing_admissible":
            identity = identity_sha256([setup_sha256, {
                phase: {key: row[key] for key in ("route", "qdq", "output", "collective")}
                for phase, row in result["phases"].items()}])
        path.write_text(json.dumps({
            "arm": self.arm, "process": self.process, "pid": os.getpid(), "run": run,
            "setup": setup, "setup_sha256": setup_sha256, "identity": identity,
            "points": self.points, "storage": self.storage, "status": result["status"],
            "profile_trace_sha256": {phase: row["trace_sha256"] for phase, row in
                                     result.get("phases", {}).items() if "trace_sha256" in row},
            "receipt_sha256": publication["receipt_sha256"],
            "memory_trace_sha256": publication.get("memory_trace_sha256"),
        }, sort_keys=True, indent=2) + "\n")


def compare(retained, retired):
    """Return per-rank counter differences for the two matched arms."""
    for row, arm in ((retained, "retained"), (retired, "retired")):
        storage = row.get("storage", {})
        if (row.get("status") != "timing_admissible" or not row.get("receipt_sha256")
                or not row.get("run") or not row.get("identity") or not row.get("process")
                or row.get("arm") != arm
                or not all(type(storage.get(key)) is int and storage[key] > 0
                           for key in ("preparation", "selected", "compact_only"))):
            raise ValueError("Invalid or missing arm evidence.")
        for point in POINTS:
            sample = row.get("points", {}).get(point, {})
            if any(type(sample.get(key)) is not int or sample[key] < 0 for key in COUNTERS):
                raise ValueError(f"Invalid or missing counters at {point}.")
    if (retained["identity"] != retired["identity"] or retained["process"] == retired["process"]
            or retained["run"] == retired["run"] or retained["storage"] != retired["storage"]):
        raise ValueError("Arm identity, launch separation or storage does not match.")
    return {point: {key: retained["points"][point][key] - retired["points"][point][key]
                    for key in COUNTERS} for point in POINTS}
