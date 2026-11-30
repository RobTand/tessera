import importlib.util
import json
import os
import socket
from pathlib import Path
import sys
from unittest.mock import Mock
import weakref

import pytest
import torch

from tests import test_native_routed_owner

native_constructor = test_native_routed_owner.native_constructor
nwm = test_native_routed_owner.nwm
projection = test_native_routed_owner.projection
rf = test_native_routed_owner.rf


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def observation_module():
    assert importlib.util.find_spec("experiments.routed_owner_observation") is not None
    from experiments import routed_owner_observation
    return routed_owner_observation


@pytest.mark.parametrize("arm", ["retained", "retired"])
def test_selection_observes_preparation_and_keeps_only_compact_storage(arm):
    observation = observation_module().Observation(arm)
    events = []

    class Bundles:
        def __init__(self, required, compact=None):
            self.required = required
            self.compact = compact

        def named_tensors(self):
            yield "required", self.required
            if self.compact is not None:
                yield "alias", self.required[:1]
                yield "compact", self.compact

        def native_owner(self):
            events.append("select")
            return Bundles(self.required)

    original_selection = Bundles.native_owner
    preparation = Bundles(torch.zeros(4, dtype=torch.uint8), torch.zeros(8, dtype=torch.uint8))
    compact = weakref.ref(preparation.compact)
    with observation.selection(Bundles, events.append):
        selected = preparation.native_owner()
    del preparation
    assert events == ["pre_selection", "select"]
    assert Bundles.native_owner is original_selection
    assert observation.storage == {"preparation": 12, "selected": 4, "compact_only": 8}
    assert (compact() is not None) == (arm == "retained")
    assert len(observation.aliases) == (1 if arm == "retained" else 0)
    assert selected.required.numel() == 4


def test_sample_synchronizes_before_reading_counters(monkeypatch):
    observer = observation_module()
    observation = observer.Observation("retired")

    def no_proc_file(path):
        raise FileNotFoundError(path)

    monkeypatch.setattr(observer.Path, "read_text", no_proc_file)
    calls = []

    class Cuda:
        def synchronize(self, device):
            calls.append(device)

        def memory_allocated(self, device):
            assert calls == [device]
            return 4

        def memory_reserved(self, device):
            assert calls == [device]
            return 8

    observation.sample("before_load", Cuda(), 0)
    assert observation.points["before_load"]["allocated_bytes"] == 4
    assert observation.points["before_load"]["reserved_bytes"] == 8
    assert observation.points["before_load"]["rss_bytes"] is None


def test_unknown_host_memory_unit_leaves_rss_unavailable(monkeypatch):
    observer = observation_module()
    observation = observer.Observation("retired")
    monkeypatch.setattr(observer.Path, "read_text", lambda path: "VmRSS: 8 pages\nVmHWM: 9 kB")
    cuda = Mock()
    cuda.memory_allocated.return_value = cuda.memory_reserved.return_value = 0
    observation.sample("before_load", cuda, 0)
    assert observation.points["before_load"]["rss_bytes"] is None


def test_compare_rejects_missing_evidence_and_different_identity():
    observer = observation_module()
    points = {point: {"allocated_bytes": 20, "reserved_bytes": 30} for point in observer.POINTS}
    retained = {"arm": "retained", "identity": "same", "process": "first", "points": points,
                "run": "launch-one", "status": "timing_admissible", "receipt_sha256": "first-receipt",
                "storage": {"preparation": 12, "selected": 4, "compact_only": 8}}
    retired = dict(retained, arm="retired", run="launch-two", process="second",
                   receipt_sha256="second-receipt")
    assert observer.compare(retained, retired)["after_verification"] == {
        "allocated_bytes": 0, "reserved_bytes": 0}
    with pytest.raises(ValueError, match="missing"):
        observer.compare(retained, dict(retired, points={}))
    with pytest.raises(ValueError, match="missing"):
        observer.compare(retained, dict(retired, status="untimed_preparation"))
    with pytest.raises(ValueError, match="identity"):
        observer.compare(retained, dict(retired, identity="different"))


@pytest.mark.parametrize("rank", [0, 1])
def test_rank_record_at_each_lifecycle_boundary(rank, monkeypatch, tmp_path):
    observer = observation_module()
    observation = observer.Observation("retired")
    host = Mock()
    clock = Mock()
    monkeypatch.setattr(observer, "process_memory_observation", host)
    monkeypatch.setattr(observer.time, "time_ns", clock)
    cuda = Mock()
    points = ("before_load", "pre_selection", "after_selection", "after_verification")
    compact = torch.ones(8, dtype=torch.uint8)
    compact_ref = weakref.ref(compact)
    required = torch.ones(3, dtype=torch.uint8)

    class Bundles:
        def named_tensors(self):
            return [("compact", compact), ("required", required)]

        def native_owner(self):
            table = torch.ones(4, dtype=torch.uint8)
            return Mock(named_tensors=lambda: [("required", required), ("table", table[:1])])

    def sample(point):
        if point in points[2:]:
            assert compact_ref() is None
        index = points.index(point) + rank * 4
        host.return_value = {"rss_bytes": 73 + index, "high_water_bytes": 94 + index}
        clock.return_value = 1000 + index
        cuda.memory_allocated.return_value = index + 20
        cuda.memory_reserved.return_value = index + 100
        observation.sample(point, cuda, rank)
        assert [(call[0], call.args) for call in cuda.mock_calls] == [
            (name, (rank,)) for name in ("synchronize", "memory_allocated", "memory_reserved")]
        cuda.reset_mock()

    sample(points[0])
    with observation.selection(Bundles, sample):
        selected = Bundles().native_owner()
    del compact
    sample(points[2])
    sample(points[3])
    prepared = {"operator": {"layer": 10}, "distributed": {"rank": rank, "world_size": 2},
                "runtime": {"gpu": {"uuid": f"gpu-{rank}"}}}
    phase = {key: key for key in ("route", "qdq", "output", "collective")}
    result = {"panel_sha256": "panel", "status": "timing_admissible", "phases": {"decode": phase}}
    path = tmp_path / "record.json"
    publication = {"receipt_sha256": "receipt", "memory_trace_sha256": "trace"}
    observation.publish(path, prepared, result, publication, run="launch", allocator_backend="native",
                        iterations=[1, 2], shared_source=False)
    row = json.loads(path.read_text())
    assert selected.named_tensors()[0][1] is required
    assert row["storage"] == {"preparation": 11, "selected": 7, "compact_only": 8}
    for i, point in enumerate(points, start=rank * 4):
        values = row["points"][point]
        assert values["unix_ns"] == 1000 + i
        assert [values[k] for k in ("allocated_bytes", "reserved_bytes", "rss_bytes", "peak_rss_bytes")] == [
            i + 20, i + 100, 73 + i, 94 + i]
    setup = row["setup"]
    assert [setup[k] for k in ("rank", "world_size", "gpu_uuid", "host")] == [rank, 2, f"gpu-{rank}", socket.gethostname()]
    assert setup["operator_sha256"] == observer.identity_sha256(prepared["operator"])
    assert setup["runtime_sha256"] == observer.identity_sha256(prepared["runtime"])
    assert setup["panel_sha256"] == result["panel_sha256"]
    assert row["pid"] == os.getpid() and row["process"] == observation.process and row["run"] == "launch"
    assert row["receipt_sha256"] == "receipt" and row["memory_trace_sha256"] == "trace"
    assert row["setup_sha256"] == observer.identity_sha256(setup)
    assert row["identity"] == observer.identity_sha256([row["setup_sha256"], result["phases"]])
    result.update(status="profiled", phases={phase: {"trace_sha256": phase + "-trace"}
                                           for phase in ("prefill", "decode")})
    observation.publish(path, prepared, result, publication, run="replay", allocator_backend="native",
                        iterations=[1, 2], shared_source=False)
    replay = json.loads(path.read_text())
    assert replay["profile_trace_sha256"] == {"prefill": "prefill-trace", "decode": "decode-trace"}
    assert replay["setup_sha256"] == row["setup_sha256"]


@pytest.mark.parametrize("arm,failure", [("retained", RuntimeError), ("retired", nwm.GrammarError)])
def test_failed_selection_preserves_preparation_bytes(native_constructor, monkeypatch, arm, failure):
    roles = [projection() for _ in range(3)]
    packed = nwm.PackedWindowMoeBundles(*roles, family="e4m3", expert_classes=[
        {"start": 0, "end": 2, "q256": {"w13": [1024, 1024], "w2": [1024]}}])
    snapshots = {name: (tensor, tensor.clone()) for name, tensor in packed.named_tensors()}
    original = rf.projection_tables

    calls = 0

    def descriptor(bundle):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise failure("Cannot construct the down projection.")
        return original(bundle)

    monkeypatch.setattr(rf, "projection_tables", descriptor)
    observation = observation_module().Observation(arm)
    sample = Mock()
    with pytest.raises(failure, match="down projection"), observation.selection(nwm.PackedWindowMoeBundles, sample):
        packed.native_owner()
    sample.assert_called_once_with("pre_selection")
    assert "_adapter" not in packed.__dict__
    assert all(current is original for current, original in zip((packed.gate, packed.up, packed.down), roles))
    remaining = dict(packed.named_tensors())
    assert remaining.keys() == snapshots.keys()
    for name, (original_tensor, snapshot) in snapshots.items():
        assert remaining[name] is original_tensor
        assert torch.equal(remaining[name], snapshot)


def test_sample_rejects_repeated_or_out_of_order_boundaries():
    observation = observation_module().Observation("retired")
    cuda = Mock()
    cuda.memory_allocated.return_value = 1
    cuda.memory_reserved.return_value = 2
    with pytest.raises(ValueError):
        observation.sample("after_selection", cuda, 0)
    observation.sample("before_load", cuda, 0)
    with pytest.raises(ValueError):
        observation.sample("before_load", cuda, 0)
