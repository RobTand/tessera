"""Check how the route trace stores backend execution identities."""
import json

import pytest

from tessera.serving import telemetry


def report(mode="FULL_DECODE_ONLY", gap=None):
    telemetry.record_backend_execution_identity(
        backend="stock_fixture", compilation_mode="NONE", cuda_graph_mode=mode,
        eager_equivalence_gap=gap)


@pytest.fixture
def tracing(tmp_path):
    path = tmp_path / "route-trace.json"
    trace = telemetry.start_route_trace(path)
    try:
        yield trace, path
    finally:
        telemetry.stop_route_trace()


@pytest.mark.parametrize("gap", [None, "padded replay differs from eager"])
@pytest.mark.parametrize("mode", ["FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"])
def test_report_writes_mode_and_verdict(tracing, gap, mode):
    trace, path = tracing
    report(mode, gap)
    trace.flush()
    written = json.loads(path.read_text())
    identity = written["backend_execution_identity"]
    assert identity == {
        "backend": "stock_fixture", "compilation_mode": "NONE",
        "cuda_graph_mode": mode,
        "eager_equivalence": gap is None, "eager_equivalence_gap": gap,
    }
    assert written["backend_execution_identity_conflict"] is None
    # Even with no launches, the model process's verdict must be persisted.
    assert written["entries"] == []
    report(mode, gap)
    trace.flush()
    assert json.loads(path.read_text())["backend_execution_identity"] == identity


def test_unknown_verdict_and_graph_replay_coverage_are_explicit(tracing):
    trace, path = tracing
    written = json.loads(path.read_text())
    assert written["backend_execution_identity"] is None
    assert written["dispatch_coverage"] == {
        "python_dispatches_counted": True,
        "torch_compile_tracing_counted": False,
        "cuda_graph_replays_counted": False,
    }
    assert trace.snapshot()["dispatch_coverage"] == written["dispatch_coverage"]


def test_different_modes_do_not_silently_replace_the_first_identity(tracing):
    trace, path = tracing
    report("NONE")
    report()
    trace.flush()
    written = json.loads(path.read_text())
    assert written["backend_execution_identity"]["cuda_graph_mode"] == "NONE"
    assert written["backend_execution_identity_conflict"]["cuda_graph_mode"] == "FULL_DECODE_ONLY"


def test_empty_backend_report_does_not_erase_another_process_histogram(tmp_path):
    path = tmp_path / "route-trace.json"
    existing = {"pid": -1, "entries": [{"launches": 3}]}
    path.write_text(json.dumps(existing))
    trace = telemetry.start_route_trace(path)
    try:
        report()
        trace.flush()
        assert json.loads(path.read_text()) == existing
        assert trace.snapshot()["backend_execution_identity"] is not None
    finally:
        telemetry.stop_route_trace()


def test_reporting_with_trace_disabled_creates_no_trace():
    telemetry.stop_route_trace()
    report()
    assert telemetry.route_trace() is None
