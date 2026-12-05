"""Behavior tests for completeness, safety, byte matching, and ordered evidence."""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
source = Path(os.environ.get("T4_QUALIFY_SOURCE", ROOT / "experiments/t4_code/t4_fused_qualify.py"))
spec = importlib.util.spec_from_file_location("t4_qualify_under_test", source)
qual = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qual)


def report(mode="correctness"):
    cell = dict(key="a", serving_owner=True, eager_ok=True, graph_equal=True,
                numeric={"ok": True}, register_resources=[{"REG": 124}])
    return dict(mode=mode, head="test-source", requested_population=["a"], cells=[cell],
                skips=[], resources={"functions": [{"REG": 124}]},
                population={"cells": 1, "requested_cells": 1})


def run_control(tmp_path, monkeypatch, data, mode="correctness"):
    target = "mode_correctness" if mode == "correctness" else "mode_quality"
    monkeypatch.setattr(qual, target, lambda _args: data)
    return qual.main(["--mode", mode, "--out", str(tmp_path / "receipt.json"),
                      "--q256", "896", "--ms", "1"])


@pytest.mark.before_control
def test_no_observed_cells_cannot_succeed(tmp_path, monkeypatch):
    data = report()
    data["cells"] = []
    assert run_control(tmp_path, monkeypatch, data) == 1


@pytest.mark.before_control
def test_missing_graph_is_a_failure(tmp_path, monkeypatch):
    data = report()
    data["cells"][0]["graph_equal"] = None
    assert run_control(tmp_path, monkeypatch, data) == 1


@pytest.mark.before_control
def test_numeric_mismatch_is_a_failure(tmp_path, monkeypatch):
    data = report()
    data["cells"][0]["numeric"] = {"ok": False, "mismatch": 1}
    assert run_control(tmp_path, monkeypatch, data) == 1


@pytest.mark.before_control
def test_mandatory_skip_is_a_failure(tmp_path, monkeypatch):
    data = report()
    data["skips"] = [{"reason": "actual route rejected its input"}]
    assert run_control(tmp_path, monkeypatch, data) == 1


@pytest.mark.before_control
def test_missing_tcq_comparison_cannot_claim_completion(tmp_path, monkeypatch):
    data = report("quality-screen")
    data["cells"] = [{"tensor": "real.weight", "complete": False,
                      "tcq_span2": None, "exact_byte_match": False, "unmatched_slack_bytes": None}]
    assert run_control(tmp_path, monkeypatch, data, "quality-screen") == 1


@pytest.mark.before_control
def test_unknown_memory_is_not_safe(monkeypatch):
    monkeypatch.setattr(qual, "mem_available_gib", lambda: None)
    with pytest.raises(RuntimeError, match="unavailable"):
        qual.check_mem_guard()


def test_guard_exact_boundary_and_below(monkeypatch):
    monkeypatch.setattr(qual, "mem_available_gib", lambda: 2.0)
    assert qual.check_mem_guard()["available_gib"] == 2.0
    monkeypatch.setattr(qual, "mem_available_gib", lambda: math.nextafter(2.0, 0))
    with pytest.raises(RuntimeError, match="below"):
        qual.check_mem_guard()


def test_correctly_completed_population_succeeds(tmp_path, monkeypatch):
    assert run_control(tmp_path, monkeypatch, report()) == 0
    saved = json.loads((tmp_path / "receipt.json").read_text())
    assert saved["complete"] is True and saved["failures"] == []


def test_duplicate_or_omitted_keys_cannot_succeed(tmp_path, monkeypatch):
    data = report()
    data["requested_population"] = ["a", "b"]
    data["cells"].append(copy.deepcopy(data["cells"][0]))
    assert run_control(tmp_path, monkeypatch, data) == 1


def test_false_serving_label_cannot_succeed(tmp_path, monkeypatch):
    data = report()
    data["cells"][0]["serving_owner"] = False
    assert run_control(tmp_path, monkeypatch, data) == 1


def test_gamma_domain_refuses_unbounded_contraction():
    with pytest.raises(ValueError, match="domain"):
        qual.conditional_gamma(2 ** 23)


def test_reference_rejects_a_finite_wrong_output():
    reference = torch.tensor([1.0], dtype=torch.float64)
    wrong = torch.tensor([2.0], dtype=torch.bfloat16)
    exact = qual.compare_projection(wrong, reference, torch.zeros_like(reference), True)
    random = qual.compare_projection(wrong, reference, torch.zeros_like(reference), False)
    assert not exact["ok"] and not random["ok"]


def test_relative_sse_is_not_relative_l2():
    source = torch.tensor([1.0, 2.0])
    decoded = torch.tensor([0.0, 2.0])
    got = qual.weight_error(source, decoded)
    assert got["relative_sse"] == .2
    assert got["relative_l2"] == math.sqrt(.2)
    assert got["squared_error"] == 1


def test_t8_wrong_bytes_or_geometry_is_not_a_pair():
    cell = dict(kind="mode0", m=16, hidden=4096, inter=1024, experts=288, top_k=8,
                wire_bytes=20000, tp_size=1, tp_rank=0, seed=7,
                input_sha256="a", routing_sha256="b", routing_weights_sha256="c",
                source_weight_seeds={"gate": 18}, source_weight_sha256={"gate": "d"},
                weight_bytes_scope=["gate", "up"],
                serving_owner=True, eager_ok=True, graph_equal=True,
                timing={"eager": {"median_ms": 3.0, "samples_ms": [3.0]},
                        "graph": {"median_ms": 2.0, "samples_ms": [2.0]}})
    baseline = dict(cell, format="T8")
    for field, wrong in (("wire_bytes", 20001), ("experts", 4), ("seed", 8)):
        bad = dict(baseline, **{field: wrong})
        with pytest.raises(ValueError, match="equal actual"):
            qual.compare_t8_cell(cell, bad)
    result = qual.compare_t8_cell(cell, baseline)
    assert result["graph"]["ratio"] == 1.0 and result["graph"]["pass_kill"]
    for field in ("serving_owner", "eager_ok", "graph_equal"):
        with pytest.raises(ValueError, match="successful serving"):
            qual.compare_t8_cell(cell, dict(baseline, **{field: False}))
    bad = copy.deepcopy(baseline)
    bad["timing"]["graph"]["median_ms"] = 1.0
    with pytest.raises(ValueError, match="median disagrees"):
        qual.compare_t8_cell(cell, bad)


def test_raw_events_keep_acquisition_order(monkeypatch):
    samples = iter([3.0, 1.0, 2.0])
    class Event:
        def __init__(self, **_kwargs):
            pass
        def record(self):
            pass
        def elapsed_time(self, _other):
            return next(samples)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    got = qual.time_callable(lambda: None, 0, 3)
    assert got["samples_ms"] == [3.0, 1.0, 2.0]
    assert got["median_ms"] == 2.0


@pytest.mark.parametrize("headers", [
    ("Function : native_rate7", "Function : native_rate8"),
    ("Function native_rate7:", "Function native_rate8:"),
])
def test_d41_resource_parse_keeps_each_register_record(headers):
    raw = f"""{headers[0]}
    REG:124 STACK:0 SHARED:1024 LOCAL:16
    {headers[1]}
    REG:132 STACK:8 SHARED:2048 LOCAL:0
    """
    got = qual.parse_resource_usage(raw)
    assert [(r["symbol"], r["REG"], r["LOCAL"]) for r in got] == [
        ("native_rate7", 124, 16), ("native_rate8", 132, 0)]
    with pytest.raises(ValueError, match="no register"):
        qual.parse_resource_usage("a tool printed no resource records")


def test_resource_pair_requires_the_requested_template():
    data = {"functions": [dict(rate=7, mode=0, dense=False, mixed=False, split=False, REG=124)]}
    assert qual.measured_registers(data, 896, "mode0")[0]["REG"] == 124
    with pytest.raises(ValueError, match="missing"):
        qual.measured_registers(data, 1024, "mode0")


def test_small_source_read_uses_real_safetensor_slice(tmp_path):
    from safetensors.torch import save_file

    weight = torch.arange(128 * 256, dtype=torch.float32).reshape(128, 256)
    path = tmp_path / "source.safetensors"
    save_file({"actual.weight": weight}, str(path))
    metadata = dict(path=str(path), tensor="actual.weight", shape=[128, 256])
    got = qual.read_weight(metadata, small=True)
    assert torch.equal(got, weight[:2, :16])


def test_budget_search_prices_overhead_without_padding():
    rows, cols = 128, 256
    # A known byte-price target. The search must return this exact candidate,
    # not add zero padding to some cheaper artifact.
    base = qual.plane_bytes(128, rows, cols, "tcq") + 900
    budget = qual.plane_bytes(384, rows, cols, "tcq") + 900
    candidates = qual.budget_candidates(budget, rows, cols, base, 128)
    assert candidates[0] == 384


def test_real_common_budget_screen_completes_without_an_exact_byte_match(tmp_path):
    from safetensors.torch import save_file

    kinds = ("dense", "gate_proj", "up_proj", "down_proj")
    weights = {kind: torch.randn(32, 256, generator=torch.Generator().manual_seed(index + 7))
               for index, kind in enumerate(kinds)}
    path = tmp_path / "source.safetensors"
    save_file(weights, str(path))
    source_spec = tmp_path / "source-spec.json"
    source_spec.write_text(json.dumps({"units": [
        {"path": str(path), "tensor": kind, "kind": kind, "shape": [32, 256]}
        for kind in kinds]}))
    args = qual.build_parser().parse_args([
        "--mode", "quality-screen", "--quality-device", "cpu", "--q256", "128",
        "--source-spec", str(source_spec), "--out", str(tmp_path / "screen.json")])
    data = qual.mode_quality(args)
    for cell in data["cells"]:
        assert cell["tcq_span2"]["wire_bytes"] < cell["budget_bytes"]
        assert cell["exact_byte_match"] is False
        assert cell["unmatched_slack_bytes"] == cell["budget_bytes"] - cell["tcq_span2"]["wire_bytes"]
        assert cell["complete"] is True
    assert qual.validate_report(data, args) == (True, [])


def test_prepare_inputs_declares_exact_ranges(tmp_path):
    from safetensors.torch import save_file

    model = tmp_path / "model"
    model.mkdir()
    key = "real.dense.weight"
    save_file({key: torch.arange(32 * 256, dtype=torch.float32).reshape(32, 256)},
              str(model / "one.safetensors"))
    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {key: "one.safetensors"}}))
    args = qual.build_parser().parse_args(["--mode", "prepare-inputs", "--out", str(tmp_path / "prepared"),
                                         "--model-root", str(model), "--source-keys", key])
    result = qual.prepare_inputs(args)
    from declared_inputs import read_declared_inputs

    manifest, _sha = read_declared_inputs(result["data_manifest"])
    entries = manifest["entries"]
    # This producer uses a list-order timeline starting at zero. Parsing alone
    # does not validate its annotation phase coverage.
    assert manifest["schema"] == "tessera.declared_inputs.v1"
    import hashlib
    import struct
    raw = (model / 'one.safetensors').read_bytes()
    header_bytes = 8 + struct.unpack('<Q', raw[:8])[0]
    spec_path = Path(result['source_spec'])
    assert entries == [
        {'path': str(model / 'one.safetensors'), 'offset': 0, 'bytes': header_bytes,
         'sha256': hashlib.sha256(raw[:header_bytes]).hexdigest()},
        {'path': str(model / 'one.safetensors'), 'offset': header_bytes, 'bytes': 32 * 256 * 4,
         'sha256': hashlib.sha256(torch.arange(32 * 256, dtype=torch.float32).numpy().tobytes()).hexdigest()},
        {'path': str(spec_path), 'offset': 0, 'bytes': spec_path.stat().st_size,
         'sha256': hashlib.sha256(spec_path.read_bytes()).hexdigest()},
    ]
    end_bytes = sum(entry["bytes"] for entry in entries)
    assert end_bytes == manifest["total_bytes"]
    assert manifest["annotations"]["phases"] == [
        {"name": "full-units", "cumulative_bytes": end_bytes}]
    unit = result["units"][0]
    assert unit["bytes"] == 32 * 256 * 4
    declared = [e for e in entries if e["path"] == unit["path"] and e["offset"] == unit["offset"]]
    assert len(declared) == 1 and declared[0]["bytes"] == unit["bytes"]


def test_in_run_memory_guard_terminates_only_its_owned_child(tmp_path, monkeypatch):
    # The deterministic counter crosses the floor AFTER a real child starts.
    # The existing Envelope must terminate that exact child process group.
    output = tmp_path / "guard.json"
    values = iter([9.0, 1.5])
    monkeypatch.setattr(qual, "mem_available_gib", lambda: next(values))
    monkeypatch.setattr(sys, "argv", [str(source), "--mode", "research-fixture",
        "--out", str(output), "--q256", "128", "--seconds", "5"])
    with pytest.raises(RuntimeError, match="below"):
        qual.guarded_cli()
    receipt = json.loads(output.with_suffix(".memory.json").read_text())
    stopped = receipt["terminations"]
    assert len(stopped) == 1
    assert stopped[0]["pid"] > 0
    assert stopped[0]["returncode"] < 0
    assert stopped[0]["signals"][0]["signal"] == "SIGTERM"
    assert receipt["returncode"] is None


def test_t8_selector_uses_actual_bytes_not_a_prediction():
    from experiments.t4_code.t4_t8_baseline import select_actual_rate
    costs = {256: 10, 257: 20, 258: 30}
    result = select_actual_rate(20, 5, list(costs), costs.__getitem__,
                               {256: 20, 257: 999, 258: 30})
    assert result["exact_match"] and result["selected_q256"] == 257
    assert any(r["actual_serialized_bytes"] == 20 for r in result["measured"])


def test_t8_scalar_floor_never_calls_a_fake_cost_producer():
    from experiments.t4_code.t4_t8_baseline import select_actual_rate
    def forbidden(_rate):
        raise AssertionError("A proved scalar floor must not emit a timing candidate")
    result = select_actual_rate(10, 11, [256], forbidden, {256: 12})
    assert result["status"] == "unattainable_scalar_floor"
    assert not result["exact_match"] and result["measured"] == []


def test_t8_unmatched_bytes_do_not_receive_padding():
    from experiments.t4_code.t4_t8_baseline import select_actual_rate
    costs = {256: 10, 257: 20}
    result = select_actual_rate(15, 5, list(costs), costs.__getitem__, costs)
    assert not result["exact_match"] and result["selected_q256"] is None
    assert {r["actual_serialized_bytes"] for r in result["measured"]} == {10, 20}
    assert result["status"] == "no_exact_match_found"


def test_unattainable_t8_keeps_valid_t4_rows():
    data = report("timing")
    cell = data["cells"][0]
    cell.update(case_id="routed:gate_up", q256=128, wire_bytes=10,
                timing={"eager": {"samples_ms": [1.0]}, "graph": {"samples_ms": [1.0]}})
    baseline = {"cells": [], "byte_plan": [dict(case_id="routed:gate_up", t4_q256=128,
        actual_t4_serialized_bytes=10, exact_match=False, status="unattainable_scalar_floor",
        t8_plane_lower_bound=11)]}
    qual.attach_t8_comparison(cell, baseline)
    args = qual.build_parser().parse_args(["--mode", "timing", "--out", "/tmp/unused.json",
                                         "--compare-json", "baseline.json"] )
    complete, failures = qual.validate_report(data, args)
    assert complete and failures == []
    assert cell["competitive_status"] == "unattainable_scalar_floor"
    assert "t8_comparison" not in cell


def test_baseline_plan_cannot_emit_an_unmatched_timing_cell():
    from experiments.t4_code.t4_t8_baseline import validate_baseline
    args = SimpleNamespace(part="routed", dense_shapes=[], q256=[128],
                           plan_only=False, ms=[1], tp_cuts=False)
    plans = [dict(case_id="routed:" + group, group=group, t4_q256=128, exact_match=False,
                  status="unattainable_scalar_floor", t8_plane_lower_bound=11, target_bytes=10)
             for group in ("gate_up", "down", "chain")]
    complete, _ = validate_baseline({"byte_plan": plans, "cells": [], "skips": []}, args)
    assert complete
    complete, failures = validate_baseline({"byte_plan": plans, "cells": [{}], "skips": []}, args)
    assert not complete and failures


def test_component_weight_bytes_are_not_the_total_resident_context():
    row = dict(kind="mode0", projection_serialized_bytes={"gate": 10, "up": 12, "down": 15},
               total_serialized_bytes=37)
    qual.prepare_comparison_cell(row)
    assert row["wire_bytes"] == 22 and row["total_serialized_bytes"] == 37
    assert row["weight_bytes_scope"] == ["gate", "up"]


def test_preflight_accepts_classified_empty_t8_receipt(tmp_path, monkeypatch):
    packet = tmp_path / "t8.json"
    packet.write_text(json.dumps({"cells": [], "byte_plan": [dict(exact_match=False,
        status="unattainable_scalar_floor", target_bytes=10, t8_plane_lower_bound=11)]}))
    args = qual.build_parser().parse_args(["--mode", "timing", "--out", str(tmp_path / "cpu.json"),
                                         "--compare-json", str(packet), "--dry-run"])
    # This control isolates receipt parsing from the independently tested
    # encoded-byte and geometry loops. It exercises the real preflight owner.
    args.q256 = []
    monkeypatch.setattr(qual, "validate_rank_local_geometry", lambda _args: [])
    monkeypatch.setattr(qual, "source_stamp", lambda _args: {})
    result = qual.mode_dry_run(args)
    assert result["gpu_exercised"] is False


@pytest.mark.parametrize("plan", [
    {"exact_match": True, "status": "exact_match"},
    {"exact_match": False, "status": "unattainable_scalar_floor",
     "target_bytes": 10, "t8_plane_lower_bound": 10},
    {"exact_match": False, "status": "no_exact_match_found", "measured": []},
])
def test_empty_t8_receipt_needs_actual_exclusion_evidence(tmp_path, plan):
    packet = tmp_path / "t8.json"
    packet.write_text(json.dumps({"cells": [], "byte_plan": [plan]}))
    with pytest.raises(ValueError):
        qual.load_t8_comparison(packet)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="graph output lifetime requires a CUDA device")
def test_capture_keeps_eager_snapshot_independent_from_persistent_output():
    buffer = torch.zeros((1, 4), dtype=torch.bfloat16, device="cuda")

    def mutate_persistent_output():
        buffer.add_(1)
        return buffer

    eager, graph, replayed, equal = qual.capture_callable(mutate_persistent_output)
    assert torch.equal(eager, torch.ones_like(eager))
    assert not torch.equal(eager, replayed)
    assert equal is False
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(eager, torch.ones_like(eager))


def test_qualification_harness_launch_calls_match_native_owner_signatures():
    """Every direct owner._launch call in the T4/T8 harnesses must bind to its owner's real signature."""
    import ast
    import inspect
    from tessera.routed_fused import FusedRoutedWindowMoE
    from tessera.routed_fused_e2m1 import FusedRoutedE2M1MoE

    pairs = (
        (ROOT / "experiments/t4_code/t4_fused_qualify.py", FusedRoutedE2M1MoE._launch),
        (ROOT / "experiments/t4_code/t4_t8_baseline.py", FusedRoutedWindowMoE._launch),
    )
    for path, method in pairs:
        tree = ast.parse(path.read_text(), filename=str(path))
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_launch"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "owner"
        ]
        assert calls, f"no owner._launch calls found in {path}"
        sig = inspect.signature(method)
        for call in calls:
            assert all(not isinstance(a, ast.Starred) for a in call.args)
            assert all(kw.arg is not None for kw in call.keywords)
            sig.bind(object(), *([object()] * len(call.args)), **{kw.arg: object() for kw in call.keywords})


def test_t8_baseline_mode0_builds_fresh_routing_per_launch(monkeypatch):
    """T8 baseline mode0 must build a fresh routing per launch so repeated graph/timing invocations do not reuse a spent claim slot."""
    from experiments.t4_code import t4_t8_baseline as baseline
    from tessera.routed_fused import _routing_tables

    launched = []

    class FakeOwner:
        library = "value"
        launch_pair = ("tessera::routed_window_classes", "routed_fused_window")
        down = SimpleNamespace(cols=4)

        def _routing(self, ids, rw):
            return _routing_tables(ids, rw, 2, ids.device, (64,))

        def _quantized(self, x, _unused, tokens):
            return x, torch.ones(tokens)

        def _launch(self, mode, codes, scales, routing, *, a_row_mode, mul_weight, limit, out):
            slot = routing.claim(0 if mode == 0 else 1)
            launched.append(int(slot.data_ptr()))

        def gate_up(self, x, ids, rw):
            self._routing(ids, rw).claim(0)
            return torch.zeros(ids.numel(), self.down.cols, dtype=torch.bfloat16)

    orig_empty = torch.empty
    monkeypatch.setattr(
        torch, "empty",
        lambda *a, **kw: orig_empty(*a, **{**kw, "device": "cpu"}) if kw.get("device") == "cuda" else orig_empty(*a, **kw),
    )
    monkeypatch.setattr(
        baseline, "load_t8_routed",
        lambda *a, **kw: (SimpleNamespace(apply_router_weight_on_input=False),
                          SimpleNamespace(resident_tensors=lambda _layer: []),
                          FakeOwner()),
    )
    monkeypatch.setattr(baseline.q, "routing",
                        lambda m, e, k, seed, dev: (torch.zeros(m, k, dtype=torch.int32), torch.ones(m, k)))
    monkeypatch.setattr(baseline.q, "synthetic", lambda r, c, seed, dev: torch.zeros(r, c))
    monkeypatch.setattr(baseline, "timing_row", lambda fn, metadata, args: (fn(), fn(), metadata)[2])

    args = SimpleNamespace(ms=[2], hidden=4, inter=4, experts=2, top_k=1, seed=0)
    record = dict(
        selected_q256=512, t4_q256=512, case_id="c", group="gate_up",
        actual_t4_serialized_bytes=1, source_weight_seeds={}, source_weight_sha256={},
        parts=("gate", "up"),
    )
    rows = list(baseline.routed_rows(args, record, {}, {"gate": b"a", "up": b"b"}, 1, 0))
    assert [r["kind"] for r in rows] == ["mode0", "mode1"]
    assert len(launched) == 2

