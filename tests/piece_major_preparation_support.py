"""Shared fixtures for piece major preparation tests."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import pytest
from piece_major_comparison_protocol_support import protocol, receipt
ROOT = Path(__file__).resolve().parents[1]
CONTROLLER = ROOT / "experiments/t8r_speed/piece_major_pb_action.py"


def emit(path, value):
    path.write_text(json.dumps(value))
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def identity(path):
    stat = path.stat()
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


@pytest.fixture
def preparation(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    doc = protocol(tmp_path)
    for relative in doc["harness"]:
        target = checkout / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / relative).read_bytes())
        doc["harness"][relative] = identity(target)["sha256"]
    kernel_relative = "src/tessera/serving/csrc/routed_fused_window.cu"
    kernel = checkout / kernel_relative
    kernel.parent.mkdir(parents=True)
    kernel.write_bytes((ROOT / kernel_relative).read_bytes())
    doc["kernel_sha256"] = identity(kernel)["sha256"]
    doc["source_manifest"] = emit(tmp_path / "source.json", {"files": {
        kernel_relative: identity(kernel)}})
    native = tmp_path / "fixture.so"
    native.write_bytes(b"inert binary identity fixture; never mapped or executed")
    origin = tmp_path / "origin.so"
    origin.write_bytes(native.read_bytes())
    doc["native"] = {"path": str(native), "sha256": identity(native)["sha256"],
                     "origin_path": str(origin), "files": {native.name: identity(native)}}
    doc["routing"] = emit(tmp_path / "routing.json", {"fixture": "captured routing bytes"})
    artifact = ROOT / "tests/data/legacy/e4m3-1024-window-channel-256c.tessera"
    doc["input_manifest"] = emit(tmp_path / "inputs.json", {"entries": [
        {"path": str(artifact), "offset": 0, "bytes": artifact.stat().st_size,
         "sha256": identity(artifact)["sha256"]}]})
    protocol_binding = emit(tmp_path / "protocol.json", doc)
    numeric_path, numeric_sha = receipt(tmp_path, protocol_sha256=protocol_binding["sha256"])
    evidence = tmp_path / "evidence"
    window = emit(tmp_path / "window.json", {
        "protocol": protocol_binding["path"], "protocol_sha256": protocol_binding["sha256"],
        "worktree": str(checkout), "output": str(tmp_path / "never-launched"),
        "numeric_qualification": {"receipt": numeric_path, "receipt_sha256": numeric_sha},
        "execution_owner": {"source_bindings": {}, "namespace_paths": []}})
    packet = emit(tmp_path / "packet.json", {
        "controller_sha256": identity(CONTROLLER)["sha256"], "window": window["path"],
        "window_sha256": window["sha256"], "evidence_root": str(evidence)})
    spec = importlib.util.spec_from_file_location("preparation_controller", CONTROLLER)
    owner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(owner)
    monkeypatch.syspath_prepend(str(CONTROLLER.parent))
    monkeypatch.setenv("FLUX_JOB_ID", "unit-only-no-admitted-compute")
    monkeypatch.setattr(sys, "argv", ["controller", "--packet", packet["path"],
                                     "--packet-sha256", packet["sha256"], "--prepare"])
    return owner, doc, checkout, evidence
