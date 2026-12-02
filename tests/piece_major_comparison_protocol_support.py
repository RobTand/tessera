"""Shared fixtures for piece major comparison protocol tests."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
PATH = Path(__file__).resolve().parents[1] / "experiments/t8r_speed/piece_major_protocol.py"
SPEC = importlib.util.spec_from_file_location("piece_major_protocol", PATH)
pp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pp)


def protocol(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}\n")
    item = {"path": str(manifest), "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    return {"schema": pp.SCHEMA, "artifact": pp.ARTIFACT, "group": pp.GROUP,
            "ms": [1, 2048], "order": pp.ORDER.copy(), "warmup": 10, "iters": 30, "power_s": 30,
            "kernel_sha256": "a" * 64, "harness": {"experiments/t8r_speed/" + name: "a" * 64
                for name in ("bench_t8r.py", "bench_t8r.sh", "piece_major_protocol.py", "declared_inputs.py")}, "input_manifest": item,
            "source_manifest": item.copy(), "native": {**item, "origin_path": str(manifest),
                "files": {"fixture.so": {"sha256": "a" * 64, "bytes": 1, "mtime_ns": 0}}}, "routing": item.copy()}


def options(doc):
    return SimpleNamespace(artifact=doc["artifact"], groups=doc["group"], ms="1,2048",
        no_graph=True, outputs_only=False, routing=None, single_routing_file=None,
        profile_native_file=None, input_manifest=doc["input_manifest"]["path"],
        warmup=10, iters=30, power_s=30, comparison_phase="numeric", ncu=False)


def environment(monkeypatch, doc):
    for key in ("TESSERA_ROUTED_FUSED", "TESSERA_FUSED_E4M3_MMA", "TESSERA_ROUTED_FUSED_WIDE"):
        monkeypatch.setenv(key, "e4m3" if key == "TESSERA_FUSED_E4M3_MMA" else "1")
    monkeypatch.setenv("BENCH_EXPECT_LIBRARY_SHA256", doc["native"]["sha256"])


def receipt(tmp_path, **overrides):
    doc = {"schema": pp.SCHEMA + ".receipt", "phase": "numeric", "status": "passed",
           "protocol_sha256": "b" * 64, "ms": [1, 2048], "intermediate_bits_equal": True,
           "source_files_unchanged": True,
           "results": [{"M": m, "intermediate_bits_equal": True,
                        "bit_hashes": {key: "a" * 64 for key in ("forward", "mode0", "mode1", "mode2")},
                        "input_hashes": {key: "a" * 64 for key in ("x", "ids", "weights")}}
                       for m in (1, 2048)]}
    doc.update(overrides)
    path = tmp_path / "numeric.json"
    path.write_text(json.dumps(doc))
    return str(path), hashlib.sha256(path.read_bytes()).hexdigest()
