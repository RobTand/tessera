"""CPU preparation binds current inputs, without executing or qualifying a GPU."""
import json
from pathlib import Path
import sys

import pytest

from piece_major_comparison_protocol_support import pp
from piece_major_preparation_support import emit, preparation as preparation


def test_preparation_records_observed_identities_without_qualifying(preparation):
    owner, doc, checkout, evidence = preparation
    assert owner.main() == 0
    record = json.loads((evidence / "prepare.json").read_text())
    assert "identities" in record
    observed = record["identities"]
    assert observed["source"] == json.loads(Path(doc["source_manifest"]["path"]).read_bytes())["files"]
    assert observed["native"]["sha256"] == doc["native"]["sha256"]
    assert observed["native"]["files"] == doc["native"]["files"]
    assert observed["artifact"] == {"path": doc["artifact"], "group": doc["group"],
                                    "input_manifest": doc["input_manifest"]}
    assert observed["routing"] == doc["routing"]
    assert observed["tp"] == [pp.TP_RANK, pp.TP_SIZE]
    assert observed["harness"] == doc["harness"]
    assert observed["scope"] == "CPU identity preparation only; FP8/BF16 and T4 GPU qualification not measured"
    assert record["benchmark_executed"] is False
    assert not (checkout.parent / "never-launched").exists()


@pytest.mark.parametrize("changed", ["source_manifest", "source", "routing", "native", "native_origin"])
def test_preparation_refuses_changed_inputs_before_publication(preparation, changed):
    owner, doc, checkout, evidence = preparation
    if changed == "source":
        target = checkout / "src/tessera/serving/csrc/routed_fused_window.cu"
    elif changed == "native_origin":
        target = Path(doc["native"]["origin_path"])
    else:
        target = Path(doc[changed]["path"])
    target.write_bytes(target.read_bytes() + b"\nchanged")
    with pytest.raises(ValueError):
        owner.main()
    assert not (evidence / "prepare.json").exists()


@pytest.mark.parametrize("change", [{"status": "failed"}, {"protocol_sha256": "f" * 64}])
def test_preparation_cannot_claim_reuse_of_a_nonadmitting_numeric_receipt(preparation, monkeypatch, change):
    owner, doc, checkout, evidence = preparation
    root = checkout.parent
    receipt_path = root / "numeric.json"
    numeric = json.loads(receipt_path.read_bytes())
    numeric.update(change)
    numeric_binding = emit(receipt_path, numeric)
    window_path = root / "window.json"
    window = json.loads(window_path.read_bytes())
    window["numeric_qualification"]["receipt_sha256"] = numeric_binding["sha256"]
    window_binding = emit(window_path, window)
    packet_path = root / "packet.json"
    packet = json.loads(packet_path.read_bytes())
    packet["window_sha256"] = window_binding["sha256"]
    packet_binding = emit(packet_path, packet)
    monkeypatch.setattr(sys, "argv", ["controller", "--packet", str(packet_path),
                                     "--packet-sha256", packet_binding["sha256"], "--prepare"])
    with pytest.raises(ValueError, match="numeric receipt"):
        owner.main()
    assert not (evidence / "prepare.json").exists()
