"""Replay the Qwen4 TP1 census and construction receipts for the v89 image."""
import hashlib

import pytest

from _qwen4_tp1_replay import HEAD_RUNGS, ROOT, check_ladder, check_packet, check_parallel_lm_head, read
from tessera.serving.contract import load_serving_contract

FOLDER = ROOT / "docs/measurements/census/qwen4-35b-a3b-v89"
PRIOR_SCOPE = ROOT / "docs/measurements/census/qwen4-35b-a3b-v88/scope.json"


@pytest.fixture(scope="module")
def scope():
    path = FOLDER / "scope.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "545c27ae5ea76b0af29136557eacba10c75bdcd1dfc23c3802a1cf8c87bc1782"
    return read(path)


@pytest.fixture(scope="module")
def contract():
    return load_serving_contract()


def test_packet_and_construction(scope, contract):
    assert contract["contract_version"] >= 89
    entries = {entry["architecture"]: entry for entry in contract["construction"]["architectures"]}
    assert {row["architecture"] for row in scope["construction_censuses"]} == {
        "Qwen4MoeForConditionalGeneration", "Qwen4ExpMTP",
    }
    for entry in check_packet(FOLDER, scope):
        assert entry["architecture"] in entries
        if entries[entry["architecture"]]["runtime"]["image"] == scope["runtime_image"]:
            assert entries[entry["architecture"]] == entry
    for row in scope["ladder_arms"] + scope["lm_head_arms"]:
        config = read(FOLDER / row["arm"] / "config.json")
        wire = row["wire"]
        assert config["quantization_config"]["schema_minor"] == wire["schema_minor"] == 9
        assert wire["file"] == "tessera_shared_alphabets.safetensors"
        assert wire["table_count"] > 0 and wire["bytes"] > 0
        assert len(bytes.fromhex(wire["sha256"])) == 32
        if row["arm"].endswith("-lm-head"):
            receipt = read(FOLDER / row["arm"] / "lm_head_receipt.json")
            assert receipt["tessera"] == "1.89.0"
            assert receipt["checkpoint_sidecars"] == {
                "config.json": row["sha256"]["config.json"],
                "tessera_serving_manifest.json": wire["manifest_sha256"],
                wire["file"]: wire["sha256"],
            }


@pytest.mark.parametrize("arm", HEAD_RUNGS.keys())
def test_ladder(scope, contract, arm):
    receipt = check_ladder(FOLDER / (arm + "-ladder"), scope, contract, arm, PRIOR_SCOPE)
    assert receipt["versions"]["tessera"] == "1.89.0"
    row, = (r for r in scope["ladder_arms"] if r["arm"] == arm + "-ladder")
    assert receipt["checkpoint_identity"]["tessera_serving_manifest_sha256"] == row["wire"]["manifest_sha256"]


@pytest.mark.parametrize(("arm", "rung"), HEAD_RUNGS.items())
def test_parallel_lm_head(scope, contract, arm, rung):
    check_parallel_lm_head(FOLDER / (arm + "-lm-head"), scope, contract, rung)
