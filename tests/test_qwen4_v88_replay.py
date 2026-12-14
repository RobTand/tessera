"""Replay the Qwen4 TP1 census and construction receipts for the v88 image."""
import hashlib

import pytest

from _qwen4_tp1_replay import HEAD_RUNGS, ROOT, check_ladder, check_packet, check_parallel_lm_head, read
from tessera.serving.contract import load_serving_contract

FOLDER = ROOT / "docs/measurements/census/qwen4-35b-a3b-v88"
PRIOR_SCOPE = ROOT / "docs/measurements/census/qwen4-35b-a3b-v87/scope.json"


@pytest.fixture(scope="module")
def scope():
    path = FOLDER / "scope.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "358ba7d63f6060ffd5de473a423376d8343927b83ad4db83f66799a8fb051d40"
    return read(path)


@pytest.fixture(scope="module")
def contract():
    return load_serving_contract()


def test_packet_and_construction(scope, contract):
    assert contract["contract_version"] >= 88
    entries = {entry["architecture"]: entry for entry in contract["construction"]["architectures"]}
    for entry in check_packet(FOLDER, scope):
        assert entry["architecture"] in entries
        if contract["contract_version"] == 88:
            assert entries[entry["architecture"]] == entry


@pytest.mark.parametrize("arm", HEAD_RUNGS.keys())
def test_ladder(scope, contract, arm):
    check_ladder(FOLDER / (arm + "-ladder"), scope, contract, arm, PRIOR_SCOPE)


@pytest.mark.parametrize(("arm", "rung"), HEAD_RUNGS.items())
def test_parallel_lm_head(scope, contract, arm, rung):
    check_parallel_lm_head(FOLDER / (arm + "-lm-head"), scope, contract, rung)
