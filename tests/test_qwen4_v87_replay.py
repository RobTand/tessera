"""Replay the Qwen4 TP1 census and construction receipts for the v87 image."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import pytest

from tessera.serving.census import decoder_histogram, phase_histogram, routed_group_problems
from tessera.serving.contract import (
    CENSUS_PHASE_REGIMES, PAYLOAD_FAMILY_BY_ROUTE, cell_covers_rung, cell_matches_runtime,
    construction_entry_from_receipt, format_entry, load_serving_contract,
)
from tessera.serving.scheme import moe_census_symbol_base

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs/measurements/census/qwen4-35b-a3b-v87"
ARMS = ("bf16", "e4m3-t2", "e2m1-t2")
PRIOR_SCOPE = ROOT / "docs/measurements/census/qwen4-35b-a3b-v83/scope.json"


def read(path):
    return json.loads(path.read_bytes())


@pytest.fixture(scope="module")
def scope():
    path = FOLDER / "scope.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "20378c01e79e4ad3c9f40079c1850d9d12f2a6f8ffdba892342f6d247df0380b"
    return read(path)


@pytest.fixture(scope="module")
def contract():
    return load_serving_contract()


def test_packet_and_construction(scope, contract):
    assert contract["contract_version"] >= 87
    for key, suffix, files in (
        ("ladder_arms", "-ladder", {"config.json", "census.json", "census-trace.json"}),
        ("lm_head_arms", "-lm-head", {"config.json", "lm_head_receipt.json", "route-decode.json", "route-batch.json"}),
    ):
        assert {row["arm"] for row in scope[key]} == {arm + suffix for arm in ARMS}
        for row in scope[key]:
            assert set(row["sha256"]) == files
            for name, expected in row["sha256"].items():
                assert hashlib.sha256((FOLDER / row["arm"] / name).read_bytes()).hexdigest() == expected

    entries = {entry["architecture"]: entry for entry in contract["construction"]["architectures"]}
    for row in scope["construction_censuses"]:
        path = ROOT / "docs/measurements/construction" / row["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        entry = construction_entry_from_receipt(read(path))
        assert entry["runtime"]["image"] == scope["runtime_image"]
        assert row["architecture"] in entries
        if contract["contract_version"] == 87:
            assert entries[row["architecture"]] == {**entry, "receipt": path.relative_to(ROOT).as_posix()}


@pytest.mark.parametrize("arm", ARMS)
def test_ladder(scope, contract, arm):
    folder = FOLDER / (arm + "-ladder")
    receipt, trace, config = (read(folder / name) for name in ("census.json", "census-trace.json", "config.json"))
    assert (receipt["verdict"], receipt["problems"], receipt["lane_refusals"], receipt["compiled"]) == ("served", [], {}, False)
    assert (trace["rank"], trace["world_size"], trace["rank_conflict"], trace["platform"]) == (0, 1, None, "sm_121")
    assert trace["serving_source_sha256"] == scope["serving_source_sha256"]
    assert receipt["versions"]["tessera_commit"] == scope["tessera_commit"]
    assert receipt["runtime"] == {"image": scope["runtime_image"], "kernel_build": scope["kernel_build"], "execution_mode": "eager"}
    assert receipt["checkpoint_sidecars"]["config.json"] == hashlib.sha256((folder / "config.json").read_bytes()).hexdigest()
    assert receipt["env"]["TESSERA_SERVE_MODE"] == "resident"

    mapping = receipt["declared_name_mapping"]
    schemes = {mapping[name]: group["scheme"] for group in config["quantization_config"]["config_groups"].values()
               for name in group["targets"]}
    traced = {(item["shape"], item["symbol"], item["decoder"], owner) for item in trace["entries"] for owner in item["module_names"]}
    image = scope["runtime_image"]
    cells = [c for c in contract["lane_eligibility"]["cells"] if c["runtime"]["image"] == image]
    assert len(cells) == 12
    assert set(receipt["records"]) == set(CENSUS_PHASE_REGIMES)
    for phase, records in receipt["records"].items():
        regime = CENSUS_PHASE_REGIMES[phase]
        assert receipt["histogram"][phase] == phase_histogram(records, regime=regime)
        assert receipt["decoder_coverage"]["phases"][phase] == {"modules": len(records), "decoders": decoder_histogram(records)}
        assert set(receipt["decoder_coverage"]["required"]) == set(decoder_histogram(records))
        owners = receipt["record_owner"][phase]
        assert Counter(owners.values()) == Counter(schemes.keys())
        launches = defaultdict(set)
        mixed = defaultdict(dict)
        for name, record in records.items():
            owner = owners[name]
            scheme = schemes[owner]
            symbol = moe_census_symbol_base(record["symbol"])
            assert record["state"] == "served" and record["reason"] is None
            assert record["platform"] == trace["platform"] and record["contract"] == scheme["activation_contract"]
            assert (record["shape"], symbol, record["decoder"], owner) in traced
            structure = scheme["structure"]
            if structure == "routed_moe":
                assert record["routed_groups"] and routed_group_problems(record, scheme, 1) == []
                rungs = [scheme["groups"][group]["q256"] for group in ("w13", "w2")]
            else:
                q = scheme["q256"]
                rungs = q if isinstance(q, list) else [q]
            if len(set(rungs)) == 1:
                launches[PAYLOAD_FAMILY_BY_ROUTE[scheme["family"]], structure, record["contract"], symbol, record["decoder"]].add(rungs[0])
            else:
                mixed[structure][owner] = rungs

        gate_up, qkv = {
            "bf16": ([640, 1152], [1024, 2560, 3072]),
            "e4m3-t2": ([640, 1152], [512, 1024, 1536]),
            "e2m1-t2": ([512, 896], [384, 640, 896]),
        }[arm]
        assert mixed["dense"] == {
            "language_model.model.layers.0.mlp.shared_expert.gate_up_proj": gate_up,
            "language_model.model.layers.3.self_attn.qkv_proj": qkv,
        }
        assert list(mixed["routed_moe"].values()) == ([[640, 896]] if arm == "e2m1-t2" else [[768, 1024]])
        assert {key[1] for key in launches} == {"dense", "routed_moe"}
        for (family, structure, operator, symbol, decoder), rungs in launches.items():
            cell, = (c for c in cells if (c["family"], c["structure"], c["regime"]) == (family, structure, regime))
            assert cell["platform"] == trace["platform"] and cell["activation_contract"] == operator
            assert cell["requires_serve_flags"] == ["TESSERA_SERVE_MODE=resident"]
            assert cell["evidence"]["grade"] == "route_only"
            assert cell["rungs_q256"] == sorted(rungs)
            assert cell["executes"] == [{"symbol": symbol, "decoder": decoder, "rungs_q256": sorted(rungs)}]
            assert cell["runtime"] == {
                **{k: receipt["versions"][k] for k in ("vllm", "torch", "tessera_commit")},
                "image": image, "kernel_build": scope["kernel_build"], "execution_modes": ["eager"], "graph_mode": "none",
                "serving_source_sha256": trace["serving_source_sha256"], "exact_image_only": True, "must_understand": ["exact_image_only"],
            }
            for candidate, expected in ((image, True), (read(PRIOR_SCOPE)["runtime_image"], False), (None, False)):
                assert cell_matches_runtime(cell, image=candidate, kernel_build=scope["kernel_build"],
                                            execution_mode="eager", activation_contract=operator) is expected
            if arm == "e2m1-t2":
                floor = 256 if structure == "routed_moe" else 128
                assert cell["rungs_q256"] == list(range(floor, 1025, 64))
                entry = format_entry(family, contract)
                assert [q for q in range(128, 1026) if cell_covers_rung(cell, q, entry)] == list(range(floor, 1025))


@pytest.mark.parametrize(("arm", "rung"), zip(ARMS, (1024, 1088, 896)))
def test_parallel_lm_head(scope, contract, arm, rung):
    folder = FOLDER / (arm + "-lm-head")
    receipt = read(folder / "lm_head_receipt.json")
    config = read(folder / "config.json")
    assert config["tie_word_embeddings"] is config["text_config"]["tie_word_embeddings"] is False
    group, = (g for g in config["quantization_config"]["config_groups"].values() if "language_model.lm_head" in g["targets"])
    scheme = group["scheme"]
    assert (scheme["q256"], scheme["rows"], scheme["columns"]) == (rung, 248320, 2048)
    assert receipt["serving_image"] == scope["runtime_image"] and receipt["tessera_commit"] == scope["tessera_commit"]
    assert receipt["residency_after"]["lm_head_class"] == "ParallelLMHead"
    assert receipt["live_cuda_bytes"] == receipt["manifest_head_bytes"] > 0 and receipt["post_forward_delta_bytes"] == 0
    for regime, m, count in (("decode", 1, 4), ("batch", 4, 1)):
        trace = read(folder / f"route-{regime}.json")
        assert trace["platform"] == "sm_121" and trace["serving_source_sha256"] == scope["serving_source_sha256"]
        item, = trace["entries"]
        assert item["module_names"] == ["language_model.lm_head"] and item["unnamed_modules"] == item["dispatches_without_prefix"] == 0
        assert item["launches"] == len(receipt[regime + "_records"]) == count
        assert (item["kind"], item["shape"], item["contract"]) == ("dense", f"M{m}:N248320:K2048", scheme["activation_contract"])
        cell, = (c for c in contract["lane_eligibility"]["cells"]
                 if c["runtime"]["image"] == scope["runtime_image"] and c["structure"] == "dense"
                 and c["activation_contract"] == item["contract"] and c["regime"] == regime)
        launch, = cell["executes"]
        assert (item["symbol"], item["decoder"]) == (launch["symbol"], launch["decoder"])
        assert item["policy"] == scheme["family"] + ":resident" and rung in launch["rungs_q256"]
        for record in receipt[regime + "_records"]:
            assert record["state"] == "served" and record["reason"] is None
            assert all(record[k] == item[k] for k in ("kind", "shape", "contract", "policy", "symbol", "decoder"))
