"""Replay each Qwen4 TP1 census against the accepted and refused runtime scopes."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import pytest

from experiments.moe_greedy_smoke import classify
from experiments.step4_route_qualification import qualify_dispatch
from tessera.serving.census import STRUCTURE_BY_RECORD_KIND, cell_launch_agreement, routed_group_problems
from tessera.serving.contract import (
    CENSUS_PHASE_REGIMES, PAYLOAD_FAMILY_BY_ROUTE, cell_runtime_id_suffix,
    cell_matches_runtime, load_serving_contract,
)
from tessera.serving.scheme import moe_census_symbol_base, parse_eager_shape

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs/measurements/census/qwen4-35b-a3b-v81"
CONSTRUCTION = ROOT / "docs/measurements/construction/qwen4-35b-a3b-qwen4-5774.json"
IMAGE = "192.168.1.107:5000/prismaquant/spark-vllm-nccl230@sha256:8bcb14650818f5daccea56b97d8d25193f1d7ecd2d4acbd3b79fb9be39ae5799"
BUILD = "legacy-toolchain/0.1.dev1+gdae9b505a/2.14.0+cu130"

FAILED_IMAGE = "192.168.1.107:5000/prismaquant/spark-vllm-nccl230@sha256:5aa81fd858074bd8d978e7244e92b49fc17929090cc37d50f82306b8f5ea84ef"
PRIOR_IMAGE = "192.168.1.107:5000/prismaquant/spark-vllm-nccl230@sha256:f98fc1787151d4c4c4107dc6a43f416d8ea84276a55a9d39975ec80e7b853ca4"
ACCEPTED = ((IMAGE, BUILD), (IMAGE, None))
REFUSED = ((FAILED_IMAGE, None), (FAILED_IMAGE, BUILD), (PRIOR_IMAGE, None), (PRIOR_IMAGE, BUILD),
           (None, BUILD), (IMAGE, BUILD + "/unknown"))

# These seven combinations are the requested campaign.
ROWS = [
    ("TESSERA_BF16", "bf16_unquantized", 1024, 1024),
    ("TESSERA_FP8", "fp8_per_token_dynamic", 1024, 1024),
    ("TESSERA_NVFP4", "e2m1_group16_ue4m3_static", 896, 896),
    ("TESSERA_FP8", "e4m3_per_row_unfloored_t2", 1024, 1024),
    ("TESSERA_NVFP4", "e2m1_group16_ue4m3_dynamic_t2", 896, 896),
    ("TESSERA_FP8", "fp8_per_token_dynamic", 1088, 896),
    ("TESSERA_FP8", "e4m3_per_row_unfloored_t2", 1088, 1024),
]


def read(path):
    return json.loads(path.read_bytes())


def measured(row):
    scope = read(FOLDER / "scope.json")
    assert (scope["tp_size"], scope["ep"], scope["residency"], scope["execution_mode"], scope["graph_mode"]) == (
        1, False, "resident", "eager", "none")
    assert scope["runtime_image"] == IMAGE and scope["kernel_build"] == BUILD
    arm, = (a for a in scope["rows"] if a["row"] == row)
    files = {"census.json", "census-trace.json", "config.json", "smoke.json"}
    if row in (1, 2, 4):
        files.add("prefix-logits.json")
    assert arm["sha256"].keys() == files
    folder = FOLDER / f"row-{row}"
    paths = {name: folder / name for name in files}
    for name, digest in arm["sha256"].items():
        assert hashlib.sha256(paths[name].read_bytes()).hexdigest() == digest
    receipt = read(paths["census.json"])
    trace = read(paths["census-trace.json"])
    smoke = read(paths["smoke.json"])
    assert receipt["versions"]["tessera_commit"] == scope["tessera_commit"] == "5d683aa93ccb31cc09e1e7908bdee747da97a115"
    assert trace["serving_source_sha256"] == scope["serving_source_sha256"]
    assert classify(smoke["canonical_token_ids"])["status"] == arm["smoke_classification"]
    if row in (1, 2, 4):
        prefix = read(paths["prefix-logits.json"])
        assert (prefix["row"], prefix["mode"], prefix["prefix"]) == (
            row, "raw_logits", "The capital of France is Paris. The capital of")
        logits = [token["logit"] for token in prefix["top_tokens"]]
        assert len(logits) >= 2 and all(map(math.isfinite, logits))
        assert logits == sorted(logits, reverse=True)
        assert prefix["top_two_margin"] == logits[0] - logits[1]
        assert any(token["id"] == prefix["greedy_token"] and token["logit"] == logits[0]
                   for token in prefix["top_tokens"])
    return receipt, trace, read(paths["config.json"]), smoke


@pytest.mark.parametrize("row", range(1, 8))
def test_qwen4_rank_zero_replays_every_owner(row):
    route, operator, dense_rung, routed_rung = ROWS[row - 1]
    receipt, trace, config, smoke = measured(row)
    selection = read(CONSTRUCTION)["selection"]
    owners = set(selection["targets"])
    mapping = receipt["declared_name_mapping"]
    groups = config["quantization_config"]["config_groups"].values()
    schemes = {mapping[target]: group["scheme"] for group in groups for target in group["targets"]}
    assert set(schemes) == owners == set(mapping.values())
    assert len(owners) == 231
    assert (trace["rank"], trace["world_size"], trace["rank_conflict"]) == (0, 1, None)
    assert receipt["runtime"] == {"image":IMAGE,"execution_mode":"eager","kernel_build":BUILD}
    assert (receipt["compiled"], receipt["verdict"], receipt["problems"], receipt["lane_refusals"]) == (False,"served",[],{})
    assert receipt["env"]["TESSERA_SERVE_MODE"] == "resident"
    assert trace["platform"] == "sm_121"
    assert receipt["engine_scope"] == {"language_model_only": True}
    assert receipt["engine_backends"] == {"tokenizer":"/model/tokenizer-compat","tokenizer_mode":"hf",
                                         "moe_backend":"triton","engram_config":{"disk_offload":True}}
    assert smoke["prompt"] == "The capital of France is"
    assert smoke["text"].strip() and smoke["token_ids"] and smoke["canonical_token_ids"]
    kinds = {"dense": [], "moe":[]}
    for owner, scheme in schemes.items():
        routed = scheme["structure"] == "routed_moe"
        kinds["moe" if routed else "dense"].append(owner)
        if routed:
            assert all(group["q256"] == routed_rung for group in scheme["groups"].values())
        else:
            assert scheme["q256"] == dense_rung
        assert (scheme["family"], scheme["activation_contract"]) == (route,operator)
    assert [len(kinds[k]) for k in ("dense","moe")] == [191,40]
    roster = {route:{"activation_contract":operator, "count":231,"names":sorted(owners),
                     "kinds":{k:{"names":sorted(v),"count":len(v)} for k,v in kinds.items()}}}
    dispatch = qualify_dispatch(trace, mode="resident", expected_modules=roster)
    assert set(dispatch[route]["kinds"]) == set(kinds)
    assert set(receipt["records"]) == set(CENSUS_PHASE_REGIMES)
    for phase, records in receipt["records"].items():
        assert Counter(receipt["record_owner"][phase].values()) == Counter(owners)
        for name, record in records.items():
            scheme = schemes[receipt["record_owner"][phase][name]]
            assert (record["state"],record["contract"],record["policy"]) == ("served",operator,route+":resident")
            m,n,k = parse_eager_shape(record["shape"])
            assert m == (1 if CENSUS_PHASE_REGIMES[phase] == "decode" else receipt["prompt_tokens"])
            if record["kind"] == "moe":
                assert set(record["routed_groups"]) == {"w13","w2"}
                assert routed_group_problems(record,scheme,1) == []
                for group, dims in (("w13",(256,1024,2048)),("w2",(256,2048,512))):
                    observed = record["routed_groups"][group]
                    assert tuple(observed[x] for x in ("experts","rows","columns")) == dims
                scheme = scheme["groups"]["w13"]
            assert (n,k) == (scheme["rows"],scheme["columns"])
    assert receipt["prompt_tokens"] > 1
    cells = load_serving_contract()["lane_eligibility"]["cells"]
    by_id = {cell["id"]: cell for cell in cells}
    for kind, owners in kinds.items():
        structure = STRUCTURE_BY_RECORD_KIND[kind]
        routed = structure == "routed_moe"
        phases = {phase: {name: record for name, record in records.items() if record["kind"] == kind}
                  for phase, records in receipt["records"].items()}
        rungs = {name: routed_rung if routed else dense_rung for records in phases.values() for name in records}
        for image, build in ACCEPTED + REFUSED:
            agreement, problems = cell_launch_agreement(
                phases, cells=cells, phase_regimes=CENSUS_PHASE_REGIMES, platform="sm_121",
                rungs_by_module=rungs, families_by_route=PAYLOAD_FAMILY_BY_ROUTE, structure=structure,
                symbol_alias=moe_census_symbol_base if routed else None,
                runtime_image=image, kernel_build=build, execution_mode="eager")
            assert problems == []
            accepts = (image, build) in ACCEPTED
            assert agreement["agrees"] is (True if accepts else None), agreement
            for detail in agreement["phases"].values():
                assert detail["covered_by_cell"] == (len(owners) if accepts else 0)
                if not accepts:
                    continue
                assert detail["unattested"] == detail["unsupported_records"] == 0
                cell_id, = detail["cells"]
                cell = by_id[cell_id]
                assert cell["runtime"]["image"] == IMAGE
                assert cell["runtime"]["kernel_build"] == BUILD
                assert cell["runtime"]["tessera_commit"] == receipt["versions"]["tessera_commit"]
                assert cell["runtime"]["serving_source_sha256"] == trace["serving_source_sha256"]
                assert cell_id.endswith(cell_runtime_id_suffix(cell))
                smoke_evidence = cell["evidence"]["smoke"]
                scored = read(ROOT / smoke_evidence["receipt"])
                assert smoke_evidence["status"] == classify(scored["canonical_token_ids"])["status"]


def test_qwen4_image_qualifies_only_its_measured_run_tables():
    from collections import defaultdict
    from tessera.serving.contract import cell_residency_modes

    expected = defaultdict(set)
    for route, operator, dense_rung, routed_rung in ROWS:
        for structure, rung in (("dense", dense_rung), ("routed_moe", routed_rung)):
            for regime in ("decode", "batch"):
                expected[PAYLOAD_FAMILY_BY_ROUTE[route], operator, structure, regime].add(rung)
    actual = {}
    for cell in load_serving_contract()["lane_eligibility"]["cells"]:
        if cell["runtime"]["image"] != IMAGE:
            continue
        key = cell["family"], cell["activation_contract"], cell["structure"], cell["regime"]
        assert key not in actual
        assert cell["platform"] == "sm_121"
        assert cell["runtime"]["execution_modes"] == ["eager"]
        assert cell["runtime"]["kernel_build"] == BUILD
        assert cell["runtime"]["exact_image_only"] is True
        assert cell["runtime"]["must_understand"] == ["exact_image_only"]
        for image, build in ACCEPTED + REFUSED:
            matches = cell_matches_runtime(cell, image=image, kernel_build=build, execution_mode="eager",
                                           activation_contract=cell["activation_contract"])
            assert matches is ((image, build) in ACCEPTED)
        assert cell["runtime"]["graph_mode"] == "none"
        assert cell_residency_modes(cell) == ("resident",)
        assert cell["qualification"] == "device_qualified"
        assert cell["evidence"]["grade"] == "route_only"
        assert cell["evidence"]["kl"] == []
        actual[key] = set(cell["rungs_q256"])
    assert set(actual) == set(expected)
    # Contract v83 widens the BF16, E4M3 T2, and E2M1 T2 cells to their full
    # multi-rung ladders (pinned to exact equality by test_qwen4_v83_replay.py);
    # every v81 rung remains covered and the static/T1 cells remain unchanged.
    v83_widened_operators = {
        "bf16_unquantized", "e4m3_per_row_unfloored_t2", "e2m1_group16_ue4m3_dynamic_t2",
    }
    for key, v81_rungs in expected.items():
        if key[1] in v83_widened_operators:
            assert v81_rungs <= actual[key], (key, v81_rungs, actual[key])
        else:
            assert actual[key] == v81_rungs, (key, v81_rungs, actual[key])
