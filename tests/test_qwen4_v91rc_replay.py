"""Replay the Qwen4 TP1 census and construction receipts for the v91 staging RC image."""
from collections import Counter, defaultdict
import hashlib

import pytest

from _qwen4_tp1_replay import ROOT, check_parallel_lm_head, read
from tessera.serving.census import decoder_histogram, phase_histogram, routed_group_problems
from tessera.serving.contract import (
    CENSUS_PHASE_REGIMES, PAYLOAD_FAMILY_BY_ROUTE, cell_covers_rung, cell_matches_runtime,
    construction_entry_from_receipt, format_entry, load_serving_contract,
)
from tessera.serving.scheme import moe_census_symbol_base

FOLDER = ROOT / "docs/measurements/census/qwen4-35b-a3b-v91rc"
PRIOR_SCOPE = ROOT / "docs/measurements/census/qwen4-35b-a3b-v89/scope.json"
SCOPE_SHA256 = "56bbfdc29c1a5bf64a157bf8be69e875785fdc31d38dc8254ae6aadc0dae116b"
EXPECTED_CELL_KEYS = {
    (family, structure, operator, regime)
    for family, structure, operator in (
        ("TESSERA_BF16_K1", "dense", "bf16_unquantized"),
        ("TESSERA_BF16_K1", "routed_moe", "bf16_unquantized"),
        ("TESSERA_E4M3_K1", "dense", "fp8_per_token_dynamic"),
        ("TESSERA_E4M3_K1", "dense", "e4m3_per_row_unfloored_t2"),
    )
    for regime in ("decode", "batch")
}
EXPECTED_MX_PROBES = {
    "language_model.model.layers.24.linear_attn.out_proj": (
        "fp8_per_token_dynamic", 128, "native_fused_window_dense_e4m3mma",
    ),
    "language_model.model.layers.25.linear_attn.out_proj": (
        "fp8_per_token_dynamic", 256, "native_fused_window_dense_e4m3mma",
    ),
    "language_model.model.layers.26.linear_attn.out_proj": (
        "e4m3_per_row_unfloored_t2", 128, "native_fused_window_dense_e4m3mma_t2",
    ),
    "language_model.model.layers.28.linear_attn.out_proj": (
        "e4m3_per_row_unfloored_t2", 256, "native_fused_window_dense_e4m3mma_t2",
    ),
}
E4M3_DENSE_RUNGS = sorted(set(range(256, 2049, 128)) | {1088})


@pytest.fixture(scope="module")
def scope():
    path = FOLDER / "scope.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SCOPE_SHA256
    return read(path)


@pytest.fixture(scope="module")
def contract():
    return load_serving_contract()


def test_packet_and_construction(scope, contract):
    assert contract["contract_version"] >= 89
    assert {row["arm"] for row in scope["ladder_arms"]} == {"bf16-ladder", "e4m3-dense-ladder"}
    assert {row["arm"] for row in scope["lm_head_arms"]} == {"bf16-lm-head"}
    for key, files in (
        ("ladder_arms", {"config.json", "census.json", "census-trace.json"}),
        ("lm_head_arms", {"config.json", "lm_head_receipt.json", "route-decode.json", "route-batch.json"}),
    ):
        for row in scope[key]:
            assert set(row["sha256"]) == files
            for name, expected in row["sha256"].items():
                assert hashlib.sha256((FOLDER / row["arm"] / name).read_bytes()).hexdigest() == expected

    entries = {entry["architecture"]: entry for entry in contract["construction"]["architectures"]}
    assert {row["architecture"] for row in scope["construction_censuses"]} == {
        "Qwen4MoeForConditionalGeneration", "Qwen4ExpMTP",
    }
    for row in scope["construction_censuses"]:
        path = ROOT / "docs/measurements/construction" / row["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        entry = construction_entry_from_receipt(read(path))
        assert entry["architecture"] == row["architecture"]
        assert entry["runtime"]["image"] == scope["runtime_image"]
        expected = {**entry, "receipt": path.relative_to(ROOT).as_posix()}
        assert entries[entry["architecture"]] == expected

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


def test_pruned_cell_roster(scope, contract):
    cells = [c for c in contract["lane_eligibility"]["cells"] if c["runtime"]["image"] == scope["runtime_image"]]
    assert len(cells) == 8
    keys = {(c["family"], c["structure"], c["activation_contract"], c["regime"]) for c in cells}
    assert keys == EXPECTED_CELL_KEYS
    for cell in cells:
        assert cell["platform"] == "sm_121"
        assert cell["evidence"]["grade"] == "route_only"


@pytest.mark.parametrize("arm", ("bf16-ladder", "e4m3-dense-ladder"))
def test_ladder(scope, contract, arm):
    arm_dir = FOLDER / arm
    receipt, trace, config = (read(arm_dir / name) for name in ("census.json", "census-trace.json", "config.json"))
    assert (receipt["verdict"], receipt["problems"], receipt["lane_refusals"], receipt["compiled"]) == (
        "served", [], {}, False,
    )
    assert (trace["rank"], trace["world_size"], trace["rank_conflict"], trace["platform"]) == (0, 1, None, "sm_121")
    assert trace["serving_source_sha256"] == scope["serving_source_sha256"]
    assert receipt["versions"]["tessera"] == "1.89.0"
    assert receipt["versions"]["tessera_commit"] == scope["tessera_commit"]
    assert receipt["runtime"] == {
        "image": scope["runtime_image"], "kernel_build": scope["kernel_build"], "execution_mode": "eager",
    }
    assert receipt["checkpoint_sidecars"]["config.json"] == hashlib.sha256((arm_dir / "config.json").read_bytes()).hexdigest()
    row, = (r for r in scope["ladder_arms"] if r["arm"] == arm)
    assert receipt["checkpoint_identity"]["tessera_serving_manifest_sha256"] == row["wire"]["manifest_sha256"]
    assert receipt["env"]["TESSERA_SERVE_MODE"] == "resident"

    mapping = receipt["declared_name_mapping"]
    schemes = {
        mapping[name]: group["scheme"]
        for group in config["quantization_config"]["config_groups"].values()
        for name in group["targets"]
    }
    traced = {(item["shape"], item["symbol"], item["decoder"], owner) for item in trace["entries"] for owner in item["module_names"]}
    image = scope["runtime_image"]
    prior_image = read(PRIOR_SCOPE)["runtime_image"]
    cells = [c for c in contract["lane_eligibility"]["cells"] if c["runtime"]["image"] == image]
    assert len(cells) == 8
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
        mx_seen = {}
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
                if scheme.get("scale_group_k") is not None:
                    assert rungs == [1024]
                    mx_seen[owner] = (scheme["activation_contract"], scheme["scale_group_k"], record["decoder"])
            if len(set(rungs)) == 1:
                launches[PAYLOAD_FAMILY_BY_ROUTE[scheme["family"]], structure, record["contract"], symbol, record["decoder"]].add(rungs[0])
            else:
                mixed[structure][owner] = rungs

        assert set(mixed["dense"]) == {
            "language_model.model.layers.0.mlp.shared_expert.gate_up_proj",
            "language_model.model.layers.3.self_attn.qkv_proj",
        }
        if arm == "bf16-ladder":
            assert list(mixed["routed_moe"].values()) == [[768, 1024]]
            assert {key[1] for key in launches} == {"dense", "routed_moe"}
            assert mx_seen == {}
        else:
            assert mixed["routed_moe"] == {}
            assert {key[1] for key in launches} == {"dense"}
            assert mx_seen == EXPECTED_MX_PROBES

        for (family, structure, operator, symbol, decoder), rungs in launches.items():
            cell, = (
                c for c in cells
                if (c["family"], c["structure"], c["activation_contract"], c["regime"])
                == (family, structure, operator, regime)
            )
            assert cell["platform"] == trace["platform"]
            assert cell["requires_serve_flags"] == ["TESSERA_SERVE_MODE=resident"]
            assert cell["evidence"]["grade"] == "route_only"
            assert cell["rungs_q256"] == sorted(rungs)
            assert cell["executes"] == [{"symbol": symbol, "decoder": decoder, "rungs_q256": sorted(rungs)}]
            assert cell["runtime"] == {
                **{k: receipt["versions"][k] for k in ("vllm", "torch", "tessera_commit")},
                "image": image, "kernel_build": scope["kernel_build"], "execution_modes": ["eager"], "graph_mode": "none",
                "serving_source_sha256": trace["serving_source_sha256"], "exact_image_only": True, "must_understand": ["exact_image_only"],
            }
            for candidate, expected in ((image, True), (prior_image, False), (None, False)):
                assert cell_matches_runtime(
                    cell, image=candidate, kernel_build=scope["kernel_build"],
                    execution_mode="eager", activation_contract=operator,
                ) is expected
            entry = format_entry(family, contract)
            if arm == "bf16-ladder":
                want = list(range(256, 3585, 128)) if structure == "dense" else list(range(256, 2049, 128))
                assert cell["rungs_q256"] == want
                assert all(cell_covers_rung(cell, q, entry) for q in want)
            else:
                assert cell["rungs_q256"] == E4M3_DENSE_RUNGS
                assert [q for q in range(256, 2049) if cell_covers_rung(cell, q, entry)] == list(range(256, 2049))


def test_parallel_lm_head(scope, contract):
    check_parallel_lm_head(FOLDER / "bf16-lm-head", scope, contract, 1024)
