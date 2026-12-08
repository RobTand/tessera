"""Replay Contract v83 Qwen4 TP1 multi-rung ladders, mixed-rung fused dispatches,
quantized untied ParallelLMHead serves, and #2426 Part 2 gfx1201 full-vocab KL."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import pytest

from tessera.serving.census import STRUCTURE_BY_RECORD_KIND, cell_launch_agreement, routed_group_problems
from tessera.serving.contract import (
    CENSUS_PHASE_REGIMES, PAYLOAD_FAMILY_BY_ROUTE, cell_covers_rung, cell_matches_runtime,
    cell_residency_modes, cell_runtime_id_suffix, derived_cell_run_tables, format_entry,
    load_serving_contract, validate_serving_contract,
)
from tessera.serving.scheme import moe_census_symbol_base, parse_eager_shape

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs/measurements/census/qwen4-35b-a3b-v83"
IMAGE = "192.168.1.107:5000/prismaquant/spark-vllm-nccl230@sha256:8bcb14650818f5daccea56b97d8d25193f1d7ecd2d4acbd3b79fb9be39ae5799"
BUILD = "legacy-toolchain/0.1.dev1+gdae9b505a/2.14.0+cu130"
PRIOR_IMAGE = "192.168.1.107:5000/prismaquant/spark-vllm-nccl230@sha256:f98fc1787151d4c4c4107dc6a43f416d8ea84276a55a9d39975ec80e7b853ca4"
ACCEPTED = ((IMAGE, BUILD), (IMAGE, None))
REFUSED = ((PRIOR_IMAGE, None), (PRIOR_IMAGE, BUILD), (None, BUILD), (IMAGE, BUILD + "/unknown"))

LADDER_ARMS = (
    ("bf16-ladder", "TESSERA_BF16", "bf16_unquantized",
     list(range(256, 3585, 128)), list(range(256, 2049, 128)),
     ("tessera::fused_window_dense", "native_fused_window_dense_bf16"),
     ("tessera.routed_fused.FusedRoutedWindowMoE.__call__", "native_routed_window_classes_bf16")),
    ("e4m3-t2-ladder", "TESSERA_FP8", "e4m3_per_row_unfloored_t2",
     sorted(set(range(256, 2049, 128)) | {1088}), [512, 768, 1024, 1280],
     ("tessera::fused_window_dense_t2", "native_fused_window_dense_e4m3mma_t2"),
     ("tessera::routed_regdirect_classes", "native_routed_regdirect_e4m3_t2")),
    ("e2m1-t2-ladder", "TESSERA_NVFP4", "e2m1_group16_ue4m3_dynamic_t2",
     list(range(128, 1025, 64)), list(range(128, 1025, 64)),
     ("tessera::fused_window_dense_e2m1_t2", "native_fused_window_dense_e2m1_t2"),
     ("tessera::routed_fused_window_e2m1_t2", "native_routed_fused_window_e2m1_t2")),
)

HEAD_ARMS = (
    ("bf16-lm-head", "TESSERA_BF16:resident", "bf16_unquantized", 1024,
     "tessera::fused_window_dense", "native_fused_window_dense_bf16"),
    ("e4m3-t2-lm-head", "TESSERA_FP8:resident", "e4m3_per_row_unfloored_t2", 1088,
     "tessera::fused_window_dense_t2", "native_fused_window_dense_e4m3mma_t2"),
    ("e2m1-t2-lm-head", "TESSERA_NVFP4:resident", "e2m1_group16_ue4m3_dynamic_t2", 896,
     "tessera::fused_window_dense_e2m1_t2", "native_fused_window_dense_e2m1_t2"),
)


def _read(path: Path):
    return json.loads(path.read_bytes())


@pytest.mark.parametrize("arm_spec", LADDER_ARMS, ids=lambda x: x[0])
def test_v83_ladder_arm_replays_uniform_rungs_and_mixed_rung_modules(arm_spec):
    arm, route, operator, want_dense_rungs, want_moe_rungs, dense_pair, moe_pair = arm_spec
    scope = _read(FOLDER / "scope.json")
    assert (scope["tp_size"], scope["ep"], scope["residency"], scope["execution_mode"], scope["graph_mode"]) == (
        1, False, "resident", "eager", "none")
    assert scope["runtime_image"] == IMAGE and scope["kernel_build"] == BUILD
    entry, = (row for row in scope["ladder_arms"] if row["arm"] == arm)
    folder = FOLDER / arm
    assert set(entry["sha256"]) == {"census.json", "census-trace.json", "config.json"}
    for fname, digest in entry["sha256"].items():
        assert hashlib.sha256((folder / fname).read_bytes()).hexdigest() == digest

    receipt = _read(folder / "census.json")
    trace = _read(folder / "census-trace.json")
    config = _read(folder / "config.json")
    assert receipt["checkpoint_sidecars"]["config.json"] == entry["sha256"]["config.json"]
    assert receipt["versions"]["tessera_commit"] == scope["tessera_commit"] == "5d683aa93ccb31cc09e1e7908bdee747da97a115"
    assert trace["serving_source_sha256"] == scope["serving_source_sha256"]
    assert (trace["rank"], trace["world_size"], trace["rank_conflict"]) == (0, 1, None)
    assert trace["platform"] == "sm_121"
    assert receipt["runtime"] == {"image": IMAGE, "execution_mode": "eager", "kernel_build": BUILD}
    assert (receipt["compiled"], receipt["verdict"], receipt["problems"], receipt["lane_refusals"]) == (
        False, "served", [], {})
    assert receipt["env"]["TESSERA_SERVE_MODE"] == "resident"
    assert receipt["engine_scope"] == {"language_model_only": True}
    assert receipt["prompt_tokens"] > 1

    mapping = receipt["declared_name_mapping"]
    groups = config["quantization_config"]["config_groups"].values()
    schemes = {mapping[target]: group["scheme"] for group in groups for target in group["targets"]}
    assert set(schemes) == set(mapping.values())

    uniform_dense, mixed_dense, uniform_moe, mixed_moe = {}, {}, {}, {}
    for owner, scheme in schemes.items():
        assert (scheme["family"], scheme["activation_contract"]) == (route, operator)
        if scheme["structure"] == "routed_moe":
            group_rungs = {k: v["q256"] for k, v in scheme["groups"].items()}
            if len(set(group_rungs.values())) > 1:
                mixed_moe[owner] = group_rungs
            else:
                uniform_moe[owner] = next(iter(group_rungs.values()))
        else:
            q = scheme["q256"]
            if isinstance(q, list):
                assert len(set(q)) > 1
                mixed_dense[owner] = q
            else:
                uniform_dense[owner] = q

    assert sorted(set(uniform_dense.values())) == want_dense_rungs
    assert sorted(set(uniform_moe.values())) == want_moe_rungs
    assert set(mixed_dense) == {
        "language_model.model.layers.0.mlp.shared_expert.gate_up_proj",
        "language_model.model.layers.3.self_attn.qkv_proj",
    }
    assert len(mixed_moe) == 1

    assert set(receipt["records"]) == set(CENSUS_PHASE_REGIMES)
    for phase, records in receipt["records"].items():
        assert set(records) == set(receipt["record_owner"][phase])
        assert Counter(receipt["record_owner"][phase].values()) == Counter(schemes.keys())
        for name, record in records.items():
            owner = receipt["record_owner"][phase][name]
            scheme = schemes[owner]
            assert (record["state"], record["contract"], record["policy"]) == ("served", operator, route + ":resident")
            m, n, k = parse_eager_shape(record["shape"])
            assert m == (1 if CENSUS_PHASE_REGIMES[phase] == "decode" else receipt["prompt_tokens"])
            if record["kind"] == "moe":
                assert (moe_census_symbol_base(record["symbol"]), record["decoder"]) == moe_pair
                assert set(record["routed_groups"]) == {"w13", "w2"}
                assert routed_group_problems(record, scheme, 1) == []
                for group, dims in (("w13", (256, 1024, 2048)), ("w2", (256, 2048, 512))):
                    observed = record["routed_groups"][group]
                    assert tuple(observed[x] for x in ("experts", "rows", "columns")) == dims
                scheme = scheme["groups"]["w13"]
            else:
                assert (record["symbol"], record["decoder"]) == dense_pair
            assert (n, k) == (scheme["rows"], scheme["columns"])

    contract = load_serving_contract()
    assert contract["fused_module"]["mixed_rung_receipt"] is True
    cells = contract["lane_eligibility"]["cells"]
    by_id = {cell["id"]: cell for cell in cells}
    for kind, uniform_map in (("dense", uniform_dense), ("moe", uniform_moe)):
        structure = STRUCTURE_BY_RECORD_KIND[kind]
        routed = structure == "routed_moe"
        phases = {
            phase: {
                name: record for name, record in records.items()
                if record["kind"] == kind and receipt["record_owner"][phase][name] in uniform_map
            }
            for phase, records in receipt["records"].items()
        }
        rungs = {
            name: uniform_map[receipt["record_owner"][phase][name]]
            for phase, records in phases.items() for name in records
        }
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
                assert detail["covered_by_cell"] == (len(uniform_map) if accepts else 0)
                if not accepts:
                    continue
                assert detail["unattested"] == detail["unsupported_records"] == 0
                cell_id, = detail["cells"]
                cell = by_id[cell_id]
                assert cell["runtime"]["image"] == IMAGE
                assert cell["runtime"]["kernel_build"] == BUILD
                assert cell_id.endswith(cell_runtime_id_suffix(cell))


def test_v83_qwen4_image_cells_match_exact_measured_rungs_and_continuous_coverage():
    contract = load_serving_contract()
    assert contract["contract_version"] >= 83
    expected = {
        ("TESSERA_BF16_K1", "bf16_unquantized", "dense"): list(range(256, 3585, 128)),
        ("TESSERA_BF16_K1", "bf16_unquantized", "routed_moe"): list(range(256, 2049, 128)),
        ("TESSERA_E4M3_K1", "e4m3_per_row_unfloored_t2", "dense"): sorted(set(range(256, 2049, 128)) | {1088}),
        ("TESSERA_E4M3_K1", "e4m3_per_row_unfloored_t2", "routed_moe"): [512, 768, 1024, 1280],
        ("TESSERA_E2M1_K2", "e2m1_group16_ue4m3_dynamic_t2", "dense"): list(range(128, 1025, 64)),
        ("TESSERA_E2M1_K2", "e2m1_group16_ue4m3_dynamic_t2", "routed_moe"): list(range(128, 1025, 64)),
        ("TESSERA_E4M3_K1", "fp8_per_token_dynamic", "dense"): [1024, 1088],
        ("TESSERA_E4M3_K1", "fp8_per_token_dynamic", "routed_moe"): [896, 1024],
        ("TESSERA_E2M1_K2", "e2m1_group16_ue4m3_static", "dense"): [896],
        ("TESSERA_E2M1_K2", "e2m1_group16_ue4m3_static", "routed_moe"): [896],
    }
    actual = {}
    for cell in contract["lane_eligibility"]["cells"]:
        if cell["runtime"]["image"] != IMAGE:
            continue
        key = (cell["family"], cell["activation_contract"], cell["structure"], cell["regime"])
        assert key not in actual
        assert cell["platform"] == "sm_121"
        assert cell["runtime"]["execution_modes"] == ["eager"]
        assert cell["runtime"]["kernel_build"] == BUILD
        assert cell["runtime"]["exact_image_only"] is True
        assert cell_residency_modes(cell) == ("resident",)
        for image, build in ACCEPTED + REFUSED:
            assert cell_matches_runtime(
                cell, image=image, kernel_build=build, execution_mode="eager",
                activation_contract=cell["activation_contract"]) is ((image, build) in ACCEPTED)
        entry = format_entry(cell["family"], contract)
        assert cell["run_tables"] == derived_cell_run_tables(cell, entry)
        actual[key] = cell["rungs_q256"]

    assert actual == {(*k, r): v for k, v in expected.items() for r in ("decode", "batch")}

    # Verify continuous coverage rules and exact fail-closed boundaries:
    by_key = {
        (c["family"], c["activation_contract"], c["structure"], c["regime"]): c
        for c in contract["lane_eligibility"]["cells"] if c["runtime"]["image"] == IMAGE
    }
    bf16_entry = format_entry("TESSERA_BF16_K1", contract)
    e4m3_entry = format_entry("TESSERA_E4M3_K1", contract)
    e2m1_entry = format_entry("TESSERA_E2M1_K2", contract)
    for regime in ("decode", "batch"):
        bf16_d = by_key[("TESSERA_BF16_K1", "bf16_unquantized", "dense", regime)]
        assert [q for q in range(256, 3586) if cell_covers_rung(bf16_d, q, bf16_entry)] == list(range(256, 3585))
        bf16_m = by_key[("TESSERA_BF16_K1", "bf16_unquantized", "routed_moe", regime)]
        assert [q for q in range(256, 3585) if cell_covers_rung(bf16_m, q, bf16_entry)] == list(range(256, 2049))
        e4m3_d = by_key[("TESSERA_E4M3_K1", "e4m3_per_row_unfloored_t2", "dense", regime)]
        assert [q for q in range(256, 2050) if cell_covers_rung(e4m3_d, q, e4m3_entry)] == list(range(256, 2049))
        e4m3_m = by_key[("TESSERA_E4M3_K1", "e4m3_per_row_unfloored_t2", "routed_moe", regime)]
        assert e4m3_m["run_tables"] == [[2], [3], [4], [5]]
        assert [q for q in range(256, 2049) if cell_covers_rung(e4m3_m, q, e4m3_entry)] == [512, 768, 1024, 1280]
        for structure in ("dense", "routed_moe"):
            e2m1_c = by_key[("TESSERA_E2M1_K2", "e2m1_group16_ue4m3_dynamic_t2", structure, regime)]
            assert [q for q in range(128, 1026) if cell_covers_rung(e2m1_c, q, e2m1_entry)] == list(range(128, 1025))


@pytest.mark.parametrize("head_spec", HEAD_ARMS, ids=lambda x: x[0])
def test_v83_lm_head_live_serves_attest_decode_and_batch_across_three_families(head_spec):
    arm, policy, operator, q256, symbol, decoder = head_spec
    scope = _read(FOLDER / "scope.json")
    entry, = (row for row in scope["lm_head_arms"] if row["arm"] == arm)
    folder = FOLDER / arm
    assert set(entry["sha256"]) == {"lm_head_receipt.json", "route-decode.json", "route-batch.json", "config.json"}
    for fname, digest in entry["sha256"].items():
        assert hashlib.sha256((folder / fname).read_bytes()).hexdigest() == digest

    receipt = _read(folder / "lm_head_receipt.json")
    dec_trace = _read(folder / "route-decode.json")
    bat_trace = _read(folder / "route-batch.json")
    config = _read(folder / "config.json")

    assert receipt["schema"] == "tessera.v83_lm_head_live_serve.v1"
    assert receipt["serving_image"] == IMAGE
    assert receipt["tessera_commit"] == scope["tessera_commit"]
    assert receipt["post_forward_delta_bytes"] == 0
    assert receipt["residency_after"]["lm_head_class"] == "ParallelLMHead"
    assert receipt["live_cuda_bytes"] > 0
    assert config.get("tie_word_embeddings") is False
    assert config["text_config"]["tie_word_embeddings"] is False

    for rec_key, min_count, want_shape in (
        ("decode_records", 4, "M1:N248320:K2048"),
        ("batch_records", 1, "M4:N248320:K2048"),
    ):
        recs = receipt[rec_key]
        assert len(recs) >= min_count, f"{arm}: {rec_key} count {len(recs)}"
        for rec in recs:
            assert rec["state"] == "served" and rec["reason"] is None, rec
            assert rec["kind"] == "dense" and rec["platform"] == "sm_121", rec
            assert rec["shape"] == want_shape, rec
            assert rec["policy"] == policy and rec["contract"] == operator, rec
            assert rec["symbol"] == symbol and rec["decoder"] == decoder, rec

    head_schemes = [
        group["scheme"]
        for group in config["quantization_config"]["config_groups"].values()
        if "lm_head" in group["targets"] or "language_model.lm_head" in group["targets"]
    ]
    assert len(head_schemes) == 1
    assert head_schemes[0]["q256"] == q256
    assert head_schemes[0]["activation_contract"] == operator
    assert (head_schemes[0]["rows"], head_schemes[0]["columns"]) == (248320, 2048)

    for trace, want_shape in ((dec_trace, "M1:N248320:K2048"), (bat_trace, "M4:N248320:K2048")):
        assert trace["platform"] == "sm_121"
        assert trace["serving_source_sha256"] == scope["serving_source_sha256"]
        assert len(trace["entries"]) == 1
        item = trace["entries"][0]
        assert item["shape"] == want_shape
        assert item["policy"] == policy
        assert item["contract"] == operator
        assert item["symbol"] == symbol
        assert item["decoder"] == decoder
        assert item["kind"] == "dense"
        assert item["module_names"] == ["language_model.lm_head"]
        assert item["unnamed_modules"] == 0 and item["dispatches_without_prefix"] == 0


_GFX1201_V82_BINDING = {
    "docs/measurements/served_kl/gfx1201-lfm25-2426-part2/bf16_r1024_kl_16f481d2b.json": (
        "experiments/results/lfm25_gfx1201_bf16_r1024_eager_census.json",
        "experiments/results/lfm25_gfx1201_bf16_r1024_config.json",
    ),
    "docs/measurements/served_kl/gfx1201-lfm25-2426-part2/fp8_t1_r1024_kl_16f481d2b.json": (
        "experiments/results/lfm25_gfx1201_fp8_t1_r1024_eager_census.json",
        "experiments/results/lfm25_gfx1201_fp8_t1_r1024_config.json",
    ),
    "docs/measurements/served_kl/gfx1201-lfm25-2426-part2/fp8_t2_r1024_kl_16f481d2b.json": (
        "experiments/results/lfm25_gfx1201_fp8_t2_r1024_eager_census.json",
        "experiments/results/lfm25_gfx1201_fp8_t2_r1024_config.json",
    ),
    "docs/measurements/served_kl/gfx1201-lfm25-2426-part2/nvfp4_t1_r896_kl_16f481d2b.json": (
        "experiments/results/lfm25_gfx1201_nvfp4_t1_r896_eager_census.json",
        "experiments/results/lfm25_gfx1201_nvfp4_t1_r896_config.json",
    ),
}


def test_v83_gfx1201_2426_part2_full_vocab_kl_receipts():
    contract = load_serving_contract()
    gfx_cells = [c for c in contract["lane_eligibility"]["cells"] if c["platform"] == "gfx1201"]
    assert len(gfx_cells) == 16
    seen_receipts = set()
    for cell in gfx_cells:
        if cell["regime"] == "decode":
            assert cell["evidence"]["grade"] == "route_only", cell["id"]
            assert cell["evidence"]["kl"] == [], cell["id"]
            continue
        assert cell["evidence"]["grade"] == "kl_full_vocab", cell["id"]
        entry, = cell["evidence"]["kl"]
        assert entry["kind"] == "full_vocab" and entry["top_k"] is None
        assert entry["regime"] == "batch" and entry["execution_modes"] == ["eager"]
        assert entry["q256"] in cell["rungs_q256"]
        receipt_path = ROOT / entry["receipt"]
        assert receipt_path.is_file(), entry["receipt"]
        seen_receipts.add(entry["receipt"])
        rec = _read(receipt_path)
        assert rec["schema"] == "tessera.served-kl/1"
        assert rec["status"] == "pass"
        assert rec["regime"] == "batch" and rec["execution_mode"] == "eager"
        assert rec["scoring_dtype"] == "float64"
        assert rec["positions"] == 4088
        assert rec["runtime"]["platform"] == "gfx1201"
        assert rec["runtime"]["image"] == cell["runtime"]["image"]
        assert rec["pricing_audit"]["exact_match_all_modules"] is True
        assert rec["pricing_audit"]["total_delta_bytes"] == 0
        assert rec["routes"]["fallback_count"] == 0
        assert math.isfinite(rec["kl_teacher_to_student"]["mean"]) and rec["kl_teacher_to_student"]["mean"] >= 0.0
        # Bind scored checkpoint config & manifest digests to the v82 census and declared rung:
        v82_census_rel, v82_config_rel = _GFX1201_V82_BINDING[entry["receipt"]]
        v82_census = _read(ROOT / v82_census_rel)
        v82_config_raw = (ROOT / v82_config_rel).read_bytes()
        assert rec["checkpoint"]["config_sha256"] == hashlib.sha256(v82_config_raw).hexdigest()
        assert rec["checkpoint"]["config_sha256"] == v82_census["checkpoint_sidecars"]["config.json"]
        assert rec["checkpoint"]["manifest_sha256"] == v82_census["checkpoint_sidecars"]["tessera_serving_manifest.json"]
        v82_config = json.loads(v82_config_raw)
        struct_schemes = [
            group["scheme"]
            for group in v82_config["quantization_config"]["config_groups"].values()
            if group["scheme"]["structure"] == cell["structure"]
        ]
        assert struct_schemes
        for scheme in struct_schemes:
            assert scheme["activation_contract"] == cell["activation_contract"]
            if cell["structure"] == "routed_moe":
                assert {g["q256"] for g in scheme["groups"].values()} == {entry["q256"]}
            else:
                assert scheme["q256"] == entry["q256"]
        route_sec = rec["routes"][cell["structure"]]
        assert route_sec["platforms"] == ["gfx1201"] and route_sec["states"] == ["served"]
        want_pairs = {(e["symbol"], e["decoder"]) for e in cell["executes"]}
        got_pairs = set(zip(route_sec["symbols"], route_sec["decoders"]))
        assert got_pairs == want_pairs
    assert len(seen_receipts) == 4


def test_a_qwen4_full_replay_sibling_pair_validates_and_joins_capture_records(monkeypatch):
    """tessera#702 (Option A): the shape of what the minting PR publishes, on CPU.

    BF16 dense decode and batch siblings of the v83 cells, ``["compiled"]`` and
    ``full_replay``, each citing a compiled graph_equality record (the batch one
    covers the M = 2 MTP replays), pass the real validator once compiled scoped
    receipts exist, and a capture-time record joins them through the census rule.
    The receipt rows here are stand-ins: the minting PR adds the real ones.
    """
    contract = load_serving_contract()
    cells = contract["lane_eligibility"]["cells"]
    eager = {c["regime"]: c for c in cells
             if (c["platform"], c["family"], c["structure"]) == ("sm_121", "TESSERA_BF16_K1", "dense")
             and c["runtime"]["image"] == IMAGE and c["runtime"]["execution_modes"] == ["eager"]}
    assert set(eager) == {"decode", "batch"}
    receipt = "docs/measurements/graph-equals-eager/qwen4-35b-a3b/receipt.json"
    for regime, cell in eager.items():
        sibling = copy.deepcopy(cell)
        sibling["runtime"].update(execution_modes=["compiled"], graph_mode="full_replay")
        sibling["id"] = (cell["id"].removesuffix(cell_runtime_id_suffix(cell)) + "_full_replay"
                         + cell_runtime_id_suffix(sibling))
        sibling["evidence"] = {**cell["evidence"], "grade": "route_only", "kl": [
            {"kind": "graph_equality", "top_k": None, "regime": regime,
             "execution_modes": ["compiled"], "receipt": receipt}]}
        cells.append(sibling)
    import tessera.serving.contract as contract_module
    rows = contract_module._SCOPED_EXECUTION_RECEIPTS
    compiled = tuple({**row, "execution_modes": ("compiled",), "graph_mode": "full_replay"}
                     for row in rows if row.get("image") == IMAGE
                     and row["family"] == "TESSERA_BF16_K1" and row["structure"] == "dense")
    assert compiled
    monkeypatch.setattr(contract_module, "_SCOPED_EXECUTION_RECEIPTS", rows + compiled)
    validate_serving_contract(contract)

    kind = next(k for k, v in STRUCTURE_BY_RECORD_KIND.items() if v == "dense")
    rung = eager["decode"]["rungs_q256"][0]

    def record(m):
        return {"kind": kind, "policy": "TESSERA_BF16:resident", "contract": "bf16_unquantized",
                "symbol": "tessera::fused_window_dense", "decoder": "native_fused_window_dense_bf16",
                "shape": f"M{m}:N2048:K2048", "state": "served"}

    phase_of = {regime: phase for phase, regime in CENSUS_PHASE_REGIMES.items()}
    block, problems = cell_launch_agreement(
        {phase_of["batch"]: {"m.proj": record(64)}, phase_of["decode"]: {"m.proj": record(1)}},
        cells=cells, phase_regimes=dict(CENSUS_PHASE_REGIMES), platform="sm_121",
        rungs_by_module={"m.proj": rung}, families_by_route=PAYLOAD_FAMILY_BY_ROUTE,
        structure="dense", runtime_image=IMAGE, execution_mode="compiled", kernel_build=BUILD,
        graph_mode="full_replay", formats=contract["formats"])
    assert problems == [] and block["agrees"] is True
    assert {p["covered_by_cell"] for p in block["phases"].values()} == {1}

    # PRI-11: the batch sibling without its compiled record is refused.
    cells[-1]["evidence"] = {**cells[-1]["evidence"], "kl": []}
    with pytest.raises(ValueError, match="compiled scope but no compiled evidence"):
        validate_serving_contract(contract)
