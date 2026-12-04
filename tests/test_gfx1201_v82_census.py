"""Bind the Contract v82 gfx1201 cells to their LFM2.5-8B-A1B eager route censuses (#2422)."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from tessera.serving.contract import (
    CENSUS_PHASE_REGIMES, PAYLOAD_FAMILY_BY_ROUTE, _SCOPED_EXECUTION_RECEIPTS,
    cell_activation_contract, load_serving_contract, validate_serving_contract,
)

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("gfx1201_census", ROOT / "tools/tessera_route_census.py")
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)
ROWS = [row for row in _SCOPED_EXECUTION_RECEIPTS if row["platform"] == "gfx1201"]
RECEIPTS = sorted({row["receipt"] for row in ROWS})
#: Each census's checkpoint config, by literal path so the BUILD generator sees the data.
CONFIGS = {
    "experiments/results/lfm25_gfx1201_bf16_r1024_eager_census.json":
        "experiments/results/lfm25_gfx1201_bf16_r1024_config.json",
    "experiments/results/lfm25_gfx1201_fp8_t1_r1024_eager_census.json":
        "experiments/results/lfm25_gfx1201_fp8_t1_r1024_config.json",
    "experiments/results/lfm25_gfx1201_fp8_t2_r1024_eager_census.json":
        "experiments/results/lfm25_gfx1201_fp8_t2_r1024_config.json",
    "experiments/results/lfm25_gfx1201_nvfp4_t1_r896_eager_census.json":
        "experiments/results/lfm25_gfx1201_nvfp4_t1_r896_config.json",
}


@pytest.fixture(scope="module")
def contract():
    return load_serving_contract()


def test_every_scoped_census_names_its_config():
    assert set(CONFIGS) == set(RECEIPTS)


def test_every_gfx1201_cell_is_scoped_by_a_census_and_every_scope_mints_cells(contract):
    cells = [c for c in contract["lane_eligibility"]["cells"] if c["platform"] == "gfx1201"]
    key = lambda c: (c["family"], c["structure"], cell_activation_contract(c), c["runtime"]["image"])
    scoped = {(r["family"], r["structure"], r["activation_contract"], r["image"]) for r in ROWS}
    assert cells and {key(c) for c in cells} == scoped
    # Exactly one cell for each scoped (row, regime).
    minted = sorted((*key(c), c["regime"]) for c in cells)
    assert minted == sorted((r["family"], r["structure"], r["activation_contract"], r["image"], regime)
                            for r in ROWS for regime in r["regimes"])
    assert contract["lane_eligibility"]["platforms"]["gfx1201"]["serve_image"] == ROWS[0]["image"]


@pytest.mark.parametrize("path", RECEIPTS)
def test_census_is_served_on_gfx1201_and_agrees_with_its_cells(path, contract):
    receipt = json.loads((ROOT / path).read_text())
    config_raw = (ROOT / CONFIGS[path]).read_bytes()
    assert hashlib.sha256(config_raw).hexdigest() == receipt["checkpoint_sidecars"]["config.json"]
    rows = [row for row in ROWS if row["receipt"] == path]
    image = {row["image"] for row in rows}.pop()
    assert receipt["verdict"] == "served" and receipt["problems"] == []
    assert receipt["runtime"] == {"image": image, "execution_mode": "eager"}
    assert receipt["device"]["platform_token"] == "gfx1201" and receipt["lane_refusals"] == {}
    assert receipt["env"]["TESSERA_SERVE_MODE"] == "resident"
    # The cells' toolchain is the one the census reported, not a transcription.
    scoped = [c for c in contract["lane_eligibility"]["cells"] if c["platform"] == "gfx1201"
              and c["runtime"]["image"] == image and any(
                  (c["family"], c["structure"]) == (r["family"], r["structure"])
                  and cell_activation_contract(c) == r["activation_contract"] for r in rows)]
    assert scoped and {(c["runtime"]["vllm"], c["runtime"]["torch"]) for c in scoped} == {
        (receipt["versions"]["vllm"], receipt["versions"]["torch"])}
    assert set(receipt["records"]) == set(CENSUS_PHASE_REGIMES)
    decoders = {row["pair"][1] for row in rows}
    for name, phase in receipt["decoder_coverage"]["phases"].items():
        assert set(phase["decoders"]) == decoders and sum(phase["decoders"].values()) == phase["modules"]
        # Every declared module was recorded in this phase, so agreement below covers them all.
        assert phase["modules"] == len(receipt["records"][name]) == len(receipt["declared_name_mapping"])
    groups = json.loads(config_raw)["quantization_config"]["config_groups"]
    rungs = {receipt["declared_name_mapping"].get(t, t): TOOL.declared_rung(g["scheme"])
             for g in groups.values() for t in g["targets"]}
    assert set(rungs.values()) == {r for row in rows for r in row["rungs_q256"]}
    block, problems = TOOL.all_structure_agreement(
        receipt["records"], cells=contract["lane_eligibility"]["cells"],
        phase_regimes=CENSUS_PHASE_REGIMES, platform="gfx1201", declared_rungs=rungs,
        record_owners=receipt["record_owner"], families_by_route=PAYLOAD_FAMILY_BY_ROUTE,
        runtime_image=image, execution_mode="eager")
    assert problems == [] and block["agrees"] is True


def test_a_census_on_gfx1201_does_not_qualify_the_pairs_on_gfx1151(contract):
    """The pairs left EXPERIMENTAL_LAUNCHES with no platform axis; the receipts did not.

    A gfx1151 twin of a v82 cell, with gfx1151 otherwise made to back it, is refused
    on its executes: no scoped receipt on gfx1151 admits the pair.
    """
    payload = copy.deepcopy(contract)
    source = next(c for c in payload["lane_eligibility"]["cells"] if c["platform"] == "gfx1201"
                  and c["family"] == "TESSERA_BF16_K1" and c["structure"] == "dense")
    twin = copy.deepcopy(source)
    identity = "gfx1151.wmma.ones_complement.v1:bf16"
    twin.update(id=source["id"].replace("gfx1201", "gfx1151"), platform="gfx1151",
                arithmetic_identity=identity)
    twin["evidence"]["arithmetic"]["silicon_receipt"]["arithmetic_identity"] = identity
    payload["lane_eligibility"]["platforms"]["gfx1151"]["serve_image"] = source["runtime"]["image"]
    payload["lane_eligibility"]["cells"].append(twin)
    with pytest.raises(ValueError, match=r"executes is .*rdna_regdirect_dense_bf16.* qualification records admit \[\]"):
        validate_serving_contract(payload)
