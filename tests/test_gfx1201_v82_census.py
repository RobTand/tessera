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
    _check_receipt(path, receipt, contract)


def _check_receipt(path, receipt, contract):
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
    mapping = receipt["declared_name_mapping"]
    schemes = {target: group["scheme"] for group in groups.values() for target in group["targets"]}
    assert mapping.keys() == schemes.keys()
    owners = {module + (".routed_experts" if schemes[target]["structure"] == "routed_moe" else ""): module
              for target, module in mapping.items()}
    for phase in CENSUS_PHASE_REGIMES:
        assert receipt["record_owner"][phase] == owners, f"{phase} owner membership"
        assert receipt["records"][phase].keys() == owners.keys()
    rungs = {mapping[target]: TOOL.declared_rung(scheme) for target, scheme in schemes.items()}
    assert set(rungs.values()) == {r for row in rows for r in row["rungs_q256"]}
    lookup = dict(cells=contract["lane_eligibility"]["cells"],
        phase_regimes=CENSUS_PHASE_REGIMES, platform="gfx1201", declared_rungs=rungs,
        record_owners=receipt["record_owner"], families_by_route=PAYLOAD_FAMILY_BY_ROUTE,
        execution_mode="eager")
    block, problems = TOOL.all_structure_agreement(receipt["records"], runtime_image=image, **lookup)
    assert problems == [] and block["agrees"] is True
    for structure, count in (("dense", 16), ("routed_moe", 22)):
        for phase, regime in CENSUS_PHASE_REGIMES.items():
            (cell_id,) = [c["id"] for c in scoped if (c["structure"], c["regime"]) == (structure, regime)]
            coverage = block["structures"][structure]["phases"][phase]
            assert coverage["modules"] == coverage["covered_by_cell"] == count
            assert coverage["unattested"] == 0 and coverage["cells"] == {cell_id: count}

    other = image.split("@")[0] + "@sha256:" + "a" * 64
    version = "legacy-toolchain/" + receipt["versions"]["vllm"] + "/" + receipt["versions"]["torch"]
    for build in (None, version):
        absent, problems = TOOL.all_structure_agreement(receipt["records"], runtime_image=other,
                                                       kernel_build=build, **lookup)
        assert not problems and absent["agrees"] is None
        for structure in absent["structures"].values():
            for phase in structure["phases"].values():
                assert phase["unattested"] == phase["modules"] and phase["cells"] == {}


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

def test_missing_routed_owners_fails_qualification(contract):
    path = "experiments/results/lfm25_gfx1201_fp8_t2_r1024_eager_census.json"
    receipt = json.loads((ROOT / path).read_text())
    _check_receipt(path, receipt, contract)
    for phase, records in receipt["records"].items():
        for name, record in records.items():
            if record["kind"] == "moe":
                del receipt["record_owner"][phase][name]
    with pytest.raises(AssertionError, match="owner"):
        _check_receipt(path, receipt, contract)


def test_gfx1201_cells_require_the_measured_manifest(contract):
    from tessera.serving.contract import cell_kernel_build, cell_matches_runtime

    cells = [cell for cell in contract["lane_eligibility"]["cells"] if cell["platform"] == "gfx1201"]
    image = ROWS[0]["image"]
    other = image.split("@")[0] + "@sha256:" + "a" * 64
    version = "legacy-toolchain/0.30.0.dev0/2.11.0+rocm7.2.4.git5fbd98f3"
    for manifest, build, count in ((image, None, 16), (other, None, 0), (other, version, 0)):
        assert sum(cell_matches_runtime(cell, image=manifest, execution_mode="eager", kernel_build=build,
                                        activation_contract=cell_activation_contract(cell)) for cell in cells) == count
    for cell in cells:
        key = cell_kernel_build(cell)
        assert key == "legacy:" + cell["id"]
        assert not cell_matches_runtime(cell, image=other, execution_mode="eager", kernel_build=key,
                                        activation_contract=cell_activation_contract(cell))


def test_manifest_only_receipt_refuses_a_cell_build(contract):
    payload = copy.deepcopy(contract)
    validate_serving_contract(payload)
    cell = next(c for c in payload["lane_eligibility"]["cells"] if c["platform"] == "gfx1201")
    cell["runtime"]["kernel_build"] = "legacy-toolchain/0.30.0.dev0/2.11.0+rocm7.2.4.git5fbd98f3"
    with pytest.raises(ValueError, match="qualification records admit"):
        validate_serving_contract(payload)
