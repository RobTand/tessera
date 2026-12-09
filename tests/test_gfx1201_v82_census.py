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
    assert (receipt.get("topology") or {}).get("observed_world_size", 1) == 1 and "ranks" not in receipt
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


def test_tp2_serving_does_not_credit_tp1_only_gfx1201_cells(contract):
    """Measured gfx1201 cells are TP1-only; TP2 replays must stay unattested."""
    from tessera.serving.dispatch_spec import launch_pairs

    path = "experiments/results/lfm25_gfx1201_fp8_t1_r1024_eager_census.json"
    receipt = json.loads((ROOT / path).read_text())
    image = receipt["runtime"]["image"]
    target = next(name for name, rec in receipt["records"]["decode"].items() if rec["kind"] == "dense")
    phase_one = {phase: {target: copy.deepcopy(receipt["records"][phase][target])} for phase in CENSUS_PHASE_REGIMES}

    def run(world_size):
        phases_by_rank = {
            phase: [copy.deepcopy(phase_one[phase]) for _ in range(world_size)]
            for phase in CENSUS_PHASE_REGIMES
        }
        identities = [
            {"rank": r, "world_size": world_size, "node": "celestia", "device": f"cuda:{r}",
             "local_rank": r, "platform_token": "gfx1201", "runtime_image": image}
            for r in range(world_size)
        ]
        return TOOL.validate_census_observations(
            phases_by_rank=phases_by_rank, identities=identities,
            refusals_by_rank=[{} for _ in range(world_size)],
            declared={target: "TESSERA_FP8"}, declared_rungs={target: 1024},
            declared_contracts={target: "fp8_per_token_dynamic"},
            phase_plan={"phase_regimes": dict(CENSUS_PHASE_REGIMES), "expected_m": {}},
            mode="resident", platform="gfx1201", runtime_image=image, execution_mode="eager",
            compiled=False, cells=contract["lane_eligibility"]["cells"],
            contract_for={"TESSERA_FP8": "fp8_per_token_dynamic"},
            expected=lambda fam, regime, kind, op: launch_pairs(
                fam, structure="routed_moe" if kind == "moe" else "dense", regime=regime,
                activation_contract=op, platform="gfx1201", include_experimental=True),
            symbol_for={"TESSERA_FP8": "torch._scaled_mm"},
            symbol_base=lambda s: s, families_by_route=PAYLOAD_FAMILY_BY_ROUTE,
            policy_prefixes=("TESSERA_FP8:",),
        )

    tp1 = run(1)
    assert tp1["problems"] == [] and tp1["cell_launch_agreement"]["agrees"] is True
    for phase in CENSUS_PHASE_REGIMES:
        row = tp1["cell_launch_agreement"]["structures"]["dense"]["phases"][phase]
        assert row["covered_by_cell"] == 1 and row["unattested"] == 0

    tp2 = run(2)
    assert tp2["problems"] == [] and tp2["cell_launch_agreement"]["agrees"] is None
    for phase in CENSUS_PHASE_REGIMES:
        row = tp2["cell_launch_agreement"]["structures"]["dense"]["phases"][phase]
        assert row["modules"] == 2 and row["covered_by_cell"] == 0 and row["unattested"] == 2 and row["cells"] == {}

    # Platform-scoped TP2 receipts still credit sm_121 legacy TESSERA_E4M3_K1, not exact-image Qwen4 or gfx1201.
    from tessera.serving.contract import cell_covers_world_size

    cells = contract["lane_eligibility"]["cells"]
    sm_tp2 = next(c for c in cells if c["id"] == "tessera_e4m3_k1_routed_moe_sm121_decode_resident")
    qwen4_fp8 = next(c for c in cells if c["platform"] == "sm_121" and c["family"] == "TESSERA_E4M3_K1"
                     and c["runtime"].get("exact_image_only"))
    gfx_fp8 = next(c for c in cells if c["platform"] == "gfx1201" and c["family"] == "TESSERA_E4M3_K1")
    assert cell_covers_world_size(sm_tp2, 2, contract["tensor_parallel"]) is True
    assert cell_covers_world_size(qwen4_fp8, 2, contract["tensor_parallel"]) is False
    assert cell_covers_world_size(gfx_fp8, 2, contract["tensor_parallel"]) is False
    assert cell_covers_world_size(gfx_fp8, 1, contract["tensor_parallel"]) is True


@pytest.mark.parametrize(("overrides", "drop"), [
    ({"rank": 0}, ("world_size",)),
    ({"rank": 0, "world_size": 2}, ()),
    ({"rank": 0, "world_size": 0}, ()),
    ({"rank": 0, "world_size": True}, ()),
    ({"rank": 0, "world_size": "2"}, ()),
    ({"rank": 1, "world_size": 1}, ()),
    ({"rank": 0, "world_size": 1, "platform_token": "gfx1151"}, ()),
    ({"rank": 0, "world_size": 1}, ("platform_token",)),
    ({"rank": 0, "world_size": 1, "runtime_image": "example/other@sha256:" + "0" * 64}, ()),
    ({"rank": 0, "world_size": 1}, ("runtime_image",)),
    ({"rank": 0, "world_size": 1, "local_rank": True}, ()),
], ids=[
    "missing_world_size", "partial_tp2", "world_zero", "world_bool", "world_str", "wrong_rank",
    "wrong_platform_token", "missing_platform_token", "wrong_runtime_image", "missing_runtime_image",
    "local_rank_bool",
])
def test_partial_or_malformed_worker_identities_earn_no_cell_credit(contract, overrides, drop):
    """Incomplete or invalid worker identities must fail the census and grant no cell credit."""
    from tessera.serving.dispatch_spec import launch_pairs

    path = "experiments/results/lfm25_gfx1201_fp8_t1_r1024_eager_census.json"
    receipt = json.loads((ROOT / path).read_text())
    image = receipt["runtime"]["image"]
    target = next(name for name, rec in receipt["records"]["decode"].items() if rec["kind"] == "dense")
    phases_by_rank = {
        phase: [{target: copy.deepcopy(receipt["records"][phase][target])}]
        for phase in CENSUS_PHASE_REGIMES
    }
    identity = {
        "node": "celestia", "device": "cuda:0", "local_rank": 0,
        "platform_token": "gfx1201", "runtime_image": image, **overrides,
    }
    for key in drop:
        identity.pop(key, None)
    checked = TOOL.validate_census_observations(
        phases_by_rank=phases_by_rank, identities=[identity], refusals_by_rank=[{}],
        declared={target: "TESSERA_FP8"}, declared_rungs={target: 1024},
        declared_contracts={target: "fp8_per_token_dynamic"},
        phase_plan={"phase_regimes": dict(CENSUS_PHASE_REGIMES), "expected_m": {}},
        mode="resident", platform="gfx1201", runtime_image=image, execution_mode="eager",
        compiled=False, cells=contract["lane_eligibility"]["cells"],
        contract_for={"TESSERA_FP8": "fp8_per_token_dynamic"},
        expected=lambda fam, regime, kind, op: launch_pairs(
            fam, structure="routed_moe" if kind == "moe" else "dense", regime=regime,
            activation_contract=op, platform="gfx1201", include_experimental=True),
        symbol_for={"TESSERA_FP8": "torch._scaled_mm"},
        symbol_base=lambda s: s, families_by_route=PAYLOAD_FAMILY_BY_ROUTE,
        policy_prefixes=("TESSERA_FP8:",),
    )
    assert checked["problems"], checked
    assert checked["cell_launch_agreement"]["agrees"] is False
    for phase in CENSUS_PHASE_REGIMES:
        row = checked["cell_launch_agreement"]["structures"]["dense"]["phases"][phase]
        assert row["covered_by_cell"] == 0 and row["cells"] == {}


def test_extra_rank_replies_are_refused_before_reordering():
    """Live CLI and replay must refuse mismatched phase/refusal reply counts before reordering."""
    problems = TOOL.reply_count_problems(1, {"prefill": [{}, {}], "decode": [{}]}, [{}])
    assert any("prefill" in p and "2" in p and "1" in p for p in problems), problems
    refusal_problems = TOOL.reply_count_problems(1, {"prefill": [{}], "decode": [{}]}, [{}, {}])
    assert any("refusals" in p and "2" in p and "1" in p for p in refusal_problems), refusal_problems
    assert TOOL.reply_count_problems(1, {"prefill": [{}], "decode": [{}]}, [{}]) == []


def test_rank_identity_reads_current_device_not_ordinal_zero(monkeypatch):
    """On a multi-GPU host, rank_identity and platform_of_this_process must probe current_device()."""
    import sys
    from types import SimpleNamespace
    from tessera.serving.backend import platform_of_this_process

    arches = ["gfx1201", "gfx1151"]
    fake_torch = SimpleNamespace(
        version=SimpleNamespace(hip="7.1", cuda=None),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 1,
            get_device_name=lambda i=0: arches[i],
            get_device_properties=lambda i=0: SimpleNamespace(gcnArchName=arches[i]),
        ),
    )
    assert platform_of_this_process(fake_torch) == "gfx1151"
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setenv("TESSERA_CENSUS_RUNTIME_IMAGE", "example/rocm@sha256:" + "a" * 64)
    row = TOOL.rank_identity(None)
    assert row["device"] == "gfx1151", row
    assert row["platform_token"] == "gfx1151", row


def test_capability_reads_current_device_not_ordinal_zero():
    """The diagnostic capability must describe current_device(), and stay [] when it cannot be read (#2540)."""
    from types import SimpleNamespace

    def fake_torch(current_device, capability):
        return SimpleNamespace(cuda=SimpleNamespace(current_device=current_device,
                                                    get_device_capability=capability))

    caps = {1: (12, 1)}
    assert TOOL._capability_or_none(fake_torch(lambda: 1, lambda i: caps[i])) == [12, 1]

    def boom(*_):
        raise RuntimeError("no device")
    assert TOOL._capability_or_none(fake_torch(boom, lambda i: caps[i])) == []
    assert TOOL._capability_or_none(fake_torch(lambda: 1, boom)) == []


def test_replay_requires_census_and_worker_runtime_image_even_with_kernel_build(contract):
    """A matching kernel_build must not grant replay cell credit when census or worker image is absent."""
    from tessera.serving.dispatch_spec import launch_pairs

    path = "experiments/results/lfm25_gfx1201_fp8_t1_r1024_eager_census.json"
    receipt = json.loads((ROOT / path).read_text())
    image = receipt["runtime"]["image"]
    base_cell = next(c for c in contract["lane_eligibility"]["cells"]
                     if c["platform"] == "gfx1201" and c["family"] == "TESSERA_E4M3_K1"
                     and c["structure"] == "dense" and c["regime"] == "decode")
    cell = copy.deepcopy(base_cell)
    cell["runtime"].pop("exact_image_only", None)
    cell["runtime"]["kernel_build"] = "rocm-7.2.4-gfx1201-test"
    target = next(name for name, rec in receipt["records"]["decode"].items() if rec["kind"] == "dense")
    phases_by_rank = {
        phase: [{target: copy.deepcopy(receipt["records"][phase][target])}]
        for phase in CENSUS_PHASE_REGIMES
    }
    base_kwargs = dict(
        phases_by_rank=phases_by_rank, refusals_by_rank=[{}],
        declared={target: "TESSERA_FP8"}, declared_rungs={target: 1024},
        declared_contracts={target: "fp8_per_token_dynamic"},
        phase_plan={"phase_regimes": dict(CENSUS_PHASE_REGIMES), "expected_m": {}},
        mode="resident", platform="gfx1201", kernel_build="rocm-7.2.4-gfx1201-test",
        execution_mode="eager", compiled=False, cells=[cell],
        contract_for={"TESSERA_FP8": "fp8_per_token_dynamic"},
        expected=lambda fam, regime, kind, op: launch_pairs(
            fam, structure="routed_moe" if kind == "moe" else "dense", regime=regime,
            activation_contract=op, platform="gfx1201", include_experimental=True),
        symbol_for={"TESSERA_FP8": "torch._scaled_mm"},
        symbol_base=lambda s: s, families_by_route=PAYLOAD_FAMILY_BY_ROUTE,
        policy_prefixes=("TESSERA_FP8:",),
    )
    identity = {"rank": 0, "local_rank": 0, "world_size": 1, "node": "celestia",
                "device": "cuda:0", "platform_token": "gfx1201"}
    control = TOOL.validate_census_observations(
        identities=[dict(identity, runtime_image=image)], runtime_image=image, **base_kwargs)
    assert control["problems"] == [], control["problems"]
    assert control["cell_launch_agreement"]["structures"]["dense"]["phases"]["decode"]["covered_by_cell"] == 1

    checked = TOOL.validate_census_observations(
        identities=[identity], runtime_image=None, **base_kwargs)
    assert checked["problems"], checked
    assert checked["cell_launch_agreement"]["agrees"] is False
    for phase in CENSUS_PHASE_REGIMES:
        row = checked["cell_launch_agreement"]["structures"]["dense"]["phases"][phase]
        assert row["covered_by_cell"] == 0 and row["cells"] == {}
