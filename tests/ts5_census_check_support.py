"""Shared fixtures for ts5 census check tests."""
from __future__ import annotations
import copy
import importlib.util
from pathlib import Path
from tessera.serving.contract import load_serving_contract
from tessera.serving.scheme import (
    ROUTES, TESSERA_FP8, expert_role_declarations, routed_class_launch_pair,
    validate_tessera_moe_scheme)
ACTIVATION_CONTRACT = ROUTES[TESSERA_FP8]["activation_contract"]
# The uniform census fixture uses the lane-free E4M3 native entry.
GEMM_SYMBOL, DECODER = routed_class_launch_pair("e4m3", uniform=True)
ROOT = Path(__file__).resolve().parents[1]
IMAGE = "example/runtime@sha256:" + "1" * 64
TARGETS = ["model.layers.2.feed_forward.experts", "model.layers.5.feed_forward.experts"]
SIDECARS = {"config.json": "a" * 64, "tessera_serving_manifest.json": "b" * 64}


def _checker():
    spec = importlib.util.spec_from_file_location(
        "ts5_census_check", ROOT / "experiments" / "ts5_census_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _routed_fixture(target, experts=2):
    scheme = {"family": TESSERA_FP8, "structure": "routed_moe", "grid": "E4M3",
        "body": "WINDOW", "plane": "CHANNEL", "experts": experts,
        "expert_ids": list(range(experts)),
        "expert_classes": [{"start": 0, "end": experts,
                            "q256": {"w13": [1024, 1024], "w2": [1024]}}],
        "groups": {
            "w13": {"rows": 128, "columns": 128, "q256": 1024,
                "roles": [["gate_proj", 64], ["up_proj", 64]], "wire_stride": 4096},
            "w2": {"rows": 128, "columns": 64, "q256": 1024,
                "roles": [["down_proj", 128]], "wire_stride": 4096}}}
    normalized = validate_tessera_moe_scheme(scheme, target)
    roles = []
    for storage, expert in enumerate(normalized["expert_ids"]):
        for group, declaration in normalized["groups"].items():
            for role in expert_role_declarations(declaration, expert=storage):
                projection = role["roles"][0][0]
                tensor = f"{target}.{expert}.{projection}.weight"
                roles.append({"expert": expert, "storage_expert": storage,
                    "tensor": tensor, "source_tensor": tensor,
                    "source_slice": {"expert": expert},
                    "wire": f"{target}.{storage}.{projection}.wire",
                    "group": group, "role": projection,
                    "q256": role["q256"], "grid": scheme["grid"], "family": scheme["family"],
                    "rows": role["rows"], "cols": role["columns"]})
    module = {"structure": "routed_moe", "family": scheme["family"],
        "grid": scheme["grid"], "q256": 1024, "experts": experts,
        "expert_ids": list(scheme["expert_ids"]),
        "expert_classes": copy.deepcopy(scheme["expert_classes"]), "roles": roles}
    return scheme, module


def _fixture():
    plan = {name: {"grid": "E4M3", "q256": 1024} for name in TARGETS}
    plan["model.layers.0.conv.in_proj.weight"] = "PASSTHROUGH"
    groups, modules = {}, {}
    for target in TARGETS:
        scheme, modules[target] = _routed_fixture(target)
        groups[target] = {"targets": [target], "format": "TESSERA", "scheme": scheme}
    config = {"architectures": ["Lfm2MoeForCausalLM"], "quantization_config": {
        "quant_method": "tessera", "config_groups": groups, "ignore": []}}
    total_units = sum(len(row["roles"]) for row in modules.values())
    manifest = {"modules": modules, "export_identity": {
        "runtime_image": IMAGE, "options": {"plan": copy.deepcopy(plan)}},
        "routed_moe": {"quantized_stacks": list(TARGETS), "quantized_logical_units": total_units},
        "totals": {"modules": len(TARGETS), "units": total_units}}
    records, owners = {}, {}
    for phase in ("decode", "prefill"):
        records[phase], owners[phase] = {}, {}
        for target in TARGETS:
            child = f"{target}.routed_experts"
            records[phase][child] = {"kind": "moe", "policy": f"{TESSERA_FP8}:resident",
                "symbol": GEMM_SYMBOL, "decoder": DECODER,
                "contract": ACTIVATION_CONTRACT, "state": "served",
                "shape": "M1:N128:K128" if phase == "decode" else "M64:N128:K128"}
            owners[phase][child] = target
    census = {"schema": "tessera.serving.route_census/2", "checkpoint": "/merged",
        "checkpoint_sidecars": dict(SIDECARS),
        "runtime": {"image": IMAGE, "execution_mode": "eager"}, "compiled": False,
        "env": {"TESSERA_SERVE_MODE": "resident"}, "verdict": "served", "problems": [],
        "records": records, "record_owner": owners,
        "declared_names_mapped_to_module_space": True,
        "declared_name_mapping": {target: target for target in TARGETS},
        "device": {"capability": [12, 1]},
        "cell_launch_agreement": {"agrees": True}}
    contract = load_serving_contract()
    return plan, config, manifest, census, contract


def _check(case, **kw):
    plan, config, manifest, census, contract = case
    return _checker().check_census(plan, config, manifest, census,
        runtime_image=IMAGE, checkpoint=Path("/merged"), checkpoint_sidecars=SIDECARS,
        contract=contract, **kw)


def _promote(case):
    cells = case[4]["lane_eligibility"]["cells"]
    for regime in ("decode", "batch"):
        cells.append({"id": f"synthetic_moe_{regime}", "platform": "sm_121",
            "structure": "routed_moe", "family": "TESSERA_E4M3_K1", "regime": regime,
            "rungs_q256": [1024], "requires_serve_flags": ["TESSERA_SERVE_MODE=resident"],
            "runtime": {"image": IMAGE, "execution_modes": ["eager"]},
            "executes": [{"symbol": GEMM_SYMBOL, "decoder": DECODER}]})
