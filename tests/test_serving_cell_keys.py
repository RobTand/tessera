"""Kernel build keys preserve module and execution scope."""
import copy
import pytest
from tessera.serving import contract
from tessera.serving.census import cell_launch_agreement


def _cell():
    return {"id": "old_cell", "platform": "sm_121", "family": "TESSERA_E4M3_K1",
        "structure": "dense", "regime": "decode", "rungs_q256": [1024],
        "runtime": {"image": "example/runtime@sha256:" + "a" * 64,
                    "execution_modes": ["eager"], "kernel_build": "build-a"},
        "requires_serve_flags": ["TESSERA_SERVE_MODE=resident"],
        "executes": [{"symbol": "native.kernel", "decoder": "native_decoder"}]}


def test_key_does_not_depend_on_image_digest():
    cell = _cell()
    other = copy.deepcopy(cell)
    other["runtime"]["image"] = "example/other@sha256:" + "b" * 64
    assert contract.cell_kernel_key(cell) == contract.cell_kernel_key(other)
    other["structure"] = "routed_moe"
    assert contract.cell_kernel_key(cell) != contract.cell_kernel_key(other)
    other = copy.deepcopy(cell)
    other["runtime"]["kernel_build"] = "build-b"
    assert contract.cell_kernel_key(cell) != contract.cell_kernel_key(other)


def test_compatibility_map_preserves_old_ids():
    cells = [_cell()]
    assert contract.cell_key_compatibility(cells)["old_cell"] == contract.cell_kernel_key(cells[0])


def test_census_matches_build_across_images_but_checks_launch():
    records = {"decode": {"model.proj": {"kind": "dense", "policy": "TESSERA_FP8:resident",
        "symbol": "native.kernel", "decoder": "native_decoder", "shape": "M1:N128:K128"}}}
    options = dict(cells=[_cell()], phase_regimes={"decode": "decode"}, platform="sm_121",
        structure="dense", rungs_by_module={"model.proj": 1024},
        families_by_route={"TESSERA_FP8": "TESSERA_E4M3_K1"},
        runtime_image="example/new@sha256:" + "b" * 64, execution_mode="eager", kernel_build="build-a")
    block, problems = cell_launch_agreement(records, **options)
    assert block["agrees"] is True and not problems
    records["decode"]["model.proj"]["symbol"] = "wrong.kernel"
    block, problems = cell_launch_agreement(records, **options)
    assert block["agrees"] is False and problems
    options["kernel_build"] = "build-b"
    block, problems = cell_launch_agreement(records, **options)
    assert block["agrees"] is None and not problems


def test_qwen4_mapper_requires_the_measured_image():
    repo = "192.168.1.107:5000/prismaquant/spark-vllm-nccl230@sha256:"
    failed = repo + "5aa81fd858074bd8d978e7244e92b49fc17929090cc37d50f82306b8f5ea84ef"
    measured = repo + "c48f946bb99da723373ac0248051b8377a9d2930674d98f68ca6009c650e687f"
    build = "legacy-toolchain/0.1.dev1+gdae9b505a/2.14.0+cu130"
    cell = _cell()
    cell["runtime"].update(image=measured, kernel_build=build)
    record = dict(kind="dense", policy="TESSERA_FP8:resident", shape="M1:N128:K128", **cell["executes"][0])
    for exact in (False, True):
        if exact:
            cell["runtime"].update(exact_image_only=True, must_understand=["exact_image_only"])
        for image, key, expected in ((measured, build, True), (measured, None, True),
                                     (measured, build + "/unknown", False), (failed, None, False),
                                     (failed, build, not exact), (None, build, not exact)):
            assert contract.cell_matches_runtime(cell, image=image, kernel_build=key,
                                                 execution_mode="eager") is expected
            block, problems = cell_launch_agreement(
                {"decode": {"proj": record}}, cells=[cell], phase_regimes={"decode": "decode"},
                platform="sm_121", rungs_by_module={"proj": 1024}, execution_mode="eager",
                families_by_route={"TESSERA_FP8": cell["family"]}, runtime_image=image, kernel_build=key)
            assert not problems
            assert block["agrees"] is (True if expected else None)


def test_runtime_validates_exact_image_policy():
    payload = contract.load_serving_contract()
    runtime = payload["lane_eligibility"]["cells"][0]["runtime"]
    runtime["must_understand"] = ["exact_image_only"]
    for valid in (True, False):
        runtime["exact_image_only"] = valid
        contract.validate_serving_contract(payload)
    for invalid in (None, 0, 1, "true"):
        runtime["exact_image_only"] = invalid
        with pytest.raises(ValueError, match="exact_image_only.*bool"):
            contract.validate_serving_contract(payload)
    runtime["exact_image_only"] = True
    for marker in (None, "exact_image_only", ["", "exact_image_only"], ["unknown"],
                   ["exact_image_only"] * 2, [], ["image"]):
        runtime["must_understand"] = marker
        with pytest.raises(ValueError, match="must_understand"):
            contract.validate_serving_contract(payload)
    del runtime["must_understand"]
    with pytest.raises(ValueError, match="must_understand"):
        contract.validate_serving_contract(payload)


@pytest.mark.parametrize("value", ["", None, 1, " build-a", "build-a\n"])
def test_kernel_build_has_a_complete_name(value):
    cell = _cell()
    cell["runtime"]["kernel_build"] = value
    with pytest.raises(ValueError, match="kernel_build"):
        contract.cell_kernel_key(cell)




@pytest.mark.parametrize("exact,other_exact", [(True, True), (False, False), (True, False), (False, True)])
@pytest.mark.parametrize("same_image,same_build", [(True, True), (False, True), (True, False), (False, False)])
def test_cell_overlap_matches_lookup_scope(exact, other_exact, same_image, same_build):
    payload = contract.load_serving_contract()
    cells = payload["lane_eligibility"]["cells"]
    cell = cells[0]
    other = copy.deepcopy(cell)
    for entry, flag in ((cell, exact), (other, other_exact)):
        entry["runtime"].update(exact_image_only=flag, must_understand=["exact_image_only"])
    if not same_image:
        other["runtime"]["image"] = "example/other@sha256:" + "c" * 64
    if not same_build:
        other["runtime"]["kernel_build"] = "build-b"
    other["id"] += contract.cell_runtime_id_suffix(other)
    cells.append(other)
    if same_image or (same_build and not (exact and other_exact)):
        with pytest.raises(ValueError, match="both cover"):
            contract.validate_serving_contract(payload)
    else:
        contract.validate_serving_contract(payload)
        assert contract.cell_kernel_key(cell) != contract.cell_kernel_key(other)


def test_activation_and_graph_select_distinct_cells():
    legacy = _cell()
    t2 = copy.deepcopy(legacy)
    t2["activation_contract"] = "e4m3_per_row_unfloored_t2"
    replay = copy.deepcopy(t2)
    replay["runtime"]["graph_mode"] = "full_replay"
    options = dict(image=legacy["runtime"]["image"], execution_mode="eager")
    assert len({contract.cell_kernel_key(c) for c in (legacy, t2, replay)}) == 3
    assert contract.cell_matches_runtime(legacy, **options)
    assert not contract.cell_matches_runtime(t2, **options)
    assert not contract.cell_matches_runtime(replay, activation_contract=t2["activation_contract"], **options)
    assert contract.cell_matches_runtime(replay, activation_contract=t2["activation_contract"],
                                         graph_mode="full_replay", **options)


def test_v72_operator_scope_and_overlap(monkeypatch):
    from tessera import metadata

    payload = contract.load_serving_contract()
    assert payload["activation_operators"] == metadata.ACTIVATION_OPERATORS
    assert payload["supported_quant_methods"] == ["tessera", "tessera_activation_v1"]
    lane = payload["lane_eligibility"]
    cell = copy.deepcopy(next(c for c in lane["cells"] if c["family"] == "TESSERA_E4M3_K1"
                              and "_runtime_" not in c["id"]))
    operator = "e4m3_per_row_unfloored_t2"
    lane["cells"] = [c for c in lane["cells"] if
                     (c["platform"], c["activation_contract"]) != (cell["platform"], operator)]
    ops = lane["platforms"][cell["platform"]]["activation_contracts"][cell["family"]]
    ops[:] = [op for op in ops if op != operator]
    contract.validate_serving_contract(payload)
    cell["activation_contract"] = operator
    cell["id"] += "_" + cell["activation_contract"]
    lane["cells"].append(cell)
    with pytest.raises(ValueError, match="activation_contract"):
        contract.validate_serving_contract(payload)
    ops.append(cell["activation_contract"])
    with pytest.raises(ValueError, match="qualification records"):
        contract.validate_serving_contract(payload)
    # Give the verifier an independent receipt for each new scope.
    receipt = dict(platform=cell["platform"], family=cell["family"], structure=cell["structure"],
                   regimes=(cell["regime"],), residencies=contract.cell_residency_modes(cell),
                   image=cell["runtime"]["image"], execution_modes=tuple(cell["runtime"]["execution_modes"]),
                   kernel_build=cell["runtime"]["kernel_build"],
                   activation_contract=cell["activation_contract"], rungs_q256=tuple(cell["rungs_q256"]),
                   pair=("test.measured", "test_t2"))
    monkeypatch.setattr(contract, "_SCOPED_EXECUTION_RECEIPTS",
                        (*contract._SCOPED_EXECUTION_RECEIPTS, receipt, dict(receipt, graph_mode="full_replay")))
    cell["executes"] = [{"symbol": "test.measured", "decoder": "test_t2"}]
    contract.validate_serving_contract(payload)
    replay = copy.deepcopy(cell)
    replay["runtime"]["graph_mode"] = "full_replay"
    replay["id"] += "_full_replay"
    lane["cells"].append(replay)
    contract.validate_serving_contract(payload)
    replay["runtime"]["graph_mode"] = "cuda_graph"
    with pytest.raises(ValueError, match="graph_mode"):
        contract.validate_serving_contract(payload)


@pytest.mark.parametrize("platform,capability", [("sm_86", [8, 6]), ("sm_120", [12, 0])])
def test_v72_platform_activation_list_accepts_unattested_cuda(platform, capability):
    payload = contract.load_serving_contract()
    platforms = payload["lane_eligibility"]["platforms"]
    families = platforms["sm_121"]["activation_contracts"]
    platforms[platform] = dict(backend="cuda", compute_capability=capability, serve_image=None,
                               executes=dict.fromkeys(families),
                               activation_contracts={family: [] for family in families})
    contract.validate_serving_contract(payload)


def test_census_matches_the_operator_on_each_observed_launch():
    base = _cell()
    t2 = dict(base, id="two_terms", activation_contract="e4m3_per_row_unfloored_t2",
              executes=[{"symbol": "measured.t2", "decoder": "two_terms"}])
    info = dict(kind="dense", policy="TESSERA_FP8:resident", shape="M1:N128:K128")
    records = {"legacy": dict(info, **base["executes"][0]),
               "explicit": dict(info, contract=t2["activation_contract"], **t2["executes"][0])}
    block, problems = cell_launch_agreement({"decode": records}, cells=[t2, base],
        phase_regimes={"decode": "decode"}, platform="sm_121", rungs_by_module=dict.fromkeys(records, 1024),
        families_by_route={"TESSERA_FP8": base["family"]}, runtime_image=base["runtime"]["image"],
        execution_mode="eager")
    assert not problems
    assert block["phases"]["decode"]["cells"] == {"old_cell": 1, "two_terms": 1}


@pytest.mark.parametrize("operator,grid,row_scale,scope,terms,static", [
    ("e2m1_group16_ue4m3_static", "E2M1", "fp32_static_per_module", "static_per_module", 1, True),
    ("fp8_per_token_dynamic", "E4M3FN", "fp32_floored_dequant_multiplier", "per_row_rank_local_k", 1, False),
    ("e2m1_group16_ue4m3_dynamic_t2", "E2M1", "fp32_quant_multiplier", "per_term_per_row_full_logical_k", 2, False),
    ("e4m3_per_row_unfloored_t2", "E4M3FN", "fp32_unfloored_dequant_multiplier", "per_term_per_row_full_logical_k", 2, False),
])
def test_published_activation_operator_abi(operator, grid, row_scale, scope, terms, static):
    payload = contract.load_serving_contract()
    assert payload["activation_operators"][operator] == dict(
        grid=grid, group_size=16 if grid == "E2M1" else None,
        block_scale_dtype="UE4M3" if grid == "E2M1" else None,
        row_scale=row_scale, scale_scope=scope, residual_dtype="float32" if terms == 2 else None,
        num_terms=terms, term_policy="all_active_rows", requires_input_global_scale=static,
        required_quant_method="tessera_activation_v1" if terms == 2 else "tessera")
    payload["activation_operators"][operator]["requires_input_global_scale"] = int(static)
    with pytest.raises(ValueError, match=rf"{operator}.*requires_input_global_scale"):
        contract.validate_serving_contract(payload)


def test_explicit_platform_operator_needs_its_own_backing():
    payload = contract.load_serving_contract()
    family, platform = "TESSERA_E4M3_K1", "gfx1151"
    t2 = "e4m3_per_row_unfloored_t2"
    assert not contract.platform_backs(family, platform, payload, activation_contract=t2)
    assert not contract.platform_backs(family, "sm_999", payload, activation_contract=t2)
    payload["lane_eligibility"]["platforms"][platform]["activation_contracts"][family] = [t2]
    contract.validate_serving_contract(payload)
    assert contract.platform_execution_contract(family, platform, payload) == ("unbacked", None)
    assert contract.platform_execution_contract(family, platform, payload, activation_contract=t2) == ("backed", t2)


@pytest.mark.parametrize("version", [71, 72])
@pytest.mark.parametrize("block", ["supported_quant_methods", "activation_operators", "format", "platform"])
def test_activation_fields_name_bad_values_when_present(version, block):
    payload = contract.load_serving_contract()
    payload["contract_version"] = version
    from tessera.serving.ext import native_extensions_for_version
    payload["native_extensions"] = native_extensions_for_version(payload["contract_version"])
    payload.pop("native_libraries")  # first published in v84
    if version == 71:
        defaults = {row["family"]: row["activation_contract"] for row in payload["formats"]}
        lane = payload["lane_eligibility"]
        lane["cells"] = [cell for cell in lane["cells"]
                         if cell["activation_contract"] == defaults[cell["family"]]]
        for key in ("supported_quant_methods", "activation_operators", "stock_activation_overrides"):
            if key != block:
                del payload[key]
        for i, entry in enumerate(payload["formats"]):
            if block != "format" or i:
                del entry["activation_contracts"]
        for name, platform in payload["lane_eligibility"]["platforms"].items():
            if block != "platform" or name != "sm_121":
                del platform["activation_contracts"]
        # A v71 document predates per-platform operators, so it holds no cell on a
        # non-default one (the v82 gfx1201 T2 cells are the first).
        payload["lane_eligibility"]["cells"] = [
            c for c in payload["lane_eligibility"]["cells"]
            if contract.cell_activation_contract(c) == contract._legacy_activation(c["family"])]
    contract.validate_serving_contract(payload)
    operator = "e4m3_per_row_unfloored_t2"
    if block == "supported_quant_methods":
        payload[block].append("unknown_method")
        reason = "supported_quant_methods.*unknown_method"
    elif block == "activation_operators":
        payload[block][operator]["scale_scope"] = "unknown_scope"
        reason = operator + ".*scale_scope"
    elif block == "format":
        payload["formats"][0]["activation_contracts"].append("unknown_operator")
        reason = "activation_contracts.*unknown_operator"
    else:
        payload["lane_eligibility"]["platforms"]["sm_121"]["activation_contracts"]["TESSERA_E4M3_K1"].append("unknown_operator")
        reason = "activation_contracts.*unknown_operator"
    with pytest.raises(ValueError, match=reason):
        contract.validate_serving_contract(payload)
