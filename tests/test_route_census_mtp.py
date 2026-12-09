"""CPU contract for observing the stock GLM MTP draft, without a model launch."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tessera.serving.contract import (
    CENSUS_PHASE_REGIMES, PAYLOAD_FAMILY_BY_ROUTE, load_serving_contract)

TOOL = Path(__file__).resolve().parents[1] / "tools" / "tessera_route_census.py"
spec = importlib.util.spec_from_file_location("mtp_route_census_tool", TOOL)
census = importlib.util.module_from_spec(spec)
spec.loader.exec_module(census)


class _Mapper:
    def apply_list(self, names):
        return [name.replace("model.language_model.", "model.", 1)
                if name.startswith("model.language_model.") else name for name in names]


class Glm5NextMTP:
    __module__ = "vllm.models.glm5next.nvidia.mtp"
    hf_to_vllm_mapper = _Mapper()

    def __init__(self):
        self.config = SimpleNamespace(num_hidden_layers=45, num_nextn_predict_layers=1)

    def named_modules(self):
        yield "", self
        yield "model.layers.45.mtp_block.mlp.experts", SimpleNamespace()


def test_mtp_declared_mapping_uses_actual_draft_module_and_preserves_source_name():
    source = "model.language_model.layers.45.mlp.experts"
    assert census.draft_declared_in_module_space(Glm5NextMTP(), [source]) == {
        source: "model.layers.45.mtp_block.mlp.experts"}


def test_mtp_mapping_refuses_another_class_or_missing_module():
    class Other(Glm5NextMTP):
        pass

    source = "model.language_model.layers.45.mlp.experts"
    with pytest.raises(ValueError, match="Glm5NextMTP"):
        census.draft_declared_in_module_space(Other(), [source])
    draft = Glm5NextMTP()
    draft.named_modules = lambda: iter([("", draft)])
    with pytest.raises(ValueError, match="no module"):
        census.draft_declared_in_module_space(draft, [source])


class _NightlyGlm5NextMTP:
    """The nightly-20260929 stock draft: another module, and no hf_to_vllm_mapper.

    Its load_weights strips ``model.language_model.`` in code (tessera#749); the
    census reaches that rule only through the source-recognized interface.
    """

    def __init__(self):
        self.config = SimpleNamespace(num_hidden_layers=45, num_nextn_predict_layers=1)

    def named_modules(self):
        yield "", self
        yield "model.layers.45.mtp_block.mlp.experts", SimpleNamespace()


_NightlyGlm5NextMTP.__name__ = _NightlyGlm5NextMTP.__qualname__ = "Glm5NextMTP"
_NightlyGlm5NextMTP.__module__ = "vllm.models.glm5next.common.mtp"
_NIGHTLY = ("vllm.models.glm5next.common.mtp", ("model.language_model.", "model."))


def test_mtp_mapping_accepts_the_recognized_nightly_draft_and_its_in_code_rename(monkeypatch):
    # tessera#769: window u4-A8SE752-20260930T2257Z refused this stock class.
    monkeypatch.setattr(census, "_recognized_draft_interface", lambda: _NIGHTLY, raising=False)
    source = "model.language_model.layers.45.mlp.experts"
    assert census.draft_declared_in_module_space(_NightlyGlm5NextMTP(), [source]) == {
        source: "model.layers.45.mtp_block.mlp.experts"}


def test_mtp_mapping_refuses_the_nightly_module_when_no_interface_is_recognized(monkeypatch):
    monkeypatch.setattr(census, "_recognized_draft_interface", lambda: None, raising=False)
    source = "model.language_model.layers.45.mlp.experts"
    with pytest.raises(ValueError, match="stock Glm5NextMTP"):
        census.draft_declared_in_module_space(_NightlyGlm5NextMTP(), [source])
    # a recognized interface for another module does not admit this one
    monkeypatch.setattr(census, "_recognized_draft_interface",
                        lambda: ("vllm.models.glm5next.other.mtp", _NIGHTLY[1]), raising=False)
    with pytest.raises(ValueError, match="stock Glm5NextMTP"):
        census.draft_declared_in_module_space(_NightlyGlm5NextMTP(), [source])


def test_mtp_mapping_refuses_a_recognized_draft_without_mapper_or_rename(monkeypatch):
    monkeypatch.setattr(census, "_recognized_draft_interface",
                        lambda: (_NIGHTLY[0], None), raising=False)
    with pytest.raises(ValueError, match="no source-name mapper"):
        census.draft_declared_in_module_space(
            _NightlyGlm5NextMTP(), ["model.language_model.layers.45.mlp.experts"])


def test_mtp_mapping_never_consults_the_interface_for_the_eugr_draft(monkeypatch):
    def boom():
        raise AssertionError("the eugr stock draft is accepted by name; no torch import")
    monkeypatch.setattr(census, "_recognized_draft_interface", boom, raising=False)
    source = "model.language_model.layers.45.mlp.experts"
    assert census.draft_declared_in_module_space(Glm5NextMTP(), [source]) == {
        source: "model.layers.45.mtp_block.mlp.experts"}


def test_speculative_config_is_explicit_mtp_one_step_and_same_tp_world():
    value = census.parse_mtp_speculative_config(
        '{"method":"mtp","num_speculative_tokens":1,"draft_tensor_parallel_size":2}',
        world=2)
    assert value == {"method": "mtp", "num_speculative_tokens": 1,
                     "draft_tensor_parallel_size": 2}
    for raw in (None, '{}', '{"method":"ngram","num_speculative_tokens":1}',
                '{"method":"mtp","num_speculative_tokens":2}',
                '{"method":"mtp","num_speculative_tokens":1,"draft_tensor_parallel_size":1}'):
        with pytest.raises(ValueError):
            census.parse_mtp_speculative_config(raw, world=2)


def test_draft_inventory_reads_only_the_draft_and_returns_no_model(monkeypatch):
    """The census runs on the draft alone; the target is read only for the identity of the
    shared vocabulary modules (tessera#2747)."""
    draft = Glm5NextMTP()
    target = SimpleNamespace(modules=lambda: iter(()))
    censused = []

    class Worker:
        def get_model(self):
            return target

        def get_draft_model(self):
            return draft

    monkeypatch.setattr(census, "census",
                        lambda model: censused.append(model) or {"draft": {"state": "served"}})
    monkeypatch.setattr(census, "rank_identity", lambda model: {"rank": 0, "world_size": 1})
    monkeypatch.setattr(census, "lane_refusals", lambda model: {})
    source = "model.language_model.layers.45.mlp.experts"
    result = census.draft_worker_inventory(Worker(), [source])
    assert result["name_mapping"] == {source: "model.layers.45.mtp_block.mlp.experts"}
    assert result["records"] == {"draft": {"state": "served"}}
    assert censused == [draft]
    assert result["identity"] == {"rank": 0, "world_size": 1}
    assert target not in result.values() and draft not in result.values()


def test_partition_uses_original_glm_spec_layer_range_without_renaming():
    config = {"model_type": "glm5_next",
              "architectures": ["Glm5NextForConditionalGeneration"],
              "text_config": {"num_hidden_layers": 45,
                              "num_nextn_predict_layers": 1}}
    body = "model.language_model.layers.44.mlp.experts"
    mtp = "model.language_model.layers.45.mlp.experts"
    got_body, got_draft = census.partition_glm_mtp_targets(
        config, {body: "BF16", mtp: "E4M3"})
    assert got_body == {body: "BF16"}
    assert got_draft == {mtp: "E4M3"}
    with pytest.raises(ValueError, match="architecture"):
        census.partition_glm_mtp_targets(
            {**config, "architectures": ["AnotherModel"]},
            {body: "BF16", mtp: "E4M3"})


def test_draft_census_clear_discards_stale_observations_only(monkeypatch):
    pytest.importorskip("torch")  # telemetry imports torch; the pure CI has no torch
    draft = Glm5NextMTP()
    module = SimpleNamespace(_tessera_route_state="served", packed_weight="keep")
    draft.named_modules = lambda: iter([("model.layers.45.mtp_block.mlp.experts", module)])
    class Worker:
        def get_draft_model(self):
            return draft

    assert census.clear_draft_route_records(Worker()) == 1
    assert not hasattr(module, "_tessera_route_state")
    assert module.packed_weight == "keep"


def _draft_observation(rank=0, *, world=1, refusals=None, records=None):
    source = "model.language_model.layers.45.mlp.experts"
    module = "model.layers.45.mtp_block.mlp.experts"
    return {"identity": {"rank": rank, "world_size": world,
                         "node": "spark", "device": "gb10",
                         "platform_token": "sm_121", "runtime_image": "image"},
            "name_mapping": {source: module},
            "lane_refusals": refusals or {},
            "records": records if records is not None else {
                module + ".routed_experts": {
                    "kind": "moe", "state": "served", "policy": "TESSERA_E4M3:resident",
                    "contract": "c", "symbol": "native", "decoder": "native",
                    "shape": [1, 2048, 4096, 2048]}}}


def _evaluate(observations):
    source = "model.language_model.layers.45.mlp.experts"
    module = "model.layers.45.mtp_block.mlp.experts"
    return census.validate_draft_route_records(
        {"decode": observations}, source_to_module={source: module},
        draft_declared={source: "TESSERA_E4M3"}, draft_structures={source: "routed_moe"},
        target_identities=[_draft_observation(rank, world=len(observations))["identity"]
                           for rank in range(len(observations))],
        phase_regimes={"decode": "decode"}, mode="resident",
        policy_prefixes=("TESSERA_E4M3:",),
        contract_for={"TESSERA_E4M3": "c"},
        expected=lambda family, regime, kind, op: {("native", "native")},
        symbol_base=lambda symbol: symbol,
        shape_problem=lambda shape, regime: None)


def test_draft_validation_refuses_duplicate_rank_even_when_set_is_complete():
    result = _evaluate([_draft_observation(0, world=3),
                        _draft_observation(0, world=3),
                        _draft_observation(1, world=3)])
    assert any("duplicate" in problem for problem in result[4])


def test_draft_validation_refuses_bool_or_string_rank():
    for rank in (True, "0"):
        result = _evaluate([_draft_observation(rank)])
        assert any("rank identities" in problem for problem in result[4])


def test_draft_validation_refuses_lane_failure_despite_clean_route_record():
    result = _evaluate([_draft_observation(refusals={"model.layers.45.mtp_block.mlp.experts":
                                                      "resident lane unavailable"})])
    assert any("lane refused" in problem for problem in result[4])


def test_draft_validation_refuses_absent_fresh_route():
    result = _evaluate([_draft_observation(records={})])
    assert any("no MTP module reports" in problem for problem in result[4])


def test_draft_validation_preserves_original_owner_and_actual_module():
    records, owners, by_rank, identities, problems, refusals, invalid_structure = _evaluate(
        [_draft_observation()])
    source = "model.language_model.layers.45.mlp.experts"
    module = "model.layers.45.mtp_block.mlp.experts.routed_experts"
    assert problems == [] and invalid_structure is False
    assert owners["decode"][module] == "model.layers.45.mtp_block.mlp.experts"
    assert module in records["decode"] and module in by_rank[0]["decode"]
    assert identities[0]["rank"] == 0 and refusals[0]["decode"] == {}
    assert source not in owners["decode"].values()


def test_text_only_scope_is_explicit_and_does_not_change_default_engine_kwargs():
    assert census.engine_scope_kwargs(SimpleNamespace(language_model_only=False)) == {}
    assert census.engine_scope_kwargs(SimpleNamespace(language_model_only=True)) == {
        "language_model_only": True}


def test_draft_native_coverage_requires_bf16_and_fp8_decoders():
    mapping = {"bf16": "TESSERA_BF16", "fp8": "TESSERA_FP8"}
    decoder = {"TESSERA_BF16": "native_window_moe_compact_bf16",
               "TESSERA_FP8": "native_window_moe_compact"}
    get = lambda families: census.required_draft_native_decoders(
        families, native_decoder=lambda family, *_: decoder[family],
        supported_families=set(decoder))
    assert get({"mtp": mapping["bf16"]}) == ["native_window_moe_compact_bf16"]
    assert get({"mtp": mapping["fp8"]}) == ["native_window_moe_compact"]
    assert get(mapping) == ["native_window_moe_compact_bf16",
                            "native_window_moe_compact"]
    with pytest.raises(ValueError, match="unsupported"):
        get({"mtp": "TESSERA_UNKNOWN"})


def _forward_observer_fixture(monkeypatch):
    torch = pytest.importorskip("torch")

    class Draft(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.route_records = {"old": {"policy": "TESSERA_E4M3:resident",
                                          "shape": "M64:N1:K1"}}

        def forward(self, m, *, mixed=False):
            self.route_records = {"mtp": {"policy": "TESSERA_E4M3:resident",
                                          "shape": f"M{m}:N1:K1"}}
            if mixed:
                self.route_records["other"] = {
                    "policy": "TESSERA_E4M3:resident", "shape": "M1:N1:K1"}
            return m

    draft = Draft()
    worker = SimpleNamespace(get_draft_model=lambda: draft,
                             get_model=lambda: SimpleNamespace(modules=lambda: iter(())))
    monkeypatch.setattr(census, "draft_declared_in_module_space",
                        lambda model, targets: {"source": "mtp"})
    monkeypatch.setattr(census, "census", lambda model: dict(model.route_records))
    monkeypatch.setattr(census, "clear_draft_route_records",
                        lambda worker: worker.get_draft_model().route_records.clear())
    monkeypatch.setattr(census, "rank_identity",
                        lambda model: {"rank": 0, "world_size": 1})
    monkeypatch.setattr(census, "lane_refusals", lambda model: {})
    return worker, draft


def test_forward_observer_keeps_first_batch_and_latest_decode(monkeypatch):
    worker, draft = _forward_observer_fixture(monkeypatch)
    census.arm_draft_forward_observer(worker, ["source"], ("TESSERA_E4M3:",))
    draft(64)
    draft(1)
    result = census.disarm_draft_forward_observer(worker)
    assert result["calls"] == 2
    assert result["by_regime"]["batch"]["first"]["mtp"]["shape"] == "M64:N1:K1"
    assert result["by_regime"]["decode"]["latest"]["mtp"]["shape"] == "M1:N1:K1"
    assert result["unclassified_calls"] == 0 and result["mixed_shape_calls"] == 0
    assert not draft._forward_hooks and not draft._forward_pre_hooks
    batch = census.draft_observations_from_forward([result], "batch", snapshot="first")
    decode = census.draft_observations_from_forward([result], "decode", snapshot="latest")
    assert batch[0]["records"]["mtp"]["shape"] == "M64:N1:K1"
    assert decode[0]["records"]["mtp"]["shape"] == "M1:N1:K1"


def test_forward_observer_discards_stale_record_and_refuses_mixed_m(monkeypatch):
    worker, draft = _forward_observer_fixture(monkeypatch)
    census.arm_draft_forward_observer(worker, ["source"], ("TESSERA_E4M3:",))
    draft(4, mixed=True)
    result = census.disarm_draft_forward_observer(worker)
    assert "batch" not in result["by_regime"]
    assert result["mixed_shape_calls"] == 1
    assert result["calls"] == 1


def test_forward_observer_removes_hooks_after_failing_generation(monkeypatch):
    worker, draft = _forward_observer_fixture(monkeypatch)
    with pytest.raises(RuntimeError, match="generation failed"):
        census.arm_draft_forward_observer(worker, ["source"], ("TESSERA_E4M3:",))
        try:
            raise RuntimeError("generation failed")
        finally:
            census.disarm_draft_forward_observer(worker)
    assert not draft._forward_hooks and not draft._forward_pre_hooks
    assert not hasattr(worker, "_tessera_draft_forward_observer")


# ------------------------------------------------------------------ Qwen4ExpMTP (tessera#2747)


def _qwen4_module(monkeypatch):
    """The stock Qwen4 draft module: its own checkpoint-name rule (mtp.* -> model.*)."""
    import sys
    import types

    module = types.ModuleType("vllm.models.qwen4_exp.nvidia.mtp")
    module._remap_mtp_weight_name = (
        lambda name: name.replace("mtp.", "model.", 1) if name.startswith("mtp.") else None)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


class Qwen4ExpMTP:
    __module__ = "vllm.models.qwen4_exp.nvidia.mtp"
    config = SimpleNamespace(num_hidden_layers=40, mtp_num_hidden_layers=1)

    def named_modules(self):
        yield "", self
        yield "model.layers.0.mlp.experts", SimpleNamespace()
        yield "model.layers.0.self_attn.qkv_proj", SimpleNamespace()


def test_qwen4_mtp_declarations_map_through_the_drafts_own_rule(monkeypatch):
    _qwen4_module(monkeypatch)
    sources = ["mtp.layers.0.mlp.experts", "mtp.layers.0.self_attn.qkv_proj",
               "model.language_model.layers.0.mlp.experts"]        # a body target: skipped
    assert census.draft_declared_in_module_space(Qwen4ExpMTP(), sources) == {
        "mtp.layers.0.mlp.experts": "model.layers.0.mlp.experts",
        "mtp.layers.0.self_attn.qkv_proj": "model.layers.0.self_attn.qkv_proj"}


def test_qwen4_mtp_mapping_refuses_a_missing_module_or_another_class(monkeypatch):
    _qwen4_module(monkeypatch)
    with pytest.raises(ValueError, match="no module 'model.layers.0.self_attn.o_proj'"):
        census.draft_declared_in_module_space(Qwen4ExpMTP(), ["mtp.layers.0.self_attn.o_proj"])
    with pytest.raises(ValueError, match="no declared Tessera target"):
        census.draft_declared_in_module_space(Qwen4ExpMTP(), ["model.language_model.layers.0.x"])

    other = type("Qwen4ExpMTP", (Qwen4ExpMTP,), {"__module__": "elsewhere"})
    with pytest.raises(ValueError, match="stock Qwen4ExpMTP"):
        census.draft_declared_in_module_space(other(), ["mtp.layers.0.mlp.experts"])


def test_qwen4_partition_splits_the_draft_by_its_checkpoint_names():
    config = {"architectures": ["Qwen4MoeForConditionalGeneration"],
              "text_config": {"num_hidden_layers": 40, "mtp_num_hidden_layers": 1}}
    body = "model.language_model.layers.39.mlp.experts"
    mtp = "mtp.layers.0.mlp.experts"
    got_body, got_draft = census.partition_mtp_targets(config, {body: "BF16", mtp: "E2M1"})
    assert (got_body, got_draft) == ({body: "BF16"}, {mtp: "E2M1"})
    with pytest.raises(ValueError, match="outside the draft's 1 layer"):
        census.partition_mtp_targets(config, {body: "BF16", "mtp.layers.1.mlp.experts": "E2M1"})
    with pytest.raises(ValueError, match="both body and MTP"):
        census.partition_mtp_targets(config, {body: "BF16"})
    glm = {"model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"],
           "text_config": {"num_hidden_layers": 45, "num_nextn_predict_layers": 1}}
    assert census.partition_mtp_targets(
        glm, {"model.language_model.layers.44.x": 1, "model.language_model.layers.45.x": 2}) == (
        {"model.language_model.layers.44.x": 1}, {"model.language_model.layers.45.x": 2})


def test_qwen4_runtime_spelled_declarations_map_to_the_same_draft_module(monkeypatch):
    """The serving config accepts mtp.layers.{num_hidden_layers + i}; the census normalizes it
    to the checkpoint's draft index, and both spellings of one module are refused."""
    _qwen4_module(monkeypatch)
    assert census.draft_declared_in_module_space(Qwen4ExpMTP(), ["mtp.layers.40.mlp.experts"]) == {
        "mtp.layers.40.mlp.experts": "model.layers.0.mlp.experts"}
    with pytest.raises(ValueError, match="same Qwen4ExpMTP module 'model.layers.0.mlp.experts'"):
        census.draft_declared_in_module_space(
            Qwen4ExpMTP(), ["mtp.layers.0.mlp.experts", "mtp.layers.40.mlp.experts"])
    config = {"architectures": ["Qwen4MoeForConditionalGeneration"],
              "text_config": {"num_hidden_layers": 40, "mtp_num_hidden_layers": 1}}
    body = "model.language_model.layers.39.mlp.experts"
    assert census.partition_mtp_targets(config, {body: 1, "mtp.layers.40.mlp.experts": 2})[1] == {
        "mtp.layers.40.mlp.experts": 2}
    for outside in ("mtp.layers.41.mlp.experts", "mtp.layers.39.mlp.experts"):
        with pytest.raises(ValueError, match="outside the draft's 1 layer"):
            census.partition_mtp_targets(config, {body: 1, outside: 2})


def test_a_shared_target_vocabulary_record_is_not_a_draft_record(monkeypatch):
    """The target head and embedding installed in the draft write the target's records; only those
    exact slots, and only when they are the target's objects, leave the draft's inventory."""
    _qwen4_module(monkeypatch)
    head, embed, experts = SimpleNamespace(), SimpleNamespace(), SimpleNamespace()
    draft = Qwen4ExpMTP()
    draft.named_modules = lambda: iter([("", draft), ("lm_head", head),
                                        ("model.embed_tokens", embed),
                                        ("model.layers.0.mlp.experts", experts)])
    record = {"state": "served"}
    monkeypatch.setattr(census, "census", lambda model: {
        "lm_head": record, "model.embed_tokens": record, "model.layers.0.mlp.experts": record})
    monkeypatch.setattr(census, "rank_identity", lambda model: {"rank": 0, "world_size": 1})
    monkeypatch.setattr(census, "lane_refusals", lambda model: {})
    shared = SimpleNamespace(get_draft_model=lambda: draft,
                             get_model=lambda: SimpleNamespace(modules=lambda: iter((head, embed))))
    result = census.draft_worker_inventory(shared, ["mtp.layers.0.mlp.experts"])
    assert set(result["records"]) == {"model.layers.0.mlp.experts"}
    own = SimpleNamespace(get_draft_model=lambda: draft,
                          get_model=lambda: SimpleNamespace(modules=lambda: iter((experts,))))
    assert set(census.draft_worker_inventory(own, ["mtp.layers.0.mlp.experts"])["records"]) == {
        "lm_head", "model.embed_tokens", "model.layers.0.mlp.experts"}


def test_an_e2m1_t2_draft_requires_its_dense_and_routed_native_decoders():
    families = {"model.layers.0.self_attn.qkv_proj": "TESSERA_NVFP4",
                "model.layers.0.mlp.experts": "TESSERA_NVFP4"}
    structures = {"model.layers.0.self_attn.qkv_proj": "dense",
                  "model.layers.0.mlp.experts": "routed_moe"}
    contracts = dict.fromkeys(families, "e2m1_group16_ue4m3_dynamic_t2")
    decoder = lambda family, structure, operator: census.draft_native_decoder(
        family, structure, operator, platform="sm_121")
    assert census.required_draft_native_decoders(
        families, native_decoder=decoder, supported_families={"TESSERA_NVFP4"},
        structures=structures, contracts=contracts) == [
        "native_fused_window_dense_e2m1_t2", "native_routed_fused_window_e2m1_t2"]
    with pytest.raises(ValueError, match="no single native decoder"):
        decoder("TESSERA_NVFP4", "routed_moe", "e4m3_per_row_unfloored_t2")


# A one-step MTP draft census attests the k+1 generation step, not a decode it never runs.
#
# THE DEFECT THIS PINS.  ``tools/tessera_route_census.py --draft-routes`` accepts
# only ``num_speculative_tokens = 1``, and at k = 1 every generation step is M =
# k+1 = 2 for the target (it verifies the sampled token and the draft token) and
# for the draft (its one forward per step runs over the same scheduled tokens).
# No forward is one row.  The census nevertheless asked its decode phase for the
# contract's one-row decode regime and read the draft's decode phase from the
# observer's M1 bucket, which is unsatisfiable by construction.  Served run
# ``u4-BAL-20260928T0540Z-2c-r5`` (GLM-5.3 PACT BAL, TP2 GB10, eager) was
# REFUSED on 533 problems while every route was correct: the body's M2 records
# took the batch launch pair, and the draft expert stack served
# ``native_window_moe_compact_folded`` on both ranks.
#
# ``census_phase_plan`` derives the phase -> regime table and the exact M per
# phase from the speculative config -- prefill = the prompt, generation = k+1 --
# without touching ``contract.CENSUS_PHASE_REGIMES``.  An M1 target under k = 1
# means the draft was not engaged and still refuses; an M1 draft call is
# inconsistent with k = 1 and refuses.  ``decode_regime_served: false`` is
# stamped rather than passed or refused.
#
# The fixture is trimmed from the r5 receipt by tests/fixtures/generate_route_census_mtp_r5.py.
# The replay uses the original TCQ cells and the current census phase rules.
# These historical receipts do not attest the production WINDOW owner.

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "route_census_mtp_k1_r5.json"
PHASE_OF = {regime: phase for phase, regime in CENSUS_PHASE_REGIMES.items()}
PREFILL, GENERATION = PHASE_OF["batch"], PHASE_OF["decode"]


def _fixture():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _k1_plan(tool, fixture):
    return tool.census_phase_plan(fixture["draft"]["speculative_config"],
                                  prompt_tokens=fixture["prompt_tokens"])


def _replay(fixture, *, plan, with_draft=True):
    """Validate historical observations against current admission."""
    pytest.importorskip("torch")  # the routes that own the launch sets import torch
    tool = census
    from tessera.serving import bf16_route, fp8_route, moe_route, nvfp4_route
    from tessera.serving.scheme import (
        ROUTES, TESSERA_BF16, TESSERA_FAMILIES, TESSERA_FP8, TESSERA_NVFP4)

    config = fixture["config"]
    groups = config["quantization_config"]["config_groups"]
    declared = {t: g["scheme"]["family"] for g in groups.values() for t in g["targets"]}
    rungs = {t: tool.declared_rung(g["scheme"]) for g in groups.values() for t in g["targets"]}
    structures = {t: g["scheme"]["structure"] for g in groups.values() for t in g["targets"]}
    body, draft_declared = tool.partition_glm_mtp_targets(config, declared)
    mapping = fixture["declared_name_mapping"]
    ranks = fixture["ranks"]
    platform = fixture["platform"]
    draft = fixture["draft"]
    # Replay against the actual historical TCQ receipts, not current WINDOW admission.
    current = load_serving_contract()["lane_eligibility"]["cells"]
    archive = json.loads((ROOT / "tests/fixtures/t4_tcq_cells_historical.json").read_text())
    cells = [cell for cell in current if cell["family"] != "TESSERA_E2M1_K2"] + archive["cells"]
    return tool.validate_census_observations(
        phases_by_rank={phase: [rank["records"][phase] for rank in ranks]
                        for phase in (PREFILL, GENERATION)},
        identities=[rank["identity"] for rank in ranks],
        refusals_by_rank=[rank["lane_refusals"] for rank in ranks],
        declared={mapping[t]: family for t, family in body.items()},
        declared_rungs={mapping[t]: rungs[t] for t in body},
        phase_plan=plan, mode=fixture["serve_mode"], platform=platform,
        runtime_image=fixture["runtime"]["image"],
        execution_mode=fixture["runtime"]["execution_mode"], compiled=False,
        cells=cells,
        contract_for={TESSERA_NVFP4: nvfp4_route.ACTIVATION_CONTRACT,
                      TESSERA_FP8: fp8_route.ACTIVATION_CONTRACT,
                      TESSERA_BF16: bf16_route.ACTIVATION_CONTRACT},
        expected=lambda family, regime, kind, op: {
            (launch["symbol"], launch["decoder"])
            for cell in cells if cell["family"] == PAYLOAD_FAMILY_BY_ROUTE[family]
            and cell["regime"] == regime
            and cell["structure"] == ("routed_moe" if kind == "moe" else "dense")
            for launch in cell["executes"]},
        symbol_for={family: ROUTES[family]["gemm_symbol"] for family in TESSERA_FAMILIES},
        symbol_base=moe_route.census_symbol_base,
        families_by_route=PAYLOAD_FAMILY_BY_ROUTE,
        policy_prefixes=tuple(f"{family}:" for family in TESSERA_FAMILIES),
        draft=({"arms": draft["arms"], "declared": draft_declared,
                "rungs": {t: rungs[t] for t in draft_declared},
                "structures": {t: structures[t] for t in draft_declared},
                "source_to_module": draft["source_to_module"],
                "speculative_config": draft["speculative_config"],
                "batch_prompts": draft["requested_batch_prompts"],
                "native_decoder": lambda family, *_: moe_route.native_decoder(family),
                "supported_families": {TESSERA_FP8, TESSERA_BF16}}
               if with_draft else None))


# --- the plan ---------------------------------------------------------------

def test_without_a_draft_the_plan_is_the_contract_table_unchanged():
    plan = census.census_phase_plan(None, prompt_tokens=64)
    assert plan["phase_regimes"] == dict(CENSUS_PHASE_REGIMES)
    assert plan["expected_m"] is None
    assert plan["decode_regime_served"] is True
    assert plan["num_speculative_tokens"] is None and plan["generation_step_m"] is None


def test_the_k1_plan_expects_the_prompt_and_k_plus_one_on_batch_cells():
    plan = _k1_plan(census, _fixture())
    assert plan["phase_regimes"] == {PREFILL: "batch", GENERATION: "batch"}
    assert plan["expected_m"] == {PREFILL: 64, GENERATION: 2}
    assert plan["decode_regime_served"] is False
    assert plan["num_speculative_tokens"] == 1 and plan["generation_step_m"] == 2


@pytest.mark.parametrize("config,prompt", [
    ({"method": "mtp", "num_speculative_tokens": 2}, 64),
    ({"method": "mtp", "num_speculative_tokens": 1}, 2),
    ({"method": "mtp", "num_speculative_tokens": 1}, None),
])
def test_the_plan_keeps_k1_only_and_refuses_an_indistinguishable_prompt(config, prompt):
    with pytest.raises(ValueError):
        census.census_phase_plan(config, prompt_tokens=prompt)


def test_a_collapsed_table_names_its_phases_through_the_contract():
    """Both phases are batch under k=1; the shape check must not StopIteration."""
    tool = census
    plan = _k1_plan(tool, _fixture())
    record = {"shape": "M64:N8:K8"}
    records = {PREFILL: {"m": record}, GENERATION: {"m": dict(record, shape="M2:N8:K8")}}
    assert tool.driven_phase_pair(plan["phase_regimes"]) == (PREFILL, GENERATION)
    assert tool.phase_shape_problems(records, phase_regimes=plan["phase_regimes"],
                                     phase_plan=plan, require_each_owner=True) == []


# --- the served records -----------------------------------------------------


@pytest.mark.parametrize(("fields", "kind", "child", "agrees"), [
    pytest.param({"structure": "routed_moe"}, "moe", True, True, id="matching"),
    pytest.param({"structure": "dense"}, "moe", True, False, id="dense-declaration"),
    pytest.param({"structure": "embedding_gather"}, "moe", True, False, id="embedding-declaration"),
    pytest.param({"structure": "routed_moe"}, "embedding_gather", True, False, id="embedding-record"),
    pytest.param({"structure": "routed_moe"}, "dense", True, False, id="dense-record"),
    pytest.param({"structure": "dense"}, "dense", True, False, id="dense-child"),
    pytest.param({}, "dense", False, True, id="omitted-structure"),
    pytest.param({"structure": None}, "dense", False, False, id="null-structure"),
    pytest.param({"structure": "invalid"}, "dense", False, False, id="invalid-structure"),
])
def test_draft_census_checks_declared_structure(fields, kind, child, agrees):
    tool = census
    fixture = _fixture()
    plan = _k1_plan(tool, fixture)
    family, operator = "TESSERA_BF16", "bf16_unquantized"
    source, module = next(iter(fixture["draft"]["source_to_module"].items()))
    if kind == "dense":
        source, module = (name.removesuffix("experts") + "down_proj" for name in (source, module))
    name = module + ".routed_experts" if child else module
    structure = fields.get("structure", "dense")
    cell_structure = {"moe": "routed_moe", "dense": "dense"}.get(kind, "routed_moe")
    cell = next(c for c in load_serving_contract()["lane_eligibility"]["cells"]
                if c["family"] == PAYLOAD_FAMILY_BY_ROUTE[family] and c["regime"] == "batch"
                and c["structure"] == cell_structure and c["platform"] == "sm_121"
                and "eager" in c["runtime"]["execution_modes"]
                and c["activation_contract"] == operator and "5be13705" in c["runtime"]["image"])
    symbol, decoder = (cell["executes"][0][k] for k in ("symbol", "decoder"))
    identity = {"rank": 0, "local_rank": 0, "world_size": 1,
                "platform_token": cell["platform"], "runtime_image": cell["runtime"]["image"]}

    def records(target, m, observed):
        return {target: {"kind": observed, "state": "served", "policy": f"{family}:resident",
                         "contract": operator, "shape": f"M{m}:N64:K64",
                         "symbol": symbol, "decoder": decoder}}

    prefill_m, generation_m = (plan["expected_m"][p] for p in (PREFILL, GENERATION))
    mapping = {source: module}
    row = {"identity": identity, "name_mapping": mapping, "lane_refusals": {},
           "calls": 2, "unclassified_calls": 0, "mixed_shape_calls": 0,
           "by_regime": {"batch": {"calls": 2, "first_m": prefill_m, "latest_m": generation_m,
                                    "first": records(name, prefill_m, kind),
                                    "latest": records(name, generation_m, kind)}}}
    check_body = (structure, kind) == ("dense", "dense")
    body_name = "body.routed_experts" if check_body and child else "body"
    body_kind = "dense" if cell_structure == "dense" else "moe"
    result = tool.validate_census_observations(
        phases_by_rank={p: [records(body_name, m, body_kind)] for p, m in plan["expected_m"].items()},
        identities=[identity], refusals_by_rank=[{}], declared={"body": family},
        declared_rungs={"body": 1024},
        module_schemes={"body": dict(fields, family=family)} if check_body else None,
        phase_plan=plan, mode="resident", platform=cell["platform"],
        runtime_image=cell["runtime"]["image"], execution_mode="eager", compiled=False, cells=[cell],
        contract_for={family: operator}, expected=lambda *_: {(symbol, decoder)},
        symbol_for={}, symbol_base=lambda value: value, families_by_route=PAYLOAD_FAMILY_BY_ROUTE,
        policy_prefixes=(f"{family}:",),
        draft={"arms": {"decode_arm": [row]}, "declared": {source: family}, "rungs": {source: 1024},
               "structures": tool.draft_declared_structures({source: fields}, mapping),
               "source_to_module": mapping,
               "batch_prompts": 0, "speculative_config": fixture["draft"]["speculative_config"],
               "native_decoder": lambda *_: decoder, "supported_families": {family}})
    agreement = result["draft"]["cell_launch_agreement"]
    (block,) = agreement["structures"].values()
    coverage = dict.fromkeys(CENSUS_PHASE_REGIMES, int(agrees))
    assert {p: row["covered_by_cell"] for p, row in block["phases"].items()} == coverage
    assert agreement["agrees"] is agrees
    if agrees:
        assert result["problems"] == []
    else:
        for phase in CENSUS_PHASE_REGIMES:
            assert any(p.startswith(f"draft rank 0 {phase}: {name} structure={structure!r} kind={kind!r}")
                       for p in result["problems"]), result["problems"]
    if check_body:
        body_agreement = result["cell_launch_agreement"]
        assert body_agreement["agrees"] is agrees
        assert {p: row["covered_by_cell"]
                for p, row in body_agreement["structures"]["dense"]["phases"].items()} == coverage
        if not agrees:
            for phase in CENSUS_PHASE_REGIMES:
                assert any(p.startswith(f"{phase}: {body_name} structure='dense' kind='dense'")
                           for p in result["problems"])


@pytest.mark.parametrize(("target_drop", "mutation", "expected_fragment"), [
    ((), {"world_size": 2}, "world size differs from target TP1"),
    ((), {"local_rank": 1}, "local_rank differs from the target worker"),
    ((), {"local_rank": False}, "local_rank differs from the target worker"),
    ((), {"local_rank": None}, "local_rank differs from the target worker"),
    (("local_rank",), {"local_rank": None}, "local_rank differs from the target worker"),
], ids=["world_size", "local_rank_int", "local_rank_bool", "local_rank_none", "target_absent_draft_null"])
def test_draft_world_size_mismatch_refuses_draft_cell_credit(target_drop, mutation, expected_fragment):
    """A draft worker declaring a mismatched topology or local_rank must fail and earn zero draft credit."""
    tool, fixture = census, _fixture()
    plan = _k1_plan(tool, fixture)
    cell = next(c for c in load_serving_contract()["lane_eligibility"]["cells"]
                if c["platform"] == "sm_121" and c["family"] == "TESSERA_E4M3_K1"
                and c["structure"] == "dense" and c["regime"] == "batch"
                and not c["runtime"].get("exact_image_only"))
    family, operator = "TESSERA_FP8", cell["activation_contract"]
    symbol, decoder = cell["executes"][0]["symbol"], cell["executes"][0]["decoder"]
    target_identity = {"rank": 0, "local_rank": 0, "world_size": 1, "node": "sparky", "device": "cuda:0",
                       "platform_token": cell["platform"], "runtime_image": cell["runtime"]["image"]}
    draft_identity = dict(target_identity, **mutation)
    for key in target_drop:
        target_identity.pop(key, None)
    source = "model.language_model.layers.45.mlp.w"
    module = "model.layers.45.mtp_block.mlp.w"
    fields = {"structure": "dense", "q256": 1024, "activation_contract": operator}

    def records(target, m):
        return {target: {"kind": "dense", "state": "served", "policy": f"{family}:resident",
                         "contract": operator, "shape": f"M{m}:N64:K64",
                         "symbol": symbol, "decoder": decoder}}

    prefill_m, generation_m = (plan["expected_m"][p] for p in (PREFILL, GENERATION))
    mapping = {source: module}
    row = {"identity": draft_identity, "name_mapping": mapping, "lane_refusals": {},
           "calls": 2, "unclassified_calls": 0, "mixed_shape_calls": 0,
           "by_regime": {"batch": {"calls": 2, "first_m": prefill_m, "latest_m": generation_m,
                                   "first": records(module, prefill_m),
                                   "latest": records(module, generation_m)}}}
    result = tool.validate_census_observations(
        phases_by_rank={p: [records("body", m)] for p, m in plan["expected_m"].items()},
        identities=[target_identity], refusals_by_rank=[{}], declared={"body": family},
        declared_rungs={"body": 1024}, module_schemes={"body": dict(fields, family=family)},
        phase_plan=plan, mode="resident", platform=cell["platform"],
        runtime_image=cell["runtime"]["image"], execution_mode="eager", compiled=False, cells=[cell],
        contract_for={family: operator}, expected=lambda *_: {(symbol, decoder)},
        symbol_for={}, symbol_base=lambda value: value, families_by_route=PAYLOAD_FAMILY_BY_ROUTE,
        policy_prefixes=(f"{family}:",),
        draft={"arms": {"decode_arm": [row]}, "declared": {source: family}, "rungs": {source: 1024},
               "structures": tool.draft_declared_structures({source: fields}, mapping),
               "source_to_module": mapping,
               "batch_prompts": 0, "speculative_config": fixture["draft"]["speculative_config"],
               "native_decoder": lambda *_: decoder, "supported_families": {family}})
    assert any(expected_fragment in p for p in result["problems"]), result["problems"]
    agreement = result["draft"]["cell_launch_agreement"]
    assert agreement["agrees"] is False
    for phase in CENSUS_PHASE_REGIMES:
        detail = agreement["structures"]["dense"]["phases"][phase]
        assert detail["covered_by_cell"] == 0 and detail["cells"] == {}


def test_the_r5_records_replay_clean_under_the_k1_plan():
    """Current agreement: r5's records replay with only the BF16 withdrawal refused.

    Contract v62 withdrew the BF16 cells and the folded launches. The folded
    BF16 body and draft records the fixture kept have no current cell and no
    current native decode coverage. Everything else -- plan, shapes, sources,
    the launch the draft's own coverage names -- replays as r5 ran it. The
    folded decoder below is the receipt's own word for what ran, not a claim
    about the current dispatch.
    """
    tool = census
    fixture = _fixture()
    plan = _k1_plan(tool, fixture)
    checked = _replay(fixture, plan=plan)
    problems = checked["problems"]
    assert problems
    names = set()
    for rank_i, rank in enumerate(fixture["ranks"]):
        for phase_records in rank["records"].values():
            for name, record in phase_records.items():
                if record["policy"].partition(":")[0] == "TESSERA_BF16":
                    names.add(name)
                    names.add(f"rank{rank_i}/{name}")
    for module in fixture["draft"]["source_to_module"].values():
        names.add(module)
        for rank_i in range(len(fixture["ranks"])):
            names.add(f"rank{rank_i}/{module}")
    for problem in problems:
        assert ("folded" in problem or "compact_bf16" in problem
                or any(name in problem for name in names)), problem
    assert plan["decode_regime_served"] is False
    assert checked["histogram"][GENERATION]["regime"] == "batch"
    draft = checked["draft"]
    assert draft["phase_sources"] == {GENERATION: "decode_arm/latest_batch",
                                      PREFILL: "decode_arm/first_batch"}
    assert draft["phase_expected_m"] == {PREFILL: 64, GENERATION: 2}
    shapes = {phase: {r["shape"] for r in records.values()}
              for phase, records in draft["records"].items()}
    assert shapes == {PREFILL: {"M64:N2048:K4096"}, GENERATION: {"M2:N2048:K4096"}}
    assert draft["decoder_coverage"]["phases"][GENERATION]["decoders"] == {
        "native_window_moe_compact_folded": 2}


def test_a_one_row_target_under_k1_is_refused_as_the_draft_not_engaged():
    tool = census
    fixture = _fixture()
    for rank in fixture["ranks"]:
        for record in rank["records"][GENERATION].values():
            record["shape"] = "M1:" + record["shape"].split(":", 1)[1]
    problems = _replay(fixture, plan=_k1_plan(tool, fixture))["problems"]
    engaged = [p for p in problems if "the MTP draft was not engaged" in p]
    assert len(engaged) == 2 * len(fixture["ranks"][0]["records"][GENERATION]), problems


def test_a_one_row_draft_call_under_k1_is_refused_as_inconsistent():
    tool = census
    fixture = _fixture()
    for row in fixture["draft"]["arms"]["decode_arm"]:
        batch = row["by_regime"]["batch"]
        latest = copy.deepcopy(batch["latest"])
        for record in latest.values():
            record["shape"] = "M1:" + record["shape"].split(":", 1)[1]
        row["by_regime"]["decode"] = {"calls": 1, "first": latest, "first_m": 1,
                                      "latest": latest, "latest_m": 1}
        row["calls"] += 1
    problems = _replay(fixture, plan=_k1_plan(tool, fixture))["problems"]
    inconsistent = [p for p in problems
                    if "inconsistent with num_speculative_tokens=1" in p]
    assert len(inconsistent) == len(fixture["draft"]["arms"]["decode_arm"]), problems


def test_one_draft_call_cannot_stand_for_both_phases():
    tool = census
    fixture = _fixture()
    for row in fixture["draft"]["arms"]["decode_arm"]:
        batch = row["by_regime"]["batch"]
        batch.update(calls=1, latest=batch["first"], latest_m=batch["first_m"])
    problems = _replay(fixture, plan=_k1_plan(tool, fixture))["problems"]
    assert any("would quote the same call" in p for p in problems), problems
    assert any("not the k+1=M2 generation step" in p for p in problems), problems


def test_a_prefill_that_is_not_the_prompt_is_refused():
    tool = census
    fixture = _fixture()
    for rank in fixture["ranks"]:
        for record in rank["records"][PREFILL].values():
            record["shape"] = "M32:" + record["shape"].split(":", 1)[1]
    problems = _replay(fixture, plan=_k1_plan(tool, fixture))["problems"]
    assert any("M32 is not the M64 of one full prefill" in p for p in problems), problems


def test_the_speculative_scope_is_stamped_into_the_receipt():
    """The plan's scope fields reach the receipt of every MTP census, with or without the
    draft's own routes (tessera#702: a body-only census of a pass-through draft)."""
    source = TOOL.read_text()
    gate = source.index(
        "    if args.speculative_config is not None:\n        # THE SCOPE TRAVELS WITH THE RECEIPT.")
    block = source[gate:source.index("        })", gate)]
    for key, field in (("decode_regime_served", "decode_regime_served"),
                       ("num_speculative_tokens", "num_speculative_tokens"),
                       ("generation_step_m", "generation_step_m"),
                       ("phase_regimes", "phase_regimes"),
                       ("phase_expected_m", "expected_m")):
        assert f'"{key}": phase_plan["{field}"],' in block, key
