"""The exporter reads reachability from each architecture's active receipt.

Selected construction proves that the quant config sees a module. It does
not prove a weight load or a forward result. Historical receipts remain
available, but do not add a second active row for an architecture.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import importlib.resources
import json
import os
import threading
from pathlib import Path

import pytest

from tessera.serving import contract
from tessera.serving.contract import (
    CONSTRUCTION_CENSUS_SCHEMA, CONSTRUCTION_SCHEMA, classify_construction,
    construction_entry, construction_entry_from_receipt, load_serving_contract,
    normalise_module, require_stock_target_names, validate_serving_contract, vllm_module_name)

from serving_construction_support import _census_module

ROOT = Path(__file__).resolve().parents[1]


RECEIPTS = [ROOT / entry["receipt"] for entry in
            load_serving_contract()["construction"]["architectures"]]


def test_contract_block_is_derived_from_the_receipts():
    """The table is the receipts, not a transcription of them."""
    contract = load_serving_contract()
    block = contract["construction"]
    assert block["schema"] == CONSTRUCTION_SCHEMA
    derived = []
    for path in RECEIPTS:
        entry = construction_entry_from_receipt(json.loads(path.read_text()))
        entry["receipt"] = str(path.relative_to(ROOT))
        derived.append(entry)
    derived.sort(key=lambda e: e["architecture"])
    assert block["architectures"] == derived, (
        "runtime_contract.json's construction block does not match the census receipts. "
        "Regenerate it from docs/measurements/construction/ rather than editing it: a row "
        "typed by hand is the assertion principle 14 refuses.")


@pytest.mark.parametrize("path", RECEIPTS, ids=lambda p: p.stem)
def test_receipt_is_a_census_of_one_image(path):
    receipt = json.loads(path.read_text())
    assert receipt["schema"] == CONSTRUCTION_CENSUS_SCHEMA
    for key in ("image", "image_id", "vllm"):
        assert receipt["runtime"][key] not in ("", None, "unstamped"), (
            f"{path.name} does not say which runtime it observed; a construction answer is a "
            "property of the image and an unstamped one cannot be checked against a serve")
    assert receipt["linears"], "a census that found no Linear observed nothing"


def test_normalise_collapses_every_repeat_index():
    assert (normalise_module("language_model.model.layers.7.self_attn.o_proj")
            == "language_model.model.layers.*.self_attn.o_proj")
    # Not only ``layers.N``: the vision tower spells its stack ``blocks.N``, and
    # a census that normalised one spelling published 300 near-identical rows.
    assert normalise_module("visual.blocks.23.attn.qkv") == "visual.blocks.*.attn.qkv"
    assert normalise_module("model.layers.0.mlp.experts.11.down_proj") == \
        "model.layers.*.mlp.experts.*.down_proj"




def test_qwen_is_the_control():
    """Every Qwen Linear IS offered, which is why this went unseen for so long."""
    entry = construction_entry(["Qwen3ForCausalLM"])
    assert entry is not None
    assert entry["never_offered"] == []
    for leaf in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj"):
        assert classify_construction(entry, f"model.layers.0.{leaf}")[0] == "offered"


def test_lfm_routes_the_routed_expert_stack():
    """The EUGR launch target offers LFM's non-Linear expert stack to the plugin."""
    entry = construction_entry(["Lfm2MoeForCausalLM"])
    assert entry is not None, "the pinned LFM census receipt is not in the contract"
    assert entry["runtime"]["image"] == (
        "eugr/spark-vllm@sha256:"
        "0afec8d4f79f44685a1ddf758659d33aef3b0f3ec9068e5a7cd1108d30e5581c"
    )
    verdict, pattern = classify_construction(
        entry, "model.layers.2.feed_forward.experts")
    assert verdict == "offered", (verdict, pattern)
    assert pattern == "model.layers.*.feed_forward.experts"


@pytest.fixture
def parses(monkeypatch):
    """Each JSON parse during the test: the packaged contract costs one per load."""
    calls, real = [], json.loads
    monkeypatch.setattr(json, "loads", lambda *args, **kwargs: (calls.append(1), real(*args, **kwargs))[1])
    return calls


def test_construction_entry_parses_an_unchanged_packaged_contract_once(parses):
    expected = construction_entry(["Qwen3ForCausalLM"])
    parses.clear()
    assert [construction_entry(["Qwen3ForCausalLM"]) for _ in range(3)] == [expected] * 3
    assert parses == [], "an unchanged packaged contract was parsed and validated again"


def _respaced(raw):
    """The same contract in different bytes of the same length."""
    at = raw.index(b'": ')
    return raw[:at] + b'" :' + raw[at + 3:]


def _serve_packaged(monkeypatch, resource):
    """Serve ``resource`` as the packaged directory through the real ``contract_path()``."""
    real = importlib.resources.files
    monkeypatch.setattr(importlib.resources, "files",
                        lambda package: resource if package == contract.__package__ else real(package))


def test_a_same_size_rewrite_that_keeps_mtime_is_parsed_again(parses, monkeypatch, tmp_path):
    """#3084 R1: a stat key would serve the old contract after this rewrite."""
    packaged = tmp_path / contract.CONTRACT_FILENAME
    packaged.write_bytes(contract.contract_path().read_bytes())
    _serve_packaged(monkeypatch, tmp_path)
    expected = construction_entry(["Qwen3ForCausalLM"])
    before = packaged.stat()
    packaged.write_bytes(_respaced(packaged.read_bytes()))
    os.utime(packaged, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = packaged.stat()
    assert [getattr(after, key) for key in ("st_dev", "st_ino", "st_mtime_ns", "st_size")] == [
        getattr(before, key) for key in ("st_dev", "st_ino", "st_mtime_ns", "st_size")]
    parses.clear()
    assert [construction_entry(["Qwen3ForCausalLM"]) for _ in range(2)] == [expected] * 2
    assert parses == [1], "changed packaged bytes must be parsed exactly once"


def test_a_changed_resource_with_no_file_behind_it_is_parsed_again(parses, monkeypatch):
    """#3084 R1: a Traversable that is not a path must not be served from a process cache."""
    class Resource:
        raw = contract.contract_path().read_bytes()
        def joinpath(self, name):
            return self
        def read_bytes(self):
            return self.raw
        def read_text(self, encoding):
            return self.raw.decode(encoding)
    resource = Resource()
    _serve_packaged(monkeypatch, resource)
    expected = construction_entry(["Qwen3ForCausalLM"])
    resource.raw = _respaced(resource.raw)
    parses.clear()
    assert [construction_entry(["Qwen3ForCausalLM"]) for _ in range(2)] == [expected] * 2
    assert parses == [1], "changed resource bytes must be parsed exactly once"


def test_concurrent_first_lookups_parse_the_packaged_contract_once(parses, monkeypatch, tmp_path):
    packaged = tmp_path / contract.CONTRACT_FILENAME
    packaged.write_bytes(contract.contract_path().read_bytes())
    _serve_packaged(monkeypatch, tmp_path)
    expected = construction_entry(["Qwen3ForCausalLM"])
    packaged.write_bytes(_respaced(packaged.read_bytes()))
    parses.clear()
    barrier = threading.Barrier(4, timeout=5)
    def lookup():
        barrier.wait()
        return construction_entry(["Qwen3ForCausalLM"])
    with ThreadPoolExecutor(4) as pool:
        assert [future.result() for future in [pool.submit(lookup) for _ in range(4)]] == [expected] * 4
    assert parses == [1], "concurrent first lookups parsed the same contract more than once"


def test_mutating_a_returned_entry_does_not_change_the_next_answer():
    entry = construction_entry(["Qwen3ForCausalLM"])
    expected = copy.deepcopy(entry)
    for value in entry.values():
        if isinstance(value, (dict, list)):
            value.clear()
    entry.clear()
    assert construction_entry(["Qwen3ForCausalLM"]) == expected


@pytest.mark.parametrize("name", ["load_serving_contract", "contract_path", "validate_serving_contract"])
def test_a_replaced_contract_loader_is_called_on_every_lookup(name, monkeypatch):
    construction_entry(["Qwen3ForCausalLM"])
    calls, real = [], getattr(contract, name)
    monkeypatch.setattr(contract, name, lambda *args, **kwargs: (calls.append(1), real(*args, **kwargs))[1])
    construction_entry(["Qwen3ForCausalLM"])
    construction_entry(["Qwen3ForCausalLM"])
    assert calls == [1, 1], f"a replaced {name} was bypassed by the construction cache"


def test_an_uncensused_architecture_answers_none_rather_than_yes():
    assert construction_entry(["NoSuchModelForCausalLM"]) is None


# --- a pattern whose members disagreed is not a clearance (#204) -----------
#
# The census does NOT let the last member win: when two modules under one
# normalised pattern answer differently it keeps the first value and records
# the exact prefixes that differ under ``disagreements``
# (``tools/tessera_construction_census.py``'s ``census``).  Derivation used to
# read only the first member's ``offered_to_quant_config`` and drop that field
# on the floor, so a pattern the census SAW disagree became an unconditional
# ``offered`` for every one of its members -- a clearance to delete a
# ``<module>.weight`` the runtime may build with ``quant_config=None``, which is
# the exact artifact this block exists to prevent.  A normalised pattern whose
# observed members disagree predicts nothing about the members that were not
# observed (the GLM receipt is a 4-layer cut of a 92-layer model), so the only
# honest verdict is that the pattern does not answer.


def _receipt(name):
    return json.loads((ROOT / "docs" / "measurements" / "construction" / name).read_text())


def _with_disagreement(receipt, pattern, field, prefixes):
    """The census's own disagreement schema, written onto a committed receipt."""
    row = next(r for r in receipt["linears"] if r["prefix_pattern"] == pattern)
    row.setdefault("disagreements", {})[field] = list(prefixes)
    return receipt


def test_a_first_offered_pattern_with_a_disagreeing_member_clears_nobody():
    receipt = _with_disagreement(
        _receipt("qwen3-0.6b.json"), "model.layers.*.mlp.down_proj",
        "offered_to_quant_config", ["model.layers.1.mlp.down_proj"])
    entry = construction_entry_from_receipt(receipt)
    for module in ("model.layers.1.mlp.down_proj", "model.layers.0.mlp.down_proj"):
        verdict, pattern = classify_construction(entry, module)
        assert (verdict, pattern) == ("disagreement", "model.layers.*.mlp.down_proj"), module
    assert entry["disagreements"] == [
        {"prefix_pattern": "model.layers.*.mlp.down_proj",
         "fields": {"offered_to_quant_config": ["model.layers.1.mlp.down_proj"]}}], (
        "the derived entry dropped the disagreement the census recorded")
    assert "model.layers.*.mlp.down_proj" not in entry["offered"], (
        "a pattern the census saw disagree cannot sit in the clearance list")
    # Every other pattern in the same receipt is unaffected.
    assert classify_construction(entry, "model.layers.0.self_attn.o_proj")[0] == "offered"


def test_the_inverse_ordering_says_disagreement_rather_than_never_offered():
    """First member unoffered, a later one offered: still not an answer.

    This ordering fails safe for the exporter -- ``never_offered`` refuses too
    -- but it refuses for a reason the census did not observe, and a refusal
    that names the wrong fact is not something a producer can act on.
    """
    pattern = "language_model.model.layers.*.self_attn.o_proj"
    receipt = _with_disagreement(
        _receipt("glm53-flash-4layer.json"), pattern, "offered_to_quant_config",
        ["language_model.model.layers.3.self_attn.o_proj"])
    entry = construction_entry_from_receipt(receipt)
    verdict, seen = classify_construction(
        entry, "model.language_model.layers.3.self_attn.o_proj")
    assert (verdict, seen) == ("disagreement", pattern)
    assert [row["prefix_pattern"] for row in entry["disagreements"]] == [pattern]


def test_the_committed_receipts_are_the_homogeneous_control():
    """No committed census observed a disagreement, so nothing above moves them."""
    for path in RECEIPTS:
        entry = construction_entry_from_receipt(json.loads(path.read_text()))
        assert entry.get("disagreements", []) == [], path.name
    entry = construction_entry(["Qwen3ForCausalLM"])
    assert classify_construction(entry, "model.layers.0.mlp.down_proj")[0] == "offered"


def test_validator_refuses_a_disagreeing_pattern_that_is_also_cleared():
    """A hand-typed block cannot list a pattern as both disagreeing and offered."""
    contract = _contract_with(json.loads(json.dumps(load_serving_contract()["construction"])))
    entry = contract["construction"]["architectures"][0]
    entry["disagreements"] = [
        {"prefix_pattern": entry["offered"][0],
         "fields": {"offered_to_quant_config": ["a.0.b"]}}]
    with pytest.raises(ValueError, match="disagreed"):
        validate_serving_contract(contract)


def test_validator_refuses_an_empty_disagreement_row():
    contract = _contract_with(json.loads(json.dumps(load_serving_contract()["construction"])))
    entry = contract["construction"]["architectures"][0]
    entry["disagreements"] = [{"prefix_pattern": "model.layers.*.mlp.down_proj", "fields": {}}]
    with pytest.raises(ValueError, match="fields"):
        validate_serving_contract(contract)


def _contract_with(block):
    contract = json.loads(json.dumps(load_serving_contract()))
    contract["construction"] = block
    return contract


def test_validator_refuses_a_module_that_is_both_offered_and_not():
    contract = _contract_with(json.loads(json.dumps(load_serving_contract()["construction"])))
    entry = contract["construction"]["architectures"][0]
    entry["offered"] = sorted(entry["offered"] + [entry["never_offered"][0]["prefix_pattern"]])
    with pytest.raises(ValueError, match="both offered and never offered"):
        validate_serving_contract(contract)


def test_validator_refuses_two_censuses_of_one_architecture():
    contract = _contract_with(json.loads(json.dumps(load_serving_contract()["construction"])))
    entries = contract["construction"]["architectures"]
    entries.append(json.loads(json.dumps(entries[0])))
    with pytest.raises(ValueError, match="censused twice"):
        validate_serving_contract(contract)


def test_validator_refuses_an_unstamped_runtime():
    contract = _contract_with(json.loads(json.dumps(load_serving_contract()["construction"])))
    contract["construction"]["architectures"][0]["runtime"]["image_id"] = ""
    with pytest.raises(ValueError, match="image_id is empty"):
        validate_serving_contract(contract)


# --- vllm_module_name against vLLM's own WeightsMapper (#108) --------------
#
# ``vllm_module_name`` is the one place the producer computes what vLLM WOULD
# do rather than reading what it DID, and principle 14 does not have an
# exemption for "the algorithm is code, not a table".  The algorithm genuinely
# is code -- ``WeightsMapper._map_name_with_shard`` -- so it cannot be derived
# from the census table alone.  What closes the gap is a pair of gates:
#
#   * these tests, which pin the semantics vLLM 0.28 has, in the pure suite;
#   * ``tests/test_serving_name_mapping.py::test_vllm_module_name_agrees_with_
#     the_real_weights_mapper``, which runs the SAME names through the real
#     ``WeightsMapper`` inside the serving image and refuses on any
#     disagreement.  That one is the attestation; this one is the description.
#
# and the refusal below, which keeps the description from silently covering a
# field it never implemented.


def _mapper_entry(table):
    """A construction entry carrying nothing but a mapper table."""
    return {"architecture": "StubForCausalLM", "hf_to_vllm_mapper_unstacked": table,
            "offered": [], "never_offered": []}


@pytest.mark.parametrize("architectures,detail", [
    (None, "architectures"), ([], "architectures"), ("Qwen3ForCausalLM", "architectures"),
    ([""], "architectures"), ([{}], "architectures"),
    (["UnknownMappedModel"], "UnknownMappedModel"),
    (["Qwen3ForCausalLM", "UnknownMappedModel"], "UnknownMappedModel"),
])
def test_stock_targets_require_a_census_for_every_architecture(architectures, detail):
    qwen = dict(_mapper_entry({}), architecture="Qwen3ForCausalLM")
    with pytest.raises(ValueError) as caught:
        require_stock_target_names(architectures, contract={"construction": {"architectures": [qwen]}})
    assert detail in str(caught.value) and "#1835" in str(caught.value)


def test_stock_targets_accept_only_attested_renames():
    mapper = {"orig_to_new_prefix": {"model.": "language_model."},
              "orig_to_new_substr": {".conv.": ".short_conv."}}
    entry = _mapper_entry(mapper)
    contract = {"construction": {"architectures": [entry]}}
    architectures = [entry["architecture"]]
    require_stock_target_names(architectures, contract=contract)
    mapper["orig_to_new_prefix"]["model."] = None
    with pytest.raises(ValueError, match="orig_to_new_prefix"):
        require_stock_target_names(architectures, contract=contract)
    mapper["orig_to_new_prefix"].clear()
    mapper["orig_to_new_suffix"] = {".old": ".new"}
    with pytest.raises(ValueError, match="orig_to_new_suffix"):
        require_stock_target_names(architectures, contract=contract)
    mapper["orig_to_new_suffix"].clear()
    mapper["orig_to_new_unknown"] = {"model.": "model."}
    with pytest.raises(ValueError, match="orig_to_new_unknown") as caught:
        require_stock_target_names(architectures, contract=contract)
    assert entry["architecture"] in str(caught.value) and "#1835" in str(caught.value)


def test_a_substring_rule_replaces_one_occurrence_not_every_one():
    """``key.replace(substr, new_key, 1)`` -- vLLM 0.28 utils.py, ``_map_name_with_shard``."""
    entry = _mapper_entry({"orig_to_new_substr": {".block.": ".layer."}})
    assert vllm_module_name(entry, "model.block.0.block.1.proj") == \
        "model.layer.0.block.1.proj"


def test_prefix_rules_fall_through_instead_of_stopping_at_the_first_match():
    """vLLM's prefix loop has no ``break``: a later rule sees the rewritten key."""
    entry = _mapper_entry({"orig_to_new_prefix": {"model.": "language_model.",
                                                  "language_model.": "lm."}})
    assert vllm_module_name(entry, "model.layers.0.mlp.down_proj") == "lm.layers.0.mlp.down_proj"


def test_suffix_rules_fall_through_too():
    entry = _mapper_entry({"orig_to_new_suffix": {".a_proj": ".b_proj", ".b_proj": ".c_proj"}})
    assert vllm_module_name(entry, "model.layers.0.a_proj") == "model.layers.0.c_proj"


def test_a_renaming_rule_is_refused_rather_than_ignored():
    """``orig_to_new_renaming`` is a list of transformers ``WeightRenaming`` objects.

    It cannot be replayed from a JSON table, so a checkpoint whose class
    declares one gets a refusal that names the field -- not a name computed as
    though the rule were not there.
    """
    entry = _mapper_entry({"orig_to_new_renaming": [{"repr": "<WeightRenaming ...>"}]})
    with pytest.raises(ValueError, match="orig_to_new_renaming"):
        vllm_module_name(entry, "model.layers.0.mlp.down_proj")


def test_a_regex_rule_is_refused_rather_than_ignored():
    entry = _mapper_entry({"orig_to_new_regex": {r"layers\.(\d+)": r"blocks.\1"}})
    with pytest.raises(ValueError, match="orig_to_new_regex"):
        vllm_module_name(entry, "model.layers.0.mlp.down_proj")


def test_a_mapper_field_this_producer_has_never_seen_is_refused():
    """Pin the rule, not the roster: a field vLLM adds tomorrow refuses today."""
    entry = _mapper_entry({"orig_to_new_something_vllm_added": {"a": "b"}})
    with pytest.raises(ValueError, match="orig_to_new_something_vllm_added"):
        vllm_module_name(entry, "model.layers.0.mlp.down_proj")


def test_a_populated_stacked_map_is_refused_because_the_table_claims_to_be_unstacked():
    """``get_unstacked_mapper`` empties it; a non-empty one means the census fell back.

    vLLM applies ``orig_to_new_stacked`` inside ``_map_name``, so ignoring a
    populated one would be a silent divergence -- and the field is named
    ``hf_to_vllm_mapper_unstacked``, so a populated one is a contradiction in
    the receipt, not a case to implement.
    """
    entry = _mapper_entry({"orig_to_new_stacked": {".q_proj.": [".qkv_proj.", "q"]}})
    with pytest.raises(ValueError, match="orig_to_new_stacked"):
        vllm_module_name(entry, "model.layers.0.self_attn.q_proj")


def test_an_empty_stacked_map_is_not_a_refusal():
    """The census records only non-empty fields, but a receipt may spell it out."""
    entry = _mapper_entry({"orig_to_new_stacked": {},
                           "orig_to_new_prefix": {"model.": "lm."}})
    assert vllm_module_name(entry, "model.layers.0.mlp.down_proj") == "lm.layers.0.mlp.down_proj"


def test_a_dropped_name_is_still_a_refusal():
    entry = _mapper_entry({"orig_to_new_prefix": {"model.visual.": None}})
    with pytest.raises(ValueError, match="DROPS"):
        vllm_module_name(entry, "model.visual.blocks.0.attn.qkv")


# --- the census must not drop a mapper field on the way into the receipt ---


def test_the_census_records_every_mapper_field_the_runtime_declares():
    """The producer can only refuse a rule the receipt admits exists.

    ``_weights_mapper_table`` used to iterate a hardcoded four-name roster, so
    a model class declaring ``orig_to_new_regex`` or ``orig_to_new_renaming``
    produced a receipt that OMITTED the rule -- and a producer reading that
    receipt would map the name as though the rule were not there, with nothing
    on either side able to notice. Read the dataclass instead (AGENTS.md rule
    3: pin the rule, not the roster).
    """
    import dataclasses
    import re as _re

    @dataclasses.dataclass
    class FakeMapper:
        """The shape of vLLM's WeightsMapper, including the fields we refuse."""
        orig_to_new_renaming: list = dataclasses.field(default_factory=list)
        orig_to_new_regex: dict = dataclasses.field(default_factory=dict)
        orig_to_new_substr: dict = dataclasses.field(default_factory=dict)
        orig_to_new_stacked: dict = dataclasses.field(default_factory=dict)
        orig_to_new_prefix: dict = dataclasses.field(default_factory=dict)
        orig_to_new_suffix: dict = dataclasses.field(default_factory=dict)
        orig_to_new_invented_next_release: dict = dataclasses.field(default_factory=dict)

        def get_unstacked_mapper(self):
            return dataclasses.replace(self, orig_to_new_stacked={})

    class FakeClass:
        hf_to_vllm_mapper = FakeMapper(
            orig_to_new_regex={_re.compile(r"layers\.(\d+)"): r"blocks.\1"},
            orig_to_new_renaming=[object()],
            orig_to_new_prefix={"model.": "lm."},
            orig_to_new_stacked={".q_proj.": (".qkv_proj.", "q")},
            orig_to_new_invented_next_release={"x": "y"})

    table = _census_module()._weights_mapper_table(FakeClass)
    assert set(table) == {"orig_to_new_regex", "orig_to_new_renaming", "orig_to_new_prefix",
                          "orig_to_new_invented_next_release"}, (
        f"the census dropped a non-empty mapper field: {sorted(table)}")
    # ``get_unstacked_mapper`` empties the stacked map, so it is absent rather
    # than refused -- the producer only refuses a POPULATED one.
    assert "orig_to_new_stacked" not in table
    assert table["orig_to_new_regex"] == {r"layers\.(\d+)": r"blocks.\1"}
    assert table["orig_to_new_prefix"] == {"model.": "lm."}
    # And what the census recorded is exactly what the producer refuses on.
    with pytest.raises(ValueError, match="orig_to_new_regex"):
        vllm_module_name({"hf_to_vllm_mapper_unstacked": table}, "model.layers.0.mlp.down_proj")


def test_the_census_still_produces_the_tables_the_committed_receipts_carry():
    """The receipt shape did not move: the two committed censuses need no re-run."""
    import dataclasses

    @dataclasses.dataclass
    class PrefixOnly:
        orig_to_new_renaming: list = dataclasses.field(default_factory=list)
        orig_to_new_regex: dict = dataclasses.field(default_factory=dict)
        orig_to_new_substr: dict = dataclasses.field(default_factory=dict)
        orig_to_new_stacked: dict = dataclasses.field(default_factory=dict)
        orig_to_new_prefix: dict = dataclasses.field(default_factory=dict)
        orig_to_new_suffix: dict = dataclasses.field(default_factory=dict)

        def get_unstacked_mapper(self):
            return dataclasses.replace(self, orig_to_new_stacked={})

    census = _census_module()
    glm = json.loads((ROOT / "docs" / "measurements" / "construction" /
                      "glm53-flash-4layer.json").read_text())
    table = glm["hf_to_vllm_mapper_unstacked"]

    class Glm:
        hf_to_vllm_mapper = PrefixOnly(orig_to_new_prefix=dict(table["orig_to_new_prefix"]))

    assert census._weights_mapper_table(Glm) == table

    class NoMapper:
        pass

    assert census._weights_mapper_table(NoMapper) is None


def test_qwen4_selected_receipt_covers_the_text_body():
    from tessera.metadata import fused_module
    from tessera.serving.contract import output_partitions

    arch = "Qwen4MoeForConditionalGeneration"
    entry = construction_entry([arch])
    assert entry is not None, "Qwen4 has no active construction receipt"
    receipt = json.loads((ROOT / entry["receipt"]).read_text())
    assert receipt["model"]["num_hidden_layers"] == 40
    assert receipt["view"] == "selected" and receipt["selection"]["missing_calls"] == []
    assert receipt["weights_loaded"] is False and receipt["forward_executed"] is False
    cfg = receipt["selection"]["quantization_config"]
    for group in cfg["config_groups"].values():
        scheme = group["scheme"]
        for target in group["targets"]:
            assert classify_construction(entry, target)[0] == "offered"
            if scheme.get("structure") == "routed_moe":
                assert scheme["experts"] == 256
                continue
            roles = [part[0].split(".")[0] for part in scheme["roles"]]
            assert output_partitions(entry, target) == [part[1] for part in scheme["roles"]]
            members = tuple(target.rsplit(".", 1)[0] + "." + leaf + ".weight" for leaf in dict.fromkeys(roles))
            for member in members:
                owner = fused_module(member, arch)
                assert (owner or (member.removesuffix(".weight"), (member,))) == (target, members)
    indexer, = [r for r in receipt["linears"] if r["prefix_pattern"].endswith(".indexer.index_qk_proj")]
    assert len(indexer["instances"]) == 10
    assert all(i["parameter_dtypes"] == {"weight": "torch.bfloat16"} and
               i["parameter_shapes"] == {"weight": [640, 2048]} for i in indexer["instances"])


def test_selected_target_binds_each_layer():
    entry = dict(construction_entry(["Qwen3ForCausalLM"]))
    target = "model.layers.0.mlp.down_proj"
    entry["selected_targets"] = [target]
    assert classify_construction(entry, target)[0] == "offered"
    assert classify_construction(entry, "model.layers.1.mlp.down_proj")[0] == "unselected"


@pytest.mark.parametrize("targets", [None, [], [""], [0], ["unknown"], ["model.layers.*.mlp.down_proj"],
                                     ["a", "a"], ["b", "a"]])
def test_invalid_selected_targets(targets):
    contract = json.loads(json.dumps(load_serving_contract()))
    entry = next(e for e in contract["construction"]["architectures"] if e["architecture"] == "Qwen3ForCausalLM")
    names = {key: f"model.layers.{i}.mlp.down_proj" for i, key in enumerate("ab")}
    entry["selected_targets"] = list(names.values())
    validate_serving_contract(contract)
    entry["selected_targets"] = [names.get(t, t) for t in targets] if isinstance(targets, list) else targets
    with pytest.raises(ValueError, match="selected_targets"):
        validate_serving_contract(contract)


def test_selected_receipt_requires_live_calls():
    receipt = _receipt("qwen3-0.6b.json")
    target = "model.layers.0.mlp.down_proj"
    receipt["selection"] = {"quantization_config": {}, "targets": [target], "missing_calls": []}
    construction_entry_from_receipt(receipt)
    receipt["selection"]["missing_calls"].append(target)
    with pytest.raises(ValueError, match="must have live quantization calls"):
        construction_entry_from_receipt(receipt)
