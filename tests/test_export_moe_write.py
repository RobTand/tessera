"""The exporter's routed-MoE write half: what it writes, and what it refuses first.

Until 2026-09-04 no Tessera checkpoint could contain a routed-MoE expert
stack.  The plugin's expert route existed and had been loaded and executed on
the pinned runtime; the sidecar shape existed; the parameter layout existed --
and the exporter wrote none of it, so nothing could be served through any of
them.  This file covers the half that was missing and the seam it closes: what
the exporter WRITES is exactly what ``tessera.serving`` READS, checked with the
serving code itself rather than with a second copy of its rules.

Two properties are worth stating out loud, because getting either wrong is
silent:

* **The stack is the plannable unit.** vLLM builds one method per RoutedExperts
  module. A plan names the stack, with optional original-global unit rungs.
  Export sorts complete serving profiles into storage classes and writes the
  explicit slot-to-global map; a single projection remains an incomplete plan.
* **Not planning a stack changes nothing.**  An unplanned stack stays at
  source precision and is named in ``ignore`` at the FusedMoE prefix, exactly
  as before, so every checkpoint written before this is byte-identical under
  the same command line.  That control is a test here, not an assurance.

Plan-time refusals run before encoding; a routed stack on GLM-5.3-Flash is
864 units and ~75 min of GPU per layer, so post-encode refusal is a bill.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import struct
from functools import partial
from pathlib import Path

import pytest

from _serving_wire import legacy_export

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from tessera.alphabet import E4M3_GRID  # noqa: E402
from tessera.errors import GrammarError  # noqa: E402
from tessera.export import encode_linear_planes  # noqa: E402
from tessera.fused import pack_fused, parse_fused  # noqa: E402
from tessera.moe_layout import MoePacked, pack_moe_wires, unpack_moe_wires  # noqa: E402
from tessera.serving.contract import (classify_construction,  # noqa: E402
                                      construction_entry)
from tessera.serving.scheme import (MOE_GROUPS, expert_role_declarations,  # noqa: E402
                                    parse_tessera_expert_blob,
                                    validate_tessera_moe_scheme)
from tessera.shared_alphabet import checkpoint_tables
from tessera.moe_execution import ResearchSelectedMoeConfig

from export_moe_write_support import (
    _checkpoint, _config, _cpu_trellis_memo, _export, _write, EXPERTS, export, HIDDEN,
    MOE_INTER, STACK,
)


cuda = pytest.mark.skipif(not torch.cuda.is_available(),
                          reason="the encoder is a GPU job")


# These research rungs have no serving cell for their activation contract.
@pytest.mark.parametrize(
    "grid,q256,activation_contract",
    [("E4M3", 1536, "e4m3_per_row_unfloored_t2"), ("BF16", 2304, None)],
)
def test_research_selected_export_gate_accepts_reader_range_without_publishing_a_cell(
    grid, q256, activation_contract
):
    from tessera.control import grid_for_name

    candidate = grid_for_name(grid)
    with pytest.raises(SystemExit):
        export.check_recipe(
            candidate, q256, where=STACK, structure="routed_moe",
            activation_contract=activation_contract,
        )
    records = []
    config = ResearchSelectedMoeConfig(max_experts_per_chunk=2,
                                       expected_tensor_parallel_size=2)
    export.check_recipe(candidate, q256, where=STACK, structure="routed_moe",
                        activation_contract=activation_contract,
                        research_selected=config, research_records=records)
    assert records == [{"target": STACK, "family": "TESSERA_FP8" if grid == "E4M3" else "TESSERA_BF16",
                        "grid": grid, "q256": q256,
                        "qualification": "research_decoder_only"}]


def test_research_bf16_export_stamps_decoder_only_gate_and_exact_scheme(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    generator = torch.Generator().manual_seed(73)
    tensors = {f"{STACK}.0.{projection}.weight": torch.randn(128, 128, generator=generator)
               for projection in ("gate_proj", "up_proj", "down_proj")}
    tensors["model.language_model.layers.0.norm.weight"] = torch.randn(128, generator=generator).bfloat16()
    config = _config()
    config["text_config"].update(n_routed_experts=1, hidden_size=128, moe_intermediate_size=128)
    plan = {STACK: {"grid": "BF16", "q256": 1792}}
    execution, block, _text = _research_input(tmp_path)
    after = _export(tmp_path, monkeypatch, tensors, plan, "--device", "cpu",
                    "--research-selected-moe-json", str(execution), config=config)
    qconfig = json.loads((after / "config.json").read_text())["quantization_config"]
    groups = [group for group in qconfig["config_groups"].values()
              if STACK in group["targets"]]
    assert len(groups) == 1 and groups[0]["scheme"]["family"] == "TESSERA_BF16"
    manifest = json.loads((after / "tessera_serving_manifest.json").read_text())
    assert manifest["research_selected_moe"]["config"] == block
    assert manifest["serving_gate"]["unserveable_overrides"] == []
    assert manifest["serving_gate"]["research_selected_decoder_only"] == [
        {"target": STACK, "family": "TESSERA_BF16", "grid": "BF16",
         "q256": 1792, "qualification": "research_decoder_only"}]


def _research_input(tmp_path, tp=2):
    block = {"schema": "tessera.research_selected_moe.v1", "max_experts_per_chunk": 3,
             "decode_backend": "triton", "expected_tensor_parallel_size": tp}
    path = tmp_path / "execution.json"
    text = json.dumps(block, indent=2) + "\n"
    path.write_text(text)
    return path, block, text


cpu_trellis_patch = pytest.fixture(scope="module")(_cpu_trellis_memo)


@pytest.fixture(scope="module")
def research_control(tmp_path_factory, cpu_trellis_patch):
    """The ordinary export that both research paths must reproduce byte for byte."""
    generator = torch.Generator().manual_seed(23)
    tensors = {f"{STACK}.0.{projection}.weight": torch.randn(128, 128, generator=generator)
               for projection in ("gate_proj", "up_proj", "down_proj")}
    tensors["model.language_model.layers.0.norm.weight"] = torch.randn(128, generator=generator).bfloat16()
    config = _config()
    config["text_config"].update(n_routed_experts=1, hidden_size=128, moe_intermediate_size=128)
    plan = {STACK: {"grid": "E4M3", "q256": 896}}
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(*cpu_trellis_patch)
        monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
        before = _export(tmp_path_factory.mktemp("ordinary"), monkeypatch, tensors, plan, "--device", "cpu",
                         config=config)
    return tensors, config, plan, before


@pytest.mark.parametrize("partition", [False, True])
def test_research_export_preserves_wires_and_snapshots_execution(
        tmp_path, monkeypatch, partition, cpu_trellis_patch, research_control):
    monkeypatch.setattr(*cpu_trellis_patch)
    tensors, config, plan, before = research_control
    selected = tmp_path / "selected"; selected.mkdir()
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    path, block, text = _research_input(selected)
    real_encode = export.encode_linear_planes
    def replace(*args, **kwargs):
        path.write_text("{}"); return real_encode(*args, **kwargs)
    monkeypatch.setattr(export, "encode_linear_planes", replace)
    extra = (["--partition", "0/1", "--partition-runtime-image", "test/image@sha256:" + "a" * 64]
             if partition else [])
    after = _export(selected, monkeypatch, tensors, plan, "--device", "cpu",
                    "--research-selected-moe-json", str(path), *extra, config=config)
    assert (before / "model.safetensors").read_bytes() == (after / "model.safetensors").read_bytes()
    if partition:
        from tessera.serving_parts import merge_serving_parts
        part = after
        after = selected / "merged"
        merge_serving_parts([part], after, selected / "src")
    qconfig = json.loads((after / "config.json").read_text())["quantization_config"]
    assert qconfig["research_selected_moe"] == block
    ordinary_config = json.loads((before / "config.json").read_text())["quantization_config"]
    assert {k: v for k, v in qconfig.items() if k != "research_selected_moe"} == ordinary_config
    manifest = json.loads((after / "tessera_serving_manifest.json").read_text())
    assert manifest["research_selected_moe"] == {
        "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "input_utf8": text, "config": block}
    assert manifest["serving_gate"]["research_selected_decoder_only"] == [
        {"target": STACK, "family": "TESSERA_FP8", "grid": "E4M3",
         "q256": 896, "qualification": "research_decoder_only"}]
    if partition:
        assert manifest["export_identity"]["options"]["research_selected_moe"] == manifest["research_selected_moe"]
        # Numeric equality must not accept JSON floats in an integer-only carrier.
        part_config = part / "tessera_part_config.json"
        part_manifest = part / "tessera_serving_manifest.json"
        original_config = part_config.read_text()
        original_manifest = part_manifest.read_text()
        for carrier in ("config", "manifest", "identity"):
            for field in ("expected_tensor_parallel_size", "max_experts_per_chunk"):
                payload = json.loads(original_config if carrier == "config" else original_manifest)
                if carrier == "config":
                    carried = payload["quantization_config"]["research_selected_moe"]
                elif carrier == "manifest":
                    carried = payload["research_selected_moe"]["config"]
                else:
                    carried = payload["export_partition"]["identity"]["options"]["research_selected_moe"]["config"]
                carried[field] = float(carried[field])
                changed = part_config if carrier == "config" else part_manifest
                changed.write_text(json.dumps(payload))
                refused_out = selected / f"refused-{carrier}-{field}"
                with pytest.raises(ValueError, match="research_selected_moe"):
                    merge_serving_parts([part], refused_out, selected / "src")
                assert not refused_out.exists()
                part_config.write_text(original_config)
                part_manifest.write_text(original_manifest)
        # A valid but different dispatch in a part must not override its seal.
        payload = json.loads(part_config.read_text())
        payload["quantization_config"]["research_selected_moe"]["decode_backend"] = "torch"
        part_config.write_text(json.dumps(payload))
        refused_out = selected / "refused"
        with pytest.raises(ValueError, match="research_selected_moe.*identity"):
            merge_serving_parts([part], refused_out, selected / "src")
        assert not refused_out.exists()


@pytest.mark.parametrize("extra,plan,error", [
    ([], {}, "routed"), (["--stock-twin", "unused-twin"], {}, "stock-twin"),
])
def test_research_export_refuses_inapplicable_request_before_encoding(tmp_path, monkeypatch, extra, plan, error):
    path, _, _ = _research_input(tmp_path)
    def forbidden(*args, **kwargs):
        raise AssertionError("execution refusal arrived after encoding")
    monkeypatch.setattr(export, "encode_linear_planes", forbidden)
    with pytest.raises(SystemExit, match=error):
        _export(tmp_path, monkeypatch, _checkpoint(), plan, "--device", "cpu",
                "--research-selected-moe-json", str(path), *extra)
    assert not (tmp_path / "out").exists()


def _packed_checkpoint(source_layout):
    """The same logical experts under either supported packed convention."""
    tensors = _checkpoint()
    gate = torch.stack([tensors.pop(f"{STACK}.{e}.gate_proj.weight")
                        for e in range(EXPERTS)])
    up = torch.stack([tensors.pop(f"{STACK}.{e}.up_proj.weight")
                      for e in range(EXPERTS)])
    down = torch.stack([tensors.pop(f"{STACK}.{e}.down_proj.weight")
                        for e in range(EXPERTS)])
    suffix = ".weight" if source_layout == "out_first_chunked" else ""
    if source_layout == "out_first_chunked":
        tensors[f"{STACK}.gate_up_proj{suffix}"] = torch.cat((gate, up), dim=1)
        tensors[f"{STACK}.down_proj{suffix}"] = down
    else:
        packed = torch.empty(EXPERTS, HIDDEN, 2 * MOE_INTER)
        packed[:, :, 0::2] = gate.transpose(1, 2)
        packed[:, :, 1::2] = up.transpose(1, 2)
        tensors[f"{STACK}.gate_up_proj{suffix}"] = packed
        tensors[f"{STACK}.down_proj{suffix}"] = down.transpose(1, 2).contiguous()
    return tensors


def _encode_canonical_wire(matrix, expert, projection, device="cuda"):
    """Encode ONE canonical expert matrix the way the export loop encodes it.

    The anchor for every value assertion below is this call, not a second
    export: two exports share the write loop, so a wire relabelled inside it,
    or an expert index off by one in ``expert_units``, is common to both and
    cancels out of any export-versus-export comparison.  This re-encodes the
    fixture's own ``[rows, columns]`` matrix with the same arguments the loop
    passes (``grid``, ``q256``, the unit's canonical ``name``, ``verify``) and
    frames it with the same ``pack_fused`` call, so the bytes it returns are
    what the shard MUST hold for that expert and that projection -- and a
    swapped expert, a transposed slice or a swapped gate/up half is a
    mismatch rather than a correctly-named wrong wire.
    """
    exported, _unit, _forests = encode_linear_planes(
        matrix.to(device, torch.float32).contiguous(),
        grid=export.grid_for("E4M3"), q256=896,  # the plans' rung (contract v38)
        name=f"{STACK}.{expert}.{projection}.weight", verify=True)
    from tessera.shared_alphabet import strip_shared_alphabet
    return pack_fused([(projection, exported.rows, strip_shared_alphabet(exported.blob)[0])])


def _written_wires(out: Path):
    """Every expert wire in the shard, as bytes, keyed ``(expert, projection)``."""
    with safetensors_torch.safe_open(str(out / "model.safetensors"), framework="pt") as handle:
        return {(expert, projection):
                bytes(handle.get_tensor(f"{STACK}.{expert}.{projection}.wire").tolist())
                for expert in range(EXPERTS) for projection in export.EXPERT_PROJECTIONS}


def _assert_wires_are_the_per_expert_encode(wires, sources):
    """Each wire is the encode of ITS expert's matrix, and no two are the same.

    The distinctness line is not decoration.  A value check whose expected
    side is constant across the stack passes on a write loop that writes one
    blob everywhere, which is the shape of the defect it exists to catch.
    """
    assert len(set(wires.values())) == EXPERTS * len(export.EXPERT_PROJECTIONS), (
        "the stack's wires are not pairwise distinct, so equality below would be vacuous")
    for (expert, projection), blob in sorted(wires.items()):
        want = _encode_canonical_wire(sources[(expert, projection)], expert, projection)
        assert blob == want, (
            f"{STACK}.{expert}.{projection}.wire is not the encode of that expert's "
            f"{projection}: {len(blob)} bytes written, {len(want)} bytes expected from the "
            "source matrix. A wrong expert index, a transposed slice or a swapped gate/up "
            "half writes a correctly-named, correctly-shaped, wrong-valued wire.")


def _canonical_sources(tensors):
    """``{(expert, projection): matrix}`` -- the unpacked spelling of the fixture.

    ``_packed_checkpoint`` is built by stacking exactly these tensors, so it
    is the same logical stack under a different physical convention and this
    is the expected side for either.
    """
    return {(expert, projection): tensors[f"{STACK}.{expert}.{projection}.weight"]
            for expert in range(EXPERTS) for projection in export.EXPERT_PROJECTIONS}


# --------------------------------------------------------------------------
# The stack is the plannable unit
# --------------------------------------------------------------------------

def test_the_leaves_of_one_layer_group_into_one_stack(tmp_path):
    _shards, _shapes, _packed, routed = export.quantizable(_write(tmp_path, _checkpoint()))
    stacks = export.expert_stacks(routed)

    assert sorted(stacks) == [STACK], sorted(stacks)
    assert sorted(stacks[STACK]) == list(range(EXPERTS))
    assert sorted(stacks[STACK][0]) == sorted(export.EXPERT_PROJECTIONS)


def test_planning_a_leaf_is_refused_and_names_the_stack_spelling(tmp_path, monkeypatch):
    """The old refusal said the write half did not exist. It does; the plan is misspelled."""
    with pytest.raises(SystemExit) as caught:
        _export(tmp_path, monkeypatch, _checkpoint(),
                {f"{STACK}.0.gate_proj.weight": {"grid": "E4M3", "q256": 896}})

    message = str(caught.value)
    assert "ROUTED expert" in message, message
    assert STACK in message, f"the refusal must name the spelling that works: {message}"


# --------------------------------------------------------------------------
# What is refused before the first encode
# --------------------------------------------------------------------------

def test_a_bf16_expert_stack_is_refused_outside_its_cell_scope_not_for_want_of_a_builder(tmp_path, monkeypatch):
    """v83 serves BF16 routed R256..R2048; R2304 remains outside its measured scope."""
    with pytest.raises(SystemExit) as caught:
        _export(tmp_path, monkeypatch, _checkpoint(),
                {STACK: {"grid": "BF16", "q256": 2304}})

    message = str(caught.value)
    assert "has no expert route" not in message, message
    assert "outside the rungs" in message and "2304" in message, message
    assert "TESSERA_BF16_K1" in message, message
    assert "routed_moe" in message, message


def test_a_family_with_no_expert_route_is_still_refused_by_name(monkeypatch):
    """The no-builder rule still has one home and still names the families
    that do have a builder; every window family has one now, so it is driven
    here by withdrawing a builder from the dispatch table."""
    from tessera.serving import scheme as serving_scheme

    monkeypatch.delitem(serving_scheme.MOE_BUILDERS, serving_scheme.TESSERA_BF16)
    with pytest.raises(ValueError) as caught:
        serving_scheme.refuse_a_family_with_no_expert_route(serving_scheme.TESSERA_BF16, STACK)
    message = str(caught.value)
    assert "MOE_BUILDERS" in message and "TESSERA_BF16" in message, message
    assert "TESSERA_NVFP4" in message, "the refusal names the families that DO have a builder"


def test_a_gap_in_the_expert_indices_is_refused(tmp_path, monkeypatch):
    tensors = _checkpoint()
    for projection in export.EXPERT_PROJECTIONS:
        del tensors[f"{STACK}.1.{projection}.weight"]

    with pytest.raises(SystemExit) as caught:
        _export(tmp_path, monkeypatch, tensors, {STACK: {"grid": "E4M3", "q256": 896}})

    assert "missing expert" in str(caught.value), str(caught.value)


def test_a_missing_tail_expert_is_refused_against_the_declared_population(tmp_path, monkeypatch):
    """#213: ``range(len(indices))`` cannot see a deleted LAST expert -- the
    stack shrinks to a contiguous prefix and the gate accepted a population
    the source config cannot construct, after which a real export carries the
    unchanged four-expert config beside a three-expert scheme and only the
    consumer can refuse, after the encode the producer claims to gate.  The
    config's declared count is the contract."""
    tensors = _checkpoint()
    for projection in export.EXPERT_PROJECTIONS:
        del tensors[f"{STACK}.{EXPERTS - 1}.{projection}.weight"]

    with pytest.raises(SystemExit) as caught:
        _export(tmp_path, monkeypatch, tensors,
                {STACK: {"grid": "E4M3", "q256": 896}}, "--device", "cpu")

    message = str(caught.value)
    assert "missing expert" in message and str(EXPERTS) in message, message


def _unpacked_shapes(experts=EXPERTS, hidden=HIDDEN, inter=MOE_INTER):
    return {f"{STACK}.{expert}.{projection}.weight":
            ([hidden, inter] if projection == "down_proj" else [inter, hidden])
            for expert in range(experts) for projection in export.EXPERT_PROJECTIONS}


def test_a_truncated_contiguous_population_is_refused_by_the_producer_plan():
    """The #213 repro: three complete experts under a config declaring four.
    ``project_expert_plan`` used to return successfully with ``experts=3``."""
    with pytest.raises(SystemExit) as caught:
        export.project_expert_plan(_unpacked_shapes(experts=EXPERTS - 1), _config(),
                                   {STACK: {"grid": "E4M3", "q256": 896}})

    message = str(caught.value)
    assert "missing expert" in message and f"[{EXPERTS - 1}]" in message, message


def test_a_declared_smaller_population_still_plans():
    """Preserved: a source whose config genuinely declares fewer experts."""
    config = _config()
    config["text_config"]["n_routed_experts"] = EXPERTS - 1
    projected = export.project_expert_plan(_unpacked_shapes(experts=EXPERTS - 1), config,
                                           {STACK: {"grid": "E4M3", "q256": 896}})
    assert projected["stacks"][STACK]["experts"] == EXPERTS - 1


def test_unpacked_stack_geometry_disagreeing_with_the_config_is_refused():
    """The packed path has always proved dimensions against config.json; the
    unpacked path is held to the same contract (#213)."""
    config = _config()
    config["text_config"]["hidden_size"] = 2 * HIDDEN
    with pytest.raises(SystemExit) as caught:
        export.project_expert_plan(_unpacked_shapes(), config,
                                   {STACK: {"grid": "E4M3", "q256": 896}})

    assert "hidden_size" in str(caught.value), str(caught.value)


def test_a_missing_projection_is_refused(tmp_path, monkeypatch):
    tensors = _checkpoint(skip=((2, "up_proj"),))

    with pytest.raises(SystemExit) as caught:
        _export(tmp_path, monkeypatch, tensors, {STACK: {"grid": "E4M3", "q256": 896}})

    message = str(caught.value)
    assert "up_proj" in message and "gate/up" in message, message


def test_experts_that_disagree_about_geometry_are_refused(tmp_path, monkeypatch):
    tensors = _checkpoint()
    tensors[f"{STACK}.3.gate_proj.weight"] = torch.zeros(MOE_INTER * 2, HIDDEN)

    with pytest.raises(SystemExit) as caught:
        _export(tmp_path, monkeypatch, tensors, {STACK: {"grid": "E4M3", "q256": 896}})

    assert "one tile" in str(caught.value), str(caught.value)


def test_a_stack_the_encoder_cannot_cut_is_refused_not_half_passed_through(tmp_path, monkeypatch):
    """A dense Linear that fails this is passed through; a stack cannot be.

    The config declares the same 40 so the population/geometry contract
    (#213) agrees and the refusal under test is the encoder's own cut."""
    tensors = _checkpoint(inter=40)                     # 40 % 32 != 0
    config = _config()
    config["text_config"]["moe_intermediate_size"] = 40

    with pytest.raises(SystemExit) as caught:
        _export(tmp_path, monkeypatch, tensors, {STACK: {"grid": "E4M3", "q256": 896}},
                config=config)

    message = str(caught.value)
    assert "ONE method per stack" in message, message


def test_a_planned_stack_outside_the_layer_bound_is_refused(tmp_path, monkeypatch):
    with pytest.raises(SystemExit) as caught:
        _export(tmp_path, monkeypatch, _checkpoint(),
                {STACK: {"grid": "E4M3", "q256": 896}}, "--layers", "1")

    assert "--layers 1" in str(caught.value), str(caught.value)


def test_a_stack_and_a_stock_twin_together_are_refused(tmp_path, monkeypatch):
    """The twin has no per-channel FP8 expert writer, so it would silently lose them."""
    contract = export.load_serving_contract()
    construction_entry(_config()["architectures"], contract)["hf_to_vllm_mapper_unstacked"] = {}
    monkeypatch.setattr("tessera.serving.contract.load_serving_contract", lambda: contract)
    with pytest.raises(SystemExit, match=r"--stock-twin.*routed-MoE stack"):
        _export(tmp_path, monkeypatch, _checkpoint(), {STACK: {"grid": "E4M3", "q256": 896}},
                "--stock-twin", str(tmp_path / "twin"))


# --------------------------------------------------------------------------
# The construction gate, on the stack
# --------------------------------------------------------------------------

def test_the_runtime_offers_the_expert_stack_a_quant_config():
    """Read off the census receipt's own table, not asserted here (principle 14).

    ``offered`` holds the ``LinearBase`` rows only; a ``RoutedExperts`` stack
    is recorded in ``offered_non_linear``, and a classifier that read only the
    first list called the one module the expert route exists for ``absent`` --
    refusing it while the same receipt said the runtime asks about it.
    """
    entry = construction_entry(["Glm5NextForConditionalGeneration"])
    assert entry is not None, "the pinned GLM census receipt is not in the contract"
    patterns = {row["prefix_pattern"] for row in entry["offered_non_linear"]}
    assert "language_model.model.layers.*.mlp.experts" in patterns, sorted(patterns)

    verdict, pattern = classify_construction(entry, STACK)
    assert verdict == "offered", (verdict, pattern)
    assert pattern == "language_model.model.layers.*.mlp.experts", pattern


# --------------------------------------------------------------------------
# The write half, end to end
# --------------------------------------------------------------------------

@cuda
def test_an_unplanned_stack_is_still_passed_through_and_ignored(tmp_path, monkeypatch):
    """The control: no plan entry, and nothing about the stack moves."""
    out = _export(tmp_path, monkeypatch, _checkpoint(), None)

    written = json.loads((out / "config.json").read_text())["quantization_config"]
    assert STACK in written["ignore"], sorted(written["ignore"])
    declared = {t for g in written["config_groups"].values() for t in g["targets"]}
    assert STACK not in declared
    with safetensors_torch.safe_open(str(out / "model.safetensors"), framework="pt") as handle:
        names = set(handle.keys())
    assert not [n for n in names if n.endswith(".wire")], sorted(n for n in names if ".wire" in n)
    assert f"{STACK}.0.gate_proj.weight" in names, "the source expert weight was dropped"

    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    assert manifest["routed_moe"]["disposition"] == "passed_through_bf16"


@cuda
def test_a_planned_stack_is_written_as_the_plugin_reads_it(tmp_path, monkeypatch):
    """The seam: the exporter's bytes, checked with ``tessera.serving``'s own readers."""
    out = _export(tmp_path, monkeypatch, _checkpoint(), {STACK: {"grid": "E4M3", "q256": 896}})

    written = json.loads((out / "config.json").read_text())["quantization_config"]
    groups = [g for g in written["config_groups"].values() if g["targets"] == [STACK]]
    assert len(groups) == 1, sorted(written["config_groups"])
    scheme = groups[0]["scheme"]
    assert scheme["structure"] == "routed_moe", scheme
    assert STACK not in written["ignore"], (
        "a stack that is declared must not also be ignored; TesseraConfig refuses that overlap")
    assert not [i for i in written["ignore"] if i.startswith(f"{STACK}.")], written["ignore"]

    # The reader is the gate.
    declared = validate_tessera_moe_scheme(scheme, STACK)
    assert declared["experts"] == EXPERTS
    assert declared["hidden_size"] == HIDDEN and declared["intermediate_size"] == MOE_INTER
    assert declared["groups"]["w13"]["roles"] == [("gate_proj", MOE_INTER), ("up_proj", MOE_INTER)]
    assert declared["groups"]["w2"]["roles"] == [("down_proj", HIDDEN)]

    with safetensors_torch.safe_open(str(out / "model.safetensors"), framework="pt") as handle:
        names = set(handle.keys())
        wires = {n: handle.get_tensor(n) for n in names if n.startswith(f"{STACK}.")}
    assert sorted(wires) == sorted(f"{STACK}.{e}.{p}.wire" for e in range(EXPERTS)
                                   for p in export.EXPERT_PROJECTIONS), sorted(wires)
    assert all(t.dtype == torch.uint8 for t in wires.values())

    # Every container is what its group's declaration promised, member by
    # member -- the same call ``moe_route`` makes at load.
    for group in MOE_GROUPS:
        declaration = declared["groups"][group]
        stride = declaration["wire_stride"]
        roles = expert_role_declarations(declaration)
        lengths = []
        for expert in range(EXPERTS):
            for role, projection in zip(roles, export.MOE_GROUP_PROJECTIONS[group]):
                blob = bytes(wires[f"{STACK}.{expert}.{projection}.wire"].tolist())
                lengths.append(len(blob))
                # ``parse_tessera_expert_blob`` returns ``[(role, unit)]`` --
                # the parsed unit artifact itself, whose geometry hangs off its
                # manifest.  (This read was ``parsed.unit.geometry`` and was
                # wrong; nothing caught it because the case is @cuda-gated and
                # the CPU suite skips it.  It is the check, not a formality:
                # the parse compares the wire's columns against the sidecar's.)
                (name, parsed), = parse_tessera_expert_blob(blob, role, STACK, shared_tables=checkpoint_tables(out))
                assert name == projection
                assert parsed.manifest.geometry.columns == declaration["columns"]
        assert max(lengths) == stride, (
            f"group {group}: declared wire_stride {stride}, blobs max {max(lengths)}; the "
            "stride is the max over the group's blobs and unpack_moe_wires refuses anything else")

    # And the parameter layout the loader builds accepts them: pack the rows
    # the way ``create_weights`` + ``_load_wire`` do, then run the unpacker
    # whose refusals are the load-time integrity gate.
    w13_stride = declared["groups"]["w13"]["wire_stride"]
    w2_stride = declared["groups"]["w2"]["wire_stride"]
    w13 = torch.zeros(EXPERTS, 2, w13_stride, dtype=torch.uint8)
    w13_len = torch.zeros(EXPERTS, 2, dtype=torch.long)
    w2 = torch.zeros(EXPERTS, w2_stride, dtype=torch.uint8)
    w2_len = torch.zeros(EXPERTS, dtype=torch.long)
    for expert in range(EXPERTS):
        for index, projection in enumerate(export.MOE_GROUP_PROJECTIONS["w13"]):
            blob = wires[f"{STACK}.{expert}.{projection}.wire"]
            w13[expert, index, :blob.numel()] = blob
            w13_len[expert, index] = blob.numel()
        blob = wires[f"{STACK}.{expert}.down_proj.wire"]
        w2[expert, :blob.numel()] = blob
        w2_len[expert] = blob.numel()
    back13, back2 = unpack_moe_wires(MoePacked(w13_wire=w13, w13_wire_len=w13_len,
                                               w2_wire=w2, w2_wire_len=w2_len))
    assert len(back13) == EXPERTS and len(back2) == EXPERTS

    # The same value-level check the packed path gets: the containers above
    # were parsed for role, geometry and stride, which a wire carrying another
    # expert's bytes satisfies exactly as well as its own.
    _assert_wires_are_the_per_expert_encode(
        _written_wires(out), _canonical_sources(_checkpoint()))

    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    assert manifest["routed_moe"]["disposition"] == "quantized"
    assert manifest["routed_moe"]["quantized_stacks"] == [STACK]
    assert manifest["routed_moe"]["quantized_source_tensors"] == EXPERTS * 3
    assert STACK not in manifest["routed_moe"]["modules"]
    record = manifest["modules"][STACK]
    assert record["structure"] == "routed_moe"
    assert len(record["roles"]) == EXPERTS * 3
    assert record["wire_stride"]["w13"] == w13_stride
    from tessera.serving.scheme import attested_cells
    assert record["attested_by"] == [
        cell["id"] for cell in attested_cells("TESSERA_E4M3_K1", "routed_moe")
        if 896 in cell["rungs_q256"]]
    assert record["attested_by"]


@cuda
@pytest.mark.parametrize("source_layout", ["out_first_chunked", "in_first_interleaved"])
def test_a_packed_stack_is_written_as_canonical_per_expert_wires(
        tmp_path, monkeypatch, source_layout):
    out = _export(
        tmp_path, monkeypatch, _packed_checkpoint(source_layout),
        {STACK: {"grid": "E4M3", "q256": 896, "source_layout": source_layout}})

    config = json.loads((out / "config.json").read_text())["quantization_config"]
    scheme = next(group["scheme"] for group in config["config_groups"].values()
                  if group["targets"] == [STACK])
    declared = validate_tessera_moe_scheme(scheme, STACK)
    assert declared["source_layout"] == source_layout
    with safetensors_torch.safe_open(
            str(out / "model.safetensors"), framework="pt") as handle:
        names = set(handle.keys())
    assert sorted(n for n in names if n.startswith(f"{STACK}.") and n.endswith(".wire")) == \
        sorted(f"{STACK}.{expert}.{projection}.wire" for expert in range(EXPERTS)
               for projection in export.EXPERT_PROJECTIONS)
    assert not any(n.startswith(f"{STACK}.gate_up_proj") or
                   n.startswith(f"{STACK}.down_proj") for n in names)

    # THE VALUES, not the roster.  Everything above this line is a name or a
    # manifest field, and the fixture is square by construction
    # (``hidden == 2 * intermediate``), so a wrong transpose or a swapped
    # gate/up half writes wires with the right names and the right shapes and
    # every assertion above still passes.  This is the check that fails on
    # one: each wire must be the encode of ITS expert's canonical matrix.
    wires = _written_wires(out)
    _assert_wires_are_the_per_expert_encode(wires, _canonical_sources(_checkpoint()))


    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    assert manifest["routed_moe"]["quantized_source_tensors"] == 2
    assert manifest["routed_moe"]["quantized_logical_units"] == EXPERTS * 3
    record = manifest["modules"][STACK]
    assert record["source_layout"] == source_layout
    assert {role["source_layout"] for role in record["roles"]} == {source_layout}
    assert all("source_tensor" in role and "source_slice" in role
               for role in record["roles"])



# --------------------------------------------------------------------------
# The stack's rung is gated against the cells that attest ITS structure (#135)
# --------------------------------------------------------------------------


def test_a_stack_at_a_rung_only_the_dense_route_reads_is_refused_before_any_encode(
        tmp_path, monkeypatch):
    """Under e4m3_per_row_unfloored_t2, q256 1536 is attested for dense but
    outside every routed_moe T2 cell's ``rungs_q256``. The stack must be
    refused at plan time, naming only the T2 routed cells (never borrowing T1
    cells), before the first expert is encoded.
    """
    t1_cells = export.attested_cells(
        "TESSERA_E4M3_K1", "routed_moe", activation_contract="fp8_per_token_dynamic")
    t2_cells = export.attested_cells(
        "TESSERA_E4M3_K1", "routed_moe", activation_contract="e4m3_per_row_unfloored_t2")
    assert t1_cells and t2_cells and all(1536 not in cell["rungs_q256"] for cell in t2_cells)
    with pytest.raises(SystemExit) as caught:
        _export(
            tmp_path, monkeypatch, _checkpoint(),
            {STACK: {"grid": "E4M3", "q256": 1536, "activation_contract": "e4m3_per_row_unfloored_t2"}},
        )
    message = str(caught.value)
    assert STACK in message, message
    for cell in t2_cells:
        assert f"{cell['id']} (" in message, message
    for cell in t1_cells:
        assert f"{cell['id']} (" not in message, message
    assert not (tmp_path / "out").exists()


# --------------------------------------------------------------------------
# The NVFP4 expert stack (tessera#492): a static A-side scale beside each wire
# --------------------------------------------------------------------------

NVFP4_HIDDEN = NVFP4_INTER = 256


def _nvfp4_stack_tensors(experts=1):
    generator = torch.Generator().manual_seed(492)
    tensors = {}
    for index in range(experts):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            tensors[f"{STACK}.{index}.{projection}.weight"] = (
                torch.randn(NVFP4_INTER, NVFP4_HIDDEN, generator=generator) * 0.02)
    tensors["model.language_model.layers.0.norm.weight"] = torch.randn(
        NVFP4_HIDDEN, generator=generator).bfloat16()
    return tensors


def _nvfp4_config(experts=1):
    config = _config()
    config["text_config"].update(n_routed_experts=experts, hidden_size=NVFP4_HIDDEN,
                                 moe_intermediate_size=NVFP4_INTER)
    return config


def _input_scales_file(tmp_path, scales):
    path = tmp_path / "input_scales.safetensors"
    safetensors_torch.save_file(
        {key: torch.tensor([value], dtype=torch.float32) for key, value in scales.items()},
        str(path), metadata={"format": "pt"})
    return path


def _nvfp4_scales(experts=1):
    return {f"{STACK}.{e}.{projection}.input_global_scale": float(3 + 2 * i + 7 * e)
            for e in range(experts)
            for i, projection in enumerate(("gate_proj", "up_proj", "down_proj"))}


def test_an_nvfp4_stack_writes_a_static_input_scale_beside_each_wire(tmp_path, monkeypatch, cpu_trellis_patch):
    """The exporter preserves calibrated scales beside each native WINDOW wire."""
    from tessera.serving.scheme import TESSERA_NVFP4

    monkeypatch.setattr(*cpu_trellis_patch)
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    scales = _nvfp4_scales()
    donor = _input_scales_file(tmp_path, scales)
    plan = {STACK: {"grid": "E2M1x2", "q256": 896}}
    after = _export(tmp_path, monkeypatch, _nvfp4_stack_tensors(), plan, "--device", "cpu",
                    "--input-scales", str(donor), config=_nvfp4_config())
    qconfig = json.loads((after / "config.json").read_text())["quantization_config"]
    (group,) = [g for g in qconfig["config_groups"].values() if STACK in g["targets"]]
    scheme = group["scheme"]
    assert (scheme["family"], scheme["grid"], scheme["body"], scheme["plane"]) == (
        TESSERA_NVFP4, "E2M1x2", "WINDOW", "LUT")
    declared = validate_tessera_moe_scheme(scheme, STACK)
    with safetensors_torch.safe_open(str(after / "model.safetensors"), framework="pt") as handle:
        keys = set(handle.keys())
        for key, value in scales.items():
            assert key in keys, key
            assert handle.get_tensor(key).tolist() == [value]
    manifest = json.loads((after / "tessera_serving_manifest.json").read_text())
    stack_record = manifest["modules"][STACK]
    assert stack_record["family"] == TESSERA_NVFP4
    assert "scale_group_k" not in stack_record["expert_classes"][0]
    assert all("scale_group_k" not in role for role in stack_record["roles"])
    for name, axis in (("w13", "column"), ("w2", "row")):
        assert declared["groups"][name]["tp_axis"] == stack_record["groups"][name]["tp_axis"] == axis
    scale_of = {f"{STACK}.{record['expert']}.{record['role']}.input_global_scale":
                record["input_global_scale"] for record in stack_record["roles"]}
    assert scale_of == scales
    gate = manifest["serving_gate"]
    assert gate["allow_unserveable"] is False and gate["unserveable_overrides"] == [], \
        "native reader admission needs no override"
    # And the plugin reads the wires it was handed.
    with safetensors_torch.safe_open(str(after / "model.safetensors"), framework="pt") as handle:
        for group_name in MOE_GROUPS:
            for role in expert_role_declarations(declared["groups"][group_name]):
                projection = role["roles"][0][0]
                blob = handle.get_tensor(f"{STACK}.0.{projection}.wire").numpy().tobytes()
                parsed = parse_tessera_expert_blob(blob, role, STACK, shared_tables=checkpoint_tables(after))
                assert len(parsed) == 1


def test_an_nvfp4_stack_missing_one_input_scale_is_refused_by_key(tmp_path, monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("NVFP4 input_global_scale refusal arrived after encoding")

    monkeypatch.setattr(export, "encode_linear_planes", forbidden)
    monkeypatch.setattr(export, "encode_linears_planes", forbidden)
    monkeypatch.setattr(export, "JoinedExpertEncode", forbidden)
    monkeypatch.setattr(export, "CachedExpertIntake", forbidden)
    scales = _nvfp4_scales()
    missing = f"{STACK}.0.up_proj.input_global_scale"
    del scales[missing]
    donor = _input_scales_file(tmp_path, scales)
    plan = {STACK: {"grid": "E2M1x2", "q256": 896}}
    for extra in ((), ("--encode-batch", "2")):
        with pytest.raises(SystemExit) as caught:
            _export(tmp_path, monkeypatch, _nvfp4_stack_tensors(), plan, "--device", "cpu",
                    "--input-scales", str(donor), "--allow-unserveable", *extra,
                    config=_nvfp4_config())
        message = str(caught.value)
        assert missing in message, message
        assert str(donor) in message, message
        assert STACK in message and "expert 0" in message and "up_proj" in message, message
        assert not (tmp_path / "out").exists()
    with pytest.raises(SystemExit) as caught:
        _export(tmp_path, monkeypatch, _nvfp4_stack_tensors(), plan, "--device", "cpu",
                "--allow-unserveable", config=_nvfp4_config())
    assert "--input-scales" in str(caught.value), str(caught.value)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("bad_scale", [float("nan"), float("inf"), float("-inf"), 0.0, -1.0],
                         ids=["nan", "pos-inf", "neg-inf", "zero", "negative"])
def test_an_nvfp4_stack_invalid_input_scale_is_refused_before_encoding(
        tmp_path, monkeypatch, bad_scale):
    def forbidden(*_args, **_kwargs):
        pytest.fail("invalid NVFP4 input_global_scale refusal arrived after encoding")

    monkeypatch.setattr(export, "encode_linear_planes", forbidden)
    monkeypatch.setattr(export, "encode_linears_planes", forbidden)
    monkeypatch.setattr(export, "JoinedExpertEncode", forbidden)
    monkeypatch.setattr(export, "CachedExpertIntake", forbidden)
    scales = _nvfp4_scales()
    bad_key = f"{STACK}.0.up_proj.input_global_scale"
    scales[bad_key] = bad_scale
    donor = _input_scales_file(tmp_path, scales)
    plan = {STACK: {"grid": "E2M1x2", "q256": 896}}
    for extra in ((), ("--encode-batch", "2")):
        with pytest.raises(SystemExit) as caught:
            _export(tmp_path, monkeypatch, _nvfp4_stack_tensors(), plan, "--device", "cpu",
                    "--input-scales", str(donor), *extra, config=_nvfp4_config())
        message = str(caught.value)
        assert bad_key in message, message
        assert str(donor) in message, message
        assert STACK in message and "expert 0" in message and "up_proj" in message, message
        assert "finite positive" in message, message
        assert not (tmp_path / "out").exists()


def test_an_nvfp4_stack_pairs_logical_input_scales_with_storage_wires(
        tmp_path, monkeypatch, cpu_trellis_patch):
    """Under a non-identity expert permutation (storage_expert != expert), each
    storage-indexed wire carries its logical expert's donor input_global_scale
    beside it and in the manifest. The two rates are two storage classes
    (tessera#2726), planned and priced by the real rate rule."""
    monkeypatch.setattr(*cpu_trellis_patch)
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    plan = {STACK: {
        "grid": "E2M1x2",
        "q256": 896,
        "unit_q256": {f"{STACK}.1.{p}": 768 for p in export.EXPERT_PROJECTIONS},
    }}
    scales = _nvfp4_scales(experts=2)
    donor = _input_scales_file(tmp_path, scales)
    after = _export(tmp_path, monkeypatch, _nvfp4_stack_tensors(experts=2),
                    plan, "--device", "cpu", "--input-scales", str(donor),
                    "--allow-unserveable", config=_nvfp4_config(experts=2))
    qconfig = json.loads((after / "config.json").read_text())["quantization_config"]
    (group,) = [g for g in qconfig["config_groups"].values() if STACK in g["targets"]]
    declared = validate_tessera_moe_scheme(group["scheme"], STACK)
    assert declared["expert_ids"] == [1, 0]

    manifest = json.loads((after / "tessera_serving_manifest.json").read_text())
    stack_record = manifest["modules"][STACK]
    assert stack_record["expert_ids"] == [1, 0]
    with safetensors_torch.safe_open(str(after / "model.safetensors"), framework="pt") as handle:
        for record in stack_record["roles"]:
            logical, storage, projection = record["expert"], record["storage_expert"], record["role"]
            assert storage != logical and declared["expert_ids"][storage] == logical
            expected_scale = scales[f"{STACK}.{logical}.{projection}.input_global_scale"]
            assert record["input_global_scale"] == expected_scale
            assert handle.get_tensor(f"{STACK}.{storage}.{projection}.input_global_scale").tolist() == [expected_scale]


def _manifest_bytes(blob: bytes) -> int:
    """The manifest length a Tessera artifact's header declares."""
    return struct.unpack_from("<I", blob, 16)[0]


def test_removed_table_option(monkeypatch, capsys, tmp_path):
    flag = "--dedup-window-tables"
    monkeypatch.setattr("sys.argv", ["export", str(tmp_path), str(tmp_path / "out"), flag, "--encode-batch", "0"])
    with pytest.raises(SystemExit) as error:
        export.main()
    assert "unrecognized arguments: " + flag in capsys.readouterr().err
    assert error.value.code == 2


def test_export_shares_window_tables_and_serves_the_same_units(
        tmp_path, monkeypatch, cpu_trellis_patch):
    """Compare the checkpoint and its merged parts with self-contained v88 units."""
    from tessera import serving_parts
    from tessera.container import SCHEMA_MINOR, SHARED_ALPHABET_SCHEMA_MINOR, parse
    from tessera.errors import SchemaError
    from tessera.serving.scheme import parse_compact_tessera_expert_blob
    from tessera.shared_alphabet import SIDECAR_NAME, hydrate_shared_alphabet, read_shared_tables
    from tessera.unit_artifact import read_unit_artifact

    monkeypatch.setattr(*cpu_trellis_patch)
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    scales, plan = _nvfp4_scales(experts=2), {STACK: {"grid": "E2M1x2", "q256": 896}}
    outs = {}
    part = ("--partition", "0/1", "--partition-runtime-image", "test/image@sha256:" + "b" * 64)
    for name, extra in (("legacy", ()), ("shared", ()), ("part", part)):
        root = tmp_path / name
        root.mkdir()
        with monkeypatch.context() as patch:
            if name == "legacy":
                legacy_export(patch)
            outs[name] = _export(root, patch, _nvfp4_stack_tensors(experts=2), plan, "--device", "cpu",
                                 "--input-scales", str(_input_scales_file(root, scales)), *extra,
                                 config=_nvfp4_config(experts=2))
    legacy, shared = outs["legacy"], outs["shared"]
    config = json.loads((shared / "config.json").read_text())["quantization_config"]
    assert config["schema_minor"] == SHARED_ALPHABET_SCHEMA_MINOR
    assert (shared / SIDECAR_NAME).is_file()
    merged = tmp_path / "merged"
    serving_parts.merge_serving_parts([outs.pop("part")], merged, tmp_path / "part" / "src")
    assert not (legacy / SIDECAR_NAME).exists() and not (legacy / "model.safetensors.index.json").exists()
    for out in (shared, merged):
        index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
        assert SIDECAR_NAME not in set(index.values()), out
    tables = read_shared_tables(shared / SIDECAR_NAME)
    assert (merged / SIDECAR_NAME).read_bytes() == (shared / SIDECAR_NAME).read_bytes()
    assert json.loads((merged / "config.json").read_text()) == json.loads((shared / "config.json").read_text())
    # Codex R1 P1-3 on #3086: the sidecar is a checkpoint file.  Its bytes, header and
    # all, are in checkpoint_bytes and once in on_disk_bytes and on_disk_bpp.
    records = {name: json.loads((out / "tessera_serving_manifest.json").read_text())
               for name, out in outs.items()}
    merged_record = json.loads((merged / "tessera_serving_manifest.json").read_text())
    totals = {name: record["totals"] for name, record in records.items()}
    totals["merged"] = merged_record["totals"]
    sidecar = (shared / SIDECAR_NAME).stat().st_size
    assert sidecar > sum(map(len, tables.values()))
    assert totals["shared"]["shared_alphabet_bytes"] == totals["merged"]["shared_alphabet_bytes"] == sidecar
    assert "shared_alphabet_bytes" not in totals["legacy"]
    for name, out in (("legacy", legacy), ("shared", shared), ("merged", merged)):
        shards = ({"model.safetensors"} if name == "legacy" else {SIDECAR_NAME, *json.loads(
            (out / "model.safetensors.index.json").read_text())["weight_map"].values()})
        assert totals[name]["checkpoint_bytes"] == sum((out / shard).stat().st_size for shard in shards), name
        assert totals[name]["on_disk_bpp"] == totals[name]["on_disk_bytes"] * 8 / totals[name]["quantized_params"]
    whole = safetensors_torch.load_file(str(shared / "model.safetensors"))
    pieces = {}
    for shard in set(index.values()):
        pieces.update(safetensors_torch.load_file(str(merged / shard)))
    assert pieces.keys() == whole.keys() and all(torch.equal(pieces[n], whole[n]) for n in whole)
    old, new = (safetensors_torch.load_file(str(out / "model.safetensors")) for out in (legacy, shared))
    wires = sorted(n for n in old if n.startswith(f"{STACK}.") and n.endswith(".wire"))
    assert len(wires) == 2 * 3 and old.keys() == new.keys()
    assert all(torch.equal(old[n], new[n]) for n in old if n not in wires)
    from tessera.unit_codec import window_table_bytes

    saved = growth = 0
    named = set()
    for name in wires:
        (one,), (two,) = (parse_fused(t[name].numpy().tobytes()) for t in (old, new))
        assert (one.blob[10], two.blob[10]) == (SCHEMA_MINOR, SHARED_ALPHABET_SCHEMA_MINOR), name
        assert hydrate_shared_alphabet(two.blob, tables, window_table_bytes) == one.blob, name
        assert torch.equal(read_unit_artifact(two.blob, shared_tables=tables), read_unit_artifact(one.blob))
        named.add(parse(two.blob).manifest.shared_alphabet_sha256.hex())
        saved += old[name].numel() - new[name].numel()
        growth += _manifest_bytes(two.blob) - _manifest_bytes(one.blob)
    (each,) = {len(table) for table in tables.values()}
    assert named == tables.keys() and len(tables) < len(wires)
    assert saved == len(wires) * each - growth
    # The shared export saves the stripped tables less the one file that keeps them.
    assert totals["legacy"]["on_disk_bytes"] - totals["shared"]["on_disk_bytes"] == saved - sidecar

    assert "shared_alphabets" not in records["legacy"]
    assert records["shared"]["shared_alphabets"] == {
        "file": SIDECAR_NAME, "sha256": hashlib.sha256((shared / SIDECAR_NAME).read_bytes()).hexdigest(),
        "tables": {key: len(table) for key, table in sorted(tables.items())}}
    assert merged_record["shared_alphabets"] == records["shared"]["shared_alphabets"]
    assert config["tp_agnostic"] is True

    (group,) = [g for g in config["config_groups"].values() if STACK in g["targets"]]
    declared = validate_tessera_moe_scheme(group["scheme"], STACK)
    for group_name in MOE_GROUPS:
        for role in expert_role_declarations(declared["groups"][group_name]):
            blob = new[f"{STACK}.0.{role['roles'][0][0]}.wire"].numpy().tobytes()
            for read in (parse_tessera_expert_blob, partial(parse_compact_tessera_expert_blob, device="cpu")):
                assert len(read(blob, role, STACK, shared_tables=tables)) == 1
                with pytest.raises(SchemaError, match="shared_alphabet_sha256"):
                    read(blob, role, STACK)


def test_a_source_shard_named_as_the_sidecar_is_refused_before_any_encode(
        tmp_path, monkeypatch, cpu_trellis_patch):
    """Codex R1 P0-1 on #3086: an exported shard keeps its source name.  A source shard
    named ``tessera_shared_alphabets.safetensors`` would be overwritten by the sidecar while
    the weight index still names it, and the loader would read it as a
    sidecar.  The exporter refuses it by name before it encodes or writes a shard."""
    import export_moe_write_support as support
    from tessera.shared_alphabet import SIDECAR_NAME

    write = support._write

    def named_as_the_sidecar(root, tensors, config=None):
        src = write(root, tensors, config)
        (src / "model.safetensors").rename(src / SIDECAR_NAME)
        return src

    monkeypatch.setattr(support, "_write", named_as_the_sidecar)
    monkeypatch.setattr(*cpu_trellis_patch)
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    scales, plan = _nvfp4_scales(experts=2), {STACK: {"grid": "E2M1x2", "q256": 896}}
    with pytest.raises(SystemExit, match=f"source shard {SIDECAR_NAME}: that file name is reserved"):
        _export(tmp_path, monkeypatch, _nvfp4_stack_tensors(experts=2), plan, "--device", "cpu",
                "--input-scales", str(_input_scales_file(tmp_path, scales)),
                config=_nvfp4_config(experts=2))
    assert not (tmp_path / "out" / SIDECAR_NAME).exists()
    assert not (tmp_path / "out" / "config.json").exists()


def test_an_indexed_source_shard_that_resolves_to_the_sidecar_is_refused_before_any_encode(
        tmp_path, monkeypatch, cpu_trellis_patch):
    """Codex R3 P0-1 on #3086: the index's shard name ``./tessera_shared_alphabets.safetensors``
    passed the literal ``SIDECAR_NAME in shards`` check, and ``out / name`` is the sidecar's
    path.  The exporter refuses each indexed shard that is not a bare file name before it
    encodes or writes a shard."""
    import export_moe_write_support as support
    from tessera.shared_alphabet import SIDECAR_NAME

    write = support._write

    def indexed_as_the_sidecar(root, tensors, config=None):
        src = write(root, tensors, config)
        (src / "model.safetensors").rename(src / SIDECAR_NAME)
        (src / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": dict.fromkeys(tensors, "./" + SIDECAR_NAME)}))
        return src

    monkeypatch.setattr(support, "_write", indexed_as_the_sidecar)
    monkeypatch.setattr(*cpu_trellis_patch)
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    scales, plan = _nvfp4_scales(experts=2), {STACK: {"grid": "E2M1x2", "q256": 896}}
    with pytest.raises(ValueError, match=f"shard must be a local filename: '\\./{SIDECAR_NAME}'"):
        _export(tmp_path, monkeypatch, _nvfp4_stack_tensors(experts=2), plan, "--device", "cpu",
                "--input-scales", str(_input_scales_file(tmp_path, scales)),
                config=_nvfp4_config(experts=2))
    assert not (tmp_path / "out" / SIDECAR_NAME).exists()
    assert not (tmp_path / "out" / "config.json").exists()


def test_a_minor_9_role_is_cut_from_its_store_spans_and_its_fetched_table():
    """Codex R1 P1-6 on #3086: ``serving.sharding.shard_role_from_spans`` took no
    ``shared_tables``, so the serving seam refused every minor-9 role.  A rank fetches the
    role's spans and its one table from a ``TierStore`` (``fetch_shared_tables``) and builds
    the shard that the self-contained unit builds, held whole and cut on both axes: the
    decoded weights are bit-exact, and only the parent digest names the other parent."""
    from tessera.container import parse_head
    from tessera.decode import reconstruct_unit
    from tessera.export import encode_linear
    from tessera.serving.sharding import (AXIS_COLUMNS, AXIS_ROWS, RoleShard, ShardPlan, role_byte_spans,
                                          shard_role_from_spans)
    from tessera.serving.tier_store import (LoopbackRdmaTransport, RdmaRemoteRamdiskTier, TierStore,
                                            fetch_shared_tables)
    from tessera.shared_alphabet import strip_shared_alphabet
    from tessera.tp_byte_slices import verified_generations

    weights = torch.randn(48, 96, generator=torch.Generator().manual_seed(3))
    v1 = encode_linear(weights, grid=E4M3_GRID, q256=1024, scale_refit=0, trellis_weighting="scale").blob
    v2, key, table = strip_shared_alphabet(v1)
    uid = parse_head(v2).manifest.branch.unit_id
    store = TierStore([RdmaRemoteRamdiskTier(
        LoopbackRdmaTransport({uid: v2, f"alphabet.{key}": table}, generations=verified_generations({uid: v2})),
        memoryview(bytearray(max(len(v2), len(table)))), bandwidth_bytes_per_s=1.0)])
    tables = fetch_shared_tables(store, {key: len(table)})
    assert tables == {key: table}

    def fetch(blob, spans, read=None):
        fetched = {}
        for span in spans:
            if read is None:
                fetched[span] = blob[span.offset_bytes:span.offset_bytes + span.length_bytes]
            else:
                buffer = torch.empty(span.length_bytes, dtype=torch.uint8)
                read(span, buffer)
                fetched[span] = buffer.numpy().tobytes()
        return fetched

    plans = [ShardPlan("m", 48, 96, 48, 96, 0, 1, None, (RoleShard("weight", 48, 0, 48, 1),)),
             ShardPlan("m", 48, 96, 24, 96, 1, 2, AXIS_ROWS, (RoleShard("weight", 48, 24, 48, 2),)),
             ShardPlan("m", 48, 96, 48, 32, 2, 3, AXIS_COLUMNS, (RoleShard("weight", 96, 64, 96, 3),))]
    for plan in plans:
        (role,) = plan.roles
        spans = role_byte_spans(v2, plan, role)
        got = shard_role_from_spans(v2, fetch(v2, spans, store.read_into), plan, role, shared_tables=tables)
        want = shard_role_from_spans(v1, fetch(v1, role_byte_spans(v1, plan, role)), plan, role)
        assert torch.equal(reconstruct_unit(got.unit, got.forests, got.code),
                           reconstruct_unit(want.unit, want.forests, want.code)), plan.axis
        if plan.axis is None:
            assert got.manifest.shared_alphabet_sha256.hex() == key
        else:
            assert got.unit.parent_digest == parse_head(v2).manifest.manifest_digest()
            assert got.manifest.payload_digest == want.manifest.payload_digest, plan.axis


def test_validate_nvfp4_routed_input_scales_uses_logical_expert_and_source_projection():
    """Preflight resolves logical donor keys (including LFM w1/w3/w2 spellings)
    to storage sidecar keys and refuses missing or non-finite/non-positive donor scales."""
    lfm_stack = "model.layers.2.feed_forward.experts"
    stack_plan = {
        STACK: {
            "family": export.NVFP4,
            "units": [{
                "tensor": f"{STACK}.0.gate_proj.weight",
                "wire": f"{STACK}.1.gate_proj.wire",
                "expert": 0,
                "storage_expert": 1,
                "projection": "gate_proj",
            }],
        },
        lfm_stack: {
            "family": export.NVFP4,
            "units": [{
                "tensor": f"{lfm_stack}.0.w1.weight",
                "wire": f"{lfm_stack}.2.w1.wire",
                "expert": 0,
                "storage_expert": 2,
                "projection": "gate_proj",
            }],
        },
    }
    donor_scales = {
        f"{STACK}.0.gate_proj.input_global_scale": 11.5,
        f"{lfm_stack}.0.w1.input_global_scale": 19.25,
    }
    assert export.validate_nvfp4_routed_input_scales(
        stack_plan, donor_scales, "donor.safetensors"
    ) == {
        f"{STACK}.1.gate_proj.wire": (f"{STACK}.1.gate_proj.input_global_scale", 11.5),
        f"{lfm_stack}.2.w1.wire": (f"{lfm_stack}.2.w1.input_global_scale", 19.25),
    }
    missing_key = f"{STACK}.0.gate_proj.input_global_scale"
    with pytest.raises(SystemExit) as caught:
        export.validate_nvfp4_routed_input_scales(
            stack_plan, {f"{lfm_stack}.0.w1.input_global_scale": 19.25}, "donor.safetensors")
    assert missing_key in str(caught.value) and "expert 0 gate_proj" in str(caught.value)
    for bad in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0):
        with pytest.raises(SystemExit) as caught:
            export.validate_nvfp4_routed_input_scales(
                stack_plan, {**donor_scales, missing_key: bad}, "donor.safetensors")
        assert missing_key in str(caught.value) and "finite positive" in str(caught.value)


def test_unservable_gate_up_plan_refuses_before_encoding(tmp_path, monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("gate/up schedule refusal arrived after encoding")

    monkeypatch.setattr(export, "encode_linear_planes", forbidden)
    overrides = {f"{STACK}.0.gate_proj": 1088}
    config = _config()
    config["text_config"]["moe_intermediate_size"] = 128
    with pytest.raises(SystemExit, match="unservable_gate_up_schedule"):
        _export(tmp_path, monkeypatch, _checkpoint(inter=128),
                {STACK: {"grid": "E4M3", "q256": 1024, "unit_q256": overrides}},
                "--device", "cpu", config=config)



@pytest.mark.parametrize("hidden,intermediate,fit_tp", [
    (32, 512, 1), (128, 64, 1), (160, 512, 1), (128, 128, 2),
])
def test_native_class_geometry_is_refused_before_encoding(tmp_path, monkeypatch, hidden, intermediate, fit_tp):
    def forbidden(*_args, **_kwargs):
        pytest.fail("native class geometry refusal arrived after encoding")

    monkeypatch.setattr(export, "encode_linear_planes", forbidden)
    tensors = {f"{STACK}.0.{p}.weight": torch.zeros(
        hidden if p == "down_proj" else intermediate,
        intermediate if p == "down_proj" else hidden)
        for p in export.EXPERT_PROJECTIONS}
    config = _config()
    config["text_config"].update(hidden_size=hidden, moe_intermediate_size=intermediate, n_routed_experts=1)
    with pytest.raises(SystemExit, match="unservable_native_class_geometry"):
        _export(tmp_path, monkeypatch, tensors, {STACK: {"grid": "E4M3", "q256": 1024}},
                "--device", "cpu", "--fit-tp-size", str(fit_tp), config=config)



def test_explicit_unservable_geometry_screen_is_stamped(tmp_path, monkeypatch):
    generator = torch.Generator().manual_seed(917)
    tensors = {f"{STACK}.0.{p}.weight": torch.randn(32, 32, generator=generator) * 0.02
               for p in export.EXPERT_PROJECTIONS}
    config = _config()
    config["text_config"].update(hidden_size=32, moe_intermediate_size=32, n_routed_experts=1)
    out = _export(tmp_path, monkeypatch, tensors, {STACK: {"grid": "E4M3", "q256": 1024}},
                  "--device", "cpu", "--allow-unserveable", config=config)
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    refusals = manifest["serving_gate"]["unserveable_overrides"]
    assert any("unservable_native_class_geometry" in row["refusal"] for row in refusals)
    from tessera.routed_fused import library_for

    assert manifest["modules"][STACK]["native_library"] == library_for("e4m3")



def test_research_selected_cannot_bypass_native_class_geometry(tmp_path, monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("research geometry refusal arrived after encoding")

    monkeypatch.setattr(export, "encode_linear_planes", forbidden)
    tensors = {f"{STACK}.0.{p}.weight": torch.zeros(32, 32) for p in export.EXPERT_PROJECTIONS}
    config = _config()
    config["text_config"].update(hidden_size=32, moe_intermediate_size=32, n_routed_experts=1)
    execution, _block, _text = _research_input(tmp_path)
    with pytest.raises(SystemExit, match="unservable_native_class_geometry"):
        _export(tmp_path, monkeypatch, tensors, {STACK: {"grid": "E4M3", "q256": 1024}},
                "--device", "cpu", "--research-selected-moe-json", str(execution), config=config)


# --- The fused-MoE expert parameter layout: variable-length wires in dense rows.
#
# Step 3 of issue #5.  vLLM's ``RoutedExperts.build_expert_params_mapping`` is
# suffix-agnostic, so custom suffixes route fine; the obstruction is the wire.
# Two units at the same ``(shape, grid, q256)`` do not serialise to the same
# byte count -- the ``global_scale`` rides the manifest as a varint pair whose
# length is a function of its value, which is a function of the data
# (``tests/test_fused.py`` pins the mechanism) -- while ``exact_bytes`` is flat.
# So an ``[E, 2, nbytes]`` expert parameter cannot be one stride: each row is
# padded to a declared stride and its true length rides beside it, because
# ``fused.parse_fused`` refuses trailing bytes and a padded blob handed back
# whole is a refusal, not a shorter read.
#
# The layout is ``tessera.moe_layout`` and nothing else: no ``ROUTES`` entry,
# no ``apply``, no kernel.  Each cell holds one projection's wire as a fused
# container (one member here, so the loader reuses ``parse_fused`` and the
# per-role scheme checks unchanged), and the companions say how many of each
# row's bytes are real: ``w13_wire [E, 2, S13]`` with ``w13_wire_len [E, 2]``
# for gate/up, ``w2_wire [E, S2]`` with ``w2_wire_len [E]`` for down.  The
# strides are the maxima over the blobs packed -- derived, never a constant.
#
# The round-trip test encodes real units on CPU rather than synthesising bytes:
# at 32x64, E4M3 q1024, scaling the source by powers of two moves the blob
# across six distinct lengths, so the variable-length premise and the 1-byte
# difference the issue measured are both in the fixture by construction.

WIRE_EXPERTS = 4
WIRE_GATE_ROWS, WIRE_HIDDEN = 32, 64
WIRE_DOWN_ROWS, WIRE_INTER = 64, 32
WIRE_Q256 = 1024


def _unit_blob(rows: int, cols: int, scale: float, seed: int) -> bytes:
    """One real unit artifact: a CPU encode whose global scale follows ``scale``."""
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(rows, cols, generator=generator) * scale
    exported, _unit, _forests = encode_linear_planes(
        weight.contiguous(), grid=E4M3_GRID, q256=WIRE_Q256,
        name=f"expert-{seed}", verify=False)
    return exported.blob


def _expert_fixture():
    """``(w13_blobs, w2_blobs)``: E experts of real unit wires in 1-member containers.

    Each cell is ``pack_fused`` of the projection's own unit artifact, so an
    unpacked slice is something ``parse_fused`` must accept.  The per-blob
    data scale walks powers of two, which is what moves the manifest's varint
    global scale across byte lengths at fixed shape, grid and rung.
    """
    w13, w2, scales = [], [], []
    for expert in range(WIRE_EXPERTS):
        gate = _unit_blob(WIRE_GATE_ROWS, WIRE_HIDDEN, 2.0 ** (-9 + expert), seed=100 + expert)
        up = _unit_blob(WIRE_GATE_ROWS, WIRE_HIDDEN, 2.0 ** (3 - expert), seed=200 + expert)
        down = _unit_blob(WIRE_DOWN_ROWS, WIRE_INTER, 2.0 ** (-5 + expert), seed=300 + expert)
        scales.append((-9 + expert, 3 - expert, -5 + expert))
        w13.append([pack_fused([("gate_proj", WIRE_GATE_ROWS, gate)]),
                    pack_fused([("up_proj", WIRE_GATE_ROWS, up)])])
        w2.append(pack_fused([("down_proj", WIRE_DOWN_ROWS, down)]))
    return w13, w2


def test_variable_length_wires_pack_and_unpack_byte_exact():
    """The layout's premise and its promise, both on real wires.

    Premise: the eight w13 blobs genuinely differ in length, including a pair
    exactly one byte apart -- the difference the issue measured on real data.
    Promise: every blob comes back byte-for-byte, and ``parse_fused`` accepts
    every unpacked slice, which is what fails if a slice carries padding.
    """
    w13, w2 = _expert_fixture()
    lengths = sorted(len(blob) for expert in w13 for blob in expert)
    assert len(set(lengths)) > 1, (
        f"the premise moved: {len(lengths)} real wires at one (shape, grid, q256) "
        f"serialised to one length {lengths[0]}; the layout exists because they do not")
    gaps = [b - a for a, b in zip(lengths, lengths[1:]) if b != a]
    assert gaps and min(gaps) == 1, (
        f"no two wires differ by the issue's 1 byte: lengths {lengths}")

    packed = pack_moe_wires(w13, w2)
    assert isinstance(packed, MoePacked)
    assert packed.w13_wire.shape == (WIRE_EXPERTS, 2, max(lengths))
    assert packed.w13_wire_len.shape == (WIRE_EXPERTS, 2)
    assert packed.w2_wire.shape[0] == WIRE_EXPERTS and packed.w2_wire_len.shape == (WIRE_EXPERTS,)

    back13, back2 = unpack_moe_wires(packed)
    assert len(back13) == WIRE_EXPERTS and len(back2) == WIRE_EXPERTS
    for expert in range(WIRE_EXPERTS):
        for proj in range(2):
            assert back13[expert][proj] == w13[expert][proj], (expert, proj)
            members = parse_fused(back13[expert][proj])
            assert [(m.name, m.rows) for m in members] == (
                [("gate_proj", WIRE_GATE_ROWS)] if proj == 0 else [("up_proj", WIRE_GATE_ROWS)])
        assert back2[expert] == w2[expert]
        assert [(m.name, m.rows) for m in parse_fused(back2[expert])] == [
            ("down_proj", WIRE_DOWN_ROWS)]


def _tiny_pack():
    """A small valid packing the refusal tests mutate one field at a time."""
    w13 = [[b"gate-bytes-e0", b"up-bytes-e0!"],
           [b"gate-e1", b"up-e1-longer"]]
    w2 = [b"down-e0", b"down-e1-longest"]
    return pack_moe_wires(w13, w2), w13, w2


def test_unpack_refuses_a_blob_longer_than_the_declared_stride():
    """A length past the row's end is truncated data, and says so by name."""
    packed, _w13, _w2 = _tiny_pack()
    stride = packed.w13_wire.shape[2]
    bad_len = packed.w13_wire_len.clone()
    bad_len[1, 0] = stride + 1
    with pytest.raises(GrammarError, match=r"expert 1 projection 0.*longer than.*stride"):
        unpack_moe_wires(dataclasses.replace(packed, w13_wire_len=bad_len))


def test_unpack_refuses_a_length_shape_that_disagrees_with_the_expert_count():
    """The companions index experts, so a row more or less is a refusal, not a zip."""
    packed, _w13, _w2 = _tiny_pack()
    bad_len = torch.zeros(3, 2, dtype=torch.long)
    with pytest.raises(GrammarError, match=r"w13_wire_len.*\(3, 2\).*2 experts"):
        unpack_moe_wires(dataclasses.replace(packed, w13_wire_len=bad_len))


def test_unpack_refuses_a_length_shape_that_disagrees_with_the_projection_count():
    """w13 carries gate AND up: a length row that is not a pair names the wrong fault."""
    packed, _w13, _w2 = _tiny_pack()
    bad_len = packed.w13_wire_len[:, :1].clone()
    with pytest.raises(GrammarError, match=r"w13_wire_len.*projection"):
        unpack_moe_wires(dataclasses.replace(packed, w13_wire_len=bad_len))


def test_unpack_refuses_a_stride_beyond_what_the_lengths_imply():
    """The stride is the max over the packed blobs; slack is a wrong tensor, not room."""
    packed, _w13, _w2 = _tiny_pack()
    implied = int(packed.w13_wire_len.max())
    padded = torch.zeros(packed.w13_wire.shape[0], 2, implied + 4, dtype=torch.uint8)
    padded[:, :, :packed.w13_wire.shape[2]] = packed.w13_wire
    with pytest.raises(GrammarError, match=r"w13.*stride.*is not what.*lengths imply"):
        unpack_moe_wires(dataclasses.replace(packed, w13_wire=padded))


def test_explicit_plan_requires_mx_manifest_plane():
    from tessera.serving_parts import validate_explicit_plan

    target = "model.layers.0.mlp.down_proj"
    tensor = target + ".weight"
    spec = dict(grid="E4M3", q256=1024, scale_group_k=128)
    plan = {tensor: spec}
    record = dict(family="TESSERA_FP8", plane="MX", roles=[dict(spec, tensor=tensor)])
    modules = {target: record}
    groups = {target: dict(targets=[target], scheme=dict(spec, family="TESSERA_FP8", plane="MX", columns=256))}
    validate_explicit_plan(plan, modules, groups)
    del record["plane"]
    with pytest.raises(ValueError, match="expected plane MX"):
        validate_explicit_plan(plan, modules, groups)


@pytest.mark.parametrize("field", ["class", "routed", "dense"])
def test_explicit_plan_rejects_unplanned_scale_group_k(field):
    from tessera.serving_parts import validate_explicit_plan

    spec = dict(grid="E2M1x2", q256=896)
    dense = "model.layers.0.mlp.down_proj"
    plan = {STACK: spec, dense + ".weight": spec}
    roles = [dict(spec, expert=0, storage_expert=0, role=p, tensor=f"{STACK}.0.{p}.weight",
                  wire=f"{STACK}.0.{p}.wire") for p in ("gate_proj", "up_proj", "down_proj")]
    desc = dict(start=0, end=1, q256={"w13": [896, 896], "w2": [896]})
    stack = dict(spec, family="TESSERA_NVFP4", structure="routed_moe", experts=1,
                 expert_ids=[0], expert_classes=[desc])
    scheme = dict(stack, body="WINDOW", plane="LUT", groups={
        "w13": dict(rows=512, columns=256, q256=896, wire_stride=4096, roles=[["gate_proj", 256], ["up_proj", 256]]),
        "w2": dict(rows=256, columns=256, q256=896, wire_stride=4096, roles=[["down_proj", 256]])})
    modules = {STACK: dict(stack, roles=roles),
               dense: dict(family="TESSERA_NVFP4", roles=[dict(spec, tensor=dense + ".weight")])}
    groups = {STACK: dict(targets=[STACK], scheme=scheme),
              dense: dict(targets=[dense], scheme=dict(family="TESSERA_NVFP4"))}
    validate_explicit_plan(plan, modules, groups)
    if field == "class":
        desc["scale_group_k"] = {"w13": [16, 16], "w2": [16]}
    else:
        modules[STACK if field == "routed" else dense]["roles"][0]["scale_group_k"] = 16
    error = "class" if field == "class" else "emitted role"
    with pytest.raises(ValueError, match=f"{error} scale_group_k differs from plan"):
        validate_explicit_plan(plan, modules, groups)


@pytest.mark.parametrize("batch", [1, 6])
def test_per_class_scale_export(tmp_path, monkeypatch, cpu_trellis_patch, batch):
    from tessera.serving_parts import validate_explicit_plan

    monkeypatch.setattr(*cpu_trellis_patch)
    for name in ("encode_linear_planes", "encode_linears_planes"):
        monkeypatch.setattr(export, name, partial(getattr(export, name), scale_refit=0))
    dense = "model.language_model.layers.0.mlp.down_proj"
    tensors = _nvfp4_stack_tensors(2)
    tensors[dense + ".weight"] = torch.randn(256, 512, generator=torch.Generator().manual_seed(3145))
    scales = _nvfp4_scales(2)
    scales[dense + ".input_global_scale"] = 1.
    donor = _input_scales_file(tmp_path, scales)
    widths = {f"{STACK}.1.{p}": 64 for p in ("gate_proj", "up_proj")}
    widths[f"{STACK}.0.down_proj"] = 32
    plan = {STACK: dict(grid="E2M1x2", q256=896, scale_group_k=256, unit_scale_group_k=widths),
            dense + ".weight": dict(grid="E2M1x2", q256=896, scale_group_k=128)}
    out = _export(tmp_path, monkeypatch, tensors, plan, "--device", "cpu", "--encode-batch", str(batch),
                  "--input-scales", str(donor), config=_nvfp4_config(2))
    groups = json.loads((out / "config.json").read_text())["quantization_config"]["config_groups"]
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    modules = manifest["modules"]
    record = modules[STACK]
    assert record["expert_ids"] == [1, 0]
    assert [c["scale_group_k"] for c in record["expert_classes"]] == [
        {"w13": [64, 64], "w2": [256]}, {"w13": [256, 256], "w2": [32]}]
    assert modules[dense]["roles"][0]["scale_group_k"] == 128
    validate_explicit_plan(plan, modules, groups)
    with monkeypatch.context() as patch:
        patch.setitem(record["roles"][0], "scale_group_k", 16)
        with pytest.raises(ValueError, match="emitted role scale_group_k"):
            validate_explicit_plan(plan, modules, groups)
    for entry in plan:
        with pytest.raises(ValueError, match="scale_group_k"):
            validate_explicit_plan({**plan, entry: dict(plan[entry], scale_group_k=16)}, modules, groups)
    tables = checkpoint_tables(out)
    payload = safetensors_torch.load_file(str(out / "model.safetensors"))
    def read(name):
        return payload[name].numpy().tobytes()
    priced = export.reprice_routed_tables(manifest, read, shared_tables=tables)
    assert priced["modules"][STACK]["resident_bytes_resident_mode"] == record["resident_bytes_resident_mode"]
    record["expert_classes"][0]["scale_group_k"]["w2"] = [16]
    with pytest.raises(ValueError, match="scale_group_k"):
        export.reprice_routed_tables(manifest, read, shared_tables=tables)


def test_per_class_scale_fit_and_pricing_refusals():
    shapes = _unpacked_shapes(2, 256, 768)
    config = dict(hidden_size=256, moe_intermediate_size=768, n_routed_experts=2)
    choice = dict(grid="E2M1x2", q256=896, scale_group_k=256,
                  unit_scale_group_k={f"{STACK}.0.down_proj": 16})
    record = export.project_expert_plan(shapes, config, {STACK: choice})["stacks"][STACK]
    for spec in (dict(grid="E2M1x2", q256=896, unit_scale_group_k={}),
                 dict(grid="E2M1x2", q256=896, scale_group_k=16)):
        default = export.project_expert_plan(shapes, config, {STACK: spec})["stacks"][STACK]
        assert default["expert_classes"][0]["scale_group_k"] == {"w13": [16, 16], "w2": [16]}
    with pytest.raises(SystemExit, match="scale_group_k"):
        export.check_native_class_geometry(record, fit_tp_size=2)
    with pytest.raises(SystemExit, match="RDNA.*one expert class"):
        export.project_expert_plan(shapes, config, {STACK: choice}, target_platform="gfx1201")
    choice["unit_scale_group_k"][f"{STACK}.0.gate_proj"] = 32
    with pytest.raises(SystemExit, match="scale_group_k"):
        export.project_expert_plan(shapes, config, {STACK: choice})
    classes = [dict(start=0, end=2, q256={"w13": [512, 512], "w2": [512]})]
    layouts = [dict(expert=e, group="w13", projection=p, rows=256, cols=256, half=16,
                    window_bits=14, rates=(4,) * 256, table_sha256="a" * 64)
               for e in range(2) for p in ("gate_proj", "up_proj", "down_proj")]
    for row in layouts[2::3]:
        row["group"] = "w2"
    for indexes in ((0,), (0, 3)):
        bad = [dict(row, half=32) if i in indexes else row for i, row in enumerate(layouts)]
        with pytest.raises(SystemExit, match="scale_group_k"):
            export._e2m1_stack_resident_bytes(2, bad, expert_classes=classes)


@pytest.mark.parametrize("batch,ks", [(1, (128, 256)), (6, (32, 64, 128, 256))])
def test_mx_serving_export(tmp_path, monkeypatch, cpu_trellis_patch, batch, ks):
    from tessera.serving_parts import validate_explicit_plan

    monkeypatch.setattr(*cpu_trellis_patch)
    for name in ("encode_linear_planes", "encode_linears_planes"):
        monkeypatch.setattr(export, name, partial(getattr(export, name), scale_refit=0))
    dense = "model.language_model.layers.0.mlp.down_proj"
    tensors = _nvfp4_stack_tensors(len(ks))
    tensors[dense + ".weight"] = torch.randn(256, 512, generator=torch.Generator().manual_seed(3147))
    widths = {f"{STACK}.{i}.{p}": k for i, k in enumerate(reversed(ks)) for p in ("gate_proj", "up_proj")}
    spec = dict(grid="E4M3", q256=1024, scale_group_k=128)
    plan = {STACK: dict(spec, unit_scale_group_k=widths), dense + ".weight": spec}
    out = _export(tmp_path, monkeypatch, tensors, plan, "--device", "cpu", "--encode-batch", str(batch),
                  "--target-platform", "sm_121", config=_nvfp4_config(len(ks)))
    groups = json.loads((out / "config.json").read_text())["quantization_config"]["config_groups"]
    schemes = {t: g["scheme"] for g in groups.values() for t in g["targets"]}
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    modules = manifest["modules"]
    record = modules[STACK]
    assert [c["scale_group_k"] for c in record["expert_classes"]] == [
        {"w13": [k, k], "w2": [128]} for k in ks]
    assert schemes[dense]["scale_group_k"] == modules[dense]["roles"][0]["scale_group_k"] == 128
    weight = tensors[dense + ".weight"]
    recipe = export.cached_input_identity(None, weight, dense + ".weight", None, E4M3_GRID, 1024,
                                          scale_group_k=128, scale_refit=0)["recipe"]
    assert recipe["plane"] == "mx" and recipe["scale_group_k"] == 128
    validate_explicit_plan(plan, modules, groups)
    for target in (dense, STACK):
        assert schemes[target]["plane"] == "MX"
        with monkeypatch.context() as patch:
            patch.setitem(schemes[target], "plane", "CHANNEL")
            with pytest.raises(ValueError, match="plane|scale_group_k"):
                validate_explicit_plan(plan, modules, groups)
        with monkeypatch.context() as patch:
            patch.delitem(modules[target]["roles"][0], "scale_group_k")
            with pytest.raises(ValueError, match="scale_group_k"):
                validate_explicit_plan(plan, modules, groups)
    with monkeypatch.context() as patch:
        patch.setitem(schemes[dense], "scale_group_k", 256)
        with pytest.raises(ValueError, match="scale_group_k"):
            validate_explicit_plan(plan, modules, groups)
    tables = checkpoint_tables(out)
    payload = safetensors_torch.load_file(str(out / "model.safetensors"))
    def reprice():
        return export.reprice_routed_tables(manifest, lambda n: payload[n].numpy().tobytes(), shared_tables=tables)
    assert reprice()["modules"][STACK]["resident_bytes_resident_mode"] == record["resident_bytes_resident_mode"]
    _check_mx_rank_bytes(monkeypatch, schemes[STACK], record, payload, tables, ks)
    record["expert_classes"][0]["scale_group_k"]["w2"] = [256]
    with pytest.raises(ValueError, match="scale_group_k"):
        reprice()


def _check_mx_rank_bytes(monkeypatch, scheme, record, payload, tables, ks):
    from routed_window_classes_support import allow_cpu
    from tessera import routed_fused as rf
    from tessera.expert_parallel import ep_declared_slots, ep_slice_expert_classes
    from tessera.planes import PlaneKind
    from tessera.serving import moe_route
    from tessera.serving.residency import resident_storage_bytes
    from tessera.unit_codec import served_table_sha256

    monkeypatch.setattr(moe_route, "_require_cuda_load", lambda *_: None)
    monkeypatch.setattr(moe_route, "checkpoint_shared_tables", lambda: tables)
    # Only the CUDA build and the device admission are replaced; the class dispatcher is built.
    allow_cpu(monkeypatch)
    declared = validate_tessera_moe_scheme(scheme, STACK, platform="sm_121")
    ids, classes = declared["expert_ids"], declared["expert_classes"]
    library = declared["native_library"]
    layouts, wires, scales = [], {}, {}
    for role in record["roles"]:
        slot, name = role["storage_expert"], role["role"]
        group, index = {"gate_proj": ("w13", 0), "up_proj": ("w13", 1), "down_proj": ("w2", 0)}[name]
        wire = wires[group, index, slot] = payload[role["wire"]]
        desc = expert_role_declarations(declared["groups"][group], expert=slot,
                                        scale_group_k=classes[slot]["scale_group_k"][group])[index]
        (_, parsed), = moe_route._compact_role_units(wire.numpy().tobytes(), desc, STACK, "cpu", tables)
        meta = parsed.metadata
        scales[name, slot] = torch.frombuffer(bytearray(meta.chunks[PlaneKind.SCALE_BASE]),
                                                dtype=torch.uint8).reshape(meta.rows, -1)
        layouts.append(dict(expert=slot, group=group, projection=name, rows=meta.rows, cols=meta.columns,
                            rates=tuple(meta.rates), window_bits=meta.manifest.window_bits,
                            scale_group_k=meta.manifest.geometry.group_weights, table_sha256=served_table_sha256(meta)))
    for ep, rank, tp in ((1, 0, 1), (1, 0, 2), (2, 0, 1), (2, 1, 2)):
        n = len(ids) // ep
        owned = {rank * n + i: i for i in range(n)}
        slots = ep_declared_slots(ids, owned)
        local, _, inverse = ep_slice_expert_classes(classes, ids, owned)
        intake = moe_route._RankLocalPackedIntake(declared, STACK, torch.device("cpu"), tp - 1, tp,
                                                  slots=slots, classes=local)
        lengths = {"w13": torch.zeros(n, 2, dtype=torch.long), "w2": torch.zeros(n, 1, dtype=torch.long)}
        for (group, index, slot), wire in reversed(wires.items()):
            if slot in slots:
                intake.load(group, index, slot, wire, device="cpu", slot=slots[slot])
                lengths[group][slots[slot], index] = wire.numel()
        before = intake.resident_bytes()
        owner = intake.finish(lengths["w13"], lengths["w2"].flatten())
        parts = (owner.gate, owner.up, owner.down)
        assert before + sum(p.word_off.nbytes + p.run_off.nbytes for p in parts) == owner.resident_bytes()
        held = []
        for name, part in zip(("gate_proj", "up_proj", "down_proj"), parts):
            down = name == "down_proj"
            widths = [128] * n if down else [ks[i] for i in slots]
            size = sum(part.rows * (part.cols // k) for k in widths)
            mixed = len(set(widths)) > 1
            assert part.scale_all.numel() == 0 and part.scale_group_k == widths[0]
            assert part.expert_scale_group_ks == (tuple(widths) if mixed else None)
            assert part.mx_scale_all.shape == ((size,) if mixed else (n, size // n))
            assert part.mx_scale_all.untyped_storage().nbytes() == size
            expected = [scales[name, i].chunk(tp, dim=int(down))[-1].reshape(-1) for i in slots]
            assert torch.equal(part.mx_scale_all.flatten(), torch.cat(expected))
            with pytest.raises(GrammarError, match="MX"):
                part(None, None, None)
            held.extend((part.words_all, part.init_all, part.has_init, part.mx_scale_all))
            held.extend(rf.projection_tables(part)[:2])
        _, banks, indices = rf.indexed_table_banks([rf.compose_table(p, library) for p in parts], n, local)
        held.extend(t for row in (*banks, *indices) for t in row if t is not None)
        extra = [] if inverse is None else [torch.tensor(inverse, dtype=torch.int32)]
        held.extend(extra)
        price = sum(export.routed_stack_resident_bytes("TESSERA_FP8", len(ids), layouts,
                    expert_classes=classes, expert_ids=ids, native_library=library,
                    ep_size=ep, ep_rank=rank, tp_size=tp, tp_rank=tp - 1))
        assert price == resident_storage_bytes((str(i), t) for i, t in enumerate(held))
        if ep == tp == 1:
            assert price == record["resident_bytes_resident_mode"]
        # The CUDA class dispatcher serves the MX planes it was priced for: priced == served.
        served = owner.native_owner()
        assert all(w.dtype == torch.uint8 for w in served.adapter().operands["wscales"])
        assert resident_storage_bytes([*served.named_tensors(), *(("inverse", t) for t in extra)]) == price


def test_mx_stack_fit():
    shapes = _unpacked_shapes(2, 256, 768)
    config = dict(hidden_size=256, moe_intermediate_size=768, n_routed_experts=2)
    spec = dict(grid="E4M3", q256=1024, scale_group_k=256,
                unit_scale_group_k={f"{STACK}.0.down_proj": 128})
    record = export.project_expert_plan(shapes, config, {STACK: spec})["stacks"][STACK]
    with pytest.raises(SystemExit, match="scale_group_k.*384"):
        export.check_native_class_geometry(record, fit_tp_size=2)
    with pytest.raises(SystemExit, match="RDNA"):
        export.project_expert_plan(shapes, config, {STACK: spec}, target_platform="gfx1201")
    spec["unit_scale_group_k"][f"{STACK}.0.down_proj"] = 64
    with pytest.raises(SystemExit, match="scale_group_k"):
        export.project_expert_plan(shapes, config, {STACK: spec}, target_platform="sm_90")
    spec["unit_scale_group_k"][f"{STACK}.0.gate_proj"] = 32
    with pytest.raises(SystemExit, match="scale_group_k"):
        export.project_expert_plan(shapes, config, {STACK: spec})


def test_export_places_only_an_untied_input_table_and_host_pins_only_off_unified_memory(tmp_path, monkeypatch):
    """tessera#3169: a placement names an untied input table, and host_pinned is refused on unified memory."""
    safetensors = pytest.importorskip("safetensors.torch")
    from types import SimpleNamespace
    from tessera import serving_parts as parts
    from tessera.embedding_export import plan_embed_placements

    embed, head, dense, ints, wide = ("custom_backbone.tok_embeddings.weight", "lm_head.weight",
                                      "model.layers.0.mlp.down_proj.weight", "x.tok_embeddings.weight",
                                      "f32.tok_embeddings.weight")
    dtypes = {ints: torch.int8, wide: torch.float32}
    tensors = {name: torch.zeros(shape, dtype=dtypes.get(name, torch.bfloat16))
               for name, shape in ((embed, (130, 8)), (head, (130, 8)), (dense, (8, 16)), (ints, (130, 8)),
                                   (wide, (130, 8)))}
    safetensors.save_file(tensors, str(tmp_path / "model.safetensors"))
    shards = {"model.safetensors": list(tensors)}
    untied = {"text_config": {"vocab_size": 130, "hidden_size": 8, "tie_word_embeddings": False}}

    def plan(placements, platform=None, config=untied, **kwargs):
        return plan_embed_placements(tmp_path, shards, config, placements, 2, platform=platform, **kwargs)

    for platform in (None, "sm_80", "sm_89", "sm_120", "gfx1201"):
        assert plan({embed: "host_pinned"}, platform) == {
            embed: parts.host_pinned_record(embed, {"dtype": "BF16", "shape": [130, 8]}, 2)}
    assert plan({embed: "device"}, "sm_121") == plan({wide: "device"}) == {}
    tied = {"vocab_size": 130, "hidden_size": 8, "tie_word_embeddings": True}
    gather = SimpleNamespace(structure="embedding_gather", weight_name="model.embed_tokens.weight")
    for placements, platform, config, kwargs, needle in (
        ({embed: "host_pinned"}, "sm_121", untied, {}, "unified-memory platform 'sm_121'"),
        ({embed: "host_pinned"}, "gfx1151", untied, {}, "unified-memory platform 'gfx1151'"),
        ({embed: "host_pinned"}, "M5", untied, {}, "unified-memory platform 'M5'"),
        ({embed: "host_pinned"}, "metal", untied, {}, "unified-memory platform 'metal'"),
        ({embed: "host_pinned"}, None, tied, {}, "tie_word_embeddings explicitly false"),
        ({embed: "host_pinned"}, None, {"vocab_size": 130, "hidden_size": 8}, {}, "tie_word_embeddings"),
        ({head: "host_pinned"}, None, untied, {}, "not an output head"),
        ({head: "device"}, None, untied, {}, "not an output head"),
        ({dense: "device"}, None, untied, {}, "not the input embedding table"),
        ({ints: "host_pinned"}, None, untied, {}, "2-D BF16 table, got I8"),
        ({wide: "host_pinned"}, None, untied, {}, f"{wide}: a host_pinned table is a 2-D BF16 table, got F32"),
        ({"missing.weight": "device"}, None, untied, {}, "found 0"),
        ({embed: "device"}, None, untied, {"embedding": gather}, "quantized embedding_gather"),
    ):
        with pytest.raises(ValueError, match=needle):
            plan(placements, platform, config, **kwargs)
    # The exporter refuses at write, by the platform's name, before any encode.
    from export_moe_write_support import host_pinned_export

    (tmp_path / "uma").mkdir()
    with pytest.raises(SystemExit, match="unified-memory platform 'sm_121'"):
        host_pinned_export(tmp_path / "uma", monkeypatch, "--target-platform", "sm_121")


def test_partitioned_host_pinned_export_merges_to_the_one_process_export(tmp_path, monkeypatch):
    """tessera#3169: parts carry the placement map and the owning part's record; the merge sums them."""
    import re
    from export_moe_write_support import EMBED, host_pinned_export
    from tessera import serving_parts as parts

    monkeypatch.setattr(*_cpu_trellis_memo())
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    image = ("--partition-runtime-image", "test/image@sha256:" + "b" * 64)
    paths = [host_pinned_export(tmp_path, monkeypatch, "--partition", f"{rank}/2", *image, out=f"part{rank}")[1]
             for rank in range(2)]
    source, whole, _tensors, _plan = host_pinned_export(tmp_path, monkeypatch, out="whole")
    merged = parts.merge_serving_parts(paths, tmp_path / "merged", source)
    expected = json.loads((whole / "tessera_serving_manifest.json").read_text())
    owner = EMBED.removesuffix(".weight")
    assert merged["host_pinned_modules"] == expected["host_pinned_modules"] == {
        owner: parts.host_pinned_record(EMBED, {"dtype": "BF16", "shape": [130, 128]}, 2)}
    for field in ("passthrough_bytes", "host_resident_bytes"):
        assert merged["totals"][field] == expected["totals"][field]
    assert [row.get("host_resident_bytes") for row in merged["totals"]["per_rank"]["ranks"]] == \
        [row.get("host_resident_bytes") for row in expected["totals"]["per_rank"]["ranks"]] == [96 * 256, 34 * 256]
    config = json.loads((tmp_path / "merged" / "config.json").read_text())
    assert config == json.loads((whole / "config.json").read_text())
    assert config["quantization_config"]["embed_placement"] == {owner: "host_pinned"}
    pinned = paths[parts.partition_owner(EMBED, 2)]
    table = 130 * 128 * 2

    def charge_twice(manifest):
        manifest["totals"]["passthrough_bytes"] += table

    def unignore(config):
        config["quantization_config"]["ignore"].remove(owner)

    outcomes = {}
    for name, mutate, needle in (
            ("tessera_serving_manifest.json", lambda m: m["totals"].update(host_resident_bytes=1),
             "host_resident_bytes"),
            ("tessera_serving_manifest.json", lambda m: m["host_pinned_modules"][owner].update(resident_bytes=1),
             "0 B of VRAM"),
            ("tessera_serving_manifest.json", lambda m: m.pop("host_pinned_modules"), "host_pinned owners"),
            # The table's bytes charged to the device pool as well as the host pool.
            ("tessera_serving_manifest.json", charge_twice, "passthrough_bytes"),
            ("tessera_part_config.json", unignore, "not in quantization_config.ignore")):
        original = (pinned / name).read_text()
        document = json.loads(original)
        mutate(document)
        (pinned / name).write_text(json.dumps(document))
        try:
            parts.merge_serving_parts(paths, tmp_path / "tampered" / str(len(outcomes)), source)
            outcomes[needle] = "accepted"
        except ValueError as exc:
            outcomes[needle] = "refused" if re.search(needle, str(exc)) else f"refused otherwise: {exc}"
        (pinned / name).write_text(original)
    assert outcomes == dict.fromkeys(outcomes, "refused")
    other = paths[1 - parts.partition_owner(EMBED, 2)] / "tessera_part_config.json"
    written = json.loads(other.read_text())
    written["quantization_config"]["embed_placement"] = {owner: "device"}
    other.write_text(json.dumps(written))
    with pytest.raises(ValueError, match="embed_placement"):
        parts.merge_serving_parts(paths, tmp_path / "tampered", source)
    assert not (tmp_path / "tampered").exists()


SIGMA_DENSE = "model.language_model.layers.0.mlp.down_proj"


def _sigma_export(tmp_path, monkeypatch, label, *flags):
    """One dense projection beside a one-expert stack under correlated Hessians (tessera#3184).

    LDLQ feedback moves bytes only where H couples columns. The plain refit
    leaves LDLQ as the one place a sigma acts, at ``scale_refit=0``.
    """
    generator = torch.Generator().manual_seed(3184)
    shapes = {SIGMA_DENSE: (32, 64), **{f"{STACK}.0.{p}": (32, 64) if p == "down_proj" else (64, 32)
                                        for p in ("gate_proj", "up_proj", "down_proj")}}
    tensors = {name + ".weight": torch.randn(shape, generator=generator) for name, shape in shapes.items()}
    capture = tmp_path / "fit.pt"
    if not capture.exists():
        hessians = {}
        for name, (_, cols) in shapes.items():
            rows = torch.randn(4 * cols, cols, generator=generator)
            rows += 0.7 * rows[:, :1]
            hessians[name] = rows.T @ rows / rows.shape[0]
        torch.save({"H": hessians, "provenance": {"text_sha256": "a" * 64, "fit_ids_sha256": "b" * 64,
                                                   "fit_tokens": 32, "hessian_role": "fit"}}, capture)
    config = _config()
    config["text_config"].update(hidden_size=32, moe_intermediate_size=64, n_routed_experts=1)
    plan = {STACK: {"grid": "E4M3", "q256": 1024}, SIGMA_DENSE + ".weight": {"grid": "E4M3", "q256": 1024}}
    (tmp_path / label).mkdir()
    out = _export(tmp_path / label, monkeypatch, tensors, plan, "--device", "cpu", "--allow-unserveable",
                  "--no-verify", "--hessian", str(capture), "--refit-metric", "plain", *flags, config=config)
    return out, json.loads((out / "tessera_serving_manifest.json").read_text())


def _sigma_encodes(monkeypatch, cpu_trellis_patch):
    monkeypatch.setattr(*cpu_trellis_patch)
    for name in ("encode_linear_planes", "encode_linears_planes"):
        monkeypatch.setattr(export, name, partial(getattr(export, name), scale_refit=0))


@pytest.mark.parametrize("routed", ["1.0", "-1"])
def test_routed_ldlq_sigma_shapes_routed_experts_and_only_them(tmp_path, monkeypatch, cpu_trellis_patch, routed):
    """Dense bytes are the --ldlq-sigma export's; routed bytes are the routed sigma's."""
    _sigma_encodes(monkeypatch, cpu_trellis_patch)
    dense, other = (_sigma_export(tmp_path, monkeypatch, label, "--ldlq-sigma", sigma)
                    for label, sigma in (("dense", "0.05"), ("routed", routed)))
    single = {"dense": dense, "routed": other}
    wires = {label: safetensors_torch.load_file(str(run[0] / "model.safetensors")) for label, run in single.items()}
    for batch in ("1", "2"):
        out, manifest = _sigma_export(tmp_path, monkeypatch, "mixed" + batch, "--ldlq-sigma", "0.05",
                                      "--routed-ldlq-sigma", routed, "--encode-batch", batch)
        mixed = safetensors_torch.load_file(str(out / "model.safetensors"))
        assert mixed.keys() == wires["dense"].keys()
        for label, prefix, against in (("dense", SIGMA_DENSE, "routed"), ("routed", STACK, "dense")):
            names = [name for name in mixed if name.startswith(prefix)]
            assert names and all(torch.equal(mixed[name], wires[label][name]) for name in names), label
            assert not all(torch.equal(mixed[name], wires[against][name]) for name in names), label
        assert manifest["activation_aware"] == {**dense[1]["activation_aware"],
                                                "routed_ldlq_sigma": other[1]["activation_aware"]["ldlq_sigma"]}
    assert "routed_ldlq_sigma" not in dense[1]["activation_aware"]


def test_parts_merge_only_at_one_routed_ldlq_sigma(tmp_path, monkeypatch, cpu_trellis_patch):
    """The effective routed sigma is sealed into a part only where it differs from --ldlq-sigma."""
    from tessera.serving_parts import merge_serving_parts

    _sigma_encodes(monkeypatch, cpu_trellis_patch)

    def part(label, rank, *flags):
        return _sigma_export(tmp_path, monkeypatch, label, "--ldlq-sigma", "0.05", "--partition", f"{rank}/2",
                             "--partition-runtime-image", "test/image@sha256:" + "a" * 64, *flags)

    experts = part("experts", 1, "--routed-ldlq-sigma", "1.0")
    mixed = part("mixed", 0, "--routed-ldlq-sigma", "1.0")
    omitted = part("omitted", 0)
    equal = part("equal", 0, "--routed-ldlq-sigma", "0.05")
    options = {name: run[1]["export_partition"]["identity"]["options"]
               for name, run in (("mixed", mixed), ("omitted", omitted), ("equal", equal))}
    assert options["mixed"] == {**options["omitted"], "routed_ldlq_sigma": 1.0}
    assert options["equal"] == options["omitted"]
    assert equal[1]["activation_aware"] == omitted[1]["activation_aware"]
    source = tmp_path / "experts" / "src"
    merged = merge_serving_parts([mixed[0], experts[0]], tmp_path / "merged", source)
    assert merged["activation_aware"]["routed_ldlq_sigma"] == 1.0
    with pytest.raises(ValueError, match="identity mismatch"):
        merge_serving_parts([omitted[0], experts[0]], tmp_path / "refused", source)
    assert not (tmp_path / "refused").exists()
