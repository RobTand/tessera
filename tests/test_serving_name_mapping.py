"""The name-mapping hook, against the real vLLM -- not a duck type.

``tests/test_serving_dispatch.py`` covers the SEMANTICS of
``TesseraConfig.apply_vllm_mapper`` under a stubbed vLLM.  What a stub cannot
check is that the contract still exists: that vLLM still hands quant configs a
mapper, still calls it before any layer is built, and that its ``WeightsMapper``
still exposes ``apply_list``. These are claims about another runtime, so the
tests assert them against that runtime or skip them.

This file runs where a real vLLM is importable -- the serving image -- and
skips elsewhere.  It is the reason the hook cannot silently stop being called:
if a future build renames it, moves the call site, or drops ``apply_list``, one
of these fails instead of every target quietly staying in checkpoint space.
"""
from __future__ import annotations

import inspect

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm.model_executor.layers.quantization.base_config")

from vllm.model_executor.layers.quantization.base_config import (  # noqa: E402
    QuantizationConfig)
from vllm.model_executor.models.utils import WeightsMapper                # noqa: E402

from tessera.serving import lane as serving_lane                          # noqa: E402
from tessera.serving.config import TesseraConfig                          # noqa: E402
from tessera.serving.lane import TESSERA_MODE_ENV                         # noqa: E402
from tessera.serving.scheme import TESSERA_FP8                            # noqa: E402
from tessera.serving.weights_mapper import module_name_mapper            # noqa: E402

#: The mapper ``Glm5NextForConditionalGeneration`` declares, copied as data.
#: The test does not import the model class -- a multimodal GLM build is not a
#: precondition for this contract -- it uses the same SHAPE of mapper.
GLM_PREFIXES = {"model.language_model.": "language_model.model.",
                "model.visual.": "visual.",
                "lm_head.": "language_model.lm_head."}

SCHEME = {"family": TESSERA_FP8, "grid": "E4M3", "body": "WINDOW", "plane": "CHANNEL",
          "q256": 1024, "rows": 2048, "columns": 4096, "wire_bytes": 1048576,
          "window_bits": 14, "roles": [["weight", 2048]]}


@pytest.fixture(autouse=True)
def _fresh_serve_mode():
    """Start and end each test with the serve mode unlatched.

    ``_config`` sets ``TESSERA_SERVE_MODE=resident``, and the mode latches on
    first read (``tessera.serving.flags``).  An earlier test in the same
    process that served in ``streamed`` mode and left it latched made every
    ``_config`` here refuse.
    """
    serving_lane.reset_for_tests()
    yield
    serving_lane.reset_for_tests()


def _config(monkeypatch, targets, ignore=()):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    return TesseraConfig.from_config({
        "quant_method": "tessera", "format": "tessera",
        "config_groups": {"tessera": {"format": "TESSERA", "targets": list(targets),
                                      "scheme": SCHEME}},
        "ignore": list(ignore)})


def test_vllm_still_offers_the_hook_this_plugin_needs():
    """If this fails, targets are silently not being translated any more."""
    assert hasattr(QuantizationConfig, "apply_vllm_mapper"), (
        "vLLM no longer offers apply_vllm_mapper; Tessera's targets are written in the "
        "checkpoint's namespace and something else must now translate them")
    assert TesseraConfig.apply_vllm_mapper is not QuantizationConfig.apply_vllm_mapper, (
        "TesseraConfig is inheriting the base no-op again")


def test_vllm_still_calls_the_hook_before_any_layer_is_built():
    """The hook is useless if nothing invokes it.

    Both call sites are checked by source: ``configure_quant_config`` for a
    plain model class, and ``SupportsQuant`` for one that carries the mixin.
    """
    from vllm.model_executor.model_loader import utils as loader_utils
    source = inspect.getsource(loader_utils.configure_quant_config)
    assert "apply_vllm_mapper" in source, (
        "vLLM's configure_quant_config no longer applies the mapper to the quant config")

    from vllm.model_executor.models import interfaces
    assert "apply_vllm_mapper" in inspect.getsource(interfaces), (
        "the SupportsQuant path no longer applies the mapper")


def test_the_real_weights_mapper_translates_tessera_targets(monkeypatch):
    mapper = module_name_mapper(WeightsMapper(orig_to_new_prefix=GLM_PREFIXES))
    declared = "model.language_model.layers.0.self_attn.qkv_proj"
    experts = "model.language_model.layers.1.mlp.experts"
    config = _config(monkeypatch, targets=(declared,), ignore=(experts, "lm_head"))

    config.apply_vllm_mapper(mapper)

    assert "language_model.model.layers.0.self_attn.qkv_proj" in config.target_scheme, (
        f"the real mapper did not translate the target: {sorted(config.target_scheme)}")
    assert "language_model.model.layers.1.mlp.experts" in config.ignore, sorted(config.ignore)
    # ``lm_head`` has no dot: a module class name, not a path, and left alone by
    # the same rule compressed-tensors uses.
    assert "lm_head" in config.ignore, sorted(config.ignore)


def _stock_config(architecture, targets, ignore=()):
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
    from tessera.serving.contract import construction_entry
    from tessera.stock import NVFP4_INPUTS, NVFP4_PACK_QUANTIZED, NVFP4_WEIGHTS, stock_quantization_config

    group = {"format": NVFP4_PACK_QUANTIZED, "weights": NVFP4_WEIGHTS,
             "input_activations": NVFP4_INPUTS, "targets": targets}
    block, _ = stock_quantization_config({"group_0": group}, ignore)
    cfg = CompressedTensorsConfig.from_config(block)
    cfg.apply_vllm_mapper(_real_mapper(construction_entry([architecture])["hf_to_vllm_mapper_unstacked"]))
    return cfg


@pytest.mark.parametrize(("architecture", "checkpoint", "mapped"), [
    ("Glm5NextForConditionalGeneration", "model.language_model.layers.0.mlp.shared_experts.down_proj",
     "language_model.model.layers.0.mlp.shared_experts.down_proj"),
    ("Lfm2MoeForCausalLM", "model.layers.0.conv.in_proj", "model.layers.0.short_conv.in_proj"),
])
def test_stock_mapper_resolves_exported_targets(architecture, checkpoint, mapped):
    import re
    from torch.nn import Linear
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        find_matched_target)
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import CompressedTensorsW4A4Fp4
    from tessera.stock import stock_targets

    layer = Linear(1, 1)
    with set_current_vllm_config(VllmConfig()):
        regex = "re:^" + re.escape(checkpoint) + "$"
        old = _stock_config(architecture, [regex])
        assert list(old.target_scheme_map) == [regex]
        assert isinstance(old.get_scheme(layer, checkpoint), CompressedTensorsW4A4Fp4)
        assert old.get_scheme(layer, mapped) is None

        stock = _stock_config(architecture, stock_targets([checkpoint]), [checkpoint + "_ignored"])
        assert list(stock.target_scheme_map) == [mapped]
        assert stock.ignore == [mapped + "_ignored"]
        assert find_matched_target(mapped, layer, stock.target_scheme_map) == mapped
        assert isinstance(stock.get_scheme(layer, mapped), CompressedTensorsW4A4Fp4)
        for miss in (checkpoint, "foo." + mapped, mapped + "_2", mapped + ".child", mapped.replace(".0.", "X0X")):
            assert find_matched_target(miss, layer, stock.target_scheme_map) is None
            assert stock.get_scheme(layer, miss) is None


@pytest.mark.parametrize(("architecture", "checkpoint", "mapped", "owner", "roles"), [
    ("Glm5NextForConditionalGeneration", "model.language_model.layers.0.mlp.shared_experts.",
     "language_model.model.layers.0.mlp.shared_experts.", "gate_up_proj", ("gate_proj", "up_proj")),
    ("Lfm2MoeForCausalLM", "model.layers.0.feed_forward.", "model.layers.0.feed_forward.", "w13", ("w1", "w3")),
])
def test_stock_fused_members_resolve_together(architecture, checkpoint, mapped, owner, roles):
    from torch.nn import Linear
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import CompressedTensorsW4A4Fp4
    from vllm.model_executor.models.registry import ModelRegistry
    from tessera.errors import GrammarError
    from tessera.stock import stock_targets

    members = [checkpoint + role for role in roles]
    runtime_owner = mapped + owner
    layer = Linear(1, 1)
    with set_current_vllm_config(VllmConfig()):
        packed = ModelRegistry._try_load_model_cls(architecture).packed_modules_mapping
        assert tuple(packed[owner]) == roles
        targets = stock_targets(members)
        assert targets == sorted([*members, checkpoint + owner])
        for names in (targets, members):
            cfg = _stock_config(architecture, names)
            cfg.packed_modules_mapping = packed
            assert isinstance(cfg.get_scheme(layer, runtime_owner), CompressedTensorsW4A4Fp4)
        partial = _stock_config(architecture, members[:1], members[1:])
        partial.packed_modules_mapping = packed
        with pytest.raises(ValueError, match="different quantization schemes"):
            partial.get_scheme(layer, runtime_owner)
        with pytest.raises(GrammarError, match=owner):
            stock_targets(members[:1])


def test_the_stacked_names_this_exporter_writes_survive_the_unstacked_mapper(monkeypatch):
    """The runtime's name-only view drops stacking; our targets ARE stacked.

    The exporter declares the fused module (``qkv_proj``, ``gate_up_proj``)
    because vLLM builds one method per fused module.  The question is whether
    the same view vLLM hands quant configs leaves those stacked names alone.
    """
    mapper = module_name_mapper(WeightsMapper(
        orig_to_new_prefix=GLM_PREFIXES,
        orig_to_new_stacked={".q_proj.": (".qkv_proj.", "q")},
    ))
    targets = ("model.language_model.layers.0.self_attn.qkv_proj",
               "model.language_model.layers.0.mlp.gate_up_proj")
    config = _config(monkeypatch, targets=targets)

    config.apply_vllm_mapper(mapper)

    assert set(config.target_scheme) == {
        "language_model.model.layers.0.self_attn.qkv_proj",
        "language_model.model.layers.0.mlp.gate_up_proj"}, sorted(config.target_scheme)


def test_a_mapper_that_changes_nothing_changes_nothing(monkeypatch):
    """An empty mapper preserves declared targets and ignored modules."""
    config = _config(monkeypatch, targets=("model.layers.0.self_attn.qkv_proj",),
                     ignore=("lm_head",))
    before = dict(config.target_scheme), tuple(config.ignore)
    config.apply_vllm_mapper(module_name_mapper(WeightsMapper()))
    assert (config.target_scheme, config.ignore) == before


# --- vllm_module_name vs the real WeightsMapper (#108) ---------------------
#
# ``contract.vllm_module_name`` is the producer's replay of
# ``WeightsMapper._map_name_with_shard``: the one place in this repo that
# computes what vLLM WOULD do rather than reading what it DID.  The algorithm
# is code, not a table, so it cannot be derived from the census receipt -- the
# receipt publishes the table and vLLM keeps the loop. This test compares the
# same names through both implementations inside the pinned image and fails
# on any disagreement. ``tests/test_serving_construction.py`` describes
# the semantics; this attests them.

import json  # noqa: E402
from pathlib import Path  # noqa: E402

from mapper_probes import REPLAYED_FIELDS, SYNTHETIC_TABLES, probe_names  # noqa: E402
from test_serving_construction import _census_module  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from tessera.serving.contract import (  # noqa: E402
    _MAPPER_FIELDS_REPLAYED, vllm_module_name)

RECEIPTS = sorted(
    (Path(__file__).resolve().parents[1] / "docs" / "measurements" / "construction")
    .glob("*.json"))


def _tables():
    yield from SYNTHETIC_TABLES.items()
    for path in RECEIPTS:
        receipt = json.loads(path.read_text())
        table = receipt.get("hf_to_vllm_mapper_unstacked") or {}
        yield path.stem, table


def _real_mapper(table):
    """vLLM's own mapper, built from the census table.

    Only the replayed fields are constructible from JSON -- a regex key is a
    compiled pattern and a renaming is a transformers object -- which is the
    same boundary ``_require_replayable_mapper`` refuses at.  A table carrying
    one of those is skipped here and refused there; neither is silently mapped.
    """
    kwargs = {field: dict(table[field]) for field in _MAPPER_FIELDS_REPLAYED
              if table.get(field)}
    return module_name_mapper(WeightsMapper(**kwargs))


@pytest.mark.parametrize("name,table", list(_tables()),
                         ids=lambda v: v if isinstance(v, str) else "")
def test_vllm_module_name_agrees_with_the_real_weights_mapper(name, table):
    """The attestation #108 asks for: our replay against vLLM's loop, name by name."""
    unreplayable = sorted(f for f, v in table.items() if v and f not in _MAPPER_FIELDS_REPLAYED)
    if unreplayable:
        pytest.skip(f"{name} uses {unreplayable}, which the producer refuses rather than replays")
    mapper = _real_mapper(table)
    # Attest the table the producer actually publishes, not the raw class
    # table: get_rename_mapper removes None renames in the pinned runtime.
    # Keep probes from the raw table so discarded rules are still exercised.
    published = _census_module()._weights_mapper_table(
        SimpleNamespace(hf_to_vllm_mapper=mapper))
    entry = {"architecture": name, "hf_to_vllm_mapper_unstacked": published or {}}
    probes = probe_names(table)
    assert probes, "an attestation over no names attests nothing"
    for probe in probes:
        expected = mapper._map_name(probe)
        try:
            got = vllm_module_name(entry, probe)
        except ValueError:
            got = None
        assert got == expected, (
            f"{name}: vllm_module_name({probe!r}) = {got!r}, but the real WeightsMapper "
            f"in this image says {expected!r}. The producer's replay of "
            f"_map_name_with_shard has diverged from the runtime it claims to describe.")


def test_the_probe_module_names_the_same_fields_the_producer_replays():
    """The harness may not drift from the gate it borrows its inference from."""
    assert tuple(REPLAYED_FIELDS) == tuple(_MAPPER_FIELDS_REPLAYED)


def test_the_producer_refuses_every_mapper_field_it_does_not_replay():
    """Pin the rule against the runtime's own dataclass, not against a roster.

    If a future vLLM grows a seventh ``orig_to_new_*`` field, this fails --
    which is the point: the producer must refuse it (already true, the refusal
    is on the complement) and someone must decide whether to replay it.
    """
    import dataclasses
    declared = {f.name for f in dataclasses.fields(WeightsMapper)}
    replayed = set(_MAPPER_FIELDS_REPLAYED)
    assert replayed <= declared, (
        f"vLLM's WeightsMapper no longer declares {sorted(replayed - declared)}; the "
        "producer is replaying a field that no longer exists")
    for field in sorted(declared - replayed):
        entry = {"architecture": "StubForCausalLM",
                 "hf_to_vllm_mapper_unstacked": {field: {"a": "b"}}}
        with pytest.raises(ValueError, match=field):
            vllm_module_name(entry, "model.layers.0.mlp.down_proj")
