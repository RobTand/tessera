"""Config-level dispatch: a Tessera checkpoint reaches its routes, or refuses.

``TesseraConfig`` is what vLLM builds when a checkpoint declares
``quantization_config.quant_method: "tessera"``.  THERE IS NO ENABLE FLAG any
more: Gridbook's ``GRIDBOOK_TESSERA`` selected a lane inside another runtime,
and here the bytes select the plugin.  The one operator knob is the residency,
``TESSERA_SERVE_MODE``, and an unset or misspelt one refuses by name at config
parse -- which is what the ported "unset flag refuses by name" tests became.

The other half of this file is the refusals that must NOT degrade: an
undeclared Linear, a routed-MoE experts layer (where a ``None`` would hand vLLM
``UnquantizedFusedMoEMethod`` and serve BF16 expert memory), and a TP group in
a build with no unit slicer.  A TP group in a build that HAS one is not a
refusal any more: the per-axis answer belongs to ``create_weights``, where the
axis is known, and lives in the route tests.

vLLM is STUBBED here exactly as the Gridbook original stubs it; loading owes a
container run.
"""
from __future__ import annotations

import hashlib
import json
import re
import types
from functools import partial
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tessera.serving import lane                                    # noqa: E402
from tessera.serving.scheme import (                               # noqa: E402
    TESSERA_BF16, TESSERA_FP8, TESSERA_MODE_ENV, TESSERA_NVFP4, validate_tessera_scheme)


from serving_dispatch_support import (
    _config, _layer, _moe_scheme, _scheme, _the_platform_these_tests_are_about as _the_platform_these_tests_are_about,
    runtime_modules as runtime_modules, TARGET,
)


@pytest.fixture(autouse=True)
def _fresh_mode(monkeypatch):
    """A process that has never read the residency, per test.

    The mode is LATCHED to the first value the process observes, which is right
    in a serve and wrong across a session.
    """
    lane.reset_for_tests()
    monkeypatch.delenv(TESSERA_MODE_ENV, raising=False)
    yield
    lane.reset_for_tests()


FP8_TARGET = "model.layers.0.mlp.down_proj"
IGNORED = "lm_head"


def _fp8_scheme(**over):
    return {"family": TESSERA_FP8, "grid": "E4M3", "body": "WINDOW", "plane": "CHANNEL",
            "q256": 1024, "rows": 1024, "columns": 2048, "wire_bytes": 262144,
            "roles": [["down_proj", 1024]], **over}


def _bf16_scheme(**over):
    return {"family": TESSERA_BF16, "grid": "BF16", "body": "WINDOW", "plane": "CHANNEL",
            "q256": 1792, "rows": 1024, "columns": 2048, "wire_bytes": 1867776,
            "roles": [["down_proj", 1024]], **over}


MOE_TARGET = "model.layers.0.mlp.experts"


def _resolved(cfg=None):
    from tessera.serving.config import TesseraConfig
    return TesseraConfig.from_config(cfg or _config())


def _lm_head():
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    return object.__new__(ParallelLMHead)


# --- dispatch ----------------------------------------------------------------

def test_a_declared_target_dispatches_to_its_route(monkeypatch):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    config = _resolved(_config(
        extra_groups={"tessera_fp8": {"format": "TESSERA", "targets": [FP8_TARGET],
                                      "scheme": _fp8_scheme()}}))
    assert type(config.get_quant_method(_layer(), TARGET)).__name__ == "TesseraNvfp4LinearMethod"
    assert type(config.get_quant_method(_layer(), FP8_TARGET)).__name__ == "TesseraFp8LinearMethod"
    assert set(config.target_scheme) == {TARGET, FP8_TARGET}


BF16_TARGET = "model.layers.2.mlp.down_proj"


@pytest.mark.parametrize("scheme,library", [
    (_fp8_scheme, "e4m3mma"), (_fp8_scheme, "e4m3"), (_bf16_scheme, "value"),
])
def test_dense_native_library_scheme(scheme, library):
    assert "native_library" not in validate_tessera_scheme(scheme(), "legacy")
    assert validate_tessera_scheme(scheme(native_library=library), "layer")["native_library"] == library


@pytest.mark.parametrize("scheme,library", [
    (_fp8_scheme, "value"), (_bf16_scheme, "e4m3mma"), (_scheme, "e2m1"),
    (_fp8_scheme, ["e4m3"]), (_bf16_scheme, None), (_fp8_scheme, "unknown"),
])
def test_dense_native_library_invalid(scheme, library):
    validate_tessera_scheme(scheme(), "layer")
    with pytest.raises(ValueError, match="layer.*native_library"):
        validate_tessera_scheme(scheme(native_library=library), "layer")


@pytest.mark.parametrize("target,scheme,library", [
    (FP8_TARGET, _fp8_scheme, "e4m3mma"), (BF16_TARGET, _bf16_scheme, "value"),
])
def test_dense_native_library_reaches_preparation(monkeypatch, target, scheme, library):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    group = {"format": "TESSERA", "targets": [target], "scheme": scheme(native_library=library)}
    method = _resolved(_config(extra_groups={"window": group})).get_quant_method(_layer(), target)
    route = type(method).__module__
    monkeypatch.setattr(route + ".parse_compact_blob_for_scheme", lambda *a, **kw: ())

    def prepare(*args, **options):
        assert options.get("native_library") == library
        raise ValueError("reached preparation")

    monkeypatch.setattr(route + ".prepare_dense_native_module", prepare)
    layer = types.SimpleNamespace(wire_bytes=torch.zeros(1, dtype=torch.uint8), tessera_shard_plan=None)
    with pytest.raises(ValueError, match="reached preparation"):
        method.process_weights_after_loading(layer)


def test_all_three_families_dispatch_from_one_checkpoint(monkeypatch):
    """One serve, three routes, chosen module by module by the BYTES.

    The BF16 arm is what issue #9 was: the wire, the recipe, the encoder, the
    exporter and the stock twin all existed and ``ROUTES`` had two entries, so
    a checkpoint declaring ``TESSERA_BF16`` was refused at config parse with
    "family must be one of ('TESSERA_NVFP4', 'TESSERA_FP8')".  An allocator
    that can spend 3 to 8 bits per Linear needs all three in one artifact, so
    the assertion is that one config resolves all three and not that each
    resolves alone.
    """
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    config = _resolved(_config(extra_groups={
        "tessera_fp8": {"format": "TESSERA", "targets": [FP8_TARGET], "scheme": _fp8_scheme()},
        "tessera_bf16": {"format": "TESSERA", "targets": [BF16_TARGET], "scheme": _bf16_scheme()},
    }))
    assert type(config.get_quant_method(_layer(), TARGET)).__name__ == "TesseraNvfp4LinearMethod"
    assert type(config.get_quant_method(_layer(), FP8_TARGET)).__name__ == "TesseraFp8LinearMethod"
    assert type(config.get_quant_method(_layer(), BF16_TARGET)).__name__ == "TesseraBf16LinearMethod"
    assert set(config.target_scheme) == {TARGET, FP8_TARGET, BF16_TARGET}


def test_an_ignored_linear_is_served_unquantized(monkeypatch):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    config = _resolved(_config(ignore=(IGNORED,)))
    method = config.get_quant_method(_layer(), IGNORED)
    assert type(method).__name__ == "UnquantizedLinearMethod"


def test_a_linear_that_is_neither_declared_nor_ignored_refuses_by_name(monkeypatch):
    """No silent BF16: one mistyped target name must be a refusal, not an
    artifact that merely looks disappointing."""
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    other = "model.layers.7.mlp.gate_up_proj"
    with pytest.raises(ValueError, match=other):
        _resolved().get_quant_method(_layer(), other)


def test_a_non_linear_non_moe_layer_takes_vllms_own_method(monkeypatch):
    """``ParallelLMHead`` and friends: ``None`` is right here, and only here."""
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    assert _resolved().get_quant_method(_lm_head(), "lm_head") is None


# --- the LM head (tessera#750 WP3) -------------------------------------------

HEAD = "lm_head"
HEAD_ROWS = 256


def _vocab_head(rows=HEAD_ROWS, *, padded=None, total=None):
    """A ``ParallelLMHead`` as vLLM has it when it asks for a quant method:
    the vocabulary geometry is set before ``get_quant_method`` runs."""
    head = _lm_head()
    head.org_vocab_size = rows
    head.num_embeddings = rows if total is None else total
    head.num_embeddings_padded = rows if padded is None else padded
    return head


def _head_config(scheme=None):
    return _resolved(_config(extra_groups={"tessera_head": {
        "format": "TESSERA", "targets": [HEAD],
        "scheme": _fp8_scheme(rows=HEAD_ROWS, roles=[["lm_head", HEAD_ROWS]])
        if scheme is None else scheme}}))


def test_an_undeclared_head_is_served_by_vllm_even_beside_declared_linears(monkeypatch):
    """Every checkpoint written before the route declares no head, and each
    keeps vLLM's own method for it: ``None``."""
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    config = _resolved(_config(
        extra_groups={"tessera_fp8": {"format": "TESSERA", "targets": [FP8_TARGET],
                                      "scheme": _fp8_scheme()}}))
    assert config.get_quant_method(_vocab_head(), HEAD) is None


@pytest.mark.parametrize(("scheme", "method_name"), [
    (_fp8_scheme, "TesseraFp8LinearMethod"), (_bf16_scheme, "TesseraBf16LinearMethod"),
    (_scheme, "TesseraNvfp4LinearMethod")])
def test_a_declared_head_takes_its_familys_dense_route(monkeypatch, scheme, method_name):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    head = _vocab_head()
    method = _head_config(scheme(rows=HEAD_ROWS, roles=[[HEAD, HEAD_ROWS]])).get_quant_method(head, HEAD)
    assert type(method).__name__ == method_name
    # The route trace names a module by ``layer.prefix``, which vLLM's
    # embedding classes do not store.
    assert head.prefix == HEAD
    with pytest.raises(ValueError, match="ties its LM head"):
        method.tie_weights(head, object())


def test_the_input_embedding_never_reaches_the_head_route(monkeypatch):
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    embedding = object.__new__(VocabParallelEmbedding)
    assert _head_config().get_quant_method(embedding, HEAD) is None


@pytest.mark.parametrize("scheme", [_fp8_scheme, _bf16_scheme, _scheme])
@pytest.mark.parametrize("geometry", [
    {"padded": HEAD_ROWS + 64},                  # vLLM pads the vocabulary
    {"total": HEAD_ROWS + 64},                   # added (LoRA) vocabulary
    {"rows": HEAD_ROWS - 64},                    # the declared rows are not the vocabulary
], ids=["padded", "added", "rows"])
def test_a_padded_or_mismatched_head_is_refused_before_a_weight(monkeypatch, scheme, geometry):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    rows = geometry.get("rows", HEAD_ROWS)
    head = _vocab_head(HEAD_ROWS, padded=geometry.get("padded"), total=geometry.get("total"))
    with pytest.raises(ValueError, match="unpadded"):
        _head_config(scheme(rows=rows, roles=[[HEAD, rows]])).get_quant_method(head, HEAD)
    assert not hasattr(head, "wire_bytes")


def test_a_head_without_vocabulary_geometry_is_refused(monkeypatch):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    with pytest.raises(ValueError, match="no vocabulary geometry"):
        _head_config().get_quant_method(_lm_head(), HEAD)


def _glm_mtp_context(monkeypatch, *, architecture="Glm5NextMTPModel", method="mtp",
                     start=45, count=1, text_type="glm5_next_text"):
    """Pinned draft: outer MTP identity, nested text-layer geometry."""
    from vllm import config as vllm_config

    draft = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(
            architectures=[architecture], model_type="glm5_next_mtp"),
        hf_text_config=types.SimpleNamespace(
            model_type=text_type, num_hidden_layers=start,
            num_nextn_predict_layers=count))
    context = types.SimpleNamespace(speculative_config=types.SimpleNamespace(
        method=method, draft_model_config=draft))
    monkeypatch.setattr(vllm_config, "get_current_vllm_config_or_none", lambda: context)


def _glm_mtp_mapper():
    """Pinned Glm5NextMTP.hf_to_vllm_mapper's name-only table."""
    class Mapper:
        def apply_list(self, names):
            return [name.replace("model.language_model.", "model.", 1)
                    if name.startswith("model.language_model.") else name
                    for name in names]
    return Mapper()


def _glm_body_mapper():
    """Pinned Glm5NextForConditionalGeneration source-name table."""
    class Mapper:
        def apply_list(self, names):
            return [name.replace("model.language_model.", "language_model.model.", 1)
                    if name.startswith("model.language_model.") else name
                    for name in names]
    return Mapper()


def test_glm_mtp_declared_expert_resolves_only_at_the_draft_module(monkeypatch):
    from tessera.serving import moe_route
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    _glm_mtp_context(monkeypatch)
    source = "model.language_model.layers.45.mlp.experts"
    actual = "model.layers.45.mtp_block.mlp.experts"
    config = _resolved(_config(_moe_scheme(), targets=(source,)))
    config.apply_vllm_mapper(_glm_mtp_mapper())
    calls = []
    monkeypatch.setattr(moe_route, "build_tessera_moe_method",
                        lambda *args, **kwargs: calls.append((args, kwargs)) or object())
    layer = object.__new__(RoutedExperts)

    assert config.get_quant_method(layer, actual) is not None
    assert calls[0][0][1] == actual  # downstream loader/trace keeps actual module name
    assert "model.layers.45.mlp.experts" in config.target_scheme
    assert source not in config.target_scheme


def test_glm_body_then_draft_mapper_rebinds_from_original_declarations(monkeypatch):
    from tessera.serving import moe_route
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    _glm_mtp_context(monkeypatch)
    source = "model.language_model.layers.45.mlp.experts"
    actual = "model.layers.45.mtp_block.mlp.experts"
    body_name = "language_model.model.layers.45.mlp.experts"
    config = _resolved(_config(_moe_scheme(), targets=(source,)))
    config.apply_vllm_mapper(_glm_body_mapper())
    assert body_name in config.target_scheme
    config.apply_vllm_mapper(_glm_mtp_mapper())
    calls = []
    monkeypatch.setattr(moe_route, "build_tessera_moe_method",
                        lambda *args, **kwargs: calls.append((args, kwargs)) or object())
    assert config.get_quant_method(object.__new__(RoutedExperts), actual) is not None
    assert calls[0][0][1] == actual
    assert body_name in config.target_scheme


def test_glm_mtp_ignored_shared_linear_resolves_at_the_draft_module(monkeypatch):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    _glm_mtp_context(monkeypatch)
    source = "model.language_model.layers.45.mlp.shared_experts.down_proj"
    actual = "model.layers.45.mtp_block.mlp.shared_experts.down_proj"
    config = _resolved(_config(ignore=(source,)))
    config.apply_vllm_mapper(_glm_mtp_mapper())
    assert type(config.get_quant_method(_layer(), actual)).__name__ == "UnquantizedLinearMethod"


def test_glm_body_then_draft_mapper_preserves_ignored_shared_linear(monkeypatch):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    _glm_mtp_context(monkeypatch)
    source = "model.language_model.layers.45.mlp.shared_experts.down_proj"
    actual = "model.layers.45.mtp_block.mlp.shared_experts.down_proj"
    config = _resolved(_config(ignore=(source,)))
    config.apply_vllm_mapper(_glm_body_mapper())
    config.apply_vllm_mapper(_glm_mtp_mapper())
    assert type(config.get_quant_method(_layer(), actual)).__name__ == "UnquantizedLinearMethod"
    assert "language_model.model.layers.45.mlp.shared_experts.down_proj" in config.ignore


def test_glm_mtp_bare_draft_prefix_resolves_ignored_shared_linear(monkeypatch):
    """The pinned image hands the draft decoder layer its bare ``prefix``.

    ``named_modules`` still inserts ``mtp_block``, but the Linear's own prefix
    is ``model.layers.45.<rest>``. With the body mapper applied first, that
    name lives only in the draft's view, and the served BAL export refused at
    engine start on exactly this Linear.
    """
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    _glm_mtp_context(monkeypatch)
    source = "model.language_model.layers.45.mlp.shared_experts.gate_up_proj"
    actual = "model.layers.45.mlp.shared_experts.gate_up_proj"
    config = _resolved(_config(ignore=(source,)))
    config.apply_vllm_mapper(_glm_body_mapper())
    config.apply_vllm_mapper(_glm_mtp_mapper())
    assert type(config.get_quant_method(_layer(), actual)).__name__ == "UnquantizedLinearMethod"
    assert "language_model.model.layers.45.mlp.shared_experts.gate_up_proj" in config.ignore


def test_glm_mtp_bare_draft_prefix_resolves_declared_expert(monkeypatch):
    from tessera.serving import moe_route
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    _glm_mtp_context(monkeypatch)
    source = "model.language_model.layers.45.mlp.experts"
    actual = "model.layers.45.mlp.experts"
    config = _resolved(_config(_moe_scheme(), targets=(source,)))
    config.apply_vllm_mapper(_glm_body_mapper())
    config.apply_vllm_mapper(_glm_mtp_mapper())
    calls = []
    monkeypatch.setattr(moe_route, "build_tessera_moe_method",
                        lambda *args, **kwargs: calls.append((args, kwargs)) or object())
    assert config.get_quant_method(object.__new__(RoutedExperts), actual) is not None
    assert calls[0][0][1] == actual


def _nightly_draft_rename(monkeypatch, rename=("model.language_model.", "model.")):
    """tessera#749: the nightly Glm5NextMTP declares no mapper; its load_weights
    strips ``model.language_model.`` in code, and only a source-recognized
    interface says so."""
    from tessera.serving import mtp_draft_lifetime

    calls = []
    monkeypatch.setattr(mtp_draft_lifetime, "draft_load_rename",
                        lambda: calls.append(1) or rename)
    return calls


def test_glm_mtp_nightly_draft_without_mapper_resolves_ignored_shared_linear(monkeypatch):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    _glm_mtp_context(monkeypatch, start=8)
    source = "model.language_model.layers.8.mlp.shared_experts.gate_up_proj"
    actual = "model.layers.8.mlp.shared_experts.gate_up_proj"
    config = _resolved(_config(ignore=(source,)))
    config.apply_vllm_mapper(_glm_body_mapper())  # the only mapper vLLM hands us
    calls = _nightly_draft_rename(monkeypatch)
    assert type(config.get_quant_method(_layer(), actual)).__name__ == "UnquantizedLinearMethod"
    # The body table stays public; the draft view is the adopted second one.
    assert "language_model.model.layers.8.mlp.shared_experts.gate_up_proj" in config.ignore
    assert len(config._mapped_views) == 3  # checkpoint, body, adopted draft
    config.get_quant_method(_layer(), actual)
    assert len(calls) == 1 and len(config._mapped_views) == 3, "adopted once, not per layer"


def test_glm_mtp_nightly_draft_without_mapper_resolves_declared_expert(monkeypatch):
    from tessera.serving import moe_route
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    _glm_mtp_context(monkeypatch, start=8)
    source = "model.language_model.layers.8.mlp.experts"
    actual = "model.layers.8.mlp.experts"
    config = _resolved(_config(_moe_scheme(), targets=(source,)))
    config.apply_vllm_mapper(_glm_body_mapper())
    _nightly_draft_rename(monkeypatch)
    calls = []
    monkeypatch.setattr(moe_route, "build_tessera_moe_method",
                        lambda *args, **kwargs: calls.append((args, kwargs)) or object())
    assert config.get_quant_method(object.__new__(RoutedExperts), actual) is not None
    assert calls[0][0][1] == actual
    assert "language_model.model.layers.8.mlp.experts" in config.target_scheme


def test_glm_mtp_unrecognized_draft_without_mapper_still_refuses(monkeypatch):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    _glm_mtp_context(monkeypatch, start=8)
    source = "model.language_model.layers.8.mlp.shared_experts.gate_up_proj"
    actual = "model.layers.8.mlp.shared_experts.gate_up_proj"
    config = _resolved(_config(ignore=(source,)))
    config.apply_vllm_mapper(_glm_body_mapper())
    _nightly_draft_rename(monkeypatch, rename=None)
    with pytest.raises(ValueError, match="declares no wire"):
        config.get_quant_method(_layer(), actual)
    assert len(config._mapped_views) == 2  # checkpoint and body only


@pytest.mark.parametrize("context", ["none", "wrong_architecture", "wrong_method"])
def test_glm_mtp_draft_rename_is_not_adopted_outside_a_glm_mtp_serve(monkeypatch, context):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    if context == "none":
        from vllm import config as vllm_config
        monkeypatch.setattr(vllm_config, "get_current_vllm_config_or_none", lambda: None)
    elif context == "wrong_architecture":
        _glm_mtp_context(monkeypatch, architecture="DeepSeekMTPModel", start=8)
    else:
        _glm_mtp_context(monkeypatch, method="eagle", start=8)
    source = "model.language_model.layers.8.mlp.shared_experts.gate_up_proj"
    config = _resolved(_config(ignore=(source,)))
    config.apply_vllm_mapper(_glm_body_mapper())
    calls = _nightly_draft_rename(monkeypatch)
    with pytest.raises(ValueError, match="declares no wire"):
        config.get_quant_method(_layer(), "model.layers.8.mlp.shared_experts.gate_up_proj")
    assert not calls and len(config._mapped_views) == 2


def test_glm_mtp_draft_rename_waits_for_the_body_view(monkeypatch):
    """Before any mapper, a rename must not become the public body table."""
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    _glm_mtp_context(monkeypatch, start=8)
    source = "model.language_model.layers.8.mlp.shared_experts.gate_up_proj"
    config = _resolved(_config(ignore=(source,)))
    calls = _nightly_draft_rename(monkeypatch)
    assert type(config.get_quant_method(_layer(), source)).__name__ == "UnquantizedLinearMethod"
    assert not calls and config.ignore == (source,)


@pytest.mark.parametrize("context", ["none", "missing_draft_config", "wrong_architecture",
                                      "wrong_text_type", "wrong_method", "wrong_index"])
def test_glm_mtp_bare_draft_prefix_refuses_outside_its_draft_scope(monkeypatch, context):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    source = "model.language_model.layers.45.mlp.shared_experts.gate_up_proj"
    actual = "model.layers.45.mlp.shared_experts.gate_up_proj"
    config = _resolved(_config(ignore=(source,)))
    config.apply_vllm_mapper(_glm_body_mapper())
    config.apply_vllm_mapper(_glm_mtp_mapper())
    if context == "missing_draft_config":
        from vllm import config as vllm_config
        monkeypatch.setattr(vllm_config, "get_current_vllm_config_or_none",
                            lambda: types.SimpleNamespace(speculative_config=types.SimpleNamespace(
                                method="mtp", draft_model_config=None)))
    elif context == "wrong_architecture":
        _glm_mtp_context(monkeypatch, architecture="AnotherMTPModel")
    elif context == "wrong_text_type":
        _glm_mtp_context(monkeypatch, text_type="another_text")
    elif context == "wrong_method":
        _glm_mtp_context(monkeypatch, method="draft_model")
    elif context == "wrong_index":
        _glm_mtp_context(monkeypatch, start=46)
    with pytest.raises(ValueError, match="declares no wire"):
        config.get_quant_method(_layer(), actual)


def test_glm_mtp_bare_and_block_spellings_of_one_module_refuse(monkeypatch):
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    _glm_mtp_context(monkeypatch)
    source = "model.language_model.layers.45.mlp.experts"
    config = _resolved(_config(_moe_scheme(),
                               targets=(source, "model.layers.45.mtp_block.mlp.experts")))
    config.apply_vllm_mapper(_glm_body_mapper())
    config.apply_vllm_mapper(_glm_mtp_mapper())
    with pytest.raises(ValueError, match="collid"):
        config.get_quant_method(object.__new__(RoutedExperts), "model.layers.45.mlp.experts")


@pytest.mark.parametrize("context", ["none", "missing_draft_config", "wrong_architecture",
                                      "wrong_text_type", "wrong_method", "wrong_index"])
def test_glm_mtp_name_adapter_refuses_outside_its_actual_draft_scope(monkeypatch, context):
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    source = "model.language_model.layers.45.mlp.experts"
    actual = "model.layers.45.mtp_block.mlp.experts"
    config = _resolved(_config(_moe_scheme(), targets=(source,)))
    config.apply_vllm_mapper(_glm_mtp_mapper())
    if context == "missing_draft_config":
        from vllm import config as vllm_config
        monkeypatch.setattr(vllm_config, "get_current_vllm_config_or_none",
                            lambda: types.SimpleNamespace(speculative_config=types.SimpleNamespace(
                                method="mtp", draft_model_config=None)))
    elif context == "wrong_architecture":
        _glm_mtp_context(monkeypatch, architecture="AnotherMTPModel")
    elif context == "wrong_text_type":
        _glm_mtp_context(monkeypatch, text_type="another_text")
    elif context == "wrong_method":
        _glm_mtp_context(monkeypatch, method="draft_model")
    elif context == "wrong_index":
        _glm_mtp_context(monkeypatch, start=46)
    with pytest.raises(ValueError, match="declares no wire"):
        config.get_quant_method(object.__new__(RoutedExperts), actual)


def test_glm_mtp_explicit_target_collision_refuses(monkeypatch):
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    _glm_mtp_context(monkeypatch)
    source = "model.language_model.layers.45.mlp.experts"
    actual = "model.layers.45.mtp_block.mlp.experts"
    config = _resolved(_config(_moe_scheme(), targets=(source, actual)))
    config.apply_vllm_mapper(_glm_mtp_mapper())
    with pytest.raises(ValueError, match="both|ambiguous|collid"):
        config.get_quant_method(object.__new__(RoutedExperts), actual)


#: The Qwen4 v81 checkpoints' pass-through MTP names (row-1 ``quantization_config.ignore``).
QWEN4_MTP_IGNORE = ("mtp.fc_embedding", "mtp.layers.0.self_attn.qkv_proj",
                    "mtp.layers.0.self_attn.o_proj", "mtp.layers.0.mlp.experts")


def _qwen4_mtp_context(monkeypatch, *, architecture="Qwen4ExpMTP", method="mtp", start=40,
                       count=1):
    """vLLM dae9b505a's current config while it builds the Qwen4ExpMTP draft."""
    from vllm import config as vllm_config

    draft = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(architectures=[architecture]),
        hf_text_config=types.SimpleNamespace(num_hidden_layers=start,
                                             mtp_num_hidden_layers=count))
    context = types.SimpleNamespace(model_config=draft, speculative_config=types.SimpleNamespace(
        method=method, draft_model_config=draft))
    monkeypatch.setattr(vllm_config, "get_current_vllm_config_or_none", lambda: context)


def test_qwen4_mtp_shifted_draft_layers_take_their_checkpoint_ignore(monkeypatch):
    """tessera#2738: vLLM builds draft layer 0 at mtp.layers.40, the checkpoint ignores
    mtp.layers.0; the Linear serves stock and the expert stack gets vLLM's own method."""
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    _qwen4_mtp_context(monkeypatch)
    config = _resolved(_config(ignore=QWEN4_MTP_IGNORE))
    for name in ("mtp.layers.40.self_attn.qkv_proj", "mtp.layers.40.self_attn.o_proj",
                 "mtp.fc_embedding"):
        assert type(config.get_quant_method(_layer(), name)).__name__ == "UnquantizedLinearMethod"
    assert config.get_quant_method(object.__new__(RoutedExperts), "mtp.layers.40.mlp.experts") is None


@pytest.mark.parametrize("name, over", [
    ("mtp.layers.41.self_attn.qkv_proj", {}),                       # outside the layer range
    ("mtp.layers.39.self_attn.qkv_proj", {}),
    ("mtp.layers.40.self_attn.indexer.index_qk_proj", {}),          # not ignored in checkpoint
    ("mtp.layers.40.self_attn.qkv_proj", {"architecture": "Glm5NextMTPModel"}),
    ("mtp.layers.40.self_attn.qkv_proj", {"method": "ngram"}),
    ("mtp.layers.40.self_attn.qkv_proj", {"count": None}),
    ("model.language_model.layers.0.self_attn.qkv_proj", {}),       # an undeclared body module
])
def test_qwen4_mtp_shift_stays_fail_closed(monkeypatch, name, over):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    _qwen4_mtp_context(monkeypatch, **over)
    with pytest.raises(ValueError, match="declares no wire"):
        _resolved(_config(ignore=QWEN4_MTP_IGNORE)).get_quant_method(_layer(), name)


def test_qwen4_mtp_shift_outside_a_draft_build_refuses(monkeypatch):
    from vllm import config as vllm_config

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    monkeypatch.setattr(vllm_config, "get_current_vllm_config_or_none", lambda: None)
    with pytest.raises(ValueError, match="declares no wire"):
        _resolved(_config(ignore=QWEN4_MTP_IGNORE)).get_quant_method(
            _layer(), "mtp.layers.40.self_attn.qkv_proj")


@pytest.mark.parametrize("target", ["mtp.layers.0.self_attn.qkv_proj",     # checkpoint spelling
                                    "mtp.layers.40.self_attn.qkv_proj"])   # runtime, as written
def test_a_quantized_qwen4_mtp_draft_layer_takes_its_declared_wire(monkeypatch, target):
    """tessera#2747: a Tessera wire declared for a draft layer builds the Tessera method at the
    draft's runtime module, under either spelling."""
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    _qwen4_mtp_context(monkeypatch)
    config = _resolved(_config(targets=(target,), ignore=QWEN4_MTP_IGNORE[2:]))
    method = config.get_quant_method(_layer(), "mtp.layers.40.self_attn.qkv_proj")
    assert type(method).__name__ == "TesseraNvfp4LinearMethod"


def test_a_quantized_qwen4_mtp_expert_stack_builds_at_the_draft_module(monkeypatch):
    """The declared mtp.layers.0.mlp.experts wire builds the routed method under the draft's
    runtime prefix, which the loader and route record keep."""
    from tessera.serving import moe_route
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    _qwen4_mtp_context(monkeypatch)
    config = _resolved(_config(_moe_scheme(), targets=("mtp.layers.0.mlp.experts",)))
    calls = []
    monkeypatch.setattr(moe_route, "build_tessera_moe_method",
                        lambda *args, **kwargs: calls.append((args, kwargs)) or object())
    assert config.get_quant_method(object.__new__(RoutedExperts),
                                   "mtp.layers.40.mlp.experts") is not None
    assert calls[0][0][1] == "mtp.layers.40.mlp.experts"


@pytest.mark.parametrize("targets, ignore", [
    (("mtp.layers.0.self_attn.qkv_proj", "mtp.layers.40.self_attn.qkv_proj"), ()),
    (("mtp.layers.0.self_attn.qkv_proj",), ("mtp.layers.40.self_attn.qkv_proj",)),
    (("mtp.layers.40.self_attn.qkv_proj",), ("mtp.layers.0.self_attn.qkv_proj",)),
    ((TARGET,), ("mtp.layers.0.self_attn.qkv_proj", "mtp.layers.40.self_attn.qkv_proj")),
])
def test_a_qwen4_mtp_draft_layer_with_two_declarations_is_refused_by_name(monkeypatch, targets,
                                                                           ignore):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    _qwen4_mtp_context(monkeypatch)
    config = _resolved(_config(targets=targets, ignore=ignore))
    with pytest.raises(ValueError, match=re.escape(
            "'mtp.layers.40.self_attn.qkv_proj' has 2 declarations")):
        config.get_quant_method(_layer(), "mtp.layers.40.self_attn.qkv_proj")


def test_qwen4_mtp_literal_runtime_ignore_still_serves_stock(monkeypatch):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    _qwen4_mtp_context(monkeypatch)
    config = _resolved(_config(ignore=("mtp.layers.40.self_attn.qkv_proj",)))
    assert type(config.get_quant_method(
        _layer(), "mtp.layers.40.self_attn.qkv_proj")).__name__ == "UnquantizedLinearMethod"


@pytest.mark.parametrize("build", ["real", "named"])
def test_a_routed_moe_layer_refuses_and_never_returns_none(monkeypatch, build):
    """vLLM hands an MoE layer ``UnquantizedFusedMoEMethod`` when a config
    returns ``None``, so ``None`` here would serve uninitialised or BF16 expert
    memory rather than say no.  Both the real class and a class merely NAMED
    ``RoutedExperts`` (a version rename, a subclass in another module) must
    refuse."""
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    if build == "real":
        from vllm.model_executor.layers.fused_moe import RoutedExperts
        layer = object.__new__(RoutedExperts)
    else:
        layer = object.__new__(type("RoutedExperts", (), {}))
    config = _resolved()
    with pytest.raises(ValueError) as excinfo:
        config.get_quant_method(layer, "model.layers.0.mlp.experts")
    message = str(excinfo.value)
    # The route exists now, so the remedy is the checkpoint's own vocabulary --
    # declare the stack or ignore it -- and never a fallback.
    assert "routed_moe" in message and "ignore" in message
    assert "flashinfer_b12x" not in message


@pytest.mark.parametrize("build", ["real", "named"])
def test_a_routed_moe_refusal_recommends_no_moe_backend_flag(monkeypatch, build):
    """Issue #31: the refusal recommended ``--moe-backend flashinfer_b12x``.

    The pinned build refuses that flag on every GLM-5.3-Flash config (all set
    ``swiglu_limit: 10.0``) and needs no flag at all (``auto`` resolves without
    one), so the recommendation misdirected an operator twice over.  A refusal
    does not need to recommend a flag, and which backend a build resolves is
    that build's answer to give -- so the message must name none.
    """
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    if build == "real":
        from vllm.model_executor.layers.fused_moe import RoutedExperts
        layer = object.__new__(RoutedExperts)
    else:
        layer = object.__new__(type("RoutedExperts", (), {}))
    config = _resolved()
    with pytest.raises(ValueError, match="routed-MoE") as excinfo:
        config.get_quant_method(layer, "model.layers.0.mlp.experts")
    message = str(excinfo.value)
    assert "--moe-backend" not in message
    assert "flashinfer_b12x" not in message


@pytest.mark.parametrize("build", ["real", "named"])
def test_a_routed_nvfp4_stack_dispatches_to_its_own_builder(monkeypatch, build):
    """tessera#492: FAMILY = BUILDER for an expert stack, read off
    ``scheme.MOE_BUILDERS`` the way a Linear's route is read off ``ROUTES``.

    Issue #6's clamp finding (``docs/measurements/nvfp4-moe-oracle-2026-09-02.md``:
    the pinned oracle refuses an explicit non-clamp backend under
    ``swiglu_limit`` and resolves ``auto`` to a clamp-capable one) is still
    recorded and still what the NVFP4 builder relies on -- it asks the
    runtime's ``select_nvfp4_moe_backend`` rather than naming a backend.  What
    moved is that the stack now REACHES that builder instead of being refused
    for having none.
    """
    from tessera.serving import nvfp4_moe_route

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    if build == "real":
        from vllm.model_executor.layers.fused_moe import RoutedExperts
        layer = object.__new__(RoutedExperts)
    else:
        layer = object.__new__(type("RoutedExperts", (), {}))
    scheme = _moe_scheme(hidden=256, inter=256, family=TESSERA_NVFP4,
                         grid="E2M1x2", body="WINDOW", plane="LUT", q256=896)
    config = _resolved(_config(scheme, targets=(MOE_TARGET,)))
    calls = []
    monkeypatch.setattr(nvfp4_moe_route, "build_tessera_nvfp4_moe_method",
                        lambda *a, **kw: calls.append((a, kw)) or object())
    assert config.get_quant_method(layer, MOE_TARGET) is not None
    (got_scheme, prefix, mode, built), kwargs = calls[0]
    assert (prefix, mode, built, kwargs) == (MOE_TARGET, "resident", layer, {})
    assert got_scheme["family"] == TESSERA_NVFP4
    root = Path(__file__).resolve().parent.parent
    receipt = root / "docs/measurements/nvfp4-moe-oracle-2026-09-02.md"
    assert receipt.is_file() and "swiglu_limit" in receipt.read_text()
    results = json.loads(
        (root / "experiments/results/nvfp4_moe_oracle_probe.json").read_text())
    assert results["cases"]["clamped_explicit_b12x"]["raised"] == "ValueError"
    assert "selected" in results["cases"]["clamped_auto"]


@pytest.mark.parametrize("build", ["real", "named"])
def test_a_routed_bf16_stack_dispatches_to_the_expert_builder(monkeypatch, build):
    """tessera#609: a compressed BF16 expert stack with no research block has a
    production builder now -- the expert route's, which serves it on the
    compact native window lane with the row scale folded into the decoded
    tile.  It reaches that builder from ``get_quant_method``; it is no longer
    refused for having none."""
    from tessera.serving import moe_route

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    if build == "real":
        from vllm.model_executor.layers.fused_moe import RoutedExperts
        layer = object.__new__(RoutedExperts)
    else:
        layer = object.__new__(type("RoutedExperts", (), {}))
    scheme = _moe_scheme(family=TESSERA_BF16, grid="BF16", body="WINDOW", plane="CHANNEL",
                         q256=1792)
    config = _resolved(_config(scheme, targets=(MOE_TARGET,)))
    calls = []
    monkeypatch.setattr(moe_route, "build_tessera_moe_method",
                        lambda *a, **kw: calls.append((a, kw)) or object())
    assert config.get_quant_method(layer, MOE_TARGET) is not None
    (got_scheme, prefix, mode, built), kwargs = calls[0]
    assert (prefix, mode, built, kwargs) == (MOE_TARGET, "resident", layer, {})
    assert got_scheme["family"] == TESSERA_BF16


@pytest.mark.parametrize("build", ["real", "named"])
def test_a_routed_stack_on_a_family_with_no_builder_is_refused_by_name(monkeypatch, build):
    """A routed stack whose family ``MOE_BUILDERS`` does not name is refused by
    name; the refusal names ``MOE_BUILDERS`` and the families that have one,
    and it arrives from ``get_quant_method`` before any builder module's vLLM
    imports.  Every shipped family has a builder since tessera#609, so the
    absent family is made here by taking BF16's entry out."""
    from tessera.serving import scheme as scheme_module

    monkeypatch.delitem(scheme_module.MOE_BUILDERS, TESSERA_BF16)
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    if build == "real":
        from vllm.model_executor.layers.fused_moe import RoutedExperts
        layer = object.__new__(RoutedExperts)
    else:
        layer = object.__new__(type("RoutedExperts", (), {}))
    scheme = _moe_scheme(family=TESSERA_BF16, grid="BF16", body="WINDOW", plane="CHANNEL",
                         q256=1792)
    config = _resolved(_config(scheme, targets=(MOE_TARGET,)))
    with pytest.raises(ValueError, match="no expert route") as excinfo:
        config.get_quant_method(layer, MOE_TARGET)
    message = str(excinfo.value)
    assert "MOE_BUILDERS" in message and "TESSERA_NVFP4" in message and "TESSERA_FP8" in message
    assert not re.search(r"docs/measurements/[\w.\-]+\.md", message), \
        "the by-name refusal no longer cites the NVFP4 oracle receipt: that family has a builder"


def test_a_world_size_above_one_reaches_its_route(monkeypatch):
    """The config gate is about the CUTTER and the BYTES, not about the degree.

    It used to refuse every ``tensor_parallel_size > 1`` with a message saying
    ``tessera.slicing.slice_unit`` was not in the build.  The slicer landed, the
    seam cuts (``tests/test_serving_sharding.py``), and the message went on
    being shipped -- narrower than the code and, by then, false.  What decides
    now is the axis, and the axis is not known here: it arrives at
    ``create_weights`` with the sizes vLLM asks for.

    An artifact that DOES declare its bytes cuttable therefore loads exactly as
    it did before tessera#328's gate existed.
    """
    import vllm.distributed as distributed

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    config = _resolved()
    monkeypatch.setattr(distributed, "get_tensor_model_parallel_world_size", lambda: 2)
    method = config.get_quant_method(_layer(), TARGET)
    assert type(method).__name__ == "TesseraNvfp4LinearMethod"


def test_an_artifact_that_declares_nothing_about_slicing_is_refused_above_one_rank(monkeypatch):
    """Fail closed: a checkpoint that does not say it can be cut does not get to.

    Every artifact written before 2026-09-05 carries ``tp_size: 1`` in its
    ``tessera_config.json`` and NOTHING in its ``quantization_config`` -- the
    constant was never on the path a loader reads, which is half of what made
    "declared so a loader cannot quietly use it at the wrong degree" untrue
    (tessera#328).  So the absence is answered as an absence, by name, and the
    remedy is a re-export: the wire does not move, only what the config says
    about it.
    """
    import vllm.distributed as distributed

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    config = _resolved(_config(slicing={}))
    monkeypatch.setattr(distributed, "get_tensor_model_parallel_world_size", lambda: 2)
    with pytest.raises(ValueError) as excinfo:
        config.get_quant_method(_layer(), TARGET)
    message = str(excinfo.value)
    assert "tp_agnostic" in message and "schema_minor" in message
    assert "tensor_parallel_size=2" in message and "re-export" in message
    # ... and the same checkpoint at one rank is not refused at all.
    monkeypatch.setattr(distributed, "get_tensor_model_parallel_world_size", lambda: 1)
    assert config.get_quant_method(_layer(), TARGET) is not None


def test_an_artifact_whose_bytes_cannot_be_cut_is_refused_by_name(monkeypatch):
    """A declaration of ``false`` is an answer, and it names the obstruction."""
    import vllm.distributed as distributed

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    config = _resolved(_config(slicing={"schema_minor": 3, "tp_agnostic": False}))
    monkeypatch.setattr(distributed, "get_tensor_model_parallel_world_size", lambda: 4)
    with pytest.raises(ValueError) as excinfo:
        config.get_quant_method(_layer(), TARGET)
    message = str(excinfo.value)
    assert "tp_agnostic=false" in message and "tensor_parallel_size=4" in message
    assert "INITIAL_STATE" in message


def test_an_artifact_that_records_only_its_minor_is_answered_from_the_minor(monkeypatch):
    """The declaration is derived, so the fact it derives from also answers.

    ``schema_minor`` is what ``tp_agnostic`` is a function of, so a config that
    carries the fact without the derived name resolves through the same one
    home (``slicing.tp_agnostic_at_minor``) rather than being refused for a
    spelling -- and a minor below the one that made a shard expressible is
    refused on the strength of its own bytes.
    """
    import vllm.distributed as distributed

    from tessera.slicing import SLICEABLE_SCHEMA_MINOR

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    monkeypatch.setattr(distributed, "get_tensor_model_parallel_world_size", lambda: 2)
    ok = _resolved(_config(slicing={"schema_minor": SLICEABLE_SCHEMA_MINOR}))
    assert ok.get_quant_method(_layer(), TARGET) is not None
    old = _resolved(_config(slicing={"schema_minor": SLICEABLE_SCHEMA_MINOR - 1}))
    with pytest.raises(ValueError, match="tp_agnostic=false"):
        old.get_quant_method(_layer(), TARGET)


def test_the_stale_tp_size_stamp_is_not_read_as_permission(monkeypatch):
    """``tp_size: 1`` is not an answer to "can these bytes be cut".

    It was written under a comment claiming the artifact was TP-*specific* and
    was inverted the next day; reading the constant as a declaration would turn
    a stale stamp into a permission.  A config carrying it and nothing else is
    an undeclared artifact.
    """
    import vllm.distributed as distributed

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    config = _resolved(_config(slicing={"tp_size": 1}))
    monkeypatch.setattr(distributed, "get_tensor_model_parallel_world_size", lambda: 2)
    with pytest.raises(ValueError, match="declares neither"):
        config.get_quant_method(_layer(), TARGET)


def test_a_build_with_no_unit_slicer_still_refuses_a_tp_group(monkeypatch):
    """The gate is keyed on the slicer's PRESENCE, not deleted.

    A Tessera without ``slicing.slice_unit`` must refuse rather than hand every
    rank the whole unit: that serves correct logits at N times the intended
    memory and looks merely disappointing.
    """
    import vllm.distributed as distributed

    from tessera.serving import sharding

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    config = _resolved()
    monkeypatch.setattr(distributed, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(sharding, "have_unit_slicer", lambda: False)
    with pytest.raises(ValueError, match="tensor_parallel_size=2"):
        config.get_quant_method(_layer(), TARGET)


def test_the_config_declares_its_resolved_mode_once(monkeypatch):
    """The residency is folded into vLLM's compile-cache key from
    ``get_quant_method`` -- after the config is current, before any hash --
    and exactly once per config."""
    from tessera.serving import config as config_module

    monkeypatch.setenv(TESSERA_MODE_ENV, "streamed")
    seen = []
    monkeypatch.setattr(config_module, "declare_compile_identity",
                        lambda **facts: seen.append(facts))
    config = _resolved()
    config.get_quant_method(_layer(), TARGET)
    expected = hashlib.sha256(f'{{"{TARGET}":"e2m1_group16_ue4m3_static"}}'.encode()).hexdigest()
    assert seen == [{"serve_mode": "streamed", "activation_contracts": expected}]
    config.get_quant_method(_layer(), TARGET)
    assert len(seen) == 1


# --- refusals at config parse ------------------------------------------------

def test_the_mode_is_declared_not_defaulted_and_there_is_no_enable_flag(monkeypatch):
    """The ported "unset flag refuses by name", rewritten for the new contract.

    Gridbook needed ``GRIDBOOK_TESSERA=1`` to reach the lane at all.  Here the
    checkpoint selects the plugin and the only refusal left is the residency,
    which the plugin will not choose for the operator.
    """
    assert not hasattr(lane, "TESSERA_FLAG")
    with pytest.raises(ValueError, match=TESSERA_MODE_ENV):
        _resolved()
    lane.reset_for_tests()
    monkeypatch.setenv(TESSERA_MODE_ENV, "residnet")       # a misspelling, not a mode
    with pytest.raises(ValueError, match=TESSERA_MODE_ENV):
        _resolved()


def test_from_config_refuses_another_runtimes_checkpoint(monkeypatch):
    from tessera.serving.config import TesseraConfig
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    with pytest.raises(ValueError, match="quant_method"):
        TesseraConfig.from_config(_config(quant_method="compressed-tensors"))
    with pytest.raises(ValueError, match="config_groups"):
        TesseraConfig.from_config({"quant_method": "tessera"})


def test_a_group_that_is_not_a_tessera_scheme_is_refused(monkeypatch):
    """Not skipped: a group this plugin cannot read is a checkpoint written for
    another runtime, and skipping it would serve that module BF16."""
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    foreign = {"cb": {"format": "nvfp4-pack-quantized", "targets": ["model.layers.1.mlp.up_proj"],
                      "scheme": {"num_bits": 4, "type": "float", "group_size": 16}}}
    with pytest.raises(ValueError, match="not a Tessera scheme"):
        _resolved(_config(extra_groups=foreign))


def test_a_malformed_scheme_is_refused_at_config_parse(monkeypatch):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    with pytest.raises(ValueError, match="stack to"):
        _resolved(_config(_scheme(rows=4096)))


def test_a_dense_scheme_on_an_expert_stack_is_refused_rather_than_mis_read(monkeypatch):
    """The structure is what selects the METHOD, so the two shapes cannot be
    served through each other: a dense scheme names one blob per module and the
    expert route reads one per expert per projection."""
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    layer = object.__new__(RoutedExperts)
    config = _resolved(_config(_fp8_scheme(), targets=(MOE_TARGET,)))
    with pytest.raises(ValueError, match="structure 'dense'"):
        config.get_quant_method(layer, MOE_TARGET)


def test_a_routed_moe_scheme_that_is_shaped_dense_is_refused_at_parse(monkeypatch):
    """A structure value is not a licence to keep the dense fields: the MoE
    shape declares an expert count and two groups, and a scheme carrying
    neither is refused at config parse, before a parameter exists."""
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    with pytest.raises(ValueError, match="experts must be an integer"):
        _resolved(_config(_scheme(structure="routed_moe")))


def test_a_target_may_not_be_both_declared_and_ignored(monkeypatch):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    with pytest.raises(ValueError, match="both declared and ignored"):
        _resolved(_config(ignore=(TARGET,)))


# --- FAMILY = ROUTE is a table, not an if-chain -----------------------------
# A third family (TESSERA_BF16: the same WINDOW body and CHANNEL plane, its
# 2^L alphabet snapped to bf16, decoded to a bf16 tile for the stock GEMM) must
# cost one route module plus one ROUTES entry plus contract rows.  These tests
# hold that boundary: they register a fake family at runtime and assert the
# dispatcher and the family list pick it up with no edit anywhere else.

def test_the_family_list_is_derived_from_the_route_table():
    from tessera.serving import scheme
    assert scheme.TESSERA_FAMILIES == tuple(scheme.ROUTES), \
        "a hand-written family tuple is a second place to remember"


def test_every_route_names_the_builder_that_serves_it():
    from importlib import import_module
    from tessera.serving import scheme
    for family, route in scheme.ROUTES.items():
        module_name, builder_name = route["builder"]
        assert callable(getattr(import_module(module_name), builder_name)), family


def test_every_route_declares_the_gemm_it_invokes():
    """The record a route writes and the census's expectation are ONE field.

    The census refused all 112 modules of the BF16 route on its first served
    run with ``symbol='torch.mm'``: it compared against the literal
    ``"torch._scaled_mm"``, correct for the two routes that existed when it was
    written and wrong for the first route that calls anything else.  A literal
    in the checker is a second place to remember, and the failure it produces
    reads like a broken route rather than a missing entry.  So the route table
    owns the symbol, the route module stamps that field, and the census reads
    the same one.
    """
    from importlib import import_module
    from tessera.serving import scheme
    for family, route in scheme.ROUTES.items():
        symbol = route.get("gemm_symbol")
        assert symbol, f"{family} does not declare the GEMM it invokes"
        module_name = route["builder"][0]
        module = import_module(module_name)
        assert module.GEMM_SYMBOL == symbol, (
            f"{module_name}.GEMM_SYMBOL is {module.GEMM_SYMBOL!r}, the route table says "
            f"{symbol!r}; the record and the expectation must not be able to drift")


def test_a_new_family_needs_only_a_routes_entry(monkeypatch):
    """Register a family at runtime; the dispatcher must find it."""
    import sys
    import types
    from tessera.serving import lane, scheme

    seen = {}

    def _build(scheme_dict, prefix, mode):
        seen.update(prefix=prefix, mode=mode, family=scheme_dict["family"])
        return "the-fake-method"

    fake = types.ModuleType("tessera_fake_route")
    fake.build_fake_method = _build
    monkeypatch.setitem(sys.modules, "tessera_fake_route", fake)
    monkeypatch.setitem(scheme.ROUTES, "TESSERA_FAKE", {
        "grids": ("E4M3",), "plane": "CHANNEL", "short": "FAKE",
        "tile": "a fake tile", "columns_multiple": 16,
        "activation_contract": "fake_contract",
        "builder": ("tessera_fake_route", "build_fake_method"),
    })
    got = lane.build_tessera_method({"family": "TESSERA_FAKE"}, "m", mode="resident")
    assert got == "the-fake-method"
    assert seen == {"prefix": "m", "mode": "resident", "family": "TESSERA_FAKE"}


def test_an_unknown_family_is_still_refused_by_name():
    import pytest
    from tessera.serving import lane
    with pytest.raises(ValueError, match="family must be one of"):
        lane.build_tessera_method({"family": "TESSERA_NOPE"}, "m", mode="resident")


# --------------------------------------------------------------------------
# A checkpoint's module names are not vLLM's module names.
#
# vLLM hands every quantization config the model's ``hf_to_vllm_mapper`` and
# expects the config to translate its own target lists
# (``model_loader/utils.py:277-279``; ``models/interfaces.py:1160`` for a
# ``SupportsQuant`` class).  The base method is a no-op
# (``base_config.py:229-241``), so inheriting it meant every target stayed in
# checkpoint space.  On ``Glm5NextForConditionalGeneration`` -- mapper
# ``{"model.language_model." -> "language_model.model.", "model.visual." ->
# "visual.", "lm_head." -> "language_model.lm_head."}`` -- not one target would
# have matched, and every Linear would have been refused at load.
#
# It never showed because every Tessera artifact served so far is Qwen3-0.6B,
# whose class declares no mapper at all.
# --------------------------------------------------------------------------

class _Mapper:
    """The one method of ``WeightsMapper`` this contract uses."""

    def __init__(self, prefixes, drop=()):
        self.prefixes = dict(prefixes)
        self.drop = set(drop)

    def apply_list(self, values):
        out = []
        for value in values:
            if value in self.drop:
                continue
            for old, new in self.prefixes.items():
                if value.startswith(old):
                    value = new + value[len(old):]
                    break
            out.append(value)
        return out


GLM = {"model.language_model.": "language_model.model.", "model.visual.": "visual."}


@pytest.mark.parametrize("defect", ["rename", "drop", "shard", "digest", "missing", "partial"])
def test_qwen4_requires_both_gdn_patches(monkeypatch, defect):
    from tessera.serving import config as plugin
    from vllm import config as runtime

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    target = FP8_TARGET if defect == "partial" else "model.language_model.layers.2.linear_attn.in_proj_qkvz"
    hf = types.SimpleNamespace(architectures=["Qwen4MoeForConditionalGeneration"])
    current = types.SimpleNamespace(model_config=types.SimpleNamespace(hf_config=hf))
    if defect != "rename":
        monkeypatch.setattr(runtime, "get_current_vllm_config_or_none", lambda: current)
    wire = target.removeprefix("model.language_model.") + ".wire_bytes"
    mapper = _Mapper(GLM)
    loader = types.SimpleNamespace(_map_name_with_shard=lambda name: (name, None))
    model = types.SimpleNamespace(Qwen4ExpModel=types.SimpleNamespace(hf_to_vllm_mapper=loader))
    gdn = object()
    monkeypatch.setattr(plugin.stock_interface, "import_modules", lambda names: ((model, gdn), ""))
    digest = "7638d3f7772e26f2b3e68e7b1d600cbe6bfcf473e39ba6b2989a594f0045826e"
    monkeypatch.setattr(plugin.stock_interface, "source_digest", lambda module: digest if module is gdn else None)

    def load():
        config = _resolved(_config(targets=(target,)))
        config.apply_vllm_mapper(mapper)
        assert mapper.apply_list([target])[0] in config.target_scheme

    load()
    if defect == "rename":
        mapper.drop.add(wire)
    elif defect == "drop":
        mapper.drop.add(target + ".wire_bytes")
    elif defect == "shard":
        loader._map_name_with_shard = lambda name: (name, 0)
    elif defect in ("digest", "partial"):
        digest = "0" * 64
    else:
        monkeypatch.setattr(plugin.stock_interface, "import_modules", lambda names: (None, "missing GDN"))
    image = plugin.construction_entry(["Qwen4MoeForConditionalGeneration"])["runtime"]["image"]
    with pytest.raises(ValueError, match="Qwen4.*" + re.escape(image)):
        load()
    if defect == "digest":
        hf.architectures = ["Qwen3NextForCausalLM"]
        load()


def test_targets_and_ignores_move_into_the_module_namespace(monkeypatch):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    declared = "model.language_model.layers.0.self_attn.qkv_proj"
    passed = "model.language_model.layers.1.mlp.experts"
    config = _resolved(_config(targets=(declared,), ignore=(passed, "lm_head")))

    config.apply_vllm_mapper(_Mapper(GLM))

    assert "language_model.model.layers.0.self_attn.qkv_proj" in config.target_scheme
    assert declared not in config.target_scheme, "the checkpoint name survived the mapping"
    assert "language_model.model.layers.1.mlp.experts" in config.ignore
    assert "lm_head" in config.ignore, "a bare module name is not a path and is left alone"


def test_the_mapped_target_is_the_one_that_dispatches(monkeypatch):
    """The point of the whole exercise."""
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    config = _resolved(_config(targets=("model.language_model.layers.0.mlp.gate_up_proj",)))
    config.apply_vllm_mapper(_Mapper(GLM))

    layer = _layer()
    assert config.get_quant_method(
        layer, "language_model.model.layers.0.mlp.gate_up_proj") is not None
    with pytest.raises(ValueError, match="declares no wire"):
        config.get_quant_method(layer, "model.language_model.layers.0.mlp.gate_up_proj")


def test_a_regex_target_is_left_alone(monkeypatch):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    config = _resolved(_config(targets=("re:.*gate_up_proj$",)))
    config.apply_vllm_mapper(_Mapper(GLM))
    assert "re:.*gate_up_proj$" in config.target_scheme


def test_a_dropped_target_refuses_rather_than_vanishing(monkeypatch):
    """compressed-tensors drops it silently; a dead wire is worse than a stop."""
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    gone = "model.language_model.layers.0.mlp.gate_up_proj"
    config = _resolved(_config(targets=(gone,)))
    with pytest.raises(ValueError, match="drops"):
        config.apply_vllm_mapper(_Mapper(GLM, drop=(gone,)))


def test_two_checkpoint_modules_cannot_share_one_vllm_module(monkeypatch):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    config = _resolved(_config(targets=("a.x.proj", "b.x.proj")))
    with pytest.raises(ValueError, match="both map to the module"):
        config.apply_vllm_mapper(_Mapper({"a.": "c.", "b.": "c."}))


def test_an_overlap_created_by_the_mapping_is_still_refused(monkeypatch):
    """The declared/ignored check has to run again on the mapped names."""
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    config = _resolved(_config(targets=("a.x.proj",), ignore=("b.x.proj",)))
    with pytest.raises(ValueError, match="both declared and ignored"):
        config.apply_vllm_mapper(_Mapper({"a.": "c.", "b.": "c."}))


def test_a_model_with_no_mapper_is_untouched(monkeypatch):
    """Qwen3-0.6B: vLLM never calls the hook, and nothing may change if it does."""
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    config = _resolved(_config(targets=(TARGET,), ignore=("model.embed_tokens",)))
    before = dict(config.target_scheme), tuple(config.ignore)
    config.apply_vllm_mapper(_Mapper({}))
    assert (config.target_scheme, config.ignore) == before


# --------------------------------------------------------------------------
# The rung a checkpoint declares has to be one the decoder reads.
#
# It did not used to be checked at all.  The first allocated Tessera artifact
# served seven rungs the contract's published set did not name, and nothing
# refused -- fine in the event, because every one of them decodes, but a rung
# the reader could not take would have produced a wrong tensor instead of a
# stop.  The range is derived from the decoder (each rate encoded and taken
# through this load path), not from what anyone had exported.
# --------------------------------------------------------------------------



@pytest.mark.parametrize("rung", [256, 2048])
def test_the_boundaries_of_the_published_range_are_inside_it(monkeypatch, rung):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    validate_tessera_scheme(_fp8_scheme(q256=rung), "m.edge")


@pytest.mark.parametrize("rung", [255, 2049])
def test_a_rung_outside_the_published_range_refuses_by_number(monkeypatch, rung):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    with pytest.raises(ValueError, match=f"q256={rung} is outside"):
        validate_tessera_scheme(_fp8_scheme(q256=rung), "m.past")




@pytest.mark.parametrize("helper", [_scheme, _fp8_scheme, _bf16_scheme])
def test_the_body_is_checked_against_the_route_not_the_vocabulary(monkeypatch, helper):
    """A wire declaring the OTHER family's body is refused by name at scheme time.

    Grid, plane and span are each checked against the route that will serve
    the wire; the body was checked only against the global vocabulary, so a
    TCQ-route wire declared ``WINDOW`` (or the reverse) passed here and was
    refused later, in someone else's process, as a bare body mismatch.
    """
    from tessera.serving.scheme import ROUTES
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    scheme = helper()
    route = ROUTES[scheme["family"]]
    other = next(b for b in ("TCQ", "WINDOW") if b != route["body"])
    with pytest.raises(ValueError, match=f"serves {route['body']} bodies"):
        validate_tessera_scheme(helper(body=other), "m.otherbody")


@pytest.mark.parametrize("factory,operator,layer", [
    (_fp8_scheme, "e4m3_per_row_unfloored_t2", "linear"),
    (_scheme, "e2m1_group16_ue4m3_dynamic_t2", "linear"),
    (_moe_scheme, "e4m3_per_row_unfloored_t2", "routed"),
    (partial(_moe_scheme, hidden=256, inter=256, family=TESSERA_NVFP4, grid="E2M1x2",
             plane="LUT", q256=896), "e2m1_group16_ue4m3_dynamic_t2", "routed"),
])
def test_versioned_activation_dispatch(monkeypatch, factory, operator, layer):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    import vllm.config as runtime
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.linear import LinearBase

    scheme = factory(activation_contract=operator)
    if layer == "routed" and scheme["family"] == TESSERA_FP8:
        scheme["native_library"] = "tessera_regdirect_routed"
    config = _config(scheme)
    with pytest.raises(ValueError, match=operator):
        _resolved(config)
    config["quant_method"] = "tessera_activation_v1"
    parsed = _resolved(config)
    assert parsed.target_scheme[TARGET]["activation_contract"] == operator
    current = types.SimpleNamespace(additional_config={})
    monkeypatch.setattr(runtime, "get_current_vllm_config_or_none", lambda: current)
    parsed._declare_once()
    digest = current.additional_config["tessera"]["activation_contracts"]
    assert re.fullmatch("[0-9a-f]{64}", digest)
    current.additional_config = {}
    _resolved(_config(factory()))._declare_once()
    assert digest != current.additional_config["tessera"]["activation_contracts"]
    module = LinearBase() if layer == "linear" else RoutedExperts()
    if layer == "linear" or parsed.target_scheme[TARGET]["family"] == TESSERA_NVFP4:
        if layer == "routed":
            from window_nvfp4_serving_support import install_moe_protocol
            install_moe_protocol(monkeypatch)
            module.moe_config = types.SimpleNamespace(
                is_act_and_mul=True, moe_parallel_config=types.SimpleNamespace(tp_size=1, tp_rank=0))
        method = parsed.get_quant_method(module, TARGET)
        assert callable(method.apply)
    else:
        from tessera.serving import backend

        module.moe_config = types.SimpleNamespace(device=torch.device("cpu"))
        monkeypatch.setattr(backend, "probed_platform_token", lambda *args, **kwargs: "sm_86")
        with pytest.raises(ValueError, match=operator + ".*sm_121"):
            parsed.get_quant_method(module, TARGET)


def test_stack_activation_cannot_change_between_gemms():
    scheme = _moe_scheme(activation_contract="e4m3_per_row_unfloored_t2")
    scheme["groups"]["w2"]["activation_contract"] = "fp8_per_token_dynamic"
    with pytest.raises(ValueError, match="activation_contract.*fp8_per_token_dynamic"):
        validate_tessera_scheme(scheme, TARGET)


def test_mapped_dense_builder_keeps_the_checkpoint_owner(monkeypatch):
    from tessera.serving import config as config_module

    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    source = "model.language_model.layers.0.mlp.down_proj"
    config = _resolved(_config(_fp8_scheme(), targets=(source,)))
    config.apply_vllm_mapper(_Mapper(GLM))
    monkeypatch.setattr(config_module, "build_tessera_method", lambda scheme, *_: scheme)
    mapped = "language_model.model.layers.0.mlp.down_proj"
    assert config.get_quant_method(_layer(), mapped)["source_target"] == source


def test_head_alias_comes_from_the_body_weight_mapper(monkeypatch):
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    monkeypatch.setattr(lane, "build_tessera_method", lambda scheme, *_: types.SimpleNamespace(scheme=scheme))
    target = "language_model.lm_head"
    scheme = _fp8_scheme(rows=HEAD_ROWS, roles=[[HEAD, HEAD_ROWS]])
    config = _resolved(_config(scheme, targets=(target,)))
    config.apply_vllm_mapper(_Mapper({"lm_head.": "language_model.lm_head."}))
    config.apply_vllm_mapper(_Mapper({}))
    assert config.get_quant_method(_vocab_head(), target).scheme["bare_head_alias"]
