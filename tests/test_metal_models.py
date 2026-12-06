"""The Apple Silicon load plan and its strict coverage check (tessera#2567).

Pure standard library, so the torch lane and the ``.bytes`` lane both run it.  The manifests and
weight maps are built the way the exporters write them (``tessera_serving_manifest.json``:
``modules`` keyed by container name; a dense module has no ``structure``), for an LFM2.5-shaped
and a Qwen4-shaped model, and ``translate`` / ``ple`` replay the two name rules ``mlx-lm``'s
``sanitize`` owns.  Counts are derived from the builders, never restated.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import re
import subprocess
import sys
import textwrap

import pytest

from child_env import child_env
from tessera.checkpoint_files import wire_input_scale_key
from tessera.errors import GrammarError
from tessera.metal_models import DenseSwap, LoadPlan, RoutedSwap, VocabSwap, check_coverage, plan_load

# ---------------------------------------------------------------------------
# an LFM2.5-shaped checkpoint: one file, fused qkv and w13 containers, 32 experts, a tied vocabulary
# ---------------------------------------------------------------------------

ATTENTION, DENSE_LAYERS, LAYERS, EXPERTS = (2, 6, 10, 14, 18, 21), (0, 1), 24, 32
PROJECTION = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
ONE_FILE = "model.safetensors"


class Checkpoint:
    """A manifest, a weight map and the sizes the builders put in them."""

    def __init__(self):
        self.modules, self.weight_map, self.rows, self.scales = {}, {}, {}, set()
        self.manifest = {"source": "synthetic", "modules": self.modules}

    def role(self, tensor, role, rows, offset=0, **extra):
        return {"tensor": tensor, "role": role, "rows": rows, "row_offset": offset, "q256": 1024, **extra}

    def dense(self, name, roles, shard=ONE_FILE, scale=True, **module):
        self.modules[name] = {"family": "TESSERA_BF16", "q256": 1024, "roles": roles, **module}
        self.weight_map[name + ".wire_bytes"] = shard
        for role in roles:
            self.rows[(name + ".wire_bytes", role["role"])] = role["rows"]
        if scale:
            self.scales.add(name + ".trellis_input_global_scale")

    def plain(self, key, shard=ONE_FILE):
        self.weight_map[key] = shard

    def routed(self, name, experts, q256=1024):
        roles = [{"tensor": f"{name}.{e}.{w}.weight", "source_tensor": f"{name}.{e}.{w}.weight", "role": role, "expert": e,
                  "wire": f"{name}.{e}.{w}.wire", "rows": 8, "q256": q256}
                 for e in range(experts) for role, w in PROJECTION.items()]
        self.modules[name] = {"structure": "routed_moe", "family": "TESSERA_BF16", "experts": experts,
                              "expert_ids": list(range(experts)), "q256": 1024,
                              "expert_classes": [{"start": 0, "end": experts, "q256": {"w13": [q256, q256], "w2": [q256]}}],
                              "roles": roles}
        for role in roles:
            self.weight_map[role["wire"]] = ONE_FILE
            self.scales.add(role["wire"].removesuffix(".wire") + ".input_global_scale")

    def tied_vocab(self, name="model.embed_tokens"):
        self.modules[name] = {"structure": "tied_vocab", "family": "TESSERA_NVFP4",
                              "roles": [{"tensor": name + ".weight", "role": "embed_tokens", "rows": 64, "q256": 1024}]}
        self.weight_map[name + ".wire_bytes"] = ONE_FILE
        self.scales.add(name + ".trellis_input_global_scale")


def lfm(*, scales=False, vocab=False, per_role_q256=False):
    ck = Checkpoint()
    for i in range(LAYERS):
        layer = f"model.layers.{i}"
        ck.plain(f"{layer}.operator_norm.weight")
        ck.plain(f"{layer}.ffn_norm.weight")
        if i in ATTENTION:
            ck.dense(f"{layer}.self_attn.qkv_proj", [ck.role(f"{layer}.self_attn.{p}_proj.weight", f"{p}_proj", rows)
                                                      for p, rows in (("q", 16), ("k", 4), ("v", 4))])
            ck.dense(f"{layer}.self_attn.out_proj", [ck.role(f"{layer}.self_attn.out_proj.weight", "out_proj", 16)])
            ck.plain(f"{layer}.self_attn.q_layernorm.weight")
        else:
            ck.plain(f"{layer}.conv.in_proj.weight")
        if i in DENSE_LAYERS:
            ck.dense(f"{layer}.feed_forward.w13", [ck.role(f"{layer}.feed_forward.{w}.weight", w, 48) for w in ("w1", "w3")])
            ck.dense(f"{layer}.feed_forward.w2", [ck.role(f"{layer}.feed_forward.w2.weight", "w2", 16)])
        else:
            ck.routed(f"{layer}.feed_forward.experts", EXPERTS, q256=[1024, 896, 1024] if per_role_q256 else 1024)
            ck.plain(f"{layer}.feed_forward.gate.weight")
            ck.plain(f"{layer}.feed_forward.expert_bias")
    ck.plain("model.embedding_norm.weight")
    if vocab:
        ck.tied_vocab()
    else:
        ck.plain("model.embed_tokens.weight")
    if scales:
        for key in ck.scales:
            ck.plain(key)
    return ck


def lfm_translate(key):
    """``sanitize``'s dense rename: ``w1/w3/w2`` -> ``gate_proj/up_proj/down_proj``."""
    return re.sub(r"(\.feed_forward\.)w([123])\.weight$", lambda m: m[1] + {"1": "gate_proj", "3": "up_proj", "2": "down_proj"}[m[2]] + ".weight", key)


def no_ple(key):
    return None


def _wires(ck):
    return {k for k in ck.weight_map if k.endswith((".wire", ".wire_bytes"))}


def _plan(ck, translate=lfm_translate, ple=no_ple):
    return plan_load(ck.manifest, ck.weight_map, translate, ple)


@pytest.mark.parametrize("scales", [False, True], ids=["bf16", "nvfp4-scales"])
@pytest.mark.parametrize("vocab", [False, True], ids=["bf16-vocab", "tied-vocab"])
def test_an_lfm_checkpoint_plans_every_wire_and_passes_the_rest_through(scales, vocab):
    ck = lfm(scales=scales, vocab=vocab)
    plan = _plan(ck)
    assert len(plan.dense) == len(ATTENTION) * 4 + len(DENSE_LAYERS) * 3
    assert len(plan.routed) == LAYERS - len(DENSE_LAYERS)
    assert all(len(r.experts) == EXPERTS for r in plan.routed)
    assert plan.vocab == (VocabSwap("model.embed_tokens", "model.embed_tokens.wire_bytes") if vocab else None)
    assert set(plan.ignored_scales) == {wire_input_scale_key(w) for w in _wires(ck)} & set(ck.weight_map)
    assert plan.ignored_scales == (tuple(sorted(ck.scales)) if scales else ()) and list(plan.ignored_scales) == sorted(plan.ignored_scales)
    assert set(plan.passthrough) == set(ck.weight_map) - _wires(ck) - set(plan.ignored_scales)
    assert set(plan.passthrough.values()) == {ONE_FILE} == set(plan.files) and plan.ple_shards == () and plan.dropped == ()
    assert ("model.embed_tokens.weight" in plan.passthrough) == (not vocab)


def test_a_fused_container_makes_one_swap_per_source_tensor():
    plan = _plan(lfm())
    swaps = {s.mlx_path: s for s in plan.dense}
    qkv = "model.layers.2.self_attn.qkv_proj.wire_bytes"
    assert [swaps[f"model.layers.2.self_attn.{p}_proj"].members for p in "qkv"] == [((qkv, f"{p}_proj", 0),) for p in "qkv"]
    assert swaps["model.layers.2.self_attn.out_proj"].members == (("model.layers.2.self_attn.out_proj.wire_bytes", "out_proj", 0),)
    assert swaps["model.layers.0.feed_forward.gate_proj"].members == (("model.layers.0.feed_forward.w13.wire_bytes", "w1", 0),)
    assert swaps["model.layers.0.feed_forward.up_proj"].members == (("model.layers.0.feed_forward.w13.wire_bytes", "w3", 0),)
    assert swaps["model.layers.1.feed_forward.down_proj"].members == (("model.layers.1.feed_forward.w2.wire_bytes", "w2", 0),)
    assert [s.mlx_path for s in plan.dense] == sorted(swaps)


def test_a_routed_module_lists_each_experts_wires_under_the_models_switch_mlp():
    plan = _plan(lfm())
    swap = next(r for r in plan.routed if r.mlx_path == "model.layers.7.feed_forward.switch_mlp")
    prefix = "model.layers.7.feed_forward.experts"
    assert swap.experts[5] == {"gate_proj": f"{prefix}.5.w1.wire", "up_proj": f"{prefix}.5.w3.wire", "down_proj": f"{prefix}.5.w2.wire"}
    assert [r.mlx_path for r in plan.routed] == sorted(r.mlx_path for r in plan.routed)


def test_a_routed_module_maps_permuted_storage_experts_to_logical_expert_indices():
    ck = lfm()
    prefix = "model.layers.7.feed_forward.experts"
    roles = ck.modules[prefix]["roles"]
    # Swap storage wire indices between logical expert 0 and logical expert 3.
    for role in roles:
        if role["expert"] == 0:
            role["wire"] = role["wire"].replace(".0.", ".3.")
        elif role["expert"] == 3:
            role["wire"] = role["wire"].replace(".3.", ".0.")
    plan = _plan(ck)
    swap = next(r for r in plan.routed if r.mlx_path == "model.layers.7.feed_forward.switch_mlp")
    assert swap.experts[0] == {"gate_proj": f"{prefix}.3.w1.wire", "up_proj": f"{prefix}.3.w3.wire", "down_proj": f"{prefix}.3.w2.wire"}
    assert swap.experts[3] == {"gate_proj": f"{prefix}.0.w1.wire", "up_proj": f"{prefix}.0.w3.wire", "down_proj": f"{prefix}.0.w2.wire"}


def test_the_plan_does_not_read_q256_or_the_family_name():
    base = _plan(lfm(scales=True, vocab=True))
    ck = lfm(scales=True, vocab=True, per_role_q256=True)
    for module in ck.modules.values():
        module["family"] = "TESSERA_E2M1_K2"
    assert _plan(ck) == base
    for module in ck.modules.values():
        module["family"] = "NOT_A_FAMILY"
    assert _plan(ck) == base


def test_a_dense_module_may_name_its_structure_or_leave_it_out():
    ck = lfm()
    ck.modules["model.layers.0.feed_forward.w2"]["structure"] = "dense"
    assert _plan(ck) == _plan(lfm())


# ---------------------------------------------------------------------------
# a Qwen4-shaped checkpoint: rejoined in_proj_qkv, 128 n-gram shards over mixed files, dropped heads
# ---------------------------------------------------------------------------

Q = "model.language_model.layers"
NGRAM = f"{Q}.1.ple.ple_embedding.ngram_embedding"
NGRAM_SHARDS, PER_FILE = 128, 12
QKV_ROWS = (2048, 2048, 4096)


def qwen_translate(key):
    if key.startswith(("visual.", "mtp.")) or ".visual." in key:
        return None
    return key.replace("model.language_model.", "language_model.model.", 1)


def qwen_ple(key):
    match = re.search(r"\.ngram_embedding\.shard_(\d+)\.weight$", key)
    return int(match[1]) if match else None


def qwen(*, qkv_order=(0, 1, 2)):
    ck = Checkpoint()
    attn = f"{Q}.0.linear_attn"
    offsets = [sum(QKV_ROWS[:i]) for i in range(3)]
    ck.dense(f"{attn}.in_proj_qkvz",
             [ck.role(f"{attn}.in_proj_qkv.weight", f"in_proj_qkv.{i}", QKV_ROWS[i], offsets[i]) for i in qkv_order]
             + [ck.role(f"{attn}.in_proj_z.weight", "in_proj_z", 4096)])
    ck.dense(f"{attn}.in_proj_ba", [ck.role(f"{attn}.in_proj_{x}.weight", f"in_proj_{x}", 32) for x in "ba"])
    ck.dense(f"{Q}.1.ple.kv_proj", [ck.role(f"{Q}.1.ple.{x}_proj.weight", f"{x}_proj", 128) for x in ("key", "value")])
    ck.routed(f"{Q}.0.mlp.experts", 4)
    ck.plain(f"{Q}.0.mlp.gate.weight")
    ck.plain(f"{Q}.0.input_layernorm.weight")
    for name in ("ngram_offsets", "ngram_primes", "ngram_mods"):
        ck.plain(f"{NGRAM.rsplit('.', 1)[0]}.{name}", "model-00033.safetensors")
    for i in range(NGRAM_SHARDS):
        ck.plain(f"{NGRAM}.shard_{i}.weight", f"model-{i // PER_FILE + 1:05d}.safetensors")
    ck.plain(f"{Q}.2.input_layernorm.weight", "model-00011.safetensors")
    for i in range(7):
        ck.plain(f"visual.blocks.{i}.attn.weight", "model-00011.safetensors" if i < 3 else "model-00012.safetensors")
    for i in range(3):
        ck.plain(f"visual.merger.{i}.weight", "model-00040.safetensors")
        ck.plain(f"mtp.layers.{i}.weight", "model-00041.safetensors")
    ck.plain("mtp.fc.weight", "model-00033.safetensors")
    return ck


def test_a_qwen_checkpoint_rejoins_a_split_source_tensor_in_row_order():
    for order in ((0, 1, 2), (2, 0, 1)):
        plan = _plan(qwen(qkv_order=order), qwen_translate, qwen_ple)
        swaps = {s.mlx_path: s for s in plan.dense}
        container = f"{Q}.0.linear_attn.in_proj_qkvz.wire_bytes"
        joined = swaps["language_model.model.layers.0.linear_attn.in_proj_qkv"]
        assert joined.members == tuple((container, f"in_proj_qkv.{i}", sum(QKV_ROWS[:i])) for i in range(3))
        assert swaps["language_model.model.layers.0.linear_attn.in_proj_z"].members == ((container, "in_proj_z", 0),)
        assert {"language_model.model.layers.0.linear_attn.in_proj_b", "language_model.model.layers.0.linear_attn.in_proj_a",
                "language_model.model.layers.1.ple.key_proj", "language_model.model.layers.1.ple.value_proj"} <= set(swaps)
        assert [r.mlx_path for r in plan.routed] == ["language_model.model.layers.0.mlp.switch_mlp"]


def test_the_ngram_shards_are_planned_in_order_and_dropped_heads_are_never_opened():
    ck = qwen()
    plan = _plan(ck, qwen_translate, qwen_ple)
    assert plan.ple_shards == tuple((f"{NGRAM}.shard_{i}.weight", f"model-{i // PER_FILE + 1:05d}.safetensors") for i in range(NGRAM_SHARDS))
    assert set(plan.dropped) == {k for k in ck.weight_map if qwen_translate(k) is None}
    only_dropped = {f for f in ck.weight_map.values()} - {ck.weight_map[k] for k in ck.weight_map if qwen_translate(k) is not None}
    assert only_dropped == {"model-00012.safetensors", "model-00040.safetensors", "model-00041.safetensors"}
    assert not only_dropped & set(plan.files)
    assert set(plan.files) == {ck.weight_map[k] for k in ck.weight_map if qwen_translate(k) is not None}
    assert "model-00011.safetensors" in plan.files and "model-00033.safetensors" in plan.files


def test_the_integer_ngram_constants_stay_in_passthrough_for_sanitize_to_check():
    plan = _plan(qwen(), qwen_translate, qwen_ple)
    constants = {f"{NGRAM.rsplit('.', 1)[0]}.{name}" for name in ("ngram_offsets", "ngram_primes", "ngram_mods")}
    assert constants <= set(plan.passthrough) and {plan.passthrough[k] for k in constants} == {"model-00033.safetensors"}
    assert not any(qwen_ple(k) is not None for k in plan.passthrough)


# ---------------------------------------------------------------------------
# refusals, by name
# ---------------------------------------------------------------------------


def _refused(match, mutate, build=lfm, translate=lfm_translate, ple=no_ple, **kw):
    ck = build(**kw)
    mutate(ck)
    with pytest.raises(GrammarError, match=match):
        plan_load(ck.manifest, ck.weight_map, translate, ple)


def test_a_declared_wire_that_is_not_in_the_weight_map_is_refused():
    _refused("model.layers.2.self_attn.qkv_proj.wire_bytes' is not in the weight map",
             lambda ck: ck.weight_map.pop("model.layers.2.self_attn.qkv_proj.wire_bytes"))
    _refused("experts.9.w3.wire' is not in the weight map",
             lambda ck: ck.weight_map.pop("model.layers.5.feed_forward.experts.9.w3.wire"))
    _refused("model.embed_tokens.wire_bytes' is not in the weight map",
             lambda ck: ck.weight_map.pop("model.embed_tokens.wire_bytes"), vocab=True)


@pytest.mark.parametrize("key", ["model.layers.3.feed_forward.experts.40.w1.wire", "model.layers.3.self_attn.qkv_proj.wire_bytes"])
def test_a_wire_tensor_the_manifest_does_not_declare_is_refused(key):
    _refused(f"{re.escape(key)}: a wire tensor the manifest does not declare", lambda ck: ck.plain(key))


@pytest.mark.parametrize("key", ["visual.q.wire_bytes", "mtp.layers.0.w1.wire"])
def test_an_undeclared_wire_under_a_dropped_prefix_is_refused_not_dropped(key):
    _refused(f"{re.escape(key)}: a wire tensor the manifest does not declare",
             lambda ck: ck.plain(key), build=qwen, translate=qwen_translate, ple=qwen_ple)


def test_a_wire_key_claimed_twice_or_not_a_wire_key_is_refused():
    def share(ck):
        roles = ck.modules["model.layers.4.feed_forward.experts"]["roles"]
        roles[3]["wire"] = roles[0]["wire"]

    _refused("is also claimed by model.layers.4.feed_forward.experts", share)
    _refused("is not a wire key", lambda ck: ck.modules["model.layers.4.feed_forward.experts"]["roles"][0].update(wire="x.weight"))


def test_two_swaps_of_one_module_are_refused():
    def collide(key):
        return "model.layers.2.self_attn.q_proj.weight" if key.endswith("layers.2.self_attn.k_proj.weight") else lfm_translate(key)

    _refused("two swaps replace one module: .'model.layers.2.self_attn.q_proj'.", lambda ck: None, translate=collide)


def test_two_roles_at_one_row_offset_of_a_source_tensor_are_refused():
    def overlap(ck):
        ck.modules["model.layers.0.feed_forward.w13"]["roles"][1]["tensor"] = "model.layers.0.feed_forward.w1.weight"

    _refused("feed_forward.w1.weight: two roles start at the same row offset", overlap)


def test_non_contiguous_dense_tiling_and_nonzero_padding_rows_are_refused():
    def bad_start(ck):
        ck.modules["model.layers.2.self_attn.out_proj"]["roles"][0]["row_offset"] = 16

    def gap(ck):
        ck.modules[f"{Q}.0.linear_attn.in_proj_qkvz"]["roles"][1]["row_offset"] = QKV_ROWS[0] + 1

    def partial_overlap(ck):
        ck.modules[f"{Q}.0.linear_attn.in_proj_qkvz"]["roles"][1]["row_offset"] = QKV_ROWS[0] - 1

    def padded(ck):
        ck.modules["model.layers.2.self_attn.out_proj"]["roles"][0]["padding_rows"] = 16

    _refused("do not tile contiguously from 0", bad_start)
    _refused("do not tile contiguously from 0", gap, build=qwen, translate=qwen_translate, ple=qwen_ple)
    _refused("do not tile contiguously from 0", partial_overlap, build=qwen, translate=qwen_translate, ple=qwen_ple)
    _refused("unsupported padding_rows 16", padded)


def test_a_routed_module_missing_its_router_in_weight_map_is_refused():
    _refused("router key 'model.layers.3.feed_forward.gate.weight' is not in the weight map",
             lambda ck: ck.weight_map.pop("model.layers.3.feed_forward.gate.weight"))


def test_non_local_shard_filenames_in_weight_map_are_refused():
    for shard in ("../evil.safetensors", "sub/evil.safetensors"):
        ck = lfm()
        ck.weight_map["model.embedding_norm.weight"] = shard
        with pytest.raises(ValueError, match="shard must be a local filename"):
            _plan(ck)


def test_a_tensor_the_model_cannot_name_is_refused():
    _refused("w1.weight' translates to None", lambda ck: None, translate=lambda k: None if k.endswith(".w1.weight") else lfm_translate(k))
    _refused("q_proj.weight' translates to 'x', not a key ending in '.weight'", lambda ck: None,
             translate=lambda k: "x" if k.endswith("2.self_attn.q_proj.weight") else lfm_translate(k))
    _refused("gate.weight' translates to None", lambda ck: None, translate=lambda k: None if k.endswith(".gate.weight") else lfm_translate(k))


def test_an_unknown_structure_is_refused():
    _refused("model.layers.0.feed_forward.w2: unknown structure 'expert_parallel'",
             lambda ck: ck.modules["model.layers.0.feed_forward.w2"].update(structure="expert_parallel"))


def _drop_expert_5(roles):
    roles[:] = [r for r in roles if r["expert"] != 5]


@pytest.mark.parametrize("mutate, match", [
    (lambda roles: roles.pop(7), "expert 2 holds .'down_proj', 'gate_proj'."),
    (_drop_expert_5, "experts .* are not 0..31"),
    (lambda roles: roles[0].update(expert=99), "experts .* are not 0..31"),
    (lambda roles: roles[4].update(role="gate_proj"), "expert 1 declares gate_proj twice"),
    (lambda roles: roles[0].update(role="router"), "role 'router': expected an integer expert"),
    (lambda roles: roles[0].update(expert="0"), "expert '0', role 'gate_proj': expected an integer expert"),
    (lambda roles: roles[0].pop("wire"), "has no 'wire'"),
], ids=["missing-up", "gap", "past-the-end", "duplicate-role", "unknown-role", "string-expert", "no-wire"])
def test_an_expert_set_that_is_not_gate_up_down_for_each_of_0_to_e_is_refused(mutate, match):
    _refused(match, lambda ck: mutate(ck.modules["model.layers.3.feed_forward.experts"]["roles"]))


def test_a_routed_module_off_the_experts_name_or_a_second_vocabulary_is_refused():
    _refused("is named <parent>.experts", lambda ck: ck.modules.update({"model.layers.3.feed_forward.moe": ck.modules.pop("model.layers.3.feed_forward.experts")}))

    def second(ck):
        ck.modules["model.embed_tokens_2"] = copy.deepcopy(ck.modules["model.embed_tokens"])
        ck.weight_map["model.embed_tokens_2.wire_bytes"] = ONE_FILE

    _refused("expected one tied vocabulary of one role", second, vocab=True)
    _refused("expected one tied vocabulary of one role",
             lambda ck: ck.modules["model.embed_tokens"]["roles"].append(ck.modules["model.embed_tokens"]["roles"][0]), vocab=True)


@pytest.mark.parametrize("break_it, match", [
    (lambda ck: ck.manifest.pop("modules"), "manifest: manifest entry has no 'modules'"),
    (lambda ck: ck.manifest.update(modules=[]), "manifest: 'modules' must be a mapping"),
    (lambda ck: ck.modules["model.layers.2.self_attn.out_proj"]["roles"][0].pop("tensor"), "out_proj: manifest entry has no 'tensor'"),
    (lambda ck: ck.modules["model.layers.2.self_attn.out_proj"]["roles"][0].pop("row_offset"), "out_proj: manifest entry has no 'row_offset'"),
    (lambda ck: ck.modules["model.layers.2.self_attn.out_proj"]["roles"][0].pop("rows"), "out_proj: manifest entry has no 'rows'"),
    (lambda ck: ck.modules["model.layers.2.self_attn.out_proj"].update(roles=[]), "declares at least one role"),
], ids=["modules", "modules-list", "tensor", "row_offset", "rows", "no-roles"])
def test_a_manifest_that_lacks_a_field_is_refused_by_name(break_it, match):
    _refused(match, break_it)


def test_ngram_shards_with_a_gap_or_a_repeat_are_refused():
    def gap(ck):
        for key in [k for k in ck.weight_map if k.endswith("shard_77.weight")]:
            ck.weight_map.pop(key)

    _refused(r"n-gram shards .* are not 0\.\.126", gap, build=qwen, translate=qwen_translate, ple=qwen_ple)
    _refused("shard_4.weight: n-gram shard index 3 is already held by .*shard_3.weight",
             lambda ck: None, build=qwen, translate=qwen_translate, ple=lambda k: 3 if k.endswith("shard_4.weight") else qwen_ple(k))
    _refused("n-gram shard index -1 is not a non-negative integer", lambda ck: None, build=qwen, translate=qwen_translate,
             ple=lambda k: -1 if k.endswith("shard_4.weight") else qwen_ple(k))


# ---------------------------------------------------------------------------
# strict coverage
# ---------------------------------------------------------------------------


def _model_of(ck, plan, translate):
    """Shapes a swapped model would hold: every passthrough tensor, under the name ``sanitize`` gives it."""
    sanitized = {translate(k): (len(k) % 7 + 1, 4) for k in plan.passthrough if translate(k) is not None}
    return dict(sanitized), sanitized


def _fit(ck, plan):
    return {s.mlx_path: sum(ck.rows[(c, r)] for c, r, _ in s.members) for s in plan.dense}


def test_a_swapped_model_the_checkpoint_exactly_covers_is_accepted():
    ck = lfm(scales=True, vocab=True)
    plan = _plan(ck)
    model, sanitized = _model_of(ck, plan, lfm_translate)
    rows = _fit(ck, plan)
    assert len(rows) == len(plan.dense)
    check_coverage(plan, model, sanitized, lambda swap: rows[swap.mlx_path], rows)


def test_a_qwen_swap_whose_joined_rows_are_the_linears_is_accepted_and_one_short_is_refused():
    ck = qwen()
    plan = _plan(ck, qwen_translate, qwen_ple)
    model, sanitized = _model_of(ck, plan, qwen_translate)
    rows = _fit(ck, plan)
    assert rows["language_model.model.layers.0.linear_attn.in_proj_qkv"] == sum(QKV_ROWS) == 8192
    check_coverage(plan, model, sanitized, lambda swap: rows[swap.mlx_path], rows)
    short = {**rows, "language_model.model.layers.0.linear_attn.in_proj_qkv": 8191}
    with pytest.raises(GrammarError, match="in_proj_qkv: planes have 8192 rows, the linear has 8191"):
        check_coverage(plan, model, sanitized, lambda swap: rows[swap.mlx_path], short)


def _coverage(ck, mutate, translate=lfm_translate):
    plan = _plan(ck, translate)
    model, sanitized = _model_of(ck, plan, translate)
    planes = _fit(ck, plan)
    linears = dict(planes)
    mutate(model, sanitized, linears)
    check_coverage(plan, model, sanitized, lambda swap: planes[swap.mlx_path], linears)


@pytest.mark.parametrize("mutate, match", [
    (lambda m, s, r: m.update({"model.layers.9.new.weight": (2, 2)}),
     r"the checkpoint does not supply 1 \(model.layers.9.new.weight\) parameters"),
    (lambda m, s, r: s.update({"model.layers.9.stray.weight": (2, 2)}),
     r"the model has no parameter for 1 \(model.layers.9.stray.weight\) checkpoint tensors"),
    (lambda m, s, r: m.__setitem__("model.embedding_norm.weight", (9, 9)),
     r"model.embedding_norm.weight: model \(9, 9\) != checkpoint"),
    (lambda m, s, r: r.__setitem__("model.layers.2.self_attn.k_proj", r["model.layers.2.self_attn.k_proj"] + 1),
     "model.layers.2.self_attn.k_proj: planes have 4 rows, the linear has 5"),
    (lambda m, s, r: r.pop("model.layers.2.self_attn.v_proj"),
     "model.layers.2.self_attn.v_proj: the model has no linear to swap"),
])
def test_coverage_names_each_missing_extra_misshapen_or_misrowed_entry(mutate, match):
    with pytest.raises(GrammarError, match=match):
        _coverage(lfm(), mutate)


def test_coverage_reports_every_problem_at_once_and_truncates_a_long_list():
    def break_many(model, sanitized, rows):
        for i in range(20):
            model[f"model.extra.{i:02d}.weight"] = (1, 1)
        sanitized["model.stray.weight"] = (1, 1)

    with pytest.raises(GrammarError) as err:
        _coverage(lfm(), break_many)
    text = str(err.value)
    assert "the checkpoint does not supply 20 (model.extra.00.weight, " in text and "model.extra.07.weight, ...)" in text
    assert "model.extra.08.weight" not in text and "model.stray.weight" in text and text.count("; ") == 1


# ---------------------------------------------------------------------------
# the lane
# ---------------------------------------------------------------------------

CHILD = textwrap.dedent("""
    import importlib.abc, json, sys

    BLOCKED = ("mlx", "mlx_lm", "triton", "vllm", "torch", "numpy", "safetensors")

    class Block(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in BLOCKED:
                raise ImportError("blocked: " + name)

    sys.meta_path.insert(0, Block())
    from tessera import metal_models

    manifest = {"modules": {"m.q": {"roles": [{"tensor": "m.q.weight", "role": "q", "row_offset": 0, "rows": 4}]}}}
    plan = metal_models.plan_load(manifest, {"m.q.wire_bytes": "f", "m.q.trellis_input_global_scale": "f", "n": "g"},
                                  lambda k: k, lambda k: None)
    print(json.dumps([[s.mlx_path for s in plan.dense], plan.ignored_scales, plan.files,
                      sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)]))
""")


def test_the_plan_runs_without_mlx_triton_vllm_torch_or_numpy():
    done = subprocess.run([sys.executable, "-c", CHILD], env=child_env(), capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [["m.q"], ["m.q.trellis_input_global_scale"], ["f", "g"], []]


def test_the_plan_types_are_the_ones_the_loader_builds():
    plan = _plan(lfm(vocab=True))
    assert isinstance(plan, LoadPlan) and all(isinstance(s, DenseSwap) for s in plan.dense)
    assert all(isinstance(s, RoutedSwap) for s in plan.routed) and isinstance(plan.vocab, VocabSwap)
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.dense[0].mlx_path = "x"
