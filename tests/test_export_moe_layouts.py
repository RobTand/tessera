"""What the exporter is allowed to call a dense Linear.

Four failures live here, and every one of them is silent at plan time and
expensive later:

1. **The body was not found at all.**  ``quantizable`` filtered on
   ``name.startswith("model.layers.")``.  A multimodal checkpoint roots its
   decoder under a sub-model -- GLM-5.3-Flash is
   ``model.language_model.layers.N.`` -- so the filter matched NOTHING, and an
   export of it would have reported success having quantized zero Linears.
2. **A routed expert planned as a dense Linear.**  Unpacked per-expert weights
   (``...mlp.experts.7.gate_proj.weight``, 864 per projection on this model)
   are 2-D, so nothing distinguished them from an ordinary Linear.  They would
   have been encoded -- hours of GPU -- into a checkpoint whose
   ``config_groups`` name modules vLLM never builds, which the plugin refuses
   at LOAD.  The refusal has to arrive before the encode, not after it.
3. **The ignore list named modules vLLM never builds.**  ``ignore`` is tested by
   EXACT membership against the prefix vLLM constructs a module at, so a name
   that is one character off is not a near miss -- it is a load-time refusal
   (or, for the MoE module, a refusal that no ignore entry can lift).  Two ways
   to get it wrong live here: naming a routed expert's 2592 leaves instead of
   the one FusedMoE prefix, and naming an unmerged ``gate_proj``/``up_proj``
   pair instead of the ``gate_up_proj`` vLLM merges them into.
4. **A conv1d called an expert stack.**  ``len(shape) >= 3`` was the whole
   test for "packed expert stack", and GLM-5.3-Flash's attention carries
   ``k_conv1d.weight [8192, 1, 4]``.  That put ``...self_attn`` -- the parent
   of every attention Linear in the layer -- into the checkpoint's ``ignore``
   list.

The unpacked tests are shaped exactly like the real checkpoint.  The packed
3-D tests are synthetic in their CONFIGS -- they fix when an orientation is
decidable and when it must be refused, which needs dimension triples no one
checkpoint carries -- but the layout itself is not hypothetical: Qwen3.8-Flash-Next
on this box carries ``...mlp.experts.gate_up_proj [512, 1280, 2560]`` and
``...down_proj [512, 2560, 640]`` with no ``.weight`` suffix, and
``experiments/moe_plan_baseline.py`` classifies it as a real row beside
GLM-5.3-Flash-4layer's unpacked one.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

import box_artifacts

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from export_serving_support import _declare_fixture_geometry

export = importlib.import_module("tessera.export_serving")

HIDDEN, MOE_INTER, EXPERTS = 256, 128, 4
#: The dims that make GLM-5.3-Flash's packed orientation UNDECIDABLE, scaled
#: down: ``hidden == 2 * moe_intermediate``, so ``gate_up_proj`` is square.
AMBIGUOUS_HIDDEN, AMBIGUOUS_INTER = 256, 128


def _config(hidden=HIDDEN, inter=MOE_INTER):
    return {"architectures": ["Glm5NextForConditionalGeneration"],
            "text_config": {"hidden_size": hidden, "moe_intermediate_size": inter,
                            "num_hidden_layers": 2, "n_routed_experts": EXPERTS}}


def _write(tmp_path: Path, tensors: dict, config=None) -> Path:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    safetensors_torch.save_file({k: v.contiguous() for k, v in tensors.items()},
                                str(src / "model.safetensors"), metadata={"format": "pt"})
    (src / "config.json").write_text(json.dumps(config or _config()))
    return src


def _unpacked_checkpoint():
    """Every tensor kind the real 4-layer GLM checkpoint has, in miniature."""
    t = {}
    P = "model.language_model.layers"
    # layer 0: a DENSE mlp, plus attention
    t[f"{P}.0.mlp.gate_proj.weight"] = torch.zeros(3 * HIDDEN, HIDDEN)
    t[f"{P}.0.mlp.up_proj.weight"] = torch.zeros(3 * HIDDEN, HIDDEN)
    t[f"{P}.0.mlp.down_proj.weight"] = torch.zeros(HIDDEN, 3 * HIDDEN)
    t[f"{P}.0.self_attn.o_proj.weight"] = torch.zeros(HIDDEN, HIDDEN)
    # ...and the conv1d that rank alone would call an expert stack
    t[f"{P}.0.self_attn.k_conv1d.weight"] = torch.zeros(2 * HIDDEN, 1, 4)
    # layer 1: a ROUTED MoE, with shared experts and a router beside it
    for e in range(EXPERTS):
        t[f"{P}.1.mlp.experts.{e}.gate_proj.weight"] = torch.zeros(MOE_INTER, HIDDEN)
        t[f"{P}.1.mlp.experts.{e}.up_proj.weight"] = torch.zeros(MOE_INTER, HIDDEN)
        t[f"{P}.1.mlp.experts.{e}.down_proj.weight"] = torch.zeros(HIDDEN, MOE_INTER)
    t[f"{P}.1.mlp.shared_experts.gate_proj.weight"] = torch.zeros(MOE_INTER, HIDDEN)
    t[f"{P}.1.mlp.shared_experts.up_proj.weight"] = torch.zeros(MOE_INTER, HIDDEN)
    t[f"{P}.1.mlp.shared_experts.down_proj.weight"] = torch.zeros(HIDDEN, MOE_INTER)
    t[f"{P}.1.mlp.gate.weight"] = torch.zeros(EXPERTS, HIDDEN)
    # the vision tower, which is not under ``layers.N.`` at all
    t["model.visual.blocks.0.mlp.gate_proj.weight"] = torch.zeros(HIDDEN, HIDDEN)
    t["model.visual.merger.proj.weight"] = torch.zeros(HIDDEN, HIDDEN)
    # and the two tensors that are never body Linears
    t["lm_head.weight"] = torch.zeros(HIDDEN, HIDDEN)
    t["model.embed_tokens.weight"] = torch.zeros(HIDDEN, HIDDEN)
    return t


def _lfm_checkpoint():
    """The routed names in LiquidAI/LFM2.5-8B-A1B, in miniature."""
    generator = torch.Generator().manual_seed(19)

    def normal(*shape):
        return torch.randn(*shape, generator=generator) * 0.02

    stack = "model.layers.2.feed_forward.experts"
    tensors = {
        "model.layers.0.feed_forward.w1.weight": normal(2 * HIDDEN, HIDDEN),
        "model.layers.0.feed_forward.w3.weight": normal(2 * HIDDEN, HIDDEN),
        "model.layers.0.feed_forward.w2.weight": normal(HIDDEN, 2 * HIDDEN),
        "model.layers.2.feed_forward.gate.weight": normal(EXPERTS, HIDDEN),
        "model.layers.2.feed_forward.expert_bias": torch.zeros(EXPERTS),
        "lm_head.weight": normal(HIDDEN, HIDDEN),
        "model.embed_tokens.weight": normal(HIDDEN, HIDDEN),
    }
    for expert in range(EXPERTS):
        tensors[f"{stack}.{expert}.w1.weight"] = normal(MOE_INTER, HIDDEN)
        tensors[f"{stack}.{expert}.w3.weight"] = normal(MOE_INTER, HIDDEN)
        tensors[f"{stack}.{expert}.w2.weight"] = normal(HIDDEN, MOE_INTER)
    config = {
        "architectures": ["Lfm2MoeForCausalLM"],
        "hidden_size": HIDDEN,
        "intermediate_size": 2 * HIDDEN,
        "moe_intermediate_size": MOE_INTER,
        "num_hidden_layers": 3,
        "num_dense_layers": 2,
        "num_experts": EXPERTS,
        "num_experts_per_tok": 2,
        "use_expert_bias": True,
    }
    return tensors, config


def test_the_body_is_found_under_a_sub_model(tmp_path):
    """``model.language_model.layers.N.`` is a body; the old filter found none."""
    src = _write(tmp_path, _unpacked_checkpoint())
    _shards, shapes, packed, routed = export.quantizable(src)

    assert shapes, ("no dense Linear found under model.language_model.layers.*; the body prefix "
                    "test is back to startswith('model.layers.')")
    assert len(routed) == EXPERTS * 3, f"expected {EXPERTS * 3} routed expert leaves, got {len(routed)}"
    assert packed == {}, f"nothing here is a packed expert stack, but got {sorted(packed)}"


def test_a_routed_expert_is_never_a_dense_linear(tmp_path):
    """The split, at the leaf that separates routed from shared."""
    src = _write(tmp_path, _unpacked_checkpoint())
    _shards, shapes, _packed, routed = export.quantizable(src)

    routed_names = set(routed)
    assert all(".mlp.experts." in n for n in routed_names), sorted(routed_names)[:3]
    assert not any(".mlp.experts." in n for n in shapes), (
        "a routed expert reached the dense plan: "
        f"{[n for n in shapes if '.mlp.experts.' in n][:3]}")

    # ...and the shared experts beside them ARE dense Linears.  The ``\\d+``
    # segment in ROUTED_EXPERT_2D is the only thing separating the two.
    shared = [n for n in shapes if "shared_experts" in n]
    assert len(shared) == 3, f"the shared experts must stay quantizable as dense Linears: {shared}"


def test_lfm_expert_spellings_form_one_canonical_runtime_stack(tmp_path, monkeypatch):
    """LFM names the same runtime shards ``w1``/``w3``/``w2`` on disk.

    The exporter must preserve those checkpoint spellings for vLLM's
    per-parameter mapping while declaring the canonical gate/up/down roles the
    Tessera container and routed-MoE scheme read.
    """
    tensors, config = _lfm_checkpoint()
    src = _write(tmp_path, tensors, config)
    _shards, shapes, packed, routed = export.quantizable(src)
    stack = "model.layers.2.feed_forward.experts"

    assert packed == {}
    assert len(routed) == EXPERTS * 3, sorted(routed)
    assert not [name for name in shapes if name.startswith(f"{stack}.")], (
        "LFM experts reached the dense Linear plan")
    stacks = export.expert_stacks(routed)
    assert sorted(stacks) == [stack]
    assert sorted(stacks[stack][0]) == sorted(export.EXPERT_PROJECTIONS)
    assert stacks[stack][0]["gate_proj"][0].endswith(".0.w1.weight")
    assert stacks[stack][0]["up_proj"][0].endswith(".0.w3.weight")
    assert stacks[stack][0]["down_proj"][0].endswith(".0.w2.weight")

    monkeypatch.delenv("TESSERA_FUSED_E4M3_MMA", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: pytest.fail("export probed the GPU"))
    planned = export.plan_expert_stack(
        stack, stacks[stack], export.grid_for("E4M3"), 1024, config=config
    )
    assert planned["native_library"] == "e4m3mma"
    for token in ("ampere", "sm_"):
        with pytest.raises(ValueError, match="platform token"):
            export.plan_expert_stack(stack, stacks[stack], export.grid_for("E4M3"), 1024,
                                     config=config, target_platform=token)
    monkeypatch.setenv("TESSERA_FUSED_E4M3_MMA", "e4m3")
    with pytest.raises(SystemExit, match="sm_89.*sm_86"):
        export.plan_expert_stack(stack, stacks[stack], export.grid_for("E4M3"), 1024,
                                 config=config, target_platform="sm_86")
    by_role = {unit["projection"]: unit for unit in planned["units"]
               if unit["expert"] == 0}
    assert by_role["gate_proj"]["wire"].endswith(".0.w1.wire")
    assert by_role["up_proj"]["wire"].endswith(".0.w3.wire")
    assert by_role["down_proj"]["wire"].endswith(".0.w2.wire")
    assert export.MOE_ROUTER.match("model.layers.2.feed_forward.gate.weight")


def test_a_conv1d_is_not_a_packed_expert_stack(tmp_path):
    """Rank 3 is not the test; the name is.

    Getting this wrong does not just skip a tensor: the module of
    ``...self_attn.k_conv1d.weight`` minus its leaf is ``...self_attn``, and
    that lands in the exported checkpoint's ``ignore``, covering every
    attention Linear in the layer.
    """
    src = _write(tmp_path, _unpacked_checkpoint())
    _shards, _shapes, packed, _routed = export.quantizable(src)

    assert packed == {}, (
        f"a conv1d was classified as a packed expert stack: {sorted(packed)}; its ignore entry "
        "would be the whole self_attn module")


def test_the_layer_index_survives_the_sub_model(tmp_path):
    """``name.split('.')[2]`` read 'layers' as an int on these names."""
    P = "model.language_model.layers"
    assert export.body_layer(f"{P}.0.mlp.gate_proj.weight") == 0
    assert export.body_layer(f"{P}.13.self_attn.o_proj.weight") == 13
    assert export.body_layer("model.layers.7.mlp.up_proj.weight") == 7, "a plain body still parses"


def test_planning_a_routed_expert_is_refused_before_any_encode(tmp_path, monkeypatch, capsys):
    """The refusal has to be reachable from the plan, not from the encode."""
    src = _write(tmp_path, _unpacked_checkpoint())
    out = tmp_path / "out"
    plan = tmp_path / "plan.json"
    routed = f"model.language_model.layers.1.mlp.experts.0.gate_proj.weight"
    plan.write_text(json.dumps({routed: {"grid": "E4M3", "q256": 1024}}))
    monkeypatch.setattr("sys.argv", ["export", str(src), str(out), "--grid", "E4M3",
                                     "--q256", "1024", "--plan-json", str(plan)])

    with pytest.raises(SystemExit) as caught:
        export.main()

    message = str(caught.value)
    assert "ROUTED expert" in message, message
    assert "FusedMoE" in message, f"the refusal must say WHY vLLM cannot serve it: {message}"
    assert not out.exists() or not list(out.glob("*.safetensors")), (
        "the refusal fired only after writing weights")


# --------------------------------------------------------------------------
# The packed 3-D layout.  The orientation edge cases below are synthetic so
# both axis orders and the square ambiguity can be exercised; the real
# transformers-5 Qwen source farther down pins the on-disk spelling and
# population separately.
# --------------------------------------------------------------------------

def test_packed_orientation_is_read_off_the_config_both_ways():
    config = _config(hidden=128, inter=48)                 # 2*48 = 96 != 128
    name = "model.language_model.layers.1.mlp.experts.gate_up_proj.weight"
    assert export.packed_expert_orientation(name, (EXPERTS, 96, 128), config) == "out_first"
    assert export.packed_expert_orientation(name, (EXPERTS, 128, 96), config) == "in_first"

    down = "model.language_model.layers.1.mlp.experts.down_proj.weight"
    assert export.packed_expert_orientation(down, (EXPERTS, 128, 48), config) == "out_first"
    assert export.packed_expert_orientation(down, (EXPERTS, 48, 128), config) == "in_first"


def test_packed_orientation_refuses_when_the_dims_cannot_decide():
    """The real case, not a contrived one.

    GLM-5.3-Flash has ``hidden_size == 2 * moe_intermediate_size``, so a
    packed ``gate_up_proj`` would be square and NO comparison of dims orients
    it.  A default axis order here transposes every expert in silence.
    """
    config = _config(hidden=AMBIGUOUS_HIDDEN, inter=AMBIGUOUS_INTER)
    name = "model.language_model.layers.1.mlp.experts.gate_up_proj.weight"
    with pytest.raises(SystemExit) as caught:
        export.packed_expert_orientation(name, (EXPERTS, AMBIGUOUS_HIDDEN, AMBIGUOUS_HIDDEN), config)
    assert "both axis orders fit" in str(caught.value), str(caught.value)


def test_packed_orientation_refuses_a_stack_that_fits_neither_way():
    config = _config(hidden=128, inter=48)
    name = "model.language_model.layers.1.mlp.experts.gate_up_proj.weight"
    with pytest.raises(SystemExit) as caught:
        export.packed_expert_orientation(name, (EXPERTS, 77, 55), config)
    assert "neither axis order fits" in str(caught.value), str(caught.value)


#: These distinct dimensions satisfy native rows and columns.
DECIDABLE_HIDDEN, DECIDABLE_INTER = 128, 256

#: The two closed conventions, as the shapes each one's ``gate_up_proj`` and
#: ``down_proj`` must have, and the orientation both of them state.
_LAYOUT_SHAPES = {
    "out_first_chunked": ("out_first", lambda h, i: {"gate_up_proj": (EXPERTS, 2 * i, h),
                                                     "down_proj": (EXPERTS, h, i)}),
    "in_first_interleaved": ("in_first", lambda h, i: {"gate_up_proj": (EXPERTS, h, 2 * i),
                                                       "down_proj": (EXPERTS, i, h)}),
}


def _packed_sources(shapes: dict):
    """``packed_expert_stacks`` over one stack's physical projections."""
    stack = "model.language_model.layers.1.mlp.experts"
    named = {f"{stack}.{projection}.weight": shape for projection, shape in shapes.items()}
    return stack, export.packed_expert_stacks(named)[stack]


@pytest.mark.parametrize("source_layout", sorted(_LAYOUT_SHAPES))
def test_the_declared_layout_and_the_inferred_orientation_are_one_predicate(source_layout):
    """The plan's shape table IS ``packed_expert_orientation``, not a second opinion.

    #136 asks whether the exporter answers "which axis is the output" twice:
    once by inference from the config dims, once by the plan's declaration.
    It does not.  ``plan_packed_expert_stack`` accepts EXACTLY the shape
    triple the declared convention implies from ``hidden_size`` and
    ``moe_intermediate_size``, and ``packed_expert_orientation`` returns
    "out_first" on precisely ``a == out and b == in`` -- the same comparison
    over the same two numbers, for both physical projections and both
    conventions.  So a decidable contradiction is already refused, by the
    shape check, before any encode; the inference cannot disagree with the
    declaration because it is the same question asked in the same terms.

    This is the check rather than a call from the plan into the inference:
    such a call would add no refusal (the case it would catch is refused
    already) and, on the ambiguous shapes below, would refuse the one case an
    explicit declaration exists for.  A guard that can only fire where
    something else already refused, and misfires where it does not, is not a
    gate.
    """
    hidden, inter = DECIDABLE_HIDDEN, DECIDABLE_INTER
    config = _config(hidden=hidden, inter=inter)
    orientation, declared_shapes = _LAYOUT_SHAPES[source_layout]
    other_layout = next(name for name in _LAYOUT_SHAPES if name != source_layout)
    other_orientation, contradicting_shapes = _LAYOUT_SHAPES[other_layout]

    # The inference reads the declared convention's shapes as its orientation,
    # and the other convention's as the opposite one. Both are decidable here.
    stack, sources = _packed_sources(declared_shapes(hidden, inter))
    for projection, (name, shape) in sources.items():
        assert export.packed_expert_orientation(name, shape, config) == orientation
    _stack, contradicting = _packed_sources(contradicting_shapes(hidden, inter))
    for projection, (name, shape) in contradicting.items():
        assert export.packed_expert_orientation(name, shape, config) == other_orientation

    # The plan accepts the first and refuses the second, naming the declared
    # convention and the shape it implies -- the refusal the inference would
    # have produced, in the planner's own words.
    planned = export.plan_packed_expert_stack(
        stack, sources, export.grid_for("E4M3"), 1024,
        source_layout=source_layout, config=config)
    assert planned["source_layout"] == source_layout
    assert len(planned["units"]) == EXPERTS * 3

    with pytest.raises(SystemExit) as caught:
        export.plan_packed_expert_stack(
            stack, contradicting, export.grid_for("E4M3"), 1024,
            source_layout=source_layout, config=config)
    message = str(caught.value)
    assert f"source_layout={source_layout!r}" in message, message
    assert "from config.json" in message, message


@pytest.mark.parametrize("source_layout", sorted(_LAYOUT_SHAPES))
def test_an_explicit_layout_survives_an_ambiguous_shape(source_layout):
    """Where the dims cannot decide, the declaration must -- and does.

    ``hidden == 2 * moe_intermediate`` is GLM-5.3-Flash's own geometry, and it
    makes ``gate_up_proj`` square: the two conventions' shape triples coincide
    and the inference refuses (``both axis orders fit``).  The plan does not,
    because the plan is not inferring.  This is the case that makes calling
    the inference from the plan path wrong rather than redundant.
    """
    hidden, inter = AMBIGUOUS_HIDDEN, AMBIGUOUS_INTER
    config = _config(hidden=hidden, inter=inter)
    _orientation, declared_shapes = _LAYOUT_SHAPES[source_layout]
    stack, sources = _packed_sources(declared_shapes(hidden, inter))
    assert sources["gate_up_proj"][1] == (EXPERTS, hidden, hidden), sources["gate_up_proj"]

    with pytest.raises(SystemExit) as caught:
        export.packed_expert_orientation(*sources["gate_up_proj"], config)
    assert "both axis orders fit" in str(caught.value), str(caught.value)

    planned = export.plan_packed_expert_stack(
        stack, sources, export.grid_for("E4M3"), 1024,
        source_layout=source_layout, config=config)
    assert planned["source_layout"] == source_layout
    assert len(planned["units"]) == EXPERTS * 3


def test_a_packed_stack_is_recognised_by_name(tmp_path):
    """SYNTHETIC packed source: the split must route it to ``expert_shapes``."""
    t = _unpacked_checkpoint()
    for e in range(EXPERTS):                       # drop the unpacked leaves
        for proj in ("gate_proj", "up_proj", "down_proj"):
            t.pop(f"model.language_model.layers.1.mlp.experts.{e}.{proj}.weight")
    t["model.language_model.layers.1.mlp.experts.gate_up_proj.weight"] = torch.zeros(
        EXPERTS, 2 * MOE_INTER, HIDDEN)
    t["model.language_model.layers.1.mlp.experts.down_proj.weight"] = torch.zeros(
        EXPERTS, HIDDEN, MOE_INTER)
    src = _write(tmp_path, t)

    _shards, shapes, packed, routed = export.quantizable(src)
    assert sorted(packed) == [
        "model.language_model.layers.1.mlp.experts.down_proj.weight",
        "model.language_model.layers.1.mlp.experts.gate_up_proj.weight"], sorted(packed)
    assert routed == {}, sorted(routed)
    assert not any(".mlp.experts." in n for n in shapes), sorted(shapes)


@pytest.mark.parametrize(
    "source_layout,suffix",
    [("out_first_chunked", ".weight"), ("in_first_interleaved", "")],
)
def test_explicit_packed_layouts_slice_to_canonical_expert_matrices(
        source_layout, suffix):
    """Both packed conventions become the same gate/up/down matrices.

    The tensor dimensions alone are deliberately ambiguous here
    (``hidden == 2 * intermediate``).  The plan's explicit convention—not a
    dimension heuristic—must decide the axis order and gate/up split.
    """
    stack = "model.language_model.layers.1.mlp.experts"
    gate = torch.arange(EXPERTS * MOE_INTER * HIDDEN, dtype=torch.float32).reshape(
        EXPERTS, MOE_INTER, HIDDEN)
    up = gate + gate.numel()
    down = (torch.arange(EXPERTS * HIDDEN * MOE_INTER, dtype=torch.float32)
            .reshape(EXPERTS, HIDDEN, MOE_INTER) + 2 * gate.numel())
    if source_layout == "out_first_chunked":
        gate_up_source = torch.cat((gate, up), dim=1)
        down_source = down
    else:
        gate_up_source = torch.empty(EXPERTS, HIDDEN, 2 * MOE_INTER)
        gate_up_source[:, :, 0::2] = gate.transpose(1, 2)
        gate_up_source[:, :, 1::2] = up.transpose(1, 2)
        down_source = down.transpose(1, 2).contiguous()
    sources = {
        f"{stack}.gate_up_proj{suffix}": gate_up_source,
        f"{stack}.down_proj{suffix}": down_source,
    }
    packed = export.packed_expert_stacks(
        {name: tuple(tensor.shape) for name, tensor in sources.items()})
    planned = export.plan_packed_expert_stack(
        stack, packed[stack], export.grid_for("E4M3"), 1024,
        source_layout=source_layout, config=_config())

    expected = {"gate_proj": gate, "up_proj": up, "down_proj": down}
    assert planned["source_layout"] == source_layout
    assert len(planned["units"]) == EXPERTS * 3
    for unit in planned["units"]:
        actual = export.packed_expert_weight(sources[unit["source_tensor"]], unit)
        assert torch.equal(actual, expected[unit["projection"]][unit["expert"]])
        assert unit["tensor"] == f"{stack}.{unit['expert']}.{unit['projection']}.weight"
        assert unit["wire"] == f"{stack}.{unit['expert']}.{unit['projection']}.wire"
        assert unit["source_layout"] == source_layout
        assert unit["source_slice"]["expert"] == unit["expert"]


# --------------------------------------------------------------------------
# ``ignore`` must name the modules vLLM BUILDS.
#
# The plugin's test is ``prefix in self.ignore`` -- exact membership against
# the string vLLM passes to ``get_quant_method``.  Both names below were read
# off the pinned build ``prismaquant/glm53-mia-sm121:487ecf187``:
#
#   models/glm5next/nvidia/model.py:239   FusedMoEFactory(prefix=f"{prefix}.experts")
#   models/glm5next/nvidia/model.py:124   Glm5NextMLP -> prefix=f"{prefix}.gate_up_proj"
#   models/glm5next/nvidia/model.py:216   shared_experts = Glm5NextMLP(prefix=f"{prefix}.shared_experts")
#   layers/fused_moe/layer.py:221         layer_name = prefix
#   layers/fused_moe/routed_experts.py:122,:201
#                                         quant_config.get_quant_method(self, self.layer_name)
# --------------------------------------------------------------------------

def test_a_shared_expert_fuses_its_gate_and_up_like_any_other_mlp():
    """``mlp.shared_experts`` is an MLP, and vLLM merges ITS gate/up too.

    The rule used to be scoped to ``.mlp.``, so these two leaves were declared
    as themselves -- two modules vLLM never builds -- while
    ``...shared_experts.gate_up_proj``, the one it does build, went undeclared
    and the plugin refused the load.
    """
    P = "model.language_model.layers.1.mlp"
    got = export.fused_module(f"{P}.shared_experts.gate_proj.weight")
    assert got is not None, "the shared expert's gate/up are not being fused"
    assert got[0] == f"{P}.shared_experts.gate_up_proj", got[0]
    assert got[1] == (f"{P}.shared_experts.gate_proj.weight",
                      f"{P}.shared_experts.up_proj.weight"), got[1]

    # ...and the ordinary dense case is unchanged.
    dense = export.fused_module("model.layers.0.mlp.up_proj.weight")
    assert dense[0] == "model.layers.0.mlp.gate_up_proj", dense[0]
    assert export.fused_module("model.layers.0.self_attn.k_proj.weight")[0] == \
        "model.layers.0.self_attn.qkv_proj"


def test_a_routed_expert_leaf_is_never_fused_as_a_dense_pair():
    """Their gate/up merge into ``w13`` INSIDE the FusedMoE, not into a Linear.

    Widening the fused rule off ``.mlp.`` would otherwise invent
    ``...mlp.experts.7.gate_up_proj``.
    """
    routed = "model.language_model.layers.1.mlp.experts.7.gate_proj.weight"
    assert export.fused_module(routed) is None, export.fused_module(routed)


@pytest.mark.parametrize("role", ["w1", "w3"])
def test_lfm_dense_gate_up_names_the_constructed_w13(role):
    prefix = "model.layers.0.feed_forward"
    name = f"{prefix}.{role}.weight"
    assert export.fused_module(name) == (
        f"{prefix}.w13", (f"{prefix}.w1.weight", f"{prefix}.w3.weight"))
    assert export.ignored_modules(name, (64, 128)) == (f"{prefix}.w13",)
    routed = f"model.layers.2.feed_forward.experts.7.{role}.weight"
    assert export.fused_module(routed) is None
    assert export.ignored_modules(routed, (64, 128)) == (
        "model.layers.2.feed_forward.experts",)


@pytest.mark.parametrize("leaf", ["gate_proj", "up_proj", "down_proj"])
def test_the_routed_ignore_entry_is_the_fused_moe_prefix(leaf):
    """One entry per LAYER at ``...mlp.experts``, not one per checkpoint leaf."""
    name = f"model.language_model.layers.2.mlp.experts.13.{leaf}.weight"
    match = export.ROUTED_EXPERT_2D.match(name)
    assert match is not None, name
    assert match.group("moe") + ".experts" == "model.language_model.layers.2.mlp.experts"


#: These two go all the way through a real encode, which is a GPU job.  They
#: had no guard, so a host-safe run (``CUDA_VISIBLE_DEVICES=""``) reported them
#: RED for absent hardware -- a false red says nothing about the code and hides
#: a real one in the same colour.  Same spelling as test_merge_guard.py.
cuda = pytest.mark.skipif(not torch.cuda.is_available(),
                          reason="the encoder is a GPU job")


@cuda
def test_the_exported_ignore_names_what_vllm_builds(tmp_path, monkeypatch):
    """End to end: run the exporter and read the ignore list it writes."""
    src = _write(tmp_path, _unpacked_checkpoint())
    out = tmp_path / "out"
    # --passthrough-unrouted: the fixture's body carries ``o_proj``, which #99's
    # construction gate refuses because the pinned runtime builds it with
    # ``quant_config=None``.  The refusal is correct and stays default-on; this
    # test is about the MoE ignore/passthrough layout, not the routing gate, so
    # it takes the safe escape hatch rather than suppressing the gate.
    monkeypatch.setattr("sys.argv", ["export", str(src), str(out),
                                     "--grid", "E4M3", "--q256", "1024",
                                     "--passthrough-unrouted"])
    _declare_fixture_geometry(monkeypatch, hidden=HIDDEN,
                              mlp_inter=3 * HIDDEN, shared_inter=MOE_INTER)
    export.main()

    written = json.loads((out / "config.json").read_text())["quantization_config"]
    ignore = written["ignore"]
    declared = {t for g in written["config_groups"].values() for t in g["targets"]}

    P = "model.language_model.layers.1.mlp"
    assert f"{P}.experts" in ignore, (
        f"the FusedMoE prefix vLLM builds is absent from ignore, so the plugin refuses the "
        f"whole MoE layer at load: {sorted(ignore)}")
    leaves = [i for i in ignore if ".experts." in i]
    assert not leaves, f"ignore names routed expert LEAVES, which vLLM never asks about: {leaves[:3]}"

    # the shared experts are quantized, so they are DECLARED -- at gate_up_proj
    shared = sorted(t for t in declared if "shared_experts" in t)
    assert any("gate_up_proj" in t for t in shared), (
        f"the shared expert's merged module is not declared: {shared}")
    assert not any(t.rstrip("$").endswith("shared_experts.gate_proj")
                   or t.rstrip("$").endswith("shared_experts.up_proj") for t in declared), (
        "the shared expert's UNMERGED leaves are declared; vLLM builds no such module")


# --------------------------------------------------------------------------
# The MoE router.
#
# The current GateLinear accepts a quantization config.
# The constructor census still decides which artifact can select it.
# --------------------------------------------------------------------------

def test_the_moe_router_is_not_a_projection():
    """``mlp.gate`` vs ``mlp.gate_proj`` is one underscore and two worlds."""
    assert export.MOE_ROUTER.match("model.language_model.layers.1.mlp.gate.weight")
    assert not export.MOE_ROUTER.match("model.language_model.layers.0.mlp.gate_proj.weight")
    assert not export.MOE_ROUTER.match(
        "model.language_model.layers.1.mlp.experts.3.gate_proj.weight")
    assert not export.MOE_ROUTER.match(
        "model.language_model.layers.1.mlp.shared_experts.gate_proj.weight")


def test_planning_the_router_is_refused_before_any_encode(tmp_path, monkeypatch):
    src = _write(tmp_path, _unpacked_checkpoint())
    out = tmp_path / "out"
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "model.language_model.layers.1.mlp.gate.weight": {"grid": "E4M3", "q256": 1024}}))
    monkeypatch.setattr("sys.argv", ["export", str(src), str(out), "--grid", "E4M3",
                                     "--q256", "1024", "--plan-json", str(plan)])
    with pytest.raises(SystemExit):
        export.main()
    assert not out.exists() or not list(out.glob("*.safetensors"))


@cuda
def test_the_router_is_passed_through_and_ignored_by_default(tmp_path, monkeypatch):
    """The weight must survive into the checkpoint, unencoded.

    What matters is the passthrough, not the ignore entry: ``GateLinear`` takes
    no ``quant_config``, so this plugin is never asked about the router and the
    ignore entry is cosmetic (kept because it documents the passthrough and
    costs nothing).  What would break is the ENCODE -- it would take
    ``mlp.gate.weight`` out of the checkpoint and put wire tensors no loader
    maps in its place.

    The fixture's router is 4x128, which the shape rule would reject anyway, so
    this uses a router whose dims a default plan WOULD accept -- as the real
    model's 288x4096 one does.
    """
    tensors = _unpacked_checkpoint()
    tensors["model.language_model.layers.1.mlp.gate.weight"] = torch.zeros(64, HIDDEN)
    src = _write(tmp_path, tensors)
    out = tmp_path / "out"
    # --passthrough-unrouted: the fixture's body carries ``o_proj``, which #99's
    # construction gate refuses because the pinned runtime builds it with
    # ``quant_config=None``.  The refusal is correct and stays default-on; this
    # test is about the MoE ignore/passthrough layout, not the routing gate, so
    # it takes the safe escape hatch rather than suppressing the gate.
    monkeypatch.setattr("sys.argv", ["export", str(src), str(out),
                                     "--grid", "E4M3", "--q256", "1024",
                                     "--passthrough-unrouted"])
    _declare_fixture_geometry(monkeypatch, hidden=HIDDEN,
                              mlp_inter=3 * HIDDEN, shared_inter=MOE_INTER)
    export.main()

    written = json.loads((out / "config.json").read_text())["quantization_config"]
    declared = {t for g in written["config_groups"].values() for t in g["targets"]}
    router = "model.language_model.layers.1.mlp.gate"
    assert not any(t.rstrip("$").endswith(".mlp.gate") for t in declared), (
        f"the router was declared as a Tessera target, so its weight is gone: {sorted(declared)}")
    with safetensors_torch.safe_open(str(out / "model.safetensors"), framework="pt") as handle:
        assert f"{router}.weight" in set(handle.keys()), (
            "the router's weight is not in the exported checkpoint; the routing weight would be "
            "missing, not quantized")
    assert router in written["ignore"], (
        f"the router is not named in ignore: {sorted(written['ignore'])}")


# --------------------------------------------------------------------------
# The packed stack that carries NO ``.weight`` suffix.
#
# transformers-5 stores a layer's packed experts as an ``nn.Parameter`` on the
# experts module, not as a child Linear's ``weight``, so the tensor on disk is
# ``...mlp.experts.gate_up_proj`` -- 96 body tensors of exactly that spelling
# on ``Qwen3.8-Flash-Next`` under the shared models root
# (``TESSERA_SHARED_MODELS_DIR``), the one packed source on this box.  ``quantizable`` tested ``name.endswith(".weight")`` before it looked at
# anything else, so those tensors were classified as NOTHING: not dense, not
# packed, not routed.  Being absent from ``expert_shapes`` is what makes it
# expensive -- ``ignore`` is built from that dict, so the FusedMoE module was
# never named, and ``TesseraConfig.get_quant_method`` refuses a routed-MoE
# layer it does not find in ``ignore``.  The export therefore succeeds, the
# dense body encodes for hours, and the checkpoint refuses at load.
#
# ``packed_expert_orientation`` already read both spellings
# (``name.endswith("gate_up_proj.weight") or name.endswith("gate_up_proj")``),
# which is how far the inconsistency reached before anything caught it.
# --------------------------------------------------------------------------

#: These source dimensions select one orientation for classification.
PACKED_INTER = 48


def _packed_checkpoint(suffix: str):
    """The unpacked fixture with layer 1's experts replaced by a packed stack.

    ``suffix`` is ``".weight"`` or ``""`` -- the two spellings a packed stack
    is written under.  Everything else is identical, so a test that runs both
    is comparing the spelling and nothing else.
    """
    t = _unpacked_checkpoint()
    for e in range(EXPERTS):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            t.pop(f"model.language_model.layers.1.mlp.experts.{e}.{proj}.weight")
    t[f"model.language_model.layers.1.mlp.experts.gate_up_proj{suffix}"] = torch.zeros(
        EXPERTS, 2 * PACKED_INTER, HIDDEN)
    t[f"model.language_model.layers.1.mlp.experts.down_proj{suffix}"] = torch.zeros(
        EXPERTS, HIDDEN, PACKED_INTER)
    return t


@pytest.mark.parametrize("suffix", [".weight", ""])
def test_a_packed_stack_is_found_under_either_spelling(tmp_path, suffix):
    """Both spellings land in ``expert_shapes``; neither reaches ``shapes``."""
    src = _write(tmp_path, _packed_checkpoint(suffix), _config(inter=PACKED_INTER))

    _shards, shapes, packed, routed = export.quantizable(src)

    assert sorted(packed) == [
        f"model.language_model.layers.1.mlp.experts.down_proj{suffix}",
        f"model.language_model.layers.1.mlp.experts.gate_up_proj{suffix}"], sorted(packed)
    assert routed == {}, sorted(routed)
    assert not any(".mlp.experts." in n for n in shapes), sorted(shapes)


@pytest.mark.parametrize("suffix", [".weight", ""])
def test_planning_a_packed_stack_is_refused_before_any_encode(tmp_path, monkeypatch, suffix):
    """A plan naming a packed stack refuses at PLAN time, under either spelling.

    Without the suffix the stack was in no bucket at all, so the plan-time
    guard could not see it either: the name fell through to the ``unknown``
    check and refused there, naming no MoE reason -- or, on a checkpoint that
    also had a matching dense name, would not have refused at all.
    """
    src = _write(tmp_path, _packed_checkpoint(suffix), _config(inter=PACKED_INTER))
    out = tmp_path / "out"
    plan = tmp_path / "plan.json"
    stack = f"model.language_model.layers.1.mlp.experts.gate_up_proj{suffix}"
    plan.write_text(json.dumps({stack: {"grid": "E4M3", "q256": 1024}}))
    monkeypatch.setattr("sys.argv", ["export", str(src), str(out), "--grid", "E4M3",
                                     "--q256", "1024", "--plan-json", str(plan)])

    with pytest.raises(SystemExit) as caught:
        export.main()

    message = str(caught.value)
    assert "packed expert tensor" in message, message
    assert stack in message, message
    assert not out.exists() or not list(out.glob("*.safetensors")), (
        "the refusal fired only after writing weights")


@pytest.mark.parametrize("source_layout", [None, "guessed_from_shape"])
def test_a_packed_stack_plan_requires_a_supported_source_layout(
        tmp_path, monkeypatch, source_layout):
    """Missing and invented packed conventions both fail before encoding."""
    src = _write(tmp_path, _packed_checkpoint(""), _config(inter=PACKED_INTER))
    out = tmp_path / "out"
    plan = tmp_path / "plan.json"
    stack = "model.language_model.layers.1.mlp.experts"
    # q256 896: the routed E4M3 cells' rung (contract v38), so the layout
    # check, not the rung gate, is what this plan meets first.
    spec = {"grid": "E4M3", "q256": 896}
    if source_layout is not None:
        spec["source_layout"] = source_layout
    plan.write_text(json.dumps({stack: spec}))
    monkeypatch.setattr("sys.argv", ["export", str(src), str(out), "--grid", "E4M3",
                                     "--q256", "1024", "--plan-json", str(plan)])

    with pytest.raises(SystemExit, match=(
            "source_layout.*out_first_chunked.*in_first_interleaved")):
        export.main()
    assert not out.exists() or not list(out.glob("*.safetensors"))


#: The one packed-expert source on this box.  Skipped rather than synthesised
#: where it is absent: the point of this test is that the spelling on REAL
#: disk is the one the classifier missed, and a fixture cannot say that.  The
#: root is ``box_artifacts``' to name, so the skip reason names the variable
#: that moves it and ``--strict-cuda`` can refuse a box that lacks it.
QWEN_PACKED = box_artifacts.path("shared_models", "Qwen3.8-Flash-Next")


@box_artifacts.require("shared_models", "Qwen3.8-Flash-Next",
                       "model.safetensors.index.json")
def test_the_real_packed_source_is_classified_as_experts():
    """96 body packed stacks, none of them planned as a dense Linear.

    48 decoder layers x {gate_up_proj, down_proj}, every one of them written
    with no ``.weight``.  The two remaining stacks in the checkpoint are the
    MTP sidecar's (``mtp.layers.0.mlp.experts.*``), which ``BODY_LAYER`` does
    not match by the same rule that keeps the vision tower out.
    """
    _shards, shapes, packed, routed = export.quantizable(QWEN_PACKED)

    assert len(packed) == 96, sorted(packed)[:4]
    assert all(n.endswith(("gate_up_proj", "down_proj")) for n in packed), sorted(packed)[:4]
    assert not any(".mlp.experts." in n or n.endswith(".mlp.experts") for n in shapes), \
        [n for n in shapes if ".experts" in n][:4]
    assert routed == {}, sorted(routed)[:4]
    # the ignore names come off ``ignored_modules`` (#86), the one rule, which
    # reads a bare packed name through its ``.weight`` spelling
    modules = {m for n, shape in packed.items() for m in export.ignored_modules(n, shape)}
    assert len(modules) == 48, sorted(modules)[:4]
    assert all(m.endswith(".mlp.experts") for m in modules), sorted(modules)[:4]


def test_a_rank_2_bare_packed_name_is_refused_not_guessed(tmp_path):
    """Admitting the bare spelling widened the classifier; this pins the edge.

    ``quantizable`` now reads ``<moe>.experts.<projection>`` with no
    ``.weight`` (through the ``.weight``-spelled probe), and the only
    checkpoint layout known to write that spelling writes a 3-D stack.  A 2-D tensor under the same name is a layout this
    exporter has not been shown, and both available answers are wrong in the
    expensive direction: filed as an expert stack it leaves the module BF16
    and named in ``ignore``; filed as a dense Linear it puts a module in
    ``config_groups`` that vLLM never builds, which the plugin refuses at
    LOAD -- after the encode.  So it refuses, at plan time, by name and rank.

    This is the same failure the ``len(shape) >= 3`` rule already made once
    (a ``k_conv1d.weight`` called an expert stack, docstring item 4); the
    lesson is not to trade one silent rank assumption for another.
    """
    t = _unpacked_checkpoint()
    for e in range(EXPERTS):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            t.pop(f"model.language_model.layers.1.mlp.experts.{e}.{proj}.weight")
    bare = "model.language_model.layers.1.mlp.experts.gate_up_proj"
    t[bare] = torch.zeros(2 * PACKED_INTER, HIDDEN)     # rank 2, bare name
    src = _write(tmp_path, t, _config(inter=PACKED_INTER))

    with pytest.raises(SystemExit) as caught:
        export.quantizable(src)

    message = str(caught.value)
    assert bare in message, message
    assert "rank 2" in message, message


@pytest.mark.parametrize("suffix", [".weight", ""])
def test_a_packed_stack_is_found_under_a_feed_forward_owner(tmp_path, suffix):
    """The owner is ``mlp`` on GLM and ``feed_forward`` on LFM -- the file says
    so beside ``ROUTED_EXPERT_2D`` and ``MOE_ROUTER``, both of which accept
    either.  ``PACKED_EXPERT_ND`` accepted only ``mlp``, so a transformers-5
    packed stack under ``feed_forward`` landed in no bucket at all and could not
    be refused by name at plan time."""
    tensors = {name.replace(".mlp.experts.", ".feed_forward.experts."): value
               for name, value in _packed_checkpoint(suffix).items()}
    src = _write(tmp_path, tensors, _config(inter=PACKED_INTER))

    _shards, shapes, packed, routed = export.quantizable(src)

    assert sorted(packed) == [
        f"model.language_model.layers.1.feed_forward.experts.down_proj{suffix}",
        f"model.language_model.layers.1.feed_forward.experts.gate_up_proj{suffix}"], sorted(packed)
    assert routed == {}, sorted(routed)
    assert not any(".feed_forward.experts." in n for n in shapes), sorted(shapes)



@pytest.mark.parametrize("layout", ["out_first_chunked", "in_first_interleaved"])
def test_sorted_storage_keeps_packed_source_slices_global(layout):
    stack = "model.layers.1.mlp.experts"
    dimensions = ([4, 1024, 128], [4, 128, 512]) if layout == "out_first_chunked" else ([4, 128, 1024], [4, 512, 128])
    shapes = {f"{stack}.{p}.weight": shape
              for p, shape in zip(("gate_up_proj", "down_proj"), dimensions)}
    assignments = {f"{stack}.{e}.{p}": 1088 for e in (0, 2) for p in export.EXPERT_PROJECTIONS}
    plan = {stack: {"grid": "E4M3", "q256": 1024, "source_layout": layout, "unit_q256": assignments}}
    projected = export.project_expert_plan(
        shapes, {"hidden_size": 128, "moe_intermediate_size": 512, "n_routed_experts": 4}, plan)["stacks"][stack]
    assert projected["expert_ids"] == [1, 3, 0, 2]
    source = torch.arange(4 * 1024 * 128).reshape(4, 1024, 128)
    if layout == "in_first_interleaved":
        source = source.transpose(1, 2).contiguous()
    for unit in projected["units"]:
        original, storage = unit["expert"], unit["storage_expert"]
        assert projected["expert_ids"][storage] == original
        assert unit["source_slice"]["expert"] == original
        if unit["projection"] == "down_proj":
            continue
        matrix = export.packed_expert_weight(source, unit)
        if layout == "out_first_chunked":
            expected = source[original, :512] if unit["projection"] == "gate_proj" else source[original, 512:]
        else:
            parity = 0 if unit["projection"] == "gate_proj" else 1
            expected = source[original, :, parity::2].T
        assert torch.equal(matrix, expected)
        assert unit["wire"] == f"{stack}.{storage}.{unit['projection']}.wire"

def test_expert_plan_names_stack_for_invalid_mma_setting(monkeypatch):
    tensors, config = _lfm_checkpoint()
    shapes = {name: tuple(t.shape) for name, t in tensors.items() if export.ROUTED_EXPERT_2D.fullmatch(name)}
    stack, experts = next(iter(export.expert_stacks(shapes).items()))
    monkeypatch.setenv("TESSERA_FUSED_E4M3_MMA", "bogus")
    with pytest.raises(SystemExit, match=rf"{stack}: TESSERA_FUSED_E4M3_MMA='bogus'"):
        export.plan_expert_stack(stack, experts, export.grid_for("E4M3"), 1024, config=config)


def test_empty_expert_projection_still_validates_target_platform():
    with pytest.raises(ValueError, match="platform token"):
        export.project_expert_plan({}, {}, {}, target_platform="ampere")


# ------------------------------------------------------------------ Qwen4 MTP draft (tessera#2747)

QWEN4 = "Qwen4MoeForConditionalGeneration"


def _qwen4_mtp_checkpoint():
    """A body Linear beside the Qwen4 draft's own layout: q/k/v/o, shared expert, packed stacks."""
    t = {"model.language_model.layers.0.self_attn.o_proj.weight": torch.zeros(HIDDEN, HIDDEN)}
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        t[f"mtp.layers.0.self_attn.{proj}.weight"] = torch.zeros(HIDDEN, HIDDEN)
    for proj in ("gate_proj", "up_proj"):
        t[f"mtp.layers.0.mlp.shared_expert.{proj}.weight"] = torch.zeros(MOE_INTER, HIDDEN)
    t["mtp.layers.0.mlp.shared_expert.down_proj.weight"] = torch.zeros(HIDDEN, MOE_INTER)
    t["mtp.layers.0.mlp.experts.gate_up_proj"] = torch.zeros(EXPERTS, 2 * MOE_INTER, HIDDEN)
    t["mtp.layers.0.mlp.experts.down_proj"] = torch.zeros(EXPERTS, HIDDEN, MOE_INTER)
    t["mtp.fc_hidden.weight"] = torch.zeros(HIDDEN, HIDDEN)
    t["mtp.layers.0.self_attn.q_norm.weight"] = torch.zeros(HIDDEN)
    config = {"architectures": [QWEN4],
              "text_config": {"hidden_size": HIDDEN, "moe_intermediate_size": MOE_INTER,
                              "num_hidden_layers": 1, "num_experts": EXPERTS,
                              "mtp_num_hidden_layers": 1}}
    return t, config


def test_an_unselected_mtp_draft_is_not_admitted(tmp_path):
    tensors, config = _qwen4_mtp_checkpoint()
    _shards, shapes, packed, routed = export.quantizable(_write(tmp_path, tensors, config))
    assert not any(name.startswith("mtp.") for name in (*shapes, *packed, *routed))
    assert "model.language_model.layers.0.self_attn.o_proj.weight" in shapes


def test_a_selected_mtp_draft_is_admitted_with_its_fused_group_and_its_stack(tmp_path):
    """One selected member admits its fused group; the stack key admits both packed tensors;
    nothing the plan did not name joins them."""
    tensors, config = _qwen4_mtp_checkpoint()
    selected = {"mtp.layers.0.self_attn.q_proj.weight", "mtp.layers.0.mlp.experts"}
    _shards, shapes, packed, _routed = export.quantizable(
        _write(tmp_path, tensors, config), selected=selected, config=config, head_owners={})
    assert sorted(n for n in shapes if n.startswith("mtp.")) == [
        f"mtp.layers.0.self_attn.{p}.weight" for p in ("k_proj", "q_proj", "v_proj")]
    assert sorted(n for n in packed if n.startswith("mtp.")) == [
        "mtp.layers.0.mlp.experts.down_proj", "mtp.layers.0.mlp.experts.gate_up_proj"]


def test_the_mtp_draft_lies_beyond_every_smoke_bound():
    assert export.body_layer("mtp.layers.0.self_attn.o_proj.weight") is None
    assert export._beyond_layers("mtp.layers.0.self_attn.o_proj.weight", None, 40)
    assert not export._beyond_layers("model.language_model.layers.3.x.weight", 3, 4)
    assert export._beyond_layers("model.language_model.layers.3.x.weight", 3, 3)


def test_mtp_modules_are_judged_by_the_draft_construction_receipt(monkeypatch):
    """The body receipt has no draft module; only the draft's receipt decides one, and without
    it the module is uncensused rather than judged by the body."""
    body = {"offered": ["model.language_model.layers.*.self_attn.o_proj"], "never_offered": [],
            "hf_to_vllm_mapper_unstacked": {}}
    draft = {"offered": ["mtp.layers.*.self_attn.qkv_proj", "mtp.layers.*.mlp.experts"],
             "never_offered": [{"prefix_pattern": "mtp.layers.*.self_attn.o_proj"}],
             "hf_to_vllm_mapper_unstacked": {}}
    entries = {QWEN4: body, "Qwen4ExpMTP": draft}
    monkeypatch.setattr(export, "construction_entry",
                        lambda archs: next((entries[a] for a in archs if a in entries), None))
    modules = ["model.language_model.layers.0.self_attn.o_proj", "mtp.layers.0.self_attn.qkv_proj",
               "mtp.layers.0.mlp.experts", "mtp.layers.0.self_attn.o_proj"]
    config = {"architectures": [QWEN4], "text_config": {"mtp_num_hidden_layers": 1}}
    verdicts, entry = export.unrouted_modules(config, modules)
    assert entry is body
    assert verdicts == {"mtp.layers.0.self_attn.o_proj":
                        ("never_offered", "mtp.layers.*.self_attn.o_proj")}
    del entries["Qwen4ExpMTP"]
    verdicts, _ = export.unrouted_modules(config, modules)
    assert verdicts == {module: ("uncensused", "-") for module in modules[1:]}


def test_the_published_draft_receipt_offers_the_drafts_linears_and_refuses_its_gates():
    """The packaged contract's Qwen4ExpMTP entry (tessera#2747) judges the draft modules the
    exporter forms from a Qwen4 checkpoint: the attention, shared expert, fc and routed stack
    are offered; the router gate and shared_expert_gate are built without a quant config."""
    tensors, config = _qwen4_mtp_checkpoint()
    for gate in ("gate", "shared_expert_gate"):
        tensors[f"mtp.layers.0.mlp.{gate}.weight"] = torch.zeros(EXPERTS, HIDDEN)
    modules = {(export.fused_module(name, QWEN4) or (name.removesuffix(".weight"),))[0]
               for name, tensor in tensors.items()
               if name.startswith("mtp.") and name.endswith(".weight") and tensor.dim() == 2}
    stacks = {m["moe"] + ".experts" for m in map(export.PACKED_EXPERT_ND.match,
                                                  (n + ".weight" for n in tensors)) if m}
    verdicts, entry = export.unrouted_modules(config, sorted(modules | stacks))
    assert verdicts == {"mtp.layers.0.mlp.gate": ("never_offered", "mtp.layers.*.mlp.gate"),
                        "mtp.layers.0.mlp.shared_expert_gate":
                            ("never_offered", "mtp.layers.*.mlp.shared_expert_gate")}
    assert entry == export.construction_entry([QWEN4])
    assert stacks == {"mtp.layers.0.mlp.experts"} and {
        "mtp.layers.0.self_attn.qkv_proj", "mtp.layers.0.mlp.shared_expert.gate_up_proj",
        "mtp.fc_hidden"} <= modules


def test_a_passthrough_draft_stack_is_listed_after_the_body_layers():
    """Astra R1 P1-2 on #2770: sorting the draft's None beside int layers raised TypeError."""
    names = ["model.language_model.layers.3.mlp.experts.0.down_proj.weight",
             "mtp.layers.0.mlp.experts.0.down_proj.weight",
             "model.language_model.layers.1.mlp.experts.0.down_proj.weight"]
    assert export.passthrough_layers(names) == [1, 3, "mtp"]


def test_a_draft_layer_past_the_configured_depth_is_absent():
    """Astra R1 P1-4 on #2770: the receipt normalises mtp.layers.1 to *, but a depth-1 draft
    builds only layer 0, so a wire for layer 1 would be dead weight."""
    _tensors, config = _qwen4_mtp_checkpoint()
    verdicts, _ = export.unrouted_modules(config, ["mtp.layers.0.self_attn.qkv_proj",
                                                   "mtp.layers.1.self_attn.qkv_proj"])
    assert verdicts == {"mtp.layers.1.self_attn.qkv_proj": ("absent", "mtp.layers.1.self_attn.qkv_proj")}


def test_draft_geometry_is_read_from_the_draft_receipt_without_the_fused_indexer():
    """Astra R1 P1-5 on #2770: the body receipt has no draft pattern, so draft geometry went
    unchecked. The draft's stock qkv_proj carries the fused indexer as its last partition;
    a q/k/v Tessera module beside a source-precision indexer is built without it."""
    _tensors, config = _qwen4_mtp_checkpoint()
    owner_of = export.construction_owner(config)
    qkv = "mtp.layers.0.self_attn.qkv_proj"
    assert export.output_partitions(owner_of("model.language_model.layers.0.x"), qkv) is None
    members = tuple(f"mtp.layers.0.self_attn.{p}.weight" for p in ("q_proj", "k_proj", "v_proj"))
    stock = export.output_partitions(owner_of(qkv), qkv)
    assert export.attested_partitions(owner_of(qkv), qkv, members) == stock[:-1] == [8192, 512, 512]
    assert export.attested_partitions(owner_of(qkv), qkv, members + ("indexer",)) == stock
    gate_up = "mtp.layers.0.mlp.shared_expert.gate_up_proj"
    assert export.attested_partitions(owner_of(gate_up), gate_up, ("g", "u")) == [512, 512]


# --- every Linear the checkpoint carries is named, not only the ones in the body ---
# ``ignore`` is not bookkeeping.  The plugin refuses a ``LinearBase`` that the
# checkpoint neither declares nor ignores
# (``serving/config.py::get_quant_method``), so a Linear the exporter copies
# through at source precision and does not name is a checkpoint that loads only
# where the runtime happens not to ask about that module.
#
# The exporter's three ``ignore`` sources were all ``BODY_LAYER``-gated -- the
# seed pair, the shard loop's ``if name in passthrough``, and the two expert
# loops -- and ``BODY_LAYER`` matches ``model.<...>.layers.<N>.`` only.  A
# vision tower (``model.visual.blocks.N.``) or an MTP sidecar (``mtp.layers.N.``)
# is passed through and never named.  Read off
# ``/mnt/shared/models/GLM-5.3-Flash``: 24 blocks of ``attn.qkv``, ``attn.proj``
# and ``mlp.{gate,up,down}_proj``, plus ``merger.{proj,gate_proj,up_proj,
# down_proj}``.
#
# WHAT THE RULE IS.  The name comes from the tensor that was WRITTEN, not from a
# second exclusion list beside the first: a roster is a second place to remember,
# and it goes stale in silence.  Every 2-D ``.weight`` copied through names the
# vLLM module it belongs to -- its FUSED parent where vLLM merges it, because
# vLLM builds one method per fused module (``Glm5NextVisionMLP`` builds one
# ``MergedColumnParallelLinear`` at ``{prefix}.gate_up_proj``, pinned build
# ``prismaquant/glm53-mia-sm121:487ecf187``, ``models/glm5next/nvidia/
# multimodal.py:102-107``).
#
# WHAT THIS DOES NOT CLAIM.  On that historical pinned build the vision tower
# supplies ``quant_config=None`` (``model.py:1082``). Without the selective
# constructor hook, ``LinearBase.__init__`` installs ``UnquantizedLinearMethod``
# without calling ``get_quant_method`` (``linear.py``). The current
# ``projection_routes.install`` hook supplies TesseraConfig only for explicitly
# declared targets; unselected vision modules keep that stock behavior. Neither
# ignore completeness nor selected construction proves a loaded forward or graph.

VISION_HIDDEN, VIS = 128, 64


def _vision_config():
    return {"architectures": ["Glm5NextForConditionalGeneration"],
            "text_config": {"hidden_size": VISION_HIDDEN, "moe_intermediate_size": 64,
                            "num_hidden_layers": 1},
            "vision_config": {"hidden_size": VIS, "depth": 1}}


def _checkpoint():
    """A body layer plus a vision tower, shaped like GLM-5.3-Flash's."""
    t = {}
    P = "model.language_model.layers.0"
    t[f"{P}.self_attn.q_proj.weight"] = torch.zeros(VISION_HIDDEN, VISION_HIDDEN)
    t[f"{P}.self_attn.k_proj.weight"] = torch.zeros(VISION_HIDDEN, VISION_HIDDEN)
    t[f"{P}.self_attn.v_proj.weight"] = torch.zeros(VISION_HIDDEN, VISION_HIDDEN)
    t[f"{P}.self_attn.o_proj.weight"] = torch.zeros(VISION_HIDDEN, VISION_HIDDEN)
    t[f"{P}.mlp.gate_proj.weight"] = torch.zeros(2 * VISION_HIDDEN, VISION_HIDDEN)
    t[f"{P}.mlp.up_proj.weight"] = torch.zeros(2 * VISION_HIDDEN, VISION_HIDDEN)
    t[f"{P}.mlp.down_proj.weight"] = torch.zeros(VISION_HIDDEN, 2 * VISION_HIDDEN)
    t["model.language_model.embed_tokens.weight"] = torch.zeros(256, VISION_HIDDEN)
    t["lm_head.weight"] = torch.zeros(256, VISION_HIDDEN)
    # The vision tower, outside BODY_LAYER.  Names and roles as on disk.
    V = "model.visual.blocks.0"
    t[f"{V}.attn.qkv.weight"] = torch.zeros(3 * VIS, VIS)
    t[f"{V}.attn.proj.weight"] = torch.zeros(VIS, VIS)
    t[f"{V}.mlp.gate_proj.weight"] = torch.zeros(2 * VIS, VIS)
    t[f"{V}.mlp.up_proj.weight"] = torch.zeros(2 * VIS, VIS)
    t[f"{V}.mlp.down_proj.weight"] = torch.zeros(VIS, 2 * VIS)
    t[f"{V}.norm1.weight"] = torch.zeros(VIS)
    t["model.visual.merger.proj.weight"] = torch.zeros(VISION_HIDDEN, VIS)
    t["model.visual.merger.gate_proj.weight"] = torch.zeros(VIS, VISION_HIDDEN)
    t["model.visual.merger.up_proj.weight"] = torch.zeros(VIS, VISION_HIDDEN)
    t["model.visual.merger.down_proj.weight"] = torch.zeros(VISION_HIDDEN, VIS)
    # A conv, rank 5: not a Linear, and no ignore entry belongs to it.
    t["model.visual.patch_embed.proj.weight"] = torch.zeros(VIS, 3, 2, 2, 2)
    return t


def _vision_write(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    safetensors_torch.save_file({k: v.contiguous() for k, v in _checkpoint().items()},
                                str(src / "model.safetensors"), metadata={"format": "pt"})
    (src / "config.json").write_text(json.dumps(_vision_config()))
    return src


def _export(tmp_path, monkeypatch, *extra):
    _declare_fixture_geometry(monkeypatch, hidden=VISION_HIDDEN, mlp_inter=2 * VISION_HIDDEN)
    src = _vision_write(tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["export", str(src), str(out),
                                     "--grid", "E4M3", "--q256", "1024", *extra])
    export.main()
    return json.loads((out / "config.json").read_text())["quantization_config"]


#: The vision tower's Linears, spelled as vLLM builds them: the block MLP's
#: gate/up merge into one ``gate_up_proj``, the merger's likewise
#: (``multimodal.py:102-107``, ``:322-327``), and ``attn.qkv`` is already
#: merged on disk.
VISION_MODULES = (
    "model.visual.blocks.0.attn.qkv",
    "model.visual.blocks.0.attn.proj",
    "model.visual.blocks.0.mlp.gate_up_proj",
    "model.visual.blocks.0.mlp.down_proj",
    "model.visual.merger.proj",
    "model.visual.merger.gate_up_proj",
    "model.visual.merger.down_proj",
)


def test_the_ignore_rule_names_a_non_body_linear():
    """The rule itself, before any export: a passed-through Linear has a name."""
    # Both spellings: the pinned build names the merged module ``qkv_proj``
    # when it is given a quant config and ``qkv`` when it is not
    # (multimodal.py:167), and which one exists is not the producer's to know.
    assert export.ignored_modules("model.visual.blocks.0.attn.qkv.weight", (192, 64)) == (
        "model.visual.blocks.0.attn.qkv", "model.visual.blocks.0.attn.qkv_proj")
    assert export.ignored_modules("model.visual.blocks.0.attn.qkv.weight", (192, 64),
                                  "Glm5NextForConditionalGeneration") == ("model.visual.blocks.0.attn.qkv",)
    assert export.ignored_modules("model.visual.blocks.0.mlp.gate_proj.weight", (128, 64)) == (
        "model.visual.blocks.0.mlp.gate_up_proj",)
    # The FUSED table's output, not an attested fact about Qwen4Exp: that
    # architecture is in no runtime on this box.  What it fixes is that the
    # rule reaches a name BODY_LAYER never matched.
    assert export.ignored_modules("mtp.layers.0.self_attn.q_proj.weight", (128, 128)) == (
        "mtp.layers.0.self_attn.qkv_proj",)
    # A conv is not a Linear the plugin is ever asked about.
    assert export.ignored_modules("model.visual.patch_embed.proj.weight", (64, 3, 2, 2, 2)) == ()
    assert export.ignored_modules("model.visual.blocks.0.norm1.weight", (64,)) == ()
    # A routed expert is ignored at the FusedMoE prefix, never at its leaves.
    assert export.ignored_modules(
        "model.language_model.layers.1.mlp.experts.7.gate_proj.weight", (64, 128)) == (
        "model.language_model.layers.1.mlp.experts",)


vision_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the encoder is a GPU job")


@vision_cuda
def test_the_vision_tower_is_named_beside_a_real_body_encode(tmp_path, monkeypatch):
    """The same, with the body actually encoded: declared and ignored partition.

    ``--passthrough-unrouted`` because this arm encodes the body, and the body
    contains ``o_proj``, which #99's construction gate refuses: the pinned
    runtime builds it with ``quant_config=None``, so a wire written there is
    dead weight.  The refusal is correct and stays default-on -- this test is
    about the ignore partition, not about the routing gate, so it takes the
    safe escape hatch (source precision) rather than suppressing the gate.
    The gate itself is tested in ``test_serving_export_gate.py``.
    """
    written = _export(tmp_path, monkeypatch, "--passthrough-unrouted")
    ignore = set(written["ignore"])
    declared = {t for g in written["config_groups"].values() for t in g["targets"]}
    assert declared, "nothing was quantized; this arm no longer tests the encode path"
    missing = [m for m in VISION_MODULES if m not in ignore]
    assert not missing, f"vision Linears neither declared nor ignored: {missing}"
    assert not (ignore & {t.rstrip("$") for t in declared}), (
        "a module is both declared and ignored; the plugin refuses that at parse")


def test_an_export_that_plans_nothing_is_refused(tmp_path, monkeypatch):
    """The same failure family: silent at export, refused at load.

    A menu no tensor here fits leaves ``plan`` empty, and the exporter used to
    write a checkpoint with an empty ``config_groups`` and report success.
    ``TesseraConfig.from_config`` refuses that ("a Tessera checkpoint declares
    its wires in config_groups"), hours later.  ``--layers 0`` stays legal: it
    is how a passthrough copy is asked for on purpose.
    """
    src = _vision_write(tmp_path)
    out = tmp_path / "out"
    plan = tmp_path / "plan.json"
    # Every dense body weight passed through by name.
    plan.write_text(json.dumps({
        n: "PASSTHROUGH" for n in
        ("model.language_model.layers.0.self_attn.q_proj.weight",
         "model.language_model.layers.0.self_attn.k_proj.weight",
         "model.language_model.layers.0.self_attn.v_proj.weight",
         "model.language_model.layers.0.self_attn.o_proj.weight",
         "model.language_model.layers.0.mlp.gate_proj.weight",
         "model.language_model.layers.0.mlp.up_proj.weight",
         "model.language_model.layers.0.mlp.down_proj.weight")}))
    monkeypatch.setattr("sys.argv", ["export", str(src), str(out), "--grid", "E4M3",
                                     "--q256", "1024", "--plan-json", str(plan)])
    with pytest.raises(SystemExit) as caught:
        export.main()
    assert "nothing was planned" in str(caught.value), str(caught.value)
    assert not out.exists() or not list(out.glob("*.safetensors")), (
        "the refusal fired only after writing the checkpoint")


def test_a_packed_expert_stack_is_named_in_either_spelling():
    """transformers-5 may store the stack as a parameter with no ``.weight``.

    The suffix is not what makes a rank-3 tensor at the experts path a stack,
    and ``module_of``-style string surgery on a name that never had the suffix
    chops seven characters off a real prefix.
    """
    packed = "model.language_model.layers.1.mlp.experts.gate_up_proj"
    assert export.ignored_modules(packed + ".weight", (4, 128, 128)) == (
        "model.language_model.layers.1.mlp.experts",)
    assert export.ignored_modules(packed, (4, 128, 128)) == (
        "model.language_model.layers.1.mlp.experts",)
    # A conv is rank 3 too, and sits nowhere near an experts path.
    assert export.ignored_modules(
        "model.language_model.layers.0.self_attn.k_conv1d.weight", (8192, 1, 4)) == ()
