"""The stock exporter completes fused groups across source shards (#212).

``export_stock_compressed.py`` examined its NVFP4 fused groups after every
source shard and compared the partial group against the full q/k/v (gate/up)
roster, so a supported safetensors checkpoint failed export solely because its
fused siblings straddle source shards -- something a source index is entirely
free to do.  The main serving exporter already waits for pending members with
a weights cache; this holds the stock path to the same schedule:

* siblings split across shards produce EXACTLY the stock tensors the
  single-shard source produces, through one exact global share;
* the output index points at the shard the completed group was actually
  written to;
* a population that can never complete -- a sibling absent from the source or
  not planned NVFP4 -- is refused BEFORE the first encode, and a group left
  pending at end of input is refused there, never at a shard boundary.
"""
from __future__ import annotations

import importlib.util
import json
from functools import partial
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from tessera.errors import GrammarError  # noqa: E402
from tessera.export import encode_linear_planes  # noqa: E402
from tessera.fused import shared_input_global_scale  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "export_stock_compressed", ROOT / "experiments" / "export_stock_compressed.py")
stock = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stock)

LAYER = "model.layers.0.self_attn."
Q, K, V = (f"{LAYER}{role}.weight" for role in ("q_proj", "k_proj", "v_proj"))
EMBED = "model.embed_tokens.weight"


def _tensors():
    generator = torch.Generator().manual_seed(29)
    return {name: torch.randn(32, 32, generator=generator).bfloat16()
            for name in (Q, K, V, EMBED)}


def _write(src: Path, shards: dict[str, list[str]], tensors) -> None:
    src.mkdir(parents=True)
    weight_map = {}
    for shard, names in shards.items():
        save_file({n: tensors[n].contiguous() for n in names}, str(src / shard),
                  metadata={"format": "pt"})
        weight_map.update({n: shard for n in names})
    if len(shards) > 1:
        (src / "model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {"total_size": 0}, "weight_map": weight_map}))
    (src / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"]}))


def _refit_free(monkeypatch):
    """These are wiring tests; no assertion reads the refit (AGENTS.md, #2026)."""
    monkeypatch.setattr(stock, "encode_linear_planes", partial(encode_linear_planes, scale_refit=0))


def _export(tmp_path, monkeypatch, shards, tensors, out="out"):
    src = tmp_path / f"src-{out}"
    _write(src, shards, tensors)
    destination = tmp_path / out
    _refit_free(monkeypatch)
    monkeypatch.setattr(
        "sys.argv",
        ["export_stock_compressed.py", str(src), str(destination),
         "--activations", "w4a16", "--device", "cpu", "--no-verify"])
    stock.main()
    return destination


def _stock_tensors(out: Path) -> dict[str, torch.Tensor]:
    index = out / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
    else:
        shard = next(p.name for p in out.glob("*.safetensors"))
        with safe_open(str(out / shard), framework="pt") as handle:
            weight_map = {name: shard for name in handle.keys()}
    tensors = {}
    for name, shard in weight_map.items():
        with safe_open(str(out / shard), framework="pt") as handle:
            tensors[name] = handle.get_tensor(name)
    return tensors


@pytest.mark.parametrize(("architecture", "module"), [
    ("Qwen3ForCausalLM", LAYER + "o_proj"),
    ("Lfm2MoeForCausalLM", "model.layers.0.conv.in_proj"),
])
def test_stock_export_writes_checkpoint_paths(tmp_path, monkeypatch, architecture, module):
    src, out = tmp_path / "src", tmp_path / "out"
    name = module + ".weight"
    _write(src, {"model.safetensors": [name]}, {name: _tensors()[Q]})
    (src / "config.json").write_text(json.dumps({"architectures": [architecture]}))
    monkeypatch.setattr("sys.argv", ["export_stock_compressed.py", str(src), str(out), "--device", "cpu", "--fp8-rtn"])
    stock.main()
    config = json.loads((out / "config.json").read_text())
    assert config["quantization_config"]["config_groups"]["group_0"]["targets"] == [module]
    assert set(_stock_tensors(out)) == {name, name + "_scale"}


def test_stock_export_lfm_w13_uses_one_scale_for_the_declared_fused_target(tmp_path, monkeypatch):
    root = "model.layers.0.feed_forward."
    a, b = (root + role + ".weight" for role in ("w1", "w3"))
    src, out = tmp_path / "src", tmp_path / "out"
    weight = _tensors()[Q]
    _write(src, {"model.safetensors": [a, b]}, {a: weight, b: weight * 2})
    (src / "config.json").write_text(json.dumps({"architectures": ["Lfm2MoeForCausalLM"]}))
    monkeypatch.setattr("sys.argv", ["export_stock_compressed.py", str(src), str(out), "--device", "cpu",
                                    "--activations", "w4a16"])
    stock.main()
    config = json.loads((out / "config.json").read_text())["quantization_config"]
    assert config["config_groups"]["group_0"]["targets"] == [root + n for n in ("w1", "w13", "w3")]
    tensors = _stock_tensors(out)
    units = json.loads((out / "tessera_stock_manifest.json").read_text())["units"]
    for role in ("w1", "w3"):
        scale = tensors[root + role + ".weight_global_scale"].item()
        assert scale == units[a]["shared_global_divisor"] == units[b]["shared_global_divisor"]


def test_standalone_stock_refuses_glm_attention_without_a_stock_constructor(tmp_path, monkeypatch):
    src, out = tmp_path / "src", tmp_path / "out"
    name = "model.language_model.layers.0.self_attn.o_proj.weight"
    _write(src, {"model.safetensors": [name]}, {name: _tensors()[Q]})
    (src / "config.json").write_text(json.dumps({"architectures": ["Glm5NextForConditionalGeneration"]}))
    monkeypatch.setattr("sys.argv", ["export_stock_compressed.py", str(src), str(out), "--device", "cpu", "--fp8-rtn"])
    with pytest.raises(SystemExit, match="stock consumer has no quantized constructor"):
        stock.main()
    assert not out.exists()


@pytest.mark.parametrize(("architecture", "member"), [
    ("Glm5NextForConditionalGeneration", "model.language_model.layers.1.mlp.experts.2.gate_proj"),
    ("Lfm2MoeForCausalLM", "model.layers.1.feed_forward.experts.2.w1"),
])
def test_standalone_refuses_routed_stock_members_before_writing(tmp_path, monkeypatch, architecture, member):
    src, out = tmp_path / "src", tmp_path / "out"
    name = member + ".weight"
    _write(src, {"model.safetensors": [name]}, {name: _tensors()[Q]})
    (src / "config.json").write_text(json.dumps({"architectures": [architecture]}))
    monkeypatch.setattr("sys.argv", ["export", str(src), str(out), "--device", "cpu", "--fp8-rtn"])
    with pytest.raises(SystemExit, match="routed MoE") as caught:
        stock.main()
    assert member in str(caught.value) and "unattested" in str(caught.value)
    assert not out.exists()


@pytest.mark.parametrize("rtn", [False, True], ids=["E4M3", "fp8-rtn"])
def test_standalone_refuses_partial_fp8_before_encoding(tmp_path, monkeypatch, rtn):
    src, out = tmp_path / "src", tmp_path / "out"
    _write(src, {"model.safetensors": [Q, K, V]}, _tensors())
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({V: "BF16"}))
    mode = ["--fp8-rtn"] if rtn else ["--grid", "E4M3", "--q256", "1024"]
    monkeypatch.setattr("sys.argv", ["export", str(src), str(out), "--device", "cpu", "--plan-json", str(plan), *mode])
    with pytest.raises(SystemExit, match="qkv_proj") as caught:
        stock.main()
    assert V in str(caught.value)
    assert not out.exists()


def test_standalone_checks_single_attention_target_per_scheme_before_writing(tmp_path, monkeypatch):
    src, out = tmp_path / "src", tmp_path / "out"
    attention = "model.layers.0.LinearAttention.weight"
    other = "model.layers.0.mlp.down_proj.weight"
    _write(src, {"model.safetensors": [attention, other]}, {attention: _tensors()[Q], other: _tensors()[K]})
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({attention: {"grid": "E4M3", "q256": 1024}}))
    monkeypatch.setattr("sys.argv", ["export", str(src), str(out), "--device", "cpu", "--activations", "w4a16",
                                    "--plan-json", str(plan)])
    with pytest.raises(ValueError, match="Attention"):
        stock.main()
    assert not out.exists()


def test_stock_export_requires_source_architectures(tmp_path, monkeypatch):
    src, out = tmp_path / "src", tmp_path / "out"
    _write(src, {"model.safetensors": [Q]}, _tensors())
    (src / "config.json").write_text("{}")
    monkeypatch.setattr("sys.argv", ["export_stock_compressed.py", str(src), str(out), "--device", "cpu", "--fp8-rtn"])
    with pytest.raises(ValueError, match="architectures"):
        stock.main()
    assert not out.exists()


def test_siblings_straddling_source_shards_export_the_single_shard_bytes(tmp_path, monkeypatch):
    """The #212 repro: q in part-1, k/v in part-2.  The export used to refuse
    at the first shard boundary ('fused group ... is incomplete on this
    shard'); it must instead wait, share one global over the completed group,
    and write bytes identical to the single-shard source's."""
    tensors = _tensors()
    split = _export(tmp_path, monkeypatch,
                    {"part-1.safetensors": [Q, EMBED], "part-2.safetensors": [K, V]},
                    tensors, out="split")
    single = _export(tmp_path, monkeypatch, {"model.safetensors": list(tensors)},
                     tensors, out="single")

    def comparable(tensor):
        return (tensor.view(torch.uint8)
                if tensor.dtype in (torch.float8_e4m3fn, torch.bfloat16) else tensor)

    split_tensors = _stock_tensors(split)
    single_tensors = _stock_tensors(single)
    assert set(split_tensors) == set(single_tensors)
    for name in sorted(single_tensors):
        assert torch.equal(comparable(split_tensors[name]),
                           comparable(single_tensors[name])), name

    manifest = json.loads((split / "tessera_stock_manifest.json").read_text())
    assert {Q, K, V} <= set(manifest["units"])
    assert all("shared_global_divisor" in manifest["units"][n] for n in (Q, K, V))


def test_the_index_points_at_the_shard_the_completed_group_was_written_to(tmp_path, monkeypatch):
    """A group completes when its LAST member arrives, so its tensors land in
    that output shard and the index must say so -- an index naming part-1
    would promise tensors part-1 does not hold."""
    out = _export(tmp_path, monkeypatch,
                  {"part-1.safetensors": [Q, EMBED], "part-2.safetensors": [K, V]},
                  _tensors(), out="indexed")
    weight_map = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    group_entries = {name: shard for name, shard in weight_map.items()
                     if name.startswith(LAYER)}
    assert group_entries, weight_map
    assert set(group_entries.values()) == {"part-2.safetensors"}
    with safe_open(str(out / "part-2.safetensors"), framework="pt") as handle:
        held = set(handle.keys())
    assert set(group_entries) <= held


def test_a_population_that_can_never_complete_is_refused_before_any_encode(tmp_path, monkeypatch):
    """v_proj missing from the source: refused up front, by name, not at a
    shard boundary after two encodes."""
    tensors = {name: value for name, value in _tensors().items() if name != V}
    with pytest.raises(SystemExit) as caught:
        _export(tmp_path, monkeypatch,
                {"part-1.safetensors": [Q, EMBED], "part-2.safetensors": [K]},
                tensors, out="incomplete")
    message = str(caught.value)
    assert "cannot share one weight_global_scale" in message and V in message
    assert not (tmp_path / "incomplete").exists()


def test_a_sibling_planned_out_of_the_nvfp4_kind_is_the_same_refusal(tmp_path, monkeypatch):
    """A BF16-planned sibling leaves the group unable to share one scale."""
    tensors = _tensors()
    src = tmp_path / "src-mixed"
    _write(src, {"model.safetensors": list(tensors)}, tensors)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({V: "BF16"}))
    monkeypatch.setattr(
        "sys.argv",
        ["export_stock_compressed.py", str(src), str(tmp_path / "mixed"),
         "--activations", "w4a16", "--device", "cpu", "--no-verify",
         "--plan-json", str(plan)])
    with pytest.raises(SystemExit) as caught:
        stock.main()
    message = str(caught.value)
    assert "cannot share one weight_global_scale" in message and V in message


# --- The standalone stock exporter joins the fused A-side scale too (#305).
#
# ``input_global_scale`` is capacity over amax.  vLLM's NVFP4 method reduces a
# fused module's member scales with ``layer.input_global_scale.max()`` -- the
# member with the SMALLEST calibrated range -- and then stores every group-16
# block scale as ``e4m3(block_amax / 6 * scale)`` clamped at 448, so a value too
# large for the tensor's true amax saturates and the wider members' peaks clip
# silently.  A fused module's one GEMM quantises ONE input tensor for every
# member, so the value that must be served is the MINIMUM member scale:
# ``tessera.fused.shared_input_global_scale``, the join's one home (PR #275, and
# the declared one-bf16-ULP divergence bound of #283 / PR #284).
#
# ``experiments/export_tessera_serving.py`` and its stock twin were fixed there;
# this separate sanctioned CLI was not.  It copied each donor member's scale
# through unchanged and joined only the *weight* globals, so a donor whose
# siblings differ at all -- inside the accepted bound -- served an activation
# quantizer chosen by vLLM's max reduction rather than by Tessera's owned rule
# (#305).  ``tests/test_export_input_scale_join.py`` covers the serving exporter
# and its twin; the tests above cover this exporter's W4A16 arm, which has no
# donor input scales at all, so both could pass while this path kept the old
# behaviour.
#
# The join is resolved from the PLANNED fused roster before the output directory
# exists, which is what makes it correct for siblings that straddle source
# shards: an earlier output shard can no longer publish an unjoined sibling
# before a later one arrives (#212's schedule, unchanged).

O_PROJ = f"{LAYER}o_proj.weight"
MEMBERS = (Q, K, V)

#: One bf16 ULP at 4.0 -- inside ``FUSED_INPUT_SCALE_ULP``, so this spread is
#: one calibrated amax spelled twice and the join accepts it.
IN_BOUND = (4.0, 4.0 * (1.0 + 2.0 ** -8), 4.0)


def _weights():
    generator = torch.Generator().manual_seed(305)
    return {name: torch.randn(32, 32, generator=generator).bfloat16()
            for name in (Q, K, V, O_PROJ)}


def _donor(path: Path, scales: "dict[str, float]") -> None:
    save_file({name[: -len(".weight")] + ".input_global_scale":
               torch.tensor([value], dtype=torch.float32)
               for name, value in scales.items()},
              str(path), metadata={"format": "pt"})


def _export_w4a4(tmp_path, monkeypatch, *, scales, shards=None, out="out"):
    """Run the real W4A4 export over a donor with these member scales."""
    src = tmp_path / f"src-{out}"
    _write(src, shards or {"model.safetensors": [Q, K, V, O_PROJ]}, _weights())
    donor = tmp_path / f"donor-{out}.safetensors"
    _donor(donor, scales)
    destination = tmp_path / out
    _refit_free(monkeypatch)
    monkeypatch.setattr(
        "sys.argv",
        ["export_stock_compressed.py", str(src), str(destination),
         "--activations", "w4a4", "--input-scales", str(donor),
         "--device", "cpu", "--no-verify"])
    stock.main()
    return destination


def _written_scales(out: Path, names=MEMBERS) -> "dict[str, float]":
    """Every member's ``input_global_scale`` as the checkpoint holds it."""
    index = out / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
    else:
        weight_map = {}
        for path in out.glob("*.safetensors"):
            with safe_open(str(path), framework="pt") as handle:
                weight_map.update({name: path.name for name in handle.keys()})
    found = {}
    for name in names:
        key = name[: -len(".weight")] + ".input_global_scale"
        with safe_open(str(out / weight_map[key]), framework="pt") as handle:
            found[name] = float(handle.get_tensor(key).float().reshape(-1)[0])
    return found


def test_a_within_bound_donor_spread_is_joined_on_every_member(tmp_path, monkeypatch):
    """The #305 repro.  A donor whose q/k/v scales differ by one rounding: the
    exporter used to write all three through unchanged, leaving vLLM's
    ``.max()`` to pick 4.015625 -- the smallest calibrated range, the clipping
    side.  Every member must carry the shared helper's value instead, and the
    comparison is against the helper rather than a typed number."""
    scales = dict(zip(MEMBERS, IN_BOUND)) | {O_PROJ: 4.0}
    out = _export_w4a4(tmp_path, monkeypatch, scales=scales)
    joined = shared_input_global_scale(list(IN_BOUND), list(MEMBERS))
    written = _written_scales(out)
    assert written == {name: joined for name in MEMBERS}, written
    assert max(written.values()) == joined  # nothing left for vLLM to reduce


def test_an_already_unified_donor_is_unchanged(tmp_path, monkeypatch):
    """The control: a donor whose calibrator already wrote one amax on every
    sibling (PrismaQuant's own join, spread exactly 0) exports the value it
    arrived with."""
    scales = {name: 4.0 for name in MEMBERS} | {O_PROJ: 4.0}
    out = _export_w4a4(tmp_path, monkeypatch, scales=scales)
    assert _written_scales(out) == {name: 4.0 for name in MEMBERS}


def test_siblings_spanning_source_shards_all_carry_the_joined_value(tmp_path, monkeypatch):
    """The join is resolved from the planned roster before any shard is
    written, so the member that lands in the FIRST output shard carries the
    same joined value as the ones a later shard delivers.  Resolving at group
    completion instead would publish q's own scale before k and v arrived
    (#212's schedule is what makes the group wait)."""
    out = _export_w4a4(tmp_path, monkeypatch,
                  scales=dict(zip(MEMBERS, IN_BOUND)) | {O_PROJ: 4.0},
                  shards={"part-1.safetensors": [Q, O_PROJ],
                          "part-2.safetensors": [K, V]})
    joined = shared_input_global_scale(list(IN_BOUND), list(MEMBERS))
    written = _written_scales(out)
    assert written == {name: joined for name in MEMBERS}, written
    weight_map = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert weight_map[Q[: -len(".weight")] + ".input_global_scale"] == "part-1.safetensors"


def test_an_unfused_linear_keeps_its_own_donor_scale(tmp_path, monkeypatch):
    """``o_proj`` is its own vLLM Linear with its own input tensor: the join is
    per fused module, not per layer, and a sibling's scale must not reach it."""
    scales = dict(zip(MEMBERS, IN_BOUND)) | {O_PROJ: 2.5}
    out = _export_w4a4(tmp_path, monkeypatch, scales=scales)
    assert _written_scales(out, (O_PROJ,)) == {O_PROJ: 2.5}


def test_a_donor_beyond_the_declared_bound_is_refused_before_any_output(
        tmp_path, monkeypatch):
    """A 2x spread is two calibrations, not one amax spelled twice, and a
    joined value would serve a distribution nobody measured.  The standalone
    exporter now refuses it by name where the serving exporter already does --
    before the donor's members can be written -- rather than exporting a
    checkpoint whose activation quantizer vLLM chooses."""
    with pytest.raises(GrammarError) as caught:
        _export_w4a4(tmp_path, monkeypatch,
                scales={Q: 4.0, K: 2.0, V: 4.0, O_PROJ: 4.0})
    message = str(caught.value)
    assert "input_global_scale" in message
    assert K[: -len(".weight")] in message
    assert "bf16" in message
    assert list((tmp_path / "out").glob("*.safetensors")) == []


def test_the_manifest_records_the_scale_that_was_written(tmp_path, monkeypatch):
    """Priced == written == served: the receipt states the A-side value each
    unit actually carries, so the join is readable off the manifest instead of
    being inferred from the donor."""
    out = _export_w4a4(tmp_path, monkeypatch,
                  scales=dict(zip(MEMBERS, IN_BOUND)) | {O_PROJ: 2.5})
    manifest = json.loads((out / "tessera_stock_manifest.json").read_text())
    joined = shared_input_global_scale(list(IN_BOUND), list(MEMBERS))
    recorded = {name: manifest["units"][name]["input_global_scale"]
                for name in (*MEMBERS, O_PROJ)}
    assert recorded == {Q: joined, K: joined, V: joined, O_PROJ: 2.5}, recorded
    assert recorded == {**_written_scales(out), O_PROJ: 2.5}
