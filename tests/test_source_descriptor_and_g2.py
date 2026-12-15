"""Stock checkpoint discovery, plane identity and routed table ownership."""
import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import box_artifacts
import pytest
import torch
from safetensors.torch import load_file, save_file

from export_serving_support import PART_ARGV, _config, _write, mixed_dense_checkpoint
from serving_parts_support import _fixture
from tessera import cached_unit, export_serving as export, metadata, serving_parts, wire_recipes
from tessera.serving import moe_route, scheme

MIXED = {"quant_method": "fp8", "weight_block_size": [32, 32], "expert_dtype": "fp4", "scale_fmt": "ue8m0"}
KEY = "passthrough_quantization_config"
E8 = torch.float8_e8m0fnu
E4 = torch.float8_e4m3fn


@pytest.fixture
def source():
    from tessera import source_descriptor
    return source_descriptor


def test_discovery(tmp_path):
    prefix = "layers.0.ffn.experts.0."
    shapes = {"w1": (64, 128), "w2": (128, 64), "w3": (64, 128)}
    tensors = {}
    for leaf, (rows, cols) in shapes.items():
        tensors[prefix + leaf + ".weight"] = torch.zeros(rows, cols // 2, dtype=torch.int8)
        tensors[prefix + leaf + ".scale"] = torch.full((rows, cols // 32), 127, dtype=torch.uint8).view(E8)
    selected = {"mtp.0.attn.wo.weight", "aligner.w1.weight", "vision.blocks.0.attn.wqkv.weight"}
    body = {"layers.0.attn.wq_a.weight", "model.layers.0.mlp.down_proj.weight",
            "model.text.layers.1.feed_forward.w2.weight"}
    tensors.update({key: torch.ones(32, 32) for key in selected | body | {"embed.weight", "head.weight"}})
    src = _write(tmp_path, tensors, {"quantization_config": MIXED})
    _, dense, packed, routed = export.quantizable(src, selected=selected)
    assert routed == {prefix + leaf + ".weight": shape for leaf, shape in shapes.items()}
    assert set(dense) == selected | body and not packed
    assert export.is_embedding_weight("embed.weight") and export.is_lm_head_weight(key="head.weight")
    assert export.MTP_LAYER.match("mtp.7.attn.wo").group(1) == "7"
    assert serving_parts.partition_owner("layers.3.ffn.experts.1.w1.scale", 2) == 1
    assert export.ignored_modules(prefix + "w1.weight", (64, 64)) == ("layers.0.ffn.experts",)


def test_stacked_mapping_and_draft(source):
    for parent, owner, members in [
        ("attn", "fused_wqa_wkv", ("wq_a", "wkv")),
        ("attn.compressor", "fused_wkv_wgate", ("wkv", "wgate")),
        ("ffn.shared_experts", "gate_up_proj", ("w1", "w3")),
    ]:
        prefix = f"layers.2.{parent}."
        names = tuple(prefix + member + ".weight" for member in members)
        for key in names:
            assert metadata.fused_module(key) == (prefix + owner, names)
    mapping = [(".mix", ".right", 1), (".mix", ".left", 0)]
    layout = source.CheckpointLayoutDescriptor.from_config({}, stacked_params_mapping=mapping)
    assert layout.fused_module("layers.1.left.weight") == (
        "layers.1.mix", ("layers.1.left.weight", "layers.1.right.weight"))
    qkv = [("packed", part, part) for part in ("q", "k", "v")]
    assert metadata.fused_module("a.k.weight", stacked_params_mapping=qkv) == (
        "a.packed", ("a.q.weight", "a.k.weight", "a.v.weight"))
    assert layout.mtp_draft_descriptors
    assert metadata.fused_module("layers.1.ffn.experts.1.w1.weight") is None


def test_compressor_fusion_follows_layer_ratio():
    config = {"text_config": {"compress_ratios": [2, 1]}}
    first, second = (f"layers.{i}.attn.compressor." for i in range(2))
    pair = (first + "wkv.weight", first + "wgate.weight")
    single = second + "wkv.weight"
    names = {*pair, single}
    assert metadata.fused_module(pair[0], config=config, tensor_names=names) == (first + "fused_wkv_wgate", pair)
    assert metadata.fused_module(single, config=config, tensor_names=names) is None
    assert export.ignored_modules(single, (512, 5120), config=config) == (second + "wkv",)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8])
def test_mxfp4(source, dtype):
    raw = torch.arange(256, dtype=torch.uint8).reshape(16, 16).view(dtype)
    words = torch.arange(119, 135, dtype=torch.uint8)[:, None]
    nibbles = torch.tensor([n for b in range(256) for n in (b % 16, b // 16)], dtype=torch.uint8).view(16, 32)
    result = source.unpack_mxfp4_nibbles(raw)
    assert result.dtype == torch.uint8 and torch.equal(result, nibbles)
    table = torch.tensor([0., .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
    expected = table[nibbles.long()] * 2. ** (words.float() - 127)
    actual = source.dequantize_mxfp4(raw, words.view(E8))
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert source.logical_weight_shape((2304, 2560), "I8", (2304, 160)) == (2304, 5120)
    assert source.logical_weight_shape((5120, 1152), "U8", (5120, 72)) == (5120, 2304)
    with pytest.raises(ValueError, match="scale"):
        source.logical_weight_shape((5120, 1152), "I8", (5120, 71))
    words[3] = 255
    with pytest.raises(ValueError, match="E8M0"):
        source.dequantize_mxfp4(raw, words.view(E8))


@pytest.mark.parametrize("bn,bk", [(128, 128), (32, 32), (1, 32), (3, 7)])
def test_block_fp8(source, bn, bk):
    rows, cols = bn + 1, bk + 3
    w = (torch.arange(rows * cols).reshape(rows, cols) % 15 + 1).float().to(E4)
    scale = (torch.tensor([[1.004, 1.009], [2.005, .199]]) if bn == 128 else
             torch.tensor([[124, 127], [130, 128]], dtype=torch.uint8).view(E8))
    ref = scale if scale.dtype == torch.float32 else torch.tensor([[.125, 1.], [8., 2.]])
    expected = w.float() * ref[torch.arange(rows)[:, None] // bn, torch.arange(cols) // bk]
    actual = source.dequantize_block_fp8(w, scale, (bn, bk))
    assert actual.dtype == torch.float32 and torch.equal(actual, expected)
    assert torch.equal(source.dequantize_block_fp8(w, scale, (bn, bk), dtype=torch.bfloat16), expected.bfloat16())
    if bn == 128:
        assert not torch.equal(actual.bfloat16(), (w.bfloat16() * ref.bfloat16()[torch.arange(rows)[:, None] // bn,
                                                                                torch.arange(cols) // bk]))
    with pytest.raises(ValueError, match="scale"):
        source.dequantize_block_fp8(w, scale[:, :1], (bn, bk))


def test_plane_identity(source):
    name = "layers.0.ffn.experts.0.w1.weight"
    keys = {name, name[:-6] + "scale", "bare", "bare_scale_inv"}
    assert source.classify_scale_companion(name, keys) == name[:-6] + "scale"
    assert source.classify_scale_companion("bare", keys) == "bare_scale_inv"
    raw = torch.zeros(32, 16, dtype=torch.int8)
    scale = torch.full((32, 1), 127, dtype=torch.uint8).view(E8)
    spec = source.SourceWeightDescriptor.from_headers(MIXED, "I8", raw.shape, "F8_E8M0", scale.shape)
    grid = export.grid_for("BF16")
    plain = torch.ones(32, 32, dtype=torch.bfloat16)
    assert source.read_source_weight(plain) is plain
    assert export.cached_input_identity(None, plain, name, None, grid, 1024) == (
        cached_unit.encoding_input_identity(plain, name, grid, 1024))

    def identity():
        weight = source.read_source_weight(raw, scale, spec)
        assert torch.count_nonzero(weight) == 0
        return export.cached_input_identity(None, weight, name, None, grid, 1024,
                                            source_plane_sha256=source.source_plane_digest(raw, scale, spec))

    first = identity()
    scale.view(torch.uint8)[0] ^= 1
    assert first != identity()
    scale.view(torch.uint8)[0] ^= 1
    raw[0, 0] = 8
    assert first["source"]["plane_sha256"] != identity()["source"]["plane_sha256"]


def test_export_companions(tmp_path, monkeypatch):
    out, target, dense = mixed_dense_checkpoint(tmp_path, monkeypatch)
    raw = {}
    for i, (key, weight) in enumerate(dense.items()):
        raw[key] = weight.to(E4)
        shape = (weight.shape[0] // 32, 1)
        raw[key + "_scale_inv" if i else key[:-6] + "scale"] = (
            torch.full(shape, 1.004) if i else torch.full(shape, 125, dtype=torch.uint8).view(E8))
    kept = {"a.weight": torch.ones(32, 32).to(E4), "a.weight_scale_inv": torch.full((1, 1), 1.005),
            "b.weight": torch.full((32, 16), -120, dtype=torch.int8),
            "b.scale": torch.full((32, 1), 123, dtype=torch.uint8).view(E8),
            "c.weight": torch.ones(32, 32).to(E4), "c.scale": torch.tensor([[129]], dtype=torch.uint8).view(E8)}
    src = tmp_path / "src"
    config = json.loads((src / "config.json").read_text())
    _write(tmp_path, {**raw, **kept}, dict(config, quantization_config=MIXED))
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    export.main()
    actual = load_file(out / "model.safetensors")
    assert set(actual) == {*kept, target + ".wire_bytes"}
    for key, original in kept.items():
        assert actual[key].dtype == original.dtype and torch.equal(actual[key].view(torch.uint8), original.view(torch.uint8))

    cache = tmp_path / "dense"
    args = sys.argv[:]
    # A release cache binds each physical source plane by sha256 (tessera#3157).
    monkeypatch.setattr(sys, "argv", [*args[:2], str(cache), *args[3:], "--encode-dense-only", "--verify-digests"])
    export.main()
    records = json.loads((cache / "manifest.json").read_text())["units"]
    assert len(records) == 4
    assert all(len(row["identity"]["source"]["plane_sha256"]) == 64 for row in records.values())
    cached_out = tmp_path / "cached"
    monkeypatch.setattr(sys, "argv", [*args[:2], str(cached_out), *args[3:], "--dense-cache", str(cache / "manifest.json")])
    export.main()
    reference = tmp_path / "reference"
    gate, up = dense
    _write(tmp_path, {gate: raw[gate].float() * .25, up: raw[up].float() * 1.004}, config)
    monkeypatch.setattr(sys, "argv", [*args[:2], str(reference), *args[3:]])
    export.main()
    wire = target + ".wire_bytes"
    for directory in (cached_out, reference):
        assert torch.equal(actual[wire], load_file(directory / "model.safetensors")[wire])


def test_shared_expert_inverse():
    for owner, members in [("layers.0.ffn.shared_experts", ("w1", "w3")),
                           ("model.layers.0.mlp.shared_experts", ("gate_proj", "up_proj"))]:
        target = owner + ".gate_up_proj"
        roles = [(leaf, 32) for leaf in members]
        assert scheme._dense_unit_ids(target, roles) == {leaf: f"{owner}.{leaf}.weight" for leaf in members}


def test_dense_cache_finishes_separate_scale_shard(tmp_path, monkeypatch):
    out, _, dense = mixed_dense_checkpoint(tmp_path, monkeypatch)
    src = tmp_path / "src"
    config = json.loads((src / "config.json").read_text())
    _write(tmp_path, {k: w.to(E4) for k, w in dense.items()}, dict(config, quantization_config=MIXED))
    save_file({k + "_scale_inv": torch.ones(w.shape[0] // 32, 1) for k, w in dense.items()},
              src / "scales.safetensors")
    checked = []
    discard = export.VerifiedShards.discard

    def verify(shards, name):
        discard(shards, name)
        checked.append(name)

    monkeypatch.setattr(export.VerifiedShards, "discard", verify)
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--encode-dense-only"])
    export.main()
    assert (out / "manifest.json").is_file()
    assert sorted(checked) == ["model.safetensors", "scales.safetensors"]


def test_merge_quantization(tmp_path):
    src, paths = _fixture(tmp_path)

    def update(path, value):
        file = path / "tessera_part_config.json"
        data = json.loads(file.read_text())
        data["quantization_config"][KEY] = value
        file.write_text(json.dumps(data))

    for path in paths:
        update(path, MIXED)
    serving_parts.merge_serving_parts(paths, tmp_path / "merged", src)
    assert json.loads((tmp_path / "merged/config.json").read_text())["quantization_config"][KEY] == MIXED
    update(paths[1], dict(MIXED, weight_block_size=[1, 32]))
    with pytest.raises(ValueError, match=KEY):
        serving_parts.merge_serving_parts(paths, tmp_path / "bad", src)


def test_merge_packed_experts(tmp_path, monkeypatch):
    stack = "model.language_model.layers.1.mlp.experts"
    tensors = {}
    for projection in export.EXPERT_PROJECTIONS:
        prefix = f"{stack}.0.{projection}"
        tensors[prefix + ".weight"] = torch.arange(128 * 64, dtype=torch.int8).view(128, 64)
        tensors[prefix + ".scale"] = torch.full((128, 4), 125, dtype=torch.uint8).view(E8)
    src = _write(tmp_path, tensors, dict(_config(1, 128), quantization_config=MIXED))
    plan, part, merged = (tmp_path / name for name in ("plan.json", "part", "merged"))
    plan.write_text(json.dumps({stack: {"grid": "E4M3", "q256": 896}}))
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    monkeypatch.setattr(sys, "argv", ["export", str(src), str(part), "--target-platform", "sm_86",
                                      "--device", "cpu", "--plan-json", str(plan), *PART_ARGV])
    export.main()
    manifest = serving_parts.merge_serving_parts([part], merged, src)
    assert {role["cols"] for role in manifest["modules"][stack]["roles"]} == {128}
    keys = json.loads((merged / "model.safetensors.index.json").read_text())["weight_map"]
    assert not tensors.keys() & keys.keys()


@pytest.mark.parametrize("family,library,width", [(export.NVFP4, None, 1), (export.BF16, "value", 2)])
def test_routed_prices(family, library, width):
    classes = [dict(start=i, end=i + 2, q256={"w13": [q, q], "w2": [q]}) for i, q in [(0, 768), (2, 1024)]]
    layouts = [dict(rows=256, cols=256, rates=(6,) * 256, window_bits=14, half=32,
                    table_sha256="ab"[e // 2] * 64, expert=e, group=group, projection=p)
               for e in range(4) for group, p in [("w13", "gate_proj"), ("w13", "up_proj"), ("w2", "down_proj")]]
    assert all(export.routed_unit_rank_cut(layout, 2, 1)["half"] == 32 for layout in layouts)

    def price(items):
        return export.routed_stack_resident_bytes(family, 4, items, expert_classes=classes, native_library=library)

    units, stack = price(layouts)
    assert stack - price([dict(item, table_sha256="a" * 64) for item in layouts])[1] == width * (1 << 14)
    if family == export.NVFP4:
        assert price([dict(item, half=16) for item in layouts])[0] - units == len(layouts) * 256 * 4


def test_dispatch_uses_first_class_table():
    table = torch.zeros(1, dtype=torch.float16)
    native = SimpleNamespace(table_gate=None, classes=[SimpleNamespace(table_gate=table)])
    assert moe_route._dispatch_table_dtype(native, export.BF16) == torch.float16
    native.table_gate = torch.zeros(1, dtype=torch.float32)
    assert moe_route._dispatch_table_dtype(native, export.FP8) == torch.float32
    assert moe_route._dispatch_table_dtype(SimpleNamespace(), export.FP8) == torch.uint8


def test_identity_recipe():
    assert metadata.attested_wire("identity-v1", 1024, wire_recipes.identity_v1_recipe) == wire_recipes.identity_v1_recipe()
    with pytest.raises(ValueError, match="q256"):
        metadata.attested_wire("identity-v1", 768, wire_recipes.identity_v1_recipe)


def test_live_header(source):
    root = box_artifacts.skip_now("shared_models", "DeepSeek-V4.1-Flash-1214")
    from tessera.checkpoint_files import tensor_header
    config = json.loads((root / "config.json").read_text())
    names = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    key = "layers.0.ffn.experts.0.w1.weight"
    header = tensor_header(root / names[key])[1]
    scale = header[source.classify_scale_companion(key, names)]
    spec = source.SourceWeightDescriptor.from_headers(config["quantization_config"], header[key]["dtype"],
                                                       header[key]["shape"], scale["dtype"], scale["shape"])
    assert spec.logical_shape == (2304, 5120)
