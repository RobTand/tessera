"""The GLM output head in the producer projection and on the serving wire."""
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file

from export_serving_support import HIDDEN, STACK, _config, _declare_fixture_geometry, _write
from tessera import export_serving as export
from tessera.fused import parse_fused
from tessera.serving.contract import construction_entry, vllm_module_name
from tessera.serving.head_route import require_head_geometry
from tessera.serving.scheme import parse_tessera_blob_for_scheme
from tessera.serving_parts import merge_serving_parts, validate_serving_part

HEAD = "lm_head.weight"
EMBED = "model.language_model.embed_tokens.weight"
BODY = "model.language_model.layers.0.mlp.down_proj.weight"
CHOICE = {"grid": "E4M3", "q256": 768}


def config(vocab=128, hidden=32):
    result = _config(experts=1)
    result["tie_word_embeddings"] = False
    result["text_config"].update(
        vocab_size=vocab, hidden_size=hidden, moe_intermediate_size=hidden,
        tie_word_embeddings=False,
    )
    return result


def run_export(src, monkeypatch, plan, *args, grid="E4M3", out=None):
    out = out if out is not None else src.parent / "out"
    plan_path = src.parent / "plan.json"
    plan_path.write_text(json.dumps(plan))
    monkeypatch.setattr("sys.argv", ["export", str(src), str(out), "--device", "cpu",
                                     "--grid", grid, "--q256", "1024",
                                     "--plan-json", str(plan_path), *args])
    export.main()
    return out


def test_projection_requires_the_exact_selected_source_name(tmp_path):
    weight = torch.ones(128, 32, dtype=torch.bfloat16)
    src = _write(tmp_path, {HEAD: weight, EMBED: weight.clone(), BODY: weight.clone()}, config())
    assert export.quantizable(src)[1] == {BODY: (128, 32)}
    names = {"language_model.lm_head.weight", EMBED}
    assert export.quantizable(src, selected=names)[1] == {BODY: (128, 32)}
    assert export.quantizable(src, selected={HEAD})[1:] == ({BODY: (128, 32), HEAD: (128, 32)}, {}, {})
    assert export.body_layer(HEAD) is None


def test_selected_head_wire_matches_the_plan_and_reader(tmp_path, monkeypatch):
    source = config()
    source["text_config"]["num_nextn_predict_layers"] = 1
    head = torch.arange(128 * 32).reshape(128, 32).sin().bfloat16()
    tensors = {EMBED: -head, BODY: torch.ones(32, 32, dtype=torch.bfloat16)}
    src = _write(tmp_path, tensors, source)
    save_file({HEAD: head}, str(src / "head.safetensors"))
    encoded = []
    encode = export.encode_linear_planes

    def encode_head(weight, **options):
        assert options["name"] == HEAD
        assert torch.equal(weight, head)
        result = encode(weight, **options)
        encoded.append(result[0].blob)
        return result

    monkeypatch.setattr(export, "encode_linear_planes", encode_head)
    out = run_export(src, monkeypatch, {HEAD: CHOICE}, "--layers", "0", grid="BF16")

    config_block = json.loads((out / "config.json").read_text())["quantization_config"]
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    files = {path.name: load_file(str(path)) for path in out.glob("*.safetensors")}
    keys = [key for shard in files.values() for key in shard]
    census = construction_entry(source["architectures"])
    prefix = vllm_module_name(census, HEAD).removesuffix(".weight")
    assert prefix == "language_model.lm_head"
    wire_key, = [key for key in keys if key.endswith(".wire_bytes")]
    assert vllm_module_name(census, wire_key) == prefix + ".wire_bytes"
    assert sorted(keys) == sorted([*tensors, wire_key])
    assert index == {key: filename for filename, shard in files.items() for key in shard}
    for name, weight in tensors.items():
        assert torch.equal(files[index[name]][name], weight)
    assert config_block["ignore"] == sorted([EMBED.removesuffix(".weight"), BODY.removesuffix(".weight")])
    group, = config_block["config_groups"].values()
    target, = group["targets"]
    assert vllm_module_name(census, target) == prefix
    scheme = group["scheme"]
    assert scheme["structure"] == "dense" and scheme["family"] == "TESSERA_FP8"
    assert scheme["roles"] == [["lm_head", 128]]
    blob = files[index[wire_key]][wire_key].numpy().tobytes()
    assert [member.blob for member in parse_fused(blob)] == encoded
    require_head_geometry(scheme, prefix, SimpleNamespace(
        org_vocab_size=128, num_embeddings_padded=128, num_embeddings=128))
    (role, unit), = parse_tessera_blob_for_scheme(blob, scheme, prefix)
    assert (role, unit.grid.name, unit.manifest.branch.root_q256) == ("lm_head", "E4M3", 768)
    assert (unit.manifest.geometry.rows, unit.manifest.geometry.columns) == head.shape
    assert manifest["plan"] == {HEAD: CHOICE}
    record = manifest["modules"][target]
    member, = record["roles"]
    assert (member["tensor"], member["grid"], member["q256"]) == (HEAD, "E4M3", 768)
    totals = manifest["totals"]
    assert totals["on_disk_bytes"] == record["container_bytes"] == scheme["wire_bytes"] == len(blob)
    assert totals["quantized_params"] == head.numel()
    assert totals["passthrough_bytes"] == sum(w.nbytes for w in tensors.values())
    rank, = totals["per_rank"]["ranks"]
    assert rank["items"]["mtp_draft_embed_head_duplicate_bytes"] == head.nbytes + tensors[EMBED].nbytes


def test_selected_head_stock_twin_is_refused_for_mapped_glm(tmp_path, monkeypatch):
    head = torch.ones(128, 32, dtype=torch.bfloat16)
    src = _write(tmp_path, {HEAD: head, BODY: torch.ones(32, 32, dtype=torch.bfloat16)}, config())
    twin = tmp_path / "twin"
    monkeypatch.setattr(export, "encode_linear_planes",
                        lambda *a, **kw: pytest.fail("stock twin reached encode for unattested lm_head"))
    with pytest.raises(SystemExit) as caught:
        run_export(src, monkeypatch, {HEAD: CHOICE}, "--layers", "0", "--stock-twin", str(twin), grid="BF16")
    message = str(caught.value)
    for detail in ("lm_head", "ParallelLMHead", "unattested", "dotted"):
        assert detail in message
    assert not twin.exists() and not (tmp_path / "out").exists()


@pytest.mark.parametrize("target", ["lm_head", "language_model.lm_head"])
def test_require_stock_linears_refuses_output_head_targets(target):
    with pytest.raises(SystemExit) as caught:
        export.require_stock_linears(["Glm5NextForConditionalGeneration"], [target])
    message = str(caught.value)
    for detail in (target, "ParallelLMHead", "unattested", "dotted"):
        assert detail in message


def test_source_precision_head_allows_glm_body_stock_twin(tmp_path, monkeypatch):
    head = torch.ones(128, 32, dtype=torch.bfloat16)
    body = torch.ones(32, 32, dtype=torch.bfloat16)
    src = _write(tmp_path, {HEAD: head, BODY: body}, config())
    _declare_fixture_geometry(monkeypatch, hidden=32)
    twin = tmp_path / "twin"
    run_export(src, monkeypatch, {HEAD: "BF16", BODY: CHOICE}, "--stock-twin", str(twin), grid="BF16")
    quant = json.loads((twin / "config.json").read_text())["quantization_config"]
    group, = quant["config_groups"].values()
    assert group["targets"] == [BODY.removesuffix(".weight")]
    assert "lm_head" in quant["ignore"]
    twin_tensors = load_file(str(twin / "model.safetensors"))
    assert twin_tensors[HEAD].dtype == torch.bfloat16 and torch.equal(twin_tensors[HEAD], head)
    assert twin_tensors[BODY].dtype == torch.float8_e4m3fn and BODY + "_scale" in twin_tensors


def test_partition_zero_owns_the_head_wire(tmp_path, monkeypatch):
    src = _write(tmp_path, {HEAD: torch.ones(64, 16, dtype=torch.bfloat16),
                            STACK + ".0.down_proj.weight": torch.ones(32, 32)}, config(64, 16))
    part0 = run_export(src, monkeypatch, {HEAD: CHOICE}, "--layers", "1", "--partition", "0/2",
                       "--partition-runtime-image", "test/image@sha256:" + "a" * 64,
                       out=tmp_path / "part0")
    part1 = run_export(src, monkeypatch, {HEAD: CHOICE}, "--layers", "1", "--partition", "1/2",
                       "--partition-runtime-image", "test/image@sha256:" + "a" * 64,
                       out=tmp_path / "part1")
    validate_serving_part(part0, src, partition=(0, 2))
    validate_serving_part(part1, src, partition=(1, 2))
    manifest = json.loads((part0 / "tessera_serving_manifest.json").read_text())
    assert manifest["export_partition"]["source_tensors"] == [HEAD]
    assert list(manifest["modules"]) == ["language_model.lm_head"]
    index = json.loads((part0 / "model.safetensors.index.json").read_text())["weight_map"]
    assert list(index) == ["language_model.lm_head.wire_bytes"]
    merged = tmp_path / "merged"
    merge_serving_parts([part0, part1], merged, src)
    merged_manifest = json.loads((merged / "tessera_serving_manifest.json").read_text())
    merged_config = json.loads((merged / "config.json").read_text())["quantization_config"]
    merged_index = json.loads((merged / "model.safetensors.index.json").read_text())["weight_map"]
    assert list(merged_manifest["modules"]) == ["language_model.lm_head"]
    assert "language_model.lm_head.wire_bytes" in merged_index
    group, = merged_config["config_groups"].values()
    assert group["targets"] == ["language_model.lm_head"]


@pytest.mark.parametrize("choice", [None, "BF16", "PASSTHROUGH"])
def test_source_precision_head_with_body_and_experts(tmp_path, monkeypatch, choice):
    plan = {} if choice is None else {HEAD: choice}
    if choice == "BF16":
        plan[STACK] = {"grid": "E4M3", "q256": 1024}
    hidden = HIDDEN if STACK in plan else 32
    names = [HEAD, BODY, *(f"{STACK}.0.{role}_proj.weight" for role in ("gate", "up", "down"))]
    rng = torch.Generator().manual_seed(11)
    tensors = {name: torch.randn(hidden, hidden, generator=rng).bfloat16() for name in names}
    src = _write(tmp_path, tensors, config(vocab=hidden, hidden=hidden))
    _declare_fixture_geometry(monkeypatch, hidden=hidden)
    out = run_export(src, monkeypatch, plan)
    written = load_file(str(out / "model.safetensors"))
    assert written[HEAD].dtype == torch.bfloat16 and torch.equal(written[HEAD], tensors[HEAD])
    assert "lm_head.wire_bytes" not in written
    assert BODY.removesuffix(".weight") + ".wire_bytes" in written
    quant = json.loads((out / "config.json").read_text())["quantization_config"]
    assert "lm_head" in quant["ignore"]
    targets = [target for group in quant["config_groups"].values() for target in group["targets"]]
    assert "lm_head" not in targets
    assert (STACK in targets) == (STACK in plan)
    for name in tensors:
        if name.startswith(STACK + "."):
            if STACK in plan:
                assert name not in written and name.removesuffix(".weight") + ".wire" in written
            else:
                assert torch.equal(written[name], tensors[name])


@pytest.mark.parametrize(("shape", "top", "text", "name", "choice", "reason"), [
    (None, {}, {}, HEAD, CHOICE, "missing"),
    ((128, 32, 1), {}, {}, HEAD, CHOICE, "rank"),
    ((128, 32), {"tie_word_embeddings": True}, {}, HEAD, CHOICE, "tie_word_embeddings"),
    ((128, 32), {}, {"tie_word_embeddings": True}, HEAD, CHOICE, "tie_word_embeddings"),
    ((128, 32), {"tie_word_embeddings": None}, {"tie_word_embeddings": None}, HEAD, CHOICE, "tie_word_embeddings"),
    ((64, 32), {}, {}, HEAD, CHOICE, "vocab_size"),
    ((128, 16), {}, {}, HEAD, CHOICE, "hidden_size"),
    ((96, 32), {}, {"vocab_size": 96}, HEAD, CHOICE, "pad"),
    ((128, 32), {}, {}, HEAD, {**CHOICE, "grid": "BF16"}, "TESSERA_BF16"),
    ((128, 32), {}, {}, HEAD, {**CHOICE, "grid": "E2M1x2"}, "TESSERA_NVFP4"),
    ((128, 32), {}, {}, HEAD, {**CHOICE, "q256": 2049}, "2049"),
    ((128, 32), {"architectures": ["OtherForCausalLM"]}, {}, HEAD, CHOICE, "architecture"),
    ((128, 32), {"architectures": ["Qwen3ForCausalLM"]}, {}, HEAD, CHOICE, "architecture"),
    ((128, 32), {}, {}, "other.weight", CHOICE, "other.weight"),
], ids=["missing", "rank", "tie-top", "tie-text", "tie-missing", "rows", "columns", "padded",
        "bf16-wire", "nvfp4", "rung", "architecture", "censused-non-glm", "unknown"])
def test_refuses_invalid_head_before_writing(tmp_path, monkeypatch, shape, top, text, name, choice, reason):
    source = config()
    for key, value in top.items():
        if value is None:
            source.pop(key, None)
        else:
            source[key] = value
    for key, value in text.items():
        if value is None:
            source["text_config"].pop(key, None)
        else:
            source["text_config"][key] = value
    tensors = {BODY: torch.ones(32, 32)}
    if shape is not None:
        tensors[HEAD] = torch.ones(shape)
    src = _write(tmp_path, tensors, source)
    with pytest.raises(SystemExit) as refusal:
        run_export(src, monkeypatch, {name: choice}, "--allow-unserveable", "--allow-unrouted")
    assert name in str(refusal.value) and reason in str(refusal.value)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("extra", [HEAD, "language_model.lm_head.weight", "language_model.lm_head.wire_bytes"])
def test_refuses_two_sources_for_the_same_head(tmp_path, monkeypatch, extra):
    head = torch.ones(128, 32, dtype=torch.bfloat16)
    src = _write(tmp_path, {HEAD: head}, config())
    save_file({extra: head}, str(src / "second.safetensors"))
    with pytest.raises(SystemExit, match="lm_head") as refusal:
        run_export(src, monkeypatch, {HEAD: CHOICE})
    assert extra in str(refusal.value)
    assert not (tmp_path / "out").exists()
