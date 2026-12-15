"""The output head in the producer projection and on the serving wire."""
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
import json
from shutil import copyfile, copytree
import sys
from types import SimpleNamespace

import pytest

from _serving_wire import inline_unit, legacy_export

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file

from export_serving_support import HIDDEN, PART_ARGV, STACK, _config, _declare_fixture_geometry, _write
from reuse_authority_fixture import PATH as AUTHORITY_PATH
from tessera import cached_unit, export_serving as export
from tessera.compact_prep import require_compact_cut
from tessera.errors import GrammarError
from tessera.fused import pack_fused, parse_fused
from tessera.manifest import RotationState
from tessera.shared_alphabet import checkpoint_tables
from tessera.serving import contract as serving_contract
from tessera.serving.contract import (
    PAYLOAD_FAMILY_BY_ROUTE, construction_entry, validate_serving_contract, vllm_module_name,
)
from tessera.serving.head_route import require_head_geometry
from tessera.serving.scheme import parse_compact_blob_for_scheme, parse_tessera_blob_for_scheme, validate_tessera_scheme
from tessera.serving_parts import (
    consumed_input_content, merge_serving_parts, sha256_file, source_identity, source_part_identity, validate_serving_part,
    wire_input_scale_key,
)
from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact

HEAD = "lm_head.weight"
QWEN4 = "Qwen4MoeForConditionalGeneration"
RUNTIME_HEAD = "language_model.lm_head.weight"
EMBED = "model.language_model.embed_tokens.weight"
BODY = "model.language_model.layers.0.mlp.down_proj.weight"
CHOICE = {"grid": "E4M3", "q256": 768}
BF16_CHOICE = {"grid": "BF16", "q256": 1024}
T4_CHOICE = {"grid": "E2M1x2", "q256": 896}
FUSED_VALUE_LANE = "tessera_routed_fused_value"
RDNA_BF16_LANE = "tessera_rdna_regdirect_bf16_"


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
    plan_path.write_text(plan if isinstance(plan, str) else json.dumps(plan))
    monkeypatch.setattr("sys.argv", ["export", str(src), str(out), "--device", "cpu",
                                     "--grid", grid, "--q256", "1024", "--no-verify",
                                     "--plan-json", str(plan_path), *args])
    with monkeypatch.context() as patch:
        patch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
        patch.setattr(export, "encode_linears_planes", partial(export.encode_linears_planes, scale_refit=0))
        export.main()
    return out


def qwen4_source(root, rows, cols, **other):
    source = config(rows, cols)
    source["architectures"] = [QWEN4]
    return _write(root, {HEAD: torch.ones(rows, cols, dtype=torch.bfloat16), **other}, source)


@pytest.mark.parametrize("document, key, error", [
    ("config", "tie_word_embeddings", ValueError),
    ("plan", HEAD, SystemExit),
    ("index", HEAD, ValueError),
])
def test_direct_head_export_rejects_duplicate_json_keys(tmp_path, monkeypatch, document, key, error):
    src = qwen4_source(tmp_path, 64, 32)
    plan = {HEAD: CHOICE}
    if document == "config":
        path = src / "config.json"
        path.write_text('{"tie_word_embeddings": true,' + path.read_text()[1:])
    elif document == "plan":
        plan = '{"lm_head.weight": "PASSTHROUGH",' + json.dumps(plan)[1:]
    else:
        (src / "model.safetensors.index.json").write_text(
            '{"weight_map": {"lm_head.weight": "missing.safetensors",'
            '"lm_head.weight": "model.safetensors"}}')
    with pytest.raises(error, match=f"duplicate JSON object key: {key}"):
        run_export(src, monkeypatch, plan, "--layers", "0")
    assert not (tmp_path / "out").exists()


def head_part(src, choice, *args, grid="E4M3", legacy=False):
    if choice == T4_CHOICE:
        scales = src.parent / "scales.safetensors"
        save_file({"lm_head.input_global_scale": torch.tensor([0.25])}, str(scales))
        args += ("--input-scales", str(scales))
    with pytest.MonkeyPatch.context() as patch:
        if legacy:
            legacy_export(patch)
        # These parts are edited and re-stamped by sha256 to reach the head checks (tessera#3157).
        return run_export(src, patch, {HEAD: choice}, "--layers", "0", *PART_ARGV, "--verify-digests",
                          *args, grid=grid)


def merge_control(part, src):
    validate_serving_part(part, src, partition=(0, 1))
    return merge_serving_parts([part], part.parent / "control", src)


def assert_part_refused(parts, src, merged, reason):
    with pytest.raises(ValueError, match=reason):
        validate_serving_part(parts[0], src, partition=(0, len(parts)))
    with pytest.raises(ValueError, match=reason):
        merge_serving_parts(parts, merged, src)
    assert not merged.exists()


def test_shared_dense_head_partition(tmp_path):
    src = qwen4_source(tmp_path, 64, 32)
    part = head_part(src, BF16_CHOICE)
    sidecar = part / export.SIDECAR_NAME
    assert sidecar.is_file()
    manifest = merge_control(part, src)
    assert manifest["totals"]["shared_alphabet_bytes"] == sidecar.stat().st_size
    config = json.loads((part.parent / "control" / "config.json").read_text())
    group, = config["quantization_config"]["config_groups"].values()
    record, = manifest["modules"].values()
    assert group["scheme"]["tp_axis"] == record["tp_axis"] == "column"
    config_path = part / "tessera_part_config.json"
    original = config_path.read_text()
    part_config = json.loads(original)
    owner, = part_config["quantization_config"]["config_groups"].values()
    del owner["scheme"]["tp_axis"]
    config_path.write_text(json.dumps(part_config))
    assert_part_refused([part], src, tmp_path / "axis", "tp_axis")
    config_path.write_text(original)
    sidecar.write_bytes(sidecar.read_bytes() + b"x")
    assert_part_refused([part], src, tmp_path / "corrupt", "shared_alphabets record")
    sidecar.unlink()
    path = part / "tessera_serving_manifest.json"
    record = json.loads(path.read_text())
    del record["shared_alphabets"]
    path.write_text(json.dumps(record))
    assert_part_refused([part], src, tmp_path / "broken", "must hold exactly .*missing")


@pytest.fixture(scope="module")
def bf16_head_control(tmp_path_factory):
    src = qwen4_source(tmp_path_factory.mktemp("bf16-head"), 64, 32)
    part = head_part(src, BF16_CHOICE, legacy=True)
    merge_control(part, src)
    target = RUNTIME_HEAD.removesuffix(".weight")
    key = f"{target}.wire_bytes"
    control = part.parent / "control"
    index = json.loads((control / "model.safetensors.index.json").read_text())
    blob = load_file(control / index["weight_map"][key])[key].numpy().tobytes()
    control_config = json.loads((control / "config.json").read_text())
    control_group, = control_config["quantization_config"]["config_groups"].values()
    (name, unit), = parse_tessera_blob_for_scheme(blob, control_group["scheme"], target)
    assert (name, unit.manifest.geometry.rows, unit.manifest.geometry.columns) == ("lm_head", 64, 32)
    return src, part, len(blob)


@pytest.mark.parametrize(("field", "value", "reason"), [
    pytest.param("ignore", ["language_model.lm_head"],
                 r"quantization_config.ignore.*language_model\.lm_head", id="ignored-target"),
    pytest.param("ignore", "language_model.lm_head", r"ignore.*list of strings", id="string-ignore"),
    pytest.param("ignore", [1], r"ignore.*list of strings", id="non-string-entry"),
    pytest.param("ignore", None, r"ignore.*list of strings", id="missing-ignore"),
    pytest.param("format", None, r"quantization_config.format", id="missing-format"),
    pytest.param("research_selected_moe", {"schema": "tessera.research_selected_moe.v1",
                 "max_experts_per_chunk": 3, "decode_backend": "torch", "expected_tensor_parallel_size": 1},
                 "research_selected_moe disagrees with sealed export identity", id="unsealed-research-config"),
])
def test_qwen4_head_rejects_invalid_part_config(tmp_path, bf16_head_control, field, value, reason):
    src, control, _ = bf16_head_control
    part = copytree(control, tmp_path / "part")
    validate_serving_part(part, src, partition=(0, 1))
    path = part / "tessera_part_config.json"
    config = json.loads(path.read_text())
    qconfig = config["quantization_config"]
    if value is None:
        del qconfig[field]
    else:
        qconfig[field] = value
    path.write_text(json.dumps(config))
    assert_part_refused([part], src, tmp_path / "merged", reason)


@pytest.mark.parametrize(("field", "value"), [
    ("tp_agnostic", 1),
    ("schema_minor", True),
    ("schema_minor", 7.0),
    ("schema_minor", -1),
    ("format", None),
    ("format", ""),
    ("format", " "),
])
def test_part_rejects_invalid_json_carrier(tmp_path, bf16_head_control, field, value):
    src, control, _ = bf16_head_control
    part = copytree(control, tmp_path / "part")
    path = part / "tessera_part_config.json"
    config = json.loads(path.read_text())
    qconfig = config["quantization_config"]
    assert type(qconfig.pop("tp_agnostic")) is bool
    assert type(qconfig.pop("schema_minor")) is int
    path.write_text(json.dumps(config))
    merge_control(part, src)
    merged = json.loads((tmp_path / "control" / "config.json").read_text())["quantization_config"]
    assert {"schema_minor", "tp_agnostic"}.isdisjoint(merged)

    qconfig[field] = value
    path.write_text(json.dumps(config))
    assert_part_refused([part], src, tmp_path / "merged", rf"quantization_config\.{field}")


@pytest.mark.parametrize(("filename", "key", "shadow"), [
    ("tessera_part_config.json", "ignore", ["language_model.lm_head"]),
    ("model.safetensors.index.json", "weight_map", {}),
    ("config.json", "tie_word_embeddings", True),
])
def test_merge_rejects_duplicate_json_keys(tmp_path, bf16_head_control, filename, key, shadow):
    src, control, _ = bf16_head_control
    src = copytree(src, tmp_path / "source")
    part = copytree(control, tmp_path / "part")
    merge_control(part, src)
    path = (src if filename == "config.json" else part) / filename
    original = path.read_text()
    marker = json.dumps(key) + ":"
    assert marker in original
    path.write_text(original.replace(marker, marker + json.dumps(shadow) + "," + marker, 1))
    if path.parent == src:
        manifest_path = part / "tessera_serving_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        stamp = manifest["export_partition"]["identity"]["source"]
        stamp["config_sha256"] = stamp["auxiliary_sha256"][filename] = sha256_file(path)
        manifest_path.write_text(json.dumps(manifest))

    assert_part_refused([part], src, tmp_path / "merged", f"duplicate JSON object key: {key}")


@pytest.mark.parametrize(("field", "original", "changed"), [
    ("tie_word_embeddings", False, 0),
    ("test_metadata", {"flags": [True]}, {"flags": [1]}),
    ("test_metadata", {"values": [0]}, {"values": [0.0]}),
    pytest.param("test_metadata", {"values": [-0.0]}, {"values": [0.0]}, id="signed-zero"),
])
def test_part_rejects_model_config_type_drift(tmp_path, field, original, changed):
    source = config(64, 32)
    source["architectures"] = [QWEN4]
    source[field] = original
    src = _write(tmp_path, {HEAD: torch.ones(64, 32, dtype=torch.bfloat16)}, source)
    part = head_part(src, BF16_CHOICE)
    merge_control(part, src)
    path = part / "tessera_part_config.json"
    config_record = json.loads(path.read_text())
    config_record[field] = changed
    path.write_text(json.dumps(config_record))
    assert_part_refused([part], src, tmp_path / "merged", r"model config disagrees with source identity")


@pytest.mark.parametrize("carrier", ["tp_agnostic", "identity"])
def test_merge_rejects_type_drift_between_parts(tmp_path, monkeypatch, carrier):
    src = qwen4_source(tmp_path, 64, 32, **{STACK + ".0.down_proj.weight": torch.ones(32, 32)})
    parts = [
        run_export(src, monkeypatch, {HEAD: CHOICE}, "--layers", "1", "--partition", f"{rank}/2",
                   "--partition-runtime-image", "test/image@sha256:" + "a" * 64, out=tmp_path / f"part{rank}")
        for rank in range(2)
    ]
    paths, records, claims = [], [], []
    for rank, part in enumerate(parts):
        path = part / ("tessera_part_config.json" if carrier == "tp_agnostic"
                       else "tessera_serving_manifest.json")
        record = json.loads(path.read_text())
        if carrier == "tp_agnostic":
            claim = record["quantization_config"]
        else:
            claim = record["export_partition"]["identity"]["options"]
        claim[carrier] = True
        path.write_text(json.dumps(record))
        validate_serving_part(part, src, partition=(rank, 2))
        paths.append(path)
        records.append(record)
        claims.append(claim)
    merge_serving_parts(parts, tmp_path / "control", src)

    claims[1][carrier] = 1
    paths[1].write_text(json.dumps(records[1]))
    reason = r"quantization_config\.tp_agnostic" if carrier == "tp_agnostic" else "partition identity mismatch"
    with pytest.raises(ValueError, match=reason):
        merge_serving_parts(parts, tmp_path / "merged", src)
    assert not (tmp_path / "merged").exists()


def test_part_rejects_producer_receipt_type_drift(tmp_path, bf16_head_control):
    src, control, _ = bf16_head_control
    part = copytree(control, tmp_path / "part")
    path = part / "tessera_serving_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["export_partition"]["identity"]["producer"] = {"authenticated": True}
    manifest["producer"] = {"authenticated": True}
    path.write_text(json.dumps(manifest))
    merge_control(part, src)

    manifest["producer"]["authenticated"] = 1
    path.write_text(json.dumps(manifest))
    assert_part_refused([part], src, tmp_path / "merged", "producer disagrees with sealed export identity")


def test_part_rejects_consumed_plan_type_drift(tmp_path, bf16_head_control):
    src, control, _ = bf16_head_control
    part = copytree(control, tmp_path / "part")
    plan = src.parent / "plan.json"
    path = part / "tessera_serving_manifest.json"
    manifest = json.loads(path.read_text())
    options = manifest["export_partition"]["identity"]["options"]
    digest = sha256_file(plan)
    options.update(hessian_sha256=digest, producer_authority_sha256=digest, input_scales_sha256=None)
    path.write_text(json.dumps(manifest))
    assert consumed_input_content(part, plan, plan, plan)["plan_sha256"] == digest

    sealed_plan = options["plan"]
    assert type(sealed_plan[HEAD]["q256"]) is int
    sealed_plan[HEAD]["q256"] = float(sealed_plan[HEAD]["q256"])
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=r"consumed\.plan: current allocation differs"):
        consumed_input_content(part, plan, plan, plan)


@pytest.fixture(scope="module")
def declared_plan_schema_control(tmp_path_factory):
    root = tmp_path_factory.mktemp("declared-plan-schema")
    src = qwen4_source(root, 64, 32)
    hessian = root / "fit.pt"
    torch.save({"H": {"lm_head": torch.eye(32)}, "provenance": {
        "text_sha256": "a" * 64, "fit_ids_sha256": "b" * 64, "fit_tokens": 32}}, hessian)
    schema = "tessera.serving_plan.v1"
    with pytest.MonkeyPatch.context() as patch:
        part = run_export(src, patch, {"schema": schema, HEAD: CHOICE}, "--layers", "0", *PART_ARGV,
                          "--hessian", str(hessian), "--ldlq-sigma", "-1", "--refit-metric", "plain",
                          "--producer-authority", str(AUTHORITY_PATH))
    validate_serving_part(part, src, partition=(0, 1))
    return src, part, root / "plan.json", hessian, schema


@pytest.mark.parametrize("manifest_schema", ["tessera.serving_plan.v1", None, "tessera.serving_plan.v2", 1])
def test_declared_plan_schema_survives_part_completion(tmp_path, declared_plan_schema_control, manifest_schema):
    src, control, plan, hessian, schema = declared_plan_schema_control
    part = copytree(control, tmp_path / "part")
    if manifest_schema != schema:
        path = part / "tessera_serving_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["plan_schema"] = manifest_schema
        path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match=r"consumed\.plan_schema:"):
            consumed_input_content(part, plan, hessian, AUTHORITY_PATH)
        return
    assert consumed_input_content(part, plan, hessian, AUTHORITY_PATH)["plan_sha256"] == sha256_file(plan)
    manifest = merge_serving_parts([part], tmp_path / "merged", src)
    assert manifest["plan_schema"] == schema
    assert manifest["plan"] == {HEAD: CHOICE}


@pytest.mark.parametrize("choice", ["PASSTHROUGH", {"grid": "BF16", "q256": 1024.0}])
def test_part_rejects_published_plan_drift(tmp_path, bf16_head_control, choice):
    src, control, _ = bf16_head_control
    part = copytree(control, tmp_path / "part")
    path = part / "tessera_serving_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["plan"][HEAD] = choice
    path.write_text(json.dumps(manifest))
    assert_part_refused([part], src, tmp_path / "merged", "plan disagrees with sealed export identity")


def test_part_rejects_duplicate_source_index_keys(tmp_path, bf16_head_control):
    src, control, _ = bf16_head_control
    src = copytree(src, tmp_path / "source")
    part = copytree(control, tmp_path / "part")
    path = src / "model.safetensors.index.json"
    path.write_text(json.dumps({"weight_map": {HEAD: "model.safetensors"}}))
    manifest_path = part / "tessera_serving_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    auxiliary = manifest["export_partition"]["identity"]["source"]["auxiliary_sha256"]
    auxiliary[path.name] = sha256_file(path)
    manifest_path.write_text(json.dumps(manifest))
    merge_control(part, src)

    path.write_text('{"weight_map":{},"weight_map":{"lm_head.weight":"model.safetensors"}}')
    auxiliary[path.name] = sha256_file(path)
    manifest_path.write_text(json.dumps(manifest))
    assert_part_refused([part], src, tmp_path / "merged", "duplicate JSON object key: weight_map")


@pytest.fixture(scope="module")
def t4_head_control(tmp_path_factory):
    src = qwen4_source(tmp_path_factory.mktemp("t4-head"), 64, 256)
    part = head_part(src, T4_CHOICE, "--target-platform", "sm_121", legacy=True)
    control = merge_control(part, src)
    assert control["requires_lanes"] == []
    assert control["totals"]["per_rank"]["ranks"][0]["items"]["dense_static_input_scale_bytes"] == 4
    return src, part


def test_qwen4_t4_head_requires_qualified_rung_without_platform(tmp_path, monkeypatch):
    src = qwen4_source(tmp_path, 64, 256)
    scales = tmp_path / "scales.safetensors"
    save_file({"lm_head.input_global_scale": torch.tensor([0.25])}, scales)
    args = ("--layers", "0", "--input-scales", str(scales))
    qualified = run_export(src, monkeypatch, {HEAD: T4_CHOICE}, *args)
    assert "language_model.lm_head.wire_bytes" in load_file(qualified / "model.safetensors")
    out = tmp_path / "unqualified"
    with pytest.raises(SystemExit, match=r"lm_head: no qualified dense cell.*q256=768"):
        run_export(src, monkeypatch, {HEAD: {**T4_CHOICE, "q256": 768}}, *args, out=out)
    assert not out.exists()


@pytest.mark.parametrize(("weight_global", "input_global"), [
    pytest.param(16.0, 2.0**-126, id="overflow"),
    # The wire uses a 64-bit denominator. The quotient 2**-151 rounds to zero.
    pytest.param(2.0**-63, 2.0**88, id="underflow"),
])
@pytest.mark.parametrize("entry", ["export", "part-export", "validate", "merge"])
def test_qwen4_t4_head_refuses_invalid_static_ratio(
    tmp_path, monkeypatch, t4_head_control, weight_global, input_global, entry,
):
    src, control = t4_head_control
    target = RUNTIME_HEAD.removesuffix(".weight")
    wire_key = f"{target}.wire_bytes"
    scale_key = wire_input_scale_key(wire_key)
    (member,) = parse_fused(load_file(control / "model.safetensors")[wire_key].numpy().tobytes())
    parsed = parse_unit_artifact(member.blob)
    assert parsed.unit.scale_global != weight_global
    parsed.unit.scale_global = weight_global
    manifest, region, blob = build_unit_artifact(
        parsed.unit, parsed.manifest.branch.unit_id, parsed.forests,
        parsed.manifest.branch.root_q256, fixture_id=parsed.manifest.encoder_fixture_id)
    out = tmp_path / "out"
    reason = r"language_model\.lm_head.*weight_global / input_global_scale ratio.*finite positive FP32"
    if entry in ("export", "part-export"):
        src = copytree(src, tmp_path / "source")
        scales = tmp_path / "scales.safetensors"
        save_file({"lm_head.input_global_scale": torch.tensor([input_global], dtype=torch.float32)}, scales)
        monkeypatch.setattr(export, "encode_dense_role",
                            lambda *args, **kwargs: (SimpleNamespace(blob=blob), parsed.unit, parsed.forests))
        with pytest.raises(SystemExit, match=reason):
            run_export(src, monkeypatch, {HEAD: T4_CHOICE}, "--layers", "0", "--target-platform", "sm_121",
                       "--input-scales", str(scales), *(PART_ARGV if entry == "part-export" else ()), out=out)
        assert not (out / "model.safetensors").exists()
    else:
        part = copytree(control, tmp_path / "part")
        shard = part / "model.safetensors"
        packed = pack_fused([(member.name, manifest.geometry.rows, blob)])
        replace_head_wire(part, packed, len(region), len(blob))
        tensors = load_file(shard)
        tensors[scale_key] = torch.tensor([input_global], dtype=torch.float32)
        save_file(tensors, shard)
        path = part / "tessera_serving_manifest.json"
        receipt = json.loads(path.read_text())
        receipt["modules"][target]["input_global_scale"] = input_global
        receipt["export_partition"]["output_sha256"][shard.name] = sha256_file(shard)
        path.write_text(json.dumps(receipt))
        with pytest.raises(ValueError, match=reason):
            if entry == "validate":
                validate_serving_part(part, src, partition=(0, 1))
            else:
                merge_serving_parts([part], out, src)
        assert not out.exists()


@pytest.fixture
def qwen4_bf16_head(tmp_path):
    return qwen4_source(tmp_path, 64, 32)


def test_projection_requires_the_exact_selected_source_name(tmp_path):
    weight = torch.ones(128, 32, dtype=torch.bfloat16)
    src = _write(tmp_path, {HEAD: weight, EMBED: weight.clone(), BODY: weight.clone()}, config())
    assert export.quantizable(src)[1] == {BODY: (128, 32)}
    assert export.quantizable(src, selected={EMBED})[1] == {BODY: (128, 32)}
    with pytest.raises(SystemExit, match="language_model.lm_head.weight"):
        export.quantizable(src, selected={RUNTIME_HEAD})
    assert export.quantizable(src, selected={HEAD})[1:] == ({BODY: (128, 32), HEAD: (128, 32)}, {}, {})
    assert export.body_layer(HEAD) is None


@pytest.mark.parametrize(("architecture", "name", "grid", "q256", "family"), [
    ("Glm5NextForConditionalGeneration", HEAD, "E4M3", 768, "TESSERA_FP8"),
    (QWEN4, HEAD, "E4M3", 768, "TESSERA_FP8"),
    (QWEN4, RUNTIME_HEAD, "E4M3", 768, "TESSERA_FP8"),
    ("Glm5NextForConditionalGeneration", HEAD, "BF16", BF16_CHOICE["q256"], "TESSERA_BF16"),
    ("Glm5NextForConditionalGeneration", HEAD, "E2M1x2", 896, "TESSERA_NVFP4"),
], ids=["glm-t8", "qwen4-t8", "qwen4-prefixed-t8", "glm-t16", "glm-t4"])
def test_selected_head_wire_matches_the_plan_and_reader(
        tmp_path, monkeypatch, architecture, name, grid, q256, family):
    hidden = 256 if grid == "E2M1x2" else 32
    source = config(hidden=hidden)
    source["architectures"] = [architecture]
    source["text_config"]["num_nextn_predict_layers"] = 1
    head = torch.arange(128 * hidden).reshape(128, hidden).sin().bfloat16()
    tensors = {EMBED: -head, BODY: torch.ones(32, 32, dtype=torch.bfloat16)}
    src = _write(tmp_path, tensors, source)
    save_file({name: head}, str(src / "head.safetensors"))
    encoded = []
    encode = export.encode_linear_planes

    def encode_head(weight, **options):
        assert options["name"] == name
        assert torch.equal(weight, head)
        result = encode(weight, **options)
        encoded.append(result[0].blob)
        return result

    monkeypatch.setattr(export, "encode_linear_planes", encode_head)
    choice = {"grid": grid, "q256": q256}
    extra = ()
    if grid == "E2M1x2":
        scales = tmp_path / "scales.safetensors"
        save_file({name.removesuffix(".weight") + ".input_global_scale": torch.tensor([0.25])}, str(scales))
        extra = ("--input-scales", str(scales))
    twin = tmp_path / "twin"
    if grid == "BF16":
        extra = ("--stock-twin", str(twin))
    plan = {name: choice}
    out = run_export(src, monkeypatch, plan, "--layers", "0", *extra, grid="BF16")

    config_block = json.loads((out / "config.json").read_text())["quantization_config"]
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    files = {shard: load_file(str(out / shard)) for shard in ("model.safetensors", "head.safetensors")}
    keys = [key for shard in files.values() for key in shard]
    census = construction_entry(source["architectures"])
    prefix = vllm_module_name(census, name).removesuffix(".weight")
    assert prefix == "language_model.lm_head"
    wire_key, = [key for key in keys if key.endswith(".wire_bytes")]
    assert vllm_module_name(census, wire_key) == prefix + ".wire_bytes"
    sidecars = [wire_input_scale_key(wire_key)] if grid == "E2M1x2" else []
    assert sorted(keys) == sorted([*tensors, wire_key, *sidecars])
    if sidecars:
        assert files[index[sidecars[0]]][sidecars[0]].item() == 0.25
    assert index == {key: filename for filename, shard in files.items() for key in shard}
    for key, weight in tensors.items():
        assert torch.equal(files[index[key]][key], weight)
    assert config_block["ignore"] == sorted([EMBED.removesuffix(".weight"), BODY.removesuffix(".weight")])
    group, = config_block["config_groups"].values()
    target, = group["targets"]
    assert vllm_module_name(census, target) == prefix
    scheme = group["scheme"]
    assert scheme["structure"] == "dense" and scheme["family"] == family
    assert scheme["roles"] == [["lm_head", 128]]
    assert scheme["tp_axis"] == manifest["modules"][target]["tp_axis"] == "column"
    assert validate_tessera_scheme(scheme, target)["tp_axis"] == "column"
    with pytest.raises(ValueError, match="tp_axis"):
        validate_tessera_scheme(dict(scheme, tp_axis="row"), target)
    blob = files[index[wire_key]][wire_key].numpy().tobytes()
    assert [inline_unit(out, member) for member in parse_fused(blob)] == encoded
    require_head_geometry(scheme, prefix, SimpleNamespace(
        org_vocab_size=128, num_embeddings_padded=128, num_embeddings=128))
    (role, unit), = parse_tessera_blob_for_scheme(blob, scheme, prefix, shared_tables=checkpoint_tables(out))
    assert (role, unit.grid.name) == ("lm_head", grid)
    assert unit.manifest.branch.root_q256 == q256 * unit.grid.arity
    assert (unit.manifest.geometry.rows, unit.manifest.geometry.columns) == head.shape
    assert manifest["plan"] == plan
    record = manifest["modules"][target]
    member, = record["roles"]
    assert (member["tensor"], member["grid"], member["q256"]) == (name, grid, q256)
    totals = manifest["totals"]
    assert record["container_bytes"] == scheme["wire_bytes"] == len(blob)
    assert totals["on_disk_bytes"] == len(blob) + (out / export.SIDECAR_NAME).stat().st_size
    assert totals["quantized_params"] == head.numel()
    assert totals["passthrough_bytes"] == sum(w.nbytes for w in tensors.values())
    rank, = totals["per_rank"]["ranks"]
    assert rank["items"]["dense_static_input_scale_bytes"] == sum(files[index[key]][key].nbytes for key in sidecars)
    assert rank["items"]["mtp_draft_embed_head_duplicate_bytes"] == (
        head.nbytes + tensors[EMBED].nbytes if export.mtp_draft_duplicates_vocabulary(source) else 0)
    if grid == "BF16":
        assert "quantization_config" not in json.loads((twin / "config.json").read_text())
        weight = load_file(str(twin / "head.safetensors"))[name]
        assert weight.dtype == torch.bfloat16 and weight.shape == head.shape
    if architecture == QWEN4 and name == HEAD:
        inputs = cached_unit.encoding_input_identity(head, name, export.grid_for(grid), q256)
        bundle = tmp_path / "bundle.json"
        filename = "head.wire"
        (tmp_path / filename).write_bytes(encoded[0])
        bundle.write_text(json.dumps({"schema": cached_unit.CACHE_SCHEMA, "source": source_identity(src),
                                     "units": {inputs["unit"]: cached_unit.make_unit_record(
                                         encoded[0], inputs, filename=filename)}}))
        monkeypatch.setattr(export, "encode_dense_role", lambda *a, **kw: pytest.fail("cache encoded a role"))
        cached = run_export(src, monkeypatch, plan, "--layers", "0", "--cached-units", str(bundle),
                            grid="BF16", out=tmp_path / "cached")
        assert torch.equal(load_file(str(cached / "head.safetensors"))[wire_key], files[index[wire_key]][wire_key])


@pytest.mark.parametrize("architecture", ["Glm5NextForConditionalGeneration", QWEN4])
def test_selected_head_compressed_stock_twin_is_refused(tmp_path, monkeypatch, architecture):
    head = torch.ones(128, 32, dtype=torch.bfloat16)
    source = config()
    source["architectures"] = [architecture]
    src = _write(tmp_path, {HEAD: head, BODY: torch.ones(32, 32, dtype=torch.bfloat16)}, source)
    twin = tmp_path / "twin"
    monkeypatch.setattr(export, "encode_linear_planes",
                        lambda *a, **kw: pytest.fail("stock twin reached encode for unattested lm_head"))
    with pytest.raises(SystemExit) as caught:
        run_export(src, monkeypatch, {HEAD: CHOICE}, "--layers", "0", "--stock-twin", str(twin), grid="BF16")
    message = str(caught.value)
    for detail in ("lm_head", "ParallelLMHead", "unattested", "dotted"):
        assert detail in message
    assert not twin.exists() and not (tmp_path / "out").exists()
    out = run_export(src, monkeypatch, {}, "--layers", "0", "--stock-twin", str(twin), grid="BF16")
    for directory in (out, twin):
        assert torch.equal(load_file(str(directory / "model.safetensors"))[HEAD], head)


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


@pytest.mark.parametrize("architecture", ["Glm5NextForConditionalGeneration", QWEN4])
def test_partition_zero_owns_the_head_wire(tmp_path, monkeypatch, architecture):
    source = config(64, 16)
    source["architectures"] = [architecture]
    src = _write(tmp_path, {HEAD: torch.ones(64, 16, dtype=torch.bfloat16),
                            STACK + ".0.down_proj.weight": torch.ones(32, 32)}, source)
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

    foreign_config_path = part1 / "tessera_part_config.json"
    foreign_config = json.loads(foreign_config_path.read_text())
    foreign_config["quantization_config"]["ignore"].extend(group["targets"])
    foreign_config_path.write_text(json.dumps(foreign_config))
    validate_serving_part(part1, src, partition=(1, 2))
    with pytest.raises(ValueError, match="a merged target is also declared ignored"):
        merge_serving_parts([part0, part1], tmp_path / "conflicting", src)
    assert not (tmp_path / "conflicting").exists()


@pytest.fixture(scope="module")
def sealed_plan_head_parts(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("unsealed-head-plan")
    source = config(64, 32)
    source["architectures"] = [QWEN4]
    other = BODY.replace("layers.0", "layers.1")
    head = torch.ones(64, 32, dtype=torch.bfloat16)
    src = _write(tmp_path, {HEAD: head, other: -head}, source)
    args = ("--layers", "0", "--partition-runtime-image", "test/image@sha256:" + "a" * 64)
    with pytest.MonkeyPatch.context() as patch:
        selected = run_export(src, patch, {HEAD: CHOICE}, *args, "--partition", "0/2",
                              out=tmp_path / "selected")
        empty = run_export(src, patch, {}, *args, "--partition", "1/2", out=tmp_path / "empty")
    validate_serving_part(selected, src, partition=(0, 2))
    validate_serving_part(empty, src, partition=(1, 2))
    return src, selected, empty


def test_partition_refuses_head_omitted_from_sealed_plan(tmp_path, sealed_plan_head_parts):
    src, control, empty = sealed_plan_head_parts
    selected = copytree(control, tmp_path / "selected")
    path = selected / "tessera_serving_manifest.json"
    manifest = json.loads(path.read_text())
    receipt = json.loads((empty / path.name).read_text())
    manifest["export_partition"]["identity"]["options"] = receipt["export_partition"]["identity"]["options"]
    manifest["plan_sha256"] = receipt["plan_sha256"]
    path.write_text(json.dumps(manifest))
    assert_part_refused([selected, empty], src, tmp_path / "merged", r"lm_head\.weight: .*sealed plan")


@pytest.fixture(scope="module")
def head_admission_parts(tmp_path_factory):
    controls = []
    for rows, choice, platform in ((64, BF16_CHOICE, ()), (128, BF16_CHOICE, ()),
                                   (64, CHOICE, ("--target-platform", "sm_121"))):
        src = qwen4_source(tmp_path_factory.mktemp("head-admission"), rows, 32)
        part = head_part(src, choice, "--allow-unserveable", *platform)
        merge_control(part, src)
        controls.append((src, part))
    return controls


@pytest.mark.parametrize(("defect", "reason"), [
    ("geometry", r"lm_head.*128.*64"),
    ("tie-top", r"lm_head.*tie_word_embeddings"),
    ("tie-text", r"lm_head.*tie_word_embeddings"),
    ("platform", r"lm_head.*no qualified dense cell on sm_86.*q256=768"),
])
def test_partition_refuses_head_rejected_by_export(tmp_path, head_admission_parts, defect, reason):
    geometry, (_, donor), platform = head_admission_parts
    source, control = geometry if defect == "geometry" else platform
    src = copytree(source, tmp_path / "src")
    part = copytree(control, tmp_path / "part")

    manifest_path = part / "tessera_serving_manifest.json"
    part_config_path = part / "tessera_part_config.json"
    manifest = json.loads(manifest_path.read_text())
    part_config = json.loads(part_config_path.read_text())
    stamp = manifest["export_partition"]
    if defect == "geometry":
        donor_manifest = json.loads((donor / manifest_path.name).read_text())
        manifest["modules"] = donor_manifest["modules"]
        stamp["output_sha256"] = donor_manifest["export_partition"]["output_sha256"]
        part_config["quantization_config"] = json.loads(
            (donor / part_config_path.name).read_text())["quantization_config"]
        copyfile(donor / "model.safetensors", part / "model.safetensors")
    elif defect == "platform":
        stamp["identity"]["options"]["target_platform"] = manifest["target_platform"] = "sm_86"
    else:
        config_path = src / "config.json"
        source = json.loads(config_path.read_text())
        for record in (source, part_config):
            block = record if defect == "tie-top" else record["text_config"]
            block["tie_word_embeddings"] = True
        config_path.write_text(json.dumps(source))
        stamp["identity"]["source"] = source_part_identity(src)
    manifest_path.write_text(json.dumps(manifest))
    part_config_path.write_text(json.dumps(part_config))

    assert_part_refused([part], src, tmp_path / "rejected", reason)


def test_standalone_validates_qwen4_t4_head(tmp_path, monkeypatch, t4_head_control):
    src, control = t4_head_control
    part = copytree(control, tmp_path / "part")
    spec = spec_from_file_location("standalone_serving_parts", export.__file__.replace(
        "export_serving.py", "serving_parts.py"))
    standalone = module_from_spec(spec)
    for name in tuple(sys.modules):
        if name == "tessera" or name.startswith("tessera."):
            monkeypatch.setitem(sys.modules, name, None)
    spec.loader.exec_module(standalone)
    assert standalone.validate_serving_part(part, src, partition=(0, 1))["manifest_sha256"] == (
        sha256_file(part / "tessera_serving_manifest.json"))
    standalone.merge_serving_parts([part], tmp_path / "merged", src)
    assert (tmp_path / "merged" / "config.json").is_file()


def test_partition_refuses_bias_as_head_weight(tmp_path, bf16_head_control):
    source, control, _ = bf16_head_control
    src = copytree(source, tmp_path / "src")
    out = copytree(control, tmp_path / "part")

    bias = "lm_head.bias"
    save_file({bias: torch.zeros(64, dtype=torch.bfloat16)}, str(src / "model.safetensors"))
    plan_path = tmp_path / "plan.json"
    plan = {bias: BF16_CHOICE}
    plan_path.write_text(json.dumps(plan))
    manifest_path = out / "tessera_serving_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    part = manifest["export_partition"]
    part["source_tensors"] = [bias]
    part["identity"]["source"] = source_part_identity(src)
    part["identity"]["options"].update(plan=plan, plan_sha256=sha256_file(plan_path))
    manifest["plan_sha256"] = part["identity"]["options"]["plan_sha256"]
    module, = manifest["modules"].values()
    role, = module["roles"]
    role["tensor"] = bias
    manifest_path.write_text(json.dumps(manifest))

    assert_part_refused([out], src, tmp_path / "merged", r"lm_head\.bias: .*LM head.*\.weight")


@pytest.mark.parametrize(("field", "original", "value", "reason"), [
    pytest.param("q256", BF16_CHOICE["q256"], 832, r"lm_head\.weight: .*scheme q256", id="q256"),
    pytest.param("grid", BF16_CHOICE["grid"], "E4M3", r"lm_head\.weight: .*scheme grid", id="grid"),
    pytest.param("structure", "dense", "embedding_gather",
                 r"language_model\.lm_head.*structure.*embedding_gather.*dense", id="embedding_gather"),
    pytest.param("roles", [["lm_head", 64]], [], r"language_model\.lm_head.*roles", id="roles"),
    pytest.param("columns", 32, 33, r"language_model\.lm_head.*columns", id="columns"),
    pytest.param("roles", [["lm_head", 64]], [["other", 64]],
                 r"language_model\.lm_head.*container holds roles", id="role-name"),
    pytest.param("wire_bytes", None, 1, r"language_model\.lm_head.*wire_bytes", id="wire-bytes"),
])
def test_partition_refuses_head_config_mismatch(tmp_path, bf16_head_control, field, original, value, reason):
    src, control, blob_bytes = bf16_head_control
    out = copytree(control, tmp_path / "part")

    cfg_path = out / "tessera_part_config.json"
    cfg = json.loads(cfg_path.read_text())
    group, = cfg["quantization_config"]["config_groups"].values()
    assert group["scheme"][field] == (blob_bytes if field == "wire_bytes" else original)
    group["scheme"][field] = value
    cfg_path.write_text(json.dumps(cfg))

    assert_part_refused([out], src, tmp_path / "merged", reason)


@pytest.mark.parametrize(("field", "value", "reason"), [
    pytest.param("structure", "embedding_gather", r"structure.*embedding_gather.*dense", id="structure"),
    pytest.param("input_global_scale", 8.0, r"manifest input_global_scale.*stored", id="manifest-scale"),
    pytest.param("input_global_scale", True, r"manifest input_global_scale.*stored", id="manifest-bool"),
    pytest.param("input_global_scale", 0.25000000000000006, r"manifest input_global_scale.*stored",
                 id="manifest-rounded-scale"),
    pytest.param("stored", [0.0], r"trellis_input_global_scale.*finite positive", id="stored-zero"),
    pytest.param("stored", [1], r"trellis_input_global_scale.*F32", id="stored-dtype"),
    pytest.param("stored", [[0.25]], r"trellis_input_global_scale.*shape", id="stored-shape"),
])
def test_partition_refuses_t4_head_mismatch(tmp_path, t4_head_control, field, value, reason):
    src, control = t4_head_control
    out = copytree(control, tmp_path / "part")

    path = out / "tessera_serving_manifest.json"
    manifest = json.loads(path.read_text())
    target = RUNTIME_HEAD.removesuffix(".weight")
    if field == "stored":
        key = wire_input_scale_key(f"{target}.wire_bytes")
        index = json.loads((out / "model.safetensors.index.json").read_text())
        shard = out / index["weight_map"][key]
        tensors = load_file(shard)
        assert tensors[key].item() == 0.25
        tensors[key] = torch.tensor(value)
        save_file(tensors, shard)
        manifest["export_partition"]["output_sha256"][shard.name] = sha256_file(shard)
    else:
        manifest["modules"][target][field] = value
    path.write_text(json.dumps(manifest))

    assert_part_refused([out], src, tmp_path / "merged", rf"language_model\.lm_head.*{reason}")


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
    ((128, 32), {"architectures": [QWEN4], "tie_word_embeddings": True}, {}, HEAD, CHOICE, "tie_word_embeddings"),
    ((128, 32), {"architectures": [QWEN4], "tie_word_embeddings": None},
     {"tie_word_embeddings": None}, HEAD, CHOICE, "tie_word_embeddings"),
    ((96, 32), {"architectures": [QWEN4]}, {"vocab_size": 96}, HEAD, CHOICE, "pad"),
    ((128, 32), {}, {}, HEAD, {**CHOICE, "q256": 2049}, "2049"),
    ((128, 32), {"architectures": ["OtherForCausalLM"]}, {}, HEAD, CHOICE, "architecture"),
    ((128, 32), {}, {}, "other.weight", CHOICE, "other.weight"),
], ids=["missing", "rank", "tie-top", "tie-text", "tie-missing", "rows", "columns", "padded",
        "qwen4-tie-top", "qwen4-tie-missing", "qwen4-padded", "rung", "architecture", "unknown"])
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
@pytest.mark.parametrize("indexed", [False, True], ids=["unindexed", "indexed"])
def test_refuses_two_sources_for_the_same_head(tmp_path, monkeypatch, extra, indexed):
    head = torch.ones(128, 32, dtype=torch.bfloat16)
    src = _write(tmp_path, {HEAD: head}, config())
    save_file({extra: head, "other.weight": head.clone()}, str(src / "second.safetensors"))
    if indexed:
        (src / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {HEAD: "model.safetensors", "other.weight": "second.safetensors"},
        }))
    with pytest.raises(SystemExit, match="lm_head") as refusal:
        run_export(src, monkeypatch, {HEAD: CHOICE})
    assert extra in str(refusal.value)
    assert not (tmp_path / "out").exists()


def test_refuses_source_scale_mapped_to_selected_t4_head(tmp_path, monkeypatch):
    stale = "lm_head.trellis_input_global_scale"
    src = _write(tmp_path, {HEAD: torch.ones(64, 256, dtype=torch.bfloat16),
                            stale: torch.tensor([3.0])}, config(64, 256))
    donor = tmp_path / "scales.safetensors"
    save_file({"lm_head.input_global_scale": torch.tensor([0.25])}, str(donor))
    with pytest.raises(SystemExit, match=stale):
        run_export(src, monkeypatch, {HEAD: {"grid": "E2M1x2", "q256": 896}},
                   "--layers", "0", "--input-scales", str(donor), grid="BF16")
    assert not (tmp_path / "out").exists()


def test_selected_t4_head_cannot_override_activation_admission(tmp_path, monkeypatch):
    source = config(64, 256)
    source["architectures"] = [QWEN4]
    src = _write(tmp_path, {HEAD: torch.ones(64, 256, dtype=torch.bfloat16)}, source)
    operator = "e2m1_group16_ue4m3_dynamic_t2"
    plan = {HEAD: {"grid": "E2M1x2", "q256": 896, "activation_contract": operator}}
    with pytest.raises(SystemExit, match=rf"language_model\.lm_head: .*admits activation_contract '{operator}'"):
        run_export(src, monkeypatch, plan, "--layers", "0", "--target-platform", "sm_121",
                   "--allow-unserveable", grid="BF16")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(("platform", "flags"), [
    pytest.param("sm_86", (), id="unqualified"),
    pytest.param("sm_86", ("--allow-unserveable",), id="unqualified-with-override"),
    pytest.param("sm_121", (), id="qualified"),
    pytest.param(None, (), id="no-target"),
])
def test_selected_qwen4_head_requires_qualified_dense_cell(tmp_path, monkeypatch, platform, flags):
    src = qwen4_source(tmp_path, 64, 32)
    args = ("--layers", "0", "--target-platform", platform) if platform else ("--layers", "0")
    if platform == "sm_86":
        with pytest.raises(SystemExit, match=r"language_model\.lm_head: .*sm_86.*q256=768"):
            run_export(src, monkeypatch, {HEAD: CHOICE}, *args, *flags)
        assert not (tmp_path / "out").exists()
    else:
        out = run_export(src, monkeypatch, {HEAD: CHOICE}, *args, *flags)
        manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
        assert manifest.get("target_platform") == platform
        assert list(manifest["modules"]) == [RUNTIME_HEAD.removesuffix(".weight")]


HEAD_LANES = [
    pytest.param(BF16_CHOICE, "tessera_regdirect_routed", False, id="t16-regdirect"),
    pytest.param(BF16_CHOICE, FUSED_VALUE_LANE, True, id="t16-fused-value"),
    pytest.param(BF16_CHOICE, RDNA_BF16_LANE, False, id="t16-rdna"),
    pytest.param(T4_CHOICE, "tessera_routed_fused_e2m1", True, id="t4-fused-e2m1"),
]


@pytest.mark.parametrize(("choice", "lane", "compatible", "platform"), [
    *(pytest.param(*case.values, ("--target-platform", "sm_121"), id=case.id) for case in HEAD_LANES),
    pytest.param(BF16_CHOICE, RDNA_BF16_LANE, False, (), id="t16-rdna-no-platform"),
    pytest.param(BF16_CHOICE, FUSED_VALUE_LANE, True, (), id="t16-fused-value-no-platform"),
])
def test_qwen4_head_export_requires_compatible_lane(tmp_path, monkeypatch, choice, lane, compatible, platform):
    rows, cols = 248_320, 2048
    source = config(rows, cols)
    source["architectures"] = [QWEN4]
    src = _write(tmp_path, {}, source)
    size = rows * cols * 2
    header = json.dumps({HEAD: {"dtype": "BF16", "shape": [rows, cols],
                                "data_offsets": [0, size]}}).encode()
    with (src / "model.safetensors").open("wb") as shard:
        shard.write(len(header).to_bytes(8, "little") + header)
        shard.truncate(8 + len(header) + size)
    scales = tmp_path / "scales.safetensors"
    save_file({"lm_head.input_global_scale": torch.tensor([0.25])}, str(scales))

    class Admitted(Exception):
        pass

    def stop_before_output(*args, **kwargs):
        raise Admitted

    monkeypatch.setattr(export, "claim_export_outputs", stop_before_output)
    reason = (rf"{lane}.*TESSERA_BF16.*dense" if platform else
              rf"no qualified dense cell.*q256=1024.*{lane}")
    refusal = pytest.raises(Admitted) if compatible else pytest.raises(
        SystemExit, match=rf"language_model\.lm_head: .*{reason}")
    with refusal:
        run_export(src, monkeypatch, {HEAD: choice}, "--layers", "0", *platform,
                   "--input-scales", str(scales), "--require-lane", lane)
    assert not (tmp_path / "out").exists()


def require_lane_in_part(part, lane):
    path = part / "tessera_serving_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["requires_lanes"] = manifest["export_partition"]["identity"]["options"]["require_lane"] = [lane]
    path.write_text(json.dumps(manifest))


@pytest.mark.parametrize("lane", [RDNA_BF16_LANE, FUSED_VALUE_LANE])
@pytest.mark.parametrize("entry", ["validate", "merge"])
def test_qwen4_head_part_requires_lane_on_qualified_platform(tmp_path, fused_value_head_part, lane, entry):
    src, control = fused_value_head_part
    part = copytree(control, tmp_path / "part")
    path = part / "tessera_serving_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["target_platform"] = manifest["export_partition"]["identity"]["options"]["target_platform"] = None
    path.write_text(json.dumps(manifest))
    require_lane_in_part(part, lane)
    merged = tmp_path / "merged"
    action = (partial(merge_serving_parts, [part], merged, src) if entry == "merge" else
              partial(validate_serving_part, part, src, partition=(0, 1)))
    if lane == RDNA_BF16_LANE:
        with pytest.raises(ValueError, match=rf"language_model\.lm_head: .*{lane}"):
            action()
    else:
        action()
    assert merged.exists() == (entry == "merge" and lane == FUSED_VALUE_LANE)


@pytest.fixture(scope="module")
def lane_controls(fused_value_head_part, t4_head_control):
    return {BF16_CHOICE["grid"]: fused_value_head_part, T4_CHOICE["grid"]: t4_head_control}


@pytest.mark.parametrize(("choice", "lane", "compatible"), HEAD_LANES)
@pytest.mark.parametrize("merge", [False, True], ids=["validate", "merge"])
def test_qwen4_head_part_requires_compatible_lane(tmp_path, monkeypatch, lane_controls, choice, lane, compatible, merge):
    src, control = lane_controls[choice["grid"]]
    part = copytree(control, tmp_path / "part")
    require_lane_in_part(part, lane)
    spec = spec_from_file_location(f"standalone_lane_parts_{tmp_path.name}", export.__file__.replace(
        "export_serving.py", "serving_parts.py"))
    standalone = module_from_spec(spec)
    merged = tmp_path / "merged"
    with monkeypatch.context() as patch:
        for name in tuple(sys.modules):
            if name == "tessera" or name.startswith("tessera."):
                patch.setitem(sys.modules, name, None)
        spec.loader.exec_module(standalone)
        action = (partial(standalone.merge_serving_parts, [part], merged, src) if merge else
                  partial(standalone.validate_serving_part, part, src, partition=(0, 1)))
        if compatible:
            action()
        else:
            with pytest.raises(ValueError, match=rf"language_model\.lm_head: .*{lane}.*TESSERA_BF16.*dense"):
                action()
    assert merged.exists() == (merge and compatible)


@pytest.mark.parametrize("image_scope", ["matching", "mismatched", "omitted"])
def test_selected_qwen4_head_requires_exact_image(tmp_path, monkeypatch, qwen4_bf16_head, image_scope):
    contract = export.load_serving_contract()
    family = PAYLOAD_FAMILY_BY_ROUTE["TESSERA_BF16"]
    runtimes = [cell["runtime"] for cell in contract["lane_eligibility"]["cells"]
                if (cell["platform"], cell["family"], cell["structure"]) == ("sm_121", family, "dense")]
    assert runtimes
    for runtime in runtimes:
        runtime.update(exact_image_only=True, must_understand=["exact_image_only"])
    validate_serving_contract(contract)
    monkeypatch.setattr(serving_contract, "cached_serving_contract", lambda: contract)

    args = ("--layers", "0", "--target-platform", "sm_121", "--allow-unserveable")
    image = runtimes[0]["image"]
    if image_scope == "mismatched":
        image = image.split("@", 1)[0] + "@sha256:" + "a" * 64
    if image_scope != "omitted":
        args += ("--partition", "0/1", "--partition-runtime-image", image)
    src = qwen4_bf16_head
    if image_scope == "matching":
        out = run_export(src, monkeypatch, {HEAD: BF16_CHOICE}, *args)
        validate_serving_part(out, src, partition=(0, 1))
        merge_serving_parts([out], tmp_path / "merged", src)
    else:
        encoded = []
        encode = export.encode_linear_planes

        def record_encode(weight, **kwargs):
            encoded.append(kwargs["name"])
            return encode(weight, **kwargs)

        monkeypatch.setattr(export, "encode_linear_planes", record_encode)
        with pytest.raises(SystemExit, match=r"language_model\.lm_head: .*no qualified dense cell.*sm_121"):
            run_export(src, monkeypatch, {HEAD: BF16_CHOICE}, *args)
        assert encoded == []
        assert not (tmp_path / "out").exists()


def test_refuses_t4_head_with_unaligned_rank_rows(tmp_path, monkeypatch):
    src = _write(tmp_path, {HEAD: torch.ones(64, 256, dtype=torch.bfloat16)}, config(64, 256))
    donor = tmp_path / "scales.safetensors"
    save_file({"lm_head.input_global_scale": torch.tensor([0.25])}, str(donor))
    with pytest.raises(SystemExit, match="16 rows.*positive multiple of 32"):
        run_export(src, monkeypatch, {HEAD: {"grid": "E2M1x2", "q256": 896}},
                   "--layers", "0", "--input-scales", str(donor), "--fit-tp-size", "4", grid="BF16")
    assert not (tmp_path / "out").exists()


def test_refuses_glm_draft_head_outside_selected_layers(tmp_path, monkeypatch):
    source = config()
    source["text_config"]["num_nextn_predict_layers"] = 1
    draft_head = "model.language_model.layers.2.shared_head.head.weight"
    head = torch.ones(128, 32, dtype=torch.bfloat16)
    src = _write(tmp_path, {HEAD: head, draft_head: head.clone()}, source)
    with pytest.raises(SystemExit, match=draft_head):
        run_export(src, monkeypatch, {HEAD: CHOICE}, "--layers", "0", grid="BF16")
    assert not (tmp_path / "out").exists()


@pytest.fixture(scope="module")
def t4_alias_control(tmp_path_factory):
    src = qwen4_source(tmp_path_factory.mktemp("head-alias"), 64, 256)
    part = head_part(src, T4_CHOICE, grid="BF16")
    merge_control(part, src)
    return src, part


@pytest.mark.parametrize(("rename", "add_scale"), [(False, True), (True, False), (True, True)],
                         ids=["source-scale", "target-alias", "target-alias-and-scale"])
def test_partition_refuses_aliases_of_selected_head(tmp_path, t4_alias_control, rename, add_scale):
    source, control = t4_alias_control
    src = copytree(source, tmp_path / "src")
    out = copytree(control, tmp_path / "part")

    canonical = RUNTIME_HEAD.removesuffix(".weight")
    shard = out / "model.safetensors"
    tensors = load_file(str(shard))
    manifest_path = out / "tessera_serving_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    part = manifest["export_partition"]
    if rename:
        manifest["modules"]["lm_head"] = manifest["modules"].pop(canonical)
        cfg_path = out / "tessera_part_config.json"
        cfg = json.loads(cfg_path.read_text())
        group, = cfg["quantization_config"]["config_groups"].values()
        group["targets"] = ["lm_head"]
        cfg_path.write_text(json.dumps(cfg))
        tensors = {name.replace(canonical + ".", "lm_head.", 1): value for name, value in tensors.items()}
    if add_scale:
        stale = (canonical if rename else "lm_head") + ".trellis_input_global_scale"
        source_shard = src / shard.name
        tensors[stale] = torch.tensor([3.0])
        save_file({**load_file(str(source_shard)), stale: tensors[stale]}, str(source_shard))
        part["source_tensors"].append(stale)
        part["identity"]["source"] = source_part_identity(src)
    save_file(tensors, str(shard))
    index_path = out / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"] = dict.fromkeys(tensors, shard.name)
    index_path.write_text(json.dumps(index))
    part["output_sha256"][shard.name] = sha256_file(shard)
    manifest_path.write_text(json.dumps(manifest))
    assert_part_refused([out], src, tmp_path / "merged", "canonical.*language_model.lm_head" if rename else stale)


@pytest.fixture(scope="module")
def dense_source_control(tmp_path_factory):
    head = torch.ones(64, 16, dtype=torch.bfloat16)
    src = qwen4_source(tmp_path_factory.mktemp("head-dense-source"), 64, 16, **{EMBED: -head})
    part = head_part(src, CHOICE, grid="BF16")
    merge_control(part, src)
    return src, part, head


def test_partition_refuses_conflicting_dense_source_tensor(tmp_path, dense_source_control):
    src, control, head = dense_source_control
    out = copytree(control, tmp_path / "part")

    canonical = RUNTIME_HEAD.removesuffix(".weight")
    manifest_path = out / "tessera_serving_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    module = manifest["modules"].pop(canonical)
    role, = module["roles"]
    assert role["tensor"] == HEAD
    role["source_tensor"] = EMBED
    manifest["modules"]["lm_head"] = module
    cfg_path = out / "tessera_part_config.json"
    cfg = json.loads(cfg_path.read_text())
    group, = cfg["quantization_config"]["config_groups"].values()
    group["targets"] = ["lm_head"]
    cfg_path.write_text(json.dumps(cfg))

    shard = out / "model.safetensors"
    tensors = load_file(str(shard))
    save_file({HEAD: head, "lm_head.wire_bytes": tensors[canonical + ".wire_bytes"]}, str(shard))
    manifest["export_partition"]["output_sha256"][shard.name] = sha256_file(shard)
    manifest_path.write_text(json.dumps(manifest))
    index_path = out / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"] = dict.fromkeys((HEAD, "lm_head.wire_bytes"), shard.name)
    index_path.write_text(json.dumps(index))

    assert_part_refused([out], src, tmp_path / "merged", r"lm_head\.weight: dense role source_tensor.*embed_tokens\.weight")


WIRE_OWNER = "model.language_model.layers.0.linear_attn.in_proj_ba"


@pytest.fixture(scope="module")
def wire_owner_controls(tmp_path_factory):
    body = WIRE_OWNER + ".weight"
    sibling = body.replace("layers.0", "layers.1")
    weight = torch.ones(64, 256, dtype=torch.bfloat16)
    controls = {}
    for encode_body in (True, False):
        root = tmp_path_factory.mktemp("head-wire-owner")
        src = qwen4_source(root, 64, 256, **{body: weight, sibling: -weight})
        plan = {sibling: CHOICE}
        if encode_body:
            plan[body] = CHOICE
        with pytest.MonkeyPatch.context() as patch:
            # Edited and re-stamped by sha256 below (tessera#3157).
            part = run_export(src, patch, plan, "--q256", "768", *PART_ARGV, "--verify-digests")
        merge_control(part, src)
        controls[encode_body] = src, part
    return controls, weight


@pytest.mark.parametrize(("target", "roles"), [
    pytest.param("lm_head", "original", id="head"),
    pytest.param(BODY.removesuffix(".weight"), "original", id="body"),
    pytest.param("lm_head", [], id="roles-empty"),
    pytest.param("lm_head", {}, id="roles-object"),
    pytest.param("lm_head", None, id="roles-missing"),
])
def test_partition_refuses_wire_under_another_runtime_owner(tmp_path, wire_owner_controls, target, roles):
    controls, weight = wire_owner_controls
    src, control = controls[roles == "original"]
    out = copytree(control, tmp_path / "part")
    body = WIRE_OWNER

    manifest_path = out / "tessera_serving_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    module = manifest["modules"][target] = manifest["modules"].pop(body)
    error = r"in_proj_ba\.weight: .*runtime owner"
    if roles != "original":
        if roles is None:
            del module["roles"]
        else:
            module["roles"] = roles
        error = r"lm_head: roles must be a nonempty list"
    cfg_path = out / "tessera_part_config.json"
    cfg = json.loads(cfg_path.read_text())
    group, = (group for group in cfg["quantization_config"]["config_groups"].values()
              if group["targets"] == [body])
    group["targets"] = [target]
    cfg["quantization_config"]["ignore"] = [name for name in cfg["quantization_config"]["ignore"] if name != target]
    cfg_path.write_text(json.dumps(cfg))

    shard = out / "model.safetensors"
    tensors = load_file(str(shard))
    tensors[target + ".wire_bytes"] = tensors.pop(body + ".wire_bytes")
    if roles != "original":
        tensors[body + ".weight"] = weight
    save_file(tensors, str(shard))
    manifest["export_partition"]["output_sha256"][shard.name] = sha256_file(shard)
    manifest_path.write_text(json.dumps(manifest))
    index_path = out / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"] = dict.fromkeys(tensors, shard.name)
    index_path.write_text(json.dumps(index))

    assert_part_refused([out], src, tmp_path / "merged", error)


@pytest.mark.parametrize("count", [1, 2], ids=["within-part", "across-parts"])
def test_part_output_rejects_two_keys_for_one_runtime_parameter(tmp_path, monkeypatch, count):
    parameter = "layers.1.mlp.down_proj.bias"
    src = qwen4_source(tmp_path, 64, 16, **{"model.language_model." + parameter: torch.zeros(64),
                                          "language_model.model." + parameter: torch.ones(64)})
    parts = [run_export(src, monkeypatch, {HEAD: CHOICE}, "--layers", "0", "--partition", f"{rank}/{count}",
                        "--partition-runtime-image", "test/image@sha256:" + "a" * 64,
                        out=tmp_path / f"part{rank}") for rank in range(count)]
    merged = tmp_path / "merged"
    if count == 2:
        for rank, part in enumerate(parts):
            validate_serving_part(part, src, partition=(rank, count))
    with pytest.raises(ValueError, match=r"both map to .*language_model.model.layers.1.mlp.down_proj.bias"):
        if count == 1:
            validate_serving_part(parts[0], src, partition=(0, 1))
        else:
            merge_serving_parts(parts, merged, src)
    assert not merged.exists()


@pytest.fixture(scope="module")
def omitted_head_controls(tmp_path_factory):
    head = torch.ones(64, 32, dtype=torch.bfloat16)
    root = tmp_path_factory.mktemp("selected-head-donor")
    donor_src = qwen4_source(root, 64, 32, **{BODY: head[:32].clone()})
    selected = head_part(donor_src, BF16_CHOICE)
    merge_control(selected, donor_src)
    controls = {}
    for source_name in (HEAD, RUNTIME_HEAD):
        root = tmp_path_factory.mktemp("omitted-head")
        source = config(64, 32)
        source["architectures"] = [QWEN4]
        src = _write(root, {source_name: head, BODY: head[:32].clone()}, source)
        with pytest.MonkeyPatch.context() as patch:
            # Same digest mode as the donor, whose options this part takes (tessera#3157).
            plain = run_export(src, patch, {}, "--layers", "0", *PART_ARGV, "--verify-digests")
        merge_control(plain, src)
        assert torch.equal(load_file(str(plain / "model.safetensors"))[source_name], head)
        controls[source_name] = src, plain
    return controls, selected


@pytest.mark.parametrize(("source_name", "reason"), [
    (HEAD, "expected one emitted role, got 0"),
    (RUNTIME_HEAD, "the selected head is missing from the checkpoint"),
], ids=["omitted-wire", "plan-alias"])
def test_validate_part_refuses_omitted_selected_head(tmp_path, omitted_head_controls, source_name, reason):
    controls, selected = omitted_head_controls
    src, control = controls[source_name]
    plain = copytree(control, tmp_path / "part")
    path = plain / "tessera_serving_manifest.json"
    manifest = json.loads(path.read_text())
    donor = json.loads((selected / path.name).read_text())
    for field in ("plan", "plan_schema", "plan_sha256"):
        manifest[field] = donor[field]
    manifest["export_partition"]["identity"]["options"] = donor["export_partition"]["identity"]["options"]
    path.write_text(json.dumps(manifest))

    assert_part_refused([plain], src, tmp_path / "merged", rf"lm_head\.weight: {reason}$")


def test_t16_head_exports_odd_width_and_reads_all_tp4_cuts(tmp_path, monkeypatch):
    source = config(64, 31)
    source["architectures"] = [QWEN4]
    head = torch.arange(64 * 31).reshape(64, 31).sin().bfloat16()
    src = _write(tmp_path, {RUNTIME_HEAD: head}, source)
    out = run_export(src, monkeypatch, {RUNTIME_HEAD: BF16_CHOICE},
                     "--fit-tp-size", "4", "--layers", "0", grid="BF16")
    target = RUNTIME_HEAD.removesuffix(".weight")
    quant = json.loads((out / "config.json").read_text())["quantization_config"]
    group, = quant["config_groups"].values()
    assert group["targets"] == [target]
    blob = load_file(str(out / "model.safetensors"))[target + ".wire_bytes"].numpy().tobytes()
    (role, wire), = parse_compact_blob_for_scheme(blob, group["scheme"], target, device="cpu", shared_tables=checkpoint_tables(out))
    assert (role, wire.metadata.rows, wire.metadata.columns) == ("lm_head", 64, 31)
    for start in range(0, 64, 16):
        assert require_compact_cut(wire, rows=(start, start + 16)) == ((start, start + 16), (0, 31))


@pytest.fixture(scope="module", params=[
    pytest.param((32, 1, "32 columns.*multiple of 32 and at least 128"), id="columns"),
    pytest.param((128, 32, "2 rows.*multiple of 4"), id="rows-per-rank"),
])
def fused_value_geometry_control(tmp_path_factory, request):
    columns, tp, reason = request.param
    src = qwen4_source(tmp_path_factory.mktemp("fused-value-geometry"), 64, columns)
    part = head_part(src, BF16_CHOICE, "--fit-tp-size", str(tp))
    merge_control(part, src)
    return src, part, tp, reason


@pytest.mark.parametrize("entry", ["export", "validate", "merge"])
def test_qwen4_head_refuses_fused_value_geometry(tmp_path, monkeypatch, fused_value_geometry_control, entry):
    src, control, tp, reason = fused_value_geometry_control
    reason = rf"language_model\.lm_head: .*{FUSED_VALUE_LANE}.*{reason}"
    out = tmp_path / "out"
    if entry == "export":
        with pytest.raises(SystemExit, match=reason):
            run_export(src, monkeypatch, {HEAD: BF16_CHOICE}, "--layers", "0", "--fit-tp-size", str(tp),
                       "--require-lane", FUSED_VALUE_LANE, out=out)
    else:
        part = copytree(control, tmp_path / "part")
        require_lane_in_part(part, FUSED_VALUE_LANE)
        with pytest.raises(ValueError, match=reason):
            if entry == "validate":
                validate_serving_part(part, src, partition=(0, 1))
            else:
                merge_serving_parts([part], out, src)
    assert not out.exists()


@pytest.fixture(scope="module")
def fused_value_head_part(tmp_path_factory):
    root = tmp_path_factory.mktemp("fused-value-head")
    src = qwen4_source(root, 64, 128)
    part = head_part(src, BF16_CHOICE, "--target-platform", "sm_121", "--require-lane", FUSED_VALUE_LANE, legacy=True)
    merged = merge_control(part, src)
    assert merged["requires_lanes"] == [FUSED_VALUE_LANE]
    return src, part


@pytest.mark.parametrize("merge", [False, True], ids=["validate", "merge"])
def test_part_refuses_unsealed_lane_manifest(tmp_path, fused_value_head_part, merge):
    src, control = fused_value_head_part
    part = copytree(control, tmp_path / "part")
    path = part / "tessera_serving_manifest.json"
    manifest = json.loads(path.read_text())
    assert manifest["export_partition"]["identity"]["options"]["require_lane"] == [FUSED_VALUE_LANE]
    manifest["requires_lanes"] = ["tessera_regdirect_routed"]
    path.write_text(json.dumps(manifest))

    merged = tmp_path / "merged"
    with pytest.raises(ValueError, match="requires_lanes.*sealed export identity"):
        if merge:
            merge_serving_parts([part], merged, src)
        else:
            validate_serving_part(part, src, partition=(0, 1))
    assert not merged.exists()


@pytest.fixture(scope="module", params=[
    pytest.param(None, id="required-lane"),
    pytest.param(1, id="no-lanes-tp1"),
    pytest.param(2, id="no-lanes-tp2"),
])
def rotated_head_control(tmp_path_factory, request, fused_value_head_part):
    tp = request.param
    if tp is None:
        return (*fused_value_head_part, tp)
    src = qwen4_source(tmp_path_factory.mktemp(f"no-lane-tp{tp}"), 64, 128)
    part = head_part(src, BF16_CHOICE, "--fit-tp-size", str(tp), legacy=True)
    assert merge_control(part, src)["requires_lanes"] == []
    return src, part, tp


@pytest.fixture(scope="module")
def rotated_head_blob(fused_value_head_part):
    src, _ = fused_value_head_part
    head = load_file(src / "model.safetensors")[HEAD].float()
    unit, _, _ = export.encode_linear_planes(
        head, name=HEAD, grid=export.grid_for("BF16"), q256=BF16_CHOICE["q256"],
        rotation=RotationState.R_IN_ONLY, scale_refit=0, verify=False)
    return pack_fused([("lm_head", unit.rows, unit.blob)])


@pytest.mark.parametrize("merge", [False, True], ids=["validate", "merge"])
def test_part_refuses_rotated_head_wire(tmp_path, rotated_head_control, rotated_head_blob, merge):
    src, control, tp = rotated_head_control
    part = copytree(control, tmp_path / "part")
    shard = part / "model.safetensors"
    target = RUNTIME_HEAD.removesuffix(".weight")
    key = f"{target}.wire_bytes"
    cfg = json.loads((part / "tessera_part_config.json").read_text())
    group, = cfg["quantization_config"]["config_groups"].values()
    tensors = load_file(shard)
    (name, wire), = parse_compact_blob_for_scheme(tensors[key].numpy().tobytes(), group["scheme"],
                                                target, device="cpu", lm_head=True)
    assert (name, wire.metadata.rotation) == ("lm_head", RotationState.NONE)
    assert len(rotated_head_blob) == tensors[key].numel()
    (_, rotated), = parse_compact_blob_for_scheme(rotated_head_blob, group["scheme"], target,
                                                 device="cpu", lm_head=True)
    assert rotated.metadata.rotation is RotationState.R_IN_ONLY
    reason = rf"{FUSED_VALUE_LANE}.*rotation R_IN_ONLY"
    if tp is not None:
        width = 64 // tp
        for start in range(0, 64, width):
            cut = (start, start + width)
            assert require_compact_cut(wire, rows=cut) == (cut, (0, 128))
        reason = "refusing to slice a rotated unit.*R_IN_ONLY"
        with pytest.raises(GrammarError, match=reason):
            require_compact_cut(rotated, rows=(0, width))
    tensors[key] = torch.frombuffer(bytearray(rotated_head_blob), dtype=torch.uint8)
    save_file(tensors, shard)
    path = part / "tessera_serving_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["export_partition"]["output_sha256"][shard.name] = sha256_file(shard)
    path.write_text(json.dumps(manifest))

    merged = tmp_path / "merged"
    with pytest.raises(ValueError, match=reason):
        if merge:
            merge_serving_parts([part], merged, src)
        else:
            validate_serving_part(part, src, partition=(0, 1))
    assert not merged.exists()


def replace_head_wire(part, blob, plane_bytes, member_bytes):
    target = RUNTIME_HEAD.removesuffix(".weight")
    shard = part / "model.safetensors"
    key = f"{target}.wire_bytes"
    tensors = load_file(shard)
    tensors[key] = torch.frombuffer(bytearray(blob), dtype=torch.uint8)
    save_file(tensors, shard)
    config_path = part / "tessera_part_config.json"
    cfg = json.loads(config_path.read_text())
    group, = cfg["quantization_config"]["config_groups"].values()
    group["scheme"]["wire_bytes"] = len(blob)
    config_path.write_text(json.dumps(cfg))
    manifest_path = part / "tessera_serving_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["requires_lanes"] == []
    module = manifest["modules"][target]
    module.update(wire_bytes=plane_bytes, container_bytes=len(blob))
    role, = module["roles"]
    role.update(wire_bytes=plane_bytes, blob_bytes=member_bytes)
    manifest["export_partition"]["output_sha256"][shard.name] = sha256_file(shard)
    manifest_path.write_text(json.dumps(manifest))
    return group["scheme"]


@pytest.fixture(scope="module")
def t4_nonadjacent_rates_part(t4_head_control):
    src, control = t4_head_control
    part = copytree(control, control.parent / "nonadjacent-rates")
    key = RUNTIME_HEAD.removesuffix(".weight") + ".wire_bytes"
    member, = parse_fused(load_file(part / "model.safetensors")[key].numpy().tobytes())
    parsed = parse_unit_artifact(member.blob)
    parsed.unit.rates = (6, 8) * 128
    parsed.unit.body_bits.zero_()
    _, region, blob = build_unit_artifact(
        parsed.unit, parsed.manifest.branch.unit_id, parsed.forests,
        parsed.manifest.branch.root_q256, fixture_id=parsed.manifest.encoder_fixture_id)
    scheme = replace_head_wire(part, pack_fused([(member.name, member.rows, blob)]), len(region), len(blob))
    assert scheme["q256"] == 896
    return src, part


@pytest.mark.parametrize("entry", ["validate", "merge"])
def test_qwen4_t4_head_refuses_nonadjacent_rates(tmp_path, t4_nonadjacent_rates_part, entry):
    src, part = t4_nonadjacent_rates_part
    merged = tmp_path / "merged"
    with pytest.raises(ValueError, match=r"lm_head.*second run rate 8 is not adjacent to the first's 6"):
        if entry == "validate":
            validate_serving_part(part, src, partition=(0, 1))
        else:
            merge_serving_parts([part], merged, src)
    assert not merged.exists()


def test_tp1_part_refuses_unsupported_head_window(tmp_path, bf16_head_control):
    src, control, _ = bf16_head_control
    part = copytree(control, tmp_path / "part")
    head = load_file(src / "model.safetensors")[HEAD].float()
    unit, _, _ = export.encode_linear_planes(
        head, name=HEAD, grid=export.grid_for("BF16"), q256=BF16_CHOICE["q256"],
        window_bits=13, scale_refit=0, verify=False)
    blob = pack_fused([("lm_head", unit.rows, unit.blob)])
    replace_head_wire(part, blob, unit.exact_bytes, len(unit.blob))

    assert_part_refused([part], src, tmp_path / "merged", "window_bits 13: this build instantiates")


@pytest.fixture(scope="module")
def t8_release_part(tmp_path_factory):
    src = qwen4_source(tmp_path_factory.mktemp("t8-release"), 64, 128)
    control = head_part(src, CHOICE, "--fit-tp-size", "2", legacy=True)
    assert merge_control(control, src)["requires_lanes"] == []
    target = RUNTIME_HEAD.removesuffix(".weight")
    group, = json.loads((control / "tessera_part_config.json").read_text())[
        "quantization_config"]["config_groups"].values()
    assert group["scheme"]["family"] == "TESSERA_FP8"
    blob = load_file(control / "model.safetensors")[target + ".wire_bytes"].numpy().tobytes()
    (_, wire), = parse_compact_blob_for_scheme(blob, group["scheme"], target, device="cpu", lm_head=True)
    for rows in ((0, 32), (32, 64)):
        assert require_compact_cut(wire, rows=rows) == (rows, (0, 128))

    member, = parse_fused(blob)
    parsed = parse_unit_artifact(member.blob)
    parsed.unit.release_index = torch.tensor([0])
    parsed.unit.release_code = torch.tensor([1])
    manifest, region, unit = build_unit_artifact(
        parsed.unit, parsed.manifest.branch.unit_id, parsed.forests,
        parsed.manifest.branch.root_q256, fixture_id=parsed.manifest.encoder_fixture_id)
    reason = r"release is not defined over grid E4M3: .*256 codes"
    with pytest.raises(GrammarError, match=reason):
        parse_unit_artifact(unit)
    part = copytree(control, control.parent / "with-release")
    blob = pack_fused([("lm_head", manifest.geometry.rows, unit)])
    scheme = replace_head_wire(part, blob, len(region), len(unit))
    return src, part, target, blob, scheme, reason


@pytest.mark.parametrize("entry", ["compact", "validate", "merge"])
def test_qwen4_t8_tp2_refuses_release(tmp_path, t8_release_part, entry):
    src, part, target, blob, scheme, reason = t8_release_part
    if entry == "compact":
        with pytest.raises(GrammarError, match=reason):
            parse_compact_blob_for_scheme(blob, scheme, target, device="cpu", lm_head=True)
        return
    merged = tmp_path / "merged"
    with pytest.raises(ValueError, match=reason):
        if entry == "validate":
            validate_serving_part(part, src, partition=(0, 1))
        else:
            merge_serving_parts([part], merged, src)
    assert not merged.exists()
