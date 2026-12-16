"""A serving part is incomplete by construction; only its checked union loads."""
import dataclasses
import functools
import hashlib
import importlib.metadata
import importlib.util
import json
import stat
import struct
import sys
from collections import UserString
from functools import partial
from importlib import import_module
from pathlib import Path

import pytest

from tessera import __version__, checkpoint_identity
from tessera import serving_parts as parts
from tessera.metadata import FP8_T2, NVFP4_T2


from cpu_trellis_memo import _cpu_trellis_memo
from serving_parts_support import _fixture, _tensor_file, SHARD_A, SHARD_B


@pytest.mark.parametrize("carrier", ["config", "manifest", "identity"])
def test_research_execution_cannot_be_added_to_only_one_carrier(tmp_path, carrier):
    source, paths = _fixture(tmp_path)
    block = {"schema": "tessera.research_selected_moe.v1", "max_experts_per_chunk": 3,
             "decode_backend": "triton", "expected_tensor_parallel_size": 2}
    text = json.dumps(block)
    record = {"input_utf8": text, "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
              "config": block}
    for path in paths:
        if carrier == "config":
            config_path = path / "tessera_part_config.json"
            config = json.loads(config_path.read_text())
            config["quantization_config"]["research_selected_moe"] = block
            config_path.write_text(json.dumps(config))
        elif carrier == "manifest":
            _change(path, lambda m: m.update(research_selected_moe=record))
        else:
            _change(path, lambda m: m["export_partition"]["identity"]["options"].update(
                research_selected_moe=record))
    out = tmp_path / "merged"
    with pytest.raises(ValueError, match="research_selected_moe"):
        parts.merge_serving_parts(paths, out, source)
    assert not out.exists()


def _change(path, mutate):
    manifest_path = path / "tessera_serving_manifest.json"
    value = json.loads(manifest_path.read_text())
    mutate(value)
    manifest_path.write_text(json.dumps(value))


def test_by_path_loader_names_missing_distribution(tmp_path):
    path = tmp_path / "serving_parts.py"
    path.write_bytes(Path(parts.__file__).read_bytes())
    (tmp_path / "__init__.py").write_text('SUPPORTED_QUANT_METHODS = ("tessera",)')
    spec = importlib.util.spec_from_file_location("by_path", path)
    with pytest.raises(ImportError, match="DISTRIBUTION"):
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


def test_serving_parts_loads_by_file_path(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("pb_tessera_serving_parts", parts.__file__)
    standalone = importlib.util.module_from_spec(spec)
    search_path = sys.path[:]
    assert not standalone.__package__
    with monkeypatch.context() as isolated:
        isolated.setitem(sys.modules, "tessera", None)
        isolated.setitem(sys.modules, "tessera.checkpoint_identity", None)
        spec.loader.exec_module(standalone)
    assert sys.path == search_path
    assert standalone.DISTRIBUTION == parts.DISTRIBUTION
    assert standalone.NATIVE_WINDOW_BITS == parts.NATIVE_WINDOW_BITS == 14
    with pytest.raises(ValueError, match=r"window_bits 12 != 14"):
        standalone.dense_resident_bytes_resident_mode(
            "TESSERA_BF16", 64, 32,
            native_roles=[{"rows": 64, "cols": 32, "rates": [4] * 32, "window_bits": 12, "tile_rows": 512}],
        )
    assert standalone._installed_commit_id() == parts._installed_commit_id()

    dist_info = tmp_path / (parts.DISTRIBUTION.replace("-", "_") + "-1.dist-info")
    dist_info.mkdir()
    commit = "abcd" * 10
    (dist_info / "direct_url.json").write_text(json.dumps({"vcs_info": {"vcs": "git", "commit_id": commit}}))
    with monkeypatch.context() as installed:
        for module in (standalone, parts):
            installed.setattr(module, "__file__", str(tmp_path / "tessera" / "serving_parts.py"))
            assert module._installed_commit_id() == commit
        (dist_info / "direct_url.json").write_text(
            '{"vcs_info": {"vcs": "git", "commit_id": "first", "commit_id": "second"}}')
        assert parts._installed_commit_id() is None

    assert {name for name in vars(parts) if not name.startswith("__")} <= vars(standalone).keys()
    for name in ("source_identity", "source_inventory", "partition_owner", "merge_serving_parts"):
        assert callable(getattr(standalone, name)), name
    assert parts.source_identity is checkpoint_identity.source_identity
    assert parts.sha256_file is checkpoint_identity.sha256_file

    assert standalone.parse_partition("1/2") == (1, 2)
    assert standalone.partition_owner("model.layers.1.norm.weight", 2) == 1
    source, paths = _fixture(tmp_path)
    shard, config = source / "model.safetensors", source / "config.json"
    shard_hash = hashlib.sha256(shard.read_bytes()).hexdigest()
    config_hash = hashlib.sha256(config.read_bytes()).hexdigest()
    names = {"model.layers.0.norm.weight", "model.layers.1.norm.weight", "lm_head.weight"}
    assert standalone.tensor_names(shard) == names
    inventory = dict.fromkeys(names, shard.name)
    assert standalone.source_inventory(source) == inventory
    roster = {"config_sha256": config_hash, "auxiliary_sha256": {config.name: config_hash},
              "tensors": inventory}
    assert standalone.SOURCE_ROSTER_FIELDS == tuple(roster)
    assert standalone.source_roster_identity(source) == roster
    files = {shard.name: shard_hash}
    whole = {**roster, "files": files}
    assert standalone.source_identity(source) == whole
    stamp = standalone.source_part_identity(source)
    assert stamp == {"schema": standalone.SOURCE_PART_SCHEMA, **whole}
    assert standalone.validate_serving_part(paths[0], source, partition=(0, 2))["manifest_sha256"] == hashlib.sha256(
        (paths[0] / "tessera_serving_manifest.json").read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="source identity changed"):
        standalone.prove_source_part({**stamp, "files": {shard.name: "wrong"}}, whole, "partition 0")
    output = {"schema": standalone.OUTPUT_PART_SCHEMA, "files": files}
    assert standalone.output_part_stamp(files) == standalone.output_part_identity(source, files) == output
    assert standalone.sha256_file(shard) == shard_hash
    assert standalone.sha256_files([shard, config]) == [shard_hash, config_hash]

    manifest = tmp_path / "manifest.json"
    standalone.write_serving_manifest(manifest, {"rank": 1})
    assert manifest.read_bytes() == b'{"rank":1}'
    assert standalone.read_serving_manifest(manifest) == {"rank": 1}
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        standalone.unique_json_pairs([("rank", 1), ("rank", 2)])
    with pytest.raises(ValueError, match="rank"):
        standalone.require_json({"rank": manifest}, "manifest")


def _load_by_path(tmp_path, isolated, path=parts.__file__):
    spec = importlib.util.spec_from_file_location(f"fresh_parts_{tmp_path.name}", path)
    standalone = importlib.util.module_from_spec(spec)
    for name in tuple(sys.modules):
        if name == "tessera" or name.startswith("tessera."):
            isolated.setitem(sys.modules, name, None)
    spec.loader.exec_module(standalone)
    return standalone


@pytest.mark.parametrize("first_call", ["merge", "explicit_plan"])
def test_by_path_module_imports_serving_in_its_first_call(tmp_path, monkeypatch, first_call):
    source, paths = _fixture(tmp_path)
    with monkeypatch.context() as isolated:
        standalone = _load_by_path(tmp_path, isolated)
        if first_call == "merge":
            standalone.merge_serving_parts(paths, tmp_path / "merged", source)
            assert (tmp_path / "merged" / "config.json").is_file()
        else:
            standalone.validate_explicit_plan({}, {}, {})
    assert vars(sys.modules[standalone.__package__])["__version__"] == __version__


def test_by_path_module_needs_a_version_only_to_import_serving(tmp_path, monkeypatch):
    source, _ = _fixture(tmp_path)
    identity = checkpoint_identity.source_identity(source)

    def uninstalled(name):
        raise importlib.metadata.PackageNotFoundError(name)

    with monkeypatch.context() as isolated:
        # Python 3.10 has no tomllib, and no distribution is installed: no version source.
        isolated.setitem(sys.modules, "tomllib", None)
        isolated.setattr(importlib.metadata, "version", uninstalled)
        standalone = _load_by_path(tmp_path, isolated)
        assert standalone.partition_owner("model.layers.1.norm.weight", 2) == 1
        assert standalone.source_identity(source) == identity
        with pytest.raises(RuntimeError, match="cannot read the version"):
            standalone.validate_explicit_plan({}, {}, {})


def test_by_path_version_read_leaves_process_state_alone(tmp_path, monkeypatch):
    # The initializer reads the checkout's pyproject.toml first; record what the process sees then.
    seen, read_text = [], Path.read_text

    def recording(self, *args, **kwargs):
        if self.name == "pyproject.toml":
            seen.append((sys.argv[0], "<run_path>" in sys.modules))
        return read_text(self, *args, **kwargs)

    with monkeypatch.context() as isolated:
        isolated.setattr(Path, "read_text", recording)
        _load_by_path(tmp_path, isolated).validate_explicit_plan({}, {}, {})
    assert seen and set(seen) == {(sys.argv[0], False)}


def test_by_path_reload_keeps_the_sibling_package(tmp_path, monkeypatch):
    linked = tmp_path / "linked"
    linked.symlink_to(Path(parts.__file__).parent, target_is_directory=True)
    with monkeypatch.context() as isolated:
        first = _load_by_path(tmp_path, isolated)
        first.validate_explicit_plan({}, {}, {})
        package = sys.modules[first.__package__]
        for path in (parts.__file__, linked / "serving_parts.py"):
            again = _load_by_path(tmp_path, isolated, path)
            assert again.__package__ == first.__package__ and sys.modules[again.__package__] is package, path
            again.validate_explicit_plan({}, {}, {})
        assert sys.modules[package.__name__ + ".serving"].__version__ == package.__version__


def test_partitions_keep_whole_layers_and_balance_lfm_routed_stack_range():
    assert [sum(parts.partition_owner(f"model.layers.{n}.feed_forward.experts.0.w1.weight", 2)
                == rank for n in range(2, 24)) for rank in range(2)] == [11, 11]
    assert parts.partition_owner("model.language_model.layers.3.mlp.experts.1.up_proj.weight", 2) == 1
    assert parts.partition_owner("lm_head.weight", 2) == 0
    assert parts.parse_partition("1/2") == (1, 2)


@pytest.mark.parametrize("value", ["2/2", "0/0", "-1/2", "0", "0/1/2"])
def test_invalid_partition_refuses(value):
    with pytest.raises(ValueError, match="partition"):
        parts.parse_partition(value)


@pytest.mark.parametrize("manifest_indent", [None, 2])
def test_checked_union_writes_one_complete_checkpoint_without_reencoding(tmp_path, manifest_indent):
    source, paths = _fixture(tmp_path, manifest_indent=manifest_indent)
    old_bytes = [(path / "tessera_serving_manifest.json").read_bytes() for path in paths]
    out = tmp_path / "merged"
    parts.merge_serving_parts(paths[::-1], out, source)
    config = json.loads((out / "config.json").read_text())
    index = json.loads((out / "model.safetensors.index.json").read_text())
    written = (out / "tessera_serving_manifest.json").read_bytes()
    manifest = json.loads(written)
    assert written == json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    assert [(path / "tessera_serving_manifest.json").read_bytes() for path in paths] == old_bytes
    assert set(index["weight_map"]) == set(parts.source_identity(source)["tensors"])
    assert len(set(index["weight_map"].values())) == 2
    assert config["quantization_config"]["ignore"] == ["lm_head", "model.layers.0.norm", "model.layers.1.norm"]
    assert manifest["totals"]["passthrough_bytes"] == 6
    assert manifest["totals"]["checkpoint_bytes"] == sum((out / n).stat().st_size for n in set(index["weight_map"].values()))
    assert "export_partition" not in manifest
    assert not (paths[0] / "config.json").exists()
    for rank, path in enumerate(paths):
        assert (out / f"part-{rank:05d}-model.safetensors").read_bytes() == (path / "model.safetensors").read_bytes()


@pytest.mark.parametrize("merge", [False, True], ids=["validate", "merge"])
@pytest.mark.parametrize("field, value, sealed", [
    pytest.param("plan_schema", "tessera.serving_plan.v2", False, id="unknown-schema"),
    pytest.param("plan_schema", 1, False, id="non-string-schema"),
    pytest.param("plan_schema", None, True, id="sealed-schema-mismatch"),
    pytest.param("plan_sha256", "0" * 64, True, id="digest-mismatch"),
])
def test_part_refuses_changed_plan_metadata(tmp_path, merge, field, value, sealed):
    source, paths = _fixture(tmp_path)
    schema = "tessera.serving_plan.v1"
    digest = hashlib.sha256(json.dumps({"schema": schema}).encode()).hexdigest()

    def stamp(manifest):
        manifest.update(plan_schema=schema, plan_sha256=digest)
        options = manifest["export_partition"]["identity"]["options"]
        options["plan_sha256"] = digest
        if sealed:
            options["plan_schema"] = schema

    for path in paths:
        _change(path, stamp)
        parts.validate_serving_part(path, source)
    parts.merge_serving_parts(paths, tmp_path / "control", source)
    _change(paths[0], lambda manifest: manifest.update({field: value}))
    out = tmp_path / "rejected"
    with pytest.raises(ValueError, match=field):
        if merge:
            parts.merge_serving_parts(paths, out, source)
        else:
            parts.validate_serving_part(paths[0], source)
    assert not out.exists()


@pytest.mark.parametrize("merge", [False, True], ids=["validate", "merge"])
@pytest.mark.parametrize("explicit, field, value", [
    pytest.param(True, "plan_sha256", False, id="explicit-false-digest"),
    pytest.param(True, "plan_sha256", None, id="explicit-null-digest"),
    pytest.param(False, "plan_schema", "tessera.serving_plan.v1", id="no-plan-schema"),
    pytest.param(False, "plan_sha256", "0" * 64, id="no-plan-digest"),
])
def test_part_refuses_invalid_plan_provenance(tmp_path, merge, explicit, field, value):
    source, paths = _fixture(tmp_path)

    def legacy(manifest):
        options = manifest["export_partition"]["identity"]["options"]
        if not explicit:
            options["plan"] = None
            if field == "plan_sha256":
                manifest["plan_schema"] = options["plan_schema"] = None

    def tamper(manifest):
        manifest[field] = value
        if field == "plan_sha256":
            manifest["export_partition"]["identity"]["options"][field] = value

    for path in paths:
        _change(path, legacy)
        parts.validate_serving_part(path, source)
    parts.merge_serving_parts(paths, tmp_path / "control", source)
    for path in paths:
        _change(path, tamper)
    out = tmp_path / "rejected"
    with pytest.raises(ValueError, match=field):
        if merge:
            parts.merge_serving_parts(paths, out, source)
        else:
            parts.validate_serving_part(paths[0], source)
    assert not out.exists()


def test_merge_refuses_legacy_parts_with_different_plan_schemas(tmp_path):
    source, paths = _fixture(tmp_path)
    schema = "tessera.serving_plan.v1"
    digest = hashlib.sha256(json.dumps({"schema": schema}).encode()).hexdigest()

    def stamp(manifest):
        manifest.update(plan_schema=schema, plan_sha256=digest)
        manifest["export_partition"]["identity"]["options"]["plan_sha256"] = digest

    for path in paths:
        _change(path, stamp)
    parts.merge_serving_parts(paths, tmp_path / "control", source)
    _change(paths[1], lambda manifest: manifest.pop("plan_schema"))
    parts.validate_serving_part(paths[1], source)
    out = tmp_path / "rejected"
    with pytest.raises(ValueError, match="plan_schema"):
        parts.merge_serving_parts(paths, out, source)
    assert not out.exists()


@pytest.mark.parametrize("mode", [0o600, 0o400, 0o640])
def test_merged_shards_add_read_bits_without_changing_private_parts(tmp_path, mode):
    source, paths = _fixture(tmp_path)
    originals = {}
    for path in paths:
        shard = path / "model.safetensors"
        shard.chmod(mode)
        originals[shard] = shard.read_bytes()
    out = tmp_path / "merged"
    parts.merge_serving_parts(paths, out, source)
    read_bits = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
    for rank, path in enumerate(paths):
        shard = path / "model.safetensors"
        served = out / f"part-{rank:05d}-model.safetensors"
        assert stat.S_IMODE(served.stat().st_mode) == mode | read_bits
        assert served.read_bytes() == originals[shard]
        assert shard.read_bytes() == originals[shard]
        assert stat.S_IMODE(shard.stat().st_mode) == mode


@pytest.mark.parametrize("field", ["code_sha256", "runtime_image", "options", "source"])
def test_identity_drift_refuses_before_output_exists(tmp_path, field):
    source, paths = _fixture(tmp_path)
    _change(paths[1], lambda m: m["export_partition"]["identity"].update({field: "different"}))
    with pytest.raises(ValueError, match="identity"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert not (tmp_path / "merged").exists()


def test_missing_part_and_duplicate_part_refuse(tmp_path):
    source, paths = _fixture(tmp_path)
    for chosen in (paths[:1], [paths[0], paths[0]]):
        with pytest.raises(ValueError, match="partition"):
            parts.merge_serving_parts(chosen, tmp_path / "merged", source)


def test_wrong_source_coverage_refuses(tmp_path):
    source, paths = _fixture(tmp_path)
    _change(paths[1], lambda m: m["export_partition"].update({"source_tensors": []}))
    with pytest.raises(ValueError, match="source.*coverage"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)


def test_output_corruption_refuses(tmp_path):
    source, paths = _fixture(tmp_path)
    with (paths[0] / "model.safetensors").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="sha256"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)


def test_source_replaced_after_export_refuses(tmp_path):
    source, paths = _fixture(tmp_path)
    (source / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="source identity"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)


def test_existing_output_refuses(tmp_path):
    source, paths = _fixture(tmp_path)
    out = tmp_path / "merged"
    out.mkdir()
    with pytest.raises(ValueError, match="exists"):
        parts.merge_serving_parts(paths, out, source)


def _dense_partition_source(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    exporter = import_module("tessera.export_serving")
    source = tmp_path / "source"
    source.mkdir()
    tensors = {f"model.layers.{layer}.mlp.down_proj.weight": torch.ones(32, 16)
               for layer in range(2)}
    tensors["lm_head.weight"] = torch.ones(32, 16)
    safetensors.save_file(tensors, str(source / "model.safetensors"))
    (source / "config.json").write_text(json.dumps({"architectures": ["Example"]}))
    return exporter, source, tensors


def test_exporter_writes_only_owned_tensors_and_withholds_loadable_config(tmp_path, monkeypatch):
    exporter, source, tensors = _dense_partition_source(tmp_path)
    paths = []
    for rank in range(2):
        out = tmp_path / f"export{rank}"
        monkeypatch.setattr("sys.argv", ["export", str(source), str(out), "--grid", "E4M3",
            "--q256", "1024", "--layers", "0", "--device", "cpu", "--partition", f"{rank}/2",
            "--partition-runtime-image", "test/image@sha256:" + "b" * 64])
        exporter.main()
        assert not (out / "config.json").exists()
        manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
        owned = {name for name in tensors if parts.partition_owner(name, 2) == rank}
        assert set(manifest["export_partition"]["source_tensors"]) == owned
        assert parts.tensor_names(out / "model.safetensors") == owned
        paths.append(out)
    parts.merge_serving_parts(paths, tmp_path / "merged", source)


def test_a_partition_identity_records_the_producer_authority_content_not_its_path(tmp_path, monkeypatch):
    """The part identity binds the authority file's bytes, never its location.

    A partitioned export with ``--producer-authority`` put the argparse
    ``Path`` into the identity and died writing the manifest after the whole
    encode. Parts that read byte-identical authority files at different paths
    (one PrismaBuild checkout each) must stamp equal identities and merge.
    """
    exporter, source, _ = _dense_partition_source(tmp_path)
    authority = (Path(__file__).parent / "reuse_authority_fixture.py").read_bytes()
    paths, options = [], []
    for rank, checkout in ((0, "checkout-a"), (1, "checkout-b")):
        where = tmp_path / checkout / "authority.py"
        where.parent.mkdir()
        where.write_bytes(authority)
        out = tmp_path / f"export{rank}"
        monkeypatch.setattr("sys.argv", ["export", str(source), str(out), "--grid", "E4M3",
            "--q256", "1024", "--layers", "0", "--device", "cpu", "--partition", f"{rank}/2",
            "--partition-runtime-image", "test/image@sha256:" + "b" * 64,
            "--producer-authority", str(where)])
        exporter.main()
        manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
        stamped = manifest["export_partition"]["identity"]["options"]
        assert "producer_authority" not in stamped
        assert stamped["producer_authority_sha256"] == hashlib.sha256(authority).hexdigest()
        options.append(stamped)
        paths.append(out)
    assert options[0] == options[1]
    parts.merge_serving_parts(paths, tmp_path / "merged", source)


def test_a_non_json_identity_value_refuses_by_its_key():
    """The exporter checks its identity before the encode, not at the manifest write."""
    identity = {"options": {"grid": "E4M3", "producer_authority": Path("/checkout/authority.py")}}
    with pytest.raises(ValueError, match=r"identity\.options\.producer_authority is \w*Path"):
        parts.require_json(identity, "identity")
    parts.require_json({"options": {"grid": "E4M3", "layers": [0, 1], "plan": None}}, "identity")


def test_partitioned_expert_wires_equal_one_process_export(tmp_path, monkeypatch):
    """Actual CPU encode sharing identical trellis solves, then compare every emitted tensor and declared scheme."""
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    exporter = import_module("tessera.export_serving")
    source = tmp_path / "source"
    source.mkdir()
    generator = torch.Generator().manual_seed(5)
    stacks = [f"model.language_model.layers.{layer}.mlp.experts" for layer in range(2)]
    tensors = {f"{stack}.0.{projection}.weight": torch.randn(128, 128, generator=generator) * 0.02
               for stack in stacks for projection in exporter.EXPERT_PROJECTIONS}
    tensors["lm_head.weight"] = torch.randn(32, 32, generator=generator)
    safetensors.save_file(tensors, str(source / "model.safetensors"))
    (source / "config.json").write_text(json.dumps({"architectures": ["Glm5NextForConditionalGeneration"],
        "text_config": {"hidden_size": 128, "moe_intermediate_size": 128, "n_routed_experts": 1}}))
    plan = tmp_path / "plan.json"
    schema = "tessera.serving_plan.v1"
    plan.write_text(json.dumps({"schema": schema, **{stack: {"grid": "E4M3", "q256": 896} for stack in stacks}}))
    monkeypatch.delenv("TESSERA_FUSED_E4M3_MMA", raising=False)
    common = ["--target-platform", "sm_86", "--grid", "E4M3", "--q256", "1024", "--device", "cpu", "--plan-json", str(plan)]
    monkeypatch.setattr(*_cpu_trellis_memo())
    if not torch.cuda.is_available():  # The partition merge is the subject. A CUDA host keeps the default refit.
        monkeypatch.setattr(exporter, "encode_linear_planes", partial(exporter.encode_linear_planes, scale_refit=0))
    paths = []
    for rank in range(2):
        out = tmp_path / f"export{rank}"
        monkeypatch.setattr("sys.argv", ["export", str(source), str(out), *common,
            "--partition", f"{rank}/2", "--partition-runtime-image", "test/image@sha256:" + "b" * 64])
        exporter.main()
        paths.append(out)
    merged = tmp_path / "merged"
    manifest = parts.merge_serving_parts(paths, merged, source)
    assert manifest["target_platform"] == "sm_86"
    assert manifest["export_identity"]["options"]["plan_schema"] == manifest["plan_schema"] == schema
    assert manifest["export_identity"]["options"]["native_libraries"] == dict.fromkeys(stacks, "e4m3")
    whole = tmp_path / "whole"
    monkeypatch.setattr("sys.argv", ["export", str(source), str(whole), *common])
    exporter.main()
    index = json.loads((merged / "model.safetensors.index.json").read_text())["weight_map"]
    actual = {}
    for filename in set(index.values()):
        actual.update(safetensors.load_file(str(merged / filename)))
    expected = safetensors.load_file(str(whole / "model.safetensors"))
    assert set(actual) == set(expected)
    assert all(torch.equal(actual[name], expected[name]) for name in actual)
    whole_manifest = json.loads((whole / "tessera_serving_manifest.json").read_text())
    assert manifest["modules"] == whole_manifest["modules"]
    assert manifest["routed_moe"] == whole_manifest["routed_moe"]
    for field in ("wire_bytes", "on_disk_bytes", "quantized_params", "by_family", "passthrough_bytes"):
        assert manifest["totals"][field] == whole_manifest["totals"][field]
    assert json.loads((merged / "config.json").read_text()) == json.loads((whole / "config.json").read_text())


def _count_hashes(monkeypatch, source, shard_digests=None):
    """Count source hashes before the exporter maps a shard to its descriptor."""
    hashed = []
    root = source.resolve()

    def record(path):
        if Path(path).resolve().parent == root:
            hashed.append(Path(path).name)
        return path

    monkeypatch.setattr(checkpoint_identity, "sha256_file", lambda path: parts.sha256_file(record(path)))
    if shard_digests is not None:
        digest = shard_digests.sha256
        monkeypatch.setattr(shard_digests, "sha256", lambda self, path: digest(self, record(path)))
    return hashed


def test_a_partition_part_stamps_only_the_shards_it_reads(tmp_path, monkeypatch):
    """tessera#495: a part hashes its own input, never the whole checkpoint."""
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    exporter = import_module("tessera.export_serving")
    source = tmp_path / "source"
    source.mkdir()
    layout = {SHARD_A: {"model.layers.0.mlp.down_proj.weight": torch.ones(32, 16),
                        "lm_head.weight": torch.ones(32, 16)},
              SHARD_B: {"model.layers.1.mlp.down_proj.weight": torch.ones(32, 16)}}
    for shard, tensors in layout.items():
        safetensors.save_file(tensors, str(source / shard))
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: shard for shard, tensors in layout.items() for name in tensors}}))
    (source / "config.json").write_text(json.dumps({"architectures": ["Example"]}))
    paths = []
    for rank, reads in ((0, SHARD_A), (1, SHARD_B)):
        hashed = _count_hashes(monkeypatch, source, exporter.ShardDigests)
        out = tmp_path / f"export{rank}"
        monkeypatch.setattr("sys.argv", ["export", str(source), str(out), "--grid", "E4M3",
            "--q256", "1024", "--layers", "0", "--device", "cpu", "--partition", f"{rank}/2",
            "--partition-runtime-image", "test/image@sha256:" + "b" * 64, "--verify-digests"])
        exporter.main()
        stamp = json.loads((out / "tessera_serving_manifest.json").read_text())[
            "export_partition"]["identity"]["source"]
        assert stamp["schema"] == parts.SOURCE_PART_SCHEMA
        assert set(stamp["files"]) == {reads}
        assert stamp["tensors"] == parts.source_inventory(source)
        assert [name for name in hashed if name in layout] == [reads], hashed
        monkeypatch.undo()
        paths.append(out)
    hashed = _count_hashes(monkeypatch, source)
    manifest = parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert sorted(n for n in hashed if n in layout) == [SHARD_A, SHARD_B], hashed
    assert set(manifest["export_identity"]["source"]["files"]) == {SHARD_A, SHARD_B}


def test_the_merge_accepts_parts_with_one_pass_over_the_source(tmp_path, monkeypatch):
    source, paths = _fixture(tmp_path, two_shards=True)
    stamps = [json.loads((p / "tessera_serving_manifest.json").read_text())[
        "export_partition"]["identity"]["source"] for p in paths]
    assert [set(s["files"]) for s in stamps] == [{SHARD_A}, {SHARD_B}]
    hashed = _count_hashes(monkeypatch, source)
    manifest = parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert sorted(n for n in hashed if n.startswith("model-")) == [SHARD_A, SHARD_B], hashed
    assert manifest["export_identity"]["source"] == parts.source_part_identity(source)


def test_a_part_whose_shard_differs_from_the_source_refuses(tmp_path):
    source, paths = _fixture(tmp_path, two_shards=True)
    shard = source / SHARD_B
    raw = shard.read_bytes()
    shard.write_bytes(raw[:-2] + b"\1\1")  # same header and size, other bytes
    with pytest.raises(ValueError, match=f"partition 1: source identity changed.*{SHARD_B}"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert not (tmp_path / "merged").exists()


def test_a_part_naming_a_shard_the_source_lacks_refuses(tmp_path):
    source, paths = _fixture(tmp_path, two_shards=True)
    _change(paths[1], lambda m: m["export_partition"]["identity"]["source"]["files"].update(
        {"model-00003-of-00002.safetensors": "c" * 64}))
    with pytest.raises(ValueError, match="partition 1: .*model-00003-of-00002.safetensors, "
                                         "which the source does not hold"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert not (tmp_path / "merged").exists()


@pytest.mark.parametrize("field", ["tensors", "config_sha256", "auxiliary_sha256"])
def test_a_part_whose_source_fields_differ_refuses(tmp_path, field):
    source, paths = _fixture(tmp_path, two_shards=True)
    changed = {"tensors": {"model.layers.1.norm.weight": SHARD_B},
               "config_sha256": "d" * 64,
               "auxiliary_sha256": {"config.json": "d" * 64}}[field]
    _change(paths[1], lambda m: m["export_partition"]["identity"]["source"].update({field: changed}))
    with pytest.raises(ValueError, match="partition 1: source identity changed since partition export"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert not (tmp_path / "merged").exists()


def test_a_part_stamping_other_shards_than_it_read_refuses(tmp_path):
    source, paths = _fixture(tmp_path, two_shards=True)
    digest = parts.sha256_file(source / SHARD_A)
    _change(paths[1], lambda m: m["export_partition"]["identity"]["source"]["files"].update(
        {SHARD_A: digest}))
    with pytest.raises(ValueError, match="partition 1: source stamp coverage"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)


def test_a_part_with_a_whole_source_identity_from_before_495_refuses_by_name(tmp_path):
    source, paths = _fixture(tmp_path, two_shards=True)
    legacy = parts.source_identity(source)
    for path in paths:
        _change(path, lambda m: m["export_partition"]["identity"].update({"source": legacy}))
    with pytest.raises(ValueError, match="partition 0: source identity is not a tessera.source-part.v1"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)


def _routed_wire(role, rows, blob=None):
    """A fused routed wire of one member: ``blob``, or a torch-free container (``artifact_fixtures``)."""
    from artifact_fixtures import make_artifact
    from tessera.fused_frame import pack_fused

    return pack_fused([(role, rows, make_artifact()[2] if blob is None else blob)])


def _wire_file(path, names, wires):
    """A safetensors file: each of ``wires`` (name -> bytes) a 1-D uint8 tensor, any other name a BF16 scalar."""
    header, payload = {}, b""
    for name in names:
        data = wires.get(name, b"\0\0")
        header[name] = {"dtype": "U8" if name in wires else "BF16", "shape": [len(data)] if name in wires else [1],
                        "data_offsets": [len(payload), len(payload) + len(data)]}
        payload += data
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


def _moe_plan_parts(tmp_path, encoded=None, count=2, input_scales=False):
    """Two source stacks; an omitted encode is internally consistent BF16.

    ``input_scales`` writes the NVFP4 routed shape instead of the FP8 one:
    each role declares an ``input_global_scale`` and the part writes one
    beside each wire, which is what ``nvfp4_moe_route`` reads.
    """
    source = tmp_path / "source"
    source.mkdir()
    encoded = range(count) if encoded is None else encoded
    stacks = [f"model.layers.{i}.feed_forward.experts" for i in range(count)]
    source_names = [f"{stack}.0.{shard}.weight" for stack in stacks for shard in ("w1", "w3", "w2")]
    _tensor_file(source / "model.safetensors", source_names)
    (source / "config.json").write_text(json.dumps({"architectures": ["Example"]}))
    grid, q256 = ("E2M1x2", 896) if input_scales else ("E4M3", 1024)
    family = "TESSERA_NVFP4" if input_scales else "TESSERA_FP8"
    body, plane = ("WINDOW", "LUT") if input_scales else ("WINDOW", "CHANNEL")
    dimension = 256 if input_scales else 32
    plan = {stack: {"grid": grid, "q256": q256} for stack in stacks}
    identity = {"source": parts.source_part_identity(source), "code_sha256": "a" * 64,
                "runtime_image": "test/image@sha256:" + "b" * 64, "options": {"plan": plan}}
    paths = []
    for rank, stack in enumerate(stacks):
        path = tmp_path / f"part{rank}"
        path.mkdir()
        owned = [n for n in source_names if n.startswith(stack + ".")]
        modules, groups, ignore = {}, {}, []
        if rank in encoded:
            metadata = {"expert_ids": [0], "expert_classes": [{"start": 0, "end": 1,
                "q256": {"w13": [q256, q256], "w2": [q256]}}]}
            roles = [{"tensor": tensor, "source_tensor": tensor, "expert": 0,
                      "source_slice": {"expert": 0, "selector": "whole", "transpose": False},
                      "storage_expert": 0, "wire": tensor.removesuffix(".weight") + ".wire",
                      "role": role, "group": "w2" if role == "down_proj" else "w13",
                      "grid": grid, "q256": q256, "rows": dimension, "cols": dimension,
                      **({"input_global_scale": 2.5} if input_scales else {})}
                     for tensor, role in zip(owned, ("gate_proj", "up_proj", "down_proj"))]
            names = [role["wire"] for role in roles]
            if input_scales:
                names += [role["wire"].removesuffix(".wire") + ".input_global_scale" for role in roles]
            modules[stack] = {"structure": "routed_moe", "family": family,
                "grid": grid, "q256": q256, "experts": 1, **metadata, "roles": roles,
                "wire_bytes": 6, "container_bytes": 6, "resident_bytes_resident_mode": 3072}
            groups[f"stack{rank}"] = {"targets": [stack], "format": "TESSERA", "scheme": {
                "structure": "routed_moe", "family": family, "grid": grid,
                "body": body, "plane": plane, "experts": 1, **metadata, "groups": {
                    "w13": {"q256": q256, "rows": 2 * dimension, "columns": dimension, "wire_stride": 2,
                            "roles": [["gate_proj", dimension], ["up_proj", dimension]]},
                    "w2": {"q256": q256, "rows": dimension, "columns": dimension, "wire_stride": 2,
                           "roles": [["down_proj", dimension]]}}}}
        else:
            names, ignore = owned, [stack]
        _wire_file(path / "model.safetensors", names, {
            role["wire"]: _routed_wire(role["role"], dimension) for role in modules.get(stack, {}).get("roles", ())})
        (path / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {name: "model.safetensors" for name in names}}))
        (path / "tessera_part_config.json").write_text(json.dumps({"architectures": ["Example"],
            "quantization_config": {"quant_method": "tessera", "format": "mixed-precision",
                                    "config_groups": groups, "ignore": ignore}}))
        manifest = {"modules": modules, "requires_lanes": [], "totals": {"passthrough_bytes": 0 if modules else 6},
                    "routed_moe": {"quantized_stacks": list(modules), "modules": ignore,
                        "packed_source_tensors": 0, "unpacked_source_tensors": 3,
                        "quantized_source_tensors": 3 if modules else 0,
                        "quantized_logical_units": 3 if modules else 0},
                    "export_partition": {"schema": parts.SCHEMA, "index": rank, "count": count,
                        "identity": identity, "source_tensors": owned,
                        "output_sha256": {"model.safetensors": parts.sha256_file(path / "model.safetensors")}}}
        (path / "tessera_serving_manifest.json").write_text(json.dumps(manifest))
        paths.append(path)
    return source, paths, plan


def test_explicit_plan_cannot_lose_a_whole_stack_to_bf16(tmp_path):
    source, paths, _plan = _moe_plan_parts(tmp_path, encoded=range(21), count=22)
    with pytest.raises(ValueError, match="plan.*stack"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert not (tmp_path / "merged").exists()


def test_complete_explicit_stack_plan_still_merges_partial_matrix(tmp_path):
    source, paths, plan = _moe_plan_parts(tmp_path)
    manifest = parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert set(manifest["modules"]) == set(plan)
    assert manifest["totals"]["units"] == 6


def _with_tables(path, tables):
    """Give one synthetic part a shared-table sidecar and its manifest record (tessera#2934)."""
    pytest.importorskip("safetensors.numpy", reason="the sidecar is a numpy-written safetensors file")
    from tessera.shared_alphabet import SIDECAR_NAME, write_shared_tables

    write_shared_tables(path / SIDECAR_NAME, tables)
    manifest = json.loads((path / "tessera_serving_manifest.json").read_text())
    manifest["shared_alphabets"] = {
        "file": SIDECAR_NAME, "sha256": parts.sha256_file(path / SIDECAR_NAME),
        "tables": {key: len(table) for key, table in sorted(tables.items())}}
    (path / "tessera_serving_manifest.json").write_text(json.dumps(manifest))


@functools.cache
def _shared_unit(seed):
    """``(minor-9 blob, table sha256 hex, table)`` of a real 32x32 E4M3 WINDOW unit whose
    window seed is ``seed``: each seed is another table."""
    torch = pytest.importorskip("torch")
    from tessera.alphabet import E4M3_GRID
    from tessera.export import encode_linear
    from tessera.shared_alphabet import strip_shared_alphabet

    weights = torch.randn(32, 32, generator=torch.Generator().manual_seed(seed))
    return strip_shared_alphabet(encode_linear(weights, grid=E4M3_GRID, q256=1024, scale_refit=0,
                                               window_seed=seed).blob)


def _set_routed_wires(path, blobs):
    """Rewrite one ``_moe_plan_parts`` part's routed wires, one blob per role, and restamp it."""
    manifest = json.loads((path / "tessera_serving_manifest.json").read_text())
    (module,) = manifest["modules"].values()
    names = list(json.loads((path / "model.safetensors.index.json").read_text())["weight_map"])
    _wire_file(path / "model.safetensors", names, {
        role["wire"]: _routed_wire(role["role"], role["rows"], blob) for role, blob in zip(module["roles"], blobs)})
    _change(path, lambda m: m["export_partition"]["output_sha256"].update(
        {"model.safetensors": parts.sha256_file(path / "model.safetensors")}))


def _declare_minor(path, minor=9):
    config_path = path / "tessera_part_config.json"
    config = json.loads(config_path.read_text())
    config["quantization_config"]["schema_minor"] = minor
    config_path.write_text(json.dumps(config))


def test_stock_only_parts_preserve_the_source_config(tmp_path):
    source, paths = _fixture(tmp_path)
    for path in paths:
        _declare_minor(path)
    merged = tmp_path / "stock"
    parts.merge_serving_parts(paths, merged, source)
    assert json.loads((merged / "config.json").read_text()) == json.loads((source / "config.json").read_text())


def _dedup_parts(tmp_path):
    """Two minor-9 parts with one common table.

    Every routed wire is a real minor-9 WINDOW unit: part 0's three name table
    0, part 1's name tables 0 and 1.  Each sidecar holds exactly the tables its
    wires name. Each config declares minor 9.
    """
    pytest.importorskip("safetensors.numpy", reason="the sidecar is a numpy-written safetensors file")
    source, paths, _plan = _moe_plan_parts(tmp_path)
    for path, seeds in zip(paths, ((0, 0, 0), (0, 1, 1))):
        _set_routed_wires(path, [_shared_unit(seed)[0] for seed in seeds])
        _declare_minor(path)
        _with_tables(path, {_shared_unit(seed)[1]: _shared_unit(seed)[2] for seed in seeds})
    return source, paths


def test_the_merge_publishes_the_union_of_the_tables_the_parts_wires_name(tmp_path):
    """tessera#2934, Codex R1 P0-2 on #3086: each part's sidecar is proved against the tables
    its own routed wires name.  The merge publishes one sidecar with each distinct table
    once, and declares minor 9 as every part does."""
    from tessera.container import SHARED_ALPHABET_SCHEMA_MINOR
    from tessera.shared_alphabet import SIDECAR_NAME, read_shared_tables

    source, paths = _dedup_parts(tmp_path)
    for rank, path in enumerate(paths):
        parts.validate_serving_part(path, source, partition=(rank, 2))
    manifest = parts.merge_serving_parts(paths, tmp_path / "merged", source)
    merged = tmp_path / "merged" / SIDECAR_NAME
    want = {_shared_unit(seed)[1]: _shared_unit(seed)[2] for seed in (0, 1)}
    assert len(want) == 2 and read_shared_tables(merged) == want
    assert manifest["shared_alphabets"] == {
        "file": SIDECAR_NAME, "sha256": parts.sha256_file(merged),
        "tables": {key: len(table) for key, table in sorted(want.items())}}
    on_disk = json.loads((tmp_path / "merged" / "tessera_serving_manifest.json").read_text())
    assert on_disk["shared_alphabets"] == manifest["shared_alphabets"]
    config = json.loads((tmp_path / "merged" / "config.json").read_text())["quantization_config"]
    assert config["schema_minor"] == SHARED_ALPHABET_SCHEMA_MINOR
    index = json.loads((tmp_path / "merged" / "model.safetensors.index.json").read_text())
    assert SIDECAR_NAME not in json.dumps(index)
    # Codex R1 P1-3 on #3086: the merged sidecar is priced as the file it is.
    totals, size = manifest["totals"], merged.stat().st_size
    assert totals["shared_alphabet_bytes"] == size
    assert totals["checkpoint_bytes"] == size + sum(
        (tmp_path / "merged" / shard).stat().st_size for shard in set(index["weight_map"].values()))
    assert totals["on_disk_bytes"] == size + sum(m["container_bytes"] for m in manifest["modules"].values())


@pytest.mark.parametrize("minor", [7, 8, 9])
def test_self_contained_parts_without_window_tables_need_no_sidecar(tmp_path, minor):
    """The synthetic TCQ wires have no WINDOW tables."""
    from tessera.shared_alphabet import SIDECAR_NAME

    source, paths, _plan = _moe_plan_parts(tmp_path)
    for path in paths:
        _declare_minor(path, minor)
    parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert not (tmp_path / "merged" / SIDECAR_NAME).exists()


def test_a_part_must_declare_a_minor_a_reader_takes(tmp_path):
    """Refs #3205: a part with no shared table declared any integer minor, so a minor that no
    reader takes merged. A part that omits the minor, or declares the highest readable one,
    still merges."""
    from tessera.container import SCHEMA_MINORS_READ

    source, paths, _plan = _moe_plan_parts(tmp_path)
    parts.merge_serving_parts(paths, tmp_path / "legacy", source)
    for path in paths:
        _declare_minor(path, SCHEMA_MINORS_READ[-1])
    parts.merge_serving_parts(paths, tmp_path / "highest", source)
    for minor in (SCHEMA_MINORS_READ[-1] + 1, True):
        for path in paths:
            _declare_minor(path, minor)
        with pytest.raises(ValueError, match="schema_minor"):
            parts.validate_serving_part(paths[0], source, partition=(0, 2))
        with pytest.raises(ValueError, match="schema_minor"):
            parts.merge_serving_parts(paths, tmp_path / "refused", source)
        assert not (tmp_path / "refused").exists()


def test_legacy_window_parts_merge_only_under_their_own_schema(tmp_path):
    from tessera.shared_alphabet import SIDECAR_NAME, hydrate_shared_alphabet

    blob, key, table = _shared_unit(0)
    from tessera.unit_codec import window_table_bytes

    source, paths, _ = _moe_plan_parts(tmp_path)
    legacy = hydrate_shared_alphabet(blob, {key: table}, window_table_bytes)
    assert legacy[10] == 7
    for path in paths:
        _set_routed_wires(path, [legacy] * 3)
        _declare_minor(path, 7)
    parts.merge_serving_parts(paths, tmp_path / "legacy", source)
    assert not (tmp_path / "legacy" / SIDECAR_NAME).exists()
    _declare_minor(paths[0])
    with pytest.raises(ValueError, match="WINDOW.*shared_alphabet_sha256"):
        parts.validate_serving_part(paths[0], source, partition=(0, 2))
    _set_routed_wires(paths[0], [blob] * 3)
    _with_tables(paths[0], {key: table})
    with pytest.raises(ValueError, match="schema_minor / tp_agnostic"):
        parts.merge_serving_parts(paths, tmp_path / "mixed", source)


@pytest.mark.parametrize("damage, message", [
    ("deleted", r"must hold exactly the shared tables its wires name: missing \['"),
    ("unnamed", r"missing \[\], unnamed \['"),
    ("missing", r"missing \['"),
    ("length", r"of another length \(held, named\) \[\('"),
    ("minor-7", "schema_minor.*7.*shared tables"),
    ("minor-8", "schema_minor.*8.*shared tables"),
    ("stray", r"missing \[\], unnamed \['"),
])
def test_a_part_sidecar_its_routed_wires_do_not_name_refuses(tmp_path, damage, message):
    """Codex R1 P0-2 on #3086: a part's sidecar was proved only against its own manifest
    record, so a part with no sidecar and no record, or with tables no wire names, merged
    into a checkpoint that cannot load.  Each damage is refused by validation and by the
    merge, and nothing is published."""
    from tessera.container import parse, serialize
    from tessera.shared_alphabet import SIDECAR_NAME

    if damage == "stray":
        source, paths, _plan = _moe_plan_parts(tmp_path)
        _with_tables(paths[0], {hashlib.sha256(b"z").hexdigest(): b"z"})
    else:
        source, paths = _dedup_parts(tmp_path)
    blob, key, table = _shared_unit(0)
    if damage == "deleted":
        (paths[0] / SIDECAR_NAME).unlink()
        _change(paths[0], lambda manifest: manifest.pop("shared_alphabets"))
    elif damage == "unnamed":
        _with_tables(paths[0], {key: table, hashlib.sha256(b"z").hexdigest(): b"z"})
    elif damage == "missing":
        _set_routed_wires(paths[0], [blob, _shared_unit(1)[0], _shared_unit(1)[0]])
    elif damage == "length":
        art = parse(blob)
        forged = hashlib.sha256(b"x").digest()
        crafted = serialize(dataclasses.replace(art.manifest, shared_alphabet_sha256=forged),
                            bytes(art.plane_region))
        _set_routed_wires(paths[0], [crafted] * 3)
        _with_tables(paths[0], {forged.hex(): b"x"})
    elif damage == "minor-7":
        for path in paths:
            _declare_minor(path, minor=7)
    elif damage == "minor-8":
        for path in paths:
            _declare_minor(path, minor=8)
    with pytest.raises(ValueError, match="partition 0: .*" + message):
        parts.validate_serving_part(paths[0], source, partition=(0, 2))
    with pytest.raises(ValueError, match="partition 0: .*" + message):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert not (tmp_path / "merged").exists()


@pytest.mark.parametrize("damage, message", [
    ("unrecorded", "declares no shared_alphabets"),
    ("rewritten", "is not the file"),
    ("missing", "is not the file"),
])
def test_a_part_sidecar_its_manifest_does_not_name_refuses(tmp_path, damage, message):
    pytest.importorskip("safetensors.numpy", reason="the sidecar is a numpy-written safetensors file")
    from tessera.shared_alphabet import SIDECAR_NAME, write_shared_tables

    source, paths, _plan = _moe_plan_parts(tmp_path)
    key = hashlib.sha256(b"a").hexdigest()
    if damage == "unrecorded":
        write_shared_tables(paths[0] / SIDECAR_NAME, {key: b"a"})
    else:
        _with_tables(paths[0], {key: b"a"})
        if damage == "missing":
            (paths[0] / SIDECAR_NAME).unlink()
        else:
            write_shared_tables(paths[0] / SIDECAR_NAME, {hashlib.sha256(b"z").hexdigest(): b"z"})
    with pytest.raises(ValueError, match=message):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert not (tmp_path / "merged").exists()


def test_a_part_whose_index_names_the_sidecar_as_a_weight_shard_refuses(tmp_path):
    """Codex R1 P0-1 on #3086: a part keeps its source shard names, so a weight shard named
    as the sidecar is refused by that name, by validation and by the merge."""
    from tessera.shared_alphabet import SIDECAR_NAME

    source, paths, _plan = _moe_plan_parts(tmp_path)
    (paths[0] / "model.safetensors").rename(paths[0] / SIDECAR_NAME)
    index_path = paths[0] / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"] = dict.fromkeys(index["weight_map"], SIDECAR_NAME)
    index_path.write_text(json.dumps(index))
    _change(paths[0], lambda manifest: manifest["export_partition"].update(
        output_sha256={SIDECAR_NAME: parts.sha256_file(paths[0] / SIDECAR_NAME)}))
    message = f"partition 0: the index names {SIDECAR_NAME} as a weight shard"
    with pytest.raises(ValueError, match=message):
        parts.validate_serving_part(paths[0], source, partition=(0, 2))
    with pytest.raises(ValueError, match=message):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert not (tmp_path / "merged").exists()


def test_a_part_whose_index_names_the_sidecar_never_opens_it_while_hashing_ahead(tmp_path, monkeypatch):
    """Codex R3 P1-3 on #3086: the merge hashed each indexed shard ahead on a pool before the
    part's proof refused the reserved name, so a FIFO at the sidecar path blocked a worker
    and the merge never returned.  The pool never opens the sidecar, and the merge refuses
    the part by that name."""
    import errno
    import os
    import threading

    from tessera.shared_alphabet import SIDECAR_NAME

    monkeypatch.setattr(checkpoint_identity, "_affinity_cpus", lambda: 4)
    source, paths, _plan = _moe_plan_parts(tmp_path)
    fifo = paths[0] / SIDECAR_NAME
    os.mkfifo(fifo)
    index_path = paths[0] / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"] = dict.fromkeys(index["weight_map"], SIDECAR_NAME)
    index_path.write_text(json.dumps(index))
    raised = []

    def merge():
        try:
            parts.merge_serving_parts(paths, tmp_path / "merged", source)
        except ValueError as exc:
            raised.append(str(exc))

    worker = threading.Thread(target=merge, daemon=True)
    worker.start()
    worker.join(timeout=120)
    if worker.is_alive():
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))  # release the blocked reader
        worker.join()
        pytest.fail(f"the merge opened {SIDECAR_NAME} (a FIFO) and blocked")
    assert raised == [f"partition 0: the index names {SIDECAR_NAME} as a weight shard; "
                      "that file name is reserved for the part's shared WINDOW tables"]
    with pytest.raises(OSError) as no_reader:
        os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
    assert no_reader.value.errno == errno.ENXIO
    assert not (tmp_path / "merged").exists()


def test_a_part_sidecar_that_is_a_symlink_refuses(tmp_path):
    """Codex R1 P1-4 on #3086: a part's sidecar is read as a regular file, never through a
    symlink, by the part's validation and by the merge."""
    pytest.importorskip("safetensors.numpy", reason="the sidecar is a numpy-written safetensors file")
    from tessera.shared_alphabet import SIDECAR_NAME

    source, paths, _plan = _moe_plan_parts(tmp_path)
    _with_tables(paths[0], {hashlib.sha256(b"a").hexdigest(): b"a"})
    elsewhere = tmp_path / "elsewhere.safetensors"
    (paths[0] / SIDECAR_NAME).rename(elsewhere)
    (paths[0] / SIDECAR_NAME).symlink_to(elsewhere)
    with pytest.raises(ValueError, match="partition 0: .* is a symlink"):
        parts.validate_serving_part(paths[0], source, partition=(0, 2))
    with pytest.raises(ValueError, match="partition 0: .* is a symlink"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert not (tmp_path / "merged").exists()


def test_routed_part_requires_roles(tmp_path):
    source, (path,), plan = _moe_plan_parts(tmp_path, count=1)
    parts.validate_serving_part(path, source, partition=(0, 1))
    stack, = plan
    shard = path / "model.safetensors"
    manifest_path = path / "tessera_serving_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    part = manifest["export_partition"]
    manifest["modules"][stack]["roles"] = []
    _tensor_file(shard, part["source_tensors"])
    part["output_sha256"][shard.name] = parts.sha256_file(shard)
    manifest_path.write_text(json.dumps(manifest))
    (path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": dict.fromkeys(part["source_tensors"], shard.name)}))
    with pytest.raises(ValueError, match=r"\.experts: roles must be a nonempty list"):
        parts.validate_serving_part(path, source, partition=(0, 1))


def test_nvfp4_gather_has_no_activation_scale():
    name = "model.embed_tokens"
    module = dict(structure="embedding_gather", family="TESSERA_NVFP4", roles=[dict(tensor=name + ".weight")])
    assert parts._expected_outputs({name + ".weight"}, {name: module}) == {name + ".wire_bytes"}


def test_routed_nvfp4_input_scales_are_expected_outputs(tmp_path):
    """A routed NVFP4 part writes one A-side scale per role, and merges.

    ``nvfp4_moe_route`` reads ``experts.{e}.{proj}.input_global_scale`` beside
    each wire -- the quantity the dense route reads as
    ``trellis_input_global_scale`` -- and the exporter writes it.  The merge
    once expected only the wires, so every routed NVFP4 part failed its
    written-coverage check on tensors the loader requires (tessera#526, found
    by the GLM-5.3 A4 merge: 864 scales per MoE layer, 43 layers).
    """
    source, paths, plan = _moe_plan_parts(tmp_path, input_scales=True)
    manifest = parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert set(manifest["modules"]) == set(plan)
    index = json.loads((tmp_path / "merged" / "model.safetensors.index.json").read_text())
    assert sum(name.endswith(".input_global_scale") for name in index["weight_map"]) == 6


def test_routed_nvfp4_part_that_drops_one_input_scale_refuses(tmp_path):
    """The expectation bites: a declared scale that was never written refuses."""
    source, paths, _plan = _moe_plan_parts(tmp_path, input_scales=True)
    index_path = paths[0] / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text())["weight_map"]
    del weight_map[sorted(n for n in weight_map if n.endswith(".input_global_scale"))[0]]
    index_path.write_text(json.dumps({"weight_map": weight_map}))
    _tensor_file(paths[0] / "model.safetensors", sorted(weight_map))
    _change(paths[0], lambda m: m["export_partition"]["output_sha256"].update(
        {"model.safetensors": parts.sha256_file(paths[0] / "model.safetensors")}))
    with pytest.raises(ValueError, match="partition 0: written tensor coverage"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert not (tmp_path / "merged").exists()


@pytest.mark.parametrize("field,value", [("grid", "BF16"), ("q256", 896)])
def test_explicit_plan_checks_each_emitted_role(tmp_path, field, value):
    source, paths, _plan = _moe_plan_parts(tmp_path)
    def mutate(manifest):
        next(iter(manifest["modules"].values()))["roles"][0][field] = value
    _change(paths[0], mutate)
    with pytest.raises(ValueError, match="plan"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)


@pytest.mark.parametrize(("keys", "value", "reason"), [
    (("expert_ids", 0), False, "manifest expert metadata differs"),
    (("experts",), True, "manifest expert count differs"),
    (("q256",), 1024.0, "manifest baseline rung differs"),
    (("roles", 0, "source_slice", "expert"), False, "source_slice must retain"),
    (("roles", 0, "q256"), 1024.0, "manifest unit rung differs"),
])
def test_explicit_plan_refuses_manifest_type_drift(tmp_path, keys, value, reason):
    source, paths, _ = _moe_plan_parts(tmp_path, count=1)
    parts.validate_serving_part(paths[0], source, partition=(0, 1))
    parts.merge_serving_parts(paths, tmp_path / "control", source)

    def mutate(manifest):
        record = next(iter(manifest["modules"].values()))
        for key in keys[:-1]:
            record = record[key]
        record[keys[-1]] = value

    _change(paths[0], mutate)
    with pytest.raises(ValueError, match=reason):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert not (tmp_path / "merged").exists()
    with pytest.raises(ValueError, match=reason):
        parts.validate_serving_part(paths[0], source, partition=(0, 1))


def test_explicit_plan_checks_declared_group_rungs(tmp_path):
    source, paths, _plan = _moe_plan_parts(tmp_path)
    path = paths[0] / "tessera_part_config.json"
    config = json.loads(path.read_text())
    scheme = next(iter(config["quantization_config"]["config_groups"].values()))["scheme"]
    scheme["groups"]["w13"]["q256"] = 896
    scheme["expert_classes"][0]["q256"]["w13"] = [896, 896]
    path.write_text(json.dumps(config))
    _change(paths[0], lambda manifest: next(iter(manifest["modules"].values()))[
        "expert_classes"][0]["q256"].update(w13=[896, 896]))
    with pytest.raises(ValueError):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)


def test_explicit_plan_requires_every_source_expert(tmp_path):
    source, paths, _plan = _moe_plan_parts(tmp_path)
    # Omit a role from the source ownership recorded by the module while the
    # corresponding source weight passes through and all file/index checks agree.
    manifest_path = paths[0] / "tessera_serving_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    record = next(iter(manifest["modules"].values()))
    role = record["roles"].pop()
    index_path = paths[0] / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"].pop(role["wire"])
    index["weight_map"][role["source_tensor"]] = "model.safetensors"
    index_path.write_text(json.dumps(index))
    _tensor_file(paths[0] / "model.safetensors", list(index["weight_map"]))
    manifest["export_partition"]["output_sha256"]["model.safetensors"] = parts.sha256_file(paths[0] / "model.safetensors")
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="plan.*coverage"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)


def test_merge_observed_batch_widths_cover_every_part(tmp_path):
    source, paths = _fixture(tmp_path)
    histograms = ({"2": 1, "8": 2}, {"4": 3, "8": 5})
    for path, histogram in zip(paths, histograms):
        def stamped(manifest):
            manifest["encode_batch"] = 8
            manifest["export_partition"]["identity"]["options"]["encode_batch"] = 8
            manifest["encode_batch_observed"] = histogram
        _change(path, stamped)
    merged = parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert merged["encode_batch_observed"] == {"2": 1, "4": 3, "8": 7}


def _stamp_observed(paths, histograms):
    """Give each part the batch schedule and its own observed-width histogram;
    ``None`` leaves that part without the field, as a part exported before it existed."""
    for path, histogram in zip(paths, histograms):
        def stamped(manifest, histogram=histogram):
            manifest["encode_batch"] = 8
            manifest["export_partition"]["identity"]["options"]["encode_batch"] = 8
            if histogram is not None:
                manifest["encode_batch_observed"] = histogram
        _change(path, stamped)


@pytest.mark.parametrize("calls", [
    pytest.param(True, id="boolean"),
    pytest.param(1.5, id="fractional"),
    pytest.param("3", id="string"),
    pytest.param(-1, id="negative"),
])
def test_merge_refuses_an_observed_count_that_is_not_a_nonnegative_integer(tmp_path, calls):
    """A count the input does not establish must not be summed into a histogram."""
    source, paths = _fixture(tmp_path)
    _stamp_observed(paths, ({"2": 1, "8": 2}, {"4": 3, "8": calls}))
    with pytest.raises(ValueError, match=r"partition 1: encode_batch_observed\['8'\]"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert not (tmp_path / "merged").exists()


@pytest.mark.parametrize("histogram, named", [
    pytest.param({"8": 2, "08": 1}, "'08'", id="leading-zero-duplicates-a-width"),
    pytest.param({"8": 2, "0": 1}, "'0'", id="zero-width"),
    pytest.param({"8": 2, "-1": 1}, "'-1'", id="negative-width"),
    pytest.param({"8": 2, "x": 1}, "'x'", id="non-numeric-width"),
    pytest.param({"8": 2, "9": 1}, "'9'", id="width-above-encode-batch"),
    pytest.param([1, 2], "object", id="not-an-object"),
])
def test_merge_refuses_an_observed_histogram_that_is_not_widths_up_to_encode_batch(
        tmp_path, histogram, named):
    """Keys are decimal widths from 1 up to the part's encode_batch, one entry per
    width, and the histogram is an object; anything else is not a width count."""
    source, paths = _fixture(tmp_path)
    _stamp_observed(paths, ({"2": 1, "8": 2}, histogram))
    with pytest.raises(ValueError, match=rf"partition 1: encode_batch_observed.*{named}"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert not (tmp_path / "merged").exists()


def test_merge_omits_the_histogram_when_any_part_lacks_it(tmp_path):
    """A partial observation is not a histogram of the whole merged run."""
    source, paths = _fixture(tmp_path)
    _stamp_observed(paths, ({"2": 1, "8": 2}, None))
    merged = parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert "encode_batch_observed" not in merged


def test_native_window_bits_matches_dense_kernel_roster():
    from tessera import kernel_roster

    assert (parts.NATIVE_WINDOW_BITS,) == kernel_roster.WINDOW_BITS_SUPPORTED


@pytest.mark.parametrize("family", ["TESSERA_BF16", "TESSERA_FP8"])
@pytest.mark.parametrize("window_bits", [12, 15])
def test_native_dense_pricing_refuses_non_14_window_bits(family, window_bits):
    role = {"rows": 64, "cols": 32, "rates": [4] * 32, "window_bits": window_bits, "tile_rows": 512}
    with pytest.raises(ValueError, match=r"native dense window layout.*window_bits"):
        parts.dense_resident_bytes_resident_mode(family, 64, 32, native_roles=[role])


@pytest.mark.parametrize("window_bits", [12, 15])
def test_native_dense_nvfp4_pricing_refuses_non_14_window_bits(window_bits):
    role = {"rows": 32, "cols": 256, "rates": [2] * 256, "arity": 2, "half": 16,
            "window_bits": window_bits, "tile_rows": 512}
    with pytest.raises(ValueError, match=r"native E2M1 WINDOW role layout.*window_bits"):
        parts.dense_resident_bytes_resident_mode("TESSERA_NVFP4", 32, 256, native_roles=[role])


@pytest.mark.parametrize("family,elem_bytes,extra_table", [
    ("TESSERA_BF16", 2, 0),
    ("TESSERA_FP8", 1, 256),
])
def test_native_dense_pricing_accepts_l14_and_keeps_torch_window_reference(family, elem_bytes, extra_table):
    role = {"rows": 64, "cols": 32, "rates": [4] * 32, "window_bits": 14, "tile_rows": 512}
    expected_native = (
        64 * 4                      # route row_scale buffer
        + 512 * 32 * 4 // 8         # padded words
        + (1 << 14) * elem_bytes + extra_table
        + 64 * 4 + 16 + 32 * 8      # role scale, run entry, perm/init
    )
    assert parts.dense_resident_bytes_resident_mode(family, 64, 32, native_roles=[role]) == expected_native
    assert parts.dense_resident_bytes_resident_mode(family, 64, 32, decoder="torch_window") == (
        64 * 32 * elem_bytes + 64 * 4
    )


@pytest.mark.parametrize("family", ["TESSERA_BF16", "TESSERA_FP8", "TESSERA_NVFP4"])
@pytest.mark.parametrize("window_bits", [12, 15])
def test_native_routed_unit_pricing_refuses_non_14_window_bits(family, window_bits):
    with pytest.raises(ValueError, match=r"native routed window layout.*window_bits"):
        parts.routed_window_unit_resident_bytes(
            family, 64, 32, (4,) * 32, window_bits=window_bits, tile_rows=512
        )


@pytest.mark.parametrize("family,expected", [
    ("TESSERA_BF16", 512 * 32 * 4 // 8 + 64 * 4 + 32 * 4 + 4),
    ("TESSERA_FP8", 512 * 32 * 4 // 8 + 64 * 4 + 32 * 4 + 4),
    # The 2^14 code table is the stack's (held_table_bytes, tessera#2560).
    # 32 tuples in one 128-tuple item: the routed stack cuts its last tile (tessera#2694).
    ("TESSERA_NVFP4", 128 * 32 * 4 // 8 + 64 * 32 // 32 + 16 + 4 + 16 + 32 * 8 + 16),
])
def test_native_routed_unit_pricing_accepts_l14(family, expected):
    assert parts.routed_window_unit_resident_bytes(
        family, 64, 32, (4,) * 32, window_bits=14, tile_rows=512
    ) == expected


@pytest.mark.parametrize("window_bits", [12, 15])
def test_native_routed_fused_table_and_unit_pricing_refuse_non_14_window_bits(window_bits):
    for element_bytes in (1, 2):
        with pytest.raises(ValueError, match=r"window_bits"):
            parts.routed_fused_table_bytes(window_bits, element_bytes=element_bytes)
    for family, element_bytes in (("TESSERA_BF16", 2), ("TESSERA_FP8", 1), ("TESSERA_FP8", 2)):
        with pytest.raises(ValueError, match=r"window_bits"):
            parts.routed_fused_unit_bytes(window_bits, 128, family=family, table_element_bytes=element_bytes)
    with pytest.raises(ValueError, match=r"E2M1.*window_bits"):
        parts.routed_fused_unit_bytes(window_bits, 256, family="TESSERA_NVFP4")


def test_native_routed_fused_table_and_unit_pricing_accept_l14():
    assert parts.routed_fused_table_bytes(14, element_bytes=1) == 1 << 14
    assert parts.routed_fused_table_bytes(14, element_bytes=2) == 2 * (1 << 14)
    assert parts.routed_fused_unit_bytes(14, 128, family="TESSERA_BF16", table_element_bytes=2) == (
        2 * (1 << 14) + 4 * parts.ROUTED_FUSED_RUN_PAIR_INTS + 4 * parts.ROUTED_FUSED_BDESC_INTS * 4
    )
    assert parts.routed_fused_unit_bytes(14, 128, family="TESSERA_FP8", table_element_bytes=1) == (
        (1 << 14) + 4 * parts.ROUTED_FUSED_RUN_PAIR_INTS + 4 * parts.ROUTED_FUSED_BDESC_INTS * 4
    )
    assert parts.routed_fused_unit_bytes(14, 256, family="TESSERA_NVFP4") == 32 + 16 * 4 + 4


@pytest.mark.parametrize("tamper", [None, "method", "manifest", "plan", "group"])
def test_part_activation_agrees_with_its_plan_and_method(tmp_path, tamper):
    source, paths, plan = _moe_plan_parts(tmp_path)
    stack = list(plan)[1]
    for path in paths:
        _change(path, lambda m: m["export_partition"]["identity"]["options"]["plan"][stack].update(
            {} if tamper == "plan" else {"activation_contract": FP8_T2}))
    path = paths[1]
    config_path = path / "tessera_part_config.json"
    config = json.loads(config_path.read_text())
    qconfig = config["quantization_config"]
    qconfig["config_groups"]["stack1"]["scheme"].update(activation_contract=FP8_T2, native_library="tessera_regdirect_routed")
    if tamper == "group":
        qconfig["config_groups"]["stack1"]["scheme"]["groups"]["w2"]["activation_contract"] = "fp8_per_token_dynamic"
    if tamper != "method":
        qconfig["quant_method"] = "tessera_activation_v1"
    config_path.write_text(json.dumps(config))
    if tamper != "manifest":
        _change(path, lambda m: m["modules"][stack].update(activation_contract=FP8_T2, native_library="tessera_regdirect_routed"))
    out = tmp_path / "merged"
    if tamper:
        reason = {"method": "activation_contract selections require quant_method 'tessera_activation_v1'",
                  "group": "activation_contract=.*fp8_per_token_dynamic"}.get(tamper, "activation_contract")
        with pytest.raises(ValueError, match=reason):
            parts.merge_serving_parts(paths, out, source)
        assert not out.exists()
    else:
        parts.validate_serving_part(path, source)
        _change(paths[0], lambda m: m.update(vllm_fp4_predicate={
            "quant_method": "tessera", "attested": {"version": "0.28.0"}}))
        manifest = parts.merge_serving_parts(paths, out, source)
        assert manifest["vllm_fp4_predicate"]["quant_method"] == "tessera_activation_v1"
        assert "tessera_activation_v1" in manifest["vllm_fp4_predicate"]["reason"]
        merged = json.loads((out / "config.json").read_text())["quantization_config"]
        assert merged["quant_method"] == "tessera_activation_v1"
        assert merged["config_groups"]["stack1"]["scheme"]["activation_contract"] == FP8_T2


class _StrSub(str):
    pass


@pytest.mark.parametrize("price,args,layout,expected", [
    (parts.dense_resident_bytes_resident_mode, ("TESSERA_FP8", 64, 32),
     {"native_roles": [{"rows": 64, "cols": 32, "rates": [4] * 32,
                        "window_bits": 14, "tile_rows": 512}]}, 25616),
    (parts.dense_resident_bytes_resident_mode, ("TESSERA_NVFP4", 32, 256),
     {"native_roles": [{"rows": 32, "cols": 256, "rates": [2] * 256, "arity": 2,
                        "half": 16, "window_bits": 14, "tile_rows": 512}]}, 25980),
    (parts.routed_window_unit_resident_bytes, ("TESSERA_FP8", 64, 32, [4] * 32),
     {"window_bits": 14, "tile_rows": 512}, 8580),
    (parts.routed_window_part_resident_bytes, (2,), {}, 24),
    (parts.routed_fused_table_bytes, (14,), {"element_bytes": 1}, 16384),
    (parts.routed_fused_unit_bytes, (14, 128), {"table_element_bytes": 1}, 16608),
    (parts.routed_fused_unit_bytes, (14, 256), {"family": "TESSERA_NVFP4"}, 100),
    (parts.dense_resident_bytes_resident_mode, ("TESSERA_NVFP4", 32, 256),
     {"decoder": "torch_window", "activation_contract": NVFP4_T2}, 4608),
    (parts.routed_fused_unit_bytes, (14, 256),
     {"family": "TESSERA_NVFP4", "activation_contract": NVFP4_T2}, 96),
], ids=["dense-fp8", "dense-a4", "routed-unit", "routed-part", "routed-table",
        "fused-fp8", "fused-a4", "dense-a4-t2", "fused-a4-t2"])
def test_resident_pricing_requires_a_supported_backend(price, args, layout, expected):
    assert price(*args, **layout) == expected
    for backend in ("rocm", "amd", "hip", "metal", "unknown", None, True, False,
                    "", " cuda ", "CUDA", UserString("cuda"), _StrSub("cuda")):
        with pytest.raises(ValueError, match=rf"backend {backend!r}.*cuda"):
            price(*args, **layout, backend=backend)
    assert price(*args, **layout, backend="cuda") == expected


@pytest.mark.parametrize("carrier,reason", [
    ("target_platform", "target_platform disagrees with sealed export identity"),
    ("scheme", "native_library disagrees with manifest"),
    ("manifest", "native_library disagrees with manifest"),
    ("wrong_price", "native_library disagrees with sealed export identity"),
    ("missing_stack", "native_library disagrees with sealed export identity"),
    ("invalid_map", "native_library disagrees with sealed export identity"),
    ("missing_scheme_price", "native_library disagrees with sealed export identity"),
    ("missing_manifest_price", "native_library disagrees with sealed export identity"),
])
def test_partition_merge_refuses_different_native_library_prices(tmp_path, carrier, reason):
    source, paths, plan = _moe_plan_parts(tmp_path)
    libraries = dict.fromkeys(plan, "e4m3mma")
    last = list(plan)[-1]
    if carrier == "wrong_price":
        libraries[last] = "e4m3"
    elif carrier == "missing_stack":
        del libraries[last]
    for rank, (stack, path) in enumerate(zip(plan, paths)):
        manifest_path = path / "tessera_serving_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        options = manifest["export_partition"]["identity"]["options"]
        options["target_platform"] = manifest["target_platform"] = "sm_121"
        options["native_libraries"] = [] if carrier == "invalid_map" else libraries
        module = manifest["modules"][stack]
        config_path = path / "tessera_part_config.json"
        config = json.loads(config_path.read_text())
        scheme = config["quantization_config"]["config_groups"][f"stack{rank}"]["scheme"]
        scheme["native_library"] = module["native_library"] = "e4m3mma"
        if stack == last:
            if carrier == "target_platform":
                manifest["target_platform"] = "sm_86"
            elif carrier == "scheme":
                scheme["native_library"] = "e4m3"
            elif carrier == "manifest":
                module["native_library"] = "e4m3"
            elif carrier == "missing_scheme_price":
                del scheme["native_library"]
            elif carrier == "missing_manifest_price":
                del module["native_library"]
        config_path.write_text(json.dumps(config))
        manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=reason):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)


@pytest.mark.parametrize("changed", ["e4m3", None, "value"])
def test_dense_native_library_partition_agreement(changed):
    module = {"family": "TESSERA_FP8", "native_library": "e4m3mma"}
    scheme = dict(module, structure="dense")
    groups = {"layer": {"targets": ["layer"], "scheme": scheme}}
    config = {"config_groups": groups, "quant_method": parts.checkpoint_quant_method(groups)}
    assert parts._validate_part_schemes(config, {"layer": module}, 0, {}) == {"layer": scheme}
    if changed is None:
        del scheme["native_library"]
    else:
        scheme["native_library"] = changed
    with pytest.raises(ValueError, match="layer.*native_library"):
        parts._validate_part_schemes(config, {"layer": module}, 0, {})


def test_rdna_dense_resident_pricing_per_platform():
    from tessera.metadata import FP8_T2

    rates = [3] * 16 + [5] * 16
    role_w = {"rows": 64, "cols": 32, "rates": rates, "window_bits": 14, "tile_rows": 64}
    role_a4 = {"rows": 64, "cols": 32, "rates": rates, "arity": 2, "half": 16, "window_bits": 14, "tile_rows": 64}

    # Exact closed-form Wave32 RDNA stack bytes (E=1, P=1, T=1, G=2, rate_sum=8, L=14).
    # BF16 / FP8 dense routes also register a rows*4 FP32 row_scale/scale_b buffer.
    window_role = 128 * 8 + 32 * 2 + 4 * 5 + 8 * 2 + 4 * 64
    bf16_role = window_role + 2 * (1 << 14)
    fp8_role = window_role + (1 << 14)
    a4_role = 64 * 1 * 1 * (8 + 2) + 4 * 1 * 5 + 8 * 2 + 1 * (1 << 14) + 20

    for platform in sorted(parts.RDNA_PRICING_PLATFORMS):
        assert parts.dense_resident_bytes_resident_mode(
            "TESSERA_BF16", 128, 32, native_roles=[role_w, role_w], backend=platform,
        ) == 128 * 4 + 2 * bf16_role
        assert parts.dense_resident_bytes_resident_mode(
            "TESSERA_FP8", 128, 32, native_roles=[role_w, role_w], backend=platform,
        ) == 128 * 4 + 2 * fp8_role
        assert parts.dense_resident_bytes_resident_mode(
            "TESSERA_FP8", 128, 32, native_roles=[role_w, role_w],
            backend=platform, activation_contract=FP8_T2,
        ) == 128 * 4 + 2 * fp8_role
        # RDNA NVFP4 deletes trellis_input_global_scale (input_global is a Python float).
        assert parts.dense_resident_bytes_resident_mode(
            "TESSERA_NVFP4", 128, 32, native_roles=[role_a4, role_a4], backend=platform,
        ) == 2 * a4_role
        # RDNA refuses W4A4 T2 closed by name.
        with pytest.raises(ValueError, match="two-term|e2m1_group16_ue4m3_dynamic_t2|W4A4"):
            parts.dense_resident_bytes_resident_mode(
                "TESSERA_NVFP4", 64, 32, native_roles=[role_a4],
                backend=platform, activation_contract=NVFP4_T2,
            )
        # CUDA-only routed_fused helpers stay CUDA-only and refuse RDNA platforms.
        for cuda_only, args, kw in (
            (parts.routed_window_unit_resident_bytes, ("TESSERA_FP8", 64, 32, [4] * 32),
             {"window_bits": 14, "tile_rows": 512}),
            (parts.routed_window_part_resident_bytes, (2,), {}),
            (parts.routed_fused_table_bytes, (14,), {"element_bytes": 1}),
            (parts.routed_fused_unit_bytes, (14, 128), {"table_element_bytes": 1}),
        ):
            with pytest.raises(ValueError, match=rf"backend {platform!r}.*cuda"):
                cuda_only(*args, **kw, backend=platform)

    # Unsupported or non-exact RDNA tokens are refused.
    for bad in ("gfx1100", "gfx942", "gfx1201 ", "GFX1201", UserString("gfx1201"), _StrSub("gfx1201")):
        with pytest.raises(ValueError, match=rf"backend {bad!r}"):
            parts.dense_resident_bytes_resident_mode(
                "TESSERA_FP8", 64, 32, native_roles=[role_w], backend=bad,
            )

    # dense_static_scale_bytes is 0 on RDNA (nvfp4_route deletes trellis_input_global_scale)
    # and 4 per static NVFP4 dense module on CUDA — shared by export_serving and merge_serving_parts.
    modules = {
        "m0": {"family": "TESSERA_NVFP4", "activation_contract": "e2m1_group16_ue4m3_static"},
        "m1": {"family": "TESSERA_BF16"},
        "moe": {"family": "TESSERA_NVFP4", "structure": "routed_moe"},
    }
    assert parts.dense_static_scale_bytes(modules, backend="cuda") == 4
    for platform in sorted(parts.RDNA_PRICING_PLATFORMS):
        assert parts.dense_static_scale_bytes(modules, backend=platform) == 0
    with pytest.raises(ValueError, match="backend 'gfx1100'"):
        parts.dense_static_scale_bytes(modules, backend="gfx1100")


def test_rdna_triton_fallback_refuses_non_512_tile_rows():
    """RDNA one-term dense fallback runs PreparedDenseNativeModule (TILE_ROWS=512);
    pricing an ineligible role at tile_rows=64 must fail closed instead of pricing
    a wrong 64-row CUDA tile."""
    for platform in sorted(parts.RDNA_PRICING_PLATFORMS):
        for family in ("TESSERA_BF16", "TESSERA_FP8"):
            for rates in ([4] * 24, [3, 4] * 16):
                bad_role = {"rows": 64, "cols": len(rates), "rates": rates,
                            "window_bits": 14, "tile_rows": 64}
                with pytest.raises(ValueError, match="tile_rows=512"):
                    parts.dense_resident_bytes_resident_mode(
                        family, 64, len(rates), native_roles=[bad_role], backend=platform,
                    )
                good_role = {**bad_role, "tile_rows": 512}
                assert parts.dense_resident_bytes_resident_mode(
                    family, 64, len(rates), native_roles=[good_role], backend=platform,
                ) == parts.dense_resident_bytes_resident_mode(
                    family, 64, len(rates), native_roles=[good_role], backend="cuda",
                )


def test_dense_fused_pricing_constants_match_owners():
    """Pin resident_pricing leaf constants equal to their normative owners (Core Principle 3)."""
    from tessera import resident_pricing, window_geometry, window_layout
    from tessera.serving import dispatch_spec

    assert resident_pricing.NATIVE_TILE_ROWS == window_geometry.TILE_ROWS
    assert resident_pricing.FUSED_DENSE_MIN_COLS == dispatch_spec.FUSED_WINDOW_MIN_COLUMNS
    assert resident_pricing.FUSED_DENSE_ROW_QUANTUM == dispatch_spec.FUSED_DENSE_ROW_QUANTUM
    assert resident_pricing.DENSE_BF16_RATE_MAX == window_layout.DENSE_WINDOW_RATE_MAX
    assert resident_pricing.DENSE_BF16_RATE_MAX == window_layout.DENSE_RATE_MAX["value"]
    assert resident_pricing.FUSED_RATE_MAX == window_layout.DENSE_RATE_MAX["e4m3"]


def test_dense_fused_lanes_match_native_window():
    """Pin resident_pricing.DENSE_NATIVE_LANES equal to native_window.DENSE_LANES (torch lane)."""
    pytest.importorskip("torch")
    from tessera import resident_pricing
    from tessera.serving import native_window

    assert set(resident_pricing.DENSE_NATIVE_LANES) == set(native_window.DENSE_LANES)


@pytest.mark.parametrize("family,library,elem_bytes,rates", [
    ("TESSERA_FP8", "e4m3mma", 1, [4] * 256),
    ("TESSERA_FP8", "e4m3", 2, [4] * 256),
    ("TESSERA_FP8", "e4m3mma", 1, [3, 4] * 128),
    ("TESSERA_FP8", "e4m3", 2, [3, 4] * 128),
    ("TESSERA_BF16", "value", 2, [4] * 256),
    ("TESSERA_BF16", "value", 2, [9] * 128),
    ("TESSERA_BF16", "value", 2, [13, 14] * 64),
])
def test_dense_fused_pricing_exact_formula_and_triton_delta(family, library, elem_bytes, rates):
    cols = len(rates)
    rows = 128
    role = {"rows": rows, "cols": cols, "rates": rates, "window_bits": 14, "tile_rows": 512}
    padded = 512
    words = padded * sum(rates) // 8
    expected_fused = (
        rows * 4                                    # route row_scale / scale_b buffer
        + words                                     # packed words
        + rows * 4                                  # role wscale
        + cols * 4                                  # role init
        + 4                                         # fused_has_init
        + 32                                        # fused_runs
        + (cols // 32) * 12 * 4                     # fused_bdesc
        + (1 << 14) * elem_bytes                    # fused_table16
    )
    assert parts.dense_resident_bytes_resident_mode(
        family, rows, cols, native_roles=[role], native_library=library,
    ) == expected_fused
    assert parts.dense_resident_bytes_resident_mode(
        family, rows, cols, native_roles=[role], native_library=library, lane="fused",
    ) == expected_fused
    if family == "TESSERA_FP8":
        assert parts.dense_resident_bytes_resident_mode(
            family, rows, cols, native_roles=[role], native_library=library,
            activation_contract=FP8_T2,
        ) == expected_fused

    # Explicit LANE_TRITON keeps Triton-only planes (table / codes+native, runs, perm).
    n_runs = len(set(rates))
    triton_tables = (1 << 14) * (2 if family == "TESSERA_BF16" else 1) + (256 if family == "TESSERA_FP8" else 0)
    expected_triton = rows * 4 + words + triton_tables + rows * 4 + n_runs * 16 + cols * 8
    assert parts.dense_resident_bytes_resident_mode(
        family, rows, cols, native_roles=[role], lane="triton",
    ) == expected_triton
    # Exact per-role delta between LANE_FUSED (retired Triton planes) and LANE_TRITON.
    fused_extra = (1 << 14) * elem_bytes + 4 + 32 + (cols // 32) * 12 * 4
    triton_retired = triton_tables + n_runs * 16 + cols * 4
    assert expected_fused - expected_triton == fused_extra - triton_retired


def test_dense_fused_pricing_fails_closed_on_missing_or_invalid_library_and_lane():
    fused_role = {"rows": 128, "cols": 256, "rates": [4] * 256, "window_bits": 14, "tile_rows": 512}
    triton_only_role = {"rows": 64, "cols": 64, "rates": [4] * 64, "window_bits": 14, "tile_rows": 512}

    # Missing native_library on fused-eligible CUDA dense modules fails closed (no table-width guess).
    for family in ("TESSERA_FP8", "TESSERA_BF16"):
        with pytest.raises(ValueError, match="native_library"):
            parts.dense_resident_bytes_resident_mode(family, 128, 256, native_roles=[fused_role])
        with pytest.raises(ValueError, match="native_library"):
            parts.dense_resident_bytes_resident_mode(family, 128, 256, native_roles=[fused_role], lane="fused")

    # Wrong-family, unknown, or non-exact-str native_library fails closed on both lanes.
    for family, bad_lib in (
        ("TESSERA_FP8", "value"),
        ("TESSERA_FP8", "unknown"),
        ("TESSERA_FP8", UserString("e4m3mma")),
        ("TESSERA_FP8", _StrSub("e4m3mma")),
        ("TESSERA_BF16", "e4m3mma"),
        ("TESSERA_BF16", "e4m3"),
        ("TESSERA_BF16", _StrSub("value")),
    ):
        for role, rows, cols, lane in ((fused_role, 128, 256, None), (triton_only_role, 64, 64, None),
                                       (fused_role, 128, 256, "triton")):
            with pytest.raises(ValueError, match="native_library"):
                parts.dense_resident_bytes_resident_mode(
                    family, rows, cols, native_roles=[role], native_library=bad_lib, lane=lane,
                )

    # Unknown lane fails closed.
    for bad_lane in ("unknown", "", True, UserString("fused"), _StrSub("fused")):
        with pytest.raises(ValueError, match="lane"):
            parts.dense_resident_bytes_resident_mode(
                "TESSERA_FP8", 128, 256, native_roles=[fused_role], native_library="e4m3mma", lane=bad_lane,
            )

    # lane="fused" on ineligible shapes/rates fails closed by reason.
    for family, lib, role in (
        ("TESSERA_FP8", "e4m3mma", triton_only_role),
        ("TESSERA_FP8", "e4m3mma", {"rows": 62, "cols": 256, "rates": [4] * 256, "window_bits": 14, "tile_rows": 512}),
        ("TESSERA_FP8", "e4m3mma", {"rows": 128, "cols": 256, "rates": [9] * 256, "window_bits": 14, "tile_rows": 512}),
        ("TESSERA_FP8", "e4m3mma", {"rows": 128, "cols": 256, "rates": [2, 4] * 128, "window_bits": 14, "tile_rows": 512}),
        ("TESSERA_BF16", "value", {"rows": 128, "cols": 128, "rates": [2, 3, 4, 3] * 32, "window_bits": 14, "tile_rows": 512}),
    ):
        with pytest.raises(ValueError, match="LANE_FUSED"):
            parts.dense_resident_bytes_resident_mode(
                family, role["rows"], role["cols"], native_roles=[role], native_library=lib, lane="fused",
            )

    # Two-term dense FP8 requires LANE_FUSED: refuses lane="triton" and refuses ineligible shapes.
    with pytest.raises(ValueError, match="LANE_FUSED"):
        parts.dense_resident_bytes_resident_mode(
            "TESSERA_FP8", 128, 256, native_roles=[fused_role], activation_contract=FP8_T2, lane="triton",
        )
    with pytest.raises(ValueError, match="LANE_FUSED"):
        parts.dense_resident_bytes_resident_mode(
            "TESSERA_FP8", 64, 64, native_roles=[triton_only_role],
            activation_contract=FP8_T2, native_library="e4m3mma",
        )

    # RDNA backend refuses CUDA lane="fused" and CUDA native_library, and prices
    # RDNA-ineligible 128x256 alternating rates as LANE_TRITON (never CUDA LANE_FUSED).
    alt_128x256 = {"rows": 128, "cols": 256, "rates": [3, 4] * 128, "window_bits": 14, "tile_rows": 512}
    with pytest.raises(ValueError, match="LANE_FUSED"):
        parts.dense_resident_bytes_resident_mode(
            "TESSERA_FP8", 128, 256, native_roles=[alt_128x256], backend="gfx1201", lane="fused",
        )
    with pytest.raises(ValueError, match="native_library"):
        parts.dense_resident_bytes_resident_mode(
            "TESSERA_FP8", 128, 256, native_roles=[alt_128x256], backend="gfx1201", native_library="e4m3mma",
        )
    assert parts.dense_resident_bytes_resident_mode(
        "TESSERA_FP8", 128, 256, native_roles=[alt_128x256], backend="gfx1201",
    ) == parts.dense_resident_bytes_resident_mode(
        "TESSERA_FP8", 128, 256, native_roles=[alt_128x256], backend="cuda", lane="triton",
    )


def test_the_publication_gate_accepts_a_stated_tp_axis():
    """#2406: the plan's ``tp_axis`` reaches publication and the gate holds its vocabulary."""
    name = "model.layers.0.mlp.down_proj"
    modules = {name: {"family": "TESSERA_FP8", "structure": "dense", "roles": [
        {"tensor": name + ".weight", "role": "down_proj", "rows": 32, "cols": 32, "grid": "E4M3", "q256": 1024}]}}
    groups = {"dense": {"targets": [name], "scheme": {"family": "TESSERA_FP8"}}}
    entry = {"grid": "E4M3", "q256": 1024}
    parts.validate_explicit_plan({name + ".weight": dict(entry, tp_axis="row")}, modules, groups)
    with pytest.raises(ValueError, match="tp_axis 'rows' is not one of"):
        parts.validate_explicit_plan({name + ".weight": dict(entry, tp_axis="rows")}, modules, groups)


def test_merge_requires_matching_group_axes(tmp_path):
    source, paths, _ = _moe_plan_parts(tmp_path, count=1)
    part, = paths
    config = part / "tessera_part_config.json"
    doc = json.loads(config.read_text())
    group, = doc["quantization_config"]["config_groups"].values()
    axes = {"w13": "column", "w2": "row"}
    for name, axis in axes.items():
        group["scheme"]["groups"][name]["tp_axis"] = axis
    config.write_text(json.dumps(doc))

    def stamp(manifest):
        module, = manifest["modules"].values()
        module["groups"] = {name: {"tp_axis": axis} for name, axis in axes.items()}

    _change(part, stamp)
    parts.validate_serving_part(part, source, partition=(0, 1))
    axes["w13"] = "row"
    _change(part, stamp)
    with pytest.raises(ValueError, match="tp_axis"):
        parts.merge_serving_parts(paths, tmp_path / "mixed", source)


@pytest.mark.parametrize("group,axis", [("w13", "row"), ("w2", "none")])
def test_routed_scheme_rejects_a_wrong_axis(tmp_path, group, axis):
    from tessera.serving.scheme import validate_tessera_moe_scheme

    _, (part,), _ = _moe_plan_parts(tmp_path, count=1)
    doc = json.loads((part / "tessera_part_config.json").read_text())
    scheme = doc["quantization_config"]["config_groups"]["stack0"]["scheme"]
    validate_tessera_moe_scheme(scheme, "stack")
    scheme["groups"][group]["tp_axis"] = axis
    with pytest.raises(ValueError, match="tp_axis"):
        validate_tessera_moe_scheme(scheme, "stack")


# tessera#3157: an internal part binds its shards by size; only a release binds them by sha256.


def _payload_hash_spy(monkeypatch, refuse=False):
    """Every ``sha256_file`` path, in each module that names it; ``refuse`` fails a shard payload."""
    hashed = []
    real = checkpoint_identity.sha256_file

    def spy(path):
        if refuse and str(path).endswith(".safetensors"):
            raise AssertionError(f"hashed a shard payload: {path}")
        hashed.append(Path(path))
        return real(path)

    # The exporter modules need torch; a test that drives them has imported them.
    for module in (checkpoint_identity, parts, *(sys.modules[name] for name in (
            "tessera.export_serving", "tessera.export") if name in sys.modules)):
        monkeypatch.setattr(module, "sha256_file", spy)
    return hashed


def _size_parts(tmp_path, ranks=(0, 1), **kwargs):
    """``_fixture``'s parts, the ``ranks`` stamped the way a default export stamps them."""
    source, paths = _fixture(tmp_path, **kwargs)
    for rank in ranks:
        def size_mode(manifest, path=paths[rank]):
            part = manifest["export_partition"]
            part["identity"]["source"] = parts.source_part_identity(
                source, part["identity"]["source"]["files"], verify_digests=False)
            part["identity"]["options"]["verify_digests"] = False
            part["output_sizes"] = {name: (path / name).stat().st_size for name in part.pop("output_sha256")}
        _change(paths[rank], size_mode)
    return source, paths


def test_a_size_stamp_reads_no_shard_payload(tmp_path, monkeypatch):
    source, _ = _fixture(tmp_path, two_shards=True)
    digests = parts.source_part_identity(source, [SHARD_A])
    _payload_hash_spy(monkeypatch, refuse=True)
    sizes = parts.source_part_identity(source, [SHARD_A], verify_digests=False)
    assert sizes == {**digests, "file_digest": "st_size",
                     "files": {SHARD_A: (source / SHARD_A).stat().st_size}}
    whole = parts.source_identity(source, verify_digests=False)
    assert whole["files"] == {name: (source / name).stat().st_size for name in (SHARD_A, SHARD_B)}
    assert whole["file_digest"] == "st_size"


def test_a_size_stamp_and_a_sha256_pass_never_prove_each_other(tmp_path):
    source, _ = _fixture(tmp_path)
    sizes = parts.source_part_identity(source, verify_digests=False)
    digests = parts.source_part_identity(source)
    parts.prove_source_part(sizes, parts.source_part_identity(source, verify_digests=False), "part 0")
    for stamp, whole in ((sizes, digests), (digests, sizes)):
        with pytest.raises(ValueError, match="part 0: the source stamp binds shards by .* the source pass by"):
            parts.prove_source_part(stamp, whole, "part 0")


def test_size_parts_merge_without_hashing_a_shard_payload(tmp_path, monkeypatch):
    source, paths = _size_parts(tmp_path, two_shards=True)
    _payload_hash_spy(monkeypatch, refuse=True)
    for path in paths:
        parts.validate_serving_part(path, source)
    manifest = parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert manifest["export_identity"]["source"] == parts.source_part_identity(source, verify_digests=False)
    assert [row["output_sizes"] for row in manifest["merged_from"]] == [
        {"model.safetensors": (path / "model.safetensors").stat().st_size} for path in paths]
    assert all("output_sha256" not in row for row in manifest["merged_from"])


@pytest.mark.parametrize("change", ["grown", "truncated", "renamed"])
def test_a_size_part_whose_output_moved_is_refused(tmp_path, change):
    source, paths = _size_parts(tmp_path)
    shard = paths[1] / "model.safetensors"
    raw = shard.read_bytes()
    match = "partition 1: output size mismatch: model.safetensors"
    if change == "renamed":
        header = struct.unpack_from("<Q", raw)[0]
        name = next(iter(parts.tensor_names(shard))).encode()
        raw = raw[:8 + header].replace(name, name[:-1] + b"X") + raw[8 + header:]
        match = "partition 1: index disagrees with actual tensor headers"
    shard.write_bytes(raw + b"\0" if change == "grown" else raw[:-1] if change == "truncated" else raw)
    with pytest.raises(ValueError, match=match):
        parts.validate_serving_part(paths[1], source)
    with pytest.raises(ValueError, match=match):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)


def test_a_size_part_is_refused_by_a_release_merge(tmp_path):
    source, paths = _size_parts(tmp_path)
    match = "partition 0: binds its shards by size; a release needs sha256 parts, re-export with --verify-digests"
    with pytest.raises(ValueError, match=match):
        parts.validate_serving_part(paths[0], source, verify_digests=True)
    with pytest.raises(ValueError, match=match):
        parts.merge_serving_parts(paths, tmp_path / "merged", source, verify_digests=True)
    assert not (tmp_path / "merged").exists()


def test_a_merge_refuses_parts_of_two_digest_modes(tmp_path):
    source, paths = _size_parts(tmp_path, ranks=(1,))
    with pytest.raises(ValueError, match="identity mismatch"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)


@pytest.mark.parametrize("forgery", ["sizes_under_sha256_seal", "sha256_under_size_seal",
                                     "both", "neither", "sha256_stamp_under_size_seal"])
def test_a_part_whose_digest_fields_disagree_with_its_seal_is_refused(tmp_path, forgery):
    source, paths = _fixture(tmp_path) if forgery == "sizes_under_sha256_seal" else _size_parts(tmp_path)
    path = paths[0]
    size = (path / "model.safetensors").stat().st_size
    digest = parts.sha256_file(path / "model.safetensors")

    def forge(manifest):
        part = manifest["export_partition"]
        if forgery == "sizes_under_sha256_seal":
            part["output_sizes"] = {"model.safetensors": size}
            del part["output_sha256"]
        elif forgery == "sha256_under_size_seal":
            part["output_sha256"] = {"model.safetensors": digest}
            del part["output_sizes"]
        elif forgery == "both":
            part["output_sha256"] = {"model.safetensors": digest}
        elif forgery == "neither":
            del part["output_sizes"]
        else:
            part["identity"]["source"] = parts.source_part_identity(
                source, part["identity"]["source"]["files"])
    _change(path, forge)
    with pytest.raises(ValueError, match="partition 0: .*(output_s|source stamp)"):
        parts.validate_serving_part(path, source)


def test_a_default_partition_export_binds_sizes_and_reads_no_shard_back(tmp_path, monkeypatch):
    exporter, source, tensors = _dense_partition_source(tmp_path)
    hashed = _payload_hash_spy(monkeypatch)
    paths = []
    for rank in range(2):
        out = tmp_path / f"export{rank}"
        monkeypatch.setattr("sys.argv", ["export", str(source), str(out), "--grid", "E4M3",
            "--q256", "1024", "--layers", "0", "--device", "cpu", "--partition", f"{rank}/2",
            "--partition-runtime-image", "test/image@sha256:" + "b" * 64])
        exporter.main()
        part = json.loads((out / "tessera_serving_manifest.json").read_text())["export_partition"]
        assert "output_sha256" not in part
        assert part["output_sizes"] == {"model.safetensors": (out / "model.safetensors").stat().st_size}
        assert part["identity"]["source"]["file_digest"] == "st_size"
        assert part["identity"]["source"]["files"] == {"model.safetensors": (source / "model.safetensors").stat().st_size}
        assert part["identity"]["options"]["verify_digests"] is False
        paths.append(out)
    parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert not [path for path in hashed if path.suffix == ".safetensors" or path.parent == Path("/dev/fd")], hashed


@pytest.mark.parametrize("flag", ["--verify-digests", "--release-manifest"])
def test_a_release_partition_export_hashes_each_output_once(tmp_path, monkeypatch, flag):
    exporter, source, tensors = _dense_partition_source(tmp_path)
    paths = []
    for rank in range(2):
        hashed = _payload_hash_spy(monkeypatch)
        out = tmp_path / f"export{rank}"
        monkeypatch.setattr("sys.argv", ["export", str(source), str(out), "--grid", "E4M3",
            "--q256", "1024", "--layers", "0", "--device", "cpu", "--partition", f"{rank}/2",
            "--partition-runtime-image", "test/image@sha256:" + "b" * 64, flag])
        exporter.main()
        part = json.loads((out / "tessera_serving_manifest.json").read_text())["export_partition"]
        assert hashed.count(out / "model.safetensors") == 1, hashed
        digest = hashlib.sha256((out / "model.safetensors").read_bytes()).hexdigest()
        assert part["output_sha256"] == {"model.safetensors": digest}
        assert "output_sizes" not in part and "file_digest" not in part["identity"]["source"]
        assert part["identity"]["options"]["verify_digests"] is True
        monkeypatch.undo()
        paths.append(out)
    shard = paths[1] / "model.safetensors"
    raw = shard.read_bytes()
    shard.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError, match="partition 1: output sha256 mismatch: model.safetensors"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source, verify_digests=True)


def test_a_size_bound_export_and_merge_record_no_digest_receipt(tmp_path, monkeypatch):
    """tessera#3157: a size pass takes no digest from a source digest cache, so no receipt
    may read as if it had hashed or reused one."""
    from tessera.source_digest_cache import SourceDigestCache

    exporter, source, _ = _dense_partition_source(tmp_path)
    cache = tmp_path / "digests"
    cache.mkdir()
    paths = []
    for rank in range(2):
        out = tmp_path / f"export{rank}"
        monkeypatch.setattr("sys.argv", ["export", str(source), str(out), "--grid", "E4M3",
            "--q256", "1024", "--layers", "0", "--device", "cpu", "--partition", f"{rank}/2",
            "--partition-runtime-image", "test/image@sha256:" + "b" * 64, "--source-digest-cache", str(cache)])
        exporter.main()
        part = json.loads((out / "tessera_serving_manifest.json").read_text())["export_partition"]
        assert "output_sizes" in part and "source_digest_receipt" not in part
        paths.append(out)
    manifest = parts.merge_serving_parts(paths, tmp_path / "merged", source,
                                         source_digest_cache=SourceDigestCache(cache, source=source))
    assert "source_proof" not in manifest


def test_a_release_part_hashes_the_shard_it_serves_whatever_its_digest_cache_holds(tmp_path, monkeypatch):
    """tessera#3157 R2: a warm source digest cache serves the stamp without a read; a release
    still hashes the shard through the descriptor it reads."""
    from tessera.source_digest_cache import SourceDigestCache

    exporter, source, _ = _dense_partition_source(tmp_path)
    known = {"model.safetensors": hashlib.sha256((source / "model.safetensors").read_bytes()).hexdigest()}
    monkeypatch.setattr(SourceDigestCache, "sha256", lambda self, path: known[Path(path).name])
    staged, stage = [], exporter.VerifiedShards._stage

    def observed(self, shard):
        staged.append((shard, exporter._STAMP_KIND[self.stamp]))
        return stage(self, shard)

    monkeypatch.setattr(exporter.VerifiedShards, "_stage", observed)
    cache = tmp_path / "digests"
    cache.mkdir()
    out = tmp_path / "export0"
    monkeypatch.setattr("sys.argv", ["export", str(source), str(out), "--grid", "E4M3",
        "--q256", "1024", "--layers", "0", "--device", "cpu", "--partition", "0/2",
        "--partition-runtime-image", "test/image@sha256:" + "b" * 64,
        "--source-digest-cache", str(cache), "--verify-digests"])
    exporter.main()
    assert staged == [("model.safetensors", "digest")]


def test_a_size_part_whose_header_misstates_a_tensor_is_refused(tmp_path):
    """tessera#3157 R2: a size part's header must describe its bytes as safe_open reads them."""
    source, paths = _size_parts(tmp_path)
    shard = paths[1] / "model.safetensors"
    raw = shard.read_bytes()
    header = struct.unpack_from("<Q", raw)[0]
    mutated = raw[:8 + header].replace(b'"shape": [1]', b'"shape": [2]', 1) + raw[8 + header:]
    assert len(mutated) == len(raw) and mutated != raw
    shard.write_bytes(mutated)
    match = "partition 1: .*model.safetensors.*BF16 shape \\[2\\]"
    with pytest.raises(ValueError, match=match):
        parts.validate_serving_part(paths[1], source)
    with pytest.raises(ValueError, match=match):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)


def test_the_part_table_check_reads_no_wire_plane_region(tmp_path, monkeypatch):
    """tessera#3157 R2: the shared-table check reads each wire's fused member table and each
    member's container header and manifest, never a member's plane region."""
    from tessera.checkpoint_files import tensor_header
    from tessera.container import parse_head
    from tessera.fused_frame import parse_fused

    source, paths, _plan = _moe_plan_parts(tmp_path, count=1)
    path = paths[0]
    shard = path / "model.safetensors"
    start, header = tensor_header(shard)
    raw = shard.read_bytes()
    planes = []
    for name, entry in header.items():
        if name == "__metadata__" or entry["dtype"] != "U8":
            continue
        lo, hi = entry["data_offsets"]
        members = parse_fused(raw[start + lo:start + hi])
        offset = start + hi - sum(len(member.blob) for member in members)
        for member in members:
            planes.append((offset + parse_head(member.blob).region_offset, offset + len(member.blob)))
            offset += len(member.blob)
    assert planes and all(begin < end for begin, end in planes)
    reads, real_open = [], Path.open

    class Recorded:
        def __init__(self, handle):
            self._handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self._handle.__exit__(*exc)

        def read(self, size=-1):
            begin = self._handle.tell()
            data = self._handle.read(size)
            reads.append((begin, begin + len(data)))
            return data

        def __getattr__(self, name):
            return getattr(self._handle, name)

    monkeypatch.setattr(Path, "open", lambda self, *args, **kwargs: (
        Recorded(real_open(self, *args, **kwargs)) if self == shard else real_open(self, *args, **kwargs)))
    manifest = json.loads((path / "tessera_serving_manifest.json").read_text())
    config = json.loads((path / "tessera_part_config.json").read_text())
    index = json.loads((path / "model.safetensors.index.json").read_text())
    parts._part_tables(0, path, manifest, config["quantization_config"], index["weight_map"])
    assert reads
    assert not [(read, plane) for read in reads for plane in planes
                if read[0] < plane[1] and plane[0] < read[1]], (reads, planes)


def test_host_pinned_bytes_are_priced_beside_device_bytes_and_omitted_at_zero():
    """tessera#3169: totals and per-rank fit keep device memory; host-pinned bytes ride beside it."""
    assert "host_resident_bytes" not in parts.summarize_modules({}, 10, 20)
    assert parts.summarize_modules({}, 10, 20, host_resident_bytes=7)["host_resident_bytes"] == 7
    block = parts.per_rank_fit_items(tp_size=2, routed_bytes_by_rank=[1, 2], mtp_duplicate_bytes=0, mtp_layers=0,
                                     host_resident_bytes_by_rank=[5, 0])
    assert [row.get("host_resident_bytes") for row in block["ranks"]] == [5, None]
    assert [row["total_bytes"] for row in block["ranks"]] == [1, 2]
    assert parts.host_pinned_record("m.embed.weight", {"dtype": "BF16", "shape": [130, 8]}, 2) == {
        "tensor": "m.embed.weight", "placement": "host_pinned", "dtype": "bfloat16", "rows": 130, "cols": 8,
        "resident_bytes": 0, "resident_bytes_by_rank": [0, 0], "host_resident_bytes": 130 * 8 * 2,
        "host_resident_bytes_by_rank": [96 * 8 * 2, 34 * 8 * 2]}
    # The runtime stages BF16 only, so another stored dtype would price bytes it never holds.
    for header in ({"dtype": "F32", "shape": [130, 8]}, {"dtype": "F16", "shape": [130, 8]},
                   {"dtype": "I8", "shape": [130, 8]}, {"dtype": "BF16", "shape": [130]}):
        with pytest.raises(ValueError, match="2-D BF16 table"):
            parts.host_pinned_record("m.embed.weight", header, 2)


def test_validate_explicit_plan_holds_every_placement_to_what_was_written():
    embed = "custom_backbone.tok_embeddings"
    plan = {embed + ".weight": {"passthrough": "BF16", "placement": "host_pinned"},
            "x.embed.weight": {"passthrough": "PASSTHROUGH", "placement": "device"}}
    record = parts.host_pinned_record(embed + ".weight", {"dtype": "BF16", "shape": [130, 8]}, 2)
    written = {embed: "host_pinned", "x.embed": "device"}
    ignore = list(written)
    parts.validate_explicit_plan(plan, {}, {}, embed_placement=written, host_pinned_modules={embed: record},
                                 ignore=ignore)
    f32 = dict(record, dtype="float32", host_resident_bytes=130 * 8 * 4,
               host_resident_bytes_by_rank=[96 * 8 * 4, 34 * 8 * 4])
    for placement, pinned, needle in (
        (written, {embed: f32}, "2-D BF16 table"),
        (None, {embed: record}, "embed_placement"),
        ({**written, "x.embed": "host_pinned"}, {embed: record}, "embed_placement"),
        (written, {}, "host_pinned owners"),
        (written, {embed: record, "x.embed": record}, "host_pinned owners"),
        (written, {embed: dict(record, resident_bytes=1)}, "0 B of VRAM"),
        (written, {embed: dict(record, host_resident_bytes_by_rank=[0, 0])}, "0 B of VRAM"),
    ):
        with pytest.raises(ValueError, match=needle):
            parts.validate_explicit_plan(plan, {}, {}, embed_placement=placement, host_pinned_modules=pinned,
                                         ignore=ignore)
    # Each placed owner is a passthrough the config names in ignore.
    with pytest.raises(ValueError, match=r"\['x.embed'\] are not in quantization_config.ignore"):
        parts.validate_explicit_plan(plan, {}, {}, embed_placement=written, host_pinned_modules={embed: record},
                                     ignore=[embed])
    # A part holds only the host_pinned tables and ignore entries it owns; its embed_placement stays plan-wide.
    owner = parts.partition_owner(embed + ".weight", 2)
    other = [name for name in written if parts.partition_owner(name + ".weight", 2) != owner]
    parts.validate_explicit_plan(plan, {}, {}, partition=(1 - owner, 2), embed_placement=written, ignore=other)
    with pytest.raises(ValueError, match="embed_placement"):
        parts.validate_explicit_plan(None, {}, {}, embed_placement=written)
