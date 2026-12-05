"""``metal_pull`` over in-memory revisions: no network, no directory walk."""
import hashlib
import importlib
import json
import sys
import types
from importlib.abc import MetaPathFinder

import pytest

from tessera import metal_pull

SHA = "0123456789abcdef0123456789abcdef01234567"
SHA_B = "fedcba9876543210fedcba9876543210fedcba98"
REPO = "org/model"
# The caller's rule for head tensors; metal_pull holds none of its own.
HEAD_PREFIX = {"vision": "visual.", "mtp": "mtp."}


def index(weight_map):
    return json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}).encode()


def component_revision(**heads):
    """A #5869-style native revision: one shard per component, plus a mixed one."""
    return {
        "config.json": b"{}",
        "tessera_serving_manifest.json": json.dumps({"optional_heads": heads}).encode(),
        "model.safetensors.index.json": index({
            "model.embed_tokens.weight": "base-fixed.safetensors",
            "model.layers.0.mlp.weight": "block-000.safetensors",
            "model.ple.weight": "ple-00001.safetensors",
            "visual.blocks.0.weight": "vision-00001.safetensors",
            "visual.merger.weight": "mixed-00001.safetensors",
            "model.norm.weight": "mixed-00001.safetensors",
            "mtp.layers.0.weight": "mtp-00001.safetensors",
        }),
        "tokenizer.json": b"{}",
        "tokenizer_config.json": b"{}",
        "chat_template.jinja": b"{{ x }}",
        "README.md": b"# not a loader file",
        "manifests/index.json": b"{}",
        **{f"{name}.safetensors": name.encode() * 3 for name in (
            "base-fixed", "block-000", "ple-00001", "vision-00001", "mixed-00001", "mtp-00001")},
    }


def head_of(tensor: str) -> str | None:
    for head, prefix in HEAD_PREFIX.items():
        if tensor.startswith(prefix):
            return head
    return None


def run(tmp_path, revision, *, sha=SHA, sizes=None, fetch_override=None, **kwargs):
    cache = tmp_path / "blobs"
    cache.mkdir(exist_ok=True)
    fetched = []

    def fetch(repo, rev, name):
        assert (repo, rev) == (REPO, sha)
        fetched.append(name)
        if fetch_override is not None:
            return fetch_override(name)
        raw = revision[name]
        # Key blobs by content digest, like the Hugging Face shared blob cache.
        path = cache / hashlib.sha256(raw).hexdigest()
        path.write_bytes(raw)
        return path

    expected = {name: len(raw) for name, raw in revision.items()} if sizes is None else sizes
    receipt = metal_pull.pull(REPO, sha, tmp_path / "out", fetch=fetch, expected_sizes=expected, **kwargs)
    return receipt, fetched


def linked(tmp_path, revision, receipt):
    out = tmp_path / "out"
    for name in receipt["files"]:
        assert (out / name).is_symlink() and (out / name).read_bytes() == revision[name]
    return sorted(receipt["files"])


LOADER = ["chat_template.jinja", "config.json", "model.safetensors.index.json",
          "tessera_serving_manifest.json", "tokenizer.json", "tokenizer_config.json"]
TEXT = ["base-fixed.safetensors", "block-000.safetensors", "mixed-00001.safetensors", "ple-00001.safetensors"]


@pytest.mark.parametrize("sha", ["main", SHA.upper(), SHA[:12], SHA + "0", "fp8-q1024", None])
def test_a_revision_that_is_not_a_commit_sha_is_refused(tmp_path, sha):
    with pytest.raises(ValueError, match="40-hex commit SHA"):
        run(tmp_path, component_revision(), sha=sha)


@pytest.mark.parametrize("vision,mtp", [(False, False), (True, False), (False, True), (True, True)])
def test_component_revision_fetches_base_and_ple_and_only_the_requested_heads(tmp_path, vision, mtp):
    revision = component_revision(vision=True, mtp=True)
    receipt, fetched = run(tmp_path, revision, vision=vision, mtp=mtp, head_of=head_of)
    heads = ["vision-00001.safetensors"] * vision + ["mtp-00001.safetensors"] * mtp
    assert linked(tmp_path, revision, receipt) == sorted(LOADER + TEXT + heads)
    assert receipt["skipped_files"] == sorted(
        {"vision-00001.safetensors", "mtp-00001.safetensors"} - set(heads))
    assert not set(receipt["skipped_files"]) & set(fetched)
    assert receipt["total_bytes"] == sum(len(revision[name]) for name in receipt["files"])
    assert (receipt["schema"], receipt["revision"], receipt["vision"], receipt["mtp"]) == (
        "tessera.metal-pull.v1", SHA, vision, mtp)
    json.dumps(receipt)


def test_a_requested_head_is_not_dropped_even_when_head_of_labels_it(tmp_path):
    revision = component_revision(vision=True, mtp=True)
    receipt, fetched = run(tmp_path, revision, vision=True, mtp=False, head_of=head_of)
    assert "vision-00001.safetensors" in fetched and "vision-00001.safetensors" in receipt["files"]
    assert receipt["skipped_files"] == ["mtp-00001.safetensors"]


def test_a_mixed_shard_is_fetched_while_only_declared_unrequested_head_shards_are_skipped(tmp_path):
    receipt, fetched = run(tmp_path, component_revision(vision=True), head_of=head_of)
    assert "mixed-00001.safetensors" in fetched and "vision-00001.safetensors" not in fetched
    assert "mtp-00001.safetensors" in fetched
    assert receipt["skipped_files"] == ["vision-00001.safetensors"]


def test_nested_and_non_loader_names_in_the_listing_are_not_pulled(tmp_path):
    receipt, fetched = run(tmp_path, component_revision(), head_of=head_of)
    assert "manifests/index.json" not in fetched and "README.md" not in fetched
    assert not (tmp_path / "out" / "manifests").exists()


@pytest.mark.parametrize("head", ["vision", "mtp"])
def test_a_requested_head_the_revision_does_not_hold_is_refused(tmp_path, head):
    with pytest.raises(ValueError, match=f"holds no {head} head"):
        run(tmp_path, component_revision(), **{head: True})


def test_a_held_head_without_a_head_of_rule_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unrequested head.*head_of"):
        run(tmp_path, component_revision(vision=True))
    assert not (tmp_path / "out").exists()


def test_an_unsharded_revision_holding_an_unrequested_head_is_refused(tmp_path):
    revision = {
        "config.json": b"{}",
        "tessera_serving_manifest.json": json.dumps({"optional_heads": {"vision": True}}).encode(),
        "tokenizer.json": b"{}",
        "model.safetensors": b"weights",
    }
    with pytest.raises(ValueError, match="indexed revision and head_of"):
        run(tmp_path, revision, vision=False, head_of=head_of)
    assert not (tmp_path / "out").exists()


def test_an_unsharded_checkpoint_pulls_cleanly(tmp_path):
    revision = {"config.json": b"{}", "tessera_serving_manifest.json": b"{}",
                "tokenizer.json": b"{}", "model.safetensors": b"weights"}
    receipt, _ = run(tmp_path, revision)
    assert linked(tmp_path, revision, receipt) == sorted(revision)
    assert receipt["skipped_files"] == []


@pytest.mark.parametrize("dropped", ["config.json", "tessera_serving_manifest.json"])
def test_a_revision_without_a_loader_file_is_refused(tmp_path, dropped):
    revision = component_revision()
    del revision[dropped]
    with pytest.raises(ValueError, match=f"has no {dropped}"):
        run(tmp_path, revision)


def test_a_revision_without_weights_is_refused(tmp_path):
    revision = {"config.json": b"{}", "tessera_serving_manifest.json": b"{}"}
    with pytest.raises(ValueError, match="neither model.safetensors.index.json nor model.safetensors"):
        run(tmp_path, revision)


def test_an_index_naming_a_shard_the_revision_lacks_is_refused_before_it_is_fetched(tmp_path):
    revision = component_revision()
    del revision["block-000.safetensors"]
    with pytest.raises(ValueError, match=r"does not hold: \['block-000.safetensors'\]"):
        run(tmp_path, revision)
    assert not (tmp_path / "out").exists()


def test_a_fetch_failure_leaves_nothing_linked(tmp_path):
    revision = component_revision()

    def failing_fetch(name):
        if name == "block-000.safetensors":
            raise RuntimeError("transient download failure")
        path = tmp_path / "blobs" / hashlib.sha256(revision[name]).hexdigest()
        path.write_bytes(revision[name])
        return path

    with pytest.raises(RuntimeError, match="transient download failure"):
        run(tmp_path, revision, fetch_override=failing_fetch)
    assert not (tmp_path / "out").exists()


def test_a_directory_returned_by_fetch_is_refused_before_linking(tmp_path):
    revision = component_revision()
    bad_dir = tmp_path / "a_dir"
    bad_dir.mkdir()

    def dir_fetch(name):
        if name == "ple-00001.safetensors":
            return bad_dir
        path = tmp_path / "blobs" / hashlib.sha256(revision[name]).hexdigest()
        path.write_bytes(revision[name])
        return path

    with pytest.raises(ValueError, match="not a regular file"):
        run(tmp_path, revision, fetch_override=dir_fetch)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("shard", ["../evil.safetensors", "sub/evil.safetensors", "..", ""])
def test_a_shard_name_outside_the_checkpoint_is_refused(tmp_path, shard):
    revision = component_revision()
    revision["model.safetensors.index.json"] = index({"model.norm.weight": shard})
    with pytest.raises(ValueError, match="shard must be a local filename"):
        run(tmp_path, revision)


def test_a_size_mismatch_is_refused_before_anything_is_linked(tmp_path):
    revision = component_revision()
    sizes = {name: len(raw) for name, raw in revision.items()} | {"ple-00001.safetensors": 1}
    with pytest.raises(ValueError, match="ple-00001.safetensors is 27 bytes, the revision lists 1"):
        run(tmp_path, revision, sizes=sizes)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("bad_size", [None, True, -1])
def test_an_invalid_listed_size_is_refused(tmp_path, bad_size):
    revision = component_revision()
    sizes = {name: len(raw) for name, raw in revision.items()} | {"tokenizer.json": bad_size}
    with pytest.raises(ValueError, match="invalid listed size"):
        run(tmp_path, revision, sizes=sizes)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("name", ["model.safetensors.index.json", "tessera_serving_manifest.json"])
def test_duplicate_json_keys_are_refused(tmp_path, name):
    revision = component_revision()
    revision[name] = b'{"weight_map": {}, "optional_heads": {}, "optional_heads": {}, "weight_map": {}}'
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        run(tmp_path, revision)


def test_malformed_manifest_and_index_json_are_refused_by_field(tmp_path):
    rev_list = component_revision()
    rev_list["tessera_serving_manifest.json"] = b"[]"
    with pytest.raises(ValueError, match="tessera_serving_manifest.json must be a JSON object"):
        run(tmp_path, rev_list)

    for bad_index in (b"{}", b"[]", b'{"weight_map": {}}'):
        rev_bad_idx = component_revision()
        rev_bad_idx["model.safetensors.index.json"] = bad_index
        with pytest.raises(ValueError, match="weight_map"):
            run(tmp_path, rev_bad_idx)

    rev_bad_shard = component_revision()
    rev_bad_shard["model.safetensors.index.json"] = index({"model.norm.weight": 123})
    with pytest.raises(ValueError, match="shard name"):
        run(tmp_path, rev_bad_shard)


@pytest.mark.parametrize("bad_heads", [{"vision": 1}, None, ["vision"], {"extra": True}])
def test_invalid_optional_heads_are_refused(tmp_path, bad_heads):
    revision = component_revision()
    revision["tessera_serving_manifest.json"] = json.dumps({"optional_heads": bad_heads}).encode()
    with pytest.raises(ValueError, match="invalid optional_heads"):
        run(tmp_path, revision)


def test_a_pull_into_the_same_directory_again_is_idempotent(tmp_path):
    revision = component_revision()
    first, _ = run(tmp_path, revision)
    assert run(tmp_path, revision)[0] == first


def test_an_existing_empty_output_directory_is_accepted(tmp_path):
    (tmp_path / "out").mkdir()
    revision = component_revision()
    receipt, _ = run(tmp_path, revision)
    assert linked(tmp_path, revision, receipt) == sorted(
        LOADER + TEXT + ["mtp-00001.safetensors", "vision-00001.safetensors"])


def test_repulling_a_different_roster_into_existing_out_is_refused(tmp_path):
    revision = component_revision(vision=True, mtp=True)
    run(tmp_path, revision, vision=True, mtp=True, head_of=head_of)
    with pytest.raises(ValueError, match="holds a different pull"):
        run(tmp_path, revision, vision=False, mtp=False, head_of=head_of)
    assert (tmp_path / "out" / "vision-00001.safetensors").is_symlink()


def test_repulling_same_file_list_with_different_content_is_refused(tmp_path):
    rev_a = component_revision()
    run(tmp_path, rev_a)
    rev_b = dict(rev_a)
    rev_b["mixed-00001.safetensors"] = b"updated-mixed-weights"
    with pytest.raises(ValueError, match="holds a different pull"):
        run(tmp_path, rev_b, sha=SHA_B)
    assert (tmp_path / "out" / "mixed-00001.safetensors").read_bytes() == rev_a["mixed-00001.safetensors"]


def test_replacing_a_link_in_out_with_a_regular_file_is_refused(tmp_path):
    revision = component_revision()
    run(tmp_path, revision)
    tok = tmp_path / "out" / "tokenizer.json"
    tok.unlink()
    tok.write_bytes(revision["tokenizer.json"])
    with pytest.raises(ValueError, match="holds a different pull"):
        run(tmp_path, revision)


def test_repulling_a_different_revision_into_existing_out_is_refused_before_any_link(tmp_path):
    rev_a = component_revision()
    run(tmp_path, rev_a)
    rev_b = dict(rev_a)
    rev_b["added_tokens.json"] = b'{"a": 1}'
    rev_b["mixed-00001.safetensors"] = b"updated-mixed-weights"
    with pytest.raises(ValueError, match="holds a different pull"):
        run(tmp_path, rev_b, sha=SHA_B)
    assert not (tmp_path / "out" / "added_tokens.json").exists()
    assert (tmp_path / "out" / "mixed-00001.safetensors").read_bytes() == rev_a["mixed-00001.safetensors"]


@pytest.mark.parametrize("kind", ["file", "dir_symlink", "dangling_symlink"])
def test_existing_non_directory_or_symlink_at_out_is_refused(tmp_path, kind):
    out = tmp_path / "out"
    if kind == "file":
        out.write_bytes(b"not a directory")
    elif kind == "dir_symlink":
        target = tmp_path / "real_dir"
        target.mkdir()
        out.symlink_to(target)
    else:
        out.symlink_to(tmp_path / "missing_target")
    with pytest.raises(ValueError, match="not a directory"):
        run(tmp_path, component_revision())


def test_main_resolves_the_reference_to_a_sha_and_records_both(tmp_path, monkeypatch, capsys):
    files = component_revision(vision=True)
    cache = tmp_path / "hub"
    cache.mkdir()
    calls = []

    class HfApi:
        def repo_info(self, repo, *, revision, files_metadata):
            calls.append((repo, revision, files_metadata))
            return types.SimpleNamespace(sha=SHA, siblings=[
                types.SimpleNamespace(rfilename=name, size=len(raw)) for name, raw in files.items()])

    def hf_hub_download(repo, name, *, revision):
        assert (repo, revision) == (REPO, SHA)
        path = cache / hashlib.sha256(files[name]).hexdigest()
        path.write_bytes(files[name])
        return str(path)

    hub = types.ModuleType("huggingface_hub")
    hub.HfApi, hub.hf_hub_download = HfApi, hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    with pytest.raises(ValueError, match="unrequested head.*head_of"):
        metal_pull.main([REPO, "--revision", "a16-q1024", "--out", str(tmp_path / "out-no-vision")])
    assert metal_pull.main([REPO, "--revision", "a16-q1024", "--vision",
                            "--out", str(tmp_path / "out"), "--json"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert calls == [(REPO, "a16-q1024", True), (REPO, "a16-q1024", True)]
    assert (receipt["revision"], receipt["requested_revision"], receipt["vision"]) == (SHA, "a16-q1024", True)
    assert sorted(receipt["files"]) == sorted(LOADER + TEXT + ["mtp-00001.safetensors", "vision-00001.safetensors"])
    assert (tmp_path / "out" / "config.json").is_symlink()


@pytest.mark.parametrize("info_obj,pattern", [
    (types.SimpleNamespace(sha=None, siblings=[]), "no commit SHA"),
    (types.SimpleNamespace(sha=SHA, siblings=None), "no file listing"),
])
def test_main_refuses_incomplete_repo_info(tmp_path, monkeypatch, info_obj, pattern):
    class HfApi:
        def repo_info(self, repo, *, revision, files_metadata):
            return info_obj

    hub = types.ModuleType("huggingface_hub")
    hub.HfApi, hub.hf_hub_download = HfApi, lambda *a, **kw: ""
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    with pytest.raises(ValueError, match=pattern):
        metal_pull.main([REPO, "--revision", "main", "--out", str(tmp_path / "out")])


BLOCKED = ("torch", "numpy", "mlx", "triton", "vllm", "huggingface_hub")
RELOADED = ("tessera.metal_pull", "tessera.checkpoint_files")


def test_importing_metal_pull_loads_no_tensor_runtime_or_hub(monkeypatch):
    import tessera

    class Blocker(MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in BLOCKED:
                raise ImportError(f"blocked: {name}")

    for name in [m for m in sys.modules if m.split(".")[0] in BLOCKED or m in RELOADED]:
        monkeypatch.delitem(sys.modules, name)
    for name in RELOADED:
        monkeypatch.delattr(tessera, name.split(".")[1], raising=False)
    monkeypatch.setattr(sys, "meta_path", [Blocker(), *sys.meta_path])
    for name in BLOCKED:
        with pytest.raises(ImportError, match="blocked"):
            importlib.import_module(name)
    module = importlib.import_module("tessera.metal_pull")
    assert module.pull and set(RELOADED) <= set(sys.modules)
    assert not [m for m in sys.modules if m.split(".")[0] in BLOCKED]
