"""The MoE campaign closes only over the complete planned owner population."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

from pathlib import Path

import pytest

from tessera.serving.scheme import TESSERA_FP8

from ts5_census_check_support import (
    _check, _checker, _fixture, _promote, GEMM_SYMBOL, IMAGE, SIDECARS, TARGETS,
)

ROOT = Path(__file__).resolve().parents[1]
_TEST_WEIGHT_MANIFEST_SCHEMA = "tessera.test.weight_manifest/1"


def test_census_cli_resolves_its_own_tools_beside_another_repository(tmp_path):
    """A regular tools package elsewhere must not hide this checkout's gate."""
    other = tmp_path / "tools"
    other.mkdir()
    (other / "__init__.py").write_text("")
    result = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "ts5_census_check.py"), "--help"],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--census" in result.stdout


def test_complete_population_passes_without_pretending_moe_is_attested():
    result = _check(_fixture())
    assert result["verdict"] == "passed"
    assert result["expected_owners"] == TARGETS
    assert result["cell_launch_agreement"]["agrees"] is None
    assert result["symbols"] == {"decode": [GEMM_SYMBOL],
                                  "prefill": [GEMM_SYMBOL]}


@pytest.mark.parametrize("phase", ["decode", "prefill"])
@pytest.mark.parametrize("defect", ["empty", "partial", "duplicate_owner", "extra", "owner_lie"])
def test_each_phase_requires_an_exact_owner_bijection(phase, defect):
    case = _fixture()
    census = case[3]
    records = census["records"][phase]
    first = next(iter(records))
    if defect == "empty":
        records.clear()
    elif defect == "partial":
        records.pop(first)
    elif defect == "duplicate_owner":
        records[first + ".duplicate"] = copy.deepcopy(records[first])
        census["record_owner"][phase][first + ".duplicate"] = TARGETS[0]
    elif defect == "extra":
        records["model.unplanned.experts.routed_experts"] = copy.deepcopy(records[first])
    else:
        census["record_owner"][phase][first] = TARGETS[1]
    with pytest.raises(ValueError):
        _check(case)


@pytest.mark.parametrize("defect", ["image", "compiled", "residency", "problems", "verdict",
    "phase", "mapping", "policy", "launch", "state", "shape_missing", "shape_same",
    "activation"])
def test_wrong_raw_receipt_context_is_refused(defect):
    case = _fixture()
    census = case[3]
    first = next(iter(census["records"]["decode"].values()))
    if defect == "image":
        census["runtime"]["image"] = "example/other@sha256:" + "2" * 64
    elif defect == "compiled":
        census["compiled"] = True
        census["runtime"]["execution_mode"] = "compiled"
    elif defect == "residency":
        census["env"]["TESSERA_SERVE_MODE"] = "streamed"
    elif defect == "problems":
        census["problems"] = ["failed"]
    elif defect == "verdict":
        census["verdict"] = "REFUSED"
    elif defect == "phase":
        del census["records"]["prefill"]
    elif defect == "mapping":
        census["declared_name_mapping"][TARGETS[0]] = "wrong.target"
    elif defect == "policy":
        first["policy"] = f"{TESSERA_FP8}:streamed"
    elif defect == "launch":
        first["symbol"] = "wrong.kernel"
    elif defect == "shape_missing":
        first.pop("shape")
    elif defect == "shape_same":
        first["shape"] = next(iter(census["records"]["prefill"].values()))["shape"]
    elif defect == "activation":
        first["contract"] = "wrong.activation"
    else:
        first["state"] = "failed"
    with pytest.raises(ValueError):
        _check(case)


def test_host_container_alias_and_encoder_image_do_not_change_serving_context():
    case = _fixture()
    case[3]["checkpoint"] = "/model"
    case[2]["export_identity"]["runtime_image"] = "encoder/image@sha256:" + "2" * 64
    assert _check(case)["verdict"] == "passed"


@pytest.mark.parametrize("phase,shape", [
    ("decode", "arbitrary"), ("decode", "M2:N128:K128"),
    ("decode", "M*:N128:K128"), ("decode", "M01:N128:K128"),
    ("decode", "M1:N0:K128"), ("decode", "M1:N256:K128"),
    ("prefill", "M64:N128:K256")])
def test_eager_shapes_prove_actual_regime_and_declared_geometry(phase, shape):
    case = _fixture()
    next(iter(case[3]["records"][phase].values()))["shape"] = shape
    with pytest.raises(ValueError, match="shape"):
        _check(case)


@pytest.mark.parametrize("defect", ["empty_plan", "different_plan", "extra_target", "duplicate_target",
    "missing_target", "manifest_target", "role_missing", "role_duplicate", "role_extra",
    "role_rung", "role_shape", "role_tensor", "role_source_slice", "role_storage", "role_wire",
    "expert_ids", "expert_classes", "rung", "grid", "experts", "units", "stack_summary"])
def test_plan_config_and_projection_manifest_must_describe_one_population(defect):
    case = _fixture()
    plan, config, manifest, _, _ = case
    groups = config["quantization_config"]["config_groups"]
    module = manifest["modules"][TARGETS[0]]
    if defect == "empty_plan":
        plan.clear()
    elif defect == "different_plan":
        manifest["export_identity"]["options"]["plan"] = {}
    elif defect == "extra_target":
        groups["extra"] = copy.deepcopy(groups[TARGETS[0]])
        groups["extra"]["targets"] = ["model.unplanned.experts"]
    elif defect == "duplicate_target":
        groups["extra"] = copy.deepcopy(groups[TARGETS[0]])
    elif defect == "missing_target":
        groups.pop(TARGETS[0])
    elif defect == "manifest_target":
        manifest["modules"].pop(TARGETS[0])
    elif defect == "role_missing":
        module["roles"].pop()
    elif defect == "role_duplicate":
        module["roles"].append(copy.deepcopy(module["roles"][0]))
    elif defect == "role_extra":
        module["roles"][0]["role"] = "wrong_projection"
    elif defect == "role_rung":
        module["roles"][0]["q256"] = 768
    elif defect == "role_shape":
        module["roles"][0]["cols"] += 1
    elif defect == "role_tensor":
        module["roles"][0]["tensor"] = module["roles"][0]["tensor"].replace(".0.", ".1.")
    elif defect == "role_source_slice":
        module["roles"][0]["source_slice"]["expert"] = 1
    elif defect == "role_storage":
        module["roles"][0]["storage_expert"] = 1
    elif defect == "role_wire":
        module["roles"][0]["wire"] = module["roles"][0]["wire"].replace(".0.", ".1.")
    elif defect == "expert_ids":
        module["expert_ids"] = [1, 0]
    elif defect == "expert_classes":
        module["expert_classes"][0]["q256"]["w2"] = [1088]
    elif defect == "rung":
        groups[TARGETS[0]]["scheme"]["groups"]["w2"]["q256"] = 768
    elif defect == "grid":
        module["grid"] = "BF16"
    elif defect == "experts":
        module["experts"] += 1
    elif defect == "units":
        manifest["totals"]["units"] += 1
    else:
        manifest["routed_moe"]["quantized_stacks"] = []
    with pytest.raises(ValueError):
        _check(case)


def test_promotion_replays_current_cells_instead_of_embedded_agreement():
    case = _fixture()
    with pytest.raises(ValueError, match="attest"):
        _check(case, require_attested=True)
    _promote(case)
    case[3]["cell_launch_agreement"] = {"agrees": False}
    assert _check(case, require_attested=True)["verdict"] == "passed"
    case[4]["lane_eligibility"]["cells"][-1]["runtime"]["image"] = (
        "example/other@sha256:" + "2" * 64)
    with pytest.raises(ValueError, match="attest"):
        _check(case, require_attested=True)


def test_duplicate_json_keys_are_refused_before_population_is_collapsed(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"records": {}, "records": {}}')
    with pytest.raises(ValueError, match="duplicate"):
        _checker().read_json(path)


@pytest.mark.parametrize("defect", ["missing", "null", "wrong", "extra"])
def test_raw_sidecar_identity_must_match_supplied_files(defect):
    case = _fixture()
    if defect == "missing":
        case[3].pop("checkpoint_sidecars")
    elif defect == "null":
        case[3]["checkpoint_sidecars"]["tessera_serving_manifest.json"] = None
    elif defect == "wrong":
        case[3]["checkpoint_sidecars"]["config.json"] = "c" * 64
    else:
        case[3]["checkpoint_sidecars"]["other.json"] = "c" * 64
    with pytest.raises(ValueError, match="sidecar"):
        _check(case)


def test_census_stamps_exact_sidecar_bytes_and_explicit_absent_manifest(tmp_path):
    from tools import tessera_route_census
    config = tmp_path / "config.json"
    config.write_text('{ "x": 1 }\n')
    assert tessera_route_census.checkpoint_sidecar_hashes(tmp_path) == {
        "config.json": hashlib.sha256(config.read_bytes()).hexdigest(),
        "tessera_serving_manifest.json": None}
    manifest = tmp_path / "tessera_serving_manifest.json"
    manifest.write_text('{}\n')
    assert tessera_route_census.checkpoint_sidecar_hashes(tmp_path) == {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (config, manifest)}


@pytest.mark.parametrize("changed", ["config.json", "tessera_serving_manifest.json"])
def test_sidecar_seal_refuses_changes_during_serve(tmp_path, changed):
    from tools import tessera_route_census
    for name in SIDECARS:
        (tmp_path / name).write_text('{}\n')
    before = tessera_route_census.checkpoint_sidecar_hashes(tmp_path)
    (tmp_path / changed).write_text('{}\n\n')
    with pytest.raises(ValueError, match="sidecar"):
        tessera_route_census.checkpoint_sidecar_hashes(tmp_path, expected=before)


@pytest.mark.parametrize("refused", [False, "problems", "sidecar_whitespace"])
def test_cli_fingerprints_inputs_and_preserves_existing_receipts(tmp_path, refused):
    plan, config, manifest, census, _ = _fixture()
    if refused == "problems":
        census["problems"] = ["incomplete run"]
    files = {"plan": tmp_path / "plan.json", "config": tmp_path / "config.json",
             "manifest": tmp_path / "tessera_serving_manifest.json", "census": tmp_path / "census.json"}
    for name, value in (("plan", plan), ("config", config), ("manifest", manifest)):
        files[name].write_text(json.dumps(value))
    census["checkpoint_sidecars"] = {files[name].name: hashlib.sha256(files[name].read_bytes()).hexdigest()
                                     for name in ("config", "manifest")}
    files["census"].write_text(json.dumps(census))
    if refused == "sidecar_whitespace":
        files["config"].write_text(files["config"].read_text() + "\n")
    out = tmp_path / "check.json"
    command = [sys.executable, str(ROOT / "experiments" / "ts5_census_check.py"),
               "--plan", str(files["plan"]), "--checkpoint", str(tmp_path),
               "--census", str(files["census"]), "--runtime-image", IMAGE, "--out", str(out)]
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == int(bool(refused)), result.stderr
    receipt = json.loads(out.read_text())
    assert receipt["verdict"] == ("REFUSED" if refused else "passed")
    if not refused:
        assert receipt["inputs"] == {name: {"path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for name, path in files.items()}
        assert receipt["current_contract_sha256"]
    before = out.read_bytes()
    rerun = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert rerun.returncode != 0
    assert out.read_bytes() == before


@pytest.fixture
def checkpoint_tmp_path():
    # The remote executor's default scratch path has a shared ancestor.
    with TemporaryDirectory(prefix="tessera-census-test-", dir="/tmp") as directory:
        yield Path(directory)


@pytest.mark.parametrize(("change", "manifest_override", "lane_flags"), [
    *((change, None, []) for change in (
        None, "shard", "manifest", "missing", "empty", "nested", "shard_directory",
        "symlink", "redirect", "current_swap", "extra_shard", "extra_shard_drift",
        "config_redirect", "tokenizer_config_redirect", "tokenizer_subdir_redirect",
        "tokenizer_redirect", "local_tokenizer",
        "resolved_model_redirect", "resolved_tokenizer_redirect", "resolved_draft_redirect",
        "requested_multinode", "remote_rank")),
    ("invalid_manifest", b"{}", []),
    ("invalid_manifest", b"{}", ["--no-manifest-lanes"]),
    ("invalid_manifest", b"{", []),
    ("invalid_manifest", b"{", ["--no-manifest-lanes"]),
    ("invalid_manifest", b'{"modules":{"m":{"roles":[{"tensor":"w","wire_bytes":0,"rows":1,"cols":1}]}}}', []),
])
def test_census_seals_checkpoint_at_engine_load(
        checkpoint_tmp_path, monkeypatch, change, manifest_override, lane_flags):
    from types import SimpleNamespace

    from tessera.serving.runtime_image import container_env, resolve
    from tools import tessera_route_census as census

    torch = pytest.importorskip("torch")
    tmp_path = checkpoint_tmp_path

    def sha(raw):
        return hashlib.sha256(raw).hexdigest()

    def canonical(obj, *, ascii):
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=ascii).encode()
    shard = "poids-é.safetensors"
    fixtures = {
        "config.json": b"{}\n",
        "tessera_serving_manifest.json": manifest_override or json.dumps({
            "requires_lanes": [],
            "modules": {"m": {"roles": [{"tensor": "w", "wire_bytes": 1, "rows": 1, "cols": 1}]}},
        }).encode(),
        "tokenizer/vocab.json": b"{}",
        "quant_config.json": '{"provenance":{"artifact_inventory":"remove","label":"é"}}'.encode(),
        "book.pqcb": b"codebook",
        "README.md": b"excluded",
    }
    model = tmp_path / "model"
    model.mkdir()
    (model / "tokenizer").mkdir()
    for name, data in fixtures.items():
        (model / name).write_bytes(data)
    if change == "symlink":
        (model / shard).symlink_to(model / "book.pqcb")
    elif change == "nested":
        (model / "tokenizer" / shard).write_bytes(b"weight-A")
    elif change != "empty":
        (model / shard).write_bytes(b"weight-A")
    if change == "shard_directory":
        (model / "other.safetensors").mkdir()
    if change == "redirect":
        monkeypatch.setenv("VLLM_MODEL_REDIRECT_PATH", str(tmp_path / "other"))
    if change == "missing":
        (model / "tessera_serving_manifest.json").unlink()
    if change == "config_redirect":
        (model / "config.json").write_text('{"text_config":{"base_model_name_or_path":"org/model"}}')
    if change == "tokenizer_config_redirect":
        (model / "tokenizer_config.json").write_text('{"tokenizer_file":"../outside.json"}')
    if change == "tokenizer_subdir_redirect":
        (model / "tokenizer/tokenizer_config.json").write_text(
            '{"auto_map":{"AutoTokenizer":["org/tokenizer--tokenization.CustomTokenizer",null]}}')
        lane_flags = ["--tokenizer", str(model / "tokenizer")]
    if change == "tokenizer_redirect":
        lane_flags = ["--tokenizer", "org/tokenizer"]
    if change == "local_tokenizer":
        (model / "tokenizer_config.json").write_text('{"tokenizer_file":"tokenizer/vocab.json"}')
        (model / "tokenizer/tokenizer_config.json").write_text('{"vocab_file":"vocab.json"}')
        lane_flags = ["--tokenizer", str(model / "tokenizer")]
    if change == "requested_multinode":
        lane_flags = ["--tensor-parallel-size", "2", "--nnodes", "2",
                      "--distributed-executor-backend", "ray"]

    requested_model = model
    current = tmp_path / "current"
    extra = ".shipcard.extra.safetensors"
    if change == "current_swap":
        checkpoint_a = tmp_path / "a"
        checkpoint_b = tmp_path / "b"
        checkpoint_a.mkdir(mode=0o700)
        model.rename(checkpoint_a / "model")
        replacement = checkpoint_b / "model"
        (replacement / "tokenizer").mkdir(parents=True)
        for name, data in fixtures.items():
            (replacement / name).write_bytes(data)
        (replacement / shard).write_bytes(b"wrong!!!")
        current.symlink_to(checkpoint_a, target_is_directory=True)
        requested_model = current / "model"
    if change in {"extra_shard", "extra_shard_drift"}:
        (model / extra).write_bytes(b"extra")

    calls = []
    load_paths = []

    class Engine:
        def __init__(self, *, model, **_kwargs):
            load_path = Path(model)
            load_paths.append(load_path)
            tokenizer = _kwargs.get("tokenizer", model)
            if change == "local_tokenizer":
                assert tokenizer == str(load_path / "tokenizer")
                assert (Path(tokenizer) / "vocab.json").read_bytes() == b"{}"
            model_config = SimpleNamespace(
                model="org/model" if change == "resolved_model_redirect" else model,
                tokenizer="org/tokenizer" if change == "resolved_tokenizer_redirect" else tokenizer)
            spec = (SimpleNamespace(model="org/draft") if change == "resolved_draft_redirect" else None)
            self.llm_engine = SimpleNamespace(vllm_config=SimpleNamespace(
                model_config=model_config, speculative_config=spec))
            if change == "current_swap":
                current.unlink()
                current.symlink_to(checkpoint_b, target_is_directory=True)
                try:
                    assert (load_path / shard).read_bytes() == b"weight-A"
                finally:
                    current.unlink()
                    current.symlink_to(checkpoint_a, target_is_directory=True)
            calls.append("load")

        def get_tokenizer(self):
            return SimpleNamespace(encode=lambda *_args, **_kwargs: [1, 2])

        def collective_rpc(self, fn):
            if change == "requested_multinode":
                return [fn, {**fn, "rank": 1} if isinstance(fn, dict) and "rank" in fn else fn]
            return [fn]

        def generate(self, _prompts, params):
            calls.append(params.max_tokens)
            if params.max_tokens == 8:
                if change == "shard":
                    (model / shard).write_bytes(b"weight-B")
                if change == "extra_shard_drift":
                    (model / extra).write_bytes(b"drift")
                if change == "manifest":
                    replacement = model / "replacement.json"
                    replacement.write_bytes(fixtures["tessera_serving_manifest.json"])
                    replacement.replace(model / "tessera_serving_manifest.json")
            return [SimpleNamespace(outputs=[SimpleNamespace(text="ok")])]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(
        LLM=Engine, SamplingParams=SimpleNamespace, __version__="stub"))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _device: "stub")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (12, 1))
    monkeypatch.setattr(census, "on_every_rank_model", lambda fn, *_args: {
        census.declared_in_module_space: None, census.census: {}, census.lane_refusals: {},
        census.rank_identity: {"rank": 0, "world_size": 2 if change == "requested_multinode" else 1,
                               "platform_token": "sm_121",
                               "runtime_image": IMAGE,
                               "load_view_binding": census._load_view_binding(load_paths[-1]),
                               "node": "unattested-node" if change == "remote_rank" else os.uname().nodename},
    }[fn])
    output = tmp_path / "census.json"
    parse = census.parse_args

    env = container_env(resolve(IMAGE, inspector=lambda _ref: {
        "present": True, "local_id": "sha256:" + "a" * 64, "repo_digests": [IMAGE]}))
    monkeypatch.setattr(sys, "argv", ["tessera_route_census.py"])
    monkeypatch.setattr(census, "parse_args", lambda: parse(
        [str(requested_model), str(output), "--runtime-image", IMAGE, *lane_flags], env=env))

    if change not in {None, "current_swap", "extra_shard", "local_tokenizer"}:
        with pytest.raises((ValueError, OSError), match={
            "shard": "changed", "manifest": "changed", "missing": "tessera_serving_manifest",
            "empty": "safetensors", "nested": "nested", "symlink": "regular file",
            "redirect": "VLLM_MODEL_REDIRECT_PATH", "shard_directory": "other.safetensors",
            "invalid_manifest": "tessera_serving_manifest", "extra_shard_drift": "changed",
            "config_redirect": "base_model_name_or_path",
            "tokenizer_config_redirect": "tokenizer_file", "tokenizer_subdir_redirect": "auto_map",
            "tokenizer_redirect": "--tokenizer",
            "resolved_model_redirect": "resolved vLLM model",
            "resolved_tokenizer_redirect": "resolved vLLM model tokenizer",
            "resolved_draft_redirect": "resolved vLLM speculative",
            "requested_multinode": "worker checkpoint attestation",
            "remote_rank": "worker checkpoint attestation",
        }[change]):
            census.main()
        assert not output.exists()
        assert calls == (["load", 1, 8] if change in {"shard", "manifest", "extra_shard_drift", "remote_rank"}
                         else ["load"] if change.startswith("resolved_") else [])
        assert all(not path.exists() for path in load_paths)
        return

    if change in {"current_swap", "local_tokenizer"}:
        assert census.main() == 1
        assert json.loads(output.read_text())["checkpoint"] == str(requested_model)
        assert calls == ["load", 1, 8]
        assert all(not path.exists() for path in load_paths)
        return

    def entry(raw):
        return {"bytes": len(raw), "sha256": sha(raw)}

    model_sha = sha(canonical({
        "config_sha": sha(fixtures["config.json"]),
        "weights": {shard: 8, **({extra: 5} if change == "extra_shard" else {})},
        "quant_config_sha": sha(b'{"provenance":{"label":"\\u00e9"}}'),
        "codebooks": {"book.pqcb": entry(fixtures["book.pqcb"])},
        "auxiliary_files": {name: entry(fixtures[name]) for name in
                            ("config.json", "tessera_serving_manifest.json", "tokenizer/vocab.json")},
    }, ascii=True))
    identities = []
    for weights in (b"weight-A", b"weight-B"):
        (model / shard).write_bytes(weights)
        assert census.main() == 1  # The CPU stub reports no served routes.
        receipt = json.loads(output.read_text())
        assert receipt["schema"] == "tessera.serving.route_census/2"
        identity = receipt["checkpoint_identity"]
        shards = {shard: entry(weights)}
        if change == "extra_shard":
            shards[extra] = entry(b"extra")
        assert identity == {
            "model_sha": model_sha,
            "weight_content_sha256": sha(canonical({
                "schema": "prismaquant.weight_content_manifest/1", "algorithm": "sha256",
                "files": shards,
            }, ascii=False)),
            "tessera_serving_manifest_sha256": sha(fixtures["tessera_serving_manifest.json"]),
        }
        identities.append(identity["weight_content_sha256"])
    assert identities[0] != identities[1]
    assert calls == ["load", 1, 8, "load", 1, 8]
    assert all(not path.exists() for path in load_paths)


@pytest.fixture
def census_model(checkpoint_tmp_path):
    model = checkpoint_tmp_path / "models" / "model"
    model.parent.mkdir(mode=0o700)
    model.mkdir(mode=0o700)
    (model / "config.json").write_bytes(b"{}")
    (model / "w.safetensors").write_bytes(b"weights")
    (model / "tessera_serving_manifest.json").write_bytes(
        b'{"modules":{"m":{"roles":[{"tensor":"w","rows":1,"cols":1,"wire_bytes":1}]}}}'
    )
    return model


@pytest.mark.parametrize("schema", [None, "", " \t", 42, " prismaquant.weight_content_manifest/1 "])
def test_census_rejects_invalid_weight_manifest_schema_before_accessing_checkpoint(tmp_path, schema):
    from tessera.checkpoint_identity import open_census_checkpoint

    with pytest.raises(ValueError, match="weight_manifest_schema"):
        with open_census_checkpoint(tmp_path / "missing", weight_manifest_schema=schema):
            pytest.fail("opened a checkpoint with an invalid schema")


def _mock_read_only_mount(monkeypatch, mountpoint, *, ismount):
    from io import BytesIO
    from types import SimpleNamespace
    from tessera import checkpoint_identity

    mountinfo = f"100 1 0:42 / {mountpoint} ro - tmpfs tmpfs rw\n".encode()
    monkeypatch.setattr(checkpoint_identity, "open", lambda *_args: BytesIO(mountinfo), raising=False)
    monkeypatch.setattr(os, "fstatvfs", lambda _fd: SimpleNamespace(f_flag=os.ST_RDONLY))
    monkeypatch.setattr(os.path, "ismount", lambda _path: ismount)


@pytest.mark.parametrize("direct", [True, False], ids=["mountpoint", "descendant"])
def test_census_loads_read_only_checkpoint_in_place(census_model, monkeypatch, direct):
    from tessera import checkpoint_identity

    mountpoint = census_model if direct else census_model.parent
    _mock_read_only_mount(monkeypatch, mountpoint, ismount=not direct)
    monkeypatch.setenv("TESSERA_CENSUS_LOAD_VIEW_DIR", str(census_model.parent / "missing"))
    if direct:
        with checkpoint_identity.open_census_checkpoint(
            census_model, weight_manifest_schema=_TEST_WEIGHT_MANIFEST_SCHEMA,
        ) as (view, _, _, _, verify):
            assert view == census_model
            assert verify()["model_sha"]
    else:
        with pytest.raises(ValueError, match="cannot create checkpoint load view"):
            with checkpoint_identity.open_census_checkpoint(
                census_model, weight_manifest_schema=_TEST_WEIGHT_MANIFEST_SCHEMA,
            ):
                pytest.fail("census opened a descendant of a read-only mount in place")


@pytest.mark.parametrize("staged", [False, True], ids=["in-place", "staged"])
@pytest.mark.parametrize(("name", "limit_mib"), [
    ("config.json", 16), ("tessera_serving_manifest.json", 128),
    ("quant_config.json", 128), ("weight_content_manifest.json", 128),
])
def test_census_refuses_oversized_metadata(census_model, monkeypatch, name, limit_mib, staged):
    from tessera import checkpoint_identity as identity

    with (census_model / name).open("wb") as handle:
        handle.write(b"{}")
        handle.truncate((limit_mib << 20) + 1)
    if staged:
        def copy(*_args):
            pytest.fail("census started a staging copy before checking metadata size")

        monkeypatch.setattr(identity, "_copy_load_file", copy)
    else:
        _mock_read_only_mount(monkeypatch, census_model, ismount=True)

    with pytest.raises(ValueError, match=rf"{name} exceeds {limit_mib} MiB"):
        if not staged and name in identity.CHECKPOINT_SIDECAR_NAMES:
            identity.checkpoint_sidecar_bytes(census_model)
        else:
            with identity.open_census_checkpoint(
                census_model, weight_manifest_schema=_TEST_WEIGHT_MANIFEST_SCHEMA,
            ):
                pytest.fail("census accepted oversized metadata")


def test_census_stream_copy_stops_at_recorded_size(census_model, monkeypatch):
    import errno
    import fcntl
    from tessera import checkpoint_identity as identity

    source = census_model / "config.json"
    size = source.stat().st_size
    copied = []
    copy_file = identity._copy_load_file

    def refuse_clone(*_args):
        with source.open("ab") as handle:
            handle.write(b"extra bytes")
        raise OSError(errno.EOPNOTSUPP, "test requires the stream-copy path")

    def record_copy(*args):
        try:
            copy_file(*args)
        finally:
            copied.append(args[1].stat().st_size)

    monkeypatch.setattr(fcntl, "ioctl", refuse_clone)
    monkeypatch.setattr(identity, "_copy_load_file", record_copy)
    with pytest.raises(ValueError, match="changed while copying: config.json"):
        with identity.open_census_checkpoint(
            census_model, weight_manifest_schema=_TEST_WEIGHT_MANIFEST_SCHEMA,
        ):
            pytest.fail("census accepted a file that grew during the copy")
    assert copied == [size]


@pytest.mark.parametrize("read_only", [False, True])
def test_census_refuses_restored_source_write(census_model, monkeypatch, read_only):
    from tessera.checkpoint_identity import open_census_checkpoint

    if read_only:
        _mock_read_only_mount(monkeypatch, census_model, ismount=True)
    weight = census_model / "w.safetensors"
    with open_census_checkpoint(
        census_model, weight_manifest_schema=_TEST_WEIGHT_MANIFEST_SCHEMA,
    ) as (view, _, _, _, verify):
        before = weight.stat()
        original = weight.read_bytes()
        weight.write_bytes(b"changed")
        observed = (view / weight.name).read_bytes()
        weight.write_bytes(original)
        os.utime(weight, ns=(before.st_atime_ns, before.st_mtime_ns))
        if not read_only:
            assert observed == original
            assert (view / weight.name).stat().st_ino != before.st_ino
        with pytest.raises(ValueError, match="changed during census"):
            verify()


@pytest.mark.parametrize("read_only", [False, True], ids=["writable", "read-only"])
@pytest.mark.parametrize("after_load", [False, True])
def test_census_refuses_mutable_load_path_ancestor(census_model, monkeypatch, after_load, read_only):
    from types import SimpleNamespace
    from tessera.checkpoint_identity import open_census_checkpoint

    parent = census_model.parent
    if read_only:
        real_statvfs = os.statvfs
        monkeypatch.setattr(os, "statvfs", lambda path: SimpleNamespace(f_flag=os.ST_RDONLY)
                            if path == parent else real_statvfs(path))
    with pytest.raises(ValueError, match="unsafe rename"):
        if not after_load:
            parent.chmod(0o775)
        with open_census_checkpoint(
            census_model, weight_manifest_schema=_TEST_WEIGHT_MANIFEST_SCHEMA,
        ) as (_, _, _, _, verify):
            if after_load:
                parent.chmod(0o775)
            verify()


def test_census_override_uses_external_protected_parent(census_model, checkpoint_tmp_path, monkeypatch):
    from tessera.checkpoint_identity import open_census_checkpoint

    stage = checkpoint_tmp_path / "stage"
    stage.mkdir(mode=0o700)
    census_model.parent.chmod(0o775)
    monkeypatch.setenv("TESSERA_CENSUS_LOAD_VIEW_DIR", str(stage))
    monkeypatch.setenv("PQ_LOAD_VIEW_DIR", str(census_model))
    with open_census_checkpoint(
        census_model, weight_manifest_schema=_TEST_WEIGHT_MANIFEST_SCHEMA,
    ) as (view, _, _, _, verify):
        assert view.parent == stage
        assert view.stat().st_mode & 0o777 == 0o700
        assert verify()["model_sha"]


def test_overlapping_censuses_keep_checkpoint_identity(census_model):
    from tessera.checkpoint_identity import open_census_checkpoint

    weight = census_model / "w.safetensors"
    before = weight.stat().st_ctime_ns
    with open_census_checkpoint(
        census_model, weight_manifest_schema=_TEST_WEIGHT_MANIFEST_SCHEMA,
    ) as (_, _, _, _, first):
        expected = first()
        with open_census_checkpoint(
            census_model, weight_manifest_schema=_TEST_WEIGHT_MANIFEST_SCHEMA,
        ) as (_, _, _, _, second):
            assert second() == first() == expected
        assert first() == expected
    assert weight.stat().st_ctime_ns == before


@pytest.mark.parametrize(("name", "section"), [
    (None, None), (".shipcard.extra.safetensors", "weights"),
    (".shipcard.extra.pqcb", "codebooks"), (".shipcard.note.json", "auxiliary_files"),
    ("tokenizer/shipcard.json", None),
    ("shipcard.route-census-" + "a" * 64 + ".json.tmp.safetensors", "weights"),
    ("shipcard.route-census-" + "a" * 64 + ".json.tmp.gguf", None),
])
def test_census_identity_includes_shipcard_prefixed_load_files(census_model, name, section):
    from tessera.checkpoint_identity import open_census_checkpoint

    def sha(raw):
        return hashlib.sha256(raw).hexdigest()

    def entry(raw):
        return {"bytes": len(raw), "sha256": sha(raw)}

    def digest(record):
        return sha(json.dumps(record, separators=(",", ":"), sort_keys=True).encode())

    manifest = (census_model / "tessera_serving_manifest.json").read_bytes()
    model = {
        "config_sha": sha(b"{}"),
        "weights": {"w.safetensors": 7},
        "auxiliary_files": {"config.json": entry(b"{}"), "tessera_serving_manifest.json": entry(manifest)},
    }
    shards = {"w.safetensors": entry(b"weights")}
    if name is not None:
        (census_model / name).parent.mkdir(exist_ok=True)
        (census_model / name).write_bytes(b"extra")
        if section is not None:
            model.setdefault(section, {})[name] = 5 if section == "weights" else entry(b"extra")
        if section == "weights":
            shards[name] = entry(b"extra")
    with open_census_checkpoint(
        census_model, weight_manifest_schema="prismaquant.weight_content_manifest/1",
    ) as (view, _, _, _, verify):
        if name is not None:
            assert (view / name).is_file(), name
        assert verify() == {
            "model_sha": digest(model),
            "weight_content_sha256": digest({
                "schema": "prismaquant.weight_content_manifest/1", "algorithm": "sha256",
                "files": shards,
            }),
            "tessera_serving_manifest_sha256": sha(manifest),
        }
