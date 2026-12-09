"""An explicit served-artifact override carries its matching assembly seal."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tessera.checkpoint_identity import sha256_file, source_identity


DRIVER = Path(__file__).resolve().parents[1] / "experiments/ts5_lfm_served_bound.py"


def _configuration(monkeypatch, arguments, stage="census"):
    """Execute the driver's real CLI setup without telemetry or subprocesses."""
    tree = ast.parse(DRIVER.read_text())
    start = next(i for i, node in enumerate(tree.body)
                 if isinstance(node, ast.FunctionDef)
                 and node.name == "campaign_stage_paths")
    end = next(i for i, node in enumerate(tree.body)
               if isinstance(node, ast.FunctionDef) and node.name == "interrupted")
    monkeypatch.setattr("sys.argv", [str(DRIVER), stage, *arguments])
    namespace = {"Path": Path, "argparse": argparse, "json": json, "__doc__": "test"}
    exec(compile(ast.Module(body=tree.body[start:end], type_ignores=[]),
                 str(DRIVER), "exec"), namespace)
    return namespace


def test_explicit_artifact_pair_replaces_both_defaults(monkeypatch, tmp_path):
    default = _configuration(monkeypatch, [])
    assert default["MODEL"] == default["CAMPAIGN"] / "full-model"
    model, seal = tmp_path / "full-model-r3", tmp_path / "new-seal.json"
    selected = _configuration(monkeypatch, ["--model", str(model), "--seal", str(seal)])
    assert selected["MODEL"] == model
    assert selected["SEAL"] == seal
    assert default["SEAL"] == default["CAMPAIGN"] / "merge-action-r1/artifact-seal.json"


@pytest.mark.parametrize("flag", ["--model", "--seal"])
def test_partial_artifact_override_is_refused_by_pair_gate(monkeypatch, flag):
    with pytest.raises(ValueError, match="--model and --seal must be supplied together"):
        _configuration(monkeypatch, [flag, "/new-artifact"])


def _check_binding(tmp_path, checkpoint, identity):
    """Run the real prelaunch statements through the existing identity gate."""
    tree = ast.parse(DRIVER.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "read_artifact_seal"]
    preflight = next(node.body for node in tree.body
                     if isinstance(node, ast.Try) and node.finalbody)
    end = next(i for i, node in enumerate(preflight)
               if isinstance(node, ast.Assert)
               and "merged checkpoint differs" in ast.unparse(node))
    model = tmp_path / "full-model"
    model.mkdir()
    seal_path = tmp_path / "merge-action-r1/artifact-seal.json"
    seal_path.parent.mkdir()
    seal_path.write_text(json.dumps({"checkpoint": checkpoint,
                                     "checkpoint_identity": identity}))
    reads = []

    def source_identity(path):
        reads.append(path)
        return {"files": {"shard": "actual-bytes"}}

    namespace = {"Path": Path, "json": json, "CAMPAIGN": tmp_path,
                 "MODEL": model, "SEAL": seal_path, "NAME": "unused", "stage": "census",
                 "capture": lambda command: "", "gpu_processes": lambda: "",
                 "source_identity": source_identity}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(DRIVER), "exec"), namespace)
    return namespace, reads, ast.Module(body=preflight[:end + 1], type_ignores=[])


@pytest.mark.parametrize("checkpoint", [None, "/different/model"])
def test_seal_path_mismatch_is_refused_before_reading_model(tmp_path, checkpoint):
    namespace, reads, statements = _check_binding(
        tmp_path, checkpoint, {"files": {"shard": "actual-bytes"}})
    with pytest.raises(ValueError, match="seal checkpoint does not match selected model"):
        exec(compile(statements, str(DRIVER), "exec"), namespace)
    assert reads == []


def test_selected_seal_still_requires_exact_checkpoint_identity(tmp_path):
    namespace, reads, statements = _check_binding(
        tmp_path, str(tmp_path / "full-model"), {"files": {"shard": "different-bytes"}})
    with pytest.raises(AssertionError, match="merged checkpoint differs from checked assembly"):
        exec(compile(statements, str(DRIVER), "exec"), namespace)
    assert reads == [tmp_path / "full-model"]


@pytest.mark.parametrize("with_prismaquant", [False, True], ids=["vllm", "prismaquant"])
def test_student_mount_covers_symlink_target(monkeypatch, tmp_path, with_prismaquant):
    model = tmp_path / "checkpoints" / "model checkpoint"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    header = b'{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'
    (model / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"\0")
    link = tmp_path / "selected"
    link.symlink_to(model, target_is_directory=True)
    seal = tmp_path / "seal.json"
    seal.write_text(json.dumps({"checkpoint": str(link), "checkpoint_identity": source_identity(model),
                               "export_identity": {"source": "teacher"}}))
    ns = _configuration(monkeypatch, ["--model", str(link), "--seal", str(seal)], "student")
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    (teacher / "source-bound-result.json").write_text(json.dumps({
        "source_pre": "teacher", "source_post": "teacher", "runtime_image": ns["IMAGE"],
        "execution_mode": "eager", "outputs": {},
    }))

    pq = tmp_path / "prismaquant"
    pq.mkdir()
    (pq / "serve_checkpoint.py").touch()
    monkeypatch.delenv("PRISMAQUANT_ROOT", raising=False)
    if with_prismaquant:
        monkeypatch.setenv("PRISMAQUANT_ROOT", str(tmp_path))
    docker = tmp_path / "docker"
    docker.write_text(r'''#!/bin/bash
case "$1" in
  image) printf 'sha256:%064d\t["%s"]\n' 0 "$3" ;;
  ps) exit 0 ;;
  run) printf '%s\0' "$@" > "$DOCKER_ARGS"; exit 42 ;;
  *) exit 99 ;;
esac
''')
    docker.chmod(0o755)
    argv_path = tmp_path / "docker-args"
    monkeypatch.setenv("DOCKER_ARGS", str(argv_path))
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("SERVE_LOCK", str(tmp_path / "lock"))
    monkeypatch.setenv("RUNTIME_IMAGE_PY", sys.executable)
    monkeypatch.setenv("TESSERA_CONTAINER_ENGINE", "docker")
    monkeypatch.chdir(DRIVER.parents[1])
    out = tmp_path / "out"
    out.mkdir()

    def launch(command, *, env, **kwargs):
        env["VLLM_CACHE"] = str(tmp_path / "vllm-cache")
        return subprocess.run(command, env=env, timeout=30, **kwargs)

    def hash_input(path):
        if path == ns["CORPUS"]:
            return "2fdd48eeab69109c6222ef2f857815d2b35d5422747815c495e0467712751d44"
        return sha256_file(path)

    ns.update(OUT=out, TEACHER=teacher, EXT=str(tmp_path / "ext"), os=os,
              capture=lambda command: "", gpu_processes=lambda: "", source_identity=source_identity,
              sha256_file=hash_input, subprocess=SimpleNamespace(run=launch, STDOUT=subprocess.STDOUT),
              write=lambda name, data: (out / name).write_text(json.dumps(data)))
    tree = ast.parse(DRIVER.read_text())
    preflight = next(node.body for node in tree.body if isinstance(node, ast.Try) and node.finalbody)
    end = next(i for i, node in enumerate(preflight) if isinstance(node, ast.With))
    with pytest.raises(subprocess.CalledProcessError) as stopped:
        exec(compile(ast.Module(body=preflight[:end + 1], type_ignores=[]), str(DRIVER), "exec"), ns)
    assert stopped.value.returncode == 42, (out / "action.log").read_text()
    args = argv_path.read_bytes().decode().split("\0")[:-1]
    mode, served_model = args[args.index("tessera-serve") + 1:][:2]
    assert mode == ("verified" if with_prismaquant else "")
    assert served_model == ("/model" if with_prismaquant else str(model))
    assert json.loads((out / "artifact-before.json").read_text())["model_mount_read_only"]
    mounts = [value for option, value in zip(args, args[1:]) if option == "-v"]
    assert f"{model}:{served_model}:ro" in mounts, "served checkpoint has no exact read-only bind"


# Campaign retries receive explicit fresh namespaces without overwriting evidence.

def _paths():
    tree = ast.parse(DRIVER.read_text())
    functions = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == "campaign_stage_paths"]
    assert functions, "campaign driver has no explicit attempt namespace"
    namespace = {"Path": Path, "CAMPAIGN": Path("/campaign")}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(DRIVER), "exec"), namespace)
    return namespace["campaign_stage_paths"]


@pytest.mark.parametrize("stage", ["census", "student"])
def test_each_attempt_has_fresh_output_container_and_local_paths(stage):
    paths = _paths()
    first, second = paths(stage, 1), paths(stage, 2)
    assert first[0] != second[0] and first[2] != second[2]
    assert first[0] == Path(f"/campaign/{stage}-bound-r1")
    if stage == "student":
        assert first[1] == "ts5-lfm-r2-student-bound-r1"
        assert second[1] == "ts5-lfm-r2-student-bound-r2"
    else:
        assert first[1] is second[1] is None


@pytest.mark.parametrize("attempt", [0, -1])
def test_nonpositive_attempts_are_refused(attempt):
    with pytest.raises(ValueError, match="positive"):
        _paths()("census", attempt)
