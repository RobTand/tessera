"""The real wrapper argv must request the support size the server allows."""
from pathlib import Path
import os
import re
import subprocess

import pytest
import box_artifacts

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("wrapper", ["serve_and_dump_kl.sh", "tessera_plugin_served.sh"])
@pytest.mark.parametrize("topk", [None, 37])
def test_dump_receives_the_wrappers_requested_topk(wrapper, topk):
    body = (ROOT / "experiments" / wrapper).read_text()
    if wrapper == "serve_and_dump_kl.sh":
        assignment = re.search(r"ARGS=\(dump .*?\)\n", body, re.S)
        assert assignment is not None
        command = assignment.group() + '\nprintf "%s\\n" "${ARGS[@]}"'
    else:
        tool = box_artifacts.ROOTS["kl_instrument"].default + "/kl_tool.py"
        invocation = re.search(
            r"if ! (\$PY " + re.escape(tool) + r" dump .*?); then", body, re.S)
        assert invocation is not None
        command = 'capture() { printf "%s\\n" "$@"; }; PY=capture; ' + invocation.group(1)
    env = os.environ.copy()
    env.pop("TESSERA_KL_TOPK", None)
    if topk is not None:
        env["TESSERA_KL_TOPK"] = str(topk)
    result = subprocess.run(
        ["bash", "-c", 'OUT=out; DUMP=out; PORT=1; CORPUS=corpus; MODEL=model; load_model=model; ' + command],
        env=env, check=True, capture_output=True, text=True)
    argv = result.stdout.splitlines()
    assert "--top-k" in argv, "server max-logprobs is not the dump request's top-K"
    assert argv[argv.index("--top-k") + 1] == str(1024 if topk is None else topk)


def test_plugin_wrapper_uses_the_loaded_host_path_for_evidence(tmp_path):
    loaded, next_model, current = (tmp_path / name for name in ("loaded", "next", "current"))
    loaded.mkdir()
    next_model.mkdir()
    current.symlink_to(next_model, target_is_directory=True)
    body = (ROOT / "experiments" / "tessera_plugin_served.sh").read_text()
    dump = re.search(r"if ! (\$PY .*?kl_tool\.py dump .*?); then", body, re.S).group(1)
    stamp = re.search(r"^build_identity_stamp .*?\n  .*?$", body, re.M | re.S).group()
    result = subprocess.run(
        ["bash", "-c", 'capture() { printf "%s\\n" "$@"; }; PY=capture; '
         'build_identity_stamp() { printf "%s\\n" "${@: -1}"; }; '
         'MODEL=$1; load_model=$2; ' + dump + "\n" + stamp, "_", str(current), str(loaded)],
        text=True, capture_output=True, check=True)
    argv = result.stdout.splitlines()
    assert (argv[argv.index("--artifact-path") + 1], argv[-1]) == (str(loaded), str(loaded))


@pytest.mark.parametrize(("with_prismaquant", "fail_remove", "forward_host", "override_docker"), [
    (False, False, False, False), (True, False, False, False), (False, True, False, False),
    (True, False, True, False), (True, False, True, True),
])
def test_plugin_wrapper_launch_and_cleanup(tmp_path, with_prismaquant, fail_remove, forward_host, override_docker):
    import json
    import sys

    image = "example/runtime@sha256:" + "1" * 64
    model = tmp_path / ("model with spaces" if with_prismaquant else "model")
    model.mkdir()
    tmp_path.chmod(0o775)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    commands = {
        "docker": r'''
import json, os, pathlib, subprocess, sys
args = sys.argv[1:]
capture = pathlib.Path(os.environ["LAUNCH"])
state = capture.with_suffix(".container")
with capture.with_suffix(".events").open("a") as stream:
    print(args[0], file=stream)
if args[:2] == ["image", "inspect"]:
    print("sha256:" + "0" * 64 + "\t" + json.dumps([os.environ["IMAGE"]]))
elif args[0] == "ps" and "-a" in args:
    if state.exists():
        print("tessera-plugin-serve-stub")
elif args[0] == "stop":
    state.with_suffix(".stopped").touch()
elif args[0] == "wait":
    assert state.with_suffix(".stopped").exists()
    print(137)
elif args[0] == "rm":
    if os.environ["FAIL_REMOVE"] == "1" and capture.exists():
        sys.exit(1)
    state.unlink(missing_ok=True)
    state.with_suffix(".stopped").unlink(missing_ok=True)
elif args[0] == "run":
    state.touch()
    env = os.environ.copy()
    env.pop("PQ_LOAD_VIEW_DIR", None)
    for i, arg in enumerate(args[:-1]):
        if arg == "-e":
            key, _, val = args[i + 1].partition("=")
            if _:
                env[key] = val
    capture.with_suffix(".json").write_text(json.dumps(args))
    sys.exit(subprocess.run(["bash", *args[args.index("-c"):]], env=env).returncode)
''',
        "python3": r'''
import os, sys
args = sys.argv[1:]
if args[:2] == ["-m", "prismaquant.serve_checkpoint"]:
    os.environ["PQ_CHECKPOINT_LOAD"] = "stub-engine-binding"
    os.execvp("vllm", ["vllm", "serve", *args[2:]])
''',
        "vllm": r'''
import json, os, pathlib, sys
pathlib.Path(os.environ["LAUNCH"]).write_text(json.dumps(
    [sys.argv[1:], os.environ.get("PQ_CHECKPOINT_LOAD"),
     os.environ.get("PQ_LOAD_VIEW_DIR"), os.environ.get("TMPDIR")]))
''',
        "ln": 'import os, sys\nif sys.argv[1] == "-sT": os.execv("/usr/bin/ln", sys.argv)',
        "pip": "",
        "curl": "raise SystemExit(1)",
    }
    for name, script in commands.items():
        executable = bin_dir / name
        executable.write_text(f"#!{sys.executable}\n{script}\n")
        executable.chmod(0o755)
    pq = tmp_path / "prismaquant-checkout"
    (pq / "prismaquant").mkdir(parents=True)
    (pq / "prismaquant" / "serve_checkpoint.py").touch()
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", IMAGE=image,
               RUNTIME_IMAGE_PY=sys.executable, LAUNCH=str(tmp_path / "launch"),
               TS=str(ROOT), RUNS=str(tmp_path / "runs"), SERVE_LOCK=str(tmp_path / "lock"),
               FAIL_REMOVE=str(int(fail_remove)))
    env.pop("PQ_CHECKPOINT_LOAD", None)
    env.pop("PQ_LOAD_VIEW_DIR", None)
    env.pop("PRISMAQUANT_ROOT", None)
    env.pop("TESSERA_LANE_DOCKER_EXTRA", None)
    host_view = str(tmp_path / "review-private") if forward_host else None
    docker_view = str(tmp_path / "docker-private") if override_docker else None
    if host_view:
        env["PQ_LOAD_VIEW_DIR"] = host_view
    if docker_view:
        env["TESSERA_LANE_DOCKER_EXTRA"] = f"-e PQ_LOAD_VIEW_DIR={docker_view}"
    if with_prismaquant:
        env["PRISMAQUANT_ROOT"] = str(pq)
    (tmp_path / "launch.container").touch()
    wrapper = ROOT / "experiments" / "tessera_plugin_served.sh"
    subprocess.run(["bash", "-n", wrapper], check=True)
    result = subprocess.run(["bash", wrapper, model, "stub"], env=env, text=True,
                            capture_output=True, timeout=30)
    assert (tmp_path / "launch").is_file(), result.stdout + result.stderr
    argv, binding, view_parent, tmpdir = json.loads((tmp_path / "launch").read_text())
    assert binding == ("stub-engine-binding" if with_prismaquant else None)
    assert tmpdir == "/ext"
    assert view_parent == (docker_view or host_view or ("/var/tmp" if with_prismaquant else None))
    assert argv[:2] == ["serve", "/model" if with_prismaquant else str(model)]
    assert argv[argv.index("--served-model-name") + 1] == "kl-target"
    if with_prismaquant:
        run = json.loads((tmp_path / "launch.json").read_text())
        assert [value for flag, value in zip(run, run[1:])
                if flag == "-e" and value.startswith("PQ_LOAD_VIEW_DIR=")] == [
                    f"PQ_LOAD_VIEW_DIR={view}" for view in (host_view, docker_view) if view]
        assert f"{pq}:/work/prismaquant:ro" in run
        assert f"{model}:/model:ro" in run
    events = (tmp_path / "launch.events").read_text().splitlines()
    startup, shutdown = events[:events.index("run")], events[events.index("run") + 1:]
    for phase in (startup, shutdown):
        assert "stop" in phase and "wait" in phase and "rm" in phase, phase
        assert phase.index("stop") < phase.index("wait") < phase.index("rm")
    assert result.returncode != 0
    assert (tmp_path / "launch.container").exists() == fail_remove
    assert (tmp_path / "lock").is_symlink() == fail_remove, result.stderr
