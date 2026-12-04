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
        ["bash", "-c", 'OUT=out; DUMP=out; PORT=1; CORPUS=corpus; MODEL=model; ' + command],
        env=env, check=True, capture_output=True, text=True)
    argv = result.stdout.splitlines()
    assert "--top-k" in argv, "server max-logprobs is not the dump request's top-K"
    assert argv[argv.index("--top-k") + 1] == str(1024 if topk is None else topk)


@pytest.mark.parametrize("with_prismaquant", [False, True])
def test_plugin_wrapper_launches_vllm_with_checkpoint_binding_when_configured(tmp_path, with_prismaquant):
    import json
    import sys

    image = "example/runtime@sha256:" + "1" * 64
    model = tmp_path / ("model with spaces" if with_prismaquant else "model")
    model.mkdir()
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
elif args[0] == "inspect":
    print(state.read_text())
elif args[0] == "stop":
    state.with_suffix(".stopped").touch()
elif args[0] == "wait":
    assert state.with_suffix(".stopped").exists()
    print(137)
elif args[0] == "rm":
    state.unlink(missing_ok=True)
    state.with_suffix(".stopped").unlink(missing_ok=True)
elif args[0] == "run":
    state.touch()
    env = os.environ.copy()
    for i, arg in enumerate(args[:-1]):
        if arg == "-e":
            key, _, val = args[i + 1].partition("=")
            if _:
                env[key] = val
    state.write_text(env.get("PQ_LOAD_VIEW_DIR", ""))
    capture.with_suffix(".json").write_text(json.dumps(args))
    sys.exit(subprocess.run(["bash", *args[args.index("-c"):]], env=env).returncode)
''',
        "python3": r'''
import json, os, pathlib, sys
args = sys.argv[1:]
if args[:2] == ["-m", "prismaquant.serve_checkpoint"]:
    os.environ["PQ_CHECKPOINT_LOAD"] = "stub-engine-binding"
    if "PQ_LOAD_VIEW_DIR" in os.environ:
        view = pathlib.Path(os.environ["PQ_LOAD_VIEW_DIR"]) / ".pq-load-view-killed"
        view.mkdir()
        (view / "weight").write_bytes(b"linked")
    os.execvp("vllm", ["vllm", "serve", *args[2:]])
''',
        "vllm": r'''
import json, os, pathlib, sys
pathlib.Path(os.environ["LAUNCH"]).write_text(json.dumps(
    [sys.argv[1:], os.environ.get("PQ_CHECKPOINT_LOAD")]))
''',
        "ln": "",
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
               TS=str(ROOT), RUNS=str(tmp_path / "runs"), SERVE_LOCK=str(tmp_path / "lock"))
    env.pop("PQ_CHECKPOINT_LOAD", None)
    env.pop("PRISMAQUANT_ROOT", None)
    if with_prismaquant:
        env["PRISMAQUANT_ROOT"] = str(pq)
    stale = tmp_path / ".tessera-load-view-tessera-plugin-serve-stub.old12345"
    (stale / ".pq-load-view-stale").mkdir(parents=True)
    (tmp_path / "launch.container").write_text(str(stale))
    wrapper = ROOT / "experiments" / "tessera_plugin_served.sh"
    subprocess.run(["bash", "-n", wrapper], check=True)
    result = subprocess.run(["bash", wrapper, model, "stub"], env=env, text=True,
                            capture_output=True, timeout=30)
    assert (tmp_path / "launch").is_file(), result.stdout + result.stderr
    argv, binding = json.loads((tmp_path / "launch").read_text())
    assert binding == ("stub-engine-binding" if with_prismaquant else None)
    assert argv[:2] == ["serve", str(model)]
    assert argv[argv.index("--served-model-name") + 1] == "kl-target"
    if with_prismaquant:
        assert f"{pq}:/work/prismaquant:ro" in json.loads((tmp_path / "launch.json").read_text())
    events = (tmp_path / "launch.events").read_text().splitlines()
    startup, shutdown = events[:events.index("run")], events[events.index("run") + 1:]
    for phase in (startup, shutdown):
        assert "stop" in phase and "wait" in phase and "rm" in phase, phase
        assert phase.index("stop") < phase.index("wait") < phase.index("rm")
    assert not stale.exists()
    if with_prismaquant:
        run = json.loads((tmp_path / "launch.json").read_text())
        view = next(arg.split("=", 1)[1] for arg in run if arg.startswith("PQ_LOAD_VIEW_DIR="))
        assert not Path(view).exists()
