"""Native suite authority refuses changed facts after a positive control.

Payload exceptions retain their cause while cleaning owned process groups."""
import copy
import importlib.util
import json
from pathlib import Path
import signal
from types import SimpleNamespace

from box_artifacts import FLUX_RENDER_ROOT

import pytest

from suite_flux_fixtures import ROOT, load, publication, suite


def test_native_transport_has_no_pb_discovery(suite):
    assert callable(suite.suite_flux.collect)
    assert not hasattr(suite, "_pool_actions_that_wrote")
    assert not hasattr(suite, "use_pool_root")


@pytest.mark.parametrize("fact", ["path", "digest", "counts", "source", "commit", "command", "query"])
def test_native_publication_binding_refuses_one_changed_fact(suite, tmp_path, fact):
    published, native, stdout = publication(suite, tmp_path)
    assert suite._native_binding_refusal(native, published, stdout) is None
    native = copy.deepcopy(native)
    if fact == "path":
        native["command"][-1] += ".other"
    elif fact == "digest":
        stdout = stdout.replace(published.digest, "c" * 64)
    elif fact == "counts":
        stdout = stdout.replace("3 passed", "2 passed")
    elif fact in ("source", "commit"):
        native["source"]["sha256" if fact == "source" else "snapshot_commit"] = "c" * 64
    elif fact == "command":
        native["command"] = ["echo", *native["command"]]
    elif fact == "query":
        native.update(query_errors=["broker unreachable"], returncode=None, exit_status_observed=False)
    assert suite._native_binding_refusal(native, published, stdout)


def test_binding_uses_the_single_publication_read(suite, tmp_path):
    published, native, stdout = publication(suite, tmp_path)
    published.path.write_text('{"counts":{"passed":100}}')
    assert suite._native_binding_refusal(native, published, stdout) is None
    replacement = suite._read_publication(published.path)
    assert suite._native_binding_refusal(native, replacement, stdout)


@pytest.mark.parametrize("cores,memory,timeout", [(0, 1, 1), (5, 1, 1), (1, 17, 1),
                                                   (1, 1, 1791), (1, 1, float("nan"))])
def test_finite_resource_profile(suite, cores, memory, timeout):
    suite.suite_flux.validate(4, 16, 1790, {})
    with pytest.raises(ValueError, match="profile"):
        suite.suite_flux.validate(cores, memory, timeout, {})


def test_gpu_preflight_cannot_start_a_partial_launch(suite, tmp_path):
    args = SimpleNamespace(cpus=2, mem_gb=4, timeout_s=60, wait_s=90, artifact_root=[], gpu_image="")
    assert suite._preflight(suite.ARMS["x86"], args) == {}
    with pytest.raises(ValueError, match="GPU/container"):
        suite._preflight(suite.ARMS["gpu"], args)
    assert list(tmp_path.iterdir()) == []


def test_artifact_environment_cannot_replace_source_verifier(suite, tmp_path):
    with pytest.raises(ValueError, match="artifact root"):
        suite.suite_flux.validate(1, 1, 60, {"TESSERA_SOURCE_VERIFIER": str(tmp_path)})


def test_unknown_saved_submission_never_submits(suite, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(suite.suite_flux, "native", lambda argv, **kwargs: calls.append(argv))
    result = suite.suite_flux.collect(tmp_path)
    assert result["state"] == "unknown"
    assert result["returncode"] is None
    assert calls == []


def test_late_nonzero_native_exit_stays_red(suite, tmp_path, monkeypatch):
    published, native, stdout = publication(suite, tmp_path)
    native.update(returncode=7, job_id="ƒ123")
    directory = tmp_path / "flux.x86"
    directory.mkdir()
    (directory / "stdout").write_text(stdout)
    monkeypatch.setattr(suite.suite_flux, "collect", lambda directory: native)
    record = suite._resume("x86", suite.ARMS["x86"], tmp_path)
    assert record["returncode"] == 7
    assert suite._verdict([record]).startswith("red")


@pytest.mark.parametrize("rocprofiler", [None, "1"])
def test_submit_environment_and_runtime_budget_are_explicit(suite, tmp_path, monkeypatch, rocprofiler):
    flux = suite.suite_flux
    source = {"snapshot_commit": "a" * 40, "sha256": "b" * 64}
    monkeypatch.setattr(flux, "source", lambda path: source)
    monkeypatch.setattr(flux, "instance_identity", lambda **kw: {"broker_starttime": "A"})
    monkeypatch.setattr(flux, "require_capacity", lambda *a, **kw: None)
    monkeypatch.setenv("FLUX_URI", "local:///test-instance")
    monkeypatch.setenv("FLUX_CLIENT", "/usr/bin/python3")
    if rocprofiler is None:
        monkeypatch.delenv("ROCPROFILER_REGISTER_ENABLED", raising=False)
    else:
        monkeypatch.setenv("ROCPROFILER_REGISTER_ENABLED", rocprofiler)
    monkeypatch.setattr(flux, "instance_settings", lambda: tmp_path)
    budgets, calls = [], []
    def runtime(python, checkout, *, timeout=None):
        budgets.append(timeout)
        return {"schema": "tessera.suite_runtime.v1", "sha256": "c" * 64}
    monkeypatch.setattr(flux, "runtime_identity", runtime)
    def native(argv, **kwargs):
        calls.append(argv)
        if argv[:3] == ["submit", "--env=-*", "--dry-run"]:
            return SimpleNamespace(returncode=0, stdout='{"attributes":{"system":{"environment":{}}}}', stderr="")
        assert argv[:2] == ["job", "submit"]
        return SimpleNamespace(returncode=0, stdout="ƒ123\n", stderr="")
    monkeypatch.setattr(flux, "native", native)
    monkeypatch.setattr(flux, "collect", lambda directory: {"state": "running"})
    flux.submit(tmp_path / "new", tmp_path, ["/named/python", "-s", "-m", "pytest"], 2, 8, 900,
                {"KL_TOOL_DIR": str(tmp_path)})
    assert budgets == [900], "full native seal must share the declared finite launch budget"
    render = calls[0]
    assert render[:3] == ["submit", "--env=-*", "--dry-run"]
    assert "--resources-shape=slot/[core=2;memory=8]" in render
    assert "--requires=x86_64" in render
    environment = dict(token.removeprefix("--env=").split("=", 1) for token in render[3:] if token.startswith("--env="))
    assert set(environment) == {"PATH", "HOME", "FLUX_F58_FORCE_ASCII", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE", "PRISMAQUANT_DEV_MODE",
                                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS",
                                "NUMEXPR_NUM_THREADS", "MAX_JOBS", "CMAKE_BUILD_PARALLEL_LEVEL",
                                "MAKEFLAGS", "NINJAFLAGS", "KL_TOOL_DIR"}
    assert environment["PYTHONPATH"] == "src"
    assert environment["FLUX_F58_FORCE_ASCII"] == "1"
    assert all(environment[name] == "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
               "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "MAX_JOBS", "CMAKE_BUILD_PARALLEL_LEVEL"))
    assert environment["MAKEFLAGS"] == environment["NINJAFLAGS"] == "-j1"
    launch = json.loads((tmp_path / "new" / "launch.json").read_bytes())
    assert launch.get("ROCPROFILER_REGISTER_ENABLED") == rocprofiler


def test_resource_shape_is_the_stock_slot_with_no_node_wrapper_or_core_class(suite):
    flux = suite.suite_flux
    assert flux.resource_shape(4, 16) == "slot/[core=4;memory=16]"
    assert flux.resource_shape(2, 8, 1) == "slot/[core=2;memory=8;gpu=1]"
    for shape in (flux.resource_shape(1, 1), flux.resource_shape(1, 1, 1)):
        assert not shape.startswith("node/") and "perf" not in shape



def test_image_host_is_a_finite_architecture_bound_dependency(suite):
    flux = suite.suite_flux
    demand = flux.resources(2, 16, 600, gpus=1, architecture="aarch64", host="sparky")
    assert demand == {"schema": "tessera.suite_resources.v1", "cores": 2, "memory_gib": 16,
                      "timeout_s": 600, "gpus": 1, "architecture": "aarch64", "host": "sparky"}
    for host in ("bad host", "host:injection", ""):
        with pytest.raises(ValueError, match="host"):
            flux.resources(2, 16, 600, host=host)


def test_portable_noncontainer_cannot_pin_a_host(suite, tmp_path):
    with pytest.raises(ValueError, match="local container image dependency"):
        suite.suite_flux.submit(tmp_path / "unused", tmp_path, ["python", "-m", "pytest"],
                                1, 1, 60, {}, host="dl380g10")
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize('targets', [
    ['tests/a', 'tests/a-b.py', 'tests/a/test_x.py'],
    ['tests/test_a.py', 'tests/test_a.py.bak', 'tests/test_a.py::test_x'],
])
def test_nonadjacent_target_overlap_refuses(suite, targets):
    """Pre-fix: unit3-parent-overlap-pre retained two DID NOT RAISE failures."""
    arm = {**suite.ARMS['x86'], 'targets': ['tests/a-b.py', 'tests/a/test_x.py']}
    assert suite._command(arm, Path('/out/surface.json'), [], 1)
    with pytest.raises(ValueError, match='overlap'):
        suite._command({**arm, 'targets': targets}, Path('/out/surface.json'), [], 1)


def test_gpu_jobspec_is_rendered_in_the_stock_shape_and_never_run():
    spec = load("flux_gpu_jobspec", ROOT / "tools/_flux_gpu_jobspec.py")
    argv = spec.render(["bash", "x.sh", "a b"], cores=8, memory_gib=16, walltime="10m", env=["PROFILE=0"], directory=str(FLUX_RENDER_ROOT / "render-fixture"))
    assert argv[:3] == ["flux", "submit", "--env=-*"]
    assert "--env=PATH=/usr/bin:/bin" in argv and "--env=PROFILE=0" in argv
    assert "--resources-shape=slot/[core=8;memory=16;gpu=1]" in argv
    assert not any(token.startswith("--requires=") for token in argv)
    assert "--input=/dev/null" in argv
    assert f"--output={FLUX_RENDER_ROOT}/render-fixture/stdout" in argv
    assert f"--error={FLUX_RENDER_ROOT}/render-fixture/stderr" in argv
    assert "--cwd" in argv
    assert argv[argv.index("-t") + 1] == "10m"
    assert argv[argv.index("--") + 1:] == ["bash", "x.sh", "a b"]
    assert not any("perf" in part or "core-type" in part for part in argv)
    for bad in ({"command": []}, {"walltime": ""}, {"cores": 0}, {"memory_gib": 0}, {"env": ["NOVALUE"]}):
        kwargs = dict(command=["x"], cores=1, memory_gib=1, walltime="1m", env=[], directory=str(FLUX_RENDER_ROOT / "render-fixture"), **{})
        kwargs.update(bad)
        with pytest.raises(ValueError):
            spec.render(kwargs.pop("command"), **kwargs)
    # Render is pure even though the explicit run entry owns processes.
    def unexpected(*args, **kwargs):
        raise AssertionError("render crossed a process boundary")
    original = spec.subprocess.run
    spec.subprocess.run = unexpected
    try:
        assert spec.render(["true"], cores=1, memory_gib=1, walltime="1m",
                           directory=str(FLUX_RENDER_ROOT / "render-fixture"))[1] == "submit"
    finally:
        spec.subprocess.run = original


@pytest.mark.parametrize("walltime", ["0", "12", "0s", "-1m", "nanm", "infh"])
def test_gpu_renderer_refuses_unbounded_walltime(walltime):
    spec = load("flux_gpu_jobspec", ROOT / "tools/_flux_gpu_jobspec.py")
    with pytest.raises(ValueError, match="positive|walltime"):
        spec.render(["true"], cores=1, memory_gib=1, walltime=walltime,
                    directory=str(FLUX_RENDER_ROOT / "render-fixture"))


@pytest.mark.parametrize("over,named", [
    (dict(cores=11), ["11 cores"]), (dict(memory_gib=33), ["33 GiB"]), (dict(memory_gib=48), ["48 GiB"]),
    (dict(walltime="601s"), ["walltime 601s"]), (dict(walltime="11m"), ["walltime 11m"]),
    (dict(walltime="45m"), ["walltime 45m"]), (dict(walltime="60m"), ["walltime 60m"]),
    (dict(walltime="1h"), ["walltime 1h"]),
    (dict(cores=11, memory_gib=48, walltime="45m"), ["11 cores", "48 GiB", "walltime 45m"])])
def test_gpu_renderer_requires_named_approval_above_each_bound(over, named):
    spec = load("flux_gpu_jobspec", ROOT / "tools/_flux_gpu_jobspec.py")
    # The approved bounds are the decision, so the test states them and does not read the launcher's constants.
    kwargs = dict(cores=10, memory_gib=32, walltime="10m", directory=str(FLUX_RENDER_ROOT / "render-fixture"))
    assert spec.render(["true"], **kwargs)[1] == "submit", "a request at each bound needs no approval"
    kwargs.update(over)
    for absent in (None, "", "   "):
        with pytest.raises(ValueError, match="--fleet-master-approved") as refusal:
            spec.render(["true"], **kwargs, fleet_master_approved=absent)
        assert all(text in str(refusal.value) for text in named), refusal.value
    argv = spec.render(["true"], **kwargs, fleet_master_approved="fleet-master decision 2026-11-10/fixture")
    assert f"--resources-shape=slot/[core={kwargs['cores']};memory={kwargs['memory_gib']};gpu=1]" in argv
    assert argv[argv.index("-t") + 1] == kwargs["walltime"]


@pytest.mark.parametrize("submit", [[], ["--submit"]])
@pytest.mark.parametrize("memory,walltime", [("48", "10m"), ("8", "45m")])
def test_gpu_cli_refuses_unapproved_request_with_exit_2_in_render_and_submit(capsys, submit, memory, walltime):
    spec = load("flux_gpu_jobspec", ROOT / "tools/_flux_gpu_jobspec.py")
    request = ["--cores", "4", "--memory-gib", memory, "--walltime", walltime,
               "--out", str(FLUX_RENDER_ROOT / "render-fixture"), "--", "true"]
    for absent in ([], ["--fleet-master-approved", "   "]):
        assert spec.main([*submit, *absent, *request]) == 2
        captured = capsys.readouterr()
        assert captured.out == "" and "--fleet-master-approved" in captured.err
        assert "RENDERED" not in captured.err
    if not submit:
        assert spec.main(["--fleet-master-approved", "fleet-master fixture decision", *request]) == 0
        assert capsys.readouterr().out.startswith("flux submit ")


@pytest.mark.parametrize("memory,walltime", [("48", "10m"), ("8", "45m")])
def test_gpu_cli_hands_the_approved_request_to_submission(monkeypatch, memory, walltime):
    """A recorder replaces submission, so the approved request never reaches Flux."""
    spec = load("flux_gpu_jobspec", ROOT / "tools/_flux_gpu_jobspec.py")
    seen = []
    monkeypatch.setattr(spec, "submit_and_collect",
                        lambda argv, directory, **request: seen.append((argv[:2], directory, request)))
    out = str(FLUX_RENDER_ROOT / "render-fixture")
    spec.main(["--submit", "--fleet-master-approved", "fleet-master fixture decision", "--cores", "4",
               "--memory-gib", memory, "--walltime", walltime, "--out", out, "--", "true"])
    assert seen == [(["flux", "submit"], out, dict(cores=4, memory_gib=int(memory), walltime=walltime,
                                                     fleet_master_approved="fleet-master fixture decision"))]


@pytest.mark.parametrize("directory", [str(FLUX_RENDER_ROOT.parent / ".." / "escape"), "/mnt/shared"])
def test_gpu_renderer_requires_shared_job_directory(directory):
    spec = load("flux_gpu_jobspec", ROOT / "tools/_flux_gpu_jobspec.py")
    with pytest.raises(ValueError, match="output directory"):
        spec.render(["true"], cores=1, memory_gib=1, walltime="10m", directory=directory)


def test_gpu_renderer_cli_marks_no_submission_and_bounds_threads(capsys, tmp_path, monkeypatch):
    checkout = tmp_path / "flux-vanilla" / "checkout"
    checkout.mkdir(parents=True)
    monkeypatch.chdir(checkout)
    spec = load("flux_gpu_jobspec", ROOT / "tools/_flux_gpu_jobspec.py")
    assert spec.main(["--cores", "4", "--memory-gib", "8", "--walltime", "10m",
                      "--out", str(FLUX_RENDER_ROOT / "render-fixture"), "--", "true"]) == 0
    captured = capsys.readouterr()
    import shlex
    argv = shlex.split(captured.out)
    assert captured.err == "RENDERED, NOT SUBMITTED\n"
    assert "--job-name=render-fixture" in argv and "-n1" in argv
    assert "--env=HOME=/home/rob" in argv
    for key, value in suite_flux_threads().items():
        assert f"--env={key}={value}" in argv
    job_environment = [token for token in argv if token.startswith("--env=")]
    assert not any("flux-vanilla" in token or "LD_LIBRARY_PATH" in token for token in job_environment)


def suite_flux_threads():
    return load("suite_flux_thread_table", ROOT / "tools/_suite_flux.py").THREADS


@pytest.mark.parametrize("state", ["present", "missing_peak", "missing_proc", "malformed", "invalid_peak"])
def test_memory_peak_receipt_is_observational(suite, tmp_path, state):
    from _flux_shape import memory_peak_receipt

    proc = tmp_path / "cgroup"
    root = tmp_path / "sys"
    peak = root / "user.slice/job:scope/memory.peak"
    peak.parent.mkdir(parents=True)
    proc.write_text("0::/user.slice/job:scope\n")
    peak.write_text("123456789\n")
    assert memory_peak_receipt(8, proc=proc, root=root) == {
        "declared_memory_gib": 8, "memory_peak_bytes": 123456789}
    if state == "missing_peak":
        peak.unlink()
    elif state == "missing_proc":
        proc.unlink()
    elif state == "malformed":
        proc.write_text("not a cgroup entry\n")
    elif state == "invalid_peak":
        peak.write_text("invalid\n")
    receipt = memory_peak_receipt(8, proc=proc, root=root)
    assert receipt["declared_memory_gib"] == 8
    if state == "present":
        assert receipt["memory_peak_bytes"] == 123456789
    else:
        assert receipt["memory_peak_bytes"] is None
        assert receipt["memory_peak_read_error"]


@pytest.mark.parametrize("container_evidence", ["none", "malformed"])
@pytest.mark.parametrize("machine,filesystem,qualified", [
    ("x86_64", "xfs", True), ("aarch64", "ext4", True),
    ("x86_64", "ext4", False), ("aarch64", "xfs", False),
])
def test_payload_exception_stops_owned_group_and_preserves_cleanup_error(
        tmp_path, monkeypatch, container_evidence, machine, filesystem, qualified):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    spec = importlib.util.spec_from_file_location("payload_flux", ROOT / "tools/_suite_flux.py")
    flux = importlib.util.module_from_spec(spec); spec.loader.exec_module(flux)
    directory = tmp_path / "record"; directory.mkdir()
    scratch_root = tmp_path / "scratch"; scratch_root.mkdir()
    monkeypatch.setattr(flux, "payload_scratch_root", lambda: scratch_root)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLUX_JOB_ID", "f123")
    identity = {"snapshot_commit": "a" * 40, "sha256": "b" * 64}
    intent = {"directory": str(directory), "checkout": str(tmp_path), "source": identity, "application": None,
              "command": ["python", "payload"], "timeout_s": 60, "runtime": {"sha256": "c" * 64},
              "qualification": {"broker_starttime": "fixture-instance"}}
    if container_evidence == "malformed":
        intent["container"] = {"schema": "tessera.suite_container.v1"}
        (directory / "container.json").write_text("invalid container evidence")
    flux.save(directory / "launch.json", intent)
    digest = flux.hashlib.sha256((directory / "launch.json").read_bytes()).hexdigest()
    flux.save(directory / "submission.json", {"state": "submitted", "job_id": "f123", "launch_sha256": digest})
    original = {"tasks": [{"command": ["/usr/bin/python3", "-s", "tools/_suite_flux.py", "payload", str(directory), digest]}]}
    flux.save(directory / "jobspec.json", original)
    monkeypatch.setattr(flux, "checked", lambda args: "f123" if args[:2] == ["job", "id"] else json.dumps(original))
    monkeypatch.setattr(flux, "broker_starttime", lambda **kw: "fixture-instance")
    monkeypatch.setattr(flux, "source", lambda path: identity)
    monkeypatch.setattr(flux, "runtime_identity", lambda *args, **kwargs: intent["runtime"])
    monkeypatch.setattr(flux.os, "uname", lambda: SimpleNamespace(machine=machine))
    monkeypatch.setattr(flux.subprocess, "check_output", lambda *args, **kwargs: filesystem)
    handlers = {}
    monkeypatch.setattr(flux.signal, "signal", lambda sig, handler: handlers.setdefault(sig, handler))
    monkeypatch.setattr(flux.time, "sleep", lambda seconds: None)
    signals = []
    child = SimpleNamespace(pid=777, returncode=None)
    def wait(*args, **kwargs):
        if not signals: raise OSError("payload wait failed")
        child.returncode = -signal.SIGTERM
        return child.returncode
    child.wait = wait
    child.poll = lambda: child.returncode
    child.send_signal = lambda sig: signals.append((child.pid, sig))
    monkeypatch.setattr(flux.os, "killpg", lambda group, sig: signals.append((group, sig)))
    def popen(*args, **kwargs):
        assert kwargs.get("start_new_session") is True, "payload must own its child process group"
        return child
    monkeypatch.setattr(flux.subprocess, "Popen", popen)
    def cleanup(path): raise PermissionError("owned scratch cleanup failed")
    monkeypatch.setattr(flux.shutil, "rmtree", cleanup)
    if not qualified:
        with pytest.raises(ValueError, match="unqualified local scratch filesystem"):
            flux.payload(str(directory), digest)
        assert not signals
        assert not (scratch_root / "f123").exists()
        assert not (directory / "payload.json").exists()
        return
    with pytest.raises(OSError, match="payload wait failed"):
        flux.payload(str(directory), flux.hashlib.sha256((directory / "launch.json").read_bytes()).hexdigest())
    record = json.loads((directory / "payload.json").read_bytes())
    assert (777, signal.SIGTERM) in signals
    assert record["scratch_removed"] is False
    assert "owned scratch cleanup failed" in record["cleanup_error"]


@pytest.mark.parametrize("native_id,ascii_id", [("f123", "f123"), ("ƒ123", "f123")])
@pytest.mark.parametrize("interrupt_at", ["wait", "source", "runtime"])
@pytest.mark.parametrize("machine,filesystem", [("x86_64", "xfs"), ("aarch64", "ext4")])
def test_interrupt_publishes_cleanup_without_waiting_for_an_exit_seal(
        tmp_path, monkeypatch, interrupt_at, machine, filesystem, native_id, ascii_id):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    spec = importlib.util.spec_from_file_location("interrupt_flux", ROOT / "tools/_suite_flux.py")
    flux = importlib.util.module_from_spec(spec); spec.loader.exec_module(flux)
    directory = tmp_path / "record"; directory.mkdir()
    scratch_root = tmp_path / "scratch"; scratch_root.mkdir()
    monkeypatch.setattr(flux, "payload_scratch_root", lambda: scratch_root)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLUX_JOB_ID", native_id)
    identity = {"snapshot_commit": "a" * 40, "sha256": "b" * 64}
    intent = {"directory": str(directory), "checkout": str(tmp_path), "source": identity, "application": None,
              "command": ["python", "payload"], "timeout_s": 60, "runtime": {"sha256": "c" * 64},
              "qualification": {"broker_starttime": "fixture-instance"}}
    flux.save(directory / "launch.json", intent)
    digest = flux.hashlib.sha256((directory / "launch.json").read_bytes()).hexdigest()
    flux.save(directory / "submission.json", {"state": "submitted", "job_id": ascii_id, "launch_sha256": digest})
    original = {"tasks": [{"command": ["/usr/bin/python3", "-s", "tools/_suite_flux.py", "payload", str(directory), digest]}]}
    flux.save(directory / "jobspec.json", original)
    monkeypatch.setattr(flux, "checked", lambda args: "f123" if args[:2] == ["job", "id"] else json.dumps(original))
    monkeypatch.setattr(flux, "broker_starttime", lambda **kw: "fixture-instance")
    observations = []
    def source(path):
        if "source" in observations:
            if interrupt_at == "source":
                handlers[signal.SIGTERM](signal.SIGTERM, None)
            assert interrupt_at == "runtime", "cancellation must not delay cleanup with an exit source seal"
        observations.append("source")
        return identity
    def runtime(*args, **kwargs):
        if "runtime" in observations and interrupt_at == "runtime":
            handlers[signal.SIGTERM](signal.SIGTERM, None)
        assert "runtime" not in observations, "cancellation must not delay cleanup with an exit runtime seal"
        observations.append("runtime")
        return intent["runtime"]
    monkeypatch.setattr(flux, "source", source)
    monkeypatch.setattr(flux, "runtime_identity", runtime)
    monkeypatch.setattr(flux.os, "uname", lambda: SimpleNamespace(machine=machine))
    monkeypatch.setattr(flux.subprocess, "check_output", lambda *args, **kwargs: filesystem)
    handlers = {}
    monkeypatch.setattr(flux.signal, "signal", lambda sig, handler: handlers.__setitem__(sig, handler))
    signals = []
    child = SimpleNamespace(pid=777, returncode=None)
    def wait():
        if interrupt_at == "wait":
            handlers[signal.SIGTERM](signal.SIGTERM, None)
        child.returncode = 0
        return 0
    child.wait = wait
    child.poll = lambda: child.returncode
    child.send_signal = signals.append
    monkeypatch.setattr(flux.subprocess, "Popen", lambda *args, **kwargs: child)
    assert flux.payload(str(directory), flux.hashlib.sha256((directory / "launch.json").read_bytes()).hexdigest()) == 143
    record = json.loads((directory / "payload.json").read_bytes())
    assert signals == ([signal.SIGTERM] if interrupt_at == "wait" else [])
    assert record["interrupted_signal"] == signal.SIGTERM
    assert record["scratch_removed"] and not (scratch_root / ascii_id).exists()
    assert record["runtime_verified"] is False
    assert record["scratch"] == str(scratch_root / ascii_id)


# Regression oracles for the independent native suite review.

@pytest.mark.parametrize("extra", [["-n", "64"], ["-n64"], ["--numprocesses=auto"],
                                  ["-o", "addopts=-n64"], ["--override-ini=addopts=-n64"],
                                  ["-c", "other.ini"], ["tests/extra.py"],
                                  ["-k", "wanted", "tests/extra.py"]])
def test_resource_and_target_controls_are_owned(suite, extra):
    assert suite._command(suite.ARMS["x86"], Path("/out/population.json"), ["-k", "wanted"], 2)
    with pytest.raises(ValueError):
        suite._command(suite.ARMS["x86"], Path("/out/population.json"), extra, 2)


@pytest.mark.parametrize("targets", [
    ["tests/test_a.py", "tests/./test_a.py"],
    ["tests/test_a.py", "tests//test_a.py"],
    ["tests", "tests/test_a.py"],
    ["tests/test_a.py", "tests/test_a.py::test_one"],
    ["tests/test_a.py::test_one", "tests/test_a.py::test_one[value]"],
])
def test_repeated_effective_targets_refuse(suite, targets):
    arm = {**suite.ARMS["x86"], "targets": targets}
    with pytest.raises(ValueError, match="targets"):
        suite._command(arm, Path("/out/population.json"), [], 1)


def test_distinct_nodes_with_shared_name_prefix_remain_selectable(suite):
    targets = ["tests/test_a.py::test_one", "tests/test_a.py::test_one_more"]
    arm = {**suite.ARMS["x86"], "targets": targets}
    assert suite._targets_of(suite._command(arm, Path("/out/population.json"), [], 1)) == targets


@pytest.mark.parametrize("failed", [{"surface": None, "returncode": 9},
                                    {"surface": {"counts": {"failed": 1}}, "returncode": None}])
def test_conclusive_failure_precedes_incomplete_sibling(suite, failed):
    record = {"arm": "x86", **failed}
    assert suite._verdict([record, {"arm": "gpu", "surface": None}]).startswith("red")
    assert suite._arm_results([record])["x86"].startswith("red")


@pytest.fixture
def native_world(suite, tmp_path, monkeypatch):
    flux = suite.suite_flux
    launch = {"schema": "tessera.flux.launch.v1", "directory": str(tmp_path),
              "uri": "local:///historical-instance", "broker_starttime": "generation-A",
              "command": ["python", "-m", "pytest"], "source": {"sha256": "a" * 64},
              "checkout": str(tmp_path / "source"), "runtime": {"sha256": "c" * 64},
              "application": None, "qualification": {"profile": "fixture-A", "broker_starttime": "generation-A"}}
    flux.save(tmp_path / "launch.json", launch)
    digest = flux.hashlib.sha256(flux.encoded(launch)).hexdigest()
    flux.save(tmp_path / "submission.json", {"state": "submitted", "job_id": "ƒ123",
                                            "launch_sha256": digest})
    spec = {"tasks": [{"command": ["/usr/bin/python3", "-s", "tools/_suite_flux.py", "payload", str(tmp_path), digest]}]}
    flux.save(tmp_path / "jobspec.json", spec)
    flux.save(tmp_path / "payload.json", {"job_id": "ƒ123", "launch_sha256": digest,
                                         "source": launch["source"], "scratch_removed": True,
                                         "runtime": launch["runtime"], "runtime_verified": True})
    state = {"exit": 0, "exception": False, "result": 1}
    calls = []

    def native(argv, timeout=30):
        calls.append(argv)
        code = 0
        if argv == ["getattr", "broker.starttime"]:
            raw = "generation-A"
        elif argv[:3] == ["job", "info", "--original"]:
            raw = json.dumps(spec)
        elif argv[:2] == ["job", "eventlog"]:
            raw = "\n".join(json.dumps(event) for event in [
                {"name": "alloc"}, {"name": "start"},
                {"name": "finish", "context": {"status": state["exit"] * 256}},
                *([{ "name": "exception", "context": {"severity": 0, "type": "exec"}}]
                  if state["exception"] else []), {"name": "clean"}])
        elif argv[:2] == ["job", "status"]:
            code = 125 if state["exception"] else state["exit"]
            raw = json.dumps({"id": 1, "result": state["result"],
                              "exception_occurred": state["exception"],
                              "waitstatus": state["exit"] * 256})
        elif argv[:2] == ["job", "info"] and argv[-1] == "R":
            raw = '{"version":1,"execution":{"R_lite":[{"rank":"0"}]}}'
        else:
            raise AssertionError(f"unexpected native operation {argv}")
        return SimpleNamespace(returncode=code, stdout=raw, stderr="")

    monkeypatch.setattr(flux, "broker_starttime", lambda **kw: "generation-A")
    monkeypatch.setattr(flux, "native", native)
    assert flux.collect(tmp_path)["returncode"] == 0
    return SimpleNamespace(flux=flux, directory=tmp_path, state=state, calls=calls)


@pytest.mark.parametrize("cleanup", ["missing", "failed"])
def test_cleanup_gap_cannot_erase_confirmed_failure(native_world, cleanup):
    world = native_world
    world.state.update(exit=7, result=2)
    path = world.directory / "payload.json"
    if cleanup == "missing":
        path.unlink()
    else:
        payload = json.loads(path.read_bytes())
        payload["scratch_removed"] = False
        world.flux.save(path, payload)
    record = world.flux.collect(world.directory)
    assert record["returncode"] == 7
    assert record["exit_status_observed"] is True
    assert record.get("evidence_errors")


def test_late_fatal_exception_cannot_read_as_success(native_world):
    native_world.state["exception"] = True
    record = native_world.flux.collect(native_world.directory)
    assert record["returncode"] == 125
    assert record["exit_status_observed"] is True


def test_acknowledged_resume_never_submits(native_world):
    native_world.calls.clear()
    assert native_world.flux.collect(native_world.directory)["returncode"] == 0
    assert not any("submit" in call for call in native_world.calls)


def test_ascii_native_ack_and_unicode_payload_name_one_saved_job(native_world):
    world = native_world
    sent_path = world.directory / "submission.json"
    sent = json.loads(sent_path.read_bytes())
    sent["job_id"] = "f123"
    world.flux.save(sent_path, sent)
    record = world.flux.collect(world.directory)
    assert record["returncode"] == 0 and record["exit_status_observed"], record
    assert record["job_id"] == "f123"
    assert not any("submit" in call for call in world.calls)
