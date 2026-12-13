"""The migrated GB and D1 caller forwards the explicit producer source.

tessera#944: the historical caller outside the repository submits both
census wrappers but names only the producer interpreter. Each wrapper
already requires the explicit genuine source reference and passes it
unchanged to the actual exporter, so a submission without it can never
authenticate. The repository caller
``experiments/submit_gb_d1_producer.sh`` is the migrated entry: it
requires both selector variables by name, authenticates the selected
producer through the existing exporter owner before anything submits,
and forwards both values unchanged into each submission action.

The render tests use a stub producer and the real launcher, which renders or
refuses and submits nothing. The mode and forwarding tests replace the launcher
with a recorder, so an approved submission never reaches Flux.
The refusal tests also call the real authentication owner.
These CPU control tests make no native byte claim.
"""
from __future__ import annotations

import os
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from box_artifacts import FLUX_RENDER_ROOT

import pytest

CHECKOUT = Path(__file__).resolve().parents[1]
CALLER = CHECKOUT / "experiments" / "submit_gb_d1_producer.sh"
CHAIN = CHECKOUT / "experiments" / "ts91_chain.sh"
APPROVAL = "fleet-master fixture decision"
# Two routes by which a caller inherits nocasematch: (bash options, environment).
NOCASEMATCH = {None: ([], {}), "option": (["-O", "nocasematch"], {}), "environment": ([], {"BASHOPTS": "nocasematch"})}
IMAGE = "localhost/prismaquant/spark-vllm-nccl230@sha256:" + "ab" * 32


def _caller_env(tmp_path, **over):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("TESSERA_PRODUCER")
           and k not in ("INPUT_SCALES", "PART_BOUND_S", "ENCODE_BATCH",
                         "PROFILE", "PRODUCER_AUTHORITY",
                         "PART_IMAGE", "CENSUS_ROOT", "SUBMIT", "FLEET_MASTER_APPROVED",
                         "TESSERA_ENV_DUMP", "PRISMAQUANT_DEV_MODE")}
    authority = tmp_path / "producer_authority.py"
    authority.write_text("authority-placeholder\n")
    env["PRODUCER_AUTHORITY"] = str(authority)
    env["PART_IMAGE"] = IMAGE
    env["CENSUS_ROOT"] = str(tmp_path / "census")
    env["SUBMIT"] = "0"
    env["PRISMAQUANT_DEV_MODE"] = os.environ["PRISMAQUANT_DEV_MODE"]
    env.update({k: str(v) for k, v in over.items()})
    return env


@pytest.fixture(autouse=True, params=["1", "0"], ids=["dev", "certified"])
def caller_mode(request, monkeypatch):
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", request.param)


def _run_caller(tmp_path, env, caller=CALLER, route=None):
    options, inherited = NOCASEMATCH[route]
    return subprocess.run(
        ["bash", *options, str(caller)],
        env={**env, **inherited}, cwd=CHECKOUT, capture_output=True, text=True, timeout=300)


def test_caller_refuses_missing_producer_before_any_work(tmp_path):
    source = tmp_path / "qualified" / "src" / "tessera"
    source.mkdir(parents=True)
    done = _run_caller(tmp_path, _caller_env(
        tmp_path, TESSERA_PRODUCER_SOURCE=source))
    text = done.stdout + done.stderr
    assert done.returncode == 2, f"expected refusal, got rc={done.returncode}\n{text}"
    assert "TESSERA_PRODUCER_PYTHON" in text


def test_caller_refuses_missing_source_reference(tmp_path):
    done = _run_caller(tmp_path, _caller_env(
        tmp_path, TESSERA_PRODUCER_PYTHON=sys.executable))
    text = done.stdout + done.stderr
    assert done.returncode == 2, f"expected refusal, got rc={done.returncode}\n{text}"
    assert "TESSERA_PRODUCER_SOURCE" in text


def test_caller_refuses_relative_source_reference(tmp_path):
    done = _run_caller(tmp_path, _caller_env(
        tmp_path, TESSERA_PRODUCER_PYTHON=sys.executable,
        TESSERA_PRODUCER_SOURCE="src/tessera"))
    text = done.stdout + done.stderr
    assert done.returncode == 2, f"expected refusal, got rc={done.returncode}\n{text}"
    assert "TESSERA_PRODUCER_SOURCE" in text


def test_caller_refuses_nonexecutable_producer(tmp_path):
    absent = tmp_path / "absent" / "bin" / "python"
    source = tmp_path / "qualified" / "src" / "tessera"
    source.mkdir(parents=True)
    done = _run_caller(tmp_path, _caller_env(
        tmp_path, TESSERA_PRODUCER_PYTHON=absent,
        TESSERA_PRODUCER_SOURCE=source))
    text = done.stdout + done.stderr
    assert done.returncode == 2, f"expected refusal, got rc={done.returncode}\n{text}"
    assert "TESSERA_PRODUCER_PYTHON" in text
    assert str(absent) in text


def test_caller_authenticates_before_any_submission(tmp_path):
    """Authentication gates the submission path: an unqualified producer
    refuses before any action submits, even with submission enabled."""
    source = tmp_path / "qualified" / "src" / "tessera"
    source.mkdir(parents=True)
    done = _run_caller(tmp_path, _caller_env(
        tmp_path, TESSERA_PRODUCER_PYTHON=sys.executable,
        TESSERA_PRODUCER_SOURCE=source, SUBMIT=1))
    text = done.stdout + done.stderr
    assert done.returncode == 2, f"expected refusal, got rc={done.returncode}\n{text}"
    assert "failed producer authentication" in text
    assert "TESSERA_PRODUCER_PYTHON" in text


def test_caller_refuses_real_unqualified_interpreter(tmp_path):
    """The running test interpreter is not a qualified producer install.

    Through the caller, the actual authentication owner must refuse it --
    whichever check fires first (no installed distribution behind the
    import, unclean reference, ancestry) -- by selector variable name.
    """
    source = CHECKOUT / "src" / "tessera"
    done = _run_caller(tmp_path, _caller_env(
        tmp_path, TESSERA_PRODUCER_PYTHON=sys.executable,
        TESSERA_PRODUCER_SOURCE=source))
    text = done.stdout + done.stderr
    assert done.returncode == 2, f"expected refusal, got rc={done.returncode}\n{text}"
    assert "TESSERA_PRODUCER_PYTHON" in text or "TESSERA_PRODUCER_SOURCE" in text, text


def _selected_producer(tmp_path, **over):
    """Return a caller environment whose stub producer records each authentication."""
    capture = tmp_path / "events.jsonl"
    producer = tmp_path / "selected producer"
    source = tmp_path / "qualified source" / "src" / "tessera"
    source.mkdir(parents=True)
    producer.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys, types\n"
        "assert sys.argv[1] == '-c'\n"
        "def authenticate_producer_python():\n"
        "    with open(os.environ['CALLER_CAPTURE'], 'a') as stream:\n"
        "        stream.write(json.dumps({'event': 'authenticate', "
        "'python': os.environ['TESSERA_PRODUCER_PYTHON'], "
        "'source': os.environ['TESSERA_PRODUCER_SOURCE']}) + '\\n')\n"
        "    return {'package_sha256': 'ab' * 32}\n"
        "sys.modules['tessera'] = types.ModuleType('tessera')\n"
        "owner = types.ModuleType('tessera.export_serving')\n"
        "owner.authenticate_producer_python = authenticate_producer_python\n"
        "sys.modules[owner.__name__] = owner\n"
        "exec(sys.argv[2])\n"
    )
    producer.chmod(0o755)
    scales = tmp_path / "input scales.safetensors"
    scales.write_bytes(b"CPU control fixture")
    env = _caller_env(
        tmp_path, TESSERA_PRODUCER_PYTHON=producer, FLUX_OUT=str(FLUX_RENDER_ROOT / "producer-render-fixture"),
        TESSERA_PRODUCER_SOURCE=source, INPUT_SCALES=scales, CALLER_CAPTURE=capture, **over)
    return env, capture, producer, source


def _recording_launcher(tmp_path, script):
    """Copy one caller beside a launcher that records its argv and launches nothing."""
    stub = tmp_path / "stub-checkout"
    (stub / "experiments").mkdir(parents=True)
    (stub / "tools").mkdir()
    (stub / "experiments/runtime_image.sh").write_text("")
    (stub / "tools/_flux_gpu_jobspec.py").write_text(
        "import json, os, sys\n"
        "with open(os.environ['LAUNCHER_CALLS'], 'a') as stream:\n"
        "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n")
    shutil.copyfile(script, stub / "experiments" / script.name)
    return stub / "experiments" / script.name, tmp_path / "launcher-calls.jsonl"


def _launches(calls):
    """Return (payload, submits, approval reference or None) for each recorded launch."""
    result = []
    for argv in ([json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []):
        options = argv[:argv.index("--")]
        approval = options[options.index("--fleet-master-approved") + 1] if "--fleet-master-approved" in options else None
        result.append((argv[argv.index("--") + 1:], "--submit" in options, approval))
    return result


def _run_chain(tmp_path, caller=CHAIN, route=None, **over):
    options, inherited = NOCASEMATCH[route]
    env = {"PATH": os.environ["PATH"], "IMG": "inert-image", "RUNS": str(tmp_path / "runs"),
           "FLUX_OUT": str(FLUX_RENDER_ROOT / "chain-render-fixture"), **inherited,
           **{key: value for key, value in over.items() if value is not None}}
    return subprocess.run(["bash", *options, str(caller), "before"], env=env,
                          cwd=CHECKOUT, capture_output=True, text=True, timeout=120)


PRODUCER_COMMANDS = [
    ["bash", "experiments/t8_census/export_routed_part.sh", "GB", "3", "8"],
    ["bash", "experiments/t8_census/export_routed_part.sh", "GB", "4", "8"],
    ["bash", "experiments/t16_census/export_census_stub.sh", "D1"],
]


@pytest.mark.parametrize("mode,approved", [("render", False), ("1", False), ("render", True)])
def test_caller_preserves_selectors_in_all_submissions(tmp_path, mode, approved):
    """Drive the real caller into the real launcher. No case reaches submission."""
    env, capture, producer, source = _selected_producer(tmp_path, SUBMIT=mode)
    if approved:
        env["FLEET_MASTER_APPROVED"] = APPROVAL
    done = _run_caller(tmp_path, env)
    events = [json.loads(line) for line in capture.read_text().splitlines()]
    assert events == [{"event": "authenticate", "python": str(producer), "source": str(source)}]
    lines = [shlex.split(line) for line in done.stdout.splitlines() if line.startswith("flux submit ")]
    if not approved:
        # The first 45-minute request is above the launcher limit in render and in submission.
        assert done.returncode == 2, done.stdout + done.stderr
        assert "--fleet-master-approved" in done.stderr and "10 minutes" in done.stderr
        assert lines == []
        return
    assert done.returncode == 0, done.stdout + done.stderr
    assert [argv[argv.index("--") + 1:] for argv in lines] == PRODUCER_COMMANDS
    for argv in lines:
        assert "--env=-*" in argv and not any(token.startswith("--requires=") for token in argv)
        assert "--cwd" in argv and "--input=/dev/null" in argv
        assert any(token.startswith(f"--output={FLUX_RENDER_ROOT}/producer-render-fixture/") for token in argv)
        assert any(token.startswith(f"--error={FLUX_RENDER_ROOT}/producer-render-fixture/") for token in argv)
        assert any(part.startswith("--resources-shape=slot/[core=") and part.endswith(";gpu=1]") for part in argv)
        assert argv[argv.index("-t") + 1] == "45m"
        assert argv.count(f"--env=TESSERA_PRODUCER_PYTHON={producer}") == 1
        assert argv.count(f"--env=TESSERA_PRODUCER_SOURCE={source}") == 1


@pytest.mark.parametrize("mode", [None, "1", "render"])
@pytest.mark.parametrize("approval", ["", APPROVAL])
def test_caller_forwards_mode_and_approval_to_each_launch(tmp_path, mode, approval):
    """SUBMIT selects --submit and FLEET_MASTER_APPROVED travels unchanged; no approval is invented."""
    caller, calls = _recording_launcher(tmp_path, CALLER)
    env = _selected_producer(tmp_path, SUBMIT=mode, FLEET_MASTER_APPROVED=approval, LAUNCHER_CALLS=calls)[0]
    if mode is None:
        del env["SUBMIT"]
    done = _run_caller(tmp_path, env, caller)
    assert done.returncode == 0, done.stdout + done.stderr
    assert _launches(calls) == [(command, mode != "render", approval or None) for command in PRODUCER_COMMANDS]


@pytest.mark.parametrize("mode", ["dryrun", "yes", "", "true", "preview", "no", "RENDER", "1 "])
def test_caller_refuses_unnamed_submit_mode_before_any_work(tmp_path, mode):
    """A typo must not submit, even with an approval: no authentication and no launch."""
    caller, calls = _recording_launcher(tmp_path, CALLER)
    env, capture, _, _ = _selected_producer(tmp_path, SUBMIT=mode, FLEET_MASTER_APPROVED=APPROVAL,
                                            LAUNCHER_CALLS=calls)
    done = _run_caller(tmp_path, env, caller)
    assert done.returncode == 2, done.stdout + done.stderr
    assert f"SUBMIT={mode} must be 0, 1, or render" in done.stderr
    assert not capture.exists(), "authentication ran before the mode refusal"
    assert _launches(calls) == []


@pytest.mark.parametrize("route", ["option", "environment"])
@pytest.mark.parametrize("mode,submits", [("RENDER", None), ("Render", None), ("render", False), ("1", True)])
def test_caller_compares_the_mode_exactly_under_an_inherited_nocasematch(tmp_path, route, mode, submits):
    """`case` obeys nocasematch: SUBMIT=RENDER passed as render, and then it submitted."""
    options, inherited = NOCASEMATCH[route]
    probe = subprocess.run(["bash", *options, "-c", "case A in a) exit 7;; esac"],
                           env={"PATH": os.environ["PATH"], **inherited})
    assert probe.returncode == 7, "this route does not enable nocasematch"
    caller, calls = _recording_launcher(tmp_path, CALLER)
    env, capture, _, _ = _selected_producer(tmp_path, SUBMIT=mode, FLEET_MASTER_APPROVED=APPROVAL,
                                            LAUNCHER_CALLS=calls)
    done = _run_caller(tmp_path, env, caller, route)
    if submits is not None:
        assert done.returncode == 0, done.stdout + done.stderr
        assert _launches(calls) == [(command, submits, APPROVAL) for command in PRODUCER_COMMANDS]
        return
    assert done.returncode == 2, done.stdout + done.stderr
    assert f"SUBMIT={mode} must be 0, 1, or render" in done.stderr
    assert not capture.exists(), "authentication ran before the mode refusal"
    assert _launches(calls) == []


def test_ts91_chain_renders_a_stock_shape_flux_gpu_line_and_runs_nothing(tmp_path):
    """The chain's former pbrun --gpu exec is a rendered, never-run flux submit line."""
    done = _run_chain(tmp_path, FLUX_SUBMIT="0", FLEET_MASTER_APPROVED=APPROVAL)
    assert done.returncode == 0, done.stdout + done.stderr
    (line,) = [x for x in done.stdout.splitlines() if x.startswith("flux submit ")]
    argv = shlex.split(line)
    assert "--resources-shape=slot/[core=4;memory=32;gpu=1]" in argv
    assert "--env=-*" in argv and not any(token.startswith("--requires=") for token in argv)
    assert "--input=/dev/null" in argv and "--cwd" in argv
    assert f"--output={FLUX_RENDER_ROOT}/chain-render-fixture/stdout" in argv
    assert f"--error={FLUX_RENDER_ROOT}/chain-render-fixture/stderr" in argv
    assert "RENDERED, NOT SUBMITTED" in done.stderr
    assert "--job-name=chain-render-fixture" in argv
    assert "--env=OMP_NUM_THREADS=1" in argv
    assert argv[argv.index("-t") + 1] == "60m"
    command = argv[argv.index("--") + 1:]
    assert command[0] == "bash" and command[1].endswith("experiments/ts91_chain_body.sh")
    assert command[-1] == "inert-image"
    assert not (tmp_path / "runs").exists(), "rendering must not create run directories"


@pytest.mark.parametrize("mode", [None, "1", "0"])
def test_ts91_refuses_unapproved_hour_in_render_and_submission(tmp_path, mode):
    """The real launcher refuses the 60-minute request in each named mode, the default included."""
    done = _run_chain(tmp_path, FLUX_SUBMIT=mode)
    assert done.returncode == 2, done.stdout + done.stderr
    assert "--fleet-master-approved" in done.stderr and "10 minutes" in done.stderr
    assert "flux submit " not in done.stdout


@pytest.mark.parametrize("mode", [None, "1", "0"])
@pytest.mark.parametrize("approval", ["", APPROVAL])
def test_ts91_forwards_mode_and_approval_to_the_launch(tmp_path, mode, approval):
    caller, calls = _recording_launcher(tmp_path, CHAIN)
    done = _run_chain(tmp_path, caller, FLUX_SUBMIT=mode, FLEET_MASTER_APPROVED=approval, LAUNCHER_CALLS=str(calls))
    assert done.returncode == 0, done.stdout + done.stderr
    ((command, submits, forwarded),) = _launches(calls)
    assert command[:2] == ["bash", str(caller.parent / "ts91_chain_body.sh")] and command[-1] == "inert-image"
    assert (submits, forwarded) == (mode != "0", approval or None)


@pytest.mark.parametrize("route", [None, "option", "environment"])
@pytest.mark.parametrize("mode", ["render", "dryrun", "2", "", "yes", "0 "])
def test_ts91_refuses_unnamed_submit_mode_before_the_launcher(tmp_path, mode, route):
    """A typo must not submit, even with an approval or an inherited nocasematch: the launcher never starts."""
    caller, calls = _recording_launcher(tmp_path, CHAIN)
    done = _run_chain(tmp_path, caller, route, FLUX_SUBMIT=mode, FLEET_MASTER_APPROVED=APPROVAL,
                      LAUNCHER_CALLS=str(calls))
    assert done.returncode == 2, done.stdout + done.stderr
    assert f"FLUX_SUBMIT={mode} must be 0 or 1" in done.stderr
    assert _launches(calls) == []
