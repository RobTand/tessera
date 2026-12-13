"""The Qwen4 TP1 arm driver leaves evidence that the real receipt producer accepts (tessera#702).

The driver, its Envelope, ``receipt.py`` and the ``graph_receipt`` rules are real. The serve,
the readiness check and the equality probe are controlled programs under ``tmp_path``: they
drive process state, and they record the argv and environment that the driver gave them.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import pytest

from tessera import graph_receipt as gr
from tessera.serving.source_identity import serving_source_sha256

from graph_receipt_population_support import IMAGE, PRODUCER, _dispatch, _pass, _write
from managed_window_support import alive

ROOT = Path(__file__).resolve().parents[1]
HOOKS = ROOT / "experiments/glm53_508_graph_qual/digest/usercustomize.py"
spec = importlib.util.spec_from_file_location("qwen4_arm_driver", ROOT / "experiments/graph_attest_702/qwen4_arm_driver.py")
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)

INTERFACE = "fixture-vllm-commit"
MODE = {"mode": "NONE", "cudagraph_mode": "FULL_DECODE_ONLY"}
CC = {**MODE, "cudagraph_capture_sizes": list(range(1, 9))}
ARMS = ("rE1", "rE2", "rG1")

# The serve: a live snapshot at start, the final snapshot only in its SIGTERM handler.
SERVER = r'''
import json, os, pathlib, signal, subprocess, sys
argv, env = sys.argv, os.environ
state, mode, prefix = pathlib.Path(env["FAKE_STATE"]), env.get("FAKE_MODE", ""), env["GA_DISPATCH_LOG"]
value = lambda flag: argv[argv.index(flag) + 1]
print("Initializing a V1 LLM engine (v0.fixture) with config: enforce_eager=%s" % ("--enforce-eager" in argv), flush=True)
marker = state / ("serve.%s.json" % value("--port"))
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"]) if mode == "leak" else None

def snapshot(final, rank=None):
    record = {"pid": os.getpid(), "rank": 0 if final else rank, "final": final,
              "attempt": env.get("GA_DISPATCH_ATTEMPT"), "owner_evidence": json.loads(env["FAKE_OWNERS"])}
    path = "%s.%d.json" % (prefix, os.getpid())
    with open(path + ".tmp", "w") as stream:
        json.dump(record, stream)
    os.replace(path + ".tmp", path)

def stop(*_):
    marker.unlink(missing_ok=True)
    if mode == "provisional":
        snapshot(False, rank=0)  # names its rank, but the worker never finished its shutdown
    elif mode != "nofinal":
        snapshot(True)
    if mode == "reraise":  # as uvicorn: shut down, then die by the captured signal
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)
    sys.exit(int(mode[5:]) if mode.startswith("exit:") else 0)

signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGUSR1, lambda *_: os._exit(5))  # a crash: the ready marker stays
snapshot(False)
record = dict(pid=os.getpid(), argv=argv, child=child and child.pid, served=value("--served-model-name"),
              knobs=sorted(k for k in env if k.startswith(("T508_", "T695_"))),
              max_model_len=int(value("--max-model-len")),
              env={k: env.get(k) for k in ("GA_DISPATCH_ATTEMPT", "VLLM_SERVER_DEV_MODE",
                                           "VLLM_USE_BREAKABLE_CUDAGRAPH", "PYTHONPATH")})
arm = pathlib.Path(prefix).name.removesuffix(".dispatch")
(state / ("launch.%s.json" % arm)).write_text(json.dumps(record))
if mode == "dies":
    sys.exit(3)
marker.with_suffix(".tmp").write_text(json.dumps(record))
os.replace(marker.with_suffix(".tmp"), marker)  # a ready check never sees a partial record
while True:
    signal.pause()
'''

# The probe: it needs a ready serve, and it copies one pass of the protocol under its pass name.
PROBE = r'''
import hashlib, json, os, pathlib, signal, sys, time
port, out, name = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
state = pathlib.Path(os.environ["FAKE_STATE"])
(state / ("probe.%s.json" % name)).write_text(json.dumps(
    {k: os.environ.get(k) for k in ("T508_HOST", "NO_PROXY", "no_proxy")}))
serve = json.loads((state / ("serve.%s.json" % port)).read_text())
assert os.environ["T508_MODEL"] == serve["served"]
kind = "long" if os.environ["T702_LONG"] == "1" else "short"
assert kind == "short" or int(os.environ["T702_MAX_MODEL_LEN"]) == serve["max_model_len"]
if os.environ.get("FAKE_MODE") == "probe-fails":
    sys.exit(7)
if os.environ.get("FAKE_MUTATE_AT") == name:  # the same threshold, other bytes
    (pathlib.Path(serve["argv"][2]) / "config.json").write_text(
        json.dumps({"text_config": {"indexer_budget": 2048}, "edited_after_launch": True}))
if os.environ.get("FAKE_KILL_AT") == name:
    os.kill(serve["pid"], signal.SIGUSR1)
    for _ in range(6000):  # a failure bound: the serve is dead when its stat is gone or a zombie
        try:
            if pathlib.Path("/proc/%d/stat" % serve["pid"]).read_text().split()[2] == "Z":
                break
        except FileNotFoundError:
            break
        time.sleep(.01)
    else:
        sys.exit("the serve did not die")
summary = json.loads((state / kind / "T.eq.summary.json").read_text())
diverge = os.environ.get("FAKE_DIVERGE_AT") == name
for case in summary:
    if case == "_admission":
        continue
    raw = json.loads((state / kind / ("T.eq.%s.json" % case)).read_text())
    if diverge:  # one generated token that no eager pass produced, with its true digest
        choice, diverge = raw["choices"][0], False
        choice["token_ids"][0] += 1
        digest = hashlib.sha256(json.dumps(choice["token_ids"]).encode())
        digest.update(json.dumps(choice["logprobs"]["top_logprobs"], sort_keys=True).encode())
        summary[case]["digests"][0] = digest.hexdigest()
    (out / ("%s.eq.%s.json" % (name, case))).write_text(json.dumps(raw))
(out / ("%s.eq.summary.json" % name)).write_text(json.dumps(summary))
'''


def _rig(root, monkeypatch):
    """Controlled programs and a Qwen4-shaped model; the driver's own inputs stay real."""
    state, model, tools = root / "state", root / "model", root / "tools"
    for directory in (state / "short", state / "long", model, tools / "bin"):
        directory.mkdir(parents=True)
    _write(model / "config.json", {"text_config": {"indexer_budget": 2048}})
    _pass(state / "short", "T")
    choice = {"index": 0, "prompt_token_ids": list(range(2100)), "token_ids": [42] * 32,
              "logprobs": {"token_logprobs": [-0.5] * 32, "top_logprobs": [{"0": -0.0}] * 32}}
    _write(state / "long" / "T.eq.long_b1_len2100.json", {"choices": [choice]})
    _write(state / "long" / "T.eq.summary.json", {"_admission": "paused", "long_b1_len2100": {"batch": 1}})
    (tools / "server.py").write_text(SERVER)
    (tools / "probe.py").write_text(PROBE)
    vllm = tools / "bin" / "vllm"
    vllm.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(tools / "server.py"))} "$@"\n')
    vllm.chmod(0o755)
    monkeypatch.setenv("FAKE_STATE", str(state))
    monkeypatch.setenv("FAKE_OWNERS", json.dumps(_dispatch()["owner_evidence"]))
    monkeypatch.setenv("TESSERA_SERVE_MODE", "resident")
    monkeypatch.delenv("FAKE_MODE", raising=False)
    ready = [sys.executable, "-c", "import os, pathlib, sys; pathlib.Path(sys.argv[2]).write_text("
             "os.environ.get('NO_PROXY', '')); sys.exit(not os.path.exists(sys.argv[1]))",
             str(state / "serve.8141.json"), str(state / "ready.no_proxy")]
    options = {"--eager": "rE1,rE2", "--graph": "rG1", "--image": IMAGE, "--image-id": "sha256:" + "d" * 64,
               "--interface": INTERFACE, "--model": str(model), "--equal-script": str(tools / "probe.py"),
               "--max-model-len": "8448", "--max-num-seqs": "8", "--compilation-config": json.dumps(CC),
               "--flux-job-id": "fixture-job", "--window-seconds": "900", "--vllm": str(vllm),
               "--ready-command": shlex.join(ready)}
    return SimpleNamespace(root=root, state=state, model=model, receipts=root / "receipts",
                           probe=tools / "probe.py", options=options)


def _argv(rig, *extra, **changes):
    """The valid command line with named options replaced; ``None`` removes one."""
    options = {**rig.options, **{"--" + key.replace("_", "-"): value for key, value in changes.items()}}
    return [str(rig.receipts), *(word for flag, value in options.items() if value is not None
                                 for word in (flag, value)), *extra]


def _launch(rig, arm):
    return json.loads((rig.state / f"launch.{arm}.json").read_text())


def _engine_args(rig, arm):
    lines = (rig.receipts / arm / f"engine-args-{arm}.txt").read_text().splitlines()
    return dict(line.split("=", 1) for line in lines)


def graph_threshold(rig):
    """The threshold of the model config on disk: a mutation test keeps it readable."""
    return json.loads((rig.model / "config.json").read_text())["text_config"]["indexer_budget"]


def _nothing_started(rig, arms=ARMS):
    return not any((rig.receipts / arm).exists() or (rig.state / f"launch.{arm}.json").exists() for arm in arms)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return _rig(tmp_path, monkeypatch)


@pytest.fixture(scope="module")
def completed(tmp_path_factory):
    """One whole invocation: two eager arms, one graph arm and the receipt build."""
    with pytest.MonkeyPatch.context() as patch:
        rig = _rig(tmp_path_factory.mktemp("qwen4-arms"), patch)
        # Inherited settings that name another server (TEST-NET-1, RFC 5737).
        patch.setenv("T508_HOST", "192.0.2.1")
        patch.setenv("http_proxy", "http://192.0.2.1:9")
        # Observer knobs: the first changes the MoE arithmetic, the second adds kernels to each step.
        patch.setenv("T508_MOE_DETERMINISTIC", "1")
        patch.setenv("T695_DRAFT_LOG", str(rig.state / "draft"))
        rig.out = rig.root / "receipt.json"
        rig.out.write_text("an earlier receipt")
        rig.returncode = driver.main(_argv(rig, build_receipt=str(rig.out), commit="f" * 40))
    return rig


def test_the_arms_build_a_receipt_that_attests_the_launched_serve(completed):
    assert completed.returncode == 0
    assert not completed.out.with_name(f"receipt.json.{os.getpid()}.tmp").exists()
    receipt = json.loads(completed.out.read_text())
    assert receipt["verdict"] == "equal"
    assert gr.equality_refusal(receipt) is None
    serve = {"image": IMAGE, "model_config_sha256": hashlib.sha256((completed.model / "config.json").read_bytes()).hexdigest(),
             "tessera_src_sha256": serving_source_sha256(), "compilation_config": CC, "speculative_tokens": 0,
             "max_model_len": 8448, "max_num_seqs": 8, "tensor_parallel_size": 1, "fabric": "none"}
    assert gr.verify(receipt, serve) is None
    assert gr.verify(receipt, {**serve, "max_model_len": 4096}) is not None
    assert receipt["model"]["indexer_budget"] == 2048
    assert receipt["runtime"] == {"image": IMAGE, "fabric": "none", "vllm": "0.fixture", "interface": INTERFACE}
    assert receipt["tessera"]["commit"] == "f" * 40
    assert {arm["name"]: (arm["execution"], arm["flux_job_id"], arm["enforce_eager"])
            for arm in [*receipt["eager_pool"], *receipt["arms"]]} == {
        "rE1": ("eager", "fixture-job", True), "rE2": ("eager", "fixture-job", True),
        "rG1": ("graph", "fixture-job", False)}
    # The long-context screen ran as its own pass on every arm.
    screen = receipt["screens"]["long_context"]
    assert screen["arms"] == {"rG1": [{"name": "rG1-long", "members": 1, "choices": 1}]}
    assert not any("GLM" in text for text in receipt["not_measured"])


def test_the_recorded_launch_is_the_launch_that_ran(completed):
    manifest = json.loads((completed.receipts / "manifest.json").read_text())
    assert set(manifest) == set(ARMS)
    assert len({entry["dispatch_attempt"] for entry in manifest.values()}) == len(ARMS)
    for arm in ARMS:
        launch, args = _launch(completed, arm), _engine_args(completed, arm)
        assert launch["argv"][1:] == shlex.split(args["serve_args"])[1:]
        assert Path(shlex.split(args["serve_args"])[0]).name == "vllm"
        attempt = manifest[arm]["dispatch_attempt"]
        assert gr.valid_dispatch_attempt(attempt)
        assert launch["env"]["GA_DISPATCH_ATTEMPT"] == args["dispatch_attempt"] == attempt
        assert manifest[arm]["flux_job_id"] == args["flux_job_id"] == "fixture-job"
        assert launch["env"]["VLLM_SERVER_DEV_MODE"] == "1"
        assert launch["env"]["VLLM_USE_BREAKABLE_CUDAGRAPH"] == "0"
        assert launch["env"]["PYTHONPATH"].split(os.pathsep)[:2] == [str(HOOKS.parent), str(ROOT / "src")]
        assert args["hooks_sha256"] == hashlib.sha256(HOOKS.read_bytes()).hexdigest()
        assert args["equal_script_sha256"] == hashlib.sha256(completed.probe.read_bytes()).hexdigest()
        assert args["src_sha256"] == serving_source_sha256()
        assert (args["image"], args["image_id"], args["fabric_observed"]) == (IMAGE, "sha256:" + "d" * 64, "none")
        assert json.loads(args["tessera_env"])["TESSERA_SERVE_MODE"] == "resident"
        snapshot = json.loads((completed.receipts / arm / f"{arm}.dispatch.{launch['pid']}.json").read_text())
        assert (snapshot["final"], snapshot["attempt"]) == (True, attempt)
        assert not alive(launch["pid"])
    graph, eager = _launch(completed, "rG1")["argv"], _launch(completed, "rE1")["argv"]
    assert graph[-3:] == ["--no-enforce-eager", "--compilation-config", gr.canonical(CC)]
    assert eager[-1] == "--enforce-eager" and "--compilation-config" not in eager
    assert graph[:-3] == eager[:-1]


def test_the_probes_and_the_readiness_check_reach_only_the_local_serve(completed):
    # The fixture's environment names another host and a proxy.
    for arm in ARMS:
        for name in (arm, f"{arm}-r2", f"{arm}-long"):
            probe = json.loads((completed.state / f"probe.{name}.json").read_text())
            assert probe == {"T508_HOST": "127.0.0.1", "NO_PROXY": "*", "no_proxy": "*"}
    assert (completed.state / "ready.no_proxy").read_text() == "*"


def test_the_serve_inherits_no_observer_knob(completed):
    # The fixture's environment sets T508_HOST, T508_MOE_DETERMINISTIC and T695_DRAFT_LOG.
    assert [_launch(completed, arm)["knobs"] for arm in ARMS] == [[], [], []]


def _without_indexer_budget(rig):
    _write(rig.model / "config.json", {"text_config": {}})


def _glm_threshold(rig):
    _write(rig.model / "config.json", {"index_topk": 2048})


def _stale_arm_directory(rig):
    (rig.receipts / "rE2").mkdir(parents=True)
    (rig.receipts / "rE2" / "rE2.eq.summary.json").write_text("{}")


def _stale_manifest_entry(rig):
    rig.receipts.mkdir()
    _write(rig.receipts / "manifest.json", {"rE2": {"flux_job_id": "earlier", "dispatch_attempt": "a" * 32}})


def _receipt_over_the_manifest(rig):
    return {"build_receipt": str(rig.receipts / "manifest.json")}


def _receipt_in_an_arm_directory(rig):
    return {"build_receipt": str(rig.receipts / "rG1" / "rG1.eq.summary.json")}


def _receipt_in_another_runs_arm_directory(rig):
    (rig.receipts / "earlier").mkdir(parents=True)
    return {"build_receipt": str(rig.receipts / "earlier" / "engine-args-earlier.txt")}


def _receipt_through_a_link_to_the_manifest(rig):
    (rig.root / "alias.json").symlink_to(rig.receipts / "manifest.json")
    return {"build_receipt": str(rig.root / "alias.json")}


def _receipt_through_a_linked_directory(rig):
    rig.receipts.mkdir()
    (rig.root / "alias").symlink_to(rig.receipts, target_is_directory=True)
    return {"build_receipt": str(rig.root / "alias" / "receipt.json")}


def _receipt_is_the_receipts_directory(rig):
    rig.receipts.mkdir()
    return {"build_receipt": str(rig.receipts)}


def _receipt_in_a_missing_directory(rig):
    return {"build_receipt": str(rig.root / "missing" / "receipt.json")}


@pytest.mark.parametrize("damage, changes, extra, refusal", [
    (None, {"interface": None}, (), "--interface"),
    (None, {"interface": ""}, (), "--interface"),
    (None, {"interface": "   "}, (), "--interface"),
    (None, {"flux_job_id": ""}, (), "--flux-job-id"),
    (None, {"flux_job_id": " \t"}, (), "--flux-job-id"),
    (None, {"image": " "}, (), "--image"),
    (None, {"image": "example.invalid/fixture/vllm:latest"}, (), "no resolved or declared repository@sha256 reference"),
    (None, {"image": None}, (), "--image"),
    (None, {"image_id": "latest"}, (), "--image-id"),
    (None, {"tensor_parallel_size": "2"}, (), "--tensor-parallel-size"),
    (None, {"equal_script": "/nonexistent/equal-508.py"}, (), "--equal-script"),
    (None, {"max_model_len": "0"}, (), "--max-model-len"),
    (None, {"max_num_seqs": None}, (), "--max-num-seqs"),
    (None, {"window_seconds": "-5"}, (), "--window-seconds"),
    (None, {"vllm": "/usr/bin/python3"}, (), "vllm serve"),
    (None, {"speculative_config": '{"num_speculative_tokens": -1}'}, (), "num_speculative_tokens"),
    (None, {"kernel_config": "[]"}, (), "--kernel-config"),
    (None, {"eager": "rE1,rG1"}, (), "--eager/--graph"),
    (None, {"eager": "rE1,../rE2"}, (), "--eager/--graph"),
    (None, {"eager": "", "graph": ""}, (), "--eager/--graph"),
    (None, {"compilation_config": None}, (), "--compilation-config"),
    (None, {"compilation_config": json.dumps({**CC, "mode": "VLLM_COMPILE"})}, (), "--compilation-config"),
    (None, {"compilation_config": json.dumps({**CC, "cudagraph_mode": "PIECEWISE"})}, (), "--compilation-config"),
    (None, {"compilation_config": json.dumps({k: v for k, v in CC.items() if k != "cudagraph_mode"})}, (),
     "--compilation-config"),
    (None, {"compilation_config": json.dumps({**CC, "cudagraph_capture_sizes": [2, 1]})}, (), "--compilation-config"),
    (None, {"compilation_config": json.dumps({**CC, "cudagraph_capture_sizes": [1, True]})}, (), "--compilation-config"),
    (None, {"compilation_config": json.dumps({**CC, "use_inductor": False})}, (), "--compilation-config"),
    (None, {"compilation_config": json.dumps({**CC, "decode_cudagraph_capture_request_sizes": [1, 2]})}, (),
     "--compilation-config"),
    (None, {"graph": ""}, (), "--compilation-config"),
    (None, {}, ("--", "--max_model_len=4096"), "serve flags"),
    (None, {}, ("--", "--port=9000"), "serve flags"),
    (None, {}, ("--", "--config", "serve.yaml"), "unverified launch option"),
    (None, {}, ("--", "--hf-config-path", "/other"), "unverified launch option --hf-config-path"),
    (None, {}, ("--", '--hf_overrides={"indexer_budget": 4096}'), "unverified launch option --hf_overrides"),
    (None, {}, ("--", "--cudagraph_capture_sizes=1"), "unverified launch option --cudagraph_capture_sizes"),
    (None, {}, ("--", "--max-cudagraph-capture-size", "4"), "unverified launch option"),
    (None, {}, ("--", "--decode-cudagraph-capture-request-sizes.0=1"), "unverified launch option"),
    (None, {}, ("--", "--capture-sizes", "1"), "unverified launch option --capture-sizes"),
    (None, {}, ("--", "-O3"), "unverified launch option -O3"),
    (None, {}, ("--", "--optimization_level=0"), "unverified launch option --optimization_level"),
    (_without_indexer_budget, {}, (), "--model"),
    (_glm_threshold, {}, (), "indexer_budget"),
    (_stale_arm_directory, {}, (), "rE2"),
    (_stale_manifest_entry, {}, (), "rE2"),
    (_receipt_over_the_manifest, {}, (), "--build-receipt"),
    (_receipt_in_an_arm_directory, {}, (), "--build-receipt"),
    (_receipt_in_another_runs_arm_directory, {}, (), "--build-receipt"),
    (_receipt_through_a_link_to_the_manifest, {}, (), "--build-receipt"),
    (_receipt_through_a_linked_directory, {}, (), "--build-receipt"),
    (_receipt_is_the_receipts_directory, {}, (), "--build-receipt"),
    (_receipt_in_a_missing_directory, {}, (), "--build-receipt"),
])
def test_a_plan_the_receipt_cannot_scope_is_refused_before_any_launch(rig, damage, changes, extra, refusal):
    if damage:
        changes = {**changes, **(damage(rig) or {})}
    with pytest.raises((SystemExit, driver.managed_window.Refused)) as refused:
        driver.main(_argv(rig, *extra, **changes))
    assert refusal in str(refused.value)
    assert not any((rig.state / f"launch.{arm}.json").exists() for arm in ARMS)
    assert _nothing_started(rig, ["rE1", "rG1"])


@pytest.mark.parametrize("compilation", [
    CC, MODE, {**MODE, "decode_cudagraph_capture_request_sizes": list(range(1, 9))}])
def test_the_valid_plan_starts_nothing_by_itself(rig, compilation):
    # The positive control of the refusals above: the same command line plans all three arms.
    planned = driver.plan(driver.arguments(_argv(rig, compilation_config=json.dumps(compilation))))
    assert [(arm, eager) for arm, eager, _, _ in planned] == [("rE1", True), ("rE2", True), ("rG1", False)]
    assert planned[0][2][:3] == [rig.options["--vllm"], "serve", str(rig.model)]
    assert json.loads(planned[2][2][-1]) == compilation and planned[2][2][-2] == "--compilation-config"
    assert _nothing_started(rig)


ONE_ARM = {"rE1": dict(eager="rE1", graph="", compilation_config=None), "rG1": dict(eager="")}


@pytest.mark.parametrize("arm", ["rE1", "rG1"])
@pytest.mark.parametrize("mode, refusal", [
    # The live snapshot names no rank: the producer's own reader refuses it.
    ("nofinal", r"{arm}\.dispatch\.[0-9]+\.json: dispatch rank None"),
    ("provisional", "{arm}: a dispatch snapshot is not final"),
])
def test_an_arm_without_its_final_snapshot_is_refused_by_name(rig, monkeypatch, arm, mode, refusal):
    monkeypatch.setenv("FAKE_MODE", mode)
    with pytest.raises(SystemExit, match=refusal.format(arm=arm)):
        driver.main(_argv(rig, **ONE_ARM[arm]))
    launch = _launch(rig, arm)
    snapshot = json.loads((rig.receipts / arm / f"{arm}.dispatch.{launch['pid']}.json").read_text())
    assert snapshot["final"] is False and not alive(launch["pid"])


def test_a_refused_arm_is_not_added_to_the_manifest(rig, monkeypatch, tmp_path):
    assert driver.main(_argv(rig, eager="rE1")) == 0
    monkeypatch.setenv("FAKE_MODE", "provisional")
    with pytest.raises(SystemExit, match="rE2: a dispatch snapshot is not final"):
        driver.main(_argv(rig, eager="rE2", graph="", compilation_config=None))
    assert set(json.loads((rig.receipts / "manifest.json").read_text())) == {"rE1", "rG1"}
    # A later receipt.py run over the same directory cannot read the refused arm as evidence.
    refused = _producer(rig, tmp_path / "receipt.json")
    assert refused.returncode != 0 and not (tmp_path / "receipt.json").exists()
    assert "rE2: the manifest names no flux_job_id for this arm" in refused.stderr


@pytest.mark.parametrize("killed_at", ["rE1", "rE1-long"])
def test_a_serve_that_dies_under_its_probes_is_refused(rig, monkeypatch, killed_at):
    # The dead serve leaves its ready marker, so each probe of the fixture still passes.
    monkeypatch.setenv("FAKE_KILL_AT", killed_at)
    with pytest.raises(SystemExit, match=r"rE1: the serve exited \(5\) before the driver stopped it"):
        driver.main(_argv(rig, eager="rE1,rE2", graph="", compilation_config=None))
    assert _nothing_started(rig, ["rE2"])


@pytest.mark.parametrize("mode, clean", [("exit:143", True), ("reraise", True), ("exit:9", False)])
def test_only_a_clean_stop_status_is_accepted(rig, monkeypatch, mode, clean):
    monkeypatch.setenv("FAKE_MODE", mode)
    if clean:
        assert driver.main(_argv(rig, **ONE_ARM["rE1"])) == 0
    else:
        with pytest.raises(SystemExit, match=rf"rE1: the serve exited \({mode[5:]}\) after SIGTERM"):
            driver.main(_argv(rig, **ONE_ARM["rE1"]))
    # The final snapshot is on disk in each case: the status alone decides.
    launch = _launch(rig, "rE1")
    assert json.loads((rig.receipts / "rE1" / f"rE1.dispatch.{launch['pid']}.json").read_text())["final"] is True


def test_a_graph_arm_with_a_captured_graph_it_never_replayed_is_refused_by_name(rig, monkeypatch):
    owners = _dispatch()["owner_evidence"]
    next(iter(owners.values()))["replays"].clear()
    monkeypatch.setenv("FAKE_OWNERS", json.dumps(owners))
    with pytest.raises(SystemExit, match="rG1: the final dispatch snapshot does not show a replay"):
        driver.main(_argv(rig, eager=""))
    assert not alive(_launch(rig, "rG1")["pid"])


def test_a_serve_that_exits_before_readiness_is_refused_by_name(rig, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "dies")
    with pytest.raises(SystemExit, match=r"rE1: the serve exited \(3\) before the driver stopped it"):
        driver.main(_argv(rig, **ONE_ARM["rE1"]))
    assert not (rig.receipts / "rE1" / "rE1.eq.summary.json").exists()


def test_a_failed_probe_stops_the_serve_and_starts_no_later_arm(rig, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "probe-fails")
    with pytest.raises(driver.managed_window.Refused, match=r"command failed \(7\)"):
        driver.main(_argv(rig))
    assert not alive(_launch(rig, "rE1")["pid"])
    assert _nothing_started(rig, ["rE2", "rG1"])
    assert not (rig.receipts / "manifest.json").exists()


def test_the_envelope_stops_a_descendant_that_the_serve_left(rig, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "leak")
    assert driver.main(_argv(rig, eager="rE1", graph="", compilation_config=None)) == 0
    launch = _launch(rig, "rE1")
    assert type(launch["child"]) is int and not alive(launch["child"]) and not alive(launch["pid"])


def test_a_model_config_that_changes_between_arms_stops_the_next_launch(rig, monkeypatch):
    monkeypatch.setenv("FAKE_MUTATE_AT", "rE1")
    with pytest.raises(SystemExit, match="rE2: .*config.json changed after the plan"):
        driver.main(_argv(rig))
    assert graph_threshold(rig) == 2048 and _nothing_started(rig, ["rE2", "rG1"])


def test_a_model_config_that_changes_after_the_last_launch_is_not_attested(rig, monkeypatch, capfd):
    out = rig.root / "receipt.json"
    out.write_text("an earlier receipt")
    monkeypatch.setenv("FAKE_MUTATE_AT", "rG1-long")
    # Every probe passed and the bytes still name the threshold; the launch records name other bytes.
    assert driver.main(_argv(rig, eager="rE1", build_receipt=str(out))) == 1
    assert "is not the config.json that the arm launched with" in capfd.readouterr().err
    assert graph_threshold(rig) == 2048 and (rig.receipts / "rG1" / "rG1-long.eq.summary.json").exists()
    assert out.read_text() == "an earlier receipt"
    assert not out.with_name(f"receipt.json.{os.getpid()}.tmp").exists()


def test_a_receipt_for_another_scope_than_the_planned_one_is_not_published(rig):
    a = driver.arguments(_argv(rig, eager="rE1"))
    planned = driver.plan(a)
    envelope = driver.managed_window.Envelope(time.time() + a.window_seconds)
    for arm, eager, argv, record in planned:
        driver.run_arm(a, envelope, arm, eager, argv, record)
    a.build_receipt = rig.root / "control.json"
    assert driver.build_receipt(a, planned) == 0 and gr.equality_refusal(json.loads(a.build_receipt.read_text())) is None
    # The same equal receipt, but the caller now names a scope that no arm measured.
    a.build_receipt, a.max_model_len = rig.root / "receipt.json", 4096
    with pytest.raises(SystemExit, match=r"not published: .*max_model_len"):
        driver.build_receipt(a, planned)
    assert not a.build_receipt.exists()
    assert not a.build_receipt.with_name(f"receipt.json.{os.getpid()}.tmp").exists()


def test_a_receipt_that_is_not_equal_does_not_replace_the_destination(rig, monkeypatch):
    out = rig.root / "receipt.json"
    out.write_text("an earlier receipt")
    monkeypatch.setenv("FAKE_DIVERGE_AT", "rG1-r2")
    assert driver.main(_argv(rig, eager="rE1", build_receipt=str(out))) == 1  # the producer's not_equal status
    assert set(json.loads((rig.receipts / "manifest.json").read_text())) == {"rE1", "rG1"}
    assert out.read_text() == "an earlier receipt"
    assert not out.with_name(f"receipt.json.{os.getpid()}.tmp").exists()


def test_a_receipt_through_a_linked_manifest_entry_is_refused_before_any_launch(rig):
    rig.receipts.mkdir()
    (rig.root / "outside").mkdir()
    target, link = rig.root / "outside" / "target.json", rig.receipts / "manifest.json"
    target.write_text("{}")
    link.symlink_to(target)
    with pytest.raises(SystemExit, match="--build-receipt"):
        driver.main(_argv(rig, build_receipt=str(link)))
    assert link.is_symlink() and link.readlink() == target and target.read_text() == "{}"
    assert _nothing_started(rig)


def test_no_serve_starts_without_work_time_in_the_window(rig):
    # The cleanup reserve of the Envelope is longer than this window.
    with pytest.raises(TimeoutError, match="cleanup reserve"):
        driver.main(_argv(rig, window_seconds="1"))
    assert _nothing_started(rig)


def test_the_manifest_keeps_an_entry_written_before_the_lock_was_granted(rig, monkeypatch):
    rig.receipts.mkdir()
    path = rig.receipts / "manifest.json"
    first = {"flux_job_id": "other-job", "dispatch_attempt": "a" * 32}

    grants = []

    def granted(stream, operation):
        # Another writer held the lock and finished: its entry is on disk when the lock arrives.
        assert operation == driver.fcntl.LOCK_EX and Path(stream.name).parent == rig.receipts
        if not grants:
            _write(path, {"rE0": first})
        grants.append(operation)

    monkeypatch.setattr(driver.fcntl, "flock", granted)
    second = {"flux_job_id": "fixture-job", "dispatch_attempt": "b" * 32}
    driver.record_launch(rig.receipts, "rE1", second)
    assert json.loads(path.read_text()) == {"rE0": first, "rE1": second}
    with pytest.raises(SystemExit, match="rE1"):
        driver.record_launch(rig.receipts, "rE1", second)
    assert len(grants) == 2 and json.loads(path.read_text()) == {"rE0": first, "rE1": second}
    assert not path.with_name(f"manifest.json.{os.getpid()}.tmp").exists()


def _producer(rig, out, interface=INTERFACE):
    """The real receipt.py on the completed arms, as a consumer of the driver's evidence runs it."""
    with tempfile.TemporaryDirectory(prefix="producer-", dir=rig.root) as scratch:
        return subprocess.run(
            [sys.executable, str(PRODUCER), str(rig.receipts), str(rig.receipts / "manifest.json"), str(out),
             "--eager", "rE1,rE2", "--graph", "rG1", "--interface", interface],
            text=True, capture_output=True, timeout=300, env={**os.environ, "TMPDIR": scratch})


@pytest.mark.parametrize("field", ["interface", "flux_job_id"])
@pytest.mark.parametrize("value", [None, 7, "", "   "])
def test_a_plan_needs_provenance_that_names_something(rig, field, value):
    # argparse gives only strings; a caller of plan() can pass any value.
    a = driver.arguments(_argv(rig))
    setattr(a, field, value)
    with pytest.raises(SystemExit, match="--" + field.replace("_", "-")):
        driver.plan(a)
    assert _nothing_started(rig)


@pytest.mark.parametrize("blank", ["", "   "])
def test_the_real_producer_refuses_a_blank_interface(completed, blank, tmp_path):
    control = _producer(completed, tmp_path / "control.json")
    assert control.returncode == 0, control.stdout + control.stderr
    refused = _producer(completed, tmp_path / "blank.json", interface=blank)
    assert refused.returncode != 0 and not (tmp_path / "blank.json").exists()
    assert "--interface names no vLLM interface" in refused.stderr


def test_the_real_producer_refuses_a_model_config_that_changed_after_the_launch(completed, tmp_path):
    # A later receipt.py run, with no driver process: the launch records carry the launched digest.
    path = completed.model / "config.json"
    original = path.read_text()
    control = _producer(completed, tmp_path / "control.json")
    assert control.returncode == 0, control.stdout + control.stderr
    path.write_text(json.dumps({"text_config": {"indexer_budget": 2048}, "edited_after_launch": True}))
    try:
        refused = _producer(completed, tmp_path / "changed.json")
    finally:
        path.write_text(original)
    assert refused.returncode != 0 and not (tmp_path / "changed.json").exists()
    assert "is not the config.json that the arm launched with (model_config_sha256)" in refused.stderr


@pytest.mark.parametrize("record", ["manifest", "engine-args", "snapshot"])
def test_the_real_producer_refuses_a_dispatch_attempt_of_another_launch(completed, record, tmp_path):
    manifest = json.loads((completed.receipts / "manifest.json").read_text())
    attempt, other = manifest["rG1"]["dispatch_attempt"], "c" * 32
    path = {"manifest": completed.receipts / "manifest.json",
            "engine-args": completed.receipts / "rG1" / "engine-args-rG1.txt",
            "snapshot": completed.receipts / "rG1" / f"rG1.dispatch.{_launch(completed, 'rG1')['pid']}.json"}[record]
    original = path.read_text()
    assert original.count(attempt) == 1 and attempt != other
    control = _producer(completed, tmp_path / "control.json")
    assert control.returncode == 0, control.stdout + control.stderr
    path.write_text(original.replace(attempt, other))
    try:
        refused = _producer(completed, tmp_path / "tampered.json")
    finally:
        path.write_text(original)
    assert refused.returncode != 0 and not (tmp_path / "tampered.json").exists()
    assert "dispatch" in refused.stderr and "attempt" in refused.stderr
