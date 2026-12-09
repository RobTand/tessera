"""Additional CPU regressions through the real graph observer's import hooks.

Stand-ins supply runtime calls, not replacement accounting. These tests make no
CUDA execution or device-completion claim.
"""
import json
import subprocess
import sys

import pytest

from child_env import child_env
from graph_owner_hooks_support import HOOK, MANAGER, RUNNER


PROBE = r'''
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import threading
from types import SimpleNamespace as NS

hook, scratch, scenario = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
if scenario == "fork-clock-jump":
    scenario = "fork"
    # The publication contract must depend on the record, not host-clock reads.
    import itertools
    clock_ticks = itertools.count()
    time.monotonic = lambda: next(clock_ticks) * 10.0
sys.path.insert(0, str(scratch))
spec = importlib.util.spec_from_file_location("owner_lifecycle_probe", hook)
observer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(observer)
# Keep the actual daemon for the fork regression: publication is the contract.
if scenario != "fork":
    observer._ga_flusher = lambda: None
from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager, Descriptor
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
manager, runner = ModelCudaGraphManager(), GPUModelRunner()
owner = f"ModelCudaGraphManager@{id(manager):x}"
desc = Descriptor(1)

def step():
    return runner.execute_model(manager, desc)

def read(pid=None):
    return json.loads(Path(f"{os.environ['GA_DISPATCH_LOG']}.{pid or os.getpid()}.json").read_text())

def replay_count(record):
    return sum(d['count'] for d in record.get('owner_evidence', {}).get(owner, {}).get('replays', []))

publication_ready = threading.Event()
publication_target = 2
publication_record = None
original_flush = observer._ga_flush

def signal_publication(force=False):
    global publication_record
    original_flush(force)
    try:
        record = read()
    except FileNotFoundError:
        return
    if replay_count(record) == publication_target:
        publication_record = record
        publication_ready.set()

if scenario == "fork":
    observer._ga_flush = signal_publication

def await_replays(count):
    assert publication_ready.wait(120), "daemon did not publish the expected replay count"
    assert publication_record is not None and replay_count(publication_record) == count
    return publication_record

if scenario.startswith("transition-"):
    import threading
    assert manager.capture() is manager.result
    assert step() is manager.result  # invalidation must also discard prior credit
    old_graphs = manager.graphs
    invalidated, resume_capture = threading.Event(), threading.Event()
    replay_entered, resume_replay = threading.Event(), threading.Event()
    errors, results = [], []
    original_flush = observer._ga_flush

    def pause_after_invalidation(force=False):
        original_flush(force)
        if threading.current_thread() is capture_thread and not invalidated.is_set():
            current = read()["owner_evidence"][owner]
            assert current["capture_complete"] is False and not current["replays"], current
            invalidated.set()
            assert resume_capture.wait(5), "recapture was not released"

    def capture_again():
        try:
            assert manager.capture() is manager.result
        except BaseException as exc:
            errors.append(exc)

    def replay_old_graph():
        try:
            results.append(step())
        except LookupError as exc:
            assert scenario == "transition-failed" and str(exc) == "replay-sentinel"
            results.append("failed")
        except BaseException as exc:
            errors.append(exc)

    # Only the stand-in replay is gated; import-hook accounting remains real.
    manager.replay_gate = (replay_entered, resume_replay)
    manager.replay_fail = scenario == "transition-failed"
    if scenario == "transition-late":
        manager.result = None  # a successful None return must retain eligibility semantics
    observer._ga_flush = pause_after_invalidation
    capture_thread = threading.Thread(target=capture_again)
    replay_thread = threading.Thread(target=replay_old_graph)
    capture_thread.start()
    try:
        assert invalidated.wait(5), "recapture did not publish invalidation"
        assert manager.graphs is old_graphs
        replay_thread.start()
        assert replay_entered.wait(5), "serving replay did not enter the old graph"
        if scenario == "transition-early":
            resume_replay.set()
            replay_thread.join(5)
            assert not replay_thread.is_alive()
        resume_capture.set()
        capture_thread.join(5)
        assert not capture_thread.is_alive()
        assert manager.graphs is not old_graphs
        assert manager.graphs[desc] is not old_graphs[desc]
    finally:
        resume_capture.set()
        resume_replay.set()
        capture_thread.join(5)
        if replay_thread.ident is not None:
            replay_thread.join(5)
        observer._ga_flush = original_flush
    assert not errors, errors
    assert results == (["failed"] if manager.replay_fail else [manager.result]), results
    assert manager.observed_graph is old_graphs[desc]
    observer._ga_flush(force=True)
    current = read()["owner_evidence"][owner]
    assert current["capture_complete"] is True, current
    assert not current["replays"], "old graph replay was credited to replacement capture generation: " + repr(current)
    if manager.replay_fail:
        assert current["replay_failures"][0]["count"] == 1, current
        assert "replay-sentinel" in current["replay_failures"][0]["error"], current
    else:
        assert not current["replay_failures"], current
    # A real replay after the replacement capture must still earn credit.
    manager.replay_gate = None
    manager.replay_fail = False
    assert step() is manager.result
elif scenario == "missing-step":
    from tessera.serving import glm53_graphs as gg
    import vllm.v1.worker.gpu.cudagraph_utils as utils
    gg._STATE = NS(installed=True, bounds=(192, 640, 8448), capture_bound=None,
                   bound_applied=False, step_max_seq_len=None)
    gg._patch_managers(utils, (ModelCudaGraphManager,))
    manager.capture(NS(modules=lambda: []))
    gg._STATE.step_max_seq_len = 500
    assert step() is manager.result
    gg._STATE.step_max_seq_len = None
    try:
        step()
    except RuntimeError as exc:
        assert str(exc) == ("tessera.glm53_graphs: a FULL replay with no step max_seq_len "
                            "recorded; the class it needs is unknown")
        print("ERROR=" + json.dumps(str(exc)))
    else:
        raise AssertionError("missing step bound did not raise the original RuntimeError")
else:
    assert manager.capture() is manager.result
    if scenario == "nested-dummy":
        assert step() is manager.result
    elif scenario == "fork":
        assert step() is manager.result
        assert step() is manager.result
        parent = await_replays(2)
        assert parent is not None and replay_count(parent) == 2, parent
        print("PARENT=" + json.dumps(parent), flush=True)
        child = os.fork()
        if child == 0:
            publication_target = 1
            publication_record = None
            publication_ready = threading.Event()
            # No capture, module reimport or explicit flush: the inherited hooks
            # must reset history AND arrange publication after this return.
            assert step() is manager.result
            record = await_replays(1)
            print("CHILD=" + json.dumps(record), flush=True)
            os._exit(0)
        assert os.waitpid(child, 0)[1] == 0
        print("OWNER=" + owner)
        sys.exit(0)
    elif scenario != "pruned-capture":
        raise AssertionError(scenario)
observer._ga_flush(force=True)
print("OWNER=" + owner)
print("RECORD=" + json.dumps(read()))
'''


def _probe(tmp_path, scenario):
    package = tmp_path / "vllm/v1/worker/gpu"
    package.mkdir(parents=True)
    for directory in (package, package.parent, package.parent.parent,
                      package.parent.parent.parent):
        (directory / "__init__.py").write_text("")
    manager_source, runner_source = MANAGER, RUNNER
    if scenario.startswith("transition-"):
        manager_source = MANAGER.replace(
            "    def run_fullgraph(self, desc):\n",
            "    def run_fullgraph(self, desc):\n"
            "        self.observed_graph = self.graphs[desc]\n"
            "        if self.replay_gate is not None:\n"
            "            self.replay_gate[0].set()\n"
            "            assert self.replay_gate[1].wait(5), 'replay was not released'\n")
        manager_source = manager_source.replace(
            "        self.result = object()", "        self.result = object()\n        self.replay_gate = None")
    if scenario == "pruned-capture":
        manager_source = MANAGER.replace(
            "        return super().capture(*args)",
            "        out = super().capture(*args)\n"
            "        del self.graphs[Descriptor(2)]\n"
            "        return out")
    if scenario == "nested-dummy":
        runner_source = RUNNER.replace(
            "        selected = manager.dispatch(desc)",
            "        if not dummy_run:\n"
            "            assert self.execute_model(manager, type(desc)(2), dummy_run=True) is manager.result\n"
            "        selected = manager.dispatch(desc)")
    (package / "cudagraph_utils.py").write_text(manager_source)
    (package / "model_runner.py").write_text(runner_source)
    done = subprocess.run(
        [sys.executable, "-c", PROBE, str(HOOK), str(tmp_path), scenario],
        env=child_env(GA_DISPATCH_LOG=str(tmp_path / "dispatch"), T508_DIGEST="",
                      T508_CAPTURE_LOG="", T508_PROF_DIR="", T508_MOE_DETERMINISTIC="",
                      T695_GC_BEFORE_DRAFTER="", T695_DRAFT_LOG=""),
        capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    result = {}
    for line in done.stdout.splitlines():
        key, sep, value = line.partition("=")
        if sep and key in ("OWNER", "RECORD", "PARENT", "CHILD", "ERROR"):
            result[key] = value if key == "OWNER" else json.loads(value)
    return result


def _owner(result, key="RECORD"):
    return result[key]["owner_evidence"][result["OWNER"]]


def _assert_inventory(owner, tokens=(1, 2), bounds=(None,)):
    assert owner["capture_complete"] is True
    assert owner["capture_error"] is None
    assert {(d["mode"], d["tokens"], d["num_reqs"], d["max_seq_len"])
            for d in owner["captured"]} == {
                ("FULL", token, 1, bound) for token in tokens for bound in bounds}


def test_nested_dummy_does_not_inherit_real_serving_credit(tmp_path):
    result = _probe(tmp_path, "nested-dummy")
    owner = _owner(result)
    _assert_inventory(owner)
    # Check both diagnostics together so neither can hide the other regression.
    assert (sum(d["count"] for d in owner["replays"]),
            sum(result["RECORD"]["counts"].values())) == (1, 1)
    assert {d["tokens"] for d in owner["replays"]} == {1}
    assert not owner["replay_failures"]


def test_model_override_publishes_only_final_capture_inventory(tmp_path):
    result = _probe(tmp_path, "pruned-capture")
    _assert_inventory(_owner(result), tokens=(1,))
    assert result["RECORD"]["captured"][result["OWNER"]] == [1]


@pytest.mark.parametrize("scenario", ["fork", "fork-clock-jump"])
def test_fork_child_automatically_publishes_fresh_successful_replay(tmp_path, scenario):
    result = _probe(tmp_path, scenario)
    parent = _owner(result, "PARENT")
    _assert_inventory(parent)
    assert sum(d["count"] for d in parent["replays"]) == 2
    assert sum(result["PARENT"]["counts"].values()) == 2
    child = result["CHILD"]
    assert child is not None, "child never automatically published before the publication failure bound"
    assert child["pid"] != result["PARENT"]["pid"]
    evidence = _owner(result, "CHILD")
    assert sum(d["count"] for d in evidence["replays"]) == 1, child
    assert sum(child["counts"].values()) == 1
    assert not evidence["capture_complete"] and not evidence["captured"]
    assert not evidence["replay_failures"]


@pytest.mark.parametrize("scenario", ["transition-early", "transition-late", "transition-failed"])
def test_replay_entered_during_recapture_cannot_credit_replacement(tmp_path, scenario):
    result = _probe(tmp_path, scenario)
    owner = _owner(result)
    _assert_inventory(owner)
    assert [(d["tokens"], d["count"]) for d in owner["replays"]] == [(1, 1)]
    assert sum(d["count"] for d in owner["replay_failures"]) == (scenario == "transition-failed")


def test_missing_step_bound_preserves_error_and_records_unselected_failure(tmp_path):
    result = _probe(tmp_path, "missing-step")
    owner = _owner(result)
    _assert_inventory(owner, bounds=(192, 640, 8448))
    assert [(d["tokens"], d["max_seq_len"], d["count"])
            for d in owner["replays"]] == [(1, 640, 1)]
    failures = owner["replay_failures"]
    assert len(failures) == 1, failures
    failure = failures[0]
    assert (failure["mode"], failure["tokens"], failure["num_reqs"],
            failure["max_seq_len"], failure["count"]) == ("FULL", 1, 1, None, 1)
    assert result["ERROR"] in failure["error"]


# --- CPU regressions for the completed owner-evidence review findings ---
# Use the real layered observer/serving path, without editing protected acceptance
# probes. Competing flushes are event-controlled rather than relying on the daemon
# flusher's one-second polling interval. No device work or completion is observed.

PUBLICATION_PROBE = r'''
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS

hook, scratch, scenario = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(scratch))
spec = importlib.util.spec_from_file_location("publication_hook_probe", hook)
observer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(observer)
# We drive two real flush calls below instead of the daemon's polling loop.
observer._ga_flusher = lambda: None
from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager, Descriptor
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.worker_base import WorkerWrapperBase
manager, runner = ModelCudaGraphManager(), GPUModelRunner()
owner = f"ModelCudaGraphManager@{id(manager):x}"
path = Path(f"{os.environ['GA_DISPATCH_LOG']}.{os.getpid()}.json")

def read():
    return json.loads(path.read_text())

if scenario in ("failed-publication", "final-rank"):
    manager.capture()
    for token in (1, 2):
        assert runner.execute_model(manager, Descriptor(token)) is manager.result
    observer._ga_flush(force=True)
    prior = read()
    assert len(prior["owner_evidence"][owner]["replays"]) == 2
    worker = WorkerWrapperBase(rank=1)
    if scenario == "failed-publication":
        original_replace = os.replace
        attempts = []
        def fail_publication(source, target):
            if Path(target) == path:
                attempts.append(source)
                raise OSError("write-sentinel")
            return original_replace(source, target)
        observer.os.replace = fail_publication
        manager.fail = True
        try:
            manager.capture()
        except ValueError as exc:
            assert str(exc) == "capture-sentinel"
        else:
            raise AssertionError("capture exception did not propagate")
        assert worker.shutdown() is worker.result
        assert len(attempts) >= 2
        record = read()
        assert record == prior
    else:
        assert worker.shutdown() is worker.result
        observer._ga_flush(force=True)
        record = read()
elif scenario == "non-cartesian":
    from tessera.serving import glm53_graphs as gg
    import vllm.v1.worker.gpu.cudagraph_utils as utils
    gg._STATE = NS(installed=True, bounds=(192, 640, 8448), capture_bound=None,
                   bound_applied=False, step_max_seq_len=None)
    gg._patch_managers(utils, (ModelCudaGraphManager,))
    manager.capture(NS(modules=lambda: []))
    for seq_len, token in ((64, 1), (500, 2), (1000, 2)):
        gg._STATE.step_max_seq_len = seq_len
        assert runner.execute_model(manager, Descriptor(token, 1 if seq_len == 64 else 2)) is manager.result
    observer._ga_flush(force=True)
    record = read()
    assert record["captured"][owner] == [1, 2], record
    evidence = record["owner_evidence"][owner]
    assert {(d["tokens"], d["num_reqs"], d["max_seq_len"]) for d in evidence["captured"]} == {
        (1, 1, 192), (2, 2, 640), (2, 2, 8448)}
    assert {(d["tokens"], d["num_reqs"], d["max_seq_len"], d["count"])
            for d in evidence["replays"]} == {
        (1, 1, 192, 1), (2, 2, 640, 1), (2, 2, 8448, 1)}
elif scenario == "stale-publication":
    manager.capture()
    for token in (1, 2):
        assert runner.execute_model(manager, Descriptor(token)) is manager.result
    observer._ga_flush(force=True)
    assert read()["owner_evidence"][owner]["capture_complete"] is True

    snapshot_ready, release_snapshot = threading.Event(), threading.Event()
    manager.capture_entered, manager.capture_release = threading.Event(), threading.Event()
    original_lock = observer._GA["lock"]
    original_write_lock = observer._GA["write_lock"]
    publication_attempted = threading.Event()
    publication = {}
    errors = []
    class PublicationLock:
        def __enter__(self):
            if threading.current_thread().name == "recapture":
                # Distinguish the repaired order (old writer owns the lock)
                # from the buggy order (new invalidation can publish first).
                acquired = original_write_lock.acquire(blocking=False)
                publication["acquired"] = acquired
                publication_attempted.set()
                if acquired:
                    return
            original_write_lock.acquire()
        def __exit__(self, *exc):
            original_write_lock.release()
    class SnapshotLock:
        def __enter__(self):
            original_lock.acquire()
        def __exit__(self, *exc):
            original_lock.release()
            # Pause AFTER releasing the state lock, not during JSON copying:
            # recapture must be free to invalidate while the old writer waits.
            if threading.current_thread().name == "older-flush":
                snapshot_ready.set()
                assert release_snapshot.wait(10), "test did not release old snapshot"
    def checked(call):
        try:
            call()
        except BaseException as exc:
            errors.append(exc)
    observer._GA["lock"] = SnapshotLock()
    observer._GA["write_lock"] = PublicationLock()
    old = threading.Thread(name="older-flush", target=lambda: checked(
        lambda: observer._ga_flush(force=True)))
    recapture = threading.Thread(name="recapture", target=lambda: checked(manager.capture))
    old.start()
    try:
        assert snapshot_ready.wait(10), "older writer did not construct a snapshot"
        recapture.start()
        # Before the fix the new invalidation publishes and raw capture enters
        # while the old snapshot is delayed. After serialization it must wait
        # behind the old writer, then publish invalidation before raw capture.
        assert publication_attempted.wait(10), "recapture did not attempt invalidation"
        if publication["acquired"]:
            # Buggy order: insist invalidation is published and capture enters
            # before releasing the old writer. Scheduling cannot hide the race.
            assert manager.capture_entered.wait(10), "invalidation did not publish"
        release_snapshot.set()
        old.join(10)
        assert not old.is_alive()
        assert manager.capture_entered.wait(10), "recapture never entered"
        record = read()  # Do not flush: inspect what competing writers published.
        assert record["owner_evidence"][owner]["capture_complete"] is False, record
        assert not record["owner_evidence"][owner]["replays"], record
    finally:
        release_snapshot.set()
        manager.capture_release.set()
        old.join(10)
        if recapture.ident is not None:
            recapture.join(10)
        observer._GA["lock"] = original_lock
        observer._GA["write_lock"] = original_write_lock
    assert not old.is_alive() and not recapture.is_alive()
    assert not errors, errors
else:
    raise AssertionError(scenario)
print("RECORD=" + json.dumps(record))
'''


def _publication_probe(tmp_path, scenario):
    package = tmp_path / "vllm/v1/worker/gpu"
    package.mkdir(parents=True)
    for directory in (package, package.parent, package.parent.parent,
                      package.parent.parent.parent):
        (directory / "__init__.py").write_text("")
    # The CPU stand-in varies token sets across actual capture bounds, not only
    # request dimensions. The wrappers under test are unmodified production code.
    source = MANAGER.replace(
        "        self.graphs = {Descriptor(1): object(), Descriptor(2): object()}",
        "        self.graphs = {Descriptor(1, 1) if gg._STATE.capture_bound == 192 else Descriptor(2, 2): object()}"
        if scenario == "non-cartesian" else
        "        self.graphs = {Descriptor(1): object(), Descriptor(2): object()}")
    source = source.replace(
        "    def capture(self, *args):\n        import sys",
        "    def capture(self, *args):\n"
        "        if hasattr(self, 'capture_entered'):\n"
        "            self.capture_entered.set()\n"
        "            assert self.capture_release.wait(10), 'test did not release recapture'\n"
        "        import sys")
    (package / "cudagraph_utils.py").write_text(source)
    (package / "model_runner.py").write_text(RUNNER)
    (package.parent / "worker_base.py").write_text("""
from types import SimpleNamespace
class WorkerWrapperBase:
    def __init__(self, rank):
        self.worker = SimpleNamespace(rank=rank)
        self.result = object()
    def shutdown(self):
        return self.result
""")
    done = subprocess.run(
        [sys.executable, "-c", PUBLICATION_PROBE, str(HOOK), str(tmp_path), scenario],
        env=child_env(GA_DISPATCH_LOG=str(tmp_path / "dispatch"), GA_DISPATCH_ATTEMPT="a" * 32, T508_DIGEST="",
                      T508_CAPTURE_LOG="", T508_PROF_DIR="", T508_MOE_DETERMINISTIC="",
                      T695_GC_BEFORE_DRAFTER="", T695_DRAFT_LOG=""),
        capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    return json.loads(next(line.removeprefix("RECORD=") for line in done.stdout.splitlines()
                           if line.startswith("RECORD=")))


def test_competing_flush_cannot_overwrite_recapture_invalidation(tmp_path):
    _publication_probe(tmp_path, "stale-publication")


def test_non_cartesian_token_inventory_and_legacy_diagnostic_agree(tmp_path):
    _publication_probe(tmp_path, "non-cartesian")


def test_failed_final_write_leaves_a_provisional_snapshot(tmp_path):
    record = _publication_probe(tmp_path, "failed-publication")
    assert record["final"] is False


def test_shutdown_publishes_the_workers_actual_rank_and_final_state(tmp_path):
    record = _publication_probe(tmp_path, "final-rank")
    assert record["rank"] == 1
    assert record["attempt"] == "a" * 32
    assert record["final"] is True
