"""A run must say which population it covered (tessera#112).

Master was red on three CUDA-gated tests while GitHub Actions, the x86 pool
suite and a local CPU run all read green, because none of those three could
collect or run them and none of them said so.  Two mechanisms answer that, and
the tests below are the two questions they answer.

Both drive a **child** pytest rather than pytest's own ``pytester`` fixture:
``pytester`` needs ``-p pytester`` enabled from a rootdir conftest, and this
repo's conftest is ``tests/conftest.py``, which is not one.  A subprocess also
exercises the thing a merge check will actually run -- an interpreter, an
argv and an exit code -- rather than an in-process approximation of it.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import box_artifacts

ROOT = Path(__file__).resolve().parents[1]


def _child_env(**extra):
    """An environment a nested pytest can run in from anywhere.

    ``src`` so ``tessera`` imports and ``tests`` so ``-p conftest`` resolves;
    the two cache directories because the fleet forbids ``/tmp`` and a
    root-owned Triton cache fails every kernel test on this box.
    """

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), str(ROOT / "tests"), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    env.setdefault("TMPDIR", box_artifacts.scratch_tmpdir())
    env.setdefault("TRITON_CACHE_DIR", str(Path.home() / ".triton-cache"))
    env.update(extra)
    return env


def _run(args, **env_extra):
    env = _child_env(**env_extra)
    plugins = []
    if env.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD") and "-n" in args:
        # The canonical container admits a finite plugin set. Nested parallel
        # controls need the same explicit xdist declaration; serial controls
        # retain their intentional plugin-absence environment.
        plugins = ["-p", "xdist.plugin"]
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *plugins, *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


# A file that collects with nothing but the standard library, so the refusal
# below is provable in the torch-free `pure` CI job too.  Named as a property
# ("collects without torch"), not as a roster entry: if it ever grows a torch
# import the assertion that it collected at all will say so.
STDLIB_ONLY_TEST = "tests/test_alphabet.py"

SYNTHETIC = '''
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ts112 synthetic gate")
def test_gated():
    # Allocates on purpose: the gate's second leg counts tests that actually
    # used the device, so a synthetic of the CUDA surface has to use it.
    assert torch.zeros(4, device="cuda").sum().item() == 0


def test_plain():
    assert True
'''


def _write_synthetic(tmp_path):
    path = tmp_path / "test_ts112_probe.py"
    path.write_text(SYNTHETIC)
    return path


# One thing is substituted inside the xdist WORKER, and nothing else: the
# conftest's hooks, xdist's ``workeroutput``, the controller's
# ``pytest_testnodedown`` and the aggregation are the repository's own, because
# the ORDER between them is the thing under test and an in-process test of the
# aggregation cannot see it (#291).
WORKER_IDENTITY_PROBE = '''
import os

import conftest

MODE = os.environ["TESSERA_WORKER_IDENTITY_PROBE"]


def _refuses(*args, **kwargs):
    """What a worker measures when its own checkout moved under it."""

    entry = conftest.SOURCE_AT_ENTRY
    return {**entry, "verification": "unknown", "sha256": None,
            "measurement_span": {"entry_sha256": entry.get("sha256"),
                                 "entry_snapshot_commit": entry.get("snapshot_commit"),
                                 "entry_verification": entry.get("verification"),
                                 "agrees": False},
            "reason": "staged: this worker's final source measurement refused"}


def test_the_worker_stages_its_final_identity():
    assert conftest.SOURCE_AT_ENTRY["verification"] == "verified", \\
        conftest.SOURCE_AT_ENTRY
    if MODE == "refuses":
        conftest.measured_source = _refuses
    elif MODE == "entry-only":
        # A worker that never finalises anything: whatever session start seeded
        # into ``workeroutput`` is all the controller is ever told.  That is
        # exactly the wire before #291, and the controller must refuse it.
        conftest._final_source_identity = lambda config: None
    else:
        raise AssertionError("unknown probe mode " + MODE)
'''


def _write_worker_identity_probe(tmp_path):
    path = tmp_path / "test_ts291_worker_identity.py"
    path.write_text(WORKER_IDENTITY_PROBE)
    return path


# The tracer is staged as a separate plugin, never enabled in production. It
# observes the real xdist send and the repository's writer in the same worker
# thread, so publication order does not depend on controller scheduling.
SURFACE_ORDER_PROBE = r'''
import json
import os
import time
from pathlib import Path

import pytest
import conftest

TRACE = Path(os.environ["TESSERA_SURFACE_ORDER_TRACE"])


def _record(role, event, **fields):
    record = {"event": event, "time_ns": time.monotonic_ns(), **fields}
    with (TRACE / (role + ".jsonl")).open("a") as stream:
        stream.write(json.dumps(record) + "\n")


def _share(config, worker):
    path = Path(config.getoption("--surface-json"))
    return path.with_name(f"{path.stem}.{worker}{path.suffix}")


@pytest.hookimpl(trylast=True)
def pytest_configure(config):
    if not hasattr(config, "workerinput"):
        return
    worker = config.workerinput["workerid"]
    write = conftest._write_surface_json
    interactor = next(plugin for plugin in config.pluginmanager.get_plugins()
                      if type(plugin).__name__ == "WorkerInteractor")
    send = interactor.sendevent

    def traced_write(*args, **kwargs):
        _record(worker, "share write start")
        # Widen the old teardown window, but never change the ordering. The
        # assertion at send is deterministic even with a delay of zero.
        time.sleep(float(os.environ["TESSERA_SURFACE_ORDER_DELAY"]))
        result = write(*args, **kwargs)
        _record(worker, "share write end")
        return result

    def traced_send(name, **kwargs):
        if name == "workerfinished":
            path = _share(config, worker)
            _record(worker, "workerfinished sent", share_exists=path.exists(),
                    share=json.loads(path.read_text()) if path.exists() else None,
                    identity=kwargs["workeroutput"].get("tessera_source_identity"))
        return send(name, **kwargs)

    conftest._write_surface_json = traced_write
    interactor.sendevent = traced_send


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    worker = node.gateway.id
    _record("controller", "testnodedown", worker=worker,
            share_exists=_share(node.config, worker).exists())
'''


def test_worker_shares_are_published_before_workerfinished(tmp_path):
    """Completion means the named share is already readable, even under load."""
    import json
    import time

    pytest.importorskip("xdist")
    trace = tmp_path / "ordering"
    trace.mkdir()
    (tmp_path / "surface_order_probe.py").write_text(SURFACE_ORDER_PROBE)
    probe = tmp_path / "test_surface_order.py"
    probe.write_text("def test_plain():\n    assert True\n")
    surface = tmp_path / "surface.json"
    env = _child_env()
    result = _run(
        [str(probe), "-q", "-p", "conftest", "-p", "surface_order_probe",
         "-n", "2", "--surface-json", str(surface)],
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=os.pathsep.join([str(tmp_path), env["PYTHONPATH"]]),
        TESSERA_SURFACE_ORDER_TRACE=str(trace), TESSERA_SURFACE_ORDER_DELAY="0.5",
    )
    events = {
        path.stem: [json.loads(line) for line in path.read_text().splitlines()]
        for path in trace.glob("*.jsonl")
    }
    events.setdefault("controller", []).append(
        {"event": "controller exit", "time_ns": time.monotonic_ns(),
         "returncode": result.returncode})
    print("surface publication ordering: " + json.dumps(events, sort_keys=True))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout, result.stdout
    assert set(events) == {"gw0", "gw1", "controller"}, events
    for worker in ("gw0", "gw1"):
        sent = next(event for event in events[worker]
                    if event["event"] == "workerfinished sent")
        assert sent["share_exists"], f"{worker} reported finished before publishing its share: {events}"
        assert [event["event"] for event in events[worker]] == [
            "share write start", "share write end", "workerfinished sent"], events
        assert events[worker][0]["time_ns"] < events[worker][1]["time_ns"] < sent["time_ns"], events
        assert sent["share"]["role"] == "worker-share", sent
        assert sent["share"]["source_identity"] == sent["identity"], sent
    down = [event for event in events["controller"] if event["event"] == "testnodedown"]
    assert {event["worker"] for event in down} == {"gw0", "gw1"}, events
    assert all(event["share_exists"] for event in down), events
    population = json.loads(surface.read_text())
    assert population["role"] == "population", population
    assert population["counts"]["passed"] == 1, population
    assert sum(json.loads((tmp_path / f"surface.{worker}.json").read_text())["counts"]["passed"]
               for worker in ("gw0", "gw1")) == 1


# --- the gate --------------------------------------------------------------


@pytest.mark.parametrize(
    "flag, env",
    [
        (["--strict-cuda"], {}),
        ([], {"TESSERA_STRICT_CUDA": "1"}),
    ],
    ids=["flag", "env"],
)
def test_strict_cuda_refuses_an_interpreter_with_no_device(flag, env):
    """The exact misreading in #112: hide the device, read "passed", believe it.

    Both spellings must refuse.  The environment variable is not a convenience:
    a pool action is a sealed command line assembled by a wrapper, and an
    environment variable is what such a wrapper can set without rewriting argv.
    """

    result = _run([STDLIB_ONLY_TEST, "-q", *flag],
                  CUDA_VISIBLE_DEVICES="", **env)
    output = result.stdout + result.stderr
    assert result.returncode != 0, (
        "a run that cannot see a CUDA device reported success:\n" + output
    )
    assert "--strict-cuda" in output and "Refusing rather than skipping" in output, output
    # Refused, not merely failed: nothing ran.
    assert " passed" not in result.stdout, output


def test_without_the_flag_the_same_run_is_green():
    """The gate is opt-in.  Without it a CPU box still runs what it can."""

    result = _run([STDLIB_ONLY_TEST, "-q"], CUDA_VISIBLE_DEVICES="")
    assert result.returncode == 0, result.stdout + result.stderr
    assert " passed" in result.stdout, result.stdout


# --- the diagnostic --------------------------------------------------------


def _skipped_in_tail(stdout):
    """What pytest's own -q summary says was skipped."""

    match = re.search(r"(\d+) skipped", stdout)
    return int(match.group(1)) if match else 0


def test_the_summary_names_what_a_deviceless_run_skipped(tmp_path):
    """"41 passed, 4 skipped" must stop being readable as coverage.

    Driven on a file written here rather than on one of the repo's own
    CUDA-gated modules: the reason string asserted below is then this test's
    own, so the assertion pins the mechanism and not a roster of other files'
    wording.
    """

    pytest.importorskip("torch")
    probe = _write_synthetic(tmp_path)
    result = _run([str(probe), "-q", "-p", "conftest"], CUDA_VISIBLE_DEVICES="")
    out = result.stdout + result.stderr
    assert result.returncode == 0, out

    assert "tessera surface: NO CUDA" in out, out
    assert "did not exercise the CUDA-gated surface" in out, out
    assert "skip reasons, verbatim --" in out, out
    assert re.search(r"^\s+1\s+ts112 synthetic gate$", out, re.M), out

    # The population the line reports is the population pytest counted.
    reported = re.search(r"tessera surface: (\d+) test\(s\) skipped", out)
    assert reported, out
    assert int(reported.group(1)) == _skipped_in_tail(result.stdout) == 1, out


def test_the_reason_histogram_is_verbatim_not_classified(tmp_path):
    """No regex over "cuda|gpu|triton" decides what is reported.

    A gate whose reason names no device must still be counted and printed, or
    the count is a guess that silently undercounts -- the same blindness one
    level down.
    """

    pytest.importorskip("torch")
    probe = tmp_path / "test_ts112_opaque.py"
    probe.write_text(
        "import pytest\n"
        "pytestmark = pytest.mark.skip(reason='an entirely unrelated sentence')\n"
        "def test_one():\n    pass\n"
    )
    result = _run([str(probe), "-q", "-p", "conftest"], CUDA_VISIBLE_DEVICES="")
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert re.search(r"^\s+1\s+an entirely unrelated sentence$", out, re.M), out


def _cuda_here() -> bool:
    """Deliberately not ``pytest.importorskip``: a torch-free interpreter and a
    torch-without-a-device one are the same answer for this file, and the
    module must stay importable in the ``pure`` job either way."""

    try:
        import torch
    except Exception:  # noqa: BLE001
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _cuda_here(), reason="needs a CUDA device")
def test_a_device_visible_run_says_so_and_runs_the_gated_test(tmp_path):
    """The other half of the population, stated by the same line.

    This test is itself CUDA-gated, so on a CPU box it appears in the very
    histogram it is about -- which is the demonstration, not an irony.
    """

    probe = _write_synthetic(tmp_path)
    result = _run([str(probe), "-q", "-p", "conftest", "--strict-cuda"])
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert "tessera surface: CUDA --" in out, out
    assert "did not exercise" not in out, out
    assert _skipped_in_tail(result.stdout) == 0, out


def test_an_unrecognised_spelling_of_the_switch_is_refused_by_name():
    """A gate that guesses arms or disarms itself by accident (tessera#152).

    Before this, ``_strict_cuda`` treated only ``("", "0", "false")`` as off,
    so the run below refused::

        E       assert 4 == 0
        UsageError: --strict-cuda: torch ... reports no CUDA device

    ``TESSERA_STRICT_CUDA=False`` is the spelling a shell wrapper writes when
    it means off, and it armed the gate.
    """

    off = _run([STDLIB_ONLY_TEST, "-q"], CUDA_VISIBLE_DEVICES="",
               TESSERA_STRICT_CUDA="False")
    assert off.returncode == 0, off.stdout + off.stderr
    assert " passed" in off.stdout, off.stdout

    bad = _run([STDLIB_ONLY_TEST, "-q"], CUDA_VISIBLE_DEVICES="",
               TESSERA_STRICT_CUDA="perhaps")
    out = bad.stdout + bad.stderr
    assert bad.returncode != 0, out
    assert "is neither on nor off" in out and "perhaps" in out, out


def test_the_population_states_what_it_executed_on_the_device(tmp_path):
    """Device presence is not coverage, so the population publishes both.

    Before this, ``payload["cuda_surface"]`` raised ``KeyError:
    'cuda_surface'``: a run could see a device, skip the whole surface and
    publish a table in which nothing said so.
    """

    pytest.importorskip("torch")
    probe = _write_synthetic(tmp_path)
    surface = tmp_path / "surface.json"
    result = _run(
        [str(probe), "-q", "-p", "conftest", "--surface-json", str(surface)],
        CUDA_VISIBLE_DEVICES="",
    )
    assert result.returncode == 0, result.stdout + result.stderr

    import json

    block = json.loads(surface.read_text())["cuda_surface"]
    # A device-less run executes none of it, and says so as a number.
    assert block["executed"] == 0
    assert block["is_a_floor"] is True
    assert block["box_artifact_skips"] == {}


def test_a_box_artifact_skip_is_declared_not_pattern_matched(tmp_path):
    """The gates of tessera#146 skip with a reason this file can read.

    Before this the population had nowhere to put them, so a run that skipped
    every checkpoint-backed gate was indistinguishable from one that ran them.
    """

    pytest.importorskip("torch")
    probe = tmp_path / "test_ts146_probe.py"
    probe.write_text(
        "import box_artifacts\n"
        "@box_artifacts.require('runs', 'no-such-checkpoint-anywhere')\n"
        "def test_needs_evidence():\n    assert False\n"
    )
    surface = tmp_path / "surface.json"
    result = _run(
        [str(probe), "-q", "-p", "conftest", "--surface-json", str(surface)],
        CUDA_VISIBLE_DEVICES="",
    )
    out = result.stdout + result.stderr
    assert result.returncode == 0, out

    import json

    block = json.loads(surface.read_text())["cuda_surface"]
    assert len(block["box_artifact_skips"]) == 1, block
    reason = next(iter(block["box_artifact_skips"]))
    assert "TESSERA_RUNS_DIR" in reason and "no-such-checkpoint-anywhere" in reason


@pytest.mark.parametrize("destination", ["outside", "absolute", "relative", "symlink"])
def test_surface_json_requires_an_out_of_checkout_path(tmp_path, destination):
    probe = tmp_path / "test_probe.py"
    probe.write_text("def test_probe(): pass\n")
    surface = tmp_path / "surface.json"
    args = [str(probe), "-p", "conftest"]
    if destination != "outside":
        link = tmp_path / "checkout"
        link.symlink_to(ROOT, target_is_directory=True)
        surface = {"absolute": ROOT / surface.name, "relative": Path(surface.name),
                   "symlink": link / surface.name}[destination]
        # Disable publication so the unfixed child cannot write to the checkout.
        args += ["-p", "no:terminal"]

    result = _run([*args, "--surface-json", str(surface)],
                  CUDA_VISIBLE_DEVICES="", TESSERA_STRICT_CUDA="")
    if destination == "outside":
        assert result.returncode == 0, result.stdout + result.stderr
        assert surface.is_file()
    else:
        assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stdout + result.stderr
        assert "--surface-json" in result.stderr
        assert str(ROOT) in result.stderr


def test_the_population_is_published_as_a_table_not_scraped(tmp_path):
    """A receipt reads the run's own table, never a rendering of it.

    "1404 passed / 487 skipped" quoted out of a scrollback is how a population
    gets separated from its device in the first place.  ``--surface-json`` puts
    the two in one object so they cannot be quoted apart.
    """

    pytest.importorskip("torch")
    probe = _write_synthetic(tmp_path)
    surface = tmp_path / "surface.json"
    result = _run(
        [str(probe), "-q", "-p", "conftest", "--surface-json", str(surface)],
        CUDA_VISIBLE_DEVICES="",
    )
    out = result.stdout + result.stderr
    assert result.returncode == 0, out

    import json

    payload = json.loads(surface.read_text())
    assert payload["schema"] == "tessera.test_surface.v3"
    assert payload["cuda"] is False
    assert payload["strict_cuda"] is False
    assert payload["counts"]["skipped"] == 1
    assert payload["counts"]["passed"] == 1
    assert payload["skip_reasons"] == {"ts112 synthetic gate": 1}
    # A serial run is its own controller, so this file is the whole run.  The
    # field is what makes that a stated fact rather than an assumption a
    # reader has to make about how the run was launched.
    assert payload["role"] == "population"
    assert payload["worker_id"] is None


def test_both_mechanisms_survive_a_parallel_run(tmp_path):
    """`--cpus N` fans pytest out; neither the gate nor the report may break.

    `tools/merge_suite.py` passes `-n N` whenever the submission reserves more
    than one core, so both mechanisms have to hold under xdist -- and both have
    a way to go wrong there that a serial run cannot show. The gate lives in
    `pytest_sessionstart`, which every worker also runs, so it must refuse once
    on the controller rather than N times or, worse, from a worker whose
    failure reads as a test error. The report lives in
    `pytest_terminal_summary`, and its counts have to be the aggregate the
    controller collected, not one worker's share.

    Skipped where xdist is absent.  That is not "everywhere": the x86 arm's
    interpreter on dl380g10 has it, which is where the ``-n 8`` run that
    exposed the shard bug below came from.  On a venv without it this test
    appears in the very histogram it is about.
    """

    pytest.importorskip("xdist", reason="parallel run needs pytest-xdist")

    refused = _run([STDLIB_ONLY_TEST, "-q", "-n", "2", "--dist", "loadfile",
                    "--strict-cuda"], CUDA_VISIBLE_DEVICES="")
    out = refused.stdout + refused.stderr
    assert refused.returncode != 0, out
    assert "Refusing rather than skipping" in out, out
    # Once, on the controller -- not once per worker.
    assert out.count("Refusing rather than skipping") == 1, out
    assert " passed" not in refused.stdout, out

    surface = tmp_path / "surface.json"
    ran = _run([STDLIB_ONLY_TEST, "-q", "-n", "2", "--dist", "loadfile",
                "--surface-json", str(surface)], CUDA_VISIBLE_DEVICES="")
    assert ran.returncode == 0, ran.stdout + ran.stderr

    import json

    payload = json.loads(surface.read_text())
    # The aggregate the controller collected, not a single worker's share.
    assert payload["counts"]["passed"] == _passed_in_tail(ran.stdout)
    assert payload["counts"]["passed"] > 1


def _passed_in_tail(stdout):
    match = re.search(r"(\d+) passed", stdout)
    return int(match.group(1)) if match else 0


def test_a_parallel_run_writes_one_population_and_named_worker_shares(tmp_path):
    """Eight shards on the population's path, filed as eight retries.

    ``pytest_terminal_summary`` runs in every xdist worker, not only in the
    controller, and each worker's ``stats`` are that worker's SHARE of the run.
    The first spelling of ``--surface-json`` sent all of them to the arm's one
    canonical path, so a single ``-n 8`` run wrote eight shards over each other
    before the controller's aggregate landed on top.  ``_keep_any_previous``
    then renamed the eight to ``superseded-<mtime>`` -- a name whose meaning is
    "an earlier run wrote this path".  Receipt ``20260904T040432`` on
    ``/mnt/shared`` therefore records eight retries of a run that ran ONCE, and
    its shards' passed counts sum to exactly the aggregate (1406) with 520
    skips against the aggregate's 499 -- 21 = 7x3 duplicated collection skips.
    False provenance, in the one artefact this branch exists to make
    trustworthy.  And had that run been killed between a worker's write and the
    controller's, the canonical path would have held a shard -- 206 passed /
    108 skipped, in that receipt -- and ``--resume`` would have recorded it in
    ``docs/status/suite-populations.md`` as the arm's population.

    Before this test, on dl380g10 under ``/home/rob/venvs/pb-cpu`` -- the
    interpreter that has xdist, and the one the ``-n 8`` run used::

        AssertionError: a run that ran once left retry-named files:
        ['surface.x86.superseded-20260904T084454Z.json',
         'surface.x86.superseded-20260904T084456Z.json']

    Two workers, two shards, one run.  Eight of them at ``-n 8``.

    ``--dist load`` rather than production's ``loadfile`` for one reason: it
    guarantees both workers get tests, so the sum-equals-aggregate assertion
    discriminates.  Which worker gets which test is not what is under test; the
    path each worker writes is, and that is chosen the same way in both modes.
    """

    pytest.importorskip("xdist", reason="parallel run needs pytest-xdist")

    surface = tmp_path / "surface.x86.json"
    ran = _run([STDLIB_ONLY_TEST, "-q", "-n", "2", "--dist", "load",
                "--surface-json", str(surface)], CUDA_VISIBLE_DEVICES="")
    out = ran.stdout + ran.stderr
    assert ran.returncode == 0, out

    import json

    # A run that ran ONCE leaves no trace of a retry.  This is the assertion
    # the receipt on /mnt/shared fails.
    kept = sorted(p.name for p in tmp_path.glob("*superseded*"))
    assert kept == [], f"a run that ran once left retry-named files: {kept}"

    payload = json.loads(surface.read_text())
    assert payload["role"] == "population", payload
    assert payload["worker_id"] is None, payload
    assert payload["xdist_workers"] == 2, payload

    shares = sorted(tmp_path.glob("surface.x86.gw*.json"))
    assert len(shares) == 2, sorted(p.name for p in tmp_path.iterdir())
    total = 0
    seen = set()
    for share in shares:
        slice_ = json.loads(share.read_text())
        assert slice_["role"] == "worker-share", slice_
        # The worker names itself, and its name is in its filename: a reader
        # of the directory can tell the shards apart and tell them from the
        # population without opening anything.
        assert slice_["worker_id"], slice_
        assert slice_["worker_id"] in share.name, share.name
        assert slice_["worker_id"] not in seen, "two workers, one path"
        seen.add(slice_["worker_id"])
        assert slice_["counts"]["passed"] > 0, "a share with no work proves nothing"
        total += slice_["counts"]["passed"]

    # The relation that identified the shards in the first place: the shares
    # partition the run.  Asserting it here is what makes the split provable
    # rather than plausible.
    assert total == payload["counts"]["passed"] == _passed_in_tail(ran.stdout), (
        f"shares sum to {total}, population says "
        f"{payload['counts']['passed']}, pytest said {_passed_in_tail(ran.stdout)}"
    )


def test_the_population_names_the_tree_it_was_measured_on(tmp_path):
    """A population without its commit is half a receipt.

    The arms of a merge run are separate processes on separate boxes, and
    nothing makes them start together: an x86 arm can publish and finish while
    the GPU arm is still queued behind a held reservation, and the clone the
    queued arm will run in can be fast-forwarded while it waits.  A receipt
    that asks the checkout which commit it is at *assembly* time then stamps
    one commit on two arms that ran two trees.

    So the run states its own commit, at the moment it runs, in the same
    object as its counts -- the same reason the device is in there.  Before
    this, ``payload["commit"]`` raised ``KeyError: 'commit'``.
    """

    pytest.importorskip("torch")
    probe = _write_synthetic(tmp_path)
    surface = tmp_path / "surface.json"
    result = _run(
        [str(probe), "-q", "-p", "conftest", "--surface-json", str(surface)],
        CUDA_VISIBLE_DEVICES="",
    )
    out = result.stdout + result.stderr
    assert result.returncode == 0, out

    import json
    import subprocess as sp

    payload = json.loads(surface.read_text())
    head = sp.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                  capture_output=True, text=True).stdout.strip()
    assert payload["commit"] == head, payload["commit"]
    # Not a guess dressed as a fact: an interpreter that cannot answer says so.
    assert payload["commit"] is None or len(payload["commit"]) == 40
    assert payload["source_identity"]["snapshot_commit"] == payload["commit"]
    assert payload["source_identity"]["verification"] == "verified"
    assert len(payload["source_identity"]["sha256"]) == 64


def test_an_xdist_population_names_the_workers_that_agreed_on_its_source(tmp_path):
    """Under ``-n`` the process that writes the population runs no tests.

    Its source hash is therefore a fact about the controller's filesystem, and
    becomes a fact about the measured source only once the processes that did
    the executing say the same thing (#219).  This drives the real hook path
    -- each worker's ``workeroutput``, the controller's ``pytest_testnodedown``
    -- because the ordering between those and the terminal summary is exactly
    what a unit test of the aggregation cannot check.

    Before the fix the population's ``source_identity`` had no ``workers``
    field at all: it was one hash taken at the end, by the process that ran
    nothing.
    """

    pytest.importorskip("xdist")
    pytest.importorskip("torch")
    probe = _write_synthetic(tmp_path)
    surface = tmp_path / "surface.json"
    result = _run(
        [str(probe), "-q", "-p", "conftest", "-n", "2", "--dist", "worksteal",
         "--surface-json", str(surface)],
        CUDA_VISIBLE_DEVICES="",
    )
    out = result.stdout + result.stderr
    assert result.returncode == 0, out

    import json

    payload = json.loads(surface.read_text())
    identity = payload["source_identity"]
    assert payload["role"] == "population", payload
    assert identity["workers"] == {"gw0": "agrees", "gw1": "agrees"}, identity
    assert identity["verification"] == "verified", identity
    assert identity["measurement_span"]["agrees"] is True, identity

    # Each worker's own share carries its own entry-bound identity, and the
    # controller's hash is the one they agreed with.
    for worker in ("gw0", "gw1"):
        share = json.loads(
            (tmp_path / f"surface.{worker}.json").read_text())["source_identity"]
        assert share["sha256"] == identity["sha256"], (worker, share)
        # Bound, not sampled: the worker measured a span, not an instant.
        assert share["measurement_span"]["agrees"] is True, (worker, share)


def _worker_identity_run(tmp_path, mode):
    """One real ``-n 1`` xdist run with a staged worker-side identity."""

    import json

    pytest.importorskip("xdist")
    probe = _write_worker_identity_probe(tmp_path)
    surface = tmp_path / "surface.json"
    result = _run(
        [str(probe), "-q", "-p", "conftest", "-n", "1",
         "--surface-json", str(surface)],
        CUDA_VISIBLE_DEVICES="", TESSERA_WORKER_IDENTITY_PROBE=mode,
    )
    out = result.stdout + result.stderr
    assert result.returncode == 0, out + (
        "\n(this drives the repository's OWN source identity, so it needs a "
        "clean checkout: from a dirty worktree the entry identity is 'unknown' "
        "and the staged assertion above says which.)")
    assert "1 passed" in out, out
    payload = json.loads(surface.read_text())
    assert payload["role"] == "population", payload
    share = json.loads((tmp_path / "surface.gw0.json").read_text())
    assert share["role"] == "worker-share", share
    return payload["source_identity"], share["source_identity"]


def test_a_worker_whose_final_identity_refuses_is_not_reported_as_agreeing(tmp_path):
    """The publication ORDER, driven through real xdist (#291).

    The worker's final identity used to be written into ``workeroutput`` from
    ``_write_surface_json``, which pytest calls from the terminal reporter's
    ``pytest_sessionfinish`` wrapper *after it resumes*.  xdist's
    ``WorkerInteractor.pytest_sessionfinish`` is an inner wrapper that sends
    ``workerfinished`` when IT resumes, which is earlier -- so the controller
    read the entry seed ``pytest_sessionstart`` had put there, and a worker
    whose own share said ``unknown`` was published as agreeing.

    The staged substitution is one function, in the worker only: what its final
    ``measured_source`` returns.  Everything that carries that answer to the
    controller is the repository's own code, which is the point -- the defect
    was never in the aggregation, it was in when the aggregation was told.

    Before the fix::

        E       AssertionError: the controller published 'agrees' for a worker
        E       whose own final measurement refused: {'gw0': 'agrees'}
    """

    identity, share = _worker_identity_run(tmp_path, "refuses")

    assert identity["workers"].get("gw0") != "agrees", (
        "the controller published 'agrees' for a worker whose own final "
        f"measurement refused: {identity['workers']}")
    assert identity["verification"] == "unknown", identity
    assert identity["sha256"] is None, identity
    assert "gw0" in identity["reason"], identity
    # And the worker's own share says the same thing, so the two artefacts of
    # one run cannot be quoted against each other.
    assert share["verification"] == "unknown", share
    assert share["sha256"] is None, share
    assert share["reason"] in identity["workers"]["gw0"], identity
    assert share["reason"] in identity["reason"], identity


def test_a_worker_that_reports_only_its_entry_seed_is_refused_by_name(tmp_path):
    """An entry identity is a seed, not a measurement of the run.

    ``pytest_sessionstart`` publishes the entry identity so that a worker which
    never finishes is still distinguishable from one that never spoke.  It is
    not evidence about the tests that worker ran: it was taken before it ran
    any.  A controller that accepts it is accepting the very thing #291 is
    about, so the final, entry-BOUND identity is what counts and its absence is
    named.

    Staged by disabling the worker's finalisation entirely, which reproduces
    the pre-#291 wire exactly: only the session-start seed ever reaches the
    controller.

    Before the fix::

        E       AssertionError: the controller accepted an unbound entry
        E       identity: {'gw0': 'agrees'}
    """

    identity, _ = _worker_identity_run(tmp_path, "entry-only")

    assert identity["workers"].get("gw0") != "agrees", (
        f"the controller accepted an unbound entry identity: {identity['workers']}")
    assert "entry" in identity["workers"]["gw0"], identity
    assert identity["verification"] == "unknown", identity
    assert identity["sha256"] is None, identity
    assert "gw0" in identity["reason"], identity


def test_a_second_run_keeps_the_population_the_first_one_published(tmp_path):
    """A retry must not erase the measurement it is retrying.

    ``--surface-json`` names one path per arm, and the pool retries an action
    in place: an expired lease or a dead worker sends the same action back
    through a worker, which runs the suite again and writes the same filename.
    That happened here -- the population at
    ``20260904T025044/surface.x86.json`` (1389 passed / 1 failed) was replaced
    at 07:28:49Z by a retry reporting 1388/2, from a checkout that had moved in
    between.  Two populations, possibly of two trees, and the first was gone.

    Before this the last assertion read
    ``AssertionError: assert 0 == 1`` -- no superseded file, because the first
    one had been written over.
    """

    pytest.importorskip("torch")
    probe = _write_synthetic(tmp_path)
    surface = tmp_path / "surface.json"
    for _ in range(2):
        result = _run(
            [str(probe), "-q", "-p", "conftest", "--surface-json", str(surface)],
            CUDA_VISIBLE_DEVICES="",
        )
        assert result.returncode == 0, result.stdout + result.stderr

    import json

    # The plain name is always the newest, so nothing that reads it changes.
    assert json.loads(surface.read_text())["schema"] == "tessera.test_surface.v3"
    kept = sorted(tmp_path.glob("surface.superseded-*.json"))
    assert len(kept) == 1, sorted(p.name for p in tmp_path.iterdir())
    assert json.loads(kept[0].read_text())["counts"]["passed"] == 1
    assert "kept at" in (result.stdout + result.stderr)


def test_a_child_run_is_not_the_worker_that_launched_it(tmp_path):
    """``PYTEST_XDIST_WORKER`` is inherited; it never says who THIS run is.

    Under ``-n``, xdist sets that variable in each worker's environment, and
    every process a test starts from there inherits it.  A nested pytest is
    its own controller -- it has no ``workerinput`` -- so reading the variable
    made it file its whole run as ``surface.gw1.json`` and leave the path it
    was asked for empty.  That is the converse of the bug the shard fix
    closed, and it shipped inside the fix: the ``-n 8`` x86 population of
    ``82f0047`` on dl380g10 was 1536 passed / **5 failed** / 503 skipped, all
    five in this file, and the same commit run serially was green.

    Serial on purpose, and with no xdist needed: the point is a process that
    is NOT a worker but is told it is.

    Before this test::

        >       assert surface.exists(), sorted(p.name for p in tmp_path.iterdir())
        E       AssertionError: ['surface.gw1.json']
    """

    import json

    surface = tmp_path / "surface.json"
    ran = _run([STDLIB_ONLY_TEST, "-q", "--surface-json", str(surface)],
               CUDA_VISIBLE_DEVICES="", PYTEST_XDIST_WORKER="gw1")
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert surface.exists(), sorted(p.name for p in tmp_path.iterdir())
    payload = json.loads(surface.read_text())
    assert payload["role"] == "population", payload
    assert payload["worker_id"] is None, payload
