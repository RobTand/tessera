"""Exercise the production main parser/validator before its first device access."""
import argparse
import ast
import os
from pathlib import Path
import statistics
from types import SimpleNamespace

import pytest

from box_artifacts import ROOTS

ROOT = Path(__file__).resolve().parents[1]
A8SE = str(Path(ROOTS["shared_runs"].default) /
           "moe/glm53-a8-bf16menu-20260930/release/exported")

@pytest.fixture(autouse=True)
def preserve_runtime_mode(monkeypatch):
    monkeypatch.setenv("TESSERA_SERVE_MODE", os.environ.get("TESSERA_SERVE_MODE", "resident"))



class DeviceBoundaryReached(Exception):
    pass


def main_scope(*, stubbed=False):
    path = ROOT / 'experiments/t8r_speed/bench_t8r.py'
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body
             if (isinstance(n, ast.FunctionDef) and n.name in ('main', 'require_single_replay_options'))
             or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name)
                 and t.id in ('ARTIFACT', 'REPLAY_ARTIFACT') for t in n.targets))]
    def device(*args):
        raise DeviceBoundaryReached('argument admission reached actual main device boundary')
    scope = dict(argparse=argparse, os=os, _install_vllm_stubs=lambda: stubbed,
                 torch=SimpleNamespace(manual_seed=lambda seed: None, device=device))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    return scope


def options(tmp_path):
    return ['--out', str(tmp_path / 'out'), '--artifact', A8SE,
            '--groups', 'experts.R1024.L10', '--ms', '1,2048',
            '--no-graph', '--outputs-only']


def test_exact_output_screen_reaches_main_device_boundary(monkeypatch, tmp_path):
    monkeypatch.setattr('sys.argv', ['bench_t8r.py', *options(tmp_path)])
    with pytest.raises(DeviceBoundaryReached):
        main_scope()['main']()


@pytest.mark.parametrize('field,value', [
    ('--artifact', '/other-artifact'), ('--groups', 'all'), ('--groups', 'experts.R1024.L11'),
    ('--ms', '2048'), ('--ms', '1,2048,2049'), ('--routing', 'routing-dir'),
    ('--single-routing-file', 'routing.pt'), ('--input-manifest', 'readset.json'),
    ('--profile-native-file', 'native.so'),
])
def test_other_screen_inputs_refuse_before_device(monkeypatch, tmp_path, field, value):
    argv = options(tmp_path)
    if field in argv:
        argv[argv.index(field) + 1] = value
    else:
        argv += [field, value]
    monkeypatch.setattr('sys.argv', ['bench_t8r.py', *argv])
    with pytest.raises(ValueError):
        main_scope()['main']()


@pytest.mark.parametrize('remove', ['--outputs-only', '--no-graph'])
def test_timing_or_graph_cannot_use_screen_artifact_override(monkeypatch, tmp_path, remove):
    argv = options(tmp_path)
    argv.remove(remove)
    monkeypatch.setattr('sys.argv', ['bench_t8r.py', *argv])
    with pytest.raises(ValueError):
        main_scope()['main']()


def test_profile_cannot_use_output_screen(monkeypatch, tmp_path):
    monkeypatch.setattr('sys.argv', ['bench_t8r.py', *options(tmp_path), '--ncu'])
    with pytest.raises(SystemExit) as exc:
        main_scope()['main']()
    assert exc.value.code == 2


def test_screen_refuses_stubbed_runtime(monkeypatch, tmp_path):
    monkeypatch.setattr('sys.argv', ['bench_t8r.py', *options(tmp_path)])
    with pytest.raises(ValueError, match='stubbed'):
        main_scope(stubbed=True)['main']()


def test_default_benchmark_admission_is_unchanged(monkeypatch, tmp_path):
    monkeypatch.setattr('sys.argv', ['bench_t8r.py', '--out', str(tmp_path / 'out')])
    with pytest.raises(DeviceBoundaryReached):
        main_scope()['main']()


def test_finite_comparison_parser_exists_before_device(monkeypatch, tmp_path):
    # The AST-isolated main must resolve siblings as direct script execution does.
    monkeypatch.syspath_prepend(str(ROOT / "experiments/t8r_speed"))
    argv = ['--out', str(tmp_path / 'out'), '--comparison-protocol', 'missing.json',
            '--comparison-phase', 'numeric']
    monkeypatch.setattr('sys.argv', ['bench_t8r.py', *argv])
    # The old parser exits with an unknown-argument error; the new owner must
    # read the explicit protocol before touching a device.
    with pytest.raises(FileNotFoundError):
        main_scope()['main']()


def test_benchmark_import_does_not_advertise_a_missing_runtime():
    pytest.importorskip("torch")
    import subprocess
    import sys

    script = r"""
import importlib.abc
import importlib.util
import os
import sys

class MissingRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "vllm" or fullname.startswith("vllm."):
            raise ModuleNotFoundError("The runtime is absent for this control.")

sys.meta_path.insert(0, MissingRuntime())
import bench_class_dispatch
try:
    runtime = importlib.util.find_spec("vllm")
except ModuleNotFoundError:
    runtime = None
assert runtime is None
assert "vllm" not in sys.modules
assert "TESSERA_SERVE_MODE" not in os.environ
"""
    env = dict(os.environ)
    env.pop("TESSERA_SERVE_MODE", None)
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"),
        str(ROOT / "experiments/t8r_speed"), env.get("PYTHONPATH", "")))
    done = subprocess.run([sys.executable, "-c", script], env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr


# The existing measurement owner reports the conventional sample median.
def summarizer():
    path = ROOT/'experiments/t8r_speed/bench_t8r.py'
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='summarize')
    scope={'statistics':statistics}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),scope)
    return scope['summarize']


@pytest.mark.parametrize('samples,expected', [([3,1,2],2),([4,1,3,2],2.5),([2,1],1.5)])
def test_true_odd_and_even_sample_median(samples,expected):
    result=summarizer()(samples)
    assert result['median_ms']==expected
    assert result['n']==len(samples)
    assert result['min_ms']==min(samples)


def test_timing_samples_remain_available_in_execution_order():
    raw=[4.0,1.0,3.0,2.0]
    result=summarizer()(raw)
    assert result['raw_samples_ms']==raw
    assert result['raw_samples_ms'] is not raw


def polling_owner():
    import threading
    import time
    from types import SimpleNamespace
    path = ROOT/'experiments/t8r_speed/bench_t8r.py'
    tree = ast.parse(path.read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name=='PowerSampler')
    threads = []
    def thread(**kwargs):
        item = threading.Thread(**kwargs)
        threads.append(item)
        return item
    scope = {'threading': SimpleNamespace(Event=threading.Event, Thread=thread), 'time': time}
    exec(compile(ast.Module(body=[owner], type_ignores=[]), str(path), 'exec'), scope)
    sampler = scope['PowerSampler'].__new__(scope['PowerSampler'])
    sampler.source = 'unit-fixture-not-device-evidence'
    sampler.observation = lambda **kw: {'unix': time.time(), 'sm_clock_mhz': 2000,
                                       'temperature_c': 60, 'throttle_reason_mask': 0}
    return sampler, threads


def test_repeatability_polling_is_explicitly_clock_unqualified_and_keeps_outliers():
    sampler, threads = polling_owner()
    raw = [20.0]*29+[2000.0]
    result, observations = sampler.observe_while(lambda: raw)
    assert result is raw
    assert len(observations['observations']) >= 2
    assert observations['requested_poll_interval_s'] == 0.1
    assert observations['clock_status'].startswith('unqualified_reported_host_polled')
    assert observations['thermal_policy'].endswith('no_result_based_filtering')
    assert not any(thread.is_alive() for thread in threads)
    assert summarizer()(result)['raw_samples_ms'] == raw


def test_repeatability_polling_owner_stops_on_work_failure():
    sampler, threads = polling_owner()
    def failed():
        raise RuntimeError('injected work failure')
    with pytest.raises(RuntimeError, match='injected work failure'):
        sampler.observe_while(failed)
    assert threads and not any(thread.is_alive() for thread in threads)


def test_repeatability_conditioning_uses_both_resident_arms_without_profiling():
    import time
    from types import SimpleNamespace
    path = ROOT/'experiments/t8r_speed/bench_t8r.py'
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name=='condition_repeatability')
    order = []
    arms = {arm: (lambda *xa, arm=arm: order.append(arm),) for arm in ('legacy', 'piece_major')}
    sampler, _ = polling_owner()
    scope = {'time': time, 'torch': SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None))}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
    result = scope['condition_repeatability'](arms, (), sampler, 0.001)
    assert order and order == ['legacy','piece_major']*(len(order)//2)
    assert result['calls_by_arm']['legacy'] == result['calls_by_arm']['piece_major']
    assert result['seconds'] >= 0.001
    assert result['scope'].endswith('not thermal equilibration proof')


@pytest.mark.parametrize('failure_at', [1, 2])
def test_repeatability_retains_events_on_boundary_observation_failure(failure_at):
    sampler, threads = polling_owner()
    count = 0
    def observation(**kwargs):
        nonlocal count
        count += 1
        if count == failure_at:
            raise RuntimeError('injected boundary observer failure')
        return {'unix': 1.0, 'temperature_c': 60}
    sampler.observation = observation
    raw = [1.0]*30
    result, captured = sampler.observe_while(lambda: raw)
    assert result is raw
    assert any('injected boundary observer failure' in row.get('observation_error','')
               for row in captured['observations'])
    assert captured['clock_status'].startswith('unqualified')
    assert not any(thread.is_alive() for thread in threads)
