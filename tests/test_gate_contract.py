"""Gate budget, workflow and Bazel runner contracts."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


MODULES = {
    'gate_evidence': ROOT / 'tools/ci/gate_evidence.py',
    'gate_policy': ROOT / 'tools/ci/gate_policy.py',
}


def load(name):
    spec = importlib.util.spec_from_file_location(name, MODULES[name])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def committed(root, table):
    """Commit `table` as the budget table of the repository at `root`, and return the table's path."""
    path = root / 'tools/ci/gate_budget.json'
    if not path.exists():
        subprocess.run(['git', 'init', '-q', str(root)], check=True)
        path.parent.mkdir(parents=True)
    path.write_text(json.dumps(table))
    subprocess.run(['git', 'add', '.'], cwd=root, check=True)
    subprocess.run(['git', '-c', 'user.name=test', '-c', 'user.email=test@example.invalid',
                    'commit', '-qm', 'base'], cwd=root, check=True)
    return path


@pytest.mark.parametrize('more', [{'seconds': 21}, {'slow': {'old::test': 31}},
                                  {'slow': {'old::test': 30, 'new::test': 30}}])
def test_budget_cannot_grow_against_base(tmp_path, monkeypatch, more):
    """No growth has an exception: the names that pinned the one recalibration (#3017) admit nothing."""
    policy = load('gate_policy')
    base = {'seconds': 20, 'slow': {'old::test': 30}}
    path = committed(tmp_path, base)
    path.write_text(json.dumps({**base, **more}))
    monkeypatch.setattr(policy, 'RECALIBRATION', tuple(
        hashlib.sha256(json.dumps(table).encode()).hexdigest() for table in (base, {**base, **more})), raising=False)
    monkeypatch.setattr(policy, 'RECALIBRATION_BASE', subprocess.run(
        ['git', 'rev-parse', 'HEAD'], cwd=tmp_path, capture_output=True, text=True, check=True).stdout.strip(),
        raising=False)
    with pytest.raises(policy.gate_budget.BudgetFailure, match='may not grow'):
        policy.budget_policy(tmp_path, 'HEAD')


def test_budget_tolerance_and_measurement_mode(tmp_path):
    runner = load('gate_policy').gate_budget
    assert runner.BUDGET_ENFORCEMENT_TOLERANCE == 1.5
    junit = tmp_path / 'junit.xml'
    junit.write_text('<testsuite><testcase file="tests/test_a.py" classname="tests.test_a" '
                     'name="test_one" time="31" /></testsuite>')
    rows = runner._budget_timings(junit, ['tests/test_a.py'], {'seconds': 20, 'slow': {}})
    assert rows == [{'nodeid': 'tests/test_a.py::test_one', 'seconds': 31, 'budget_seconds': 20}]


def test_workflow_keeps_boundary_proofs_and_branch_check_separate():
    text = (ROOT / '.github/workflows/ci.yml').read_text()
    assert 'name: branch rule' in text
    assert '--dist worksteal' in text
    for proof in ('byte-layer modules import without torch', 'an empty denylist must refuse',
                  'the wheel and the sdist ship', 'boundary allowlists only shrink'):
        assert proof in text
    gate = (ROOT / '.github/workflows/gate.yml').read_text()
    assert 'types: [opened, synchronize, reopened]' in gate
    assert 'name: pr-gate' in gate and 'name: gate' in gate
    assert 'self-hosted' not in gate
    # Every Bazel test runs with no CUDA device, as hosted shards did.
    assert 'test --test_env=CUDA_VISIBLE_DEVICES=\n' in (ROOT / '.bazelrc').read_text()


def test_artifact_secrets_are_step_scoped_and_required():
    text = (ROOT / '.github/workflows/gate.yml').read_text()
    assert 'secrets.MERGIFY_TOKEN' not in text
    for line in text.splitlines():
        if 'secrets.BUILDBUDDY_API_KEY' in line:
            assert line.startswith('          ') and not line.startswith('           ')
    scans = [step for step in re.split(r'\n      - ', text) if 'id: artifact_scan\n' in step]
    assert len(scans) == 2
    for step in scans:
        assert '        env:\n' in step
        assert 'BUILDBUDDY_API_KEY: ${{ secrets.BUILDBUDDY_API_KEY }}' in step
        assert '--require BUILDBUDDY_API_KEY' in step


def test_fork_prs_skip_artifact_scans_and_uploads_with_a_reason():
    text = (ROOT / '.github/workflows/gate.yml').read_text()
    steps = re.split(r'\n      - ', text)
    same_repo = 'github.event.pull_request.head.repo.full_name == github.repository'
    fork_repo = 'github.event.pull_request.head.repo.full_name != github.repository'
    for step in steps:
        if 'id: artifact_scan\n' in step or 'actions/upload-artifact@' in step:
            condition = next(line for line in step.splitlines() if line.strip().startswith('if:'))
            assert same_repo in condition
            assert "github.event_name != 'pull_request'" in condition
        if 'fork PR: no secrets, artifact upload skipped' in step:
            condition = next(line for line in step.splitlines() if line.strip().startswith('if:'))
            assert fork_repo in condition
    assert text.count('fork PR: no secrets, artifact upload skipped') == 2


def install_unrequested_plugin(root):
    dist = root / 'unrequested-1.dist-info'
    dist.mkdir()
    (dist / 'METADATA').write_text('Name: unrequested\nVersion: 1\n')
    (dist / 'entry_points.txt').write_text('[pytest11]\nunrequested = unrequested\n')
    (root / 'unrequested.py').write_text("raise AssertionError('unrequested pytest11 plugin loaded')")


@pytest.mark.parametrize('name, expected', [
    ('test_cpu[value]@test_matched_reach', 'test_cpu[value]'),
    ('test_cpu[email@test_matched_reach]', 'test_cpu[email@test_matched_reach]'),
])
def test_grouped_junit_keeps_exact_budget_and_evidence_identity(tmp_path, name, expected):
    filename = 'tests/test_matched_reach.py'
    nodeid = filename + '::' + expected
    junit = tmp_path / 'junit.xml'
    junit.write_text('<testsuite><testcase file="' + filename + '" '
                     'classname="tests.test_matched_reach" name="' + name + '" '
                     'time="177" /></testsuite>')
    runner = load('gate_policy').gate_budget
    assert runner._budget_timings(junit, [filename], {'seconds': 20, 'slow': {nodeid: 100}}) == [
        {'nodeid': nodeid, 'seconds': 177, 'budget_seconds': 100}]
    assert list(load('gate_evidence').cases(junit))[0]['nodeid'] == nodeid


def collect(tmp_path, source, timeouts, *options, deselect=()):
    (tmp_path/'tests').mkdir(exist_ok=True)
    (tmp_path/'tests/test_a.py').write_text(source)
    env = dict(os.environ, PYTHONPATH=str(ROOT/'tools/ci'), PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
               GATE_COLLECTION_DIR=str(tmp_path/'collection'),
               GATE_ASSIGNED_FILES=json.dumps(['tests/test_a.py']), GATE_DESELECT=json.dumps(deselect),
               GATE_TEST_TIMEOUTS=json.dumps(timeouts))
    return subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'gate_collect', '-p', 'pytest_timeout',
                           '--timeout=300', '--rootdir', str(tmp_path), str(tmp_path/'tests'), *options],
                          cwd=tmp_path, env=env, capture_output=True, text=True)


def test_collector_applies_the_measured_timeout_to_the_exact_node(tmp_path):
    result = collect(tmp_path, 'def test_slow(request):\n'
                     '    assert request.node.get_closest_marker("timeout").args == (535.5,)\n'
                     'def test_ordinary(request):\n'
                     '    assert request.node.get_closest_marker("timeout") is None\n',
                     {'tests/test_a.py::test_slow': 535.5})
    assert result.returncode == 0, result.stdout + result.stderr


def test_collector_refuses_a_slow_budget_that_is_no_collected_node(tmp_path):
    source = ('import pytest\n@pytest.mark.parametrize("anchor", ["reference"])\n'
              'def test_slow(anchor): pass\ndef test_other(): pass\n')
    exact = 'tests/test_a.py::test_slow[reference]'
    # The collector compares with the nodes before it removes other shards and quarantined nodes.
    for options, deselect in [((), []), (('--gate-shard', '0', '2'), []), (('--gate-shard', '1', '2'), []), ((), [exact])]:
        result = collect(tmp_path, source, {exact: 300}, *options, deselect=deselect)
        assert result.returncode == 0, result.stdout + result.stderr
    for stale in ('tests/test_a.py::test_slow', 'tests/test_a.py::test_slow[runtime]', 'tests/test_a.py::test_gone'):
        result = collect(tmp_path, source, {exact: 300, stale: 300})
        assert result.returncode == 4, result.stdout + result.stderr
        assert 'slow budget is not an exact collected node: ' + stale in result.stderr
    # A torch file collects no test in the bytes lane. That lane cannot tell a stale key from a live one.
    result = collect(tmp_path, 'import pytest\npytest.importorskip("no_such_package_3006")\n' + source, {exact: 300})
    assert result.returncode == 5 and 'slow budget' not in result.stderr, result.stdout + result.stderr


def run_bazel_probe(root, private, path, *, expected=0, slow=None, **extra):
    import python_runner

    private.mkdir()
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('GATE_', 'TS_', 'TEST_', 'PYTEST_', 'XML_OUTPUT_'))}
    env.update(TEST_TMPDIR=str(private), PYTHONPATH=str(ROOT / 'tools/ci'), **extra)
    result = subprocess.run([sys.executable, python_runner.__file__, path, 'torch',
                             '--budget=' + json.dumps({'seconds': 300, 'slow': slow or {}})], cwd=root, env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == expected, result.stdout + result.stderr
    if expected == 0:
        return json.loads((private / 'inventory.json').read_text())['nodes']
    return result.stderr


@pytest.fixture
def probe_project(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'tools/bazel'))
    tests = tmp_path / 'tests'
    tests.mkdir()
    (tests / 'conftest.py').write_text("""import atexit
import json
import os
from pathlib import Path
import pytest

def pytest_addoption(parser):
    parser.addoption('--surface-json')

def pytest_sessionfinish(session):
    if status := os.environ.get('PROBE_SESSION_EXIT'):
        session.exitstatus = int(status)
        atexit.register(os._exit, int(os.environ.get('PROBE_PROCESS_EXIT', '0')))
    if path := session.config.getoption('--surface-json'):
        Path(path).write_text(json.dumps({
            'schema': 'tessera.test_surface.v3', 'role': 'population',
            'counts': {'failed': 0, 'error': int(os.environ.get('PROBE_ERRORS', '0'))},
        }))

def pytest_unconfigure(config):
    if os.environ.get('PROBE_LATE_FAILURE'):
        atexit.register(os._exit, 0)
        raise RuntimeError('deliberate late pytest failure')
    if os.environ.get('PROBE_JUNIT_FAILURE'):
        Path(config.getoption('--junitxml')).write_text(
            '<testsuite><testcase file="tests/test_probe.py" classname="tests.test_probe" '
            'name="test_pass" time="0"><failure/></testcase></testsuite>')
    if report := os.environ.get('PROBE_JUNIT'):
        Path(config.getoption('--junitxml')).write_text(report)

def record(name, config):
    shard = Path(config.getini('cache_dir')).parent.name
    with Path('events').open('a') as log:
        print(name, getattr(config, 'workerinput', {}).get('workerid', shard), file=log)

def pytest_runtest_call(item):
    grouped_free = item.name.startswith('test_free') and item.get_closest_marker('xdist_group')
    record(item.name + ('_grouped' if grouped_free else ''), item.config)

@pytest.fixture(scope='module')
def alpha(pytestconfig):
    record('alpha', pytestconfig)

@pytest.fixture(scope='module')
def bravo(pytestconfig):
    record('bravo', pytestconfig)

@pytest.fixture(scope='module')
def charlie(pytestconfig):
    record('charlie', pytestconfig)

@pytest.fixture(scope='module')
def shadow():
    raise AssertionError('shadowed fixture built')
""")
    return tests / 'test_probe.py'


@pytest.mark.parametrize('scheduler', ['bazel', 'xdist'])
def test_module_fixture_components_run_once_per_owner(tmp_path, probe_project, scheduler):
    probe_project.write_text("""import pytest

@pytest.fixture
def alpha(alpha):
    return alpha

@pytest.fixture
def shadow():
    pass

@pytest.fixture
def indirect(alpha):
    raise AssertionError('direct parameter shadowed this fixture')

@pytest.fixture(scope='session', autouse=True)
def session_only():
    pass

def test_alpha(alpha): pass
def test_bravo(bravo): pass
@pytest.mark.xdist_group(name='bridge')
def test_bridge(alpha, bravo): pass
def test_charlie(charlie): pass
def test_charlie_again(charlie): pass
@pytest.mark.parametrize('indirect', [0, 1])
def test_free(shadow, indirect): pass
""")
    path = probe_project.relative_to(tmp_path).as_posix()
    connected = ['alpha', 'bravo', 'test_alpha', 'test_bravo', 'test_bridge']
    separate = ['charlie', 'test_charlie', 'test_charlie_again']
    free = ['test_free[0]', 'test_free[1]']
    expected = connected + separate + free
    if scheduler == 'bazel':
        nodes = []
        for i in range(2):
            private = tmp_path / str(i)
            nodes.extend(run_bazel_probe(tmp_path, private, path, TEST_TOTAL_SHARDS='2',
                         TEST_SHARD_INDEX=str(i), TEST_SHARD_STATUS_FILE=str(private / 'status')))
            assert (private / 'status').exists()
            # Each shard counts the components of the whole file: two fixture groups and two free tests.
            assert json.loads((private / 'inventory.json').read_text())['component_count'] == 4
        assert sorted(nodes) == sorted(path + '::' + n for n in expected if n.startswith('test_'))
    else:
        env = dict(os.environ, PYTHONPATH=str(ROOT / 'tools/ci'), GATE_ASSIGNED_FILES=json.dumps([path]),
                   GATE_DESELECT='[]', GATE_TEST_TIMEOUTS='{}', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
        result = subprocess.run([sys.executable, '-m', 'pytest', '-p', 'xdist.plugin', '-p', 'gate_collect',
                                 '-n', '2', '--dist=loadgroup', '--no-loadscope-reorder', path],
                                cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
    events = [line.split() for line in (tmp_path / 'events').read_text().splitlines()]
    owners = dict(events)
    assert {owners[name] for name in connected} == {owners['alpha']}
    assert {owners[name] for name in separate} == {owners['charlie']}
    assert owners['alpha'] != owners['charlie']
    assert sorted(name for name, _ in events) == sorted(expected)
    if scheduler == 'bazel':
        assert owners[free[0]] != owners[free[1]]


def test_bazel_loads_only_the_required_pytest_plugins(tmp_path, probe_project):
    install_unrequested_plugin(tmp_path)
    probe_project.write_text("""import sys
import pytest

@pytest.mark.xdist_group(name='parallel')
def test_plugins(pytestconfig):
    assert pytestconfig.getoption('timeout') == 300
    assert 'xdist.plugin' not in sys.modules
""")
    path = probe_project.relative_to(tmp_path).as_posix()
    nodes = run_bazel_probe(tmp_path, tmp_path / 'action', path, PYTEST_ADDOPTS='--strict-markers')
    assert nodes == {path + '::test_plugins': 'passed'}
    assert json.loads((tmp_path / 'action/inventory.json').read_text())['component_count'] == 1


def test_a_nested_collection_keeps_the_component_count_of_the_runner(tmp_path, probe_project):
    """A test can start its own gate collection, as this file does. The inventory holds the runner's count."""
    probe_project.write_text("""import os, subprocess, sys

def test_outer(tmp_path):
    (tmp_path / 'test_inner.py').write_text('def test_a(): pass\\ndef test_b(): pass\\n')
    env = dict(os.environ, GATE_ASSIGNED_FILES='["test_inner.py"]', GATE_DESELECT='[]', GATE_TEST_TIMEOUTS='{}')
    subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'gate_collect', '--rootdir', str(tmp_path),
                    str(tmp_path)], cwd=tmp_path, env=env, check=True)
""")
    run_bazel_probe(tmp_path, tmp_path / 'action', probe_project.relative_to(tmp_path).as_posix())
    assert json.loads((tmp_path / 'action/inventory.json').read_text())['component_count'] == 1


def test_bazel_runner_gives_each_slow_node_its_allowance_above_the_default_kill_line(tmp_path, probe_project):
    probe_project.write_text(
        'import pytest\n'
        '@pytest.mark.parametrize("budget, kill", [(100, 300), (200, 300), (357, 535.5)])\n'
        'def test_slow(request, budget, kill):\n'
        '    assert request.node.get_closest_marker("timeout").args == (kill,)\n'
        'def test_ordinary(request):\n'
        '    assert request.node.get_closest_marker("timeout") is None\n')
    path = probe_project.relative_to(tmp_path).as_posix()
    slow = {f'{path}::test_slow[{budget}-{kill}]': budget for budget, kill in [(100, 300), (200, 300), (357, 535.5)]}
    assert list(run_bazel_probe(tmp_path, tmp_path / 'action', path, slow=slow).values()) == ['passed'] * 4
    # A key below the default kill line also reaches the collector, which refuses it when it is stale.
    refusal = run_bazel_probe(tmp_path, tmp_path / 'stale', path, expected=4, slow={path + '::test_slow[100]': 100})
    assert 'slow budget is not an exact collected node: ' + path + '::test_slow[100]' in refusal


def test_bazel_runner_checks_surface_when_junit_and_exit_pass(tmp_path, probe_project):
    probe_project.write_text('def test_pass(): pass\n')
    path = probe_project.relative_to(tmp_path).as_posix()
    run_bazel_probe(tmp_path, tmp_path / 'clean', path)
    run_bazel_probe(tmp_path, tmp_path / 'error', path, expected=1, PROBE_ERRORS='1')


def test_bazel_runner_requires_the_final_pytest_session_status(tmp_path, probe_project):
    probe_project.write_text('def test_pass(): pass\n')
    path = probe_project.relative_to(tmp_path).as_posix()
    run_bazel_probe(tmp_path, tmp_path / 'clean', path)
    run_bazel_probe(tmp_path, tmp_path / 'usage-error', path, expected=4, PROBE_SESSION_EXIT='4')


def test_bazel_runner_rejects_a_masked_unconfigure_failure(tmp_path, probe_project):
    probe_project.write_text('def test_pass(): pass\n')
    path = probe_project.relative_to(tmp_path).as_posix()
    run_bazel_probe(tmp_path, tmp_path / 'late', path, expected=2, PROBE_LATE_FAILURE='1')


def test_bazel_runner_reports_failure_in_junit_for_exit_five(tmp_path, probe_project):
    probe_project.write_text('def test_pass(): pass\n')
    path = probe_project.relative_to(tmp_path).as_posix()
    junit = tmp_path / 'public.xml'
    run_bazel_probe(tmp_path, tmp_path / 'empty', path, expected=1, PROBE_SESSION_EXIT='5',
                    PROBE_PROCESS_EXIT='5', PROBE_JUNIT_FAILURE='1', XML_OUTPUT_FILE=str(junit))
    assert '<failure' in junit.read_text()


def test_bazel_runner_rejects_executed_cases_for_exit_five(tmp_path, probe_project):
    probe_project.write_text('def test_pass(): pass\n')
    path = probe_project.relative_to(tmp_path).as_posix()
    skipped = ('<testsuite><testcase file="tests/test_probe.py" classname="tests.test_probe" '
               'name="test_pass" time="0"><skipped/></testcase></testsuite>')
    run_bazel_probe(tmp_path, tmp_path / 'false-skip', path, expected=5, PROBE_SESSION_EXIT='5',
                    PROBE_PROCESS_EXIT='5', PROBE_JUNIT=skipped)
    probe_project.write_text('import pytest\npytest.skip("unsupported device", allow_module_level=True)\n')
    assert run_bazel_probe(tmp_path, tmp_path / 'skip-only', path, PROBE_JUNIT=skipped) == {
        path + '::test_pass': 'skipped'}
    probe_project.write_text('def test_pass(): pass\n')
    run_bazel_probe(tmp_path, tmp_path / 'executed', path, expected=2,
                    PROBE_SESSION_EXIT='5', PROBE_PROCESS_EXIT='5')


@pytest.mark.parametrize('report', ['<testsuite>', '<?xml version="1.0" encoding="invalid-encoding"?><testsuite/>'])
def test_bazel_runner_publishes_valid_xml_when_pytest_junit_is_unreadable(tmp_path, probe_project, report):
    import xml.etree.ElementTree as ET

    probe_project.write_text('def test_pass(): pass\n')
    path = probe_project.relative_to(tmp_path).as_posix()
    junit = tmp_path / 'public.xml'
    run_bazel_probe(tmp_path, tmp_path / 'truncated', path, expected=2,
                    PROBE_JUNIT=report, XML_OUTPUT_FILE=str(junit))
    assert ET.parse(junit).find('.//testcase/error') is not None


@pytest.mark.parametrize('scheduler', ['bazel', 'xdist'])
def test_explicit_xdist_group_stays_united_across_fixture_components(tmp_path, probe_project, scheduler):
    probe_project.write_text("""import pytest

@pytest.mark.xdist_group(name='joined')
def test_with_alpha(alpha): pass

@pytest.mark.xdist_group(name='joined')
def test_with_charlie(charlie): pass

@pytest.mark.xdist_group(name='joined')
def test_plain(): pass

def test_other(bravo): pass
""")
    path = probe_project.relative_to(tmp_path).as_posix()
    joined = ['alpha', 'charlie', 'test_with_alpha', 'test_with_charlie', 'test_plain']
    other = ['bravo', 'test_other']
    if scheduler == 'bazel':
        for i in range(2):
            private = tmp_path / str(i)
            run_bazel_probe(tmp_path, private, path, TEST_TOTAL_SHARDS='2',
                            TEST_SHARD_INDEX=str(i), TEST_SHARD_STATUS_FILE=str(private / 'status'))
    else:
        env = dict(os.environ, PYTHONPATH=str(ROOT / 'tools/ci'), GATE_ASSIGNED_FILES=json.dumps([path]),
                   GATE_DESELECT='[]', GATE_TEST_TIMEOUTS='{}', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
        result = subprocess.run([sys.executable, '-m', 'pytest', '-p', 'xdist.plugin', '-p', 'gate_collect',
                                 '-n', '2', '--dist=loadgroup', '--no-loadscope-reorder', path],
                                cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
    events = [line.split() for line in (tmp_path / 'events').read_text().splitlines()]
    owners = dict(events)
    assert {owners[name] for name in joined} == {owners['test_plain']}, events
    assert {owners[name] for name in other} == {owners['bravo']}, events
    assert owners['test_plain'] != owners['bravo'], events
    assert sorted(name for name, _ in events) == sorted(joined + other)
