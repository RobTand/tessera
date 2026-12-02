"""Hosted gate coverage, identity and retry contracts."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


MODULES = {
    'gate_actions': ROOT / 'tools/ci/gate_actions.py',
    'gate_evidence': ROOT / 'tools/ci/gate_evidence.py',
    'gate_run': ROOT / 'tools/ci/gate_run.py',
}


def load(name):
    spec = importlib.util.spec_from_file_location(name, MODULES[name])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture_plan():
    return {'population': {'version': 'cpu-v1'}, 'base_sha': 'base', 'head_sha': 'head',
            'mode': 'full', 'selected': [{'lane': 'bytes', 'path': 'tests/test_a.py'},
                                         {'lane': 'torch', 'path': 'tests/test_a.py'}]}


def verdict(plan, lane, value, code):
    return {**{k: plan[k] for k in ('base_sha', 'head_sha', 'mode')},
            'population_version': 'cpu-v1', 'lane': lane, 'files': ['tests/test_a.py'],
            'verdict': value, 'pytest_exit_code': code, 'pytest_session_exit_code': code,
            'budget': {'status': 'pass'},
            'boundary': {'status': 'pass'}, 'collection': {'status': 'pass'}, 'surface': {
                'schema': 'tessera.test_surface.v3', 'role': 'population', 'cuda': False,
                'counts': {'failed': 0, 'error': 0},
                                                     'cuda_surface': {'executed': 0}, 'not_collected': [], 'device': 'torch 2.11 reports no CUDA device'}}


def test_failures_are_final_and_only_missing_verdicts_retry():
    actions = load('gate_actions')
    plan = fixture_plan()
    assignments = [{'index': i, 'lane': lane, 'files': ['tests/test_a.py']}
                   for i, lane in enumerate(('bytes', 'torch'))]
    attempts = {1: {0: verdict(plan, 'bytes', 'fail', 1)},
                2: {0: verdict(plan, 'bytes', 'pass', 0),
                    1: verdict(plan, 'torch', 'pass', 0)}}
    result = actions.assess_attempts(plan, assignments, attempts)
    assert result['retry_indices'] == [1]
    assert result['failed_indices'] == [0]
    assert result['exit_code'] == 1


def test_foreign_lane_verdict_cannot_certify_coverage():
    actions = load('gate_actions')
    plan = fixture_plan()
    assignments = [{'index': i, 'lane': lane, 'files': ['tests/test_a.py']}
                   for i, lane in enumerate(('bytes', 'torch'))]
    result = actions.assess_attempts(plan, assignments,
        {1: {i: verdict(plan, 'torch', 'pass', 0) for i in (0, 1)}})
    assert result['exit_code'] == 75
    assert result['retry_indices'] == [0]


@pytest.mark.parametrize('config', [{'seconds': 21, 'slow': {}},
                                   {'seconds': 20, 'slow': {'new::test': 30}}])
def test_budget_cannot_grow_against_base(tmp_path, config):
    runner = load('gate_run')
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    path = tmp_path / 'tools/ci/gate_budget.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'seconds': 20, 'slow': {}}))
    subprocess.run(['git', 'add', '.'], cwd=tmp_path, check=True)
    subprocess.run(['git', '-c', 'user.name=test', '-c', 'user.email=test@example.invalid',
                    'commit', '-qm', 'base'], cwd=tmp_path, check=True)
    path.write_text(json.dumps(config))
    with pytest.raises(runner.BudgetFailure, match='may not grow'):
        runner._budget_policy(tmp_path, 'HEAD')


def test_budget_tolerance_and_measurement_mode(tmp_path):
    runner = load('gate_run')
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


@pytest.mark.parametrize('grouped', [True, False])
def test_gate_builds_a_module_fixture_once_across_workers(tmp_path, monkeypatch, grouped):
    install_unrequested_plugin(tmp_path)
    monkeypatch.delenv('PYTEST_DISABLE_PLUGIN_AUTOLOAD', raising=False)
    runner = load('gate_run')
    tests = tmp_path / 'tests'
    tests.mkdir()
    (tests / 'conftest.py').write_text(
        'from pathlib import Path\n'
        'def pytest_addoption(parser): parser.addoption("--surface-json")\n'
        'def pytest_sessionfinish(session):\n'
        '    if not hasattr(session.config, "workerinput"):\n'
        '        Path(session.config.getoption("--surface-json")).write_text('
        + repr(json.dumps({'schema': 'tessera.test_surface.v3', 'role': 'population',
                           'cuda': False, 'cuda_surface': {'executed': 0}, 'not_collected': [],
                           'device': 'torch CPU', 'skip_reasons': {},
                           'counts': {'passed': 16, 'failed': 0, 'error': 0}})) + ')\n')
    marker = tmp_path / 'fixture-builds.txt'
    (tests / 'test_shared.py').write_text(
        'import pathlib, pytest, time\n'
        '@pytest.fixture(scope="module")\n'
        'def shared():\n'
        f'    with pathlib.Path({str(marker)!r}).open("a") as log: log.write("build\\n")\n'
        '    return 1\n'
        + ('@pytest.mark.xdist_group(name="test_shared")\n' if grouped else '')
        + '@pytest.mark.parametrize("case", range(8))\n'
        'def test_consumer(shared, case): assert shared == 1\n'
        '@pytest.mark.parametrize("case", range(8))\n'
        'def test_independent(case, worker_id):\n'
        f'    ready = pathlib.Path({str(tmp_path)!r}) / ("independent-" + worker_id + ".ready")\n'
        '    ready.touch()\n'
        '    deadline = time.monotonic() + 10\n'
        '    while len(list(ready.parent.glob("independent-*.ready"))) < 2:\n'
        '        assert time.monotonic() < deadline, "Independent cases did not reach both workers"\n'
        '        time.sleep(.01)\n'
        f'    with pathlib.Path({str(marker.with_name("independent-workers.txt"))!r}).open("a") as log: log.write(worker_id+"\\n")\n')
    monkeypatch.setattr(runner, '_budget_policy', lambda *args: {'seconds': 20, 'slow': {}, 'enforce': True})
    output = tmp_path / 'output'
    output.mkdir()
    plan = {'mode': 'full', 'base_sha': 'base', 'head_sha': 'head',
            'population': {'version': 'fixture-regression'},
            'selected': [{'lane': 'torch', 'path': 'tests/test_shared.py', 'estimated_seconds': 1}]}
    code = runner.run_plan(plan, root=tmp_path, output=output / 'result.json',
                           junit=output / 'junit.xml', workers=2, affinity={0, 1})
    assert code == 0
    assert json.loads((output / 'result.json').read_text())['schema'] == 'tessera.gate_result.v2'
    assert marker.read_text().splitlines() == ['build']
    assert len(set(marker.with_name('independent-workers.txt').read_text().splitlines())) == 2


def test_file_scheduler_preserves_the_duration_order(tmp_path, monkeypatch):
    runner = load('gate_run')
    monkeypatch.setattr(runner, '_budget_policy', lambda *args: {'seconds': 20, 'slow': {}})
    commands = []
    def capture(command, **kwargs):
        commands.append((command, json.loads(kwargs['env']['GATE_ASSIGNED_FILES'])))
        return SimpleNamespace(returncode=3)
    plan = {'selected': [{'lane': 'torch', 'path': 'tests/test_short.py', 'estimated_seconds': 1},
                         {'lane': 'torch', 'path': 'tests/test_long.py', 'estimated_seconds': 30}]}
    assert runner.run_plan(plan, root=tmp_path, output=tmp_path / 'result.json',
                           junit=tmp_path / 'junit.xml', execute=capture, affinity={0, 1}) == 75
    command, files = commands[0]
    assert files == ['tests/test_long.py', 'tests/test_short.py']
    assert '--no-loadscope-reorder' in command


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
    runner = load('gate_run')
    assert runner._budget_timings(junit, [filename], {'seconds': 20, 'slow': {nodeid: 100}}) == [
        {'nodeid': nodeid, 'seconds': 177, 'budget_seconds': 100}]
    assert list(load('gate_evidence').cases(junit))[0]['nodeid'] == nodeid


def test_runner_preserves_a_measured_exception_above_the_global_timeout(tmp_path, monkeypatch):
    runner = load('gate_run')
    monkeypatch.setattr(runner, '_budget_policy', lambda *args: {
        'seconds': 80, 'slow': {'tests/test_a.py::test_slow': 357}, 'enforce': True})
    seen = []
    def capture(command, **kwargs):
        seen.append(kwargs['env'])
        assert json.loads(kwargs['env'].get('GATE_TEST_TIMEOUTS', '{}')) == {
            'tests/test_a.py::test_slow': 535.5}
        raise RuntimeError('stop after checking the actual pytest environment')
    assert runner.run_plan(fixture_plan(), root=tmp_path, output=tmp_path/'result.json',
                           junit=tmp_path/'junit.xml', workers=1, lane='torch',
                           execute=capture, affinity={0}) == 75
    assert len(seen) == 1


def test_collector_applies_the_measured_timeout_to_the_exact_node(tmp_path):
    (tmp_path/'tests').mkdir()
    (tmp_path/'tests/test_a.py').write_text(
        'def test_slow(request):\n'
        '    assert request.node.get_closest_marker("timeout").args == (535.5,)\n'
        'def test_ordinary(request):\n'
        '    assert request.node.get_closest_marker("timeout") is None\n')
    env = dict(os.environ, PYTHONPATH=str(ROOT/'tools/ci'), PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
               GATE_COLLECTION_DIR=str(tmp_path/'collection'),
               GATE_ASSIGNED_FILES=json.dumps(['tests/test_a.py']), GATE_DESELECT='[]',
               GATE_TEST_TIMEOUTS=json.dumps({'tests/test_a.py::test_slow':535.5}))
    result = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'gate_collect', '-p', 'pytest_timeout',
                             '--timeout=300', '--rootdir', str(tmp_path), str(tmp_path/'tests')],
                            cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('seconds', [21, 31, 10000])
@pytest.mark.parametrize('failure', ['', '<failure>assertion</failure>', '<error>hard timeout</error>'])
def test_budget_overruns_warn_without_changing_test_verdict(tmp_path, monkeypatch, seconds, failure):
    runner = load('gate_run')
    monkeypatch.setattr(runner, '_budget_policy', lambda *args: {
        'seconds': 20, 'slow': {}, 'enforce': True})
    monkeypatch.setattr(runner, 'collection_coverage', lambda *args: {'status': 'pass'})
    summary = tmp_path / 'summary.md'
    monkeypatch.setenv('GITHUB_STEP_SUMMARY', str(summary))
    junit = tmp_path / 'junit.xml'
    calls = []

    def execute(command, **kwargs):
        calls.append(command)
        outputs = dict(arg.split('=', 1) for arg in command if arg.startswith(('--junitxml=', '--surface-json=')))
        Path(outputs['--junitxml']).write_text(
            '<testsuite><testcase file="tests/test_a.py" classname="tests.test_a" '
            f'name="test_one" time="{seconds}">{failure}</testcase></testsuite>')
        code = int(bool(failure))
        Path(outputs['--surface-json']).write_text(json.dumps({
            'schema': 'tessera.test_surface.v3', 'role': 'population', 'cuda': False,
            'cuda_surface': {'executed': 0}, 'not_collected': [], 'device': 'torch CPU',
            'skip_reasons': {}, 'counts': {'failed': code, 'error': 0}}))
        Path(kwargs['env']['TESSERA_PYTEST_EXIT_STATUS']).write_text(str(code))
        return SimpleNamespace(returncode=code)

    code = runner.run_plan(fixture_plan(), root=tmp_path, output=tmp_path / 'result.json',
                           junit=junit, workers=1, lane='torch', execute=execute, affinity={0})
    assert code == (1 if failure else 0)
    assert len(calls) == 1
    record = json.loads((tmp_path / 'result.json').read_text())
    assert record['budget_warnings'] == [
        {'nodeid': 'tests/test_a.py::test_one', 'seconds': seconds, 'budget_seconds': 20}]
    assert record['budget']['status'] == 'pass'
    import xml.etree.ElementTree as ET
    for text in (ET.parse(junit).find('.//system-out').text, summary.read_text()):
        assert 'BUDGET_WARNING: tests/test_a.py::test_one' in text
        assert f'{seconds:.3f}s > 20.000s' in text
        assert 'within' not in text


def test_hosted_aggregate_reports_budget_warnings_without_retry(tmp_path):
    actions = load('gate_actions')
    plan = fixture_plan()
    assignments = [{'index': i, 'lane': lane, 'files': ['tests/test_a.py']}
                   for i, lane in enumerate(('bytes', 'torch'))]
    warning = {'nodeid': 'tests/test_a.py::test_one', 'seconds': 10000, 'budget_seconds': 20}
    records = {i: dict(verdict(plan, row['lane'], 'pass', 0), budget_warnings=[warning])
               for i, row in enumerate(assignments)}
    result = actions.assess_attempts(plan, assignments, {1: records})
    assert result['schema'] == 'tessera.gate_aggregate.v2'
    assert result['exit_code'] == 0
    assert result['retry_indices'] == []
    assert result['budget_warnings'] == [dict(warning, lane=row['lane']) for row in assignments]
    for name, value in [('plan.json', plan), ('matrix.json', {'include': assignments})]:
        (tmp_path / name).write_text(json.dumps(value))
    for index, record in records.items():
        folder = tmp_path / f'gate-result-a1-{index}'
        folder.mkdir()
        (folder / 'result.json').write_text(json.dumps(record))
    summary = tmp_path / 'summary.md'
    assert actions.main(['finish', '--plan', str(tmp_path / 'plan.json'), '--matrix',
        str(tmp_path / 'matrix.json'), '--artifacts', str(tmp_path), '--output',
        str(tmp_path / 'final.json'), '--summary', str(summary)]) == 0
    assert 'tests/test_a.py::test_one' in summary.read_text()
    assert '10000.000s > 20.000s' in summary.read_text()


def run_bazel_probe(root, private, path, *, expected=0, **extra):
    import python_runner

    private.mkdir()
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('GATE_', 'TS_', 'TEST_', 'PYTEST_', 'XML_OUTPUT_'))}
    env.update(TEST_TMPDIR=str(private), PYTHONPATH=str(ROOT / 'tools/ci'), **extra)
    result = subprocess.run([sys.executable, python_runner.__file__, path, 'torch',
                             '--budget={"seconds":300,"slow":{}}'], cwd=root, env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == expected, result.stdout + result.stderr
    if expected == 0:
        return json.loads((private / 'inventory.json').read_text())['nodes']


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
    assert run_bazel_probe(tmp_path, tmp_path / 'skip-only', path, PROBE_SESSION_EXIT='5',
                           PROBE_PROCESS_EXIT='5', PROBE_JUNIT=skipped) == {path + '::test_pass': 'skipped'}
    run_bazel_probe(tmp_path, tmp_path / 'executed', path, expected=2,
                    PROBE_SESSION_EXIT='5', PROBE_PROCESS_EXIT='5')


def test_bazel_runner_publishes_valid_xml_when_pytest_junit_is_truncated(tmp_path, probe_project):
    import xml.etree.ElementTree as ET

    probe_project.write_text('def test_pass(): pass\n')
    path = probe_project.relative_to(tmp_path).as_posix()
    junit = tmp_path / 'public.xml'
    run_bazel_probe(tmp_path, tmp_path / 'truncated', path, expected=2,
                    PROBE_JUNIT='<testsuite>', XML_OUTPUT_FILE=str(junit))
    assert ET.parse(junit).find('.//testcase/error') is not None


def test_hosted_summary_preserves_failure_with_invalid_optional_fields(tmp_path):
    actions = load('gate_actions')
    plan = fixture_plan()
    plan['selected'] = [plan['selected'][1]]
    assignments = {'include': [{'index': 0, 'lane': 'torch', 'files': ['tests/test_a.py']}]}
    record = verdict(plan, 'torch', 'fail', 0)
    record['surface'].update(not_collected=None, counts={'failed': 1})
    directory = tmp_path / 'gate-result-a1-0'
    directory.mkdir()
    (directory / 'result.json').write_text(json.dumps(record))
    for name, value in [('plan.json', plan), ('matrix.json', assignments)]:
        (tmp_path / name).write_text(json.dumps(value))
    out, summary = tmp_path / 'aggregate.json', tmp_path / 'summary.md'
    assert actions.main(['finish', '--plan', str(tmp_path / 'plan.json'), '--matrix',
                         str(tmp_path / 'matrix.json'), '--artifacts', str(tmp_path),
                         '--output', str(out), '--summary', str(summary)]) == 1
    assert json.loads(out.read_text())['retry_indices'] == []
    assert 'GATE_TEST_FAILURE' in summary.read_text()


@pytest.mark.parametrize(('counts', 'expected'), [
    ({'failed': 0, 'error': 0}, 'pass'),
    ({'failed': 1, 'error': 0}, 'fail'),
    ({'failed': 0, 'error': 1}, 'fail'),
    ({'failed': 0}, None),
])
def test_hosted_aggregate_checks_reported_failures(counts, expected):
    actions = load('gate_actions')
    plan = fixture_plan()
    record = verdict(plan, 'torch', 'pass', 0)
    record['surface']['counts'] = counts
    assert actions._verdict(plan, record['files'], record, 'torch') == expected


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
