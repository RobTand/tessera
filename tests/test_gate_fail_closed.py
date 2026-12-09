"""Failure evidence cannot turn into an infrastructure retry or a false pass."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


MODULES = {
    'gate_actions': ROOT / 'tools/ci/gate_actions.py',
    'gate_run': ROOT / 'tools/ci/gate_run.py',
    'gate_select': ROOT / 'tools/ci/gate_select.py',
}


def load(name):
    spec = importlib.util.spec_from_file_location(name, MODULES[name])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_boundary_failure_is_final_without_pytest_exit_code():
    actions = load('gate_actions')
    plan = {'population': {'version': 'v1'}, 'mode': 'full', 'base_sha': 'a',
            'head_sha': 'b', 'selected': [{'lane': 'bytes', 'path': 'tests/test_a.py'}]}
    record = {'population_version': 'v1', 'mode': 'full', 'base_sha': 'a', 'head_sha': 'b',
              'lane': 'bytes', 'files': ['tests/test_a.py'], 'verdict': 'fail',
              'boundary': {'status': 'fail'}, 'pytest_exit_code': None}
    result = actions.assess_attempts(plan, [{'index': 0, 'lane': 'bytes',
                                            'files': ['tests/test_a.py']}], {1: {0: record}})
    assert result['retry_indices'] == []
    assert result['exit_code'] == 1


def test_success_needs_population_and_timing_evidence():
    actions = load('gate_actions')
    plan = {'population': {'version': 'v1'}, 'mode': 'full', 'base_sha': 'a', 'head_sha': 'b'}
    record = {'population_version': 'v1', 'mode': 'full', 'base_sha': 'a', 'head_sha': 'b',
              'lane': 'torch', 'files': ['tests/test_a.py'], 'verdict': 'pass',
              'pytest_exit_code': 0, 'budget': {'status': 'unavailable'}}
    assert actions._verdict(plan, ['tests/test_a.py'], record, 'torch') is None


@pytest.mark.parametrize(('counts', 'expected', 'worker_receipt'), [
    ({'failed': 0, 'error': 0}, 0, None),
    ({'failed': 1, 'error': 0}, 1, None),
    ({'failed': 0, 'error': 1}, 1, None),
    ({'failed': 0}, 75, None),
    pytest.param({'failed': 1}, 1, None, id='partial-failure'),
    pytest.param({'failed': 1, 'error': 0}, 1, '{}', id='bad-worker-receipt'),
    pytest.param(None, 75, None, id='touched-old-green'),
])
def test_hosted_gate_checks_surface_after_pytest_returns_zero(tmp_path, monkeypatch, counts, expected, worker_receipt):
    runner = load('gate_run')
    monkeypatch.setattr(runner, '_budget_policy', lambda *args: {'seconds': 20, 'slow': {}})
    population = {'schema': 'tessera.test_surface.v3', 'role': 'population', 'cuda': False,
                  'cuda_surface': {'executed': 0}, 'device': 'torch CPU',
                  'counts': counts, 'not_collected': [], 'skip_reasons': {}}
    fake_pytest = tmp_path / 'fake_pytest.py'
    fake_pytest.write_text(
        'import os, sys\n'
        'from pathlib import Path\n'
        'if sys.argv[2]:\n'
        '    Path(sys.argv[1]).write_text(sys.argv[2])\n'
        'else:\n'
        '    os.chmod(sys.argv[4], 0o600)\n'
        'if status := os.environ.get("TESSERA_PYTEST_EXIT_STATUS"):\n'
        '    Path(status).write_text("0")\n'
        'Path(sys.argv[3]).write_text("<testsuites/>")\n'
        'Path(os.environ["GATE_COLLECTION_DIR"], "collection.gw0.json").write_text(\n'
        '    sys.argv[5])\n'
    )
    plan = {'population': {'version': 'v1'}, 'mode': 'full', 'base_sha': 'a', 'head_sha': 'b',
            'selected': [{'lane': 'torch', 'path': 'tests/test_a.py', 'estimated_seconds': 1}]}
    def run_attempt(directory, counts, collection=None):
        directory.mkdir()
        published = directory / 'surface.json'
        if counts is None:
            published.write_text(json.dumps(dict(population, counts={'failed': 0, 'error': 0})))
            published.chmod(0o644)
        def execute(command, **kwargs):
            surface = next(arg.split('=', 1)[1] for arg in command if arg.startswith('--surface-json='))
            junit = next(arg.split('=', 1)[1] for arg in command if arg.startswith('--junitxml='))
            payload = json.dumps(dict(population, counts=counts)) if counts is not None else ''
            return subprocess.run([sys.executable, str(fake_pytest), surface, payload, junit,
                                   str(published), collection or '{"collected":["tests/test_a.py"],"items":{}}'], **kwargs)
        out = directory / 'result.json'
        code = runner.run_plan(plan, root=tmp_path, output=out, junit=directory / 'junit.xml',
                               workers=1, affinity={0}, execute=execute)
        return code, json.loads(out.read_text())
    code, first = run_attempt(tmp_path / 'first', counts, worker_receipt)
    assert first['pytest_exit_code'] == 0
    if expected == 1:
        control_code, second = run_attempt(tmp_path / 'second', {'failed': 0, 'error': 0})
        assert control_code == 0
        result = load('gate_actions').assess_attempts(
            plan, [{'index': 0, 'lane': 'torch', 'files': ['tests/test_a.py']}],
            {1: {0: first}, 2: {0: second}})
        assert result['exit_code'] == 1
        assert result['retry_indices'] == []
    assert code == expected


@pytest.mark.parametrize(('status', 'failed', 'xml', 'expected'), [
    pytest.param(1, 0, '<?xml version="1.0" encoding="invalid-encoding"?><testsuite/>',
                 1, id='unknown-xml-encoding'),
    pytest.param(0, 1, '<?xml version="1.0" encoding="invalid-encoding"?><testsuite/>',
                 1, id='controller-failure-before-invalid-xml'),
    pytest.param(0, 0, '<testsuite><testcase><failure/>', 1, id='closed-failure-in-truncated-xml'),
    pytest.param(0, 0, '<testsuite><testcase><error/>', 1, id='closed-error-in-truncated-xml'),
    pytest.param(5, 0, '<testsuite><testcase file="tests/test_a.py" classname="tests.test_a" '
                 'name="test_one" time="0"/></testsuite>', 75, id='executed-with-exit-five'),
    pytest.param(5, 0, '<testsuite><testcase file="tests/test_a.py" name="tests/test_a.py">'
                 '<skipped/></testcase></testsuite>', 0, id='module-skip-with-exit-five'),
])
def test_hosted_gate_checks_junit_without_losing_the_controller_verdict(
        tmp_path, monkeypatch, status, failed, xml, expected):
    from types import SimpleNamespace

    runner = load('gate_run')
    monkeypatch.setattr(runner, '_budget_policy', lambda *args: {'seconds': 20, 'slow': {}})
    plan = {'population': {'version': 'v1'}, 'mode': 'full', 'base_sha': 'a', 'head_sha': 'b',
            'selected': [{'lane': 'torch', 'path': 'tests/test_a.py', 'estimated_seconds': 1}]}
    def run_attempt(directory, status, failed, xml):
        def execute(command, *, env, **kwargs):
            output = dict(arg.split('=', 1) for arg in command if arg.startswith(('--junitxml=', '--surface-json=')))
            Path(output['--junitxml']).write_text(xml)
            Path(output['--surface-json']).write_text(json.dumps({
                'schema': 'tessera.test_surface.v3', 'role': 'population', 'cuda': False,
                'cuda_surface': {'executed': 0}, 'device': 'torch CPU',
                'counts': {'failed': failed, 'error': 0}, 'not_collected': [], 'skip_reasons': {}}))
            Path(env['TESSERA_PYTEST_EXIT_STATUS']).write_text(str(status))
            Path(env['GATE_COLLECTION_DIR'], 'collection.gw0.json').write_text('{"collected":["tests/test_a.py"]}')
            return SimpleNamespace(returncode=status)
        out = directory / 'result.json'
        code = runner.run_plan(plan, root=tmp_path, output=out, junit=directory / 'junit.xml',
                               workers=1, affinity={0}, execute=execute)
        return code, json.loads(out.read_text())

    code, first = run_attempt(tmp_path / 'first', status, failed, xml)
    if expected == 1:
        control_code, second = run_attempt(tmp_path / 'second', 0, 0, '<testsuite/>')
        assert control_code == 0
        result = load('gate_actions').assess_attempts(
            plan, [{'index': 0, 'lane': 'torch', 'files': ['tests/test_a.py']}],
            {1: {0: first}, 2: {0: second}})
        assert result['exit_code'] == 1
        assert result['retry_indices'] == []
    assert code == expected
    assert first['verdict'] == {0: 'pass', 1: 'fail', 75: None}[expected]
    assert first['surface']['counts']['failed'] == failed


def test_enforced_budget_cannot_be_disabled(tmp_path):
    runner = load('gate_run')
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    path = tmp_path / 'tools/ci/gate_budget.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'seconds': 20, 'slow': {}, 'enforce': True}))
    subprocess.run(['git', 'add', '.'], cwd=tmp_path, check=True)
    subprocess.run(['git', '-c', 'user.name=test', '-c', 'user.email=test@example.invalid',
                    'commit', '-qm', 'base'], cwd=tmp_path, check=True)
    path.write_text(json.dumps({'seconds': 20, 'slow': {}, 'enforce': False}))
    with pytest.raises(runner.BudgetFailure, match='disabled'):
        runner._budget_policy(tmp_path, 'HEAD')


def test_quarantine_requires_an_open_owner():
    gate = load('gate_select')
    config = {'lanes': {'bytes': [], 'torch': ['tests/test_a.py::test_a']}, 'issues': {}}
    with pytest.raises(ValueError, match='owner'):
        gate.exclusion_entries(config)
    config['issues']['tests/test_a.py::test_a'] = 123
    with pytest.raises(ValueError, match='open'):
        gate.check_quarantine_owners(gate.exclusion_entries(config), fetch=lambda number: {'state': 'closed'})
    gate.check_quarantine_owners(gate.exclusion_entries(config), fetch=lambda number: {'state': 'open'})


def test_aggregate_rejects_a_cuda_population_on_a_cpu_lane(tmp_path):
    runner = load('gate_run')
    population = {'schema': 'tessera.test_surface.v3', 'role': 'population',
                  'cuda': True, 'cuda_surface': {'executed': 1},
                  'counts': {'passed': 1, 'failed': 0, 'error': 0},
                  'not_collected': [], 'skip_reasons': {}}
    with pytest.raises(ValueError, match='CUDA'):
        runner.require_cpu_population(population)


@pytest.mark.parametrize('identity', ['name="tests/test_gpu.py"',
                                     'file="tests/test_gpu.py" name="tests.test_gpu"'])
def test_budget_excludes_module_level_skips_but_keeps_test_skips(tmp_path, identity):
    runner = load('gate_run')
    path = tmp_path / 'junit.xml'
    path.write_text('<testsuite><testcase classname="" ' + identity + ' time="0">'
                    '<skipped type="pytest.skip" /></testcase>'
                    '<testcase file="tests/test_a.py" classname="tests.test_a" name="test_a" time="0">'
                    '<skipped /></testcase></testsuite>')
    assert runner._budget_timings(path, ['tests/test_a.py', 'tests/test_gpu.py'],
                                  {'seconds': 20, 'slow': {}}, require_all=False) == []


def test_collection_receipt_accounts_for_every_assigned_file(tmp_path):
    runner = load('gate_run')
    path = tmp_path / 'collection.gw0.json'
    path.write_text(json.dumps({'collected': ['tests/test_a.py'], 'items': {}}))
    surface = {'not_collected': []}
    with pytest.raises(ValueError, match='unaccounted'):
        runner.collection_coverage(tmp_path, ['tests/test_a.py', 'tests/test_b.py'], surface)
    surface['not_collected'] = ['test_b.py']
    record = runner.collection_coverage(tmp_path, ['tests/test_a.py', 'tests/test_b.py'], surface)
    assert record['status'] == 'pass'
    assert record['uncollected'] == ['tests/test_b.py']


# --- a torch gate needs an actual torch population and an honest summary ---


@pytest.mark.parametrize('surface', [
    {'not_collected': ['test_gpu.py'], 'device': 'torch 2.11 reports no CUDA device'},
    {'not_collected': [], 'device': 'no torch in this interpreter (ImportError)'},
])
def test_aggregate_refuses_missing_torch_or_uncollected_modules(surface):
    actions = load('gate_actions')
    plan = {'population': {'version': 'v'}, 'mode': 'full', 'base_sha': 'a', 'head_sha': 'b'}
    record = {**plan, 'population_version': 'v', 'lane': 'torch', 'files': ['tests/test_a.py'],
              'verdict': 'pass', 'pytest_exit_code': 0, 'pytest_session_exit_code': 0,
              'budget': {'status': 'pass'},
              'collection': {'status': 'pass'}, 'surface': {
                  'schema': 'tessera.test_surface.v3', 'role': 'population',
                  'counts': {'failed': 0, 'error': 0},
                  'cuda': False, 'cuda_surface': {'executed': 0}, **surface}}
    assert actions._verdict(plan, record['files'], record, 'torch') is None


def test_workflow_names_mergify_batch_drafts_exactly():
    """gate runs on Mergify's batch drafts and pr-gate on everything else; the
    draft is the same repository, a merge-queue branch and Mergify's app user."""
    workflow = (ROOT / '.github/workflows/gate.yml').read_text()
    identity = ("github.event.pull_request.head.repo.full_name == github.repository && "
                "startsWith(github.head_ref, 'mergify/merge-queue/') && "
                "github.event.pull_request.user.login == 'mergify[bot]' && "
                "github.event.pull_request.user.id == 37929162")
    assert workflow.count(identity) == 3  # BATCH_DRAFT, pr-gate's negation, gate's condition
    assert '!(' + identity + ')' in workflow


def test_final_summary_quotes_skip_uncollected_and_cuda_population():
    actions = load('gate_actions')
    record = {'lane': 'bytes', 'surface': {'counts': {'passed': 10, 'skipped': 3},
              'not_collected': ['test_gpu.py'], 'skip_reasons': {'requires CUDA': 3},
              'device': 'no torch in this interpreter (ImportError)',
              'cuda_surface': {'executed': 0}}}
    text = actions.population_summary([record])
    for value in ['10 passed', '3 skipped', '1 uncollected', 'CUDA not covered', '0 allocated', 'requires CUDA']:
        assert value in text
