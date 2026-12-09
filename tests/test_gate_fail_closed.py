"""Failure evidence cannot turn into an infrastructure retry or a false pass."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


MODULES = {
    'gate_actions': ROOT / 'tools/ci/gate_actions.py',
    'gate_policy': ROOT / 'tools/ci/gate_policy.py',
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


def test_enforced_budget_cannot_be_disabled(tmp_path):
    policy = load('gate_policy')
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    path = tmp_path / 'tools/ci/gate_budget.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'seconds': 20, 'slow': {}, 'enforce': True}))
    subprocess.run(['git', 'add', '.'], cwd=tmp_path, check=True)
    subprocess.run(['git', '-c', 'user.name=test', '-c', 'user.email=test@example.invalid',
                    'commit', '-qm', 'base'], cwd=tmp_path, check=True)
    path.write_text(json.dumps({'seconds': 20, 'slow': {}, 'enforce': False}))
    with pytest.raises(policy.gate_budget.BudgetFailure, match='disabled'):
        policy.budget_policy(tmp_path, 'HEAD')


def test_quarantine_requires_an_open_owner():
    gate = load('gate_select')
    config = {'lanes': {'bytes': [], 'torch': ['tests/test_a.py::test_a']}, 'issues': {}}
    with pytest.raises(ValueError, match='owner'):
        gate.exclusion_entries(config)
    config['issues']['tests/test_a.py::test_a'] = 123
    with pytest.raises(ValueError, match='open'):
        gate.check_quarantine_owners(gate.exclusion_entries(config), fetch=lambda number: {'state': 'closed'})
    gate.check_quarantine_owners(gate.exclusion_entries(config), fetch=lambda number: {'state': 'open'})


@pytest.mark.parametrize('identity', ['name="tests/test_gpu.py"',
                                     'file="tests/test_gpu.py" name="tests.test_gpu"'])
def test_budget_excludes_module_level_skips_but_keeps_test_skips(tmp_path, identity):
    runner = load('gate_policy').gate_budget
    path = tmp_path / 'junit.xml'
    path.write_text('<testsuite><testcase classname="" ' + identity + ' time="0">'
                    '<skipped type="pytest.skip" /></testcase>'
                    '<testcase file="tests/test_a.py" classname="tests.test_a" name="test_a" time="0">'
                    '<skipped /></testcase></testsuite>')
    assert runner._budget_timings(path, ['tests/test_a.py', 'tests/test_gpu.py'],
                                  {'seconds': 20, 'slow': {}}, require_all=False) == []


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
