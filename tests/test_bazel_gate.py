"""The Bazel merge gate fails closed, keeps its check names and reports budget warnings (#1589).

tools/ci/bazel_gate.py runs on a BuildBuddy Remote Bazel runner: it selects the
tests a change can affect with bazel-diff, runs them, and writes
gate-result.json. tools/ci/remote_gate.py starts it from GitHub and turns the
result into the required checks. Any doubt about what to test fails the gate.
"""
from __future__ import annotations

import ast
import glob
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import threading
from unittest.mock import Mock
import urllib.error

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bazel_gate = _load('bazel_gate', 'tools/ci/bazel_gate.py')
remote_gate = _load('remote_gate', 'tools/ci/remote_gate.py')

TESTS = {'//tests:test_wire', '//tests:test_wire.bytes', '//tests:test_export'}
USED = {'src/fixture/wire.py', 'src/fixture/export.py', 'tests/test_fixture_wire.py', 'tests/fixtures/a.json',
        'tests/BUILD.bazel', 'src/tessera/BUILD.bazel', 'docs/ARCHITECTURE.md',
        '.github/workflows/ci.yml'}


def plan(changed, impacted=(), deleted=(), used=USED, tests=TESTS):
    return bazel_gate.gate_decision(set(changed), set(deleted), set(impacted), set(used), set(tests))


def test_impacted_tests_are_selected_and_packages_become_scopes():
    decision = plan(['src/fixture/wire.py'], ['//src/tessera:wire', '//tests:test_wire', '//tests:test_wire.bytes'])
    assert decision['selected'] == ['//tests:test_wire', '//tests:test_wire.bytes']
    assert decision['scopes'] == ['//src/tessera', '//tests']
    assert decision['build'] == ['//src/tessera:wire']
    assert not decision['all_scopes']


@pytest.mark.parametrize('path', ['MODULE.bazel', 'MODULE.bazel.lock', '.bazelrc', '.bazelversion',
                                  '.bazelignore', 'BUILD.bazel', 'tools/bazel/python.bzl',
                                  'tools/bazel/requirements.txt', '.github/workflows/gate.yml',
                                  'tools/ci/bazel_gate.py', 'tools/ci/remote_gate.py', 'tools/ci/full_shard_plan.py'])
def test_build_lock_and_gate_workflow_changes_test_everything(path):
    decision = plan([path, 'src/fixture/wire.py'])
    assert decision['selection'] == 'fallback'
    assert decision['selected'] == sorted(TESTS)
    assert decision['build'] == ['//...'] and decision['all_scopes']


@pytest.mark.parametrize('name', ['Cargo.toml', 'Cargo.lock'])
def test_a_crate_manifest_or_lock_change_alone_tests_everything(name):
    """No target reads these files: MODULE.bazel's crate hubs do. Alone, such a change selected nothing."""
    assert plan(['rust/crates/tessera-graph-rs/' + name])['selection'] == 'fallback'


@pytest.mark.parametrize('path', ['tools/bazel/test_inputs.bzl', 'tools/bazel/bytes_lane.bzl'])
def test_tables_of_rule_attributes_select_by_impact(path):
    """bazel-diff sees what they change; an edit that changes no rule hash still tests everything."""
    decision = plan([path], ['//tests:test_export'], used=USED | {path})
    assert decision['selection'] == 'impacted' and decision['selected'] == ['//tests:test_export']
    assert plan([path], used=USED | {path})['selection'] == 'fallback'


def test_another_workflow_is_an_ordinary_input():
    """ci.yml is read by the tests that check it, so only they rerun."""
    decision = plan(['.github/workflows/ci.yml'], ['//tests:test_export'])
    assert decision['selection'] == 'impacted' and decision['selected'] == ['//tests:test_export']


def test_an_empty_diff_fails_closed():
    with pytest.raises(bazel_gate.GateError, match='empty diff'):
        plan([])


def test_an_unmapped_python_file_fails_naming_it_and_the_fix():
    with pytest.raises(bazel_gate.GateError) as failed:
        plan(['src/tessera/new_module.py'], ['//tests:test_wire'])
    assert 'src/tessera/new_module.py' in str(failed.value)
    assert 'tools/bazel/generate.sh' in str(failed.value)


def test_a_file_no_target_reads_selects_nothing():
    """An unread note is not a test input; the generated-input check still
    fails a stale BUILD file in the same run."""
    decision = plan(['docs/measurements/2026-11-02-note.md'])
    assert decision['selection'] == 'irrelevant' and decision['selected'] == []


def test_a_relevant_change_with_nothing_impacted_fails_closed():
    with pytest.raises(bazel_gate.GateError, match='no impacted targets'):
        plan(['src/fixture/wire.py'], [])


def test_a_build_file_edit_that_moves_no_rule_hash_tests_everything():
    decision = plan(['tests/BUILD.bazel'], [])
    assert decision['selection'] == 'fallback' and decision['selected'] == sorted(TESTS)


def test_every_selected_test_must_pass_and_a_missing_status_fails():
    assert bazel_gate.verdict_of(['//a', '//b'], {'//a': 'PASSED', '//b': 'PASSED'}) == ('pass', [])
    assert bazel_gate.verdict_of(['//a', '//b'], {'//a': 'PASSED'}) == ('fail', ['//b'])
    assert bazel_gate.verdict_of([], {}) == ('skipped', [])



class SelectedWorkspace(bazel_gate.Workspace):
    population = [f'//tests:t{i:02}' for i in range(2 * bazel_gate.full_shard_plan.COUNT)]

    def __init__(self, root, selected, costs=None):
        super().__init__(root)
        self.impacted = {*self.population[:selected], '//pkg:lib', '//pkg:bin'}
        path = root / 'tools/ci/full_target_durations.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'seconds': costs or {}}))
        self.checks, self.commands = [], []
        self.command_exit = 0

    def ensure_commit(self, sha): pass
    def checkout(self, sha): pass
    def ensure_history(self, sha): pass
    def changes(self, base, head): return {'src/fixture/wire.py'}, set()
    def used_sources(self): return USED
    def bazel_diff(self, base, head): return self.impacted
    def tests(self, architecture): return set(self.population)
    def query(self, expression):
        assert expression == 'labels(srcs, //tests:gate_flaky_inputs)'
        return getattr(self, 'retry_files', [])
    def inputs_check(self):
        self.checks.append('inputs')
        return []
    def graph_impact(self, base):
        self.checks.append(base)
        return {'exit': 0}
    def run(self, *command, **kwargs):
        flags = dict(arg.split('=', 1) for arg in command if '=' in arg)
        targets = Path(flags['--target_pattern_file']).read_text().splitlines()
        self.commands.append((command[1], targets, command))
        if command[1] == 'test':
            Path(flags['--build_event_json_file']).write_text('\n'.join(json.dumps({
                'id': {'testSummary': {'label': label}}, 'testSummary': {'overallStatus': 'PASSED'}})
                for label in targets if label.startswith('//tests:')))
        return self.command_exit


class SelectedArgs:
    mode, base, head, checkout, branch = 'pr', 'a' * 40, 'b' * 40, '', 'feature'
    repo, cpu, memory, timeout, failed = remote_gate.REPOSITORY, 4, '8GB', 45, ''


@pytest.mark.parametrize('full_shard', [None, ('amd64', 0)], ids=['plan-full', 'full-shard'])
def test_remote_gate_disables_python_bytecode(full_shard):
    request = remote_gate.run_request(SelectedArgs, full_shard=full_shard)
    assert request['env']['PYTHONDONTWRITEBYTECODE'] == '1'


def test_conftest_is_a_full_fallback_input():
    assert bazel_gate.fallback_files(['tests/conftest.py']) == ['tests/conftest.py']


@pytest.mark.parametrize('selected,overrides,default,count', [
    (2, [], 0.1, 1), (3, [], 1, 2), (2, [50, 50], 1, 2), (4, [40, 1, 1, 1], 20, 2),
    (3, [], 0, 2), (len(SelectedWorkspace.population), [], 1, bazel_gate.full_shard_plan.COUNT),
])
def test_selected_plan_uses_the_full_shard_count_and_time_budgets(tmp_path, monkeypatch, selected, overrides,
                                                                 default, count):
    monkeypatch.setattr(bazel_gate.tempfile, 'tempdir', str(tmp_path))
    costs = dict.fromkeys(SelectedWorkspace.population, default)
    costs.update(zip(SelectedWorkspace.population, overrides))
    ws = SelectedWorkspace(tmp_path, selected, costs)
    result = bazel_gate.gate_pr(ws, SelectedArgs.base, SelectedArgs.head, {})
    assert sorted(ws.checks) == [SelectedArgs.base, 'inputs']
    if count == 1:
        assert result['verdict'] == 'pass' and 'selected_plan' not in result
        assert [(kind, labels) for kind, labels, _ in ws.commands] == [
            ('test', ['//pkg:bin', '//pkg:lib', *ws.population[:2]])]
        assert {'--build_tests_only=false', '--test_tag_filters=-manual'} <= set(ws.commands[0][2])
        return
    assert 'selected_plan' in result, 'large impacted selection ran on one runner'
    assert ws.commands == []
    plan = result['selected_plan']
    assert bazel_gate.passed(dict(result, mode='pr'))
    assert len(plan['shards']) == count and len(plan['digest']) == 64
    assert sorted(t for shard in plan['shards'] for t in shard['selected']) == ws.population[:selected]
    assert sorted(t for shard in plan['shards'] for t in shard['build']) == ['//pkg:bin', '//pkg:lib']
    assert max(len(part['selected']) for part in plan['shards']) <= 2
    assert bazel_gate.gate_pr(ws, SelectedArgs.base, SelectedArgs.head, {})['selected_plan'] == plan
    assert all(part['selected'] for part in plan['shards'])


@pytest.fixture
def selected_receipts():
    # The verifier consumes an independent two-shard plan and matching test/build receipts.
    shards = [{'selected': ['//tests:a'], 'build': ['//src:lib']}, {'selected': ['//tests:b'], 'build': []}]
    digest = remote_gate.full_shard_plan.selected_digest(SelectedArgs.base, SelectedArgs.head, shards)
    common = {'schema': remote_gate.SCHEMA, 'head': SelectedArgs.head, 'base': SelectedArgs.base,
              'mode': 'pr', 'error': None, 'inputs': []}
    plan = dict(common, selection='impacted', selected=['//tests:a', '//tests:b'], build=['//src:lib'],
                selected_plan={'shards': shards, 'digest': digest},
                graph_impact={'exit': 0, 'summary': 'unchanged', 'failures': []})
    parts = [dict(common, **shard, failed=[], verdict='pass', bazel_exit=0, budget_warnings=[],
                  selected_shard={'index': i, 'count': len(shards), 'digest': digest})
             for i, shard in enumerate(shards)]
    return plan, parts


@pytest.mark.parametrize('mutation', ['missing', 'duplicate', 'boolean index', 'count', 'mode', 'base', 'head',
                                      'digest', 'plan digest', 'test union', 'build union', 'duplicate label',
                                      'swapped slices', 'error', 'verdict', 'exit', 'failed', 'pass with failure'])
def test_selected_merge_rejects_incomplete_or_inconsistent_receipts(selected_receipts, mutation):
    plan, parts = selected_receipts
    merge = remote_gate.merge_selected_shards
    assert merge(plan, parts)['verdict'] == 'pass'
    row = parts[1]
    if mutation == 'missing': parts.pop()
    elif mutation == 'duplicate': parts[1] = parts[0]
    elif mutation == 'boolean index': row['selected_shard']['index'] = True
    elif mutation == 'count': row['selected_shard']['count'] += 1
    elif mutation in ('mode', 'base', 'head', 'error'): row[mutation] = 'wrong'
    elif mutation == 'digest': row['selected_shard']['digest'] = '0' * 64
    elif mutation == 'plan digest': plan['selected_plan']['digest'] = '0' * 64
    elif mutation == 'test union': plan['selected'].append('//tests:extra')
    elif mutation == 'build union': parts[0]['build'] = []
    elif mutation == 'duplicate label': row['selected'] = parts[0]['selected']
    elif mutation == 'swapped slices':
        parts[0]['selected'], row['selected'] = row['selected'], parts[0]['selected']
    elif mutation == 'verdict': row['verdict'] = 'skipped'
    elif mutation == 'exit': row['bazel_exit'] = False
    elif mutation == 'failed': row.update(verdict='fail', bazel_exit=3, failed=['//tests:a'])
    else: row.update(bazel_exit=3, failed=row['selected'])
    with pytest.raises(remote_gate.RemoteError):
        merge(plan, parts)


@pytest.fixture
def execute_selected(tmp_path, monkeypatch, selected_receipts):
    import shlex
    import threading
    plan, parts = selected_receipts
    args = SelectedArgs()
    args.output_dir = tmp_path
    overlap = threading.Barrier(len(parts))

    class Client:
        def call(self, method, request, **kwargs):
            argv = shlex.split(request['steps'][0]['run'])
            index = argv[argv.index('--selected-shard') + 1] if '--selected-shard' in argv else 'plan'
            return {'invocationId': index}

    def receipt(invocation_id):
        return plan if invocation_id == 'plan' else parts[int(invocation_id)]

    def wait(client, invocation_id, deadline, **kwargs):
        if invocation_id != 'plan':
            overlap.wait(timeout=30)
        return {'id': invocation_id, 'success': receipt(invocation_id).get('verdict') != 'fail'}

    monkeypatch.setattr(remote_gate, 'await_invocation', wait)
    monkeypatch.setattr(remote_gate, 'diagnostics', lambda *args: [])
    monkeypatch.setattr(remote_gate, 'fetch', lambda client, run, name: json.dumps(receipt(run['id'])))
    return lambda: remote_gate.execute(Client(), args)


def test_selected_runs_overlap_and_retain_each_outcome(selected_receipts, execute_selected):
    plan, parts = selected_receipts
    warning = {'label': '//tests:b', 'nodeid': 't::b', 'seconds': 20, 'budget_seconds': 2}
    parts[0].update(inputs=['bazel build of impacted targets failed: //src:lib'], verdict='fail')
    parts[1].update(failed=['//tests:b'], bazel_exit=3, verdict='fail', budget_warnings=[warning])
    merged = execute_selected()
    assert merged['verdict'] == 'fail' and merged['failed'] == ['//tests:b']
    assert merged['budget_warnings'] == [warning]
    assert merged['inputs'] == parts[0]['inputs'] + ['bazel impacted shard 1 exited 3']
    assert [run['id'] for run in merged['invocations']] == ['plan', '0', '1']
    assert remote_gate.outputs(merged)['tests'] == 'failure'
    plan.update(inputs=['generated BUILD is stale'], verdict='fail')
    assert len(execute_selected()['invocations']) == 1


def test_selected_shard_preserves_an_early_runner_error(selected_receipts, execute_selected):
    plan, parts = selected_receipts
    assert execute_selected()['verdict'] == 'pass'
    parts[1] = {key: plan[key] for key in ('schema', 'mode', 'base', 'head')}
    parts[1].update(error='git checkout exited 128', verdict='fail')
    with pytest.raises(remote_gate.RemoteError) as caught:
        execute_selected()
    assert str(caught.value) == 'selected shard 1: git checkout exited 128'


@pytest.mark.parametrize('mutation', [None, 'bazel failure', 'index', 'digest', 'base', 'mode'])
def test_selected_shard_cli_checks_its_assignment_before_cached_bazel(
        tmp_path, monkeypatch, selected_receipts, mutation):
    import shlex
    plan, _ = selected_receipts
    ws = SelectedWorkspace(tmp_path, 0)
    monkeypatch.setattr(bazel_gate, 'ROOT', tmp_path)
    monkeypatch.setenv('BBRUN_FINAL_SCAN', '1')
    monkeypatch.delenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', raising=False)
    request = remote_gate.run_request(SelectedArgs, selected_shard=(0, plan['selected_plan']))
    argv = shlex.split(request['steps'][0]['run'])[2:]
    start = argv.index('--selected-shard')
    monkeypatch.setattr(bazel_gate.tempfile, 'tempdir', str(tmp_path))
    if mutation == 'bazel failure': ws.command_exit = 1
    if mutation == 'index': argv[start + 1] = '2'
    if mutation == 'digest': argv[start + 2] = '1' * 64
    if mutation == 'base': argv[argv.index('--base') + 1] = 'c' * 40
    if mutation == 'mode': argv[0] = 'main'
    code = bazel_gate.main(argv, workspace=ws)
    result = json.loads((tmp_path / 'gate-artifacts/gate-result.json').read_text())
    assert code == int(bool(mutation))
    if mutation and mutation != 'bazel failure':
        assert result['error'] and ws.commands == []
    else:
        assert result['selected_shard'] == {'index': 0, 'count': 2, 'digest': plan['selected_plan']['digest']}
        assert [(kind, labels) for kind, labels, _ in ws.commands] == [
            ('test', ['//src:lib', '//tests:a'])]
        args = ws.commands[0][2]
        assert {'--build_tests_only=false', '--test_tag_filters=-manual'} <= set(args)
        assert '--nocache_test_results' not in args and '--noremote_accept_cached' not in args
        assert result['failed'] == [] and result['bazel_exit'] == ws.command_exit
        if ws.command_exit:
            assert result['verdict'] == 'fail' and '//src:lib' in ' '.join(result['inputs'])
        assert ws.checks == []


@pytest.mark.parametrize('status', ['PASSED', 'FAILED', 'TIMEOUT'])
@pytest.mark.parametrize('mode', ['pr', 'main'])
def test_budget_warnings_preserve_the_first_verdict_without_rerunning(status, mode):
    warning = {'label': '//tests:test_wire', 'nodeid': 'tests/test_fixture_wire.py::test_one',
               'seconds': 10000, 'budget_seconds': 20}

    class Workspace(bazel_gate.Workspace):
        def retry_targets(self): return set()
        def __init__(self):
            self.calls = []
            self.last_test_exit = 0
        def ensure_history(self, head): pass
        def ensure_commit(self, sha): pass
        def checkout(self, sha): pass
        def changes(self, base, head): return {'src/fixture/wire.py'}, set()
        def used_sources(self): return USED
        def bazel_diff(self, base, head): return {'//tests:test_wire'}
        def tests(self, architecture): return {'//tests:test_wire'}
        def inputs_check(self): return []
        def graph_impact(self, base): return None
        def build(self, *args): return True
        def full_shard_target(self, architecture, index):
            return {'tests': ['//tests:test_wire'], 'rules': ['//tests:test_wire'], 'path': '/tmp/wire.targets',
                    'plan_digest': 'd' * 64, 'sha256': 'a' * 64}
        def test(self, targets, config, metadata, log_name, extra=(), pattern_file=None):
            if mode == 'main':
                assert pattern_file == Path('/tmp/wire.targets')
            self.calls.append(config)
            return {'//tests:test_wire': status}, [warning]

    workspace = Workspace()
    records = ([bazel_gate.gate_pr(workspace, 'base', 'head', {})] if mode == 'pr' else
               [bazel_gate.gate_full_shard(workspace, 'head', {}, arch, 0)
                for arch in ('amd64', 'arm64')])
    assert len(workspace.calls) == len(records)
    assert len(set(workspace.calls)) == len(records)
    for arch, record in zip(('amd64', 'arm64'), records):
        assert record['verdict'] == ('pass' if status == 'PASSED' else 'fail')
        if mode == 'main':
            assert record['full_shard'] == {'architecture': arch, 'index': 0,
                                            'plan_digest': 'd' * 64, 'sha256': 'a' * 64}
        assert record['budget_warnings'] == [warning]
        assert 'budget_reruns' not in record


@pytest.mark.parametrize('refusal', [None, 'not in a local file: bytestream://',
                                     "No such file or directory: '.*/shard_7_of_8/test.outputs/budget_warnings.json'"],
                         ids=['local-uris', 'remote-uris', 'missing-file'])
def test_budget_warnings_are_the_files_the_invocation_names_and_no_orphan(tmp_path, monkeypatch, refusal):
    """The event shapes and directories are those of BuildBuddy invocations 1a675964 and 074f6844 (#3019)."""
    monkeypatch.setattr(bazel_gate, 'ROOT', tmp_path)  # A reader that walks bazel-testlogs finds the orphans.
    monkeypatch.setattr(bazel_gate.tempfile, 'gettempdir', lambda: str(tmp_path))
    logs = tmp_path / 'bazel-testlogs/tests'

    def write(outputs):
        (logs / outputs).mkdir(parents=True)
        (logs / outputs / 'budget_warnings.json').write_text(json.dumps({'warnings': [
            {'nodeid': outputs, 'seconds': 99.0, 'budget_seconds': 80}]}))
        return logs / outputs / 'budget_warnings.json'

    # Older runs left these: another shard count, and the directory of a target before or after it had shards.
    for orphan in ('test_wire/shard_1_of_2/test.outputs', 'test_wire/test.outputs',
                   'test_export/shard_1_of_2/test.outputs'):
        write(orphan)
    # (label, shard, attempt, undeclared outputs with a warning). An attempt without shards has shard 1.
    attempts = [('//tests:test_wire', shard, 1, f'test_wire/shard_{shard}_of_8/test.outputs' if shard in (2, 7) else '')
                for shard in range(1, 9)]
    attempts += [('//tests:test_export', 1, 1, 'test_export/test_attempts/attempt_1.outputs'),
                 ('//tests:test_export', 1, 2, 'test_export/test.outputs')]

    def bazel(*command, **kwargs):
        flags = dict(arg.split('=', 1) for arg in command if '=' in arg)
        local = '--nobuild_event_json_file_path_conversion' in command and 'bytestream' not in str(refusal)
        events = [{'id': {'testSummary': {'label': label}}, 'testSummary': {'overallStatus': 'PASSED'}}
                  for label in ('//tests:test_export', '//tests:test_wire')]
        for label, shard, attempt, outputs in attempts:
            files = {'test.log': logs / 'test.log'}
            if outputs:
                files['test.outputs/budget_warnings.json'] = write(outputs)
            events.append({'id': {'testResult': {'label': label, 'run': 1, 'shard': shard, 'attempt': attempt}},
                           'testResult': {'testActionOutput': [
                               {'name': name, 'uri': path.as_uri() if local else 'bytestream://remote.buildbuddy.io/x'}
                               for name, path in files.items()]}})
        Path(flags['--build_event_json_file']).write_text('\n'.join(map(json.dumps, events)))
        if 'No such file' in str(refusal):
            (logs / 'test_wire/shard_7_of_8/test.outputs/budget_warnings.json').unlink()
        return 0

    workspace = bazel_gate.Workspace(tmp_path)
    workspace.run = bazel
    if refusal:
        with pytest.raises(bazel_gate.GateError, match=refusal):
            workspace.test(['//tests:test_export', '//tests:test_wire'], 'remote', {}, 'orphan')
        return
    statuses, warnings = workspace.test(['//tests:test_export', '//tests:test_wire'], 'remote', {}, 'orphan')
    assert statuses == {'//tests:test_export': 'PASSED', '//tests:test_wire': 'PASSED'}
    assert warnings == [
        {'label': '//tests:' + outputs.split('/')[0], 'nodeid': outputs, 'seconds': 99.0, 'budget_seconds': 80}
        for outputs in ('test_export/test.outputs', 'test_export/test_attempts/attempt_1.outputs',
                        'test_wire/shard_2_of_8/test.outputs', 'test_wire/shard_7_of_8/test.outputs')]


def test_remote_summary_reports_budget_warnings_on_pr_and_postmerge():
    warning = {'label': '//tests:test_wire', 'nodeid': 'tests/test_fixture_wire.py::test_one',
               'seconds': 10000, 'budget_seconds': 20}
    record = {'verdict': 'pass', 'failed': [], 'missed': [], 'budget_warnings': [warning]}
    for mode in ('pr', 'main'):
        result = dict(record, mode=mode, base='a'*40, head='b'*40,
                      architectures={'amd64': record})
        summary = remote_gate.explain(result, [])
        assert 'BUDGET_WARNING: tests/test_fixture_wire.py::test_one' in summary
        assert '10000.000s > 20.000s' in summary

def test_gate_children_get_no_secret_from_the_runner():
    environment = bazel_gate.child_environment({'BUILDBUDDY_API_KEY': 'k', 'MERGIFY_TOKEN': 't',
                                                'GITHUB_TOKEN': 'g', 'X_API_KEY': 'x', 'PATH': '/bin'})
    assert sorted(environment) == ['PATH']


def test_the_arm64_population_leaves_out_the_runner_lane():
    assert bazel_gate.population_query('arm64').endswith('except attr(tags, "\\brunner\\b", //...)')
    assert 'runner' not in bazel_gate.population_query('amd64')


def test_the_remote_run_targets_tessera_on_the_pinned_image():
    class Args:
        mode, base, head, checkout, branch = 'pr', 'a' * 40, 'b' * 40, '', 'feature'
        repo, cpu, memory, timeout = remote_gate.REPOSITORY, 4, '8GB', 45
    request = remote_gate.run_request(Args)
    assert request['repo'] == 'https://github.com/RobTand/tessera'
    assert request['env']['GIT_REPO_DEFAULT_BRANCH'] == 'master'
    assert request['platform_properties']['container-image'] == remote_gate.IMAGE
    assert 'tools/ci/bazel_gate.py pr --base ' + 'a' * 40 in request['steps'][-1]['run']
    assert 'BUILDBUDDY_API_KEY' not in json.dumps(request)


@pytest.mark.parametrize('metadata', [
    'checking_base_sha: {sha}\n',
    '---\ndraft_pr_number: 42\nchecking_base_sha: "{sha}"\n...\n',
    "batch_pr_number: 42\nchecking_base_sha: '{sha}'\n",
])
def test_batch_refs_use_the_checking_base_in_the_first_yaml_block(metadata):
    base, head = 'a' * 40, 'b' * 40
    body = f"Batch\n```yaml\n{metadata.format(sha=base)}```\n```yaml\nchecking_base_sha: {'c' * 40}\n```\n"
    event = batch_event(head, body)
    assert remote_gate.extract_checking_base_sha(metadata.format(sha=base)) == base
    assert remote_gate.resolve_git_refs(event, batch_draft=True, merge_sha='',
                                        notes_reader=lambda *_: '') == (base, head)


def batch_event(head, body):
    return {'pull_request': {'head': {'sha': head, 'ref': 'mergify/merge-queue/master/42'},
                             'base': {'sha': 'd' * 40}, 'body': body}}


@pytest.fixture
def merge_history(tmp_path):
    origin = tmp_path / 'origin'
    checkout = tmp_path / 'checkout'
    origin.mkdir()

    def git(*args, root=origin):
        return subprocess.check_output(['git', '-c', 'user.name=Gate Test', '-c', 'user.email=gate@example.invalid',
                                        '-c', 'commit.gpgsign=false', *args],
                                       cwd=root, text=True).strip()

    git('init', '-q', '-b', 'master')
    git('commit', '-q', '--allow-empty', '-m', 'base')
    git('switch', '-q', '-c', 'feature')
    git('commit', '-q', '--allow-empty', '-m', 'feature')
    git('switch', '-q', 'master')
    git('commit', '-q', '--allow-empty', '-m', 'current master')
    base = git('rev-parse', 'HEAD')
    git('clone', '-q', '--branch', 'feature', str(origin), str(checkout))
    git('merge', '-q', '--no-ff', '-m', 'merge the feature', 'feature')
    return git, checkout, base, git('rev-parse', 'HEAD')


def test_batch_refs_fetch_the_git_note_and_prefer_it_to_the_body(merge_history):
    git, checkout, base, head = merge_history
    event = batch_event(head, f"```yaml\nchecking_base_sha: {'c' * 40}\n```\n")
    ref = event['pull_request']['head']['ref']
    git('notes', f'--ref=mergify/{ref}', 'add', '-m', f'checking_base_sha: {base}', head)
    git('fetch', '-q', 'origin', head, root=checkout)
    assert remote_gate.resolve_git_refs(event, batch_draft=True, merge_sha='', root=checkout) == (base, head)


@pytest.mark.parametrize('body', [None, 'No metadata', '```yaml\ndraft_pr_number: 42\n```',
                                  '```yaml\nchecking_base_sha: "123"\n```',
                                  f"```yaml\nchecking_base_sha: '{'a' * 40}\"\n```",
                                  f"```yaml\nother:\n  checking_base_sha: {'a' * 40}\n```"])
def test_batch_refs_refuse_missing_or_invalid_checking_base(body):
    with pytest.raises(remote_gate.RemoteError, match='checking_base_sha'):
        remote_gate.resolve_git_refs(batch_event('b' * 40, body), batch_draft=True, merge_sha='',
                                     notes_reader=lambda *_: 'checking_base_sha: invalid')


def test_batch_refs_refuse_an_invalid_head():
    with pytest.raises(remote_gate.RemoteError, match=r'pull_request\.head\.sha'):
        remote_gate.resolve_git_refs(batch_event('B' * 40, None), batch_draft=True, merge_sha='')


def test_ordinary_refs_fetch_the_merge_commit_and_use_its_first_parent(merge_history):
    git, checkout, base, merge = merge_history
    feature = git('rev-parse', 'HEAD', root=checkout)
    assert base != feature
    with pytest.raises(subprocess.CalledProcessError):
        git('cat-file', '-e', merge, root=checkout)
    assert remote_gate.resolve_git_refs({}, batch_draft=False, merge_sha=merge, root=checkout) == (base, merge)
    git('remote', 'remove', 'origin', root=checkout)
    assert remote_gate.resolve_git_refs({}, batch_draft=False, merge_sha=merge, root=checkout) == (base, merge)
    assert git('rev-parse', 'HEAD', root=checkout) == feature


@pytest.mark.parametrize('merge_sha', ['HEAD', 'F' * 40, 'f' * 39])
def test_ordinary_refs_refuse_an_invalid_merge_sha(merge_sha):
    with pytest.raises(remote_gate.RemoteError, match='--merge-sha'):
        remote_gate.resolve_git_refs({}, batch_draft=False, merge_sha=merge_sha)


def test_git_refs_cli_writes_base_and_head(merge_history, monkeypatch, capsys, tmp_path):
    _, checkout, base, merge = merge_history
    event = tmp_path / 'event.json'
    event.write_text('{}')
    output = tmp_path / 'github-output'
    monkeypatch.setenv('GITHUB_EVENT_PATH', str(event))
    monkeypatch.setenv('GITHUB_OUTPUT', str(output))
    monkeypatch.setattr(remote_gate, 'ROOT', checkout)
    assert remote_gate.main(['git-refs', '--batch-draft', 'false', '--merge-sha', merge]) == 0
    assert output.read_text() == capsys.readouterr().out == f'base={base}\nhead={merge}\n'


def test_the_required_checks_need_bazel_and_the_boundary():
    good = {'bazel': {'result': 'success', 'outputs': {'tests': 'success'}},
            'boundary': {'result': 'success'}}
    remote_gate.aggregate(good)
    for broken in ({**good, 'boundary': {'result': 'failure'}},
                   {**good, 'bazel': {'result': 'success', 'outputs': {'tests': 'failure'}}},
                   {**good, 'bazel': {'result': 'success'}}):
        with pytest.raises(RuntimeError):
            remote_gate.aggregate(broken)


def test_required_checks_reject_a_failed_final_scan_after_tests_pass():
    needs = {'bazel': {'result': 'failure', 'outputs': {'tests': 'success'}},
             'boundary': {'result': 'success'}}
    with pytest.raises(RuntimeError, match='Bazel job failed'):
        remote_gate.aggregate(needs)


def test_postmerge_retains_detection_failure_without_fabricating_selection():
    class Workspace(bazel_gate.Workspace):
        def __init__(self): pass
        def ensure_history(self, head): pass
        def ensure_commit(self, sha): pass
        def checkout(self, sha): pass
        def changes(self, base, head): return {'src/fixture/wire.py'}, set()
        def used_sources(self): raise bazel_gate.GateError('fixture graph unavailable')
        def tests(self, architecture): return TESTS
        def inputs_check(self): return []
        def full_plan(self, architectures):
            return {'plan_digest': 'd' * 64, 'architectures': {
                arch: [{'tests': sorted(TESTS), 'rules': sorted(TESTS)}] for arch in architectures}}

    result = bazel_gate.gate_main(Workspace(), 'base', 'head', {})
    assert result['full_plan_digest'] == 'd' * 64
    assert result['selection_error'] == 'fixture graph unavailable'
    assert result['selection'] == 'error' and result['selected'] == []
    assert set(result['full_populations']) == {'amd64', 'arm64'}
    assert all(set(row['tests']) == TESTS for row in result['full_populations'].values())


def test_the_workflow_keeps_its_check_names_and_uses_local_git_refs():
    text = (ROOT / '.github/workflows/gate.yml').read_text()
    assert '    name: pr-gate\n' in text and '    name: gate\n' in text
    for job, next_job in [('bazel', 'boundary'), ('boundary', 'pr-gate')]:
        steps = text.split(f'\n  {job}:\n', 1)[1].split(f'\n  {next_job}:\n', 1)[0]
        assert 'python3 tools/ci/remote_gate.py git-refs --event "$GITHUB_EVENT_PATH"' in steps
    for removed in ('Mergifyio/gha-mergify-ci', 'scopes-upload', 'MERGIFY_TOKEN'):
        assert removed not in text
    assert 'schedule:' not in text and 'workflow_dispatch:' in text  # a timer on dl380g10 starts the record (#1739)
    assert "    if: github.event_name == 'workflow_dispatch'\n    runs-on: ubuntu-24.04\n    timeout-minutes: 335" in text
    assert 'labeled' not in text
    assert 'check_no_secret_leak.py' in text or 'check-no-secret-leak' in text


def test_mergify_checks_speculative_batches_and_keeps_the_tl3b_contract():
    text = (ROOT / '.mergify.yml').read_text()
    commands = text.split('\ncommands_restrictions:\n', 1)[1].split('\nmerge_queue:\n', 1)[0]
    queue_rules = text.split('\nqueue_rules:\n', 1)[1].split('\npull_request_rules:\n', 1)[0]
    assert '\nscopes:' not in '\n' + text
    # With skip_intermediate_results, a passing batch merges earlier batches whose diffs checking_base_sha omits.
    assert 'skip_intermediate_results' not in text
    assert queue_rules.startswith('  - name: quarantine\n')
    assert '\n  - name: default\n' in queue_rules
    quarantine_rule, default_rule = queue_rules.split('\n  - name: default\n', 1)
    assert '      - files = tools/ci/gate_quarantine.json\n' in quarantine_rule
    assert '    batch_size: 1\n' in quarantine_rule
    assert '      - files != tools/ci/gate_quarantine.json\n' in default_rule
    assert '    batch_size: 4\n' in default_rule
    for rule in (quarantine_rule, default_rule):
        for entry in ('label = queue', 'check-success = branch rule', 'check-success = pr-gate',
                      'check-success = gate', 'max_checks_retries: 1', 'checks_timeout: 60 minutes'):
            assert entry in rule
    for entry in ('mode: serial', 'max_parallel_checks: 2',
                  'queued_label: queued', 'dequeued_label: dequeued'):
        assert entry in text
    for command in ('queue', 'requeue'):
        assert f'  {command}:\n    conditions:\n      - or:\n' in commands
    assert commands.count('sender=tl3-robtand[bot]') == commands.count('sender-permission>=write') == 2


def test_impacted_output_is_read_in_either_form():
    """bazel-diff v70.0.2 prints a JSON list with distances when it reads dependency edges."""
    assert bazel_gate.impacted_labels('[{"label": "@@//tests:test_wire", "targetDistance": 1}]') == \
        {'//tests:test_wire'}
    assert bazel_gate.impacted_labels('//tests:test_wire\n@//src/tessera:wire\n') == \
        {'//tests:test_wire', '//src/tessera:wire'}
    with pytest.raises(bazel_gate.GateError):
        bazel_gate.impacted_labels('[{"name": "x"}]')


def test_the_gate_pins_the_shared_bazel_diff():
    assert bazel_gate.BAZEL_DIFF_URL.endswith('/v70.0.2/bazel-diff-rust-linux-amd64')
    assert bazel_gate.BAZEL_DIFF_SHA256 == '44226a1d1d5239abc8bc6158de1f886fcbbf58e44479ec178df8c01e7e32102e'


@pytest.fixture
def artifact_gate(monkeypatch, tmp_path):
    root = tmp_path / 'workspace'
    root.mkdir()
    output = root / 'gate-artifacts'
    output.mkdir()
    monkeypatch.setattr(bazel_gate, 'ROOT', root)
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(output))
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'fake-runner-secret-for-artifact-tests')
    monkeypatch.setenv('UNRELATED_TOKEN', 'fake-unrelated-token-never-printed')
    monkeypatch.delenv('BBRUN_FINAL_SCAN', raising=False)
    monkeypatch.setattr(bazel_gate, 'gate_pr', lambda *args: {'verdict': 'pass', 'inputs': []})

    def run():
        return bazel_gate.main(['pr', '--base', 'a' * 40, '--head', 'b' * 40], workspace=object())

    return root, output, run


def test_the_final_scan_covers_both_diagnostic_logs(monkeypatch, artifact_gate):
    root, output, run = artifact_gate
    names = ['pr-bazel-remote-grpc.log', 'pr-execution_log.binpb.zst']
    for name in names:
        (root / name).write_text('safe diagnostic')
    scans = []
    scan = bazel_gate.check_no_secret_leak.main

    def record(argv):
        scans.append(argv)
        return scan(argv)

    monkeypatch.setattr(bazel_gate.check_no_secret_leak, 'main', record)
    assert run() == 0
    assert all((output / name).is_file() for name in names)
    assert len(scans) == 1
    assert str(output) in scans[0]
    assert ['--env', 'BUILDBUDDY_API_KEY'] == scans[0][1:3]
    assert ['--require', 'BUILDBUDDY_API_KEY'] == scans[0][-2:]


@pytest.mark.parametrize('leak', [False, True])
def test_zstd_diagnostics_are_decoded_before_upload(leak, monkeypatch, artifact_gate):
    zstd = pytest.importorskip('compression.zstd', reason='the production scanner uses Python 3.14')
    root, output, run = artifact_gate
    name = 'pr-execution_log.binpb.zst'
    secret = 'S' * 3000
    monkeypatch.setenv('BUILDBUDDY_API_KEY', secret)
    payload = secret.encode() if leak else b'safe diagnostic'
    compressed = zstd.compress(payload)
    assert secret.encode() not in compressed
    (root / name).write_bytes(compressed)
    assert run() == int(leak)
    assert (output / name).exists() is not leak


def test_an_unscannable_artifact_is_excluded_but_safe_artifacts_remain(monkeypatch, artifact_gate, capsys):
    root, output, run = artifact_gate
    name = 'pr-execution_log.binpb.zst'
    (root / name).write_bytes(b'\x28\xb5\x2f\xfd safe diagnostic without an available decoder')
    monkeypatch.setattr(bazel_gate.check_no_secret_leak, 'zstd', None)
    assert run() == 0
    assert not (output / name).exists()
    assert (output / 'gate-result.json').exists()
    assert 'excluded from upload' in capsys.readouterr().out


def test_an_incomplete_artifact_with_a_secret_hit_still_fails(monkeypatch, artifact_gate):
    _, output, run = artifact_gate
    (output / 'mixed.zst').write_bytes(b'\x28\xb5\x2f\xfd fake-runner-secret-for-artifact-tests')
    monkeypatch.setattr(bazel_gate.check_no_secret_leak, 'zstd', None)
    assert run() == 1
    assert list(output.iterdir()) == []


@pytest.fixture
def scanner_python_archive(monkeypatch, tmp_path):
    monkeypatch.setattr(bazel_gate.tempfile, 'gettempdir', lambda: str(tmp_path))
    import tarfile

    payload = io.BytesIO()
    executable = b'pinned scanner interpreter fixture'
    with tarfile.open(fileobj=payload, mode='w:gz') as archive:
        member = tarfile.TarInfo('python/bin/python3.14')
        member.size = len(executable)
        member.mode = 0o755
        archive.addfile(member, io.BytesIO(executable))
    data = payload.getvalue()
    monkeypatch.setattr(bazel_gate, 'SCANNER_PYTHONS', {
        machine: (f'https://fixture.invalid/{machine}.tar.gz', hashlib.sha256(data).hexdigest())
        for machine in ('x86_64', 'aarch64')}, raising=False)
    monkeypatch.setattr(bazel_gate.os, 'uname', lambda: type('Machine', (), {'machine': 'x86_64'})())
    requests, commands, received = [], [], []

    def download(url, **kwargs):
        assert url.startswith('https://') and url.endswith('.tar.gz')
        requests.append(url)
        return io.BytesIO(data)

    def no_pip(argv, **kwargs):
        commands.append(argv)
        received.extend(name for name in ('BUILDBUDDY_API_KEY', 'UNRELATED_TOKEN')
                        if kwargs.get('env', {}).get(name))
        assert argv[1:3] == ['-m', 'pip'], 'the scanner bootstrap must not spawn children'
        return bazel_gate.subprocess.CompletedProcess(argv, 1, stdout='', stderr='No module named pip')

    monkeypatch.setattr(bazel_gate.urllib.request, 'urlopen', download)
    monkeypatch.setattr(bazel_gate.subprocess, 'run', no_pip)
    return data, executable, requests, commands, received


@pytest.mark.parametrize('machine', ['x86_64', 'aarch64'])
def test_native_scanner_bootstrap_works_without_pip_and_replaces_the_process(
        monkeypatch, tmp_path, scanner_python_archive, machine):
    _, executable, requests, commands, received = scanner_python_archive
    monkeypatch.setattr(bazel_gate.os, 'uname', lambda: type('Machine', (), {'machine': machine})())
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'fake-bootstrap-secret')
    monkeypatch.setenv('UNRELATED_TOKEN', 'fake-bootstrap-token')
    monkeypatch.setattr(bazel_gate.sys, 'version_info', (3, 12))
    monkeypatch.setattr(bazel_gate.tempfile, 'gettempdir', lambda: str(tmp_path))

    class ReplacedProcess(Exception):
        pass

    def replace(path, arguments):
        assert Path(path).read_bytes() == executable
        assert Path(path).name == 'python3.14'
        assert arguments == [str(path), *bazel_gate.sys.argv]
        raise ReplacedProcess

    monkeypatch.setattr(bazel_gate.os, 'execv', replace)
    with pytest.raises(ReplacedProcess):
        bazel_gate.require_scan_python()
    assert requests == [f'https://fixture.invalid/{machine}.tar.gz']
    assert commands == []
    assert received == []


@pytest.mark.parametrize('version', [(3, 12), (3, 14)])
def test_native_scanner_bootstrap_refuses_an_unknown_machine_before_download(
        monkeypatch, scanner_python_archive, version):
    _, _, requests, commands, _ = scanner_python_archive
    monkeypatch.setattr(bazel_gate.sys, 'version_info', version)
    monkeypatch.setattr(bazel_gate.os, 'uname', lambda: type('Machine', (), {'machine': 'unknown'})())
    with pytest.raises(bazel_gate.GateError, match='unsupported scanner machine: unknown'):
        bazel_gate.require_scan_python()
    assert requests == [] and commands == []


def test_native_scanner_bootstrap_rejects_a_changed_archive_before_execution(
        monkeypatch, scanner_python_archive):
    data, *_ = scanner_python_archive
    monkeypatch.setattr(bazel_gate.sys, 'version_info', (3, 12))
    monkeypatch.setattr(bazel_gate.urllib.request, 'urlopen', lambda *args, **kwargs: io.BytesIO(data + b'changed'))
    monkeypatch.setattr(bazel_gate.os, 'execv', lambda *args: pytest.fail('unverified interpreter executed'))
    with pytest.raises(bazel_gate.GateError, match='SHA256'):
        bazel_gate.require_scan_python()


def test_native_scanner_bootstrap_fails_closed_when_the_download_fails(monkeypatch, scanner_python_archive):
    monkeypatch.setattr(bazel_gate.sys, 'version_info', (3, 12))

    def unavailable(*args, **kwargs):
        raise urllib.error.HTTPError('url', 403, 'denied', {}, None)

    monkeypatch.setattr(bazel_gate.urllib.request, 'urlopen', unavailable)
    monkeypatch.setattr(bazel_gate.os, 'execv', lambda *args: pytest.fail('unavailable interpreter executed'))
    with pytest.raises(bazel_gate.GateError, match='scanner bootstrap failed'):
        bazel_gate.require_scan_python()


def test_hosted_upload_scans_use_python_314_and_the_exclusion_wrapper():
    import re
    text = (ROOT / '.github/workflows/gate.yml').read_text()
    for job in ('bazel', 'post-merge'):
        section = re.split(r'\n  [a-z][\w-]*:\n', text.split('\n  ' + job + ':\n', 1)[1])[0]
        assert "python-version: '3.14'" in section
        assert 'bazel_gate.py scan-artifacts' in section


def test_only_the_scanned_staging_tree_is_published(monkeypatch, artifact_gate):
    root, output, run = artifact_gate
    upload = root / 'remote-upload'
    upload.mkdir()
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(upload))
    assert run() == 0
    assert not output.exists()
    assert (upload / 'gate-result.json').exists()


@pytest.mark.parametrize('name', ['pr-bazel-remote-grpc.log', 'pr-execution_log.binpb.zst', 'summary.json'])
def test_a_secret_artifact_is_removed_and_fails_the_gate(name, artifact_gate, capsys):
    root, output, run = artifact_gate
    directory = root if name.startswith('pr-') else output
    (directory / name).write_text('fake-runner-secret-for-artifact-tests')
    assert run() == 1
    assert list(output.iterdir()) == []
    text = capsys.readouterr().out
    assert name in text
    assert 'fake-runner-secret-for-artifact-tests' not in text
    assert 'fake-unrelated-token-never-printed' not in text


@pytest.mark.parametrize('name', ['raw-bep.json', 'nested/events.binpb', 'command.log',
                                  'nested/bazel_command_log.txt'])
def test_bep_and_command_logs_are_deleted_even_without_a_secret(name, artifact_gate):
    _, output, run = artifact_gate
    path = output / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('safe bytes in a forbidden artifact')
    assert run() == 1
    assert not path.exists()


@pytest.mark.parametrize('key', [None, ''])
def test_a_blind_gate_scan_fails_without_deleting_artifacts(key, monkeypatch, artifact_gate, capsys):
    _, output, run = artifact_gate
    if key is None:
        monkeypatch.delenv('BUILDBUDDY_API_KEY')
    else:
        monkeypatch.setenv('BUILDBUDDY_API_KEY', key)
    (output / 'keep.json').write_text('{}')
    assert run() == 1
    assert (output / 'keep.json').is_file()
    assert 'secret scan blind: key unavailable' in capsys.readouterr().out


def test_an_unreadable_compressed_artifact_is_excluded(artifact_gate):
    _, output, run = artifact_gate
    (output / 'broken.gz').write_bytes(b'\x1f\x8btruncated gzip')
    assert run() == 0
    assert not (output / 'broken.gz').exists()
    assert (output / 'gate-result.json').exists()


def test_a_failed_gate_still_scans_its_artifacts(monkeypatch, artifact_gate):
    _, output, run = artifact_gate

    def fail(*args):
        raise bazel_gate.GateError('controlled gate failure')

    monkeypatch.setattr(bazel_gate, 'gate_pr', fail)
    (output / 'summary.json').write_text('fake-runner-secret-for-artifact-tests')
    assert run() == 1
    assert list(output.iterdir()) == []


@pytest.mark.parametrize('program', ['git', 'bazel'])
def test_no_gate_child_inherits_the_scanner_key(program, monkeypatch, tmp_path):
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'fake-runner-secret-for-artifact-tests')
    monkeypatch.setenv('MERGIFY_TOKEN', 'fake-mergify-secret')
    received_names = []

    def execute(command, **options):
        environment = options.get('env')
        received_names.extend(name for name in ('BUILDBUDDY_API_KEY', 'MERGIFY_TOKEN')
                              if environment is None or environment.get(name))
        return bazel_gate.subprocess.CompletedProcess(command, 0, stdout='ok')

    monkeypatch.setattr(bazel_gate.subprocess, 'run', execute)
    assert bazel_gate.Workspace(tmp_path).run(program, 'version') == 'ok'
    assert received_names == []


def test_hosted_scans_fail_closed_when_the_key_is_unavailable():
    text = (ROOT / '.github/workflows/gate.yml').read_text()
    scans = text.split('python3 tools/ci/bazel_gate.py scan-artifacts gate-output')[0:-1]
    assert len(scans) == 2
    for preceding in scans:
        assert 'secret scan blind: key unavailable' in preceding.rsplit('run: |', 1)[-1]
    assert text.count('id: artifact_scan') == 2
    assert text.count("if: always() && steps.artifact_scan.outcome == 'success'") == 2


def test_bbrun_marker_defers_the_gate_scan(monkeypatch, artifact_gate, capsys):
    _, output, run = artifact_gate
    monkeypatch.setenv('BBRUN_FINAL_SCAN', '1')
    monkeypatch.delenv('BUILDBUDDY_API_KEY')
    assert run() == 0
    assert (output / 'gate-result.json').is_file()
    assert 'secret scan deferred to bbrun final scan' in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize('marker', ['', '0', 'true', '01'])
def test_only_the_exact_bbrun_marker_defers_the_gate_scan(marker, monkeypatch, artifact_gate, capsys):
    _, _, run = artifact_gate
    monkeypatch.setenv('BBRUN_FINAL_SCAN', marker)
    monkeypatch.delenv('BUILDBUDDY_API_KEY')
    assert run() == 1
    assert 'secret scan blind: key unavailable' in capsys.readouterr().out


def test_the_remote_gate_does_not_defer_its_final_scan():
    class Args:
        mode, base, head, checkout, branch = 'pr', 'a' * 40, 'b' * 40, '', 'feature'
        repo, cpu, memory, timeout = remote_gate.REPOSITORY, 4, '8GB', 45

    assert 'BBRUN_FINAL_SCAN' not in json.dumps(remote_gate.run_request(Args))


def _assignment(tree, name):
    return next(statement.value for statement in tree.body if isinstance(statement, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == name for target in statement.targets))


@pytest.mark.parametrize('rule', ['exports_files', 'filegroup'])
def test_bazel_tool_inputs_exclude_generated_artifacts(tmp_path, rule):
    package = ROOT / 'tools/bazel'
    build = ast.parse((package / 'BUILD.bazel').read_text())
    generator = ast.parse((package / 'build_files.py').read_text())
    required_excludes = ast.literal_eval(_assignment(generator, 'GLOB_EXCLUDE'))
    call = next(statement.value for statement in build.body if isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Call) and statement.value.func.id == rule
                and (rule == 'exports_files' or any(keyword.arg == 'name' and keyword.value.value == 'files'
                                                    for keyword in statement.value.keywords)))
    inputs = call.args[0] if rule == 'exports_files' else next(
        keyword.value for keyword in call.keywords if keyword.arg == 'srcs')
    parts = [inputs.left, inputs.right] if isinstance(inputs, ast.BinOp) else [inputs]
    glob_call = next(part for part in parts if isinstance(part, ast.Call) and part.func.id == 'glob')
    excludes = next((keyword.value for keyword in glob_call.keywords if keyword.arg == 'exclude'), None)
    if isinstance(excludes, ast.Name):
        excludes = _assignment(build, excludes.id)
    patterns = ast.literal_eval(excludes) if excludes is not None else []

    files = {'BUILD.bazel', 'gate_fallback.py', '__pycache__/gate_fallback.cpython-312.pyc'}
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    def matches(globs):
        return {path for pattern in globs
                for path in glob.glob(pattern, root_dir=tmp_path, recursive=True, include_hidden=True)} & files

    explicit = {path for part in parts if isinstance(part, ast.List) for path in ast.literal_eval(part)}
    selected = explicit | (matches(ast.literal_eval(glob_call.args[0])) - matches(patterns))
    expected = {'BUILD.bazel', 'gate_fallback.py'} if rule == 'exports_files' else {'gate_fallback.py'}
    assert selected == expected
    assert set(required_excludes) <= set(patterns)


@pytest.mark.parametrize('architecture', ['amd64', 'arm64'])
def test_action_platforms_use_amd64_pool_and_hosted_arm64_without_fallback(architecture):
    import re
    build = (ROOT / 'tools/bazel/BUILD.bazel').read_text()
    blocks = re.findall(r'platform\(.*?\n\)', build, re.S)
    block = next(block for block in blocks if f'name = "linux_{architecture}"' in block)
    assert ('"Pool": "selfhosted-amd64"' in block if architecture == 'amd64' else '"Pool"' not in block)
    assert f'"use-self-hosted-executors": "{str(architecture == "amd64").lower()}"' in block
    config = 'remote' if architecture == 'amd64' else 'remote-arm64'
    bazelrc = (ROOT / '.bazelrc').read_text()
    assert f'build:{config} --remote_local_fallback=false' in bazelrc
    assert f'build:{config} --platforms=//tools/bazel:linux_{architecture}' in bazelrc


@pytest.mark.parametrize('mode', ['pr', 'main'])
def test_gate_and_postmerge_keep_the_cloud_runner(mode):
    class Args:
        base, head, checkout, branch = 'a'*40, 'b'*40, '', 'feature'
        repo, cpu, memory, timeout = remote_gate.REPOSITORY, 4, '8GB', 45
    Args.mode = mode
    properties = remote_gate.run_request(Args)['platform_properties']
    assert properties['workload-isolation-type'] == 'firecracker'
    assert 'Pool' not in properties and 'use-self-hosted-executors' not in properties


@pytest.mark.parametrize('pytest_status,failure', [(0, ''), (1, '<failure>assertion</failure>'),
                                                 (1, '<error>hard timeout</error>')])
def test_python_runner_warns_without_overriding_assertions_or_timeouts(
        tmp_path, monkeypatch, pytest_status, failure):
    import sys
    from types import SimpleNamespace
    runner = _load('python_runner', 'tools/bazel/python_runner.py')
    monkeypatch.syspath_prepend(str(ROOT / 'tools/ci'))
    import gate_budget
    path = 'tests/test_fixture_wire.py'
    warning = {'nodeid': path+'::test_one', 'seconds': 10000, 'budget_seconds': 20}
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('TS_BAZEL_LANE', raising=False)
    monkeypatch.delenv('TS_TRACE', raising=False)
    monkeypatch.delenv('TEST_TOTAL_SHARDS', raising=False)
    monkeypatch.setenv('TEST_TMPDIR', str(tmp_path))
    outputs = tmp_path / 'outputs'
    monkeypatch.setenv('TEST_UNDECLARED_OUTPUTS_DIR', str(outputs))
    monkeypatch.setenv('XML_OUTPUT_FILE', str(tmp_path/'junit.xml'))
    monkeypatch.setattr(sys, 'argv', ['python_runner.py', path, 'torch', '--budget={}'])
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    monkeypatch.setattr(runner, 'prepare_remote_test', lambda root: (scratch, {}))
    monkeypatch.setattr(runner, 'budget', lambda *args: (
        gate_budget, {'seconds': 20, 'slow': {}, 'enforce': True}))
    calls = []
    def execute(command, **kwargs):
        calls.append(command)
        reports = dict(arg.split('=', 1) for arg in command
                       if arg.startswith(('--surface-json=', '--junitxml=', '--gate-component-count=')))
        Path(reports['--surface-json']).write_text(json.dumps({
            'schema': 'tessera.test_surface.v3', 'role': 'population', 'not_collected': [],
            'counts': {'failed': int(failure.startswith('<failure>')),
                       'error': int(failure.startswith('<error>'))},
        }))
        Path(kwargs['env']['TESSERA_PYTEST_EXIT_STATUS']).write_text(str(pytest_status))
        Path(reports['--gate-component-count']).write_text('1')  # The collector counts one test.
        Path(reports['--junitxml']).write_text(
            '<testsuite><testcase file="tests/test_fixture_wire.py" classname="tests.test_fixture_wire" '
            f'name="test_one" time="10000">{failure}</testcase></testsuite>')
        return SimpleNamespace(returncode=pytest_status)
    monkeypatch.setattr(runner.subprocess, 'run', execute)
    assert runner.main() == pytest_status
    assert len(calls) == 1
    assert json.loads((outputs/'budget_warnings.json').read_text())['warnings'] == [warning]
    assert not (outputs/'budget_overrun.json').exists()
    if pytest_status == 0:
        assert json.loads((outputs/'inventory.json').read_text())['budget_warnings'] == [warning]


@pytest.fixture
def tl3b_run(tmp_path, monkeypatch):
    import sys
    from textwrap import dedent

    runner = _load('python_runner', 'tools/bazel/python_runner.py')
    path = 'tests/test_tl3b_example.py'
    project = tmp_path / 'project'
    private = tmp_path / 'private'
    outputs = tmp_path / 'outputs'
    private.mkdir()
    (project / path).parent.mkdir(parents=True)
    (tmp_path / 'project/conftest.py').write_text(dedent("""\
        import json
        from pathlib import Path

        def pytest_addoption(parser):
            parser.addoption('--surface-json')

        def pytest_sessionfinish(session):
            reporter = session.config.pluginmanager.get_plugin('terminalreporter')
            Path(session.config.getoption('--surface-json')).write_text(json.dumps({
                'schema': 'tessera.test_surface.v3', 'role': 'population', 'not_collected': [],
                'counts': {key: len(reporter.stats.get(key, [])) for key in ('failed', 'error')},
            }))
    """))
    monkeypatch.chdir(project)
    monkeypatch.syspath_prepend(str(ROOT / 'tools/ci'))
    monkeypatch.setattr(sys, 'executable', sys.executable)  # The runner selects a temporary venv.
    for key in ('TS_BAZEL_LANE', 'TS_TRACE', 'TEST_TOTAL_SHARDS', 'TL3B_CPU_CHECK', 'PYTEST_ADDOPTS'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('TEST_TMPDIR', str(private))
    monkeypatch.setenv('TEST_UNDECLARED_OUTPUTS_DIR', str(outputs))
    monkeypatch.setenv('XML_OUTPUT_FILE', str(private / 'junit.xml'))

    def run(source, *options, budget=None):
        (project / path).write_text(dedent(source))
        limits = {'seconds': 80, 'slow': {}} if budget is None else budget
        monkeypatch.setattr(sys, 'argv', ['runner', path, 'bytes', '--budget=' + json.dumps(limits), *options])
        return runner.main()

    return path, outputs / 'tl3b_outcomes.json', run


def test_tl3b_native_reports(tl3b_run):
    path, receipt, run = tl3b_run
    assert run("""
        import pytest
        def test_pass(): pass
        def test_fail(): assert False, 'broken assertion'
        def test_error(): raise RuntimeError('call error')
        def test_skip(): pytest.skip('skip detail')
        @pytest.mark.xfail(reason='expected failure')
        def test_xfail(): assert False
        @pytest.mark.xfail(reason='unexpected pass')
        def test_xpass(): pass
    """) == 1
    doc = json.loads(receipt.read_text())
    assert doc['schema'] == 'prismaquant.tl3b_outcomes.v1'
    assert doc['assertion_fidelity'] == 'tl3b_native'
    assert type(doc['exit_code']) is int and doc['exit_code'] == 1
    assert doc['session_complete'] is True and doc['cpu_check'] is False
    assert not doc.get('collection_error') and not doc.get('timed_out')
    assert doc['torch_import_phase'] == 'none'
    expected = {'pass': 'pass', 'fail': 'fail', 'error': 'error', 'skip': 'skip', 'xfail': 'skip', 'xpass': 'pass'}
    assert doc['outcomes'] == {f'{path}::test_{name}': result for name, result in expected.items()}
    reasons = [(name, 'call', result) for name, result in (
        ('fail', 'failed'), ('error', 'failed'), ('skip', 'skipped'), ('xfail', 'xfailed'), ('xpass', 'xpassed'))]
    assert [row[:3] for row in doc['reasons']] == [[f'{path}::test_{name}', phase, result]
                                                   for name, phase, result in reasons]
    assert all(len(row) == 4 and row[3].isprintable() and len(row[3]) <= 512 for row in doc['reasons'])
    assert 'broken assertion' in doc['reasons'][0][3]
    assert 'skip detail' in doc['reasons'][2][3]
    times = doc['durations']
    assert set(times['files']) == {path}
    file = times['files'][path]
    cases = times['slowest_cases']
    assert file['cases'] == len(expected) == len(cases)
    assert {case['nodeid'] for case in cases} == set(doc['outcomes'])
    totals = [case['total_s'] for case in cases]
    assert totals == sorted(totals, reverse=True)
    for phase in ('setup_s', 'call_s', 'teardown_s'):
        assert all(case[phase] >= 0 for case in cases)
        assert file[phase] == pytest.approx(sum(case[phase] for case in cases))
    for case in cases:
        assert case['total_s'] == pytest.approx(case['setup_s'] + case['call_s'] + case['teardown_s'])
    assert file['collect_s'] >= 0
    assert file['total_s'] == pytest.approx(file['collect_s'] + sum(totals))


@pytest.mark.parametrize('option', ['ordinary', 'environment', '--cpu-check'])
def test_tl3b_device_fixture_skip(tl3b_run, monkeypatch, option):
    path, receipt, run = tl3b_run
    if option == 'environment':
        monkeypatch.setenv('TL3B_CPU_CHECK', '1')
    assert run("""
        import pytest
        @pytest.fixture
        def device(): pytest.skip('device unavailable')
        def test_device(device): pass
        def test_skip(): pytest.skip('device unavailable')
        def test_pass(): pass
    """, *(['--cpu-check'] if option == '--cpu-check' else [])) == 0
    doc = json.loads(receipt.read_text())
    cpu = option != 'ordinary'
    assert doc['cpu_check'] is cpu and doc['session_complete'] is True
    assert doc['assertion_fidelity'] == 'tl3b_native' and doc['exit_code'] == 0
    assert doc['outcomes'] == {path + '::test_device': 'gpu-skip' if cpu else 'skip',
                               path + '::test_skip': 'skip', path + '::test_pass': 'pass'}
    assert doc['reasons'][0][:3] == [path + '::test_device', 'setup', 'skipped']


@pytest.mark.parametrize('index,selected,raw_status', [(0, ['test_a'], 0), (1, ['test_b'], 0), (2, [], 5)])
def test_tl3b_shard_records_only_selected_nodes(tl3b_run, monkeypatch, index, selected, raw_status):
    path, receipt, run = tl3b_run
    monkeypatch.setenv('TEST_SHARD_INDEX', str(index))
    monkeypatch.setenv('TEST_TOTAL_SHARDS', '3')
    monkeypatch.setenv('TEST_SHARD_STATUS_FILE', str(receipt.parent / 'shard-status'))
    assert run('def test_a(): pass\ndef test_b(): pass\n') == 0
    doc = json.loads(receipt.read_text())
    assert doc['assertion_fidelity'] == 'tl3b_native' and doc['session_complete'] is True
    assert doc['exit_code'] == raw_status and doc['deselected'] == 2 - len(selected)
    assert doc['outcomes'] == {path + '::' + name: 'pass' for name in selected}


@pytest.mark.parametrize('scope,first_shard', [
    ('module', {'test_zulu', 'test_alpha', 'test_a_tie'}),
    ('package', {'test_middle', 'test_zulu'}),
    ('session', {'test_middle', 'test_zulu'}),
])
def test_shards_balance_whole_components_in_collection_order(tl3b_run, monkeypatch, scope, first_shard):
    path, receipt, run = tl3b_run
    source = f"""
        import pytest
        @pytest.fixture(scope='{scope}')
        def shared(): pass
        def test_zulu(shared): pass
        def test_middle(): pass
        def test_alpha(shared): pass
        def test_z_tie(): pass
        def test_a_tie(): pass
    """
    seconds = {'test_zulu': 6, 'test_middle': 11, 'test_alpha': 6, 'test_z_tie': 7, 'test_a_tie': 7}
    budget = {'seconds': 80, 'slow': {}, 'node_seconds': {path + '::' + k: v for k, v in seconds.items()}}
    monkeypatch.setenv('TEST_TOTAL_SHARDS', '2')
    monkeypatch.setenv('TEST_SHARD_STATUS_FILE', str(receipt.parent / 'shard-status'))
    expected = [first_shard, seconds.keys() - first_shard]
    for index in (1, 0, 1):
        monkeypatch.setenv('TEST_SHARD_INDEX', str(index))
        assert run(source, budget=budget) == 0
        assert json.loads(receipt.read_text())['outcomes'] == {path + '::' + n: 'pass' for n in expected[index]}


def test_tl3b_collection_failure(tl3b_run):
    path, receipt, run = tl3b_run
    run("raise RuntimeError('broken import')")
    doc = json.loads(receipt.read_text())
    assert doc['exit_code'] == 2 and doc['session_complete'] is False
    assert doc['outcomes'] == {path + '::<collection>': 'error'}
    assert doc['reasons'][0][:3] == [path + '::<collection>', 'collect', 'error']


def test_tl3b_uses_the_report_published_after_a_gate_retry(tl3b_run, tmp_path):
    path, receipt, run = tl3b_run
    node = path + '::test_retry'
    policy = tmp_path / 'project/tools/ci/gate_flaky.json'
    policy.parent.mkdir(parents=True)
    policy.write_text(json.dumps({node: {'issue': 1, 'reason': 'retry fixture'}}))
    assert run("""
        attempts = []
        def test_retry():
            attempts.append(1)
            assert len(attempts) == 2
    """) == 0
    doc = json.loads(receipt.read_text())
    assert doc['outcomes'] == {node: 'pass'} and doc['reasons'] == []
    assert doc['session_complete'] is True and doc['exit_code'] == 0


def test_tl3b_crash_before_session_finish(tl3b_run):
    _, receipt, run = tl3b_run
    assert run('import os\ndef test_crash(): os._exit(17)') == 17
    doc = json.loads(receipt.read_text())
    assert doc['schema'] == 'prismaquant.tl3b_outcomes.v1' and doc['assertion_fidelity'] == 'incomplete'
    assert doc['exit_code'] == 17 and doc['session_complete'] is False
    assert doc['outcomes'] == {} and doc['reasons'] == []


def test_tl3b_only_publishes_in_bazel_outputs(tl3b_run, monkeypatch, tmp_path):
    _, receipt, run = tl3b_run
    monkeypatch.delenv('TEST_UNDECLARED_OUTPUTS_DIR')
    assert run('def test_pass(): pass') == 0
    assert not receipt.exists() and not (tmp_path / 'private' / receipt.name).exists()


def test_tl3b_unhashable_xfail_setup_exception_does_not_crash(tl3b_run):
    path, receipt, run = tl3b_run
    assert run("""
        from dataclasses import dataclass
        import pytest

        @dataclass(eq=True)
        class UnhashableError(Exception):
            code: int

        @pytest.fixture
        def broken():
            raise UnhashableError(1)

        @pytest.mark.xfail(raises=UnhashableError)
        def test_xfail_setup(broken):
            pass
    """) == 0
    doc = json.loads(receipt.read_text())
    assert doc['session_complete'] is True and doc['outcomes'] == {path + '::test_xfail_setup': 'skip'}


def test_tl3b_timeout_past_reason_cap_sets_timed_out(tl3b_run):
    path, receipt, run = tl3b_run
    assert run("""
        import pytest

        @pytest.mark.parametrize('i', range(105))
        def test_many_skips(i):
            pytest.skip('skip')

        def test_late_timeout():
            pytest.fail('Timeout (>300.0s) from pytest-timeout')
    """) == 1
    doc = json.loads(receipt.read_text())
    assert len(doc['reasons']) == 100
    assert doc.get('timed_out') is True
    assert doc['outcomes'][path + '::test_late_timeout'] == 'fail'


@pytest.mark.parametrize('mode', ['pr', 'main', 'fallback'])
@pytest.mark.parametrize('checker,message', [
    ('requirements.py', 'Bazel requirements drifted'),
    ('bazel_parity.py', 'tests/test_wire.py: no bytes target //tests:test_wire.bytes'),
])
@pytest.mark.parametrize('stale', [False, True])
def test_generated_input_failure_matches_final_verdict(
        tmp_path, monkeypatch, mode, checker, message, stale):
    import shutil

    root = tmp_path / 'workspace'
    (root / 'tools/ci').mkdir(parents=True)
    (root / 'tools/bazel').mkdir()
    (root / 'tests').mkdir()
    sources = [ROOT / 'tools/ci/bazel_parity.py', ROOT / 'tools/ci/gate_select.py',
               ROOT / 'tools/bazel/requirements.py', ROOT / 'tools/bazel/requirements.txt',
               ROOT / 'tools/ci/gate_requirements.txt', ROOT / 'tools/ci/gate_torch_requirements.txt',
               ROOT / 'tools/ci/gate_prismaquant_requirements.txt']
    for source in sources:
        shutil.copyfile(source, root / source.relative_to(ROOT))
    for name in ('nonhermetic.bzl', 'test_inputs.bzl'):
        (root / 'tools/bazel' / name).write_text('')
    (root / 'tools/ci/gate_quarantine.json').write_text('{"lanes": {"bytes": [], "torch": []}}')
    (root / 'tests/test_wire.py').write_text('def test_wire(): pass\n')
    build = ''.join('ts_py_test(\n    name = "' + name + '",\n'
                    '    path = "tests/test_wire.py",\n)\n'
                    for name in ('test_wire', 'test_wire.bytes'))
    (root / 'tests/BUILD.bazel').write_text(build)
    subprocess.run(['git', 'init', '--quiet', str(root)], check=True)
    if stale and checker == 'requirements.py':
        (root / 'tools/bazel/requirements.txt').write_text('')
    if stale and checker == 'bazel_parity.py':
        (root / 'tests/BUILD.bazel').write_text(build[:build.index('ts_py_test(', 1)])
    run = subprocess.run

    def transport(command, **kwargs):
        # Execute the real selected checker. Other generated checks are successful
        # external responses, so neither their inputs nor their policies are under test.
        if len(command) > 1 and str(command[1]).startswith(('tools/bazel/', 'tools/ci/')):
            if Path(command[1]).name != checker:
                return subprocess.CompletedProcess(command, 0, stdout='', stderr='')
        return run(command, **kwargs)

    monkeypatch.setattr(bazel_gate.subprocess, 'run', transport)
    monkeypatch.setattr(bazel_gate, 'ROOT', root)
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'generated-input-test-secret')
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(root / 'gate-artifacts'))
    monkeypatch.delenv('BBRUN_FINAL_SCAN', raising=False)
    warning = {'label': '//tests:test_wire', 'nodeid': 'test_wire', 'seconds': 10, 'budget_seconds': 1}

    class Workspace(bazel_gate.Workspace):
        def ensure_commit(self, sha): pass
        def checkout(self, sha): pass
        def ensure_history(self, head): pass
        def changes(self, base, head):
            return ({'tools/ci/bazel_gate.py'} if mode == 'fallback' else {'src/fixture/wire.py'}), set()
        def used_sources(self): return USED
        def bazel_diff(self, base, head): return {'//tests:test_wire'}
        def tests(self, architecture): return {'//tests:test_wire'}
        def retry_targets(self): return set()
        def graph_impact(self, base): return None
        def build(self, *args): return True
        def test(self, *args): return {'//tests:test_wire': 'PASSED'}, [warning]
        def full_plan(self, architectures):
            return {'plan_digest': 'd' * 64, 'architectures': {
                arch: [{'rules': ['//tests:test_wire'], 'tests': ['//tests:test_wire']}] for arch in architectures}}

    exit_code = bazel_gate.main([mode if mode != 'fallback' else 'pr', '--base', 'a'*40, '--head', 'b'*40],
                               workspace=Workspace(root))
    result = json.loads((root / 'gate-artifacts/gate-result.json').read_text())
    print('GENERATED_INPUT_RESULT ' + json.dumps({'checker': checker, 'stale': stale, 'exit': exit_code,
                                                'result': result}))
    assert exit_code == int(stale)
    if stale:
        assert result.get('verdict') == 'fail', result
        assert any(checker in problem and message in problem for problem in result['inputs'])
    else:
        assert result['inputs'] == []
        if mode == 'pr':
            assert result['verdict'] == 'pass'
    if mode == 'pr':
        assert result['selected'] == ['//tests:test_wire'] and result['failed'] == []
        assert result['budget_warnings'] == [warning]
    else:
        assert result['full_populations']['amd64']['tests'] == ['//tests:test_wire']


def test_input_commands_overlap_and_report_in_command_order(monkeypatch, capsys):
    names = ['build_files.py', 'requirements.py', 'bazel_parity.py']
    ready = threading.Barrier(len(names))

    def run(command, **kwargs):
        name = Path(command[1]).name
        assert kwargs['stderr'] == bazel_gate.subprocess.STDOUT
        ready.wait(timeout=8)
        return bazel_gate.subprocess.CompletedProcess(command, 1, stdout=f'{name} diagnostic\n')

    monkeypatch.setattr(bazel_gate.subprocess, 'run', run)
    problems = bazel_gate.Workspace().inputs_check()
    assert [row.splitlines()[-1] for row in capsys.readouterr().out.split('$ ') if row] == [
        f'{name} diagnostic' for name in names]
    assert [row.split(' exited 1: ')[1] for row in problems] == [f'{name} diagnostic' for name in names]


def pipeline_workspace(mode='pr', impacted=('//tests:test_wire',)):
    workspace = Mock(spec=bazel_gate.Workspace)
    changed = '.bazelrc' if mode == 'fallback' else 'src/fixture/wire.py'
    workspace.changes.return_value = {changed}, set()
    workspace.used_sources.return_value = USED
    workspace.bazel_diff.return_value = set(impacted)
    workspace.tests.return_value = TESTS
    workspace.retry_targets.return_value = set()
    workspace.inputs_check.return_value = []
    workspace.graph_impact.return_value = None
    workspace.build.return_value = True
    return workspace


@pytest.mark.parametrize('mode,failure', [
    ('pr', None), ('pr', 'inputs'), ('pr', 'graph check'), ('pr', 'work'),
    ('main', None), ('fallback', None)])
def test_gate_joins_concurrent_work_at_head(mode, failure):
    workspace = pipeline_workspace(mode)
    stages = {'inputs', 'work'} if mode == 'main' else {'inputs', 'graph check', 'work'}
    ready = threading.Barrier(len(stages))
    finished = set()
    error = bazel_gate.GateError('controlled failure')

    def stage(name, result):
        def run(*args):
            assert workspace.checkout.call_args.args == ('head',)
            ready.wait(timeout=8)
            finished.add(name)
            if name == failure:
                raise error
            return result
        return run

    workspace.inputs_check.side_effect = stage('inputs', [])
    workspace.graph_impact.side_effect = stage('graph check', {'exit': 0})
    workspace.test.side_effect = stage('work', ({'//tests:test_wire': 'PASSED'}, []))
    workspace.full_plan.side_effect = stage('work', {'plan_digest': 'd' * 64, 'architectures': {
        arch: [{'rules': sorted(TESTS), 'tests': sorted(TESTS)}] for arch in bazel_gate.CONFIGS}})
    gate = bazel_gate.gate_main if mode == 'main' else bazel_gate.gate_pr
    if failure:
        with pytest.raises(bazel_gate.GateError) as caught:
            gate(workspace, 'base', 'head', {})
        assert caught.value is error
    else:
        assert gate(workspace, 'base', 'head', {})['inputs'] == []
    assert finished == stages


@pytest.mark.parametrize('selected,build_exit', [(True, 0), (True, 1), (False, 0), (False, 1)])
def test_gate_builds_each_impacted_rule_in_one_bazel_command(monkeypatch, tmp_path, selected, build_exit):
    rule, test = '//src:library', '//tests:test_wire'
    workspace = pipeline_workspace(impacted=[rule, test] if selected else [rule])
    runner = bazel_gate.Workspace(tmp_path)
    calls = []

    def run(*args, **kwargs):
        flags = dict(arg.split('=', 1) for arg in args if '=' in arg)
        calls.append((args[1], Path(flags['--target_pattern_file']).read_text().splitlines(), args))
        if args[1] == 'test':
            Path(flags['--build_event_json_file']).write_text(json.dumps({
                'id': {'testSummary': {'label': test}}, 'testSummary': {'overallStatus': 'PASSED'}}))
        return build_exit

    monkeypatch.setattr(bazel_gate.tempfile, 'gettempdir', lambda: str(tmp_path))
    runner.run = run

    def test_command(*args, **kwargs):
        result = runner.test(*args, **kwargs)
        workspace.last_test_exit = runner.last_test_exit
        return result

    workspace.test.side_effect = test_command
    workspace.build.side_effect = runner.build
    result = bazel_gate.gate_pr(workspace, 'base', 'head', {})
    assert len(calls) == 1, 'expected one Bazel invocation'
    verb, patterns, args = calls[0]
    assert (verb, patterns) == (('test', [rule, test]) if selected else ('build', [rule]))
    if build_exit:
        assert rule in ' '.join(result['inputs']), 'missing impacted build label'
    assert ('--test_tag_filters=-manual' in args) is selected
    assert ('--build_tests_only=false' in args) is selected
    assert result['failed'] == []
    assert result['verdict'] == ('fail' if build_exit else 'pass' if selected else 'skipped')
    assert bazel_gate.passed(dict(result, mode='pr')) is (build_exit == 0)


@pytest.mark.parametrize('http_status', [408, 429, 503])
def test_verified_download_retries_only_transient_failures(monkeypatch, http_status):
    data = b'complete download'
    expected = hashlib.sha256(data).hexdigest()
    http_error = urllib.error.HTTPError('https://fixture.invalid', http_status, '', {}, None)
    open_url = Mock(side_effect=[http_error, TimeoutError(), urllib.error.URLError('offline'), io.BytesIO(data)])
    monkeypatch.setattr(bazel_gate.urllib.request, 'urlopen', open_url)
    waits = []
    assert bazel_gate._download_verified('url', expected, sleep=waits.append) == data
    assert waits == [1, 2, 4]
    open_url.side_effect = [io.BytesIO(data + b'changed')]
    with pytest.raises(bazel_gate.GateError, match='SHA256'):
        bazel_gate._download_verified('url', expected, sleep=waits.append)
    assert waits == [1, 2, 4]
    open_url.side_effect = urllib.error.HTTPError('url', 618, '', {}, None)
    with pytest.raises(OSError):
        bazel_gate._download_verified('url', expected, sleep=waits.append)
    assert open_url.call_count == 6 and waits == [1, 2, 4]
    open_url.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        bazel_gate._download_verified('url', expected, sleep=waits.append)
    assert open_url.call_count == 10 and waits == [1, 2, 4]*2


def test_cached_scanner_checks_the_extracted_tree_before_each_exec(monkeypatch, scanner_python_archive, tmp_path):
    _, executable, requests, *_ = scanner_python_archive
    monkeypatch.setattr(bazel_gate.sys, 'version_info', (3, 12))
    processes = []
    monkeypatch.setattr(bazel_gate.os, 'execv', lambda path, argv: processes.append(Path(path)))
    bazel_gate.require_scan_python()
    python = processes[-1]
    inode = python.stat().st_ino
    bazel_gate.require_scan_python()
    assert processes == [python, python] and python.stat().st_ino == inode and len(requests) == 1
    # An extra import changes the tree even if every archive member still matches.
    injected = python.parent / 'unexpected.py'
    injected.write_text('unexpected')
    bazel_gate.require_scan_python()
    assert not injected.exists()
    python.write_bytes(b'x' * len(executable))
    bazel_gate.require_scan_python()
    assert processes[-1].read_bytes() == executable
    outside = tmp_path / 'outside'
    outside.write_bytes(b'outside')
    python.unlink()
    python.symlink_to(outside)
    bazel_gate.require_scan_python()
    assert not processes[-1].is_symlink() and outside.read_bytes() == b'outside'
    marker, = tmp_path.rglob('.verified')
    marker.unlink()
    bazel_gate.require_scan_python()
    assert marker.read_text() == hashlib.sha256(scanner_python_archive[0]).hexdigest()
    private = marker.parent.parent
    private.chmod(0o755)
    with pytest.raises(bazel_gate.GateError):
        bazel_gate.require_scan_python()
    private.chmod(0o700)
    original = private.rename(tmp_path / 'moved')
    private.symlink_to(original)
    with pytest.raises(bazel_gate.GateError):
        bazel_gate.require_scan_python()
    assert len(processes) == 6


@pytest.mark.parametrize('interval,expected', [(None, [3, 15, 3, 3, 3, 5, 5]), (0.25, [0.25]*7)])
def test_invocation_poll_schedule_counts_transient_errors(interval, expected):
    client = Mock()
    done = invocation_reply('id', remote_gate.DONE)
    client.call.side_effect = [{}, remote_gate.RemoteError('transient'), *[{}]*5, done]
    waits = []
    kwargs = {} if interval is None else {'interval': interval}
    assert remote_gate.await_invocation(client, 'id', 200, clock=lambda: sum(waits), sleep=waits.append,
                                        **kwargs) == done['invocation'][0]
    assert waits == expected


@pytest.mark.parametrize('recovers', [False, True])
def test_poll_tolerates_45_seconds_of_consecutive_api_errors(recovers):
    elapsed = []
    client = Mock()
    outage = remote_gate.RemoteError('HTTP 503')
    done = invocation_reply('id', remote_gate.DONE)

    def poll(*args, **kwargs):
        if recovers and sum(elapsed) >= 45:
            return done
        raise outage

    client.call.side_effect = poll
    options = dict(clock=lambda: sum(elapsed), sleep=elapsed.append)
    if recovers:
        assert remote_gate.await_invocation(client, 'id', 120, **options) == done['invocation'][0]
    else:
        with pytest.raises(remote_gate.RemoteError) as caught:
            remote_gate.await_invocation(client, 'id', 120, **options)
        assert caught.value is outage
    assert sum(elapsed) == 45
    elapsed.clear()
    with pytest.raises(remote_gate.RemoteError):
        remote_gate.await_invocation(client, 'id', 8, **options)
    assert sum(elapsed) == 8
    elapsed.clear()
    with pytest.raises(remote_gate.RemoteError):
        remote_gate.await_invocation(client, 'id', 120, interval=2, retries=1, **options)
    assert elapsed == [2]


def invocation_reply(target, status, **fields):
    return {'invocation': [{'id': {'invocationId': target}, 'invocationStatus': status, **fields}]}


def execution_reply(code=0, exit_code=0, **fields):
    row = {'executionId': 'execution', 'actionMnemonic': 'RemoteBazelRun', 'stage': 'COMPLETED',
           'status': {'code': code}, 'exitCode': exit_code}
    return {'execution': [dict(row, **fields)]}


class PollClock:
    now = 0

    def __call__(self):
        return self.now

    def sleep(self, delay):
        assert delay > 0
        self.now += delay


def test_disconnected_runner_recovers_at_six_seconds():
    clock = PollClock()
    observed = []
    done = invocation_reply('run', remote_gate.DONE, success=True)

    def call(method, body, *, timeout=120):
        observed.append((method, clock()))
        if method == 'GetExecution':
            assert body == {'execution_lookup': {'invocation_id': 'run'}}
            assert 0 < timeout <= 2
            return execution_reply(stage='EXECUTING')
        assert method == 'GetInvocation' and body['selector'] == {'invocation_id': 'run'}
        if clock() == 6:
            return invocation_reply('run', 'PARTIAL_INVOCATION_STATUS')
        if clock() > 10:
            return done
        return invocation_reply('run', remote_gate.LOST, updatedAtUsec=str(clock() + 1))

    client = Mock()
    client.call.side_effect = call
    assert remote_gate.await_invocation(client, 'run', 30, interval=5, clock=clock, sleep=clock.sleep) == done['invocation'][0]
    assert observed == [('GetInvocation', 0), ('GetExecution', 0), ('GetInvocation', 2), ('GetExecution', 2),
                        ('GetInvocation', 4), ('GetExecution', 4), ('GetInvocation', 6), ('GetInvocation', 11)]


@pytest.mark.parametrize('partial_at,second_at,interval,failed_at', [(4, 11, 7, 11), (2, 5, 3, 10)])
def test_second_disconnect_continues_the_first_reconciliation_window(partial_at, second_at, interval, failed_at):
    clock = PollClock()
    observed = []

    def call(method, body, *, timeout=120):
        observed.append((method, clock()))
        if method == 'GetExecution':
            return execution_reply(stage='EXECUTING')
        if clock() == partial_at:
            return invocation_reply('run', 'PARTIAL_INVOCATION_STATUS')
        return invocation_reply('run', remote_gate.LOST)

    client = Mock()
    client.call.side_effect = call
    with pytest.raises(remote_gate.RemoteError, match='remote run run disconnected$'):
        remote_gate.await_invocation(client, 'run', 60, interval=interval, clock=clock, sleep=clock.sleep)
    assert clock() == failed_at
    assert ('GetInvocation', second_at) in observed
    assert [at for method, at in observed if method == 'GetExecution' and at >= second_at] == (
        [] if second_at > 10 else [second_at, second_at + 2, second_at + 4])


@pytest.mark.parametrize('code,exit_code,reason', [(1, 0, 'invocation cancelled'), (14, 0, 'RPC status 14'),
                                                   (0, 7, 'exit code 7')])
def test_disconnected_runner_fails_immediately_on_terminal_execution(code, exit_code, reason):
    clock = PollClock()
    client = Mock()
    client.call.side_effect = [invocation_reply('run', remote_gate.LOST), execution_reply(code, exit_code)]
    with pytest.raises(remote_gate.RemoteError, match=reason):
        remote_gate.await_invocation(client, 'run', 30, clock=clock, sleep=clock.sleep)
    assert clock() == 0
    assert [call.args[0] for call in client.call.call_args_list] == ['GetInvocation', 'GetExecution']


def test_disconnected_runner_checks_exit_code_when_execution_has_no_status():
    reply = execution_reply(0, 7)
    del reply['execution'][0]['status']
    client = Mock()
    client.call.side_effect = [invocation_reply('run', remote_gate.LOST), reply]
    clock = PollClock()
    with pytest.raises(remote_gate.RemoteError, match='exit code 7'):
        remote_gate.await_invocation(client, 'run', 30, clock=clock, sleep=clock.sleep)


@pytest.mark.parametrize('deadline,evidence', [
    (60, 'empty'), (5, 'empty'), (60, 'transient'), (60, 'success'), (60, 'ambiguous'),
    (60, 'wrong runner'), (60, 'wrong ID'), (60, 'wrong command'), (60, 'invalid status'),
])
def test_disconnected_runner_spends_only_its_reconciliation_budget(deadline, evidence):
    clock = PollClock()
    expires = min(10, deadline)
    observed = []

    def call(method, body, *, timeout=120):
        if observed:
            assert 0 < timeout <= expires - clock()
        observed.append((method, clock()))
        if method == 'GetInvocation':
            if evidence == 'transient' and clock():
                raise remote_gate.RemoteError('HTTP 503')
            if evidence == 'wrong runner' and clock():
                return invocation_reply('other', remote_gate.DONE, success=True)
            return invocation_reply('run', remote_gate.LOST, updatedAtUsec=str(clock() + 1))
        assert method == 'GetExecution' and body == {'execution_lookup': {'invocation_id': 'run'}}
        if evidence == 'transient':
            raise remote_gate.RemoteError('HTTP 503')
        rows = execution_reply(1)['execution']
        return {'empty': {}, 'success': execution_reply(), 'wrong runner': {},
                'ambiguous': {'execution': rows * 2}, 'wrong ID': execution_reply(1, invocationId='other'),
                'wrong command': execution_reply(1, actionMnemonic='TestRunner'),
                'invalid status': execution_reply(status={'code': True})}[evidence]

    client = Mock()
    client.call.side_effect = call
    with pytest.raises(remote_gate.RemoteError, match='remote run run disconnected'):
        remote_gate.await_invocation(client, 'run', deadline, clock=clock, sleep=clock.sleep)
    assert clock() == expires
    assert observed == [(method, second) for second in range(0, expires, 2)
                        for method in ('GetInvocation', 'GetExecution')]


@pytest.mark.parametrize('late_method', ['GetInvocation', 'GetExecution'])
def test_disconnected_runner_rejects_reply_after_reconciliation_deadline(late_method):
    clock = PollClock()

    def call(method, body, *, timeout=120):
        if clock() == 8 and method == late_method:
            assert timeout == 2
            clock.sleep(2.1)
            return (invocation_reply('run', remote_gate.DONE, success=True) if method == 'GetInvocation'
                    else execution_reply(1))
        return invocation_reply('run', remote_gate.LOST) if method == 'GetInvocation' else {}

    client = Mock()
    client.call.side_effect = call
    with pytest.raises(remote_gate.RemoteError, match='remote run run disconnected$'):
        remote_gate.await_invocation(client, 'run', 60, clock=clock, sleep=clock.sleep)
    assert clock() == pytest.approx(10.1)


@pytest.mark.parametrize('defect', [None, 'failed Bazel child', 'missing CAS artifact', 'wrong source'])
def test_selected_shard_reconciliation_preserves_verdict_and_does_not_wait_for_sibling(
        tmp_path, monkeypatch, selected_receipts, defect):
    plan, parts = selected_receipts
    args = SelectedArgs()
    args.output_dir = tmp_path
    clock = PollClock()
    waiting, recovered = threading.Event(), threading.Event()
    admitted = []
    await_invocation = remote_gate.await_invocation

    def wait(client, target, deadline, **options):
        if target == '1':
            options.update(clock=clock, sleep=clock.sleep)
            deadline = 30
        try:
            return await_invocation(client, target, deadline, **options)
        finally:
            if target == '1':
                recovered.set()

    monkeypatch.setattr(remote_gate, 'await_invocation', wait)
    if defect == 'failed Bazel child':
        parts[1].update(verdict='fail', bazel_exit=3, failed=['//tests:b'])
    if defect == 'wrong source':
        parts[1]['head'] = 'c' * 40

    class Client:
        def call(self, method, body, **options):
            if method == 'Run':
                command = body['steps'][0]['run'].split()
                target = command[command.index('--selected-shard') + 1] if '--selected-shard' in command else 'plan'
                admitted.append(target)
                return {'invocationId': target}
            if method == 'GetFile':
                target = body['uri']
                return json.dumps(plan if target == 'plan' else parts[int(target)]).encode()
            if method == 'CancelExecutions':
                return {}
            if method == 'GetExecution':
                assert body == {'execution_lookup': {'invocation_id': '1'}}
                return execution_reply()
            assert method == 'GetInvocation'
            target = body['selector']['invocation_id']
            if target == '0':
                waiting.set()
                assert recovered.wait(15), 'the sibling blocked recovery'
            if target == '1' and not body.get('include_child_invocations'):
                assert waiting.wait(15), 'the sibling never entered its status RPC'
                if clock() < 6:
                    return invocation_reply(target, remote_gate.LOST)
            artifacts = [] if target == '1' and defect == 'missing CAS artifact' else [
                {'name': remote_gate.RESULT, 'uri': target}]
            return invocation_reply(target, remote_gate.DONE, success=True, artifacts=artifacts)

    message = {'missing CAS artifact': 'left no gate-result', 'wrong source': 'wrong schema or head'}.get(defect)
    if message:
        with pytest.raises(remote_gate.RemoteError, match=message):
            remote_gate.execute(Client(), args)
    else:
        result = remote_gate.execute(Client(), args)
        assert remote_gate.outputs(result)['tests'] == ('success' if defect is None else 'failure')
        assert result['failed'] == (['//tests:b'] if defect else [])
    assert clock() == 6
    assert sorted(admitted) == ['0', '1', 'plan']


def test_cancel_uses_the_buildbuddy_rpc_service(monkeypatch):
    urls = []

    def open_request(request, timeout):
        urls.append(request.full_url)
        return io.BytesIO(b'{}')

    monkeypatch.setattr(remote_gate.urllib.request, 'urlopen', open_request)
    client = remote_gate.BuildBuddy('fixture', api='https://example.invalid/api/v1/')
    for method in ('GetInvocation', 'GetExecution', 'CancelExecutions'):
        client.call(method, {})
    assert urls == ['https://example.invalid/api/v1/GetInvocation',
                    'https://example.invalid/rpc/BuildBuddyService/GetExecution',
                    'https://example.invalid/rpc/BuildBuddyService/CancelExecutions']


def test_buildbuddy_reports_transport_errors_without_credentials(monkeypatch):
    key = 'test-api-key'
    error = urllib.error.HTTPError('', 429, f'quota for https://user:password@example.invalid/{key}', {}, None)
    monkeypatch.setattr(remote_gate.urllib.request, 'urlopen', Mock(side_effect=error))
    with pytest.raises(remote_gate.RemoteError, match='HTTP Error 429: quota') as caught:
        remote_gate.BuildBuddy(key).call('Run', {})
    assert 'password' not in str(caught.value) and key not in str(caught.value)


def test_cancel_visits_live_children_before_parents_and_continues_after_errors(capsys):
    done = {'invocationStatus': remote_gate.DONE}
    child = {'invocationId': 'live', 'invocationStatus': 'PARTIAL_INVOCATION_STATUS'}
    records = {'finished': dict(done, childInvocations=[{'invocationId': 'ended'}]),
               'parent': {'childInvocations': [child, child, dict(done, invocationId='ended')]},
               'orphaned': dict(done, childInvocations=[None, {'invocationId': 'orphan'}]), 'ended': done}
    calls = []

    class Client:
        def call(self, method, body, **options):
            if method == 'GetInvocation':
                parent = body['selector']['invocation_id']
                if parent in ('ended', 'orphan'):
                    assert body == {'selector': {'invocation_id': parent}}
                else:
                    assert body == {'selector': {'invocation_id': parent}, 'include_child_invocations': True}
                calls.append(('lookup', parent))
                if parent in records:
                    return {'invocation': [records[parent]]}
            else:
                assert method == 'CancelExecutions'
                target = body['invocation_id']
                calls.append(('cancel', target))
                if target != 'live':
                    return {}
            raise remote_gate.RemoteError('https://private:credential@fixture.invalid')

    remote_gate.cancel_runs(Client(), ['finished', 'parent', 'parent', 'orphaned', 'unavailable'])
    assert calls == [('lookup', 'finished'), ('lookup', 'ended'), ('lookup', 'parent'), ('cancel', 'live'), ('cancel', 'parent'),
                     ('lookup', 'orphaned'), ('lookup', 'orphan'), ('cancel', 'orphan'), ('lookup', 'unavailable'),
                     ('cancel', 'unavailable')]
    out, err = capsys.readouterr()
    assert 'credential' not in out + err and 'live' in out + err


def test_cancel_command_reads_only_recorded_ids(tmp_path, monkeypatch):
    record = tmp_path / 'record'
    args = ['cancel', '--record', str(record)]
    client = Mock()
    client.call.return_value = {}
    constructor = Mock(return_value=client)
    monkeypatch.setattr(remote_gate, 'BuildBuddy', constructor)
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'fixture')
    assert remote_gate.main(args) == 0
    record.write_text('  \n')
    assert remote_gate.main(args) == 0
    record.write_text('one\ntwo\none\n')
    monkeypatch.delenv('BUILDBUDDY_API_KEY')
    assert remote_gate.main(args) == 0
    constructor.assert_not_called()
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'fixture')
    assert remote_gate.main(args) == 0
    assert [call.args[1] for call in client.call.call_args_list if call.args[0] == 'CancelExecutions'] == [
        {'invocation_id': 'one'}, {'invocation_id': 'two'}]


@pytest.mark.parametrize('failure', ['poll error', 'red verdict'])
def test_parallel_gate_records_admissions_and_stops_pending_shards(tmp_path, monkeypatch, selected_receipts, failure):
    plan, shards = selected_receipts
    args = SelectedArgs()
    args.output_dir = tmp_path
    record = tmp_path / 'record'
    monkeypatch.setenv('REMOTE_SHARDS', str(record))
    pending = threading.Event()
    cancelled = []

    class Client:
        def call(self, method, body, **options):
            if method == 'Run':
                assert body['wait_until'] == 'QUEUED'
                command = body['steps'][0]['run'].split()
                return {'invocationId': command[command.index('--selected-shard') + 1]
                        if '--selected-shard' in command else 'plan'}
            if method == 'CancelExecutions':
                cancelled.append(body['invocation_id'])
                return {}
            if method == 'GetFile':
                return json.dumps(plan if body['uri'] == 'plan' else shards[1]).encode()
            if method == 'GetExecution':
                assert body == {'execution_lookup': {'invocation_id': '1'}}
                return execution_reply(1)
            assert method == 'GetInvocation'
            target = body['selector']['invocation_id']
            if body.get('include_child_invocations'):
                return {'invocation': [{'childInvocations': [{'invocationId': target + '-child',
                                                              'invocationStatus': 'PARTIAL_INVOCATION_STATUS'}]}]}
            assert record.exists(), 'BuildBuddy admission was not recorded before polling'
            assert target in record.read_text().splitlines()
            if target == '0':
                pending.set()
                if target not in cancelled:
                    return invocation_reply(target, 'PARTIAL_INVOCATION_STATUS')
                raise AssertionError('controller kept polling a cancelled shard')
            if target == '1':
                assert pending.wait(15)
                if failure == 'poll error':
                    return invocation_reply(target, remote_gate.LOST)
                shards[1].update(verdict='fail', failed=['//tests:b'], bazel_exit=3)
            return invocation_reply(target, remote_gate.DONE, success=target == 'plan',
                                    artifacts=[{'name': remote_gate.RESULT, 'uri': target}])

    if failure == 'poll error':
        with pytest.raises(remote_gate.RemoteError, match='remote run 1 disconnected'):
            remote_gate.execute(Client(), args)
        assert cancelled.index('1-child') < cancelled.index('1')
    else:
        monkeypatch.setattr(remote_gate, 'BuildBuddy', lambda key: Client())
        assert remote_gate.main(['pr', '--base', args.base, '--head', args.head, '--branch', args.branch,
                                 '--output-dir', str(tmp_path)]) == 1
        result = json.loads((tmp_path / remote_gate.RESULT).read_text())
        assert result['error'] is None
        assert result['verdict'] == 'fail' and remote_gate.outputs(result)['tests'] == 'failure'
        assert result['failed'] == ['//tests:b'] and result['inputs'] == []
        summary = remote_gate.explain(result, [])
        assert 'FAILED: //tests:b' in summary and 'Detection failed' not in summary
        assert [run['id'] for run in result['invocations']] == ['plan', '0', '1']
    assert cancelled.index('0-child') < cancelled.index('0')
    assert sorted(record.read_text().splitlines()) == ['0', '1', 'plan']
    assert 'plan' not in cancelled


def test_failure_owns_a_shard_acknowledged_during_cleanup(tmp_path, monkeypatch, selected_receipts):
    plan, _ = selected_receipts
    args = SelectedArgs()
    args.output_dir = tmp_path
    record = tmp_path / 'record'
    monkeypatch.setenv('REMOTE_SHARDS', str(record))
    submitting, cleaning = threading.Event(), threading.Event()
    cancelled = []

    class Client:
        def call(self, method, body, **options):
            if method == 'Run':
                command = body['steps'][0]['run'].split()
                target = command[command.index('--selected-shard') + 1] if '--selected-shard' in command else 'plan'
                if target == '0':
                    submitting.set()
                    assert cleaning.wait(15), 'cleanup waited for an in-flight admission'
                return {'invocationId': target}
            if method == 'GetFile':
                return json.dumps(plan)
            if method == 'CancelExecutions':
                cancelled.append(body['invocation_id'])
                if body['invocation_id'] == '1':
                    cleaning.set()
                return {}
            if method == 'GetExecution':
                assert body == {'execution_lookup': {'invocation_id': '1'}}
                return execution_reply(1)
            target = body['selector']['invocation_id']
            if body.get('include_child_invocations'):
                return {'invocation': [{}]}
            if target == 'plan':
                return invocation_reply(target, remote_gate.DONE, success=True,
                                        artifacts=[{'name': remote_gate.RESULT, 'uri': 'plan'}])
            assert target == '1' and submitting.wait(15)
            return invocation_reply(target, remote_gate.LOST)

    with pytest.raises(remote_gate.RemoteError, match='remote run 1 disconnected'):
        remote_gate.execute(Client(), args)
    assert cancelled == ['1', '0']
    assert sorted(record.read_text().splitlines()) == ['0', '1', 'plan']


def test_runner_refuses_lost_tests_but_accepts_module_skip(tl3b_run):
    path, receipt, run = tl3b_run
    assert run('import pytest\npytest.skip("needs MLX", allow_module_level=True)') == 0
    assert run('def check_lost(): pass') != 0
    assert run('def test_one(): pass', '--deselect=' + path + '::test_one') == 0
    assert json.loads((receipt.parent / 'inventory.json').read_text())['discovered'] == 1


def test_retry_file_is_selected_even_when_only_another_target_changed(tmp_path):
    ws = SelectedWorkspace(tmp_path, 1)
    ws.retry_files = ['@@//tests:t01.py']
    result = bazel_gate.gate_pr(ws, SelectedArgs.base, SelectedArgs.head, {})
    assert result['selected'] == ws.population[:2]
    ws.retry_files = ['//tests:missing.py']
    with pytest.raises(bazel_gate.GateError, match='missing'):
        bazel_gate.gate_pr(ws, SelectedArgs.base, SelectedArgs.head, {})
