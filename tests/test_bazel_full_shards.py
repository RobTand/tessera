"""Full fallback and post-merge populations cross separate bounded Run requests."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import threading

import pytest


ROOT = Path(__file__).resolve().parents[1]
# Rob, 2026-11-06: six balanced shards were sized for the former 30-minute checks_timeout.
# Wall time needs a real gate measurement. The count is the decision.
SHARDS = 6


MODULES = {
    'full_shard_plan': ROOT / 'tools/ci/full_shard_plan.py',
    'bazel_parity': ROOT / 'tools/ci/bazel_parity.py',
    'remote_gate': ROOT / 'tools/ci/remote_gate.py',
    'bazel_gate': ROOT / 'tools/ci/bazel_gate.py',
}


def load(name):
    spec = importlib.util.spec_from_file_location(name, MODULES[name])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


XML = '''<query>
<rule name="//tests:a" class="py_test"/>
<rule name="//tests:b" class="py_test"/>
<rule name="//tests:c" class="py_test"/>
<rule name="//tests:runner" class="py_test"><list name="tags"><string value="runner"/></list></rule>
<rule name="//tests:manual" class="py_test"><list name="tags"><string value="manual"/></list></rule>
<rule name="//tests:gpu" class="py_test"><list name="tags"><string value="gpu"/></list></rule>
<rule name="//tools:binary" class="py_binary"/>
<rule name="//src:library" class="py_library"/>
</query>'''


@pytest.fixture(autouse=True)
def duration_inventory(tmp_path):
    path = tmp_path / 'repo' / 'tools/ci/full_target_durations.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'seconds': {}}))
    return path


def test_runtime_plan_partitions_every_eligible_rule_and_test(tmp_path):
    shards = load('full_shard_plan')
    root = tmp_path / 'repo'
    plan = shards.planned(root, XML)
    assert plan['schema'] == 'tessera.full-shards.v2'
    encoded = json.dumps(plan['architectures'], sort_keys=True, separators=(',', ':')).encode()
    assert plan['plan_digest'] == hashlib.sha256(encoded).hexdigest()
    lines = XML.splitlines()
    reordered = '\n'.join([lines[0], *reversed(lines[1:-1]), lines[-1]])
    assert shards.planned(root, reordered) == plan
    for arch in ['amd64', 'arm64']:
        parts = plan['architectures'][arch]
        assert [part['index'] for part in parts] == list(range(SHARDS))
        rules = [set(part['rules']) for part in parts]
        tests = [set(part['tests']) for part in parts]
        expected_tests = {'//tests:a', '//tests:b', '//tests:c'}
        if arch == 'amd64':
            expected_tests.add('//tests:runner')
        assert sum(map(len, rules)) == len(set.union(*rules))
        assert set.union(*rules) == expected_tests | {'//tools:binary', '//src:library'}
        assert sum(map(len, tests)) == len(set.union(*tests))
        assert set.union(*tests) == expected_tests
        for part in parts:
            selected = shards.select_shard(root, XML, arch, part['index'], tmp_path)
            path = tmp_path / f"full-{arch}-{part['index']}.targets"
            data = ''.join(label + '\n' for label in sorted(part['rules'])).encode()
            assert path.read_bytes() == data
            assert part['sha256'] == hashlib.sha256(data).hexdigest()
            assert selected == {**part, 'path': str(path), 'plan_digest': plan['plan_digest']}


def test_six_shards_balance_measured_target_runtimes(tmp_path, duration_inventory):
    shards = load('full_shard_plan')
    names = 'abcdef'
    durations = {**{f'//tests:{name}': 100 - 10 * index for index, name in enumerate(names)},
                 **{f'//tests:{name}.bytes': 10 + 10 * index for index, name in enumerate(names)}}
    duration_inventory.write_text(json.dumps({'seconds': durations}))
    labels = [f'//tests:{name}{suffix}' for name in names for suffix in ['', '.bytes']]
    xml = '<query>' + ''.join(f'<rule name="{label}" class="py_test"/>' for label in labels) + '</query>'
    parts = shards.planned(tmp_path / 'repo', xml)['architectures']['amd64']
    assert [part['estimated_seconds'] for part in parts] == [110] * SHARDS
    assert all(len(part['tests']) == 2 for part in parts)
    assert set.union(*(set(part['tests']) for part in parts)) == set(labels)


def test_six_shards_balance_counts_when_no_timings_exist(tmp_path):
    shards = load('full_shard_plan')
    labels = [f'//tests:test_{index}' for index in range(12)]
    xml = '<query>' + ''.join(f'<rule name="{label}" class="py_test"/>' for label in labels) + '</query>'
    parts = shards.planned(tmp_path / 'repo', xml)['architectures']['amd64']
    assert [len(part['tests']) for part in parts] == [2] * SHARDS


def test_new_targets_use_the_measured_inventory_p90(tmp_path, duration_inventory):
    shards = load('full_shard_plan')
    duration_inventory.write_text(json.dumps({'seconds': {'//tests:a': 10, '//tests:b': 20}}))
    labels = ['//tests:a', '//tests:b', '//tests:new_a', '//tests:new_b']
    xml = '<query>' + ''.join(f'<rule name="{label}" class="py_test"/>' for label in labels) + '</query>'
    parts = shards.planned(tmp_path / 'repo', xml)['architectures']['amd64']
    assert [part['estimated_seconds'] for part in parts] == [20, 20, 20, 10, 0, 0]
    assert sorted(label for part in parts for label in part['tests']) == labels


@pytest.mark.parametrize('arch', ['amd64', 'arm64'])
def test_real_target_population_balances_measured_bazel_runtime(arch):
    import re
    shards = load('full_shard_plan')
    parity = load('bazel_parity')
    targets = parity.parse_targets((ROOT / 'tests/BUILD.bazel').read_text())
    nonhermetic = parity.table(ROOT, 'tools/bazel/nonhermetic.bzl')
    rules_xml = []
    for row in targets:
        label = '//tests:' + row['name']
        tags = list(row['tags'])
        entry = nonhermetic.get(label.removesuffix('.bytes'), '')
        match = re.search(r'tags\s*=\s*\[(.*?)\]', entry, re.S)
        if match:
            tags.extend(re.findall(r'"([^"]+)"', match.group(1)))
        tag_xml = ('' if not tags else '<list name="tags">'
                   + ''.join(f'<string value="{tag}"/>' for tag in sorted(set(tags))) + '</list>')
        rules_xml.append(f'<rule name="{label}" class="py_test">{tag_xml}</rule>')
    plan = shards.planned(ROOT, '<query>' + ''.join(rules_xml) + '</query>')
    amd64_tests = [label for part in plan['architectures']['amd64'] for label in part['tests']]
    arm64_tests = [label for part in plan['architectures']['arm64'] for label in part['tests']]
    # Positive control: nonhermetic tags exclude GPU targets on both arches and runner targets on arm64.
    assert 0 < len(arm64_tests) < len(amd64_tests) < len(targets)
    parts = plan['architectures'][arch]
    tests = sorted(label for part in parts for label in part['tests'])
    timings = json.loads((ROOT / 'tools/ci/full_target_durations.json').read_text())['seconds']
    assert len(parts) == SHARDS
    # New targets use the documented nearest-rank p90 until measured. Keep
    # estimates separate from measured inventory values, which must not be invented.
    measured = sorted(timings.values())
    unknown = (measured[(9 * len(measured) + 9) // 10 - 1] or 1) if measured else 1
    costs = {label: timings.get(label, unknown) for label in tests}
    loads = [sum(costs[label] for label in part['tests']) for part in parts]
    # With this real population, even the final six shortest targets suffice
    # to fill the remaining difference between longest-first shard loads.
    assert max(loads) - min(loads) <= sum(sorted(costs.values())[:SHARDS])
    assert [part['estimated_seconds'] for part in parts] == pytest.approx(loads)


def test_digest_changes_with_timing_or_population(tmp_path, duration_inventory):
    shards = load('full_shard_plan')
    root = tmp_path / 'repo'
    digest = shards.planned(root, XML)['plan_digest']
    assert shards.planned(root, XML.replace('//tools:binary', '//tools:other'))['plan_digest'] != digest
    duration_inventory.write_text(json.dumps({'seconds': {'//tests:a': 100}}))
    assert shards.planned(root, XML)['plan_digest'] != digest


@pytest.mark.parametrize('bad', [None, '{', '{}', '{"seconds": []}', '{"seconds": {"//tests:a": -1}}'])
def test_missing_or_corrupt_durations_fail_closed(tmp_path, duration_inventory, bad):
    shards = load('full_shard_plan')
    if bad is None:
        duration_inventory.unlink()
    else:
        duration_inventory.write_text(bad)
    with pytest.raises(ValueError, match='duration'):
        shards.planned(tmp_path / 'repo', XML)


@pytest.mark.parametrize('xml', ['<', '<query/>', XML.replace('//tests:b', '//tests:a'),
                                 XML.replace('name="//tests:b"', ''), XML.replace('query>', 'other>')])
def test_invalid_query_fails_closed(tmp_path, xml):
    with pytest.raises(ValueError, match='query'):
        load('full_shard_plan').planned(tmp_path / 'repo', xml)


@pytest.mark.parametrize('arch,index', [('cloud', 0), ('amd64', -1), ('arm64', SHARDS), ('amd64', False)])
def test_invalid_shard_coordinates_fail_closed(tmp_path, arch, index):
    with pytest.raises(ValueError, match='coordinates'):
        load('full_shard_plan').select_shard(tmp_path / 'repo', XML, arch, index, tmp_path)


def test_run_requests_use_short_shard_coordinates_and_stay_under_an_hour():
    remote = load('remote_gate')
    class Args:
        mode, base, head, checkout, branch = 'main', 'a' * 40, 'b' * 40, '', 'master'
        repo, cpu, memory, timeout = remote.REPOSITORY, 4, '8GB', 120
    initial = remote.run_request(Args)
    assert '--plan-full' in initial['steps'][0]['run']
    for arch in ['amd64', 'arm64']:
        for index in range(SHARDS):
            request = remote.run_request(Args, full_shard=(arch, index))
            assert f'--full-shard {arch}:{index}' in request['steps'][0]['run']
            assert int(request['timeout'].removesuffix('m')) < 60
            assert '//tests:' not in json.dumps(request)
            assert request['platform_properties'] == initial['platform_properties']


def results(mode='pr'):
    tests = [f'//tests:{name}' for name in 'abcdef'[:SHARDS]]
    arches = ['amd64'] if mode == 'pr' else ['amd64', 'arm64']
    plan = {'head': 'b' * 40, 'mode': mode, 'selection': 'fallback', 'selected': tests,
            'scopes': [], 'all_scopes': True, 'inputs': [], 'graph_impact': None,
            'full_plan_digest': 'd' * 64,
            'full_populations': {arch: {'tests': tests, 'rules': tests} for arch in arches}}
    parts = []
    for arch in arches:
        for index, label in enumerate(tests):
            parts.append({'head': plan['head'], 'mode': mode,
                          'full_shard': {'architecture': arch, 'index': index, 'plan_digest': plan['full_plan_digest']},
                          'selected': [label], 'full_rules': [label], 'failed': [],
                          'verdict': 'pass', 'bazel_exit': 0, 'budget_warnings': [], 'inputs': []})
    return plan, parts


@pytest.mark.parametrize('mode', ['pr', 'main'])
def test_merge_retains_scope_and_budget_warnings_without_a_rerun(mode):
    remote = load('remote_gate')
    plan, parts = results(mode)
    warning = {'label': '//tests:a', 'nodeid': 'tests/a.py::one',
               'seconds': 1000, 'budget_seconds': 10}
    parts[0]['budget_warnings'] = [warning]
    merged = remote.merge_full_shards(plan, parts)
    if mode == 'pr':
        assert merged['verdict'] == 'pass' and merged['failed'] == []
        assert merged['budget_warnings'] == [warning]
        assert merged['scopes'] == [] and merged['all_scopes']
    else:
        assert merged['architectures']['amd64']['budget_warnings'] == [warning]
        assert all(row['verdict'] == 'pass' for row in merged['architectures'].values())


@pytest.mark.parametrize('scope,value', [('plan', None), ('plan', 'z' * 64), ('plan', 42),
                                         ('plan', ''), ('shard', None), ('shard', 'e' * 64)])
def test_merge_requires_matching_plan_digest(scope, value):
    remote = load('remote_gate')
    plan, parts = results()
    assert remote.merge_full_shards(plan, parts)['verdict'] == 'pass'
    row, field = (plan, 'full_plan_digest') if scope == 'plan' else (parts[-1]['full_shard'], 'plan_digest')
    if value is None:
        del row[field]
    else:
        row[field] = value
    with pytest.raises(remote.RemoteError, match='digest'):
        remote.merge_full_shards(plan, parts)


@pytest.mark.parametrize('mutation', ['missing', 'duplicate', 'head', 'omitted-rule'])
def test_incomplete_or_mismatched_shard_evidence_fails_closed(mutation):
    remote = load('remote_gate')
    plan, parts = results()
    if mutation == 'missing':
        parts.pop()
    elif mutation == 'duplicate':
        parts[1] = parts[0]
    elif mutation == 'head':
        parts[1]['head'] = 'c' * 40
    else:
        parts[1]['full_rules'] = []
    with pytest.raises(remote.RemoteError):
        remote.merge_full_shards(plan, parts)


@pytest.mark.parametrize('mode', ['pr', 'main'])
def test_hard_timeout_or_failed_build_fails_the_combined_verdict(mode):
    remote = load('remote_gate')
    plan, parts = results(mode)
    parts[0].update(verdict='fail', failed=['//tests:a'], bazel_exit=3)
    merged = remote.merge_full_shards(plan, parts)
    if mode == 'pr':
        assert merged['verdict'] == 'fail' and merged['failed'] == ['//tests:a']
    else:
        assert merged['architectures']['amd64']['verdict'] == 'fail'
    plan, parts = results(mode)
    parts[0]['bazel_exit'] = 1
    merged = remote.merge_full_shards(plan, parts)
    assert merged['inputs']


@pytest.mark.parametrize('failed,verdict,missed', [
    ('//tests:a,//tests:z', 'detection-miss', ['//tests:z']), ('//tests:a', 'selected-but-failed', [])])
def test_bisect_verdict_uses_only_the_merges_own_selection(tmp_path, monkeypatch, failed, verdict, missed):
    # A red scheduled record covers several merges. Its bisect asks, for one merge, whether that merge's
    # OWN selection (base = the head before it, that PR only) held each failed label: no window union.
    remote = load('remote_gate')
    plan, _ = results('main')
    plan.update(selection='impacted', selected=['//tests:a'])
    submitted = []

    class Args:
        mode, base, head, checkout, branch = 'main', 'a' * 40, 'b' * 40, '', 'master'
        repo, cpu, memory, timeout = remote.REPOSITORY, 4, '8GB', 55
        output_dir = tmp_path
    Args.failed = failed

    class Client:
        def call(self, method, request, **options):
            submitted.append(request['steps'][0]['run'])
            return {'invocationId': 'plan'}

    monkeypatch.setattr(remote, 'await_invocation', lambda *args, **kwargs: {'success': True})
    monkeypatch.setattr(remote, 'diagnostics', lambda *args: [])
    monkeypatch.setattr(remote, 'fetch', lambda *args: json.dumps(
        dict(plan, schema=remote.SCHEMA, base='a' * 40, error=None)).encode())
    record = remote.post_merge_record(remote.execute(Client(), Args), [7], 1)
    assert len(submitted) == 1 and '--plan-full' in submitted[0]
    assert f"--base {'a' * 40} --head {'b' * 40}" in submitted[0]
    assert (record['verdict'], record['missed']['amd64'], record['prs']) == (verdict, missed, [7])


@pytest.mark.parametrize('selection_failed', [False, True])
@pytest.mark.parametrize('failed', [False, True])
def test_postmerge_runs_each_shard_once_and_waits_before_submitting_next(
        tmp_path, monkeypatch, failed, selection_failed):
    mode = 'main'
    remote = load('remote_gate')
    plan, parts = results(mode)
    if selection_failed:
        plan.update(selection='error', selection_error='fixture graph unavailable', selected=[])
    if failed:
        parts[0].update(verdict='fail', failed=['//tests:a'], bazel_exit=3)
    queue = [dict(row, schema=remote.SCHEMA, base='a' * 40, error=None)
             for row in [plan, *parts]]
    events = []

    class Args:
        base, head, checkout, branch = 'a' * 40, 'b' * 40, '', 'master'
        repo, cpu, memory, timeout = remote.REPOSITORY, 4, '8GB', 55
        output_dir = tmp_path
        failed = ''
    Args.mode = mode

    class Client:
        def call(self, method, request, **options):
            assert method == 'Run'
            index = sum(event[0] == 'submit' for event in events)
            assert index == 0 or events[-1] == ('complete', index - 1)
            events.append(('submit', index))
            return {'invocationId': str(index)}

    def terminal(client, invocation_id, deadline, **kwargs):
        index = int(invocation_id)
        events.append(('complete', index))
        return {'success': not (failed and index == 1), 'index': index}

    monkeypatch.setattr(remote, 'await_invocation', terminal)
    monkeypatch.setattr(remote, 'diagnostics', lambda *args: [])
    monkeypatch.setattr(remote, 'fetch', lambda client, invocation, name:
                        json.dumps(queue[invocation['index']]).encode())
    merged = remote.execute(Client(), Args)
    assert len(merged['invocations']) == 1 + len(parts)
    assert len(events) == 2 * len(queue)
    if mode == 'pr':
        assert merged['verdict'] == ('fail' if failed else 'pass')
    else:
        assert merged['architectures']['amd64']['verdict'] == ('fail' if failed else 'pass')
    assert merged['inputs'] == []
    record = remote.post_merge_record(merged, [], 1)
    if selection_failed:
        assert record['verdict'] == 'gate-error'
        assert record['selection_error'] == 'fixture graph unavailable'
        assert not any(record['missed'].values()), 'unknown selection is not a measured detection miss'
    else:
        assert record['verdict'] == ('selected-but-failed' if failed else 'pass')


@pytest.mark.parametrize('full', [False, True])
def test_runner_uses_pattern_files_and_retains_bazel_exit(tmp_path, monkeypatch, full):
    gate = load('bazel_gate')
    workspace = gate.Workspace(tmp_path / 'repo')
    calls = []

    def run(*command, **options):
        if command[1] == 'query':
            assert command == ('bazel', 'query', '//...', '--output=xml', '--keep_going=false', '--lockfile_mode=error')
            return XML
        calls.append(command)
        return 1

    monkeypatch.setattr(gate.tempfile, 'gettempdir', lambda: str(tmp_path))
    monkeypatch.setattr(workspace, 'run', run)
    monkeypatch.setattr(workspace, 'budget_warnings', lambda targets: [])
    plan = workspace.full_plan(['amd64'])
    assert set(plan['architectures']) == {'amd64'}
    part = workspace.full_shard_target('amd64', 0)
    assert part['plan_digest'] == plan['plan_digest']
    workspace.test(part['tests'], 'remote', {}, 'full-amd64-0',
                   extra=('--noremote_accept_cached', '--nocache_test_results'),
                   pattern_file=Path(part['path']) if full else None)
    assert workspace.last_test_exit == 1
    assert len(calls) == 1
    command = calls[0]
    patterns = next(argument.split('=', 1)[1] for argument in command
                    if argument.startswith('--target_pattern_file='))
    if full:
        assert patterns == part['path']
    else:
        assert Path(patterns).read_text().splitlines() == part['tests']
    assert '--jobs=16' in command
    assert '--noremote_accept_cached' in command and '--nocache_test_results' in command
    assert not any(argument.startswith('//') for argument in command)


def test_fallback_returns_a_plan_without_running_tests_or_builds():
    gate = load('bazel_gate')

    class Workspace:
        def ensure_commit(self, sha): pass
        def checkout(self, sha): pass
        def ensure_history(self, sha): pass
        def changes(self, base, head): return {'.bazelrc'}, set()
        def used_sources(self): return set()
        def tests(self, architecture): return {'//tests:a'}
        def retry_targets(self): return set()
        def inputs_check(self): return []
        def graph_impact(self, base): return None
        def full_plan(self, architectures):
            return {'plan_digest': 'd' * 64, 'architectures': {
                'amd64': [{'rules': ['//tests:a', '//src:library'], 'tests': ['//tests:a']}]}}

    result = gate.gate_pr(Workspace(), 'base', 'head', {})
    assert result['full_plan_digest'] == 'd' * 64
    assert result['selection'] == 'fallback' and result['all_scopes']
    assert result['full_populations']['amd64']['rules'] == ['//src:library', '//tests:a']
    assert 'verdict' not in result


def test_postmerge_without_both_architectures_is_never_a_pass():
    remote = load('remote_gate')
    row = {'schema': remote.SCHEMA, 'mode': 'main', 'head': 'b' * 40,
           'architectures': {'amd64': {'verdict': 'pass', 'failed': []}}}
    with pytest.raises(remote.RemoteError, match='complete post-merge'):
        remote.parse_result(json.dumps(row), row['head'])


@pytest.mark.parametrize('case', ['fallback', 'selected', 'postmerge'])
def test_fallback_overlaps_while_inline_and_postmerge_runs_stay_serial(tmp_path, monkeypatch, case):
    remote = load('remote_gate')
    mode = 'main' if case == 'postmerge' else 'pr'
    plan, parts = results(mode)
    if case == 'selected':
        plan.pop('full_populations')
        plan.update(selection='impacted', verdict='pass', failed=[], budget_warnings=[])
    records = {'plan': plan, **{f"{row['full_shard']['architecture']}:{row['full_shard']['index']}": row
                               for row in parts}}
    records = {key: dict(value, schema=remote.SCHEMA, base='a' * 40, error=None)
               for key, value in records.items()}
    lock = threading.Lock()
    overlap = threading.Barrier(SHARDS)
    state = {'active': 0, 'peak': 0, 'submissions': []}
    bound = SHARDS if case == 'fallback' else 1

    class Args:
        base, head, checkout, branch = 'a' * 40, 'b' * 40, '', 'master'
        repo, cpu, memory, timeout = remote.REPOSITORY, 4, '8GB', 55
        output_dir = tmp_path
        failed = ''
    Args.mode = mode

    class Client:
        def call(self, method, request, **options):
            assert method == 'Run'
            command = shlex.split(request['steps'][0]['run'])
            coordinate = (command[command.index('--full-shard') + 1]
                          if '--full-shard' in command else 'plan')
            assert not any(argument.startswith('//') for argument in command)
            with lock:
                if coordinate != 'plan':
                    assert state['submissions'][0] == 'plan'
                state['submissions'].append(coordinate)
                state['active'] += 1
                state['peak'] = max(state['peak'], state['active'])
                assert state['active'] <= bound
            return {'invocationId': coordinate}

    def terminal(client, invocation_id, deadline, **kwargs):
        if case == 'fallback' and invocation_id != 'plan':
            # A serial controller cannot reach this rendezvous. No timing race
            # is needed to prove that all six separate Runs overlap.
            overlap.wait(timeout=5)
        with lock:
            state['active'] -= 1
        return {'success': True, 'id': invocation_id}

    monkeypatch.setattr(remote, 'await_invocation', terminal)
    monkeypatch.setattr(remote, 'diagnostics', lambda *args: [])
    monkeypatch.setattr(remote, 'fetch', lambda client, invocation, name:
                        json.dumps(records[invocation['id']]).encode())
    result = remote.execute(Client(), Args)
    expected = ['plan'] if case == 'selected' else ['plan', *list(records)[1:]]
    assert sorted(state['submissions']) == sorted(expected)
    assert state['active'] == 0 and state['peak'] == bound
    assert len(result['invocations']) == len(expected)
