"""tools/ci/gate_refresh.py takes gate timings only from complete, green Bazel runs."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


COMMIT = 'c' * 40


def junit(tmp_path, name, *cases, path='tests/test_a.py'):
    """A Bazel test.xml as tools/bazel/python_runner.py publishes it: (test name, seconds, outcome)."""
    module = path.removesuffix('.py').replace('/', '.')
    report = tmp_path / name
    report.write_text('<testsuite>' + ''.join(
        f'<testcase file="{path}" classname="{module}" name="{test}" time="{seconds}">{outcome}</testcase>'
        for test, seconds, outcome in cases) + '</testsuite>')
    return str(report)


def refresher():
    sys.path.insert(0, str(ROOT / 'tools/ci'))
    try:
        spec = importlib.util.spec_from_file_location('gate_refresh', ROOT / 'tools/ci/gate_refresh.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(ROOT / 'tools/ci'))


def test_refresh_reads_every_bazel_shard_into_lane_and_node_times(tmp_path):
    """Two invocations of a two-shard torch target and one unsharded bytes target."""
    tables = {'lanes': {'torch': {'tests/test_a.py': 99.0, 'tests/test_keep.py': 5.0}, 'bytes': {}},
              'node_seconds': {'torch': {'tests/test_a.py': {'test_removed': 1.0}}}}
    runs = [
        {'invocation': 'one', 'label': '//tests:test_a', 'shard': [1, 2],
         'junit': junit(tmp_path, 'one-1.xml', ('test_x[1]', 3.25, ''), ('test_hidden', 50, ''))},
        {'invocation': 'one', 'label': '//tests:test_a', 'shard': [2, 2],
         'junit': junit(tmp_path, 'one-2.xml', ('test_y', 1.5, '<skipped />'))},
        {'invocation': 'two', 'label': '//tests:test_a', 'shard': [2, 2],
         'junit': junit(tmp_path, 'two-2.xml', ('test_y', 4, ''))},
        {'invocation': 'two', 'label': '//tests:test_a', 'shard': [1, 2],
         'junit': junit(tmp_path, 'two-1.xml', ('test_x[1]', 1, ''))},
        {'invocation': 'one', 'label': '//tests:test_b.bytes', 'shard': [1, 1],
         'junit': junit(tmp_path, 'b.xml', ('test_z', 2, ''), path='tests/test_b.py')},
    ]
    quarantine = {'torch': ['tests/test_a.py::test_hidden'], 'bytes': []}
    durations, refreshed = refresher().refresh(tables, quarantine, {'commit': COMMIT, 'runs': runs})
    assert refreshed == [('bytes', 'tests/test_b.py'), ('torch', 'tests/test_a.py')]
    # Invocation one sums 3.25 + 1.5 and invocation two 1 + 4: the file keeps the larger sum.
    assert durations['lanes'] == {'torch': {'tests/test_a.py': 5.0, 'tests/test_keep.py': 5.0},
                                  'bytes': {'tests/test_b.py': 2.0}}
    assert durations['node_seconds'] == {'torch': {'tests/test_a.py': {'test_x[1]': 3.25, 'test_y': 4.0}}}
    source = durations['bazel_source']['torch']['tests/test_a.py']
    assert source['commit'] == COMMIT
    assert [(run['invocation'], run['shard']) for run in source['runs']] == [
        ('one', [1, 2]), ('one', [2, 2]), ('two', [2, 2]), ('two', [1, 2])]
    assert source['runs'][0]['junit_sha256'] == hashlib.sha256(Path(runs[0]['junit']).read_bytes()).hexdigest()


@pytest.mark.parametrize(('change', 'message'), [
    ({'shard': [1, 3]}, 'not all of 3'),
    ({'label': '//tests:test_other'}, 'holds tests/test_a.py, not tests/test_other.py'),
    ({'label': 'tests/test_a.py'}, 'not a generated test label'),
    ({'cases': ('test_x', 1, '<failure />')}, 'a red run is not a timing'),
    ({'cases': ('test_x', 1, '<error />')}, 'a red run is not a timing'),
    ({'invocation': ''}, 'no invocation'),
    ({'commit': 'main'}, 'full tested commit'),
])
def test_refresh_refuses_a_partial_red_or_unnamed_run(tmp_path, change, message):
    change = dict(change)
    run = {'invocation': 'one', 'label': '//tests:test_a', 'shard': [1, 1],
           'junit': junit(tmp_path, 'a.xml', change.pop('cases', ('test_x', 1, '')))}
    commit = change.pop('commit', COMMIT)
    run.update(change)
    tables = {'lanes': {'torch': {}, 'bytes': {}}}
    with pytest.raises(ValueError, match=re.escape(message)):
        refresher().refresh(tables, {'torch': [], 'bytes': []}, {'commit': commit, 'runs': [run]})


def test_refresh_writes_the_tables_it_reads(tmp_path, capsys):
    tables = tmp_path / 'tools/ci'
    tables.mkdir(parents=True)
    (tables / 'gate_durations.json').write_text(json.dumps({'lanes': {'torch': {}, 'bytes': {}}}))
    (tables / 'gate_quarantine.json').write_text(json.dumps({'lanes': {'torch': [], 'bytes': []}}))
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'commit': COMMIT, 'runs': [
        {'invocation': 'one', 'label': '//tests:test_a.bytes', 'shard': [1, 1],
         'junit': junit(tmp_path, 'a.xml', ('test_x', 7, ''))}]}))
    refresher().main(['--manifest', str(manifest), '--root', str(tmp_path)])
    assert json.loads((tables / 'gate_durations.json').read_text())['lanes']['bytes'] == {'tests/test_a.py': 7.0}
    assert json.loads(capsys.readouterr().out) == {'refreshed': ['bytes tests/test_a.py']}
