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


COMMIT, LATER = 'c' * 40, 'd' * 40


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
    """Two invocations of a two-shard torch target, each of its own commit, and one unsharded bytes target."""
    tables = {'lanes': {'torch': {'tests/test_a.py': 99.0, 'tests/test_keep.py': 5.0}, 'bytes': {}},
              'node_seconds': {'torch': {'tests/test_a.py': {'test_removed': 1.0}}}}
    runs = [
        {'commit': COMMIT, 'invocation': 'one', 'label': '//tests:test_a', 'shard': [1, 2],
         'junit': junit(tmp_path, 'one-1.xml', ('test_x[1]', 3.25, ''), ('test_hidden', 50, ''))},
        {'commit': COMMIT, 'invocation': 'one', 'label': '//tests:test_a', 'shard': [2, 2],
         'junit': junit(tmp_path, 'one-2.xml', ('test_y', 1.5, '<skipped />'))},
        {'commit': LATER, 'invocation': 'two', 'label': '//tests:test_a', 'shard': [2, 2],
         'junit': junit(tmp_path, 'two-2.xml', ('test_y', 4, ''))},
        {'commit': LATER, 'invocation': 'two', 'label': '//tests:test_a', 'shard': [1, 2],
         'junit': junit(tmp_path, 'two-1.xml', ('test_x[1]', 1, ''))},
        {'commit': COMMIT, 'invocation': 'one', 'label': '//tests:test_b.bytes', 'shard': [1, 1],
         'junit': junit(tmp_path, 'b.xml', ('test_z', 2, ''), path='tests/test_b.py')},
    ]
    quarantine = {'torch': ['tests/test_a.py::test_hidden'], 'bytes': []}
    durations, refreshed = refresher().refresh(tables, quarantine, {'runs': runs})
    assert refreshed == [('bytes', 'tests/test_b.py'), ('torch', 'tests/test_a.py')]
    # Invocation one sums 3.25 + 1.5 and invocation two 1 + 4: the file keeps the larger sum.
    assert durations['lanes'] == {'torch': {'tests/test_a.py': 5.0, 'tests/test_keep.py': 5.0},
                                  'bytes': {'tests/test_b.py': 2.0}}
    # The one-shard file keeps its node times: a larger file time can give it more shards.
    assert durations['node_seconds'] == {'torch': {'tests/test_a.py': {'test_x[1]': 3.25, 'test_y': 4.0}},
                                         'bytes': {'tests/test_b.py': {'test_z': 2.0}}}
    source = durations['bazel_source']['torch']['tests/test_a.py']
    assert [(run['commit'], run['invocation'], run['shard']) for run in source] == [
        (COMMIT, 'one', [1, 2]), (COMMIT, 'one', [2, 2]), (LATER, 'two', [2, 2]), (LATER, 'two', [1, 2])]
    assert source[0]['junit_sha256'] == hashlib.sha256(Path(runs[0]['junit']).read_bytes()).hexdigest()


@pytest.mark.parametrize(('change', 'message'), [
    ({'shard': [1, 3]}, 'not all of 3'),
    ({'label': '//tests:test_other'}, 'is not a case of tests/test_other.py'),
    ({'label': 'tests/test_a.py'}, 'not a generated test label'),
    ({'cases': ('test_x', 1, '<failure />')}, 'a red run is not a timing'),
    ({'cases': ('test_x', 1, '<error />')}, 'a red run is not a timing'),
    ({'invocation': ''}, 'no invocation'),
    ({'commit': 'main'}, 'full tested commit'),
])
def test_refresh_refuses_a_partial_red_or_unnamed_run(tmp_path, change, message):
    change = dict(change)
    run = {'commit': COMMIT, 'invocation': 'one', 'label': '//tests:test_a', 'shard': [1, 1],
           'junit': junit(tmp_path, 'a.xml', change.pop('cases', ('test_x', 1, '')))}
    run.update(change)
    tables = {'lanes': {'torch': {}, 'bytes': {}}}
    with pytest.raises(ValueError, match=re.escape(message)):
        refresher().refresh(tables, {'torch': [], 'bytes': []}, {'runs': [run]})


def test_refresh_refuses_two_tested_commits_for_one_invocation(tmp_path):
    run = {'commit': COMMIT, 'invocation': 'one', 'label': '//tests:test_a', 'shard': [1, 2],
           'junit': junit(tmp_path, 'a.xml', ('test_x', 1, ''))}
    with pytest.raises(ValueError, match='invocation one names two tested commits'):
        refresher().refresh({'lanes': {'torch': {}, 'bytes': {}}}, {'torch': [], 'bytes': []},
                            {'runs': [run, {**run, 'commit': LATER, 'shard': [2, 2]}]})


def counted(tmp_path, invocation, shard, **inventory):
    """A green run of tests/test_a.py, with the inventory.json tools/bazel/python_runner.py writes when one is given."""
    name = f'{invocation}-{shard[0]}'
    run = {'commit': COMMIT, 'invocation': invocation, 'label': '//tests:test_a', 'shard': shard,
           'junit': junit(tmp_path, name + '.xml', (f'test_{shard[0]}', 1, ''))}
    if inventory:
        run['inventory'] = str(tmp_path / (name + '.json'))
        Path(run['inventory']).write_text(json.dumps({'file': 'tests/test_a.py', 'lane': 'torch', **inventory}))
    return run


def test_refresh_keeps_the_largest_component_count_of_the_inventories(tmp_path):
    """Each shard counts the whole file, so one inventory of an invocation gives its count (#3032)."""
    tables = {'lanes': {'torch': {}, 'bytes': {}},
              'component_count': {'torch': {'tests/test_a.py': 9, 'tests/test_keep.py': 2}}}
    runs = [counted(tmp_path, 'one', [1, 2], component_count=3), counted(tmp_path, 'one', [2, 2]),
            counted(tmp_path, 'two', [1, 1], component_count=4)]
    durations, _ = refresher().refresh(tables, {'torch': [], 'bytes': []}, {'runs': runs})
    assert durations['component_count'] == {'torch': {'tests/test_a.py': 4, 'tests/test_keep.py': 2}}
    assert [run.get('inventory_sha256') for run in durations['bazel_source']['torch']['tests/test_a.py']] == [
        'inventory' in run and hashlib.sha256(Path(run['inventory']).read_bytes()).hexdigest() or None for run in runs]
    # A refresh replaces a file's entries: with no inventory, the file has no count.
    durations, _ = refresher().refresh(durations, {'torch': [], 'bytes': []},
                                       {'runs': [counted(tmp_path, 'three', [1, 1])]})
    assert durations['component_count'] == {'torch': {'tests/test_keep.py': 2}}


@pytest.mark.parametrize(('inventories', 'message'), [
    # A count is an unsigned 64-bit integer, as the Rust BUILD generator parses it.
    *[([{'component_count': count}], 'no positive component_count')
      for count in (0, -1, True, 1.0, '1', None, 2 ** 64)],
    ([{'collected': False}], 'no positive component_count'),
    ([{'component_count': 2, 'file': 'tests/test_b.py'}], 'no positive component_count of torch tests/test_a.py'),
    ([{'component_count': 2, 'lane': 'bytes'}], 'no positive component_count of torch tests/test_a.py'),
    ([{'component_count': 2}, {'component_count': 3}], 'invocation one counts 2 and 3 components'),
])
def test_refresh_refuses_an_inventory_without_one_positive_count_of_its_file(tmp_path, inventories, message):
    runs = [counted(tmp_path, 'one', [index, len(inventories)], **inventory)
            for index, inventory in enumerate(inventories, 1)]
    tables = {'lanes': {'torch': {'tests/test_a.py': 80.0}, 'bytes': {}}, 'component_count': {}}
    with pytest.raises(ValueError, match=re.escape(message)):
        refresher().refresh(tables, {'torch': [], 'bytes': []}, {'runs': runs})
    assert tables == {'lanes': {'torch': {'tests/test_a.py': 80.0}, 'bytes': {}}, 'component_count': {}}


def test_refresh_writes_the_tables_it_reads(tmp_path, capsys):
    tables = tmp_path / 'tools/ci'
    tables.mkdir(parents=True)
    (tables / 'gate_durations.json').write_text(json.dumps({'lanes': {'torch': {}, 'bytes': {}}}))
    (tables / 'gate_quarantine.json').write_text(json.dumps({'lanes': {'torch': [], 'bytes': []}}))
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'runs': [
        {'commit': COMMIT, 'invocation': 'one', 'label': '//tests:test_a.bytes', 'shard': [1, 1],
         'junit': junit(tmp_path, 'a.xml', ('test_x', 7, ''))}]}))
    refresher().main(['--manifest', str(manifest), '--root', str(tmp_path)])
    assert json.loads((tables / 'gate_durations.json').read_text())['lanes']['bytes'] == {'tests/test_a.py': 7.0}
    assert json.loads(capsys.readouterr().out) == {'refreshed': ['bytes tests/test_a.py']}


def written(tmp_path, text):
    report = tmp_path / 'test.xml'
    report.write_text(text)
    return str(report)


BAZEL_TIMEOUT = ('<testsuites><testsuite name="tests/test_a" tests="1" failures="0" errors="1">'
                 '<testcase name="tests/test_a" status="run" duration="300" time="300">'
                 '<error message="exited with error code 142"></error></testcase></testsuite></testsuites>')
COLLECTION_ERROR = ('<testsuite errors="1" failures="0"><testcase classname="" name="tests.test_a" time="0.1">'
                    '<error message="collection failure" /></testcase></testsuite>')


@pytest.mark.parametrize(('report', 'message'), [
    pytest.param(BAZEL_TIMEOUT, 'red', id='bazel-timeout'),
    pytest.param(COLLECTION_ERROR, 'red', id='collection-error'),
    pytest.param('<testsuite errors="1" />', 'errors=1', id='suite-errors'),
    pytest.param('<testsuite failures="x" />', 'failures=x', id='suite-failures-unparseable'),
    pytest.param('<testsuite><testcase file="tools/ci/x.py" classname="tools.ci.x" name="test_x" time="1" />'
                 '</testsuite>', 'not a case of tests/test_a.py', id='foreign-file'),
    pytest.param('<testsuite><testcase name="test_x" time="1" /></testsuite>', 'not a case of tests/test_a.py',
                 id='no-identity'),
    pytest.param('<report><testcase file="tests/test_a.py" classname="tests.test_a" name="test_x" time="1" />'
                 '</report>', 'not JUnit XML', id='not-junit'),
    pytest.param('<testsuite><testcase file="tests/test_a.py" classname="tests.test_a" name="test_x" />'
                 '</testsuite>', 'no time', id='missing-time'),
    *[pytest.param('<testsuite><testcase file="tests/test_a.py" classname="tests.test_a" name="test_x" '
                   f'time="{value}" /></testsuite>', 'finite nonnegative', id=f'time-{value}')
      for value in ('-1', 'nan', 'inf', 'soon')],
])
def test_refresh_refuses_a_report_that_is_not_a_green_timing_of_its_file(tmp_path, report, message):
    run = {'commit': COMMIT, 'invocation': 'one', 'label': '//tests:test_a', 'shard': [1, 1],
           'junit': written(tmp_path, report)}
    tables = {'lanes': {'torch': {'tests/test_a.py': 80.0}, 'bytes': {}}}
    with pytest.raises(ValueError, match=re.escape(message)):
        refresher().refresh(tables, {'torch': [], 'bytes': []}, {'runs': [run]})
    assert tables['lanes']['torch'] == {'tests/test_a.py': 80.0}


def test_refresh_counts_a_module_level_skip_as_file_time_only(tmp_path):
    report = written(tmp_path, '<testsuite skipped="1"><testcase classname="" name="tests/test_a.py" time="0.5">'
                               '<skipped type="pytest.skip" /></testcase></testsuite>')
    run = {'commit': COMMIT, 'invocation': 'one', 'label': '//tests:test_a', 'shard': [1, 2], 'junit': report}
    other = {**run, 'shard': [2, 2], 'junit': junit(tmp_path, 'b.xml', ('test_x', 1, ''))}
    tables = {'lanes': {'torch': {}, 'bytes': {}}}
    durations, _ = refresher().refresh(tables, {'torch': [], 'bytes': []}, {'runs': [run, other]})
    assert durations['lanes']['torch'] == {'tests/test_a.py': 1.5}
    assert durations['node_seconds'] == {'torch': {'tests/test_a.py': {'test_x': 1.0}}}


@pytest.mark.parametrize(('manifest', 'message'), [
    ({'runs': []}, 'names no run'),
    ({'runs': [{'commit': COMMIT, 'invocation': 'one', 'label': '//tests:test_a', 'shard': [True, 1]}]}, 'shard'),
    ({'runs': [{'commit': COMMIT, 'invocation': 'one', 'label': '//tests:test_a', 'shard': [2, 1]}]}, 'shard'),
])
def test_refresh_refuses_a_manifest_without_whole_shards(manifest, message):
    with pytest.raises(ValueError, match=message):
        refresher().refresh({'lanes': {'torch': {}, 'bytes': {}}}, {'torch': [], 'bytes': []}, manifest)


def test_refresh_writes_strict_json_in_a_fixed_order(tmp_path):
    runs = [{'commit': COMMIT, 'invocation': 'one', 'label': f'//tests:test_{name}', 'shard': [1, 1],
             'junit': junit(tmp_path, f'{name}.xml', ('test_x', 1, ''), path=f'tests/test_{name}.py')}
            for name in ('zeta', 'alpha', 'mid')]
    durations, _ = refresher().refresh({'lanes': {'torch': {}, 'bytes': {}}}, {'torch': [], 'bytes': []},
                                       {'runs': runs})
    assert list(durations['lanes']['torch']) == ['tests/test_alpha.py', 'tests/test_mid.py', 'tests/test_zeta.py']



def test_refresh_keeps_the_largest_shard_sum_of_a_sharded_file(tmp_path):
    """A shard holds whole components: its sum, not the file's, is what its Bazel timeout stops (#3072)."""
    tables = {'lanes': {'torch': {}, 'bytes': {}},
              'worst_shard_seconds': {'torch': {'tests/test_a.py': {'seconds': 999.0, 'shards': 2}}}}

    def run(invocation, shard, *cases):
        return {'commit': COMMIT, 'invocation': invocation, 'label': '//tests:test_a', 'shard': shard,
                'junit': junit(tmp_path, f'{invocation}-{shard[0]}.xml', *cases)}
    runs = [run('one', [1, 3], ('test_x', 2, ''), ('test_y', 3.5, '')), run('one', [2, 3], ('test_z', 4, '')),
            run('one', [3, 3], ('test_hidden', 50, '')), run('two', [1, 2], ('test_x', 6, '')),
            run('two', [2, 2], ('test_y', 1, ''), ('test_z', 1, ''))]
    quarantine = {'torch': ['tests/test_a.py::test_hidden'], 'bytes': []}
    durations, _ = refresher().refresh(tables, quarantine, {'runs': runs})
    # Invocation one sums 5.5 + 4 + 0 and invocation two 6 + 2: the worst shards are 5.5 and 6.
    assert durations['lanes']['torch'] == {'tests/test_a.py': 9.5}
    assert durations['worst_shard_seconds'] == {'torch': {'tests/test_a.py': {'seconds': 6.0, 'shards': 3}}}
    # A refresh replaces a file's entries: a file that ran in one shard has no shard sum.
    durations, _ = refresher().refresh(durations, quarantine, {'runs': [run('three', [1, 1], ('test_x', 1, ''))]})
    assert durations['worst_shard_seconds'] == {'torch': {}}
