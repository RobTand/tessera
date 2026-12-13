"""The Bazel build matches the source it is generated from and the gate it replaces (#1589).

tools/bazel/build_files.py writes every BUILD.bazel from Tessera's dependency
evidence, and tools/bazel/requirements.py writes pip.parse's lock from the
hosted gate's pins. A committed file that differs from what they write now is
stale. tools/ci/bazel_parity.py holds Bazel's test population to the hosted
gate's: every gate test file has one target per lane, and a target the cloud
gate leaves out says why.
"""
import ast
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess

import pytest
from accounting_source_support import isolated_prismaquant_imports

ROOT = Path(__file__).resolve().parents[1]
_RDNA_WINDOW_TEST = 'test_rdna_window'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def parity():
    return _load('bazel_parity', 'tools/ci/bazel_parity.py')


def test_the_generated_build_files_are_current():
    build_files = _load('build_files', 'tools/bazel/build_files.py')
    assert build_files.main(['--check', '--root', str(ROOT)]) == 0


@pytest.mark.parametrize(('relative', 'retired'), [
    ('BUILD.bazel', False),
    ('lanes.bzl', False),
    ('retired/BUILD.bazel', True),
    ('retired.bzl', True),
    ('untracked/BUILD.bazel', False),
    ('untracked.bzl', False),
])
def test_generated_check_refuses_unowned_outputs(tmp_path, monkeypatch, relative, retired):
    build_files = _load('build_files', 'tools/bazel/build_files.py')
    text = build_files.HEADER + '# Generated fixture.\n'
    expected = {'': text, 'lanes.bzl': text}
    monkeypatch.setattr(build_files, 'generate', lambda root: expected)
    monkeypatch.setattr(build_files, 'bytes_uncollectable', lambda root, files: {})
    handwritten = tmp_path / 'handwritten/BUILD.bazel'
    handwritten.parent.mkdir()
    handwritten.write_text('# Handwritten fixture.\n')
    for name in ('BUILD.bazel', 'lanes.bzl'):
        (tmp_path / name).write_text(text)
    (tmp_path / build_files.BYTES_LANE).parent.mkdir(parents=True)
    (tmp_path / build_files.BYTES_LANE).write_text(build_files.render_bytes_lane({}))

    def git(*args):
        subprocess.run(['git', *args], cwd=tmp_path, check=True, capture_output=True)

    git('init', '-q')
    git('add', '--', 'BUILD.bazel', 'lanes.bzl', 'handwritten/BUILD.bazel', build_files.BYTES_LANE)
    command = ['--check', '--root', str(tmp_path)]
    assert build_files.main(command) == 0
    path = tmp_path / relative
    if path.exists():
        git('rm', '--cached', '--', relative)
    else:
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        if retired:
            git('add', '--', relative)
            path.unlink()
    with pytest.raises(SystemExit) as failure:
        build_files.main(command)
    assert relative in str(failure.value)


@pytest.mark.parametrize('other', ['src/tessera/second.py', 'tools/bazel/second.py'])
def test_generation_refuses_an_import_cycle(tmp_path, other):
    build_files = _load('build_files', 'tools/bazel/build_files.py')
    for name in ('pyproject.toml', 'tools/ci', 'tools/bazel/test_inputs.bzl', 'tests/conftest.py',
                 build_files.CONTRACT):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(ROOT / name)
    first = 'src/tessera/first.py'
    module = other.removeprefix('src/').removesuffix('.py').replace('/', '.')
    (tmp_path / first).write_text(f'import {module}')
    (tmp_path / other).write_text('from tessera import first')
    with pytest.raises(build_files.GenerationError) as failure:
        build_files.generate(tmp_path, files=[first, other, 'tests/conftest.py'])
    assert str(failure.value) == f'import cycles: {first}, {other}'


@pytest.mark.parametrize('fixture', [
    'def _make(request): return request.param\nvalue = pytest.fixture(params=[1, 2, 3, 4, 5, 6])(_make)',
    'fixture = pytest.fixture\n@fixture(params=[1, 2, 3, 4, 5, 6])\ndef value(request): return request.param',
], ids=['assignment', 'decorator-alias'])
def test_unrecognized_fixture_keeps_duration_shards(tmp_path, fixture):
    build = _load('build_files', 'tools/bazel/build_files.py')
    path = tmp_path / 'test_example.py'
    path.write_text('import pytest\n' + fixture + '\ndef test_x(value): pass\n')
    assert build.component_limit(path, tmp_path) is None
    durations = {'torch': {path.name: 6 * build.SHARD_SECONDS}}
    attrs = build.test_attributes(path.name, 'torch', durations, {}, {'seconds': 80, 'slow': {}}, tmp_path)
    assert attrs['shard_count'] == 6


def test_shards_fit_the_fixture_components_and_leave_dynamic_matrices_room(tmp_path):
    build = _load('build_files', 'tools/bazel/build_files.py')
    path = tmp_path / 'test_example.py'
    budget = {'seconds': 80, 'slow': {}}
    durations = {'torch': {str(path): 8 * build.SHARD_SECONDS}}
    methods = 'def test_one(): pass\nclass TestPair:\n    def test_two(self): pass\n'
    fixture = "@pytest.fixture(scope='module')\ndef shared(): pass\n"
    marked = "@pytest.mark.xdist_group(name='team')\n"
    params = "@pytest.mark.parametrize('x', [1, 2])\n"
    unknown = build.MAX_SHARDS
    examples = [
        ('generate hook', methods + 'def pytest_generate_tests(metafunc): pass', unknown),
        ('generated class', methods + "TestMore = type('TestMore', bases, methods)", unknown),
        ('inherited methods', methods + 'class TestMore(Base): pass', unknown),
        ('dynamic matrix', "@pytest.mark.parametrize('x', cases())\ndef test_x(x): pass", unknown),
        ('expanded sequence', "@pytest.mark.parametrize('x', [*cases])\ndef test_x(x): pass", unknown),
        ('fixture matrix', '@pytest.fixture(params=cases)\ndef value(request): pass\ndef test_x(value): pass', unknown),
        ('imported tests', methods + 'from elsewhere import test_matrix', unknown),
        ('namespace mutation', methods + "globals()['test_' + name] = generated", unknown),
        ('installer', methods + "def add_tests(): globals().update(generated)\ninstalled = add_tests()", unknown),
        ('two methods', methods, 2),
        ('literal matrix', params + "@pytest.mark.parametrize('y', ['a', 'b'])\ndef test_x(x, y): pass", 4),
        ('range and tuple', "PAIR = (0, 1)\n@pytest.mark.parametrize('x', range(1, 5, 2))\n"
         "@pytest.mark.parametrize('y', PAIR)\ndef test_each(x, y): pass", 4),
        ('parameter shadows fixture', fixture + "@pytest.mark.parametrize('shared', [1, 2, 3])\n"
         'def test_each(shared): pass', 3),
        ('shared requests', fixture + 'def test_a(shared): pass\ndef test_b(shared): pass', 1),
        ('shared matrix', fixture + "@pytest.mark.parametrize('x', cases())\ndef test_a(shared, x): pass", 1),
        ('fixture dependency', fixture + '@pytest.fixture\ndef wrapper(shared): pass\n'
         'def test_a(wrapper): pass\ndef test_b(shared): pass', 1),
        ('fixture and group bridge', fixture + marked + 'def test_a(shared): pass\n' + marked
         + 'def test_b(): pass\ndef test_c(shared): pass\ndef test_d(): pass', 2),
        ('class group', marked + 'class TestTeam:\n    def test_a(self): pass\n    def test_b(self): pass\n'
         'def test_free(): pass', 2),
        ('module group', "pytestmark = pytest.mark.xdist_group('all')\n" + methods, 1),
    ]
    for scope, expected in [('module', 1), ('package', 2), ('session', 2)]:
        autouse = f"@pytest.fixture(scope='{scope}', autouse=True)\ndef shared(): pass\n"
        examples.append((scope, autouse + methods, expected))
    counts = {}
    for case, source, expected in examples:
        path.write_text('import pytest\n' + source)
        attrs = build.test_attributes(str(path), 'torch', durations, {}, budget)
        counts[case] = attrs.get('shard_count', 1)
    assert counts == {case: expected for case, _, expected in examples}
    path.write_text('import pytest\n' + fixture + marked + 'def test_bridge(shared): pass\n'
                    + marked + 'def test_marked(): pass\ndef test_consumer(shared): pass')
    selected = {'torch': [str(path) + '::test_bridge']}
    assert build.test_attributes(str(path), 'torch', durations, selected, budget)['shard_count'] >= 2
    (tmp_path / 'conftest.py').write_text('def pytest_generate_tests(metafunc): pass')
    assert build.test_attributes(str(path), 'torch', durations, {}, budget)['shard_count'] == unknown


def test_shard_costs_use_only_the_measured_lane(tmp_path):
    build = _load('build_files', 'tools/bazel/build_files.py')
    path = 'test_example.py'
    (tmp_path / path).write_text('def test_a(): pass\ndef test_b(): pass\n')
    durations = {lane: {path: 2 * build.SHARD_SECONDS} for lane in build.LANES}
    budget = {'seconds': 80, 'slow': {},
              'default_source': {'observations': [{'node': path + '::test_a', 'seconds': 38}]}}
    measured = {'torch': {path: {'test_b': 4}}}
    for lane, expected in [('torch', {path + '::test_b': 4}), ('bytes', {})]:
        args = build.test_attributes(path, lane, durations, {}, budget, tmp_path, measured)['args']
        config = json.loads(shlex.split(args[0])[0].removeprefix('--budget='))
        assert config.get('node_seconds', {}) == expected


def test_a_measured_node_holds_the_timeout_of_its_lane(tmp_path):
    build = _load('build_files', 'tools/bazel/build_files.py')
    path = 'test_example.py'
    (tmp_path / path).write_text('def test_a(): pass\ndef test_b(): pass\n')
    budget = {'seconds': 80, 'slow': {}}
    for file_seconds in (30, 2 * build.SHARD_SECONDS):
        durations = {lane: {path: file_seconds} for lane in build.LANES}
        timeouts = [build.test_attributes(path, lane, durations, {}, budget, tmp_path,
                                          {'torch': {path: {'test_b': seconds}}})['timeout']
                    for lane, seconds in [('torch', 100), ('torch', 100.5), ('torch', 300.5), ('bytes', 300.5)]]
        assert timeouts == ['moderate', 'long', 'eternal', 'moderate']


def _unbounded(build, tmp_path):
    """A 200 s file whose source bounds no fixture component, and its attributes for a quarantine and a count."""
    path = 'test_example.py'
    (tmp_path / path).write_text("import pytest\n@pytest.mark.parametrize('x', cases())\ndef test_x(x): pass\n")
    assert build.component_limit(tmp_path / path, tmp_path) is None
    return path, lambda quarantine={}, *count: build.test_attributes(
        path, 'torch', {'torch': {path: 200}}, quarantine, {'seconds': 80, 'slow': {}}, tmp_path, None,
        *({'torch': {path: value}} for value in count))


def test_the_timeout_class_holds_the_whole_time_of_a_sharded_file(tmp_path):
    """A Bazel timeout stops a shard, and one fixture component can hold the whole file time (#3032)."""
    attributes = _unbounded(_load('build_files', 'tools/bazel/build_files.py'), tmp_path)[1]()
    assert (attributes['shard_count'], attributes['timeout']) == (5, 'long')


def test_only_a_positive_integer_component_count_bounds_the_shards(tmp_path):
    """The collector counts the components where the source gives no bound (#3032)."""
    path, attributes = _unbounded(_load('build_files', 'tools/bazel/build_files.py'), tmp_path)
    counts = [1, 2, 9, 0, -1, True, 1.0, '1', None]
    assert [attributes({}, count)['shard_count'] for count in counts] == [1, 2, 5, 5, 5, 5, 5, 5, 5]
    # Removing a bridge node can split a component: the count of the whole file is then no bound.
    assert attributes({'torch': [path + '::test_x[a]']}, 1)['shard_count'] == 5


EXAMPLE = 'test_example.py'
WORST = {'seconds': 501.3, 'shards': 8}
REFUSED = "needs 5219.7s, beyond Bazel's maximum timeout"


def _in_lane(value):
    return {'torch': {EXAMPLE: value}}


@pytest.mark.parametrize(('seconds', 'counts', 'quarantined', 'worst', 'expected'), [
    (1739.9, _in_lane(79), False, _in_lane(WORST), (8, 'eternal')),
    # A measurement never lowers the class that the whole file time gives.
    (1739.9, _in_lane(79), False, _in_lane({'seconds': 0, 'shards': 1}), (8, 'eternal')),
    (720, _in_lane(8), False, _in_lane({'seconds': 90.0, 'shards': 8}), (8, 'eternal')),
    (1500, _in_lane(8), False, _in_lane({'seconds': 200.0, 'shards': 8}), (8, 'eternal')),
    # The measured layout must be at most the target's, the file must split into its shards and no node is
    # quarantined: otherwise the whole file time bounds the shard.
    *[(1739.9, counts, False, _in_lane(WORST), REFUSED) for counts in (
        _in_lane(3), _in_lane(1), _in_lane(None), _in_lane(0), _in_lane(2 ** 64), {'torch': None}, None)],
    (1739.9, _in_lane(79), True, _in_lane(WORST), REFUSED),
    *[(1739.9, _in_lane(79), False, worst, REFUSED) for worst in (
        {}, {'torch': None}, [], _in_lane(None), _in_lane([501.3, 8]),
        *[_in_lane({**WORST, **change}) for change in (
            {'shards': 9}, {'shards': 0}, {'shards': True}, {'shards': 8.0}, {'shards': None}, {'seconds': -1},
            {'seconds': True}, {'seconds': '501.3'}, {'seconds': None}, {'seconds': float('nan')},
            {'seconds': float('inf')})])],
    (1739.9, _in_lane(79), False, _in_lane({'seconds': 1250, 'shards': 8}),
     "needs 3750s, beyond Bazel's maximum timeout"),
])
def test_a_measured_worst_shard_lifts_only_a_file_beyond_the_maximum_timeout(tmp_path, seconds, counts, quarantined,
                                                                            worst, expected):
    """#3072: a 1739.9 s file in 8 shards whose worst shard took 501.3 s gets an eternal timeout."""
    build = _load('build_files', 'tools/bazel/build_files.py')
    (tmp_path / EXAMPLE).write_text("import pytest\n@pytest.mark.parametrize('x', cases())\ndef test_x(x): pass\n")
    quarantine = {'torch': [EXAMPLE + '::test_x[a]'] if quarantined else []}
    try:
        attributes = build.test_attributes(EXAMPLE, 'torch', _in_lane(seconds), quarantine, {'seconds': 80, 'slow': {}},
                                           tmp_path, counts if counts == {'torch': None} else None, counts,
                                           worst_shard_seconds=worst)
        result = attributes.get('shard_count', 1), attributes['timeout']
    except build.GenerationError as error:
        result = str(error).removeprefix(f'{EXAMPLE} (torch) ')
    assert result == expected


@pytest.fixture
def evidence(monkeypatch):
    monkeypatch.syspath_prepend(str((ROOT / 'tools/bazel/build_files.py').parent))
    import evidence
    return evidence


def test_snippet_walk_keeps_the_module_nodes(evidence):
    tree = ast.parse("script = 'import sys'")
    nodes = evidence.walk(tree)
    evidence.walk(ast.parse(tree.body[0].value.value))
    assert evidence.walk(tree) is nodes, 'walking a snippet evicted its module'


def test_path_queries_use_the_file_indexes(evidence, tmp_path, monkeypatch):
    files = ['one/two/common.toml', 'one/common.toml', 'three/common.toml', 'one/run.sh']
    for file in files:
        dest = tmp_path / file
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text('cat common.toml')
    # Package data is independent of the file indexes.
    monkeypatch.setattr(evidence, 'package_data', lambda *_: {})
    indexed = evidence.Evidence(tmp_path, files)
    assert indexed.files_by_name['common.toml'] == files[:3]
    assert indexed.directories == {'one/', 'one/two/', 'three/'}
    indexed.files = ()  # The three queries below must get their files from the indexes.
    assert indexed.siblings(ast.parse('p.with_name("common.toml")')) == set(files[:3])
    assert indexed.matching('one/*/*.toml') == {files[0]}
    assert indexed.read_script(files[-1]) == (set(), set(files[:2]))


def test_place_preserves_directory_facts_without_stat_per_candidate(evidence, tmp_path, monkeypatch):
    (tmp_path / 'populated').mkdir()
    (tmp_path / 'populated/item').touch()
    (tmp_path / 'empty').mkdir()
    monkeypatch.setattr(evidence, 'package_data', lambda *_: {})
    indexed = evidence.Evidence(tmp_path, ['populated/item'])
    facts = evidence.Facts()
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'stat', lambda *_: pytest.fail('place called stat for a repository candidate'))
        with patch.context() as known:
            known.setattr(os, 'listdir', lambda *_: pytest.fail('place listed an indexed directory'))
            indexed.note(facts, 'populated', '')
        for value in ('populated/item', 'absent'):
            indexed.note(facts, value, '')
    indexed.note(facts, 'empty', '')
    assert facts.paths == {'populated/item'}
    assert facts.bases == facts.directories == {'populated/', 'empty/'}
    indexed.facts['reader'] = facts
    assert indexed.tree_reads('reader') == {'populated/item'}


def test_a_bytes_target_is_left_out_only_when_its_module_level_code_needs_torch_lane_packages(tmp_path):
    files = {
        'tools/ci/gate_requirements.txt': 'pytest==8.4.2\n',
        'tools/ci/gate_torch_requirements.txt': 'torch==2.11.0\nnumpy==2.3.0\n',
        'src/tessera/__init__.py': '',
        'src/tessera/gpu.py': 'import torch\n',
        'src/tessera/cpu.py': 'import json\n',
        'tests/heavy_support.py': 'import numpy as np\n',
        'tests/heavy/shared_support.py': 'import torch\n',
        'experiments/light/shared_support.py': 'import json\n',
        'tests/test_plain.py': 'import json\n',
        'tests/test_top.py': 'import torch\n',
        'tests/test_from.py': 'from torch import nn\n',
        'tests/test_skip.py': 'import pytest\ntorch = pytest.importorskip("torch")\n',
        'tests/test_skip_expr.py': 'import pytest\npytest.importorskip(modname="numpy")\n',
        'tests/test_try.py': 'try:\n    import torch\nexcept ImportError:\n    torch = None\n',
        'tests/test_if.py': 'import sys\nif sys.platform:\n    import torch\n',
        'tests/test_def.py': 'def test_a():\n    import torch\n',
        'tests/test_other_skip.py': 'import pytest\npytest.importorskip("vllm")\n',
        'tests/test_transitive.py': 'import heavy_support\n',
        'tests/test_package.py': 'from tessera import gpu\n',
        'tests/test_package_light.py': 'from tessera import cpu\n',
        'tests/test_ambiguous.py': 'import shared_support\n',
        'tests/test_unresolved.py': 'import nowhere_support\n',
    }
    assert _bytes_uncollectable(tmp_path, files) == {
        'tests/test_from.py': 'imports torch.nn',
        'tests/test_package.py': 'imports tessera.gpu, which imports torch',
        'tests/test_skip.py': 'skips without torch',
        'tests/test_skip_expr.py': 'skips without numpy',
        'tests/test_top.py': 'imports torch',
        'tests/test_transitive.py': 'imports heavy_support, which imports numpy',
    }


def test_a_module_off_the_default_path_or_named_like_an_installed_one_drops_no_bytes_target(tmp_path):
    """A name resolves only to the repository root, src/ and tests/, and never
    to a module named like the standard library or a bytes-lane package."""
    assert _bytes_uncollectable(tmp_path, {
        'tools/ci/gate_requirements.txt': 'pytest==8.4.2\njsonschema==4.25.1\n',
        'tools/ci/gate_torch_requirements.txt': 'torch==2.11.0\n',
        'experiments/foo/json.py': 'import torch\n',
        'experiments/foo/plain_support.py': 'import torch\n',
        'tests/json.py': 'import torch\n',
        'tests/jsonschema.py': 'import torch\n',
        'tests/test_plain.py': 'import json\nimport plain_support\n',
        'tests/test_schema.py': 'import jsonschema\n',
        'tests/test_rooted.py': 'import experiments.foo.plain_support\n',
    }) == {'tests/test_rooted.py': 'imports experiments.foo.plain_support, which imports torch'}


def _bytes_uncollectable(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return _load('build_files', 'tools/bazel/build_files.py').bytes_uncollectable(root, sorted(files))


def test_the_lock_export_names_the_gate_pins():
    requirements = _load('requirements', 'tools/bazel/requirements.py')
    source = requirements.source_text(ROOT)
    assert requirements.problems(source, (ROOT / requirements.EXPORT).read_text()) == []


def test_every_gate_file_has_a_target_in_each_lane(parity):
    assert parity.missing_targets(ROOT) == []


def test_every_target_the_cloud_gate_leaves_out_says_why(parity):
    assert parity.unexplained_exclusions(ROOT) == []


def test_every_table_entry_names_a_target_and_a_reason(parity):
    assert parity.table_problems(ROOT) == []


def test_a_stale_lock_export_is_named(tmp_path):
    requirements = _load('requirements', 'tools/bazel/requirements.py')
    source = 'pytest==8.4.2\n'
    export = requirements.header(source) + 'pytest==8.4.1 \\\n    --hash=sha256:00\n'
    assert any('pytest' in line for line in requirements.problems(source, export))


def test_a_target_left_out_without_a_reason_is_named(parity):
    build = (
        'ts_py_test(\n    name = "test_a",\n    path = "tests/test_a.py",\n    tags = ["manual"],\n)\n'
        'ts_py_test(\n    name = "test_a.bytes",\n    path = "tests/test_a.py",\n)\n'
    )
    targets = parity.parse_targets(build)
    assert parity.exclusions_without_reason(targets, nonhermetic={}, quarantine=set()) == ['//tests:test_a']
    assert parity.missing_lanes(targets, ['tests/test_a.py', 'tests/test_b.py']) == [
        'tests/test_b.py: no torch target //tests:test_b', 'tests/test_b.py: no bytes target //tests:test_b.bytes']


SECRETS = {'BUILDBUDDY_API_KEY': 'k1', 'MERGIFY_TOKEN': 'k2', 'GITHUB_TOKEN': 'k3',
           'SOME_SERVICE_API_KEY': 'k4', 'A_DEPLOY_TOKEN': 'k5'}


def test_the_bazel_runner_gives_pytest_no_secret(tmp_path):
    """A Remote Bazel runner holds BUILDBUDDY_API_KEY in its environment; a child
    that inherits it can print it into an uploaded log."""
    runtime = _load('runtime', 'tools/bazel/runtime.py')
    environment = runtime.gate_environment(dict(SECRETS, PATH='/bin'), tmp_path, tmp_path)
    assert sorted(set(SECRETS) & set(environment)) == []
    assert environment['PATH'] == '/bin'


def test_no_target_timeout_cuts_off_its_slowest_recorded_node():
    build_files = _load('build_files', 'tools/bazel/build_files.py')
    durations, quarantine, measured, counted, worst = build_files.gate_tables(ROOT)
    budget = json.loads((ROOT / build_files.BUDGET).read_text())
    classes = {'moderate': 300, 'long': 900, 'eternal': 3600}
    mismatches = []
    for relative in build_files.repository_files(ROOT):
        if not build_files.is_test(relative):
            continue
        allowed = max([budget['seconds']] + [seconds for node, seconds in budget['slow'].items()
                                            if node.split('::', 1)[0] == relative])
        for lane in build_files.LANES:
            slowest = max([allowed, *measured.get(lane, {}).get(relative, {}).values()])
            attributes = build_files.test_attributes(relative, lane, durations, quarantine, budget, ROOT, measured,
                                                     counted, worst)
            if classes[attributes['timeout']] < slowest * 3:
                mismatches.append(f"{relative} ({lane}): {attributes['timeout']} < {slowest}s x 3")
    assert mismatches == []


def test_no_lane_installs_the_prismabuild_sdk():
    """No test imports prismabuild: neither gate requirements source pins it and
    the generated lane packages and hash-locked export do not name it."""
    for source in ('tools/ci/gate_requirements.txt', 'tools/ci/gate_torch_requirements.txt',
                   'tools/bazel/requirements.txt', 'tools/bazel/lanes.bzl'):
        text = (ROOT / source).read_text().lower()
        assert 'prismabuild' not in text, source


def test_prismaquant_is_pinned_and_hash_locked_for_the_tests_that_read_it():
    requirements = _load('requirements', 'tools/bazel/requirements.py')
    assert 'tools/ci/gate_prismaquant_requirements.txt' in requirements.SOURCES
    export = (ROOT / requirements.EXPORT).read_text()
    entry = export[export.index('\nprismaquant @ '):].split('\n', 3)
    assert '/archive/' in entry[1] and entry[2].strip().startswith('--hash=sha256:')


def test_the_runner_points_box_artifacts_at_an_installed_prismaquant(
        monkeypatch, tmp_path, isolated_prismaquant_imports):
    runtime = _load('runtime', 'tools/bazel/runtime.py')
    package = tmp_path / 'site' / 'prismaquant'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('')
    monkeypatch.syspath_prepend(str(tmp_path / 'site'))
    environment = runtime.gate_environment({'PATH': '/bin'}, tmp_path, tmp_path)
    assert environment['TESSERA_PRISMAQUANT_DIR'] == str(tmp_path / 'site')
    explicit = runtime.gate_environment({'TESSERA_PRISMAQUANT_DIR': '/elsewhere'}, tmp_path, tmp_path)
    assert explicit['TESSERA_PRISMAQUANT_DIR'] == '/elsewhere'


@pytest.mark.parametrize('target,required_input', [
    ('//tests:test_bazel_gate', '//tools/bazel:BUILD.bazel'),
    ('//tests:test_seeded_breaks', '//tests:BUILD.bazel'),
    *((f'//tests:{name}', '//src/tessera:_dev/source_dependencies') for name in (
        'test_bazel_build', 'test_graph_impact', 'test_kernel_shape_guards')),
])
def test_build_contract_readers_declare_their_inputs(parity, target, required_input):
    import ast
    targets = {f"//tests:{item['name']}" for item in parity.parse_targets((ROOT / 'tests/BUILD.bazel').read_text())}
    assert {target, target + '.bytes'} <= targets
    tree = ast.parse((ROOT / 'tools/bazel/test_inputs.bzl').read_text())
    assignments = {name.id: node.value for node in tree.body if isinstance(node, ast.Assign)
                   for name in node.targets if isinstance(name, ast.Name)}
    table = assignments['TEST_INPUTS']
    entry = next((value for key, value in zip(table.keys, table.values)
                  if ast.literal_eval(key) == target), None)
    items = [] if entry is None else next(field.value.elts for field in entry.keywords if field.arg == 'data')
    data = [ast.literal_eval(assignments[item.id] if isinstance(item, ast.Name) else item) for item in items]
    assert required_input in data, f'{target} must declare {required_input} in both test lanes'


@pytest.fixture
def native_inputs(tmp_path):
    """Use different sources for the loader, contract, and package inventory."""
    build = _load('build_files', 'tools/bazel/build_files.py')
    serving = tmp_path / 'src' / 'tessera' / 'serving'
    package_name = '.'.join(serving.relative_to(tmp_path / 'src').parts)
    contract = {'native_extensions': [{'source': 'csrc/native.cu', 'loaded_by': f'{package_name}.loader'}],
                'stock_kernel_overrides': [{'library': {'source': 'csrc/stock.cu'}, 'loaded_by': f'{package_name}.stock'},
                                           {'library': None, 'loaded_by': f'{package_name}.leaf'}],
                'stock_activation_overrides': [{'library': {'source': 'csrc/activation.cu'},
                                                'loaded_by': f'{package_name}.activation'},
                                               {'loaded_by': f'{package_name}.python_only'}]}
    inventory = 'from pathlib import Path\nimport tomllib\ntable = tomllib.loads(Path("pyproject.toml").read_text())'
    contents = {
        tmp_path / 'pyproject.toml': '[tool.setuptools.package-data]\n'
            '"tessera.serving" = ["runtime_contract.json", "csrc/*.cu", "csrc/*.cuh", "csrc/parts/*.cu"]',
        tmp_path / build.CONFTEST: '',
        tmp_path / 'tools/wheel_inventory.py': inventory + '["tool"]["setuptools"]["package-data"]',
        tmp_path / 'tests/test_inventory.py': inventory + '["tool"]["setuptools"]["package-data"]',
        tmp_path / 'tests/test_leaf.py': f'import {package_name}.leaf',
        tmp_path / 'tests/test_reader_closure.py': f'import {package_name}.bridge',
        tmp_path / 'tests/test_jit.py': 'jit("loader.cu")',
        tmp_path / 'tests/test_hip.py': 'args = ["-I", "src/tessera/serving/csrc", "tests/kernel.hip"]',
        tmp_path / 'tests/kernel.hip': '#include "./helper.cuh"\n',
        serving / '__init__.py': '',
        serving / 'leaf.py': '',
        serving / 'stock.py': '',
        serving / 'activation.py': '',
        serving / 'python_only.py': '',
        serving / 'bridge.py': 'from . import iterated',
        serving / 'iterated.py': 'from pathlib import Path\n'
                                 'root = Path(__file__).resolve().parent / "csrc"\n'
                                 '{name: (root / name).read_bytes() for name in ("parts/producer.cu",)}',
        serving / 'loader.py': 'from pathlib import Path\nfrom .ext import csrc_dir\n'
                               'SOURCE = "loader.cu"\npath = Path(csrc_dir()) / SOURCE',
        serving / 'contract.py': 'from importlib.resources import files\n'
                                 'path = files(__package__).joinpath("runtime_contract.json")',
        serving / 'runtime_contract.json': json.dumps(contract),
        serving / 'csrc/loader.cu': '#include "helper.cuh"\n',
        serving / 'csrc/helper.cuh': '# include "nested.cuh"\n',
        serving / 'csrc/nested.cuh': '#include "helper.cuh"\n',
        serving / 'csrc/parts/producer.cu': '#include "../helper.cuh"\n',
        serving / 'csrc/native.cu': '#include "nested.cuh"\n',
        serving / 'csrc/stock.cu': '',
        serving / 'csrc/activation.cu': '',
        serving / 'csrc/new_kernel.cu': '',
    }
    for path, source in contents.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    files = sorted(path.relative_to(tmp_path).as_posix() for path in contents)
    return build.Graph(build.Evidence(tmp_path, files)), serving.relative_to(tmp_path).as_posix() + '/'


@pytest.mark.parametrize(('reader', 'exact'), [
    ('{name: (root / name).read_bytes() for name in ("a.cu", "parts/b.cu")}', True),
    ('{key: read(root / name) for key, name in [(1, "a.cu"), (2, "parts/b.cu")]}', True),
    ('for name in {"a.cu", "parts/b.cu"}:\n    read(root / name)', True),
    ('for name in ("a.cu", "parts/b.cu"):\n    read(root / name)', True),
    ('NAMES = ("a.cu", "parts/b.cu")\ndef load():\n    for name in NAMES:\n        read(root / name)', True),
    ('def load():\n    names = ("a.cu", "parts/b.cu")\n    for name in names:\n        read(root / name)', True),
    ('for name in unknown():\n    read(root / name)', False),
    ('{name: read(root / name) for name in ("a.cu", unknown())}', False),
    ('{name: read(root / name) for name in ("a.cu",) if (keep := unknown())}', False),
    ('names = ("a.cu",)\nif flag:\n    names = unknown()\nfor name in names:\n    read(root / name)', False),
    ('if flag:\n    names = ("a.cu",)\nfor name in names:\n    read(root / name)', False),
    ('names = ["a.cu"]\nnames.append(unknown())\nfor name in names:\n    read(root / name)', False),
    ('names = ("a.cu",)\ndef load(names):\n    for name in names:\n        read(root / name)', False),
    ('for name in ("a.cu",):\n    name += suffix\n    read(root / name)', False),
    ('for name in ("a.cu",):\n    for name in unknown():\n        read(root / name)', False),
    ('for name in ("a.cu",):\n    for item in unknown():\n        read(root / name)', False),
    ('for item in unknown():\n    for name in ("a.cu",):\n        read(root / name)', False),
    ('for name in ("a.cu",):\n    read_later(lambda name: root / name)', False),
    ('for name in ("a.cu",):\n    read((root / name).with_name(unknown()))', False),
    pytest.param('for name in ("a.cu",):\n    [(name := unknown()) for _ in (1,)]\n    read(root / name)',
                 False, id='walrus-rebinds-loop-target'),
    pytest.param('NAMES = ("a.cu",)\n[(NAMES := unknown()) for _ in (1,)]\nfor name in NAMES:\n    read(root / name)',
                 False, id='walrus-rebinds-iterable'),
    pytest.param('def load():\n    def g():\n        nonlocal name\n        name = unknown()\n'
                 '    for name in ("a.cu",):\n        g()\n        read(root / name)',
                 False, id='nonlocal-rebinds-loop-target'),
    pytest.param('def load():\n    def g():\n        nonlocal names\n        names = unknown()\n'
                 '    names = ("a.cu",)\n    g()\n    return {n: read(root / n) for n in names}',
                 False, id='nonlocal-rebinds-iterable'),
    pytest.param('NAMES = ("a.cu",)\nfrom other import *\nfor name in NAMES:\n    read(root / name)',
                 False, id='star-import-rebinds-iterable'),
    ('for name in ("a.cu", "missing.cu"):\n    read(root / name)', False),
    ('for name in ("a.cu", "../csrc/a.cu"):\n    read(root / name)', False),
    ('for name in ("a.cu", "/a.cu"):\n    read(root / name)', False),
    ('[read(root / name) for name, *rest in (("a.cu",),)]', False),
    ('for name in ("a.cu",):\n    read(root / name)\nread(root / unknown())', False),
])
def test_iterated_native_paths(evidence, tmp_path, reader, exact):
    owner = 'tests/test_reader.py'
    sources = {
        'a.cu': '#include "inc/first.cuh"\n',
        'parts/b.cu': '',
        'inc/first.cuh': '#include "second.cuh"\n',
        'inc/second.cuh': '',
        'unrelated.cu': '',
    }
    csrc = evidence.CSRC
    files = {csrc + name: contents for name, contents in sources.items()}
    files['pyproject.toml'] = ''
    files[owner] = ('from pathlib import Path\n'
                    'root = Path(__file__).resolve().parents[1] / "src" / "tessera" / "serving" / "csrc"\n'
                    + reader)
    for path, contents in files.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(contents)

    data = evidence.Evidence(tmp_path, sorted(files)).data(owner)
    names = sources.keys() - ({'unrelated.cu'} if exact else {'parts/b.cu'})
    assert data == {csrc + name for name in names}


def test_iterated_native_paths_follow_transitive_imports(native_inputs):
    graph, serving = native_inputs
    csrc = serving + 'csrc/'
    expected = {csrc + name for name in ('parts/producer.cu', 'helper.cuh', 'nested.cuh')}
    assert graph.data[serving + 'iterated.py'] == expected
    assert {file for file in graph.closure('tests/test_reader_closure.py') if file.startswith(csrc)} == expected


@pytest.mark.parametrize('module, expected', [
    ('__init__.py', set()),
    ('leaf.py', set()),
    ('loader.py', {'loader.cu', 'helper.cuh', 'nested.cuh'}),
    ('contract.py', {'runtime_contract.json', 'native.cu', 'stock.cu', 'helper.cuh', 'nested.cuh',
                     'loader.py', 'stock.py', 'leaf.py', 'activation.py', 'activation.cu', 'python_only.py'}),
])
def test_native_inputs_follow_readers(native_inputs, module, expected):
    graph, serving = native_inputs
    assert {Path(path).name for path in graph.data[serving + module]} == expected


def _generated_rules(path, kind):
    for statement in ast.parse((ROOT / path).read_text()).body:
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
            call = statement.value
            if isinstance(call.func, ast.Name) and call.func.id == kind:
                yield {field.arg: ast.literal_eval(field.value) for field in call.keywords}


def test_rdna_window_lanes_get_native_inputs_from_libraries():
    rules = _generated_rules('tests/BUILD.bazel', 'ts_py_test')
    lanes = [rule for rule in rules if rule['path'] == f'tests/{_RDNA_WINDOW_TEST}.py']
    assert {'torch', 'bytes'} <= {rule['lane'] for rule in lanes}
    assert not [(rule['name'], label) for rule in lanes for label in rule.get('data', ())
                if 'serving/csrc' in label]


def test_rdna_window_library_matches_loader_native_inputs():
    tests = _generated_rules('tests/BUILD.bazel', 'ts_py_library')
    sources = _generated_rules('src/tessera/BUILD.bazel', 'ts_py_library')
    test = next(rule for rule in tests if rule['name'] == f'{_RDNA_WINDOW_TEST}_lib')
    loader = next(rule for rule in sources if rule['name'] == 'rdna_window')
    assert '//src/tessera:files/serving/csrc' not in test['data'], test['name']
    expected = {f'//src/tessera:{label}' for label in loader['data'] if label.startswith('serving/csrc/')}
    assert expected
    assert {label for label in test['data'] if 'serving/csrc/' in label} == expected


def test_contract_loaders_and_leaf_closure(native_inputs):
    graph, serving = native_inputs
    loaders = {serving + loader for loader in ('loader.py', 'stock.py', 'leaf.py', 'activation.py', 'python_only.py')}
    assert loaders <= graph.data[serving + 'contract.py']
    assert loaders.isdisjoint(graph.reach(serving + 'contract.py'))
    assert serving + 'csrc/new_kernel.cu' not in graph.closure('tests/test_leaf.py')


def test_test_side_jit_source_includes_local_headers(native_inputs):
    graph, serving = native_inputs
    assert graph.data['tests/test_jit.py'] == {serving + 'csrc/' + name for name in
                                              ('loader.cu', 'helper.cuh', 'nested.cuh')}


def test_hip_include_uses_the_serving_include_directory(native_inputs):
    graph, serving = native_inputs
    csrc = serving + 'csrc/'
    assert graph.data['tests/test_hip.py'] == {
        'tests/kernel.hip', csrc + 'helper.cuh', csrc + 'nested.cuh'}


@pytest.mark.parametrize('source', ['csrc/missing.cu', 'csrc/../csrc/new_kernel.cu'])
def test_contract_sources_must_be_in_the_file_inventory(native_inputs, source):
    graph, serving = native_inputs
    evidence = graph.evidence
    contract = evidence.root / serving / 'runtime_contract.json'
    document = json.loads(contract.read_text())
    document['native_extensions'][0]['source'] = source
    contract.write_text(json.dumps(document))
    reread = type(evidence)(evidence.root, evidence.files)
    assert {name for name in reread.data(serving + 'contract.py') if not name.endswith('.py')} == {
        serving + 'runtime_contract.json', serving + 'csrc/stock.cu', serving + 'csrc/activation.cu'}


@pytest.mark.parametrize('owner', ['tools/wheel_inventory.py', 'tests/test_inventory.py'])
def test_package_inventory_includes_unreferenced_kernels(native_inputs, owner):
    graph, serving = native_inputs
    expected = {path for path in graph.evidence.files if path.startswith(serving) and not path.endswith('.py')}
    assert expected <= graph.data[owner]


def test_importorskip_resolves_literal_in_repo_modules_only(evidence, tmp_path):
    """Literal in-repo pytest.importorskip calls become Bazel deps; external
    packages and non-literal arguments do not (#2506)."""
    sources = {
        'pyproject.toml': '',
        'src/tessera/__init__.py': '',
        'src/tessera/sample_export.py': '',
        'src/tessera/sample_stock.py': '',
        'src/tessera/sample_alphabet.py': '',
        'src/tessera/sample_fused.py': '',
        'tests/test_attr.py': (
            'import pytest\n'
            'pytest.importorskip("tessera.sample_export")\n'
            'pytest.importorskip("nonexistent_ext_pkg")\n'
        ),
        'tests/test_direct.py': (
            'from pytest import importorskip\n'
            'importorskip("tessera.sample_stock", reason="optional")\n'
            'importorskip("triton")\n'
        ),
        'tests/test_keyword.py': (
            'import pytest\n'
            'pytest.importorskip(modname="tessera.sample_alphabet")\n'
        ),
        'tests/test_mapped.py': (
            'import pytest\n'
            'map(pytest.importorskip, ("tessera.sample_export", "tessera.sample_fused", "nonexistent_ext_pkg"))\n'
        ),
        'tests/test_nonliteral.py': (
            'import pytest\n'
            'def load(pkg, suffix):\n'
            '    pytest.importorskip(pkg)\n'
            '    pytest.importorskip("tessera." + suffix)\n'
            '    pytest.importorskip(f"tessera.{suffix}")\n'
        ),
        'tests/test_external.py': (
            'import pytest\n'
            'pytest.importorskip("nonexistent_ext_pkg")\n'
            'pytest.importorskip("vllm")\n'
        ),
    }
    for relative, text in sources.items():
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    indexed = evidence.Evidence(tmp_path, sorted(sources))
    assert indexed.edges('tests/test_attr.py') == {'src/tessera/__init__.py', 'src/tessera/sample_export.py'}
    assert indexed.edges('tests/test_direct.py') == {'src/tessera/__init__.py', 'src/tessera/sample_stock.py'}
    assert indexed.edges('tests/test_keyword.py') == {'src/tessera/__init__.py', 'src/tessera/sample_alphabet.py'}
    assert indexed.edges('tests/test_mapped.py') == {
        'src/tessera/__init__.py', 'src/tessera/sample_export.py', 'src/tessera/sample_fused.py'}
    assert indexed.edges('tests/test_nonliteral.py') == set()
    assert indexed.edges('tests/test_external.py') == set()
    assert evidence.named_imports(ast.parse('pytest.importorskip(pkg)')) == set()



def test_a_relative_importer_constant_names_every_module_it_can_reach(evidence, tmp_path):
    """import_module('.x', package) with a computed package can load any module whose
    name ends in .x: each one is a dependency, and a name that ends no module fails
    generation by file (#2591)."""
    sources = {
        'pyproject.toml': '',
        'src/tessera/__init__.py': '',
        'src/tessera/probe_twin.py': '',
        'src/tessera/probe_pkg/__init__.py': '',
        'src/tessera/probe_pkg/probe_twin.py': '',
        'src/tessera/probe_pkg/probe_leaf.py': '',
        'src/tessera/probe_parts.py': (
            'from importlib import import_module\n'
            'package = __name__ + "_siblings"\n'
            'import_module(".probe_twin", package)\n'
            'import_module("..probe_pkg.probe_leaf", package)\n'
        ),
        'src/tessera/probe_missing.py': 'from importlib import import_module\nimport_module(".probe_absent", __name__)\n',
    }
    for relative, text in sources.items():
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    indexed = evidence.Evidence(tmp_path, sorted(sources))
    assert indexed.edges('src/tessera/probe_parts.py') == {
        'src/tessera/__init__.py', 'src/tessera/probe_twin.py', 'src/tessera/probe_pkg/__init__.py',
        'src/tessera/probe_pkg/probe_twin.py', 'src/tessera/probe_pkg/probe_leaf.py'}
    with pytest.raises(ValueError, match=r"src/tessera/probe_missing\.py imports '\.probe_absent'"):
        indexed.edges('src/tessera/probe_missing.py')

def test_serving_moe_route_support_declares_importorskip_tessera_deps():
    """Generated Bazel rules declare in-repo Tessera modules loaded via pytest.importorskip (#2506)."""
    libraries = {rule['name']: rule for rule in _generated_rules('tests/BUILD.bazel', 'ts_py_library')}
    moe_deps = set(libraries['serving_moe_route_support'].get('deps', ()))
    assert {'//src/tessera:alphabet', '//src/tessera:export',
            '//src/tessera:fused', '//src/tessera:stock'} <= moe_deps
    nvfp4_deps = set(libraries['test_bench_routed_load_nvfp4_lib'].get('deps', ()))
    assert {'//src/tessera:alphabet', '//src/tessera:export', '//src/tessera:fused'} <= nvfp4_deps


def _bazel_rules():
    """{label: (deps, data)} for every rule the committed BUILD files declare."""
    rules = {}
    builds = subprocess.run(['git', 'ls-files', '*BUILD.bazel'], cwd=ROOT, text=True,
                            capture_output=True, check=True).stdout.split()
    for build in builds:
        package = str(Path(build).parent).removeprefix('.')
        absolute = lambda label: label if label.startswith('//') else f'//{package}:{label.lstrip(":")}'
        for statement in ast.parse((ROOT / build).read_text()).body:
            call = getattr(statement, 'value', None)
            fields = {field.arg: field.value for field in getattr(call, 'keywords', ())}
            if isinstance(call, ast.Call) and isinstance(fields.get('name'), ast.Constant):
                labels = lambda key: {absolute(item.value) for item in getattr(fields.get(key), 'elts', ())
                                      if isinstance(item, ast.Constant)}
                rules[absolute(fields['name'].value)] = labels('deps'), labels('data')
    return rules


def test_a_table_sliced_into_test_arguments_is_no_shared_test_input():
    """build_files.py passes each test its slice of these tables as arguments, so
    an edit reruns only the tests whose slice moved. A shared test dep that
    carries a table reruns every test (#2862)."""
    build_files = _load('build_files', 'tools/bazel/build_files.py')
    sliced = {'//' + path.replace('/', ':', 1)
              for path in (build_files.BUDGET, build_files.DURATIONS, build_files.QUARANTINE)}
    rules = _bazel_rules()
    assert sliced <= set().union(*(data for _, data in rules.values()))
    names = {}
    for path in ('tools/bazel/lanes.bzl', 'tools/bazel/python.bzl'):
        names |= {target.id: node.value for node in ast.parse((ROOT / path).read_text()).body
                  if isinstance(node, ast.Assign) for target in node.targets}
    stack = [ast.literal_eval(names[item.id] if isinstance(item, ast.Name) else item)
             for item in names['_TEST_DEPS'].elts]
    seen, shared = set(), set()
    while stack:
        label = stack.pop()
        if label not in seen and label in rules:
            seen.add(label)
            stack += rules[label][0]
            shared |= rules[label][1]
    assert '//tools/bazel:runner' in seen
    assert not shared & sliced


def test_quarantine_admits_only_the_generated_test_build(tmp_path):
    build = _load('build_files', 'tools/bazel/build_files.py')
    select = _load('gate_select', 'tools/ci/gate_select.py')
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    for name in (build.BUDGET, build.DURATIONS, build.QUARANTINE, build.FLAKY, *build.REQUIREMENTS.values(),
                 build.CONTRACT, 'tools/bazel/test_inputs.bzl', 'pyproject.toml'):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    for package in build.PACKAGES:
        (tmp_path / package).mkdir(exist_ok=True, parents=True)
    (tmp_path / build.FLAKY).write_text('{}')
    (tmp_path / build.QUARANTINE).write_text(json.dumps({'lanes': {'torch': [], 'bytes': []}, 'issues': {}}))
    (tmp_path / 'tests/conftest.py').touch()
    (tmp_path / 'tests/test_one.py').write_text('def test_one(): pass')
    args = ['--root', str(tmp_path)]
    build.main(args)
    subprocess.run(['git', 'add', '.'], cwd=tmp_path, check=True)
    node = 'tests/test_one.py::test_one'
    (tmp_path / build.QUARANTINE).write_text(json.dumps({'lanes': {'torch': [node], 'bytes': []}, 'issues': {node: 1}}))
    with pytest.raises(SystemExit):
        build.main([*args, '--check'])
    build.main(args)
    entries = select.exclusion_entries(json.loads((tmp_path / build.QUARANTINE).read_text()))
    changed = [build.QUARANTINE, 'tests/BUILD.bazel']
    assert build.main([*args, '--check']) == 0
    select.quarantine_policy(entries, [], changed, root=tmp_path)
    with (tmp_path / 'tests/BUILD.bazel').open('a') as output:
        output.write('# hand edit\n')
    with pytest.raises(ValueError, match='generated'):
        select.quarantine_policy(entries, [], changed, root=tmp_path)
