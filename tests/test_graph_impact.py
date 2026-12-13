"""Test the merge-base comparison and the replay of test selection (#1588)."""
import hashlib
import importlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def tessera():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str((ROOT / 'tools/ci/graph_impact_tessera.py').parent))
        yield importlib.import_module('graph_impact_tessera')


@pytest.fixture(scope='module')
def head(tessera):
    return tessera.measure_tree(ROOT)


def _paired_measure(pipe, measure, args):
    with pipe:
        pipe.send('ready')
        assert pipe.poll(60) and pipe.recv() == 'ready', 'the other measurement never started'
        return measure(*args)


def _init_probe_repo(tessera, root, files):
    for rel, content in {tessera.graph.CONFTEST: '', 'pyproject.toml': '', **files}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    git = tessera._git
    git(root, 'init', '-q')
    git(root, 'config', 'core.quotePath', 'true')
    baseline = root / tessera.BASELINE
    baseline.parent.mkdir(parents=True, exist_ok=True)
    baseline.write_text(json.dumps(tessera.core.baseline_record(tessera.measure_tree(root))))
    git(root, 'add', '.')
    git(root, '-c', 'user.name=Test', '-c', 'user.email=test@localhost', 'commit', '-qm', 'base')


def test_check_measures_both_trees_together(tessera, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tessera, 'ROOT', tmp_path)
    _init_probe_repo(tessera, tmp_path, {'tests/test_probe.py': 'def test_probe(): pass\n',
                                         'tools/probe_helper.py': 'VALUE = 1\n'})
    (tmp_path / 'tests/test_probe.py').write_text('import probe_helper\n')
    base = tessera.measure_commit(tmp_path, 'HEAD')
    live = tessera.measure_tree(tmp_path)
    assert base['reach'] != live['reach']

    def unavailable(**kwargs):
        raise PermissionError('process pool unavailable')

    monkeypatch.setattr(tessera, 'ProcessPoolExecutor', lambda **_: pytest.fail('unexpected pool'), raising=False)
    expected = tessera.check(tmp_path, 'HEAD', live)
    output = capsys.readouterr()
    assert expected == 1

    monkeypatch.setattr(tessera, 'ProcessPoolExecutor', unavailable)
    args = ['check', '--base', 'HEAD']
    assert tessera.main(args) == expected
    assert capsys.readouterr() == output

    jobs = {}
    context = multiprocessing.get_context('spawn')
    left, right = context.Pipe()
    peers = iter((left, right))

    class Pool(ProcessPoolExecutor):
        def __init__(self, max_workers):
            super().__init__(max_workers, mp_context=context)

        def submit(self, measure, *args):
            jobs[measure] = super().submit(_paired_measure, next(peers), measure, args)
            return jobs[measure]

    monkeypatch.setattr(tessera, 'ProcessPoolExecutor', Pool)
    with left, right:
        assert tessera.main(args) == expected
    assert capsys.readouterr() == output
    assert set(jobs) == {tessera.measure_tree, tessera.measure_commit}, 'check measured both trees serially'
    assert jobs[tessera.measure_tree].result() == live
    assert jobs[tessera.measure_commit].result() == base


def test_measure_commit_preserves_quoted_paths(tessera, tmp_path):
    _init_probe_repo(tessera, tmp_path, {
        'tools/caf\u00e9_helper.py': 'VALUE = 1\n',
        'tests/test_caf\u00e9.py': 'import caf\u00e9_helper\n',
    })
    live = tessera.measure_tree(tmp_path)
    base = tessera.measure_commit(tmp_path, 'HEAD')
    assert base == live
    assert base['reach'] == {'tests/test_caf\u00e9.py': ['tools/caf\u00e9_helper.py']}
    assert base['loc'] == {'tools/caf\u00e9_helper.py': 1}
    assert tessera.check(tmp_path, 'HEAD', live) == 0


@pytest.mark.parametrize('test_path', ['tests/test_space probe.py', 'tests/test_caf\u00e9.py'])
def test_check_enforces_reach_budget_for_spaced_and_quoted_tests(tessera, tmp_path, capsys, test_path):
    _init_probe_repo(tessera, tmp_path, {
        'tools/probe_dir/helper.py': 'VALUE = 1\n',
        test_path: 'def test_probe(): pass\n',
    })
    (tmp_path / test_path).write_text(
        'from pathlib import Path\n'
        'def test_probe():\n'
        '    return list((Path(__file__).resolve().parents[1] / "tools/probe_dir").iterdir())\n'
    )
    code = tessera.check(tmp_path, 'HEAD', tessera.measure_tree(tmp_path))
    captured = capsys.readouterr()
    assert code == 1
    assert 'new tests 0' in captured.out
    assert f'{test_path} reach 1 exceeds budget 0' in captured.err


@pytest.mark.parametrize(('diff', 'why', 'selected'), [
    ('src/tessera/BUILD.bazel\nsrc/example.py', 'graph', 2),
    ('tests/BUILD.bazel\nsrc/example.py', 'graph', 2),
    ('tools/ci/full_shard_plan.py\nsrc/example.py', 'global', 3),
    ('tools/bazel/test_inputs.bzl\nsrc/example.py', 'graph', 2),
    ('tests/BUILD.bazel', 'graph', 0),
    ('rules/example.bzl', 'graph', 0),
    ('notes/renamed BUILD.bazel\nsrc/example.py', 'graph', 2),
    ('BUILD.bazel\nsrc/example.py', 'global', 3),
    ('tools/bazel/build_files.py\nsrc/example.py', 'global', 3),
    ('tools/ci/remote_gate.py\nsrc/example.py', 'global', 3),
])
def test_replay_uses_the_gate_fallback_for_each_merge(tessera, monkeypatch, diff, why, selected):
    from gate_fallback import fallback_files

    def git(root, command, *args):
        if command == 'log':
            return 'merge'
        return diff.replace('\n', '\0') + '\0' if '-z' in args else diff

    monkeypatch.setattr(tessera, '_git', git)
    live = {'test_count': 3, 'selectors': {'src/example.py': ['a', 'b']}}
    row, = tessera.replay(ROOT, live, 1)['rows']
    assert (row['why'], row['selected']) == (why, selected)
    assert bool(fallback_files(diff.splitlines())) == (row['why'] == 'global')


def test_the_vendored_core_is_the_recorded_copy():
    recorded = (ROOT / 'tools/ci/graph_impact.sha256').read_text().split()[0]
    assert hashlib.sha256((ROOT / 'tools/ci/graph_impact.py').read_bytes()).hexdigest() == recorded


def test_no_figure_regresses_past_the_baseline(tessera, head):
    baseline = tessera.comparison_baseline(json.loads((ROOT / tessera.BASELINE).read_text()), head, head)
    assert tessera.core.regressions(head, baseline) == []


def test_the_baseline_records_every_gain(tessera, head):
    baseline = tessera.comparison_baseline(json.loads((ROOT / tessera.BASELINE).read_text()), head, head)
    assert tessera.core.stale_entries(head, baseline) == []


def test_every_test_is_in_its_bazel_package(head):
    assert set(head['test_packages'].values()) == {'tests'}


@pytest.mark.parametrize('modules', [
    ('tessera/encode.py', 'tessera/lut_fused.py', 'tessera/tcq_fused.py'),
    ('tessera/serving/config.py', 'tessera/serving/mtp_draft_lifetime.py', 'tessera/serving/projection_routes.py'),
])
def test_modules_have_separate_bazel_libraries(head, modules):
    singletons = {row[0].removeprefix('src/') for row in head['components'] if len(row) == 1}
    missing = [name for name in modules if name not in singletons]
    assert not missing, f"Expected singleton SCCs for {', '.join(missing)}"


def test_export_and_producer_modules_have_no_import_cycle(head):
    modules = {
        'activation_source', 'cached_unit', 'control', 'encoder_identity', 'export',
        'hessian_capture', 'linear_encoding', 'slicing', 'tensor_digest',
        'unit_artifact', 'unit_codec', 'unit_types', 'wire_recipes'}
    for component in head['components']:
        for path in map(Path, component):
            if path.parent.parts == ('src', 'tessera') and path.stem in modules:
                assert len(component) == 1, f"import cycle: {', '.join(component)}"
                modules.remove(path.stem)
    assert not modules, f"missing graph nodes: {sorted(modules)}"


def test_tessera_source_has_no_import_cycles(head):
    cycles = sorted(sorted(component) for component in head['components']
                    if len(component) > 1 and any(path.startswith('src/tessera/') for path in component))
    assert not cycles, f"Unexpected src/tessera import cycles: {cycles}"


def test_conftest_reach_is_a_ratcheted_edge_group(head):
    """A new source module in conftest's reach puts it under every test."""
    group = head['edge_groups']['conftest_source']
    assert group and all(edge.startswith('tests/conftest.py -> ') for edge in group)


def test_core_import_boundaries(head):
    init = 'src/tessera/__init__.py'
    grammar = 'src/tessera/grammar.py'
    for module in (init, grammar):
        assert [module] in head['components'], f'{module} must be a singleton import component'
    assert not any(source == init and target.startswith('src/tessera/') for source, target in head['edges'])
    assert [grammar, 'src/tessera/alphabet.py'] not in head['edges']


def test_the_change_does_not_deepen_the_graph(tessera, head, capsys):
    """base -> head, with the merge base GRAPH_IMPACT_BASE or origin/master names."""
    base = tessera.merge_base(ROOT, os.environ.get('GRAPH_IMPACT_BASE'))
    if base is None:
        pytest.skip('no merge base in this checkout; the baseline figures above still hold')
    code = tessera.check(ROOT, base, head)
    summary = capsys.readouterr().out
    print(summary)
    assert summary.startswith('U ')
    assert code == 0


def test_test_to_test_edges_are_strict(tessera):
    assert json.loads((ROOT / tessera.BASELINE).read_text()).get('test_to_test', 'strict') == 'strict'


def test_the_baseline_stores_no_edge_list(tessera):
    """New edges are judged by the base revision's graph against the head's. An
    edge list stored in the baseline goes stale when master gains edges through
    other merges (TL3 #464), and then edges already on master read as new."""
    baseline = json.loads((ROOT / tessera.BASELINE).read_text())
    assert 'edge_groups' not in baseline


def test_new_edges_are_judged_against_the_base_revision(tessera):
    core = tessera.core
    base = core.measure({'tests/test_a.py': {'src/x.py'}}, {('tests/test_a.py', 'src/x.py')})
    head = core.measure({'tests/test_a.py': {'src/x.py'}, 'tests/test_b.py': {'src/x.py'}},
                        {('tests/test_a.py', 'src/x.py'), ('tests/test_b.py', 'tests/test_a.py')})
    base['edge_groups']['conftest_source'] = ['tests/conftest.py -> src/x.py']
    head['edge_groups']['conftest_source'] = ['tests/conftest.py -> src/x.py', 'tests/conftest.py -> src/y.py']
    stored = {'schema': core.SCHEMA, 'figures': {}, 'tolerances': {}, 'reach_budget': 10}
    compared = tessera.comparison_baseline(stored, base, head)
    assert sorted(core.regressions(head, compared)) == ['new conftest_source edge: tests/conftest.py -> src/y.py',
                                                        'new test_to_test edge: tests/test_b.py -> tests/test_a.py']
    assert core.stale_entries(head, compared) == []



def test_strict_mode_refuses_a_new_test_edge_and_accepts_a_removed_one(tessera):
    core = tessera.core
    def graph(*test_edges):
        return core.measure({'tests/test_a.py': {'src/x.py'}, 'tests/test_b.py': {'src/x.py'}},
                            {('tests/test_a.py', 'src/x.py'), ('tests/test_b.py', 'src/x.py'), *test_edges})
    base = graph(('tests/test_b.py', 'tests/test_a.py'))
    stored = {'schema': core.SCHEMA, 'figures': {}, 'tolerances': {}, 'reach_budget': 10, 'test_to_test': 'strict'}
    assert core.compare(base, graph(), stored) == []
    assert 'new test_to_test edge: tests/test_a.py -> tests/test_b.py' in core.compare(
        base, graph(('tests/test_a.py', 'tests/test_b.py')), stored)


def test_fanout_is_judged_as_a_count_of_test_to_source_pairs(tessera):
    """A test that gains a source while a removed test drops it is no growth."""
    core = tessera.core
    def graph(tests):
        return core.measure(tests, {(test, source) for test, sources in tests.items() for source in sources},
                            {'tools/hub.py': 1, 'tools/old.py': 1})
    base = graph({'tests/test_a.py': {'tools/old.py'}, 'tests/test_b.py': set(), 'tests/test_gone.py': {'tools/hub.py'}})
    stored = {'schema': core.SCHEMA, 'figures': {}, 'tolerances': {}, 'reach_budget': 10}
    def fanout(tests):
        return [error for error in core.compare(base, graph(tests), stored) if 'fanout' in error]
    assert fanout({'tests/test_a.py': {'tools/old.py'}, 'tests/test_b.py': {'tools/hub.py'}}) == []
    assert 'tools/hub.py +1' in ' '.join(fanout({'tests/test_a.py': {'tools/old.py'}, 'tests/test_b.py': {'tools/hub.py'},
                                                 'tests/test_gone.py': {'tools/hub.py'}}))
    # A new test is judged by its reach budget alone (#2745): a -> old moves to the hub while new test c takes old.
    base = graph({'tests/test_a.py': {'tools/old.py'}, 'tests/test_b.py': {'tools/hub.py'}})
    moved = {'tests/test_a.py': {'tools/hub.py'}, 'tests/test_b.py': {'tools/hub.py'}}
    assert core.compare(base, graph({**moved, 'tests/test_c.py': {'tools/old.py'}}), stored) == []
    over = core.compare(base, graph({**moved, 'tests/test_c.py': {'tools/hub.py', 'tools/old.py'}}), stored)
    assert [error.split(' (')[0] for error in over] == ['tests/test_c.py reach 2 exceeds budget 1']
    # The tests that remain still fail on their own growth, with a new test or without one.
    for new in ({}, {'tests/test_c.py': {'tools/old.py'}}):
        assert 'tools/hub.py +1' in ' '.join(fanout({**moved, 'tests/test_a.py': {'tools/hub.py', 'tools/old.py'}, **new}))

_PROMOTION = ('serving/route', 'src/staged')


def _stage_graph(core, *extra_edges, missing_peer=None, extra_sources=()):
    tests = ('tests/stage', 'tests/route', 'tests/program', 'tests/unrelated')
    edges = {
        *((test, 'src/peer') for test in tests if test != missing_peer),
        *((test, 'tests/conftest') for test in tests),
        ('tests/stage', 'src/staged'), ('src/staged', 'src/helper'), ('tests/stage', 'src/leaf'),
        ('tests/route', 'serving/route'), ('tests/unrelated', 'experiments/harness'),
        ('tests/unrelated', 'src/hub'), ('tools/cli', 'src/hub'), ('src/hub', 'src/wired'),
        ('tests/unrelated', 'src/staged_other'), *extra_edges,
    }
    # The program test launches the caller. The launch is outside the import graph.
    paths = edges | {('tests/program', 'serving/route')}
    sources = {node for edge in paths for node in edge if not node.startswith('tests/')} | set(extra_sources)

    def reach(start):
        seen = {start}
        while more := {b for a, b in paths if a in seen} - seen:
            seen.update(more)
        return seen & sources

    graph = core.measure({t: reach(t) for t in tests}, edges, dict.fromkeys(sources, 1),
                         test_packages={t: t for t in tests})
    graph['path_edges'] = sorted(paths)
    graph['edge_groups']['conftest_source'] = [f'tests/conftest -> {p}' for p in sorted(reach('tests/conftest'))]
    return graph


@pytest.mark.parametrize('harness', [False, True], ids=['production', 'experiment-consumer'])
def test_promote_a_staged_chain_with_a_program_consumer(tessera, harness):
    core = tessera.core
    before = [('experiments/harness', 'src/staged'), ('experiments/harness', 'src/leaf')] if harness else []
    base = _stage_graph(core, *before)
    head = _stage_graph(core, *before, _PROMOTION, ('src/helper', 'src/leaf'), ('src/helper', 'src/new'))
    options = {'non_production_sources': tessera.non_production_sources(base, head)} if harness else {}
    baseline = core.baseline_record(base)
    assert core.compare(base, head, baseline, changed_tests=head['reach'], **options) == []
    assert core.promoted_sources(base, head, **options) == dict.fromkeys(('src/staged', 'src/helper', 'src/leaf'), 'src')
    assert core.promoted_sources(None, head, **options) == {}
    summary = core.summary(base, head, baseline['reach_budget'], **options)
    fraction = '100%' if harness else '75%'
    assert f'1 new sources inherit src fan-out {fraction}' in summary
    assert f'3 staged sources promoted into src fan-out {fraction}' in summary


@pytest.mark.parametrize(('entries', 'base_sources', 'bad_edge'), [
    ((('src/hub', 'lib/shim'),), (), ('lib/shim', 'src/staged')),
    ((('tools/dummy', 'src/staged'),), (), ('src/staged', 'src/staged_other')),
    ((('tools/dummy', 'src/staged'),), ('tools/dummy',), ('src/staged', 'src/staged_other')),
    ((_PROMOTION,), (), ('src/staged', 'src/staged_other')),
    ((_PROMOTION, ('src/helper', 'src/new')), (), ('src/new', 'src/leaf')),
    ((_PROMOTION, ('other/route', 'src/leaf')), (), ('src/staged', 'src/staged_other')),
], ids=['new-shim', 'new-unused-caller', 'existing-unused-caller', 'old-stage-consumer',
        'new-intermediate', 'unrelated-entry'])
def test_gained_consumers_must_reach_a_base_importer_of_this_source(tessera, entries, base_sources, bad_edge):
    core = tessera.core
    before = [('tests/unrelated', 'lib/peer'), ('tests/stage', 'other/route')]
    base = _stage_graph(core, *before, extra_sources=base_sources)
    head = _stage_graph(core, *before, *entries, bad_edge, extra_sources=base_sources)
    errors = core.compare(base, head, core.baseline_record(base))
    edge = ' -> '.join(bad_edge)
    assert any(e.startswith('existing source fanout grew:') and edge in e for e in errors), f'gate accepted {edge}: {errors}'
    assert any(e.startswith('existing test reach grew:') and edge in e for e in errors)
    assert bad_edge[1] not in core.promoted_sources(base, head)


def test_promotion_requires_the_entry_caller_in_measured_test_reach(tessera):
    core = tessera.core
    caller, staged = _PROMOTION
    imports = {'tests/route': {caller, 'src/peer'}, 'tests/scan': {'src/x', 'src/peer'},
               'tests/other': {staged, 'src/peer'}}
    edges = {(test, source) for test, sources in imports.items() for source in sources}
    edges.update({('tools/a', caller), ('tools/cli', 'src/x')})
    # tests/scan reads tools/a as data, so its reach stops before tools/a's imports.
    reach = {**imports, 'tests/scan': imports['tests/scan'] | {'tools/a'}}
    base = core.measure(reach, edges)
    baseline = core.baseline_record(base)
    route_reach = {**reach, 'tests/route': reach['tests/route'] | {staged}}
    entry = core.measure(route_reach, edges | {_PROMOTION})
    assert core.compare(base, entry, baseline) == []
    assert core.promoted_sources(base, entry) == {staged: 'src'}

    head = core.measure({**route_reach, 'tests/scan': reach['tests/scan'] | {staged}},
                        edges | {_PROMOTION, ('src/x', staged)})
    errors = core.compare(base, head, baseline)
    edge = 'src/x -> src/staged'
    assert any(e.startswith('existing source fanout grew:') and edge in e for e in errors), (
        f'gate accepted {edge} although tests/scan never reached serving/route in the base: {errors}')
    assert any(e.startswith('existing test reach grew:') and 'tests/scan +1' in e and edge in e for e in errors)
    assert core.promoted_sources(base, head) == {}


@pytest.mark.parametrize('caller_access', ['import', 'program', 'data', 'test_data', 'both'])
def test_promotion_requires_import_or_program_reach(tessera, tmp_path, caller_access):
    caller, staged = 'tools/routes/entry.py', 'tools/stage/staged.py'
    test, peer = 'tests/test_route.py', 'tools/stage/peer.py'
    files = {
        tessera.graph.CONFTEST: '', 'pyproject.toml': '',
        test: 'from stage import peer, consumer\n',
        'tests/test_stage.py': 'from stage import staged, peer\n',
        caller: '', staged: '', peer: '', 'tools/stage/consumer.py': '',
    }
    if caller_access in {'import', 'both'}:
        files[test] += 'import routes.entry\n'
    if caller_access == 'program':
        files['tools/stage/consumer.py'] = 'import runpy\nrunpy.run_path("tools/routes/entry.py")\n'
    if caller_access in {'data', 'both'}:
        files['tools/stage/consumer.py'] = 'from pathlib import Path\nPath("tools/routes/entry.py").read_text()\n'
    if caller_access == 'test_data':
        files['tools/stage/consumer.py'] = (
            'def entry(path):\n    return path.with_name("entry.py").read_text()\n'
        )
    for name, source in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)

    built = tessera.graph.Graph(tessera.evidence.Evidence(tmp_path, list(files)))
    assert (caller in built.data['tools/stage/consumer.py']) == (caller_access in {'data', 'both'})
    assert (caller in built.test_data(test)) == (caller_access == 'test_data')
    base = tessera.measure_tree(tmp_path, list(files))
    assert caller in base['reach'][test] and staged not in base['reach'][test]
    (tmp_path / caller).write_text('import stage.staged\n')
    if caller_access in {'data', 'test_data'}:
        (tmp_path / 'tools/stage/consumer.py').write_text(
            files['tools/stage/consumer.py'] + 'import stage.staged\n')
    head = tessera.measure_tree(tmp_path, list(files))
    assert staged in head['reach'][test]

    core = tessera.core
    data_only = caller_access in {'data', 'test_data'}
    errors = core.compare(base, head, core.baseline_record(base))
    if data_only:
        assert any(error.startswith('existing source fanout grew:') for error in errors), errors
        assert any(error.startswith('existing test reach grew:') for error in errors), errors
    else:
        assert errors == []
    assert core.promoted_sources(base, head) == ({} if data_only else {staged: 'tools/stage'})
    assert base['data_only_reach'] == ({test: [caller]} if data_only else {})
    assert test in base['selectors'][caller]


@pytest.mark.parametrize('entries', [None, {'test': 'source'}, {'test': [1]},
                                     {'other': ['source']}, {'test': ['outside']}])
def test_core_refuses_invalid_data_only_reach(tessera, entries):
    core = tessera.core
    live = core.measure({'test': {'source'}}, set())
    baseline = core.baseline_record(live)
    assert core.compare(live, live, baseline) == []
    malformed = dict(live, data_only_reach=entries)
    for base, head in ((malformed, live), (live, malformed)):
        with pytest.raises(ValueError, match='data_only_reach'):
            core.compare(base, head, baseline)


@pytest.mark.parametrize('diff_source', ['argument', 'measurement', 'accepted-test-edge'])
def test_summary_reports_only_structural_promotions(tessera, tmp_path, capsys, diff_source):
    core = tessera.core
    base = _stage_graph(core)
    head = _stage_graph(core, _PROMOTION)
    baseline = core.baseline_record(base)
    path = tmp_path / 'baseline.json'
    path.write_text(json.dumps(baseline))
    changed = ['tests/route']
    assert core.check(base, head, path, changed_tests=changed) == 0
    assert '2 staged sources promoted' in capsys.readouterr().out

    options = {}
    if diff_source == 'accepted-test-edge':
        head['edge_groups']['test_to_test'] = [' -> '.join(_PROMOTION)]
        options['test_to_test'] = 'reach'
    elif diff_source == 'measurement':
        head['edge_diff'] = core.diff_edges(base, base)
    else:
        head['edge_diff'] = core.diff_edges(base, head)
        options['edge_diff'] = core.diff_edges(base, base)
    assert core.check(base, head, path, changed_tests=changed, **options) == 1
    output = capsys.readouterr()
    assert 'tests/route reach 4 exceeds budget 2' in output.err
    assert 'staged sources promoted' not in output.out
    assert core.summary(base, head, baseline['reach_budget'], **options) == output.out.strip()


@pytest.mark.parametrize(('bad_edge', 'other_edges', 'promoted'), [
    (('serving/route', 'src/wired'), (), ()),
    (('src/hub', 'src/staged'), (), ()),
    (('tests/unrelated', 'src/staged'), (), ()),
    (('tests/unrelated', 'src/staged'), (_PROMOTION,), ()),
    (('src/hub', 'src/helper'), (_PROMOTION,), ('src/staged',)),
    (('src/staged_other', 'src/staged'), (_PROMOTION,), ()),
    (('experiments/harness', 'src/staged'), (), ()),
    (('tests/conftest', 'src/staged'), (_PROMOTION,), ()),
], ids=['already-wired', 'same-package-hub', 'test', 'extra-test', 'extra-hub',
        'unrelated-staged', 'experiment-only', 'conftest'])
def test_promotion_refuses_unrelated_growth(tessera, bad_edge, other_edges, promoted):
    core = tessera.core
    base = _stage_graph(core)
    head = _stage_graph(core, bad_edge, *other_edges)
    options = {'non_production_sources': {'experiments/harness'}}
    errors = core.compare(base, head, core.baseline_record(base), **options)
    edge = ' -> '.join(bad_edge)
    assert any(e.startswith('existing source fanout grew:') and edge in e for e in errors)
    assert any(e.startswith('existing test reach grew:') and edge in e for e in errors)
    if bad_edge[0] == 'tests/conftest':
        assert f'new conftest_source edge: {edge}' in errors
    assert core.promoted_sources(base, head, **options) == dict.fromkeys(promoted, 'src')


def test_a_single_package_cannot_promote_a_staged_source(tessera):
    core = tessera.core
    tests = {'a': {'pkg/used', 'pkg/peer'}, 'b': {'pkg/other', 'pkg/peer'}}
    edges = {(t, s) for t, sources in tests.items() for s in sources}
    base = core.measure(tests, edges)
    head = core.measure({**tests, 'b': tests['b'] | {'pkg/used'}}, edges | {('pkg/other', 'pkg/used')})
    assert any('pkg/other -> pkg/used' in e for e in core.compare(base, head, core.baseline_record(base)))
    assert core.promoted_sources(base, head) == {}


def test_promoted_sources_give_an_existing_consumer_no_reach_budget(tessera):
    core = tessera.core
    base = _stage_graph(core)
    head = _stage_graph(core, _PROMOTION, ('tests/stage', 'src/wired'))
    errors = core.compare(base, head, core.baseline_record(base), changed_tests=['tests/stage'])
    assert any(e.startswith('tests/stage reach 5 exceeds budget 4') for e in errors)
    assert any(e.startswith('existing source fanout grew: src/wired +1;') for e in errors)
    assert any(e.startswith('existing test reach grew: tests/stage +1;') for e in errors)
    assert core.promoted_sources(base, head) == dict.fromkeys(('src/staged', 'src/helper'), 'src')


def test_promotion_requires_a_peer_that_reached_every_head_consumer_in_base(tessera):
    core = tessera.core
    base = _stage_graph(core, missing_peer='tests/program')
    head = _stage_graph(core, _PROMOTION, missing_peer='tests/program')
    assert any('src/staged +2' in e for e in core.compare(base, head, core.baseline_record(base)))
    assert core.promoted_sources(base, head) == {}


_LOADS_A_TOOL = '''import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a():
    assert _load('helper').X
'''


def test_a_relative_root_reads_the_same_graph(tessera, tmp_path, monkeypatch):
    """A path the code resolves (Path(__file__).resolve()) is absolute; the
    evidence must place it under a relative root as under an absolute one."""
    repo = tmp_path / 'repo'
    (repo / 'tests').mkdir(parents=True)
    (repo / 'tools').mkdir()
    (repo / 'pyproject.toml').write_text('[project]\nname = "x"\n')
    (repo / 'tools/helper.py').write_text('X = 1\n')
    (repo / 'tests/test_a.py').write_text(_LOADS_A_TOOL)
    files = ['pyproject.toml', 'tools/helper.py', 'tests/test_a.py']
    monkeypatch.chdir(tmp_path)
    edges = [tessera.graph.Graph(tessera.evidence.Evidence(root, files)).edges.get('tests/test_a.py')
             for root in (Path('repo'), repo)]
    assert edges == [{'tools/helper.py'}, {'tools/helper.py'}]


def test_a_package_function_import_is_an_edge_of_its_callers_not_its_submodules(tessera, tmp_path):
    """Importing a.b runs a's body, never a's functions: a plugin hook that
    imports the stack inside a package's __init__ must not join every
    submodule to it in one cycle. A module that holds the package needs it."""
    sources = {
        'tools/plug/__init__.py': 'def register():\n    from .stack import X\n',
        'tools/plug/leaf.py': 'Y = 1\n',
        'tools/plug/stack.py': 'from .leaf import Y\nX = Y\n',
        'tests/test_leaf.py': 'from plug.leaf import Y\n',
        'tests/test_hook.py': 'from plug import register\n',
        'tests/test_child.py': 'from plug import leaf\n',
    }
    for path, text in {**sources, 'pyproject.toml': '[project]\nname = "x"\n'}.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    built = tessera.graph.Graph(tessera.evidence.Evidence(tmp_path, sorted(sources) + ['pyproject.toml']))
    assert 'tools/plug/stack.py' not in built.reach('tests/test_leaf.py')
    assert 'tools/plug/stack.py' not in built.reach('tests/test_child.py')
    assert 'tools/plug/stack.py' in built.reach('tests/test_hook.py')
    assert max(map(len, tessera.graph.strongly_connected(built.evidence.modules, built.edges))) == 1


def test_a_name_table_is_an_edge_only_of_its_dynamic_importer(tessera, tmp_path):
    """A string table of module names (dispatch_spec.py's route builders, ext.py's
    loaders) is imported only where a module imports by a computed name, and
    is no input elsewhere. A route that reads its own table must not join a cycle."""
    sources = {
        'src/tessera/__init__.py': '',
        'src/tessera/table.py': 'BUILDERS = ("tessera.route", "build")\n',
        'src/tessera/route.py': 'from .table import BUILDERS\nfrom .leaf import Y\n',
        'src/tessera/leaf.py': 'Y = 1\n',
        'src/tessera/dispatch.py': ('from importlib import import_module\nfrom .table import BUILDERS\n'
                                    'def build():\n    return import_module(BUILDERS[0])\n'),
    }
    pyproject = '[project]\nname = "x"\n'
    for path, text in {**sources, 'pyproject.toml': pyproject}.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    built = tessera.graph.Graph(tessera.evidence.Evidence(tmp_path, sorted(sources) + ['pyproject.toml']))
    assert 'src/tessera/leaf.py' in built.reach('src/tessera/dispatch.py')
    assert 'src/tessera/leaf.py' not in built.reach('src/tessera/table.py')
    assert 'src/tessera/leaf.py' not in built.reach('src/tessera/__init__.py')
    assert 'src/tessera/route.py' not in built.data['src/tessera/table.py']
    assert max(map(len, tessera.graph.strongly_connected(built.evidence.modules, built.edges))) == 1


def test_a_module_a_launcher_runs_with_dash_m_is_its_program(tessera, tmp_path):
    """`[sys.executable, "-m", "tessera.leaf"]` runs tessera.leaf as a program,
    as `python tools/x.py` runs a file: the tests that reach the launcher need
    it, and a test that launches it needs its imports."""
    launcher = 'import subprocess\nimport sys\ndef run():\n    subprocess.run([sys.executable, "-m", "tessera.leaf"])\n'
    sources = {
        'src/tessera/__init__.py': '',
        'src/tessera/leaf.py': 'from .stem import Y\n',
        'src/tessera/stem.py': 'Y = 1\n',
        'src/tessera/launcher.py': launcher,
        'tests/test_launch.py': launcher,
    }
    for path, text in {**sources, 'pyproject.toml': '[project]\nname = "x"\n'}.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    built = tessera.graph.Graph(tessera.evidence.Evidence(tmp_path, sorted(sources) + ['pyproject.toml']))
    assert 'src/tessera/leaf.py' in built.evidence.programs('src/tessera/launcher.py')
    assert 'src/tessera/stem.py' in built.reach('tests/test_launch.py')
