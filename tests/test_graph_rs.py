"""The opt-in Rust graph engine and its fail-closed bridge, tools/bazel/graph_rs.py (#2254).

The bridge tests run stub binaries and need no Rust. The engine tests compare
rust/crates/tessera-graph-rs with the Python implementation, the oracle; they
need TESSERA_GRAPH_RS and TESSERA_GRAPH_RS_SHA256 set to the release binary.
"""
import ast
import errno
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
BINARY, PIN = 'TESSERA_GRAPH_RS', 'TESSERA_GRAPH_RS_SHA256'


@pytest.fixture(scope='module')
def tools():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / 'tools/ci'))
        patch.syspath_prepend(str(ROOT / 'tools/bazel'))
        yield SimpleNamespace(**{name: importlib.import_module(name) for name in
                                 ('graph_rs', 'build_files', 'evidence', 'graph_impact_tessera')})


def _engine(tmp_path, monkeypatch, script):
    """A shell script standing in for the engine, selected by both variables; returns its path."""
    path = tmp_path.resolve() / 'engine'
    path.write_text('#!/bin/sh\ncat > /dev/null\n' + script)
    path.chmod(0o755)
    monkeypatch.setenv(BINARY, str(path))
    monkeypatch.setenv(PIN, hashlib.sha256(path.read_bytes()).hexdigest())
    return path


def _reply(tmp_path, data):
    """The script line that answers *data*: bytes as given, or the JSON of an object."""
    reply = tmp_path.resolve() / 'reply'
    reply.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
    return f"cat '{reply}'\n"


def _answer(command, **fields):
    return {'schema': 'tessera-graph-rs.v1', 'command': command, **fields}


def _figures(**changes):
    figures = {key: {} for key in ('reach', 'data_only_reach', 'test_packages', 'loc', 'dependents', 'selectors')}
    figures.update(base_package_max_reach=None, edge_diff=None, test_count=0, source_files=0, edges=[], u_pct=0.0,
                   loc_u_pct=0.0, scc_max=0, scc_members=[], components=[], reach_median=0, reach_p90=0,
                   reach_max=0, edge_groups={'test_to_test': [], 'conftest_source': []})
    figures.update(changes)
    return figures


# ---- configuration: checked first, fails closed ----

@pytest.mark.parametrize('environ', [
    {PIN: 'a' * 64},
    {BINARY: '/opt/engine'},
    {BINARY: '/opt/engine', PIN: ''},
    {BINARY: '/opt/engine', PIN: 'A' * 64},
    {BINARY: '/opt/engine', PIN: 'a' * 63},
    {BINARY: 'tessera-graph-rs', PIN: 'a' * 64},
    {BINARY: 'bin/tessera-graph-rs', PIN: 'a' * 64},
    {BINARY: '', PIN: 'a' * 64},
    {BINARY: '   ', PIN: 'a' * 64},
    {BINARY: '//opt/engine', PIN: 'a' * 64},
    {BINARY: '/opt//engine', PIN: 'a' * 64},
    {BINARY: '/opt/./engine', PIN: 'a' * 64},
    {BINARY: '/opt/x/../engine', PIN: 'a' * 64},
    {BINARY: '/opt/engine/', PIN: 'a' * 64},
    {BINARY: '/opt/en\0gine', PIN: 'a' * 64},
], ids=lambda environ: repr(environ))
def test_configuration_fails_closed(tools, environ):
    with pytest.raises(tools.graph_rs.GraphRsError, match=f'^{BINARY}: '):
        tools.graph_rs.configured(environ)


def test_no_configuration_selects_python(tools):
    assert tools.graph_rs.configured({}) is None


def test_configuration_is_checked_before_the_inventory(tools, tmp_path, monkeypatch):
    # tmp_path is no checkout: listing or archiving its files would fail with a git error first.
    monkeypatch.setenv(BINARY, str(tmp_path / 'engine'))
    monkeypatch.delenv(PIN, raising=False)
    for compute in (lambda: tools.build_files.generate(tmp_path), lambda: tools.graph_impact_tessera.measure_tree(tmp_path),
                    lambda: tools.graph_impact_tessera.measure_commit(tmp_path, 'HEAD')):
        with pytest.raises(tools.graph_rs.GraphRsError, match=f'^{BINARY}: '):
            compute()


# ---- the binary: a regular executable file, reached without links, whose bytes match the pin ----

@pytest.mark.parametrize('fault', ['final link', 'parent link', 'fifo', 'directory', 'missing file',
                                   'not executable', 'changed after pinning'])
def test_the_binary_must_be_the_pinned_file(tools, tmp_path, monkeypatch, fault):
    root = tmp_path.resolve()
    engine = _engine(root, monkeypatch, _reply(root, _answer('generate', result={'': 'a'})))
    path = {'final link': root / 'link', 'parent link': root / 'dir/engine', 'fifo': root / 'fifo',
            'directory': root, 'missing file': root / 'missing'}.get(fault, engine)
    if fault == 'final link':
        path.symlink_to(engine)
    elif fault == 'parent link':
        (root / 'dir').symlink_to(root)
    elif fault == 'fifo':
        os.mkfifo(path)
    elif fault == 'not executable':
        engine.chmod(0o644)
    elif fault == 'changed after pinning':
        engine.write_text(engine.read_text() + '\n')
    monkeypatch.setenv(BINARY, str(path))
    with pytest.raises(tools.graph_rs.GraphRsError, match=f'^{BINARY}: '):
        tools.build_files.generate(root, files=[])


def test_the_verified_bytes_run_from_a_sealed_copy(tools, tmp_path, monkeypatch):
    root = tmp_path.resolve()
    record = root / 'record'
    engine = _engine(root, monkeypatch, f'echo "$0" > {record}\n' + _reply(root, _answer('generate', result={'': 'a'})))
    selected = tools.graph_rs.configured()
    engine.write_text('#!/bin/sh\nexit 7\n')  # A change after the check does not reach the run.
    assert tools.graph_rs.generate(selected, root, ['x.py'], ('',), RuntimeError) == {'': 'a'}
    assert record.read_text().startswith('/proc/self/fd/')


def test_a_pinned_file_that_cannot_run_fails_closed(tools, tmp_path, monkeypatch):
    engine = _engine(tmp_path, monkeypatch, '')
    engine.write_bytes(b'not an executable format')
    monkeypatch.setenv(PIN, hashlib.sha256(engine.read_bytes()).hexdigest())
    with pytest.raises(tools.graph_rs.GraphRsError, match='did not run'):
        tools.graph_impact_tessera.measure_tree(tmp_path, [])


def test_an_interrupt_while_the_sealed_copy_is_made_leaks_no_descriptor(tools, tmp_path, monkeypatch):
    _engine(tmp_path, monkeypatch, _reply(tmp_path, _answer('measure', result=_figures())))
    selected = tools.graph_rs.configured()
    real_create, real_open, real_close, opened, closes = os.memfd_create, os.open, os.close, {}, []

    def recording_create(name, flags):
        opened['writable'] = real_create(name, flags)
        return opened['writable']

    def recording_open(name, flags, *args, **kwargs):
        descriptor = real_open(name, flags, *args, **kwargs)
        if str(name).startswith('/proc/self/fd/'):
            opened['readable'] = descriptor
        return descriptor

    def interrupting_close(descriptor):
        closes.append(descriptor)
        real_close(descriptor)
        if descriptor == opened.get('writable'):
            raise KeyboardInterrupt
    with monkeypatch.context() as patch:
        patch.setattr(os, 'memfd_create', recording_create)
        patch.setattr(os, 'open', recording_open)
        patch.setattr(os, 'close', interrupting_close)
        with pytest.raises(KeyboardInterrupt):
            tools.graph_rs.measure(selected, tmp_path, [], tools.graph_impact_tessera.core.validate_data_only_reach)
    assert set(opened) == {'writable', 'readable'}
    for descriptor in opened.values():
        with pytest.raises(OSError) as closed:
            os.fstat(descriptor)
        assert closed.value.errno == errno.EBADF
        assert closes.count(descriptor) == 1


# ---- the answer: strict JSON, in the schema, every nested field checked ----

def _bad_answers():
    figures = json.dumps(_answer('measure', result=_figures()))
    return {
        'exit 3': 'exit 3\n',
        'kill': 'kill -9 $$\n',
        'not UTF-8': b'\xff',
        'UTF-16': figures.encode('utf-16'),
        'not JSON': b'not json',
        'list': [],
        'other schema': {'schema': 'other', 'command': 'measure', 'result': _figures()},
        'other command': _answer('generate', result=_figures()),
        'extra key': _answer('measure', result=_figures(), extra=1),
        'refusal': _answer('measure', refusal='no'),
        'duplicate top key': figures.replace('"schema"', '"command": "measure", "schema"', 1).encode(),
        'duplicate nested key': figures.replace('"scc_max": 0', '"scc_max": 0, "scc_max": 0').encode(),
        'NaN': figures.replace('"u_pct": 0.0', '"u_pct": NaN').encode(),
        'Infinity': figures.replace('"u_pct": 0.0', '"u_pct": Infinity').encode(),
        '1e400': figures.replace('"u_pct": 0.0', '"u_pct": 1e400').encode(),
        'lone surrogate value': figures.replace('"scc_members": []', '"scc_members": ["\\ud800"]').encode(),
        'lone surrogate key': figures.replace('"reach": {}', '"reach": {"\\udc80": []}').encode(),
        'bool figure': _answer('measure', result=_figures(reach_max=True)),
        'int percentage': _answer('measure', result=_figures(u_pct=1)),
        'null selectors': _answer('measure', result=_figures(selectors=None)),
        'null selector': _answer('measure', result=_figures(selectors={'f': None})),
        'null edge group': _answer('measure', result=_figures(edge_groups={'test_to_test': None,
                                                                           'conftest_source': []})),
        'missing edge group': _answer('measure', result=_figures(edge_groups={'test_to_test': []})),
        'short edge': _answer('measure', result=_figures(edges=[['a']])),
        'float LOC': _answer('measure', result=_figures(loc={'m': 1.5})),
        'int package': _answer('measure', result=_figures(test_packages={'t': 1})),
        'non-text reach': _answer('measure', result=_figures(reach={'t': [1]})),
        'non-text component': _answer('measure', result=_figures(components=[[1]])),
        'missing figure': _answer('measure', result={k: v for k, v in _figures().items() if k != 'loc'}),
    }


@pytest.mark.parametrize('fault', list(_bad_answers()))
def test_an_answer_outside_the_contract_fails_closed(tools, tmp_path, monkeypatch, fault):
    answer = _bad_answers()[fault]
    _engine(tmp_path, monkeypatch, answer if isinstance(answer, str) else _reply(tmp_path, answer))
    with pytest.raises(tools.graph_rs.GraphRsError, match=f'^{BINARY}: '):
        tools.graph_impact_tessera.measure_tree(tmp_path, [])


@pytest.mark.parametrize('entries', [None, {'test': 'source'}, {'test': [1]},
                                     {'other': ['source']}, {'test': ['outside']}])
def test_rust_bridge_refuses_invalid_data_only_reach(tools, tmp_path, monkeypatch, entries):
    reached = _figures(reach={'test': ['source']}, data_only_reach={'test': ['source']})
    _engine(tmp_path, monkeypatch, _reply(tmp_path, _answer('measure', result=reached)))
    assert tools.graph_impact_tessera.measure_tree(tmp_path, []) == reached
    answer = _answer('measure', result=dict(reached, data_only_reach=entries))
    _engine(tmp_path, monkeypatch, _reply(tmp_path, answer))
    with pytest.raises(tools.graph_rs.GraphRsError, match='data_only_reach'):
        tools.graph_impact_tessera.measure_tree(tmp_path, [])


def test_a_surrogate_pair_in_an_answer_is_one_character(tools, tmp_path, monkeypatch):
    figures = json.dumps(_answer('measure', result=_figures(scc_members=['\U0001f600'])))
    assert '\\ud83d\\ude00' in figures
    _engine(tmp_path, monkeypatch, _reply(tmp_path, figures.encode()))
    assert tools.graph_impact_tessera.measure_tree(tmp_path, [])['scc_members'] == ['\U0001f600']


def test_generate_answers_exactly_the_build_keys(tools, tmp_path, monkeypatch):
    for result in ({'': 'a'}, {'': 'a', 'tests': 'b', 'extra': 'c'}, {'': 'a', 'tests': 1}):
        _engine(tmp_path, monkeypatch, _reply(tmp_path, _answer('generate', result=result)))
        with pytest.raises(tools.graph_rs.GraphRsError, match='other BUILD keys'):
            tools.graph_rs.generate(tools.graph_rs.configured(), tmp_path, [], ('', 'tests'), RuntimeError)


def test_a_refusal_is_the_generation_error(tools, tmp_path, monkeypatch):
    _engine(tmp_path, monkeypatch, _reply(tmp_path, _answer('generate', refusal='import cycles: a, b')))
    with pytest.raises(tools.build_files.GenerationError, match='^import cycles: a, b$'):
        tools.build_files.generate(tmp_path, files=[])


# ---- the engine: Rust against the Python oracle ----

@pytest.fixture
def rust(tools):
    selected = tools.graph_rs.configured()
    if selected is None:
        # The Bazel lane (tools/bazel/runtime.py) requires the engine: there its absence fails.
        (pytest.fail if os.environ.get('TESSERA_RUST_ENGINES') else pytest.skip)(
            'the Rust engine is not selected: set TESSERA_GRAPH_RS and TESSERA_GRAPH_RS_SHA256')
    return selected


def _python(monkeypatch, compute):
    with monkeypatch.context() as patch:
        patch.delenv('TESSERA_GRAPH_RS')
        patch.delenv('TESSERA_GRAPH_RS_SHA256')
        return compute()


def _canonical(value):
    return json.dumps(value, sort_keys=True)


def test_rust_generate_matches_python_on_this_tree(tools, rust, monkeypatch):
    files = tools.evidence.repository_files(ROOT)
    response = tools.graph_rs.run(rust, 'generate', ROOT, files)
    assert response['schema'] == tools.graph_rs.SCHEMA, 'the Rust engine did not answer'
    generated = tools.build_files.generate(ROOT, files)
    assert generated == response['result']
    assert generated == _python(monkeypatch, lambda: tools.build_files.generate(ROOT, files))


def test_rust_measure_matches_python_on_this_tree(tools, rust, monkeypatch):
    files = tools.evidence.repository_files(ROOT)
    measured = tools.graph_impact_tessera.measure_tree(ROOT, files)
    assert tools.graph_rs.run(rust, 'measure', ROOT, files)['result'] == measured
    expected = _python(monkeypatch, lambda: tools.graph_impact_tessera.measure_tree(ROOT, files))
    assert _canonical(measured) == _canonical(expected)
    assert measured['data_only_reach']


EDGE_MODULE = '''\
from __future__ import annotations
from typing import TYPE_CHECKING
import os.path as osp, subprocess, sys
from pathlib import Path
from . import sibling
from ..pkg import thing as other
if TYPE_CHECKING:
    from tessera.typed_only import Hint
elif sys.platform == "win32":
    import tessera.windows_only
else:
    pass
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TEMPLATE = t"src/" t"tessera/{name!r:>{width}}" t"/x.py"
JOINED = f"{name=}" "data/" f"{kind!s:{spec}}.json" rf"\\d{x}" f"{y:}"
CONCAT = "tools/" "helper.py"
RAW = r"data\\raw" "/x" if flag else b"bytes" b"more" or u"text"
FILES = ("helper.py", "sub/other.py")
with open(ROOT / "data" / "table.json") as table, open(osp.join(ROOT, "data", "link")) as link:
    pass
for name in ("a.json", "b.json"):
    (ROOT / "data" / name).read_text()
subprocess.run([sys.executable, "-m", "tessera.pkg.thing"], check=True)
SNIPPET = """
    import tessera.snippet_target
"""
BROKEN = "x = (\\nimport tessera.line_target; y"
match command:
    case {"k": value, **rest}:
        pass
    case [1, *others] | Point(x=0, y=captured) as alias:
        pass
type Alias[K] = dict[K, int]
def generic[T: int, *Ts, **P](a, /, b=1, *c, d, e=lambda q=(lambda r: r): q, **f) -> T:
    global G
    async def inner():
        async for i in source():
            pass
        async with ctx() as (m, n):
            await m
    try:
        pass
    except* ValueError as error:
        del a[0], b.c
    return [i for i in range(3) if i] + {k: v for k, v in f.items()} or {*c} and (yield from c)
class C(Base, metaclass=Meta):
    value: int = 10 ** 40 + 0xFF + 1.5 + 2j
    def method(self):
        import tessera.deferred_target
        return ...
'''

# The oracle is this interpreter's ast, and a template string needs CPython 3.14.
T_STRINGS = sys.version_info >= (3, 14)
if not T_STRINGS:
    EDGE_MODULE = ''.join(line for line in EDGE_MODULE.splitlines(True) if not line.startswith('TEMPLATE = t"'))


def _ast_dump(source):
    skip = (ast.expr_context, ast.operator, ast.unaryop, ast.cmpop, ast.boolop)

    def text(value):
        return 'null' if value is None else json.dumps(value)

    def detail(node):
        kind = type(node).__name__
        kind = {'Pass': 'Simple', 'Break': 'Simple', 'Continue': 'Simple', 'TryStar': 'Try'}.get(kind, kind)
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, bool):
                return f'Constant bool {str(value).lower()}'
            if isinstance(value, (str, int)):
                return f'Constant {type(value).__name__} ' + (json.dumps(value) if isinstance(value, str) else str(value))
            return 'Constant ' + {bytes: 'bytes', float: 'float', complex: 'complex', type(None): 'None',
                                  type(...): 'Ellipsis'}[type(value)]
        if isinstance(node, (ast.Name, ast.Attribute)):
            return f'{kind} {getattr(node, "id", getattr(node, "attr", ""))} {type(node.ctx).__name__}'
        if isinstance(node, (ast.Subscript, ast.Starred, ast.List, ast.Tuple)):
            return f'{kind} {type(node.ctx).__name__}'
        fields = {ast.FunctionDef: 'name', ast.AsyncFunctionDef: 'name', ast.ClassDef: 'name', ast.arg: 'arg'}
        if type(node) in fields:
            return f'{kind} {getattr(node, fields[type(node)])}'
        if isinstance(node, ast.ImportFrom):
            return f'ImportFrom {text(node.module)} {node.level}'
        if isinstance(node, ast.alias):
            return f'alias {node.name} {text(node.asname)}'
        if isinstance(node, ast.keyword):
            return f'keyword {text(node.arg)}'
        if isinstance(node, ast.BinOp):
            return 'BinOp ' + {ast.Div: 'Div', ast.Add: 'Add'}.get(type(node.op), 'Other')
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            return f'{kind} {json.dumps(node.names)}'
        if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            return f'{kind} {text(node.name)}'
        if isinstance(node, ast.MatchMapping):
            return f'MatchMapping {text(node.rest)}'
        return kind

    return ''.join(f'{node.lineno if isinstance(node, (ast.Name, ast.Assign, ast.AnnAssign)) else 0} {detail(node)}\n'
                   for node in ast.walk(ast.parse(source)) if not isinstance(node, skip))


def _edge_tree(root):
    sources = {
        'pyproject.toml': '[tool.setuptools.package-data]\n"tessera.serving" = ["csrc/*.cu"]\n',
        'tests/conftest.py': 'import tessera\n',
        'tests/test_edge.py': 'from tessera.pkg import edge\nimport helper\n',
        'src/tessera/__init__.py': 'def lazy():\n    import tessera.typed_only\n',
        'src/tessera/pkg/__init__.py': '',
        'src/tessera/pkg/edge.py': EDGE_MODULE,
        'src/tessera/pkg/sibling.py': '',
        'src/tessera/pkg/thing.py': '',
        'src/tessera/typed_only.py': '',
        'src/tessera/windows_only.py': '',
        'src/tessera/snippet_target.py': '',
        'src/tessera/line_target.py': '',
        'src/tessera/deferred_target.py': '',
        'src/tessera/serving/csrc/k.cu': '#include "k.cuh"\n',
        'src/tessera/serving/csrc/k.cuh': '',
        'src/tessera/pkg/helper.py': '',
        # A relative importer name with a computed package names every module it can end (#2591).
        'src/tessera/pkg/relative_parts.py': ('from importlib import import_module\n'
                                              'import_module(".helper", __name__ + "_parts")\n'
                                              'import_module("..pkg.thing", __name__ + "_parts")\n'),
        'tools/helper.py': 'print(1)\r\nimport tessera.pkg.thing\r\n',
        'tools/run.sh': 'python -c "import tessera.pkg.sibling" tools/helper.py\n',
        'data/table.json': '{}', 'data/a.json': '{}', 'data/real': '',
    }
    for relative, text in sources.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes(text.encode())
    (root / 'data/link').symlink_to('real')
    return sorted(sources)


def test_rust_matches_python_on_syntax_edge_cases(tools, rust, tmp_path, monkeypatch):
    files = _edge_tree(tmp_path)
    trees = tools.graph_rs.run(rust, 'ast', tmp_path, files)['result']
    assert trees == {path: _ast_dump((tmp_path / path).read_text()) for path in files if path.endswith('.py')}
    measured = tools.graph_rs.run(rust, 'measure', tmp_path, files)['result']
    expected = _python(monkeypatch, lambda: tools.graph_impact_tessera.measure_tree(tmp_path, files))
    assert _canonical(measured) == _canonical(expected)
    facts = tools.graph_rs.run(rust, 'facts', tmp_path, files)['result']
    oracle = tools.evidence.Evidence(tmp_path, files)
    assert facts['facts'] == {path: {key: sorted(value) if isinstance(value, set) else value
                                     for key, value in vars(record).items()} for path, record in oracle.facts.items()}
    assert facts['scripts'] == {path: [sorted(modules), sorted(named)]
                                for path, (modules, named) in oracle.scripts.items()}


@pytest.mark.parametrize('command, path', [('measure', 'src/tessera/pkg/edge.py'), ('generate', 'tools/bazel/edge.py')])
def test_rust_refuses_a_relative_importer_name_that_ends_no_module_as_python_does(tools, rust, tmp_path, monkeypatch,
                                                                                   command, path):
    """A module's name stops the graph, and a handwritten tool's name stops generation. The Rust refusal is
    its one error line: a panic's backtrace would push the reason out of the bridge's stderr tail (#2901)."""
    files = sorted({*_edge_tree(tmp_path), path})
    (tmp_path / path).parent.mkdir(exist_ok=True)
    (tmp_path / path).write_text('from importlib import import_module\nimport_module(".no_such_part", __name__)\n')
    compute = {'measure': tools.graph_impact_tessera.measure_tree, 'generate': tools.build_files.generate}[command]
    reason = f'{path} imports %s, and no repository module name ends in it (#2591)'
    monkeypatch.setenv('RUST_BACKTRACE', 'full')
    with pytest.raises(tools.graph_rs.GraphRsError) as refused:
        compute(tmp_path, files)
    assert str(refused.value) == (f'{BINARY}: tessera-graph-rs {command} exited 1: tessera-graph-rs: '
                                  + reason % '".no_such_part"' + '\n')
    with pytest.raises(ValueError) as oracle:
        _python(monkeypatch, lambda: compute(tmp_path, files))
    assert str(oracle.value) == reason % "'.no_such_part'"


def test_rust_names_the_first_failing_file_of_several_as_python_does(tools, rust, tmp_path, monkeypatch):
    """Python reads the sorted modules in turn, so it stops at the first one that fails. Rust reads them in
    parallel and names the same file, not the first to fail in time: the first file fails at its last byte (#3043)."""
    first, last, size = 'src/tessera/pkg/a_bad.py', 'src/tessera/pkg/z_bad.py', 64 << 20
    (tmp_path / first).parent.mkdir(parents=True)
    (tmp_path / 'pyproject.toml').write_text('')
    (tmp_path / first).write_bytes(b'\n' * size + b'\xff')
    (tmp_path / last).write_bytes(b'\xff')
    files = ['pyproject.toml', first, last]
    monkeypatch.setenv('RAYON_NUM_THREADS', '2')  # Two workers, whatever the executor has.
    with pytest.raises(tools.graph_rs.GraphRsError) as refused:
        tools.graph_impact_tessera.measure_tree(tmp_path, files)
    assert first in str(refused.value) and last not in str(refused.value)
    with pytest.raises(UnicodeDecodeError) as oracle:
        _python(monkeypatch, lambda: tools.graph_impact_tessera.measure_tree(tmp_path, files))
    assert oracle.value.start == size


def test_rust_parses_this_tree_as_cpython_does(tools, rust):
    files = tools.evidence.repository_files(ROOT)
    trees = tools.graph_rs.run(rust, 'ast', ROOT, files)['result']
    assert trees.keys() == {path for path in files if path.endswith('.py')}
    assert [path for path, dump in trees.items() if dump != _ast_dump((ROOT / path).read_text())] == []


def test_a_command_that_is_not_utf8_is_a_malformed_request(tools, rust, tmp_path):
    with pytest.raises(tools.graph_rs.GraphRsError, match='exited 2: tessera-graph-rs: '):
        tools.graph_rs.run(rust, b'\xff', tmp_path, [])


@pytest.mark.parametrize('literal', ['"\\ud800"', "'a\\U0000dfff'", 'f"{x}\\udc80"', pytest.param(
    't"\\ud83d\\ude00"', marks=pytest.mark.skipif(not T_STRINGS, reason='a template string needs CPython 3.14'))])
def test_a_lone_surrogate_escape_is_refused_by_name(tools, rust, tmp_path, literal):
    for relative, text in {'pyproject.toml': '', 'src/tessera/x.py': f'X = {literal}\n'}.items():
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text(text)
    assert ast.parse((tmp_path / 'src/tessera/x.py').read_text())  # CPython keeps the surrogate.
    with pytest.raises(tools.graph_rs.GraphRsError, match='lone surrogate'):
        tools.graph_impact_tessera.measure_tree(tmp_path, ['pyproject.toml', 'src/tessera/x.py'])


SHARD_EDGES = {
    # Each file shards (100 s in the timing table below); its fixture count caps the shards.
    'tests/test_big_range.py': "@pytest.mark.parametrize('x', range("
                               "340282366920938463463374607431768211456, 340282366920938463463374607431768211458))\n"
                               "def test_a(x):\n    pass\n",
    'tests/test_big_step.py': "@pytest.mark.parametrize('x', range(1, 3, 170141183460469231731687303715884105727))\n"
                              "def test_a(x):\n    pass\n",
    'tests/test_signed_bool.py': "@pytest.mark.parametrize('x', range(+True, 3))\ndef test_a(x):\n    pass\n",
    'tests/test_bool.py': "@pytest.mark.parametrize('x', range(True, 3))\ndef test_a(x):\n    pass\n",
    'tests/test_huge_matrix.py': "@pytest.mark.parametrize('a', range(9223372036854775807))\n"
                                 "@pytest.mark.parametrize('b', range(9223372036854775807))\n"
                                 "@pytest.mark.parametrize('c', range(9223372036854775807))\n"
                                 "def test_a(a, b, c):\n    pass\n"
                                 "@pytest.mark.xdist_group('g')\ndef test_b():\n    pass\n",
}
GATE_INPUTS = ('pyproject.toml', 'tools/ci/gate_quarantine.json', 'tools/ci/gate_budget.json', 'tools/ci/gate_flaky.json',
               'tools/ci/gate_requirements.txt', 'tools/ci/gate_torch_requirements.txt', 'tools/bazel/test_inputs.bzl',
               'src/tessera/serving/runtime_contract.json')


def _shard_tree(root, edge, source, durations):
    """The gate's tables and one test file with its timing table; returns the tree's files."""
    for relative in GATE_INPUTS:
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes((ROOT / relative).read_bytes())
    (root / 'tests').mkdir()
    (root / 'tests/conftest.py').write_text('import pytest\n')
    (root / edge).write_text('import pytest\n\n' + source)
    (root / 'tools/ci/gate_durations.json').write_text(json.dumps(durations))
    return sorted([*GATE_INPUTS, 'tests/conftest.py', 'tools/ci/gate_durations.json', edge])


@pytest.mark.parametrize('case', [*SHARD_EDGES, 'node_seconds 0.9999999999999999', 'node_seconds 100',
                                  'node_seconds 100.00000000000001'])
def test_rust_caps_shards_and_writes_node_seconds_as_python_does(tools, rust, tmp_path, monkeypatch, case):
    """#2198's shard cap and node_seconds budgets: ints of any size, a signed bool, a saturated
    matrix, and a float that only an exact parser keeps. Each case is one sharded test file.
    A measured node above a third of a timeout class moves its lane to the next class (#3006)."""
    edge = 'tests/test_bool.py' if case.startswith('node_seconds') else case
    measured = {'test_a[1]': float(case.split()[1]), 'test_a[2]': 12} if case.startswith('node_seconds') else {}
    files = _shard_tree(tmp_path, edge, SHARD_EDGES[edge], {
        'lanes': {'torch': {edge: 100.0}, 'bytes': {edge: 100.0}}, 'node_seconds': {'torch': {edge: measured}}})
    generated = tools.build_files.generate(tmp_path, files)
    expected = _python(monkeypatch, lambda: tools.build_files.generate(tmp_path, files))
    assert generated['tests'] == expected['tests']
    assert generated == expected
    if measured:
        assert case.split()[1] in expected['tests']
        assert expected['tests'].count('timeout = "long"') == (measured['test_a[1]'] > 100)


@pytest.mark.parametrize('count, shards', [(1, 1), (2, 2), (9, 5), (0, 5), (-1, 5), (True, 5), (1.0, 5),
                                           (2 ** 64, 5), ('1', 5), (None, 5)])
def test_rust_holds_the_whole_file_time_and_bounds_shards_by_a_component_count_as_python_does(
        tools, rust, tmp_path, monkeypatch, count, shards):
    """#3032: a 200 s file whose source bounds no fixture component. Its timeout class holds the whole
    file time, and only a positive integer count from the collector bounds its shards."""
    edge = 'tests/test_dynamic.py'
    files = _shard_tree(tmp_path, edge, "@pytest.mark.parametrize('x', cases())\ndef test_a(x):\n    pass\n", {
        'lanes': {'torch': {edge: 200.0}, 'bytes': {}}, 'component_count': {'torch': {edge: count}}})
    generated = tools.build_files.generate(tmp_path, files)
    assert generated == _python(monkeypatch, lambda: tools.build_files.generate(tmp_path, files))
    assert f'shard_count = {shards},' in generated['tests'] and generated['tests'].count('timeout = "long"') == 1


WORST = {'seconds': 501.3, 'shards': 8}
REFUSED = "needs 5219.7s, beyond Bazel's maximum timeout"
DYNAMIC = 'tests/test_dynamic.py'


def _dynamic(value):
    return {'torch': {DYNAMIC: value}}


@pytest.mark.parametrize('seconds, counts, quarantined, worst, expected', [
    (1739.9, _dynamic(79), False, _dynamic(WORST), 'eternal'),
    # A measurement never lowers the class that the whole file time gives.
    (1739.9, _dynamic(79), False, _dynamic({'seconds': 0, 'shards': 1}), 'eternal'),
    (720, _dynamic(8), False, _dynamic({'seconds': 90.0, 'shards': 8}), 'eternal'),
    (1500, _dynamic(8), False, _dynamic({'seconds': 200.0, 'shards': 8}), 'eternal'),
    *[(1739.9, counts, False, _dynamic(WORST), REFUSED) for counts in (
        _dynamic(3), _dynamic(1), _dynamic(None), _dynamic(0), _dynamic(2 ** 64), {'torch': None}, None)],
    (1739.9, _dynamic(79), True, _dynamic(WORST), REFUSED),
    *[(1739.9, _dynamic(79), False, worst, REFUSED) for worst in (
        {}, {'torch': None}, [], _dynamic(None), _dynamic([501.3, 8]),
        *[_dynamic({**WORST, **change}) for change in (
            {'shards': 9}, {'shards': 0}, {'shards': True}, {'shards': 8.0}, {'shards': -8}, {'shards': 2 ** 64},
            {'seconds': -1}, {'seconds': True}, {'seconds': '501.3'}, {'seconds': None})])],
    (1739.9, _dynamic(79), False, _dynamic({'seconds': 1250, 'shards': 8}),
     "needs 3750s, beyond Bazel's maximum timeout"),
])
def test_rust_lifts_only_a_file_beyond_the_maximum_timeout_by_its_worst_shard_as_python_does(
        tools, rust, tmp_path, monkeypatch, seconds, counts, quarantined, worst, expected):
    """#3072: a 1739.9 s file whose worst of 8 shards took 501.3 s gets the maximum timeout class. The
    worst shard counts only where the whole file time is beyond the maximum, the file splits into its
    shards, no node is quarantined, and the measurement had at most the target's shards. It never lowers
    a class, and a malformed table falls back to the whole file time in both engines."""
    edge = DYNAMIC
    files = _shard_tree(tmp_path, edge, "@pytest.mark.parametrize('x', cases())\ndef test_a(x):\n    pass\n", {
        'lanes': {'torch': {edge: seconds}, 'bytes': {}}, 'component_count': counts,
        'node_seconds': counts if counts == {'torch': None} else {},
        'worst_shard_seconds': worst})
    (tmp_path / 'tools/ci/gate_quarantine.json').write_text(json.dumps(
        {'lanes': {'torch': [edge + '::test_a[a]'] if quarantined else [], 'bytes': []}}))

    def outcome():
        try:
            tests = tools.build_files.generate(tmp_path, files)['tests']
        except tools.build_files.GenerationError as error:
            return str(error).removeprefix(f'{edge} (torch) ')
        target = next(block for block in tests.split('ts_py_test(\n') if block.startswith('    name = "test_dynamic",'))
        return [line.strip() for line in target.splitlines() if line.lstrip().startswith(('shard_count =', 'timeout ='))]

    expected = expected if expected.startswith('needs') else ['shard_count = 8,', f'timeout = "{expected}",']
    assert outcome() == _python(monkeypatch, outcome) == expected
