"""The opt-in Rust graph engine and its fail-closed bridge, tools/bazel/graph_rs.py (#2254).

The bridge tests run stub binaries and need no Rust. The engine tests compare
rust/crates/tessera-graph-rs with the Python implementation, the oracle; they
need TESSERA_GRAPH_RS and TESSERA_GRAPH_RS_SHA256 set to the release binary.
"""
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def tools():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / 'tools/ci'))
        patch.syspath_prepend(str(ROOT / 'tools/bazel'))
        yield SimpleNamespace(**{name: importlib.import_module(name) for name in
                                 ('graph_rs', 'build_files', 'evidence', 'graph_impact_tessera')})


def _stub(directory, script):
    path = directory / 'engine'
    path.write_text('#!/bin/sh\n' + script)
    path.chmod(0o755)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def _answer(command, **fields):
    return json.dumps({'schema': 'tessera-graph-rs.v1', 'command': command, **fields})


def _figures(**changes):
    figures = {key: {} for key in ('reach', 'test_packages', 'loc', 'dependents', 'selectors')}
    figures.update(base_package_max_reach=None, edge_diff=None, test_count=0, source_files=0, edges=[], u_pct=0.0,
                   loc_u_pct=0.0, scc_max=0, scc_members=[], components=[], reach_median=0, reach_p90=0,
                   reach_max=0, edge_groups={'test_to_test': [], 'conftest_source': []})
    figures.update(changes)
    return figures


# ---- configuration: checked first, fails closed ----

@pytest.mark.parametrize('environ, message', [
    ({'TESSERA_GRAPH_RS_SHA256': 'a' * 64}, 'is set but TESSERA_GRAPH_RS is not'),
    ({'TESSERA_GRAPH_RS': '/opt/engine'}, 'must be the 64-digit'),
    ({'TESSERA_GRAPH_RS': '/opt/engine', 'TESSERA_GRAPH_RS_SHA256': ''}, 'must be the 64-digit'),
    ({'TESSERA_GRAPH_RS': '/opt/engine', 'TESSERA_GRAPH_RS_SHA256': 'A' * 64}, 'must be the 64-digit'),
    ({'TESSERA_GRAPH_RS': '/opt/engine', 'TESSERA_GRAPH_RS_SHA256': 'a' * 63}, 'must be the 64-digit'),
    ({'TESSERA_GRAPH_RS': 'tessera-graph-rs', 'TESSERA_GRAPH_RS_SHA256': 'a' * 64}, 'absolute path'),
    ({'TESSERA_GRAPH_RS': 'bin/tessera-graph-rs', 'TESSERA_GRAPH_RS_SHA256': 'a' * 64}, 'absolute path'),
    ({'TESSERA_GRAPH_RS': '', 'TESSERA_GRAPH_RS_SHA256': 'a' * 64}, 'absolute path'),
])
def test_configuration_fails_closed(tools, environ, message):
    with pytest.raises(tools.graph_rs.GraphRsError, match=message):
        tools.graph_rs.configured(environ)


def test_no_configuration_selects_python(tools):
    assert tools.graph_rs.configured({}) is None


def test_configuration_is_checked_before_the_inventory(tools, tmp_path, monkeypatch):
    # tmp_path is no checkout: listing its files would fail with a git error first.
    monkeypatch.setenv('TESSERA_GRAPH_RS', str(tmp_path / 'engine'))
    monkeypatch.delenv('TESSERA_GRAPH_RS_SHA256', raising=False)
    with pytest.raises(tools.graph_rs.GraphRsError, match='must be the 64-digit'):
        tools.build_files.generate(tmp_path)
    with pytest.raises(tools.graph_rs.GraphRsError, match='must be the 64-digit'):
        tools.graph_impact_tessera.measure_tree(tmp_path)


# ---- the binary: a regular file whose bytes match the pin ----

def test_binary_must_be_the_pinned_regular_file(tools, tmp_path):
    engine, pin = _stub(tmp_path, 'exit 0\n')
    link = tmp_path / 'link'
    link.symlink_to(engine)
    fifo = tmp_path / 'fifo'
    os.mkfifo(fifo)
    for path, message in ((link, 'without following links'), (fifo, 'not a regular file'),
                          (tmp_path, 'not a regular file'), (tmp_path / 'absent', 'cannot open')):
        with pytest.raises(tools.graph_rs.GraphRsError, match=message):
            tools.graph_rs.pinned_bytes(path, pin)
    with pytest.raises(tools.graph_rs.GraphRsError, match='has SHA-256'):
        tools.graph_rs.pinned_bytes(engine, 'b' * 64)
    assert tools.graph_rs.pinned_bytes(engine, pin) == engine.read_bytes()


def test_the_run_executes_a_private_copy_of_the_verified_bytes(tools, tmp_path):
    record = tmp_path / 'record'
    keys = ('', 'tests')
    engine, pin = _stub(tmp_path, f'cat > /dev/null; stat -c %a "$(dirname "$0")" > {record}; echo "$0" >> {record}\n'
                                  f"printf '%s' '{_answer('generate', result={'': 'a', 'tests': 'b'})}'\n")
    outputs = tools.graph_rs.generate((engine, pin), tmp_path, ['x.py'], keys, RuntimeError)
    assert outputs == {'': 'a', 'tests': 'b'}
    mode, executed = record.read_text().split()
    assert mode == '700' and Path(executed) != engine and not Path(executed).exists()


def test_a_pinned_file_that_cannot_run_fails_closed(tools, tmp_path):
    engine = tmp_path / 'engine'
    engine.write_bytes(b'not an executable format')
    pin = hashlib.sha256(engine.read_bytes()).hexdigest()
    with pytest.raises(tools.graph_rs.GraphRsError, match='could not run'):
        tools.graph_rs.measure((engine, pin), tmp_path, [])


@pytest.mark.parametrize('script, message', [
    ('exit 3\n', 'exited 3'),
    ('echo not json\n', 'wrote no JSON object'),
    ("printf '%s' '[]'\n", 'outside schema'),
    ("printf '%s' '{\"schema\": \"other\", \"command\": \"measure\", \"result\": {}}'\n", 'outside schema'),
    (f"printf '%s' '{_answer('generate', result={})}'\n", 'outside schema'),
    (f"printf '%s' '{_answer('measure', result={}, extra=1)}'\n", 'outside schema'),
    (f"printf '%s' '{_answer('measure', refusal='no')}'\n", 'other figures'),
    (f"printf '%s' '{_answer('measure', result=_figures(reach_max=True))}'\n", 'other figures'),
    (f"printf '%s' '{_answer('measure', result=_figures(u_pct=1))}'\n", 'other figures'),
    (f"printf '%s' '{_answer('measure', result=_figures(selectors=None))}'\n", 'other figures'),
    (f"printf '%s' '{_answer('measure', result=_figures(edge_groups={'test_to_test': []}))}'\n", 'other figures'),
    (f"printf '%s' '{_answer('measure', result=_figures())}'; exit 1\n", 'exited 1'),
])
def test_an_answer_outside_the_contract_fails_closed(tools, tmp_path, script, message):
    engine, pin = _stub(tmp_path, script)
    with pytest.raises(tools.graph_rs.GraphRsError, match=message):
        tools.graph_rs.measure((engine, pin), tmp_path, [])


def test_generate_answers_exactly_the_build_keys(tools, tmp_path):
    for result in ({'': 'a'}, {'': 'a', 'tests': 'b', 'extra': 'c'}, {'': 'a', 'tests': 1}):
        engine, pin = _stub(tmp_path, f"printf '%s' '{_answer('generate', result=result)}'\n")
        with pytest.raises(tools.graph_rs.GraphRsError, match='other BUILD keys'):
            tools.graph_rs.generate((engine, pin), tmp_path, [], ('', 'tests'), RuntimeError)


def test_a_refusal_is_the_generation_error(tools, tmp_path, monkeypatch):
    engine, pin = _stub(tmp_path, f"printf '%s' '{_answer('generate', refusal='import cycles: a, b')}'\n")
    monkeypatch.setenv('TESSERA_GRAPH_RS', str(engine))
    monkeypatch.setenv('TESSERA_GRAPH_RS_SHA256', pin)
    with pytest.raises(tools.build_files.GenerationError, match='^import cycles: a, b$'):
        tools.build_files.generate(tmp_path, files=[])


# ---- the engine: Rust against the Python oracle ----

@pytest.fixture
def rust(tools):
    selected = tools.graph_rs.configured()
    if selected is None:
        pytest.skip('the Rust engine is not selected: set TESSERA_GRAPH_RS and TESSERA_GRAPH_RS_SHA256')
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


def test_rust_parses_this_tree_as_cpython_does(tools, rust):
    files = tools.evidence.repository_files(ROOT)
    trees = tools.graph_rs.run(rust, 'ast', ROOT, files)['result']
    assert trees.keys() == {path for path in files if path.endswith('.py')}
    assert [path for path, dump in trees.items() if dump != _ast_dump((ROOT / path).read_text())] == []
