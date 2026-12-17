"""Imports point from the slow layers to the fast ones, never back (#1588).

Every Bazel test depends on the Tessera package initializer because
tests/conftest.py imports tessera._dev modules. Tests that need wire
artifact fixtures import them directly. These checks read the source,
including imports inside functions and module __getattr__ hooks.

Layer 1 is what a reader or a serving kernel needs to rebuild W or y = Wx:
the wire, pack and decode, the kernels, pricing and the plan. Layer 2 is how
an encoder chose valid bytes: search, LDLQ, Viterbi, calibration, Hessian
capture, scale fitting, clipping, distribution selection and allocation. It
belongs in PrismaQuant. encoder_boundary_allowlist.txt names each module that
is not plain Layer 1 (path<TAB>l2|mixed|dev<TAB>class) and each import that
crosses the seam today (path<TAB>import<TAB>module), one line per occurrence.
A module it does not name is Layer 1, except under _dev/, which is developer
tooling. The list only shrinks (tools/ci/gate_boundary.py).
"""
import ast
from collections import Counter
import dataclasses
from importlib.util import resolve_name
from pathlib import Path

import pytest

from tessera import container, manifest

ROOT = Path(__file__).resolve().parents[1]
#: The modules the pure job proves import without torch (tools/ci/gate_boundary.py).
BYTE_LAYER = ('alphabet', 'canonical', 'container', 'errors', 'exact', 'grammar', 'layout', 'manifest',
              'planes', 'provenance', 'trellis')
ALLOWLIST = Path(__file__).with_name('encoder_boundary_allowlist.txt')
#: The class each kind of classification line may name. An ``import`` line names a module instead.
CLASSES = {'l2': {'L2-encoder-search', 'L2-hessian-cal', 'L2-legacy-provenance'}, 'mixed': {'L1-mixed'},
           'dev': {'dev'}}
DEV_TREE = 'src/tessera/_dev/'
#: Search and calibration dependencies; only a frozen Layer 2 module may import one.
FORBIDDEN_L2_PACKAGES = frozenset({'scipy', 'datasets', 'sklearn', 'transformers', 'accelerate', 'pandas',
                                   'optuna'})
#: Search and calibration names; only a frozen Layer 2 module may carry one in its file name.
FORBIDDEN_L2_STEMS = ('hessian', 'calibrat', 'ldlq', 'viterbi', 'quant_search')


def imported(module):
    """Every tessera module a module names in an import statement, anywhere in it."""
    tree = ast.parse((ROOT / 'src/tessera' / f'{module}.py').read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.removeprefix('tessera.') for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = (node.module or '') if node.level else (node.module or '').removeprefix('tessera')
            base = base.lstrip('.')
            names |= {f'{base}.{alias.name}'.strip('.') if base else alias.name for alias in node.names}
            if base:
                names.add(base)
    return names


def test_the_byte_layer_names_no_cutter():
    """tessera.slicing needs torch and the encoder; the byte layer re-exporting
    it lazily put the encoder, export and serving stack under every test."""
    offenders = {module: sorted(name for name in imported(module) if name.split('.')[0] == 'slicing')
                 for module in BYTE_LAYER}
    assert {module: names for module, names in offenders.items() if names} == {}


def test_the_encoder_names_no_identity_built_from_it():
    """tessera.encoder_identity runs the exporter, and so the encoder, to
    compute the encoder's identity. The encoder asking it whether that build
    was running closed an import cycle through export and the serving stack;
    it asks tessera.fixture_build instead."""
    assert 'encoder_identity' not in {name.split('.')[0] for name in imported('encode')}


def module_name(rel):
    """``src/tessera/serving/lane.py`` -> ``serving.lane``; a package's ``__init__.py`` is the package."""
    parts = Path(rel).relative_to('src/tessera').with_suffix('').parts
    return '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)


def package_of(rel):
    """The absolute package a relative import in ``rel`` resolves against."""
    return '.'.join(('tessera', *Path(rel).relative_to('src/tessera').parent.parts))


def _resolve(name, package):
    try:
        return resolve_name(name, package)
    except (ImportError, ValueError):  # Relative past the top-level package or empty anchor: it imports nothing.
        return None


def _loader_aliases(nodes):
    """Module and callable aliases bound to ``importlib`` or ``builtins`` import loaders."""
    importlib_mods, builtin_mods = {'importlib'}, {'builtins'}
    import_module_fns, builtin_import_fns = {'import_module'}, {'__import__'}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name
                if alias.name == 'importlib':
                    importlib_mods.add(bound)
                elif alias.name == 'builtins':
                    builtin_mods.add(bound)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            for alias in node.names:
                bound = alias.asname or alias.name
                if node.module == 'importlib' and alias.name == 'import_module':
                    import_module_fns.add(bound)
                elif node.module == 'builtins' and alias.name == '__import__':
                    builtin_import_fns.add(bound)
    return importlib_mods, builtin_mods, import_module_fns, builtin_import_fns


def _loader_kind(func, aliases):
    """``'import_module'``, ``'__import__'`` or ``None``; never another object's method."""
    importlib_mods, builtin_mods, import_module_fns, builtin_import_fns = aliases
    if isinstance(func, ast.Name):
        if func.id in import_module_fns:
            return 'import_module'
        if func.id in builtin_import_fns:
            return '__import__'
    elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        if func.attr == 'import_module' and func.value.id in importlib_mods:
            return 'import_module'
        if func.attr == '__import__' and func.value.id in builtin_mods:
            return '__import__'
    return None


def _builtin_import(node, given, package, packages):
    """Literal targets of ``__import__(name, globals, locals, fromlist, level)``."""
    name = node.args[0] if node.args else given.get('name')
    if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
        return []
    fromlist = node.args[3] if len(node.args) > 3 else given.get('fromlist')
    level_node = node.args[4] if len(node.args) > 4 else given.get('level')
    if level_node is None:
        level = 0
    elif isinstance(level_node, ast.Constant) and type(level_node.value) is int and level_node.value >= 0:
        level = level_node.value
    else:
        return []
    if level == 0 and (not name.value or name.value.startswith('.')):
        return []
    base = _resolve('.' * level + name.value, package) if level else name.value
    if not base:
        return []
    if base in packages and isinstance(fromlist, (ast.Tuple, ast.List, ast.Set)):
        names = [item.value for item in fromlist.elts
                 if isinstance(item, ast.Constant) and isinstance(item.value, str) and item.value]
        if names:
            return [base if item == '*' else f'{base}.{item}' for item in names]
    return [base]


def imports(source, package, packages):
    """Every module ``source`` imports, anywhere in it, as an absolute dotted name, once per occurrence.

    ``package`` is the source's own package and ``packages`` every package
    under ``src/tessera``. A name imported from a package is a module; one
    imported from a module is an attribute, so that statement names the
    module once. Literal ``import_module`` and ``__import__`` calls (including
    aliases of ``importlib``/``builtins`` and literal ``fromlist``/``level``)
    count. A relative ``import_module`` whose package is not a literal
    resolves against ``package``, where the call is written.
    """
    nodes = list(ast.walk(ast.parse(source)))
    aliases = _loader_aliases(nodes)
    found = []
    for node in nodes:
        if isinstance(node, ast.Import):
            found += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = _resolve('.' * node.level + (node.module or ''), package)
            found += ([base if alias.name == '*' else f'{base}.{alias.name}' for alias in node.names]
                      if base in packages else [base])
        elif isinstance(node, ast.Call):
            kind = _loader_kind(node.func, aliases)
            if kind is None:
                continue
            given = {keyword.arg: keyword.value for keyword in node.keywords}
            if kind == '__import__':
                found += _builtin_import(node, given, package, packages)
                continue
            name = node.args[0] if node.args else given.get('name')
            anchor = node.args[1] if len(node.args) > 1 else given.get('package')
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                literal = isinstance(anchor, ast.Constant) and isinstance(anchor.value, str)
                found.append(_resolve(name.value, anchor.value if literal else package))
    return [name for name in found if name]


def _crosses(target, banned):
    """Whether ``target`` or a package that holds it is in ``banned``."""
    parts = target.split('.')
    return any('.'.join(parts[:end]) in banned for end in range(1, len(parts) + 1))


def frozen(text, root=ROOT):
    """``({kind: paths}, import lines)`` that ``text`` freezes; refuse a malformed or stale line by name."""
    lines = [line for line in text.splitlines() if not line.startswith('#')]
    if lines != sorted(lines):
        raise ValueError(f'{ALLOWLIST.name} must stay sorted')
    classes, edges = {kind: set() for kind in CLASSES}, Counter()
    for line in lines:
        fields = line.split('\t')
        if len(fields) != 3 or not all(fields):
            raise ValueError(f'{line!r} is not three fields path<TAB>kind<TAB>value')
        path, kind, value = fields
        pure = Path(path)
        if (not path.startswith('src/tessera/') or not path.endswith('.py') or path.startswith(DEV_TREE)
                or '\\' in path or '..' in pure.parts or pure.as_posix() != path):
            raise ValueError(f'{path} is not a canonical module under src/tessera outside _dev/')
        if kind == 'import':
            edges[line] += 1
        elif value not in CLASSES.get(kind, ()):
            raise ValueError(f'{line!r}: unknown kind and value')
        elif not module_name(path):
            raise ValueError(f'{path} is the root package initializer and cannot be classified')
        elif any(path in paths for paths in classes.values()):
            raise ValueError(f'{path} is classified twice')
        elif not (root / path).is_file():
            raise ValueError(f'{path} no longer exists; delete its line')
        else:
            classes[kind].add(path)
    banned = {module_name(path) for path in classes['l2'] | classes['dev']} | {'_dev'}
    for line in edges:
        path, _, value = line.split('\t')
        if path in classes['l2'] | classes['dev'] or not _crosses(value, banned):
            raise ValueError(f'{line!r} is not an import that crosses from Layer 1 into Layer 2 or dev code')
    return classes, edges


def breaches(root, text):
    """Each way the modules under ``root/src/tessera`` break the boundary ``text`` freezes, by rule."""
    classes, allowed = frozen(text, root)
    sources = {path.relative_to(root).as_posix(): path.read_text(encoding='utf-8')
               for path in sorted((root / 'src' / 'tessera').rglob('*.py'))}
    packages = {package_of(rel) for rel in sources}
    l2 = classes['l2']
    dev = classes['dev'] | {rel for rel in sources if rel.startswith(DEV_TREE)}
    l2_names = {module_name(rel) for rel in l2}
    banned = l2_names | {module_name(rel) for rel in classes['dev']} | {'_dev'}
    live, found = Counter(), {'dev': [], 'packages': [], 'stems': []}
    for rel, source in sources.items():
        if rel in l2:
            continue
        names = imports(source, package_of(rel), packages)
        targets = [name.removeprefix('tessera.') for name in names if name.startswith('tessera.')]
        found['packages'] += [f'{rel}\t{name}' for name in names if name.split('.')[0] in FORBIDDEN_L2_PACKAGES]
        found['stems'] += [rel] if any(stem in Path(rel).stem.lower() for stem in FORBIDDEN_L2_STEMS) else []
        if rel in dev:
            found['dev'] += [f'{rel}\t{target}' for target in targets if _crosses(target, l2_names)]
        else:
            live.update(f'{rel}\timport\t{target}' for target in targets if _crosses(target, banned))
    return {'new': sorted(live.keys() - allowed.keys()),
            'grown': {key: (allowed[key], n) for key, n in live.items() if key in allowed and n > allowed[key]},
            'shrunk': {key: (n, live[key]) for key, n in allowed.items() if live[key] < n}, **found}


@pytest.fixture(scope='module')
def live():
    return breaches(ROOT, ALLOWLIST.read_text(encoding='utf-8'))


def test_layer_1_imports_no_layer_2_or_dev_code_beyond_the_frozen_allowlist(live):
    assert not live['new'], (
        f"Layer 1 imports Layer 2 or dev code {live['new']}: move what it needs into Layer 1, or take it "
        f"from the caller. {ALLOWLIST.name} only shrinks; a module it does not name is Layer 1")
    assert not live['grown'], f"frozen imports gained occurrences (allowed, live): {live['grown']}"
    assert not live['shrunk'], (
        f"imports removed (allowed, live): {live['shrunk']}; delete their lines from {ALLOWLIST.name} "
        "in the same change")
    assert not live['dev'], f"developer tooling imports Layer 2 {live['dev']}: it may not carry it into Layer 1"


def test_no_module_outside_frozen_layer_2_takes_a_search_dependency_or_name(live):
    assert not live['packages'], (
        f"search and calibration dependencies outside frozen Layer 2 {live['packages']}: they belong in PrismaQuant")
    assert not live['stems'], (
        f"search and calibration file names outside frozen Layer 2 {live['stems']}: they belong in PrismaQuant")


def test_the_wire_manifest_gains_no_encoder_provenance():
    """The binary manifest carries what a decoder needs, never how the encoder chose the bytes."""
    why = ('the wire manifest is frozen: a new field or schema minor must be one a decoder needs, decided as '
           'a wire change; encoder-side provenance never enters the wire manifest')
    assert (container.SCHEMA_MAJOR, container.SCHEMA_MINOR, container.MX_SCHEMA_MINOR,
            container.SHARED_ALPHABET_SCHEMA_MINOR, container.SCALE_GRID_SCHEMA_MINOR,
            container.WINDOW_SOURCE_SCHEMA_MINOR) == (1, 7, 8, 9, 10, 11), why
    assert (manifest.SCALE_GRID_SCHEMA_MINOR, manifest.WINDOW_SOURCE_SCHEMA_MINOR) == (10, 11), why
    assert container.SHARED_ALPHABET_SCHEMA_MINORS == (9, 10, 11), why
    assert container.SCHEMA_MINORS_READ == tuple(range(12)), why
    assert tuple(f.name for f in dataclasses.fields(manifest.ReachParams)) == (
        'window_seed', 'window_sigma', 'channel_sigma', 'window_source'), why
    assert tuple(f.name for f in dataclasses.fields(manifest.Manifest)) == (
        'encoder_profile_id', 'branch', 'geometry', 'arrangement', 'rates', 'planes', 'terminals',
        'payload_digest', 'span', 'scale_plane', 'body', 'window_bits', 'shard', 'reach', 'encoder_fixture_id',
        'layout', 'shared_alphabet_sha256', 'scale_grid', 'max_span', 'body_recipe'), why


PACKAGES = {'tessera', 'tessera.subpkg', 'tessera._dev'}


def test_the_scanner_sees_every_import_form_and_no_prose():
    source = (
        '"""import tessera.alpha in a docstring is prose."""\n'
        'import tessera.alpha\n'
        'import tessera.alpha as a, tessera._dev, scipy.linalg as la\n'
        'from tessera.alpha import x, y\n'
        'from tessera import _dev\n'
        'from tessera._dev.foo import bar\n'
        'from tessera._dev import *\n'
        'from .. import alpha, beta\n'
        'from ..gamma import seal_check\n'
        'from .submod import route\n'
        'from ... import beyond_the_top\n'
        'def f():\n'
        '    """from tessera import alpha is prose too."""\n'
        '    from ..theta import x\n'
        '    from .. import theta\n'
        '    importlib.import_module("tessera.alpha")\n'
        '    import_module(".alpha", "tessera")\n'
        '    importlib.import_module("..gamma", __package__)\n'
        '    import_module(".beta", namespace)\n'
        '    importlib.import_module(name=".kappa", package="tessera")\n'
        '    importlib.import_module(".alpha", "")\n'
        '    __import__("tessera.beta")\n'
        '    importlib.import_module("datasets")\n'
        '    other.import_module("tessera.alpha")\n'
        '    return "import tessera.beta"  # import tessera.beta is a comment\n'
        'class C:\n'
        '    """from tessera import beta"""\n'
    )
    assert sorted(imports(source, 'tessera.subpkg', PACKAGES)) == sorted([
        'tessera.alpha', 'tessera.alpha', 'tessera._dev', 'scipy.linalg', 'tessera.alpha', 'tessera._dev',
        'tessera._dev.foo', 'tessera._dev', 'tessera.alpha', 'tessera.beta', 'tessera.gamma',
        'tessera.subpkg.submod', 'tessera.theta', 'tessera.theta', 'tessera.alpha',
        'tessera.alpha', 'tessera.gamma', 'tessera.subpkg.beta', 'tessera.kappa', 'tessera.beta',
        'datasets'])
    assert imports('from . import alpha, beta\n', 'tessera', PACKAGES) == ['tessera.alpha', 'tessera.beta']


def test_the_scanner_sees_loader_aliases_and_builtin_import():
    source = (
        'import importlib as il, builtins as bi\n'
        'from importlib import import_module as im\n'
        'from builtins import __import__ as dyn\n'
        'il.import_module("tessera.alpha")\n'
        'im("scipy")\n'
        'im(".beta", "tessera")\n'
        '__import__("tessera", fromlist=("alpha", "beta"))\n'
        '__import__("tessera", None, None, ["gamma"], 0)\n'
        '__import__("theta", level=2)\n'
        '__import__("", fromlist=("kappa",), level=2)\n'
        '__import__("tessera._dev", fromlist=("*",))\n'
        '__import__("tessera.alpha", fromlist=("x",))\n'
        '__import__("beyond", level=3)\n'
        '__import__(".invalid", level=0)\n'
        '__import__("tessera", fromlist=())\n'
        'bi.__import__("gamma", level=2)\n'
        'dyn("tessera", fromlist=("alpha",))\n'
        'other.import_module("tessera.alpha")\n'
    )
    assert sorted(imports(source, 'tessera.subpkg', PACKAGES)) == sorted([
        'importlib', 'builtins', 'importlib', 'builtins',
        'tessera.alpha', 'scipy', 'tessera.beta',
        'tessera.alpha', 'tessera.beta', 'tessera.gamma', 'tessera.theta', 'tessera.kappa',
        'tessera._dev', 'tessera.alpha', 'tessera', 'tessera.gamma', 'tessera.alpha',
    ])


# Synthetic module names keep these unit tests out of src/tessera's static dependency graph.
TREE = {
    'src/tessera/_dev/probe.py': '',
    'src/tessera/alpha.py': 'import scipy.linalg\n',
    'src/tessera/delta.py': 'from .alpha import pick\n',
    'src/tessera/gamma.py': '',
    'src/tessera/omega.py': '',
}
FROZEN = ('# A comment line is not data.\n'
          'src/tessera/alpha.py\tl2\tL2-encoder-search\n'
          'src/tessera/delta.py\timport\talpha\n'
          'src/tessera/delta.py\tmixed\tL1-mixed\n'
          'src/tessera/gamma.py\tdev\tdev\n')


def _write(root, files):
    for rel, source in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(source)


def _broken(root):
    return {rule: sorted(found) for rule, found in breaches(root, FROZEN).items() if found}


@pytest.mark.parametrize('rel, source, rule, finding', [
    ('src/tessera/new.py', 'def f():\n    from . import alpha\n', 'new', 'src/tessera/new.py\timport\talpha'),
    ('src/tessera/omega.py', 'from tessera._dev.suite import run\n', 'new',
     'src/tessera/omega.py\timport\t_dev.suite'),
    ('src/tessera/omega.py', 'import_module("..gamma", "tessera.subpkg")\n', 'new',
     'src/tessera/omega.py\timport\tgamma'),
    ('src/tessera/delta.py', 'from .alpha import pick\nfrom . import alpha\n', 'grown',
     'src/tessera/delta.py\timport\talpha'),
    ('src/tessera/delta.py', '', 'shrunk', 'src/tessera/delta.py\timport\talpha'),
    ('src/tessera/_dev/helper.py', 'from tessera.alpha import pick\n', 'dev', 'src/tessera/_dev/helper.py\talpha'),
    ('src/tessera/gamma.py', 'importlib.import_module("tessera.alpha")\n', 'dev',
     'src/tessera/gamma.py\talpha'),
    ('src/tessera/omega.py', 'import scipy.linalg\n', 'packages', 'src/tessera/omega.py\tscipy.linalg'),
    ('src/tessera/_dev/helper.py', 'importlib.import_module("datasets")\n', 'packages',
     'src/tessera/_dev/helper.py\tdatasets'),
    ('src/tessera/foo_hessian.py', '', 'stems', 'src/tessera/foo_hessian.py'),
    ('src/tessera/omega.py', 'import importlib as il\nil.import_module("tessera.alpha")\n', 'new',
     'src/tessera/omega.py\timport\talpha'),
    ('src/tessera/omega.py', 'from importlib import import_module as im\nim("scipy")\n', 'packages',
     'src/tessera/omega.py\tscipy'),
    ('src/tessera/omega.py', '__import__("tessera", fromlist=("alpha",))\n', 'new',
     'src/tessera/omega.py\timport\talpha'),
    ('src/tessera/omega.py', '__import__("alpha", level=1)\n', 'new',
     'src/tessera/omega.py\timport\talpha'),
], ids=['new-module', 'new-dev-tree', 'new-relative-loader', 'grown', 'shrunk', 'dev-tree-l2', 'dev-mode-l2',
        'package', 'dev-tree-package', 'stem', 'alias-importlib', 'alias-import-module-pkg',
        'builtin-fromlist', 'builtin-relative'])
def test_each_rule_names_its_breach(tmp_path, rel, source, rule, finding):
    _write(tmp_path, TREE)
    assert _broken(tmp_path) == {}  # A Layer 2 module may import scipy.
    _write(tmp_path, {rel: source})
    assert _broken(tmp_path) == {rule: [finding]}


@pytest.mark.parametrize('line, refusal', [
    ('', 'three fields'),
    ('src/tessera/omega.py\tl2', 'three fields'),
    ('src/tessera/omega.py\tl3\tL2-encoder-search', 'unknown kind'),
    ('src/tessera/omega.py\tl2\tL2-elsewhere', 'unknown kind'),
    ('src/tessera/alpha.py\tl2\tL2-encoder-search', 'classified twice'),
    ('src/tessera/alpha.py\tmixed\tL1-mixed', 'classified twice'),
    ('src/tessera/gone.py\tl2\tL2-hessian-cal', 'delete its line'),
    ('src/tessera/_dev/probe.py\tdev\tdev', 'outside _dev'),
    ('src/tessera/omega.txt\tmixed\tL1-mixed', 'outside _dev'),
    ('src/tessera/omega.py\timport\tdelta', 'crosses'),
    ('src/tessera/alpha.py\timport\tgamma', 'crosses'),
    ('src/tessera/../omega.py\tl2\tL2-encoder-search', 'outside _dev'),
    ('src/tessera//alpha.py\tl2\tL2-encoder-search', 'outside _dev'),
    ('src/tessera/__init__.py\tl2\tL2-encoder-search', 'root package initializer'),
], ids=['blank', 'two-fields', 'kind', 'class', 'duplicate', 'two-kinds', 'gone', 'dev-tree', 'not-python',
        'not-crossing', 'from-l2', 'traversal', 'double-slash', 'root-init'])
def test_the_allowlist_refuses_a_malformed_or_stale_line(tmp_path, line, refusal):
    _write(tmp_path, TREE)
    frozen(FROZEN, tmp_path)
    with pytest.raises(ValueError, match=refusal):
        frozen(''.join(sorted([*FROZEN.splitlines(keepends=True), line + '\n'])), tmp_path)


def test_the_allowlist_refuses_an_unsorted_line(tmp_path):
    _write(tmp_path, TREE)
    with pytest.raises(ValueError, match='sorted'):
        frozen(''.join(reversed(FROZEN.splitlines(keepends=True))), tmp_path)
