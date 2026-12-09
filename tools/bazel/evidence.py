"""Each Python file's dependencies, as Bazel needs them: imports, launches, reads.

A remote test action holds only its declared inputs, so an import or read
this evidence misses fails the test instead of passing it. That lets the
evidence keep only what the code does:

- **Imports** are import statements anywhere in a file (inside functions too),
  ``pytest_plugins`` entries, literal ``import_module``/``__import__``/
  ``run_module``/``pytest.importorskip`` names (including
  ``map(pytest.importorskip, (...))``), and imports inside embedded Python
  snippets (``python -c``, a script a test writes). A package's function-level
  imports
  are edges of the modules that hold the package (``import a``, ``from a
  import f``), not of its submodules: importing a.b runs a's body, never a's
  functions.
- **Paths** are values ``tessera._dev.source_dependencies`` resolves exactly
  (``Path(__file__).parents[1] / "tools" / "x.py"``, string constants, names
  bound to either) in call arguments, plus string constants that spell a
  repository path. A path names a file; it is an import only when the file
  is Python that something runs: a test naming a non-test module, or a
  production module that launches or loads a file by path.
- **Directories** a file enumerates (``glob``, ``iterdir``, ``os.walk``) are
  reads of the whole directory.

Nothing here executes the code it reads.
"""
from __future__ import annotations

import ast
from collections import defaultdict
from copy import copy
import fnmatch
from functools import lru_cache
import json
import os
import posixpath
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import textwrap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from tessera._dev import source_dependencies as sd  # noqa: E402

# Bazel packages that hold modules. Every other file belongs to the root
# package. tools/bazel is written by hand.
PACKAGES = ('src/tessera', 'tools', 'tests', 'experiments')
HANDWRITTEN = ('tools/bazel/',)
SKIPPED = ('.git/', 'bazel-')
SERVING = 'src/tessera/serving/'
CSRC = SERVING + 'csrc/'
CONTRACT = SERVING + 'runtime_contract.json'
LOCAL_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"\n]+)"', re.MULTILINE)
IMPORT_LINE = re.compile(r'^\s*(import\s+[A-Za-z_][\w.]*|from\s+[A-Za-z_.][\w.]*\s+import\s+[\w*(])')
NAME_IMPORTERS = frozenset({'import_module', '__import__', 'run_module'})
LITERAL_IMPORTERS = NAME_IMPORTERS | frozenset({'importorskip'})
MODULE_NAME = re.compile(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*')
# A literal importer argument, which may be relative: import_module('.x', package).
IMPORTED_NAME = re.compile(r'\.*' + MODULE_NAME.pattern)
SCRIPT_IMPORT = re.compile(r'(?:^|[\s;"\'(])(?:from\s+([A-Za-z_][\w.]*)\s+import\s+([\w, ]+)|import\s+([A-Za-z_][\w., ]*))')
SCRIPT_PATH = re.compile(r'[\w./-]*[\w-]\.(?:sh|py|json|txt|toml)\b')
MODULE_FILE = re.compile(r'[\w][\w.+-]*')
# Calls that start a program or load a file as code, by their last name part.
LAUNCHERS = frozenset({
    'run', 'Popen', 'call', 'check_call', 'check_output', 'getoutput', 'getstatusoutput',
    'execv', 'execve', 'execvp', 'execvpe', 'execl', 'execle', 'execlp', 'execlpe',
    'spawnv', 'spawnve', 'spawnvp', 'spawnvpe', 'posix_spawn', 'posix_spawnp', 'system',
    'run_path', 'spec_from_file_location', 'SourceFileLoader', 'create_subprocess_exec',
    'create_subprocess_shell'})
LAUNCH_MODULES = frozenset({'subprocess', 'os', 'runpy', 'importlib', 'asyncio'})
LITERAL_ITERABLES = (ast.Tuple, ast.List, ast.Set)
COMPREHENSIONS = (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)


@lru_cache(maxsize=16)
def walk(tree):
    """Keep recent walks for readers that share a module or snippet."""
    return list(ast.walk(tree))


def repository_files(root=ROOT):
    """Tracked and untracked, unignored files: a new test counts before `git add`."""
    output = subprocess.run(['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'],
                            cwd=root, capture_output=True, check=True).stdout.decode()
    return sorted(path for path in set(output.split('\0')) if path and not path.startswith(SKIPPED)
                  and PurePosixPath(path).name != 'BUILD.bazel'
                  and (root / path).is_file() and not (root / path).is_symlink())


def package_of(path):
    if path.startswith(HANDWRITTEN):
        return HANDWRITTEN[0].rstrip('/')
    for package in PACKAGES:
        if path.startswith(package + '/'):
            return package
    return ''


def is_module(path):
    return (path.endswith('.py') and not path.startswith(HANDWRITTEN)
            and path.startswith(tuple(package + '/' for package in PACKAGES)))


def is_test(path):
    return path.startswith('tests/') and PurePosixPath(path).name.startswith('test_') and path.endswith('.py')


def is_test_side(path):
    return path.startswith('tests/')


def module_aliases(path):
    """The names a module is imported by.

    src/tessera/a/b.py is tessera.a.b. A tests/, tools/ or experiments/ module
    is also every dotted suffix of its path: tests/conftest.py puts tests/ on
    sys.path, the repository root is on it under `python -m pytest`, and tests
    put experiment directories on it, so experiments/t8r_speed/
    bench_t8r.py is also bench_t8r.
    """
    parts = path.removesuffix('.py').split('/')
    if parts[-1] == '__init__':
        parts = parts[:-1]
    if path.startswith('src/'):
        return {'.'.join(parts[1:])}
    return {'.'.join(parts[start:]) for start in range(len(parts))}


def alias_index(modules):
    aliases = defaultdict(set)
    for path in modules:
        for name in module_aliases(path):
            aliases[name].add(path)
    return aliases


def parse_snippets(text):
    """Python embedded in a string: a `-c` argument or a script a test writes."""
    try:
        return [ast.parse(textwrap.dedent(text))]
    except (SyntaxError, ValueError):
        pass
    found = []
    for line in text.splitlines():
        if IMPORT_LINE.match(line):
            try:
                found.append(ast.parse(line.split(';', 1)[0].strip()))
            except (SyntaxError, ValueError):
                continue
    return found


def import_names(node, path):
    """The names one import statement imports: `from a import b` imports a.b,
    which is module a.b or attribute b of a."""
    if isinstance(node, ast.Import):
        return {alias.name for alias in node.names}
    prefix = node.module or ''
    if node.level:
        package = list(PurePosixPath(path.removeprefix('src/')).parent.parts)
        package = package[:len(package) - node.level + 1]
        prefix = '.'.join([*package, *([prefix] if prefix else [])])
    return {f'{prefix}.{alias.name}' if prefix else alias.name for alias in node.names}


def deferred_imports(tree, path):
    """Names a module imports only inside functions: they run when a function
    is called, not when the module is imported."""
    nodes = walk(tree)
    nested = {id(node) for function in nodes if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef))
              for node in ast.walk(function)}
    imports = [node for node in nodes if isinstance(node, (ast.Import, ast.ImportFrom))]
    inside, outside = (set().union(set(), *(import_names(node, path) for node in imports if (id(node) in nested) == want))
                       for want in (True, False))
    return inside - outside


def statement_imports(tree, path):
    """Every module an import statement or pytest_plugins entry names."""
    names = set()
    for node in walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= import_names(node, path)
        elif isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'pytest_plugins'
                                                  for target in node.targets):
            names.update(value.value for value in ast.walk(node.value)
                         if isinstance(value, ast.Constant) and isinstance(value.value, str))
    return names


def _callee_name(node):
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return ''


def callee(call):
    return _callee_name(call.func)


def _importer_name_arg(call, name):
    if call.args:
        return call.args[0]
    if name == 'importorskip':
        return next((keyword.value for keyword in call.keywords if keyword.arg == 'modname'), None)
    return None


def named_imports(tree):
    """Literal names passed to import_module, __import__, runpy.run_module or pytest.importorskip."""
    names = set()
    for call in walk(tree):
        if not isinstance(call, ast.Call):
            continue
        name = callee(call)
        if name in LITERAL_IMPORTERS:
            arg = _importer_name_arg(call, name)
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and IMPORTED_NAME.fullmatch(arg.value):
                names.add(arg.value)
        elif (isinstance(call.func, ast.Name) and call.func.id == 'map'
              and len(call.args) == 2 and _callee_name(call.args[0]) in LITERAL_IMPORTERS
              and isinstance(call.args[1], LITERAL_ITERABLES)):
            for item in call.args[1].elts:
                if isinstance(item, ast.Constant) and isinstance(item.value, str) and IMPORTED_NAME.fullmatch(item.value):
                    names.add(item.value)
    return names


def snippet_imports(nodes, path):
    names = set()
    for node in nodes:
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and 'import ' in node.value:
            for snippet in parse_snippets(node.value):
                # A string has no package to resolve a relative importer name
                # against: it may be a test's fixture source (#2591).
                names |= statement_imports(snippet, path) | {
                    name for name in named_imports(snippet) if not name.startswith('.')}
    return names


def launches(tree):
    """Whether this file starts a program or loads a file as code."""
    nodes = walk(tree)
    imported = {alias.name.split('.')[0] for node in nodes if isinstance(node, (ast.Import, ast.ImportFrom))
                for alias in (node.names if isinstance(node, ast.Import) else [ast.alias(node.module or '')])}
    return bool(imported & LAUNCH_MODULES) and any(
        isinstance(call, ast.Call) and callee(call) in LAUNCHERS for call in nodes)


def _leaves(expression):
    """Sub-expressions that may evaluate to a path, below containers."""
    if isinstance(expression, (ast.List, ast.Tuple, ast.Set)):
        for element in expression.elts:
            yield from _leaves(element)
    elif isinstance(expression, ast.Starred):
        yield from _leaves(expression.value)
    elif isinstance(expression, ast.Dict):
        for value in [*expression.keys, *expression.values]:
            if value is not None:
                yield from _leaves(value)
    elif isinstance(expression, ast.Call) and callee(expression) in {'str', 'fspath', 'Path', 'resolve'}:
        yield expression
        for argument in expression.args:
            yield from _leaves(argument)
    else:
        yield expression


def caller_supplied_file_list(name, parents):
    """Does a JIT comprehension take its filenames from parameters and literals?"""
    comp = parents.get(parents.get(name))
    if not isinstance(name, ast.Name) or not isinstance(comp, ast.ListComp) or len(comp.generators) != 1:
        return False
    loop, function = comp.generators[0], comp
    while function is not None and not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
        function = parents.get(function)
    if (function is None or not isinstance(loop.target, ast.Name) or loop.target.id != name.id
            or not isinstance(loop.iter, ast.Tuple)):
        return False
    parameters = {arg.arg for arg in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs)}
    return any(isinstance(item, ast.Starred) for item in loop.iter.elts) and all(
        isinstance(item, ast.Constant) and isinstance(item.value, str)
        or isinstance(item, ast.Starred) and isinstance(item.value, ast.Name) and item.value.id in parameters
        for item in loop.iter.elts)


def literal_iteration_source(expression, parents, scopes):
    """A literal sequence or an immutable tuple assigned once before the use."""
    if not isinstance(expression, ast.Name):
        return expression if isinstance(expression, LITERAL_ITERABLES) else None
    scope = scopes[expression].binding_scope(expression.id, exact=True)
    bindings = scope.bindings[expression.id] if scope is not None else []
    if len(bindings) != 1 or not isinstance(bindings[0], ast.Tuple):
        return None
    sequence = bindings[0]
    assignment = parents[sequence]
    if (not isinstance(assignment, (ast.Assign, ast.AnnAssign))
            or not isinstance(parents[assignment], (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef))
            or assignment.lineno >= expression.lineno):
        return None
    targets = assignment.targets if isinstance(assignment, ast.Assign) else [assignment.target]
    if any(isinstance(target, ast.Name) and target.id == expression.id for target in targets):
        return sequence
    return None


def caller_file_list(name, parents, scopes):
    """Return the relative filenames for one simple iteration, or None."""
    if not isinstance(name, ast.Name):
        return None
    child, owner = name, parents[name]
    while isinstance(owner, (ast.expr, ast.keyword)) and not isinstance(owner, (*COMPREHENSIONS, ast.Lambda)):
        if isinstance(owner, ast.Attribute) and owner.attr not in sd._READ_METHODS:
            return None
        child, owner = owner, parents[owner]
    if isinstance(owner, (ast.Expr, ast.Assign, ast.AnnAssign, ast.Assert, ast.Return)):
        child, owner = owner, parents[owner]
    if isinstance(owner, ast.For) and child in owner.body:
        loop = owner
    elif isinstance(owner, (ast.ListComp, ast.DictComp)) and len(owner.generators) == 1:
        loop = owner.generators[0]
        if loop.ifs or loop.is_async:
            return None
    else:
        return None
    while owner in parents:
        owner = parents[owner]
        if isinstance(owner, (*COMPREHENSIONS, ast.For, ast.AsyncFor, ast.While)):
            return None

    sequence = literal_iteration_source(loop.iter, parents, scopes)
    if sequence is None:
        return None
    target = loop.target
    if isinstance(target, ast.Name):
        if target.id != name.id:
            return None
        names, items = [target.id], sequence.elts
    elif isinstance(target, (ast.Tuple, ast.List)) and all(isinstance(item, ast.Name) for item in target.elts):
        names = [item.id for item in target.elts]
        if name.id not in names or len(set(names)) != len(names):
            return None
        row_types = (ast.Tuple,) if isinstance(loop.iter, ast.Name) else (ast.Tuple, ast.List)
        if not all(isinstance(row, row_types) and len(row.elts) == len(names)
                   and all(isinstance(item, ast.Constant) for item in row.elts) for row in sequence.elts):
            return None
        index = names.index(name.id)
        items = [row.elts[index] for row in sequence.elts]
    else:
        return None
    # The scanner keeps every binding in a scope, including conditional writes.
    bindings = [None]
    if isinstance(loop, ast.For) and isinstance(target, ast.Name):
        bindings = loop.iter.elts if isinstance(loop.iter, LITERAL_ITERABLES) else [loop.iter]
    scope = scopes[name]
    if bindings and any(scope.binding_scope(target_name, exact=True) is not scope
                        or scope.bindings[target_name] != bindings for target_name in names):
        return None
    if all(isinstance(item, ast.Constant) and isinstance(item.value, str) for item in items):
        return [PurePosixPath(item.value) for item in items]
    return None


def package_data(root, files):
    """The package inventory that the wheel and its checks read."""
    import tomllib
    table = tomllib.loads((root / 'pyproject.toml').read_text()).get('tool', {}).get('setuptools', {})
    found = set()
    for package, patterns in table.get('package-data', {}).items():
        directory = PurePosixPath('/src', *package.split('.'))
        for pattern in patterns:
            found.update(file for file in files if PurePosixPath('/' + file).match(str(directory / pattern)))
    return found


@dataclass
class Facts:
    names: set = field(default_factory=set)        # module names imported
    paths: set = field(default_factory=set)        # repository files named exactly
    spec_files: set = field(default_factory=set)   # module files checked with find_spec
    directories: set = field(default_factory=set)  # repository directories read whole
    patterns: set = field(default_factory=set)     # repository files a built path may name
    bases: set = field(default_factory=set)        # repository directories paths are built on
    weak: set = field(default_factory=set)         # files a name-only pattern may read: data, never imports
    deferred: set = field(default_factory=set)     # a package's names imported only inside its functions
    tabled: set = field(default_factory=set)       # module names kept in strings
    dynamic: bool = False                          # imports by a name it computes
    launches: bool = False


class Evidence:
    """Every module's facts, resolved against the repository's files."""

    def __init__(self, root=ROOT, files=None):
        self.root = Path(root).resolve()
        self.files = repository_files(self.root) if files is None else files
        self.file_set = set(self.files)
        self.directories = set()
        self.files_by_name = defaultdict(list)
        self.files_by_depth = defaultdict(list)
        for file in self.files:
            parts = file.split('/')
            self.directories.update('/'.join(parts[:end]) + '/' for end in range(1, len(parts)))
            self.files_by_name[PurePosixPath(file).name].append(file)
            self.files_by_depth[len(parts)].append((parts, file))
        self._disk_names = {}
        self.modules = sorted(path for path in self.files if is_module(path))
        self.aliases = alias_index(self.modules)
        self.inventory = package_data(self.root, self.files)
        self.native = {file for file in self.files if file.startswith(CSRC) and file.endswith(('.cu', '.cuh'))}
        self.includes = {}
        self.facts = {path: self.read(path) for path in self.modules}
        self.scripts = {path: self.read_script(path) for path in self.files if path.endswith('.sh')}
        reader = self.facts.get(SERVING + 'contract.py')
        if reader and CONTRACT in self.file_set:
            contract = json.loads((self.root / CONTRACT).read_text())
            extensions = contract.get('native_extensions', [])
            overrides = contract.get('stock_kernel_overrides', []) + contract.get('stock_activation_overrides', [])
            libraries = [*extensions, *(entry['library'] for entry in overrides if entry.get('library'))]
            reader.paths.add(CONTRACT)
            reader.paths.update(self.file_set.intersection(SERVING + library['source'] for library in libraries))
            for entry in [*extensions, *overrides]:
                reader.spec_files.update(self.aliases.get(entry['loaded_by'], ()))

    def repository_edges(self):
        """Resolve imports through handwritten tools and standalone scripts as well as generated libraries."""
        full = copy(self)
        full.modules = [path for path in self.files if path.endswith('.py')]
        full.aliases = alias_index(full.modules)
        full.facts = self.facts | {path: full.read(path) for path in full.modules if path not in self.facts}
        return {path: full.edges(path) for path in full.modules}

    def place(self, value, path):
        """A repository-relative file or directory for one resolved value, or None."""
        if isinstance(value, str) and value and '\n' not in value and len(value) < 300:
            value = Path(value)
        if not isinstance(value, Path):
            return None
        try:
            relative = value.relative_to(self.root) if value.is_absolute() else value
            if '..' in relative.parts:
                relative = (self.root / relative).resolve().relative_to(self.root)
        except ValueError:
            return None
        if not relative.parts:
            return None
        text = relative.as_posix()
        if text in self.file_set:
            return text
        if text.startswith(SKIPPED):
            return None
        directory = text + '/'
        if directory in self.directories:
            return directory
        try:
            return directory if self._unlisted_directory(relative) else None
        except OSError:
            return None

    def _unlisted_directory(self, relative):
        """Empty and ignored directories still count as bases. List only indexed parents."""
        child, parent = relative, relative.parent
        while parent.parts and parent.as_posix() + '/' not in self.directories:
            child, parent = parent, parent.parent
        if parent not in self._disk_names:
            try:
                self._disk_names[parent] = set(os.listdir(self.root / parent))
            except OSError:
                # A directory can grant search permission without granting read permission.
                return (self.root / relative).is_dir()
        return child.name in self._disk_names[parent] and (self.root / relative).is_dir()

    def read(self, path):
        source = (self.root / path).read_text()
        tree = ast.parse(source)
        nodes = walk(tree)
        facts = Facts(launches=launches(tree), names=statement_imports(tree, path) | named_imports(tree))
        facts.tabled, facts.dynamic = self.tabled_imports(tree, path)
        if PurePosixPath(path).name == '__init__.py':
            facts.deferred = deferred_imports(tree, path)
        absolute = self.root / path
        scanner = sd._Scanner(absolute)
        scanner.visit(tree)
        for call, scope in scanner.calls:
            arguments = [*call.args, *(keyword.value for keyword in call.keywords)]
            if isinstance(call.func, ast.Attribute):
                arguments.append(call.func.value)
            for argument in arguments:
                for leaf in _leaves(argument):
                    if isinstance(leaf, ast.Constant) and not isinstance(leaf.value, str):
                        continue
                    try:
                        values = sd._values(leaf, scope, self.root)
                    except (OSError, ValueError, TypeError, RecursionError):
                        values = None
                    for value in values or ():
                        self.note(facts, value, path, directories=False)
        # Enumerated directories: the base of a glob, iterdir, listdir, scandir
        # or walk, resolved exactly.
        for call, scope in scanner.calls:
            name = callee(call)
            if name not in sd._ENUMERATIONS:
                continue
            if (isinstance(call.func, ast.Attribute) and name in ('glob', 'rglob', 'iterdir')
                    and not (isinstance(call.func.value, ast.Name) and call.func.value.id == 'glob')):
                base = call.func.value
            elif call.args:
                base = call.args[0]
            else:
                continue
            try:
                values = sd._values(base, scope, self.root)
            except (OSError, ValueError, TypeError, RecursionError):
                values = None
            for value in values or ():
                if isinstance(value, str) and any(char in value for char in '*?['):
                    value = value.split('*', 1)[0].rsplit('/', 1)[0] or '.'
                self.note(facts, value, path)
        # tessera._dev.source_dependencies also follows a base that arrives
        # through a parameter with a default (`root / "src" / "tessera"`).
        try:
            found, _, _ = sd.file_imports(tree, absolute, self.root, scanner=scanner)
        except (OSError, ValueError, TypeError, RecursionError):
            found = set()
        for value in found:
            self.note(facts, value, path)
        here = posixpath.dirname(path)
        for node in nodes:
            if (isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)
                    and node.slice.value == 'package-data' and 'pyproject.toml' in facts.paths):
                facts.paths.update(self.inventory)
            if not (isinstance(node, ast.Constant) and isinstance(node.value, str)) or len(node.value) > 200:
                continue
            if '/' in node.value:
                self.note(facts, node.value, path, directories=False)
            # A manifest of the module's own files, relative to its directory:
            # FILES = ("helper.py", "sub/other.py").
            if MODULE_FILE.fullmatch(node.value.replace('/', '')) and '.' in node.value:
                sibling = posixpath.normpath(posixpath.join(here, node.value))
                if sibling in self.file_set:
                    facts.paths.add(sibling)
                elif node.value.endswith(('.cu', '.cuh')):
                    candidate = (CSRC + node.value if '/' not in node.value
                                 else SERVING + node.value.removeprefix('serving/'))
                    if candidate in self.native:
                        facts.paths.add(candidate)
        # `[sys.executable, "-m", "tessera.x"]` runs a module as a path runs a file.
        for node in nodes:
            if isinstance(node, (ast.List, ast.Tuple)):
                for flag, name in zip(node.elts, node.elts[1:]):
                    if (isinstance(flag, ast.Constant) and flag.value == '-m'
                            and isinstance(name, ast.Constant) and name.value in self.aliases):
                        facts.paths |= self.aliases[name.value]
        self._weak = set()
        facts.patterns = (self.built_paths(tree, scanner, facts) | self.siblings(tree)
                          | self.tabled(tree, facts.bases)) - facts.paths
        facts.weak = self._weak - facts.paths - facts.patterns - {path}
        facts.paths.discard(path)
        facts.patterns.discard(path)
        # Finish the module walks before snippets enter the bounded cache.
        facts.names |= snippet_imports(nodes, path)
        return facts

    def built_paths(self, tree, scanner, facts):
        """Repository files a path built from partly unknown parts may name.

        `RESULTS / f"stub_{name}_census.json"` or `LEGACY / name` names a file
        this resolver can't pin down; read as a pattern, with `*` for each
        unknown part, it names the files it could be. A pattern needs a
        resolved base inside the repository, and a literal in its file name or
        a directory below the top level. `os.path.join` and `joinpath` chains
        count as `/` chains, and a chain that resolves fully is an exact file.
        For the native source directory, a proven literal iteration records
        exact files. If the proof fails, the native wildcard stays.
        """
        found, bases = set(), facts.bases

        def text(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                return node.value
            if isinstance(node, ast.JoinedStr):
                return ''.join(value.value if isinstance(value, ast.Constant) else '*' for value in node.values)
            return None

        nodes = walk(tree)
        division_operands = {child for node in nodes if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
                             for child in (node.left, node.right)}
        chains = []
        for node in nodes:
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                if node in division_operands:
                    continue
                operands = []
                while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                    operands.append(node.right)
                    node = node.left
                chains.append((node, operands[::-1]))
            elif isinstance(node, ast.Call) and node.args and not node.keywords:
                name = callee(node)
                if name in ('join', '') and ast.unparse(node.func).endswith('path.join'):
                    chains.append((node.args[0], node.args[1:]))
                elif name == 'joinpath' and isinstance(node.func, ast.Attribute):
                    chains.append((node.func.value, node.args))
        scopes = dict(scanner.references) if chains else {}
        parents = None
        for base, rest in chains:
            scope = next((scopes[name] for name in ast.walk(base) if name in scopes), scanner.scope)
            try:
                values = sd._values(base, scope, self.root)
            except (OSError, ValueError, TypeError, RecursionError):
                values = None
            if not values or not all(isinstance(value, (Path, str)) for value in values):
                continue
            parts = [text(operand) for operand in rest]
            tail = '/'.join(part if part is not None else '*' for part in parts)
            for value in values:
                value = Path(value)
                if not value.is_absolute():
                    continue
                try:
                    base_text = value.relative_to(self.root).as_posix()
                except ValueError:
                    continue
                if base_text not in ('', '.') and base_text + '/' in self.directories:
                    bases.add(base_text + '/')
                pattern = posixpath.normpath(posixpath.join(base_text, tail)) if tail else base_text
                if '*' not in pattern:
                    if pattern in self.file_set:
                        found.add(pattern)  # Exact: a path no call argument carried.
                    continue
                # A pattern must say something: a literal after its base, or a
                # base specific enough to be a table's home (`serving / name`).
                # A file name nothing pins down, directly under a top-level
                # directory (`ROOT / "experiments" / name`), is read as data
                # only, never as an import: `ROOT / "tests" / name` would
                # otherwise make every test module an input of the reader.
                literal = any(part and part.strip('*') for part in parts)
                if not literal and base_text.count('/') < 2:
                    continue
                if pattern.startswith('..') or pattern in ('.', '*'):
                    continue
                directory, _, filename = pattern.rpartition('/')
                if not filename.strip('*?') and directory.count('/') < 1:
                    self._weak |= self.matching(pattern)
                    continue
                if pattern == CSRC + '*' and len(rest) == 1:
                    if parents is None:
                        parents = {child: node for node in nodes for child in ast.iter_child_nodes(node)}
                    filenames = caller_file_list(rest[0], parents, scopes)
                    if filenames is not None:
                        exact = {CSRC + filename.as_posix() for filename in filenames}
                        if exact <= self.file_set:
                            facts.paths.update(exact)
                            continue
                    if caller_supplied_file_list(rest[0], parents):
                        continue
                found |= self.matching(pattern)
        return found

    def tabled_imports(self, tree, path):
        """(names, dynamic): the module names a file keeps in strings, and
        whether it imports by a name it computes (`import_module(builder[0])`).
        Only a dynamic importer imports a table's modules: its own, or one a
        module it imports holds (lane.py reads dispatch_spec.py's route builders).
        Elsewhere a table is names, not inputs. In production code only full
        `tessera.` names count; a bare word is too often not a module."""
        dynamic = any(isinstance(call, ast.Call) and callee(call) in NAME_IMPORTERS and call.args
                      and not isinstance(call.args[0], ast.Constant) for call in walk(tree))
        if is_test_side(path) and not dynamic:
            return set(), False
        return {node.value for node in walk(tree)
                if isinstance(node, ast.Constant) and isinstance(node.value, str)
                and MODULE_NAME.fullmatch(node.value) and node.value in self.aliases
                and (dynamic if is_test_side(path) else node.value.startswith('tessera.'))}, dynamic

    def tabled(self, tree, bases):
        """Files a table names by bare file name, under a directory this file
        builds paths on: `RESULTS / name` over `{"x": "a_census.json"}`. A bare
        name also names that module, `load("sass_dump")` its .py file."""
        names = {node.value for node in walk(tree) if isinstance(node, ast.Constant)
                 and isinstance(node.value, str) and node.value and '/' not in node.value
                 and len(node.value) < 120 and MODULE_FILE.fullmatch(node.value)}
        found = set()
        for base in bases:
            if base.rstrip('/').count('/') < 1 and base.rstrip('/') in ('', 'src', 'tests', 'tools', 'experiments', 'docs'):
                continue  # A top-level directory is an import root or a tree, not a table's base.
            for name in names:
                for candidate in (base + name, base + name + '.py'):
                    if candidate in self.file_set:
                        found.add(candidate)
        return found

    def siblings(self, tree):
        """Files named by `.with_name("x.py")` on a path this resolver can't
        place (`Path(module.__file__)`): every repository file with that name."""
        names = {call.args[0].value for call in walk(tree)
                 if isinstance(call, ast.Call) and callee(call) == 'with_name' and call.args
                 and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str)}
        return {file for name in names for file in self.files_by_name.get(name, ())}

    def matching(self, pattern):
        """Repository files a segment-wise glob names."""
        wanted = pattern.split('/')
        literal = '/'.join(part for part in wanted if '*' not in part and '?' not in part)
        return {file for parts, file in self.files_by_depth.get(len(wanted), ())
                if all(fnmatch.fnmatchcase(have, want) for have, want in zip(parts, wanted))} \
            if literal else set()

    def note(self, facts, value, path, directories=True):
        """Record one resolved value. A directory counts only where it is
        enumerated: elsewhere it is an import root or a base a path is built on."""
        placed = self.place(value, path)
        if placed is None:
            return
        if not placed.endswith('/'):
            facts.paths.add(placed)
        else:
            facts.bases.add(placed)
            if directories:
                facts.directories.add(placed)

    def read_script(self, path):
        """(modules, files) a shell script needs: the modules its embedded
        Python imports, and the repository files it names, relative to its own
        directory or the repository root, by full path or bare name."""
        text = (self.root / path).read_text(errors='replace')
        names = set()
        for match in SCRIPT_IMPORT.finditer(text):
            module, members, imported = match[1], match[2], match[3]
            if module:
                names.add(module)
                names |= {f'{module}.{name.strip()}' for name in members.split(',') if name.strip()}
            else:
                names |= {name.strip().split(' ')[0] for name in imported.split(',') if name.strip()}
        modules = set().union(set(), *(self.imported(name) for name in names))
        here = posixpath.dirname(path)
        files = set()
        for token in SCRIPT_PATH.findall(text):
            # `${VAR:-path}` leaves its `-` on the token; `./x` is x.
            token = token.lstrip('-').removeprefix('./').strip('/')
            for candidate in (token, posixpath.normpath(posixpath.join(here, token))):
                if candidate in self.file_set:
                    files.add(candidate)
            if '/' not in token:
                files.update(file for file in self.files_by_name.get(token, ()) if file.startswith(here + '/'))
        files.discard(path)
        modules |= {file for file in files if is_module(file)}
        return modules, files - modules

    def imported(self, name, seen=frozenset()):
        """The modules importing `name` runs: each package on its path and the
        module itself. Its importer holds the last of these, and when that is a
        package (`import a`, `from a import f`) it may call the package's
        functions, so it needs what they import. A submodule's importer does
        not: importing a.b runs a's module body, never a's functions.

        A relative name such as import_module('.x', package) can name, when the
        package is computed, every module whose name ends in .x (#2591)."""
        if name.startswith('.'):
            suffix = name.lstrip('.')
            return set().union(set(), *(self.imported(key, seen) for key in self.aliases
                                        if key == suffix or key.endswith('.' + suffix)))
        parts = name.split('.')
        found, held = set(), set()
        for end in range(1, len(parts) + 1):
            modules = self.aliases.get('.'.join(parts[:end]), set())
            found |= modules
            held = modules or held
        for package in held - seen:
            for deferred in self.facts[package].deferred:
                found |= self.imported(deferred, seen | held)
        return found

    def edges(self, path):
        """Modules `path` needs as libraries: what it imports, and for a test
        module the modules it names by path (it runs or loads them)."""
        facts = self.facts[path]
        modules = set()
        for name in facts.names - facts.deferred:
            found = self.imported(name)
            if name.startswith('.') and not found:
                raise ValueError(f'{path} imports {name!r}, and no repository module name ends in it (#2591)')
            modules |= found
        if facts.dynamic:
            tables = facts.tabled.union(*(self.facts[module].tabled for module in modules))
            modules |= set().union(set(), *(self.imported(name) for name in tables))
        if is_test_side(path):
            modules |= facts.paths & self.facts.keys()
            if facts.launches:
                modules |= facts.patterns & self.facts.keys()
        modules.discard(path)
        return modules

    def programs(self, path):
        """Modules a production module launches or loads by path. They are
        inputs of the tests that reach it, never library edges: on a library
        they would close cycles across packages."""
        facts = self.facts[path]
        if is_test_side(path) or not facts.launches:
            return set()
        return {file for file in facts.paths | facts.patterns if is_module(file)} - {path}

    def with_includes(self, files, bases):
        """Follow quoted includes from each native input. The including directory wins."""
        found = set(files)
        pending = [file for file in files if file.endswith(('.cu', '.cuh', '.hip'))]
        seen = set()
        while pending:
            file = pending.pop()
            if file in seen:
                continue
            seen.add(file)
            if file not in self.includes:
                self.includes[file] = LOCAL_INCLUDE.findall((self.root / file).read_text(errors='replace'))
            for name in self.includes[file]:
                header = posixpath.normpath(posixpath.join(posixpath.dirname(file), name))
                if header not in self.file_set and CSRC in bases:
                    header = posixpath.normpath(CSRC + name)
                if header in self.file_set:
                    found.add(header)
                    pending.append(header)
        return found

    def data(self, path):
        """Read inputs include exact paths outside imports and programs, plus
        `spec_files` for `find_spec` checks. For tests, include enumerated
        directories and files that constructed paths can name."""
        facts = self.facts[path]
        imports = self.edges(path) | self.programs(path)
        files = (facts.paths - imports) | facts.spec_files
        # conftest enumerates import roots for their names (which top-level
        # names are this tree's own); the files under them are not inputs.
        if is_test_side(path) and PurePosixPath(path).name != 'conftest.py':
            files |= {file for file in facts.patterns | facts.weak if file not in imports}
            for directory in facts.directories:
                files |= {file for file in self.files if file.startswith(directory)}
        return self.with_includes(files, facts.bases)

    def tree_reads(self, path):
        """Files under the directories a production module enumerates, and the
        files its built paths may name."""
        facts = self.facts[path]
        found = {file for file in facts.patterns | facts.weak if file not in self.edges(path) | self.programs(path)}
        if facts.directories:
            found |= {file for file in self.files if file.startswith(tuple(facts.directories))}
        return self.with_includes(found, facts.bases)
