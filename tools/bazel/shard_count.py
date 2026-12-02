"""Bound pytest fixture components without importing a test or expanding its matrix."""
import ast
from collections import defaultdict
from math import prod

from graph import strongly_connected


class DynamicCollection(Exception):
    """The source does not determine the number of independent items."""


FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
HOOKS = {'pytest_generate_tests', 'pytest_pycollect_makeitem', 'pytest_collect_file', 'pytest_collection_modifyitems',
         'pytest_plugins', '__getattr__', '__dir__'}


def _name(node, imports):
    if isinstance(node, ast.Attribute):
        return _name(node.value, imports) + '.' + node.attr
    if isinstance(node, ast.Call):
        return _name(node.func, imports)
    return imports.get(node.id, '') if isinstance(node, ast.Name) else ''


def _imports(tree):
    return {a.asname or a.name: (n.module + '.' if isinstance(n, ast.ImportFrom) and n.module else '') + a.name
            for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}


def _literal(node):
    if isinstance(node, ast.Constant):
        return node.value
    raise DynamicCollection


def _bound_names(target):
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for child in target.elts:
            yield from _bound_names(child)
    else:
        raise DynamicCollection


def _arguments(fn):
    args = fn.args
    return {a.arg for a in args.args[:len(args.args) - len(args.defaults)]} | {
        a.arg for a, default in zip(args.kwonlyargs, args.kw_defaults) if default is None}


def _matrix_size(values, aliases, module_names):
    if isinstance(values, ast.Name):
        values = aliases.get(values.id)
    if isinstance(values, (ast.List, ast.Tuple)) and not any(isinstance(v, ast.Starred) for v in values.elts):
        return max(1, len(values.elts))  # pytest collects one skipped item for an empty parameter list.
    if (isinstance(values, ast.Call) and isinstance(values.func, ast.Name) and values.func.id == 'range'
            and 'range' not in module_names and not values.keywords):
        try:
            return max(1, len(range(*(ast.literal_eval(arg) for arg in values.args))))
        except (ValueError, TypeError, OverflowError):
            pass
    raise DynamicCollection


def _collection_hook(tree):
    return any(getattr(n, 'name', None) in HOOKS or isinstance(n, ast.Name) and n.id in HOOKS
               for n in ast.walk(tree)) or bool(_imports(tree).keys() & (HOOKS | {'*'}))


def _declarations(tree, imports):
    fixtures, autouse, aliases, tests = {}, set(), {}, []
    dynamic_calls = {n.name for n in tree.body if isinstance(n, FUNCTION)} | {'globals', 'locals', 'setattr', 'exec', 'vars'}

    def visit(body, inherited=(), method=False):
        marks = list(inherited)
        bound = set(imports)
        for n in body:
            if isinstance(n, (*FUNCTION, ast.ClassDef)):
                if n.name in bound:
                    raise DynamicCollection
                bound.add(n.name)
            if isinstance(n, ast.Assign):
                if any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id in dynamic_calls
                       for c in ast.walk(n.value)):
                    raise DynamicCollection
                for target in n.targets:
                    names = set(_bound_names(target))
                    if (bound & names or any(name.startswith(('test', 'Test')) for name in names)
                            or method and names != {'pytestmark'}):
                        raise DynamicCollection
                    bound.update(names)
                    if not isinstance(target, ast.Name):
                        continue
                    if target.id == 'pytestmark':
                        marks.extend(n.value.elts if isinstance(n.value, (ast.List, ast.Tuple)) else [n.value])
                    elif isinstance(n.value, ast.Tuple) or _name(n.value, imports).startswith('pytest.mark.'):
                        aliases[target.id] = n.value
        for n in body:
            if isinstance(n, FUNCTION):
                for d in n.decorator_list:
                    if _name(d, imports) == 'pytest.fixture':
                        options = {k.arg: k.value for k in d.keywords} if isinstance(d, ast.Call) else {}
                        if method or None in options or len(n.decorator_list) != 1:
                            raise DynamicCollection
                        name = _literal(options['name']) if 'name' in options else n.name
                        if name in fixtures:
                            raise DynamicCollection
                        scope = _literal(options['scope']) if 'scope' in options else 'function'
                        fixtures[name] = (scope, _arguments(n), options.get('params'))
                        if 'autouse' in options and _literal(options['autouse']):
                            autouse.add(name)
                        break
                else:
                    if n.name.startswith('test'):
                        requests = _arguments(n)
                        if method and n.args.args:
                            requests.discard(n.args.args[0].arg)
                        tests.append((requests, [*marks, *n.decorator_list]))
            elif isinstance(n, ast.ClassDef):
                decorators = [aliases.get(d.id, d) if isinstance(d, ast.Name) else d for d in n.decorator_list]
                if n.bases or n.keywords or any(not _name(d, imports).startswith('pytest.mark.') for d in decorators):
                    raise DynamicCollection
                if n.name.startswith('Test'):
                    visit(n.body, [*marks, *decorators], method=True)
            elif not isinstance(n, (ast.Assign, ast.Import, ast.ImportFrom, ast.Pass)) and not (
                    isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)):
                raise DynamicCollection

        return bound

    module_names = visit(tree.body)
    return fixtures, autouse, aliases, tests, module_names


def _constraints(marks, aliases, imports, requests):
    keys, direct, matrices = set(), set(), []
    for d in marks:
        if isinstance(d, ast.Name):
            d = aliases.get(d.id, d)
        mark = _name(d, imports)
        if not mark.startswith('pytest.mark.'):
            raise DynamicCollection
        args = d.args if isinstance(d, ast.Call) else []
        options = {k.arg: k.value for k in d.keywords} if isinstance(d, ast.Call) else {}
        if None in options:
            raise DynamicCollection
        if mark == 'pytest.mark.parametrize':
            if 'indirect' in options or 'scope' in options:
                raise DynamicCollection
            names = args[0] if args else options.get('argnames')
            if isinstance(names, ast.Constant) and isinstance(names.value, str):
                direct.update(n.strip() for n in names.value.split(','))
            elif isinstance(names, (ast.List, ast.Tuple)):
                direct.update(_literal(n) for n in names.elts)
            else:
                raise DynamicCollection
            values = args[1] if len(args) > 1 else options.get('argvalues')
            matrices.append(values)
        elif mark == 'pytest.mark.xdist_group':
            name = args[0] if args else options.get('name', ast.Constant('default'))
            keys.add(('group', str(_literal(name))))
        elif mark == 'pytest.mark.usefixtures':
            requests.update(_literal(a) for a in args)
    return keys, direct, matrices


def _count(tree, external):
    imports = _imports(tree)
    if _collection_hook(tree) or any(name.startswith(('Test', 'test')) for name in imports):
        raise DynamicCollection
    fixtures, autouse, aliases, tests, module_names = _declarations(tree, imports)
    if not tests:
        raise DynamicCollection
    edges = defaultdict(set)
    singles = 0
    for requests, marks in tests:
        keys, direct, matrices = _constraints(marks, aliases, imports, requests)
        pending = list(requests | autouse)
        seen = set(direct)
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            seen.add(name)
            if name in fixtures:
                scope, dependencies, params = fixtures[name]
                if scope == 'module':
                    keys.add(('fixture', name))
                if params is not None:
                    matrices.append(params)
                pending.extend(dependencies)
            elif name in module_names or name in external:
                matrices.append(None)  # An unresolved fixture can supply more parameters.
        if keys:
            first = min(keys)
            edges[first].update(keys)
            for key in keys:
                edges[key].add(first)
        else:
            singles += prod(_matrix_size(values, aliases, module_names) for values in matrices)
    return max(1, singles + len(strongly_connected(edges, edges)))


def component_limit(path, root):
    """Return None if collection can add items that the file does not declare."""
    try:
        external = set()
        for directory in path.parents:
            if directory != path.parent and directory != root and root not in directory.parents:
                break
            config = directory / 'conftest.py'
            if config.is_file():
                tree = ast.parse(config.read_text())
                external.update(_imports(tree))
                if _collection_hook(tree) or any(isinstance(n, ast.keyword) and n.arg == 'params'
                                                 for n in ast.walk(tree)):
                    return None
        return _count(ast.parse(path.read_text()), external)
    except DynamicCollection:
        return None
