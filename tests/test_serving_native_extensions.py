"""What the plugin LOADS, checked against what the contract publishes.

``runtime_contract.json``'s ``formats``/``lane_eligibility`` say what a Tessera
serve EXECUTES.  ``native_extensions`` says what it can map into the serving
process, and it exists because a consumer keys reproducibility on exactly that:
PrismaQuant's serve fingerprint records a KL as comparable only across serves
whose native-extension residency matches, so a lane whose ``.so`` it cannot
name fingerprints identically to a stock serve.  With no table to read, that
consumer mirrored the basename in its own repository -- principle 14's failure,
one repository over.

A hand-kept list of names would be the same defect on this side of the wall, so
two mechanisms hold it up and they answer different questions:

* ``contract.validate_serving_contract`` refuses any block that is not
  ``ext.NATIVE_EXTENSIONS``, whose ``module_name_prefix`` IS the constant
  ``ext._load_locked`` passes to ``cpp_extension.load``.  That makes the
  published name the loaded name by construction: it cannot be wrong about the
  extension it declares.
* :func:`scan_jit_extension_loads` below walks the import graph from
  ``tessera.serving`` and finds every JIT load site reachable from it.  That
  answers the question the first mechanism cannot: is the list SHORT?  The
  scope note on RobTand/tessera#28 -- ``tessera.kernel_window_gemv`` builds
  ``tessera_window_gemv``, but nothing under ``tessera/serving/`` reaches it,
  so it is producer-side -- is a claim about the import graph, and this is that
  claim mechanised.  The day a route wires the window GEMV in, the table goes
  red instead of staying quietly short.

The scanner is static (``ast``) and deliberately unforgiving: a load site whose
module name it cannot read is a FAILURE, not a skip.  A JIT loader that hides
its name from a reader hides it from every consumer of this contract too.
"""
from __future__ import annotations

import ast
import fnmatch
import re
import textwrap
from pathlib import Path

import pytest

from tessera.serving import ext
from tessera.serving.contract import load_serving_contract, validate_serving_contract

SRC = Path(__file__).resolve().parents[1] / "src"

#: Call shapes that put native code into a process.  ``load``/``load_inline``
#: are matched only when the file imports them from ``cpp_extension`` (bare
#: ``load`` is also ``json.load``); the loader attributes are unambiguous.
_CPP_EXTENSION_NAMES = ("load", "load_inline")
_LOADER_ATTRS = ("CDLL", "LoadLibrary", "load_library")


def _module_path(module: str, src: Path) -> Path | None:
    parts = module.split(".")
    candidate = src.joinpath(*parts).with_suffix(".py")
    if candidate.is_file():
        return candidate
    package = src.joinpath(*parts, "__init__.py")
    return package if package.is_file() else None


def _imports(tree: ast.AST, module: str) -> set[str]:
    """First-party modules this one imports, function-local imports included.

    Function-local is not an edge case here: ``ops`` reaches ``tessera.fused``
    and ``fp8_route`` reaches ``tessera.decode`` exactly that way, to keep the
    contract reader torch-free.  A walk that only read module-level imports
    would declare almost the whole package unreachable and go vacuous.
    """
    package = module.rsplit(".", 1)[0] if "." in module else module
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[:len(base) - node.level + 1]
                root = ".".join(base + ([node.module] if node.module else []))
            else:
                root = node.module or ""
            if not root:
                continue
            found.add(root)
            # ``from tessera import decode`` names a MODULE, not an attribute.
            found.update(f"{root}.{alias.name}" for alias in node.names)
    return {m for m in found if m == "tessera" or m.startswith("tessera.")}


#: What a name computed at run time becomes, so the glob's ``*`` is tested
#: against a name the site can really produce rather than against a wildcard.
_VARIES = "0123456789abcdef"


_PROC_FD = "/proc/self/fd/"


def _is_memfd_create(node: ast.AST) -> bool:
    func = node.func if isinstance(node, ast.Call) else None
    called = getattr(func, "id", None) or getattr(func, "attr", None)
    return bool(called and called.endswith("memfd_create") and node.args)


def _memfd_create_name(call: ast.Call, tree: ast.AST) -> str | None:
    """The name a ``memfd_create`` call gives: a literal, or a module constant, maybe ``.encode()``d."""
    argument = call.args[0]
    if (isinstance(argument, ast.Call) and isinstance(argument.func, ast.Attribute)
            and argument.func.attr == "encode"):
        argument = argument.func.value
    if isinstance(argument, ast.Constant) and isinstance(argument.value, bytes):
        return argument.value.decode()
    return _producible_name(argument, tree, call.lineno)


def _enclosing_function(tree: ast.AST, node: ast.AST):
    """The innermost function whose body holds ``node``, or ``None``."""
    found = None
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(n is node for n in ast.walk(fn)):
            if found is None or any(n is fn for n in ast.walk(found)):
                found = fn
    return found


def _fd_made_in(fn, fd: ast.expr, tree: ast.AST) -> str | None:
    """The memfd name ``fd`` holds, when ``fn`` itself creates it: ``fd = memfd_create(...)``,
    or ``fd`` is ``held[i]`` and ``fn`` runs ``held.append(memfd_create(...))``."""
    if fn is None:
        return None
    # Single-assignment provenance: every binding of the name the load reads must be the
    # memfd_create it is traced to, or the descriptor is unreadable (fail closed).
    held = fd.value if isinstance(fd, ast.Subscript) and isinstance(fd.value, ast.Name) else fd
    if not isinstance(held, ast.Name) or not _bound_only_by_memfd(fn, held.id, fd is held):
        return None
    names = set()
    for node in ast.walk(fn):
        if (isinstance(fd, ast.Name) and isinstance(node, ast.Assign) and _is_memfd_create(node.value)
                and any(isinstance(t, ast.Name) and t.id == fd.id for t in node.targets)):
            names.add(_memfd_create_name(node.value, tree))
        if (isinstance(fd, ast.Subscript) and isinstance(fd.value, ast.Name) and isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr == "append"
                and isinstance(node.func.value, ast.Name) and node.func.value.id == fd.value.id
                and node.args and _is_memfd_create(node.args[0])):
            names.add(_memfd_create_name(node.args[0], tree))
    return names.pop() if len(names) == 1 else None


def _bound_only_by_memfd(fn, name: str, direct: bool) -> bool:
    """Whether every binding of ``name`` in ``fn`` is a memfd: ``name = memfd_create(...)``
    when ``direct``, else ``name = []`` with every ``name.append(...)`` a ``memfd_create``."""
    stores = [n for n in ast.walk(fn) if isinstance(n, ast.Name) and n.id == name
              and isinstance(n.ctx, ast.Store)]
    def target(n):
        if isinstance(n, ast.Assign) and len(n.targets) == 1:
            return n.targets[0], n.value
        if isinstance(n, ast.AnnAssign) and n.value is not None:
            return n.target, n.value
        return None, None

    good = [n for n in ast.walk(fn) if isinstance(target(n)[0], ast.Name) and target(n)[0].id == name
            and (_is_memfd_create(target(n)[1]) if direct
                 else isinstance(target(n)[1], ast.List) and not target(n)[1].elts)]
    if direct:
        return len(stores) == len(good)
    appends = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and isinstance(n.func.value, ast.Name) and n.func.value.id == name]
    return (len(stores) == len(good) and bool(appends)
            and all(n.func.attr == "append" and n.args and _is_memfd_create(n.args[0]) for n in appends))


def _memfd_name(tree: ast.AST, site: ast.Call, fd: ast.expr) -> str | None:
    """``memfd:<name>`` for the memfd whose descriptor ``fd`` is, traced from the load
    ``site``: created in the same function, or passed in as a parameter by every caller
    in the module from a memfd that caller created.  ``None`` when it cannot be traced."""
    fn = _enclosing_function(tree, site)
    name = _fd_made_in(fn, fd, tree)
    if name is None and fn is not None and isinstance(fd, ast.Name):
        params = [a.arg for a in fn.args.posonlyargs + fn.args.args]
        rebound = any(isinstance(n, ast.Name) and n.id == fd.id and isinstance(n.ctx, ast.Store)
                      for n in ast.walk(fn))
        if fd.id in params and not rebound:
            index = params.index(fd.id)
            traced = set()
            for node in ast.walk(tree):
                func = node.func if isinstance(node, ast.Call) else None
                if getattr(func, "id", None) == fn.name or getattr(func, "attr", None) == fn.name:
                    traced.add(_fd_made_in(_enclosing_function(tree, node), node.args[index], tree)
                               if len(node.args) > index else None)
            name = traced.pop() if len(traced) == 1 else None
    return None if name is None else f"memfd:{name}"


def _name_argument(call: ast.Call) -> ast.expr | None:
    for keyword in call.keywords:
        if keyword.arg == "name":
            return keyword.value
    return call.args[0] if call.args else None


def _assigned_in_scope(tree: ast.AST, target: str, before: int) -> ast.expr | None:
    """The last value bound to ``target`` above line ``before``.

    Deliberately not scope-aware: one flat pass over the module, nearest
    preceding assignment wins.  That is exact on a tree where a load site's
    name is bound once (today's, and the shape a legible loader has); a name
    shadowed in an inner scope would resolve to the wrong binding, and the
    honest failure mode is that the site then reads as undeclared -- red, not
    quietly passing.
    """
    best: tuple[int, ast.expr] | None = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or node.lineno > before:
            continue
        for slot in node.targets:
            if isinstance(slot, ast.Name) and slot.id == target:
                if best is None or node.lineno > best[0]:
                    best = (node.lineno, node.value)
    return best[1] if best else None


def _constructor_attribute(expr: ast.Attribute, tree: ast.AST,
                           lineno: int) -> ast.expr | None:
    """Read one unambiguous field of a same-module constructor.

    This follows ``self.build = Build(...)`` into ``Build.__init__``;
    unrelated classes' ``self.name`` fields are never candidate bindings.
    Multiple writes, properties, dynamic factories and inherited fields stay
    unreadable. They require a richer proof, not a guessed published prefix.
    """
    if isinstance(expr.value, ast.Name) and expr.value.id == "self":
        owners = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)
                  and n.lineno <= lineno <= n.end_lineno]
        owner = min(owners, key=lambda n: n.end_lineno-n.lineno) if owners else None
    elif isinstance(expr.value, ast.Attribute):
        bound = _constructor_attribute(expr.value, tree, lineno)
        if not (isinstance(bound, ast.Call) and isinstance(bound.func, ast.Name)):
            return None
        owners = [n for n in tree.body if isinstance(n, ast.ClassDef)
                  and n.name == bound.func.id]
        owner = owners[0] if len(owners) == 1 else None
        # A constructor with a rebound identifier is not an explicit owner.
        if any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
               and n.id == bound.func.id for n in ast.walk(tree)):
            return None
        if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
               and n.name == bound.func.id for n in tree.body):
            return None
        lineno = owner.end_lineno if owner else lineno
    else:
        return None
    if owner is None or owner.bases:
        return None
    if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
           and n.name in (expr.attr, "__getattribute__", "__getattr__", "__setattr__")
           for n in owner.body):
        return None
    initializers = [n for n in owner.body if isinstance(n, ast.FunctionDef)
                    and n.name == "__init__"]
    if len(initializers) != 1:
        return None
    initializer = initializers[0]
    writes = [n for n in ast.walk(owner) if isinstance(n, ast.Attribute)
              and isinstance(n.ctx, ast.Store) and n.attr == expr.attr
              and isinstance(n.value, ast.Name) and n.value.id == "self"]
    if len(writes) != 1 or writes[0].lineno >= lineno:
        return None
    for assignment in ast.walk(initializer):
        if isinstance(assignment, ast.Assign) and writes[0] in assignment.targets:
            return assignment.value
    return None


def _producible_name(expr: ast.expr | None, tree: ast.AST, lineno: int,
                     active: frozenset[int] = frozenset()) -> str | None:
    """A module name this call site can produce, or ``None`` if unreadable.

    A literal gives the name exactly (the window loader spells
    ``name="tessera_window_gemv"`` as a literal for exactly this reader).  An
    f-string gives its leading constant segment plus a placeholder for what
    varies. Bare names and explicit constructor fields resolve through their
    assignments; cycles and opaque owner/path expressions remain unreadable.
    """
    if expr is None or id(expr) in active:
        return None
    active = active | {id(expr)}

    def read(value, at=lineno):
        return _producible_name(value, tree, at, active)

    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    if isinstance(expr, ast.JoinedStr):
        out = []
        for piece in expr.values:
            if isinstance(piece, ast.Constant) and isinstance(piece.value, str):
                out.append(piece.value)
                continue
            inner = piece.value if isinstance(piece, ast.FormattedValue) else None
            resolved = read(inner) if inner is not None else None
            # A segment that resolves to a constant is part of the name; one
            # computed at run time is what the glob's ``*`` stands for.
            out.append(resolved if resolved is not None else _VARIES)
        name = "".join(out)
        # A variable directory/hash suffix is fine; an opaque basename prefix
        # cannot stand in for an explicitly published library identity.
        return None if name.rsplit("/", 1)[-1].startswith(_VARIES) else name
    if isinstance(expr, ast.Name):
        bound = _assigned_in_scope(tree, expr.id, lineno)
        if bound is None:
            # A loader can import its name from the same registry the census reads.
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and node.module == "tessera.serving.ext" and not node.level:
                    for alias in node.names:
                        if (alias.asname or alias.name) == expr.id:
                            value = getattr(ext, alias.name, None)
                            return value if isinstance(value, str) else None
        if bound is None or isinstance(bound, ast.Name):
            return None
        return read(bound)
    if isinstance(expr, ast.Attribute):
        bound = _constructor_attribute(expr, tree, lineno)
        return read(bound, bound.lineno) if bound is not None else None
    if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
            and expr.func.id == "str" and len(expr.args) == 1 and not expr.keywords):
        return read(expr.args[0])
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
        # cpp_extension.load(..., is_python_module=False) returns the path of
        # the library it compiled under its explicit name. Follow that real
        # compiler result, not a predicted directory or an invented prefix.
        imports = {alias.asname or alias.name for node in ast.walk(tree)
                   if isinstance(node, ast.ImportFrom) and node.module == "torch.utils.cpp_extension"
                   for alias in node.names if alias.name == "load"}
        rebound = any((isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                       and node.name == expr.func.id) or
                      (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
                       and node.id == expr.func.id) for node in ast.walk(tree))
        non_python = any(keyword.arg == "is_python_module"
                         and isinstance(keyword.value, ast.Constant)
                         and keyword.value.value is False for keyword in expr.keywords)
        standalone = any(keyword.arg == "is_standalone"
                         and not (isinstance(keyword.value, ast.Constant)
                                  and keyword.value.value is False) for keyword in expr.keywords)
        if expr.func.id in imports and non_python and not standalone and not rebound:
            return read(_name_argument(expr))
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left = read(expr.left)
        right = read(expr.right)
        return None if left is None or right is None else left + right
    if (isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div)
            and isinstance(expr.left, ast.Call) and isinstance(expr.left.func, ast.Name)
            and expr.left.func.id == "Path" and len(expr.left.args) == 1
            and not expr.left.keywords):
        # Only the directory varies; an unreadable basename must still refuse.
        basename = read(expr.right)
        return None if basename is None else _VARIES + "/" + basename
    return None


def _fixed_imports(tree: ast.Module, site: ast.Call) -> dict[str, str]:
    """Accept only unconditional module imports with no other binding anywhere in the file."""
    imports = {}
    blocked = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                if name == "*":
                    return {}
                if (name in imports or node not in tree.body or node.lineno > site.lineno
                        or getattr(node, "level", 0) or "." in alias.name):
                    blocked.add(name)
                elif isinstance(node, ast.ImportFrom):
                    imports[name] = f"{node.module}.{alias.name}"
                else:
                    imports[name] = alias.name
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            blocked.update(node.names)
        elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            blocked.add(node.id)
        elif isinstance(node, ast.arg):
            blocked.add(node.arg)
        elif isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
            if node.attr == "CDLL" or node.attr.startswith("RTLD_"):
                return {}
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("setattr", "delattr"):
            if node.args and isinstance(node.args[0], ast.Name):
                blocked.add(node.args[0].id)
        elif not isinstance(node, ast.alias):
            # Definitions, except targets, pattern captures and type parameters.
            blocked.update((getattr(node, "name", None), getattr(node, "rest", None)))
    return {name: origin for name, origin in imports.items() if name not in blocked}


def _is_noload_cdll(call: ast.Call, tree: ast.Module) -> bool:
    modes = call.args[1:] + [k.value for k in call.keywords if k.arg == "mode"]
    if (len(modes) != 1 or len(call.args) + len(call.keywords) != 2
            or any(isinstance(a, ast.Starred) for a in call.args)
            or any(k.arg not in ("name", "mode") for k in call.keywords)):
        return False
    imports = _fixed_imports(tree, call)

    def symbol(expr):
        if isinstance(expr, ast.Name):
            return imports.get(expr.id)
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            return f"{imports.get(expr.value.id)}.{expr.attr}"
        return None

    def flags(expr):
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
            return flags(expr.left) | flags(expr.right)
        return {symbol(expr)}

    allowed = {"os.RTLD_NOLOAD", "os.RTLD_LAZY", "os.RTLD_LOCAL", "ctypes.RTLD_LOCAL"}
    return symbol(call.func) == "ctypes.CDLL" and {"os.RTLD_NOLOAD"} <= flags(modes[0]) <= allowed


def scan_jit_extension_loads(src: Path, roots: list[str]) -> list[dict[str, object]]:
    """Every native-load site reachable from ``roots``, as ``{module, line, name}``.

    ``name`` is a module name the site can produce, with anything it computes
    replaced by a placeholder, or ``None`` when the site is not statically
    legible -- which the caller must treat as a failure.
    """
    seen: set[str] = set()
    queue = list(roots)
    sites: list[dict[str, object]] = []
    while queue:
        module = queue.pop()
        if module in seen:
            continue
        seen.add(module)
        path = _module_path(module, src)
        if path is None:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        queue.extend(_imports(tree, module) - seen)
        builders, loaders = set(), set(_LOADER_ATTRS)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in _LOADER_ATTRS:
                        loaders.add(alias.asname or alias.name)
                    if (node.module or "").endswith("cpp_extension") and alias.name in _CPP_EXTENSION_NAMES:
                        builders.add(alias.asname or alias.name)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            loader = (isinstance(func, ast.Name) and func.id in loaders
                      or isinstance(func, ast.Attribute) and func.attr in _LOADER_ATTRS)
            builder = (isinstance(func, ast.Name) and func.id in builders
                       or isinstance(func, ast.Attribute) and func.attr in _CPP_EXTENSION_NAMES
                       and isinstance(func.value, ast.Name) and func.value.id.endswith("cpp_extension"))
            if not (loader or builder):
                continue
            argument = _name_argument(node)
            if loader and ((isinstance(argument, ast.Constant) and argument.value is None)
                           or _is_noload_cdll(node, tree)):
                continue
            reads_fd = (isinstance(argument, ast.JoinedStr) and len(argument.values) == 2
                        and isinstance(argument.values[0], ast.Constant)
                        and argument.values[0].value == _PROC_FD
                        and isinstance(argument.values[1], ast.FormattedValue))
            if loader and reads_fd:
                # A library loaded from ``/proc/self/fd/<n>`` is the memfd this
                # module created, and ``/proc/self/maps`` names it by the name
                # given to ``memfd_create``; unreadable unless exactly one is legible.
                name = _memfd_name(tree, node, argument.values[1].value)
            else:
                name = _producible_name(argument, tree, node.lineno)
            if name is not None and loader and not reads_fd:
                # A loader attribute takes a PATH, and a glob is matched
                # against the BASENAME of a mapped library (``match``), so the
                # name a site declares is the basename without its suffix.
                name = name.rsplit("/", 1)[-1].removesuffix(".so")
            sites.append({"module": module, "line": node.lineno, "name": name})
    return sites


def _declared_libraries() -> list[dict[str, object]]:
    """Return the wire libraries and the libraries for both stock registries."""
    return [*ext.NATIVE_EXTENSIONS, *ext.NATIVE_LIBRARIES,
            *(entry["library"] for entry in ext.STOCK_KERNEL_OVERRIDES if entry["library"]),
            *(entry["library"] for entry in ext.STOCK_ACTIVATION_OVERRIDES if entry.get("library"))]


def _undeclared(sites: list[dict[str, object]],
                libraries: list[dict[str, object]]) -> list[dict[str, object]]:
    """The readable load sites whose library no published glob matches."""
    globs = [library["filename_glob"] for library in libraries]
    return [s for s in sites if s["name"] is not None
            and not any(fnmatch.fnmatch(f"{s['name']}.so", g) for g in globs)]


def _serving_modules() -> list[str]:
    package = SRC / "tessera" / "serving"
    return sorted(f"tessera.serving.{p.stem}" if p.stem != "__init__" else "tessera.serving"
                  for p in package.glob("*.py"))


# --- the table is the load path's, not a copy of it ---------------------------

def test_the_contract_publishes_exactly_what_this_build_loads():
    contract = load_serving_contract()
    assert contract["native_extensions"] == list(ext.NATIVE_EXTENSIONS)


def test_the_published_name_is_the_constant_the_load_path_asks_for():
    """Not "agrees with": the same name.

    ``kernel_window_gemv._ext`` spells the module ``name="tessera_window_gemv"``
    as a LITERAL (so this contract reader can read it statically), and the
    table publishes ``WINDOW_GEMV_MODULE_NAME``.  Both the literal and the
    constant are asserted here, so a rename on either side is red rather than
    a table and a load path that quietly differ.
    """
    source = (SRC / "tessera" / "kernel_window_gemv.py").read_text(encoding="utf-8")
    assert 'name="tessera_window_gemv"' in source
    assert ext.NATIVE_EXTENSIONS[0]["module_name_prefix"] == ext.WINDOW_GEMV_MODULE_NAME
    assert ext.WINDOW_GEMV_MODULE_NAME == "tessera_window_gemv"


def test_the_mcw1_gather_row_restates_its_loaders_own_constants():
    """tessera#3175: ``ext`` restates the MCW1 gather's module prefix and source, so the serving package
    never imports the module that imports it; each restatement is the loader's own constant, and the
    row is published from contract v89 on, beside the v85 rows."""
    # Read statically, as the scanner reads load sites: the loader module imports torch.
    tree = ast.parse((SRC / "tessera" / "mcw1_gather.py").read_text(encoding="utf-8"))
    loader = {node.targets[0].id: node.value.value for node in tree.body
              if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
              and node.targets[0].id in ("MCW1_GATHER_MODULE_PREFIX", "MCW1_GATHER_SOURCE")}
    assert loader == {"MCW1_GATHER_MODULE_PREFIX": ext.MCW1_GATHER_MODULE_PREFIX,
                      "MCW1_GATHER_SOURCE": ext.MCW1_GATHER_SOURCE}
    row, = (entry for entry in ext.NATIVE_EXTENSIONS if entry["routes"] == ["TESSERA_MCW1"])
    assert (row["module_name_prefix"], row["source"], row["loaded_by"]) == (
        ext.MCW1_GATHER_MODULE_PREFIX, ext.MCW1_GATHER_SOURCE, "tessera.serving.row_gather")
    assert row["lane"] == {"decoder": "mcw1_cuda"} and row["when_unavailable"] == ext._REFUSED
    assert ext.native_extensions_for_version(89) == ext.NATIVE_EXTENSIONS
    assert row not in ext.native_extensions_for_version(88)


def test_the_glob_matches_the_library_torch_actually_writes():
    """The suffix is torch's ``LIB_EXT``, not our guess at a platform."""
    pytest.importorskip("torch")
    from torch.utils import cpp_extension

    entry = ext.NATIVE_EXTENSIONS[0]
    built = f"{entry['module_name_prefix']}{cpp_extension.LIB_EXT}"
    assert fnmatch.fnmatch(built, entry["filename_glob"])
    # The window module name carries no build-identity hash, so the exact file
    # IS the published name plus the suffix.
    assert entry["filename_glob"] == ext.WINDOW_GEMV_MODULE_NAME + "*.so"


def test_the_fallback_the_table_publishes_is_the_window_lane_s():
    """Both residencies substitute the torch window decode without the library."""
    pytest.importorskip("torch")
    from tessera.serving.scheme import MODE_RESIDENT, MODE_STREAMED
    from tessera.serving.telemetry import DECODERS, DECODER_TORCH_WINDOW

    behaviours = ext.NATIVE_EXTENSIONS[0]["when_unavailable"]
    for mode in (MODE_RESIDENT, MODE_STREAMED):
        assert behaviours[mode]["decoder"] in DECODERS
        assert behaviours[mode]["decoder"] == DECODER_TORCH_WINDOW
    # The lane the entry is for: the FP8 and BF16 routes' streamed preparation
    # loads it through ``fp8_gemv``'s module name constant.
    assert ext.NATIVE_EXTENSIONS[0]["routes"] == ["TESSERA_FP8", "TESSERA_BF16"]


def test_each_routed_library_row_is_what_the_routed_stack_does(monkeypatch):
    """tessera#1239: each routed fused row's ``when_unavailable`` and
    ``lane.decoder``, read off ``PackedWindowMoeBundles.adapter`` -- the call
    ``moe_route`` makes at load -- with the library unbuildable and with it
    built, never off this table."""
    pytest.importorskip("torch")
    from tessera import routed_fused as rf
    from tessera.native_window_moe import PackedWindowMoeBundles
    from tessera.serving.dispatch_spec import MODES
    from routed_window_classes_support import descriptors, projection

    class NoToolchain(RuntimeError):
        pass

    def no_toolchain(module, source_module, compile_fn):
        raise NoToolchain(f"Error building extension '{module}'")

    # Two storage classes (the class dispatcher) and one (the uniform kernel), whose
    # experts must then share one rate.
    mixed, uniform = (((0, 2, 768), (2, 4, 1024)), (3, 3, 4, 4)), (((0, 4, 1024),), (4, 4, 4, 4))

    def adapter(library, classes, ext_fn):
        (extents, rates), family = classes, rf.LIBRARIES[library][1]
        with monkeypatch.context() as patch:
            patch.setattr(rf, "fused_routed_window_supported", lambda *args: None)
            patch.setattr(rf, "library_for_device", lambda *args, **kwargs: library)
            patch.setattr(rf, "build_library", no_toolchain)
            patch.setattr(rf, "_ext", ext_fn)
            return PackedWindowMoeBundles(*[projection(rates, family=family) for _ in range(3)], family=family,
                                          expert_classes=descriptors(extents)).adapter()

    routed_rows = {e["module_name_prefix"]: e for e in ext.NATIVE_EXTENSIONS
                   if e["loaded_by"] == "tessera.serving.moe_route" and e["source"] == ext.ROUTED_FUSED_SOURCE}
    assert sorted(routed_rows) == sorted(module for module, _family, _mma8 in rf.LIBRARIES.values())
    wrong = {}
    for library, (module, _family, _mma8) in sorted(rf.LIBRARIES.items()):
        try:
            served = adapter(library, mixed, rf._ext.__wrapped__)
            behaviour = {"status": ext.FALLBACK_SUBSTITUTED, "decoder": served.launch_pair[1]}
        except NoToolchain:
            behaviour = {"status": ext.FALLBACK_REFUSED, "decoder": None}
        stamped = {adapter(library, classes, lambda library: object()).launch_pair[1]
                   for classes in (uniform, mixed)}
        derived = ({mode: behaviour for mode in MODES}, stamped)
        row = routed_rows[module]
        published = (row["when_unavailable"], {row["lane"]["decoder"]})
        if published != derived:
            wrong[module] = {"published": published, "route": derived}
    assert not wrong, f"the routed rows are not what the route does: {wrong}"


# --- the list cannot go quietly short -----------------------------------------

def test_every_native_load_reachable_from_serving_is_declared():
    """The scope note, mechanised.

    Reachability is the criterion because residency is: an extension loaded by
    anything the serving package can import is an extension that can be mapped
    into the serving process, whichever module holds the ``load`` call.
    """
    sites = scan_jit_extension_loads(SRC, _serving_modules())
    assert sites, ("the scan found no native load site at all; the walk is broken, and a "
                   "scan that finds nothing agrees with every table")
    unreadable = [s for s in sites if s["name"] is None]
    assert not unreadable, (
        f"cannot statically read the module name at {unreadable}; a JIT loader that hides its "
        "name from a reader hides it from every consumer of this contract")
    # The Linux registry describes /proc/self/maps. Verify the one macOS load
    # separately, including its platform guard. Every other site needs a row.
    tree = ast.parse((SRC / "tessera/_rust_library.py").read_text())
    guard, = (node for node in ast.walk(tree) if isinstance(node, ast.If)
              and ast.unparse(node.test) == "sys.platform == 'darwin'")
    sites.remove({"module": "tessera._rust_library", "line": guard.body[0].lineno, "name": "engine.dylib"})
    undeclared = _undeclared(sites, _declared_libraries())
    assert not undeclared, (
        f"{undeclared} is loadable from tessera.serving and is not in "
        "the wire or stock library registries in runtime_contract.json. Either it belongs "
        "there -- a library that can be resident in a serving process is a library a "
        "fingerprint must be able to see -- or the route that reaches it should not.")


def test_every_declared_extension_is_actually_loadable_from_serving():
    """The other direction: no entry outlives the code that loaded it."""
    sites = scan_jit_extension_loads(SRC, _serving_modules())
    for library in _declared_libraries():
        assert any(fnmatch.fnmatch(f"{s['name']}.so", library["filename_glob"])
                   for s in sites if s["name"]), (
            f"{library['filename_glob']} is published and no reachable code loads it")


def test_serving_does_not_reach_encoder_modules():
    """Serving routes must not pull producer-only encoder modules into their import closure.

    Shared value tables and ``EncodedUnit`` live in ``tessera._encode_tables`` so
    producer-only native kernels (such as fused Viterbi or LUT elimination) stay
    outside ``tessera.serving`` and never require serving-contract entries.
    """
    seen: set[str] = set()
    queue = list(_serving_modules())
    while queue:
        module = queue.pop()
        if module in seen:
            continue
        seen.add(module)
        path = _module_path(module, SRC)
        if path is None:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        queue.extend(_imports(tree, module) - seen)
    forbidden = {"tessera.encode", "tessera.window_viterbi", "tessera.lut_fused", "tessera.tcq_fused"}
    reached = sorted(seen & forbidden)
    assert not reached, (
        f"tessera.serving transitively imports producer-only module(s) {reached}; "
        "move shared schema/table helpers into tessera._encode_tables instead")


# --- the scanner itself has teeth ---------------------------------------------

def test_the_scanner_finds_an_undeclared_loader_through_an_import(tmp_path):
    """Vacuity check, on a synthetic tree: it must catch a SECOND loader.

    Reachable only through a function-local import from the serving package,
    which is how the real one is reached, so this exercises the walk and not
    just the call matcher.
    """
    root = tmp_path / "src" / "tessera"
    (root / "serving").mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "serving" / "__init__.py").write_text("")
    (root / "serving" / "route.py").write_text(textwrap.dedent("""
        def go():
            from tessera.smuggled import build
            return build()
    """))
    (root / "smuggled.py").write_text(textwrap.dedent("""
        from torch.utils.cpp_extension import load

        def build():
            return load(name="tessera_smuggled", sources=["x.cu"])
    """))
    sites = scan_jit_extension_loads(tmp_path / "src",
                                     ["tessera.serving", "tessera.serving.route"])
    assert [(s["module"], s["name"]) for s in sites] == [
        ("tessera.smuggled", "tessera_smuggled")]


def test_an_undeclared_ctypes_loader_reachable_from_serving_is_still_undeclared(tmp_path):
    """The mutant, for the second block: reading stock_kernel_overrides widens
    what counts as declared, and must not widen it to everything.

    A ``ctypes.CDLL`` of a library neither block publishes, reached from the
    serving package the way an override's install path is, is undeclared
    against the real published globs.  The same site counts as declared only
    once a library with its glob is published.
    """
    root = tmp_path / "src" / "tessera"
    (root / "serving").mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "serving" / "__init__.py").write_text(textwrap.dedent("""
        def register():
            from tessera.serving import smuggled_override
            smuggled_override.install()
    """))
    (root / "serving" / "smuggled_override.py").write_text(textwrap.dedent("""
        import ctypes

        PREFIX = "tessera_smuggled_"

        def install():
            directory = cache_dir()
            key = build_key()
            return ctypes.CDLL(f"{directory}/{PREFIX}{key}.so")
    """))
    sites = scan_jit_extension_loads(tmp_path / "src", ["tessera.serving"])
    assert [(s["module"], s["name"]) for s in sites] == [
        ("tessera.serving.smuggled_override", "tessera_smuggled_0123456789abcdef")]
    assert _undeclared(sites, _declared_libraries()) == sites
    published = {"module_name_prefix": "tessera_smuggled_",
                 "filename_glob": "tessera_smuggled_*.so",
                 "match": ext.MATCH_BASENAME_FNMATCH, "source": "csrc/window_gemv.cu"}
    assert _undeclared(sites, [*_declared_libraries(), published]) == []


def test_only_proven_noload_cdll_calls_leave_the_inventory(tmp_path):
    def scan(body):
        (tmp_path / "loader.py").write_text("import ctypes, os\nfrom os import RTLD_NOLOAD\n" + body)
        return [s["name"] for s in scan_jit_extension_loads(tmp_path, ["loader"])]

    lookup = 'ctypes.CDLL("libamdhip64.so", mode=os.RTLD_NOLOAD | os.RTLD_LAZY)'
    direct = 'ctypes.CDLL("libamdhip64.so", RTLD_NOLOAD | os.RTLD_LOCAL | ctypes.RTLD_LOCAL)'
    assert scan(lookup) == []
    assert scan(direct) == []
    assert scan('from ctypes import CDLL\nCDLL("libamdhip64.so", mode=os.RTLD_NOLOAD)') == []
    for mode in ("os.RTLD_LAZY", "os.RTLD_NOLOAD | os.RTLD_GLOBAL", "os.RTLD_NOLOAD | os.RTLD_NOW",
                 "flags", "4", "os.RTLD_NOLOAD & os.RTLD_LAZY"):
        assert scan(f'ctypes.CDLL("libamdhip64.so", mode={mode})') == ["libamdhip64"], mode
    for site in (
        'ctypes.CDLL("libamdhip64.so")', 'ctypes.cdll.LoadLibrary("libamdhip64.so")',
        'from ctypes import CDLL as open_lib\nopen_lib("libamdhip64.so")',
        'setattr(os, "RTLD_NOLOAD", 0)\n' + lookup,
        lookup.replace("CDLL", "LoadLibrary"), lookup.replace("ctypes.CDLL", "torch.ops.load_library"),
        lookup.replace("ctypes", "other"), "os.RTLD_NOLOAD = 0\n" + lookup,
        "def f(os):\n    " + lookup, "def f(ctypes):\n    " + lookup,
        "from other import *\n" + lookup, "from other import os\n" + lookup,
        "def f():\n    RTLD_NOLOAD = 0\n    " + direct,
        "def f():\n    global os\n    os = other\n" + lookup,
        "[(os := other) for i in items]\n" + lookup,
    ):
        assert scan(site) == ["libamdhip64"], site


def _memfd_loader(tmp_path, body: str):
    root = tmp_path / "src" / "tessera"
    (root / "serving").mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "serving" / "__init__.py").write_text("from tessera import loader\n")
    (root / "loader.py").write_text(textwrap.dedent(body))
    return scan_jit_extension_loads(tmp_path / "src", ["tessera.serving"])


def test_a_memfd_load_is_named_by_its_memfd_and_libc_maps_nothing(tmp_path):
    """``CDLL(f"/proc/self/fd/{fd}")`` maps the memfd this module created, which
    ``/proc/self/maps`` names ``memfd:<name>``; ``CDLL(None)`` maps nothing new."""
    sites = _memfd_loader(tmp_path, """
        import ctypes, os

        NAME = "tessera-wire-rs.so"
        libc = ctypes.CDLL(None, use_errno=True)

        def load():
            fd = os.memfd_create(NAME.encode(), 0)
            return ctypes.CDLL(f"/proc/self/fd/{fd}")
    """)
    assert [(s["module"], s["name"]) for s in sites] == [("tessera.loader", "memfd:tessera-wire-rs.so")]
    assert _undeclared(sites, _declared_libraries()) == []


def test_a_memfd_passed_to_a_loader_helper_is_traced_through_the_call(tmp_path):
    sites = _memfd_loader(tmp_path, """
        import ctypes, os

        NAME = "tessera-wire-rs.so"

        def load():
            held = []
            held.append(os.memfd_create(NAME.encode(), 0))
            return _open(held[0])

        def _open(sealed):
            return ctypes.CDLL(f"/proc/self/fd/{sealed}")
    """)
    assert [s["name"] for s in sites] == ["memfd:tessera-wire-rs.so"]


@pytest.mark.parametrize("rebinding", [
    "fd = os.open(path, os.O_RDONLY)",
    "fd, _ = os.open(path, os.O_RDONLY), 0",
    "fd += 0",
    "for fd in (os.open(path, os.O_RDONLY),): pass",
])
def test_a_memfd_descriptor_rebound_before_the_load_is_unreadable(tmp_path, rebinding):
    """Provenance needs ONE binding: a descriptor name that is also bound to anything
    else in the function may hold that instead, so the load site fails closed."""
    sites = _memfd_loader(tmp_path, f"""
        import ctypes, os

        def load(path):
            fd = os.memfd_create(b"tessera-wire-rs.so", 0)
            {rebinding}
            return ctypes.CDLL(f"/proc/self/fd/{{fd}}")
    """)
    assert [s["name"] for s in sites] == [None]


def test_a_rebound_parameter_or_an_odd_list_is_unreadable(tmp_path):
    sites = _memfd_loader(tmp_path, """
        import ctypes, os

        def load(path):
            held = []
            held.append(os.memfd_create(b"tessera-wire-rs.so", 0))
            held.append(os.open(path, os.O_RDONLY))
            return _open(held[1])

        def _open(sealed):
            return ctypes.CDLL(f"/proc/self/fd/{sealed}")

        def go():
            fd = os.memfd_create(b"tessera-wire-rs.so", 0)
            return reload(fd)

        def reload(sealed):
            sealed = os.open("/etc/hostname", os.O_RDONLY)
            return ctypes.CDLL(f"/proc/self/fd/{sealed}")
    """)
    assert [s["name"] for s in sites] == [None, None]


def test_a_load_of_an_unrelated_fd_is_not_credited_to_a_memfd_elsewhere(tmp_path):
    """The declared memfd name must come from the fd actually loaded, not from any
    ``memfd_create`` the module happens to contain."""
    sites = _memfd_loader(tmp_path, """
        import ctypes, os

        NAME = "tessera-wire-rs.so"

        def decoy():
            return os.memfd_create(NAME.encode(), 0)

        def load(path):
            fd = os.open(path, os.O_RDONLY)
            return ctypes.CDLL(f"/proc/self/fd/{fd}")
    """)
    assert [s["name"] for s in sites] == [None]


def test_a_memfd_load_with_no_legible_memfd_name_is_unreadable(tmp_path):
    sites = _memfd_loader(tmp_path, """
        import ctypes, os

        def load(name):
            fd = os.memfd_create(name, 0)
            return ctypes.CDLL(f"/proc/self/fd/{fd}")
    """)
    assert [s["name"] for s in sites] == [None]
    other = _memfd_loader(tmp_path / "other", """
        import ctypes, os

        def load():
            fd = os.memfd_create(b"smuggled.so", 0)
            return ctypes.CDLL(f"/proc/self/fd/{fd}")
    """)
    assert [s["name"] for s in other] == ["memfd:smuggled.so"]
    assert _undeclared(other, _declared_libraries()) == other


def test_the_scanner_refuses_a_load_site_it_cannot_read(tmp_path):
    root = tmp_path / "src" / "tessera" / "serving"
    root.mkdir(parents=True)
    (root.parent / "__init__.py").write_text("")
    (root / "__init__.py").write_text(textwrap.dedent("""
        from torch.utils.cpp_extension import load

        def build(chosen):
            return load(name=chosen, sources=["x.cu"])
    """))
    sites = scan_jit_extension_loads(tmp_path / "src", ["tessera.serving"])
    assert [s["name"] for s in sites] == [None]



def _shared_builder_sites(tmp_path, *, name='f"{PREFIX}{key}"',
                          owner='Build()', extra='', other=''):
    root = tmp_path / "src" / "tessera"
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "builder.py").write_text(textwrap.dedent(f"""
        import ctypes
        from pathlib import Path
        from torch.utils.cpp_extension import load
        PREFIX = "tessera_shared_"
        class Build:
            def __init__(self):
                self.name = {name}
                {extra}
                self.library_path = Path(directory) / f"{{self.name}}.so"
                load(name=self.name, sources=["x.cu"])
        class Runtime:
            def __init__(self):
                self.build = {owner}
                ctypes.CDLL(str(self.build.library_path))
        {other}
    """))
    return scan_jit_extension_loads(tmp_path / "src", ["tessera.builder"])


def test_shared_builder_name_and_retained_path_have_one_inventory_identity(tmp_path):
    sites = _shared_builder_sites(tmp_path)
    assert [s['name'] for s in sites] == ['tessera_shared_'+_VARIES]*2
    assert _undeclared(sites, []) == sites
    assert _undeclared(sites, [{'filename_glob':'tessera_shared_*.so'}]) == []


@pytest.mark.parametrize('changes,expected', [
    ({'name':'chosen'}, [None,None]),
    ({'owner':'dynamic_builder()'}, ['tessera_shared_'+_VARIES,None]),
    ({'extra':'self.name = chosen'}, [None,None]),
    ({'name':'self.name'}, [None,None]),
    ({'other':'class Other: name = "tessera_foreign"'}, ['tessera_shared_'+_VARIES]*2),
])
def test_shared_builder_inventory_refuses_opaque_or_ambiguous_names(tmp_path, changes, expected):
    assert [s['name'] for s in _shared_builder_sites(tmp_path, **changes)] == expected

def _compiler_result_sites(tmp_path, *, builder="load", module_name='"tessera_compiler_result"',
                           is_python="False", extra=""):
    root = tmp_path / "src" / "tessera"
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(textwrap.dedent(f"""
        import ctypes
        from torch.utils.cpp_extension import load
        {extra}
        def build():
            name = {module_name}
            built = {builder}(name=name, sources=["x.cu"], is_python_module={is_python})
            ctypes.CDLL(str(built))
    """))
    return scan_jit_extension_loads(tmp_path / "src", ["tessera"])


def test_compiler_returned_library_path_keeps_its_explicit_inventory_name(tmp_path):
    sites = _compiler_result_sites(tmp_path)
    assert [site["name"] for site in sites] == ["tessera_compiler_result"] * 2
    assert _undeclared(sites, []) == sites
    assert not _undeclared(sites, [{"filename_glob": "tessera_compiler_result.so"}])


@pytest.mark.parametrize("changes,expected", [
    ({"builder": "choose_runtime_library"}, [None]),
    ({"module_name": "unknown_name"}, [None, None]),
    ({"is_python": "True"}, ["tessera_compiler_result", None]),
    ({"is_python": "False, is_standalone=True"}, ["tessera_compiler_result", None]),
    ({"extra": "load = choose_runtime_library"}, ["tessera_compiler_result", None]),
])
def test_compiler_result_proof_keeps_opaque_and_rebound_factories_unreadable(tmp_path, changes, expected):
    assert [site["name"] for site in _compiler_result_sites(tmp_path, **changes)] == expected


def test_the_scanner_does_not_trip_on_an_ordinary_load(tmp_path):
    root = tmp_path / "src" / "tessera" / "serving"
    root.mkdir(parents=True)
    (root.parent / "__init__.py").write_text("")
    (root / "__init__.py").write_text(textwrap.dedent("""
        import json

        def read(handle):
            return json.load(handle)
    """))
    assert scan_jit_extension_loads(tmp_path / "src", ["tessera.serving"]) == []


# --- the validator refuses a table that drifted -------------------------------

def _mutated(**changes):
    import copy

    contract = copy.deepcopy(load_serving_contract())
    contract["native_extensions"][0].update(changes)
    return contract


def test_a_missing_block_is_refused():
    import copy

    contract = copy.deepcopy(load_serving_contract())
    del contract["native_extensions"]
    with pytest.raises(ValueError, match="missing.*native_extensions"):
        validate_serving_contract(contract)


def test_a_dropped_entry_is_refused():
    import copy

    contract = copy.deepcopy(load_serving_contract())
    contract["native_extensions"] = []
    with pytest.raises(ValueError, match="not what this build loads"):
        validate_serving_contract(contract)


def test_the_contract_publishes_exactly_the_pinned_libraries_this_build_loads():
    from tessera import native_wire

    contract = load_serving_contract()
    assert contract["contract_version"] >= 84
    assert contract["native_libraries"] == ext.NATIVE_LIBRARIES
    (library,) = ext.NATIVE_LIBRARIES
    assert library["sha256"] == {m: pin for m, (_path, pin) in native_wire.PINNED.items()}
    assert library["abi_version"] == native_wire.ABI_VERSION
    assert library["loaded_by"] == native_wire.__name__
    # The mapping a load makes is ``memfd:<MEMFD_NAME> (deleted)``
    # (tests/test_wire_rs_parity.py::test_the_published_glob_matches_the_mapping_a_load_makes).
    assert library["filename_glob"] == f"memfd:{native_wire.MEMFD_NAME}*"


@pytest.mark.parametrize("change, message", [
    (lambda c: c.pop("native_libraries"), "missing.*native_libraries"),
    (lambda c: c["native_libraries"][0]["sha256"].update(x86_64="0" * 64), "not what this build loads"),
    (lambda c: c["native_libraries"].clear(), "not what this build loads"),
    # A v83 document carries the extension rows v83 published (v85 moved three).
    (lambda c: c.update(contract_version=83, native_extensions=ext.native_extensions_for_version(83)),
     "first appears in contract v84"),
    (lambda c: c.update(contract_version=83, native_extensions=ext.native_extensions_for_version(83),
                        native_libraries=None), "first appears in contract v84"),
    (lambda c: c.update(native_libraries=None), "not what this build loads"),
])
def test_a_wrong_native_libraries_block_is_refused(change, message):
    import copy

    contract = copy.deepcopy(load_serving_contract())
    change(contract)
    with pytest.raises(ValueError, match=message):
        validate_serving_contract(contract)


def test_a_glob_that_matches_nothing_the_load_path_builds_is_refused():
    contract = _mutated(filename_glob="tessera_nvfp4.so")
    with pytest.raises(ValueError, match="not what this build loads"):
        validate_serving_contract(contract)


def test_an_optional_boolean_is_not_an_answer():
    """The shape the issue proposed, refused by name.

    ``optional: true`` says absence is survivable somewhere; it does not say
    which serve ran instead, and the answer differs by residency.
    """
    import copy

    contract = copy.deepcopy(load_serving_contract())
    entry = contract["native_extensions"][0]
    del entry["when_unavailable"]
    entry["optional"] = True
    with pytest.raises(ValueError, match="not what this build loads"):
        validate_serving_contract(contract)


@pytest.mark.parametrize("field, value, message", [
    ("match", "prefix", "match is"),
    ("source", "csrc/absent.cu", "not packaged with this build"),
    ("loaded_by", "tessera.kernel_window_gemv", "loaded_by is"),
    ("routes", ["TESSERA_INVENTED"], "routes names"),
])
def test_a_structurally_wrong_entry_is_refused(field, value, message, monkeypatch):
    """With the authority check stood down, so the STRUCTURE checks are reached.

    The equality against ``ext.NATIVE_EXTENSIONS`` would refuse every one of
    these first, and then nothing below it would ever run -- which is how a
    validator grows unreachable branches.
    """
    import copy

    contract = copy.deepcopy(load_serving_contract())
    contract["native_extensions"][0][field] = value
    monkeypatch.setattr(ext, "NATIVE_EXTENSIONS", contract["native_extensions"])
    with pytest.raises(ValueError, match=message):
        validate_serving_contract(contract)


@pytest.mark.parametrize("behaviours, message", [
    ({"resident": {"status": "substituted", "decoder": "torch_materialize_stock"}},
     "exactly the residencies"),
    ({"resident": {"status": "substituted", "decoder": None},
      "streamed": {"status": "refused", "decoder": None}},
     "substitutes and names no decoder"),
    ({"resident": {"status": "substituted", "decoder": "torch_materialize_stock"},
      "streamed": {"status": "refused", "decoder": "torch_materialize_stock"}},
     "refuses and still names a decoder"),
])
def test_a_fallback_block_that_answers_the_wrong_question_is_refused(
        behaviours, message, monkeypatch):
    import copy

    contract = copy.deepcopy(load_serving_contract())
    contract["native_extensions"][0]["when_unavailable"] = behaviours
    monkeypatch.setattr(ext, "NATIVE_EXTENSIONS", contract["native_extensions"])
    with pytest.raises(ValueError, match=message):
        validate_serving_contract(contract)


# --- the stock-kernel overrides block (contract v54) --------------------------

def test_the_contract_publishes_exactly_the_overrides_this_build_installs():
    contract = load_serving_contract()
    assert contract["stock_kernel_overrides"] == list(ext.STOCK_KERNEL_OVERRIDES)


def _override(**changes):
    """A legible synthetic entry, built from files and modules this build has."""
    entry = {
        "kind": "attention_backend",
        "overrides": {"backend": "FLASHINFER_MLA_SPARSE_SM120",
                      "kernel": "sparse_mla_prefill_mg_kernel"},
        "enabled_by": "TESSERA_SYNTHETIC_OVERRIDE",
        "default": ext.OVERRIDE_DEFAULT_OFF,
        "loaded_by": "tessera.serving.ext",
        "library": {"module_name_prefix": "tessera_synthetic_override_",
                    "filename_glob": "tessera_synthetic_override_*.so",
                    "match": ext.MATCH_BASENAME_FNMATCH,
                    "source": ext.WINDOW_GEMV_SOURCE},
        "required_identity": ext.IDENTITY_BITWISE_VS_STOCK,
        "evidence": [],
    }
    entry.update(changes)
    return entry


def _with_overrides(monkeypatch, *entries):
    """The packaged contract carrying ``entries``, with the authority check stood
    down so the STRUCTURE checks are reached (as for native_extensions above)."""
    import copy

    contract = copy.deepcopy(load_serving_contract())
    contract["stock_kernel_overrides"] = list(entries)
    monkeypatch.setattr(ext, "STOCK_KERNEL_OVERRIDES", contract["stock_kernel_overrides"])
    return contract


@pytest.mark.parametrize("changes", [
    {},
    {"library": None},
    {"evidence": [{"gate": "served TR3", "receipt": "docs/measurements/x.md"}]},
])
def test_a_legible_override_is_admitted(monkeypatch, changes):
    # Each synthetic installed table needs a fresh monkeypatch scope. Reading
    # the real empty packaged contract while a prior synthetic table is still
    # installed correctly fails its authority check.
    validate_serving_contract(_with_overrides(monkeypatch, _override(**changes)))


@pytest.fixture
def stock_activation(monkeypatch):
    contract = load_serving_contract()
    entries = contract["stock_activation_overrides"]
    assert entries == list(ext.STOCK_ACTIVATION_OVERRIDES)
    entries.clear()
    entries.append(dict(activation_operator="e2m1_group16_ue4m3_dynamic_t2",
                        stock_quant_method="compressed-tensors",
                        qualified_runtime={"platform": "sm_121", "runtime_image": contract["versions"]["default_serve_image"],
                                           "source_digests": {"vllm.test": "ab" * 32}},
                        overrides={"method": "CompressedTensorsW4A4Nvfp4MoEMethod"},
                        loaded_by="tessera.serving.ext", evidence=[]))
    with pytest.raises(ValueError, match="what this build installs"):
        validate_serving_contract(contract)
    monkeypatch.setattr(ext, "STOCK_ACTIVATION_OVERRIDES", entries)
    validate_serving_contract(contract)
    return contract, entries


def test_stock_activation_override_binds_the_installed_library(stock_activation):
    contract, [row] = stock_activation
    library = row["library"] = _override()["library"]
    validate_serving_contract(contract)
    assert library in _declared_libraries()
    assert Path(ext.native_source_path(library["module_name_prefix"])).name == Path(library["source"]).name
    for other in (ext.NATIVE_EXTENSIONS[0], ext.STOCK_KERNEL_OVERRIDES[0]["library"]):
        row["library"] = {k: other[k] for k in library}
        with pytest.raises(ValueError, match="also matches"):
            validate_serving_contract(contract)


@pytest.mark.parametrize("change", [
    {"stock_quant_method": "another-method"}, {"activation_operator": "e4m3_per_row_unfloored_t2"},
    {"qualified_runtime": {"platform": "gfx1151"}}, {"library": None},
])
def test_stock_activation_scope_can_select_a_distinct_override(stock_activation, change):
    contract, entries = stock_activation
    entries[0]["library"] = _override()["library"]
    if "qualified_runtime" in change:
        change = {"qualified_runtime": entries[0]["qualified_runtime"] | change["qualified_runtime"]}
    entries.append(dict(entries[0], **change))
    validate_serving_contract(contract)


def test_stock_activation_rejects_duplicate_scope(stock_activation):
    contract, entries = stock_activation
    entries.append(dict(entries[0], overrides={"method": "OtherMethod"}, library=None,
                        qualified_runtime=dict(reversed(entries[0]["qualified_runtime"].items()))))
    with pytest.raises(ValueError, match="duplicate.*compressed-tensors"):
        validate_serving_contract(contract)


@pytest.mark.parametrize("field,invalid", [
    ("stock_quant_method", " "), ("stock_quant_method", 1), ("qualified_runtime", {}),
    ("qualified_runtime", "sm_121"), ("required_quant_method", "tessera_activation_v1"),
    ("enabled_by", "TESSERA_SYNTHETIC_OVERRIDE"),
])
def test_stock_activation_rejects_invalid_fields(stock_activation, field, invalid):
    contract, [row] = stock_activation
    row[field] = invalid
    with pytest.raises(ValueError, match=field):
        validate_serving_contract(contract)


@pytest.mark.parametrize("field,value", [
    ("platform", []), ("platform", "SM121"), ("mode", "eager"), ("runtime_image", "floating"),
    ("source_digests", {}), ("source_digests", []), ("source_digests", {"": "ab" * 32}),
    ("source_digests", {"vllm.test": "abcd"}),
])
def test_stock_activation_names_invalid_runtime_field(stock_activation, field, value):
    contract, [row] = stock_activation
    row["qualified_runtime"][field] = value
    with pytest.raises(ValueError, match=field):
        validate_serving_contract(contract)


def test_stock_t2_publishes_packaged_cuda_source():
    import hashlib

    [row] = [r for r in load_serving_contract()["stock_activation_overrides"]
             if r["loaded_by"] == "tessera.serving.stock_nvfp4_t2"]
    lib = row["library"]
    source = Path(ext.native_source_path(lib["module_name_prefix"]))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == lib["source_sha256"]


@pytest.mark.parametrize("field", ["stock_quant_method", "qualified_runtime"])
def test_stock_activation_requires_checkpoint_and_scope(stock_activation, field):
    contract, [row] = stock_activation
    del row[field]
    with pytest.raises(ValueError, match=field):
        validate_serving_contract(contract)


def test_a_missing_overrides_block_is_refused():
    import copy

    contract = copy.deepcopy(load_serving_contract())
    del contract["stock_kernel_overrides"]
    with pytest.raises(ValueError, match="missing.*stock_kernel_overrides"):
        validate_serving_contract(contract)


def test_an_override_this_build_does_not_install_is_refused():
    import copy

    contract = copy.deepcopy(load_serving_contract())
    contract["stock_kernel_overrides"] = [_override()]
    with pytest.raises(ValueError, match="not what this build installs"):
        validate_serving_contract(contract)


@pytest.mark.parametrize("changes, message", [
    ({"kind": "unquantized_gemm"}, "kind is"),
    ({"overrides": {"backend": "FLASHINFER_MLA_SPARSE_SM120"}}, r"overrides is missing \['kernel'\]"),
    ({"overrides": {"backend": "X", "kernel": "k", "layer": "l"}}, "overrides carries unknown"),
    ({"overrides": {"backend": "", "kernel": "k"}}, "must name the stock object"),
    ({"enabled_by": "MLA_PREFILL"}, "enabled_by must be the TESSERA_"),
    ({"default": "on"}, "default is 'on'"),
    ({"loaded_by": "tessera.kernel_window_gemv"}, "loaded_by is"),
    ({"required_identity": "allclose"}, "required_identity is 'allclose'"),
    ({"evidence": {}}, "evidence must be a JSON array"),
    ({"evidence": [{"gate": "served TR3"}]}, r"evidence\[0\] is missing \['receipt'\]"),
    ({"library": {"module_name_prefix": "tessera_synthetic_override_",
                  "filename_glob": "tessera_synthetic_override_*.so",
                  "match": "prefix", "source": ext.WINDOW_GEMV_SOURCE}}, "match is"),
    ({"library": {"module_name_prefix": "tessera_synthetic_override_",
                  "filename_glob": "tessera_synthetic_override_*.so",
                  "match": ext.MATCH_BASENAME_FNMATCH, "source": "csrc/absent.cu"}},
     "not packaged with this build"),
    # A prefix a native_extensions glob already matches: the window GEMV's
    # glob is ``tessera_window_gemv*.so``.
    ({"library": {"module_name_prefix": "tessera_window_gemv_prefill_",
                  "filename_glob": "tessera_window_gemv_prefill_*.so",
                  "match": ext.MATCH_BASENAME_FNMATCH, "source": ext.WINDOW_GEMV_SOURCE}},
     "also matches"),
])
def test_an_illegible_override_is_refused(changes, message, monkeypatch):
    with pytest.raises(ValueError, match=message):
        validate_serving_contract(_with_overrides(monkeypatch, _override(**changes)))


def test_one_flag_installs_one_override(monkeypatch):
    second = _override(library={**_override()["library"],
                                "module_name_prefix": "tessera_synthetic_second_",
                                "filename_glob": "tessera_synthetic_second_*.so"})
    with pytest.raises(ValueError, match="installs two overrides"):
        validate_serving_contract(_with_overrides(monkeypatch, _override(), second))


def test_the_install_path_is_held_to_its_published_entry(monkeypatch):
    """``stock_kernel_override_refusal`` is the install path's whole permission."""
    from tessera.serving.contract import stock_kernel_override_refusal

    entry = _override()
    contract = _with_overrides(monkeypatch, entry)
    validate_serving_contract(contract)
    asking = dict(kind=entry["kind"], overrides=entry["overrides"], loaded_by=entry["loaded_by"],
                  library_prefix=entry["library"]["module_name_prefix"], contract=contract)
    assert stock_kernel_override_refusal("TESSERA_SYNTHETIC_OVERRIDE", **asking) is None
    assert "publishes no stock_kernel_overrides entry enabled by TESSERA_OTHER" in (
        stock_kernel_override_refusal("TESSERA_OTHER", **asking))
    for field, value in (("kind", "unquantized_linear"),
                         ("overrides", {**entry["overrides"], "kernel": "another_kernel"}),
                         ("loaded_by", "tessera.serving.other_backend"),
                         ("library_prefix", "tessera_other_")):
        reason = stock_kernel_override_refusal("TESSERA_SYNTHETIC_OVERRIDE",
                                               **{**asking, field: value})
        assert reason is not None and "this install would use" in reason, (field, reason)
    # With no document passed, the PACKAGED contract is the one read, and it
    # publishes nothing under the synthetic flag.
    monkeypatch.undo()
    assert stock_kernel_override_refusal(
        "TESSERA_SYNTHETIC_OVERRIDE", kind="attention_backend", overrides={},
        loaded_by="tessera.serving.ext", library_prefix=None) is not None


# --- one source, one path (#134) ------------------------------------------------

def test_there_is_one_window_gemv_source_and_it_is_the_published_one():
    """One ``window_gemv.cu`` under ``src/``, at the path the contract
    publishes and the loader resolves through ``ext.native_source_path``.  Two
    byte-identical copies were a test away from drifting; one file cannot."""
    import os
    from pathlib import Path

    from tessera.serving import ext
    src = Path(__file__).resolve().parents[1] / "src"
    copies = sorted(p for p in src.rglob("window_gemv.cu"))
    published = Path(ext.native_source_path(ext.WINDOW_GEMV_MODULE_NAME))
    assert copies == [published], copies
    assert published == Path(ext.csrc_dir()) / "window_gemv.cu"
    entry = next(e for e in ext.NATIVE_EXTENSIONS
                 if e["module_name_prefix"] == ext.WINDOW_GEMV_MODULE_NAME)
    assert entry["source"] == ext.WINDOW_GEMV_SOURCE == "csrc/window_gemv.cu"
    assert os.path.isfile(published)


def test_native_source_path_resolves_every_published_source_and_nothing_else():
    import os

    from tessera.serving import ext
    for entry in ext.NATIVE_EXTENSIONS:
        path = ext.native_source_path(entry["module_name_prefix"])
        assert path == os.path.join(ext.csrc_dir(), *entry["source"].split("/")[1:])
        assert os.path.isfile(path)
    with pytest.raises(KeyError, match="no native extension"):
        ext.native_source_path("tessera_absent")


# ---------------------- an explicit toolkit chosen after torch's import ------


def _fake_toolkit(tmp_path, name: str, version: str):
    """A directory shaped like a CUDA toolkit, with an executable ``bin/nvcc``."""
    root = tmp_path / name
    (root / "bin").mkdir(parents=True)
    nvcc = root / "bin" / "nvcc"
    nvcc.write_text(f"#!/bin/sh\necho 'fake nvcc {version}'\n")
    nvcc.chmod(0o755)
    return root


# -------- an explicit toolkit chosen after torch's import (issue #298) -------
#
# ``CUDA_HOME``/``CUDA_PATH`` in the environment is an operator NAMING a
# toolkit, and ``ext.py``'s TOOLCHAIN note says that choice always wins.  It
# can only win if it reaches the mechanism the build reads: ``load()`` takes
# its nvcc from ``cpp_extension.CUDA_HOME``, a module global torch freezes at
# IMPORT, so a choice made after that import is adopted into that global as
# well as the environment or it is a report about a compiler nothing runs.
# The prior cached root is what decides the two shapes of that mismatch -- a
# complete one silently builds with the previous toolkit, an incomplete one
# fails the build while the resolver reports a complete selected toolkit -- so
# both are cases here.  CPU-only and fully mocked: fake toolkits with
# executable ``bin/nvcc`` scripts, nothing is compiled.


def _incomplete_toolkit(tmp_path, name: str):
    """A toolkit root that EXISTS and holds no compiler (the partial install)."""
    root = tmp_path / name
    (root / "include").mkdir(parents=True)
    return root


def _clear_toolkit_environment(monkeypatch):
    """Unset the toolkit variables, registered so the test restores them.

    ``monkeypatch.delenv`` of an already-absent name records nothing to undo,
    and the resolver SETS ``CUDA_HOME`` -- so a bare ``delenv`` would leak this
    test's adoption into the rest of the session.
    """
    import os

    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))   # _resolve_ninja may prepend
    monkeypatch.delenv("PYTORCH_NVCC", raising=False)
    for var in ("CUDA_HOME", "CUDA_PATH"):
        monkeypatch.setenv(var, "registered-for-restore")
        monkeypatch.delenv(var)


@pytest.mark.parametrize("prior", ["complete", "incomplete", "unset"])
@pytest.mark.parametrize("variable", ["CUDA_HOME", "CUDA_PATH"])
def test_an_explicit_toolkit_chosen_after_torch_import_is_the_one_the_build_runs(
        tmp_path, monkeypatch, prior, variable):
    import os

    torch = pytest.importorskip("torch")   # collectable without it (tessera#309)
    from torch.utils import cpp_extension

    tag = f"{prior}-{variable}"
    selected = _fake_toolkit(tmp_path, f"cuda-selected-{tag}", "SELECTED")
    cached = {
        "complete": lambda: str(_fake_toolkit(tmp_path, f"cuda-old-{tag}", "OLD")),
        "incomplete": lambda: str(_incomplete_toolkit(tmp_path, f"cuda-partial-{tag}")),
        "unset": lambda: None,
    }[prior]()

    _clear_toolkit_environment(monkeypatch)
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", cached)   # frozen at torch's import
    monkeypatch.setenv(variable, str(selected))               # the operator's choice, after

    assert ext._resolve_cuda_home(torch) == str(selected)
    assert ext._nvcc_for_build() == os.path.join(str(selected), "bin", "nvcc"), (
        "the resolver's answer must BE the build's compiler: cpp_extension.load "
        "builds <cpp_extension.CUDA_HOME>/bin/nvcc and never reads the environment")
    assert cpp_extension.CUDA_HOME == str(selected)
    assert os.environ["CUDA_HOME"] == str(selected)
    report = ext.toolchain_report(torch)
    assert report["cuda_home"] == str(selected)
    assert report["nvcc"] == ext._nvcc_for_build()


def test_a_refused_explicit_toolkit_does_not_leave_another_one_compiling(tmp_path, monkeypatch):
    """An explicit root with no ``nvcc`` stays fail-closed -- and the toolkit
    the operator did NOT name does not quietly take its place."""
    import os

    torch = pytest.importorskip("torch")   # collectable without it (tessera#309)
    from torch.utils import cpp_extension

    chosen = _incomplete_toolkit(tmp_path, "cuda-chosen-empty")
    other = _fake_toolkit(tmp_path, "cuda-other", "OTHER")

    _clear_toolkit_environment(monkeypatch)
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", str(other))
    monkeypatch.setenv("CUDA_HOME", str(chosen))

    assert ext._resolve_cuda_home(torch) is None
    assert ext.toolchain_report(torch)["complete"] is False
    assert ext._nvcc_for_build() == os.path.join(str(chosen), "bin", "nvcc"), (
        "a refused explicit selection must not leave the displaced toolkit as the "
        "build's compiler: the operator named a root and the build looks there")
    assert os.environ["CUDA_HOME"] == str(chosen)


def test_mapped_file_device_uses_exact_held_fd_mount(monkeypatch):
    """Kernel superblock device, not a filesystem's virtual st_dev (#915)."""
    from tessera.native_identity import mapped_file_device
    metadata = {"/proc/self/fdinfo/17": "pos:\t0\nmnt_id:\t42\n",
                "/proc/self/mountinfo": "9 1 8:2 / /other rw - ext4 /dev/other rw\n42 1 0:30 / / rw - btrfs /dev/root rw\n"}
    monkeypatch.setattr(Path, "read_text", lambda path: metadata[str(path)])
    assert mapped_file_device(17) == (0, 30)


@pytest.mark.parametrize("fdinfo,mountinfo", [
    ("pos:\t0\n", "42 1 0:30 / / rw - btrfs /dev/root rw\n"),
    ("mnt_id:\t42\nmnt_id:\t43\n", "42 1 0:30 / / rw - btrfs /dev/root rw\n"),
    ("mnt_id:\t42\n", "9 1 8:2 / /other rw - ext4 /dev/other rw\n"),
    ("mnt_id:\t42\n", "42 1 0:30 / / rw\n42 1 0:30 / / rw\n"),
    ("mnt_id:\t42\n", "42 1 bad:device / / rw\n"),
    ("mnt_id:\t42\n", "42 1 30 / / rw\n"),
])
def test_mapped_file_device_refuses_missing_or_ambiguous_mount_provenance(monkeypatch, fdinfo, mountinfo):
    from tessera.native_identity import mapped_file_device
    metadata = {"/proc/self/fdinfo/17": fdinfo, "/proc/self/mountinfo": mountinfo}
    monkeypatch.setattr(Path, "read_text", lambda path: metadata[str(path)])
    with pytest.raises(RuntimeError, match="mount"):
        mapped_file_device(17)


def test_mapped_file_device_reads_the_fd_mount_id_once(monkeypatch):
    """The descriptor's identity is one read, not one per mountinfo line (#949)."""
    from tessera.native_identity import mapped_file_device
    metadata = {"/proc/self/fdinfo/17": "pos:\t0\nmnt_id:\t42\n",
                "/proc/self/mountinfo": "9 1 8:2 / /a rw - ext4 /dev/a rw\n"
                                        "10 1 8:3 / /b rw - ext4 /dev/b rw\n"
                                        "42 1 0:30 / / rw - btrfs /dev/root rw\n"}
    reads = []

    def read_text(path):
        reads.append(str(path))
        return metadata[str(path)]

    monkeypatch.setattr(Path, "read_text", read_text)
    assert mapped_file_device(17) == (0, 30)
    assert reads.count("/proc/self/fdinfo/17") == 1, reads


def test_mapped_file_device_names_an_incomplete_fd_identity_with_no_mounts(monkeypatch):
    """An unreadable descriptor identity is refused as such, whatever the table holds."""
    from tessera.native_identity import mapped_file_device
    metadata = {"/proc/self/fdinfo/17": "pos:\t0\n", "/proc/self/mountinfo": ""}
    monkeypatch.setattr(Path, "read_text", lambda path: metadata[str(path)])
    with pytest.raises(RuntimeError, match="native file mount identity is incomplete"):
        mapped_file_device(17)


def test_legacy_dense_dispatch_borrows_planes_without_owning_vectors():
    """#913: the default per-role entry must not allocate role containers.

    This source-contract control is not native timing or compilation evidence;
    the existing CUDA dense identity controls still qualify changed binaries.
    """
    source = Path(ext.native_source_path("tessera_routed_fused_value")).read_text()
    signature = re.search(r"\bvoid dense_launch\s*\((.*?)\)\s*\{", source, re.S)
    assert signature is not None
    parameters = signature.group(1)
    assert "std::vector" not in parameters, "native dense_launch must borrow plane arrays"
    planes = re.findall(r"c10::ArrayRef<torch::Tensor>\s+(\w+)", parameters)
    assert planes, "native dense_launch must borrow plane arrays, not own vectors"
    assert not re.search(r"\btorch::Tensor\s+\w+", parameters), "helper Tensor handles must be borrowed"
    legacy = re.search(r"\bvoid dense_forward\s*\([^)]*\)\s*\{(.*?)^\}", source, re.S | re.M)
    assert legacy is not None
    body = legacy.group(1)
    assert "std::vector" not in body
    views = re.findall(r"c10::ArrayRef<torch::Tensor>\(&\w+,\s*1\)", body)
    assert len(views) == len(planes), "every legacy plane must borrow its live Tensor parameter"


@pytest.mark.parametrize("name", ["tessera_regdirect_routed", "tessera_two_term_fp8_quant"])
def test_routed_fp8_t2_library_identity(name):
    matches = [lib for lib in _declared_libraries() if fnmatch.fnmatch(name + ".so", lib["filename_glob"])]
    assert [lib["module_name_prefix"] for lib in matches] == [name]
    assert Path(ext.native_source_path(name)).name == name.removeprefix("tessera_") + ".cu"
    assert matches[0]["lane"]["decoder"] == "native_routed_regdirect_e4m3_t2"
    assert all(row["status"] == "refused" for row in matches[0]["when_unavailable"].values())


@pytest.mark.parametrize("prefix,source,decoder", [
    (ext.RDNA_QUANT_MODULE_PREFIX, "rdna_quant.cu", "native_rdna_regdirect_routed_e4m3"),
    (ext.RDNA_REGDIRECT_E4M3_MODULE_PREFIX, "rdna_regdirect.cu", "native_rdna_regdirect_routed_e4m3"),
    (ext.RDNA_REGDIRECT_BF16_MODULE_PREFIX, "rdna_regdirect_bf16.cu", "native_rdna_regdirect_routed_bf16"),
    (ext.RDNA_REGDIRECT_A4_MODULE_PREFIX, "rdna_regdirect_a4.cu", "native_rdna_regdirect_routed_e2m1"),
])
def test_rdna_regdirect_library_identities(prefix, source, decoder):
    sample = f"{prefix}gfx1201_{_VARIES}.so"
    matches = [lib for lib in _declared_libraries() if fnmatch.fnmatch(sample, lib["filename_glob"])]
    assert [lib["module_name_prefix"] for lib in matches] == [prefix]
    assert Path(ext.native_source_path(prefix)).name == source
    assert matches[0]["lane"]["decoder"] == decoder
    assert all(row["status"] == "refused" for row in matches[0]["when_unavailable"].values())
