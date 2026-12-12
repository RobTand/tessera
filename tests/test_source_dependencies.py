"""tessera#325 -- an absolute or ``..``-escaping ``Path`` literal is an
unknown dependency, and establishing that never touches the filesystem
outside the scanned root.

``tessera._dev.source_dependencies._values`` evaluates literal ``Path(...)``
expressions and, at three call sites (a literal ``.resolve()``, a
``glob``/``rglob`` base, and the final per-value resolve in
``file_imports``), called ``.resolve()`` on them whatever their value --
absolute ones included.  ``.resolve()`` on a path under a hard-mounted NFS
export is an uninterruptible RPC when the server stalls, so a selector run
that scans a source file containing an absolute literal like
``Path("/mnt/shared/...")`` had its wall time bounded by that mount, not by
the tree it was measuring.  The module already refused this for globs
(":314-316": "they must not trigger a filesystem crawl outside this root");
this is the same escape by another spelling, and one rule -- a literal that
cannot be walked entirely inside root is an unknown dependency, decided
before any ``resolve()``/``stat()`` -- now owns all three call sites.

tessera#338 is the other half of that rule: refusing to *resolve* a path is
not the same claim as the file it names being independent of this
repository.  An outside spelling can be a local alias for a tracked file --
environment state the repository never records -- so the refusal keeps a
data dependency of its own, reported apart from the module wildcard that a
plain reader must never become (#148).
"""

from __future__ import annotations

import ast
import errno
import hashlib
import json
import os.path
from pathlib import Path

import pytest

from tessera._dev.source_dependencies import (
    _MAX_LINK_DEPTH, RUST_SCANNER, RUST_SCANNER_SHA256, FileScan, PinnedBinaryError, _from_reply, _python_scan,
    _rust_binary, _rust_scan, _Scanner, _scan_facts, file_imports, pinned_binary, run_pinned, scan_files,
    strict_json)

#: A reader anchored with ``__file__``: its base does not depend on the process directory.
_HERE = "from pathlib import Path\nHERE = Path(__file__).resolve().parent\n"


def _scan(source, root, *, consumer="consumer.py"):
    tree = ast.parse(source)
    found, unknown, _ = file_imports(tree, root / consumer, root)
    return found, unknown


def _scan_full(source, root, *, consumer="consumer.py"):
    """``(found, unknown, unplaced)`` -- the unplaced-read channel included."""
    return file_imports(ast.parse(source), root / consumer, root)


def _guard_resolve_to_root(monkeypatch, root, scratch=None):
    """Fail if anything reaches a location under *scratch* but outside *root*.

    The #325 version of this guarded ``Path.resolve``'s *argument*, and
    normalized it first.  Both concessions were holes (#339).  Normalizing
    accepts ``<scratch>/outside/../repo/driver.py``, whose destination is
    inside the tree and whose *walk* is not: ``resolve()`` stats ``outside``
    before ``..`` collapses.  And guarding the argument sees only the
    spelling, never the steps -- an in-root symlink is followed to its
    outside target with no outside argument passed to anything.

    The syscall is the observable, because the syscall is what blocks in D
    state on a stalled mount, so this guards the syscalls the walk can make
    and normalizes nothing: each call is judged on the string it is handed.
    It is scoped to *scratch* (the fixture's own temporary directory,
    defaulting to root's parent) so that unrelated machinery running in the
    same process -- the interpreter's own imports above all -- is not
    caught by a guard it was never about.
    """
    root_str = os.path.normpath(str(root))
    scratch_str = os.path.normpath(str(root.parent if scratch is None else scratch))

    def offending(argument):
        try:
            raw = os.fspath(argument)
        except TypeError:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "surrogateescape")
        if raw != scratch_str and not raw.startswith(scratch_str + os.sep):
            return None                     # not part of this fixture at all
        if raw == root_str or raw.startswith(root_str + os.sep):
            return None                     # inside the approved tree
        if root_str.startswith(raw + os.sep):
            # An ancestor of root.  ``Path.resolve`` walks down from ``/`` and
            # touches every one of them; that is not the escape, and flagging
            # it would make the in-root controls fail for the wrong reason.
            return None
        return raw

    def guarded(name, original, take=lambda args, kwargs: args[0] if args else None):
        def call(*args, **kwargs):
            reached = offending(take(args, kwargs))
            if reached is not None:
                raise AssertionError(
                    f"{name} reached {reached}, outside root {root_str} "
                    "(tessera#325/#339: no filesystem step may leave the tree)"
                )
            return original(*args, **kwargs)
        return call

    for name in ("lstat", "stat", "readlink", "scandir", "listdir"):
        monkeypatch.setattr(os, name, guarded(f"os.{name}", getattr(os, name)))
    monkeypatch.setattr(
        Path, "resolve",
        guarded("Path.resolve", Path.resolve, lambda args, kwargs: args[0]))


#: The three places a path reaches the filesystem: a bare loader argument, an
#: explicit ``.resolve()``, and a glob base.  One home for the three, because
#: every rule about the boundary has to hold at all of them (#325, #339) and a
#: shape that exists in only one test is the one that stops being covered.
_ENTRY_POINTS = [
    pytest.param(
        "bare-literal (:426)",
        '''\
import importlib.util
from pathlib import Path
TARGET = Path({outside!r})
importlib.util.spec_from_file_location("mod", TARGET)
''',
        id="bare-literal",
    ),
    pytest.param(
        "explicit-resolve (:308)",
        '''\
import importlib.util
from pathlib import Path
TARGET = Path({outside!r}).resolve()
importlib.util.spec_from_file_location("mod", TARGET)
''',
        id="explicit-resolve",
    ),
    pytest.param(
        "glob-base (:318)",
        '''\
import importlib.util
from pathlib import Path
BASE = Path({outside!r})
for candidate in BASE.glob("*.py"):
    importlib.util.spec_from_file_location("mod", candidate)
''',
        id="glob-base",
    ),
]


@pytest.mark.parametrize(("shape", "template"), _ENTRY_POINTS)
def test_absolute_literal_outside_root_is_unknown_and_never_touches_fs(
    tmp_path, monkeypatch, shape, template,
):
    """An absolute ``Path`` literal outside the scanned root must resolve
    to the selector's existing unknown/wildcard outcome, and must never
    reach ``Path.resolve()`` with a path outside root while deciding it --
    that call is what stats an NFS export component by component and
    blocks in D state when the server stalls."""
    root = (tmp_path / "repo").resolve()
    root.mkdir()
    outside = tmp_path / "outside" / "target.py"

    source = template.format(outside=str(outside))
    _guard_resolve_to_root(monkeypatch, root)

    found, unknown = _scan(source, root)

    assert unknown, f"{shape}: an absolute literal outside root must be an unknown dependency"
    assert found == set(), f"{shape}: an absolute literal outside root must not become an edge"


def test_relative_literal_under_root_is_unchanged(tmp_path):
    """A plain relative literal under root keeps resolving to an exact
    edge -- the #325 fix touches only literals that escape root."""
    root = (tmp_path / "repo").resolve()
    root.mkdir()

    source = '''\
import importlib.util
from pathlib import Path
TARGET = Path("target.py")
importlib.util.spec_from_file_location("mod", TARGET)
'''
    found, unknown = _scan(source, root)

    assert found == {root / "target.py"}
    assert not unknown


def test_dotdot_escaping_relative_literal_is_unknown_and_never_touches_fs(
    tmp_path, monkeypatch,
):
    """A relative literal that lexically escapes root via ``..`` is the
    same escape as an absolute literal outside root: unknown, and never
    resolved outside root to find out."""
    root = (tmp_path / "repo").resolve()
    root.mkdir()

    source = '''\
import importlib.util
from pathlib import Path
TARGET = Path("../outside/target.py")
importlib.util.spec_from_file_location("mod", TARGET)
'''
    _guard_resolve_to_root(monkeypatch, root)

    found, unknown = _scan(source, root)

    assert unknown
    assert found == set()


_READ_SHAPES = [
    pytest.param(
        '''\
from pathlib import Path
TARGET = Path({outside!r})
def load():
    return TARGET.read_text()
''',
        id="bare-literal-read",
    ),
    pytest.param(
        '''\
from pathlib import Path
TARGET = Path({outside!r}).resolve()
def load():
    return TARGET.read_bytes()
''',
        id="explicit-resolve-read",
    ),
    pytest.param(
        '''\
from pathlib import Path
BASE = Path({outside!r})
def load():
    text = ""
    for candidate in BASE.glob("*.json"):
        text += candidate.read_text()
    return text
''',
        id="glob-base-read",
    ),
]


@pytest.mark.parametrize("template", _READ_SHAPES)
def test_outside_spelled_read_keeps_its_own_uncertainty(
    tmp_path, monkeypatch, template,
):
    """tessera#338 -- the guard refuses to resolve, not to depend.

    ``found=set(), unknown=False`` was the whole receipt for a plain reader
    whose target the guard refused, so the caller created neither a data edge
    nor an uncertainty edge and the selector answered ``none`` for a change
    that moved the reader's bytes.  The refusal is now its own third value:
    a data read with no placeable target.
    """
    root = (tmp_path / "repo").resolve()
    root.mkdir()
    outside = tmp_path / "alias" / "data" / "runtime-settings.json"
    _guard_resolve_to_root(monkeypatch, root)

    found, unknown, unplaced = _scan_full(
        template.format(outside=str(outside)), root)

    assert found == set(), "an outside spelling is still never an edge"
    assert not unknown, "a plain reader executes nothing and imports nothing (#148)"
    assert unplaced, (
        "an outside-spelled read is a dependency this resolver declined to "
        "place, not an absence of one"
    )


@pytest.mark.parametrize("template", _READ_SHAPES)
def test_outside_spelled_read_that_can_execute_stays_a_module_wildcard(
    tmp_path, monkeypatch, template,
):
    """A reader that runs what it read keeps the stronger claim.

    The split is between kinds of consumer, not kinds of path: a module that
    can ``exec`` the bytes may import anything, so it stays a ``WILDCARD``
    and never degrades to the weaker data-only uncertainty.
    """
    root = (tmp_path / "repo").resolve()
    root.mkdir()
    outside = tmp_path / "alias" / "data" / "runtime-settings.json"
    source = template.format(outside=str(outside)) + "exec(load())\n"
    _guard_resolve_to_root(monkeypatch, root)

    found, unknown, unplaced = _scan_full(source, root)

    assert found == set()
    assert unknown, "a source-executing reader may import anything it read"
    assert not unplaced, "the module wildcard already subsumes the data claim"


def test_outside_spelled_loader_stays_a_module_wildcard(tmp_path, monkeypatch):
    """A recognized loader is unchanged by #338: it always executes."""
    root = (tmp_path / "repo").resolve()
    root.mkdir()
    outside = tmp_path / "alias" / "driver.py"
    source = '''\
import importlib.util
from pathlib import Path
TARGET = Path({outside!r})
importlib.util.spec_from_file_location("mod", TARGET)
'''.format(outside=str(outside))
    _guard_resolve_to_root(monkeypatch, root)

    found, unknown, unplaced = _scan_full(source, root)

    assert found == set()
    assert unknown
    assert not unplaced


def test_a_read_that_names_no_file_states_no_dependency(tmp_path):
    """#148 is untouched: never-named is not named-and-refused.

    A filename assembled from runtime state names nothing the diff can hold,
    so it must produce no edge, no wildcard and no unplaced read.  Reading it
    as uncertainty is what made every verdict ``full``.
    """
    root = (tmp_path / "repo").resolve()
    root.mkdir()
    source = '''\
import os
from pathlib import Path
def load(name):
    return (Path(os.environ["DIR"]) / name).read_text()
'''
    found, unknown, unplaced = _scan_full(source, root)

    assert found == set()
    assert not unknown
    assert not unplaced


def test_in_root_read_is_still_an_exact_edge(tmp_path):
    """The control: nothing about ordinary narrowing moved."""
    root = (tmp_path / "repo").resolve()
    root.mkdir()
    source = '''\
from pathlib import Path
TARGET = Path("data/runtime-settings.json")
def load():
    return TARGET.read_text()
'''
    found, unknown, unplaced = _scan_full(source, root)

    assert found == {root / "data/runtime-settings.json"}
    assert not unknown
    assert not unplaced


@pytest.mark.parametrize(("shape", "template"), _ENTRY_POINTS)
def test_reentering_spelling_never_walks_outside_root(
    tmp_path, monkeypatch, shape, template,
):
    """tessera#339 -- the destination is inside; the walk to it was not.

    ``<scratch>/outside/../repo/target.py`` normalizes to an in-root path, so
    the lexical guard admitted it -- and then ``resolve()`` was handed the
    original spelling, which it walks as written: ``lstat`` on ``outside``
    before ``..`` collapses.  That is precisely the syscall #325 was about,
    reachable again with no symlink involved.  Bounding the destination is not
    bounding the resolution, so the spelling is refused whole, before any
    filesystem call at all.
    """
    root = (tmp_path / "repo").resolve()
    root.mkdir()
    (root / "target.py").write_text("VALUE = 1\n", encoding="utf-8")
    reentering = tmp_path / "outside" / ".." / "repo" / "target.py"
    assert ".." in reentering.parts, "the fixture must keep the escaping segment"

    source = template.format(outside=str(reentering))
    _guard_resolve_to_root(monkeypatch, root)

    found, unknown = _scan(source, root)

    assert unknown, f"{shape}: a spelling that leaves the tree is an unknown dependency"
    assert found == set(), f"{shape}: it is not an edge either"


@pytest.mark.parametrize(("shape", "template"), _ENTRY_POINTS)
def test_in_root_symlink_to_outside_is_never_followed(
    tmp_path, monkeypatch, shape, template,
):
    """tessera#339 -- the other escape: every component of the spelling is
    in-root, and the *link* is what leaves.

    ``<root>/bridge`` passes any string check there is, and ``resolve()``
    follows it to its outside target before the ``is_relative_to(root)`` check
    ever runs.  The link is read -- it is in the tree, and reading it is how
    we learn where it points -- but its target is never approached.  The
    target here is deliberately never created: nothing about this case
    requires the outside location to exist, only to be named.
    """
    root = (tmp_path / "repo").resolve()
    root.mkdir()
    denied = tmp_path / "never-accessed-target"
    (root / "bridge").symlink_to(denied, target_is_directory=True)
    assert not denied.exists(), "the fixture never creates the outside target"

    source = template.format(outside=str(root / "bridge" / "target.py"))
    _guard_resolve_to_root(monkeypatch, root)

    found, unknown = _scan(source, root)

    assert unknown, f"{shape}: a link out of the tree is an unknown dependency"
    assert found == set(), f"{shape}: and never an edge to a file outside it"


def test_reentering_spelling_in_a_data_read_keeps_its_unplaced_dependency(
    tmp_path, monkeypatch,
):
    """The #339 guard must not undo #338: refusing is still not independence.

    A plain reader whose spelling leaves the tree keeps the same unplaced-read
    uncertainty an outside literal gets, rather than falling back to the
    silence that #338 removed.
    """
    root = (tmp_path / "repo").resolve()
    root.mkdir()
    reentering = tmp_path / "outside" / ".." / "repo" / "data.json"
    source = '''\
from pathlib import Path
TARGET = Path({outside!r})
def load():
    return TARGET.read_text()
'''.format(outside=str(reentering))
    _guard_resolve_to_root(monkeypatch, root)

    found, unknown, unplaced = _scan_full(source, root)

    assert found == set()
    assert not unknown, "a plain reader still executes nothing (#148)"
    assert unplaced, "a refused spelling is still a dependency this cannot place"


def test_in_root_dotdot_still_resolves_to_an_exact_edge(tmp_path, monkeypatch):
    """The control for over-refusal: ``..`` inside the tree is ordinary.

    ``<root>/pkg/../target.py`` never leaves root at any step, so it must keep
    the exact edge it always had.  The walk applies ``..`` to a prefix it has
    already established is not a symlink, which is why it can mean what the
    filesystem means by it.
    """
    root = (tmp_path / "repo").resolve()
    root.mkdir()
    (root / "pkg").mkdir()
    (root / "target.py").write_text("VALUE = 1\n", encoding="utf-8")

    source = '''\
import importlib.util
from pathlib import Path
TARGET = Path("pkg") / ".." / "target.py"
importlib.util.spec_from_file_location("mod", TARGET)
'''
    _guard_resolve_to_root(monkeypatch, root)

    found, unknown = _scan(source, root)

    assert found == {root / "target.py"}
    assert not unknown


def test_in_root_symlink_to_an_in_root_file_still_resolves(tmp_path, monkeypatch):
    """The other control: a link the tree owns is followed, as it always was.

    Refusing to leave root is not refusing to resolve.  ``<root>/link.py``
    pointing at ``<root>/target.py`` produces edges to the link and target,
    which is what makes the exact-edge narrowing worth having.
    """
    root = (tmp_path / "repo").resolve()
    root.mkdir()
    (root / "target.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / "link.py").symlink_to("target.py")

    source = '''\
import importlib.util
from pathlib import Path
TARGET = Path("link.py")
importlib.util.spec_from_file_location("mod", TARGET)
'''
    _guard_resolve_to_root(monkeypatch, root)

    found, unknown = _scan(source, root)

    assert found == {root / "target.py", root / "link.py"}
    assert not unknown


def test_a_symlink_loop_inside_root_terminates_as_unknown(tmp_path, monkeypatch):
    """A cycle the tree owns is bounded, not walked forever.

    ``resolve()`` answers ``ELOOP``; the walk answers with the same refusal it
    gives any other step it cannot complete, so a pathological tree cannot
    hang the selector either.
    """
    root = (tmp_path / "repo").resolve()
    root.mkdir()
    (root / "a").symlink_to("b")
    (root / "b").symlink_to("a")

    source = '''\
import importlib.util
from pathlib import Path
TARGET = Path("a") / "target.py"
importlib.util.spec_from_file_location("mod", TARGET)
'''
    _guard_resolve_to_root(monkeypatch, root)

    found, unknown = _scan(source, root)

    assert found == set()
    assert unknown


@pytest.mark.parametrize(("shape", "template"), _ENTRY_POINTS)
@pytest.mark.parametrize("links", ["absolute", "relative", "mixed"])
def test_link_cycles_share_a_bounded_budget(tmp_path, monkeypatch, shape, template, links):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a").symlink_to(root / "b" if links != "relative" else "b")
    (root / "b").symlink_to(root / "a" if links == "absolute" else "a")
    _guard_resolve_to_root(monkeypatch, root)
    original = os.readlink
    followed = []
    # Each resolution of the cycle gets one fresh budget.  A glob base is
    # resolved twice: once as the directory node and once for its exact edges.
    limit = (_MAX_LINK_DEPTH + 1) * (2 if shape.startswith("glob-base") else 1)

    def bounded_readlink(path, *args, **kwargs):
        if Path(path).name in {"a", "b"}:
            followed.append(path)
            assert len(followed) <= limit, "symlink cycle exceeded its traversal budget"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "readlink", bounded_readlink)
    found, unknown = _scan(template.format(outside=str(root / "a")), root)
    assert found == set()
    assert unknown


@pytest.mark.parametrize("absolute", [False, True])
def test_link_parent_semantics_retain_exact_edge(tmp_path, monkeypatch, absolute):
    root = tmp_path / "repo"
    (root / "nested" / "child").mkdir(parents=True)
    (root / "nested" / "target.py").write_text("VALUE = 1\n")
    (root / "link").symlink_to(root / "nested" / "child" if absolute else "nested/child")
    _guard_resolve_to_root(monkeypatch, root)
    found, unknown = _scan('from pathlib import Path\nimport runpy\n'
                          'runpy.run_path(Path("link") / ".." / "target.py")', root)
    assert found == {root / "nested" / "target.py", root / "link"}
    assert not unknown


@pytest.mark.parametrize("reader", [False, True], ids=["loader", "data-read"])
@pytest.mark.parametrize("pattern", ["*/", "*"])
def test_glob_checks_links_before_directory_filtering(tmp_path, monkeypatch, reader, pattern):
    root = tmp_path / "repo"
    root.mkdir()
    # Never create or approach the target: guard the C-level following call.
    (root / "bridge").symlink_to(tmp_path / "unvisited", target_is_directory=True)
    _guard_resolve_to_root(monkeypatch, root)
    original = os.scandir

    class Entry:
        def __init__(self, entry):
            self.entry = entry

        def __getattr__(self, name):
            return getattr(self.entry, name)

        def is_dir(self, *, follow_symlinks=True):
            assert not (self.name == "bridge" and follow_symlinks), (
                "directory glob followed a link before boundary placement")
            return self.entry.is_dir(follow_symlinks=follow_symlinks)

    class Entries:
        def __init__(self, path):
            self.entries = original(path)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.entries.close()

        def __iter__(self):
            return (Entry(entry) for entry in self.entries)

    monkeypatch.setattr(os, "scandir", Entries)
    action = '(p / "data.txt").read_text()' if reader else 'runpy.run_path(p / "driver.py")'
    found, unknown, unplaced = _scan_full(
        f'from pathlib import Path\nimport runpy\nfor p in Path(".").glob({pattern!r}):\n    {action}\n', root)
    # The link leaves the tree, so the call is kept as an unplaced read (#338; flags
    # asserted below), which supersedes the base node it used to return alone: the
    # last pattern component is now scanned for links and the guard declines this one
    # without approaching it (#1011 review).
    assert found == set()
    assert unknown is (not reader)
    assert unplaced is reader


def test_plain_glob_retains_exact_edges(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    target = root / "driver.py"
    target.write_text("VALUE = 1\n")
    _guard_resolve_to_root(monkeypatch, root)
    found, unknown, unplaced = _scan_full(
        'from pathlib import Path\nimport runpy\nfor p in Path(".").glob("*.py"):\n    runpy.run_path(p)\n', root)
    assert found == {target, root}
    assert not unknown
    assert not unplaced


@pytest.mark.parametrize("expression", [
    'Path("link") / "chosen.json"',
    '(Path("link") / "chosen.json").resolve()',
    'next_path',
    'Path("link") / ".." / ".." / "target.json"',
])
def test_read_dependencies_keep_each_traversed_link(tmp_path, monkeypatch, expression):
    root = tmp_path / "repo"
    (root / "nested" / "child").mkdir(parents=True)
    (root / "link").symlink_to("nested/child")
    (root / "nested" / "child" / "chosen.json").symlink_to("../../target.json")
    (root / "target.json").write_text("{}")
    _guard_resolve_to_root(monkeypatch, root)
    source = ('from pathlib import Path\n'
              'for next_path in Path("link").glob("*.json"):\n'
              f'    value = ({expression}).read_text()\n')
    found, unknown, unplaced = _scan_full(source, root)
    # ``chosen.json`` is a link entry the glob's own terminal component matches, so it is
    # a dependency whatever the read spells (#1011 review); before, only a read through
    # it was.
    expected = {root / "target.json", root / "link", root / "nested" / "child",
                root / "nested" / "child" / "chosen.json"}
    assert found == expected
    assert not unknown and not unplaced


@pytest.mark.parametrize("method", ["glob", "rglob"])
@pytest.mark.parametrize("form", ["unbound", "bound", "direct"])
def test_an_aliased_glob_method_keeps_its_named_base(tmp_path, method, form):
    # ``original = Path.glob; original(path, pattern)``,
    # ``scan = DOCS.glob; scan(pattern)`` and the direct ``Path.glob(path,
    # pattern)`` still name their directory (PB1496).
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    if form == "unbound":
        source = ('from pathlib import Path\n'
                  f'original = Path.{method}\n'
                  'original(Path("docs"), "*.json")\n')
    elif form == "direct":
        source = ('import pathlib\n'
                  f'pathlib.Path.{method}(pathlib.Path("docs"), "*.json")\n')
    else:
        source = ('from pathlib import Path\n'
                  f'scan = Path("docs").{method}\n'
                  'scan("*.json")\n')
    found, unknown, unplaced = _scan_full(source, root)
    assert found == {root / "docs"}
    assert not unknown and not unplaced


@pytest.mark.parametrize("method", ["glob", "rglob"])
def test_an_aliased_glob_method_with_no_nameable_receiver_names_no_base(tmp_path, method):
    root = tmp_path / "repo"
    root.mkdir()
    found, unknown, unplaced = _scan_full(
        'from pathlib import Path\n'
        f'original = Path.{method}\n'
        'original(somewhere, "*.json")\n', root)
    assert found == set()
    assert not unknown and not unplaced


@pytest.mark.parametrize("pattern", ["../data/*.json", "/abs/*.json"])
def test_a_glob_pattern_that_can_leave_its_receiver_is_refused(tmp_path, pattern):
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    found, unknown, unplaced = _scan_full(
        'from pathlib import Path\n'
        f'Path("docs").glob({pattern!r})\n', root)
    assert found == set()
    assert unplaced or unknown


def test_a_glob_prefix_that_is_a_link_keeps_the_link_and_its_target(tmp_path):
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "docs" / "link").symlink_to("../data", target_is_directory=True)
    found, unknown, unplaced = _scan_full(
        'from pathlib import Path\n'
        'Path("docs").glob("link/*.json")\n', root)
    assert {root / "docs", root / "data", root / "docs" / "link"} <= found
    assert not unknown and not unplaced


def _unnamed_directory_reads(source, root):
    unnamed = []
    file_imports(ast.parse(source), root / "consumer.py", root, unnamed=unnamed)
    return unnamed


@pytest.mark.parametrize("source", [
    "def f(x):\n    def walk(a):\n        return a\n    return walk(x)\n",
    "def walk(a):\n    return a\n\n\ndef f(x):\n    return walk(x)\n",
    "def glob(a):\n    return a\n\n\ndef f(x):\n    return glob(x)\n",
], ids=["nested-def", "module-def", "glob"])
def test_a_function_the_file_defines_is_not_a_directory_read(tmp_path, source):
    # A bare ``walk(...)`` is os.walk only if something names it so.  A name the
    # file defines itself and never imports is that function, not an enumeration
    # (PB1496: the codebook's recursive ``walk`` was listed as an unnamed read).
    assert _unnamed_directory_reads(source, tmp_path) == []


@pytest.mark.parametrize("source", [
    "from os import walk\n\n\ndef f(x):\n    return list(walk(x))\n",
    "import os\n\n\ndef f(x):\n    return list(os.walk(x))\n",
    "from os import walk as step\n\n\ndef f(x):\n    return list(step(x))\n",
    "import os\nwalk = os.walk\n\n\ndef f(x):\n    return list(walk(x))\n",
    # A star import may bring os.walk in; a same-named def elsewhere cannot rule it out.
    "from os import *\n\n\ndef g():\n    def walk(a):\n        return a\n\n\ndef f(x):\n    return list(walk(x))\n",
    # An import of the real name keeps the alias even if the file also defines one.
    "from os import walk\n\n\ndef g():\n    def walk(a):\n        return a\n\n\ndef f(x):\n    return list(walk(x))\n",
], ids=["from-os", "os-attribute", "renamed-import", "assigned-alias", "star-import", "import-and-def"])
def test_a_real_directory_walk_is_still_listed(tmp_path, source):
    assert _unnamed_directory_reads(source, tmp_path), source


def _unnamed_and_unknown(source, root):
    unnamed = []
    _, unknown, _ = file_imports(ast.parse(source), root / "consumer.py", root, unnamed=unnamed)
    return unnamed, unknown


# The name that is called must resolve, lexically, to a plain def or class: an
# unrelated definition elsewhere in the file proves nothing about this call.
_SHADOWED_WALK = {
    "method-elsewhere-and-parameter-default": (
        "import os\n\n\nclass T:\n    def walk(self):\n        return 1\n\n\n"
        "def f(x, walk=os.walk):\n    return list(walk(x))\n"),
    "decorator-returns-os-walk": (
        "import os\n\n\ndef replace(fn):\n    return os.walk\n\n\n@replace\n"
        "def walk(a):\n    return a\n\n\ndef f(x):\n    return list(walk(x))\n"),
    "parameter-shadows-module-def": (
        "def walk(a):\n    return a\n\n\ndef f(x, walk):\n    return walk(x)\n"),
    "def-in-one-branch-assignment-in-the-other": (
        "import os\n\nif os.environ:\n    def walk(a):\n        return a\nelse:\n"
        "    walk = os.walk\n\n\ndef f(x):\n    return list(walk(x))\n"),
    "import-with-def-fallback": (
        "try:\n    from os import walk\nexcept ImportError:\n    def walk(a):\n        return a\n\n\n"
        "def f(x):\n    return list(walk(x))\n"),
    "global-rebinding": (
        "import os\n\n\ndef walk(a):\n    return a\n\n\ndef g():\n    global walk\n"
        "    walk = os.walk\n\n\ndef f(x):\n    return list(walk(x))\n"),
    "loop-variable": (
        "import os\n\n\ndef walk(a):\n    return a\n\n\ndef f(x):\n"
        "    for walk in (os.walk,):\n        return list(walk(x))\n"),
    "star-import-after-def": (
        "def walk(a):\n    return a\n\n\nfrom os import *\n\n\ndef f(x):\n    return list(walk(x))\n"),
    "conditional-class-binding": (
        "import os\n\nif os.environ:\n    class walk:\n        pass\nelse:\n    walk = os.walk\n\n\n"
        "def f(x):\n    return list(walk(x))\n"),
    "metaclass-binds-os-walk": (
        "import os\n\n\nclass Meta(type):\n    def __new__(mcs, name, bases, namespace):\n"
        "        return os.walk\n\n\nclass walk(metaclass=Meta):\n    pass\n\n\n"
        "def f(x):\n    return list(walk(x))\n"),
    "class-body-comprehension": (
        "import os\n\n\ndef walk(a):\n    return a\n\n\nclass A:\n    walk = os.walk\n"
        "    results = [walk(x) for x in range(3)]\n"),
    "def-in-another-function": (
        "import os\n\n\ndef g():\n    def walk(a):\n        return a\n    return walk\n\n\n"
        "def f(x, walk=os.walk):\n    return list(walk(x))\n"),
}


@pytest.mark.parametrize("source", list(_SHADOWED_WALK.values()), ids=list(_SHADOWED_WALK))
def test_a_defined_name_does_not_hide_a_call_that_resolves_elsewhere(tmp_path, source):
    unnamed, _ = _unnamed_and_unknown(source, tmp_path)
    assert unnamed, source


@pytest.mark.parametrize("source", list(_SHADOWED_WALK.values()), ids=list(_SHADOWED_WALK))
def test_a_module_that_executes_source_keeps_its_unknown_loader_flag(tmp_path, source):
    # The misread would also have dropped the unknown-loader flag of a module
    # that can run what it reads, which is the escalation a real walk gets.
    unnamed, unknown = _unnamed_and_unknown(source + '\n\nexec("pass")\n', tmp_path)
    assert unknown, source


def test_a_local_wrapper_around_walk_keeps_the_directory_it_names(tmp_path):
    # ``walk(Path("docs"))`` reads docs through the wrapper: the call site names the
    # directory, so the resolved dependency must survive the exemption.  Only the
    # warning that a base is unnamed may be suppressed, never the call (PB1496).
    (tmp_path / "docs").mkdir()
    source = ("import os\nfrom pathlib import Path\n\n\ndef walk(root):\n    return os.walk(root)\n\n\n"
              "def f():\n    return list(walk(Path('docs')))\n")
    found, unknown, unplaced = file_imports(ast.parse(source), tmp_path / "consumer.py", tmp_path)
    assert tmp_path / "docs" in found, (found, unknown, unplaced)


def test_a_recursive_local_def_is_still_not_a_directory_read(tmp_path):
    source = ("def f(items):\n    def walk(level):\n        if level == 0:\n"
              "            return [level]\n        return walk(level - 1) + walk(level - 1)\n"
              "    return walk(items)\n")
    assert _unnamed_directory_reads(source, tmp_path) == []


@pytest.mark.parametrize("source", [
    "import os\n" + _HERE + "x = os.listdir(str(HERE / 'docs'))\n",
    "import os\n" + _HERE + "x = list(os.walk(str(HERE / 'docs')))\n",
    "import os\n" + _HERE + "x = list(os.scandir(str(HERE / 'docs')))\n",
    "import os\n" + _HERE + "DOCS = str(HERE / 'docs')\nx = os.listdir(DOCS)\n",
    "from os import listdir\n" + _HERE + "x = listdir(str(HERE / 'docs'))\n",
    "import os\n" + _HERE + "x = os.listdir(str(HERE / '.' / 'docs'))\n",
], ids=["listdir", "walk", "scandir", "constant", "from-import", "dot"])
def test_a_string_path_names_the_directory_an_enumeration_reads(tmp_path, source):
    # ``os.listdir(str(HERE / "docs"))`` reads the same directory as ``os.listdir(HERE / "docs")``;
    # only the Path spelling used to be resolved, so a file added under the directory
    # selected no reader (#1000).  Anchored with ``__file__``: a relative string depends on
    # the process directory and is kept as an unplaced read.
    (tmp_path / "docs").mkdir()
    found, unknown, unplaced = _scan_full(source, tmp_path)
    assert found == {tmp_path / "docs"}, (found, unknown, unplaced)
    assert not unknown and not unplaced


@pytest.mark.parametrize("source", [
    # A custom ``walk`` is recognized by its name alone; its string argument may
    # not be a path at all, so resolving it must ADD an edge and never replace the
    # unknown-loader flag a module that can execute source already had.
    _HERE + "def walk(mode):\n    return mode\n\n\ndef f():\n    exec('pass')\n    return walk(str(HERE / 'mode'))\n",
    "import os\n" + _HERE + "\n\ndef f():\n    exec('pass')\n    return os.listdir(str(HERE / 'mode'))\n",
    "from os import walk\n" + _HERE + "\n\ndef f():\n    exec('pass')\n    return list(walk(str(HERE / 'mode')))\n",
], ids=["custom-walk", "os-listdir", "from-import-walk"])
def test_a_string_base_adds_an_edge_without_dropping_the_unknown_loader_flag(tmp_path, source):
    (tmp_path / "mode").mkdir()
    found, unknown, unplaced = _scan_full(source, tmp_path)
    assert tmp_path / "mode" in found, (found, unknown, unplaced)
    assert unknown, (found, unknown, unplaced)


@pytest.mark.parametrize("source", [
    "import os\nx = os.listdir('/etc')\n",
    "import os\nx = os.listdir('../outside')\n",
], ids=["absolute", "escaping"])
def test_a_string_path_outside_the_tree_is_refused_not_resolved(tmp_path, source):
    # The boundary guard is the same one the Path spelling meets: refused, kept
    # as an unplaced read, and never stat'ed outside the tree.
    (tmp_path / "docs").mkdir()
    found, unknown, unplaced = _scan_full(source, tmp_path)
    assert found == set()
    assert unplaced and not unknown


@pytest.mark.parametrize("source", [
    "import glob\n" + _HERE + "x = glob.glob(str(HERE / 'docs' / '*.md'))\n",
    "import glob as g\n" + _HERE + "x = g.glob(str(HERE / 'docs' / '*.md'))\n",
    "from glob import glob\n" + _HERE + "x = glob(str(HERE / 'docs' / '*.md'))\n",
    "import glob\n" + _HERE + "x = list(glob.iglob(str(HERE / 'docs' / '*.md')))\n",
    "from glob import iglob\n" + _HERE + "x = list(iglob(str(HERE / 'docs' / '*.md')))\n",
    "import glob\n" + _HERE + "x = glob.glob(str(HERE / 'docs' / '**' / '*.md'), recursive=True)\n",
    "import glob\n" + _HERE + "PATTERN = str(HERE / 'docs' / '*.md')\nx = glob.glob(PATTERN)\n",
], ids=["module", "aliased-module", "from-import", "iglob", "from-import-iglob", "recursive", "constant"])
def test_a_module_glob_names_the_directory_in_front_of_its_wildcard(tmp_path, source):
    # ``glob.glob(str(HERE / "docs" / "*.md"))`` carries its base in the pattern string, not
    # in a Path receiver; only the Path spelling used to resolve, and ``iglob`` was not
    # recognised at all, so a file added under ``docs`` selected no reader (#1010).  The
    # pattern is anchored with ``__file__``: a relative one depends on the process directory
    # and is kept as an unplaced read instead (see the test above).
    (tmp_path / "docs").mkdir()
    found, unknown, unplaced = _scan_full(source, tmp_path)
    assert found == {tmp_path / "docs"}, (found, unknown, unplaced)
    assert not unknown and not unplaced


def test_a_module_glob_places_the_whole_literal_prefix(tmp_path):
    (tmp_path / "docs" / "sub").mkdir(parents=True)
    found, _, _ = _scan_full(
        "import glob\n" + _HERE + "x = glob.glob(str(HERE / 'docs' / 'sub' / '*.md'))\n", tmp_path)
    assert found == {tmp_path / "docs" / "sub"}


@pytest.mark.parametrize("source", [
    "import glob\nx = glob.glob('/etc/*.conf')\n",
    "import glob\nx = glob.glob('/usr/*/../x/*.md')\n",
], ids=["absolute", "absolute-parent-after-wildcard"])
def test_a_module_glob_that_leaves_the_tree_stays_unnamed(tmp_path, source):
    # An ABSOLUTE pattern outside the tree, or one that climbs after a wildcard, is never
    # stat'ed outside it.  (One spelled from the tree's own root names a base INSIDE it and
    # is an unplaced read instead: see the tests for a base named inside the tree.)  Unlike
    # a Path read it is NOT kept as an unplaced read: this
    # tree's module globs of that kind name box locations (/usr/local/cuda-*,
    # /mnt/shared/...), and an unplaced read seeds its reader's consumers on every change
    # (#148).  It stays listed as an unnamed read, exactly as before.
    (tmp_path / "docs").mkdir()
    unnamed = []
    found, unknown, unplaced = file_imports(
        ast.parse(source), tmp_path / "consumer.py", tmp_path, unnamed=unnamed)
    assert found == set() and unnamed, (found, unnamed)
    assert not unplaced and not unknown, (unknown, unplaced)


def test_a_pattern_named_inside_the_tree_whose_directory_is_an_outside_bridge_stays_unplaced(
        tmp_path, monkeypatch):
    # ``docs`` is a link that leaves the tree: the pattern names a base INSIDE the tree and the
    # guard declines to follow it, so what it reads cannot be attributed to a file.  Unlike a
    # box path such as /usr/local/cuda-*, this is a named in-tree base and keeps the #338
    # uncertainty (#1010 review).
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "repo"
    root.mkdir()
    (root / "docs").symlink_to(outside, target_is_directory=True)
    _guard_resolve_to_root(monkeypatch, root, scratch=tmp_path)
    found, unknown, unplaced = _scan_full(
        "import glob\n" + _HERE + "x = glob.glob(str(HERE / 'docs' / '*.md'))\n", root)
    assert outside not in found
    assert unplaced and not unknown, (found, unknown, unplaced)


def test_a_checkout_whose_name_has_glob_metacharacters_keeps_an_anchored_read_unplaced(tmp_path):
    # The literal prefix stops at ``repo[1]``, which would put the base OUTSIDE the tree and make
    # the read look like an unnamed box path.  The pattern lexically starts with the root, so it
    # names a base inside it (#1010 review).
    root = tmp_path / "repo[1]"
    (root / "docs").mkdir(parents=True)
    found, unknown, unplaced = _scan_full(
        "import glob\n" + _HERE + "x = glob.glob(str(HERE / 'docs' / '*.md'))\n", root)
    assert unplaced and not unknown, (found, unknown, unplaced)


def test_a_pattern_named_inside_the_tree_that_climbs_after_a_wildcard_stays_unplaced(tmp_path):
    (tmp_path / "docs").mkdir()
    found, unknown, unplaced = _scan_full(
        "import glob\n" + _HERE + "x = glob.glob(str(HERE / 'docs') + '/*/../../x/*.md')\n", tmp_path)
    assert unplaced and not unknown, (found, unknown, unplaced)


_OUTSIDE_CLIMB = "'/usr/*/../x/*.md'"
_INSIDE_READ = "str(HERE / 'docs' / '*.md')"


@pytest.mark.parametrize("order", ["outside-first", "inside-first"])
def test_an_outside_alternative_does_not_discard_an_in_tree_one(tmp_path, order):
    # One pattern name with two bindings: a box path that climbs after a wildcard (never stat'ed,
    # unnamed) and an anchored pattern naming ``docs``.  Whichever binding comes first, the
    # in-tree alternative is still a read of ``docs`` and keeps its edge (#1010 review).
    (tmp_path / "docs").mkdir()
    bindings = [_OUTSIDE_CLIMB, _INSIDE_READ]
    if order == "inside-first":
        bindings.reverse()
    source = ("import glob\n" + _HERE + f"PATTERN = {bindings[0]}\nPATTERN = {bindings[1]}\n"
              "x = glob.glob(PATTERN)\n")
    found, unknown, unplaced = _scan_full(source, tmp_path)
    assert found == {tmp_path / "docs"}, (found, unknown, unplaced)
    assert not unknown and not unplaced, (unknown, unplaced)


@pytest.mark.parametrize("order", ["outside-first", "inside-first"])
def test_an_outside_climb_beside_an_in_tree_climb_stays_unplaced(tmp_path, order):
    # Both alternatives climb after a wildcard.  The in-tree one names a base inside the tree and
    # keeps the #338 uncertainty whatever the outside one does.
    (tmp_path / "docs").mkdir()
    inside = "str(HERE / 'docs') + '/*/../../x/*.md'"
    bindings = [_OUTSIDE_CLIMB, inside]
    if order == "inside-first":
        bindings.reverse()
    source = ("import glob\n" + _HERE + f"PATTERN = {bindings[0]}\nPATTERN = {bindings[1]}\n"
              "x = glob.glob(PATTERN)\n")
    found, unknown, unplaced = _scan_full(source, tmp_path)
    assert unplaced and not unknown, (found, unknown, unplaced)


def test_an_unnamed_module_glob_still_escalates_in_a_module_that_executes_source(tmp_path):
    found, unknown, unplaced = _scan_full(
        "import glob\nexec('pass')\nx = glob.glob('/usr/local/cuda-*')\n", tmp_path)
    assert found == set() and unknown and not unplaced


@pytest.mark.parametrize("source", [
    "import glob\n\n\ndef f(pattern):\n    return glob.glob(pattern)\n",
    "import glob\nx = glob.glob('docs/*.md', root_dir='elsewhere')\n",
], ids=["unnameable-pattern", "root-dir"])
def test_a_module_glob_with_no_nameable_base_stays_unnamed(tmp_path, source):
    (tmp_path / "docs").mkdir()
    unnamed = []
    found, unknown, unplaced = file_imports(
        ast.parse(source), tmp_path / "consumer.py", tmp_path, unnamed=unnamed)
    assert found == set() and unnamed, (found, unnamed)


@pytest.mark.parametrize("source", [
    "import glob, os\nos.chdir('nested')\nx = glob.glob('docs/*.md')\n",
    "import glob\n\n\ndef test_x(monkeypatch):\n    monkeypatch.chdir('nested')\n    return glob.glob('docs/*.md')\n",
    "import glob, os\nfrom pathlib import Path\nos.chdir(Path(__file__).resolve().parents[1] / 'nested')\nx = list(glob.iglob('docs/*.md'))\n",
    "import os\nos.chdir('nested')\nx = os.listdir('docs')\n",
    "import os\nfrom contextlib import chdir\nwith chdir('nested'):\n    x = os.walk('docs')\n",
], ids=["os-chdir", "monkeypatch", "path-argument-iglob", "listdir-string", "contextlib-chdir"])
def test_a_relative_base_is_not_assumed_root_relative_in_a_module_that_changes_directory(
        tmp_path, source):
    # The runtime directory is not the tree's root once the module has called chdir, so a
    # relative pattern or string names a directory nothing here can place.  Naming the
    # root's ``docs`` would miss ``nested/docs``; keep the read as an unplaced one.
    (tmp_path / "docs").mkdir()
    (tmp_path / "nested" / "docs").mkdir(parents=True)
    found, unknown, unplaced = _scan_full(source, tmp_path)
    assert tmp_path / "docs" not in found
    assert unplaced and not unknown, (found, unknown, unplaced)


def test_an_absolute_pattern_after_a_chdir_is_unaffected(tmp_path):
    found, unknown, unplaced = _scan_full(
        "import glob, os\nos.chdir('nested')\nx = glob.glob('/usr/local/cuda-*')\n", tmp_path)
    assert found == set() and not unplaced and not unknown


@pytest.mark.parametrize("source", [
    "import glob\nx = glob.glob('docs/*.md')\n",
    "import glob\nx = list(glob.iglob('docs/*.md'))\n",
    "import os\nx = os.listdir('docs')\n",
    "from os import chdir as cd\nimport glob\ncd('nested')\nx = glob.glob('docs/*.md')\n",
    "import os, glob\nmove = os.chdir\nmove('nested')\nx = glob.glob('docs/*.md')\n",
    "from contextlib import chdir as enter\nimport glob\nwith enter('nested'):\n    x = glob.glob('docs/*.md')\n",
    "import glob\nfrom support.cwd import enter\nenter()\nx = glob.glob('docs/*.md')\n",
], ids=["relative-module", "relative-iglob", "relative-string", "from-import-alias",
        "assigned-alias", "aliased-contextlib", "imported-helper"])
def test_a_relative_base_is_unplaced_whatever_changes_the_working_directory(tmp_path, source):
    # Nothing here proves the process directory is the tree's root: a helper, a fixture, an
    # alias or pytest itself can change it.  A relative pattern or string base is therefore
    # kept as an unplaced read, never resolved against the root (#1010 review).
    (tmp_path / "docs").mkdir()
    found, unknown, unplaced = _scan_full(source, tmp_path)
    assert tmp_path / "docs" not in found
    assert unplaced and not unknown, (found, unknown, unplaced)


@pytest.mark.parametrize("source", [
    "import glob\nfrom pathlib import Path\nHERE = Path(__file__).resolve().parent\nx = glob.glob(str(HERE / 'docs' / '*.md'))\n",
    "import glob\nfrom pathlib import Path\nHERE = Path(__file__).resolve().parent\nx = list(glob.iglob(str(HERE / 'docs/*.md')))\n",
    "import os\nfrom pathlib import Path\nHERE = Path(__file__).resolve().parent\nx = os.listdir(str(HERE / 'docs'))\n",
], ids=["module", "iglob", "string"])
def test_an_anchored_base_resolves_whatever_the_working_directory(tmp_path, source):
    # Built from ``__file__``, the base does not depend on the process directory.
    (tmp_path / "docs").mkdir()
    found, unknown, unplaced = _scan_full(source, tmp_path)
    assert found == {tmp_path / "docs"} and not unknown and not unplaced, (found, unknown, unplaced)


def test_a_module_glob_keeps_the_unknown_loader_flag_of_an_executing_module(tmp_path):
    # A pattern need not name a directory a custom ``glob`` reads; naming it adds the edge
    # and must never replace the flag (the #1000 lesson).
    (tmp_path / "docs").mkdir()
    found, unknown, _ = _scan_full(
        "import glob\n" + _HERE + "exec('pass')\nx = glob.glob(str(HERE / 'docs' / '*.md'))\n", tmp_path)
    assert tmp_path / "docs" in found and unknown


def _linked_tree(root):
    """docs/link -> ../data, with a file in data, and docs/plain as an ordinary directory."""
    (root / "docs" / "plain").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "data" / "member.md").write_text("x\n")
    (root / "docs" / "link").symlink_to("../data", target_is_directory=True)


@pytest.mark.parametrize("source", [
    "from pathlib import Path\nx = list(Path('docs').glob('*/x.md'))\n",
    "from pathlib import Path\nx = list(Path('docs').rglob('*.md'))\n",
    "from pathlib import Path\nx = list(Path('docs').glob('**/x.md'))\n",
    "import glob\n" + _HERE + "x = glob.glob(str(HERE / 'docs' / '*' / 'x.md'))\n",
    "import glob\n" + _HERE + "x = glob.glob(str(HERE / 'docs' / '**' / 'x.md'), recursive=True)\n",
    "from pathlib import Path\nx = list(Path('docs').glob('*/plain/../x.md'))\n",
], ids=["glob-star", "rglob", "glob-doublestar", "module-star", "module-doublestar", "parent-after-wildcard"])
def test_a_link_reached_through_a_wildcard_component_is_followed(tmp_path, monkeypatch, source):
    # ``docs/link`` points at ``data``; a pattern that wildcards over ``docs`` reads
    # ``data`` through it, so ``data`` and the link are dependencies (#1011).  The
    # parent-after-wildcard spelling is refused or followed, never silently dropped.
    _linked_tree(tmp_path)
    _guard_resolve_to_root(monkeypatch, tmp_path)
    found, unknown, unplaced = _scan_full(source, tmp_path)
    followed = {tmp_path / "data", tmp_path / "docs" / "link"} <= found
    assert followed or unplaced, (found, unknown, unplaced)
    assert tmp_path / "docs" in found or unplaced


@pytest.mark.parametrize("source", [
    "from pathlib import Path\nx = list(Path('docs').glob('*/link/*.md'))\n",
    "import glob\n" + _HERE + "x = glob.glob(str(HERE / 'docs' / '*' / 'link' / '*.md'))\n",
], ids=["path", "module"])
def test_a_link_after_a_wildcard_and_a_literal_component_retains_its_target(tmp_path, monkeypatch, source):
    # ``docs/plain/link`` -> ``../../data``: the wildcard reaches ``plain`` (an ordinary
    # directory) and the literal ``link`` is traversed, so ``data`` is read and must be a
    # dependency, not just traversal state (#1011 review).
    (tmp_path / "docs" / "plain").mkdir(parents=True)
    (tmp_path / "data").mkdir()
    (tmp_path / "docs" / "plain" / "link").symlink_to("../../data", target_is_directory=True)
    _guard_resolve_to_root(monkeypatch, tmp_path)
    found, unknown, unplaced = _scan_full(source, tmp_path)
    assert tmp_path / "data" in found, (found, unknown, unplaced)


def test_a_dangling_link_behind_a_wildcard_still_retains_its_in_tree_target(tmp_path, monkeypatch):
    # The target directory was deleted: the link is unchanged and now dangling, but the
    # reader still depends on that path, so deleting the last member must select it.
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "link").symlink_to("../data", target_is_directory=True)
    _guard_resolve_to_root(monkeypatch, tmp_path)
    found, unknown, unplaced = _scan_full(
        "from pathlib import Path\nx = list(Path('docs').glob('*/*.md'))\n", tmp_path)
    assert tmp_path / "data" in found, (found, unknown, unplaced)


@pytest.mark.parametrize("source", [
    "from pathlib import Path\nx = list(Path('docs').glob('*/'))\n",
    "import glob\n" + _HERE + "x = glob.glob(str(HERE / 'docs' / '*') + '/')\n",
], ids=["path", "module"])
def test_a_trailing_separator_pattern_still_scans_its_last_component(tmp_path, monkeypatch, source):
    # PurePath drops the trailing separator and the last component was never scanned, so
    # ``docs/*/`` found nothing behind ``docs/link`` (#1011 review).  The link is dangling.
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "link").symlink_to("../data", target_is_directory=True)
    _guard_resolve_to_root(monkeypatch, tmp_path)
    found, unknown, unplaced = _scan_full(source, tmp_path)
    assert tmp_path / "data" in found, (found, unknown, unplaced)


@pytest.mark.parametrize("source", [
    "from pathlib import Path\nx = [p.read_text() for p in Path('docs').glob('*/manifest.md')]\n",
    "from pathlib import Path\nx = [p.read_text() for p in Path('docs').glob('*/*.md')]\n",
    "import glob\n" + _HERE + "x = glob.glob(str(HERE / 'docs' / '*' / 'manifest.md'))\n",
], ids=["terminal-literal", "terminal-wildcard", "module-literal"])
def test_a_file_link_matched_by_the_terminal_component_retains_its_target(tmp_path, monkeypatch, source):
    # ``docs/plain/manifest.md`` -> ``../../data/payload.md``.  Only ``docs/plain`` holds a
    # link; ``docs`` itself holds none, so the ``*`` scan cannot find it.  The terminal
    # component matches a link to a FILE; reading it reads ``data/payload.md``.
    (tmp_path / "docs" / "plain").mkdir(parents=True)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "payload.md").write_text("x\n")
    (tmp_path / "docs" / "plain" / "manifest.md").symlink_to("../../data/payload.md")
    _guard_resolve_to_root(monkeypatch, tmp_path)
    found, unknown, unplaced = _scan_full(source, tmp_path)
    assert tmp_path / "data" / "payload.md" in found, (found, unknown, unplaced)


@pytest.mark.parametrize("source", [
    "from pathlib import Path\nx = [p.read_text() for p in Path('docs').glob('manifest.md')]\n",
    "from pathlib import Path\nx = [p.read_text() for p in Path('docs').glob('*.md')]\n",
], ids=["literal", "wildcard"])
def test_a_file_link_in_the_base_itself_retains_its_target(tmp_path, monkeypatch, source):
    (tmp_path / "docs").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "payload.md").write_text("x\n")
    (tmp_path / "docs" / "manifest.md").symlink_to("../data/payload.md")
    _guard_resolve_to_root(monkeypatch, tmp_path)
    found, unknown, unplaced = _scan_full(source, tmp_path)
    assert tmp_path / "data" / "payload.md" in found, (found, unknown, unplaced)


def test_a_wildcard_over_an_ordinary_directory_adds_nothing(tmp_path, monkeypatch):
    (tmp_path / "docs" / "plain").mkdir(parents=True)
    _guard_resolve_to_root(monkeypatch, tmp_path)
    found, unknown, unplaced = _scan_full(
        "from pathlib import Path\nx = list(Path('docs').glob('*/x.md'))\n", tmp_path)
    assert found == {tmp_path / "docs"} and not unknown and not unplaced


@pytest.mark.parametrize("source, link", [
    ("from pathlib import Path\nx = list(Path('docs').glob('*/*.md'))\n", "docs/out"),
    ("from pathlib import Path\nx = list(Path('docs').glob('*/link/*.md'))\n", "docs/plain/link"),
    ("import glob\n" + _HERE + "x = glob.glob(str(HERE / 'docs' / '*' / '*.md'))\n", "docs/out"),
], ids=["wildcard", "literal-after-wildcard", "module"])
def test_a_link_leaving_the_tree_keeps_the_read_unplaced_and_is_never_approached(
        tmp_path, tmp_path_factory, monkeypatch, source, link):
    # An outside bridge may lead straight back into the tree, so the read cannot be
    # attributed to any file.  The guard declines to look; the answer is the #338
    # uncertainty (select the reader's consumers), not a silent success (#1011 review).
    outside = tmp_path_factory.mktemp("outside")
    root = tmp_path / "repo"
    (root / "docs" / "plain").mkdir(parents=True)
    (root / link).symlink_to(outside, target_is_directory=True)
    _guard_resolve_to_root(monkeypatch, root, scratch=tmp_path)
    found, unknown, unplaced = _scan_full(source, root)
    assert outside not in found
    assert unplaced and not unknown, (found, unknown, unplaced)


def test_a_scan_over_its_budget_falls_back_to_an_unplaced_read(tmp_path, monkeypatch):
    # Not provable within the budget: select more, never less.
    import tessera._dev.source_dependencies as dependencies
    (tmp_path / "docs").mkdir()
    for index in range(6):
        (tmp_path / "docs" / f"d{index}").mkdir()
    monkeypatch.setattr(dependencies, "_LINK_SCAN_BUDGET", 2)
    found, unknown, unplaced = _scan_full(
        "from pathlib import Path\nx = list(Path('docs').glob('*/x.md'))\n", tmp_path)
    assert found == set() and unplaced and not unknown


def test_empty_glob_keeps_the_link_that_controls_its_members(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "empty").mkdir(parents=True)
    (root / "link").symlink_to("empty")
    _guard_resolve_to_root(monkeypatch, root)
    found, unknown, unplaced = _scan_full(
        'from pathlib import Path\n'
        'for item in Path("link").glob("*.json"):\n'
        '    item.read_text()\n', root)
    assert found == {root / "link", root / "empty"}
    assert not unknown and not unplaced


def test_an_enumerated_directory_is_an_edge_to_its_base(tmp_path):
    """A directory-wide read consumes the base's membership, so the base is
    the dependency: one node every changed, added or deleted path under it
    reaches (tessera#923)."""
    (tmp_path / "docs").mkdir()
    found, unknown, unplaced = _scan_full(
        'from pathlib import Path\n'
        'DOCS = Path(__file__).resolve().parent / "docs"\n'
        'for path in DOCS.rglob("*.md"):\n'
        '    path.read_text()\n', tmp_path)
    assert found == {tmp_path / "docs"}, (found, unknown, unplaced)
    assert not unknown and not unplaced


def test_iterdir_names_its_base(tmp_path):
    (tmp_path / "docs").mkdir()
    found, unknown, unplaced = _scan_full(
        'from pathlib import Path\n'
        'DOCS = Path(__file__).resolve().parent / "docs"\n'
        'NAMES = sorted(child.name for child in DOCS.iterdir())\n', tmp_path)
    assert found == {tmp_path / "docs"}, (found, unknown, unplaced)
    assert not unknown and not unplaced


def test_an_out_of_tree_enumeration_base_keeps_the_unplaced_read(
        tmp_path, monkeypatch):
    _guard_resolve_to_root(monkeypatch, tmp_path)
    outside = tmp_path.parent / "outside"
    found, unknown, unplaced = _scan_full(
        'from pathlib import Path\n'
        f'OUT = Path({str(outside)!r})\n'
        'for path in OUT.rglob("*.md"):\n'
        '    path.read_text()\n', tmp_path)
    assert found == set()
    assert not unknown and unplaced


def test_a_dynamic_pattern_on_a_named_base_keeps_the_unplaced_read(tmp_path):
    """The base is named, the membership is not: #338 uncertainty, never a
    silent drop of a directory the diff can still reach."""
    (tmp_path / "docs").mkdir()
    found, unknown, unplaced = _scan_full(
        'import os\nfrom pathlib import Path\n'
        'DOCS = Path(__file__).resolve().parent / "docs"\n'
        'for path in DOCS.rglob(os.environ.get("PATTERN", "*.md")):\n'
        '    path.read_text()\n', tmp_path)
    assert found == set()
    assert not unknown and unplaced


def test_a_source_executing_module_with_an_unnameable_base_is_a_wildcard(
        tmp_path):
    found, unknown, unplaced = _scan_full(
        'import os\nfrom pathlib import Path\nimport runpy\n'
        'for path in Path(os.environ["DOCS"]).rglob("*.py"):\n'
        '    runpy.run_path(path)\n', tmp_path)
    assert found == set() and not unplaced
    assert unknown


def test_generic_annotation_shadow_does_not_borrow_or_pollute_outer_paths(tmp_path):
    from types import SimpleNamespace

    source = '''\
from importlib.util import spec_from_file_location as load_spec
from pathlib import Path
TOOL = Path(__file__).resolve().parents[1] / "tools" / "driver.py"
def generic(value: load_spec("loaded", TOOL)): pass
def ordinary(value: load_spec("loaded", TOOL)): pass
'''
    for path, text in (("tools/driver.py", "VALUE = 1\n"), ("tests/test_dynamic.py", source)):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    tree = ast.parse(source)
    # Exercise the type-parameter name field on every supported Python,
    # including versions whose parser predates generic-function syntax.
    tree.body[-2].type_params = [SimpleNamespace(name="TOOL")]
    found, unknown, _ = file_imports(tree, tmp_path / "tests/test_dynamic.py", tmp_path)
    assert unknown, "a type parameter is not the shadowed global file path"
    assert tmp_path / "tools/driver.py" in found, "annotation scope must not leak to a sibling"


@pytest.mark.parametrize("binding, call", [
    pytest.param("from runpy import run_module as run", "run(text)", id="runpy-module-alias"),
    pytest.param("import runpy as runner\nrun = runner.run_module", "run(text)", id="assigned-runpy-alias"),
    pytest.param("from builtins import exec as run", "run(text)", id="builtin-exec-alias"),
    pytest.param("from builtins import compile as build", "build(text, 'input', 'exec')", id="builtin-compile-alias"),
    pytest.param("import codeop as compiler\nbuild = compiler.compile_command", "build(text)", id="compile-command-alias"),
    pytest.param("from ast import parse as parse_source", "parse_source(text)", id="qualified-parser-control"),
])
def test_an_aliased_source_executor_makes_a_reader_an_unknown_importer(tmp_path, binding, call):
    source = binding + "\ndef consume(path):\n    text = path.read_text()\n    return " + call + "\n"
    _, unknown = _scan(source, tmp_path)
    assert unknown, "a recognized source-execution call classifies the module that reads"


def test_only_a_filesystem_walk_is_a_directory_read(tmp_path):
    """ast.walk walks a syntax tree; os.walk with a caller's base is an unnamed directory read."""
    source = ("import ast\nimport os\n"
              "def nodes(tree):\n    return list(ast.walk(tree))\n"
              "def files(base):\n    return list(os.walk(base))\n")
    unnamed = []
    file_imports(ast.parse(source), tmp_path / "consumer.py", tmp_path, unnamed=unnamed)
    assert unnamed == [6]


@pytest.mark.parametrize("suffix, expected_lines", [("", [7, 9]), ("from os import *", [7, 8, 9])])
def test_file_imports_reuses_a_module_scan(tmp_path, monkeypatch, suffix, expected_lines):
    path = tmp_path / "reader.py"
    tree = ast.parse("""from os import scandir as entries
from . import scandir as relative
from pathlib import Path as P
def walk(value): return value
def collect(items):
    match items:
        case [base]: return ([entries(base) for base in items],
                             walk(base),
                             relative(base))
read = P(__file__).read_text
read()
""" + suffix)
    expected = ({path}, False, False)
    lines = []
    assert file_imports(tree, path, tmp_path, unnamed=lines) == expected
    assert lines == expected_lines

    scanner = _Scanner(path, "pkg.reader")
    scanner.visit(tree)

    def unexpected_visit(*args):
        pytest.fail("file_imports visited a pre-scanned tree again")

    monkeypatch.setattr(_Scanner, "visit", unexpected_visit)
    lines = []
    assert file_imports(tree, path, tmp_path, scanner=scanner, unnamed=lines) == expected
    assert lines == expected_lines


def test_a_nul_in_a_resolved_name_is_an_exact_edge(tmp_path):
    """``readlink`` raises ValueError on a NUL. Raised past the walk, it lost the
    read without a flag, or -- beside a refused alternative -- decided by set
    order between that and an unplaced read."""
    source = 'from pathlib import Path\nPath("a\\x00b").resolve().read_text()\n'
    assert _scan_full(source, tmp_path) == ({tmp_path / "a\x00b"}, False, False)
    either = ('from pathlib import Path\nimport sys\nif sys.argv:\n    name = "a\\x00b"\nelse:\n'
              '    name = "/outside/x"\nPath(name).resolve().read_text()\n')
    assert _scan_full(either, tmp_path) == (set(), False, True)


def test_a_bare_iterdir_call_names_no_base(tmp_path):
    """A call through the bare name has no receiver; reading one raised AttributeError."""
    for source, expected_lines in (("def iterdir(d):\n    return d\niterdir(1)\n", []),
                                   ("from helpers import make\niterdir = make()\niterdir(1)\n", [3])):
        lines = []
        assert file_imports(ast.parse(source), tmp_path / "consumer.py", tmp_path, unnamed=lines) == (
            set(), False, False)
        assert lines == expected_lines


if os.environ.get("TESSERA_RUST_ENGINES") and not os.environ.get(RUST_SCANNER):
    raise RuntimeError(f"the Bazel lane requires the Rust engines, and {RUST_SCANNER} names no tessera-srcdeps-rs binary")
_needs_rust = pytest.mark.skipif(
    not os.environ.get(RUST_SCANNER), reason=f"{RUST_SCANNER} names no tessera-srcdeps-rs binary")

#: Modules that drive each scan rule the Rust port re-implements: chained and
#: implicit-concatenation paths, f-strings, loaders, helper execution, every
#: enumeration spelling, scopes, symlinks in and out of the tree, a tab and a
#: non-ASCII letter in a path, and CR line ends.
_FIXTURES = {
    "reader.py": """import glob
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEAF = HERE / "data" / "nested" / "leaf.txt"
LEAF.read_text()
(HERE / "data").joinpath("a.txt").read_text()
NAME = "da" "ta"
(HERE / NAME / "b.txt").read_bytes()
(HERE / NAME / f"{NAME}.txt").read_text()
open(HERE / "outside_link" / "y.txt")
open("/etc/hostname")
open(HERE / "data" / "ü\\tx.txt")
for path in sorted(HERE.glob("*.txt")):
    path.read_text()
for name in ("data", "dangling"):
    (HERE / name / "c.txt").read_bytes()
list((HERE / "data").iterdir())
os.listdir(str(HERE / "data"))
glob.glob(str(HERE) + "/data/*/z*")
Path.glob(HERE, "dat*/*.txt")
(HERE / "loop" / "q.txt").resolve().read_text()
open(HERE.parents[True] / "up.txt")
""",
    "loader.py": """import importlib.util
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
runpy.run_path(str(HERE.parents[0] / "tool.py"))
importlib.util.spec_from_file_location("m", HERE / "link_in" / "x.py")
importlib.util.spec_from_file_location("m", location=HERE / "outside_link" / "z.py")
""",
    "helper.py": "def run(path):\n    exec(path.read_text())\n",
    "user.py": """import os
from helper import run

def go(base):
    run(base)
    return os.listdir(base)
""",
    "unnamed.py": """import os

def walk(value):
    return value

def scan(base, other):
    walk(base)
    os.walk(other)
    return list(base.iterdir())
""",
    "scopes.py": """import os as _os
from pathlib import Path

class Box:
    base = Path("/etc")
    def method(self, x=lambda y=open("a.txt"): y):
        global G
        G = 1
        return [z := Path(__file__) for _ in range(1)]

def outer[T](arg: T) -> T:
    value = 1
    def inner():
        nonlocal value
        value += 1
    try:
        pass
    except OSError as error:
        del error
    with open(__file__) as handle, open("x") as (a, b):
        pass
    match arg:
        case {"k": v, **rest}:
            pass
        case [first, *others] if first:
            pass
        case Box(base=b) as boxed:
            pass
    return arg

listing = _os.scandir
listing("relative")
alias = listing
alias(Path(__file__).parent)
""",
    "strings.py": """from pathlib import Path
HERE = Path(__file__).parent
w = 3
f"{open(HERE / 'data' / 'a.txt'):{w}}"
(
    Path
)(HERE / "data" / "b.txt").read_text()
open(HERE / "da" "ta" / "a.txt")
x = f"{HERE}" f"{(lambda: open(HERE / 'data' / 'nested' / 'leaf.txt'))()}"
""",
    "crlf.py": "from pathlib import Path\r\nHERE = Path(__file__).parent\ropen(HERE / '''da\rta''')\r\n"
               "def g(d):\r    return list(d.iterdir())\r\n",
    "lines.py": """import os

def reads(d, e):
    (
        os
        .listdir
    )(d)
    text = f"{os.listdir(e)}"
    return [
        os.walk(
            e)
    ]
""",
    # Brackets in strings are not tokens; an f-string replacement field is one level.
    "brackets.py": 'a = "("\n' * 201 + 'x = f"{' + "(" * 199 + "1" + ")" * 199 + '}"\n',
}


@pytest.fixture
def fixture_tree(tmp_path):
    """The fixture modules, data files and links: ``(root, modules, spellings)``.

    The unreadable directory gets its mode back, so pytest can remove the tree.
    """
    tree = _fixture_tree(tmp_path)
    yield tree
    (tree[0] / "data/locked").chmod(0o755)


def _fixture_tree(tmp_path):
    root, outside = tmp_path / "repo", tmp_path / "outside"
    for relative in ("data/nested/leaf.txt", "data/nested/zeta.txt", "data/a.txt", "data/b.txt",
                     "data/ü\tx.txt", "top.txt", "tool.py", "x.py"):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text("")
    outside.mkdir()
    (outside / "y.txt").write_text("")
    for link, target in (("link_in", "data"), ("outside_link", str(outside)), ("loop", "loop"),
                         ("dangling", "missing"), ("data/linkfile.txt", "../tool.py"), ("data/sub_link", "nested")):
        (root / link).symlink_to(target)
    (root / "data/locked").mkdir(mode=0)
    for name, source in _FIXTURES.items():
        (root / name).write_bytes(source.encode())
    (root / "alias.py").symlink_to("helper.py")
    names = [*_FIXTURES, "alias.py"]
    return root, {root / name: name[:-3] for name in names}, {name[:-3]: [root / name] for name in names}


def _python_reference(root, modules, spellings):
    return _python_scan(root, modules, spellings, lambda path: ast.parse(path.read_text()))


@_needs_rust
def test_the_rust_scan_answers_adversarial_fixtures_as_python_does(fixture_tree):
    root, modules, spellings = fixture_tree
    reply = _rust_scan(_rust_binary(), "scan", root, modules, spellings)
    assert "declined" not in reply, reply.get("declined")
    python = _python_reference(root, modules, spellings)
    assert _from_reply(reply, modules) == python
    facts = _rust_scan(_rust_binary(), "facts", root, modules, spellings)
    assert facts["files"] == [_scan_facts(path, _Scanner.scan(ast.parse(path.read_text()), path, module))
                              for path, module in modules.items()]
    # The fixtures exercise each outcome, so agreement is not agreement on nothing.
    reader = python[root / "reader.py"]
    assert {root / "data/nested/leaf.txt", root / "data/ü\tx.txt", root / "data"} <= reader.found
    assert reader.unplaced and not reader.executes
    assert root / "link_in" in python[root / "loader.py"].found
    assert python[root / "loader.py"].executes and python[root / "user.py"].executes
    assert python[root / "unnamed.py"].unnamed and python[root / "crlf.py"].unnamed
    assert python[root / "lines.py"].unnamed == [4, 8, 10]
    assert python[root / "alias.py"].executes


def _deep(expression):
    return f"from pathlib import Path\nvalue = {expression}\nopen(Path(__file__).parent / 'a')\n"


@pytest.mark.parametrize("source, reason", [
    (_deep("not " * 300 + "x"), "deeper"),
    (_deep("+".join(["'a'"] * 300)), "deeper"),
    (_deep("lambda: " * 300 + "x"), "deeper"),
    (_deep("x" + ".a" * 300), "deeper"),
    (_deep("not " * 20000 + "x"), "deeper"),
    (_deep("(" * 201 + "x" + ")" * 201), "brackets"),
    (_deep('f"{' + "(" * 200 + "1" + ")" * 200 + '}"'), "brackets"),
    ("x = (  # )\n" + "(  # )\n" * 249 + "1\n" + ")\n" * 250, "brackets"),
    (_deep("(" * 20000 + "x" + ")" * 20000), "stack guard"),
])
@_needs_rust
def test_a_file_the_rust_scan_declines_is_answered_by_the_python_reference(tmp_path, source, reason):
    path = tmp_path / "deep.py"
    path.write_text(source)
    modules, spellings = {path: "deep"}, {"deep": [path]}
    reply = _rust_scan(_rust_binary(), "scan", tmp_path, modules, spellings)
    assert reason in reply["declined"][0][1]

    def outcome(scan):
        try:
            return scan()
        except Exception as error:  # the reference's own failure is the answer to match
            return type(error)
    assert outcome(lambda: scan_files(tmp_path, modules, spellings, lambda p: ast.parse(p.read_text()))) == outcome(
        lambda: _python_reference(tmp_path, modules, spellings))


@_needs_rust
def test_a_module_that_is_not_a_regular_file_is_left_to_the_python_reference(tmp_path):
    path = tmp_path / "package.py"
    path.mkdir()
    modules, spellings = {path: "package"}, {"package": [path]}
    assert "not a regular file" in _rust_scan(
        _rust_binary(), "scan", tmp_path, modules, spellings)["declined"][0][1]
    with pytest.raises(IsADirectoryError):
        scan_files(tmp_path, modules, spellings, lambda p: ast.parse(p.read_text()))


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 file")
@_needs_rust
def test_an_unreadable_file_is_left_to_the_python_reference(tmp_path):
    path = tmp_path / "locked.py"
    path.write_text("")
    path.chmod(0)
    modules, spellings = {path: "locked"}, {"locked": [path]}
    assert "unreadable" in _rust_scan(_rust_binary(), "scan", tmp_path, modules, spellings)["declined"][0][1]
    with pytest.raises(PermissionError):
        scan_files(tmp_path, modules, spellings, lambda p: ast.parse(p.read_text()))


def _stub_scanner(tmp_path, monkeypatch, body):
    """A shell script standing in for the Rust port; returns the one-module batch it is asked about."""
    root = tmp_path.resolve()
    binary = root / "scanner"
    binary.write_text(f"#!/bin/sh\ncat >/dev/null\n{body}\n")
    binary.chmod(0o755)
    monkeypatch.setenv(RUST_SCANNER, str(binary))
    monkeypatch.setenv(RUST_SCANNER_SHA256, hashlib.sha256(binary.read_bytes()).hexdigest())
    path = root / "a.py"
    path.write_text("from pathlib import Path\nopen(Path(__file__).parent / 'b')\n")
    return root, {path: "a"}, {"a": [path]}


def _reply_file(tmp_path, reply):
    """``cat`` of a file holding *reply*: bytes as given, or JSON of an object."""
    data = tmp_path.resolve() / "reply"
    data.write_bytes(reply if isinstance(reply, bytes) else json.dumps(reply).encode())
    return f"cat '{data}'"


_ROW = {"found": [], "unknown": False, "unplaced": False, "unnamed": [], "executes": False}


def _malformed_replies(path):
    def row(**change):
        return {"version": 1, "files": {path: {**_ROW, **change}}}
    return {
        "not UTF-8": b"\xff",
        "not JSON": b"not-json",
        "duplicate top key": b'{"version": 1, "version": 1, "files": {}}',
        "duplicate row key": ('{"version": 1, "files": {%s: {"found": [], "found": [], "unknown": false, '
                              '"unplaced": false, "unnamed": [], "executes": false}}}' % json.dumps(path)).encode(),
        "NaN": json.dumps(row(unknown=float("nan"))).encode(),
        "extra key": {"version": 1, "files": {path: _ROW}, "extra": 1},
        "bool version": {"version": True, "files": {path: _ROW}},
        "version 2": {"version": 2, "files": {path: _ROW}},
        "files and declined": {"version": 1, "files": {path: _ROW}, "declined": [[path, "r"]]},
        "null decline": {"version": 1, "declined": None},
        "empty decline": {"version": 1, "declined": []},
        "string decline": {"version": 1, "declined": "r"},
        "non-string decline": {"version": 1, "declined": [[1, "r"]]},
        "decline of another file": {"version": 1, "declined": [["/elsewhere/a.py", "r"]]},
        "missing row": {"version": 1, "files": {}},
        "extra row": {"version": 1, "files": {path: _ROW, "/elsewhere/a.py": _ROW}},
        "missing field": {"version": 1, "files": {path: {k: v for k, v in _ROW.items() if k != "executes"}}},
        "found as a string": row(found="abc"),
        "null flag": row(unplaced=None),
        "bool line": row(unnamed=[True]),
        "list reply": [1],
        "lone surrogate in found": ('{"version": 1, "files": {%s: {"found": ["\\ud800"], "unknown": false, '
                                    '"unplaced": false, "unnamed": [], "executes": false}}}' % json.dumps(path)).encode(),
        "lone surrogate in a decline reason": ('{"version": 1, "declined": [[%s, "\\udc80"]]}' % json.dumps(path)).encode(),
    }


@pytest.mark.parametrize("fault", list(_malformed_replies("/p.py")))
def test_a_malformed_rust_reply_raises_by_name(tmp_path, monkeypatch, fault):
    root, modules, spellings = _stub_scanner(tmp_path, monkeypatch, "true")
    reply = _malformed_replies(str(next(iter(modules))))[fault]
    _stub_scanner(tmp_path, monkeypatch, _reply_file(tmp_path, reply))
    with pytest.raises(RuntimeError, match=RUST_SCANNER):
        scan_files(root, modules, spellings, lambda p: ast.parse(p.read_text()))


def test_a_well_formed_rust_reply_is_the_scan(tmp_path, monkeypatch):
    root, modules, spellings = _stub_scanner(tmp_path, monkeypatch, "true")
    path = next(iter(modules))
    row = {**_ROW, "found": [str(root / "b")], "unnamed": [2], "unplaced": True}
    _stub_scanner(tmp_path, monkeypatch, _reply_file(tmp_path, {"version": 1, "files": {str(path): row}}))
    scanned = scan_files(root, modules, spellings, lambda p: pytest.fail("the reply answers this batch"))
    assert scanned == {path: FileScan({root / "b"}, False, True, [2], False)}


@pytest.mark.parametrize("body", ["exit 3", "kill -9 $$"])
def test_a_rust_scanner_that_fails_raises_by_name(tmp_path, monkeypatch, body):
    root, modules, spellings = _stub_scanner(tmp_path, monkeypatch, body)
    with pytest.raises(RuntimeError, match=RUST_SCANNER):
        scan_files(root, modules, spellings, lambda p: ast.parse(p.read_text()))


def test_a_batch_the_rust_scanner_declines_is_scanned_by_the_python_reference(tmp_path, monkeypatch):
    root, modules, spellings = _stub_scanner(tmp_path, monkeypatch, "true")
    path = next(iter(modules))
    _stub_scanner(tmp_path, monkeypatch, _reply_file(tmp_path, {"version": 1, "declined": [[str(path), "r"]]}))
    expected = _python_reference(root, modules, spellings)
    assert expected[path].found == {root / "b"}
    assert scan_files(root, modules, spellings, lambda p: ast.parse(p.read_text())) == expected


_CONFIG_FAULTS = ["empty path", "blank path", "relative path", "bare name", "unnormalized path", "pin without path",
                  "path without pin", "uppercase pin", "short pin", "final link", "parent link", "fifo", "directory",
                  "not executable", "changed after pinning", "missing file"]


@pytest.mark.parametrize("fault", _CONFIG_FAULTS)
def test_a_faulty_rust_scanner_configuration_raises_before_any_scan(tmp_path, monkeypatch, fault):
    root = tmp_path.resolve()
    binary = root / "scanner"
    binary.write_text("#!/bin/sh\ncat >/dev/null\necho '{\"version\": 1, \"files\": {}}'\n")
    binary.chmod(0o755)
    path, pin = str(binary), hashlib.sha256(binary.read_bytes()).hexdigest()
    monkeypatch.chdir(root)
    if fault == "final link":
        (root / "link").symlink_to(binary)
    elif fault == "parent link":
        (root / "dir").symlink_to(root)
    elif fault == "fifo":
        os.mkfifo(root / "fifo")
    elif fault == "not executable":
        binary.chmod(0o644)
    elif fault == "changed after pinning":
        binary.write_text(binary.read_text() + "\n")
    path = {"empty path": "", "blank path": "   ", "relative path": "scanner", "bare name": "sh",
            "unnormalized path": f"{root}/x/../scanner", "pin without path": None, "final link": str(root / "link"),
            "parent link": str(root / "dir/scanner"), "fifo": str(root / "fifo"), "directory": str(root),
            "missing file": str(root / "missing")}.get(fault, path)
    pin = {"path without pin": None, "uppercase pin": pin.upper(), "short pin": pin[:63]}.get(fault, pin)
    for name, value in ((RUST_SCANNER, path), (RUST_SCANNER_SHA256, pin)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match=RUST_SCANNER):
        scan_files(root, {}, {}, lambda p: pytest.fail("no file is scanned"))


def test_the_verified_bytes_run_even_when_the_file_changes_after_verification(tmp_path, monkeypatch):
    root, modules, spellings = _stub_scanner(tmp_path, monkeypatch, "true")
    path = next(iter(modules))
    _stub_scanner(tmp_path, monkeypatch, _reply_file(tmp_path, {"version": 1, "files": {str(path): _ROW}}))
    import tessera._dev.source_dependencies as dependencies
    sealed = dependencies._sealed

    def swap_then_seal(content):
        (root / "scanner").write_text("#!/bin/sh\nexit 7\n")
        return sealed(content)
    monkeypatch.setattr(dependencies, "_sealed", swap_then_seal)
    assert scan_files(root, modules, spellings, ast.parse) == {path: FileScan(set(), False, False, [], False)}


def test_a_surrogate_pair_in_a_rust_reply_is_one_character(tmp_path, monkeypatch):
    root, modules, spellings = _stub_scanner(tmp_path, monkeypatch, "true")
    path = next(iter(modules))
    reply = ('{"version": 1, "files": {%s: {"found": [%s], "unknown": false, "unplaced": false, "unnamed": [], '
             '"executes": false}}}' % (json.dumps(str(path)), json.dumps(str(root / "\U0001f600"))))
    assert "\\ud83d\\ude00" in reply
    _stub_scanner(tmp_path, monkeypatch, _reply_file(tmp_path, reply.encode()))
    assert scan_files(root, modules, spellings, ast.parse)[path].found == {root / "\U0001f600"}


def test_an_interrupt_while_the_binary_s_directory_closes_leaks_no_descriptor(tmp_path, monkeypatch):
    """The file is closed before its directory, so nothing is left open whatever interrupts that close."""
    root, modules, spellings = _stub_scanner(tmp_path, monkeypatch, "true")
    real_open, real_close, opened = os.open, os.close, {}

    def recording_open(name, flags, *args, dir_fd=None, **kwargs):
        descriptor = real_open(name, flags, *args, dir_fd=dir_fd, **kwargs)
        if name == "scanner":
            opened.update(file=descriptor, directory=dir_fd)
        return descriptor

    def interrupting_close(descriptor):
        real_close(descriptor)
        if descriptor == opened.get("directory"):
            raise KeyboardInterrupt
    with monkeypatch.context() as patch:
        patch.setattr(os, "open", recording_open)
        patch.setattr(os, "close", interrupting_close)
        with pytest.raises(KeyboardInterrupt):
            scan_files(root, modules, spellings, ast.parse)
    with pytest.raises(OSError) as closed:
        os.fstat(opened["file"])
    assert closed.value.errno == errno.EBADF


def test_a_failing_fstat_of_the_binary_raises_by_name(tmp_path, monkeypatch):
    root, modules, spellings = _stub_scanner(tmp_path, monkeypatch, "true")

    def failing_fstat(descriptor):
        raise OSError(errno.EIO, "injected")
    with monkeypatch.context() as patch:
        patch.setattr(os, "fstat", failing_fstat)
        with pytest.raises(RuntimeError, match=RUST_SCANNER):
            scan_files(root, modules, spellings, ast.parse)


def test_a_path_with_a_nul_is_refused_by_name():
    # No directory component: the walk reaches the NUL itself, not a link such as /bin.
    with pytest.raises(PinnedBinaryError, match=RUST_SCANNER):
        pinned_binary(RUST_SCANNER, RUST_SCANNER_SHA256, {RUST_SCANNER: "/eng\0ine", RUST_SCANNER_SHA256: "a" * 64})


@pytest.mark.parametrize("data", [b"[1e400]", b"[-1e400]", b'{"a": 1e999}'])
def test_a_number_that_is_not_finite_is_no_json(data):
    with pytest.raises(PinnedBinaryError, match="not a finite number"):
        strict_json(data, RUST_SCANNER)


def test_an_interrupt_while_the_writable_copy_closes_leaks_no_descriptor(monkeypatch):
    """The read-only copy that _sealed would return is closed when closing the writable one is interrupted."""
    import tessera._dev.source_dependencies as dependencies
    real_open, real_close, real_create, opened, closes = os.open, os.close, os.memfd_create, {}, []

    def recording_create(name, flags):
        opened["writable"] = real_create(name, flags)
        return opened["writable"]

    def recording_open(name, flags, *args, **kwargs):
        descriptor = real_open(name, flags, *args, **kwargs)
        if str(name).startswith("/proc/self/fd/"):
            opened["readable"] = descriptor
        return descriptor

    def interrupting_close(descriptor):
        closes.append(descriptor)
        real_close(descriptor)
        if descriptor == opened.get("writable"):
            raise KeyboardInterrupt
    with monkeypatch.context() as patch:
        patch.setattr(dependencies.os, "memfd_create", recording_create)
        patch.setattr(os, "open", recording_open)
        patch.setattr(os, "close", interrupting_close)
        with pytest.raises(KeyboardInterrupt):
            run_pinned(b"#!/bin/sh\ntrue\n", RUST_SCANNER, (), b"")
    for descriptor in opened.values():
        with pytest.raises(OSError) as closed:
            os.fstat(descriptor)
        assert closed.value.errno == errno.EBADF
        assert closes.count(descriptor) == 1


def test_the_sealed_copy_runs_on_a_kernel_without_mfd_exec(monkeypatch):
    """Before Linux 6.3, memfd_create refuses MFD_EXEC with EINVAL and every memfd is executable."""
    import tessera._dev.source_dependencies as dependencies
    real_create = os.memfd_create

    def old_kernel_create(name, flags):
        if flags & dependencies._MFD_EXEC:
            raise OSError(errno.EINVAL, "Invalid argument")
        return real_create(name, flags)
    monkeypatch.setattr(os, "memfd_create", old_kernel_create)
    process = run_pinned(b"#!/bin/sh\necho sealed\n", RUST_SCANNER, (), b"")
    assert (process.returncode, process.stdout) == (0, b"sealed\n")


def _pinned_stub(tmp_path):
    binary = tmp_path.resolve() / "scanner"
    binary.write_text("#!/bin/sh\ntrue\n")
    binary.chmod(0o755)
    return {RUST_SCANNER: str(binary), RUST_SCANNER_SHA256: hashlib.sha256(binary.read_bytes()).hexdigest()}


def test_a_root_that_cannot_be_opened_raises_by_name(tmp_path, monkeypatch):
    environ, real_open = _pinned_stub(tmp_path), os.open

    def failing_open(name, *args, **kwargs):
        if name == "/":
            raise OSError(errno.EACCES, "injected")
        return real_open(name, *args, **kwargs)
    monkeypatch.setattr(os, "open", failing_open)
    with pytest.raises(PinnedBinaryError, match=RUST_SCANNER):
        pinned_binary(RUST_SCANNER, RUST_SCANNER_SHA256, environ)


def _module_lines(call):
    """Every (code, line) of source_dependencies.py that *call* runs, in order, each once."""
    import sys
    import tessera._dev.source_dependencies as dependencies
    module, hits = dependencies.__file__, {}

    def local(frame, event, arg):
        if event == "line":
            hits.setdefault((frame.f_code, frame.f_lineno))
        return local
    previous = sys.gettrace()
    sys.settrace(lambda frame, event, arg: local if frame.f_code.co_filename == module else None)
    try:
        call()
    finally:
        sys.settrace(previous)
    return list(hits)


def _interrupting_trace(target):
    """A trace that raises KeyboardInterrupt once, the first time *target* (code, line) runs."""
    fired = []

    def local(frame, event, arg):
        if event == "line" and not fired and (frame.f_code, frame.f_lineno) == target:
            fired.append(True)
            raise KeyboardInterrupt
        return local
    return lambda frame, event, arg: local if frame.f_code is target[0] else None


class _RecordingCall:
    """A ctypes function that records each descriptor it returns; argtypes and restype pass through."""

    def __init__(self, function, opened):
        self.function, self.opened = function, opened

    def __setattr__(self, name, value):
        if name in ("argtypes", "restype"):
            setattr(self.function, name, value)
        else:
            object.__setattr__(self, name, value)

    def __call__(self, *args):
        descriptor = self.function(*args)
        if descriptor >= 0:
            self.opened.append(descriptor)
        return descriptor


def _interrupt_everywhere(monkeypatch, call):
    """Interrupt *call* once at each line it runs in source_dependencies.py, in every frame:
    each time, every descriptor it opened is closed exactly once.

    The descriptors are tracked as they are opened (os.open, os.memfd_create and
    libc's memfd_create through ctypes), not found by probing a range of numbers
    or by listing /proc/self/fd, so a descriptor of any number is checked."""
    import ctypes
    import sys
    real_open, real_close, real_cdll = os.open, os.close, ctypes.CDLL
    opened, closes = [], []

    def recording_open(*args, **kwargs):
        descriptor = real_open(*args, **kwargs)
        opened.append(descriptor)
        return descriptor

    def recording_close(descriptor):
        closes.append(descriptor)
        real_close(descriptor)

    def recording_cdll(name, *args, **kwargs):
        library = real_cdll(name, *args, **kwargs)
        library.memfd_create = _RecordingCall(library.memfd_create, opened)
        return library
    monkeypatch.setattr(os, "open", recording_open)
    monkeypatch.setattr(os, "close", recording_close)
    monkeypatch.setattr(ctypes, "CDLL", recording_cdll)
    if hasattr(os, "memfd_create"):
        real_create = os.memfd_create

        def recording_create(*args):
            descriptor = real_create(*args)
            opened.append(descriptor)
            return descriptor
        monkeypatch.setattr(os, "memfd_create", recording_create)
    targets = _module_lines(call)
    assert targets, "the call ran no line of source_dependencies.py"
    assert opened and sorted(closes) == sorted(opened), "the uninterrupted call must open and close descriptors"
    for target in targets:
        opened.clear()
        closes.clear()
        interrupted = False
        previous = sys.gettrace()
        sys.settrace(_interrupting_trace(target))
        try:
            call()
        except KeyboardInterrupt:
            interrupted = True
        finally:
            sys.settrace(previous)
        where = f"{target[0].co_name}:{target[1]}"
        assert interrupted, where
        assert sorted(closes) == sorted(opened), (where, opened, closes)
        for descriptor in opened:
            with pytest.raises(OSError) as closed:
                os.fstat(descriptor)
            assert closed.value.errno == errno.EBADF, (where, descriptor)


def test_an_interrupt_at_any_line_of_the_loader_leaks_no_descriptor(tmp_path, monkeypatch):
    environ = _pinned_stub(tmp_path)
    _interrupt_everywhere(monkeypatch, lambda: pinned_binary(RUST_SCANNER, RUST_SCANNER_SHA256, environ))


@pytest.mark.parametrize("memfd", ["os.memfd_create", "ctypes memfd_create"])
def test_an_interrupt_at_any_line_of_the_sealed_run_leaks_no_descriptor(monkeypatch, memfd):
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, b"", b""))
    if memfd.startswith("ctypes"):
        monkeypatch.delattr(os, "memfd_create")
    _interrupt_everywhere(monkeypatch, lambda: run_pinned(b"#!/bin/sh\ntrue\n", RUST_SCANNER, (), b""))


@pytest.mark.parametrize("statement", ["seen[K] = 1", "seen[K]: int = 1", "seen[K] += 1", "del seen[K]"])
def test_file_read_in_target(tmp_path, statement):
    target = tmp_path / "data.json"
    target.write_text("{}")
    source = _HERE + statement.replace("K", "(HERE / 'data.json').read_text()")
    assert _scan(source, tmp_path)[0] == {target}
