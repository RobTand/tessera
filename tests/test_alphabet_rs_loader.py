"""The opt-in loader of the Rust alphabet engine fails closed, by field (#2238).

``tessera._alphabet_rs.load`` takes a path and a SHA-256 pin.  These tests
need no built library: every refusal happens before ``dlopen``, and the one
case that reaches ``dlopen`` uses a file that is not a shared object.  The
cases that need the real engine skip unless ``TESSERA_ALPHABET_RS`` is set.
"""

import ast
import errno
import fcntl
import hashlib
import inspect
import os
from pathlib import Path
import sys
import tempfile
import threading

import pytest

from tessera import _alphabet_rs, alphabet
from tessera._alphabet_rs import PATH_ENV, PIN_ENV, AlphabetEngineError
from tessera.alphabet import ENGINE_METHODS, GAUSSIAN_SOURCE, set_alphabet_engine, use_alphabet_engine

PIN = "0" * 64


def _lowest_free_fd() -> int:
    fd = os.open(os.devnull, os.O_RDONLY)
    os.close(fd)
    return fd


@pytest.fixture
def quiet_env(monkeypatch):
    monkeypatch.delenv(PATH_ENV, raising=False)
    monkeypatch.delenv(PIN_ENV, raising=False)


@pytest.fixture
def no_read(monkeypatch):
    def refuse(*args):
        raise AssertionError("the loader opened a file before it validated the request")
    monkeypatch.setattr(_alphabet_rs, "_read", refuse)


@pytest.fixture
def no_copy(monkeypatch):
    """Fail the test if the loader writes a file or makes a memfd of unverified bytes."""
    def refuse(*args, **kwargs):
        raise AssertionError("the loader copied bytes it had not verified, or wrote them to a file")
    monkeypatch.setattr(tempfile, "mkdtemp", refuse)
    monkeypatch.setattr(_alphabet_rs, "_memfd_create", refuse)


@pytest.fixture
def library(tmp_path):
    """A regular file under a symlink-free absolute path, and its digest."""
    root = Path(os.path.realpath(tmp_path))
    path = root / "lib" / "libtessera_alphabet_rs.so"
    path.parent.mkdir()
    path.write_bytes(b"not an ELF object")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("path,pin,field", [
    ("", PIN, "names no library"),
    ("   ", PIN, "names no library"),
    ("/opt/lib.so", "", "is required"),
    ("/opt/lib.so", "  ", "is required"),
    ("/opt/lib.so", "A" * 64, "64 lowercase hex"),
    ("/opt/lib.so", "0" * 63, "64 lowercase hex"),
    ("/opt/lib.so", PIN + "\n", "64 lowercase hex"),
    ("/opt/lib.so", "g" * 64, "64 lowercase hex"),
    ("lib.so", PIN, "absolute path"),
    ("opt/lib.so", PIN, "absolute path"),
    ("//opt/lib.so", PIN, "absolute path"),
    (" /opt/lib.so", PIN, "absolute path"),
    ("/opt/lib.so ", PIN, "absolute path"),
    ("/opt/../lib.so", PIN, "component"),
    ("/opt/./lib.so", PIN, "component"),
    ("/opt//lib.so", PIN, "component"),
    ("/opt/lib.so/", PIN, "component"),
    ("/opt/li\x00b.so", PIN, "NUL"),
    (Path("/opt/lib.so"), PIN, "must be str"),
    ("/opt/lib.so", PIN.encode(), "must be str"),
])
def test_a_malformed_request_is_refused_before_any_file_is_opened(quiet_env, no_read, path, pin, field):
    before = alphabet._ENGINE
    with pytest.raises(AlphabetEngineError, match=field):
        _alphabet_rs.load(path, pin)
    assert alphabet._ENGINE is before


@pytest.fixture
def manifest(monkeypatch):
    monkeypatch.setattr(_alphabet_rs.rust, "locate", lambda *args: ("/bundle/lib.so", PIN))


@pytest.mark.parametrize("env,field", [
    ({PIN_ENV: PIN}, f"names no library although {PIN_ENV} is set"),
    ({PATH_ENV: "/opt/lib.so"}, f"{PIN_ENV} is required"),
    ({PATH_ENV: "/opt/lib.so", PIN_ENV: "bad"}, "64 lowercase hex"),
    ({PATH_ENV: ""}, "names no library"),
    ({PIN_ENV: ""}, "names no library")])
def test_invalid_environment_stops_before_manifest(quiet_env, manifest, no_read, monkeypatch, env, field):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(AlphabetEngineError, match=field):
        _alphabet_rs.enable()


def _refused(path, pin, match):
    before, fd = alphabet._ENGINE, _lowest_free_fd()
    with pytest.raises(AlphabetEngineError, match=match):
        _alphabet_rs.enable(str(path), pin)
    assert alphabet._ENGINE is before
    assert _lowest_free_fd() == fd, "the refused load leaked a descriptor"


def test_a_symlinked_leaf_is_refused(quiet_env, no_copy, library):
    path, pin = library
    link = path.parent / "link.so"
    link.symlink_to(path)
    _refused(link, pin, "without following a link")


def test_a_symlinked_parent_is_refused(quiet_env, no_copy, library):
    path, pin = library
    link = path.parent.parent / "linked"
    link.symlink_to(path.parent, target_is_directory=True)
    _refused(link / path.name, pin, "without following a link")


def test_a_fifo_is_refused_without_blocking(quiet_env, no_copy, library):
    path, _ = library
    fifo = path.parent / "fifo.so"
    os.mkfifo(fifo)
    _refused(fifo, PIN, "not a regular file")


def test_a_directory_or_a_missing_file_is_refused(quiet_env, no_copy, library):
    path, pin = library
    _refused(path.parent, pin, "not a regular file")
    _refused(path.parent / "absent.so", pin, "without following a link")


def test_a_digest_mismatch_is_refused_before_any_copy(quiet_env, no_copy, library):
    path, pin = library
    wrong = ("1" if pin[0] == "0" else "0") + pin[1:]
    _refused(path, wrong, f"hashes to {pin}, not the pinned")


def test_bytes_that_do_not_load_leave_no_file_and_no_descriptor(quiet_env, library, monkeypatch):
    """Verified bytes go to a memfd, never to a file; a failed load closes it."""
    path, pin = library

    def refuse(*args, **kwargs):
        raise AssertionError("the loader wrote the library to a file")

    monkeypatch.setattr(tempfile, "mkdtemp", refuse)
    _refused(path, pin, "does not load")


def _line_after(function, needle: str) -> int:
    """The source line number of ``needle`` in ``function``: the acquisition an interrupt follows."""
    lines, first = inspect.getsourcelines(function)
    hits = [first + index for index, line in enumerate(lines) if needle in line]
    assert len(hits) == 1, (needle, hits)
    return hits[0]


def _interrupt_after_line(code, line):
    """A trace function that raises ``KeyboardInterrupt`` at the first line event after ``line`` in ``code``."""
    fired = []

    def local(frame, event, arg):
        if event == "line" and frame.f_lineno > line and not fired:
            fired.append(frame.f_lineno)
            raise KeyboardInterrupt
        return local

    def tracer(frame, event, arg):
        return local if frame.f_code is code and not fired else None

    return tracer, fired


@pytest.mark.parametrize("where", ["close", "root", "child", "leaf"])
def test_an_interrupt_leaves_every_descriptor_closed_exactly_once(quiet_env, library, monkeypatch, where):
    """Interrupt at the first close, or right after an acquisition: every fd the walk opened is closed once."""
    path, pin = library
    wrong = ("1" if pin[0] == "0" else "0") + pin[1:]
    real_open, real_close = os.open, os.close
    opened, closed, fired = [], [], []

    def recording_open(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        opened.append(fd)
        return fd

    def recording_close(fd):
        real_close(fd)
        closed.append(fd)
        if where == "close" and not fired:
            fired.append(fd)
            raise KeyboardInterrupt

    site = {
        "root": (_alphabet_rs._read, "root = os.open("),
        "child": (_alphabet_rs._read_below, "child = os.open("),
        "leaf": (_alphabet_rs._read_below, "leaf = os.open("),
    }.get(where)
    with monkeypatch.context() as patch:
        patch.setattr(os, "open", recording_open)
        patch.setattr(os, "close", recording_close)
        if site is not None:
            tracer, fired = _interrupt_after_line(site[0].__code__, _line_after(*site))
            sys.settrace(tracer)
        try:
            with pytest.raises(KeyboardInterrupt):
                _alphabet_rs.load(str(path), wrong)
        finally:
            sys.settrace(None)
    assert fired, f"the interrupt at {where} was never injected"
    assert opened, "the walk opened nothing"
    assert sorted(closed) == sorted(opened), f"opened {opened}, closed {closed}: each fd must close exactly once"
    for fd in opened:
        with pytest.raises(OSError) as error:
            os.fstat(fd)
        assert error.value.errno == errno.EBADF, f"fd {fd} is still open"


@pytest.mark.parametrize("through", ["os", "libc"])
def test_a_memfd_seals_with_the_kernel_constants(monkeypatch, through):
    """Both creation paths give a memfd that takes and reports every seal; python-build-standalone 3.12 has only libc."""
    if through == "libc":
        monkeypatch.delattr(os, "memfd_create", raising=False)
    elif not hasattr(os, "memfd_create"):
        pytest.skip("this CPython build has no os.memfd_create; the libc case covers it")
    fd = _lowest_free_fd()
    memfd = _alphabet_rs._memfd_create("tessera-alphabet-rs-test")
    try:
        os.write(memfd, b"sealed")
        fcntl.fcntl(memfd, _alphabet_rs.F_ADD_SEALS, _alphabet_rs.SEALS)
        assert fcntl.fcntl(memfd, _alphabet_rs.F_GET_SEALS) & _alphabet_rs.SEALS == _alphabet_rs.SEALS
        with pytest.raises(PermissionError):
            os.write(memfd, b"x")
    finally:
        os.close(memfd)
    assert _lowest_free_fd() == fd


def test_alphabet_never_imports_the_loader():
    """The dependency points down: only the loader names ``alphabet``, never the reverse."""
    tree = ast.parse(Path(alphabet.__file__).read_text())
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
                for alias in node.names}
    modules = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert "_alphabet_rs" not in imported and not any("_alphabet_rs" in (m or "") for m in modules)


#: The Bazel lane (TESSERA_RUST_ENGINES, tools/bazel/runtime.py) requires the engine: there nothing skips.
needs_engine = pytest.mark.skipif(
    not os.environ.get(PATH_ENV) and not os.environ.get("TESSERA_RUST_ENGINES"),
    reason="TESSERA_ALPHABET_RS names no cdylib: the real-library cases have nothing to load")


@needs_engine
def test_the_real_engine_is_scoped_and_sealed(monkeypatch, manifest):
    monkeypatch.setattr(alphabet, "_ENGINE", None)
    with _alphabet_rs.use_alphabet_rs() as engine:
        assert alphabet._active_engine() is engine
        assert alphabet._ENGINE is None, "a scoped engine must not touch the process default"
        assert engine.sha256 == os.environ[PIN_ENV]
    assert alphabet._active_engine() is None
    assert _alphabet_rs.load() is engine, "one digest maps to one loaded library"
    assert fcntl.fcntl(engine.memfd, _alphabet_rs.F_GET_SEALS) & _alphabet_rs.SEALS == _alphabet_rs.SEALS
    with pytest.raises(PermissionError):
        os.pwrite(engine.memfd, b"x", 0)


# --- the engine slot: validated, and scoped per thread (#2238) ---
# No library is needed: a stand-in engine answers every call with a value that
# names it, so each assertion reads which engine a call reached. Every test in
# this section starts from the reference slot (``reference_engine``).


class _Named:
    """An engine whose ``gaussian_source`` answers with its own name and declines the rest."""

    def __init__(self, name):
        self.name = name

    def gaussian_source(self, count, sigma):
        return (self.name,)

    def __getattr__(self, method):
        if method not in ENGINE_METHODS:
            raise AttributeError(method)
        return lambda *args: None


@pytest.fixture
def reference_engine(monkeypatch):
    monkeypatch.setattr(alphabet, "_ENGINE", None)


@pytest.mark.usefixtures("reference_engine")
@pytest.mark.parametrize("engine", [False, 0, "", object(), alphabet])
def test_an_object_that_is_not_an_engine_is_refused(engine):
    with pytest.raises(TypeError, match="lacks"):
        set_alphabet_engine(engine)
    with pytest.raises(TypeError, match="lacks"):
        with use_alphabet_engine(engine):
            pass
    assert alphabet._active_engine() is None
    assert GAUSSIAN_SOURCE(0) == ()


@pytest.mark.usefixtures("reference_engine")
def test_a_declining_engine_leaves_the_reference_result():
    expected = GAUSSIAN_SOURCE(5, 2.0)

    class Declines(_Named):
        def gaussian_source(self, count, sigma):
            return None

    with use_alphabet_engine(Declines("declines")):
        assert GAUSSIAN_SOURCE(5, 2.0) == expected


@pytest.mark.usefixtures("reference_engine")
def test_set_returns_the_engine_it_replaces():
    first, second = _Named("first"), _Named("second")
    assert set_alphabet_engine(first) is None
    assert set_alphabet_engine(second) is first
    assert GAUSSIAN_SOURCE(1) == ("second",)
    assert set_alphabet_engine(None) is second
    assert GAUSSIAN_SOURCE(1) != ("second",)


@pytest.mark.usefixtures("reference_engine")
def test_overlapping_scopes_in_two_threads_never_see_each_other():
    """Thread A enters, B enters, A leaves while B is still inside: each sees only its own."""
    process = _Named("process")
    set_alphabet_engine(process)
    a_in, b_in, a_out = threading.Event(), threading.Event(), threading.Event()
    seen, errors = {}, []
    bound = 30.0

    def run(name, enter, wait_before_exit, after_exit):
        try:
            with use_alphabet_engine(_Named(name)):
                enter.set()
                assert wait_before_exit.wait(bound)
                seen[name] = GAUSSIAN_SOURCE(1)
            if after_exit is not None:
                after_exit.set()
            seen[name + " after"] = GAUSSIAN_SOURCE(1)
        except BaseException as error:  # noqa: BLE001 -- surfaced in the main thread below
            errors.append(error)

    a = threading.Thread(target=run, args=("a", a_in, b_in, a_out))
    b = threading.Thread(target=run, args=("b", b_in, a_out, None))
    a.start()
    assert a_in.wait(bound)
    b.start()
    a.join(bound)
    b.join(bound)
    assert not errors, errors
    assert seen == {"a": ("a",), "a after": ("process",), "b": ("b",), "b after": ("process",)}
    assert GAUSSIAN_SOURCE(1) == ("process",)
    assert alphabet._ENGINE is process
