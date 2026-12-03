"""The opt-in loader of the Rust alphabet engine fails closed, by field (#2238).

``tessera._alphabet_rs.load`` takes a path and a SHA-256 pin.  These tests
need no built library: every refusal happens before ``dlopen``, and the one
case that reaches ``dlopen`` uses a file that is not a shared object.  The
cases that need the real engine skip unless ``TESSERA_ALPHABET_RS`` is set.
"""

import ast
import hashlib
import os
from pathlib import Path
import tempfile

import pytest

from tessera import _alphabet_rs, alphabet
from tessera._alphabet_rs import PATH_ENV, PIN_ENV, AlphabetEngineError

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
def no_tempdir(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the loader made a private copy of bytes it had not verified")
    monkeypatch.setattr(tempfile, "mkdtemp", refuse)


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
])
def test_a_malformed_request_is_refused_before_any_file_is_opened(quiet_env, no_read, path, pin, field):
    before = alphabet._ENGINE
    with pytest.raises(AlphabetEngineError, match=field):
        _alphabet_rs.load(path, pin)
    assert alphabet._ENGINE is before


def test_a_pin_without_a_path_is_refused(quiet_env, no_read, monkeypatch):
    monkeypatch.setenv(PIN_ENV, PIN)
    with pytest.raises(AlphabetEngineError, match=f"names no library although {PIN_ENV} is set"):
        _alphabet_rs.enable()


def test_a_path_without_a_pin_is_refused(quiet_env, no_read, monkeypatch):
    monkeypatch.setenv(PATH_ENV, "/opt/libtessera_alphabet_rs.so")
    with pytest.raises(AlphabetEngineError, match=f"{PIN_ENV} is required"):
        _alphabet_rs.enable()


def _refused(path, pin, match):
    before, fd = alphabet._ENGINE, _lowest_free_fd()
    with pytest.raises(AlphabetEngineError, match=match):
        _alphabet_rs.enable(str(path), pin)
    assert alphabet._ENGINE is before
    assert _lowest_free_fd() == fd, "the refused load leaked a descriptor"


def test_a_symlinked_leaf_is_refused(quiet_env, no_tempdir, library):
    path, pin = library
    link = path.parent / "link.so"
    link.symlink_to(path)
    _refused(link, pin, "without following a link")


def test_a_symlinked_parent_is_refused(quiet_env, no_tempdir, library):
    path, pin = library
    link = path.parent.parent / "linked"
    link.symlink_to(path.parent, target_is_directory=True)
    _refused(link / path.name, pin, "without following a link")


def test_a_fifo_is_refused_without_blocking(quiet_env, no_tempdir, library):
    path, _ = library
    fifo = path.parent / "fifo.so"
    os.mkfifo(fifo)
    _refused(fifo, PIN, "not a regular file")


def test_a_directory_or_a_missing_file_is_refused(quiet_env, no_tempdir, library):
    path, pin = library
    _refused(path.parent, pin, "not a regular file")
    _refused(path.parent / "absent.so", pin, "without following a link")


def test_a_digest_mismatch_is_refused_before_any_copy(quiet_env, no_tempdir, library):
    path, pin = library
    wrong = ("1" if pin[0] == "0" else "0") + pin[1:]
    _refused(path, wrong, f"hashes to {pin}, not the pinned")


def test_bytes_that_do_not_load_leave_no_copy_and_no_descriptor(quiet_env, library, monkeypatch):
    path, pin = library
    made = []
    real = tempfile.mkdtemp

    def recorded(*args, **kwargs):
        made.append(real(*args, **kwargs))
        assert os.stat(made[-1]).st_mode & 0o777 == 0o700
        return made[-1]

    monkeypatch.setattr(tempfile, "mkdtemp", recorded)
    _refused(path, pin, "does not load")
    assert len(made) == 1 and not os.path.exists(made[0])


def test_alphabet_never_imports_the_loader():
    """The dependency points down: only the loader names ``alphabet``, never the reverse."""
    tree = ast.parse(Path(alphabet.__file__).read_text())
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
                for alias in node.names}
    modules = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert "_alphabet_rs" not in imported and not any("_alphabet_rs" in (m or "") for m in modules)


needs_engine = pytest.mark.skipif(
    not os.environ.get(PATH_ENV),
    reason="TESSERA_ALPHABET_RS names no cdylib: the real-library cases have nothing to load")


@needs_engine
def test_the_real_engine_installs_and_restores(monkeypatch):
    made = []
    real = tempfile.mkdtemp

    def recorded(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(tempfile, "mkdtemp", recorded)
    monkeypatch.setattr(alphabet, "_ENGINE", None)
    with _alphabet_rs.use_alphabet_rs() as engine:
        assert alphabet._active_engine() is engine
        assert alphabet._ENGINE is None, "a scoped engine must not touch the process default"
        assert engine.sha256 == os.environ[PIN_ENV]
    assert alphabet._active_engine() is None
    assert _alphabet_rs.load() is engine, "one digest maps to one loaded library"
    assert all(not os.path.exists(directory) for directory in made)
