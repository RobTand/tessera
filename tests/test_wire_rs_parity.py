"""``tessera._wire_rs``: fail-closed configuration, and parity with the Python reference.

Every test here runs whether or not ``TESSERA_WIRE_RS_LIB`` is set.  The
configuration tests need no library.  The parity tests opt in with
``_wire_rs.enable()``, compare the engine the environment selects against the
Python reference and count what the engine served: with no library that count
is 0, and with one it equals every case in the engine's domain, so a library
that quietly stopped serving would fail here rather than compare Python with
Python.
"""

import errno
import fcntl
import hashlib
import os
import sys
import types

import pytest

from tessera import _wire_rs, scale_codec

LIB = os.environ.get("TESSERA_WIRE_RS_LIB")
_F_GET_SEALS = 1034  # linux/fcntl.h; CPython builds can lack the name
_PIN = "0" * 64


@pytest.fixture
def fresh(monkeypatch):
    """A process that has made no wire call yet, with no engine configured or registered."""
    monkeypatch.setattr(scale_codec, "_census_engine", None)
    monkeypatch.setattr(_wire_rs, "_SEEN", None)
    monkeypatch.setattr(_wire_rs, "_LOADED", {})
    for name in _wire_rs._ENV:
        monkeypatch.delenv(name, raising=False)

    def configure(mode=None, lib=None, pin=None):
        for name, value in zip(_wire_rs._ENV, (mode, lib, pin)):
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)

    return configure


@pytest.fixture
def enabled(monkeypatch):
    """The engine the environment selects, registered for this test only."""
    monkeypatch.setattr(scale_codec, "_census_engine", None)
    assert _wire_rs.enable() is bool(LIB)
    assert (scale_codec._census_engine is _wire_rs.scale_classes) is bool(LIB)


@pytest.fixture
def served(monkeypatch):
    """Count the engine calls that returned OK."""
    count = {"ok": 0}
    real = _wire_rs._call

    def counting(*args):
        real(*args)
        count["ok"] += 1

    monkeypatch.setattr(_wire_rs, "_call", counting)
    return count


# -- configuration: checked before any input, and fail closed ----------------

#: Inputs the engine would never serve: the configuration must still be read first.
_INELIGIBLE = (
    lambda: _wire_rs.scale_classes(0.5),
    lambda: _wire_rs.scale_classes(True),
    _wire_rs.enable,
)


@pytest.mark.parametrize("call", _INELIGIBLE)
@pytest.mark.parametrize(
    "mode, lib, pin, message",
    [
        ("fast", None, None, "is not one of"),
        ("", None, None, "is not one of"),
        ("rust", None, None, "TESSERA_WIRE_RS_LIB is unset"),
        (None, "/nonexistent/lib.so", None, "64 lowercase hex"),
        (None, "/nonexistent/lib.so", "", "64 lowercase hex"),
        (None, "/nonexistent/lib.so", "A" * 64, "64 lowercase hex"),
        (None, "/nonexistent/lib.so", "0" * 63, "64 lowercase hex"),
        (None, None, _PIN, "names no library"),
        (None, "", _PIN, "names no library"),
        ("python", "/nonexistent/lib.so", "zz", "64 lowercase hex"),
        (None, "libtessera_wire_rs.so", _PIN, "not a normalized absolute path"),
        (None, "//nonexistent/lib.so", _PIN, "not a normalized absolute path"),
        (None, "/nonexistent/../lib.so", _PIN, "not a normalized absolute path"),
        (None, "/nonexistent/./lib.so", _PIN, "not a normalized absolute path"),
        (None, "/nonexistent//lib.so", _PIN, "not a normalized absolute path"),
        (None, "/nonexistent/", _PIN, "not a normalized absolute path"),
        (None, "/nonexistent/lib.so", _PIN, "cannot open"),
    ],
)
def test_bad_configuration_raises_before_eligibility(fresh, call, mode, lib, pin, message):
    fresh(mode, lib, pin)
    with pytest.raises(_wire_rs.WireEngineError, match=message):
        call()


def test_unset_and_python_mode_serve_nothing(fresh):
    assert _wire_rs.engine() is None
    assert _wire_rs.scale_classes(0) is None
    fresh("python", "/nonexistent/lib.so", _PIN)
    _wire_rs._SEEN = None
    assert _wire_rs.engine() is None


def test_configuration_change_between_calls_fails_closed(fresh):
    assert _wire_rs.engine() is None
    fresh("python")
    with pytest.raises(_wire_rs.WireEngineError, match="changed after the first wire call"):
        _wire_rs.scale_classes(0)


def _pin_of(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def test_symlink_fifo_directory_and_wrong_pin_are_refused(fresh, tmp_path):
    real = tmp_path / "lib.so"
    real.write_bytes(b"\x7fELF not really a library")
    link = tmp_path / "link.so"
    link.symlink_to(real)
    fifo = tmp_path / "fifo.so"
    os.mkfifo(fifo)
    (tmp_path / "linked-dir").symlink_to(tmp_path)
    cases = [
        (str(link), _pin_of(real), "cannot open without following links"),
        (str(tmp_path / "linked-dir" / "lib.so"), _pin_of(real), "cannot open without following links"),
        (str(fifo), _PIN, "not a regular file"),
        (str(tmp_path), _PIN, "not a regular file"),
        (str(real), _PIN, "not the pinned"),
        (str(real), _pin_of(real), "verified bytes do not load"),
    ]
    for path, pin, message in cases:
        with pytest.raises(_wire_rs.WireEngineError, match=message):
            _wire_rs.load(path, pin)


class _Descriptors:
    """Record each descriptor ``load`` acquires and really closes, and inject one ``KeyboardInterrupt``.

    ``where`` is ``None`` (never), ``("acquired", k)`` -- at the first line ``_wire_rs`` runs
    after its k-th acquisition --, or ``("before-close", k)`` / ``("after-close", k)`` -- on
    either side of the k-th close call's syscall.
    """

    def __init__(self, patch, where=None):
        self.opened, self.closed, self.fired = [], [], False
        kind, index = where or (None, 0)
        real_open, real_close, real_memfd = os.open, os.close, _wire_rs._memfd_create
        closes, pending = [0], []

        def acquired(fd):
            self.opened.append(fd)
            if kind == "acquired" and len(self.opened) == index:
                pending.append(fd)
            return fd

        def closing(fd):
            closes[0] += 1
            hit = not self.fired and closes[0] == index
            if hit and kind == "before-close":
                self.fired = True
                raise KeyboardInterrupt
            real_close(fd)
            self.closed.append(fd)
            if hit and kind == "after-close":
                self.fired = True
                raise KeyboardInterrupt

        def line(frame, event, arg):
            if event == "line" and pending:
                pending.clear()
                self.fired = True
                raise KeyboardInterrupt
            return line

        patch.setattr(_wire_rs.os, "open", lambda *args, **kwargs: acquired(real_open(*args, **kwargs)))
        patch.setattr(_wire_rs, "_memfd_create", lambda *args: acquired(real_memfd(*args)))
        patch.setattr(_wire_rs.os, "close", closing)
        self.tracer = (lambda frame, event, arg: line if frame.f_globals is vars(_wire_rs) else None) \
            if kind == "acquired" else None

    def load(self, path, pin):
        previous = sys.gettrace()
        sys.settrace(self.tracer)
        try:
            return _wire_rs.load(path, pin)
        finally:
            sys.settrace(previous)

    def assert_each_closed_once(self, held=()):
        assert self.opened
        assert sorted(self.closed + list(held)) == sorted(self.opened)
        for fd in self.opened:
            if fd in held:
                continue
            with pytest.raises(OSError) as closed:
                os.fstat(fd)
            assert closed.value.errno == errno.EBADF


@pytest.mark.parametrize("kind", ["acquired", "before-close", "after-close"])
def test_an_interrupt_around_any_descriptor_leaks_and_double_closes_nothing(fresh, tmp_path, monkeypatch, kind):
    """Sweep the interrupt over every acquisition, and both sides of every close, until a load completes."""
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"pinned bytes")
    pin = _pin_of(lib)
    monkeypatch.setattr(_wire_rs.ctypes, "CDLL",
                        lambda path: _stub(twr_abi_version=_wire_rs.ABI_VERSION, twr_scale_classes=0))
    interrupted = 0
    for index in range(1, 128):
        with monkeypatch.context() as patch:
            descriptors = _Descriptors(patch, (kind, index))
            try:
                descriptors.load(str(lib), pin)
            except KeyboardInterrupt:
                assert descriptors.fired
                descriptors.assert_each_closed_once()
                interrupted += 1
                continue
        assert not descriptors.fired
        memfd = descriptors.opened[-1]
        assert _wire_rs._SEALED[-1] == memfd
        descriptors.assert_each_closed_once(held=(memfd,))
        break
    else:
        pytest.fail("no load completed")
    # Acquired: "/", each of the path's directories, the leaf and the memfd. Closed: all but the memfd.
    components = len(str(lib).split("/")) - 1
    assert interrupted == (components + 2 if kind == "acquired" else components + 1)


@pytest.mark.parametrize("call", ["fstat", "read"])
def test_a_read_fault_is_a_wire_engine_error_and_closes_the_file(fresh, tmp_path, monkeypatch, call):
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"pinned bytes")
    pin = _pin_of(lib)

    def fault(*args):
        raise OSError(errno.EIO, "injected fault")

    with monkeypatch.context() as patch:
        descriptors = _Descriptors(patch)
        patch.setattr(_wire_rs.os, call, fault)
        with pytest.raises(_wire_rs.WireEngineError, match="cannot read: .*injected fault"):
            _wire_rs.load(str(lib), pin)
    descriptors.assert_each_closed_once()


def test_an_embedded_nul_is_refused_by_name(tmp_path):
    """Every parent exists, so only the NUL in the leaf can refuse this path."""
    with pytest.raises(_wire_rs.WireEngineError, match="not a normalized absolute path"):
        _wire_rs.load(f"{tmp_path}/lib\x00.so", _PIN)


def _stub(**symbols):
    """A stand-in for the loaded library: ``ctypes`` sets attributes on each symbol."""
    return types.SimpleNamespace(**{name: lambda *args, value=value: value for name, value in symbols.items()})


def test_dlopen_maps_a_sealed_copy_of_the_verified_bytes(fresh, tmp_path, monkeypatch):
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"pinned bytes")
    seen = []

    def cdll(path):
        fd = int(path.removeprefix("/proc/self/fd/"))
        assert path == f"/proc/self/fd/{fd}"
        seen.append((fcntl.fcntl(fd, _F_GET_SEALS), os.pread(fd, 64, 0)))
        return _stub(twr_abi_version=_wire_rs.ABI_VERSION, twr_scale_classes=0)

    monkeypatch.setattr(_wire_rs.ctypes, "CDLL", cdll)
    _wire_rs.load(str(lib), _pin_of(lib))
    assert seen == [(0x1 | 0x2 | 0x4 | 0x8, b"pinned bytes")]  # SEAL, SHRINK, GROW, WRITE
    assert os.fstat(_wire_rs._SEALED[-1]).st_size == len(b"pinned bytes")


def test_wrong_abi_and_missing_symbols_are_refused(fresh, tmp_path, monkeypatch):
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"pinned bytes")
    stubs = iter([
        _stub(twr_abi_version=1, twr_scale_classes=0),
        _stub(twr_abi_version=_wire_rs.ABI_VERSION),
        _stub(twr_scale_classes=0),
        _stub(twr_abi_version=_wire_rs.ABI_VERSION, twr_scale_classes=0),
    ])
    monkeypatch.setattr(_wire_rs.ctypes, "CDLL", lambda path: next(stubs))
    with pytest.raises(_wire_rs.WireEngineError, match="speaks ABI 1, not 2"):
        _wire_rs.load(str(lib), _pin_of(lib))
    for _ in range(2):
        with pytest.raises(_wire_rs.WireEngineError, match="lacks a tessera-wire-rs symbol"):
            _wire_rs.load(str(lib), _pin_of(lib))
    assert _wire_rs.load(str(lib), _pin_of(lib)).twr_scale_classes() == 0


@pytest.mark.parametrize("status", [1, 2, 3, -1, 99])
def test_an_engine_defect_status_raises(fresh, tmp_path, monkeypatch, status):
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"pinned bytes")
    stub = _stub(twr_abi_version=_wire_rs.ABI_VERSION, twr_scale_classes=status)
    monkeypatch.setattr(_wire_rs.ctypes, "CDLL", lambda path: stub)
    fresh("rust", str(lib), _pin_of(lib))
    assert _wire_rs.enable() is True
    with pytest.raises(_wire_rs.WireEngineError, match=f"returned status {status}: an engine defect"):
        scale_codec.legal_set_digest(0)


def test_the_first_load_runs_under_the_lock(fresh, tmp_path, monkeypatch):
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"pinned bytes")
    held = []

    def cdll(path):
        held.append(_wire_rs._LOCK.locked())
        return _stub(twr_abi_version=_wire_rs.ABI_VERSION, twr_scale_classes=0)

    monkeypatch.setattr(_wire_rs.ctypes, "CDLL", cdll)
    fresh("rust", str(lib), _pin_of(lib))
    assert _wire_rs.engine() is _wire_rs.engine()
    assert held == [True]


@pytest.mark.parametrize("engine", [False, 0, "scale_classes", b""])
def test_only_a_callable_or_none_registers(fresh, engine):
    with pytest.raises(TypeError, match="a census engine is a callable or None"):
        scale_codec.register_census_engine(engine)
    assert scale_codec._census_engine is None


def test_nothing_reaches_the_engine_until_enable(fresh, monkeypatch):
    """``scale_codec`` holds a hook, not an import: a configured library is inert until registered."""
    monkeypatch.setattr(_wire_rs, "scale_classes", lambda clip: pytest.fail("engine reached without enable()"))
    assert scale_codec._census_engine is None
    assert "_wire_rs" not in scale_codec.__dict__
    assert scale_codec._group_ordinals(True)[127 * 256] == 1


# -- parity: the engine the environment selects against the reference --------


def _reference_ordinals(clip):
    return bytes(
        scale_codec._ORDINALS[scale_codec.classify_group(base, refinement, clip)]
        for base in range(256)
        for refinement in range(256)
    )


@pytest.mark.parametrize("clip", [-300, -9, 0, 1, 300])
def test_scale_census_matches_the_reference(enabled, served, clip):
    reference = _reference_ordinals(clip)
    assert _wire_rs.scale_classes(clip) == (reference if LIB else None)
    assert scale_codec.legal_set_digest(clip) == hashlib.sha256(reference).hexdigest()
    census = {}
    for ordinal in reference:
        key = scale_codec._CLASSES[ordinal].value
        census[key] = census.get(key, 0) + 1
    served_census = scale_codec.classification_census(clip)
    assert list(served_census.items()) == list(census.items())
    assert served["ok"] == (3 if LIB else 0)


def test_scale_census_out_of_domain_falls_back_to_the_reference(enabled, served):
    for clip in (1 << 31, -(1 << 31) - 1, True, 0.5, 10**4300, float("nan"), float("inf"), -0.0):
        assert _wire_rs.scale_classes(clip) is None
    for clip in (0.5, float("nan"), float("-inf"), -0.0):
        with pytest.raises(TypeError, match="clip exponent must be an exact integer"):
            scale_codec.classification_census(clip)
    assert scale_codec.legal_set_digest(True) == scale_codec.legal_set_digest(1)
    assert served["ok"] == (1 if LIB else 0)
