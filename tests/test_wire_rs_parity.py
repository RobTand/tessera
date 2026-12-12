"""``tessera.native_wire``: fail-closed configuration, and parity with the Python reference.

Every test here runs whether or not an engine is loaded.  The configuration
tests need no library and clear this machine's pin.  The parity tests compare
the engine the environment (or this machine's pin) selects against the Python
reference and count what the engine served: with no library that count
is 0, and with one it equals every case in the engine's domain, so a library
that quietly stopped serving would fail here rather than compare Python with
Python.
"""

import _ctypes
import contextlib
import ctypes
import errno
import fcntl
import fnmatch
import hashlib
import os
import platform
import sys
import types
from pathlib import Path

import pytest

from _wire_rs_fixtures import calls, enabled, served  # noqa: F401
from tessera import native_wire, scale_codec

_F_GET_SEALS = 1034  # linux/fcntl.h; CPython builds can lack the name
_PIN = "0" * 64
#: A real build to load, when this host has one: this machine's pin.
_REAL = next(((p, pin) for m, (p, pin) in native_wire.PINNED.items()
              if m == platform.machine() and os.path.exists(p)), None)


def _kept_since(kept):
    """The memfds kept for the process by loads after ``_sealed_fds()`` had ``kept`` entries."""
    return list(native_wire._sealed_fds()[kept:])
#: Handles ``native_wire`` unloaded while the ``fresh`` fixture stood in for ``dlclose``.
UNLOADED: "list[int]" = []


@pytest.fixture
def fresh(monkeypatch):
    """A process that has made no wire call yet, with no engine configured or registered."""
    monkeypatch.setattr(native_wire, "PINNED", {})
    monkeypatch.setattr(native_wire, "_dlclose", UNLOADED.append, raising=False)
    monkeypatch.setattr(native_wire, "_SEEN", None)
    monkeypatch.setattr(native_wire, "_LOADED", {})
    monkeypatch.setattr(native_wire, "_CACHE", None)
    monkeypatch.delenv("TESSERA_WIRE_ENGINE", raising=False)

    def configure(mode=None, lib=None, pin=None):
        """Select ``mode``, and pin ``(lib, pin)`` for this machine (no pin when ``lib`` is None)."""
        if mode is None:
            monkeypatch.delenv("TESSERA_WIRE_ENGINE", raising=False)
        else:
            monkeypatch.setenv("TESSERA_WIRE_ENGINE", mode)
        monkeypatch.setattr(native_wire, "PINNED", {} if lib is None else {platform.machine(): (lib, pin)})
        monkeypatch.setattr(native_wire, "_CACHE", None)

    return configure


# -- configuration: checked before any input, and fail closed ----------------

#: Inputs the engine would never serve: the configuration must still be read first.
_INELIGIBLE = (
    lambda: native_wire.scale_classes(0.5),
    lambda: native_wire.scale_classes(True),
    native_wire.engine,
)


@pytest.mark.parametrize("call", _INELIGIBLE)
@pytest.mark.parametrize(
    "mode, lib, pin, message",
    [
        ("fast", None, None, "is not one of"),
        ("", None, None, "is not one of"),
        ("rust", None, None, "no pinned library is present"),
        ("rust", "/nonexistent/lib.so", _PIN, "no pinned library is present"),
        (None, "/nonexistent/lib.so", None, "64 lowercase hex"),
        (None, "/nonexistent/lib.so", "", "64 lowercase hex"),
        (None, "/nonexistent/lib.so", "A" * 64, "64 lowercase hex"),
        (None, "/nonexistent/lib.so", "0" * 63, "64 lowercase hex"),
        ("python", "/nonexistent/lib.so", "zz", "64 lowercase hex"),
        (None, "", _PIN, "not a normalized absolute path"),
        (None, "libtessera_wire_rs.so", _PIN, "not a normalized absolute path"),
        (None, "//nonexistent/lib.so", _PIN, "not a normalized absolute path"),
        (None, "/nonexistent/../lib.so", _PIN, "not a normalized absolute path"),
        (None, "/nonexistent/./lib.so", _PIN, "not a normalized absolute path"),
        (None, "/nonexistent//lib.so", _PIN, "not a normalized absolute path"),
        (None, "/nonexistent/", _PIN, "not a normalized absolute path"),
        ("python", "relative.so", _PIN, "not a normalized absolute path"),
    ],
)
def test_bad_configuration_raises_before_eligibility(fresh, call, mode, lib, pin, message):
    fresh(mode, lib, pin)
    with pytest.raises(native_wire.WireEngineError, match=message):
        call()


def test_unset_and_python_mode_serve_nothing(fresh):
    assert native_wire.engine() is None
    assert native_wire.scale_classes(0) is None
    fresh("python", "/nonexistent/lib.so", _PIN)
    native_wire._SEEN = None
    assert native_wire.engine() is None


def test_configuration_change_between_calls_fails_closed(fresh):
    assert native_wire.engine() is None
    fresh("python")
    with pytest.raises(native_wire.WireEngineError, match="changed after the first wire call"):
        native_wire.scale_classes(0)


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
        with pytest.raises(native_wire.WireEngineError, match=message):
            native_wire.load(path, pin)


#: Lines that open a ``with`` block in ``native_wire``.  CPython 3.12 runs a block's exit
#: (the ``__exit__`` call) under the ``with`` line, outside the block's own exception
#: range, so an interrupt raised there lands in the cleanup itself, which no Python
#: construct can defend.  The sweep covers every other line.
_WITH_LINES = frozenset(
    number for number, text in enumerate(open(native_wire.__file__, encoding="utf-8").read().splitlines(), 1)
    if text.lstrip().startswith("with ")
)


def _mapped(fd):
    """Whether a library is loaded under the name ``/proc/self/fd/<fd>`` (``RTLD_NOLOAD``)."""
    try:
        handle = _ctypes.dlopen(f"/proc/self/fd/{fd}", os.RTLD_NOLOAD | os.RTLD_LAZY)
    except OSError:
        return False
    _ctypes.dlclose(handle)
    return True


class _Descriptors:
    """Log every descriptor ``load`` opens and closes, and inject one ``KeyboardInterrupt``.

    ``os.open`` and ``_memfd_create`` are wrapped to log each descriptor they return, and
    ``os.close`` to log each one it really closes, so the log is exact at any number.
    ``where`` is ``None`` (never), ``("line", k)`` -- at the k-th line any ``native_wire``
    frame runs outside a ``with`` line --, or ``("after-close", k)`` -- after the k-th
    close syscall.
    """

    def __init__(self, patch, where=None, traced=(native_wire,)):
        self.events, self.memfds, self.fired, self.at = [], [], False, None
        self.handles, self.unloaded = {}, set()  # memfd -> handle (None: mapped, handle lost)
        kind, index = where or (None, 0)
        real_open, real_close, real_memfd = os.open, os.close, native_wire._memfd_create
        counts = {"line": 0, "after-close": 0}

        def due(event, at):
            counts[event] += 1
            if not self.fired and kind == event and counts[event] == index:
                self.fired, self.at = True, at
                raise KeyboardInterrupt

        def opened(fd):
            self.events.append(("open", fd))
            return fd

        def memfd(*args):
            fd = opened(real_memfd(*args))
            self.memfds.append(fd)
            return fd

        def closing(fd):
            real_close(fd)
            self.events.append(("close", fd))
            due("after-close", ("close", fd))

        def line(frame, event, arg):
            if event == "line" and not (frame.f_globals is vars(native_wire) and frame.f_lineno in _WITH_LINES):
                due("line", (frame.f_code.co_name, frame.f_lineno))
            return line

        scopes = [vars(module) for module in traced]

        inner_dlopen, inner_dlclose = native_wire.ctypes.CDLL, native_wire._dlclose

        def dlopen(path, *args, **kwargs):
            fd = int(path.removeprefix("/proc/self/fd/"))
            self.handles[fd] = None  # from here a library may be mapped from fd
            try:
                lib = inner_dlopen(path, *args, **kwargs)
            except OSError:
                del self.handles[fd]  # dlopen failed in C: nothing mapped
                raise
            self.handles[fd] = lib._handle
            return lib

        def dlclose(handle):
            inner_dlclose(handle)
            self.unloaded.add(handle)

        patch.setattr(native_wire.ctypes, "CDLL", dlopen)
        patch.setattr(native_wire, "_dlclose", dlclose)
        patch.setattr(native_wire.os, "open", lambda *args, **kwargs: opened(real_open(*args, **kwargs)))
        patch.setattr(native_wire, "_memfd_create", memfd)
        patch.setattr(native_wire.os, "close", closing)
        self.tracer = (lambda frame, event, arg: line if any(frame.f_globals is scope for scope in scopes)
                       else None) if kind == "line" else None

    def load(self, path, pin):
        previous = sys.gettrace()
        sys.settrace(self.tracer)
        try:
            return native_wire.load(path, pin)
        finally:
            sys.settrace(previous)

    def faults(self, kept, strict=True):
        """Every broken ownership rule after a load, empty when there is none.

        Replaying the log: no descriptor is opened while open or closed while closed; the
        memfds the load kept are really open; every memfd a library may still be mapped
        from -- by the logged dlopen and dlclose, and by ``RTLD_NOLOAD`` -- is one of them;
        and, when ``strict``, nothing else is left open.
        """
        faults, live = [], set()
        for event, fd in self.events:
            if (event == "open") == (fd in live):
                faults.append(f"{event} {fd} twice")
            (live.add if event == "open" else live.discard)(fd)
        held = _kept_since(kept)
        if strict and sorted(live) != sorted(held):
            faults.append(f"left open {sorted(live)}, kept {held}")
        for fd in held:
            try:
                os.fstat(fd)
            except OSError:
                faults.append(f"kept {fd} is closed")
        faults += [f"memfd {fd} may be mapped but is not kept" for fd in self.memfds
                   if fd not in held and (self.mapped(fd) or _mapped(fd))]
        return faults

    def mapped(self, fd):
        """Whether a library may still be mapped from ``fd``: dlopen ran on it and no dlclose returned."""
        return fd in self.handles and (self.handles[fd] is None or self.handles[fd] not in self.unloaded)


def _libm_bytes():
    """A real shared object with no ``twr_`` symbol: this process's own libm, found by ``dladdr``.

    A copy loads as a new object (a new inode) and has no state of its own, so it can be
    loaded and unloaded freely.
    """

    class Info(ctypes.Structure):
        _fields_ = [("fname", ctypes.c_char_p), ("fbase", ctypes.c_void_p),
                    ("sname", ctypes.c_char_p), ("saddr", ctypes.c_void_p)]

    process = ctypes.CDLL(None)
    info = Info()
    assert process.dladdr(ctypes.cast(process.cos, ctypes.c_void_p), ctypes.byref(info))
    with open(info.fname, "rb") as handle:
        return handle.read()


@pytest.fixture
def libm(tmp_path):
    """A pinned copy of libm, which ``load`` maps for real and refuses for its missing ABI."""
    path = tmp_path / "libm-copy.so"
    path.write_bytes(_libm_bytes())
    return str(path), _pin_of(path)


def _sweep(monkeypatch, path, pin, kind, traced=(native_wire,), strict=True):
    """Inject one interrupt at every point of ``kind`` until a load runs to its own end.

    Returns the number of points and every broken ownership rule, by injection point.
    """
    points, faults = 0, []
    for index in range(1, 4096):
        kept = len(native_wire._sealed_fds())
        with monkeypatch.context() as patch:
            descriptors = _Descriptors(patch, (kind, index), traced)
            try:
                descriptors.load(path, pin)
            except KeyboardInterrupt:
                assert descriptors.fired
                points += 1
            except native_wire.WireEngineError:
                assert not descriptors.fired
        faults += [(descriptors.at, fault) for fault in descriptors.faults(kept, strict)]
        if not descriptors.fired:
            return points, faults
    pytest.fail("no load ran to its end")


@pytest.mark.parametrize("kind", ["line", "after-close"])
def test_an_interrupt_anywhere_leaks_and_double_closes_nothing(fresh, tmp_path, monkeypatch, kind):
    """A load that succeeds: every line ``native_wire`` runs, or after every close."""
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"pinned bytes")
    monkeypatch.setattr(native_wire.ctypes, "CDLL",
                        lambda path: _library())
    points, faults = _sweep(monkeypatch, str(lib), _pin_of(lib), kind)
    assert faults == []
    if kind == "after-close":  # "/", each of the path's directories and the leaf
        assert points == len(str(lib).split("/"))
    else:
        assert points > 4 * len(str(lib).split("/"))


def test_an_interrupt_inside_exitstack_never_leaves_a_loaded_library_unkept(fresh, tmp_path, monkeypatch):
    """A load that succeeds, with ``contextlib``'s own lines traced, ``ExitStack.__exit__`` included."""
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"pinned bytes")
    monkeypatch.setattr(native_wire.ctypes, "CDLL",
                        lambda path: _library())
    points, faults = _sweep(monkeypatch, str(lib), _pin_of(lib), "line", traced=(native_wire, contextlib),
                            strict=False)
    assert faults == []
    assert points > 0


def test_an_interrupt_anywhere_in_a_real_failed_load_never_closes_a_mapped_memfd(fresh, libm, monkeypatch):
    """A real dlopen and dlclose of a library that fails validation, interrupted at every line."""
    monkeypatch.setattr(native_wire, "_dlclose", _ctypes.dlclose)
    points, faults = _sweep(monkeypatch, *libm, "line")
    assert faults == []
    assert points > 0


def test_an_interrupt_inside_exitstack_never_leaves_a_mapped_memfd_unkept(fresh, libm, monkeypatch):
    """The same sweep with ``contextlib``'s own lines traced too, ``ExitStack.__exit__`` included.

    An interrupt inside a cleanup can leave a directory descriptor open, which no Python
    construct prevents; it must never close, or fail to keep, a memfd a library is mapped from.
    """
    monkeypatch.setattr(native_wire, "_dlclose", _ctypes.dlclose)
    points, faults = _sweep(monkeypatch, *libm, "line", traced=(native_wire, contextlib), strict=False)
    assert faults == []
    assert points > 0


def _load_once(monkeypatch, path, pin, raises, match=None):
    """One logged load that must raise ``raises``; its log, and the kept memfds length before it."""
    kept = len(native_wire._sealed_fds())
    with monkeypatch.context() as patch:
        descriptors = _Descriptors(patch)
        with pytest.raises(raises, match=match):
            descriptors.load(path, pin)
    assert descriptors.faults(kept) == []
    return descriptors, kept


def test_a_real_library_that_fails_validation_is_unloaded_then_its_memfd_closed(fresh, libm, monkeypatch):
    monkeypatch.setattr(native_wire, "_dlclose", _ctypes.dlclose)
    descriptors, kept = _load_once(monkeypatch, *libm, native_wire.WireEngineError, "lacks a tessera-wire-rs symbol")
    [memfd] = descriptors.memfds
    assert not _mapped(memfd)
    assert _kept_since(kept) == []
    with pytest.raises(OSError) as closed:
        os.fstat(memfd)
    assert closed.value.errno == errno.EBADF
    if _REAL is not None:  # the next memfd may reuse the number; the load must map its own bytes
        lib = native_wire.load(*_REAL)
        assert lib.twr_abi_version() == native_wire.ABI_VERSION


def test_bytes_dlopen_refuses_close_their_memfd_and_keep_nothing(fresh, tmp_path, monkeypatch):
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"\x7fELF not really a library")
    descriptors, kept = _load_once(monkeypatch, str(lib), _pin_of(lib), native_wire.WireEngineError,
                                   "verified bytes do not load")
    [memfd] = descriptors.memfds
    assert _kept_since(kept) == []
    with pytest.raises(OSError) as closed:
        os.fstat(memfd)
    assert closed.value.errno == errno.EBADF


def test_an_interrupt_inside_dlopen_keeps_the_mapped_memfd(fresh, libm, monkeypatch):
    """The library is mapped but ``CDLL`` never returns: the memfd must stay open and kept."""
    real = ctypes.CDLL

    def interrupted(path):
        real(path)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(native_wire.ctypes, "CDLL", interrupted)
        descriptors, kept = _load_once(patch, *libm, KeyboardInterrupt)
    [memfd] = descriptors.memfds
    assert _mapped(memfd)
    assert _kept_since(kept) == [memfd]
    monkeypatch.setattr(native_wire, "_dlclose", _ctypes.dlclose)
    again, _ = _load_once(monkeypatch, *libm, native_wire.WireEngineError, "lacks a tessera-wire-rs symbol")
    assert again.memfds != [memfd]
    assert _mapped(memfd)


@pytest.mark.parametrize("unloaded", [False, True], ids=["before-dlclose", "after-dlclose"])
def test_an_interrupted_unload_keeps_the_memfd(fresh, libm, monkeypatch, unloaded):
    """A ``dlclose`` that does not return: the memfd stays open and kept, mapped or not."""

    def interrupted(handle):
        if unloaded:
            _ctypes.dlclose(handle)
        raise KeyboardInterrupt

    monkeypatch.setattr(native_wire, "_dlclose", interrupted)
    descriptors, kept = _load_once(monkeypatch, *libm, KeyboardInterrupt)
    [memfd] = descriptors.memfds
    assert _kept_since(kept) == [memfd]
    os.fstat(memfd)
    assert _mapped(memfd) is not unloaded


@pytest.mark.parametrize("call", ["fstat", "read"])
def test_a_read_fault_is_a_wire_engine_error_and_closes_the_file(fresh, tmp_path, monkeypatch, call):
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"pinned bytes")
    pin = _pin_of(lib)

    def fault(*args):
        raise OSError(errno.EIO, "injected fault")

    with monkeypatch.context() as patch:
        descriptors = _Descriptors(patch)
        patch.setattr(native_wire.os, call, fault)
        with pytest.raises(native_wire.WireEngineError, match="cannot read: .*injected fault"):
            native_wire.load(str(lib), pin)
    assert descriptors.events and descriptors.faults(len(native_wire._sealed_fds())) == []


def test_an_embedded_nul_is_refused_by_name(tmp_path):
    """Every parent exists, so only the NUL in the leaf can refuse this path."""
    with pytest.raises(native_wire.WireEngineError, match="not a normalized absolute path"):
        native_wire.load(f"{tmp_path}/lib\x00.so", _PIN)


def _stub(**symbols):
    """A stand-in for the loaded library: ``ctypes`` sets attributes on each symbol."""
    stub = types.SimpleNamespace(**{name: lambda *args, value=value: value for name, value in symbols.items()})
    stub._handle = id(stub)
    return stub


def _library(**symbols):
    """A stub with every symbol the bridge binds (``_SIGNATURES``), each returning OK,
    at the bridge's ABI; ``symbols`` overrides or, with ``None``, removes one."""
    every = {"twr_abi_version": native_wire.ABI_VERSION, **dict.fromkeys(native_wire._SIGNATURES, 0), **symbols}
    return _stub(**{name: value for name, value in every.items() if value is not None})


def test_dlopen_maps_a_sealed_copy_of_the_verified_bytes(fresh, tmp_path, monkeypatch):
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"pinned bytes")
    seen = []

    def cdll(path):
        fd = int(path.removeprefix("/proc/self/fd/"))
        assert path == f"/proc/self/fd/{fd}"
        seen.append((fcntl.fcntl(fd, _F_GET_SEALS), os.pread(fd, 64, 0)))
        return _library()

    monkeypatch.setattr(native_wire.ctypes, "CDLL", cdll)
    native_wire.load(str(lib), _pin_of(lib))
    assert seen == [(0x1 | 0x2 | 0x4 | 0x8, b"pinned bytes")]  # SEAL, SHRINK, GROW, WRITE
    assert os.fstat(native_wire._sealed_fds()[-1]).st_size == len(b"pinned bytes")


@pytest.mark.parametrize(
    "symbols, message",
    [(dict(twr_abi_version=1), f"speaks ABI 1, not {native_wire.ABI_VERSION}")]
    + [({name: None}, "lacks a tessera-wire-rs symbol") for name in ("twr_abi_version", *native_wire._SIGNATURES)],
)
def test_a_library_that_fails_validation_is_unloaded_and_its_memfd_closed(fresh, tmp_path, monkeypatch,
                                                                         symbols, message):
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"pinned bytes")
    events, kept = [], native_wire._sealed_fds()
    stub = _library(**symbols)

    def cdll(path):
        events.append(("dlopen", int(path.removeprefix("/proc/self/fd/"))))
        return stub

    real_close = os.close

    def closing(fd):
        events.append(("close", fd))
        real_close(fd)

    monkeypatch.setattr(native_wire.ctypes, "CDLL", cdll)
    monkeypatch.setattr(native_wire, "_dlclose", lambda handle: events.append(("dlclose", handle)), raising=False)
    with monkeypatch.context() as patch:
        patch.setattr(native_wire.os, "close", closing)
        with pytest.raises(native_wire.WireEngineError, match=message):
            native_wire.load(str(lib), _pin_of(lib))
    memfd = next(fd for event, fd in events if event == "dlopen")
    assert events[-2:] == [("dlclose", stub._handle), ("close", memfd)]
    assert native_wire._sealed_fds() == kept
    with pytest.raises(OSError) as closed:
        os.fstat(memfd)
    assert closed.value.errno == errno.EBADF


def test_wrong_abi_and_missing_symbols_are_refused(fresh, tmp_path, monkeypatch):
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"pinned bytes")
    stubs = iter([
        _library(twr_abi_version=1),
        _library(twr_unpack_body=None),
        _library(twr_abi_version=None),
        _library(),
    ])
    monkeypatch.setattr(native_wire.ctypes, "CDLL", lambda path: next(stubs))
    with pytest.raises(native_wire.WireEngineError, match=f"speaks ABI 1, not {native_wire.ABI_VERSION}"):
        native_wire.load(str(lib), _pin_of(lib))
    for _ in range(2):
        with pytest.raises(native_wire.WireEngineError, match="lacks a tessera-wire-rs symbol"):
            native_wire.load(str(lib), _pin_of(lib))
    assert native_wire.load(str(lib), _pin_of(lib)).twr_scale_classes() == 0


@pytest.mark.parametrize("status", [1, 2, 3, -1, 99])
def test_an_engine_defect_status_raises(fresh, tmp_path, monkeypatch, status):
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"pinned bytes")
    stub = _library(twr_scale_classes=status)
    monkeypatch.setattr(native_wire.ctypes, "CDLL", lambda path: stub)
    fresh("rust", str(lib), _pin_of(lib))
    assert native_wire.engine() is stub
    with pytest.raises(native_wire.WireEngineError, match=f"returned status {status}: an engine defect"):
        scale_codec.legal_set_digest(0)


def test_a_declined_census_runs_the_reference(fresh, tmp_path, monkeypatch):
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"pinned bytes")
    stub = _library(twr_scale_classes=4)
    monkeypatch.setattr(native_wire.ctypes, "CDLL", lambda path: stub)
    fresh("rust", str(lib), _pin_of(lib))
    assert native_wire.engine() is stub
    assert native_wire.scale_classes(0) is None


def test_the_first_load_runs_under_the_lock(fresh, tmp_path, monkeypatch):
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"pinned bytes")
    held = []

    def cdll(path):
        held.append(native_wire._LOCK.locked())
        return _library()

    monkeypatch.setattr(native_wire.ctypes, "CDLL", cdll)
    fresh("rust", str(lib), _pin_of(lib))
    assert native_wire.engine() is native_wire.engine()
    assert held == [True]


@pytest.mark.parametrize("mode", [None, "auto", "rust"])
def test_the_pinned_library_of_this_machine_loads(fresh, tmp_path, monkeypatch, mode):
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"pinned bytes")
    stub = _library()
    monkeypatch.setattr(native_wire.ctypes, "CDLL", lambda path: stub)
    fresh(mode, str(lib), _pin_of(lib))
    assert native_wire.engine() is stub


def test_a_pinned_library_that_is_absent_is_python_or_a_raise(fresh, tmp_path):
    fresh(None, str(tmp_path / "absent.so"), "0" * 64)
    assert native_wire.engine() is None
    native_wire._SEEN = None
    fresh("rust", str(tmp_path / "absent.so"), "0" * 64)
    with pytest.raises(native_wire.WireEngineError, match="no pinned library is present"):
        native_wire.engine()


def test_python_mode_never_loads_the_pinned_library(fresh, tmp_path, monkeypatch):
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"pinned bytes")
    monkeypatch.setattr(native_wire.ctypes, "CDLL", lambda path: pytest.fail("python mode loaded a library"))
    fresh("python", str(lib), _pin_of(lib))
    assert native_wire.engine() is None


def test_a_pinned_library_with_the_wrong_bytes_is_refused(fresh, tmp_path):
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"other bytes")
    fresh(None, str(lib), "0" * 64)
    with pytest.raises(native_wire.WireEngineError, match="not the pinned"):
        native_wire.engine()


def test_no_variable_can_select_a_library_outside_the_pin(fresh, tmp_path, monkeypatch):
    """Only this machine's pinned build loads, so nothing outside the contract can be
    mapped under its memfd name: the old path and digest variables select nothing."""
    other = tmp_path / "other.so"
    other.write_bytes(b"an override build")
    monkeypatch.setenv("TESSERA_WIRE_RS_LIB", str(other))
    monkeypatch.setenv("TESSERA_WIRE_RS_SHA256", _pin_of(other))
    monkeypatch.setattr(native_wire.ctypes, "CDLL", lambda path: pytest.fail("loaded a non-pinned build"))
    fresh("auto")
    assert native_wire.engine() is None
    native_wire._SEEN = None
    fresh("rust")
    with pytest.raises(native_wire.WireEngineError, match="no pinned library is present"):
        native_wire.engine()


def test_a_decided_engine_is_returned_without_the_lock_or_the_path(fresh, tmp_path, monkeypatch):
    """Once decided, ``engine()`` neither takes the lock nor touches the pinned path."""
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"pinned bytes")
    stub = _library()
    monkeypatch.setattr(native_wire.ctypes, "CDLL", lambda path: stub)
    fresh(None, str(lib), _pin_of(lib))
    assert native_wire.engine() is stub
    monkeypatch.setattr(native_wire.os.path, "lexists", lambda path: pytest.fail("the path was statted again"))
    monkeypatch.setattr(native_wire, "_LOCK", object())  # any ``with _LOCK`` now raises at once
    assert native_wire.engine() is stub


def test_the_published_glob_matches_the_mapping_a_load_makes(fresh, libm, monkeypatch):
    """The contract's ``native_libraries`` glob is ``memfd:<MEMFD_NAME>*``, matched against
    ``/proc/self/maps``; a real memfd load must produce a mapping it matches, while the
    library is still mapped (``tests/test_serving_native_extensions.py`` holds the glob)."""
    real_cdll, seen = native_wire.ctypes.CDLL, []
    # Unload the copy for real: left mapped under a closed descriptor's name, it answers the
    # next load whose memfd gets that number.
    monkeypatch.setattr(native_wire, "_dlclose", _ctypes.dlclose)

    def cdll(path):
        lib = real_cdll(path)
        maps = Path("/proc/self/maps").read_text().splitlines()
        seen.extend(line.split(None, 5)[-1] for line in maps if len(line.split(None, 5)) == 6)
        return lib

    monkeypatch.setattr(native_wire.ctypes, "CDLL", cdll)
    with pytest.raises(native_wire.WireEngineError, match="lacks a tessera-wire-rs symbol"):
        native_wire.load(*libm)
    glob = f"memfd:{native_wire.MEMFD_NAME}*"

    def kept(mapping: str) -> "str | None":
        """The basename a residency reader keeps: it strips " (deleted)" and keeps only an
        absolute path that names a shared object (".so"), as PrismaQuant's serve fingerprint does."""
        path = mapping.strip().removesuffix(" (deleted)")
        return path.rsplit("/", 1)[-1] if path.startswith("/") and ".so" in path else None

    assert any(fnmatch.fnmatch(name, glob) for name in map(kept, seen) if name), seen[-5:]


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
    assert native_wire.scale_classes(clip) == (reference if enabled else None)
    assert scale_codec.legal_set_digest(clip) == hashlib.sha256(reference).hexdigest()
    census = {}
    for ordinal in reference:
        key = scale_codec._CLASSES[ordinal].value
        census[key] = census.get(key, 0) + 1
    served_census = scale_codec.classification_census(clip)
    assert list(served_census.items()) == list(census.items())
    assert served == calls(twr_scale_classes=3)


def test_scale_census_out_of_domain_falls_back_to_the_reference(enabled, served):
    for clip in (1 << 31, -(1 << 31) - 1, True, 0.5, 10**4300, float("nan"), float("inf"), -0.0):
        assert native_wire.scale_classes(clip) is None
    for clip in (0.5, float("nan"), float("-inf"), -0.0):
        with pytest.raises(TypeError, match="clip exponent must be an exact integer"):
            scale_codec.classification_census(clip)
    assert scale_codec.legal_set_digest(True) == scale_codec.legal_set_digest(1)
    assert served == calls(twr_scale_classes=1)
