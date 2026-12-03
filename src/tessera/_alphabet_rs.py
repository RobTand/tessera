"""The opt-in Rust engine behind :mod:`tessera.alphabet`.

Nothing in the package imports this module.  The dependency points down:
this module imports ``alphabet`` and installs an :class:`Engine` through
``alphabet.set_alphabet_engine``.  So no module that ``tessera.serving``
reaches can map the library into a serving process, which is what
``tests/test_serving_native_extensions.py`` checks.  A producer, a benchmark
or a test opts in::

    from tessera import _alphabet_rs
    _alphabet_rs.enable()               # TESSERA_ALPHABET_RS + TESSERA_ALPHABET_RS_SHA256
    with _alphabet_rs.use_alphabet_rs():
        ...                             # engine for this thread or task, then the previous one

**The load fails closed.**  The path and its SHA-256 pin are a pair: both are
required, and both are validated before any file is opened.  The path must be
absolute, with no ``.``, ``..``, empty or leading ``//`` component.  The walk
opens every directory with ``O_DIRECTORY | O_NOFOLLOW`` and the leaf with
``O_NOFOLLOW | O_NONBLOCK``, so a symlink anywhere on the path, or a FIFO at
the leaf, is refused.  The leaf must be a regular file.  It is read and hashed
once from that descriptor.  ``dlopen`` reads a private copy of exactly those
bytes in a ``0o700`` directory, which is removed after the load.  A library
whose ABI version differs, or an interpreter whose ``sum()`` is not the
compensated one the engine reproduces (CPython < 3.12), is refused.

An :class:`Engine` method returns ``None`` for any input the engine cannot
reproduce bit for bit: a sequence that is not a list or tuple of exact
``float``, a non-finite value, or an intermediate where CPython raises.  The
Python reference in ``alphabet`` then runs and raises or returns exactly as it
always did.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import shutil
import stat
import tempfile
import threading
from array import array
from contextlib import contextmanager

from . import alphabet

PATH_ENV, PIN_ENV = "TESSERA_ALPHABET_RS", "TESSERA_ALPHABET_RS_SHA256"
ABI_VERSION = 1
_PIN = re.compile(r"[0-9a-f]{64}")
_OK, _REFUSED = 0, 1
_SIZE, _PTR, _F64, _I32 = ctypes.c_size_t, ctypes.c_void_p, ctypes.c_double, ctypes.c_int32
#: The largest value each integer ABI type carries.  A larger Python int would wrap at the boundary.
_SIZE_MAX, _U32_MAX = (1 << (8 * ctypes.sizeof(ctypes.c_size_t))) - 1, (1 << 32) - 1
_SIGNATURES = {
    "tas_gaussian_source": (_SIZE, _F64, _PTR),
    "tas_group_scaled_source": (_F64, _SIZE, _SIZE, _PTR, _PTR),
    "tas_lloyd_levels": (_PTR, _SIZE, _SIZE, _SIZE, _PTR),
    "tas_scalar_blocks": (_PTR, _PTR, _SIZE, _PTR, _SIZE, _SIZE, _SIZE, ctypes.c_uint32, _PTR),
    "tas_kd_blocks": (_PTR, _PTR, _SIZE, _SIZE, _SIZE, _SIZE, ctypes.c_uint32, _PTR),
    "tas_grid_digest": (_PTR, _SIZE, _PTR, _SIZE, _I32, _PTR, _SIZE, _PTR, _SIZE, _PTR),
}
_LOCK = threading.Lock()
_LOADED: "dict[str, Engine]" = {}


class AlphabetEngineError(RuntimeError):
    """The named engine cannot be loaded; the message names the field."""


def _request(path, pin) -> "tuple[list[str], str]":
    """The validated path components and pin; nothing is opened yet."""
    path = os.environ.get(PATH_ENV, "") if path is None else path
    pin = os.environ.get(PIN_ENV, "") if pin is None else pin
    if not path.strip():
        raise AlphabetEngineError(
            f"{PATH_ENV} names no library" + (f" although {PIN_ENV} is set" if pin else ""))
    if not pin.strip():
        raise AlphabetEngineError(f"{PIN_ENV} is required with {PATH_ENV}: a library is loaded only by digest")
    if not _PIN.fullmatch(pin):
        raise AlphabetEngineError(f"{PIN_ENV} must be 64 lowercase hex digits, got {pin!r}")
    if path != path.strip() or not path.startswith("/") or path.startswith("//"):
        raise AlphabetEngineError(f"{PATH_ENV} must be an absolute path without leading '//' or whitespace: {path!r}")
    parts = path.split("/")[1:]
    if any(part in ("", ".", "..") for part in parts):
        raise AlphabetEngineError(f"{PATH_ENV} has an empty, '.' or '..' component: {path!r}")
    return parts, pin


def _read(parts: "list[str]", path: str) -> bytes:
    """The leaf's bytes, reached without following any symlink."""
    fds: "list[int]" = []
    try:
        fds.append(os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC))
        for part in parts[:-1]:
            fds.append(os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fds[-1]))
        fds.append(os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=fds[-1]))
        if not stat.S_ISREG(os.fstat(fds[-1]).st_mode):
            raise AlphabetEngineError(f"{PATH_ENV}={path!r} is not a regular file")
        chunks = []
        while chunk := os.read(fds[-1], 1 << 20):
            chunks.append(chunk)
        return b"".join(chunks)
    except OSError as error:
        raise AlphabetEngineError(f"{PATH_ENV}={path!r} cannot be opened without following a link: {error}") from None
    finally:
        for fd in reversed(fds):
            os.close(fd)


def _dlopen(data: bytes, digest: str) -> ctypes.CDLL:
    """Load a private copy of ``data``; the copy and its directory are gone on return."""
    directory = tempfile.mkdtemp(prefix=f"tessera-alphabet-rs-{digest[:16]}-")
    try:
        target = os.path.join(directory, "libtessera_alphabet_rs.so")
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o500)
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
        finally:
            os.close(fd)
        return ctypes.CDLL(target)
    finally:
        shutil.rmtree(directory)


def _check(lib: ctypes.CDLL, path: str) -> ctypes.CDLL:
    lib.tas_abi_version.restype = ctypes.c_uint32
    if lib.tas_abi_version() != ABI_VERSION:
        raise AlphabetEngineError(f"{path} speaks ABI {lib.tas_abi_version()}, not {ABI_VERSION}")
    if sum([1.0, 1e100, 1.0, -1e100]) != 2.0:
        raise AlphabetEngineError(
            "this interpreter's sum() is not compensated (CPython < 3.12), "
            "so the engine cannot reproduce the reference bit for bit")
    if array("I").itemsize != 4:
        raise AlphabetEngineError("array('I') is not 32-bit here; the engine reads codes as uint32")
    for name, argtypes in _SIGNATURES.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = argtypes, ctypes.c_int32
    return lib


def load(path: "str | None" = None, sha256: "str | None" = None) -> "Engine":
    """The engine at ``path`` (default ``$TESSERA_ALPHABET_RS``) whose bytes hash to ``sha256``.

    ``sha256`` defaults to ``$TESSERA_ALPHABET_RS_SHA256``.  Nothing is installed.
    """
    parts, pin = _request(path, sha256)
    shown = "/" + "/".join(parts)
    with _LOCK:
        data = _read(parts, shown)
        digest = hashlib.sha256(data).hexdigest()
        if digest != pin:
            raise AlphabetEngineError(f"{shown} hashes to {digest}, not the pinned {PIN_ENV}={pin}")
        if digest not in _LOADED:
            try:
                lib = _dlopen(data, digest)
            except OSError as error:
                raise AlphabetEngineError(f"{shown} (sha256 {digest}) does not load: {error}") from None
            _LOADED[digest] = Engine(_check(lib, shown), digest)
        return _LOADED[digest]


def enable(path: "str | None" = None, sha256: "str | None" = None) -> "Engine":
    """:func:`load`, then install the engine in ``alphabet``."""
    engine = load(path, sha256)
    alphabet.set_alphabet_engine(engine)
    return engine


@contextmanager
def use_alphabet_rs(path: "str | None" = None, sha256: "str | None" = None):
    """The engine for the ``with`` body, in this thread or task only (``alphabet.use_alphabet_engine``)."""
    with alphabet.use_alphabet_engine(load(path, sha256)) as engine:
        yield engine


def _floats(seq) -> "array | None":
    if not _sequence(seq) or any(type(x) is not float for x in seq):
        return None
    return array("d", seq)


def _codes(seq) -> "array | None":
    try:
        return array("I", seq)
    except (TypeError, ValueError, OverflowError):
        return None


def _sequence(seq) -> bool:
    return type(seq) is tuple or type(seq) is list


def _ptr(buffer: array) -> int:
    return buffer.buffer_info()[0]


def _blocks(flat: array, width: int) -> "tuple[tuple[int, ...], ...]":
    return tuple(tuple(flat[i : i + width]) for i in range(0, len(flat), width))


def _sizes(*ints) -> bool:
    """Every argument is an exact ``int`` that a ``size_t`` carries without wrapping."""
    return all(type(n) is int and 0 <= n <= _SIZE_MAX for n in ints)


def _depth(depth) -> bool:
    """``depth`` is an exact ``int`` that the ABI's ``uint32_t`` carries without wrapping."""
    return type(depth) is int and 0 <= depth <= _U32_MAX


class Engine:
    """The loaded library, behind the call shapes ``alphabet`` dispatches to."""

    def __init__(self, lib: ctypes.CDLL, sha256: str):
        self.lib, self.sha256 = lib, sha256

    def _call(self, name: str, *args) -> bool:
        status = getattr(self.lib, name)(*args)
        if status not in (_OK, _REFUSED):
            raise RuntimeError(f"tessera-alphabet-rs {name} returned {status}: an engine panic is a defect")
        return status == _OK

    def gaussian_source(self, count, sigma) -> "tuple[float, ...] | None":
        """``GAUSSIAN_SOURCE(count, sigma)``."""
        if not _sizes(count) or type(sigma) is not float:
            return None
        out = array("d", bytes(8 * count))
        return tuple(out) if self._call("tas_gaussian_source", count, sigma, _ptr(out)) else None

    def group_scaled_source(self, peak, group, count) -> "tuple[float, ...] | None":
        """``GROUP_SCALED_SOURCE(peak, group, count)``."""
        if not _sizes(group, count) or type(peak) is not float:
            return None
        out, length = array("d", bytes(8 * count)), ctypes.c_size_t()
        if not self._call("tas_group_scaled_source", peak, group, count, _ptr(out), ctypes.addressof(length)):
            return None
        return tuple(out[: length.value])

    def lloyd_levels(self, source, size, iterations) -> "list[float] | None":
        """``_lloyd_levels(source, size, iterations)``."""
        buffer = _floats(source) if _sizes(size, iterations) else None
        if buffer is None:
            return None
        out = array("d", bytes(8 * size))
        ok = self._call("tas_lloyd_levels", _ptr(buffer), len(buffer), size, iterations, _ptr(out))
        return out.tolist() if ok else None

    def scalar_blocks(self, values, order, samples, anchors, width, depth):
        """``build_forest``'s blocks for a scalar grid below its cap."""
        if not (_sizes(anchors, width) and _depth(depth)):
            return None
        values, order, samples = _floats(values), _codes(order), _floats(samples)
        if values is None or order is None or samples is None or len(order) != len(values):
            return None
        out = array("I", bytes(4 * len(values)))
        ok = self._call("tas_scalar_blocks", _ptr(values), _ptr(order), len(values), _ptr(samples),
                        len(samples), anchors, width, depth, _ptr(out))
        return _blocks(out, width) if ok else None

    def kd_blocks(self, values, arity, keys, anchors, width, depth):
        """``_build_forest_kd``'s blocks for a k-tuple grid below its cap."""
        if not (_sizes(arity, anchors, width) and _depth(depth)) or arity == 0 or keys is None:
            return None
        try:
            flat = _codes([rank for key in keys for rank in key])
        except TypeError:
            return None
        values = _floats(values)
        if values is None or flat is None or len(flat) != len(values) or len(values) % arity:
            return None
        size = len(values) // arity
        out = array("I", bytes(4 * size))
        ok = self._call("tas_kd_blocks", _ptr(values), _ptr(flat), size, arity, anchors, width, depth, _ptr(out))
        return _blocks(out, width) if ok else None

    def grid_digest(self, prefix: bytes, values, native, keys) -> "str | None":
        """``grid_digest``'s hex after its text ``prefix``, packing exactly as ``struct`` does."""
        if not all(_sequence(seq) for seq in (values, native or (), keys or ())):
            return None
        try:
            doubles = array("d", values)
            natives = None if native is None else array("I", native)
            ranks = array("I", [rank for key in keys or () for rank in key])
        except (TypeError, ValueError, OverflowError):
            return None
        out = ctypes.create_string_buffer(64)
        ok = self._call("tas_grid_digest", prefix, len(prefix), _ptr(doubles), len(doubles), natives is not None,
                        _ptr(natives) if natives is not None else None, len(natives or ()), _ptr(ranks),
                        len(ranks), out)
        return out.raw.decode() if ok else None
