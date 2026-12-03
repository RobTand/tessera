"""The Rust engine of ``rust/crates/tessera-wire-rs``, opt-in by :func:`enable`.

Nothing loads it by import.  A caller that wants it calls :func:`enable`, which
reads the configuration, loads and verifies the library, and registers the
engine with :mod:`tessera.scale_codec` (``register_census_engine``).  The
registration is a hook, not an import, because ``tessera.serving`` reaches
``scale_codec``, and nothing it reaches may load a library its runtime
contract does not declare (``tests/test_serving_native_extensions.py``).

Three variables configure it, and they are read on every call:

* ``TESSERA_WIRE_ENGINE`` -- ``auto`` (the default when unset), ``python`` or
  ``rust``.  ``rust`` requires a library; ``python`` never loads one.
* ``TESSERA_WIRE_RS_LIB`` -- the absolute path of the cdylib.
* ``TESSERA_WIRE_RS_SHA256`` -- the lowercase hex SHA-256 of that file.

The configuration is checked before any input is looked at, and any fault in
it raises :class:`WireEngineError`: an unknown mode, a library without a pin, a
pin without a library, a malformed pin, a path that is not a normalized
absolute path, a symlink at any component, a non-regular file, a digest
mismatch, a file ``dlopen`` refuses, a wrong ABI, a missing symbol, or a
configuration that differs from the one the first call saw.  The path is
walked one component at a time with ``O_NOFOLLOW``; the file is read once
through that descriptor and hashed, and ``dlopen`` maps a copy of the verified
bytes from a ``memfd`` sealed against every write, grow, shrink and further
seal, so nothing can change the bytes between the check and the load.  The
first load is serialized by a lock.

With no library configured every function returns ``None`` and the caller runs
its Python reference, which is also the differential oracle
(``tests/test_wire_rs_parity.py``).  With one, a function still returns
``None`` for an input outside the domain the engine reproduces exactly; the
reference then runs and raises with its own message.  Any engine status but
OK -- a bad argument, a caught panic -- raises :class:`WireEngineError`.  That
error is deliberately not a ``TesseraError``, so no loader that catches domain
refusals can absorb it.

Only paths that beat the best CPython across ``ctypes`` live here; today that
is the S6b word census
(``docs/measurements/2026-12-03-tessera-wire-rs-benchmark.md``).
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import hmac
import os
import re
import stat
import threading

from . import scale_codec

ABI_VERSION = 2
_OK = 0
_ENV = ("TESSERA_WIRE_ENGINE", "TESSERA_WIRE_RS_LIB", "TESSERA_WIRE_RS_SHA256")
_MODES = frozenset({"auto", "python", "rust"})
_PIN = re.compile(r"[0-9a-f]{64}")
_INT32 = range(-(1 << 31), 1 << 31)
_SIGNATURES = {
    "twr_scale_classes": (ctypes.c_int32, ctypes.c_void_p, ctypes.c_size_t),
}
#: Words in the S6b census: 256 base bytes times 256 refinement bytes.
SCALE_WORDS = 1 << 16

#: The configuration the first call in this process saw.
_SEEN: "tuple | None" = None
_LOADED: "dict[tuple[str, str], ctypes.CDLL]" = {}
_LOCK = threading.Lock()
#: Sealed memfds holding every library loaded so far; append-only, never closed.
_SEALED: "list[int]" = []
# linux/memfd.h and linux/fcntl.h: CPython builds can lack os.memfd_create and every seal name.
_MFD_FLAGS = 0x1 | 0x2  # MFD_CLOEXEC | MFD_ALLOW_SEALING
_F_ADD_SEALS = 1033
_SEALS = 0x1 | 0x2 | 0x4 | 0x8  # F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE

if hasattr(os, "memfd_create"):
    _memfd_create = os.memfd_create
else:
    _libc_memfd_create = ctypes.CDLL(None, use_errno=True).memfd_create
    _libc_memfd_create.argtypes, _libc_memfd_create.restype = (ctypes.c_char_p, ctypes.c_uint), ctypes.c_int

    def _memfd_create(name: str, flags: int) -> int:
        fd = _libc_memfd_create(name.encode(), flags)
        if fd < 0:
            error = ctypes.get_errno()
            raise OSError(error, f"memfd_create: {os.strerror(error)}")
        return fd


class WireEngineError(RuntimeError):
    """The configured engine cannot be trusted to serve this call."""


def _configured() -> "tuple[str, str] | None":
    """``(path, pin)`` of the library to use, ``None`` for Python, or a raise."""
    global _SEEN
    config = tuple(os.environ.get(name) for name in _ENV)
    if _SEEN is None:
        _SEEN = config
    elif config != _SEEN:
        raise WireEngineError(
            f"{'/'.join(_ENV)} changed after the first wire call in this process: "
            f"{_SEEN!r} then {config!r}"
        )
    mode, path, pin = config
    mode = "auto" if mode is None else mode
    if mode not in _MODES:
        raise WireEngineError(f"TESSERA_WIRE_ENGINE={mode!r} is not one of {sorted(_MODES)}")
    if path is None and pin is None:
        if mode == "rust":
            raise WireEngineError("TESSERA_WIRE_ENGINE=rust but TESSERA_WIRE_RS_LIB is unset")
        return None
    if not path:
        raise WireEngineError(f"TESSERA_WIRE_RS_LIB={path!r} names no library, yet TESSERA_WIRE_RS_SHA256={pin!r}")
    if pin is None or not _PIN.fullmatch(pin):
        raise WireEngineError(
            f"TESSERA_WIRE_RS_LIB={path} needs TESSERA_WIRE_RS_SHA256 as 64 lowercase hex digits, "
            f"got {pin!r}"
        )
    return None if mode == "python" else (path, pin)


def _close_all(fds) -> None:
    """Close each descriptor in ``fds`` exactly once, in reverse order, then re-raise the first error.

    A close that raised may or may not have closed its descriptor -- an
    interrupt can land before or after the syscall.  ``fstat`` tells the two
    apart: a descriptor that still answers is closed again, one that answers
    ``EBADF`` is not touched twice.
    """
    first = None
    for fd in reversed(fds):
        try:
            os.close(fd)
        except BaseException as exc:
            first = first or exc
            try:
                os.fstat(fd)
            except OSError:
                continue
            os.close(fd)
    if first is not None:
        raise first


def load(path: str, pin: str) -> ctypes.CDLL:
    """Load the library at ``path`` if its bytes hash to ``pin``, or raise.

    The path is opened one component at a time without following a link.
    Every descriptor is recorded in its owner list in the statement that
    acquires it, and only ``_close_all`` closes it, so an exception at any
    line after an acquisition -- an interrupt included -- leaves nothing open
    and nothing closed twice.
    """
    parts = path.split("/")[1:]  # a leading "//" leaves an empty first part, refused below
    if "\x00" in path or not path.startswith("/") or any(p in ("", ".", "..") for p in parts):
        raise WireEngineError(f"TESSERA_WIRE_RS_LIB={path!r} is not a normalized absolute path")
    # One try, with no try nested in its body: CPython 3.12 places the NOP of a nested
    # "try:" line outside the enclosing try's exception table, so an exception raised at
    # that line boundary would skip the finally below.
    owned: "list[int]" = []
    stage = "cannot open without following links"
    try:
        owned.append(os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC))
        for part in parts[:-1]:
            owned.append(os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                                 dir_fd=owned[-1]))
        owned.append(os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                             dir_fd=owned[-1]))
        stage = "cannot read"
        if not stat.S_ISREG(os.fstat(owned[-1]).st_mode):
            raise WireEngineError(f"TESSERA_WIRE_RS_LIB={path} is not a regular file")
        data = b"".join(iter(lambda: os.read(owned[-1], 1 << 20), b""))
    except OSError as exc:
        raise WireEngineError(f"TESSERA_WIRE_RS_LIB={path}: {stage}: {exc}") from exc
    finally:
        _close_all(owned)
    digest = hashlib.sha256(data).hexdigest()
    if not hmac.compare_digest(digest, pin):
        raise WireEngineError(f"TESSERA_WIRE_RS_LIB={path} hashes to {digest}, not the pinned {pin}")
    # The memfd is recorded in _SEALED as it is created and held for the life of the
    # process: a closed number could be reused, and glibc answers a later dlopen of the
    # same "/proc/self/fd/N" name with this library.  A failed load closes it again.
    mark = len(_SEALED)
    try:
        _SEALED.append(_memfd_create("tessera-wire-rs", _MFD_FLAGS))
        sealed = _SEALED[mark]
        with os.fdopen(sealed, "wb", closefd=False) as handle:
            handle.write(data)
        fcntl.fcntl(sealed, _F_ADD_SEALS, _SEALS)
        lib = ctypes.CDLL(f"/proc/self/fd/{sealed}")
    except BaseException as exc:
        try:
            _close_all(_SEALED[mark:])
        finally:
            del _SEALED[mark:]
        if isinstance(exc, OSError):
            raise WireEngineError(f"TESSERA_WIRE_RS_LIB={path}: the verified bytes do not load: {exc}") from exc
        raise
    try:
        lib.twr_abi_version.restype = ctypes.c_uint32
        version = lib.twr_abi_version()
        for name, argtypes in _SIGNATURES.items():
            function = getattr(lib, name)
            function.argtypes, function.restype = argtypes, ctypes.c_int32
    except AttributeError as exc:
        raise WireEngineError(f"TESSERA_WIRE_RS_LIB={path} lacks a tessera-wire-rs symbol: {exc}") from exc
    if version != ABI_VERSION:
        raise WireEngineError(f"TESSERA_WIRE_RS_LIB={path} speaks ABI {version}, not {ABI_VERSION}")
    return lib


def engine() -> "ctypes.CDLL | None":
    """The verified library the environment selects, ``None`` for Python, or a raise."""
    with _LOCK:
        selected = _configured()
        if selected is None:
            return None
        if selected not in _LOADED:
            _LOADED[selected] = load(*selected)
        return _LOADED[selected]


def enable() -> bool:
    """Register the configured engine with ``scale_codec``; whether one was configured.

    The configuration is read and the library loaded and verified here, so a
    fault raises at the opt-in, not at the first census.
    """
    if engine() is None:
        return False
    scale_codec.register_census_engine(scale_classes)
    return True


def _call(lib, name: str, *args) -> None:
    status = getattr(lib, name)(*args)
    if status != _OK:
        raise WireEngineError(f"tessera-wire-rs {name} returned status {status}: an engine defect")


def scale_classes(clip_exponent) -> "bytes | None":
    """``classify_group`` of all 65,536 words as digest ordinals, in ascending order."""
    lib = engine()
    if lib is None or type(clip_exponent) is not int or clip_exponent not in _INT32:
        return None
    out = ctypes.create_string_buffer(SCALE_WORDS)
    _call(lib, "twr_scale_classes", clip_exponent, out, SCALE_WORDS)
    return out.raw
