"""The Rust engine of ``rust/crates/tessera-wire-rs``, when the environment names one.

Three variables select it, and they are read on every call:

* ``TESSERA_WIRE_ENGINE`` -- ``auto`` (the default when unset), ``python`` or
  ``rust``.  ``rust`` requires a library; ``python`` never loads one.
* ``TESSERA_WIRE_RS_LIB`` -- the absolute path of the cdylib.
* ``TESSERA_WIRE_RS_SHA256`` -- the lowercase hex SHA-256 of that file.

The configuration is checked before any input is looked at, and any fault in
it raises :class:`WireEngineError`: an unknown mode, a library without a pin, a
pin without a library, a malformed pin, a path that is not absolute, a symlink,
a non-regular file, a digest mismatch, a file ``dlopen`` refuses, a wrong ABI,
or a configuration that differs from the one the first call saw.  The library
is read once through an ``O_NOFOLLOW`` descriptor, hashed, and the verified
bytes are what ``dlopen`` maps -- from a fresh ``0o700`` directory -- so the
file cannot be swapped between the check and the load.

With no library configured every function returns ``None`` and the caller runs
its Python reference, which is also the differential oracle
(``tests/test_wire_rs_parity.py``).  With one, a function still returns
``None`` for an input outside the domain the engine reproduces exactly, or
where the engine reports that the reference would raise; the reference then
raises with its own message.  Any other engine status -- a bad argument, a
caught panic -- raises :class:`WireEngineError`.  That error is deliberately
not a ``TesseraError``, so no loader that catches domain refusals can absorb
it.

Only the bulk paths that beat CPython across ``ctypes`` live here
(``docs/measurements/2026-12-03-tessera-wire-rs-benchmark.md``).  This module
imports nothing from ``tessera``.
"""

from __future__ import annotations

import ctypes
import hashlib
import hmac
import os
import re
import shutil
import stat
import tempfile
from array import array

ABI_VERSION = 1
_OK, _REFUSED = 0, 1
_ENV = ("TESSERA_WIRE_ENGINE", "TESSERA_WIRE_RS_LIB", "TESSERA_WIRE_RS_SHA256")
_MODES = frozenset({"auto", "python", "rust"})
_PIN = re.compile(r"[0-9a-f]{64}")
_INT32 = range(-(1 << 31), 1 << 31)
_INT64 = range(-(1 << 63), 1 << 63)
_SIGNATURES = {
    "twr_scale_classes": (ctypes.c_int32, ctypes.c_void_p, ctypes.c_size_t),
    "twr_body_bits_sum": (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p),
}
#: Words in the S6b census: 256 base bytes times 256 refinement bytes.
SCALE_WORDS = 1 << 16

#: The configuration the first call in this process saw.
_SEEN: "tuple | None" = None
_LOADED: "dict[tuple[str, str], ctypes.CDLL]" = {}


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


def load(path: str, pin: str) -> ctypes.CDLL:
    """Load the library at ``path`` if its bytes hash to ``pin``, or raise."""
    if not os.path.isabs(path):
        raise WireEngineError(f"TESSERA_WIRE_RS_LIB={path!r} is not an absolute path")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as exc:
        raise WireEngineError(f"TESSERA_WIRE_RS_LIB={path}: cannot open without following links: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise WireEngineError(f"TESSERA_WIRE_RS_LIB={path} is not a regular file")
        data = b"".join(iter(lambda: os.read(fd, 1 << 20), b""))
    finally:
        os.close(fd)
    digest = hashlib.sha256(data).hexdigest()
    if not hmac.compare_digest(digest, pin):
        raise WireEngineError(f"TESSERA_WIRE_RS_LIB={path} hashes to {digest}, not the pinned {pin}")
    private = tempfile.mkdtemp(prefix="tessera-wire-rs-")
    try:
        copy = os.path.join(private, "libtessera_wire_rs.so")
        out = os.open(copy, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o500)
        with os.fdopen(out, "wb") as handle:
            handle.write(data)
        lib = ctypes.CDLL(copy)
    except OSError as exc:
        raise WireEngineError(f"TESSERA_WIRE_RS_LIB={path}: the verified bytes do not load: {exc}") from exc
    finally:
        shutil.rmtree(private, ignore_errors=True)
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
    selected = _configured()
    if selected is None:
        return None
    if selected not in _LOADED:
        _LOADED[selected] = load(*selected)
    return _LOADED[selected]


def _call(lib, name: str, *args) -> bool:
    status = getattr(lib, name)(*args)
    if status not in (_OK, _REFUSED):
        raise WireEngineError(f"tessera-wire-rs {name} returned status {status}: an engine defect")
    return status == _OK


def scale_classes(clip_exponent) -> "bytes | None":
    """``classify_group`` of all 65,536 words as digest ordinals, in ascending order."""
    lib = engine()
    if lib is None or type(clip_exponent) is not int or clip_exponent not in _INT32:
        return None
    out = ctypes.create_string_buffer(SCALE_WORDS)
    return out.raw if _call(lib, "twr_scale_classes", clip_exponent, out, SCALE_WORDS) else None


def body_bits_sum(rates, steps, span) -> "int | None":
    """``sum(trellis.body_bits(rate, steps, span) for rate in rates)``."""
    lib = engine()
    if lib is None or type(steps) is not int or type(span) is not int or steps not in _INT64 or span not in _INT64:
        return None
    if type(rates) not in (tuple, list) or not set(map(type, rates)) <= {int}:
        return None
    try:
        buffer = array("q", rates)
    except OverflowError:
        return None
    out = ctypes.c_int64()
    pointer = buffer.buffer_info()[0] if buffer else None
    ok = _call(lib, "twr_body_bits_sum", pointer, len(buffer), steps, span, ctypes.byref(out))
    return out.value if ok else None
