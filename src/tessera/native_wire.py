"""The pinned ABI 3 engine for the S6b census, BODY and window replay.

Resolve the configuration once per process. Reject a changed configuration,
a failed load or a failed ABI check before any native call. Linux maps sealed
memfds. macOS maps private copies of the same verified bytes.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import hmac
import os
import platform
import stat
import sys
import threading
from _ctypes import dlclose as _dlclose
from collections import deque
from contextlib import ExitStack
from itertools import compress
from operator import itemgetter

from . import _rust_library as rust

ABI_VERSION = 3
#: The memfd every load maps the verified bytes from; ``/proc/self/maps`` shows it as
#: ``/memfd:<name> (deleted)``, which the contract's ``native_libraries`` glob matches.
MEMFD_NAME = "tessera-wire-rs.so"
#: ``platform.machine()`` -> ``(path, sha256)`` of the library that machine loads by default.
PINNED = {
    "x86_64": ("/mnt/shared/rust-bins/x86_64/tessera-wire-rs-68fede12a/libtessera_wire_rs.so",
               "02d61b7a2d4083b98b0ca71bf293ecb516f13735ffda3e869c94b473781d2325"),
    "aarch64": ("/mnt/shared/rust-bins/aarch64/tessera-wire-rs-68fede12a/libtessera_wire_rs.so",
                "03aa49847d8a7eec56695204d9516e6ef5c8a2792698ee4c0e30396fae8eb870"),
}
#: SHA-256 of the crate source every pinned library was built from (``tests/test_wire_rs_pins.py``).
SOURCE_SHA256 = "c9a1e88d61f43010b53d8e152a0d6f9a3d813cafef9dbec87fd9028f8170c09f"
_OK = 0
_DECLINED = 4
_ENV = ("TESSERA_WIRE_ENGINE", "TESSERA_WIRE_RS", "TESSERA_WIRE_RS_SHA256",
        "TESSERA_WIRE_RS_BUILT", "TESSERA_WIRE_RS_BUILT_SHA256")
_INT32 = range(-(1 << 31), 1 << 31)
_P, _N = ctypes.c_void_p, ctypes.c_size_t
_WINDOW = (_P, _N, _P, _N, _P, ctypes.c_uint32, _P, _N, _P)
_SIGNATURES = {
    "twr_scale_classes": (ctypes.c_int32, _P, _N),
    "twr_unpack_body": (_P, _N, _P, _P, _N, _N, _N, _P, _N),
    "twr_pack_body_u8": (_P, _P, _N, _N, _N, _P, _N),
    "twr_pack_body_i64": (_P, _P, _N, _N, _N, _P, _N),
    "twr_window_codes_u8": _WINDOW,
    "twr_window_codes_i32": _WINDOW,
}
#: Words in the S6b census: 256 base bytes times 256 refinement bytes.
SCALE_WORDS = 1 << 16

#: The configuration the first call in this process saw.
_SEEN: "tuple | None" = None
_LOADED: "dict[tuple[str, str], ctypes.CDLL]" = {}
#: ``(configuration, library)`` once :func:`engine` has decided, read without the lock.
_CACHE: "tuple | None" = None
#: Held only while :func:`engine` decides and loads, never across an engine call.
_LOCK = threading.Lock()


def _after_fork_in_child() -> None:
    """A forked child gets a fresh lock: a thread that held it in the parent does not exist here."""
    global _LOCK
    _LOCK = threading.Lock()


os.register_at_fork(after_in_child=_after_fork_in_child)
#: One ``(memfd, state)`` slot per load, registered before its memfd exists.  ``state``
#: reads ``[1, 0]`` (close the memfd at exit) or ``[0, 1]`` (keep it, never closed), and
#: one C call, ``state.reverse()``, flips it -- so a memfd is recorded as kept in the same
#: step that stops it closing, with no callback that an interrupt could skip.
_SEALED_SLOTS: "list[tuple[list[int], list[int]]]" = []


def _sealed_fds() -> "tuple[int, ...]":
    """The memfds kept for the life of the process: each Linux mapping owns one."""
    return tuple(memfd[0] for memfd, state in _SEALED_SLOTS if memfd and state[1])


# linux/memfd.h and linux/fcntl.h: CPython builds can lack os.memfd_create and every seal name.
_MFD_FLAGS = 0x1 | 0x2  # MFD_CLOEXEC | MFD_ALLOW_SEALING
_F_ADD_SEALS = 1033
_SEALS = 0x1 | 0x2 | 0x4 | 0x8  # F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE

#: ``memfd_create(name: bytes, flags) -> fd``, called with no Python frame between the
#: syscall and its owner: ``os``'s when it has one, else libc's (-1 and errno on failure),
#: else ``None``. Linux needs this function only at load time.
if hasattr(os, "memfd_create"):
    _memfd_create = os.memfd_create
elif hasattr(_libc := ctypes.CDLL(None, use_errno=True), "memfd_create"):
    _memfd_create = _libc.memfd_create
    _memfd_create.argtypes, _memfd_create.restype = (ctypes.c_char_p, ctypes.c_uint), ctypes.c_int
else:
    _memfd_create = None


class WireEngineError(RuntimeError):
    """The configured engine cannot be trusted to serve this call."""


def _configured():
    global _SEEN
    config = tuple(map(os.environ.get, _ENV))
    if _SEEN is None:
        _SEEN = config
    elif config != _SEEN:
        raise WireEngineError(f"{'/'.join(_ENV)} changed after the first wire call in this process")
    machine = platform.machine()
    pinned = PINNED.get(machine)
    if pinned is not None:
        if not isinstance(pinned, tuple) or len(pinned) != 2:
            raise WireEngineError(f"invalid PINNED entry for {machine!r}")
        _validate(*pinned)
    if config[0] not in (None, "rust"):
        raise WireEngineError(f"TESSERA_WIRE_ENGINE={config[0]!r} is not one of unset or 'rust'")
    selected = None
    for i in (1, 3):
        path, pin = config[i:i + 2]
        if path is not None or pin is not None:
            _validate(path, pin, f"{_ENV[i]} + {_ENV[i + 1]}")
            selected = selected or (path, pin)
    selected = selected or rust.locate(__file__, "tessera-wire-rs", SOURCE_SHA256, ABI_VERSION,
                                       _read, WireEngineError)
    if selected is None and pinned and os.path.lexists(pinned[0]):
        selected = pinned
    if selected is None:
        raise WireEngineError(
            f"no pinned library is present for {machine!r}: no override, bundle, current checkout "
            "build or fleet file. Run python tools/build_rust_engines.py, install a platform wheel, "
            "or set TESSERA_WIRE_RS + TESSERA_WIRE_RS_SHA256")
    _validate(*selected)
    return config, selected


def _validate(path, pin, label="tessera-wire-rs"):
    if (not isinstance(path, str) or path != path.strip() or not path.startswith("/") or "\0" in path
            or any(p in ("", ".", "..") for p in path.split("/")[1:])):
        raise WireEngineError(f"{label} library {path!r} is not a normalized absolute path")
    if not isinstance(pin, str) or not rust.PIN.fullmatch(pin):
        raise WireEngineError(f"{label} pin must have 64 lowercase hex digits")


def _open_owned(stack: ExitStack, held: "list[int]", opener, *args, **kwargs) -> int:
    """Register cleanup before opening. C calls transfer ownership without an interrupt gap."""
    stack.callback(deque, map(os.close, filter((0).__le__, held)), 0)
    held.append(opener(*args, **kwargs))
    return held[-1]


def _read(path):
    parts = path.split("/")[1:]
    # No try is nested inside an owning block: CPython 3.12 places the NOP of a nested
    # "try:" line outside the enclosing block's exception table, so an exception raised
    # at that line boundary would skip the cleanup.
    stage = "cannot open without following links"
    try:
        with ExitStack() as walk:
            directory = _open_owned(walk, [], os.open, "/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            for part in parts[:-1]:
                directory = _open_owned(walk, [], os.open, part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                                        | os.O_CLOEXEC, dir_fd=directory)
            leaf = _open_owned(walk, [], os.open, parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                               | os.O_CLOEXEC, dir_fd=directory)
            stage = "cannot read"
            if not stat.S_ISREG(os.fstat(leaf).st_mode):
                raise WireEngineError(f"tessera-wire-rs library {path} is not a regular file")
            return b"".join(iter(lambda: os.read(leaf, 1 << 20), b""))
    except OSError as exc:
        raise WireEngineError(f"tessera-wire-rs library {path}: {stage}: {exc}") from exc


def load(path: str, pin: str) -> ctypes.CDLL:
    """Verify through one open descriptor. Keep every mapping under its own name."""
    if sys.platform != "darwin" and _memfd_create is None:
        raise WireEngineError(f"tessera-wire-rs library {path}: this platform has no memfd_create to map it from")
    _validate(path, pin)
    data = _read(path)
    digest = hashlib.sha256(data).hexdigest()
    if not hmac.compare_digest(digest, pin):
        raise WireEngineError(f"tessera-wire-rs library {path} hashes to {digest}, not the pinned {pin}")
    # Who owns the memfd is its slot's state, flipped by one C call (state.reverse()):
    # [1, 0] closes it at exit, [0, 1] keeps it.  It flips to "keep" just before dlopen,
    # because from then on a library may be mapped under "/proc/self/fd/N", and glibc
    # would answer a later dlopen of a reused N by name; it flips back only after dlopen
    # failed in C, or after dlclose returned.
    memfd: "list[int]" = []
    state = [1, 0]
    # Forget the slots whose memfd was closed, in C: slot[1][1] is the "keep" flag.
    _SEALED_SLOTS[:] = compress(_SEALED_SLOTS, map(itemgetter(1), map(itemgetter(1), _SEALED_SLOTS)))
    _SEALED_SLOTS.append((memfd, state))
    try:
        if sys.platform == "darwin":
            return rust.load_dylib(data, path, _check, _dlclose)
        with ExitStack() as owner:
            owner.callback(deque, map(os.close, filter((0).__le__, compress(memfd, state))), 0)
            memfd.append(_memfd_create(MEMFD_NAME.encode(), _MFD_FLAGS))
            if memfd[0] < 0:
                error = ctypes.get_errno()
                raise OSError(error, f"memfd_create: {os.strerror(error)}")
            with os.fdopen(memfd[0], "wb", closefd=False) as handle:
                handle.write(data)
            fcntl.fcntl(memfd[0], _F_ADD_SEALS, _SEALS)
            state.reverse()
            return _dlopen_checked(path, memfd[0], state)
    except OSError as exc:
        raise WireEngineError(f"tessera-wire-rs library {path}: the verified bytes do not load: {exc}") from exc
    except AttributeError as exc:
        raise WireEngineError(f"tessera-wire-rs library {path} lacks a tessera-wire-rs symbol: {exc}") from exc


def _dlopen_checked(path: str, sealed: int, state: "list[int]") -> ctypes.CDLL:
    """Keep the memfd until dlopen fails or dlclose completes, even on interrupt."""
    try:
        lib = ctypes.CDLL(f"/proc/self/fd/{sealed}")
    except OSError:
        state.reverse()
        raise
    try:
        _check(lib, path)
    except (WireEngineError, AttributeError):
        _dlclose(lib._handle)
        state.reverse()
        raise
    return lib


def _check(lib, path):
    lib.twr_abi_version.restype = ctypes.c_uint32
    version = lib.twr_abi_version()
    for name, argtypes in _SIGNATURES.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = argtypes, ctypes.c_int32
    if version != ABI_VERSION:
        raise WireEngineError(f"tessera-wire-rs library {path} speaks ABI {version}, not {ABI_VERSION}")


def engine() -> ctypes.CDLL:
    """Return the verified library or raise WireEngineError."""
    global _CACHE
    config = tuple(map(os.environ.get, _ENV))
    cached = _CACHE
    if cached is not None and cached[0] == config:
        return cached[1]
    with _LOCK:
        # Cache the configuration that _configured validated under the lock.
        validated, selected = _configured()
        if selected not in _LOADED:
            _LOADED[selected] = load(*selected)
        library = _LOADED[selected]
        _CACHE = (validated, library)
        return library


def _call(lib, name: str, *args) -> bool:
    """Whether the engine served the call; ``False`` when it declined the input."""
    status = getattr(lib, name)(*args)
    if status not in (_OK, _DECLINED):
        raise WireEngineError(f"tessera-wire-rs {name} returned status {status}: an engine defect")
    return status == _OK


def scale_classes(clip_exponent: int) -> bytes:
    lib = engine()
    if type(clip_exponent) is not int or clip_exponent not in _INT32:
        raise WireEngineError("twr_scale_classes needs an int32 clip exponent")
    out = ctypes.create_string_buffer(SCALE_WORDS)
    if not _call(lib, "twr_scale_classes", clip_exponent, out, SCALE_WORDS):
        raise WireEngineError("twr_scale_classes declined the census")
    return out.raw


#: The widest window table the engine replays (``window::MAX_WINDOW_BITS``).
_MAX_WINDOW_BITS = 24


def _exact_ints(values, cols: int, low: int, high: int) -> "np.ndarray | None":
    """Snapshot the rates and check exact bounds before narrowing them to uint8."""
    import numpy as np

    if type(values) is not tuple and type(values) is not list:
        return None
    snapshot = tuple(values)
    if len(snapshot) != cols or not all(type(v) is int and low <= v <= high for v in snapshot):
        return None
    return np.array(snapshot, dtype=np.uint8)


def _aligned(array, dtype=None) -> np.ndarray:
    """``array`` as a C-contiguous, aligned array of ``dtype``: a copy only when it is not."""
    import numpy as np

    return np.require(array, dtype, ("C_CONTIGUOUS", "ALIGNED"))


def _host(tensor: torch.Tensor, dtypes) -> "np.ndarray | None":
    """An aligned, C-contiguous host array over ``tensor``'s values, or ``None`` off the domain."""
    if tensor.device.type != "cpu" or tensor.dtype not in dtypes:
        return None
    return _aligned(tensor.detach().resolve_neg().numpy())


def unpack_body(packed: np.ndarray, rate_row: np.ndarray, first: np.ndarray, span: int, rows: int):
    """Expand the checked BODY plane to a row-major uint8 array."""
    import numpy as np

    lib = engine()
    cols = rate_row.size
    if (not rows * cols or rate_row.shape != (cols,) or first.shape != (cols,)
            or rate_row.min() < (span > 1) or rate_row.max() > 8):
        return None
    rates = _aligned(rate_row, np.uint8)
    plane = _aligned(packed, np.uint8)
    cursors = _aligned(first, np.uint64)
    out = np.zeros((rows, cols), dtype=np.uint8)
    served = _call(lib, "twr_unpack_body", plane.ctypes.data, plane.size, rates.ctypes.data,
                   cursors.ctypes.data, cols, span, rows, out.ctypes.data, out.size)
    return out if served else None


def pack_body(body_bits: torch.Tensor, rates, span: int) -> "bytes | None":
    """Pack the BODY plane. A range error returns None so the caller can name the column."""
    import numpy as np
    import torch

    lib = engine()
    rows, cols = body_bits.shape
    if type(span) is not int or not rows * cols:
        return None
    values = _host(body_bits, (torch.uint8, torch.int64))
    row = None if values is None else _exact_ints(rates, cols, int(span > 1), 32 - (span > 1))
    if row is None or values.shape != (rows, cols):
        return None
    bits = int(((span * row.astype(np.int64) + span - 1) * (rows // span) * (row > 0)).sum())
    out = np.zeros(-(-bits // 8), dtype=np.uint8)
    name = "twr_pack_body_u8" if values.dtype == np.uint8 else "twr_pack_body_i64"
    served = _call(lib, name, values.ctypes.data, row.ctypes.data, cols, span, rows,
                   out.ctypes.data, out.size)
    return out.tobytes() if served else None


def window_codes(body_bits: torch.Tensor, rates, window_bits, start, table: torch.Tensor):
    """``decode._replay_window_codes``: ``table[state]`` of every position, or ``None``."""
    import numpy as np
    import torch

    lib = engine()
    if body_bits.dim() != 2 or type(window_bits) is not int:
        return None
    rows, cols = body_bits.shape
    if (not rows * cols or not 1 <= window_bits <= _MAX_WINDOW_BITS
            or table.dim() != 1 or table.shape[0] != 1 << window_bits
            or (start is not None and (start.dim() != 1 or start.shape[0] != cols))):
        return None
    bits = _host(body_bits, (torch.uint8,))
    codes = None if bits is None else _host(table, (torch.uint8, torch.int32))
    row = None if codes is None else _exact_ints(rates, cols, 0, 255)
    starts = None if start is None else _host(start, (torch.int64, torch.int32, torch.int16, torch.uint8))
    if row is None or (start is not None and starts is None):
        return None
    starts = None if starts is None else _aligned(starts, np.int64)
    out = np.zeros((rows, cols), dtype=codes.dtype)
    name = "twr_window_codes_u8" if codes.dtype == np.uint8 else "twr_window_codes_i32"
    served = _call(lib, name, bits.ctypes.data, bits.size, row.ctypes.data, cols,
                   None if starts is None else starts.ctypes.data, window_bits,
                   codes.ctypes.data, codes.size, out.ctypes.data)
    return torch.from_numpy(out) if served else None
