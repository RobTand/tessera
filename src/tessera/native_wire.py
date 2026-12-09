"""The Rust engine of ``rust/crates/tessera-wire-rs``, loaded by default.

Every op it serves calls it directly: ``scale_codec``'s S6b census, and ``wire``'s
and ``decode``'s BODY unpack and pack and window replay through the bridges at the
end of this module.  The first call reads the configuration, loads
and verifies the library, and keeps it for the process.  ``tessera.serving``
reaches those ops, so the library is declared in the runtime contract
(``native_libraries``), and a serve's fingerprint can tell a Rust serve from a
Python one.

The library is this machine's entry in :data:`PINNED`, and only that: a
read-only build of this package's crate and its SHA-256, which the contract
publishes, recorded with the digest of the crate source it was built from
(:data:`SOURCE_SHA256`, which ``tests/test_wire_rs_pins.py`` recomputes, so a
crate edit without a rebuild and a new pin fails).  No variable names another
build, so nothing outside the contract can be mapped under its name.  One
variable selects the engine, read on every call:

* ``TESSERA_WIRE_ENGINE`` -- ``auto`` (the default when unset), ``python`` or
  ``rust``.  ``auto`` runs Python when the pinned file is absent; ``rust``
  raises; ``python`` never loads a library.

The configuration is checked before any input is looked at, and any fault in
it raises :class:`WireEngineError`: an unknown mode, a malformed pin, a path
that is not a normalized absolute path, a symlink at any component, a non-regular file, a digest
mismatch, a file ``dlopen`` refuses, a wrong ABI, a missing symbol, or a
configuration that differs from the one the first call saw.  The path is
walked one component at a time with ``O_NOFOLLOW``; the file is read once
through that descriptor and hashed, and ``dlopen`` maps a copy of the verified
bytes from a ``memfd`` named :data:`MEMFD_NAME` and sealed against every write,
grow, shrink and further seal, so nothing can change the bytes between the
check and the load.  The first load is serialized by a lock.

With no library every function returns ``None`` and the caller runs its Python
reference.  With one, a function still returns ``None`` for an input outside the
domain the engine reproduces exactly; the reference then runs and raises with
its own message.  Any engine status but OK or DECLINED -- a bad argument, a
caught panic -- raises :class:`WireEngineError`.  That error is deliberately not
a ``TesseraError``, so no loader that catches domain refusals can absorb it.

Only paths that beat the best CPython across ``ctypes`` live here: the S6b
word census (``docs/measurements/2026-12-03-tessera-wire-rs-benchmark.md``),
and the BODY unpack and pack and the window replay
(``docs/measurements/2026-12-07-tessera-wire-rs-body-window.md``).
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import hmac
import os
import platform
import re
import stat
import threading
from _ctypes import dlclose as _dlclose
from collections import deque
from contextlib import ExitStack
from itertools import compress
from operator import itemgetter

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
_ENV = ("TESSERA_WIRE_ENGINE",)
_MODES = frozenset({"auto", "python", "rust"})
_PIN = re.compile(r"[0-9a-f]{64}")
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
#: ``(configuration, library or None)`` once :func:`engine` has decided, read without the lock.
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
    """The memfds kept for the life of the process: every library mapped so far was mapped from one."""
    return tuple(memfd[0] for memfd, state in _SEALED_SLOTS if memfd and state[1])
# linux/memfd.h and linux/fcntl.h: CPython builds can lack os.memfd_create and every seal name.
_MFD_FLAGS = 0x1 | 0x2  # MFD_CLOEXEC | MFD_ALLOW_SEALING
_F_ADD_SEALS = 1033
_SEALS = 0x1 | 0x2 | 0x4 | 0x8  # F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE

#: ``memfd_create(name: bytes, flags) -> fd``, called with no Python frame between the
#: syscall and its owner: ``os``'s when it has one, else libc's (-1 and errno on failure),
#: else ``None`` (macOS), where :func:`load` refuses by name and the import still works.
if hasattr(os, "memfd_create"):
    _memfd_create = os.memfd_create
elif hasattr(_libc := ctypes.CDLL(None, use_errno=True), "memfd_create"):
    _memfd_create = _libc.memfd_create
    _memfd_create.argtypes, _memfd_create.restype = (ctypes.c_char_p, ctypes.c_uint), ctypes.c_int
else:
    _memfd_create = None


class WireEngineError(RuntimeError):
    """The configured engine cannot be trusted to serve this call."""


def _configured() -> "tuple[tuple, tuple[str, str] | None]":
    """``(configuration, selection)``, from ONE read of the environment: the selection is
    ``(path, pin)`` of this machine's pinned library or ``None`` for Python; or a raise."""
    global _SEEN
    config = tuple(os.environ.get(name) for name in _ENV)
    if _SEEN is None:
        _SEEN = config
    elif config != _SEEN:
        raise WireEngineError(
            f"{'/'.join(_ENV)} changed after the first wire call in this process: "
            f"{_SEEN!r} then {config!r}"
        )
    mode = "auto" if config[0] is None else config[0]
    if mode not in _MODES:
        raise WireEngineError(f"TESSERA_WIRE_ENGINE={mode!r} is not one of {sorted(_MODES)}")
    pinned = PINNED.get(platform.machine())
    if pinned is not None:
        # The table is checked in every mode: a malformed entry is a defect, present or not.
        path, pin = pinned
        _normalized_parts(path)
        if not isinstance(pin, str) or not _PIN.fullmatch(pin):
            raise WireEngineError(f"the pin for {path} is not 64 lowercase hex digits: {pin!r}")
    if mode == "python":
        return config, None
    if pinned is None or not os.path.lexists(pinned[0]):
        if mode == "rust":
            raise WireEngineError(
                f"TESSERA_WIRE_ENGINE=rust but no pinned library is present for {platform.machine()!r}")
        return config, None
    return config, pinned


def _normalized_parts(path: str) -> "list[str]":
    """``path``'s components below ``/``, or a raise unless it is a normalized absolute path."""
    parts = path.split("/")[1:]  # a leading "//" leaves an empty first part, refused below
    if "\x00" in path or not path.startswith("/") or any(p in ("", ".", "..") for p in parts):
        raise WireEngineError(f"tessera-wire-rs library {path!r} is not a normalized absolute path")
    return parts


def _open_owned(stack: ExitStack, held: "list[int]", opener, *args, **kwargs) -> int:
    """``opener(*args, **kwargs)``, recorded in ``held``, whose descriptors close when ``stack`` exits.

    The close is registered before the descriptor exists, and it runs ``os.close``
    from C (``deque`` over ``map``), so no Python line sits between a syscall and its
    owner, or between a close callback and its syscall.  A negative result -- libc's
    failure value -- is never closed, and a descriptor popped from ``held`` before the
    stack exits is no longer this stack's to close.
    """
    stack.callback(deque, map(os.close, filter((0).__le__, held)), 0)
    held.append(opener(*args, **kwargs))
    return held[-1]


def load(path: str, pin: str) -> ctypes.CDLL:
    """Load the library at ``path`` if its bytes hash to ``pin``, or raise.

    The path is opened one component at a time without following a link.
    Every descriptor is owned by an ``ExitStack`` from before it exists
    (``_open_owned``), so an exception at any line -- an interrupt included --
    leaves nothing open and nothing closed twice.  The memfd is kept
    (``_sealed_fds``) whenever a library may be mapped from it, and closed otherwise.
    """
    if _memfd_create is None:
        raise WireEngineError(f"tessera-wire-rs library {path}: this platform has no memfd_create to map it from")
    parts = _normalized_parts(path)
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
            data = b"".join(iter(lambda: os.read(leaf, 1 << 20), b""))
    except OSError as exc:
        raise WireEngineError(f"tessera-wire-rs library {path}: {stage}: {exc}") from exc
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
    """dlopen the sealed memfd and check its ABI and every symbol, or unload it and raise.

    ``state`` is ``load``'s owner flag, already at "keep".  It flips back to "close"
    only when nothing is mapped: dlopen failed in C, or dlclose returned.  An interrupt
    anywhere else leaves the memfd open and kept, never closed under a
    library still loaded by its name.
    """
    try:
        lib = ctypes.CDLL(f"/proc/self/fd/{sealed}")
    except OSError:
        state.reverse()
        raise
    try:
        lib.twr_abi_version.restype = ctypes.c_uint32
        version = lib.twr_abi_version()
        for name, argtypes in _SIGNATURES.items():
            function = getattr(lib, name)
            function.argtypes, function.restype = argtypes, ctypes.c_int32
        if version != ABI_VERSION:
            raise WireEngineError(f"tessera-wire-rs library {path} speaks ABI {version}, not {ABI_VERSION}")
    except (WireEngineError, AttributeError):
        _dlclose(lib._handle)
        state.reverse()
        raise
    return lib


def engine() -> "ctypes.CDLL | None":
    """The verified pinned library, ``None`` for Python, or a raise.

    Once decided, the answer is returned without the lock and without touching the
    path again, for as long as the configuration is the one it was decided under.
    """
    global _CACHE
    config = tuple(os.environ.get(name) for name in _ENV)
    cached = _CACHE
    if cached is not None and cached[0] == config:
        return cached[1]
    with _LOCK:
        # Cached under the configuration _configured() validated, never the read above.
        validated, selected = _configured()
        if selected is not None and selected not in _LOADED:
            _LOADED[selected] = load(*selected)
        library = None if selected is None else _LOADED[selected]
        _CACHE = (validated, library)
        return library


def _call(lib, name: str, *args) -> bool:
    """Whether the engine served the call; ``False`` when it declined the input."""
    status = getattr(lib, name)(*args)
    if status not in (_OK, _DECLINED):
        raise WireEngineError(f"tessera-wire-rs {name} returned status {status}: an engine defect")
    return status == _OK


def scale_classes(clip_exponent) -> "bytes | None":
    """``classify_group`` of all 65,536 words as digest ordinals, in ascending order."""
    lib = engine()
    if lib is None or type(clip_exponent) is not int or clip_exponent not in _INT32:
        return None
    out = ctypes.create_string_buffer(SCALE_WORDS)
    return out.raw if _call(lib, "twr_scale_classes", clip_exponent, out, SCALE_WORDS) else None


# -- the tensor and array bridges that ``wire`` and ``decode`` call ------------
#
# Each returns ``None`` when no engine is loaded, or for an input outside the domain
# the engine reproduces exactly; the caller then runs its Python reference.  Each
# marshals its own snapshot of every argument -- rates only from a ``tuple`` or
# ``list`` of exact ``int``s, bounded before any narrowing; window tables and start
# states only in the 1-D shapes the reference reads the same way; every array
# C-contiguous and aligned, copied when it is not -- and allocates every output.
# numpy and torch are imported where they are used, so importing this loader stays
# free of both (``scale_codec`` imports it).

#: The widest window table the engine replays (``window::MAX_WINDOW_BITS``).
_MAX_WINDOW_BITS = 24


def _exact_ints(values, cols: int, low: int, high: int) -> "np.ndarray | None":
    """``values`` as a ``(cols,)`` uint8 array when it is a ``tuple`` or ``list`` of
    exactly ``cols`` exact ``int``s in ``low..high``, or ``None``.

    The bounds are checked on the Python ints, before any narrowing, and the
    snapshot taken here is the one marshalled: a list that changes later, or a
    lazy iterable the reference would still need, never reaches the engine.
    """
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
    """``wire.unpack_body``'s CPU expansion as a ``(rows, cols)`` uint8 array, or ``None``.

    The caller has refused the plane's size and slack, and passes each column's
    rate and starting bit (``wire._column_cursors``); every field is at most 8 bits.
    A zero rate at ``span > 1`` declines: ``trellis.body_bits`` prices that column's
    labels and ``_column_cursors`` does not, so no engine may pick one of the two (#2679).
    """
    import numpy as np

    lib = engine()
    cols = rate_row.size
    if (lib is None or not rows * cols or rate_row.shape != (cols,) or first.shape != (cols,)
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
    """``wire.pack_body``'s CPU packing, or ``None``: a value that does not fit its
    field declines, and the reference raises its own message.  A zero rate at
    ``span > 1`` declines too (``unpack_body``)."""
    import numpy as np
    import torch

    lib = engine()
    rows, cols = body_bits.shape
    if lib is None or type(span) is not int or not rows * cols:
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
    if lib is None or body_bits.dim() != 2 or type(window_bits) is not int:
        return None
    rows, cols = body_bits.shape
    # The reference indexes ``table`` and ``start`` by their first axis: only the exact
    # 1-D shapes it reads as one code per state and one state per column are served.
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
