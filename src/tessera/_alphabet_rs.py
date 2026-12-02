"""The Rust engine behind :mod:`tessera.alphabet`, when the environment names one.

``TESSERA_ALPHABET_RS`` is the path of the cdylib that
``rust/crates/tessera-alphabet-rs`` builds.  Unset, :data:`LIB` is ``None``,
every function here returns ``None`` and ``alphabet`` runs its Python
reference, which is also the differential oracle
(``tests/test_alphabet_rs_parity.py``).  Set, the library must load, match
:data:`ABI_VERSION` and run under an interpreter whose ``sum()`` is the
compensated one the engine reproduces (CPython >= 3.12), or this import fails:
an engine that was named and then silently skipped would make every receipt
compare Python with Python.

A function returns ``None`` for any input the engine cannot reproduce bit for
bit: a sequence that is not a list or tuple of exact ``float`` (a subclass, or
an ``int``, takes another arithmetic path in CPython), a non-finite value, or
an intermediate where CPython raises.  The Python reference then runs and
raises or returns exactly as it always did.  This module imports nothing from
``tessera``.
"""

from __future__ import annotations

import ctypes
import os
from array import array

ABI_VERSION = 1
_OK, _REFUSED = 0, 1
_SIZE, _PTR, _F64, _I32 = ctypes.c_size_t, ctypes.c_void_p, ctypes.c_double, ctypes.c_int32
_SIGNATURES = {
    "tas_gaussian_source": (_SIZE, _F64, _PTR),
    "tas_group_scaled_source": (_F64, _SIZE, _SIZE, _PTR, _PTR),
    "tas_lloyd_levels": (_PTR, _SIZE, _SIZE, _SIZE, _PTR),
    "tas_scalar_blocks": (_PTR, _PTR, _SIZE, _PTR, _SIZE, _SIZE, _SIZE, ctypes.c_uint32, _PTR),
    "tas_kd_blocks": (_PTR, _PTR, _SIZE, _SIZE, _SIZE, _SIZE, ctypes.c_uint32, _PTR),
    "tas_grid_digest": (_PTR, _SIZE, _PTR, _SIZE, _I32, _PTR, _SIZE, _PTR, _SIZE, _PTR),
}


def _load() -> "ctypes.CDLL | None":
    path = os.environ.get("TESSERA_ALPHABET_RS")
    if not path:
        return None
    lib = ctypes.CDLL(path)
    lib.tas_abi_version.restype = ctypes.c_uint32
    if lib.tas_abi_version() != ABI_VERSION:
        raise ImportError(f"TESSERA_ALPHABET_RS={path} speaks ABI {lib.tas_abi_version()}, not {ABI_VERSION}")
    if sum([1.0, 1e100, 1.0, -1e100]) != 2.0:
        raise ImportError(
            "TESSERA_ALPHABET_RS is set, but this interpreter's sum() is not compensated "
            "(CPython < 3.12), so the engine cannot reproduce the reference bit for bit"
        )
    if array("I").itemsize != 4:
        raise ImportError("array('I') is not 32-bit here; the engine reads codes as uint32")
    for name, argtypes in _SIGNATURES.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = argtypes, ctypes.c_int32
    return lib


LIB = _load()


def _call(name: str, *args) -> bool:
    status = getattr(LIB, name)(*args)
    if status not in (_OK, _REFUSED):
        raise RuntimeError(f"tessera-alphabet-rs {name} returned {status}: an engine panic is a defect")
    return status == _OK


def _floats(seq) -> "array | None":
    if type(seq) not in (tuple, list) or any(type(x) is not float for x in seq):
        return None
    return array("d", seq)


def _codes(seq) -> "array | None":
    try:
        return array("I", seq)
    except (TypeError, ValueError, OverflowError):
        return None


def _ptr(buffer: array) -> int:
    return buffer.buffer_info()[0]


def _blocks(flat: array, width: int) -> "tuple[tuple[int, ...], ...]":
    return tuple(tuple(flat[i : i + width]) for i in range(0, len(flat), width))


def _usable(*ints) -> bool:
    return LIB is not None and all(type(n) is int and n >= 0 for n in ints)


def gaussian_source(count, sigma) -> "tuple[float, ...] | None":
    """``GAUSSIAN_SOURCE(count, sigma)``."""
    if not _usable(count) or type(sigma) is not float:
        return None
    out = array("d", bytes(8 * count))
    return tuple(out) if _call("tas_gaussian_source", count, sigma, _ptr(out)) else None


def group_scaled_source(peak, group, count) -> "tuple[float, ...] | None":
    """``GROUP_SCALED_SOURCE(peak, group, count)``."""
    if not _usable(group, count) or type(peak) is not float:
        return None
    out, length = array("d", bytes(8 * count)), ctypes.c_size_t()
    if not _call("tas_group_scaled_source", peak, group, count, _ptr(out), ctypes.addressof(length)):
        return None
    return tuple(out[: length.value])


def lloyd_levels(source, size, iterations) -> "list[float] | None":
    """``_lloyd_levels(source, size, iterations)``."""
    buffer = _floats(source) if _usable(size, iterations) else None
    if buffer is None:
        return None
    out = array("d", bytes(8 * size))
    return out.tolist() if _call("tas_lloyd_levels", _ptr(buffer), len(buffer), size, iterations, _ptr(out)) else None


def scalar_blocks(values, order, samples, anchors, width, depth) -> "tuple[tuple[int, ...], ...] | None":
    """``build_forest``'s blocks for a scalar grid below its cap."""
    if not _usable(anchors, width, depth):
        return None
    values, order, samples = _floats(values), _codes(order), _floats(samples)
    if values is None or order is None or samples is None or len(order) != len(values):
        return None
    out = array("I", bytes(4 * len(values)))
    ok = _call("tas_scalar_blocks", _ptr(values), _ptr(order), len(values), _ptr(samples), len(samples),
               anchors, width, depth, _ptr(out))
    return _blocks(out, width) if ok else None


def kd_blocks(values, arity, keys, anchors, width, depth) -> "tuple[tuple[int, ...], ...] | None":
    """``_build_forest_kd``'s blocks for a k-tuple grid below its cap."""
    if not _usable(arity, anchors, width, depth) or arity == 0 or keys is None:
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
    ok = _call("tas_kd_blocks", _ptr(values), _ptr(flat), size, arity, anchors, width, depth, _ptr(out))
    return _blocks(out, width) if ok else None


def grid_digest(prefix: bytes, values, native, keys) -> "str | None":
    """``grid_digest``'s hex after its text ``prefix``, packing exactly as ``struct`` does."""
    if LIB is None or not all(type(seq) in (tuple, list) for seq in (values, native or (), keys or ())):
        return None
    try:
        doubles = array("d", values)
        natives = None if native is None else array("I", native)
        ranks = array("I", [rank for key in keys or () for rank in key])
    except (TypeError, ValueError, OverflowError):
        return None
    out = ctypes.create_string_buffer(64)
    ok = _call("tas_grid_digest", prefix, len(prefix), _ptr(doubles), len(doubles), natives is not None,
               _ptr(natives) if natives is not None else None, len(natives or ()), _ptr(ranks), len(ranks), out)
    return out.raw.decode() if ok else None
