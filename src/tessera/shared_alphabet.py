"""One copy of each WINDOW table per checkpoint (schema minor 9, tessera#2934).

Every WINDOW unit carries its ``2^L`` table on the ALPHABET plane, and the
units of one recipe carry the same table: 31,488 routed experts of one
checkpoint hold 0.5 to 1.0 GB of identical bytes.  A unit with a shared table holds an
empty ALPHABET plane and names its table by ``Manifest.shared_alphabet_sha256``;
the checkpoint keeps each distinct table once, in ``SIDECAR_NAME``, keyed by
the lowercase hex of that digest.  The sidecar is not in
``model.safetensors.index.json``, so a weight loader never iterates it.

``strip_shared_alphabet`` and ``hydrate_shared_alphabet`` are exact inverses:
``hydrate(strip(v1)) == v1`` byte for byte, and each runs ``container.parse``
on its input and ``container.serialize`` on its output, so neither writes a
byte that the container did not verify.  A reader does not hydrate: it passes
the tables to ``unit_codec``, whose ``_plane_chunks`` takes the ALPHABET bytes
from ``shared_chunks``.  ``verify_table`` is the one check of a table (its
length against the unit's ``2^L`` states, then its sha256 against the unit's
digest), whatever store the table came from.  The length is the grid's, and
only ``unit_codec`` resolves a grid from a profile id, so each caller passes
``unit_codec.window_table_bytes`` as ``table_bytes``.
"""
from __future__ import annotations

import errno
import hashlib
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import replace
from fractions import Fraction
from types import MappingProxyType

from .container import ObservedWire, _observed_artifact, _observed_digest, parse, plane_ranges, serialize
from .errors import SchemaError
from .manifest import BodyKind, IDENTITY_V1, Manifest
from .planes import PlaneKind

__all__ = ["SIDECAR_NAME", "checkpoint_shared_tables", "checkpoint_sidecar", "checkpoint_tables",
           "stored_unit", "hydrate_shared_alphabet", "parse_shared_tables",
           "read_shared_tables", "shared_chunks", "shared_tables_bytes", "sidecar_bytes",
           "strip_shared_alphabet", "verify_table", "write_shared_tables"]

#: The checkpoint file that holds each shared table once.
SIDECAR_NAME = "tessera_shared_alphabets.safetensors"
_KEY = re.compile(r"[0-9a-f]{64}")
#: ``checkpoint_identity.checkpoint_sidecar_bytes``'s open: no final symlink, no FIFO wait.
_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
#: Parsed sidecars, keyed by the open file's device, inode, size and mtime.
_TABLES: "dict[tuple, Mapping[str, bytes]]" = {}


def verify_table(digest: bytes, tables: "Mapping[str, bytes] | None", nbytes: int) -> bytes:
    """The ``nbytes``-byte table ``tables`` holds under ``digest``, or a refusal that names it.

    The length is checked before the digest: a table of another length is not
    this unit's table, whatever it hashes to.
    """
    key = digest.hex()
    table = None if tables is None else tables.get(key)
    if table is None:
        raise SchemaError(
            f"shared_alphabet_sha256 {key}: this unit's ALPHABET table is shared and no "
            f"table with that digest was supplied; a deduplicated checkpoint keeps it in "
            f"{SIDECAR_NAME}")
    table = bytes(table)
    if len(table) != nbytes:
        raise SchemaError(
            f"shared_alphabet_sha256 {key}: the table supplied under that digest holds "
            f"{len(table)} bytes and this unit's table is exactly {nbytes}; refusing a "
            "malformed table")
    if hashlib.sha256(table).digest() != digest:
        raise SchemaError(
            f"shared_alphabet_sha256 {key}: the {len(table)}-byte table supplied under that "
            "digest hashes to another value; refusing a corrupt or substituted table")
    return table


def shared_chunks(manifest: Manifest, chunks: dict, tables, table_bytes) -> dict:
    """``chunks`` with a shared unit's ALPHABET bytes taken from its verified table.

    ``table_bytes(manifest)`` is the unit's table length (``unit_codec.window_table_bytes``).
    """
    if manifest.shared_alphabet_sha256 is not None:
        chunks[PlaneKind.ALPHABET] = verify_table(
            manifest.shared_alphabet_sha256, tables, table_bytes(manifest))
    if manifest.body_recipe == "identity-v1" and chunks[PlaneKind.ALPHABET] != IDENTITY_V1:
        raise SchemaError("identity-v1 requires table[state] = state & 255")
    return chunks


def _respell(manifest: Manifest, region, count: int, content_digest: bytes,
             shared: "bytes | None") -> bytes:
    """``manifest`` over ``region`` (any bytes-like, never copied), its ALPHABET plane
    ``count`` bytes, re-priced and re-hashed: the whole region once, which is also the
    full terminal's digest, and a shorter terminal's prefix on its own (tessera#3157)."""
    index = manifest.plane_order.index(PlaneKind.ALPHABET)
    params = manifest.geometry.quantizable_params
    region = memoryview(region)
    whole = hashlib.sha256(region).digest()
    delta = len(region) - max(terminal.exact_bytes for terminal in manifest.terminals)
    terminals = []
    for terminal in manifest.terminals:
        exact = terminal.exact_bytes + delta
        counts = list(terminal.plane_elements)
        counts[index] = count
        terminals.append(replace(terminal, plane_elements=tuple(counts), exact_bytes=exact,
                                 exact_bpp=Fraction(8 * exact, params),
                                 payload_digest=whole if exact == len(region)
                                 else hashlib.sha256(region[:exact]).digest()))
    planes = tuple(replace(plane, counts=(count,), content_digest=content_digest)
                   if plane.kind is PlaneKind.ALPHABET else plane for plane in manifest.planes)
    return serialize(replace(manifest, planes=planes, terminals=tuple(terminals),
                             payload_digest=whole, shared_alphabet_sha256=shared), region)


def _complete(blob: bytes, observed_wire=None):
    art = parse(blob) if observed_wire is None else _observed_artifact(blob, observed_wire)
    if art.terminal.exact_bytes != max(t.exact_bytes for t in art.manifest.terminals):
        raise SchemaError("a shared ALPHABET is moved on a complete artifact, not on a truncation")
    return art


def strip_shared_alphabet(blob: bytes, *, observed_wire: ObservedWire | None = None) -> "tuple[bytes, str, bytes]":
    """``(shared blob, table sha256 hex, table bytes)`` for a complete WINDOW unit."""
    art = _complete(blob, observed_wire)
    manifest = art.manifest
    if manifest.shared_alphabet_sha256 is not None or manifest.body is not BodyKind.WINDOW:
        raise SchemaError(
            "only a WINDOW unit that holds its own table can share it; this is a "
            f"{manifest.body.name} unit" + (" whose table is already shared"
                                            if manifest.shared_alphabet_sha256 else ""))
    (alphabet, offset, content, total), = [row for row in plane_ranges(manifest, art.terminal)
                                           if row[0].kind is PlaneKind.ALPHABET]
    order = manifest.plane_order.index(PlaneKind.ALPHABET)
    if offset or content != total or any(t.plane_elements[order] != alphabet.element_count
                                         for t in manifest.terminals):
        raise SchemaError("the ALPHABET plane must lead the region whole and unpadded in "
                          "every terminal to be shared")
    region = memoryview(art.plane_region)
    table = bytes(region[:total])
    stripped = _respell(manifest, region[total:], 0, hashlib.sha256(b"").digest(),
                        alphabet.content_digest)
    return stripped, alphabet.content_digest.hex(), table


def stored_unit(blob, body, tables, *, observed_wire: ObservedWire | None = None):
    """Move a WINDOW table into the checkpoint before framing the member."""
    if tables is None or body is not BodyKind.WINDOW:
        if observed_wire is not None:
            _observed_digest(blob, observed_wire)
        return blob
    stripped, key, table = strip_shared_alphabet(blob, observed_wire=observed_wire)
    tables[key] = table
    return stripped


def hydrate_shared_alphabet(blob: bytes, tables: "Mapping[str, bytes]", table_bytes) -> bytes:
    """The self-contained artifact a shared ``blob`` came from. Return an inline blob unchanged.

    ``table_bytes(manifest)`` is the unit's table length (``unit_codec.window_table_bytes``):
    a table of another length is refused before a byte is written.
    """
    art = _complete(blob)
    digest = art.manifest.shared_alphabet_sha256
    if digest is None:
        return blob
    table = verify_table(digest, tables, table_bytes(art.manifest))
    return _respell(art.manifest, table + bytes(art.plane_region), len(table), digest, None)


def shared_tables_bytes(tables: "Mapping[str, bytes]") -> bytes:
    """The sidecar's bytes: each table once, a 1-D uint8 tensor keyed by its sha256 hex.

    A writer prices the file from these bytes before it writes them.
    """
    import numpy as np
    from safetensors.numpy import save

    for key, table in tables.items():
        _keyed(key, table)
    return save({key: np.frombuffer(bytes(tables[key]), dtype=np.uint8) for key in sorted(tables)})


def checkpoint_sidecar(tables):
    """Return the bytes to charge once and the manifest record for those bytes."""
    if not tables:
        return b"", None
    data = shared_tables_bytes(tables)
    return data, {"file": SIDECAR_NAME, "sha256": hashlib.sha256(data).hexdigest(),
                  "tables": {key: len(table) for key, table in sorted(tables.items())}}


def write_shared_tables(path, tables: "Mapping[str, bytes]") -> None:
    """Write the sidecar of ``tables`` (``shared_tables_bytes``) to ``path``."""
    with open(path, "wb") as handle:
        handle.write(shared_tables_bytes(tables))


def _open_sidecar(path):
    """The sidecar at ``path`` opened as a regular file, or ``None`` when there is none.

    A symlink, a FIFO, a directory or a device is refused by name: the open
    does not follow a final symlink, and the descriptor's own ``fstat`` must be
    a regular file, so the bytes read are the file that was checked.
    """
    try:
        fd = os.open(path, _READ_FLAGS)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno != errno.ELOOP:
            raise
        raise SchemaError(f"{path}: {SIDECAR_NAME} is a symlink; a checkpoint keeps its "
                          "shared tables in a regular file") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise SchemaError(f"{path}: {SIDECAR_NAME} is not a regular file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def sidecar_bytes(path) -> "bytes | None":
    """The bytes of the sidecar at ``path``, or ``None`` when there is none (``_open_sidecar``)."""
    handle = _open_sidecar(path)
    if handle is None:
        return None
    with handle:
        return handle.read()


def checkpoint_tables(folder) -> "Mapping[str, bytes]":
    """The verified tables of the checkpoint in ``folder``, read once per sidecar file.

    Empty when the checkpoint keeps none: its units then hold their own tables,
    and a unit that needs a shared table is refused by ``verify_table``.
    """
    handle = _open_sidecar(os.path.join(folder, SIDECAR_NAME))
    if handle is None:
        return MappingProxyType({})
    with handle:
        info = os.fstat(handle.fileno())
        key = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        if key not in _TABLES:
            _TABLES[key] = MappingProxyType(parse_shared_tables(handle.read(), folder))
        return _TABLES[key]


def checkpoint_shared_tables() -> Mapping[str, bytes]:
    """Read the shared tables for the local checkpoint vLLM is loading."""
    try:
        from vllm.config import get_current_vllm_config_or_none
    except ImportError:
        return {}
    model = getattr(getattr(get_current_vllm_config_or_none(), "model_config", None), "model", None)
    return checkpoint_tables(model) if isinstance(model, str) and os.path.isdir(model) else {}


def read_shared_tables(path) -> "dict[str, bytes]":
    """Every table of the sidecar at ``path``, each verified against the digest it is keyed by."""
    data = sidecar_bytes(path)
    if data is None:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))
    return parse_shared_tables(data, path)


def parse_shared_tables(data: bytes, where) -> "dict[str, bytes]":
    """Every table of the sidecar bytes ``data`` (read from ``where``), each held to its key."""
    import numpy as np
    from safetensors.numpy import load

    tables = {}
    for key, value in load(bytes(data)).items():
        if not _KEY.fullmatch(key) or value.dtype != np.uint8 or value.ndim != 1:
            raise SchemaError(f"{where}: {key!r} is not a 1-D uint8 table keyed by a sha256 hex")
        tables[key] = _keyed(key, value.tobytes())
    return tables


def _keyed(key: str, table) -> bytes:
    """``table`` held to the digest ``key`` names.  A sidecar names no unit, so the
    length is checked where a unit reads the table (``shared_chunks``)."""
    return verify_table(bytes.fromhex(key), {key: table}, len(table))
