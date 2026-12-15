"""Strict JSON and the sha256 identities of checkpoint files and parts.

The byte layer under :mod:`tessera.serving_parts`, the exporter and the
cached-unit intake: it reads files and headers, never a tensor runtime and
never the serving stack, so a module that only stamps or proves bytes does
not import the serving plan (tessera#1588).
"""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import math
import os
import re
import stat
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from tempfile import TemporaryDirectory
from pathlib import Path

from .checkpoint_files import (
    _leaf, auxiliary_files, checkpoint_names, read_serving_manifest as read_serving_manifest,
    source_inventory as inventory_files, tensor_header, tensor_names, unique_json_pairs as unique_json_pairs,
)


def write_serving_manifest(path: Path, manifest: dict) -> None:
    """Write compact UTF-8 JSON, preserving the manifest's insertion order.

    This is a serialization choice for new artifacts, not a canonical identity:
    file bindings still hash the bytes on disk. Never reserialize an already
    bound artifact just to change its whitespace.
    """
    path.write_bytes(json.dumps(manifest, separators=(",", ":")).encode("utf-8"))


def require_json(value, what: str) -> None:
    """Refuse ``value`` unless :func:`write_serving_manifest` can serialize it.

    A driver calls this on a record it will write at the end of a long run,
    so a non-JSON value (an argparse ``Path``, say) refuses in seconds and by
    its key, not after the encode. Raises ``ValueError`` naming ``what`` and
    the dotted key of the first offending value.
    """
    try:
        json.dumps(value, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what} is not JSON: {_first_non_json(value, what) or exc}") from exc


def _first_non_json(value, where):
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, (str, int, float, bool)) and key is not None:
                return f"{where} has a {type(key).__name__} key"
            found = _first_non_json(item, f"{where}.{key}")
            if found:
                return found
        return None
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found = _first_non_json(item, f"{where}[{index}]")
            if found:
                return found
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return None
    return f"{where} is {type(value).__name__}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _affinity_cpus() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def sha256_files(paths, workers=None, hash_file=None) -> list:
    """:func:`sha256_file` of each path, in the order given.

    Runs one file per thread, at most ``workers`` at a time (the CPUs this
    process may run on when ``None``); ``hashlib`` and file reads release the
    GIL, so a multi-shard pass is bounded by cores rather than by one core
    (tessera#499). The result is what the serial loop returns, and a refusal
    is the one the serial loop would raise first: results are collected in
    ``paths`` order, so an earlier file's exception surfaces before a later
    file's. ``workers=1`` is the serial loop itself. ``hash_file`` replaces
    :func:`sha256_file` per path, e.g. a source digest cache's lookup.
    """
    paths = list(paths)
    hash_file = hash_file or sha256_file
    workers = min(len(paths), workers if workers is not None else _affinity_cpus())
    if workers <= 1:
        return [hash_file(path) for path in paths]
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="source-sha256") as pool:
        futures = [pool.submit(hash_file, path) for path in paths]
        try:
            return [future.result() for future in futures]
        finally:
            for future in futures:
                future.cancel()

class _HashAhead:
    """:func:`sha256_file` of known paths, started ahead on a bounded thread pool.

    :meth:`sha256` takes one path's digest at the point the serial loop hashed
    it, re-raising that file's exception there, so a check that reads digests
    one at a time still refuses the file it refused serially (tessera#499). A
    path that was not started ahead is hashed on the spot. Leaving the block
    cancels hashes that have not started and waits for running ones.
    """

    def __init__(self, paths, workers=None):
        paths = list(dict.fromkeys(paths))
        workers = min(len(paths), workers if workers is not None else _affinity_cpus())
        self._pool = (ThreadPoolExecutor(max_workers=workers, thread_name_prefix="output-sha256")
                      if workers > 1 else None)
        self._futures = ({path: self._pool.submit(sha256_file, path) for path in paths}
                         if self._pool is not None else {})

    def sha256(self, path: Path) -> str:
        future = self._futures.pop(path, None)
        return future.result() if future is not None else sha256_file(path)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
        return False


class SourceSnapshot:
    """Keep source file identities stable from hashing through consumption."""

    def __init__(self, source: Path, fingerprint):
        self._source = source
        self._fingerprint = fingerprint
        self._directory = self._directory_identity()
        self._files = {}

    def _directory_identity(self):
        status = self._source.stat()
        return status.st_dev, status.st_ino, status.st_mtime_ns, status.st_ctime_ns

    def watch(self, path: Path) -> None:
        if path not in self._files:
            self._files[path] = self._fingerprint(path)

    def require_unchanged(self) -> None:
        path = self._source
        try:
            if self._directory_identity() != self._directory:
                raise ValueError(f"source changed during export: {path}")
            for path, expected in self._files.items():
                if self._fingerprint(path) != expected:
                    raise ValueError(f"source changed during export: {path}")
        except OSError as exc:
            raise ValueError(f"source changed during export: {path}") from exc


#: ``file_digest`` of a source stamp whose ``files`` are shard sizes, not sha256s
#: (tessera#3157): what an internal export binds. A stamp without the key is sha256.
SIZE_STAMP = "st_size"


def file_size(path: Path) -> int:
    """The size of the regular file at ``path``; anything else is refused by name."""
    status = os.stat(path)
    if not stat.S_ISREG(status.st_mode):
        raise ValueError(f"{path}: not a regular file")
    return status.st_size


#: Bits per element of each safetensors dtype (the dtypes ``safe_open`` reads).
_SAFETENSORS_BITS = {"BOOL": 8, "U8": 8, "I8": 8, "F8_E5M2": 8, "F8_E4M3": 8, "F8_E8M0": 8,
                     "U16": 16, "I16": 16, "F16": 16, "BF16": 16, "U32": 32, "I32": 32, "F32": 32,
                     "U64": 64, "I64": 64, "F64": 64, "C64": 64, "F4": 4, "F6_E2M3": 6, "F6_E3M2": 6}


def safetensors_names(path: Path) -> set:
    """The tensor names of a safetensors file whose header describes its bytes exactly.

    The checks ``safe_open`` makes, on the header alone (tessera#3157): every
    entry has exactly a known dtype, a non-negative integer shape and
    ``[begin, end]`` offsets that hold exactly the bytes of that shape, and the
    entries tile the payload from its first byte to the end of the file with
    no gap and no overlap. A duplicate key is refused as ``tensor_header``
    refuses it. Refuses by path and name; reads no tensor byte.
    """
    start, header = tensor_header(path)
    spans = []
    for name, entry in header.items():
        if name == "__metadata__":
            if not isinstance(entry, dict) or any(not isinstance(v, str) for v in entry.values()):
                raise ValueError(f"{path}: __metadata__ must map strings to strings")
            continue
        if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "data_offsets"}:
            raise ValueError(f"{path}: {name}: a tensor entry holds exactly dtype, shape and data_offsets")
        dtype, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
        if (not isinstance(dtype, str) or dtype not in _SAFETENSORS_BITS
                or not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape)
                or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(n) is not int for n in offsets) or not 0 <= offsets[0] <= offsets[1]):
            raise ValueError(f"{path}: {name}: malformed safetensors entry {entry!r}")
        bits = math.prod(shape) * _SAFETENSORS_BITS[dtype]
        if bits % 8 or offsets[1] - offsets[0] != bits // 8:
            raise ValueError(f"{path}: {name}: data_offsets hold {offsets[1] - offsets[0]} bytes and "
                             f"its {dtype} shape {shape} needs {bits / 8:g}")
        spans.append((offsets[0], offsets[1], name))
    cursor = 0
    for begin, end, name in sorted(spans):
        if begin != cursor:
            raise ValueError(f"{path}: {name}: tensor bytes start at {begin}, not at {cursor}; "
                             "a safetensors payload has no gap and no overlap")
        cursor = end
    if start + cursor != os.stat(path).st_size:
        raise ValueError(f"{path}: the tensors end at byte {start + cursor} and the file at "
                         f"{os.stat(path).st_size}")
    return {name for _, _, name in spans}


def stamps_sha256(identity: dict) -> bool:
    """Whether a source identity binds its shards by sha256 (no ``file_digest``) or by size."""
    mode = identity.get("file_digest", "sha256")
    if mode not in ("sha256", SIZE_STAMP):
        raise ValueError(f"source identity file_digest {mode!r} is neither sha256 nor {SIZE_STAMP}")
    return mode == "sha256"


def _shard_stamps(paths, workers, digest_cache, verify_digests) -> dict:
    """``files`` and, for a size stamp, its ``file_digest`` marker, for ``paths`` in order."""
    if not verify_digests:
        return {"files": {path.name: file_size(path) for path in paths}, "file_digest": SIZE_STAMP}
    return {"files": dict(zip((path.name for path in paths), sha256_files(
        paths, workers, digest_cache.sha256 if digest_cache is not None else None)))}


def bound_by_size(identity: dict, source: Path) -> dict:
    """``identity`` with its shards stamped by size: the form a cache bound by size records."""
    return {**identity, **_shard_stamps([Path(source) / name for name in identity["files"]],
                                        None, None, False)}


def source_identity(source: Path, *, workers=None, digest_cache=None,
                    snapshot: SourceSnapshot | None = None, verify_digests: bool = True) -> dict:
    """Exact whole-source identity, with the same fenced shard reuse as parts.

    Config, auxiliaries and complete header coverage are always read. Only
    shard payload hashes use the optional owning SourceDigestCache; the caller
    must retain its receipt. Parallel hashing preserves path/error order.
    ``verify_digests=False`` binds each shard by its size and reads no payload
    (``SIZE_STAMP``, tessera#3157).
    """
    source = Path(source)
    tensors = source_inventory(source, snapshot=snapshot)
    files = sorted(set(tensors.values()))
    config = source / "config.json"
    if snapshot is not None:
        snapshot.watch(config)
    return {"config_sha256": sha256_file(config),
            "auxiliary_sha256": _auxiliary_sha256(source, snapshot=snapshot),
            **_shard_stamps([source / name for name in files], workers, digest_cache, verify_digests),
            "tensors": tensors}


def _auxiliary_sha256(source: Path, *, snapshot: SourceSnapshot | None = None) -> dict:
    """The small non-tensor files every source identity binds, by name."""
    auxiliary = auxiliary_files(source)
    if snapshot is not None:
        for path in auxiliary:
            snapshot.watch(path)
    return {p.name: sha256_file(p) for p in auxiliary}


#: The :func:`source_identity` fields that bind a checkpoint's configuration
#: and tensor roster without reading a shard payload (tessera#523).
SOURCE_ROSTER_FIELDS = ("config_sha256", "auxiliary_sha256", "tensors")


def source_roster_identity(source: Path) -> dict:
    """:func:`source_identity` restricted to :data:`SOURCE_ROSTER_FIELDS`.

    Reads the safetensors headers, ``config.json`` and the auxiliary files,
    never the tensor payloads, so it costs seconds where the whole identity
    reads the entire checkpoint.  Use it where every decision depends only on
    names, shapes and configuration -- the planner's carried-projection check
    -- and leave byte binding to the checks that read the bytes: the
    partition stamps and their merge, and the cached-unit intake.  A source
    with no ``config.json`` records ``config_sha256: None``, which never
    equals a whole identity's digest.
    """
    source = Path(source)
    tensors = source_inventory(source)
    config_path = source / "config.json"
    return {"config_sha256": sha256_file(config_path) if config_path.exists() else None,
            "auxiliary_sha256": _auxiliary_sha256(source),
            "tensors": tensors}

#: The block a shard-split part stamps for the checkpoint it was cut from
#: (``tessera_config.json`` ``source``, written by
#: ``tessera.export.export_checkpoint_streaming``; tessera#300), and the
#: ``source`` a serving part stamps in ``export_partition.identity``
#: (tessera#495): ``source_identity``'s binding restricted to the shards the
#: part read, so both merges (``experiments/merge_tessera_parts.py`` and
#: ``merge_serving_parts``) prove their parts against one pass over
#: ``--source`` rather than every part re-hashing the whole checkpoint.
SOURCE_PART_SCHEMA = "tessera.source-part.v1"


def source_inventory(source: Path, *, snapshot: SourceSnapshot | None = None) -> dict:
    return inventory_files(source, snapshot=snapshot, read_names=tensor_names)


def source_part_identity(source: Path, shards=None, *, workers=None, digest_cache=None,
                         verify_digests: bool = True) -> dict:
    """``source_identity`` for a part that read only ``shards``.

    The same binding under the same field names -- ``config_sha256``,
    ``auxiliary_sha256``, ``tensors`` (the whole inventory, so two parts of
    one checkpoint stamp the same roster) and ``files`` -- with ``files``
    hashed for the shards the part read, every shard when ``shards`` is
    ``None``.  A part's stamp therefore costs one pass over its own input,
    and the merge's one pass over the whole source proves every part's entry
    against the checkpoint it publishes for.  Two deliberate differences from
    ``source_identity``: the block names its ``schema``, and a source with no
    ``config.json`` records ``config_sha256: null`` instead of refusing -- the
    streaming exporter takes bare shard directories -- which is proved against
    the merge's ``--source`` like every other field, since a recorded absence
    and a present file do not compare equal.  A ``shards`` entry that names no
    shard of the source is refused: a filter over absent shards is a mistyped
    range, not an empty part.

    The chosen shards are hashed concurrently by :func:`sha256_files`
    (``workers`` as there); the document and the order of its refusals are
    the serial pass's. ``digest_cache`` (a
    :class:`tessera.source_digest_cache.SourceDigestCache`) serves the shard
    digests only -- never config or auxiliary files -- and the document is the
    same as a fresh pass's; the caller records the cache's receipt.
    ``verify_digests=False`` stamps each chosen shard's size and reads no
    payload, as :func:`source_identity` does (tessera#3157).
    """
    source = Path(source)
    tensors = source_inventory(source)
    files = sorted(set(tensors.values()))
    if shards is None:
        chosen = files
    else:
        chosen = sorted({_leaf(name) for name in shards})
        unknown = sorted(set(chosen) - set(files))
        if unknown:
            raise KeyError(f"shard_filter names absent shards: {unknown[:5]}")
        if not chosen:
            raise ValueError("shard_filter selected no shards")
    auxiliary = auxiliary_files(source)
    config_path = source / "config.json"
    # Config and auxiliary first, as the serial pass evaluated them, so their
    # refusals still precede any shard's.
    config_sha256 = sha256_file(config_path) if config_path.exists() else None
    auxiliary_sha256 = {p.name: sha256_file(p) for p in auxiliary}
    return {"schema": SOURCE_PART_SCHEMA,
            "config_sha256": config_sha256,
            "auxiliary_sha256": auxiliary_sha256,
            **_shard_stamps([source / name for name in chosen], workers, digest_cache, verify_digests),
            "tensors": tensors}


def prove_source_part(stamp, whole: dict, who: str) -> None:
    """Hold one part's source stamp to one pass over the whole source.

    ``whole`` is a whole-checkpoint identity: :func:`source_part_identity`
    with no filter, or the schema-less :func:`source_identity` a cached-unit
    manifest carries; only the fields both share are read. The stamp must be
    a ``tessera.source-part.v1`` block, its ``config_sha256``,
    ``auxiliary_sha256`` and ``tensors`` must equal the source's, and every
    shard it read must be a shard of the source with the same sha256. A
    shard of the source the stamp does not name is not this part's to prove.
    A size stamp is proved only by a size pass and a sha256 stamp only by a
    sha256 pass (tessera#3157). Raises ``ValueError`` naming ``who`` and the
    field or shard at fault.
    """
    if not isinstance(stamp, dict) or stamp.get("schema") != SOURCE_PART_SCHEMA:
        found = stamp.get("schema") if isinstance(stamp, dict) else type(stamp).__name__
        raise ValueError(f"{who}: source identity is not a {SOURCE_PART_SCHEMA} stamp "
                         f"({found!r}); it was written before tessera#495, re-export it")
    modes = ["sha256" if stamps_sha256(identity) else "size" for identity in (stamp, whole)]
    if modes[0] != modes[1]:
        raise ValueError(f"{who}: the source stamp binds shards by {modes[0]} and "
                         f"the source pass by {modes[1]}; neither proves the other")
    for field in ("config_sha256", "auxiliary_sha256"):
        if stamp.get(field) != whole.get(field):
            raise ValueError(f"{who}: source identity changed since partition export: "
                             f"stamped {field} {stamp.get(field)!r}, source {whole.get(field)!r}")
    if stamp.get("tensors") != whole.get("tensors"):
        mine, theirs = stamp.get("tensors") or {}, whole.get("tensors") or {}
        moved = sorted(t for t in set(mine) & set(theirs) if mine[t] != theirs[t])
        raise ValueError(f"{who}: source identity changed since partition export: tensor "
                         f"inventory differs: only stamped {sorted(set(mine) - set(theirs))[:3]}, "
                         f"only in source {sorted(set(theirs) - set(mine))[:3]}, "
                         f"in another shard {moved[:3]}")
    files = stamp.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError(f"{who}: source identity stamps no shards")
    for shard, digest in sorted(files.items()):
        if shard not in whole["files"]:
            raise ValueError(f"{who}: source identity names shard {shard}, "
                             f"which the source does not hold")
        if digest != whole["files"][shard]:
            raise ValueError(f"{who}: source identity changed since partition export: "
                             f"{shard} read {modes[0]} {digest}, the source's is {whole['files'][shard]}")


#: The block an exporter stamps for the shards it WROTE (``tessera_config.json``
#: ``output``; tessera#337).  ``source`` says which checkpoint's bytes went in;
#: it cannot say which bytes came out, and that is the whole of #337: a retry
#: into a completed output directory overwrote shards one at a time, so a run
#: that stopped part way left new shards beside the previous run's index,
#: config and source seal -- valid replacement blobs for the same named unit at
#: the same rung and shape, which every name-, header- and manifest-shaped
#: check in the merge accepts.  The serving-part path already binds its output
#: (``export_partition.output_sha256``, verified in :func:`merge_serving_parts`
#: before a byte is copied); this is the same binding for the legacy parts,
#: under a schema so a future spelling is refused rather than misread.
OUTPUT_PART_SCHEMA = "tessera.output-part.v1"


def output_part_stamp(files: dict) -> dict:
    """The ``output`` block over digests a writer already took.

    The one home of the block's shape.  The exporter hashes each shard as it
    finishes it -- while the bytes it just wrote are still warm, and so that
    the stamp is of what THIS run wrote rather than of whatever is on disk
    when the config is written -- and hands the accumulated mapping here.
    """
    return {"schema": OUTPUT_PART_SCHEMA, "files": dict(sorted(files.items()))}


def output_part_identity(out: Path, files) -> dict:
    """The same block, hashed now: what a verifier computes and compares.

    ``files`` are local shard filenames under ``out``, digested with the same
    :func:`sha256_file` the serving path and the source stamp use, so there is
    one digest of a checkpoint file in this tree rather than three.  A merge
    that wants to name the shard that differs hashes shard by shard against
    the stamped mapping instead of comparing two whole blocks.
    """
    out = Path(out)
    return output_part_stamp({name: sha256_file(out / _leaf(name)) for name in files})


CHECKPOINT_SIDECAR_NAMES = ("config.json", "tessera_serving_manifest.json")
_WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".pqcb")
_MODEL_EXCLUDED = {"shipcard.json", "quant_config.json", "serve_manifest.json",
                   "README.md", "allocation-map.png", "byte-budget.png"}
_CENSUS_EVIDENCE = re.compile(r"shipcard\.route-census-[0-9a-f]{64}\.json(?:\.tmp[^/]*)?")
_WEIGHT_MANIFEST = "weight_content_manifest.json"
_LOAD_CONFIG_NAMES = ("config.json", "tokenizer_config.json", "generation_config.json",
                      "processor_config.json", "preprocessor_config.json")
_CONFIG_MAX_BYTES = 16 << 20
_MANIFEST_MAX_BYTES = 128 << 20
_HASH_METADATA = dict.fromkeys(("quant_config.json", _WEIGHT_MANIFEST), _MANIFEST_MAX_BYTES)
_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_CENSUS_LOAD_LOCATION = "Set TESSERA_CENSUS_LOAD_VIEW_DIR to a protected writable directory, or mount the checkpoint read-only."


def _require_metadata_size(name, size, limit):
    if size > limit:
        raise ValueError(f"{name} exceeds {limit >> 20} MiB")


def _read_checkpoint_metadata(fh, name, limit):
    raw = fh.read(limit + 1)
    _require_metadata_size(name, len(raw), limit)
    return raw


def checkpoint_sidecar_bytes(checkpoint):
    def read(name, limit, *, missing_ok):
        try:
            fd = os.open(os.path.join(checkpoint, name), _READ_FLAGS)
        except FileNotFoundError:
            if missing_ok:
                return None
            raise
        with os.fdopen(fd, "rb") as fh:
            info = os.fstat(fh.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"checkpoint sidecar must be a regular file: {name}")
            _require_metadata_size(name, info.st_size, limit)
            return _read_checkpoint_metadata(fh, name, limit)

    config, manifest = CHECKPOINT_SIDECAR_NAMES
    return {config: read(config, _CONFIG_MAX_BYTES, missing_ok=False),
            manifest: read(manifest, _MANIFEST_MAX_BYTES, missing_ok=True)}


def checkpoint_sidecar_digests(data):
    return {name: hashlib.sha256(raw).hexdigest() if raw is not None else None
            for name, raw in data.items()}


def _file_stamp(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _require_protected_path_chain(path, *, as_parent=False):
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"load path must be absolute and use real directories: {path}. {_CENSUS_LOAD_LOCATION}")
    trusted = {0, os.geteuid()}
    sticky_parent = False
    for component in (*reversed(path.parents), path):
        info = component.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"load path must use real directories at {component}. {_CENSUS_LOAD_LOCATION}")
        shared = bool(info.st_mode & 0o022)
        if (sticky_parent and info.st_uid not in trusted) or (
            (component != path or as_parent)
            and (info.st_uid not in trusted or (shared and not info.st_mode & stat.S_ISVTX))
        ):
            raise ValueError(f"load path permits an unsafe rename at {component}. {_CENSUS_LOAD_LOCATION}")
        sticky_parent = shared


def _is_read_only_mount(path, fd):
    if not os.fstatvfs(fd).f_flag & os.ST_RDONLY:
        return False
    if not sys.platform.startswith("linux"):
        return os.path.ismount(path)
    escaped = re.sub(rb"[\\ \t\n]", lambda m: b"\\%03o" % m[0][0], os.fsencode(path))
    with open("/proc/self/mountinfo", "rb") as mounts:
        return any(line.split(b" ", 5)[4] == escaped for line in mounts)


def _copy_load_file(reader, path, size):
    with path.open("xb") as writer:
        try:
            fcntl.ioctl(writer.fileno(), getattr(fcntl, "FICLONE", 0x40049409), reader.fileno())
        except OSError as exc:
            if exc.errno not in {errno.EOPNOTSUPP, errno.EXDEV, errno.EINVAL, errno.ENOSYS, errno.ENOTTY}:
                raise
            remaining = size
            while remaining:
                block = reader.read(min(remaining, 1024 * 1024))
                if not block:
                    return False
                writer.write(block)
                remaining -= len(block)
            if reader.read(1):
                return False
    path.chmod(0o400)
    return path.stat().st_size == size


def _checkpoint_scan(root, *, hash_files=False, stage=None, load_configs=_LOAD_CONFIG_NAMES):
    """Enumerate the load files under a caller-supplied checkpoint directory."""
    stamps, files, metadata = {}, {}, {}

    def visit(fd, prefix):
        stamps[prefix] = _file_stamp(os.fstat(fd))
        for name in checkpoint_names(fd):
            rel = prefix + name
            suffix = name.removeprefix("shipcard.json.tmp")
            if not prefix and suffix != name and suffix.isalnum() and suffix[-1].isdigit():
                raise ValueError(f"incomplete shipcard publication: {rel}")
            st = os.stat(name, dir_fd=fd, follow_symlinks=False)
            top_level_file = not prefix and (
                name in _HASH_METADATA or name.endswith(_WEIGHT_SUFFIXES)
            )
            if stat.S_ISDIR(st.st_mode) and not top_level_file:
                if stage is not None:
                    (stage / rel).mkdir()
                child = os.open(name, _DIRECTORY_FLAGS, dir_fd=fd)
                try:
                    visit(child, rel + "/")
                finally:
                    os.close(child)
                continue
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"checkpoint entry must be a regular file or directory: {rel}")
            if prefix and name.endswith(_WEIGHT_SUFFIXES):
                raise ValueError(f"nested checkpoint weight container: {rel}")
            if not prefix and not name.endswith(_WEIGHT_SUFFIXES) and (
                name == "shipcard.json" or _CENSUS_EVIDENCE.fullmatch(name)
            ):
                continue
            limit = _CONFIG_MAX_BYTES if rel in load_configs else _HASH_METADATA.get(rel)
            size_limit = _MANIFEST_MAX_BYTES if rel == CHECKPOINT_SIDECAR_NAMES[1] else limit
            if size_limit is not None:
                _require_metadata_size(rel, st.st_size, size_limit)
            stamp = stamps[rel] = _file_stamp(st)
            if stage is not None or hash_files:
                with os.fdopen(os.open(name, _READ_FLAGS, dir_fd=fd), "rb") as fh:
                    if _file_stamp(os.fstat(fh.fileno())) != stamp:
                        raise ValueError(f"checkpoint file changed while opening: {rel}")
                    if stage is not None:
                        if (not _copy_load_file(fh, stage / rel, st.st_size)
                                or _file_stamp(os.fstat(fh.fileno())) != stamp):
                            raise ValueError(f"checkpoint file changed while copying: {rel}")
                        continue
                    digest = hashlib.sha256()
                    if limit is not None:
                        metadata[rel] = _read_checkpoint_metadata(fh, rel, limit)
                        digest.update(metadata[rel])
                    else:
                        for block in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                            digest.update(block)
                    if fh.tell() != st.st_size or _file_stamp(os.fstat(fh.fileno())) != stamp:
                        raise ValueError(f"checkpoint file changed while hashing: {rel}")
                files[rel] = {"bytes": st.st_size, "sha256": digest.hexdigest()}

    fd = os.dup(root) if isinstance(root, int) else os.open(root, _DIRECTORY_FLAGS)
    try:
        visit(fd, "")
    finally:
        os.close(fd)
    return stamps, files, metadata


def _require_same_checkpoint(before, after):
    for name in sorted(before.keys() | after.keys()):
        if before.get(name) != after.get(name):
            raise ValueError(f"checkpoint changed during census: {name or 'model directory'}")


def _read_checkpoint_json(raw):
    def invalid_constant(token):
        raise ValueError(f"invalid checkpoint JSON constant: {token}")

    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_json_pairs,
                      parse_constant=invalid_constant)


def _check_load_config(files, metadata, load_configs):
    for rel in files:
        name = Path(rel)
        if name.match("config.*.json") or name.match("adapter_config*.json"):
            raise ValueError(f"checkpoint load override is forbidden: {rel}")

    def external_class(value):
        if isinstance(value, (list, dict)):
            return any(map(external_class, value.values() if isinstance(value, dict) else value))
        return isinstance(value, str) and "--" in value

    def check(value, directory):
        if isinstance(value, list):
            for item in value:
                check(item, directory)
        if isinstance(value, dict):
            for key, item in value.items():
                if (key == "configuration_files"
                        or key in {"base_model_name_or_path", "hf_config_path", "model_weights",
                                   "speculative_config", "speculators_config"} and item is not None
                        or key == "auto_map" and external_class(item)):
                    raise ValueError(f"checkpoint load override is forbidden: {key}")
                if key in {"tokenizer_file", "vocab_file"} and item is not None:
                    if not isinstance(item, str) or (directory / item).as_posix() not in files:
                        raise ValueError(f"checkpoint load override is forbidden: {key}")
                check(item, directory)

    for name in load_configs:
        if name in metadata:
            check(_read_checkpoint_json(metadata[name]), Path(name).parent)


def parse_census_manifest(raw):
    """Check the serving manifest against the PrismaQuant snapshot rules."""
    def integer(value, minimum):
        return type(value) is int and value >= minimum

    name = CHECKPOINT_SIDECAR_NAMES[1]
    try:
        if raw is None:
            raise ValueError("missing file")
        manifest = _read_checkpoint_json(raw)
        modules = manifest.get("modules") if isinstance(manifest, dict) else None
        if not isinstance(modules, dict) or not modules:
            raise ValueError("expected a non-empty modules mapping")

        spans = {}
        encoded_params = wire_bytes = 0
        for module, entry in modules.items():
            roles = entry.get("roles") if isinstance(entry, dict) else None
            if not isinstance(roles, list) or not roles:
                raise ValueError(f"module {module!r} must have roles")
            for role in roles:
                tensor = role.get("tensor") if isinstance(role, dict) else None
                if not isinstance(tensor, str) or not tensor.strip():
                    raise ValueError(f"module {module!r} has a role without a tensor name")
                rows, cols, size = (role.get(key) for key in ("rows", "cols", "wire_bytes"))
                if not all(integer(value, 1) for value in (rows, cols, size)):
                    raise ValueError(f"role {tensor!r} must have positive rows, cols and wire_bytes")
                start, padding, source = (role.get(key) for key in ("row_offset", "padding_rows", "source_rows"))
                sliced = any(value is not None for value in (start, padding, source))
                start = 0 if start is None else start
                padding = 0 if padding is None else padding
                if not integer(start, 0) or not integer(padding, 0) or padding >= rows:
                    raise ValueError(f"role {tensor!r} has invalid slice metadata")
                if (source is not None or start or padding) and not integer(source, 1):
                    raise ValueError(f"role {tensor!r} requires positive source_rows")
                grid = role.get("grid", entry.get("grid"))
                q256 = role.get("q256", entry.get("q256"))
                if grid is not None and (not isinstance(grid, str) or not grid.strip()):
                    raise ValueError(f"role {tensor!r} has invalid grid")
                if q256 is not None and not integer(q256, 1):
                    raise ValueError(f"role {tensor!r} has invalid q256")
                spans.setdefault(tensor, []).append((start, start + rows - padding, cols, source, sliced))
                encoded_params += rows * cols
                wire_bytes += size

        for tensor, slices in spans.items():
            _, _, cols, source, sliced = slices[0]
            if len(slices) > 1 and (not sliced or source is None):
                raise ValueError(f"tensor {tensor!r} requires source_rows on every slice")
            cursor = 0
            for start, end, width, source_rows, has_slice in sorted(slices, key=lambda span: span[0]):
                if (start, width, source_rows, has_slice) != (cursor, cols, source, sliced):
                    raise ValueError(f"tensor {tensor!r} has inconsistent slice coverage or shape at row {cursor}")
                cursor = end
            if source is not None and cursor != source:
                raise ValueError(f"tensor {tensor!r} covers {cursor} rows, expected {source}")
        totals = manifest.get("totals")
        if isinstance(totals, dict):
            for field, expected in (("quantized_params", encoded_params), ("wire_bytes", wire_bytes)):
                value = totals.get(field)
                if value is not None and (not integer(value, 1) or value != expected):
                    raise ValueError(f"totals.{field} disagrees with roles")
        return manifest
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc


@contextmanager
def open_census_checkpoint(model, *, weight_manifest_schema, tokenizer=None):
    """Keep the verified checkpoint load path through collection."""
    if (type(weight_manifest_schema) is not str or not weight_manifest_schema
            or weight_manifest_schema != weight_manifest_schema.strip()):
        raise ValueError("weight_manifest_schema must be a non-blank string without surrounding whitespace")
    source = Path(model).resolve(strict=True)
    with ExitStack() as stack:
        source_fd = os.open(source, _DIRECTORY_FLAGS)
        stack.callback(os.close, source_fd)
        read_only = _is_read_only_mount(source, source_fd)
        view = source
        if not read_only:
            parent = Path(os.environ.get("TESSERA_CENSUS_LOAD_VIEW_DIR")
                          or os.environ.get("PQ_LOAD_VIEW_DIR") or source.parent).absolute()
            try:
                _require_protected_path_chain(parent, as_parent=True)
                if parent.is_relative_to(source):
                    raise ValueError(f"load view parent must be outside the checkpoint. {_CENSUS_LOAD_LOCATION}")
                view = Path(stack.enter_context(TemporaryDirectory(prefix=".tessera-census-", dir=parent)))
            except OSError as exc:
                raise ValueError(f"cannot create checkpoint load view under {parent}: {exc}. {_CENSUS_LOAD_LOCATION}") from exc

        def check_load_path():
            _require_protected_path_chain(view, as_parent=not read_only)
            if read_only and not _is_read_only_mount(source, source_fd):
                raise ValueError(f"checkpoint changed during census: read-only mount {source}")

        check_load_path()
        load_configs = _LOAD_CONFIG_NAMES
        if tokenizer is not None and tokenizer.parts:
            load_configs += tuple((tokenizer / name).as_posix() for name in _LOAD_CONFIG_NAMES)
        source_stamps, _, _ = _checkpoint_scan(source_fd, load_configs=load_configs)
        if not read_only:
            staged_source, _, _ = _checkpoint_scan(source_fd, stage=view, load_configs=load_configs)
            _require_same_checkpoint(source_stamps, staged_source)
        _require_same_checkpoint(source_stamps, _checkpoint_scan(source)[0])
        view_stamps = source_stamps if read_only else _checkpoint_scan(view)[0]
        sidecar_bytes = checkpoint_sidecar_bytes(view)
        config_raw, manifest_raw = (sidecar_bytes[name] for name in CHECKPOINT_SIDECAR_NAMES)
        manifest = parse_census_manifest(manifest_raw)
        sidecars = checkpoint_sidecar_digests(sidecar_bytes)
        verify_view = _seal_census_checkpoint(view, sidecars, view_stamps, load_configs, weight_manifest_schema)
        check_load_path()

        def verify():
            check_load_path()
            identity = verify_view()
            if not read_only:
                _require_same_checkpoint(source_stamps, _checkpoint_scan(source)[0])
            check_load_path()
            return identity

        yield view, config_raw, manifest, sidecars, verify


def _seal_census_checkpoint(root, sidecars, expected_stamps, load_configs, weight_manifest_schema):
    """Return a check that publishes identity only if the load files stay intact."""
    def canonical_sha(value, *, ascii=True):
        wire = json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=ascii, allow_nan=ascii)
        return hashlib.sha256(wire.encode("utf-8")).hexdigest()

    stamps, files, metadata = _checkpoint_scan(root, hash_files=True, load_configs=load_configs)
    _require_same_checkpoint(expected_stamps, stamps)
    _require_same_checkpoint(stamps, _checkpoint_scan(root)[0])
    for name, expected in sidecars.items():
        if name not in files:
            raise ValueError(f"checkpoint is missing {name}")
        if files[name]["sha256"] != expected:
            raise ValueError(f"checkpoint sidecar changed before engine load: {name}")
    _check_load_config(files, metadata, load_configs)

    shards = {name: row for name, row in files.items() if "/" not in name and name.endswith(".safetensors")}
    if not shards:
        raise ValueError("checkpoint has no top-level .safetensors shards")
    manifest = {"schema": weight_manifest_schema, "algorithm": "sha256", "files": shards}

    # PrismaQuant shipcard.open_checkpoint_snapshot, current model scope.
    model = {"config_sha": files["config.json"]["sha256"],
             "weights": {name: row["bytes"] for name, row in shards.items()}}
    embedded = None
    if "quant_config.json" in metadata:
        quant = _read_checkpoint_json(metadata["quant_config.json"])
        if not isinstance(quant, dict):
            raise ValueError("quant_config.json must contain a JSON object")
        provenance = quant.get("provenance")
        if isinstance(provenance, dict):
            provenance.pop("artifact_inventory", None)
            embedded = provenance.get("weight_content_manifest")
        model["quant_config_sha"] = canonical_sha(quant)
    if _WEIGHT_MANIFEST in metadata:
        stored = _read_checkpoint_json(metadata[_WEIGHT_MANIFEST])
        if stored != manifest:
            raise ValueError(f"checkpoint weights differ from {_WEIGHT_MANIFEST}")
        if embedded is None:
            model["weight_content_manifest"] = stored
    if embedded is not None and embedded != manifest:
        raise ValueError("checkpoint weights differ from the embedded weight_content_manifest")
    codebooks = {name: row for name, row in files.items() if name.endswith(".pqcb")}
    if codebooks:
        model["codebooks"] = codebooks
    model["auxiliary_files"] = {
        name: row for name, row in files.items()
        if name.rsplit("/", 1)[-1] not in _MODEL_EXCLUDED
        and not _CENSUS_EVIDENCE.fullmatch(name) and not name.endswith((".safetensors", ".pqcb"))
    }

    def verify():
        _require_same_checkpoint(stamps, _checkpoint_scan(root)[0])
        current_stamps, current_files, _ = _checkpoint_scan(root, hash_files=True)
        _require_same_checkpoint(stamps, current_stamps)
        _require_same_checkpoint(files, current_files)
        _require_same_checkpoint(stamps, _checkpoint_scan(root)[0])
        return {"model_sha": canonical_sha(model),
                "weight_content_sha256": canonical_sha(manifest, ascii=False),
                "tessera_serving_manifest_sha256": files["tessera_serving_manifest.json"]["sha256"]}

    return verify
