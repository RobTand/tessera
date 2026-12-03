"""Strict JSON and the sha256 identities of checkpoint files and parts.

The byte layer under :mod:`tessera.serving_parts`, the exporter and the
cached-unit intake: it reads files and headers, never a tensor runtime and
never the serving stack, so a module that only stamps or proves bytes does
not import the serving plan (tessera#1588).
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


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


def unique_json_pairs(pairs):
    """Object-pairs hook refusing duplicate keys (tessera#703).

    Single home for the strict-load discipline: ``cached_unit.read_manifest``
    uses this rather than keeping its own copy, so the byte layer stays
    torch-free and every strict reader refuses the same way.
    """
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def read_serving_manifest(path: "str | Path") -> dict:
    """Load ``tessera_serving_manifest.json``, refusing duplicate keys.

    The strict counterpart to :func:`write_serving_manifest`: every reader
    of a serving manifest goes through here so a duplicate-keyed sidecar is
    refused at read instead of being admitted silently.
    """
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_json_pairs)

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


def _leaf(name: str) -> str:
    if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
        raise ValueError(f"shard must be a local filename: {name!r}")
    return name


def tensor_names(path: Path) -> set[str]:
    """Read the safetensors header without materializing its tensor payload."""
    with path.open("rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        if length > path.stat().st_size - 8:
            raise ValueError(f"invalid safetensors header length: {path}")
        header = json.loads(handle.read(length))
    return set(header) - {"__metadata__"}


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


def source_identity(source: Path, *, workers=None, digest_cache=None,
                    snapshot: SourceSnapshot | None = None) -> dict:
    """Exact whole-source identity, with the same fenced shard reuse as parts.

    Config, auxiliaries and complete header coverage are always read. Only
    shard payload hashes use the optional owning SourceDigestCache; the caller
    must retain its receipt. Parallel hashing preserves path/error order.
    """
    source = Path(source)
    tensors = source_inventory(source, snapshot=snapshot)
    files = sorted(set(tensors.values()))
    config = source / "config.json"
    if snapshot is not None:
        snapshot.watch(config)
    return {"config_sha256": sha256_file(config),
            "auxiliary_sha256": _auxiliary_sha256(source, snapshot=snapshot),
            "files": dict(zip(files, sha256_files([source / name for name in files], workers,
                digest_cache.sha256 if digest_cache is not None else None))),
            "tensors": tensors}


def _auxiliary_sha256(source: Path, *, snapshot: SourceSnapshot | None = None) -> dict:
    """The small non-tensor files every source identity binds, by name."""
    auxiliary = sorted({p for pattern in ("*.json", "*.txt", "*.jinja", "*.model")
                        for p in source.glob(pattern)})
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
    """``tensor -> shard`` for a checkpoint, the headers' word on it.

    ``source_identity``'s inventory step on its own: with an index, every
    shard it names is opened and the headers must reproduce the index exactly
    -- an index that names a tensor no shard holds, or omits one a shard
    holds, is refused here rather than discovered by the first reader to ask
    for the tensor; without an index the ``*.safetensors`` files are the
    inventory.  One home, so the exporter that stamps a part and the merge
    that proves it read the same roster.
    """
    source = Path(source)
    index_path = source / "model.safetensors.index.json"
    tensors: dict = {}
    if index_path.exists():
        if snapshot is not None:
            snapshot.watch(index_path)
        declared = json.loads(index_path.read_text())["weight_map"]
        files = sorted({_leaf(name) for name in declared.values()})
    else:
        declared = None
        files = sorted(path.name for path in source.glob("*.safetensors"))
    for name in files:
        path = source / name
        if snapshot is not None:
            snapshot.watch(path)
        for tensor in sorted(tensor_names(path)):
            if tensor in tensors:
                raise ValueError(f"source tensor appears twice: {tensor}")
            tensors[tensor] = name
    if declared is not None and tensors != declared:
        extra = sorted(set(declared) - set(tensors))
        unlisted = sorted(set(tensors) - set(declared))
        moved = sorted(t for t in set(declared) & set(tensors) if declared[t] != tensors[t])
        raise ValueError(
            "source index does not exactly cover the source tensor files: "
            f"named but held by no shard {extra[:3]}, held but unnamed "
            f"{unlisted[:3]}, in another shard than named {moved[:3]}")
    if not tensors:
        raise ValueError("source has no safetensors tensors")
    return tensors


def source_part_identity(source: Path, shards=None, *, workers=None, digest_cache=None) -> dict:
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
    auxiliary = sorted({p for pattern in ("*.json", "*.txt", "*.jinja", "*.model")
                        for p in source.glob(pattern)})
    config_path = source / "config.json"
    # Config and auxiliary first, as the serial pass evaluated them, so their
    # refusals still precede any shard's.
    config_sha256 = sha256_file(config_path) if config_path.exists() else None
    auxiliary_sha256 = {p.name: sha256_file(p) for p in auxiliary}
    digests = sha256_files([source / name for name in chosen], workers,
                           digest_cache.sha256 if digest_cache is not None else None)
    return {"schema": SOURCE_PART_SCHEMA,
            "config_sha256": config_sha256,
            "auxiliary_sha256": auxiliary_sha256,
            "files": dict(zip(chosen, digests)),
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
    Raises ``ValueError`` naming ``who`` and the field or shard at fault.
    """
    if not isinstance(stamp, dict) or stamp.get("schema") != SOURCE_PART_SCHEMA:
        found = stamp.get("schema") if isinstance(stamp, dict) else type(stamp).__name__
        raise ValueError(f"{who}: source identity is not a {SOURCE_PART_SCHEMA} stamp "
                         f"({found!r}); it was written before tessera#495, re-export it")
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
                             f"{shard} read sha256 {digest}, the source's is {whole['files'][shard]}")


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
