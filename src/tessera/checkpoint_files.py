"""Read the tensor inventory and auxiliary file names of a checkpoint."""
import json
import os
import struct
from pathlib import Path

AUXILIARY_SUFFIXES = (".json", ".txt", ".jinja", ".model")


def checkpoint_names(directory):
    return sorted(os.listdir(directory))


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
    """Read a checkpoint JSON file and reject duplicate keys."""
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_json_pairs)


def auxiliary_files(source):
    return [source / name for name in checkpoint_names(source)
            if name.endswith(AUXILIARY_SUFFIXES)]


def _leaf(name: str) -> str:
    if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
        raise ValueError(f"shard must be a local filename: {name!r}")
    return name


def wire_input_scale_key(wire: str) -> str:
    """The activation-scale tensor that sits beside a ``.wire`` / ``.wire_bytes`` tensor."""
    stem, suffix = wire.rsplit(".", 1)
    return stem + {"wire": ".input_global_scale", "wire_bytes": ".trellis_input_global_scale"}[suffix]


def tensor_header(path: Path) -> tuple[int, dict[str, dict]]:
    """``(payload start, header)`` of a safetensors file, read without its tensor payload.

    The header maps each tensor to ``{dtype, shape, data_offsets}``; a tensor's bytes
    are ``[start + lo, start + hi)``.  The one reader: ``tensor_names`` and the n-gram
    table both take it.
    """
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) < 8:
            raise ValueError(f"truncated safetensors header: {path}")
        length = struct.unpack("<Q", prefix)[0]
        if length > path.stat().st_size - 8:
            raise ValueError(f"invalid safetensors header length: {path}")
        header = json.loads(handle.read(length), object_pairs_hook=unique_json_pairs)
    if not isinstance(header, dict):
        raise ValueError(f"safetensors header is not an object: {path}")
    return 8 + length, header


def tensor_names(path: Path) -> set[str]:
    """Read the safetensors header without materializing its tensor payload."""
    return set(tensor_header(path)[1]) - {"__metadata__"}


def source_inventory(source: Path, *, snapshot=None, read_names=tensor_names) -> dict:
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
        declared = read_serving_manifest(index_path)["weight_map"]
        files = sorted({_leaf(name) for name in declared.values()})
    else:
        declared = None
        files = [name for name in checkpoint_names(source) if name.endswith(".safetensors")]
    for name in files:
        path = source / name
        if snapshot is not None:
            snapshot.watch(path)
        for tensor in sorted(read_names(path)):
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
