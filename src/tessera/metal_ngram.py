"""The n-gram embedding table, served from the checkpoint's own bytes by ``mmap`` (tessera#2567).

Qwen4's n-gram (PLE) table is 160 million BF16 rows of 128, 41 GB across 128 shards.  A token reads
a handful of rows, so the table stays on the host: each shard is a read-only view into the
checkpoint file and the OS pages in what a lookup touches.  The table is 0 B GPU-resident.

A shard is addressed by its own header byte range, so a file that also holds other tensors (a
mixed shard) is read the same way as a file that holds only n-gram shards.  Only NumPy and the
safetensors header reader load: no ``mlx``, no ``torch``.
"""
from __future__ import annotations

import mmap
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .checkpoint_files import _leaf, tensor_header
from .errors import GrammarError

_BF16_BYTES = 2


class NgramTable:
    """``rows`` BF16 rows of ``dim`` in shard order, as ``uint16`` bits, read through ``mmap``.

    ``shards`` is ``(tensor name, file, byte offset of its payload, (rows, dim))`` per shard.
    A table owns its maps: use it as a context manager, or ``close`` it.
    """

    def __init__(self, shards: "Sequence[tuple[str, Path, int, tuple[int, int]]]"):
        self._maps: "dict[Path, mmap.mmap]" = {}
        self._views: "list[np.ndarray]" = []
        try:
            for name, path, start, (rows, dim) in shards:
                if rows < 1 or dim < 1 or (self._views and (rows, dim) != self._views[0].shape):
                    raise GrammarError(f"{name}: shape [{rows}, {dim}] is not the table's [r, dim] "
                                       f"{list(self._views[0].shape) if self._views else 'with r, dim > 0'}")
                if path not in self._maps:
                    with path.open("rb") as handle:
                        try:
                            self._maps[path] = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
                        except ValueError as exc:
                            raise GrammarError(f"{name}: cannot map {path}: {exc}") from exc
                    advice = getattr(mmap, "MADV_RANDOM", None)
                    if advice is not None and hasattr(self._maps[path], "madvise"):
                        self._maps[path].madvise(advice)
                if start < 0 or start + rows * dim * _BF16_BYTES > len(self._maps[path]):
                    raise GrammarError(f"{name}: bytes [{start}, {start + rows * dim * _BF16_BYTES}) lie outside {path.name} "
                                       f"({len(self._maps[path])} B)")
                self._views.append(np.frombuffer(self._maps[path], np.uint16, rows * dim, start).reshape(rows, dim))
        except BaseException:
            self.close()
            raise
        if not self._views:
            raise GrammarError("shards: an n-gram table holds at least one shard")
        self.shard_rows, self.dim = self._views[0].shape
        self.num_shards = len(self._views)
        self.rows = self.shard_rows * self.num_shards
        self.files = tuple(self._maps)

    def __enter__(self) -> "NgramTable":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """Release the views, then the maps; safe to call twice."""
        self._views.clear()
        for mm in self._maps.values():
            mm.close()
        self._maps.clear()

    def gather(self, global_rows: np.ndarray) -> np.ndarray:
        """``uint16 [*global_rows.shape, dim]``: the BF16 bits of each global row.

        Rows are read sorted and once each, shard by shard.  A row outside ``0..rows-1`` is
        refused before any byte is read.
        """
        if not self._views:
            raise GrammarError("global_rows: the table is closed")
        rows = np.asarray(global_rows)
        if rows.dtype.kind not in "iu":
            raise GrammarError(f"global_rows: expected an integer array, got {rows.dtype}")
        flat = rows.reshape(-1)
        if flat.size and not 0 <= int(flat.min()) <= int(flat.max()) < self.rows:
            raise GrammarError(f"global_rows: every row must be in 0..{self.rows - 1}, "
                               f"got {int(flat.min())}..{int(flat.max())}")
        unique, inverse = np.unique(flat.astype(np.int64), return_inverse=True)
        shard, local = np.divmod(unique, self.shard_rows)
        bounds = np.searchsorted(shard, np.arange(self.num_shards + 1))
        out = np.empty((unique.size, self.dim), np.uint16)
        for s, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
            if hi > lo:
                out[lo:hi] = self._views[s][local[lo:hi]]
        return out[inverse.reshape(-1)].reshape(*rows.shape, self.dim)


def _entry(name: str, shard: str, tensors: dict, expected_dim: "int | None") -> "tuple[int, tuple[int, int]]":
    """``(lo, (rows, dim))`` of one BF16 ``[r, dim]`` tensor, refusing by name what is not one."""
    entry = tensors.get(name)
    if not isinstance(entry, dict) or "data_offsets" not in entry:
        raise GrammarError(f"{name}: not a tensor of {shard}")
    shape, offsets = entry.get("shape"), entry["data_offsets"]
    if entry.get("dtype") != "BF16":
        raise GrammarError(f"{name}: dtype {entry.get('dtype')!r} is not BF16")
    if not (isinstance(shape, list) and len(shape) == 2 and all(type(v) is int and v > 0 for v in shape)):
        raise GrammarError(f"{name}: shape {shape!r} is not [r, dim] with r, dim > 0")
    if expected_dim is not None and shape[1] != expected_dim:
        raise GrammarError(f"{name}: dim {shape[1]} is not {expected_dim}")
    if not (isinstance(offsets, list) and len(offsets) == 2 and all(type(v) is int for v in offsets)):
        raise GrammarError(f"{name}: data_offsets {offsets!r} is not [lo, hi]")
    lo, hi = offsets
    if not 0 <= lo <= hi or hi - lo != shape[0] * shape[1] * _BF16_BYTES:
        raise GrammarError(f"{name}: data_offsets {offsets} do not hold a BF16 {shape} tensor")
    return lo, (shape[0], shape[1])


def table_from_checkpoint(checkpoint: Path, ple_shards: "Sequence[tuple[str, str]]", *,
                          expected_dim: "int | None",
                          header: Callable[[Path], "tuple[int, dict]"] = tensor_header) -> NgramTable:
    """The table of ``(tensor, shard file)`` pairs in shard order ``0..S-1``, each file's header read once."""
    if not ple_shards or len({name for name, _ in ple_shards}) != len(ple_shards):
        raise GrammarError("ple_shards: expected at least one shard, each tensor named once")
    headers: "dict[Path, tuple[int, dict]]" = {}
    shards = []
    for name, shard in ple_shards:
        path = Path(checkpoint) / _leaf(shard)
        if path not in headers:
            headers[path] = header(path)
        base, tensors = headers[path]
        lo, shape = _entry(name, shard, tensors, expected_dim)
        shards.append((name, path, base + lo, shape))
    return NgramTable(shards)
