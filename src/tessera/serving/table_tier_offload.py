"""Gather opaque byte rows from a bandwidth-ordered store on unified memory."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
import math
import os
from threading import Lock
from typing import Iterable, Mapping, Protocol

import torch

from ..tensor_storage import views_overlap
from . import host_topology, rdma_numa, tier_store
from .tier_store import ByteSlice, ByteSliceDescriptor, RdmaRemoteRamdiskTier, RdmaTransport, TierStore

_READ_BYTES = 65536


def should_offload_table_to_storage_tier(topology: host_topology.HostMemoryTopology | None = None,
                                         storage_configured: bool = False) -> bool:
    return storage_configured and not (topology or host_topology.detect_host_topology()).discrete_mapped_host


@dataclass(frozen=True)
class FileSpan:
    """A unit inside a file. The caller keeps the open file contents immutable."""

    path: str | os.PathLike
    length_bytes: int
    offset_bytes: int = 0


def _check_output(out: torch.Tensor, shape: tuple[int, ...], name: str) -> None:
    if (out.dtype != torch.uint8 or out.shape != shape or not out.is_contiguous()
            or out.is_neg() or out.is_meta):
        raise ValueError(f"{name} must be a contiguous physical torch.uint8 tensor of shape {shape}")


class PosixPreadFileTier:
    """Serve whole files or bounded file spans. Keep one read-only descriptor per path."""

    def __init__(self, units: Mapping[str, str | os.PathLike | FileSpan], *, bandwidth_bytes_per_s: float,
                 generations: Mapping[str, bytes] | None = None, name: str = "posix_pread"):
        self.name, self.bandwidth_bytes_per_s = name, float(bandwidth_bytes_per_s)
        if not math.isfinite(self.bandwidth_bytes_per_s) or self.bandwidth_bytes_per_s <= 0:
            raise ValueError("bandwidth_bytes_per_s must be positive and finite")
        self._generations = tier_store._normalize_generations(generations, units, name)
        self._lock = Lock()
        self._units = {}
        files = {}
        with ExitStack() as stack:
            for unit, source in units.items():
                path = os.fspath(source.path if isinstance(source, FileSpan) else source)
                if path not in files:
                    fd = os.open(path, os.O_RDONLY)
                    stack.callback(os.close, fd)
                    files[path] = fd, os.fstat(fd).st_size
                fd, size = files[path]
                span = source if isinstance(source, FileSpan) else FileSpan(path, size)
                offset, length = span.offset_bytes, span.length_bytes
                if (type(offset) is not int or type(length) is not int
                        or offset < 0 or length < 0 or offset + length > size):
                    raise ValueError(f"{unit}: invalid file span at {offset} of length {length} for {size} B")
                self._units[unit] = fd, offset, length
            self._files = stack.pop_all()

    def __enter__(self):
        if self._files is None:
            raise ValueError(f"{self.name} is closed")
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._files is not None:
                self._files.close()
                self._files = None

    def unit_generation(self, unit_id: str) -> bytes | None:
        return self._generations.get(unit_id)

    def serves(self, desc: ByteSliceDescriptor) -> bool:
        unit = self._units.get(desc.unit_id)
        return (self._files is not None and unit is not None and desc.offset_bytes >= 0 and desc.length_bytes >= 0
                and desc.offset_bytes + desc.length_bytes <= unit[2]
                and tier_store._generation_matches(self.unit_generation(desc.unit_id), tier_store._want_generation(desc)))

    def read_into(self, desc: ByteSliceDescriptor, out: torch.Tensor) -> None:
        _check_output(out, (desc.length_bytes,), desc.unit_id)
        tier_store._require_generation_match(self.name, desc.unit_id, self.unit_generation(desc.unit_id),
                                            tier_store._want_generation(desc))
        with self._lock:
            if self._files is None:
                raise ValueError(f"{self.name} is closed")
            if not self.serves(desc):
                raise KeyError(f"{self.name}: {desc.unit_id} span is absent")
            source, base, _ = self._units[desc.unit_id]
            fd = os.dup(source)  # A concurrent close cannot recycle this descriptor.
        try:
            cpu = out.device.type == "cpu"
            buf = out if cpu else torch.empty(min(out.numel(), _READ_BYTES), dtype=torch.uint8, device="cpu")
            view = memoryview(buf.numpy())
            done = 0
            while done < out.numel():
                block = os.pread(fd, min(_READ_BYTES, out.numel() - done), base + desc.offset_bytes + done)
                if not block:
                    raise OSError(f"{self.name}: read of {desc.unit_id} ended at {done} of {out.numel()} B")
                start = done if cpu else 0
                view[start:start + len(block)] = block
                if not cpu:
                    out[done:done + len(block)].copy_(buf[:len(block)])
                done += len(block)
        finally:
            os.close(fd)


def build_storage_tier_store(*, rdma_transports: Iterable[RdmaTransport] = (),
                             rdma_topology: rdma_numa.RdmaNumaTopology | None = None,
                             file_tiers: Iterable[PosixPreadFileTier] = (), tp_rank: int = 0,
                             tp_size: int = 1, staging_bytes: int = 1 << 20) -> TierStore:
    """Assign each transport to its rank's HCA in shard order. Omit links with no rate."""
    backends: list[tier_store.TierBackend] = list(file_tiers)
    for shard, transport in enumerate(rdma_transports):
        if rdma_topology is None:
            rdma_topology = rdma_numa.discover()
        if not rdma_topology.active_hcas:
            break
        rate = rdma_topology.hca_for(tp_rank, tp_size, shard).rate_bytes_per_s
        if rate > 0:
            if staging_bytes <= 0:
                raise ValueError("staging_bytes must be positive")
            backends.append(RdmaRemoteRamdiskTier(transport, memoryview(bytearray(staging_bytes)),
                                                 bandwidth_bytes_per_s=rate))
    return TierStore(backends)


@dataclass(frozen=True)
class TableSpec:
    unit_id: str
    num_rows: int
    row_bytes: int
    generation: bytes | None = None
    companion_unit_id: str | None = None
    companion_row_bytes: int = 0
    companion_generation: bytes | None = None

    def __post_init__(self):
        if type(self.num_rows) is not int or self.num_rows <= 0:
            raise ValueError("num_rows must be a positive integer")
        for prefix, unit, width, gen in (
            ("", self.unit_id, self.row_bytes, self.generation),
            ("companion_", self.companion_unit_id, self.companion_row_bytes, self.companion_generation),
        ):
            if prefix and unit is None:
                if type(width) is not int or width != 0 or gen is not None:
                    raise ValueError("companion fields require companion_unit_id")
                continue
            if not isinstance(unit, str) or not unit:
                raise ValueError(f"{prefix}unit_id must be a non-empty string")
            if type(width) is not int or width <= 0:
                raise ValueError(f"{prefix}row_bytes must be a positive integer")
            if gen is not None and (not isinstance(gen, bytes) or not gen):
                raise ValueError(f"{prefix}generation must be non-empty bytes")


@dataclass(frozen=True)
class GatherStats:
    requested_rows: int
    active_rows: int
    unique_rows: int
    coalesced_reads: int
    bytes_read: int
    tier_counts: Mapping[str, int]


def _runs(rows: list[int], limit: int, gap: int):
    """Yield half-open intervals in the sorted list and in the source table."""
    first = 0
    for i in range(1, len(rows)):
        if rows[i] - rows[i - 1] > gap + 1 or rows[i] - rows[first] >= limit:
            yield first, i, rows[first], rows[i - 1] + 1
            first = i
    yield first, len(rows), rows[first], rows[-1] + 1


def _scatter(data, positions, out):
    torch.index_select(data.to(out.device), 0, positions.to(out.device), out=out.view(-1, data.size(1)))


class TieredRowTable:
    """Read each distinct row once. Supply companion_out only to request both tables."""

    def __init__(self, spec: TableSpec, store: TierStore, *, max_coalesce_bytes: int = _READ_BYTES,
                 max_coalesce_gap_rows: int = 0):
        if type(max_coalesce_bytes) is not int or max_coalesce_bytes <= 0:
            raise ValueError("max_coalesce_bytes must be a positive integer")
        if type(max_coalesce_gap_rows) is not int or max_coalesce_gap_rows < 0:
            raise ValueError("max_coalesce_gap_rows must be a nonnegative integer")
        self.spec, self.store = spec, store
        capacities = (b._staging.nbytes for b in store.backends if isinstance(b, RdmaRemoteRamdiskTier))
        self._limit = min(max_coalesce_bytes, min(filter(bool, capacities), default=max_coalesce_bytes))
        self._gap = max_coalesce_gap_rows

    def _fetch(self, unit, width, generation, unique, runs):
        data = torch.empty((unique.numel() + 1, width), dtype=torch.uint8, device="cpu")
        data[-1].zero_()
        counts = Counter()
        total = 0
        for lo, hi, start, end in runs:
            target = data[lo:hi]
            has_gap = end - start != hi - lo
            if has_gap:
                target = torch.empty((end - start, width), dtype=torch.uint8, device="cpu")
            flat = target.view(-1)
            for pos in range(0, flat.numel(), self._limit):
                part = flat[pos:pos + self._limit]
                desc = ByteSlice(unit, "rows", 0, 1, start * width + pos, part.numel(), generation)
                counts[self.store.read_into(desc, part)] += 1
                total += part.numel()
            if has_gap:
                torch.index_select(target, 0, unique[lo:hi] - start, out=data[lo:hi])
        return data, counts, total

    def gather_rows(self, indices: torch.Tensor, out: torch.Tensor,
                    companion_out: torch.Tensor | None = None) -> GatherStats:
        spec = self.spec
        _check_output(out, (*indices.shape, spec.row_bytes), "out")
        if companion_out is not None:
            if spec.companion_unit_id is None:
                raise ValueError("companion_out requires companion_unit_id")
            _check_output(companion_out, (*indices.shape, spec.companion_row_bytes), "companion_out")
            if views_overlap(out, companion_out) or views_overlap(companion_out, indices):
                raise ValueError("companion_out overlaps out or indices")
        if views_overlap(out, indices):
            raise ValueError("out overlaps indices")
        if indices.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64,
                                  torch.uint8, torch.uint16, torch.uint32, torch.uint64):
            raise ValueError("indices must be integers")
        ids = indices.to(device="cpu", dtype=torch.int64).reshape(-1)
        lower = 0 if indices.dtype == torch.uint64 else -1
        if ((ids < lower) | (ids >= spec.num_rows)).any():
            raise ValueError(f"indices must be -1 or in [0, {spec.num_rows})")
        mask = ids >= 0
        active = ids[mask]
        if not active.numel():
            out.zero_()
            if companion_out is not None:
                companion_out.zero_()
            return GatherStats(ids.numel(), 0, 0, 0, 0, {})
        unique, inverse = torch.unique(active, sorted=True, return_inverse=True)
        widest = max(spec.row_bytes, spec.companion_row_bytes if companion_out is not None else 0)
        runs = list(_runs(unique.tolist(), max(1, self._limit // widest), self._gap))
        positions = torch.full_like(ids, unique.numel())
        positions[mask] = inverse
        primary = spec.unit_id, spec.row_bytes, spec.generation
        if companion_out is None:
            data, counts, total = self._fetch(*primary, unique, runs)
        else:
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(self._fetch, spec.companion_unit_id, spec.companion_row_bytes,
                                      spec.companion_generation, unique, runs)
                data, counts, total = self._fetch(*primary, unique, runs)
                extra, other, size = pending.result()
            counts.update(other)
            total += size
            _scatter(extra, positions, companion_out)
        _scatter(data, positions, out)
        return GatherStats(ids.numel(), active.numel(), unique.numel(), sum(counts.values()), total, dict(counts))


class TableLookup(Protocol):
    def bind_table(self, table: TieredRowTable) -> None: ...


class TieredTableHook:
    """Bind once at setup. Leave the target untouched when native lookup applies."""

    def __init__(self, target: TableLookup, table: TieredRowTable, *,
                 topology: host_topology.HostMemoryTopology | None = None):
        self.active = should_offload_table_to_storage_tier(topology, bool(table.store.backends))
        if self.active:
            target.bind_table(table)
