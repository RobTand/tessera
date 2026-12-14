"""Gather opaque byte rows from storage tiers on unified memory."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, ExitStack, nullcontext
from dataclasses import dataclass, field
from functools import cached_property
from itertools import zip_longest
import os
from queue import PriorityQueue
import stat
from statistics import quantiles
from threading import Condition, Lock
from time import perf_counter_ns
from typing import Callable, Iterable, Mapping, Protocol, Sequence
from weakref import WeakSet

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


def _physical(tensor):
    return (isinstance(tensor, torch.Tensor) and tensor.layout == torch.strided
            and not tensor.is_nested and not tensor.is_meta and not tensor.is_neg())


def _check_output(out: torch.Tensor, shape: tuple[int, ...], name: str) -> None:
    if not _physical(out) or out.dtype != torch.uint8 or out.shape != shape or not out.is_contiguous():
        raise ValueError(f"{name} must be a contiguous physical torch.uint8 tensor of shape {shape}")


def _identity(info):
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size


@dataclass(frozen=True)
class _File:
    path: str
    fd: int
    identity: tuple[int, int, int, int]

    def check(self, unit):
        if _identity(os.fstat(self.fd)) != self.identity or _identity(os.lstat(self.path)) != self.identity:
            raise OSError(f"{unit}: file identity changed for {self.path}")


class PosixPreadFileTier:
    """Serve whole files or bounded file spans. Keep one read-only descriptor per path."""

    def __init__(self, units: Mapping[str, str | os.PathLike | FileSpan], *, bandwidth_bytes_per_s: float,
                 generations: Mapping[str, bytes] | None = None, name: str = "posix_pread",
                 small_read_latency_us: float | None = None):
        self.name = name
        self.bandwidth_bytes_per_s, self.small_read_latency_us = tier_store._measurements(
            bandwidth_bytes_per_s, small_read_latency_us)
        self._generations = tier_store._normalize_generations(generations, units, name)
        self._cond = Condition()
        self._closing = False
        self._active_reads = 0
        self._units = {}
        files = {}
        flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        with ExitStack() as stack:
            for unit, source in units.items():
                raw = os.fsdecode(source.path if isinstance(source, FileSpan) else source)
                path = raw if os.path.isabs(raw) else os.path.join(os.getcwd(), raw)
                if path not in files:
                    fd = os.open(path, flags)
                    stack.callback(os.close, fd)
                    info = os.fstat(fd)
                    if not stat.S_ISREG(info.st_mode) or _identity(os.lstat(path)) != _identity(info):
                        raise ValueError(f"{unit}: expected a regular file at {path}")
                    files[path] = _File(path, fd, _identity(info))
                file = files[path]
                size = file.identity[-1]
                span = source if isinstance(source, FileSpan) else FileSpan(path, size)
                offset, length = span.offset_bytes, span.length_bytes
                if (type(offset) is not int or type(length) is not int
                        or offset < 0 or length < 0 or offset + length > size):
                    raise ValueError(f"{unit}: invalid file span at {offset} of length {length} for {size} B")
                self._units[unit] = file, offset, length
            self._files = stack.pop_all()

    def __enter__(self):
        if self._closing:
            raise ValueError(f"{self.name} is closed")
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        with self._cond:
            self._closing = True
            self._cond.wait_for(lambda: not self._active_reads)
            self._files.close()

    def unit_generation(self, unit_id: str) -> bytes | None:
        return self._generations.get(unit_id)

    def serves(self, desc: ByteSliceDescriptor) -> bool:
        unit = self._units.get(desc.unit_id)
        return (not self._closing and unit is not None and desc.offset_bytes >= 0 and desc.length_bytes >= 0
                and desc.offset_bytes + desc.length_bytes <= unit[2]
                and tier_store._generation_matches(self.unit_generation(desc.unit_id), tier_store._want_generation(desc)))

    def read_into(self, desc: ByteSliceDescriptor, out: torch.Tensor) -> None:
        _check_output(out, (desc.length_bytes,), desc.unit_id)
        tier_store._require_generation_match(self.name, desc.unit_id, self.unit_generation(desc.unit_id),
                                            tier_store._want_generation(desc))
        with self._cond:
            if self._closing:
                raise ValueError(f"{self.name} is closed")
            if not self.serves(desc):
                raise KeyError(f"{self.name}: {desc.unit_id} span is absent")
            file, base, _ = self._units[desc.unit_id]
            self._active_reads += 1
        try:
            file.check(desc.unit_id)
            cpu = out.device.type == "cpu"
            buf = out if cpu else torch.empty(min(out.numel(), _READ_BYTES), dtype=torch.uint8, device="cpu")
            view = memoryview(buf.numpy())
            done = 0
            while done < out.numel():
                block = os.pread(file.fd, min(_READ_BYTES, out.numel() - done), base + desc.offset_bytes + done)
                if not block:
                    raise OSError(f"{self.name}: read of {desc.unit_id} ended at {done} of {out.numel()} B")
                start = done if cpu else 0
                view[start:start + len(block)] = block
                if not cpu:
                    out[done:done + len(block)].copy_(buf[:len(block)])
                done += len(block)
            file.check(desc.unit_id)
        finally:
            with self._cond:
                self._active_reads -= 1
                if not self._active_reads:
                    self._cond.notify_all()


def build_storage_tier_store(*, rdma_transports: Iterable[RdmaTransport] = (),
                             rdma_topology: rdma_numa.RdmaNumaTopology | None = None,
                             file_tiers: Iterable[PosixPreadFileTier] = (), tp_rank: int = 0,
                             tp_size: int = 1, staging_bytes: int = 1 << 20, staging_slots: int = 2) -> TierStore:
    """Assign each transport to its rank's HCA in shard order. Omit links with no rate."""
    backends: list[tier_store.TierBackend] = list(file_tiers)
    if type(staging_slots) is not int or staging_slots < 1:
        raise ValueError("staging_slots must be a positive integer")
    for shard, transport in enumerate(rdma_transports):
        if rdma_topology is None:
            rdma_topology = rdma_numa.discover()
        if not rdma_topology.active_hcas:
            break
        rate = rdma_topology.hca_for(tp_rank, tp_size, shard).rate_bytes_per_s
        if rate > 0:
            if type(staging_bytes) is not int or staging_bytes <= 0:
                raise ValueError("staging_bytes must be positive")
            slots = [memoryview(bytearray(staging_bytes)) for _ in range(staging_slots)]
            backends.append(RdmaRemoteRamdiskTier(
                transport, slots, bandwidth_bytes_per_s=rate,
                small_read_latency_us=getattr(transport, "small_read_latency_us", None)))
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
class PlaneGatherStats:
    plane: str
    unit_id: str
    unique_rows: int
    issued_reads: int
    bytes_read: int
    queue_depth: int
    coalesced_spans: int
    p50_us: float
    p99_us: float


@dataclass(frozen=True)
class GatherStats:
    requested_rows: int
    active_rows: int
    unique_rows: int
    coalesced_reads: int
    bytes_read: int
    tier_counts: Mapping[str, int]
    planes: tuple[PlaneGatherStats, ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class PrefetchRequest:
    key: str
    table: TieredRowTable
    indices: torch.Tensor
    out: torch.Tensor
    companion_out: torch.Tensor | None = None

    def _checked_outputs(self):
        spec, indices = self.table.spec, self.indices
        if not _physical(indices) or indices.dtype not in (
                torch.int8, torch.int16, torch.int32, torch.int64,
                torch.uint8, torch.uint16, torch.uint32, torch.uint64):
            raise ValueError("indices must be a physical integer tensor")
        _check_output(self.out, (*indices.shape, spec.row_bytes), "out")
        if self.companion_out is None:
            return (self.out,)
        if spec.companion_unit_id is None:
            raise ValueError("companion_out requires companion_unit_id")
        _check_output(self.companion_out, (*indices.shape, spec.companion_row_bytes), "companion_out")
        return self.out, self.companion_out


class TieredRowTable(AbstractContextManager):
    """Reuse one bounded set of workers across synchronous gathers."""

    def __init__(self, spec: TableSpec, store: TierStore, *, max_coalesce_bytes: int = _READ_BYTES,
                 max_coalesce_gap_rows: int = 0, max_workers: int = 4, max_inflight_reads: int | None = None,
                 coalesce_page_bytes: int = 0, max_read_amplification: float = 2.0,
                 clock_ns: Callable[[], int] = perf_counter_ns):
        if type(max_coalesce_bytes) is not int or max_coalesce_bytes <= 0:
            raise ValueError("max_coalesce_bytes must be a positive integer")
        if type(max_coalesce_gap_rows) is not int or max_coalesce_gap_rows < 0:
            raise ValueError("max_coalesce_gap_rows must be a nonnegative integer")
        if type(coalesce_page_bytes) is not int or coalesce_page_bytes < 0:
            raise ValueError("coalesce_page_bytes must be a nonnegative integer")
        max_read_amplification = tier_store._finite_real("max_read_amplification", max_read_amplification)
        if max_read_amplification < 1:
            raise ValueError("max_read_amplification must be finite and at least one")
        self.spec, self.store = spec, store
        capacities = (b._staging.nbytes for b in store.backends if isinstance(b, RdmaRemoteRamdiskTier))
        self._limit = min(max_coalesce_bytes, min(filter(bool, capacities), default=max_coalesce_bytes))
        self._gap, self._page = max_coalesce_gap_rows, coalesce_page_bytes
        self._amplification, self._clock = max_read_amplification, clock_ns
        self._prefetcher = TablePrefetcher(max_workers=max_workers, max_inflight_reads=max_inflight_reads)

    def close(self):
        self._prefetcher.close()

    def __exit__(self, *exc):
        self.close()

    def _runs(self, rows, width, widest):
        """Yield compact row bounds and the count of merged gaps per read."""
        first = start = gaps = 0
        limit = max(1, self._limit // widest)
        for end in range(1, len(rows) + 1):
            if end < len(rows) and end - start < limit and rows[end] == rows[end - 1] + 1:
                continue
            if start:
                gap = rows[start] - rows[start - 1] - 1
                last_byte = (rows[start - 1] + 1) * width - 1
                same_page = self._page and last_byte // self._page == rows[start] * width // self._page
                length = rows[end - 1] - rows[first] + 1
                if (length <= limit and (gap <= self._gap or same_page)
                        and length / (end - first) <= self._amplification):
                    gaps += 1
                else:
                    yield first, start, gaps
                    first, gaps = start, 0
            start = end
        if rows:
            yield first, len(rows), gaps

    def gather_rows(self, indices: torch.Tensor, out: torch.Tensor,
                    companion_out: torch.Tensor | None = None) -> GatherStats:
        req = PrefetchRequest(self.spec.unit_id, self, indices, out, companion_out)
        with self._prefetcher.submit([req]) as handle:
            return handle.wait(req.key)


class _Plane:
    """Own one plane's disjoint read targets and the samples for its receipt."""

    def __init__(self, name, unit, width, generation, out, unique):
        self.name, self.unit, self.width = name, unit, width
        self.generation, self.out, self.unique = generation, out, unique
        self.stream = torch.cuda.current_stream(out.device) if out.is_cuda else None
        self.active = self.peak = self.gaps = self.total = 0
        self.samples = []

    @cached_property
    def data(self):
        data = torch.empty((self.unique.numel() + 1, self.width), dtype=torch.uint8, device="cpu")
        data[-1].zero_()
        return data

    def spans(self, table, rows, widest):
        for lo, hi, gaps in table._runs(rows, self.width, widest):
            start = rows[lo]
            size = (rows[hi - 1] - start + 1) * self.width
            self.gaps += gaps
            self.total += size
            target = self.data[lo:hi]
            if gaps:
                # Only rows wider than the byte limit split. They never contain a gap.
                target = torch.empty(size, dtype=torch.uint8, device="cpu")
            flat = target.view(-1)
            for pos in range(0, size, table._limit):
                part = flat[pos:pos + table._limit]
                desc = ByteSlice(self.unit, "rows", 0, 1, start * self.width + pos, part.numel(), self.generation)
                yield self, desc, part, (lo, hi, start) if gaps else None

    def read(self, table, desc, part, gap):
        start_ns = table._clock()
        tier = table.store.read_into(desc, part)
        duration = (table._clock() - start_ns) / 1000
        if gap:
            lo, hi, start = gap
            torch.index_select(part.view(-1, self.width), 0, self.unique[lo:hi] - start, out=self.data[lo:hi])
        return tier, duration

    def stats(self):
        if len(self.samples) > 1:
            cuts = quantiles(self.samples, n=100, method="inclusive")
            median, tail = cuts[49], cuts[98]
        else:
            median = tail = self.samples[0] if self.samples else 0.0
        return PlaneGatherStats(self.name, self.unit, self.unique.numel(), len(self.samples), self.total,
                                self.peak, self.gaps, median, tail)

    def scatter(self, positions):
        with torch.cuda.stream(self.stream) if self.stream is not None else nullcontext():
            if self.unique.numel():
                torch.index_select(self.data.to(self.out.device), 0, positions.to(self.out.device),
                                   out=self.out.view(-1, self.width))
            else:
                self.out.zero_()


class _Gather:
    """Prepare the inverse scatter before dispatch. Publish only after all reads succeed."""

    def __init__(self, request):
        self.table = request.table
        indices, out, companion_out = request.indices, request.out, request.companion_out
        spec = self.table.spec
        ids = indices.to(device="cpu", dtype=torch.int64).reshape(-1)
        lower = 0 if indices.dtype == torch.uint64 else -1
        if ((ids < lower) | (ids >= spec.num_rows)).any():
            raise ValueError(f"indices must be -1 or in [0, {spec.num_rows})")
        mask = ids >= 0
        active = ids[mask]
        unique, inverse = torch.unique(active, sorted=True, return_inverse=True)
        self.positions = torch.full_like(ids, unique.numel())
        self.positions[mask] = inverse
        self.active_rows = active.numel()
        self.planes = [_Plane("primary", spec.unit_id, spec.row_bytes, spec.generation, out, unique)]
        if companion_out is not None:
            self.planes.append(_Plane("companion", spec.companion_unit_id, spec.companion_row_bytes,
                                      spec.companion_generation, companion_out, unique))
        rows, widest = unique.tolist(), max(p.width for p in self.planes)
        streams = (p.spans(self.table, rows, widest) for p in self.planes)
        self.spans = (span for pair in zip_longest(*streams) for span in pair if span is not None)
        self.counts = Counter()
        self.active, self.exhausted, self.error = 0, False, None
        self.future = Future()

    def publish(self):
        if not self.future.set_running_or_notify_cancel():
            return
        try:
            if self.error is not None:
                raise self.error
            stats = tuple(p.stats() for p in self.planes)
            for p in self.planes:
                p.scatter(self.positions)
            self.future.set_result(GatherStats(self.positions.numel(), self.active_rows, stats[0].unique_rows,
                                               sum(self.counts.values()), sum(p.bytes_read for p in stats),
                                               dict(self.counts), stats))
        except BaseException as exc:
            self.future.set_exception(exc)


class PrefetchHandle(AbstractContextManager):
    """Workers claim one span at a time from the highest priority unfinished stream."""

    def __init__(self, plans, priority, pool, workers):
        self._lock = Lock()
        self._results = {key: plans[key].future for key in priority}
        ready = PriorityQueue(maxsize=len(plans))
        for rank, key in enumerate(priority):
            ready.put((rank, plans[key]))
        self._dispatch = self._ordered_spans(ready)
        self._jobs = [pool.submit(self._work) for _ in range(workers)]

    @staticmethod
    def _ordered_spans(ready):
        while not ready.empty():
            _, plan = ready.get_nowait()
            try:
                while plan.error is None and not plan.future.cancelled():
                    span = next(plan.spans, None)
                    if span is None:
                        break
                    plane = span[0]
                    plan.active += 1
                    plane.active += 1
                    plane.peak = max(plane.peak, plane.active)
                    yield plan, span
            except Exception as exc:
                plan.error = exc
            plan.exhausted = True
            if not plan.active:
                yield plan, None

    @torch.inference_mode()
    def _work(self):
        while True:
            with self._lock:
                task = next(self._dispatch, None)
            if task is None:
                return
            plan, span = task
            if span is not None:
                plane, desc, part, gap = span
                try:
                    tier, duration = plane.read(plan.table, desc, part, gap)
                    error = None
                except BaseException as error_read:
                    error = error_read
                with self._lock:
                    if error is None:
                        plan.counts[tier] += 1
                        plane.samples.append(duration)
                    elif plan.error is None:
                        plan.error = error
                    plan.active -= 1
                    plane.active -= 1
                    if plan.active or not plan.exhausted:
                        continue
            plan.publish()

    def wait(self, key: str) -> GatherStats:
        return self._results[key].result()

    def wait_all(self) -> dict[str, GatherStats]:
        self._join()
        return {key: result.result() for key, result in self._results.items()}

    def cancel(self):
        for result in self._results.values():
            result.cancel()

    def _join(self):
        for job in self._jobs:
            job.result()

    def __exit__(self, exc_type, *exc):
        if exc_type is not None:
            self.cancel()
        self._join()


class TablePrefetcher(AbstractContextManager):
    """Share a worker budget across batches. Materialize spans only in free workers."""

    def __init__(self, *, max_workers: int = 4, max_inflight_reads: int | None = None):
        if type(max_workers) is not int or max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        if max_inflight_reads is None:
            max_inflight_reads = max_workers * 2
        if type(max_inflight_reads) is not int or max_inflight_reads < 1:
            raise ValueError("max_inflight_reads must be a positive integer")
        self._workers = min(max_workers, max_inflight_reads)
        self._pool = ThreadPoolExecutor(max_workers=self._workers)
        self._lock = Lock()
        self._closed = False
        self._live = WeakSet()

    def submit(self, requests: Sequence[PrefetchRequest] | Mapping[str, PrefetchRequest], *,
               priority_order: Sequence[str] | None = None) -> PrefetchHandle:
        if isinstance(requests, Mapping):
            if any(key != req.key for key, req in requests.items()):
                raise ValueError("mapping key must match request key")
            requests = tuple(requests.values())
        by_key = {req.key: req for req in requests}
        if len(by_key) != len(requests) or any(not isinstance(k, str) or not k for k in by_key):
            raise ValueError("request keys must be unique nonempty strings")
        order = tuple(by_key if priority_order is None else priority_order)
        if len(order) != len(by_key) or set(order) != by_key.keys():
            raise ValueError("priority_order must contain each request key exactly once")
        with self._lock:
            if self._closed:
                raise ValueError("prefetcher is closed")
            occupied = [p.out for plan in self._live if not plan.future.done() for p in plan.planes]
            outputs = []
            for req in by_key.values():
                if req.table._prefetcher._closed:
                    raise ValueError("table is closed")
                outputs.extend(req._checked_outputs())
                if any(views_overlap(out, req.indices) for out in occupied):
                    raise ValueError(f"{req.key}: indices overlap a live prefetch output")
            occupied.extend(req.indices for req in by_key.values())
            for out in outputs:
                if any(views_overlap(out, other) for other in occupied):
                    raise ValueError("prefetch output overlaps another output or indices")
                occupied.append(out)
            plans = {key: _Gather(req) for key, req in by_key.items()}
            self._live.update(plans.values())
            return PrefetchHandle(plans, order, self._pool, self._workers)

    def close(self, *, wait=True):
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=wait)

    def __exit__(self, *exc):
        self.close()


def prefetch_tables(requests: Sequence[PrefetchRequest] | Mapping[str, PrefetchRequest], *,
                    priority_order: Sequence[str] | None = None, max_workers: int = 4,
                    max_inflight_reads: int | None = None) -> PrefetchHandle:
    pool = TablePrefetcher(max_workers=max_workers, max_inflight_reads=max_inflight_reads)
    try:
        return pool.submit(requests, priority_order=priority_order)
    finally:
        pool.close(wait=False)


class TableLookup(Protocol):
    def bind_table(self, table: TieredRowTable) -> None: ...


class TieredTableHook:
    """Bind once at setup. Leave the target untouched when native lookup applies."""

    def __init__(self, target: TableLookup, table: TieredRowTable, *,
                 topology: host_topology.HostMemoryTopology | None = None):
        self.active = should_offload_table_to_storage_tier(topology, bool(table.store.backends))
        if self.active:
            target.bind_table(table)
