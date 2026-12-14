"""Weight tiers that serve rank-local byte slices (tessera#2748).

A ``TierStore`` holds backends, filtered for eligibility when they are built
and ranked by bandwidth or predicted service time. ``read_into`` copies the contiguous byte
slice that one ``ByteSliceDescriptor`` names into a caller-owned ``uint8``
buffer. A rank therefore fetches only its ``1/TP`` share of a unit.

* ``PinnedHostTier`` (Tier 1) holds units in page-locked host slabs and copies
  a slice host-to-device. It refuses unified memory through
  ``host_topology.require_discrete_mapped_host``: there a host copy frees 0 B.
* ``RdmaRemoteRamdiskTier`` (Tier 2) does a one-sided read from a remote RAM
  disk into a leased staging slot. The slots are the only host memory it
  holds, also on unified memory. ``LoopbackRdmaTransport``
  runs the same code in one process. No ``libibverbs`` binding ships here.

NVMe is not a decode weight tier. The bandwidth
of a tier is an input: measure it, or read the HCA port rate from
``rdma_numa``. No figure is assumed.

A shared WINDOW table (schema minor 9, tessera#2934) is one store unit,
``alphabet.<sha256 hex>``, read whole by ``fetch_shared_tables`` once per
distinct table rather than once per expert that names it.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
import threading
from typing import Iterable, Mapping, Protocol, Sequence

import torch

from .host_topology import HostMemoryTopology, require_discrete_mapped_host

__all__ = [
    "ByteSlice", "ByteSliceDescriptor", "LoopbackRdmaTransport", "PinnedHostTier", "RdmaRemoteRamdiskTier",
    "RdmaTransport", "TierBackend", "TierStore", "fetch_shared_tables", "rank_slice",
]


class ByteSliceDescriptor(Protocol):
    """The fields a rank-local shard span carries; T#2912's ``ShardByteSpan`` fits this shape."""

    unit_id: str
    axis: str
    tp_rank: int
    tp_size: int
    offset_bytes: int
    length_bytes: int


@dataclass(frozen=True)
class ByteSlice:
    unit_id: str
    axis: str
    tp_rank: int
    tp_size: int
    offset_bytes: int
    length_bytes: int
    generation: bytes | None = None


def _require_generation_bytes(value, owner: str) -> bytes:
    if not isinstance(value, (bytes, bytearray, memoryview)) or len(value) == 0:
        raise ValueError(f"{owner}: generation must be non-empty bytes")
    return bytes(value)


def _want_generation(desc: ByteSliceDescriptor) -> bytes | None:
    gen = getattr(desc, "generation", None)
    return None if gen is None else _require_generation_bytes(gen, desc.unit_id)


def _normalize_generations(generations: Mapping[str, bytes] | None, unit_ids: Iterable[str],
                           owner: str) -> dict[str, bytes]:
    if generations is None:
        return {}
    present = set(unit_ids)
    out: dict[str, bytes] = {}
    for unit_id, gen in generations.items():
        clean = _require_generation_bytes(gen, f"{owner} {unit_id}")
        if unit_id in present:
            out[unit_id] = clean
    return out


def _backend_generation(backend, unit_id: str) -> bytes | None:
    fn = getattr(backend, "unit_generation", None)
    if fn is None:
        return None
    val = fn(unit_id)
    return None if val is None else _require_generation_bytes(val, f"{getattr(backend, 'name', 'tier')} {unit_id}")


def _generation_matches(have: bytes | None, want: bytes | None) -> bool:
    return want is None or (have is not None and have == want)


def _require_generation_match(owner: str, unit_id: str, have: bytes | None, want: bytes | None) -> None:
    if not _generation_matches(have, want):
        got = "absent" if have is None else have.hex()[:16]
        raise ValueError(f"{owner}: {unit_id} generation is {got}; requested {want.hex()[:16]}")


def rank_slice(unit_id: str, nbytes: int, tp_rank: int, tp_size: int, *,
               generation: bytes | None = None) -> ByteSlice:
    """Rank ``r``'s contiguous ``1/tp_size`` of a prepacked unit: one whose rank shards are stored in rank order."""
    if nbytes < 0 or not 0 <= tp_rank < tp_size or nbytes % tp_size:
        raise ValueError(f"{unit_id}: {nbytes} B cannot split evenly for rank {tp_rank} of {tp_size}")
    clean_gen = None if generation is None else _require_generation_bytes(generation, unit_id)
    share = nbytes // tp_size
    return ByteSlice(unit_id, "prepacked", tp_rank, tp_size, tp_rank * share, share, clean_gen)


class TierBackend(Protocol):
    name: str
    bandwidth_bytes_per_s: float
    small_read_latency_us: float | None = None

    def serves(self, desc: ByteSliceDescriptor) -> bool: ...

    def read_into(self, desc: ByteSliceDescriptor, out: torch.Tensor) -> None: ...


def _finite_real(name, value):
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            value = float(value)
        except OverflowError:
            raise ValueError(f"{name} exceeds the float range") from None
        if math.isfinite(value):
            return value
    raise ValueError(f"{name} must be a finite real number")


def _measurements(bandwidth, latency):
    bandwidth = _finite_real("bandwidth_bytes_per_s", bandwidth)
    if bandwidth <= 0:
        raise ValueError("bandwidth_bytes_per_s must be positive and finite")
    if latency is not None:
        latency = _finite_real("small_read_latency_us", latency)
        if latency < 0:
            raise ValueError("small_read_latency_us must be nonnegative and finite")
    return bandwidth, latency


def _pinned(nbytes: int) -> torch.Tensor:
    return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)


class PinnedHostTier:
    """Tier 1: byte spans in page-locked host memory, copied host-to-device per slice.

    ``owned`` names the spans this rank serves; only those bytes are pinned, so
    ``TP`` workers together pin each unit once. Adjacent or overlapping spans
    of a unit are coalesced into one allocation, so a read across their
    boundary is served and no byte is pinned twice. Without ``owned`` the whole
    unit is pinned. ``generations`` binds each staged unit to its verified
    digest so generation-bound reads cannot cross generations.
    """

    def __init__(self, topology: HostMemoryTopology, units: Mapping[str, torch.Tensor], *,
                 bandwidth_bytes_per_s: float, owned: Iterable[ByteSliceDescriptor] | None = None,
                 generations: Mapping[str, bytes] | None = None,
                 name: str = "pinned_host", small_read_latency_us: float | None = None):
        require_discrete_mapped_host(topology, f"TierStore {name}")
        self.name = name
        self.bandwidth_bytes_per_s, self.small_read_latency_us = _measurements(
            bandwidth_bytes_per_s, small_read_latency_us)
        self._generations = _normalize_generations(generations, units.keys(), name)
        owned = None if owned is None else tuple(owned)
        if owned is not None:
            for span in owned:
                span_gen = _want_generation(span)
                if span_gen is not None and span.unit_id in units:
                    _require_generation_match(self.name, span.unit_id, self._generations.get(span.unit_id), span_gen)
        self._spans: dict[str, list[tuple[int, torch.Tensor]]] = {}
        for unit_id, data in units.items():
            flat = data.detach().contiguous().view(-1).view(torch.uint8)
            ranges = [(0, flat.numel())] if owned is None else [
                (span.offset_bytes, span.length_bytes) for span in owned if span.unit_id == unit_id]
            merged: list[list[int]] = []
            for offset, length in sorted(ranges):
                if offset < 0 or length < 0 or offset + length > flat.numel():
                    raise ValueError(f"{unit_id}: owned span [{offset}, {offset + length}) lies outside "
                                     f"the unit's {flat.numel()} B")
                if merged and offset <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], offset + length)
                else:
                    merged.append([offset, offset + length])
            for start, end in merged:
                self._spans.setdefault(unit_id, []).append((start, _pinned(end - start).copy_(flat[start:end])))

    def unit_generation(self, unit_id: str) -> bytes | None:
        return self._generations.get(unit_id)

    def _span(self, desc: ByteSliceDescriptor):
        if desc.offset_bytes < 0 or desc.length_bytes < 0:
            return None
        for offset, pinned in self._spans.get(desc.unit_id, ()):
            if offset <= desc.offset_bytes and desc.offset_bytes + desc.length_bytes <= offset + pinned.numel():
                return offset, pinned
        return None

    def serves(self, desc: ByteSliceDescriptor) -> bool:
        return _generation_matches(self._generations.get(desc.unit_id), _want_generation(desc)) and self._span(desc) is not None

    def read_into(self, desc: ByteSliceDescriptor, out: torch.Tensor) -> None:
        _require_generation_match(self.name, desc.unit_id, self._generations.get(desc.unit_id), _want_generation(desc))
        span = self._span(desc)
        if span is None:
            raise KeyError(f"{self.name}: {desc.unit_id} span [{desc.offset_bytes}, {desc.offset_bytes + desc.length_bytes}) is absent")
        offset, pinned = span
        start = desc.offset_bytes - offset
        if desc.length_bytes:
            out.copy_(pinned[start:start + desc.length_bytes], non_blocking=True)

    def named_tensors(self):
        return ((f"unit.{unit_id}.{offset}", pinned)
                for unit_id, spans in self._spans.items() for offset, pinned in spans)


class RdmaTransport(Protocol):
    """A one-sided ``RDMA_READ`` of ``into``'s length from ``unit_id`` at ``offset`` into a registered buffer.

    A read returns the number of bytes that completed, as an ``int``. Transports serving
    generation-bound spans also expose ``unit_generation(unit_id) -> bytes | None``
    and atomic ``read_generation(unit_id, generation, offset, into) -> int``, which binds the read
    to the requested generation rather than relying on an earlier check.
    """

    def unit_bytes(self, unit_id: str) -> int | None: ...

    def read(self, unit_id: str, offset: int, into: memoryview) -> int: ...


class LoopbackRdmaTransport:
    """An in-process remote RAM disk: the same read contract, served from local bytes."""

    def __init__(self, units: Mapping[str, bytes], *, generations: Mapping[str, bytes] | None = None):
        norm = _normalize_generations(generations, units.keys(), "loopback_rdma")
        self._entries: dict[str, tuple[memoryview, bytes | None]] = {
            unit_id: (memoryview(bytes(data)), norm.get(unit_id)) for unit_id, data in units.items()
        }

    def unit_bytes(self, unit_id: str) -> int | None:
        entry = self._entries.get(unit_id)
        return None if entry is None else entry[0].nbytes

    def unit_generation(self, unit_id: str) -> bytes | None:
        entry = self._entries.get(unit_id)
        return None if entry is None else entry[1]

    def read(self, unit_id: str, offset: int, into: memoryview) -> int:
        data, _ = self._entries[unit_id]
        if offset < 0 or offset + into.nbytes > data.nbytes:
            raise ValueError(f"loopback_rdma: {unit_id} read [{offset}, {offset + into.nbytes}) "
                             f"lies outside {data.nbytes} B")
        into[:] = data[offset:offset + into.nbytes]
        return into.nbytes

    def read_generation(self, unit_id: str, generation: bytes, offset: int, into: memoryview) -> int:
        """Atomically verify ``generation`` against the unit's immutable handle and copy the slice."""
        want = _require_generation_bytes(generation, f"loopback_rdma {unit_id}")
        entry = self._entries.get(unit_id)
        if entry is None:
            raise KeyError(f"loopback_rdma: {unit_id} is absent")
        data, have = entry
        _require_generation_match("loopback_rdma", unit_id, have, want)
        if offset < 0 or offset + into.nbytes > data.nbytes:
            raise ValueError(f"loopback_rdma: {unit_id} read [{offset}, {offset + into.nbytes}) "
                             f"lies outside {data.nbytes} B")
        into[:] = data[offset:offset + into.nbytes]
        return into.nbytes


class RdmaRemoteRamdiskTier:
    """Lease the smallest available slot that fits until the destination copy completes."""

    def __init__(self, transport: RdmaTransport, staging: memoryview | Sequence[memoryview], *,
                 bandwidth_bytes_per_s: float, name: str = "rdma_ramdisk", small_read_latency_us: float | None = None):
        self.name, self._transport = name, transport
        self.bandwidth_bytes_per_s, self.small_read_latency_us = _measurements(
            bandwidth_bytes_per_s, small_read_latency_us)
        single = isinstance(staging, memoryview)
        slots = (staging,) if single else tuple(staging)
        if not slots or any(not isinstance(s, memoryview) or s.ndim != 1 or s.itemsize != 1 or
                            s.readonly or not s.c_contiguous or (not single and not s.nbytes) for s in slots):
            raise ValueError("staging requires nonempty, writable, contiguous 1-D byte views")
        # A legacy empty buffer can only attest a zero-byte generation read.
        self._slots = sorted((s.cast("B") for s in slots), key=len)
        self._staging = self._slots[-1]
        self._buffers = [torch.frombuffer(s, dtype=torch.uint8) if s else None for s in self._slots]
        self._ranges = sorted((t.data_ptr(), t.data_ptr() + t.nbytes) for t in self._buffers if t is not None)
        if any(end > start for (_, end), (start, _) in zip(self._ranges, self._ranges[1:])):
            raise ValueError("staging slots overlap")
        self._free = [True] * len(slots)
        self._available = threading.Condition()

    def _lease(self, size):
        with self._available:
            while True:
                for i, slot in enumerate(self._slots):
                    if self._free[i] and len(slot) >= size:
                        self._free[i] = False
                        return i
                self._available.wait()

    def unit_generation(self, unit_id: str) -> bytes | None:
        return _backend_generation(self._transport, unit_id)

    def _holds_bytes(self, desc: ByteSliceDescriptor) -> bool:
        want = _want_generation(desc)
        if want is not None:
            if not callable(getattr(self._transport, "read_generation", None)):
                return False
            if not _generation_matches(self.unit_generation(desc.unit_id), want):
                return False
        size = self._transport.unit_bytes(desc.unit_id)
        return size is not None and desc.offset_bytes >= 0 and desc.length_bytes >= 0 and desc.offset_bytes + desc.length_bytes <= size

    def serves(self, desc: ByteSliceDescriptor) -> bool:
        return desc.length_bytes <= self._staging.nbytes and self._holds_bytes(desc)

    def read_into(self, desc: ByteSliceDescriptor, out: torch.Tensor) -> None:
        want = _want_generation(desc)
        reader = None
        if want is not None:
            reader = getattr(self._transport, "read_generation", None)
            if not callable(reader):
                raise ValueError(f"{self.name}: transport does not support generation-bound "
                                 f"read_generation for {desc.unit_id}")
        if desc.length_bytes > self._staging.nbytes:
            raise ValueError(f"{self.name}: slice of {desc.unit_id} is {desc.length_bytes} B; "
                             f"the staging buffer holds {self._staging.nbytes} B")
        size = desc.length_bytes
        if size and out.device.type == "cpu":
            start = out.data_ptr()
            for lo, hi in self._ranges:
                if start < (hi if len(self._slots) > 1 else lo + size) and lo < start + out.nbytes:
                    raise ValueError(f"{self.name}: destination for {desc.unit_id} overlaps the staging buffer")
        i = self._lease(size)
        try:
            slot = self._slots[i][:size]
            done = 0
            if want is not None:
                done = reader(desc.unit_id, want, desc.offset_bytes, slot)
            elif size:
                done = self._transport.read(desc.unit_id, desc.offset_bytes, slot)
            if type(done) is not int or done != size:
                raise OSError(f"{self.name}: read of {desc.unit_id} completed {done!r} of {size} B")
            if size:
                out.copy_(self._buffers[i][:size])
        finally:
            with self._available:
                self._free[i] = True
                self._available.notify_all()


class TierStore:
    """Use service time only with complete latency measurements. Otherwise use bandwidth."""

    def __init__(self, backends):
        def by_bandwidth(backend):
            rate, _ = _measurements(backend.bandwidth_bytes_per_s, getattr(backend, "small_read_latency_us", None))
            return -rate, backend.name

        self.backends = tuple(sorted(backends, key=by_bandwidth))
        self._timed = len(self.backends) > 1 and all(
            getattr(b, "small_read_latency_us", None) is not None for b in self.backends)

    @property
    def tiers(self) -> tuple[str, ...]:
        return tuple(b.name for b in self.backends)

    def read_into(self, desc: ByteSliceDescriptor, out: torch.Tensor) -> str:
        """Fill ``out`` with the slice; return the tier that served it. Every check precedes the copy."""
        if out.dtype is not torch.uint8 or out.dim() != 1 or not out.is_contiguous() or out.is_neg():
            raise ValueError(f"{desc.unit_id}: destination must be a contiguous 1-D torch.uint8 tensor")
        if out.numel() != desc.length_bytes or desc.offset_bytes < 0:
            raise ValueError(f"{desc.unit_id}: destination holds {out.numel()} B; "
                             f"slice is {desc.length_bytes} B at offset {desc.offset_bytes}")
        want = _want_generation(desc)
        order = self.backends
        if self._timed:
            order = sorted(order, key=lambda b: b.small_read_latency_us * 1e-6
                           + desc.length_bytes / b.bandwidth_bytes_per_s)
        for backend in order:
            if want is not None and _backend_generation(backend, desc.unit_id) != want:
                continue
            if backend.serves(desc):
                if desc.length_bytes or want is not None:
                    backend.read_into(desc, out)
                return backend.name
        for backend in self.backends:
            if isinstance(backend, RdmaRemoteRamdiskTier) and backend._holds_bytes(desc):
                raise ValueError(f"{backend.name}: slice of {desc.unit_id} is {desc.length_bytes} B; "
                                 f"the staging buffer holds {backend._staging.nbytes} B")
        end = desc.offset_bytes + desc.length_bytes
        if want is not None:
            raise KeyError(f"{desc.unit_id}: no tier holds bytes [{desc.offset_bytes}, {end}) "
                           f"for generation {want.hex()[:16]} ({', '.join(self.tiers) or 'no tiers'})")
        raise KeyError(f"{desc.unit_id}: no tier holds bytes [{desc.offset_bytes}, {end}) "
                       f"({', '.join(self.tiers) or 'no tiers'})")


def fetch_shared_tables(store: TierStore, sizes: Mapping[str, int]) -> dict[str, bytes]:
    """Each shared table in ``sizes`` (sha256 hex -> bytes) read once from the store unit
    ``alphabet.<hex>``.  The reader verifies each one against the unit that names it.
    The tables are host bytes, so the transfer buffer is host memory whatever the
    default device."""
    tables = {}
    for key, nbytes in sizes.items():
        out = torch.empty(int(nbytes), dtype=torch.uint8, device="cpu")
        store.read_into(ByteSlice(f"alphabet.{key}", "whole", 0, 1, 0, int(nbytes)), out)
        tables[key] = out.numpy().tobytes()
    return tables
