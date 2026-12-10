"""Bandwidth-ordered weight tiers that serve rank-local byte slices (tessera#2748).

A ``TierStore`` holds backends, filtered for eligibility when they are built
and ordered by measured bandwidth. ``read_into`` copies the contiguous byte
slice that one ``ByteSliceDescriptor`` names into a caller-owned ``uint8``
buffer. A rank therefore fetches only its ``1/TP`` share of a unit.

* ``PinnedHostTier`` (Tier 1) holds units in page-locked host slabs and copies
  a slice host-to-device. It refuses unified memory through
  ``host_topology.require_discrete_mapped_host``: there a host copy frees 0 B.
* ``RdmaRemoteRamdiskTier`` (Tier 2) does a one-sided read from a remote RAM
  disk into one fixed staging buffer, through a transport. That buffer is the
  only host memory it holds, also on unified memory. ``LoopbackRdmaTransport``
  runs the same code in one process. No ``libibverbs`` binding ships here.

NVMe is not a decode weight tier, so no backend reads from it. The bandwidth
of a tier is an input: measure it, or read the HCA port rate from
``rdma_numa``. No figure is assumed.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Mapping, Protocol

import torch

from .host_topology import HostMemoryTopology, require_discrete_mapped_host

__all__ = [
    "ByteSlice", "ByteSliceDescriptor", "LoopbackRdmaTransport", "PinnedHostTier", "RdmaRemoteRamdiskTier",
    "RdmaTransport", "TierBackend", "TierStore", "rank_slice",
]


class ByteSliceDescriptor(Protocol):
    """The fields a rank-local shard span carries; ``sharding.ShardByteSpan`` fits this shape."""

    unit_id: str
    axis: int
    tp_rank: int
    tp_size: int
    offset_bytes: int
    length_bytes: int


@dataclass(frozen=True)
class ByteSlice:
    unit_id: str
    axis: int
    tp_rank: int
    tp_size: int
    offset_bytes: int
    length_bytes: int


def rank_slice(unit_id: str, nbytes: int, tp_rank: int, tp_size: int) -> ByteSlice:
    """Rank ``r``'s contiguous ``1/tp_size`` of a unit split on its leading axis."""
    if not 0 <= tp_rank < tp_size or nbytes % tp_size:
        raise ValueError(f"{unit_id}: {nbytes} B cannot split evenly for rank {tp_rank} of {tp_size}")
    share = nbytes // tp_size
    return ByteSlice(unit_id, 0, tp_rank, tp_size, tp_rank * share, share)


class TierBackend(Protocol):
    name: str
    bandwidth_bytes_per_s: float

    def unit_bytes(self, unit_id: str) -> int | None: ...

    def read_into(self, desc: ByteSliceDescriptor, out: torch.Tensor) -> None: ...


class PinnedHostTier:
    """Tier 1: units in page-locked host memory, copied host-to-device per slice."""

    def __init__(self, topology: HostMemoryTopology, units: Mapping[str, torch.Tensor], *,
                 bandwidth_bytes_per_s: float, name: str = "pinned_host"):
        require_discrete_mapped_host(topology, f"TierStore {name}")
        self.name, self.bandwidth_bytes_per_s = name, float(bandwidth_bytes_per_s)
        self._units = {}
        for unit_id, data in units.items():
            flat = data.detach().contiguous().view(-1).view(torch.uint8)
            self._units[unit_id] = torch.empty(flat.numel(), dtype=torch.uint8, pin_memory=True).copy_(flat)

    def unit_bytes(self, unit_id: str) -> int | None:
        unit = self._units.get(unit_id)
        return None if unit is None else unit.numel()

    def read_into(self, desc: ByteSliceDescriptor, out: torch.Tensor) -> None:
        start = desc.offset_bytes
        out.copy_(self._units[desc.unit_id][start:start + desc.length_bytes], non_blocking=True)

    def named_tensors(self):
        return ((f"unit.{unit_id}", unit) for unit_id, unit in self._units.items())


class RdmaTransport(Protocol):
    """A one-sided ``RDMA_READ`` of ``into``'s length from ``unit_id`` at ``offset`` into a registered buffer."""

    def unit_bytes(self, unit_id: str) -> int | None: ...

    def read(self, unit_id: str, offset: int, into: memoryview) -> None: ...


class LoopbackRdmaTransport:
    """An in-process remote RAM disk: the same read contract, served from local bytes."""

    def __init__(self, units: Mapping[str, bytes]):
        self._units = {unit_id: memoryview(bytes(data)) for unit_id, data in units.items()}

    def unit_bytes(self, unit_id: str) -> int | None:
        unit = self._units.get(unit_id)
        return None if unit is None else unit.nbytes

    def read(self, unit_id: str, offset: int, into: memoryview) -> None:
        into[:] = self._units[unit_id][offset:offset + into.nbytes]


class RdmaRemoteRamdiskTier:
    """Tier 2: one-sided reads into one fixed staging buffer, then one copy to the destination.

    One read owns the staging buffer from the transport read until its copy out
    completes, so a concurrent read cannot overwrite bytes not yet copied.
    """

    def __init__(self, transport: RdmaTransport, staging: memoryview, *, bandwidth_bytes_per_s: float,
                 name: str = "rdma_ramdisk"):
        self.name, self.bandwidth_bytes_per_s = name, float(bandwidth_bytes_per_s)
        self._transport, self._staging = transport, staging.cast("B")
        self._staged = torch.frombuffer(self._staging, dtype=torch.uint8) if self._staging.nbytes else None
        self._staging_owner = threading.Lock()

    def unit_bytes(self, unit_id: str) -> int | None:
        return self._transport.unit_bytes(unit_id)

    def read_into(self, desc: ByteSliceDescriptor, out: torch.Tensor) -> None:
        if desc.length_bytes > self._staging.nbytes:
            raise ValueError(f"{self.name}: slice of {desc.unit_id} is {desc.length_bytes} B; "
                             f"the staging buffer holds {self._staging.nbytes} B")
        with self._staging_owner:
            self._transport.read(desc.unit_id, desc.offset_bytes, self._staging[:desc.length_bytes])
            out.copy_(self._staged[:desc.length_bytes])


class TierStore:
    """Eligible backends in descending bandwidth; a read uses the fastest one that holds the unit."""

    def __init__(self, backends):
        self.backends = tuple(sorted(backends, key=lambda b: (-b.bandwidth_bytes_per_s, b.name)))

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
        for backend in self.backends:
            size = backend.unit_bytes(desc.unit_id)
            if size is None:
                continue
            if desc.offset_bytes + desc.length_bytes > size:
                raise ValueError(f"{desc.unit_id}: slice ends past the unit's {size} B in {backend.name}")
            backend.read_into(desc, out)
            return backend.name
        raise KeyError(f"{desc.unit_id}: no tier holds this unit ({', '.join(self.tiers) or 'no tiers'})")
