"""A hot/cold MoE expert cache that every TP rank keeps identical without communication (tessera#2748).

``ExpertLru`` is the whole policy. It takes only the router's ``topk_ids``: no
rank, no clock, no backend and no random source. Each step it admits the
step's distinct experts in ascending ID order. A miss takes the lowest free
slot. If no slot is free, it evicts the resident expert with the oldest last
use; on a tie, the lowest ID goes first. An expert that the current step uses
is never evicted. Ranks given the same ``topk_ids`` sequence therefore hold
the same slots, misses and evictions, step for step, and need no collective
to agree.

``ExpertCache`` is one rank's copy of the policy. It adds slot storage that
holds that rank's shard of each resident expert, and fills a miss through a
``TierStore`` as its layout says. ``PrepackedSplit`` reads the rank's
contiguous ``1/TP`` of a unit stored in rank order. ``SpanAssembly`` reads the
rank's spans of a wire (header, planes, halo; T#2912's ``plan_tp_byte_slices``
shape) and assembles the slot's bytes from them. A raw equal split of a wire is
not a shard, so there is no default layout. A failed fetch raises, and every later step is
refused: the policy has already recorded the slot as filled, so a retry
would read its stale bytes as a hit. The slot buffer is
declared through ``named_tensors()``, so ``residency.named_resident_tensors``
charges it.

The router's IDs are read on the host. That costs one device-to-host copy per
MoE layer per step, and that copy is not CUDA-graph capturable.
"""
from __future__ import annotations

import numbers
import threading
from typing import Callable, Iterable, Mapping, Sequence

import torch

from .tier_store import ByteSliceDescriptor, TierStore, rank_slice

__all__ = ["ExpertCache", "ExpertLru", "PrepackedSplit", "SpanAssembly"]


def _require_integer_ids(ids) -> None:
    """Refuse a bool or non-integer router ID before a tensor promotes it."""
    for e in ids:
        if isinstance(e, bool) or not isinstance(e, numbers.Integral):
            raise TypeError(f"router expert IDs must be integers, got {type(e).__name__}")


def _id_rows(ids) -> tuple[tuple | int, tuple[int, ...]]:
    """Read nested router IDs once into tuples of ints and their shape; refuse a bool, a non-integer or a ragged row."""
    if isinstance(ids, (str, bytes, bytearray)) or not isinstance(ids, Sequence):
        _require_integer_ids((ids,))
        return int(ids), ()
    rows = [_id_rows(e) for e in tuple(ids)]
    shapes = {shape for _, shape in rows}
    if len(shapes) > 1:
        raise ValueError(f"router expert IDs must be rectangular, got rows of shapes {sorted(shapes)}")
    return tuple(row for row, _ in rows), (len(rows), *(shapes.pop() if shapes else ()))


class ExpertLru:
    """Least-recently-used slot assignment keyed on ``(last step used, expert ID)``."""

    def __init__(self, num_slots: int, num_experts: int):
        if not 0 < num_slots <= num_experts:
            raise ValueError(f"expert cache needs 1 to {num_experts} slots, got {num_slots}")
        self.num_slots, self.num_experts = num_slots, num_experts
        self.step_index = 0
        self.slot_of: dict[int, int] = {}
        self._last_used: dict[int, int] = {}

    def admit(self, topk_ids: Iterable[int]) -> list[tuple[int, int, int | None]]:
        """Make this step's experts resident; return ``(expert, slot, evicted expert)`` per miss."""
        ids = list(topk_ids)
        _require_integer_ids(ids)
        wanted = sorted({int(e) for e in ids})
        if wanted and not 0 <= wanted[0] <= wanted[-1] < self.num_experts:
            raise ValueError(f"router expert IDs {wanted[0]}..{wanted[-1]} are outside 0..{self.num_experts - 1}")
        if len(wanted) > self.num_slots:
            raise ValueError(f"step {self.step_index} routes {len(wanted)} distinct experts; "
                             f"the cache has {self.num_slots} slots")
        free = sorted(set(range(self.num_slots)) - set(self.slot_of.values()), reverse=True)
        keep = set(wanted)
        misses = []
        for expert in wanted:
            if expert in self.slot_of:
                continue
            victim = None
            if free:
                slot = free.pop()
            else:
                victim = min((e for e in self.slot_of if e not in keep), key=lambda e: (self._last_used[e], e))
                slot = self.slot_of.pop(victim)
                del self._last_used[victim]
            self.slot_of[expert] = slot
            misses.append((expert, slot, victim))
        for expert in wanted:
            self._last_used[expert] = self.step_index
        self.step_index += 1
        return misses


class PrepackedSplit:
    """Units stored with their rank shards in rank order: rank ``r`` reads the ``r``-th contiguous ``1/TP``."""

    def __init__(self, unit_bytes: int):
        self.unit_bytes = int(unit_bytes)

    def shard_bytes(self, tp_rank: int, tp_size: int) -> int:
        return rank_slice("unit", self.unit_bytes, tp_rank, tp_size).length_bytes

    def fill(self, store: TierStore, unit_id: str, tp_rank: int, tp_size: int, slot: torch.Tensor) -> list[str]:
        return [store.read_into(rank_slice(unit_id, self.unit_bytes, tp_rank, tp_size), slot)]


class SpanAssembly:
    """A rank shard made from several spans of a wire.

    ``plan(unit_id, tp_rank, tp_size)`` names the spans; ``assemble`` takes a
    mapping of each span to its bytes and returns the ``shard_bytes`` bytes the
    slot holds. Every expert's rank shard must have that size. Span scratch is
    host memory whatever the ambient default device is.
    """

    def __init__(self, plan: Callable[[str, int, int], Sequence[ByteSliceDescriptor]],
                 assemble: Callable[[Mapping[ByteSliceDescriptor, bytes]], bytes], shard_bytes: int):
        self.plan, self.assemble, self._shard_bytes = plan, assemble, int(shard_bytes)

    def shard_bytes(self, tp_rank: int, tp_size: int) -> int:
        return self._shard_bytes

    def fill(self, store: TierStore, unit_id: str, tp_rank: int, tp_size: int, slot: torch.Tensor) -> list[str]:
        fetched, tiers = {}, []
        for span in self.plan(unit_id, tp_rank, tp_size):
            data = torch.empty(span.length_bytes, dtype=torch.uint8, device="cpu")
            tiers.append(store.read_into(span, data))
            fetched[span] = data.numpy().tobytes()
        shard = bytes(self.assemble(fetched))
        if len(shard) != slot.numel():
            raise ValueError(f"{unit_id}: assembled rank shard is {len(shard)} B; the slot holds {slot.numel()} B")
        if shard:
            slot.copy_(torch.frombuffer(bytearray(shard), dtype=torch.uint8))
        return tiers


class ExpertCache:
    """One TP rank's slots: the shared policy plus this rank's shard of each resident expert."""

    def __init__(self, store: TierStore, unit_ids: Sequence[str], *, num_slots: int,
                 layout: PrepackedSplit | SpanAssembly, tp_rank: int, tp_size: int,
                 device: torch.device | str = "cpu"):
        self.policy = ExpertLru(num_slots, len(unit_ids))
        self.store, self.unit_ids, self.layout = store, tuple(unit_ids), layout
        self.tp_rank, self.tp_size = int(tp_rank), int(tp_size)
        share = layout.shard_bytes(self.tp_rank, self.tp_size)
        self.slots = torch.empty((num_slots, share), dtype=torch.uint8, device=device)
        self.served_by: dict[str, int] = {}
        self.failed: str | None = None
        self._stepping = threading.Lock()
        self._submitter = None
        self._writers = {}
        self._readers = {}

    def step(self, topk_ids: torch.Tensor | Sequence[int]) -> torch.Tensor:
        """Admit this step's experts, fetch this rank's share of each miss, and map each ID to its slot.

        On CUDA, one host thread submits all steps. Queue each read on the
        step's current stream before the next step. At eviction, wait_stream
        records an event after those reads. A single stream needs no events.
        """
        with self._stepping:
            return self._step(topk_ids)

    def _step(self, topk_ids) -> torch.Tensor:
        if self.failed is not None:
            raise RuntimeError(f"expert cache rank {self.tp_rank}: an earlier fetch failed ({self.failed})")
        if isinstance(topk_ids, Sequence):
            ids = torch.tensor(_id_rows(topk_ids)[0], dtype=torch.int64, device="cpu")
        else:
            ids = torch.as_tensor(topk_ids, device="cpu")
        if ids.dtype.is_floating_point or ids.dtype.is_complex or ids.dtype == torch.bool:
            raise TypeError(f"router expert IDs must be an integer tensor, got {ids.dtype}")
        ids = ids.resolve_neg().to("cpu", torch.int64)
        flat = ids.reshape(-1).tolist()
        stream = torch.cuda.current_stream(self.slots.device) if self.slots.is_cuda else None
        if stream is not None and self._submitter not in (None, threading.current_thread()):
            raise RuntimeError("CUDA expert cache steps must run on one submitting thread")
        for expert, slot, _ in self.policy.admit(flat):
            if stream is not None:
                for reader in self._readers.pop(slot, ()):
                    if reader != stream:
                        stream.wait_stream(reader)
            try:
                tiers = self.layout.fill(self.store, self.unit_ids[expert], self.tp_rank, self.tp_size,
                                         self.slots[slot])
            except Exception as exc:
                self.failed = f"{type(exc).__name__}: {exc}"
                raise
            for tier in tiers:
                self.served_by[tier] = self.served_by.get(tier, 0) + 1
            if stream is not None:
                self._writers[slot] = stream
        if stream is not None and flat:
            self._submitter = threading.current_thread()
            for slot in {self.policy.slot_of[e] for e in flat}:
                readers = self._readers.setdefault(slot, set())
                if stream not in readers and stream != self._writers[slot]:
                    stream.wait_stream(self._writers[slot])
                readers.add(stream)
        return torch.tensor([self.policy.slot_of[e] for e in flat], dtype=torch.int32, device="cpu").view(ids.shape)

    def named_tensors(self):
        return (("slots", self.slots),)
