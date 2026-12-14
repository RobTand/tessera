"""TP ranks keep one hot/cold expert cache state from the router IDs alone (tessera#2748)."""
from __future__ import annotations

from collections import UserList
from collections.abc import Sequence
from dataclasses import dataclass
import inspect
import struct
import threading

import pytest

torch = pytest.importorskip("torch")

from _gated_transport import GatedTransport  # noqa: E402
from tessera.serving.expert_cache import ExpertCache, ExpertLru, PrepackedSplit, SpanAssembly  # noqa: E402
from tessera.serving.residency import named_resident_tensors, resident_storage_bytes  # noqa: E402
from tessera.serving.tier_store import (  # noqa: E402
    LoopbackRdmaTransport, RdmaRemoteRamdiskTier, TierStore, rank_slice)

NUM_EXPERTS, NUM_SLOTS, EXPERT_BYTES, TOPK, TOKENS = 64, 16, 512, 4, 4


def test_lru_hand_worked_sequence_fills_lowest_free_slot_then_evicts_oldest_lowest_id():
    lru = ExpertLru(num_slots=2, num_experts=8)
    assert lru.admit([1, 0, 1]) == [(0, 0, None), (1, 1, None)]
    assert lru.admit([2]) == [(2, 0, 0)]          # 0 and 1 tie on step 0: the lower ID goes
    assert lru.admit([3, 1]) == [(3, 0, 2)]       # 1 is used this step, so 2 goes
    assert lru.admit([1, 3]) == []
    assert lru.slot_of == {1: 1, 3: 0} and lru.step_index == 4


def test_the_policy_takes_no_rank_clock_or_backend():
    assert list(inspect.signature(ExpertLru).parameters) == ["num_slots", "num_experts"]
    assert list(inspect.signature(ExpertLru.admit).parameters) == ["self", "topk_ids"]


@pytest.mark.parametrize("ids, message", [
    (list(range(3)), "step 0 routes 3 distinct experts; the cache has 2 slots"),
    ([0, 8], r"router expert IDs 0..8 are outside 0..7"),
    ([-1, 2], r"router expert IDs -1..2 are outside 0..7"),
])
def test_an_unservable_step_is_refused_by_name(ids, message):
    with pytest.raises(ValueError, match=message):
        ExpertLru(num_slots=2, num_experts=8).admit(ids)


def _units():
    gen = torch.Generator().manual_seed(17)
    return {f"expert.{e}": bytes(torch.randint(0, 256, (EXPERT_BYTES,), generator=gen, dtype=torch.uint8).tolist())
            for e in range(NUM_EXPERTS)}


def _router_stream(steps, seed=29):
    """Skewed routing, so experts go hot and cold: a Zipf-like weight over a drifting expert ranking."""
    gen = torch.Generator().manual_seed(seed)
    weights = 1.0 / torch.arange(1, NUM_EXPERTS + 1, dtype=torch.float64)
    for step in range(steps):
        ranking = torch.roll(torch.arange(NUM_EXPERTS), step // 250)
        picks = torch.multinomial(weights.expand(TOKENS, -1), TOPK, generator=gen)
        yield ranking[picks]


def _rank_cache(units, tp_rank, tp_size):
    """Each rank owns its transport, staging buffer, store and cache: nothing is shared."""
    tier = RdmaRemoteRamdiskTier(LoopbackRdmaTransport(units), memoryview(bytearray(EXPERT_BYTES)),
                                 bandwidth_bytes_per_s=1.0)
    return ExpertCache(TierStore([tier]), [f"expert.{e}" for e in range(NUM_EXPERTS)], num_slots=NUM_SLOTS,
                       layout=PrepackedSplit(EXPERT_BYTES), tp_rank=tp_rank, tp_size=tp_size)


def test_tp_1_2_4_8_ranks_hold_identical_slots_and_rank_shares_rebuild_every_resident_expert():
    units = _units()
    caches = {tp: [_rank_cache(units, rank, tp) for rank in range(tp)] for tp in (1, 2, 4, 8)}
    reference = ExpertLru(NUM_SLOTS, NUM_EXPERTS)
    misses = evictions = hits = 0
    for step, topk_ids in enumerate(_router_stream(4000)):
        expected = reference.admit(topk_ids.view(-1).tolist())
        misses += len(expected)
        hits += len(set(topk_ids.view(-1).tolist())) - len(expected)
        evictions += sum(victim is not None for _, _, victim in expected)
        for tp, ranks in caches.items():
            slot_maps = [cache.step(topk_ids) for cache in ranks]
            for cache, slot_map in zip(ranks, slot_maps):
                assert cache.policy.slot_of == reference.slot_of
                assert torch.equal(slot_map, slot_maps[0]) and slot_map.shape == topk_ids.shape
            if step % 97 == 0 or step == 3999:
                for expert, slot in reference.slot_of.items():
                    whole = torch.cat([cache.slots[slot] for cache in ranks])
                    assert torch.equal(whole, torch.frombuffer(bytearray(units[f"expert.{expert}"]), dtype=torch.uint8))
    # Slots fill once and are never freed, so every later miss evicts; both hot hits and cold misses occur.
    assert evictions == misses - NUM_SLOTS > 0 and hits > 0
    for tp, ranks in caches.items():
        assert [cache.served_by for cache in ranks] == [{"rdma_ramdisk": misses}] * tp
        assert {cache.slots.shape for cache in ranks} == {(NUM_SLOTS, EXPERT_BYTES // tp)}


def test_the_slot_buffer_is_declared_and_charged_once_per_rank():
    cache = _rank_cache(_units(), 1, 4)
    declared = list(named_resident_tensors(cache, "expert_cache"))
    assert [name for name, _ in declared] == ["expert_cache.slots"]
    assert declared[0][1] is cache.slots
    assert resident_storage_bytes(declared) == NUM_SLOTS * EXPERT_BYTES // 4


def test_a_failed_fetch_raises_instead_of_leaving_a_stale_slot():
    units = _units()
    del units["expert.5"]
    cache = _rank_cache(units, 0, 2)
    with pytest.raises(KeyError, match=r"expert.5: no tier holds bytes \[0, 256\)"):
        cache.step(torch.tensor([[5, 6]]))
    with pytest.raises(RuntimeError, match=r"expert cache rank 0: an earlier fetch failed \(KeyError: .expert.5: no tier"):
        cache.step(torch.tensor([[5, 6]]))


def test_a_concurrent_step_cannot_hit_a_slot_whose_fetch_has_not_finished():
    units = {"expert.0": b"A" * EXPERT_BYTES, "expert.1": b"B" * EXPERT_BYTES}
    transport = GatedTransport(units, gated="expert.1")
    tier = RdmaRemoteRamdiskTier(transport, memoryview(bytearray(EXPERT_BYTES)), bandwidth_bytes_per_s=1.0)
    cache = ExpertCache(TierStore([tier]), list(units), num_slots=1,
                        layout=PrepackedSplit(EXPERT_BYTES), tp_rank=0, tp_size=1)
    transport.release.set()
    cache.step([0])
    transport.release.clear()
    seen = {}

    def second_step():
        slot = int(cache.step([1])[0])
        seen["bytes"] = bytes(cache.slots[slot].tolist())

    first = threading.Thread(target=cache.step, args=([1],))
    second = threading.Thread(target=second_step)
    first.start()
    assert transport.entered.wait(30)
    second.start()
    second.join(0.5)  # unfixed, the second step reads a hit on the slot the first step is still filling
    transport.release.set()
    first.join(30)
    second.join(30)
    assert not first.is_alive() and not second.is_alive()
    assert seen["bytes"] == units["expert.1"]


@pytest.mark.parametrize("ids, message", [
    ([1.9, -0.5], "router expert IDs must be integers, got float"),
    ([True, 0], "router expert IDs must be integers, got bool"),
])
def test_the_policy_refuses_non_integer_router_ids_before_converting_them(ids, message):
    with pytest.raises(TypeError, match=message):
        ExpertLru(num_slots=2, num_experts=8).admit(ids)


@pytest.mark.parametrize("ids, error, message", [
    (torch.tensor([[1.9, 0.0]]), TypeError, "router expert IDs must be an integer tensor, got torch.float32"),
    (torch.tensor([[True, False]]), TypeError, "router expert IDs must be an integer tensor, got torch.bool"),
    (torch.tensor([[0, NUM_EXPERTS]]), ValueError, rf"router expert IDs 0..{NUM_EXPERTS} are outside 0..{NUM_EXPERTS - 1}"),
    ([[1.9, 0]], TypeError, "router expert IDs must be integers, got float"),
])
def test_the_cache_refuses_float_bool_and_out_of_range_router_ids(ids, error, message):
    cache = _rank_cache(_units(), 0, 2)
    with pytest.raises(error, match=message):
        cache.step(ids)
    assert cache.policy.slot_of == {} and cache.policy.step_index == 0


def test_a_transposed_router_id_tensor_maps_each_id_to_its_slot_in_place():
    cache = _rank_cache(_units(), 0, 2)
    ids = torch.tensor([[3, 9, 4], [9, 5, 3]], dtype=torch.int32).t()
    assert not ids.is_contiguous()
    slots = cache.step(ids)
    assert slots.shape == ids.shape
    assert all(int(slots[i, j]) == cache.policy.slot_of[int(ids[i, j])] for i in range(3) for j in range(2))


# A wire whose rank shard is not a contiguous byte range: an 8-byte header every rank
# needs, then rows of ROW_BYTES. Rank r's shard is the header plus its rows.
MAGIC, ROWS, ROW_BYTES = b"TWIR", 32, 16


@dataclass(frozen=True)
class _Span:
    """The fields of T#2912's ``ShardByteSpan``."""

    unit_id: str
    axis: str
    tp_rank: int
    tp_size: int
    plane: str
    offset_bytes: int
    length_bytes: int


def _wire(seed):
    gen = torch.Generator().manual_seed(seed)
    body = bytes(torch.randint(0, 256, (ROWS * ROW_BYTES,), generator=gen, dtype=torch.uint8).tolist())
    return MAGIC + struct.pack("<I", ROWS) + body


def _plan(unit_id, tp_rank, tp_size):
    rows = ROWS // tp_size
    return (_Span(unit_id, "row", tp_rank, tp_size, "header", 0, 8),
            _Span(unit_id, "row", tp_rank, tp_size, "body", 8 + tp_rank * rows * ROW_BYTES, rows * ROW_BYTES))


def _assemble(fetched):
    header, body = sorted(fetched, key=lambda span: span.offset_bytes)
    rows = body.length_bytes // ROW_BYTES
    return fetched[header][:4] + struct.pack("<I", rows) + fetched[body]


def _parse(blob):
    if blob[:4] != MAGIC:
        raise ValueError(f"foreign magic {blob[:4]!r}")
    (rows,) = struct.unpack("<I", blob[4:8])
    return rows, blob[8:]


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_a_multi_span_wire_shard_is_fetched_assembled_and_parses_on_every_rank(tp_size):
    wires = {f"expert.{e}": _wire(e) for e in range(4)}
    shard_bytes = 8 + ROWS // tp_size * ROW_BYTES
    for rank in range(tp_size):
        tier = RdmaRemoteRamdiskTier(LoopbackRdmaTransport(wires), memoryview(bytearray(ROWS * ROW_BYTES)),
                                     bandwidth_bytes_per_s=1.0)
        cache = ExpertCache(TierStore([tier]), list(wires), num_slots=2, tp_rank=rank, tp_size=tp_size,
                            layout=SpanAssembly(_plan, _assemble, shard_bytes))
        assert cache.slots.shape == (2, shard_bytes)
        for expert in (3, 1):
            slot = int(cache.step([expert])[0])
            rows, body = _parse(bytes(cache.slots[slot].tolist()))
            lo = rank * rows * ROW_BYTES
            assert rows == ROWS // tp_size and body == wires[f"expert.{expert}"][8 + lo:8 + lo + rows * ROW_BYTES]
        assert cache.served_by == {"rdma_ramdisk": 4}


def test_an_assembled_shard_of_the_wrong_size_is_refused_and_stops_the_cache():
    wires = {"expert.0": _wire(0), "expert.1": _wire(1)}
    tier = RdmaRemoteRamdiskTier(LoopbackRdmaTransport(wires), memoryview(bytearray(ROWS * ROW_BYTES)),
                                 bandwidth_bytes_per_s=1.0)
    cache = ExpertCache(TierStore([tier]), list(wires), num_slots=1, tp_rank=1, tp_size=2,
                        layout=SpanAssembly(_plan, _assemble, 8 + ROWS * ROW_BYTES))
    with pytest.raises(ValueError, match=rf"expert.0: assembled rank shard is {8 + ROWS // 2 * ROW_BYTES} B; "
                                         rf"the slot holds {8 + ROWS * ROW_BYTES} B"):
        cache.step([0])
    with pytest.raises(RuntimeError, match="an earlier fetch failed"):
        cache.step([1])


def test_rank_slice_refuses_a_negative_size_and_serves_an_empty_slice():
    with pytest.raises(ValueError, match="expert.0: -4 B cannot split evenly for rank 0 of 2"):
        rank_slice("expert.0", -4, 0, 2)
    empty = rank_slice("expert.0", 0, 1, 2)
    assert (empty.offset_bytes, empty.length_bytes) == (0, 0)
    tier = RdmaRemoteRamdiskTier(LoopbackRdmaTransport({"expert.0": b""}), memoryview(bytearray(0)),
                                 bandwidth_bytes_per_s=1.0)
    assert TierStore([tier]).read_into(empty, torch.empty(0, dtype=torch.uint8)) == "rdma_ramdisk"


def test_span_scratch_stays_on_the_host_under_an_ambient_default_device():
    wires = {f"expert.{e}": _wire(e) for e in range(2)}
    tier = RdmaRemoteRamdiskTier(LoopbackRdmaTransport(wires), memoryview(bytearray(ROWS * ROW_BYTES)),
                                 bandwidth_bytes_per_s=1.0)
    cache = ExpertCache(TierStore([tier]), list(wires), num_slots=1, tp_rank=1, tp_size=2,
                        layout=SpanAssembly(_plan, _assemble, 8 + ROWS // 2 * ROW_BYTES))
    with torch.device("meta"):  # stands in for torch.device("cuda") on a host without a GPU
        slot = int(cache.step([1])[0])
    rows, body = _parse(bytes(cache.slots[slot].tolist()))
    assert rows == ROWS // 2 and body == wires["expert.1"][8 + rows * ROW_BYTES:]


def test_a_zero_byte_assembled_shard_fills_a_zero_byte_slot():
    tier = RdmaRemoteRamdiskTier(LoopbackRdmaTransport({"expert.0": b""}), memoryview(bytearray(0)),
                                 bandwidth_bytes_per_s=1.0)
    cache = ExpertCache(TierStore([tier]), ["expert.0"], num_slots=1, tp_rank=0, tp_size=1,
                        layout=SpanAssembly(lambda unit, r, tp: (), lambda fetched: b"", 0))
    assert cache.step([0]).tolist() == [0] and cache.slots.shape == (1, 0) and cache.failed is None


@pytest.mark.parametrize("ids", [[True, 0], [[0, 1], [2, False]], [1, 2.0]])
def test_a_python_sequence_with_a_bool_or_non_integer_is_refused_before_tensor_promotion(ids):
    cache = _rank_cache(_units(), 0, 2)
    with pytest.raises(TypeError, match="router expert IDs must be integers, got (bool|float)"):
        cache.step(ids)
    assert cache.policy.step_index == 0


class _Ids(Sequence):
    """A ``Sequence`` that is neither a list nor a tuple."""

    def __init__(self, items):
        self._items = items

    def __getitem__(self, index):
        return self._items[index]

    def __len__(self):
        return len(self._items)


@pytest.mark.parametrize("ids, found", [
    (UserList([[True, 0]]), "bool"), ([UserList([0, True])], "bool"), (_Ids([_Ids([1, False])]), "bool"),
    ((UserList([_Ids([2, 1.0])]),), "float"), ("01", "str"), (b"\x01\x00", "bytes"), (bytearray(b"\x01"), "bytearray"),
])
def test_a_custom_sequence_with_a_bool_or_non_integer_is_refused_before_tensor_promotion(ids, found):
    cache = _rank_cache(_units(), 0, 2)
    with pytest.raises(TypeError, match=f"router expert IDs must be integers, got {found}$"):
        cache.step(ids)
    assert cache.policy.slot_of == {} and cache.policy.step_index == 0


@pytest.mark.parametrize("ids", [UserList([[1, 0]]), _Ids([_Ids([1, 0])]), torch.tensor([[1, 0]]).numpy()])
def test_a_custom_sequence_or_array_of_integers_maps_each_id_to_its_slot(ids):
    cache = _rank_cache(_units(), 0, 2)
    assert cache.step(ids).tolist() == [[1, 0]] and cache.policy.slot_of == {0: 0, 1: 1}


@pytest.mark.parametrize("ids", [UserList([[], [1]]), [[1], [1, 0]], [1, [0]], _Ids([_Ids([1]), 0])])
def test_a_ragged_sequence_of_ids_is_refused_before_it_drops_an_id(ids):
    cache = _rank_cache(_units(), 0, 2)
    with pytest.raises(ValueError, match="router expert IDs must be rectangular"):
        cache.step(ids)
    assert cache.policy.slot_of == {} and cache.policy.step_index == 0


class _Flips(Sequence):
    """Gives ``0`` on the first read of an index and ``True`` on each later read."""

    def __init__(self, length):
        self.reads = [0] * length

    def __getitem__(self, index):
        self.reads[index] += 1
        return 0 if self.reads[index] == 1 else True

    def __len__(self):
        return len(self.reads)


def test_a_custom_sequence_is_read_once_so_a_second_read_cannot_slip_a_bool_past_the_check():
    cache, ids = _rank_cache(_units(), 0, 2), _Flips(1)
    assert cache.step(UserList([ids])).tolist() == [[0]]
    assert cache.policy.slot_of == {0: 0} and ids.reads == [1]


@pytest.mark.parametrize("ids, shape", [(UserList([]), (0,)), (UserList([[], []]), (2, 0)), (_Ids([_Ids([])]), (1, 0))])
def test_a_rectangular_empty_sequence_keeps_its_shape(ids, shape):
    cache = _rank_cache(_units(), 0, 2)
    assert cache.step(ids).shape == shape and cache.policy.slot_of == {} and cache.policy.step_index == 1


def test_an_empty_step_admits_nothing_and_still_counts_the_step():
    cache = _rank_cache(_units(), 0, 2)
    slots = cache.step([])
    assert slots.dtype == torch.int32 and slots.shape == (0,)
    assert cache.policy.step_index == 1 and cache.policy.slot_of == {}
    assert cache.step([[]]).shape == (1, 0)
    lru = ExpertLru(num_slots=2, num_experts=8)
    assert lru.admit([]) == [] and lru.step_index == 1
    with pytest.raises(TypeError, match="router expert IDs must be integers, got bool"):
        lru.admit([True, 0])


class _AsyncPinnedBackend:
    """Copies from page-locked host memory with non_blocking=True, as Tier 1 does."""

    name, bandwidth_bytes_per_s = "async_pinned", 1.0

    def __init__(self, units):
        self.units = {k: torch.frombuffer(bytearray(v), dtype=torch.uint8).pin_memory() for k, v in units.items()}

    def serves(self, desc):
        return desc.unit_id in self.units

    def read_into(self, desc, out):
        out.copy_(self.units[desc.unit_id][desc.offset_bytes:desc.offset_bytes + desc.length_bytes], non_blocking=True)


def test_cuda_a_hit_on_another_stream_waits_for_the_pending_fill_of_its_slot():
    if not torch.cuda.is_available():
        pytest.skip("cross-stream slot ordering requires a GPU")
    nbytes = 1 << 20
    units = {"expert.0": b"A" * nbytes, "expert.1": b"B" * nbytes}
    cache = ExpertCache(TierStore([_AsyncPinnedBackend(units)]), list(units), num_slots=1,
                        layout=PrepackedSplit(nbytes), tp_rank=0, tp_size=1, device="cuda")
    writer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    stale = 0
    for i in range(16):
        expert = (i + 1) % 2
        with torch.cuda.stream(writer):
            torch.cuda._sleep(50_000_000)  # holds the fill on the writer stream behind ~20 ms of work
            cache.step([expert])
        with torch.cuda.stream(reader):
            seen = cache.slots[int(cache.step([expert])[0])].clone()
        torch.cuda.synchronize()
        stale += int(not bool((seen == ord("A") + expert).all()))
    assert stale == 0


def test_cuda_eviction_waits_for_the_fill_stream_and_every_hit_reader(monkeypatch):
    cache = _rank_cache(_units(), 0, 1)
    cache.policy = ExpertLru(1, NUM_EXPERTS)
    storage = cache.slots

    class Slots:
        is_cuda, device = True, "cuda"
        def __getitem__(self, slot):
            return storage[slot]

    class Stream:
        def __init__(self):
            self.seen = {}

        def wait_event(self, event):
            self.seen.update(event.snapshot)

        def wait_stream(self, other):
            self.seen.update(other.seen)

    class Event:
        def record(self, stream):
            self.snapshot = stream.seen.copy()

    cache.slots = Slots()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: current)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    for reader in range(3):
        current = Stream()
        assert cache.step([0]).tolist() == [0]
        current.seen[reader] = "read"
    current = Stream()
    fill = cache.layout.fill

    def overwrite(*args):
        assert current.seen == {0: "read", 1: "read", 2: "read"}
        return fill(*args)

    monkeypatch.setattr(cache.layout, "fill", overwrite)
    assert cache.step([1]).tolist() == [0]
