"""TP ranks keep one hot/cold expert cache state from the router IDs alone (tessera#2748)."""
from __future__ import annotations

import inspect
import threading

import pytest

torch = pytest.importorskip("torch")

from _gated_transport import GatedTransport  # noqa: E402
from tessera.serving.expert_cache import ExpertCache, ExpertLru  # noqa: E402
from tessera.serving.residency import named_resident_tensors, resident_storage_bytes  # noqa: E402
from tessera.serving.tier_store import LoopbackRdmaTransport, RdmaRemoteRamdiskTier, TierStore  # noqa: E402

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
                       expert_bytes=EXPERT_BYTES, tp_rank=tp_rank, tp_size=tp_size)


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
    cache = ExpertCache(TierStore([tier]), list(units), num_slots=1, expert_bytes=EXPERT_BYTES, tp_rank=0, tp_size=1)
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
    ([[1.9, 0]], TypeError, "router expert IDs must be an integer tensor, got torch.float32"),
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
