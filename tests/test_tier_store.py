"""Bandwidth-ordered tiers serving rank-local byte slices (tessera#2748)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import re
import threading

import pytest

torch = pytest.importorskip("torch")

from _gated_transport import GatedTransport  # noqa: E402
from tessera.serving.host_topology import HostMemoryTopology  # noqa: E402
from tessera.serving.tier_store import (  # noqa: E402
    LoopbackRdmaTransport, PinnedHostTier, RdmaRemoteRamdiskTier, TierStore, fetch_shared_tables,
    rank_slice)

UMA = {
    "gb10": HostMemoryTopology("cuda:0", "cuda", True, None, False, "unified memory GPU (is_integrated=1): host spill frees 0 B"),
    "mps": HostMemoryTopology("mps", "mps", True, False, False, "Apple Silicon MPS uses unified memory; host spill frees 0 B"),
    "cpu": HostMemoryTopology("cpu", "cpu", None, False, False, "device type 'cpu' is not a discrete GPU"),
}


def _units(count=3, nbytes=4096, seed=5):
    gen = torch.Generator().manual_seed(seed)
    return {f"expert.{i}": bytes(torch.randint(0, 256, (nbytes,), generator=gen, dtype=torch.uint8).tolist())
            for i in range(count)}


def _rdma_tier(units, staging_bytes=4096, bandwidth=12.5e9, name="rdma_ramdisk"):
    return RdmaRemoteRamdiskTier(LoopbackRdmaTransport(units), memoryview(bytearray(staging_bytes)),
                                 bandwidth_bytes_per_s=bandwidth, name=name)


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_rank_slices_tile_the_unit_and_concatenate_to_its_exact_bytes(tp_size):
    units = _units()
    store = TierStore([_rdma_tier(units)])
    for unit_id, data in units.items():
        parts = []
        for rank in range(tp_size):
            desc = rank_slice(unit_id, len(data), rank, tp_size)
            assert (desc.offset_bytes, desc.length_bytes) == (rank * len(data) // tp_size, len(data) // tp_size)
            out = torch.empty(desc.length_bytes, dtype=torch.uint8)
            assert store.read_into(desc, out) == "rdma_ramdisk"
            parts.append(out)
        assert torch.equal(torch.cat(parts), torch.frombuffer(bytearray(data), dtype=torch.uint8))


def test_an_uneven_split_is_refused_by_unit_name():
    with pytest.raises(ValueError, match="expert.0: 4097 B cannot split evenly for rank 0 of 2"):
        rank_slice("expert.0", 4097, 0, 2)
    with pytest.raises(ValueError, match="rank 2 of 2"):
        rank_slice("expert.0", 4096, 2, 2)


def test_the_fastest_tier_holding_the_unit_serves_and_order_is_by_bandwidth():
    units = _units()
    slow = _rdma_tier({"expert.0": units["expert.0"], "expert.1": units["expert.1"]}, bandwidth=1.0, name="slow")
    fast = _rdma_tier({"expert.0": units["expert.0"]}, bandwidth=2.0, name="fast")
    store = TierStore([slow, fast])
    assert store.tiers == ("fast", "slow")
    out = torch.empty(2048, dtype=torch.uint8)
    assert store.read_into(rank_slice("expert.0", 4096, 1, 2), out) == "fast"
    assert store.read_into(rank_slice("expert.1", 4096, 1, 2), out) == "slow"
    assert torch.equal(out, torch.frombuffer(bytearray(units["expert.1"][2048:]), dtype=torch.uint8))
    with pytest.raises(KeyError, match=r"expert.2: no tier holds bytes \[0, 2048\) \(fast, slow\)"):
        store.read_into(rank_slice("expert.2", 4096, 0, 2), out)


@dataclass(frozen=True)
class _ForeignSpan:
    """Another module's span type with the descriptor's fields, as sharding.ShardByteSpan will be."""

    unit_id: str
    axis: int
    tp_rank: int
    tp_size: int
    offset_bytes: int
    length_bytes: int


@pytest.mark.parametrize("out, desc, message", [
    (torch.empty(1024, dtype=torch.int8), _ForeignSpan("expert.0", 0, 0, 4, 0, 1024), "contiguous 1-D torch.uint8"),
    (torch.empty(2, 512, dtype=torch.uint8), _ForeignSpan("expert.0", 0, 0, 4, 0, 1024), "contiguous 1-D torch.uint8"),
    (torch.empty(2048, dtype=torch.uint8)[::2], _ForeignSpan("expert.0", 0, 0, 4, 0, 1024), "contiguous 1-D"),
    (torch.empty(1000, dtype=torch.uint8), _ForeignSpan("expert.0", 0, 0, 4, 0, 1024), "holds 1000 B; slice is 1024 B"),
    (torch.empty(1024, dtype=torch.uint8), _ForeignSpan("expert.0", 0, 0, 4, -1, 1024), "at offset -1"),
])
def test_every_destination_and_span_check_precedes_the_copy(out, desc, message):
    store = TierStore([_rdma_tier(_units())])
    before = out.clone()
    with pytest.raises(ValueError, match=message):
        store.read_into(desc, out)
    assert torch.equal(out, before)


def test_a_span_past_the_end_of_the_unit_is_held_by_no_tier():
    store = TierStore([_rdma_tier(_units())])
    out = torch.empty(1024, dtype=torch.uint8)
    with pytest.raises(KeyError, match=r"expert.0: no tier holds bytes \[3584, 4608\) \(rdma_ramdisk\)"):
        store.read_into(_ForeignSpan("expert.0", "row", 3, 4, 3584, 1024), out)


def test_a_slice_larger_than_the_fixed_staging_buffer_is_refused():
    store = TierStore([_rdma_tier(_units(), staging_bytes=1024)])
    with pytest.raises(ValueError, match="slice of expert.0 is 2048 B; the staging buffer holds 1024 B"):
        store.read_into(rank_slice("expert.0", 4096, 0, 2), torch.empty(2048, dtype=torch.uint8))


def test_a_fast_rdma_tier_with_too_small_staging_falls_through_to_a_slower_tier():
    units = {"u": b"01234567"}
    fast = _rdma_tier(units, staging_bytes=4, bandwidth=2.0, name="fast")
    slow = _rdma_tier(units, staging_bytes=8, bandwidth=1.0, name="slow")
    span = rank_slice("u", 8, 0, 1)
    assert not fast.serves(span)
    assert slow.serves(span)
    out = torch.empty(8, dtype=torch.uint8)
    assert TierStore([fast, slow]).read_into(span, out) == "slow"
    assert bytes(out.tolist()) == b"01234567"


def test_generation_bound_reads_skip_stale_or_unattested_tiers_and_refuse_when_none_match(monkeypatch):
    from tessera.serving import tier_store

    monkeypatch.setattr(tier_store, "_pinned", lambda nbytes: torch.empty(nbytes, dtype=torch.uint8))
    fresh_bytes, stale_bytes = b"FRESH_HD" + b"FRESH_BD", b"STALE_HD" + b"STALE_BD"
    gen_fresh, gen_stale = b"gen-fresh-digest", b"gen-stale-digest"
    header = tier_store.ByteSlice("u", "row", 0, 2, 0, 8, generation=gen_fresh)
    body = tier_store.ByteSlice("u", "row", 0, 2, 8, 8, generation=gen_fresh)

    # Positive control: matching generation across Tier 1 (header) and Tier 2 (full) succeeds.
    fast_fresh = PinnedHostTier(_DISCRETE, {"u": torch.frombuffer(bytearray(fresh_bytes), dtype=torch.uint8)},
                                bandwidth_bytes_per_s=2.0, owned=[header],
                                generations={"u": gen_fresh}, name="fast_fresh")
    slow_fresh = RdmaRemoteRamdiskTier(LoopbackRdmaTransport({"u": fresh_bytes}, generations={"u": gen_fresh}),
                                       memoryview(bytearray(16)), bandwidth_bytes_per_s=1.0, name="slow_fresh")
    out_h, out_b = torch.empty(8, dtype=torch.uint8), torch.empty(8, dtype=torch.uint8)
    ok_store = TierStore([fast_fresh, slow_fresh])
    assert ok_store.read_into(header, out_h) == "fast_fresh"
    assert ok_store.read_into(body, out_b) == "slow_fresh"
    assert bytes(out_h.tolist()) == b"FRESH_HD" and bytes(out_b.tolist()) == b"FRESH_BD"

    # Negative control: Tier 1 holds fresh header, Tier 2 holds stale full unit -> body read fails closed.
    slow_stale = RdmaRemoteRamdiskTier(LoopbackRdmaTransport({"u": stale_bytes}, generations={"u": gen_stale}),
                                       memoryview(bytearray(16)), bandwidth_bytes_per_s=1.0, name="slow_stale")
    mixed_store = TierStore([fast_fresh, slow_stale])
    assert mixed_store.read_into(header, out_h) == "fast_fresh"
    assert not slow_stale.serves(body)
    with pytest.raises(KeyError, match=f"u: no tier holds bytes \\[8, 16\\) for generation {gen_fresh.hex()[:16]}"):
        mixed_store.read_into(body, out_b)

    # Unattested Tier 2 and unattested custom TierBackend are refused fail-closed for generation-bound reads.
    slow_unattested = _rdma_tier({"u": stale_bytes}, staging_bytes=16, bandwidth=1.0, name="unattested")
    assert not slow_unattested.serves(body)
    with pytest.raises(KeyError, match="for generation"):
        TierStore([fast_fresh, slow_unattested]).read_into(body, out_b)

    class _LegacyBackend:
        name, bandwidth_bytes_per_s = "legacy", 3.0
        def serves(self, desc): return True
        def read_into(self, desc, out): out.fill_(0)

    with pytest.raises(KeyError, match="for generation"):
        TierStore([_LegacyBackend()]).read_into(body, out_b)

    # Staging capacity diagnostic never blames a wrong-generation tier.
    small_stale = RdmaRemoteRamdiskTier(LoopbackRdmaTransport({"u": stale_bytes}, generations={"u": gen_stale}),
                                        memoryview(bytearray(4)), bandwidth_bytes_per_s=2.0, name="small_stale")
    small_fresh = RdmaRemoteRamdiskTier(LoopbackRdmaTransport({"u": fresh_bytes}, generations={"u": gen_fresh}),
                                        memoryview(bytearray(4)), bandwidth_bytes_per_s=1.0, name="small_fresh")
    with pytest.raises(KeyError, match="for generation"):
        TierStore([small_stale]).read_into(body, out_b)
    with pytest.raises(ValueError, match="small_fresh: slice of u is 8 B; the staging buffer holds 4 B"):
        TierStore([small_stale, small_fresh]).read_into(body, out_b)

    # Direct read_into, empty generation, and owned/generations mismatch all fail closed.
    with pytest.raises(ValueError, match="generation"):
        slow_stale.read_into(body, out_b)
    with pytest.raises(ValueError, match="generation"):
        fast_fresh.read_into(tier_store.ByteSlice("u", "row", 0, 2, 0, 8, generation=gen_stale), out_h)
    with pytest.raises(ValueError, match="non-empty bytes"):
        ok_store.read_into(tier_store.ByteSlice("u", "row", 0, 2, 0, 8, generation=b""), out_h)
    with pytest.raises(ValueError, match="generation"):
        PinnedHostTier(_DISCRETE, {"u": torch.frombuffer(bytearray(fresh_bytes), dtype=torch.uint8)},
                       bandwidth_bytes_per_s=1.0, owned=[header], generations={"u": gen_stale})


def test_rdma_generation_read_is_atomic_and_refuses_transport_without_read_generation():
    from tessera.serving import tier_store

    gen_v1, gen_v2 = b"gen-v1-digest-00", b"gen-v2-digest-00"
    v1_bytes, v2_bytes = b"AAAAAAAA", b"BBBBBBBB"
    span_v1 = tier_store.ByteSlice("u", "row", 0, 1, 0, 8, generation=gen_v1)

    # A transport with unit_generation + read but NO atomic read_generation is ineligible fail-closed.
    class _UncheckedReadTransport:
        def unit_bytes(self, unit_id): return len(v1_bytes) if unit_id == "u" else None
        def unit_generation(self, unit_id): return gen_v1 if unit_id == "u" else None
        def read(self, unit_id, offset, into):
            into[:] = v2_bytes[offset:offset + into.nbytes]
            return into.nbytes

    unchecked = RdmaRemoteRamdiskTier(_UncheckedReadTransport(), memoryview(bytearray(8)),
                                      bandwidth_bytes_per_s=2.0, name="unchecked")
    assert not unchecked.serves(span_v1)
    out = torch.zeros(8, dtype=torch.uint8)
    with pytest.raises(KeyError, match=f"for generation {gen_v1.hex()[:16]}"):
        TierStore([unchecked]).read_into(span_v1, out)
    with pytest.raises(ValueError, match="read_generation"):
        unchecked.read_into(span_v1, out)
    assert out.tolist() == [0] * 8

    # A transport that refreshes after serves()/unit_generation() and before read_generation() refuses cleanly.
    class _RefreshingTransport(LoopbackRdmaTransport):
        def __init__(self):
            super().__init__({"u": v1_bytes}, generations={"u": gen_v1})
            self.checks = 0

        def unit_generation(self, unit_id):
            got = super().unit_generation(unit_id)
            self.checks += 1
            if self.checks == 2:  # right after TierStore + serves() check, before read_into executes
                self._entries["u"] = (memoryview(v2_bytes), gen_v2)
            return got

    refreshing = RdmaRemoteRamdiskTier(_RefreshingTransport(), memoryview(bytearray(8)),
                                       bandwidth_bytes_per_s=2.0, name="refreshing")
    with pytest.raises(ValueError, match=f"generation is {gen_v2.hex()[:16]}; requested {gen_v1.hex()[:16]}"):
        TierStore([refreshing]).read_into(span_v1, out)
    assert out.tolist() == [0] * 8

    # Zero-byte generation-bound spans also invoke atomic read_generation (cannot slip past a refresh).
    zero_span = tier_store.ByteSlice("u", "row", 0, 1, 0, 0, generation=gen_v1)
    refreshing_zero = RdmaRemoteRamdiskTier(_RefreshingTransport(), memoryview(bytearray(0)),
                                            bandwidth_bytes_per_s=2.0, name="refreshing_zero")
    with pytest.raises(ValueError, match=f"generation is {gen_v2.hex()[:16]}; requested {gen_v1.hex()[:16]}"):
        TierStore([refreshing_zero]).read_into(zero_span, torch.empty(0, dtype=torch.uint8))


_GEN = b"gen-v1-digest-00"


@pytest.mark.parametrize("generation, length, completed", [
    (generation, length, completed) for generation in (None, _GEN)
    for length, completed in ((8, 7), (8, 9), (8, None), (8, 8.0), (1, True))] + [(_GEN, 0, False)])
def test_a_transport_count_that_is_not_the_slice_length_is_refused_before_the_copy_out(generation, length, completed):
    from tessera.serving import tier_store

    class _Counting(LoopbackRdmaTransport):
        """Lands every byte in staging, then reports ``completed``."""

        def read(self, unit_id, offset, into):
            super().read(unit_id, offset, into)
            return completed

        def read_generation(self, unit_id, generation, offset, into):
            super().read_generation(unit_id, generation, offset, into)
            return completed

    def tier(transport):
        return RdmaRemoteRamdiskTier(transport({"u": b"01234567"}, generations=generation and {"u": generation}),
                                     memoryview(bytearray(8)), bandwidth_bytes_per_s=1.0)

    span = tier_store.ByteSlice("u", "row", 0, 1, 0, length, generation=generation)
    out = torch.full((length,), 0xEE, dtype=torch.uint8)
    assert TierStore([tier(LoopbackRdmaTransport)]).read_into(span, out) == "rdma_ramdisk"
    assert bytes(out.tolist()) == b"01234567"[:length]
    for read_into in (TierStore([tier(_Counting)]).read_into, tier(_Counting).read_into):
        out.fill_(0xEE)
        with pytest.raises(OSError, match=re.escape(f"rdma_ramdisk: read of u completed {completed!r} of {length} B")):
            read_into(span, out)
        assert out.tolist() == [0xEE] * length


def test_a_destination_that_overlaps_staging_is_refused_before_the_transport_reads():
    from tessera.serving import tier_store

    class _Short(LoopbackRdmaTransport):
        """Lands seven of the eight bytes and reports seven."""

        calls = 0

        def read(self, unit_id, offset, into):
            self.calls += 1
            into[:7] = b"0123456"
            return 7

    staging = bytearray(b"ABCDEFGHIJKLMNOP")
    transport = _Short({"u": b"01234567"})
    tier = RdmaRemoteRamdiskTier(transport, memoryview(staging), bandwidth_bytes_per_s=1.0)
    span = tier_store.ByteSlice("u", "row", 0, 1, 0, 8)
    for out in (torch.frombuffer(staging, dtype=torch.uint8)[:8], torch.frombuffer(staging, dtype=torch.uint8)[7:15]):
        for read_into in (TierStore([tier]).read_into, tier.read_into):
            with pytest.raises(ValueError, match="rdma_ramdisk: destination for u overlaps the staging buffer"):
                read_into(span, out)
    assert staging == bytearray(b"ABCDEFGHIJKLMNOP") and transport.calls == 0
    with pytest.raises(OSError, match="rdma_ramdisk: read of u completed 7 of 8 B"):
        tier.read_into(span, torch.frombuffer(staging, dtype=torch.uint8)[8:16])
    assert staging == bytearray(b"0123456HIJKLMNOP") and transport.calls == 1


def test_a_concurrent_read_cannot_overwrite_staging_before_the_first_read_copies_out():
    units = {"expert.a": b"A" * 1024, "expert.b": b"B" * 1024}
    transport = GatedTransport(units, gated="expert.a")
    store = TierStore([RdmaRemoteRamdiskTier(transport, memoryview(bytearray(1024)), bandwidth_bytes_per_s=1.0)])
    out_a, out_b = torch.empty(1024, dtype=torch.uint8), torch.empty(1024, dtype=torch.uint8)
    first = threading.Thread(target=store.read_into, args=(rank_slice("expert.a", 1024, 0, 1), out_a))
    second = threading.Thread(target=store.read_into, args=(rank_slice("expert.b", 1024, 0, 1), out_b))
    first.start()
    assert transport.entered.wait(30)
    second.start()
    second.join(0.5)  # unfixed, the second read finishes here and overwrites the shared staging bytes
    transport.release.set()
    first.join(30)
    second.join(30)
    assert not first.is_alive() and not second.is_alive()
    assert bytes(out_a.tolist()) == units["expert.a"] and bytes(out_b.tolist()) == units["expert.b"]


_DISCRETE = HostMemoryTopology("cuda:0", "cuda", False, True, True, "verified discrete GPU with mapped pinned-host memory")


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_each_rank_pins_only_its_own_spans_and_serves_them_at_global_offsets(monkeypatch, tp_size):
    from tessera.serving import tier_store

    monkeypatch.setattr(tier_store, "_pinned", lambda nbytes: torch.empty(nbytes, dtype=torch.uint8))
    units = {k: torch.frombuffer(bytearray(v), dtype=torch.uint8) for k, v in _units(count=3, nbytes=4096).items()}
    total = sum(t.numel() for t in units.values())
    for rank in range(tp_size):
        owned = [rank_slice(unit_id, 4096, rank, tp_size) for unit_id in units]
        host = PinnedHostTier(_DISCRETE, units, bandwidth_bytes_per_s=2.0, owned=owned)
        assert sum(t.numel() for _, t in host.named_tensors()) == total // tp_size
        rdma = _rdma_tier({k: bytes(v.tolist()) for k, v in units.items()}, bandwidth=1.0)
        store = TierStore([host, rdma])
        for desc in owned:
            out = torch.empty(desc.length_bytes, dtype=torch.uint8)
            assert store.read_into(desc, out) == "pinned_host"
            assert torch.equal(out, units[desc.unit_id][desc.offset_bytes:desc.offset_bytes + desc.length_bytes])
        if tp_size > 1:
            other = rank_slice("expert.0", 4096, (rank + 1) % tp_size, tp_size)
            assert store.read_into(other, torch.empty(other.length_bytes, dtype=torch.uint8)) == "rdma_ramdisk"


@pytest.mark.parametrize("owned", [[(0, 2), (2, 2)], [(2, 2), (0, 2)], [(0, 3), (2, 2)]])
def test_adjacent_or_overlapping_owned_spans_pin_once_and_serve_a_read_across_their_boundary(monkeypatch, owned):
    from tessera.serving import tier_store

    monkeypatch.setattr(tier_store, "_pinned", lambda nbytes: torch.empty(nbytes, dtype=torch.uint8))
    unit = torch.arange(8, dtype=torch.uint8)
    host = PinnedHostTier(_DISCRETE, {"expert.0": unit}, bandwidth_bytes_per_s=1.0,
                          owned=[_ForeignSpan("expert.0", "row", 0, 2, off, n) for off, n in owned])
    assert sum(t.numel() for _, t in host.named_tensors()) == 4
    out = torch.empty(2, dtype=torch.uint8)
    assert TierStore([host]).read_into(_ForeignSpan("expert.0", "row", 0, 2, 1, 2), out) == "pinned_host"
    assert out.tolist() == [1, 2]


def test_an_owned_span_outside_its_unit_is_refused_by_name(monkeypatch):
    from tessera.serving import tier_store

    monkeypatch.setattr(tier_store, "_pinned", lambda nbytes: torch.empty(nbytes, dtype=torch.uint8))
    with pytest.raises(ValueError, match=r"expert.0: owned span \[3072, 5120\) lies outside the unit's 4096 B"):
        PinnedHostTier(_DISCRETE, {"expert.0": torch.zeros(4096, dtype=torch.uint8)}, bandwidth_bytes_per_s=1.0,
                       owned=[_ForeignSpan("expert.0", "row", 1, 2, 3072, 2048)])


@pytest.mark.parametrize("kind", sorted(UMA))
def test_tier1_pinned_host_is_refused_on_unified_memory_before_any_allocation(kind):
    with pytest.raises(ValueError, match=re.escape(f"TierStore pinned_host requires a verified discrete GPU ({UMA[kind].reason})")):
        PinnedHostTier(UMA[kind], {"expert.0": torch.zeros(4096, dtype=torch.uint8)}, bandwidth_bytes_per_s=1.0)


def test_cuda_live_tier1_and_tier2_serve_bit_exact_rank_slices_into_device_buffers():
    if not torch.cuda.is_available():
        pytest.skip("live Tier 1 pinned host check requires a GPU")
    from tessera.serving.host_topology import detect_host_topology, reset_topology_cache_for_tests

    reset_topology_cache_for_tests()
    topo = detect_host_topology(torch.device("cuda"))
    units = _units(count=4, nbytes=1 << 20)
    tensors = {k: torch.frombuffer(bytearray(v), dtype=torch.uint8) for k, v in units.items()}
    if getattr(torch.cuda.get_device_properties(0), "is_integrated", 1):
        assert not topo.discrete_mapped_host
        with pytest.raises(ValueError, match="requires a verified discrete GPU"):
            PinnedHostTier(topo, tensors, bandwidth_bytes_per_s=1.0)
        pytest.skip(f"unified memory GPU: Tier 1 refused ({topo.reason})")
    assert topo.discrete_mapped_host, f"expected verified discrete mapped host: {topo.reason}"
    host = PinnedHostTier(topo, {k: tensors[k] for k in ("expert.0", "expert.1")}, bandwidth_bytes_per_s=2.0)
    assert all(t.is_pinned() for _, t in host.named_tensors())
    store = TierStore([_rdma_tier(units, staging_bytes=1 << 20, bandwidth=1.0), host])
    assert store.tiers == ("pinned_host", "rdma_ramdisk")
    for tp_size in (1, 2, 4):
        for unit_id in units:
            parts = []
            for rank in range(tp_size):
                desc = rank_slice(unit_id, 1 << 20, rank, tp_size)
                out = torch.empty(desc.length_bytes, dtype=torch.uint8, device="cuda")
                served = store.read_into(desc, out)
                assert served == ("pinned_host" if unit_id in ("expert.0", "expert.1") else "rdma_ramdisk")
                parts.append(out)
            assert torch.equal(torch.cat(parts).cpu(), tensors[unit_id])


def test_each_shared_table_is_read_once_whatever_number_of_units_names_it():
    """tessera#2934: 31,488 routed units name a few tables; the store reads each table once.

    ``fetch_shared_tables`` takes the distinct digests (a mapping), so twelve
    units that name two tables cost two reads, each the whole table.  It moves
    bytes and checks none: each reader checks the table against the unit that
    names it (``shared_alphabet.verify_table``, ``tests/test_tp_byte_slices.py``).
    """
    import hashlib

    tables = {hashlib.sha256(table).hexdigest(): table for table in (b"\x01" * 4096, b"\x02" * 4096)}
    reads = []

    class Counting(LoopbackRdmaTransport):
        def read(self, unit_id, offset, into):
            reads.append((unit_id, offset, into.nbytes))
            return super().read(unit_id, offset, into)

    store = TierStore([RdmaRemoteRamdiskTier(
        Counting({f"alphabet.{key}": table for key, table in tables.items()}),
        memoryview(bytearray(4096)), bandwidth_bytes_per_s=12.5e9)])
    named = [key for key in tables for _unit in range(6)]
    assert fetch_shared_tables(store, {key: 4096 for key in named}) == tables
    assert sorted(reads) == [(f"alphabet.{key}", 0, 4096) for key in sorted(tables)]
    absent = hashlib.sha256(b"absent").hexdigest()
    with pytest.raises(KeyError, match=f"alphabet.{absent}"):
        fetch_shared_tables(store, {absent: 4096})


def test_shared_tables_are_fetched_into_host_memory_whatever_the_default_device():
    """Codex R1 P1-6 on #3086: ``fetch_shared_tables`` returns host bytes, so its transfer
    buffer is host memory even when the process's default device is not the CPU."""
    import hashlib

    table = b"\x03" * 4096
    key = hashlib.sha256(table).hexdigest()
    store = TierStore([RdmaRemoteRamdiskTier(
        LoopbackRdmaTransport({f"alphabet.{key}": table}), memoryview(bytearray(4096)),
        bandwidth_bytes_per_s=12.5e9)])
    previous = torch.get_default_device()
    torch.set_default_device("meta")
    try:
        assert fetch_shared_tables(store, {key: len(table)}) == {key: table}
    finally:
        torch.set_default_device(previous)


def test_independent_staging_slots_hold_simultaneous_reads_until_copy_out():
    gate = threading.Barrier(2, timeout=30)

    class Joined(LoopbackRdmaTransport):
        def read(self, unit_id, offset, into):
            done = super().read(unit_id, offset, into)
            gate.wait()
            return done

    slots = memoryview(bytearray(12))
    remote = Joined({"a": b"abcdefgh", "b": b"WXYZ"})
    tier = RdmaRemoteRamdiskTier(remote, [slots[:8], slots[8:]], bandwidth_bytes_per_s=1)
    a, b = (torch.empty(n, dtype=torch.uint8) for n in (8, 4))
    with ThreadPoolExecutor(2) as pool:
        reads = [pool.submit(tier.read_into, rank_slice(key, buf.numel(), 0, 1), buf)
                 for key, buf in (("a", a), ("b", b))]
        for read in reads:
            read.result()
    assert bytes(a.tolist()) == b"abcdefgh" and bytes(b.tolist()) == b"WXYZ"
    for alias in (slots[:4], slots[8:]):
        with pytest.raises(ValueError, match="overlaps"):
            tier.read_into(rank_slice("b", 4, 0, 1), torch.frombuffer(alias, dtype=torch.uint8))


def test_staging_pool_requires_disjoint_writable_byte_views():
    buf = memoryview(bytearray(16))
    for slots in ([], [buf[:0]], [buf[:9], buf[8:]], [buf[::2]], [buf.toreadonly()],
                  [buf.cast("I")], [buf.cast("B", (4, 4))]):
        with pytest.raises(ValueError, match="staging"):
            RdmaRemoteRamdiskTier(LoopbackRdmaTransport({}), slots, bandwidth_bytes_per_s=1)


def test_measured_latency_changes_the_winner_by_slice_length(monkeypatch):
    from tessera.serving import tier_store

    monkeypatch.setattr(tier_store, "_pinned", lambda n: torch.empty(n, dtype=torch.uint8))
    n = 64 * 1024
    local = PinnedHostTier(_DISCRETE, {"u": torch.full((n,), 1, dtype=torch.uint8)},
                           bandwidth_bytes_per_s=1.5e9, small_read_latency_us=5)
    remote = RdmaRemoteRamdiskTier(LoopbackRdmaTransport({"u": b"r" * n}), memoryview(bytearray(n)),
                                   bandwidth_bytes_per_s=12.5e9, small_read_latency_us=25)
    assert type(remote.small_read_latency_us) is float
    store = TierStore([local, remote])
    assert store.tiers == ("rdma_ramdisk", "pinned_host")
    out = torch.empty(n, dtype=torch.uint8)
    assert store.read_into(rank_slice("u", 8, 0, 1), out[:8]) == "pinned_host"
    assert (out[:8] == 1).all()
    assert store.read_into(rank_slice("u", n, 0, 1), out) == "rdma_ramdisk"
    assert (out == ord("r")).all()
    mixed = TierStore([remote, _rdma_tier({"u": b"s" * 8}, bandwidth=1.5e9, name="unknown")])
    assert mixed.read_into(rank_slice("u", 8, 0, 1), out[:8]) == "rdma_ramdisk"


@pytest.mark.parametrize("field", ["bandwidth_bytes_per_s", "small_read_latency_us"])
@pytest.mark.parametrize("value", [-1.0, float("inf"), float("nan"), True, False, "1", 1j])
def test_tier_rejects_invalid_measurements(field, value):
    measurements = {"bandwidth_bytes_per_s": 1, field: value}
    with pytest.raises(ValueError, match=field):
        RdmaRemoteRamdiskTier(LoopbackRdmaTransport({}), memoryview(bytearray(1)), **measurements)


@pytest.mark.parametrize("field", ["bandwidth_bytes_per_s", "small_read_latency_us"])
@pytest.mark.parametrize("value", [-1.0, float("inf"), float("nan"), True, False, "1", 1j])
def test_store_validates_custom_tiers_even_without_complete_latency(field, value):
    class Custom:
        name, bandwidth_bytes_per_s = "custom", 1

    tier = Custom()
    setattr(tier, field, value)
    with pytest.raises(ValueError, match=field):
        TierStore([_rdma_tier({}), tier])
