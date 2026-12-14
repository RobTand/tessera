"""CPU checks for byte table lookup across storage tiers."""
from concurrent.futures import ThreadPoolExecutor
import os

import pytest

torch = pytest.importorskip("torch")

from tessera.serving.host_topology import HostMemoryTopology
from tessera.serving.rdma_numa import Hca, RdmaNumaTopology
from tessera.serving.tier_store import ByteSlice, LoopbackRdmaTransport, RdmaRemoteRamdiskTier, TierStore


@pytest.fixture
def adapter():
    import tessera.serving.table_tier_offload as module

    return module


def _store(units, capacity=64, generations=None):
    remote = LoopbackRdmaTransport(units, generations=generations)
    return TierStore([RdmaRemoteRamdiskTier(remote, memoryview(bytearray(capacity)), bandwidth_bytes_per_s=12.5e9)])


@pytest.mark.parametrize("discrete, configured, active", [
    (True, True, False), (False, True, True), (False, False, False),
])
def test_hook_leaves_native_lookup_intact_unless_storage_is_needed(adapter, discrete, configured, active):
    topology = HostMemoryTopology("test", "test", None, None, discrete, "fixture")
    assert adapter.should_offload_table_to_storage_tier(topology, storage_configured=configured) is active

    class Lookup:
        def bind_table(self, table):
            self.lookup = table.gather_rows

    target = Lookup()
    original = target.lookup = object()
    table = adapter.TieredRowTable(adapter.TableSpec("a", 1, 1), _store({"a": b"x"}) if configured else TierStore([]))
    hook = adapter.TieredTableHook(target, table, topology=topology)
    assert hook.active is active
    if active:
        out = torch.empty(1, dtype=torch.uint8)
        target.lookup(torch.tensor(0), out)
        assert out.item() == ord("x")
    else:
        assert target.lookup is original


def test_split_storage_uses_port_rate_and_falls_back_by_unit_and_generation(adapter, tmp_path, monkeypatch):
    path = tmp_path / "table"
    path.write_bytes(b"abcdefgh")
    remote = LoopbackRdmaTransport({"a": b"ABCDEFGH"}, generations={"a": b"old"})
    port = Hca("hca", 0, (1,), 100_000_000_000 // 8)
    topology = RdmaNumaTopology({}, (port,))
    with adapter.PosixPreadFileTier({"a": path, "b": path}, bandwidth_bytes_per_s=1.5e9,
                                   generations={"a": b"new"}, name="nvme") as disk:
        calls = []
        read = disk.read_into

        def record(desc, out):
            calls.append(desc)
            read(desc, out)

        monkeypatch.setattr(disk, "read_into", record)
        store = adapter.build_storage_tier_store(rdma_transports=[remote], rdma_topology=topology,
                                                 file_tiers=[disk], staging_bytes=4)
        assert store.tiers == ("rdma_ramdisk", "nvme")
        assert store.backends[0].bandwidth_bytes_per_s == 12.5e9

        def check(source, unit, generation, expected, counts):
            table = adapter.TieredRowTable(adapter.TableSpec(unit, 4, 2, generation), source)
            out = torch.empty((4, 2), dtype=torch.uint8)
            stats = table.gather_rows(torch.arange(4), out)
            assert out.numpy().tobytes() == expected
            assert stats == adapter.GatherStats(4, 4, 4, sum(counts.values()), 8, counts)

        check(store, "a", b"old", b"ABCDEFGH", {"rdma_ramdisk": 2})
        assert not calls
        check(store, "b", None, b"abcdefgh", {"nvme": 2})
        check(store, "a", b"new", b"abcdefgh", {"nvme": 2})
        for transports, devices in [([remote], ()), ([], (port,)), ([remote], (Hca("down", 0, (), 100),))]:
            local = adapter.build_storage_tier_store(rdma_transports=transports, file_tiers=[disk],
                                                      rdma_topology=RdmaNumaTopology({}, devices))
            assert local.tiers == ("nvme",)
            check(local, "a", None, b"abcdefgh", {"nvme": 1})


def test_multiple_transports_and_files_sort_by_bandwidth(adapter, tmp_path):
    path = tmp_path / "unit"
    path.write_bytes(b"Y")
    hcas = (Hca("a", 0, (1,), 10), Hca("b", 1, (1,), 30))
    transports = [LoopbackRdmaTransport({"x": b"A"}), LoopbackRdmaTransport({"x": b"B"})]
    with (adapter.PosixPreadFileTier({"y": path}, name="slow", bandwidth_bytes_per_s=5) as slow,
          adapter.PosixPreadFileTier({"y": path}, name="fast", bandwidth_bytes_per_s=20) as fast):
        store = adapter.build_storage_tier_store(rdma_transports=transports, rdma_topology=RdmaNumaTopology({}, hcas),
                                                 file_tiers=[slow, fast])
        assert [tier.bandwidth_bytes_per_s for tier in store.backends] == [30, 20, 10, 5]
        out = torch.empty(1, dtype=torch.uint8)
        assert store.read_into(ByteSlice("x", "rows", 0, 1, 0, 1), out) == "rdma_ramdisk"
        assert out.item() == ord("B")
        assert store.read_into(ByteSlice("y", "rows", 0, 1, 0, 1), out) == "fast"


def test_file_span_is_bounded_generation_bound_and_safe_for_parallel_reads(adapter, tmp_path, monkeypatch):
    path = tmp_path / "container"
    data = bytes(range(128))
    path.write_bytes(b"head" + data + b"tail")
    span = adapter.FileSpan(path, offset_bytes=4, length_bytes=len(data))
    original = os.pread
    monkeypatch.setattr(os, "pread", lambda fd, n, offset: original(fd, min(n, 3), offset))

    def desc(start, generation=b"v1"):
        return ByteSlice("x", "rows", 0, 1, start, 8, generation)

    def read(start):
        buf = torch.empty(8, dtype=torch.uint8)
        tier.read_into(desc(start), buf)
        return bytes(buf.tolist())

    with adapter.PosixPreadFileTier({"x": span}, generations={"x": b"v1"}, bandwidth_bytes_per_s=1e9) as tier:
        assert tier.serves(desc(120))
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert list(pool.map(read, range(121))) == [data[i:i + 8] for i in range(121)]
        out = torch.full((8,), 255, dtype=torch.uint8)
        for bad, error in [(desc(-1), KeyError), (desc(121), KeyError), (desc(0, b"v2"), ValueError)]:
            assert not tier.serves(bad)
            with pytest.raises(error):
                tier.read_into(bad, out)
        for bad in (out.view(2, 4), out.int(), out[:7], torch.empty(16, dtype=torch.uint8)[::2]):
            with pytest.raises(ValueError):
                tier.read_into(desc(0), bad)
        assert out.tolist() == [255] * 8
        path.write_bytes(b"head123")
        with pytest.raises(OSError, match="x"):
            read(0)
    tier.close()
    with pytest.raises(ValueError, match="closed"):
        read(0)


@pytest.mark.parametrize("rate", [0, -1, float("nan"), float("inf")])
def test_file_bandwidth_requires_a_positive_finite_value(adapter, rate):
    with pytest.raises(ValueError, match="bandwidth"):
        adapter.PosixPreadFileTier({}, bandwidth_bytes_per_s=rate)


def test_gather_matches_both_tables_and_reads_only_sorted_runs(adapter, monkeypatch):
    rng = torch.Generator().manual_seed(21)
    a, b = (torch.randint(0, 256, (16, width), generator=rng, dtype=torch.uint8) for width in (5, 2))
    spec = adapter.TableSpec("a", 16, 5, b"p", "b", 2, b"q")
    store = _store({"a": a.numpy().tobytes(), "b": b.numpy().tobytes()}, generations={"a": b"p", "b": b"q"})
    calls = []
    read = store.read_into

    def record(desc, out):
        calls.append(desc)
        return read(desc, out)

    monkeypatch.setattr(store, "read_into", record)
    table = adapter.TieredRowTable(spec, store, max_coalesce_bytes=20)
    ids = torch.tensor([3, -1, 12, 5, 1, 2, 4, 12, 11, 6, 1, -1], dtype=torch.int32)
    ids = ids[torch.randperm(ids.numel(), generator=rng)].view(4, 3).T
    out, extra = (torch.empty((*ids.shape, w), dtype=torch.uint8) for w in (5, 2))
    stats = table.gather_rows(ids, out, extra)
    for data, result in ((a, out), (b, extra)):
        expected = data[ids]
        expected[ids == -1] = 0
        assert torch.equal(result, expected)
    assert stats == adapter.GatherStats(12, 10, 8, 6, 56, {"rdma_ramdisk": 6})
    for unit, width, gen in (("a", 5, b"p"), ("b", 2, b"q")):
        assert [d for d in calls if d.unit_id == unit] == [
            ByteSlice(unit, "rows", 0, 1, start * width, count * width, gen)
            for start, count in [(1, 4), (5, 2), (11, 2)]]


def test_primary_only_counts_gap_bytes_and_splits_at_staging_capacity(adapter):
    spec = adapter.TableSpec("a", 6, 2, companion_unit_id="unused", companion_row_bytes=1)
    table = adapter.TieredRowTable(spec, _store({"a": b"abcdefghijkl"}, 6), max_coalesce_gap_rows=1)
    out = torch.empty((4, 2), dtype=torch.uint8)
    stats = table.gather_rows(torch.tensor([5, 2, 0, 2], dtype=torch.uint8), out)
    assert out.numpy().tobytes() == b"klefabef"
    assert stats == adapter.GatherStats(4, 4, 3, 2, 8, {"rdma_ramdisk": 2})


def test_row_wider_than_staging_is_read_in_bounded_slices(adapter):
    table = adapter.TieredRowTable(adapter.TableSpec("a", 2, 5), _store({"a": b"0123456789"}, 3))
    out = torch.empty(5, dtype=torch.uint8)
    assert table.gather_rows(torch.tensor(1), out).tier_counts == {"rdma_ramdisk": 2}
    assert bytes(out.tolist()) == b"56789"


@pytest.mark.parametrize("tokens", [0, 3])
def test_padding_never_reads_storage(adapter, tokens):
    spec = adapter.TableSpec("a", 1, 3, companion_unit_id="b", companion_row_bytes=2)
    ids = torch.full((tokens, 2), -1)
    out, extra = (torch.full((*ids.shape, w), 255, dtype=torch.uint8) for w in (3, 2))
    stats = adapter.TieredRowTable(spec, TierStore([])).gather_rows(ids, out, extra)
    assert stats == adapter.GatherStats(ids.numel(), 0, 0, 0, 0, {})
    assert not out.any() and not extra.any()


def test_invalid_requests_fail_before_reads_or_writes(adapter):
    out = torch.full((2, 2), 255, dtype=torch.uint8)
    spec = adapter.TableSpec("a", 2, 2, companion_unit_id="b", companion_row_bytes=2)
    table = adapter.TieredRowTable(spec, TierStore([]))
    for ids in (torch.tensor([0, -2]), torch.tensor([2, 1]), torch.ones(2), torch.ones(2, dtype=torch.bool),
                torch.tensor([0, 2**64 - 1], dtype=torch.uint64)):
        with pytest.raises(ValueError, match="indices"):
            table.gather_rows(ids, out)
    ids = torch.tensor([0, 1])
    for bad in (out.T, out.view(-1), out.int(), torch._neg_view(out)):
        with pytest.raises(ValueError):
            table.gather_rows(ids, bad)
        with pytest.raises(ValueError):
            table.gather_rows(ids, out, bad)
    with pytest.raises(ValueError, match="overlap"):
        table.gather_rows(ids, out, out)
    with pytest.raises(ValueError, match="companion"):
        adapter.TieredRowTable(adapter.TableSpec("a", 2, 2), TierStore([])).gather_rows(ids, out, out.clone())
    assert out.tolist() == [[255, 255], [255, 255]]


@pytest.mark.parametrize("args", [
    ("a", 0, 1), ("a", 1, -1), ("a", 1, 1, ""), ("a", 1, 1, b""),
    ("a", 1, 1, None, "b"), ("a", 1, 1, None, None, 2), ("a", 1, 1, None, None, 0, b"v"),
    ("a", 1, 1, None, "b", 1, b""),
])
def test_invalid_table_specs(adapter, args):
    with pytest.raises(ValueError):
        adapter.TableSpec(*args)
