"""CPU checks for byte table lookup across storage tiers."""
from concurrent.futures import CancelledError, ThreadPoolExecutor
import os
import threading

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


def test_relative_file_survives_a_change_of_directory(adapter, tmp_path, monkeypatch):
    (tmp_path / "data").write_bytes(b"x")
    (tmp_path / "other").mkdir()
    monkeypatch.chdir(tmp_path)
    with adapter.PosixPreadFileTier({"x": "data"}, bandwidth_bytes_per_s=1) as tier:
        monkeypatch.chdir(tmp_path / "other")
        out = torch.empty(1, dtype=torch.uint8)
        tier.read_into(ByteSlice("x", "rows", 0, 1, 0, 1), out)
        assert out.item() == ord("x")


@pytest.mark.parametrize("rate", [0, -1, float("nan"), float("inf"), True, False, "1", 1j])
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
        assert sorted((d for d in calls if d.unit_id == unit), key=lambda d: d.offset_bytes) == [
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
    for ids in (None, torch.arange(2, device="meta"), torch.tensor([0, -2]), torch.tensor([2, 1]),
                torch.ones(2), torch.ones(2, dtype=torch.bool),
                torch.tensor([0, 2**64 - 1], dtype=torch.uint64)):
        with pytest.raises(ValueError, match="indices"):
            table.gather_rows(ids, out)
    ids = torch.tensor([0, 1])
    for bad in (object(), out.to("meta"), out.T, out.view(-1), out.int(), torch._neg_view(out)):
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


def test_pread_leases_one_fd_until_the_last_reader_exits(adapter, tmp_path, monkeypatch):
    path = tmp_path / "data"
    path.write_bytes(b"ab")
    entered, release, closing = (threading.Event() for _ in range(3))
    opened, closed, duplicates = [], [], []

    class Trace:
        def __getattr__(self, name):
            return getattr(os, name)

        def open(self, path, flags):
            fd = os.open(path, flags)
            opened.append((fd, flags))
            return fd

        def dup(self, fd):
            duplicates.append(fd)
            return os.dup(fd)

        def close(self, fd):
            closed.append(fd)
            os.close(fd)

        def pread(self, fd, size, pos):
            if pos:
                entered.set()
                assert release.wait(30)
            return os.pread(fd, size, pos)

    monkeypatch.setattr(adapter, "os", Trace())
    out = torch.empty(2, dtype=torch.uint8)
    with adapter.PosixPreadFileTier({"a": path, "b": path}, bandwidth_bytes_per_s=1) as tier:
        first = ByteSlice("a", "rows", 0, 1, 0, 1)
        tier.read_into(first, out[:1])
        assert duplicates == closed == []
        [(fd, flags)] = opened
        assert flags & os.O_NOFOLLOW
        wait = tier._cond.wait

        def blocked(timeout=None):
            closing.set()
            return wait(timeout)

        monkeypatch.setattr(tier._cond, "wait", blocked)
        with ThreadPoolExecutor(3) as pool:
            read = pool.submit(tier.read_into, ByteSlice("b", "rows", 0, 1, 1, 1), out[1:])
            try:
                assert entered.wait(30)
                closes = [pool.submit(tier.close) for _ in range(2)]
                assert closing.wait(30)
                with pytest.raises(ValueError, match="closed"):
                    tier.read_into(first, out[:1])
                assert closed == []
            finally:
                release.set()
            read.result()
            for close in closes:
                close.result()
    assert closed == [fd] and not duplicates and bytes(out.tolist()) == b"ab"


def test_file_tier_refuses_links_directories_and_pipes(adapter, tmp_path):
    path = tmp_path / "data"
    path.write_bytes(b"x")
    link, pipe = tmp_path / "link", tmp_path / "pipe"
    link.symlink_to(path)
    os.mkfifo(pipe)
    for bad in (link, tmp_path, pipe):
        with pytest.raises((OSError, ValueError)):
            with adapter.PosixPreadFileTier({"x": bad}, bandwidth_bytes_per_s=1):
                pass


@pytest.mark.parametrize("change", ["rewrite", "replace", "during"])
def test_drift_invalidates_a_file_generation(adapter, tmp_path, monkeypatch, change):
    path = tmp_path / "data"
    path.write_bytes(b"ab")
    os.utime(path, ns=(0, 0))
    with adapter.PosixPreadFileTier({"x": path}, bandwidth_bytes_per_s=1, generations={"x": b"v"}) as tier:
        if change == "replace":
            other = tmp_path / "other"
            other.write_bytes(b"cd")
            os.utime(other, ns=(0, 0))
            other.replace(path)
        elif change == "rewrite":
            path.write_bytes(b"cd")
        else:
            pread = os.pread

            def rewrite(fd, size, pos):
                block = pread(fd, size, pos)
                path.write_bytes(b"cd")
                return block

            monkeypatch.setattr(os, "pread", rewrite)
        with pytest.raises(OSError, match="x"):
            tier.read_into(ByteSlice("x", "rows", 0, 1, 0, 2, b"v"), torch.empty(2, dtype=torch.uint8))


def test_gather_interleaves_planes_and_bounds_active_spans(adapter):
    gate = threading.Barrier(4, timeout=30)
    calls = []

    class Parallel(LoopbackRdmaTransport):
        def read(self, unit_id, offset, into):
            calls.append((unit_id, offset))
            gate.wait()
            return super().read(unit_id, offset, into)

    topology = RdmaNumaTopology({}, (Hca("a", 0, (1,), 10),))
    remote = Parallel({"a": b"abcdefghijklmno", "b": b"ABCDEFGH"})
    store = adapter.build_storage_tier_store(rdma_transports=[remote], rdma_topology=topology, staging_slots=4)
    spec = adapter.TableSpec("a", 7, 2, companion_unit_id="b", companion_row_bytes=1)
    ids = torch.tensor([6, 2, -1, 0, 4, 2])
    out, extra = (torch.empty((6, w), dtype=torch.uint8) for w in (2, 1))
    with adapter.TieredRowTable(spec, store, max_workers=6, max_inflight_reads=4) as table:
        stats = table.gather_rows(ids, out, extra)
        assert sorted(calls[:4]) == [("a", 0), ("a", 4), ("b", 0), ("b", 2)]
        assert all(2 <= p.queue_depth <= 4 for p in stats.planes)
        assert [(p.plane, p.unit_id, p.unique_rows, p.issued_reads, p.bytes_read)
                for p in stats.planes] == [("primary", "a", 4, 4, 8), ("companion", "b", 4, 4, 4)]
        assert out.numpy().tobytes() == b"mnef\0\0abijef" and extra.numpy().tobytes() == b"GC\0AEC"
        empty = table.gather_rows(torch.full_like(ids, -1), out, extra)
        assert len(empty.planes) == 2
        assert all(p.issued_reads == p.queue_depth == p.p50_us == p.p99_us == 0 for p in empty.planes)
    with pytest.raises((ValueError, RuntimeError), match="closed"):
        table.gather_rows(ids, out)


def test_page_merges_obey_byte_budget_and_measure_per_read_quantiles(adapter):
    # Merge 0..2. Row 6 exceeds the budget. Row 8 is on the next page.
    ticks = iter([0, 1000, 2000, 7000, 8000, 17000])
    table = adapter.TieredRowTable(adapter.TableSpec("a", 10, 1), _store({"a": b"0123456789"}),
                                   max_workers=1, coalesce_page_bytes=8, max_read_amplification=1.5,
                                   clock_ns=lambda: next(ticks))
    out = torch.empty((5, 1), dtype=torch.uint8)
    with table:
        stats = table.gather_rows(torch.tensor([8, 0, 6, 2, 0]), out)
    assert out.numpy().tobytes() == b"80620"
    assert stats == adapter.GatherStats(5, 5, 4, 3, 5, {"rdma_ramdisk": 3})
    (plane,) = stats.planes
    assert plane == adapter.PlaneGatherStats("primary", "a", 4, 3, 5, 1, 1, 5.0, pytest.approx(8.92))


@pytest.mark.parametrize("option, value", [("max_workers", 0), ("max_inflight_reads", False),
                                          ("coalesce_page_bytes", -1)] + [
    ("max_read_amplification", x) for x in (0.9, float("nan"), True, False, "1", 1j)])
def test_gather_rejects_invalid_limits(adapter, option, value):
    with pytest.raises(ValueError, match=option):
        adapter.TieredRowTable(adapter.TableSpec("a", 1, 1), TierStore([]), **{option: value})


def test_failed_span_never_publishes_either_plane_and_returns_the_slot(adapter):
    class Short(LoopbackRdmaTransport):
        def read_generation(self, unit, gen, offset, into):
            return super().read_generation(unit, gen, offset, into) - int(unit == "b" and offset == 2)

    remote = Short({"a": b"abc", "b": b"xyz"}, generations={"a": b"v", "b": b"v"})
    store = TierStore([RdmaRemoteRamdiskTier(remote, memoryview(bytearray(1)), bandwidth_bytes_per_s=1)])
    ids = torch.tensor([2, 0, -1])
    out, extra = (torch.full((3, 1), 255, dtype=torch.uint8) for _ in range(2))
    for gen, error in ((b"v", OSError), (b"stale", KeyError)):
        with adapter.TieredRowTable(adapter.TableSpec("a", 3, 1, b"v", "b", 1, gen), store) as table:
            with pytest.raises(error, match="completed|generation"):
                table.gather_rows(ids, out, extra)
            assert (out == 255).all() and (extra == 255).all()
            table.gather_rows(ids, out)
            assert out.numpy().tobytes() == b"ca\0"
            out.fill_(255)


def test_prefetch_priority_fills_slots_then_overlaps_and_waits_per_key(adapter, monkeypatch):
    store = _store({"a": b"abc", "b": b"xyz"})
    read = store.read_into
    first, later, release_first, release_later = (threading.Event() for _ in range(4))
    calls = []

    def gate(desc, out):
        calls.append(desc.unit_id)
        if desc.unit_id == "b":
            later.set()
            assert release_later.wait(30)
        elif desc.offset_bytes == 0:
            first.set()
            assert release_first.wait(30)
        else:
            assert first.wait(30)
        return read(desc, out)

    ids = torch.tensor([2, -1, 0, 2])
    a, b = (adapter.TieredRowTable(adapter.TableSpec(key, 3, 1), store) for key in "ab")
    early, late = (adapter.PrefetchRequest(key, table, ids, torch.empty((4, 1), dtype=torch.uint8))
                   for key, table in (("early", a), ("late", b)))
    reference = torch.empty_like(early.out)
    with a, b, adapter.TablePrefetcher(max_workers=2, max_inflight_reads=2) as prefetcher:
        expected = a.gather_rows(ids, reference)
        monkeypatch.setattr(store, "read_into", gate)
        with prefetcher.submit([late, early], priority_order=["early", "late"]) as handle:
            try:
                assert later.wait(30) and calls[:3] == ["a", "a", "b"]
                release_first.set()
                assert handle.wait("early") == expected
                assert torch.equal(early.out, reference)
            finally:
                release_first.set()
                release_later.set()
            assert handle.wait_all() == {"early": expected, "late": b.gather_rows(ids, reference)}
            assert torch.equal(late.out, reference)
        with prefetcher.submit({"early": early}) as again:
            assert again.wait("early") == expected


def test_prefetch_checks_keys_and_all_outputs_before_dispatch(adapter):
    spec = adapter.TableSpec("a", 2, 1, companion_unit_id="b", companion_row_bytes=1)
    with adapter.TieredRowTable(spec, TierStore([])) as table:
        ids, out = torch.arange(2), torch.zeros((2, 1), dtype=torch.uint8)
        a = adapter.PrefetchRequest("a", table, ids, out, out.clone())
        b = adapter.PrefetchRequest("b", table, ids, out.clone(), a.companion_out)
        for requests, order, reason in (([a, a], None, "key"), ([a, b], ["b", "b"], "priority"),
                                        ([a, b], None, "overlap"), ({"b": a}, None, "key")):
            with pytest.raises(ValueError, match=reason):
                adapter.prefetch_tables(requests, priority_order=order)
        with adapter.prefetch_tables([a]) as handle:
            with pytest.raises(KeyError, match="no tier"):
                handle.wait("a")
        assert not out.any()


@pytest.fixture
def blocked_read(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    store = _store({"a": b"abc", "b": b"xyz"})
    read = store.read_into
    calls = []

    def gate(desc, out):
        calls.append(desc.offset_bytes)
        entered.set()
        assert release.wait(30)
        return read(desc, out)

    monkeypatch.setattr(store, "read_into", gate)
    return store, entered, release, calls


@pytest.fixture(params=["out", "companion_out"])
def overlapping_requests(adapter, blocked_read, request):
    spec = adapter.TableSpec("a", 3, 1, companion_unit_id="b", companion_row_bytes=1)
    with adapter.TieredRowTable(spec, blocked_read[0]) as table:
        out = torch.zeros((1, 1), dtype=torch.uint8)
        first = adapter.PrefetchRequest("first", table, torch.tensor([0]), out, out.clone())
        ids = getattr(first, request.param).view(-1)
        yield first, adapter.PrefetchRequest("second", table, ids, out.clone())


def test_prefetch_rejects_cross_request_overlap_before_dispatch(adapter, overlapping_requests, monkeypatch):
    with adapter.TablePrefetcher() as pool:
        monkeypatch.setattr(pool._pool, "submit", lambda *_: pytest.fail("dispatched invalid batch"))
        for batch in (overlapping_requests, overlapping_requests[::-1]):
            with pytest.raises(ValueError, match="overlap"):
                pool.submit(batch)


def test_prefetch_never_reads_indices_from_live_outputs(adapter, overlapping_requests, blocked_read, monkeypatch):
    first, second = overlapping_requests
    _, entered, release, _ = blocked_read
    monkeypatch.setattr(second.indices, "to", lambda **kw: pytest.fail("read live output as indices"))
    with adapter.TablePrefetcher(max_workers=1) as pool, pool.submit([first]) as handle:
        try:
            assert entered.wait(30)
            with pytest.raises(ValueError, match="overlap"):
                pool.submit([second])
        finally:
            release.set()
        handle.wait("first")


def test_interrupted_gather_cancels_and_drains_reads(adapter, blocked_read, monkeypatch):
    store, entered, release, calls = blocked_read
    jobs = []

    def interrupt(handle, key):
        assert entered.wait(30)
        jobs.extend(handle._jobs)
        handle._results[key].add_done_callback(lambda _: release.set())
        raise KeyboardInterrupt

    monkeypatch.setattr(adapter.PrefetchHandle, "wait", interrupt)
    with adapter.TieredRowTable(adapter.TableSpec("a", 3, 1), store, max_workers=1) as table:
        out = torch.zeros((2, 1), dtype=torch.uint8)
        try:
            with pytest.raises(KeyboardInterrupt):
                table.gather_rows(torch.tensor([0, 2]), out)
            assert jobs[0].done() and calls == [0] and not out.any()
        finally:
            release.set()


def test_cancel_skips_queued_reads_and_prevents_output_publication(adapter, blocked_read):
    store, entered, release, calls = blocked_read
    with adapter.TieredRowTable(adapter.TableSpec("a", 3, 1), store) as table:
        out = torch.zeros((2, 1), dtype=torch.uint8)
        req = adapter.PrefetchRequest("a", table, torch.tensor([0, 2]), out)
        with adapter.prefetch_tables([req], max_workers=1) as handle:
            try:
                assert entered.wait(30)
                handle.cancel()
            finally:
                release.set()
            with pytest.raises(CancelledError):
                handle.wait_all()
        assert calls == [0] and not out.any()


def test_page_budget_counts_the_whole_neighboring_run(adapter):
    out = torch.empty((4, 1), dtype=torch.uint8)
    with adapter.TieredRowTable(adapter.TableSpec("a", 6, 1), _store({"a": b"abcdef"}),
                                coalesce_page_bytes=8, max_read_amplification=1.5) as table:
        stats = table.gather_rows(torch.tensor([5, 0, 3, 4]), out)
    assert out.numpy().tobytes() == b"fade"
    assert (stats.coalesced_reads, stats.bytes_read, stats.planes[0].coalesced_spans) == (1, 6, 1)
