"""RDMA HCA to NUMA placement from an injected sysfs tree, plus a live mbind check (tessera#2748)."""
from __future__ import annotations

import errno
import mmap
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tessera.serving import rdma_numa
from tessera.serving.rdma_numa import NumaSlab, discover, pin_thread_to_hca, verify_memory_numa_node

GIB = 1 << 30
# Two sockets with sub-NUMA clustering: SLIT 10 local, 21 same socket, 31 remote.
SNC2_DISTANCES = ((10, 21, 31, 31), (21, 10, 31, 31), (31, 31, 10, 21), (31, 31, 21, 10))


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _sysfs(root: Path, distances, sockets, free_gib, hcas) -> Path:
    """``hcas``: (name, numa_node, [(state, rate)] per port)."""
    _write(root, "devices/system/node/online", f"0-{len(distances) - 1}\n")
    for node, row in enumerate(distances):
        first = node * 10
        _write(root, f"devices/system/node/node{node}/cpulist", f"{first}-{first + 9}\n")
        _write(root, f"devices/system/node/node{node}/distance", " ".join(map(str, row)) + "\n")
        _write(root, f"devices/system/node/node{node}/meminfo",
               f"Node {node} MemTotal:       33554432 kB\nNode {node} MemFree:  {free_gib[node] * 1048576} kB\n")
        _write(root, f"devices/system/cpu/cpu{first}/topology/physical_package_id", f"{sockets[node]}\n")
    for name, node, ports in hcas:
        _write(root, f"class/infiniband/{name}/device/numa_node", f"{node}\n")
        for port, (state, rate) in enumerate(ports, 1):
            _write(root, f"class/infiniband/{name}/ports/{port}/state", state)
            _write(root, f"class/infiniband/{name}/ports/{port}/rate", rate)
    return root


ACTIVE = ("4: ACTIVE\n", "100 Gb/sec (4X EDR)\n")
DOWN = ("1: DOWN\n", "10 Gb/sec (4X SDR)\n")


def _dual(tmp_path, free_gib=(8, 8, 8, 8), hcas=None):
    hcas = hcas or [("rocep134s0", 2, [ACTIVE]), ("rocep55s0", 0, [ACTIVE])]
    return discover(_sysfs(tmp_path, SNC2_DISTANCES, (0, 0, 1, 1), free_gib, hcas))


def test_discovery_reads_nodes_sockets_free_memory_and_port_rate(tmp_path):
    topo = _dual(tmp_path)
    assert sorted(topo.nodes) == [0, 1, 2, 3]
    assert topo.nodes[2].distance == {0: 31, 1: 31, 2: 10, 3: 21}
    assert [topo.nodes[n].socket for n in range(4)] == [0, 0, 1, 1]
    assert topo.nodes[1].cpus == tuple(range(10, 20)) and topo.nodes[3].free_bytes == 8 * GIB
    assert [(h.name, h.numa_node, h.active_ports, h.rate_bytes_per_s) for h in topo.active_hcas] == [
        ("rocep55s0", 0, (1,), 12_500_000_000), ("rocep134s0", 2, (1,), 12_500_000_000)]


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_each_rank_reads_through_hca_rank_mod_n_and_tp1_stripes_shards(tmp_path, tp_size):
    topo = _dual(tmp_path)
    by_rank = [topo.hca_for(rank, tp_size).name for rank in range(tp_size)]
    assert by_rank == [("rocep55s0", "rocep134s0")[rank % 2] for rank in range(tp_size)]
    if tp_size == 1:
        assert [topo.hca_for(0, 1, shard).name for shard in range(4)] == [
            "rocep55s0", "rocep134s0", "rocep55s0", "rocep134s0"]


def _quad(tmp_path):
    return _dual(tmp_path, hcas=[(f"mlx5_{n}", n, [ACTIVE]) for n in range(4)])


@pytest.mark.parametrize("hcas, tp_size, expected", [
    # Ranks outnumber HCAs: each rank stripes its shards, starting at HCA rank % n.
    (2, 4, [["rocep55s0", "rocep134s0"] * 2, ["rocep134s0", "rocep55s0"] * 2] * 2),
    # One rank: its shards stripe over every HCA.
    (2, 1, [["rocep55s0", "rocep134s0"] * 2]),
    # As many or more HCAs than ranks: every shard of rank r uses HCA r % n.
    (2, 2, [["rocep55s0"] * 4, ["rocep134s0"] * 4]),
    (4, 2, [["mlx5_0"] * 4, ["mlx5_1"] * 4]),
])
def test_shard_to_hca_mapping_for_equal_and_unequal_rank_and_hca_counts(tmp_path, hcas, tp_size, expected):
    topo = _dual(tmp_path) if hcas == 2 else _quad(tmp_path)
    assert [[topo.hca_for(rank, tp_size, shard).name for shard in range(4)] for rank in range(tp_size)] == expected


def test_a_missing_distance_row_keeps_the_hca_node_first_without_a_key_error(tmp_path):
    root = _sysfs(tmp_path, SNC2_DISTANCES, (0, 0, 1, 1), (8, 8, 8, 8), [("rocep134s0", 2, [ACTIVE])])
    (root / "devices/system/node/node2/distance").unlink()
    topo = discover(root)
    hca = topo.active_hcas[0]
    assert topo.nodes[2].distance == {}
    assert topo.preferred_nodes(hca) == (2, 3, 0, 1)
    placed = topo.place(hca, 10 * GIB)
    assert placed.nodes == ((2, 8 * GIB), (3, 2 * GIB))
    assert placed.distances == (None, None) and placed.zero_cross_socket is True


def test_thread_pinning_never_asks_for_a_cpu_outside_the_current_affinity_mask(tmp_path, monkeypatch):
    topo = _dual(tmp_path)
    near, far = topo.active_hcas
    requested = []
    monkeypatch.setattr(rdma_numa.os, "sched_getaffinity", lambda pid: {0, 1, 2, 40, 55}, raising=False)
    monkeypatch.setattr(rdma_numa.os, "sched_setaffinity", lambda pid, cpus: requested.append(set(cpus)), raising=False)
    assert pin_thread_to_hca(topo, near) == (0, 1, 2)
    assert requested == [{0, 1, 2}]
    with pytest.raises(ValueError, match="rocep134s0: no allowed CPU is local to NUMA node 2"):
        pin_thread_to_hca(topo, far)
    assert requested == [{0, 1, 2}]


def test_preference_is_socket_then_distance_and_placement_stays_on_the_hca_socket(tmp_path):
    topo = _dual(tmp_path)
    near, far = topo.active_hcas
    assert topo.preferred_nodes(near) == (0, 1, 2, 3)
    assert topo.preferred_nodes(far) == (2, 3, 0, 1)
    placed = topo.place(far, 10 * GIB)
    assert placed.as_dict() == {"hca": "rocep134s0", "nodes": [[2, 8 * GIB], [3, 2 * GIB]],
                                "distances": [10, 21], "zero_cross_socket": True}


def test_a_remote_socket_takes_only_the_overflow_and_the_verdict_says_so(tmp_path):
    topo = _dual(tmp_path, free_gib=(3, 1, 8, 8))
    near = topo.active_hcas[0]
    placed = topo.place(near, 6 * GIB)
    assert placed.nodes == ((0, 3 * GIB), (1, 1 * GIB), (2, 2 * GIB))
    assert placed.distances == (10, 21, 31) and placed.zero_cross_socket is False
    assert topo.place(near, 4 * GIB).zero_cross_socket is True
    with pytest.raises(MemoryError, match="rocep55s0: .* exceed the free memory of every NUMA node"):
        topo.place(near, 21 * GIB)


def test_single_hca_serves_every_rank_and_down_ports_are_not_active(tmp_path):
    topo = _dual(tmp_path, hcas=[("mlx5_0", 1, [DOWN, ACTIVE]), ("mlx5_1", 3, [DOWN])])
    assert [(h.name, h.active_ports) for h in topo.active_hcas] == [("mlx5_0", (2,))]
    assert {topo.hca_for(rank, 8).name for rank in range(8)} == {"mlx5_0"}
    assert topo.preferred_nodes(topo.active_hcas[0]) == (1, 0, 2, 3)


def test_unknown_hca_node_falls_back_to_node_order_and_claims_no_locality(tmp_path):
    topo = _dual(tmp_path, hcas=[("rxe0", -1, [ACTIVE])])
    hca = topo.active_hcas[0]
    assert hca.numa_node is None
    assert topo.preferred_nodes(hca) == (0, 1, 2, 3)
    placed = topo.place(hca, 1 * GIB)
    assert placed.nodes == ((0, GIB),) and placed.distances == () and placed.zero_cross_socket is False
    with pytest.raises(ValueError, match="rxe0: no allowed CPU is local to NUMA node None"):
        pin_thread_to_hca(topo, hca)


def test_a_host_without_sysfs_has_no_nodes_and_no_hca(tmp_path):
    topo = discover(tmp_path)
    assert topo.nodes == {} and topo.hcas == ()
    with pytest.raises(LookupError, match="no InfiniBand/RoCE HCA has an active port"):
        topo.hca_for(0, 1)


def test_numa_binding_refuses_a_host_without_the_syscalls_by_name(monkeypatch):
    monkeypatch.setattr(rdma_numa.sys, "platform", "darwin")
    with pytest.raises(OSError, match="needs Linux mbind/get_mempolicy; this host is darwin") as caught:
        NumaSlab(4096, 0)
    assert caught.value.errno == errno.ENOSYS
    monkeypatch.setattr(rdma_numa.sys, "platform", "linux")
    monkeypatch.setattr(rdma_numa.platform, "machine", lambda: "riscv64")
    with pytest.raises(OSError, match="no mbind/get_mempolicy syscall numbers for machine 'riscv64'"):
        verify_memory_numa_node(0)


def _modelled_slab_host(monkeypatch, page_node):
    """A host whose ``mbind`` succeeds and whose pages are on the nodes that ``page_node(index)`` gives.

    Returns the mappings that ``NumaSlab`` made, so a test can read ``closed`` after a refused constructor.
    """
    made, real_mmap, pages = [], mmap.mmap, iter(range(1 << 20))
    monkeypatch.setattr(rdma_numa, "_syscall_numbers", lambda: (237, 239))
    monkeypatch.setattr(rdma_numa, "_libc", lambda: SimpleNamespace(syscall=lambda *args: 0))
    monkeypatch.setattr(rdma_numa, "verify_memory_numa_node", lambda address: page_node(next(pages)))
    monkeypatch.setattr(rdma_numa.mmap, "mmap", lambda *args: made.append(real_mmap(*args)) or made[-1])
    return made


def test_a_slab_with_a_page_on_another_node_is_refused_and_its_mapping_is_closed(monkeypatch):
    made = _modelled_slab_host(monkeypatch, lambda index: 3 if index == 1 else 0)
    with pytest.raises(RuntimeError, match=r"NumaSlab: pages by node are \{0: 2, 3: 1\}; all must be on node 0"):
        NumaSlab(3 * mmap.PAGESIZE, 0)
    assert [mm.closed for mm in made] == [True]


@pytest.mark.parametrize("failure", [OSError(errno.EFAULT, "get_mempolicy refused"), KeyboardInterrupt()])
def test_a_failed_page_check_closes_the_mapping(monkeypatch, failure):
    def page_node(index):
        raise failure

    made = _modelled_slab_host(monkeypatch, page_node)
    with pytest.raises(type(failure)) as caught:
        NumaSlab(mmap.PAGESIZE, 0)
    assert caught.value is failure and [mm.closed for mm in made] == [True]


def test_close_refused_by_a_live_view_closes_the_mapping_on_a_retry(monkeypatch):
    made = _modelled_slab_host(monkeypatch, lambda index: 1)
    slab = NumaSlab(2 * mmap.PAGESIZE, 1)
    assert slab.pages_by_node == {1: 2} and [mm.closed for mm in made] == [False]
    view = slab.view
    with pytest.raises(BufferError):
        slab.close()
    assert not made[0].closed
    view.release()
    slab.close()
    assert made[0].closed
    slab.close()


def test_a_negative_node_is_refused_before_the_mapping_is_made(monkeypatch):
    made = _modelled_slab_host(monkeypatch, lambda index: 0)
    with pytest.raises(ValueError, match="NumaSlab: node must be >= 0, got -1"):
        NumaSlab(mmap.PAGESIZE, -1)
    assert made == []


def test_a_failed_address_setup_closes_the_mapping(monkeypatch):
    made = _modelled_slab_host(monkeypatch, lambda index: 0)
    appending = rdma_numa.mmap.mmap
    monkeypatch.setattr(rdma_numa.mmap, "mmap", lambda fd, nbytes: appending(fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ))
    with pytest.raises(TypeError, match="not writable"):
        NumaSlab(mmap.PAGESIZE, 0)
    assert [mm.closed for mm in made] == [True]


def _live_mbind_or_skip():
    topo = discover()
    if not topo.nodes:
        pytest.skip("this host publishes no /sys/devices/system/node tree")
    try:
        NumaSlab(mmap.PAGESIZE, min(topo.nodes)).close()
    except OSError as exc:
        pytest.skip(f"mbind is refused here: {exc}")
    return topo


def test_live_slabs_land_every_page_on_their_node_and_each_hca_places_locally():
    topo = _live_mbind_or_skip()
    for node in topo.nodes.values():
        if node.free_bytes >= 64 << 20:
            slab = NumaSlab(4 << 20, node.id)
            try:
                assert slab.pages_by_node == {node.id: slab.nbytes // mmap.PAGESIZE}
            finally:
                slab.close()
    for hca in topo.active_hcas:
        placed = topo.place(hca, 4 << 20)
        assert placed.zero_cross_socket is (hca.numa_node is not None)
        slab = NumaSlab(4 << 20, placed.nodes[0][0])
        try:
            assert slab.pages_by_node == {hca.numa_node if hca.numa_node is not None else placed.nodes[0][0]:
                                          slab.nbytes // mmap.PAGESIZE}
        finally:
            slab.close()
        local = set(topo.nodes[hca.numa_node].cpus) & os.sched_getaffinity(0) if hca.numa_node is not None else ()
        if local:
            before = os.sched_getaffinity(0)
            try:
                assert set(pin_thread_to_hca(topo, hca)) == local == os.sched_getaffinity(0)
            finally:
                os.sched_setaffinity(0, before)
