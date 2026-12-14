"""RDMA HCA to NUMA placement, discovered from Linux sysfs (tessera#2748).

Nothing here names a host, a PCI address or a node ID. ``discover`` reads an
injectable sysfs root: the online nodes, each node's CPUs, distance row and
free memory, the socket of each node's first CPU, and each InfiniBand/RoCE
device's ``numa_node``, active ports and port rate.

A node is local to an HCA when it is the HCA's own node. Its preference order
is the HCA's socket first, then the SLIT distance, then the node ID. The socket
comes from ``physical_package_id`` and not from a distance threshold. ``place``
fills that order and goes to a remote socket only when the HCA's socket has no
free memory left. Its verdict records whether any byte crossed a socket.

``NumaSlab`` binds an anonymous mapping to one node with ``mbind(MPOL_BIND)``.
It write-touches every page, because a read fault can map the shared zero page.
Then it reads each page's node back with ``get_mempolicy(MPOL_F_NODE |
MPOL_F_ADDR)`` and refuses a slab that has a page on another node. A failed
bind, touch or check closes the mapping. On a host without these syscalls it
refuses by name.
"""
from __future__ import annotations

from dataclasses import dataclass
import ctypes
import errno
import math
import mmap
import os
from pathlib import Path
import platform
import sys
from typing import Iterable, Mapping

__all__ = [
    "Hca", "NumaNode", "NumaSlab", "Placement", "RdmaNumaTopology", "discover",
    "pin_thread_to_hca", "verify_memory_numa_node",
]

#: (mbind, get_mempolicy) from each architecture's ``asm/unistd`` table.
_SYSCALLS = {"x86_64": (237, 239), "aarch64": (235, 236)}
MPOL_BIND = 2
MPOL_F_NODE = 1
MPOL_F_ADDR = 2
#: ``enum ib_port_state``: the kernel writes ``"4: ACTIVE"``.
_IB_PORT_ACTIVE = 4
_ULONG_BITS = ctypes.sizeof(ctypes.c_ulong) * 8


def _id_list(text: str) -> tuple[int, ...]:
    """The kernel list format: ``"0-9,40-49"``."""
    ids: list[int] = []
    for part in text.strip().split(","):
        if part:
            lo, _, hi = part.partition("-")
            ids.extend(range(int(lo), int(hi or lo) + 1))
    return tuple(ids)


@dataclass(frozen=True)
class NumaNode:
    id: int
    cpus: tuple[int, ...]
    distance: Mapping[int, int]
    socket: int | None
    free_bytes: int


@dataclass(frozen=True)
class Hca:
    name: str
    numa_node: int | None
    active_ports: tuple[int, ...]
    rate_bytes_per_s: int


@dataclass(frozen=True)
class Placement:
    hca: str
    nodes: tuple[tuple[int, int], ...]
    distances: tuple[int | None, ...]
    zero_cross_socket: bool

    def as_dict(self) -> dict:
        return {"hca": self.hca, "nodes": [list(n) for n in self.nodes],
                "distances": list(self.distances), "zero_cross_socket": self.zero_cross_socket}


@dataclass(frozen=True)
class RdmaNumaTopology:
    nodes: Mapping[int, NumaNode]
    hcas: tuple[Hca, ...]

    @property
    def active_hcas(self) -> tuple[Hca, ...]:
        """HCAs with an active port, ordered by node then name, unknown nodes last."""
        live = [hca for hca in self.hcas if hca.active_ports]
        return tuple(sorted(live, key=lambda h: (h.numa_node is None, h.numa_node or 0, h.name)))

    def hca_for(self, tp_rank: int, tp_size: int, shard_index: int = 0) -> Hca:
        """The HCA that serves shard ``shard_index`` of rank ``tp_rank``.

        With ``1 < tp_size <= n`` HCAs, every shard of rank ``r`` uses HCA ``r % n``.
        With one rank, or more ranks than HCAs, a rank's shards stripe over the
        HCAs, starting at HCA ``r % n``.
        """
        hcas = self.active_hcas
        if not hcas:
            raise LookupError("no InfiniBand/RoCE HCA has an active port")
        if not 0 <= tp_rank < tp_size:
            raise ValueError(f"tp_rank {tp_rank} is outside tp_size {tp_size}")
        dedicated = 1 < tp_size <= len(hcas)
        return hcas[(tp_rank + (0 if dedicated else shard_index)) % len(hcas)]

    def preferred_nodes(self, hca: Hca) -> tuple[int, ...]:
        """The HCA's socket first, then distance, then node ID; node order alone when locality is unknown.

        A node absent from the HCA node's distance row sorts after every known
        distance; the HCA's own node always comes first.
        """
        home = self.nodes.get(hca.numa_node) if hca.numa_node is not None else None
        if home is None:
            return tuple(sorted(self.nodes))
        return tuple(sorted(self.nodes, key=lambda n: (
            home.socket is None or self.nodes[n].socket != home.socket,
            n != home.id, home.distance.get(n, math.inf), n)))

    def place(self, hca: Hca, nbytes: int, free: Mapping[int, int] | None = None) -> Placement:
        """Fill ``nbytes`` in preference order; a remote socket takes only what the local one cannot."""
        free = {n.id: n.free_bytes for n in self.nodes.values()} if free is None else free
        taken, left = [], int(nbytes)
        for node in self.preferred_nodes(hca):
            share = min(left, max(0, int(free.get(node, 0))))
            if share:
                taken.append((node, share))
                left -= share
            if not left:
                break
        if left:
            raise MemoryError(f"{hca.name}: {nbytes} B exceed the free memory of every NUMA node")
        home = self.nodes.get(hca.numa_node) if hca.numa_node is not None else None
        local = home is not None and home.socket is not None and all(
            self.nodes[node].socket == home.socket for node, _ in taken)
        return Placement(hca.name, tuple(taken),
                         tuple(home.distance.get(n) for n, _ in taken) if home else (), local)


def _read(path: Path) -> str | None:
    try:
        return path.read_text()
    except (FileNotFoundError, NotADirectoryError):
        return None


def _free_bytes(meminfo: str | None) -> int:
    for line in (meminfo or "").splitlines():
        fields = line.split()
        if len(fields) >= 4 and fields[2] == "MemFree:":
            return int(fields[3]) * 1024
    return 0


def _rate_bytes_per_s(text: str | None) -> int:
    """``ports/N/rate`` reads e.g. ``"100 Gb/sec (4X EDR)"``."""
    if not text or "Gb/sec" not in text:
        return 0
    return int(float(text.split()[0]) * 1e9) // 8


def _ports(device: Path) -> Iterable[tuple[int, str, str | None]]:
    port = 1
    while (state := _read(device / "ports" / str(port) / "state")) is not None:
        yield port, state, _read(device / "ports" / str(port) / "rate")
        port += 1


def discover(root: str | os.PathLike = "/sys") -> RdmaNumaTopology:
    """Read the node and HCA topology under ``root``; an absent tree gives an empty topology."""
    base = Path(root)
    online = _id_list(_read(base / "devices/system/node/online") or "")
    nodes = {}
    for node in online:
        nd = base / f"devices/system/node/node{node}"
        cpus = _id_list(_read(nd / "cpulist") or "")
        package = _read(base / f"devices/system/cpu/cpu{cpus[0]}/topology/physical_package_id") if cpus else None
        nodes[node] = NumaNode(node, cpus, dict(zip(online, map(int, (_read(nd / "distance") or "").split()))),
                               int(package) if package is not None else None, _free_bytes(_read(nd / "meminfo")))
    try:
        names = sorted(os.listdir(base / "class/infiniband"))
    except (FileNotFoundError, NotADirectoryError):
        names = []
    hcas = []
    for name in names:
        device = base / "class/infiniband" / name
        numa = int((_read(device / "device/numa_node") or "-1").strip())
        active = [(port, _rate_bytes_per_s(rate)) for port, state, rate in _ports(device)
                  if int(state.split(":")[0]) == _IB_PORT_ACTIVE]
        hcas.append(Hca(name, numa if numa in nodes else None, tuple(p for p, _ in active),
                        max((r for _, r in active), default=0)))
    return RdmaNumaTopology(nodes, tuple(hcas))


def pin_thread_to_hca(topology: RdmaNumaTopology, hca: Hca) -> tuple[int, ...]:
    """Bind the calling thread to the CPUs of the HCA's node that its affinity mask allows; refuse an empty set."""
    node = topology.nodes.get(hca.numa_node) if hca.numa_node is not None else None
    cpus = set(node.cpus) & os.sched_getaffinity(0) if node and node.cpus else set()
    if not cpus:
        raise ValueError(f"{hca.name}: no allowed CPU is local to NUMA node {hca.numa_node}")
    os.sched_setaffinity(0, cpus)
    return tuple(sorted(cpus))


def _syscall_numbers() -> tuple[int, int]:
    if sys.platform != "linux":
        raise OSError(errno.ENOSYS, f"NUMA binding needs Linux mbind/get_mempolicy; this host is {sys.platform}")
    numbers = _SYSCALLS.get(platform.machine())
    if numbers is None:
        raise OSError(errno.ENOSYS, f"no mbind/get_mempolicy syscall numbers for machine {platform.machine()!r}")
    return numbers


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return libc


def verify_memory_numa_node(address: int) -> int:
    """The node backing the page at ``address``: ``get_mempolicy(MPOL_F_NODE | MPOL_F_ADDR)``."""
    _, get_mempolicy = _syscall_numbers()
    node = ctypes.c_int(-1)
    if _libc().syscall(ctypes.c_long(get_mempolicy), ctypes.byref(node), None, ctypes.c_ulong(0),
                       ctypes.c_void_p(address), ctypes.c_ulong(MPOL_F_NODE | MPOL_F_ADDR)) != 0:
        code = ctypes.get_errno()
        raise OSError(code, f"get_mempolicy at {address:#x}: {os.strerror(code)}")
    return node.value


class NumaSlab:
    """A page-aligned anonymous mapping bound to one node, touched and verified page by page."""

    def __init__(self, nbytes: int, node: int):
        mbind, _ = _syscall_numbers()
        page = mmap.PAGESIZE
        self.node = int(node)
        if self.node < 0:
            raise ValueError(f"NumaSlab: node must be >= 0, got {self.node}")
        self.nbytes = max(page, -(-int(nbytes) // page) * page)
        mask = (ctypes.c_ulong * (self.node // _ULONG_BITS + 1))()
        mask[self.node // _ULONG_BITS] = 1 << (self.node % _ULONG_BITS)
        self.pages_by_node: dict[int, int] = {}
        self._mm: mmap.mmap | None = mmap.mmap(-1, self.nbytes)
        try:
            # The temporary c_char releases its buffer export at the end of this statement.
            self.address = ctypes.addressof(ctypes.c_char.from_buffer(self._mm))
            # The kernel reads ``maxnode - 1`` bits, so pass one more than the mask holds.
            if _libc().syscall(ctypes.c_long(mbind), ctypes.c_void_p(self.address), ctypes.c_ulong(self.nbytes),
                               ctypes.c_long(MPOL_BIND), mask, ctypes.c_ulong(len(mask) * _ULONG_BITS + 1),
                               ctypes.c_ulong(0)) != 0:
                code = ctypes.get_errno()
                raise OSError(code, f"mbind(MPOL_BIND, node {self.node}): {os.strerror(code)}")
            ctypes.memset(self.address, 0, self.nbytes)
            for offset in range(0, self.nbytes, page):
                found = verify_memory_numa_node(self.address + offset)
                self.pages_by_node[found] = self.pages_by_node.get(found, 0) + 1
            if set(self.pages_by_node) != {self.node}:
                raise RuntimeError(f"NumaSlab: pages by node are {self.pages_by_node}; all must be on node {self.node}")
        except BaseException:
            self.close()
            raise

    @property
    def view(self) -> memoryview:
        return memoryview(self._mm)

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
