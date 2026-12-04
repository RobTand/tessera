"""Check the host launch boundary and the exact widening code used by the MMA."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
import ctypes
import os
from pathlib import Path
import pickle
import subprocess
from threading import Event, Lock

import pytest

torch = pytest.importorskip("torch")
from tessera.regdirect_routed import SUPPORTED_RATES, fragment_stack, history_lanes
from tessera.sm86_regdirect import Routing


class SlottedRouting(Routing):
    __slots__ = ("marker",)


def planes(mode=2, rates=(4, 3, 4, 3), rows=129):
    projections = 2 if mode == 0 else 1
    schedule = tuple(rate for rate in rates for _ in range(32))
    tables = torch.zeros(projections, 16384, dtype=torch.uint8)
    scales = torch.ones(projections, rows)
    return fragment_stack(mode, [(torch.zeros(projections, rows, len(schedule), dtype=torch.uint8),
                                  schedule, None, tables, scales)])


def test_all_widening_bits(tmp_path):
    src = Path(__file__).resolve().parents[1] / "src/tessera/serving/csrc/sm86_regdirect.cu"
    lib = tmp_path / "widen.so"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-x", "c++",
                    "-shared", "-fPIC", src, "-o", lib], check=True)
    widen = ctypes.CDLL(str(lib)).sm86_widen_pair
    widen.argtypes, widen.restype = [ctypes.c_uint8, ctypes.c_uint8], ctypes.c_uint32
    codes = torch.arange(256, dtype=torch.uint8)
    finite = (codes & 127) != 127
    packed = torch.tensor([widen(b, 255-b) for b in range(256)])
    actual = packed & 65535
    assert torch.equal(packed >> 16, actual.flip([0]))
    expected = codes.view(torch.float8_e4m3fn).half().view(torch.int16).int() & 65535
    assert finite.sum() == 254
    assert torch.equal(actual[finite], expected[finite])
    assert actual[[127, 255]].tolist() == [0x7e00, 0xfe00]


@pytest.mark.parametrize("mode", [0, 2])
@pytest.mark.parametrize("rates", [(a, b) * 2 for a in SUPPORTED_RATES for b in SUPPORTED_RATES if a <= b])
def test_resident_bytes(mode, rates):
    from tessera import sm86_regdirect as rd
    source = planes(mode, rates)
    weight = rd.prepare(**source)
    e, p, n = source["wscale"].shape
    tiles = (n + 127) // 128
    groups = source["kperm"].shape[1]
    slots = sorted(rates)[::rd.GROUPS[mode]]
    words = sum(r * (256 * tiles + history_lanes(r)) for r in slots)
    expected = 4 * words + 20 * e + 2 * e * groups + 16384 * e * p + 4 * e * p * n
    assert rd.resident_bytes(weight) == expected


@pytest.mark.parametrize("a,b,ksa", [(0, 4, 1), (1, 4, 1), (3, 6, 1), (9, 3, 1),
                                     (3, 4, -1), (3, 4, 3)])
def test_packed_rate_requires_two_supported_rates_and_a_valid_boundary(a, b, ksa):
    from tessera import sm86_regdirect as rd
    source = planes()
    rd.prepare(**source)
    source["rate"][0] = a | (b << 4) | (ksa << 8)
    with pytest.raises(ValueError, match="rate|ksa"):
        rd.prepare(**source)


@pytest.mark.parametrize("field,change", [
    ("table", lambda t: t.float()), ("table", lambda t: t[..., :-1]),
    ("table", lambda t: torch.zeros(t.numel() + 1, dtype=t.dtype)[1:].view_as(t)),
    ("wire", lambda t: t[:-1]), ("expert_hist0", lambda t: t + 1),
    ("kperm", lambda t: t * 0), ("wscale", lambda t: t[..., ::2]),
    ("wscale", lambda t: torch.frombuffer(bytearray(t.nbytes + 1), dtype=t.dtype, offset=1).view_as(t)),
])
def test_malformed_planes(field, change):
    from tessera import sm86_regdirect as rd
    source = planes()
    rd.prepare(**source)
    source[field] = change(source[field])
    with pytest.raises(ValueError, match=field):
        rd.prepare(**source)


def test_geometry():
    from tessera import sm86_regdirect as rd
    assert rd.geometry(routes=1, experts=1, rows=1024, ks=128, sms=68) == (1, 8)
    assert rd.geometry(routes=1, experts=1, rows=129, ks=2, sms=68) == (1, 2)
    assert rd.geometry(routes=16, experts=1, rows=1024, ks=128, sms=68) == (2, 8)
    assert rd.geometry(routes=64, experts=1, rows=1024, ks=128, sms=68) == (4, 4)
    assert rd.geometry(routes=64, experts=8, rows=1024, ks=128, sms=64) == (1, 1)
    assert rd.geometry(routes=256, experts=1, rows=1024, ks=128, sms=68) == (4, 1)
    assert rd.geometry(routes=1, experts=1, rows=4096, ks=16, sms=68, blocks_per_sm=2) == (1, 4)
    with pytest.raises(ValueError, match="splits"):
        rd.geometry(routes=1, experts=1, rows=128, ks=2, sms=68, splits=3)


def test_route_count_bounds():
    from tessera import sm86_regdirect as rd

    ids = torch.tensor([[4], [1], [4]])
    routing = rd.routes(ids, 8, device="cpu")
    assert routing._sorted.tolist() == [1, 0, 2]
    assert routing._items.tolist() == [[1, 0, 1], [4, 1, 3]]
    with pytest.raises(ValueError, match="expert count"):
        rd.routes(ids, 2**63, device="cpu")
    with pytest.raises(ValueError, match="route count"):
        rd.routes(ids[:0], 8, device="cpu")
    last = 2**31 - 2
    assert rd.routes(torch.tensor([[last]]), last + 1, device="cpu")._items.tolist() == [[last, 0, 1]]


def test_route_expert_count_uses_index_protocol():
    from tessera import sm86_regdirect as rd

    class ExpertCount:
        def __index__(self):
            return 3

    routing = rd.routes(torch.tensor([[2, 1], [2, 1]]), ExpertCount(), device="cpu", paired=True)
    assert routing.experts == 3
    assert routing._sorted.tolist() == [1, 3, 0, 2]
    assert routing._items.tolist() == [[1, 0, 2], [2, 2, 4]]


def test_dense_down_full_wave_geometry():
    from tessera import sm86_regdirect as rd

    shape = dict(experts=1, rows=4096, ks=16, sms=68, blocks_per_sm=2, dense_down_blocks_per_sm=2)
    assert rd.geometry(routes=256, **shape) == (8, 1)
    assert rd.geometry(routes=64, **shape) == (4, 2)
    assert rd.geometry(routes=256, splits=2, **shape) == (4, 2)
    assert rd.geometry(routes=256, **dict(shape, dense_down_blocks_per_sm=1)) == (4, 1)


def test_paired_items_are_lazy(monkeypatch):
    from tessera import sm86_regdirect as rd

    ids = torch.zeros((33, 1), dtype=torch.int32)
    made = []
    tensor = torch.tensor

    def record(*args, **kwargs):
        table = tensor(*args, **kwargs)
        made.append(table)
        return table

    monkeypatch.setattr(torch, "tensor", record)
    routing = rd.routes(ids, 1, device="cpu")
    assert len(made) == 1
    assert routing._paired_items.tolist() == [[0, 0, 16], [0, 16, 32], [0, 32, 33]]
    assert routing._paired_items is made[-1]
    assert len(made) == 2


def test_concurrent_paired_items_share_one_table(monkeypatch):
    from tessera import sm86_regdirect as rd

    routing = rd.routes(torch.zeros((33, 1), dtype=torch.int32), 1, device="cpu")
    building, competing = Event(), Event()
    lock, make_items = Lock(), rd._route_items

    class ObservedLock:
        def __enter__(self):
            if building.is_set():
                competing.set()
            lock.acquire()

        def __exit__(self, *exc):
            lock.release()

    def build(*args):
        if building.is_set():
            competing.set()
        else:
            building.set()
            assert competing.wait(10), "second reader did not contend"
        return make_items(*args)

    object.__setattr__(routing, "_paired_lock", ObservedLock())
    monkeypatch.setattr(rd, "_route_items", build)
    with ThreadPoolExecutor(2) as workers:
        first = workers.submit(lambda: routing._paired_items)
        assert building.wait(10)
        second = workers.submit(lambda: routing._paired_items)
        assert first.result(timeout=15) is second.result(timeout=15)


@pytest.mark.parametrize("paired", [False, True], ids=["cold", "prepared"])
@pytest.mark.parametrize("restore", [copy, deepcopy, lambda r: pickle.loads(pickle.dumps(r))],
                         ids=["copy", "deepcopy", "pickle"])
def test_routing_copy_restores_independent_lock(paired, restore):
    from tessera import sm86_regdirect as rd

    routing = rd.routes(torch.zeros((33, 1), dtype=torch.int32), 1, device="cpu", paired=paired)
    with routing._paired_lock:
        restored = restore(routing)
        assert restored._paired_lock is not routing._paired_lock
        assert (restored._paired is not None) == paired
        assert torch.equal(restored._sorted, routing._sorted)
        assert torch.equal(restored._items, routing._items)
        assert restored._paired_items.tolist() == [[0, 0, 16], [0, 16, 32], [0, 32, 33]]


def restore_legacy_slots(routing):
    state = vars(routing).copy()
    del state["_paired_lock"], state["_spans"]
    state["_paired_items"] = routing._paired_items
    restored = object.__new__(type(routing))
    restored.__setstate__((state, {"marker": routing.marker}))
    return restored


@pytest.mark.parametrize("restore", [copy, deepcopy, lambda r: pickle.loads(pickle.dumps(r)), restore_legacy_slots],
                         ids=["copy", "deepcopy", "pickle", "legacy"])
def test_routing_copy_preserves_subclass_slots(restore):
    from tessera import sm86_regdirect as rd

    base = rd.routes(torch.zeros((33, 1), dtype=torch.int32), 1, device="cpu")
    routing = SlottedRouting(base.experts, base.tokens, base.top_k, base._sorted, base._items, base._spans)
    object.__setattr__(routing, "marker", ["slot state"])
    restored = restore(routing)
    assert type(restored) is SlottedRouting
    assert restored.marker == ["slot state"]
    assert restored._paired_lock is not routing._paired_lock
    assert restored._paired_items.tolist() == [[0, 0, 16], [0, 16, 32], [0, 32, 33]]


def test_library_build_policy(monkeypatch, tmp_path):
    from torch.utils import cpp_extension
    from tessera import sm86_regdirect as rd

    name = "tessera_sm86_regdirect_sm_86"

    class LoaderCalled(Exception):
        pass

    def load(module, *args, **kwargs):
        assert module == name
        raise LoaderCalled

    rd._library.cache_clear()
    try:
        monkeypatch.delenv("TESSERA_LOAD_BUILT", raising=False)
        monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "jit"))
        monkeypatch.setattr(rd, "ensure_toolchain_on_path", lambda torch: None)
        monkeypatch.setattr(cpp_extension, "load", load)
        with pytest.raises(LoaderCalled):
            rd._library("sm_86")

        retained = tmp_path / "retained"
        monkeypatch.setenv("TESSERA_LOAD_BUILT", str(retained))
        monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(retained))
        monkeypatch.setattr(cpp_extension, "_get_build_directory",
                            lambda *a, **kw: pytest.fail("sm86 requested a retained build directory"))
        monkeypatch.setattr(cpp_extension, "load", lambda *a, **kw: pytest.fail("sm86 started a retained build"))
        with pytest.raises(RuntimeError, match=f"^{name}: TESSERA_LOAD_BUILT has no retained loader for this library$"):
            rd._library("sm_86")
        assert not retained.exists()
    finally:
        rd._library.cache_clear()


def test_resolve_neg_uses_shared_helper():
    from tessera import lazy_neg, sm86_regdirect as rd

    assert rd.resolve_neg is lazy_neg.resolve_neg
    assert not hasattr(rd, "_resolve_neg")
