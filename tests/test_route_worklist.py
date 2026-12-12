"""The native route worklist against the torch routing tables (tessera#2412).

``route_worklist`` builds a MoE layer's routing tables in one CUDA launch. The
torch body of ``routed_class_dispatch._routing_tables`` is the reference: the
CUDA tests compare every plane bit for bit (``rw_sorted`` through its int32
view, so a changed -0 or NaN payload is seen), in eager and in graph replay.
The CPU tests pin the dispatch: CPU routes take the reference and never touch
the native provider, and a routing's claim slot serves exactly one launch.
"""
from __future__ import annotations

import pytest
import torch

from tessera import routed_class_dispatch as rcd
from tessera.errors import GrammarError

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _never():
    raise AssertionError("CPU routes must not reach the native worklist")


def test_cpu_routes_take_the_reference_and_never_the_native_provider():
    ids = torch.tensor([[2, 0], [2, 2], [1, 0]], dtype=torch.int32)
    rw = torch.tensor([[0.5, -0.0], [1.0, 2.0], [3.0, 4.0]])
    routing = rcd._routing_tables(ids, rw, 4, torch.device("cpu"), (1, 2), _never)
    assert routing.claims is None
    assert routing.offsets.tolist() == [0, 2, 3, 6, 6]
    assert routing.flat_sorted.tolist() == [1, 5, 4, 0, 2, 3]
    assert routing.superblocks(2).tolist() == [0, 1, 2, 4, 4]


def test_a_claim_slot_serves_one_launch():
    ids = torch.tensor([[1], [0]], dtype=torch.int64)
    routing = rcd._routing_tables(ids, torch.ones(2, 1), 2, torch.device("cpu"), (64,))
    gate_up = routing.claim(0)
    assert gate_up.tolist() == [0] and gate_up.dtype == torch.int32
    assert routing.claim(1).data_ptr() != gate_up.data_ptr()
    for slot in (0, 1):
        with pytest.raises(GrammarError, match=f"claim slot {slot} of this routing is spent"):
            routing.claim(slot)


# --- CUDA parity ---------------------------------------------------------------

def _native():
    from tessera import routed_fused as rf
    return rf._ext("value")


def _population(tokens, top_k, experts, shape, gen):
    if shape == "uniform":
        ids = torch.randint(0, experts, (tokens, top_k), generator=gen)
    elif shape == "hot":                       # every route on one expert; the rest empty
        ids = torch.full((tokens, top_k), experts - 1)
    elif shape == "sparse":                    # a few experts, duplicates inside a token
        ids = torch.randint(0, min(experts, 3), (tokens, top_k), generator=gen) * max(1, experts // 3)
    else:                                      # descending, the reverse of the sorted order
        ids = torch.arange(tokens * top_k).flip(0).remainder(experts).reshape(tokens, top_k)
    return ids


def _weights(shape, dtype, gen):
    w = torch.randn(shape, generator=gen)
    flat = w.view(-1)
    special = torch.tensor([-0.0, 0.0, float("nan"), float("inf"), -float("inf"), 1e-40, -1e-45])
    flat[:min(flat.numel(), special.numel())] = special[:flat.numel()]
    return w.to(dtype)


def _assert_same(native, ref, widths):
    assert torch.equal(native.offsets, ref.offsets)
    assert torch.equal(native.flat_sorted, ref.flat_sorted)
    assert native.rw_sorted.dtype == torch.float32
    assert torch.equal(native.rw_sorted.view(torch.int32), ref.rw_sorted.view(torch.int32))
    for bm in widths:
        assert torch.equal(native.superblocks(bm), ref.superblocks(bm)), bm
    assert native.claims.tolist() == [0, 0]
    assert (native.tokens, native.top_k) == (ref.tokens, ref.top_k)


@pytest.mark.parametrize("window", [True, False], ids=["window", "regdirect"])
def test_registered_operator_uses_native_tables(monkeypatch, window):
    from types import SimpleNamespace
    from tessera import regdirect_op, regdirect_routed, routed_fused, routed_window_op

    ids = torch.tensor([[2, 0], [2, 2], [1, 0]], dtype=torch.int32)
    rw = torch.tensor([[0.5, -0.0], [1.0, 2.0], [3.0, 4.0]])
    ref = rcd._routing_tables(ids, rw, 4, ids.device, (2,))
    calls = []

    def worklist(indices, weights, experts, widths):
        calls.append((experts, widths))
        assert torch.equal(indices, ids) and torch.equal(weights, rw)
        return (torch.tensor([0, 2, 3, 6, 6, 1, 5, 4, 0, 2, 3, 0, 1, 2, 4, 4, 0, 0], dtype=torch.int32),
                torch.tensor([-0., 4., 3., .5, 1., 2.]))

    lib = SimpleNamespace(WORKLIST_EXPERTS_MAX=4, route_worklist=worklist)
    kernel = SimpleNamespace(module=lib, work_shape=lambda *a: (2, 1), prepare_input=lambda *a: (a[0], None))
    resources = rcd._make_dispatch_resources(ids.device, kernel)
    key = rcd._retain_dispatch_resources(resources)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: t is ids))
    monkeypatch.setattr(routed_fused, "load_for_device", lambda device, ext, name: lib)
    tables = []

    class Captured(Exception):
        pass

    def capture(mode, x, scale, routing, **kwargs):
        tables.append(routing)
        raise Captured

    monkeypatch.setattr(rcd, "dispatch_class_projection", capture)
    x = torch.ones(3, 8)
    with pytest.raises(Captured):
        if window:
            routed_window_op._routed_window_classes._init_fn(
                x, ids, rw, None, [], [], [], [], [x] * 3, [], [], [0], [4], [1], [1], [0],
                torch.zeros(2), "value", False, key, False, 1.)
        else:
            planes = [x.unsqueeze(0)] * len(regdirect_routed.PAYLOAD_FIELDS)
            regdirect_op.routed_regdirect_classes._init_fn(
                x, ids, rw, None, planes, planes, [], [], [0], [4], [0], key, False, 1.)
    assert calls == [(4, [2])]
    _assert_same(tables[0], ref, (2,))


@cuda
@pytest.mark.parametrize("tokens", [1, 4, 8, 16, 32, 64, 256, 2048])
@pytest.mark.parametrize("top_k,experts", [(1, 1), (4, 32), (8, 128), (8, 512), (2, "max")])
@pytest.mark.parametrize("shape", ["uniform", "hot", "sparse", "descending"])
def test_native_worklist_equals_the_reference(tokens, top_k, experts, shape):
    if experts == "max":                       # the largest expert count the shared memory admits
        experts = _native().WORKLIST_EXPERTS_MAX
    gen = torch.Generator().manual_seed(tokens * 1009 + top_k * 31 + experts)
    widths = (64, 128, 8, 1, 7)
    for id_dtype in (torch.int32, torch.int64):
        for w_dtype in (torch.float32, torch.bfloat16, torch.float16):
            ids = _population(tokens, top_k, experts, shape, gen).to(id_dtype).cuda()
            rw = _weights(ids.shape, w_dtype, gen).cuda()
            device = ids.device
            ref = rcd._routing_tables(ids, rw, experts, device, widths)
            native = rcd._routing_tables(ids, rw, experts, device, widths, _native)
            _assert_same(native, ref, widths)


@cuda
@pytest.mark.parametrize("tokens,top_k,experts", [
    (129, 8, 256), (1000, 8, 288),             # a partial chunk after full ones
    (8192, 8, 256), (16384, 8, 288),           # tessera#2550: 65,536 and 131,072 routes
])
@pytest.mark.parametrize("shape", ["uniform", "hot", "sparse", "descending"])
def test_native_worklist_equals_the_reference_past_one_chunk(tokens, top_k, experts, shape):
    gen = torch.Generator().manual_seed(tokens * 1009 + top_k * 31 + experts)
    widths = (64, 128, 8, 1, 7)
    for id_dtype, w_dtype in ((torch.int32, torch.bfloat16), (torch.int64, torch.float32),
                              (torch.int32, torch.float16)):
        ids = _population(tokens, top_k, experts, shape, gen).to(id_dtype).cuda()
        rw = _weights(ids.shape, w_dtype, gen).cuda()
        ref = rcd._routing_tables(ids, rw, experts, ids.device, widths)
        native = rcd._routing_tables(ids, rw, experts, ids.device, widths, _native)
        _assert_same(native, ref, widths)


@cuda
def test_native_worklist_replays_in_a_graph_with_new_routes():
    gen = torch.Generator().manual_seed(2412)
    widths = (64, 128)
    ids = torch.randint(0, 32, (8, 4), generator=gen, dtype=torch.int32).cuda()
    rw = torch.rand(8, 4, generator=gen).cuda()
    eager = rcd._routing_tables(ids, rw, 32, ids.device, widths, _native)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        rcd._routing_tables(ids, rw, 32, ids.device, widths, _native)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = rcd._routing_tables(ids, rw, 32, ids.device, widths, _native)
    for _ in range(2):
        captured.claims.fill_(-1)
        graph.replay()
        torch.cuda.synchronize()
        _assert_same(captured, eager, widths)
    ids.copy_(torch.randint(0, 32, (8, 4), generator=gen, dtype=torch.int32))
    rw.copy_(torch.rand(8, 4, generator=gen))
    graph.replay()
    torch.cuda.synchronize()
    _assert_same(captured, rcd._routing_tables(ids, rw, 32, ids.device, widths), widths)


@cuda
@pytest.mark.parametrize("case,match", [
    ("ids_dtype", "expert_ids must be contiguous int32 or int64"),
    ("ids_strided", "expert_ids must be contiguous int32 or int64"),
    ("w_dtype", "routing_weights must be contiguous fp32, bf16 or fp16"),
    ("w_shape", "routing_weights must be contiguous fp32, bf16 or fp16"),
    ("w_neg", "routing tensors must not be negative views"),
    ("experts_zero", "the route worklist serves 1 .."),
    ("experts_many", "the route worklist serves 1 .."),
    ("width_zero", "a superblock width must be a positive int32"),
    ("widths_many", "the route worklist derives at most"),
])
def test_native_worklist_refuses_by_name(case, match):
    lib = _native()
    ids = torch.zeros(4, 2, dtype=torch.int32, device="cuda")
    rw = torch.ones(4, 2, device="cuda")
    experts, widths = 8, [64]
    if case == "ids_dtype":
        ids = ids.to(torch.int16)
    elif case == "ids_strided":
        ids = torch.zeros(2, 4, dtype=torch.int32, device="cuda").t()
    elif case == "w_dtype":
        rw = rw.double()
    elif case == "w_shape":
        rw = rw[:3]
    elif case == "w_neg":
        rw = rw._neg_view()
    elif case == "experts_zero":
        experts = 0
    elif case == "experts_many":
        experts = lib.WORKLIST_EXPERTS_MAX + 1
    elif case == "width_zero":
        widths = [0]
    else:
        widths = list(range(1, 33))
    with pytest.raises(RuntimeError, match=match):
        lib.route_worklist(ids, rw, experts, widths)


@cuda
def test_experts_past_the_worklist_capacity_take_the_reference():
    experts = _native().WORKLIST_EXPERTS_MAX + 1
    ids = torch.tensor([[experts - 1, 0], [3, experts - 1]], dtype=torch.int32, device="cuda")
    rw = torch.tensor([[0.5, -2.0], [3.0, -0.0]], device="cuda")
    routing = rcd._routing_tables(ids, rw, experts, ids.device, (64,), _native)
    ref = rcd._routing_tables(ids, rw, experts, ids.device, (64,))
    assert routing.claims is None
    assert torch.equal(routing.offsets, ref.offsets) and torch.equal(routing.flat_sorted, ref.flat_sorted)
    assert torch.equal(routing.rw_sorted.view(torch.int32), ref.rw_sorted.view(torch.int32))


@cuda
def test_routing_resolves_negative_weight_views_before_the_native_entry():
    ids = torch.tensor([[1, 0], [0, 1]], dtype=torch.int32, device="cuda")
    rw = torch.tensor([[0.5, -2.0], [3.0, -0.0]], device="cuda")
    neg = rw._neg_view()
    ref = rcd._routing_tables(ids, neg, 2, ids.device, (64,))
    native = rcd._routing_tables(ids, neg, 2, ids.device, (64,), _native)
    _assert_same(native, ref, (64,))
