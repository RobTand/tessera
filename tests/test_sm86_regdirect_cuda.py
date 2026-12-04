"""Run the fragment decode, both MMA operands and the epilogues on the RTX 3080."""
import ctypes
import functools
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip
                                or torch.cuda.get_device_capability() < (8, 0), reason="requires NVIDIA sm_80+")

from tessera.fragment_wire import FRAGMENT_RATES, decode_fragment, history_lanes, repack_codes
from tessera.regdirect_routed import fragment_stack, with_zero_row


PAIRS = [(a, b) for a in FRAGMENT_RATES for b in FRAGMENT_RATES if a <= b]


@functools.lru_cache(None)
def case(mode, experts, pair=None, rows=131):
    from tessera import sm86_regdirect as rd

    p = 2 if mode == 0 else 1
    k = 128
    gen = torch.Generator().manual_seed(812 + mode)
    blocks, reference = [], []
    for e in range(experts):
        a, b = pair or (4, 3)
        steps = [(a, b) * 2, (b,) * 4, (a,) * 4][e]
        rates = tuple(r for r in steps for _ in range(32))
        body = torch.randint(1 << max(steps), (p, rows, k), generator=gen) % (1 << torch.tensor(rates))
        start = torch.randint(16384, (p, k), generator=gen)
        tab = torch.randint(-2, 3, (p, 16384), generator=gen).to(torch.float8_e4m3fn).view(torch.uint8)
        scale = torch.randint(1, 5, (p, rows), generator=gen).float() / 8
        blocks.append((body, rates, start, tab, scale))
        wire = repack_codes(body, rates, projection_group="gate_up" if mode == 0 else "down", start_state=start)
        reference.append(decode_fragment(wire, tab).reshape(p, rows, k))
    planes = fragment_stack(mode, blocks)
    return rd.prepare(**planes, device="cuda"), torch.stack(reference), planes


@pytest.mark.parametrize("m", [1, 4, 8, 16, 64, 256])
def test_build_routes_inside_graph(m):
    from tessera import sm86_regdirect as rd

    ids = torch.zeros((m, 3), dtype=torch.int32 if m <= 8 else torch.int64, device="cuda")
    gen = torch.Generator().manual_seed(860)
    x = with_zero_row(torch.randint(-2, 3, (m, 128), generator=gen).cuda().half() / 32)
    gate, _, _ = case(0, 3)
    down, _, _ = case(2, 3)

    def project(routes):
        up = rd.forward(gate, x, a_mode="fp16", routing=routes)
        return up, rd.forward(down, with_zero_row(up[:, :128].contiguous().half()), a_mode="fp16", routing=routes)

    initial = rd.routes(ids, 3, device="cuda")
    table_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(table_graph):
        wide = rd.routes(511 - ids, 512, device="cuda", paired=True)

    project(initial)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        routing = rd.routes(ids, 3, device="cuda", paired=True)
        output = project(routing)

    def check(actual, reference):
        assert torch.equal(actual._sorted, reference._sorted)
        for field in ("_items", "_paired_items"):
            expected = getattr(reference, field)
            table = getattr(actual, field)
            assert table[-1, 0].item() == len(expected)
            assert torch.equal(table[:len(expected)], expected)

    for fixture in (torch.tensor([2, 0, 2]).expand(m, -1), torch.randint(3, (m, 3), generator=gen)):
        ids.copy_(fixture)
        table_graph.replay()
        graph.replay()
        reference = rd.routes(fixture, 3, device="cuda", paired=True)
        check(routing, reference)
        check(wide, rd.routes(511 - fixture, 512, device="cuda", paired=True))
        # Eager CUDA routes plan K parts with the same kernel occupancy as the graph.
        for actual, expected in zip(output, project(rd.routes(fixture.cuda(), 3, device="cuda"))):
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_device_routes_replay_fewer_splits(monkeypatch):
    from tessera import sm86_regdirect as rd

    device = torch.device("cuda", torch.cuda.current_device())
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    blocks = rd._capacity(device, 0, 1, True, True, case(0, 3)[0]._extended, device_plan=True)
    # One, two and three items of workers // 6 row tiles ask for four, three and two K parts.
    weight, decoded, planes = case(0, 3, rows=rd.TILE * (sms * blocks // 6))
    x = torch.randint(-2, 3, (1, decoded.size(-1)), generator=torch.Generator().manual_seed(87)).half()
    xbuf = with_zero_row(x.cuda())
    ids = torch.zeros((1, 3), dtype=torch.int64, device="cuda")
    args = dict(a_mode="fp16", limit=3.5)
    rd.forward(weight, xbuf, routing=rd.routes(ids, 3, device="cuda"), **args)
    partials, launch = [], rd._launch

    def capture_launch(weight, tensors, *rest):
        partials.append(dict(zip(rd._POINTERS, (*weight._planes, *tensors)))["partial"])
        return launch(weight, tensors, *rest)

    monkeypatch.setattr(rd, "_launch", capture_launch)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = rd.forward(weight, xbuf, routing=rd.routes(ids, 3, device="cuda"), **args)
    (partial,) = partials
    assert partial.size(0) == weight.ks
    seen = []
    for fixture in ([[0, 0, 0]], [[0, 1, 0]], [[2, 1, 0]]):
        fixture = torch.tensor(fixture)
        ids.copy_(fixture)
        partial.fill_(float("nan"))
        graph.replay()
        items = len(rd.routes(fixture, 3, device="cuda")._items)
        splits = rd.geometry(routes=3, experts=3, rows=weight.shape[-1], ks=weight.ks, sms=sms,
                             blocks_per_sm=blocks, items=items)[1]
        written = (~partial.isnan()).flatten(1).any(1).tolist()
        assert written == [s < splits for s in range(weight.ks)]
        assert torch.equal(out.cpu().view(torch.int16), oracle(decoded, planes["wscale"], fixture, x, 0).view(torch.int16))
        seen.append(splits)
    assert seen == sorted(set(seen), reverse=True) and seen[-1] > 1


@pytest.mark.parametrize("m", [1, 4, 8, 64, 512, 1000, 2048])
@pytest.mark.parametrize("experts,top_k", [(32, 4), (128, 8), (512, 8)])
def test_cuda_routes_match_cpu_routes(m, experts, top_k):
    from tessera import sm86_regdirect as rd

    gen = torch.Generator().manual_seed(m * experts)
    ids = torch.rand((m, experts), generator=gen).topk(top_k).indices
    ids[m // 2:] = ids[0]
    reference = rd.routes(ids, experts, device="cuda", paired=True)
    actual = rd.routes(ids.cuda(), experts, device="cuda")
    assert torch.equal(actual._sorted, reference._sorted)
    for field in ("_items", "_paired_items"):
        table, expected = getattr(actual, field), getattr(reference, field)
        assert table[-1, 0].item() == len(expected)
        assert torch.equal(table[:len(expected)], expected)


def test_cuda_route_refusals():
    from tessera import sm86_regdirect as rd

    ids = torch.zeros((2, 2), dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError, match="at most 512 experts"):
        rd.routes(ids, 513, device="cuda")
    with pytest.raises(ValueError, match="expert_ids must be on cpu"):
        rd.routes(ids, 3, device="cpu")
    storage = torch.zeros(ids.numel() + 1, dtype=torch.int64, device="cuda")

    class Misaligned:
        __cuda_array_interface__ = dict(shape=tuple(ids.shape), typestr="<i8", strides=None, version=3,
                                        data=(storage.data_ptr() + 4, False))

    misaligned = torch.as_tensor(Misaligned(), device="cuda")
    assert misaligned.data_ptr() == storage.data_ptr() + 4
    with pytest.raises(ValueError, match="expert_ids needs 8-byte alignment"):
        rd.routes(misaligned, 3, device="cuda")


@pytest.mark.parametrize("bad", [None, -1, 3])
def test_cuda_routes_trap_out_of_range_ids(bad):
    from tessera import sm86_regdirect as rd

    # This process leases its JIT workspace, so the child loads the same library instead of building one.
    library = rd._native(torch.device("cuda", torch.cuda.current_device()))._name
    code = ("import sys, torch\nfrom torch.utils import cpp_extension\n"
            "cpp_extension.load = lambda *args, **kwargs: sys.argv[1]\n"
            "from tessera import sm86_regdirect as rd\n"
            f"rd.routes(torch.tensor([[0, {2 if bad is None else bad}]], device='cuda'), 3, device='cuda')\n"
            "torch.cuda.synchronize()\nprint('completed')\n")
    result = subprocess.run([sys.executable, "-c", code, library], capture_output=True, text=True, timeout=300,
                            env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)))
    assert (result.returncode == 0) == (bad is None), result.stderr
    assert ("completed" in result.stdout) == (bad is None)


def test_packed_widening_on_device():
    from tessera import sm86_regdirect as rd
    words = torch.empty(256, device="cuda", dtype=torch.int32)
    probe = rd._native(words.device).sm86_widen_table
    probe.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    torch.cuda.check_error(probe(words.data_ptr(), torch.cuda.current_stream().cuda_stream))
    codes = torch.arange(256, dtype=torch.uint8)
    bits = codes.view(torch.float8_e4m3fn).half().view(torch.int16).int() & 65535
    bits[127], bits[255] = 0x7e00, 0xfe00
    assert torch.equal(words.cpu(), bits | (bits.flip([0]) << 16))


def test_native_fp16_rejects_low_activation():
    from tessera import sm86_regdirect as rd

    weight, decoded, _ = case(2, 1)
    x = torch.zeros((2, decoded.size(-1)), dtype=torch.float16, device="cuda")
    out = torch.ones((1, weight.shape[-1]), dtype=torch.bfloat16, device="cuda")
    params = rd._Params(*(t.data_ptr() for t in weight._planes), x.data_ptr(),
                        None, None, None, None, out.data_ptr(), None, None, None, None, None,
                        weight.ks, out.size(1), 1, 1, 1, 1, 1, 1, 1, float("inf"))
    launch = rd._native(x.device).sm86_launch
    stream = torch.cuda.current_stream().cuda_stream
    assert launch(ctypes.byref(params), 2, 1, 1, weight._extended, 0, stream) == 0
    assert torch.count_nonzero(out).item() == 0
    out.fill_(1)
    params.x_lo = x.data_ptr()
    assert launch(ctypes.byref(params), 2, 1, 1, weight._extended, 0, stream) == 1
    assert torch.all(out == 1).item()


@pytest.mark.parametrize("ids_device", ["cpu", "cuda"])
@pytest.mark.parametrize("low", [False, True])
def test_native_single_ks_requires_fp16(low, ids_device):
    from tessera import sm86_regdirect as rd

    weight, decoded, _ = case(0, 1)
    routing = rd.routes(torch.zeros((1, 1), dtype=torch.int32, device=ids_device), 1, device="cuda")
    x = torch.zeros((2, decoded.size(-1)), dtype=torch.float16, device="cuda")
    out = torch.ones((1, weight.shape[-1]), dtype=torch.bfloat16, device="cuda")
    params = rd._Params(*(t.data_ptr() for t in weight._planes), x.data_ptr(),
                        None, routing._sorted.data_ptr(), routing._items.data_ptr(), None, out.data_ptr(),
                        None, None, None, x.data_ptr() if low else None, None,
                        weight.ks, out.size(1), 1, 1, 1, 1, 1, 0, 1, float("inf"))
    launch = rd._native(x.device).sm86_launch
    assert launch(ctypes.byref(params), 0, 1, 0, weight._extended, 1,
                  torch.cuda.current_stream().cuda_stream) == 1
    assert torch.all(out == 1).item()


def test_native_capacity_rejects_paired_fp16():
    from tessera import sm86_regdirect as rd

    x = torch.empty(1, device="cuda")
    capacity = rd._native(x.device).sm86_capacity
    blocks = ctypes.c_int(-1)
    assert capacity(2, 1, 1, 0, 0, 0, 1, 0, 0, ctypes.byref(blocks)) == 0
    assert blocks.value > 0
    blocks.value = -1
    assert capacity(2, 1, 1, 0, 0, 0, 1, 0, 1, ctypes.byref(blocks)) == 1
    assert blocks.value == -1


@pytest.mark.parametrize("ids_device", ["cpu", "cuda"])
def test_capture_refuses_cold_paired_items(monkeypatch, ids_device):
    from tessera import sm86_regdirect as rd

    weight, decoded, _ = case(2, 1)
    routing = rd.routes(torch.zeros((33, 1), dtype=torch.int32, device=ids_device), 1, device="cuda")
    x = torch.zeros((34, decoded.size(-1)), dtype=torch.uint8, device="cuda")
    x[:-1, 0] = 0x38
    scale = torch.ones(33, device="cuda")
    args = dict(a_mode="e4m3", a_scale=scale, x_lo=x, a_scale_lo=scale, routing=routing)
    # CUDA routes build the paired table with the default one, so capture needs no host table.
    expected = rd.forward(weight, x, **args) if ids_device == "cuda" else None
    monkeypatch.setattr(rd, "_route_items", lambda *args: pytest.fail("capture tried to build a route table"))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        scale.add_(0)
        if expected is None:
            with pytest.raises(ValueError, match=r"routes\(\.\.\., paired=True\)"):
                rd.forward(weight, x, **args)
        else:
            out = rd.forward(weight, x, **args)
    if expected is not None:
        graph.replay()
        assert expected.count_nonzero().item() and torch.equal(out, expected)


@pytest.mark.parametrize("mode", [0, 2])
@pytest.mark.parametrize("pair", PAIRS)
def test_dump(mode, pair):
    from tessera import sm86_regdirect as rd
    weight, expected, _ = case(mode, 3, pair)
    assert torch.equal(rd.dump(weight).cpu(), expected)


@pytest.mark.parametrize("mode", [0, 2])
@pytest.mark.parametrize("pair", [(a, b) for a, b in PAIRS if a < b])
def test_descending_segments(mode, pair):
    from tessera import sm86_regdirect as rd

    _, expected, planes = case(mode, 1, pair)
    a, b = pair
    half = planes["ks"] // 2
    tiles = (expected.size(-2) + rd.TILE - 1) // rd.TILE
    changed = dict(planes, rate=torch.full_like(planes["rate"], b | a << 4 | half << 8),
                   wire=planes["wire"].view(tiles, -1).roll(-half * a * 256, 1).flatten(),
                   hist=planes["hist"].roll(-half * a * history_lanes(a)),
                   kperm=planes["kperm"].roll(-half * rd.GROUPS[mode], 1))
    assert torch.equal(rd.dump(rd.prepare(**changed, device="cuda")).cpu(), expected)


@pytest.mark.parametrize("a_mode", ["fp16", "e4m3"])
def test_identity_reaches_every_k_column(a_mode):
    from tessera import sm86_regdirect as rd
    weight, ref, planes = case(2, 1)
    k = ref.shape[-1]
    x = torch.eye(k, device="cuda", dtype=torch.float16)
    scale = None
    if a_mode == "e4m3":
        x = x.to(torch.float8_e4m3fn).view(torch.uint8)
        scale = torch.ones(k, device="cuda")
    out = rd.forward(weight, with_zero_row(x), a_mode=a_mode, a_scale=scale)
    assert torch.equal(out.cpu(), (ref[0, 0].view(torch.float8_e4m3fn).float().T * planes["wscale"][0, 0]).bfloat16())


def oracle(decoded, wscale, ids, x, mode, scale=None, low=None, scale_lo=None, route_weights=None):
    """Return FP64 dot products in the projection's output order, rounded like its epilogue."""
    top_k = ids.size(1)
    order = ids.flatten().argsort(stable=True)
    expected = torch.empty(len(order), decoded.size(-2), dtype=torch.bfloat16)
    for pos, flat in enumerate(order.tolist()):
        e = int(ids.flatten()[flat])
        arow = flat // top_k if mode == 0 else pos
        weight = decoded[e].view(torch.float8_e4m3fn).double()
        values = (weight @ x[arow].double()).float() * (1 if scale is None else scale[arow])
        if low is not None:
            values += (weight @ low[arow].double()).float() * scale_lo[arow]
        values *= wscale[e]
        if mode == 0:
            gate, up = values.bfloat16().float()
            gate = gate.clamp(max=3.5)
            expected[pos] = (gate / (1 + (-gate).exp())) * up.clamp(-3.5, 3.5)
        else:
            expected[flat] = values[0] * (1 if route_weights is None else route_weights[pos])
    return expected


@pytest.mark.parametrize("m,pair", [(m, None) for m in (1, 4, 8, 16, 64, 128)] +
                         [(4, pair) for pair in PAIRS] + [(m, (2, 5)) for m in (1, 16, 64)])
@pytest.mark.parametrize("experts", [1, 3])
@pytest.mark.parametrize("mode,mul", [(0, False), (2, False), (2, True)])
@pytest.mark.parametrize("a_mode", ["fp16", "e4m3", "two-term"])
def test_integer_products_against_fp64(m, pair, experts, mode, mul, a_mode):
    from tessera import sm86_regdirect as rd

    weight, decoded, planes = case(mode, experts, pair)
    k = decoded.size(-1)
    top_k = min(2, experts)
    ids = (torch.arange(m * top_k).reshape(m, top_k) * 2 + 1) % experts
    route_weights = ((torch.arange(ids.numel()) % 5 + 1) / 8).float()
    xrows = m if mode == 0 else ids.numel()
    gen = torch.Generator().manual_seed(m)
    x = torch.randint(-2, 3, (xrows, k), generator=gen).half()
    scale = (torch.arange(xrows) % 3 + 1).float() / 4 if a_mode != "fp16" else None
    # The 1/128 offset exercises values between FP8 grid points.
    if a_mode == "fp16":
        x += 1 / 128
    packed = x.to(torch.float8_e4m3fn).view(torch.uint8) if scale is not None else x
    xbuf = with_zero_row(packed.cuda())
    args = dict(a_mode="fp16" if scale is None else "e4m3", a_scale=None if scale is None else scale.cuda(),
                route_weight=route_weights.cuda() if mul else None, limit=3.5)
    low = scale_lo = None
    if a_mode == "two-term":
        low = torch.randint(-2, 3, x.shape, generator=gen).half()
        scale_lo = (torch.arange(xrows) % 5 + 1).float() / 32
        args.update(x_lo=with_zero_row(low.to(torch.float8_e4m3fn).view(torch.uint8).cuda()),
                    a_scale_lo=scale_lo.cuda())
    expected = oracle(decoded, planes["wscale"], ids, x, mode, scale, low, scale_lo, route_weights if mul else None)
    for routing in [rd.routes(i, experts, device="cuda") for i in (ids, ids.cuda())] if experts > 1 else [None]:
        for splits in (*range(1, weight.ks + 1), None):
            out = rd.forward(weight, xbuf, splits=splits, **dict(args, routing=routing))
            assert torch.equal(out.cpu().view(torch.int16), expected.view(torch.int16))


def test_singleton_row_exceeds_capacity(monkeypatch):
    from unittest.mock import Mock
    from tessera import sm86_regdirect as rd

    weight, decoded, _ = case(0, 2, (2, 5))
    routes = rd.routes(torch.tensor([[0, 1]]), 2, device="cuda")
    x = with_zero_row(torch.ones(1, decoded.size(-1), device="cuda", dtype=torch.float16))
    launch = Mock(wraps=rd._launch)
    monkeypatch.setattr(rd, "_launch", launch)
    expected = rd.forward(weight, x, routing=routes, a_mode="fp16")
    assert launch.call_args.args[-1] == weight.ks
    # Device routes cannot see one route per expert on the host, so they never stage the row.
    planned = rd.forward(weight, x, routing=rd.routes(torch.tensor([[0, 1]], device="cuda"), 2, device="cuda"),
                         a_mode="fp16")
    assert launch.call_args.args[-1] == 0
    assert torch.equal(planned, expected)

    capacity = rd._capacity

    def oversized(device, mode, rt, fp16, routed, extended, single_ks=0, **kwargs):
        return 0 if single_ks else capacity(device, mode, rt, fp16, routed, extended)

    monkeypatch.setattr(rd, "_capacity", oversized)
    actual = rd.forward(weight, x, routing=routes, a_mode="fp16")
    assert launch.call_args.args[-1] == 0
    assert torch.equal(actual, expected)


def test_launch_refusals():
    from tessera import sm86_regdirect as rd
    weight, ref, planes = case(2, 1)
    x = torch.zeros(2, ref.size(-1), device="cuda", dtype=torch.float16)
    assert rd.forward(weight, x, a_mode="fp16").shape == (1, ref.size(-2))
    for rate in (0, 1, 6, 9):
        bad = dict(planes, rate=torch.tensor([3 | rate << 4 | 1 << 8], dtype=torch.int32, device="cuda"))
        with pytest.raises(ValueError, match="rate"):
            rd.prepare(**bad, device="cuda")
    for bad, match in [(x.float(), "dtype"), (x[:, :-1].contiguous(), "shape"),
                       (x[:, ::2], "contiguous"), (torch.empty(x.numel()+1, dtype=x.dtype,
                                                             device="cuda")[1:].view_as(x), "align")]:
        with pytest.raises(ValueError, match=match):
            rd.forward(weight, bad, a_mode="fp16")
    with pytest.raises(ValueError, match="a_scale"):
        rd.forward(weight, x.to(torch.uint8), a_mode="e4m3")

    packed = x.to(torch.uint8)
    scale = torch.ones(1, device=x.device)
    for lo, ls, field in [(packed, None, "together"), (None, scale, "together"),
                          (x, scale, "dtype"), (packed[:-1], scale, "shape"),
                          (packed.cpu(), scale, "must be on"), (packed, scale.half(), "dtype"),
                          (packed, scale[None], "shape"), (packed.T.contiguous().T, scale, "contiguous")]:
        with pytest.raises(ValueError, match=field):
            rd.forward(weight, packed, a_mode="e4m3", a_scale=scale, x_lo=lo, a_scale_lo=ls)
    with pytest.raises(ValueError, match="requires e4m3"):
        rd.forward(weight, x, a_mode="fp16", x_lo=x, a_scale_lo=scale)


@pytest.mark.parametrize("pair", [(r, r) for r in FRAGMENT_RATES] + [(2, 5)])
@pytest.mark.parametrize("m", [1, 4, 5, 8, 9, 16, 17, 32, 33, 64])
@pytest.mark.parametrize("routed", ["dense", "routed", "device"])
@pytest.mark.parametrize("mode", [0, 2])
@pytest.mark.parametrize("splits", [1, 2])
def test_residual_graph_replay(pair, m, routed, mode, splits, monkeypatch):
    from tessera import sm86_regdirect as rd

    weight, decoded, planes = case(mode, 1, pair)
    ids = torch.zeros(m, 1, dtype=torch.int32, device="cuda" if routed == "device" else "cpu")
    routing = rd.routes(ids, 1, device="cuda", paired=True) if routed != "dense" else None
    gen = torch.Generator().manual_seed(86)
    hi, lo = (torch.randint(-2, 3, (64, decoded.shape[-1]), generator=gen)[:m].half() for _ in range(2))

    def pack(t):
        return with_zero_row(t.cuda().to(torch.float8_e4m3fn).view(torch.uint8))

    x, x_lo = pack(hi), pack(lo)
    ls = torch.arange(1, m + 1).float() / 64
    scale_lo = ls.cuda()
    rw = ((torch.arange(m) % 5 + 1) / 8).float()
    args = dict(a_mode="e4m3", a_scale=torch.ones(m, device="cuda"), routing=routing,
                splits=splits, limit=3.5, route_weight=rw.cuda() if mode == 2 else None)
    buffers = [(t.data_ptr(), t.untyped_storage().nbytes()) for t in weight._planes]
    t1 = rd.forward(weight, x, **args)
    graph = torch.cuda.CUDAGraph()
    counters = []
    launch = rd._launch

    def capture_launch(weight, tensors, *args):
        scratch = dict(zip(rd._POINTERS, (*weight._planes, *tensors)))["arrivals"]
        if scratch is not None:
            counters.append(scratch)
        return launch(weight, tensors, *args)

    monkeypatch.setattr(rd, "_launch", capture_launch)
    with torch.cuda.graph(graph):
        result = rd.forward(weight, x, x_lo=x_lo, a_scale_lo=scale_lo, **args)
    for codes, scales in [(1, 1), (0, 1), (1, 0), (-1, 1)]:
        x_lo.copy_(pack(codes * lo))
        scale_lo.copy_(ls * scales)
        graph.replay()
        if splits > 1:
            assert len(counters) == 1 and torch.count_nonzero(counters[0]).item() == 0
        if codes * scales:
            changed = (result != t1).any(1).sum().item()
            assert changed == m, f"residual changed {changed}/{m} active rows"
        else:
            assert torch.equal(result, t1)
        combined = hi.double() + lo.double() * (codes * scales * ls[:, None])
        dots = combined @ decoded[0].view(torch.float8_e4m3fn).double().transpose(1, 2)
        values = dots.float() * planes["wscale"][0, :, None, :]
        if mode == 0:
            gate, up = values.bfloat16().float()
            gate = gate.clamp(max=3.5)
            expected = (gate / (1 + (-gate).exp())) * up.clamp(-3.5, 3.5)
        else:
            expected = values[0] * rw[:, None]
        assert torch.equal(result.cpu(), expected.bfloat16())
    assert [(t.data_ptr(), t.untyped_storage().nbytes()) for t in weight._planes] == buffers
    assert rd.resident_bytes(weight) == sum(size for _, size in buffers)


@pytest.mark.parametrize("ids_device", ["cpu", "cuda"])
@pytest.mark.parametrize("mode", [0, 2])
@pytest.mark.parametrize("splits", [1, 2])
def test_residual_in_short_tail_of_same_expert(mode, splits, ids_device):
    from tessera import sm86_regdirect as rd

    weight, decoded, _ = case(mode, 2)
    ids = torch.tensor([[0], [1], *([[0]] * 10)], device=ids_device)
    routing = rd.routes(ids, 2, device="cuda")
    gen = torch.Generator().manual_seed(456)
    hi, lo = (torch.randint(-2, 3, (len(ids), decoded.size(-1)), generator=gen).half().cuda() for _ in range(2))
    packed = with_zero_row(hi.to(torch.float8_e4m3fn).view(torch.uint8))
    scale = torch.ones(len(ids), device="cuda")
    args = dict(routing=routing, splits=splits)
    reference = rd.forward(weight, with_zero_row(hi + lo), a_mode="fp16", **args)
    low = with_zero_row(lo.to(torch.float8_e4m3fn).view(torch.uint8))
    both = dict(a_mode="e4m3", a_scale=scale, x_lo=low, a_scale_lo=scale, **args)
    assert torch.equal(rd.forward(weight, packed, **both), reference)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = rd.forward(weight, packed, **both)
    for factor in (0, -1, 1):
        low.copy_(with_zero_row((factor * lo).to(torch.float8_e4m3fn).view(torch.uint8)))
        graph.replay()
        expected = rd.forward(weight, with_zero_row(hi + factor * lo), a_mode="fp16", **args)
        assert torch.equal(result, expected)


def all_code_down(nan_codes, pair=(4, 3)):
    from tessera import sm86_regdirect as rd

    rows, k = 131, 128
    codes = torch.arange(256, dtype=torch.uint8)
    if not nan_codes:
        codes[[127, 255]] -= 1
    table = codes.repeat(64).reshape(1, -1)
    rates = tuple(r for r in pair * 2 for _ in range(32))
    gen = torch.Generator().manual_seed(814)
    body = torch.randint(1 << max(pair), (1, rows, k), generator=gen) % (1 << torch.tensor(rates))
    start = torch.randint(16384, (1, k), generator=gen)
    wire = repack_codes(body, rates, projection_group="down", start_state=start)
    raw = decode_fragment(wire, table).reshape(rows, k)
    assert torch.equal(raw.unique(), codes.unique())
    decoded = raw.view(torch.float8_e4m3fn)
    scale = torch.rand(1, rows, generator=gen)
    planes = fragment_stack(2, [(body, rates, start, table, scale)])
    weight = rd.prepare(**planes, device="cuda")
    return weight, decoded, scale


@pytest.mark.parametrize("nan_codes", [False, True])
@pytest.mark.parametrize("routed", [None, "cpu", "cuda"])
@pytest.mark.parametrize("pair", [(2, 5), (3, 4)])
def test_all_e4m3_weights_through_mma(nan_codes, routed, pair):
    from tessera import sm86_regdirect as rd

    weight, decoded, scale = all_code_down(nan_codes, pair)
    k = decoded.size(-1)
    routing = rd.routes(torch.zeros(k, 1, dtype=torch.int32, device=routed), 1, device="cuda") if routed else None
    x = torch.eye(k, dtype=torch.float16)
    result = rd.forward(weight, with_zero_row(x.cuda()), a_mode="fp16", routing=routing)
    expected = ((x.double() @ decoded.double().T).float() * scale).bfloat16()
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("all_codes", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("pair", [(3, 4), (2, 5)])
def test_full_down_tails(monkeypatch, all_codes, weighted, pair):
    from tessera import sm86_regdirect as rd

    if all_codes:
        weight, decoded, scale = all_code_down(True, pair)
    else:
        weight, ref, planes = case(2, 1, pair)
        decoded, scale = ref[0, 0].view(torch.float8_e4m3fn), planes["wscale"][0, 0]
    x = torch.eye(decoded.size(-1), dtype=torch.float16)[:100]
    rw = (torch.arange(100) % 7 + 1).float() / 8 if weighted else None
    args = dict(a_mode="fp16", splits=1, route_weight=rw.cuda() if weighted else None)
    padded = with_zero_row(x.cuda())
    standard = rd.forward(weight, padded, **args)
    monkeypatch.setattr(rd, "geometry", lambda **kwargs: (8, 1))
    full = rd.forward(weight, padded, **args).cpu()
    expected = (x.double() @ decoded.double().T).float() * scale
    if weighted:
        expected *= rw[:, None]
    for reference in (standard.cpu(), expected.bfloat16()):
        torch.testing.assert_close(full, reference, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("count", [0, 1, 513])
def test_dense_activation_widening_bits(count):
    from tessera import sm86_regdirect as rd

    codes = torch.arange(256, dtype=torch.uint8).repeat(9).roll(3).reshape(18, 128)
    expected = codes.view(torch.float8_e4m3fn).half().view(torch.int16).int() & 65535
    expected[codes == 127], expected[codes == 255] = 0x7e00, 0xfe00
    arrivals = torch.full((count,), -1, device="cuda", dtype=torch.int32)
    bits = rd._widen_rows(codes.cuda(), arrivals).cpu().view(torch.int16).int() & 65535
    assert torch.equal(bits, expected)
    assert not arrivals.count_nonzero().item()


@pytest.mark.parametrize("two_term", [False, True])
def test_gate_nan(two_term):
    from tessera import sm86_regdirect as rd

    _, ref, planes = case(0, 1)
    scales = planes["wscale"].clone()
    scales[0, 0, 0] = scales[0, 1, 1] = float("nan")
    weight = rd.prepare(**dict(planes, wscale=scales), device="cuda")
    x = torch.ones(1, ref.size(-1), dtype=torch.float16)
    gate, up = (ref[0].view(torch.float8_e4m3fn).double() @ x[0].double() * scales[0]).bfloat16().float()
    g = gate.clamp(max=3.5)
    expected = (g / (1 + (-g).exp()) * up.clamp(-3.5, 3.5)).bfloat16()
    x = with_zero_row(x.cuda())
    args = dict(a_mode="fp16")
    if two_term:
        x = x.to(torch.float8_e4m3fn)
        scale = torch.ones(1, device="cuda")
        args = dict(a_mode="e4m3", a_scale=scale, x_lo=x, a_scale_lo=0 * scale)
    out = rd.forward(weight, x, limit=3.5, **args)
    torch.testing.assert_close(out[0].cpu(), expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("field", ["x", "a_scale", "route_weight", "x_lo", "x_lo_fp8", "a_scale_lo", "wscale"])
def test_negative_input_views(field):
    from tessera import sm86_regdirect as rd

    weight, ref, planes = case(2, 1)
    x = with_zero_row(torch.eye(1, ref.size(-1), dtype=torch.float16, device="cuda"))
    scale = torch.ones(1, device="cuda")
    args = dict(a_mode="fp16", route_weight=scale)
    expected = -(ref[0, 0, :, 0].view(torch.float8_e4m3fn).float() * planes["wscale"][0, 0])
    if field == "wscale":
        weight = rd.prepare(**dict(planes, wscale=planes["wscale"].cuda()._neg_view()), device="cuda")
        assert not weight._planes[-1].is_neg()
    elif field in ("x_lo", "x_lo_fp8", "a_scale_lo"):
        codes = x.to(torch.float8_e4m3fn).view(torch.uint8)
        x = torch.zeros_like(codes)
        args.update(a_mode="e4m3", a_scale=scale, x_lo=codes, a_scale_lo=scale)
        if field == "x_lo_fp8":
            field = "x_lo"
            x = x.view(torch.float8_e4m3fn)
            args[field] = codes.view(torch.float8_e4m3fn)._neg_view()
        elif field == "x_lo":
            # The logical uint8 view holds the E4M3 bytes for the negative identity.
            args[field] = (codes ^ 128).neg()._neg_view()
        else:
            args[field] = scale._neg_view()
        assert args[field].is_neg()
    elif field == "x":
        x = x._neg_view()
    elif field == "a_scale":
        x = x.to(torch.float8_e4m3fn)
        args.update(a_mode="e4m3", a_scale=scale._neg_view())
    else:
        args["route_weight"] = scale._neg_view()
    actual = rd.forward(weight, x, **args)[0].cpu()
    different = (actual != expected.bfloat16()).count_nonzero().item()
    assert different == 0


@pytest.mark.parametrize("splits", [1, 2])
def test_residual_zero_scale_bits(splits):
    from tessera import sm86_regdirect as rd

    weight, raw, planes = case(2, 1)
    w = raw[0, 0].view(torch.float8_e4m3fn).float()
    # Z, S, then two negative high dots times +0. Both zero-product cases must keep -0.
    hi = torch.zeros(4, w.size(1), dtype=torch.uint8)
    lo = torch.zeros_like(hi)
    hi[0, 1::2] = 0x80
    hi[1, :2] = torch.tensor([0x7e, 0xfe])
    lo[1, 1] = 0x80
    hi[2:, 0] = 0xb8
    lo[2, 0] = 0x38
    sh = torch.tensor([0, 146, 0, 0], dtype=torch.int32).view(torch.float32)
    sl = torch.tensor([0., 0., 0., 1.])
    result = rd.forward(weight, with_zero_row(hi.cuda()), a_mode="e4m3", a_scale=sh.cuda(),
                        x_lo=with_zero_row(lo.cuda()), a_scale_lo=sl.cuda(), splits=splits)
    expected = (hi.view(torch.float8_e4m3fn).float() @ w.T) * sh[:, None] * planes["wscale"][0, 0]
    assert expected[2:].signbit().any()
    assert torch.equal(result.cpu().view(torch.int16), expected.bfloat16().view(torch.int16))


@pytest.mark.parametrize("splits", [1, 2])
def test_residual_fma_and_nonfinite_products(splits):
    from tessera import sm86_regdirect as rd

    _, raw, planes = case(2, 1)
    weight = rd.prepare(**dict(planes, table=torch.full_like(planes["table"], 0x38),
                               wscale=torch.ones_like(planes["wscale"])), device="cuda")
    hi = torch.zeros(5, raw.size(-1), dtype=torch.float16, device="cuda")
    lo = torch.zeros_like(hi)
    hi[:, 0] = -1
    lo[:, 0] = 3
    lo[1, 0], lo[2, 0] = float("nan"), 0
    sh = torch.full((5,), 3 + 2**-21, device="cuda")
    sl = torch.full((5,), 1 + 2**-23, device="cuda")
    sl[1], sl[2] = 0, float("inf")
    result = rd.forward(weight, with_zero_row(hi.to(torch.float8_e4m3fn)), a_mode="e4m3", a_scale=sh,
                        x_lo=with_zero_row(lo.to(torch.float8_e4m3fn)), a_scale_lo=sl, splits=splits)
    # A separately rounded low product cancels the high term. FMA retains -2^-23.
    assert (result[[0, 3, 4]] == -(2**-23)).all()
    assert result[1:3].isnan().all()
