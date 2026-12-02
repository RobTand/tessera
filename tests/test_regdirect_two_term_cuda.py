"""Compare both MMA column groups with independently decoded FP64 products."""
import os
import sys

import pytest
import torch

from tessera import regdirect_routed as rr

if not torch.cuda.is_available():
    pytest.skip("CUDA device required for the register-direct kernel", allow_module_level=True)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "regdirect_stage1"))
from fragment_synth import make_stack, reference_decode


@pytest.fixture(scope="module", params=[(0, False), (2, False), (2, True)])
def operands(request):
    mode, weighted = request.param
    planes = make_stack(mode, 3, 128, 4, [(3, 4, 2)] * 3, 1143, "cuda")
    # Integer dots and dyadic scales keep the FP32 preactivations exact.
    planes["table"] = (planes["table"].int() % 9 - 4).to(torch.float8_e4m3fn).view(torch.uint8)
    planes["wscale"] = (planes["wscale"] * 1024).ceil() / 256
    weights = [reference_decode(planes, e).view(torch.float8_e4m3fn).double() for e in range(3)]
    return rr.FragmentStack(**planes), weights, weighted


@pytest.mark.parametrize("route_tiles,parts", [(1, 1), (1, 3), (8, 1), (16, 1)])
@pytest.mark.parametrize("m", [1, 2, 4, 5, 8, 16])
def test_idle_columns(operands, route_tiles, parts, m):
    stack, weights, weighted = operands
    mode, n = stack.mode, stack.rows
    gen = torch.Generator(device="cuda").manual_seed(48 + m)
    ids = torch.stack([(torch.arange(m) % 3 == 0).long() + 1, torch.zeros(m, dtype=torch.long)], dim=1).flatten().cuda()
    order = ids.argsort(stable=True).int()
    counts = ids.bincount(minlength=3)
    sb = 8 * route_tiles
    def prefix(count):
        return torch.cat([count.new_zeros(1), count]).cumsum(0, dtype=torch.int32)
    offsets, items = prefix(counts), prefix((counts + sb - 1) // sb)
    tiles = 2 if mode == 0 and route_tiles == 16 else 1
    geom = rr.Geometry(route_tiles, sb, parts, tiles, 8)
    part, arrive = rr.scratch(geom, 3, len(ids), "cuda")
    rows = m if mode == 0 else len(ids)
    xh, xl = (torch.randint(-4, 5, (rows, stack.k), device="cuda", generator=gen).to(torch.float8_e4m3fn)
              for _ in range(2))
    sh, sl = ((torch.arange(rows, device="cuda") % 7 + 1).float() / d for d in (4, 32))
    rw = (torch.arange(len(ids), device="cuda") % 3 + 1).float() / 4
    out = torch.empty(len(ids), n, dtype=torch.bfloat16, device="cuda")
    xz = rr.with_zero_row(xh)
    def launch(**kw):
        out.fill_(float("nan"))
        stack.launch(geom, xz, sh, offsets, order, rw, items, 0, 3, out, part, arrive, top_k=2,
                     a_row_mode=int(mode == 2), mul_weight=weighted, limit=1.5, **kw)
        return out.clone()
    baseline = launch()
    zero = launch(x_lo=rr.with_zero_row(torch.zeros_like(xl)), a_scale_lo=torch.zeros_like(sl))
    assert torch.equal(zero.view(torch.int16), baseline.view(torch.int16))
    got = launch(x_lo=rr.with_zero_row(xl), a_scale_lo=sl)
    off = offsets.tolist()
    for e in range(3):
        for start in range(off[e], off[e + 1], sb):
            pos = torch.arange(start, min(start + sb, off[e + 1]), device="cuda")
            flat = order[pos].long()
            arow = flat // 2 if mode == 0 else pos
            yrow = pos if mode == 0 else flat
            active = route_tiles == 1 and len(pos) <= 4
            if not active:
                assert torch.equal(got[yrow].view(torch.int16), baseline[yrow].view(torch.int16))
            x = xh.double()[arow] * sh[arow, None]
            if active:
                x += xl.double()[arow] * sl[arow, None]
            z = (x @ weights[e].transpose(1, 2)) * stack.wscale[e, :, None, :]
            if mode == 2:
                want = z[0] * rw[pos, None] if weighted else z[0]
                assert torch.equal(got[yrow], want.bfloat16())
            else:
                gate, up = z.bfloat16().double()
                gate = gate.clamp(max=1.5)
                want = gate.sigmoid() * gate * up.clamp(-1.5, 1.5)
                # expf, add, divide and multiply precede the final BF16 rounding.
                error = 6 * torch.finfo(torch.float32).eps * want.abs()
                assert (got[yrow] >= (want - error).float().bfloat16()).all()
                assert (got[yrow] <= (want + error).float().bfloat16()).all()


def test_residual_pair_checked_before_launch(operands):
    stack, _, _ = operands
    x = torch.zeros(2, stack.k, device="cuda", dtype=torch.float8_e4m3fn)
    s = torch.ones(1, device="cuda")
    idx = torch.zeros(4, device="cuda", dtype=torch.int32)
    geom = rr.Geometry(1, 8, 1, 1, 1)
    out = torch.empty(1, stack.rows, device="cuda", dtype=torch.bfloat16)
    for xl, sl in [(x, None), (None, s), (x[:1], s), (x.float(), s), (x, s.double()),
                   (x, s[None]), (x.cpu(), s), (x.T.contiguous().T, s)]:
        with pytest.raises((ValueError, RuntimeError), match="x_lo|a_scale_lo"):
            stack.launch(geom, x, s, idx, idx[:1], None, idx, 0, 0, out, s, idx,
                         top_k=1, a_row_mode=0, mul_weight=False, limit=1., x_lo=xl, a_scale_lo=sl)


def test_class_dispatch_consumes_both_terms(operands):
    from tessera import routed_fused as rf
    from tessera.routed_class_dispatch import dispatch_class_projection
    from tessera.two_term_fp8 import quantize_e4m3_two_term

    stack, _, weighted = operands
    device, mode = stack.wire.device, stack.mode
    kernel = rr.RegDirectClassKernel(3, 2, device, two_term_act=True)
    gen = torch.Generator(device=device).manual_seed(28)
    ids = torch.tensor([[2, 1], [0, 2]], dtype=torch.int32, device=device)
    rw = torch.rand(ids.shape, generator=gen, device=device)
    rows = ids.shape[0] if mode == 0 else ids.numel()
    x = torch.randn(rows, stack.k, device=device, generator=gen).bfloat16()
    planes = stack.planes()
    params = {"regdirect": {mode: planes}}
    geom = kernel.geometry(mode, len(ids), planes)
    routing = rf._routing_tables(ids, rw, 3, device, (geom.superblock,))
    options = dict(a_row_mode=int(mode == 2), mul_weight=weighted, limit=1.5)
    out = torch.empty(routing.routes, stack.rows, dtype=torch.bfloat16, device=device)
    resources = rf._make_dispatch_resources(device, kernel)
    dispatch_class_projection(mode, *kernel.prepare_input(x, None, rows, "e4m3", device), routing,
                              parameters=params, starts=[0, 1], ends=[1, 3], issue_order=[1, 0],
                              counters=None, resources=resources, out=out, **options)
    hi, sh, lo, sl = quantize_e4m3_two_term(x)
    want = torch.empty_like(out)
    def direct(**kw):
        stack.launch(geom, rr.with_zero_row(hi), sh, routing.offsets, routing.flat_sorted, routing.rw_sorted,
                     routing.superblocks(geom.superblock), 0, 3, want, *rr.scratch(geom, 3, routing.routes, device),
                     top_k=2, **options, **kw)
    direct()
    assert not torch.equal(out, want)
    direct(x_lo=rr.with_zero_row(lo), a_scale_lo=sl)
    assert torch.equal(out, want)


@pytest.mark.parametrize("mode", [0, 2])
@pytest.mark.parametrize("route_tiles,parts,two_term", [
    (1, 1, False),
    (1, 3, True),
    (8, 1, False),
    (16, 1, False),
])
def test_r2_through_r5_dump_and_gemm_parity(mode, route_tiles, parts, two_term):
    from tessera import fragment_wire

    device = torch.device("cuda")
    # 6 experts covering pure R2/R5 and mixed (2,3), (3,4), (4,5), (2,5), across 2 row tiles (256 rows)
    # and 4 unit k-steps with non-zero start_state so history, intra-tile warp boundary, and inter-tile
    # boundary are all exercised.
    pairs = [(2, 2), (5, 5), (2, 3), (3, 4), (4, 5), (2, 5)]
    experts_n, rows, ks = len(pairs), 256, 4
    ng = rr.GROUPS[mode]
    projs = rr.TABLES[mode]
    cols = ks * ng * rr.KSTEP
    group_name = "gate_up" if mode == 0 else "down"
    gen = torch.Generator().manual_seed(700 + mode * 17 + route_tiles * 3 + parts)
    expert_inputs = []
    expected_bytes = []
    for e, (ra, rb) in enumerate(pairs):
        half = cols // 2
        rates = (ra,) * half + (rb,) * (cols - half)
        codes = torch.stack([
            torch.stack([torch.randint(0, 1 << r, (rows,), generator=gen, dtype=torch.int64) for r in rates], dim=1)
            for _ in range(projs)
        ])
        start = torch.randint(0, 1 << 14, (projs, cols), generator=gen, dtype=torch.int64)
        # Ensure bit 0..13 sensitivity on the first 14 columns.
        start[:, :14] = (1 << torch.arange(14))
        tab_vals = (torch.randint(0, 9, (projs, 1 << 14), generator=gen) - 4).to(torch.float8_e4m3fn).view(torch.uint8)
        scale = (torch.randint(1, 9, (projs, rows), generator=gen).float()) / 256.0
        fw = fragment_wire.repack_codes(codes, rates, projection_group=group_name, start_state=start)
        dec = fragment_wire.decode_fragment(fw, tab_vals).reshape(projs, rows, cols)
        expected_bytes.append(dec.to(device))
        expert_inputs.append((codes.to(device), rates, start.to(device), tab_vals.to(device), scale.to(device)))

    planes = rr.fragment_stack(mode, expert_inputs)
    stack = rr.FragmentStack(**planes)
    # Verify fragment_synth.reference_decode matches fragment_wire.decode_fragment for every expert.
    for e in range(experts_n):
        assert torch.equal(reference_decode(planes, e), expected_bytes[e])

    m = 3 if route_tiles == 1 else 6
    gen_cu = torch.Generator(device=device).manual_seed(900 + mode * 31 + route_tiles)
    # Every expert gets at least one route so DUMP writes all 6 experts.
    base_ids = torch.arange(experts_n, device=device, dtype=torch.long)
    extra = torch.randint(0, experts_n, (m * 2 - experts_n,), device=device, generator=gen_cu) if m * 2 > experts_n else base_ids[:0]
    ids = torch.cat([base_ids, extra])
    order = ids.argsort(stable=True).int()
    counts = ids.bincount(minlength=experts_n)
    sb = 8 * route_tiles
    def prefix(count):
        return torch.cat([count.new_zeros(1), count]).cumsum(0, dtype=torch.int32)
    offsets, items = prefix(counts), prefix((counts + sb - 1) // sb)
    task_rows = 64 if (mode == 0 and route_tiles == 16) else rr.TILE
    geom = rr.Geometry(route_tiles, sb, parts, rows // task_rows, 8)
    part, arrive = rr.scratch(geom, experts_n, len(ids), device)
    arows = m if mode == 0 else len(ids)
    xh = torch.randint(-4, 5, (arows, cols), device=device, generator=gen_cu).to(torch.float8_e4m3fn)
    xl = torch.randint(-4, 5, (arows, cols), device=device, generator=gen_cu).to(torch.float8_e4m3fn)
    sh = (torch.arange(arows, device=device) % 5 + 1).float() / 4.0
    sl = (torch.arange(arows, device=device) % 3 + 1).float() / 32.0
    rw = (torch.arange(len(ids), device=device) % 3 + 1).float() / 4.0
    out = torch.full((len(ids), rows), float("nan"), dtype=torch.bfloat16, device=device)
    dump = torch.full((experts_n, projs, rows, cols), 0xFF, dtype=torch.uint8, device=device)
    kw = dict(x_lo=rr.with_zero_row(xl), a_scale_lo=sl) if two_term else {}
    stack.launch(geom, rr.with_zero_row(xh), sh, offsets, order, rw, items, 0, experts_n, out, part, arrive,
                 top_k=2, a_row_mode=int(mode == 2), mul_weight=(mode == 2), limit=1.5, dump=dump, **kw)
    torch.cuda.synchronize()
    for e in range(experts_n):
        assert torch.equal(dump[e], expected_bytes[e]), f"DUMP mismatch for expert {e} profile {pairs[e]}"
    off = offsets.tolist()
    weights = [b.view(torch.float8_e4m3fn).double() for b in expected_bytes]
    for e in range(experts_n):
        for start_pos in range(off[e], off[e + 1], sb):
            pos = torch.arange(start_pos, min(start_pos + sb, off[e + 1]), device=device)
            flat = order[pos].long()
            arow = flat // 2 if mode == 0 else pos
            yrow = pos if mode == 0 else flat
            active = two_term and route_tiles == 1 and len(pos) <= 4
            x = xh.double()[arow] * sh[arow, None]
            if active:
                x += xl.double()[arow] * sl[arow, None]
            z = (x @ weights[e].transpose(1, 2)) * stack.wscale[e, :, None, :]
            if mode == 2:
                want = z[0] * rw[pos, None]
                assert torch.equal(out[yrow], want.bfloat16()), f"down mismatch for expert {e} profile {pairs[e]}"
            else:
                gate, up = z.bfloat16().double()
                gate = gate.clamp(max=1.5)
                want = gate.sigmoid() * gate * up.clamp(-1.5, 1.5)
                err = 6 * torch.finfo(torch.float32).eps * want.abs()
                assert (out[yrow] >= (want - err).float().bfloat16()).all()
                assert (out[yrow] <= (want + err).float().bfloat16()).all()


def test_prepare_input_routes_cuda_bf16_through_fused_packed_quantizer(monkeypatch):
    from tessera import two_term_fp8, two_term_fp8_cuda

    device = torch.device("cuda")
    kernel = rr.RegDirectClassKernel(3, 2, device, two_term_act=True)
    orig_eager = two_term_fp8.quantize_e4m3_two_term
    orig_packed = two_term_fp8_cuda.quantize_e4m3_two_term_packed
    packed_calls = []

    def spy_packed(x, *, pad_zero_row=False):
        packed_calls.append((tuple(x.shape), x.is_contiguous(), pad_zero_row))
        return orig_packed(x, pad_zero_row=pad_zero_row)

    def forbid_eager(x):
        raise AssertionError("eager quantize_e4m3_two_term must not be called for non-empty NVIDIA CUDA BF16 input")

    monkeypatch.setattr(two_term_fp8_cuda, "quantize_e4m3_two_term_packed", spy_packed)
    monkeypatch.setattr(two_term_fp8, "quantize_e4m3_two_term", forbid_eager)

    gen = torch.Generator(device=device).manual_seed(20261202)
    x_contig = torch.randn(5, 256, device=device, generator=gen).bfloat16()
    x_noncontig = torch.randn(256, 5, device=device, generator=gen).T.bfloat16()
    assert not x_noncontig.is_contiguous()
    for x in (x_contig, x_noncontig):
        codes, scales = kernel.prepare_input(x, None, x.shape[0], "e4m3", device)
        hi, sh, lo, sl = orig_eager(x)
        want_codes = hi.new_zeros((2, x.shape[0] + 1, x.shape[1]))
        want_codes[0, :-1].copy_(hi)
        want_codes[1, :-1].copy_(lo)
        want_scales = torch.stack((sh, sl))
        assert torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
        assert torch.equal(scales.view(torch.int32), want_scales.view(torch.int32))
    assert packed_calls == [((5, 256), True, True), ((5, 256), True, True)]

    # Zero-row CUDA BF16 and CPU BF16 inputs fall back cleanly to eager without calling the CUDA packed kernel.
    monkeypatch.setattr(two_term_fp8, "quantize_e4m3_two_term", orig_eager)
    packed_calls.clear()
    z_codes, z_scales = kernel.prepare_input(torch.empty(0, 128, dtype=torch.bfloat16, device=device), None, 0, "e4m3", device)
    assert z_codes.shape == (2, 1, 128) and z_codes.view(torch.uint8).count_nonzero() == 0
    assert z_scales.shape == (2, 0)
    c_codes, c_scales = kernel.prepare_input(x_contig.cpu(), None, 5, "e4m3", torch.device("cpu"))
    assert c_codes.shape == (2, 6, 256) and c_scales.shape == (2, 5)
    assert packed_calls == []


def test_prepare_input_two_term_cuda_graph_capture_and_replay(operands, monkeypatch):
    from tessera import routed_fused as rf
    from tessera import two_term_fp8
    from tessera.routed_class_dispatch import dispatch_class_projection

    stack, _, weighted = operands
    device, mode = stack.wire.device, stack.mode
    kernel = rr.RegDirectClassKernel(3, 2, device, two_term_act=True)
    orig_eager = two_term_fp8.quantize_e4m3_two_term

    def forbid_eager(t):
        raise AssertionError("eager quantize_e4m3_two_term must not run during CUDA graph capture")

    monkeypatch.setattr(two_term_fp8, "quantize_e4m3_two_term", forbid_eager)
    gen = torch.Generator(device=device).manual_seed(42)
    ids = torch.tensor([[2, 1], [0, 2]], dtype=torch.int32, device=device)
    rw = torch.rand(ids.shape, generator=gen, device=device)
    rows = ids.shape[0] if mode == 0 else ids.numel()
    x = torch.randn(rows, stack.k, device=device, generator=gen).bfloat16()
    planes = stack.planes()
    params = {"regdirect": {mode: planes}}
    geom = kernel.geometry(mode, len(ids), planes)
    routing = rf._routing_tables(ids, rw, 3, device, (geom.superblock,))
    options = dict(a_row_mode=int(mode == 2), mul_weight=weighted, limit=1.5)
    out = torch.empty(routing.routes, stack.rows, dtype=torch.bfloat16, device=device)
    resources = rf._make_dispatch_resources(device, kernel)

    def step():
        xz, sc = kernel.prepare_input(x, None, rows, "e4m3", device)
        dispatch_class_projection(mode, xz, sc, routing, parameters=params, starts=[0, 1], ends=[1, 3],
                                  issue_order=[1, 0], counters=None, resources=resources, out=out, **options)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        step()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()

    x.copy_(torch.randn(rows, stack.k, device=device, generator=gen).bfloat16())
    graph.replay()
    torch.cuda.synchronize()
    hi, sh, lo, sl = orig_eager(x)
    want = torch.empty_like(out)
    stack.launch(geom, rr.with_zero_row(hi), sh, routing.offsets, routing.flat_sorted, routing.rw_sorted,
                 routing.superblocks(geom.superblock), 0, 3, want, *rr.scratch(geom, 3, routing.routes, device),
                 top_k=2, x_lo=rr.with_zero_row(lo), a_scale_lo=sl, **options)
    torch.cuda.synchronize()
    assert torch.equal(out, want)
