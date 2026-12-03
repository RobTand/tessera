"""Compare both MMA column groups with independently decoded FP64 products."""
import os
import sys

import pytest
import torch

from tessera import regdirect_routed as rr
from tessera.regdirect_binding import RegDirectClassKernel

if not torch.cuda.is_available():
    pytest.skip("CUDA device required for the register-direct kernel", allow_module_level=True)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "regdirect_stage1"))
from fragment_synth import make_stack, reference_decode


LAUNCH_SHAPES = [(1, 1), (1, 3), (8, 1), (16, 1)]


@pytest.fixture(scope="module", params=[(0, False), (2, False), (2, True)])
def operands(request):
    mode, weighted = request.param
    planes = make_stack(mode, 3, 128, 4, [(3, 4, 2)] * 3, 1143, "cuda")
    # Integer dots and dyadic scales keep the FP32 preactivations exact.
    planes["table"] = (planes["table"].int() % 9 - 4).to(torch.float8_e4m3fn).view(torch.uint8)
    planes["wscale"] = (planes["wscale"] * 1024).ceil() / 256
    weights = [reference_decode(planes, e).view(torch.float8_e4m3fn).double() for e in range(3)]
    return rr.FragmentStack(**planes), weights, weighted


@pytest.mark.parametrize("route_tiles,parts", LAUNCH_SHAPES)
@pytest.mark.parametrize("m", [1, 4, 5, 8, 9, 16, 17, 32, 33, 64, 128])
@pytest.mark.parametrize("dense", [True, False], ids=["dense", "routed"])
def test_all_routes(operands, route_tiles, parts, m, dense):
    from tessera.routed_fused import _routing_tables

    stack, weights, weighted = operands
    if dense:
        stack = rr.FragmentStack(stack.mode, stack.wire, stack.expert_word0[:1], stack.hist, stack.expert_hist0[:1],
                                 stack.rate[:1], stack.kperm[:1], stack.table[:1], stack.wscale[:1], stack.ks)
    mode, n, device = stack.mode, stack.rows, stack.wire.device
    # A dense projection uses expert zero. A routed token also visits expert one or two.
    top_k = 1 if dense else 2
    ids = torch.zeros((m, top_k), device=device, dtype=torch.int32)
    if not dense:
        ids[:, 0] = 1 + (torch.arange(m, device=device) % 3 == 0).int()
    experts = 1 if dense else 3
    rw = (torch.arange(ids.numel(), device=device).reshape_as(ids) % 3 + 1).float() / 4
    rows = m if mode == 0 else ids.numel()
    gen = torch.Generator(device=device).manual_seed(48)
    # Each prefix of this population sees the same high and low input bytes.
    xh, xl = (rr.with_zero_row(torch.randint(-4, 5, (256, stack.k), device=device, generator=gen)[:rows]
                               .to(torch.float8_e4m3fn)) for _ in range(2))
    sh, sl = ((torch.arange(rows, device=device) % 7 + 1).float() / d for d in (4, 32))
    out = torch.empty(ids.numel(), n, dtype=torch.bfloat16, device=device)

    def setup(paired):
        kernel = RegDirectClassKernel(experts, top_k, device, two_term_act=paired)
        width = kernel.geometry(mode, 1, stack.planes()).superblock * route_tiles
        geom = rr.Geometry(route_tiles, width, parts, 2 if mode == 0 and route_tiles == 16 else 1, 8, rr.TABLES[mode])
        routing = _routing_tables(ids, rw, experts, device, (width,))
        work = rr.scratch(geom, experts, ids.numel(), device)

        def launch(**kw):
            out.fill_(float("nan"))
            stack.launch(geom, xh, sh, routing.offsets, routing.flat_sorted, routing.rw_sorted,
                         routing.superblocks(width), 0, experts, out, *work, top_k=top_k,
                         a_row_mode=int(mode == 2), mul_weight=weighted, limit=1.5, **kw)
        return routing, launch

    _, single = setup(False)
    single()
    baseline = out.clone()
    routing, paired = setup(True)
    paired(x_lo=xl, a_scale_lo=sl)
    got = out.clone()
    assert (got.view(torch.int16) != baseline.view(torch.int16)).any(dim=1).all(), "low term missing on active rows"
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        paired(x_lo=xl, a_scale_lo=sl)
    graph.replay()
    assert torch.equal(out.view(torch.int16), got.view(torch.int16))
    for term in (xl, sl):
        original = term.clone()
        term.zero_()
        graph.replay()
        assert torch.equal(out.view(torch.int16), baseline.view(torch.int16))
        term.copy_(original)

    off = routing.offsets.tolist()
    for e in range(experts):
        pos = torch.arange(off[e], off[e + 1], device=device)
        flat = routing.flat_sorted[pos].long()
        arow = flat // top_k if mode == 0 else pos
        yrow = pos if mode == 0 else flat
        x = xh.double()[arow] * sh[arow, None] + xl.double()[arow] * sl[arow, None]
        z = (x @ weights[e].transpose(1, 2)) * stack.wscale[e, :, None, :]
        if mode == 2:
            want = z[0] * routing.rw_sorted[pos, None] if weighted else z[0]
            assert torch.equal(got[yrow], want.bfloat16())
        else:
            gate, up = z.bfloat16().double()
            gate = gate.clamp(max=1.5)
            want = gate.sigmoid() * gate * up.clamp(-1.5, 1.5)
            error = 6 * torch.finfo(torch.float32).eps * want.abs()
            assert (got[yrow] >= (want - error).float().bfloat16()).all()
            assert (got[yrow] <= (want + error).float().bfloat16()).all()


@pytest.mark.parametrize("rt", [8, 16])
@pytest.mark.parametrize("two_term", [False, True], ids=["T1", "T2"])
@pytest.mark.parametrize("native", [False, True], ids=["python", "native"])
def test_prefill_refuses_split_k(rt, two_term, native):
    stack = rr.FragmentStack(**make_stack(2, 1, rr.TILE, 4, [(3, 4, 2)], 13, "cuda"))
    geom = rr.Geometry(rt, (4 if two_term else 8) * rt, 2, 1, 1)
    x = torch.zeros(2, stack.k, dtype=torch.float8_e4m3fn, device="cuda")
    scale = torch.ones(1, device="cuda")
    offsets = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    out = torch.empty(1, stack.rows, dtype=torch.bfloat16, device="cuda")
    part, arrive = rr.scratch(geom, 1, 1, "cuda")
    with pytest.raises(RuntimeError if native else ValueError, match="prefill requires k_parts=1"):
        if native:
            rr._ext().forward(2, rt, False, *stack.planes()[:-1], x, scale, offsets, offsets[:1],
                              scale, offsets, 0, 1, out, part, arrive, stack.zeros, stack.zeros,
                              stack.ks, 1, 2, 0, False, 1., False, 1, *((x, scale) if two_term else ()))
        else:
            stack.launch(geom, x, scale, offsets, offsets[:1], None, offsets, 0, 1, out, part, arrive,
                         top_k=1, a_row_mode=0, mul_weight=False, limit=1.,
                         x_lo=x if two_term else None, a_scale_lo=scale if two_term else None)


@pytest.mark.parametrize("two_term", [False, True], ids=["T1", "T2"])
def test_decode_scratch_size(operands, two_term):
    stack, _, _ = operands
    geom = rr.geometry(stack.mode, 1, 1, stack.rows, 1, stack.ks, 64, two_term_act=two_term)
    part, arrive = rr.scratch(geom, 1, 1, "cuda")
    assert geom.k_parts > 1 and arrive.numel() == 1
    assert part.numel() == geom.k_parts * stack.wscale.shape[1] * stack.rows * 8


def test_residual_pair_checked_before_launch(operands):
    stack, _, _ = operands
    x = torch.zeros(2, stack.k, device="cuda", dtype=torch.float8_e4m3fn)
    s = torch.ones(1, device="cuda")
    idx = torch.zeros(4, device="cuda", dtype=torch.int32)
    geom = rr.Geometry(1, 4, 1, 1, 1)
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
    kernel = RegDirectClassKernel(3, 2, device, two_term_act=True)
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
    direct(x_lo=rr.with_zero_row(torch.zeros_like(lo)), a_scale_lo=sl)
    assert not torch.equal(out, want)
    direct(x_lo=rr.with_zero_row(lo), a_scale_lo=sl)
    assert torch.equal(out, want)


@pytest.mark.parametrize("mode", [0, 2])
@pytest.mark.parametrize("route_tiles,parts", LAUNCH_SHAPES)
@pytest.mark.parametrize("two_term", [False, True])
def test_r2_through_r5_dump_and_gemm_parity(mode, route_tiles, parts, two_term):
    from tessera import fragment_layout

    device = torch.device("cuda")
    # Test every single rate and four mixed profiles across two row tiles (256 rows)
    # and 4 unit k-steps with non-zero start_state so history, intra-tile warp boundary, and inter-tile
    # boundary are all exercised.
    pairs = [(2, 2), (3, 3), (4, 4), (5, 5), (2, 3), (3, 4), (4, 5), (2, 5)]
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
        fw = fragment_layout.repack_codes(codes, rates, projection_group=group_name, start_state=start)
        dec = fragment_layout.decode_fragment(fw, tab_vals).reshape(projs, rows, cols)
        expected_bytes.append(dec.to(device))
        expert_inputs.append((codes.to(device), rates, start.to(device), tab_vals.to(device), scale.to(device)))

    planes = rr.fragment_stack(mode, expert_inputs)
    stack = rr.FragmentStack(**planes)
    # Verify fragment_synth.reference_decode matches fragment_layout.decode_fragment for every expert.
    for e in range(experts_n):
        assert torch.equal(reference_decode(planes, e), expected_bytes[e])

    m = experts_n if route_tiles == 1 else 5 * experts_n
    gen_cu = torch.Generator(device=device).manual_seed(900 + mode * 31 + route_tiles)
    # Give each expert a route so DUMP writes every weight.
    base_ids = torch.arange(experts_n, device=device, dtype=torch.long)
    extra = torch.randint(0, experts_n, (m * 2 - experts_n,), device=device, generator=gen_cu) if m * 2 > experts_n else base_ids[:0]
    ids = torch.cat([base_ids, extra])
    order = ids.argsort(stable=True).int()
    counts = ids.bincount(minlength=experts_n)
    sb = RegDirectClassKernel(experts_n, 2, device, two_term_act=two_term).geometry(mode, 1, stack.planes()).superblock * route_tiles
    def prefix(count):
        return torch.cat([count.new_zeros(1), count]).cumsum(0, dtype=torch.int32)
    offsets, items = prefix(counts), prefix((counts + sb - 1) // sb)
    task_rows = 64 if (mode == 0 and route_tiles == 16) else rr.TILE
    geom = rr.Geometry(route_tiles, sb, parts, rows // task_rows, 8, projs)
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
            x = xh.double()[arow] * sh[arow, None]
            if two_term:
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


def test_prepare_input_dispatch_and_packed_bytes(monkeypatch):
    from unittest.mock import patch
    from tessera import two_term_fp8, two_term_fp8_cuda

    kernel = RegDirectClassKernel(1, 1, "cuda", two_term_act=True)
    gen = torch.Generator(device="cuda").manual_seed(2042)
    x = torch.randn(3, 32, dtype=torch.bfloat16, device="cuda", generator=gen)

    for t in (x, x.T, x._neg_view()):
        with (
            patch.object(two_term_fp8_cuda, "quantize_e4m3_two_term_packed",
                         wraps=two_term_fp8_cuda.quantize_e4m3_two_term_packed) as packed,
            patch.object(two_term_fp8, "quantize_e4m3_two_term",
                         wraps=two_term_fp8.quantize_e4m3_two_term) as eager,
        ):
            codes, scales = kernel.prepare_input(t, None, len(t), "e4m3", t.device)
            packed.assert_called_once()
            assert packed.call_args.kwargs == {"pad_zero_row": True}
            eager.assert_not_called()
        hi, sh, lo, sl = two_term_fp8.quantize_e4m3_two_term(t)
        expected = torch.stack((rr.with_zero_row(hi), rr.with_zero_row(lo)))
        assert (codes.dtype, scales.dtype) == (hi.dtype, sh.dtype)
        assert torch.equal(codes.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(scales.view(torch.int32), torch.stack((sh, sl)).view(torch.int32))

    for t in (x[:0], x.cpu()._neg_view()):
        with pytest.raises(rr.GrammarError, match="tessera_two_term_fp8_quant"):
            kernel.prepare_input(t, None, len(t), "e4m3", t.device)
    monkeypatch.setattr(torch.version, "hip", "test")
    with pytest.raises(rr.GrammarError, match="tessera_two_term_fp8_quant"):
        kernel.prepare_input(x, None, len(x), "e4m3", x.device)


@pytest.mark.parametrize("rt,parts", LAUNCH_SHAPES)
def test_frozen_epilogue(rt, parts):
    from tessera.two_term_fp8_cuda import quantize_e4m3_two_term_packed

    device = torch.device("cuda")
    m = 65
    stack = rr.FragmentStack(**make_stack(2, 1, 128, 5, [(2, 5, 2)], 7, device))
    stack.table.fill_(0x38)
    stack.wscale.fill_(1)
    x = torch.zeros(m, stack.k, device=device, dtype=torch.bfloat16)
    x[0, 1] = -0.
    x[1, :2] = torch.tensor([2**-133, -2**-133], device=device, dtype=x.dtype)
    codes, scales = quantize_e4m3_two_term_packed(x, pad_zero_row=True)
    assert scales.view(torch.int32)[:, :2].tolist() == [[0, 146], [0, 0]]
    assert codes.view(torch.uint8)[:, :2, :2].tolist() == [[[0, 128], [126, 254]], [[0, 0], [0, 128]]]
    hi, lo = codes.unbind()
    sh, sl = scales.unbind()
    hi.view(torch.uint8)[2:m, 0] = 0xb8  # -1
    lo.view(torch.uint8)[2:m, 0] = 0x44  # +3
    sh[4:], sl[4:] = 3 + 2**-21, 1 + 2**-23
    sl[3] = 1
    lo.view(torch.uint8)[3, 0] = 0
    lo.view(torch.uint8)[-2, 0] = 0x7f
    sl[-1] = 0
    width = RegDirectClassKernel(1, 1, device, two_term_act=True).geometry(2, 1, stack.planes()).superblock * rt
    geom = rr.Geometry(rt, width, parts, 1, 8, 1)
    offsets = torch.tensor([0, m], device=device, dtype=torch.int32)
    items = (offsets + width - 1) // width
    out = torch.empty(m, stack.rows, dtype=torch.bfloat16, device=device)
    stack.launch(geom, hi, sh, offsets, torch.arange(m, device=device, dtype=torch.int32), None,
                 items, 0, 1, out, *rr.scratch(geom, 1, m, device), top_k=1, a_row_mode=0,
                 mul_weight=False, limit=1., x_lo=lo, a_scale_lo=sl)
    bits = out.view(torch.int16)
    assert (bits[:2] == 0).all()
    assert (bits[2:4] == -32768).all()
    assert (out[4:-1] == -(2**-23)).all()
    assert out[-1].isnan().all()


def test_two_term_binding_requires_both_terms():
    kernel = RegDirectClassKernel(1, 1, "cuda", two_term_act=True)
    x = torch.zeros(1, 32, device="cuda", dtype=torch.float8_e4m3fn)
    with pytest.raises(rr.GrammarError, match="two.term"):
        kernel.prepare_input(x, torch.ones(1, device=x.device), 1, "e4m3", x.device)


def test_t2_prefill_partial_and_full_spill_match_fp64_oracle():
    """Verify T2 partial-spill RT8 and full-spill RT16 dispatch through RegDirectClassKernel,
    CUDA graph capture/replay, and independent FP64 reference_decode across all experts."""
    from tessera import routed_fused as rf
    from tessera.routed_class_dispatch import dispatch_class_projection

    device = torch.device("cuda", torch.cuda.current_device())
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    b8 = rr._ext().blocks_per_sm(0, 8, False, True)
    b16 = rr._ext().blocks_per_sm(0, 16, False, True)
    assert b8 == 1 and b16 == 1 and sms >= 12, (
        f"test requires prefill occupancy (1, 1) and sms >= 12, got ({b8}, {b16}) on {sms} SMs"
    )
    # With b8 == b16 == 1 and E = sms - 4 (sms >= 12), M = 8*E + 1 spills 4 experts so
    # RT8 runs 1 round (sms tasks) while split RT16 needs 2 rounds (2*E tasks) -> RT8;
    # M = 16*E runs 2 rounds for both -> RT16.
    experts = sms - 4
    top_k = 4
    rows_gu, ks_gu = 128, 4
    planes_gu = make_stack(0, experts, rows_gu, ks_gu, [(3, 4, 2)] * experts, 2202, device)
    planes_gu["table"] = (planes_gu["table"].int() % 9 - 4).to(torch.float8_e4m3fn).view(torch.uint8)
    # Dyadic scales keep preactivations > 1.5 (unclamped) and well below FP32 expf overflow.
    planes_gu["wscale"] = (planes_gu["wscale"] * 1024).ceil() / 256
    weights = [reference_decode(planes_gu, e).view(torch.float8_e4m3fn).double() for e in range(experts)]

    stack = rr.FragmentStack(**planes_gu)
    params = {"regdirect": {0: stack.planes()}}
    kernel = RegDirectClassKernel(experts, top_k, device, two_term_act=True)
    resources = rf._make_dispatch_resources(device, kernel)

    m_partial = 8 * experts + 1   # routes = 32*E + 4 (partial spill: RT8)
    m_full = 16 * experts         # routes = 64*E (full spill: RT16)

    for m, want_rt, want_sb in ((m_partial, 8, 32), (m_full, 16, 64)):
        g = kernel.geometry(0, m, params["regdirect"][0])
        assert (g.route_tiles, g.superblock, g.k_parts) == (want_rt, want_sb, 1)

        gen = torch.Generator(device=device).manual_seed(2202 + want_rt)
        # Row max 7 gives exact dyadic sh = 7/448 = 2^-6; 4 + 7/32 rounds hi to 4 with residual 7/32 (sl = 2^-11).
        x = torch.randint(-4, 5, (m, ks_gu * rr.KSTEP), device=device, generator=gen).bfloat16()
        x[:, 0] = 7.0
        x[:, 1] = 4.0 + 7.0 / 32.0
        flat = torch.arange(m * top_k, device=device, dtype=torch.int32)
        ids = (flat % experts).reshape(m, top_k)
        rw = torch.ones((m, top_k), dtype=torch.float32, device=device)
        routing = rf._routing_tables(ids, rw, experts, device, (g.superblock,))
        xq, scales = kernel.prepare_input(x, None, m, "e4m3", device)

        out_eager = torch.empty((m * top_k, rows_gu), dtype=torch.bfloat16, device=device)
        dispatch_class_projection(0, xq, scales, routing, parameters=params, starts=[0], ends=[experts],
                                  issue_order=[0], counters=None, resources=resources,
                                  a_row_mode=0, mul_weight=False, limit=float("inf"), out=out_eager)
        out_graph = torch.empty_like(out_eager)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            dispatch_class_projection(0, xq, scales, routing, parameters=params, starts=[0], ends=[experts],
                                      issue_order=[0], counters=None, resources=resources,
                                      a_row_mode=0, mul_weight=False, limit=float("inf"), out=out_graph)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dispatch_class_projection(0, xq, scales, routing, parameters=params, starts=[0], ends=[experts],
                                      issue_order=[0], counters=None, resources=resources,
                                      a_row_mode=0, mul_weight=False, limit=float("inf"), out=out_graph)
        out_graph.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_graph.view(torch.int16), out_eager.view(torch.int16))
        assert torch.isfinite(out_eager).all()

        # Independent FP64 oracle across every expert and every route (unclamped SwiGLU).
        hi, lo = xq.unbind()
        sh, sl = scales.unbind()
        assert (lo[:-1].view(torch.uint8) != 0).any(), "low term must be active"
        max_preact = 0.0
        for e in range(experts):
            r0, r1 = int(routing.offsets[e]), int(routing.offsets[e + 1])
            expected_count = (33 if e < 4 else 32) if want_rt == 8 else 64
            assert r1 - r0 == expected_count
            tok_idx = (routing.flat_sorted[r0:r1] // top_k).long()
            x_exact = (hi[tok_idx].double() * sh[tok_idx, None].double()
                       + lo[tok_idx].double() * sl[tok_idx, None].double())
            z = (x_exact @ weights[e].transpose(1, 2)) * planes_gu["wscale"][e, :, None, :].double()
            max_preact = max(max_preact, float(z.abs().max()))
            gate, up = z.bfloat16().double()
            want = gate.sigmoid() * gate * up
            error = 6 * torch.finfo(torch.float32).eps * want.abs()
            got = out_eager[r0:r1]
            assert (got >= (want - error).float().bfloat16()).all()
            assert (got <= (want + error).float().bfloat16()).all()
        assert 1.5 < max_preact < 80.0, f"unexpected preactivation range {max_preact}"
        assert out_eager.abs().sum() > 0


def _dense_t2_reference(stack, weight, hi, sh, lo, sl, rw):
    """Bound both FP32 dot products and the serving epilogue against FP64."""
    xh = hi.double() * sh[:, None]
    xl = lo.double() * sl[:, None]
    scale = stack.wscale[0, :, None, :].double()
    z = ((xh + xl) @ weight.transpose(1, 2)) * scale
    # Higham gamma_n covers K products, the two-term scale and sum, and the output scales.
    u = torch.finfo(torch.float32).eps / 2
    nu = (stack.k + 4) * u
    dz = nu / (1 - nu) * ((xh.abs() + xl.abs()) @ weight.abs().transpose(1, 2)) * scale
    if stack.mode == 2:
        return z[0] * rw, dz[0] * rw.abs()

    def rounded(values):
        gate, up = values.bfloat16().double()
        return gate.clamp(max=10), up.clamp(-10, 10)

    gate, up = rounded(z)
    gate_lo, up_lo = rounded(z - dz)
    gate_hi, up_hi = rounded(z + dz)
    dg = torch.maximum(gate - gate_lo, gate_hi - gate)
    du = torch.maximum(up - up_lo, up_hi - up)
    silu = gate * gate.sigmoid()
    # |SiLU'| < 1.1. Include FP32 epilogue rounding and expf overflow at negative gates.
    want = silu * up
    overflow = torch.where(torch.isinf((-gate_lo.float()).exp()), want.abs(), 0.)
    return want, 1.1 * dg * up.abs() + (silu.abs() + 1.1 * dg) * du + 6 * u * want.abs() + overflow


@pytest.mark.parametrize("mode,tiles,ks,m", [(0, 8, 128, 24), (2, 16, 112, 12)])
def test_dense_t2_split_matches_fp64(mode, tiles, ks, m):
    from tessera.routed_class_dispatch import _routing_tables
    from tessera.two_term_fp8 import quantize_e4m3_two_term

    device = torch.device("cuda", torch.cuda.current_device())
    planes = make_stack(mode, 1, tiles * rr.TILE, ks, [(3, 4, ks // 2)], 981, device)
    stack = rr.FragmentStack(**planes)
    geom = RegDirectClassKernel(1, 1, device, two_term_act=True).geometry(mode, m, stack.planes())
    assert geom.route_tiles == 1 and geom.k_parts > 1
    ids = torch.zeros(m, 1, device=device, dtype=torch.int32)
    rw = (torch.arange(m, device=device).reshape_as(ids) % 3 + 1).float() / 4
    routing = _routing_tables(ids, rw, 1, device, (geom.superblock,))
    gen = torch.Generator(device=device).manual_seed(20261203 + m)
    x = torch.randn(m, stack.k, device=device, generator=gen).bfloat16()
    hi, sh, lo, sl = quantize_e4m3_two_term(x)
    weights = reference_decode(planes, 0).view(torch.float8_e4m3fn).double()
    want, bound = _dense_t2_reference(stack, weights, hi, sh, lo, sl, rw)
    hi, lo = rr.with_zero_row(hi), rr.with_zero_row(lo)
    out = torch.empty(m, stack.rows, device=device, dtype=torch.bfloat16)
    buffers = rr.scratch(geom, 1, m, device)
    for trial in range(2):
        out.fill_(float("nan"))
        stack.launch(geom, hi, sh, routing.offsets, routing.flat_sorted, routing.rw_sorted,
                     routing.superblocks(geom.superblock), 0, 1, out, *buffers, top_k=1,
                     a_row_mode=int(mode == 2), mul_weight=mode == 2, limit=10., x_lo=lo, a_scale_lo=sl)
        assert torch.isfinite(out).all()
        assert (out >= (want - bound).float().bfloat16()).all()
        assert (out <= (want + bound).float().bfloat16()).all()
        if trial == 0:
            first = out.clone()
        else:
            assert torch.equal(out.view(torch.int16), first.view(torch.int16))
