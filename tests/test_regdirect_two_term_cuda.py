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
