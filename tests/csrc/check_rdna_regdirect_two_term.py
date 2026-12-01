"""Run exact output checks and a matched routed benchmark on an admitted RDNA device."""
import argparse
from statistics import median

import torch

from tessera import rdna_regdirect as rd
from tessera.rdna_fragment_wire import repack_codes


def fixture(experts, projections, n, k):
    codes = torch.randint(16, (experts, projections, n, k), dtype=torch.uint8)
    group = "down" if projections == 1 else "gate_up"
    wire = repack_codes(codes, [4] * k, projection_group=group, window_bits=10)
    # A rate-four symbol sets the low nibble. This table ignores the rest of the window.
    table = (torch.arange(16) - 7).float() / 8
    weights = table[codes.long()].double()
    scales = torch.randint(1, 8, (experts, projections, n)).float() / 16
    return (wire.to("cuda"), table.repeat(64).to(torch.float8_e4m3fn).view(torch.uint8).cuda(),
            scales.cuda()), weights, scales


def reference(w, sw, acts, ids, rw, mode, limit):
    order = ids.flatten().argsort(stable=True)
    top = ids.shape[1]
    experts, p, n, _ = w.shape
    out = torch.empty(len(order), n, dtype=torch.bfloat16)
    for e in range(experts):
        pos = (ids.flatten()[order] == e).nonzero().flatten()
        flat = order[pos]
        idx = (flat // top, pos, flat)[mode]
        dots = (acts[idx] @ w[e].transpose(1, 2) * sw[e, :, None, :]).float()
        if p == 1:
            out[flat] = (dots[0] * rw.flatten()[flat, None]).bfloat16()
        else:
            gate, up = dots.bfloat16().float().cuda()
            gate = gate.clamp(max=limit)
            up = up.clamp(-limit, limit)
            out[pos] = ((gate / (1 + (-gate).exp())) * up).bfloat16().cpu()
    return out


def active_rows(ids, experts, dense):
    counts = ids.flatten().bincount(minlength=experts)
    mt_one = len(ids) <= 16 if dense else ids.numel() <= 16 * experts
    # Group by expert in sorted output order. Only the last short tile can use its high rows.
    return torch.cat([torch.arange(int(count)) >= int(count) - int(count) % 16
                      if mt_one and 0 < count % 16 <= 8 else torch.zeros(int(count), dtype=torch.bool)
                      for count in counts])


def check_case(args, w, sw, ids, rw, mode, dense):
    p, n, k = w.shape[1:]
    routing = None if dense else rd.route(ids.cuda(), rw.cuda(), len(w))
    rows = len(ids) if mode == 0 else ids.numel()
    hi, lo = torch.randint(-6, 7, (2, rows, k)).to(torch.float8_e4m3fn)
    sh, sl = (torch.randint(1, 8, (rows, 1)).float() / d for d in (16, 512))
    options = dict(routing=routing, a_row_mode=mode, limit=3.125)
    inputs = (*args, hi.cuda(), sh.cuda())
    single = rd.forward(*inputs, **options)
    zero = rd.forward(*inputs, **options, x_lo=torch.zeros_like(inputs[-2]), a_scale_lo=torch.zeros_like(inputs[-1]))
    assert torch.equal(single.view(torch.int16), zero.view(torch.int16))
    actual = rd.forward(*inputs, **options, x_lo=lo.cuda(), a_scale_lo=sl.cuda()).cpu()
    # The same token can use both an eligible and an ineligible expert. Select per sorted route.
    active = active_rows(ids, len(w), dense)
    order = ids.flatten().argsort(stable=True)
    idx = (order // ids.shape[1], torch.arange(len(order)), order)[mode]
    acts = hi.double()[idx] * sh[idx] + active[:, None] * lo.double()[idx] * sl[idx]
    want = reference(w, sw, acts, ids, rw, 1, options["limit"])
    assert torch.equal(actual.view(torch.int16), want.view(torch.int16)), (p, n, k, ids.shape, mode)
    if active.any():
        assert not torch.equal(single.cpu(), actual)
    print(f"exact P={p} K={k} routes={ids.numel()} mode={mode} dense={dense} residual_routes={int(active.sum())}")


def quantize(x):
    scale = x.abs().amax(1, keepdim=True) / torch.finfo(torch.float8_e4m3fn).max
    scale = torch.where(scale == 0, 1., scale)
    return (x / scale).to(torch.float8_e4m3fn), scale


def time_pair(calls):
    graphs = []
    for call in calls:
        call()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(32):
                call()
        graphs.append(graph)
    samples = [[], []]
    for i in range(12):
        for arm in (i % 2, 1 - i % 2):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            graphs[arm].replay()
            end.record()
            end.synchronize()
            samples[arm].append(start.elapsed_time(end) * 1000 / 32)
    return [median(times) for times in samples]


def measure():
    for p, mode in [(1, 1), (2, 0)]:
        args, w, sw = fixture(4, p, 1024, 1024)
        ids = (torch.arange(16) % 4).reshape(8, 2)
        rw = torch.rand(ids.shape)
        routing = rd.route(ids.cuda(), rw.cuda(), len(w))
        x = torch.randn((8 if mode == 0 else 16), 1024).bfloat16().float()
        hi, sh = quantize(x)
        lo, sl = quantize(x - hi.float() * sh)
        inputs = (*args, hi.cuda(), sh.cuda())
        pair = dict(x_lo=lo.cuda(), a_scale_lo=sl.cuda())
        options = dict(routing=routing, a_row_mode=mode, limit=7.)
        calls = [lambda: rd.forward(*inputs, **options), lambda: rd.forward(*inputs, **options, **pair)]
        teacher = reference(w, sw, x.double(), ids, rw, mode, options["limit"]).double()
        errors = [(call().cpu().double() - teacher).square().mean().sqrt().item() for call in calls]
        us = time_pair(calls)
        print(f"P={p} routed_BF16_RMSE hi={errors[0]} pair={errors[1]} "
              f"reduction_pct={100*(1-errors[1]/errors[0]):.4f} median_us hi={us[0]} pair={us[1]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=sorted(rd.rdna_quant.SUPPORTED_RDNA_ARCHS))
    args = parser.parse_args()
    assert torch.version.hip and rd.rdna_quant.probed_platform_token(0, torch) == args.arch
    print(f"arch={args.arch} torch={torch.__version__} HIP={torch.version.hip}", flush=True)
    torch.manual_seed(8273)
    for k in (112, 560):  # Seven groups use one slice. 35 groups use four slices for these dense shapes.
        for p in (1, 2):
            case = fixture(1, p, 67, k)
            for m in (1, 4, 8, 9, 16, 17):
                ids = torch.zeros((m, 1), dtype=torch.long)
                check_case(*case, ids, torch.ones(ids.shape), 0, True)
    for k in (112, 560):
        case, _, _ = fixture(1, 1, 17, k)
        zero = torch.zeros((1, k), dtype=torch.uint8, device="cuda")
        scale = torch.zeros(1, device="cuda")
        signed = rd.forward(*case, zero, -torch.ones_like(scale), x_lo=zero, a_scale_lo=scale)
        assert (signed.view(torch.int16) == -32768).all()
        nan = rd.forward(*case, zero, scale, x_lo=torch.full_like(zero, 127), a_scale_lo=scale)
        assert nan.isnan().all()
    for counts in ([8, 9, 21, 2], [2, 36]):
        ids = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
        ids = ids[torch.randperm(len(ids))].reshape(-1, 2)
        rw = torch.randint(1, 16, ids.shape).float() / 16
        for p in (1, 2):
            case = fixture(len(counts), p, 67, 112)
            for mode in range(3):
                check_case(*case, ids, rw, mode, False)
    measure()


if __name__ == "__main__":
    main()
