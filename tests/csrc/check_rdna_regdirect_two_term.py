"""Run exact/bounded output checks and a matched routed benchmark on an admitted RDNA device."""
import argparse
import atexit
import ctypes
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from tessera import rdna_regdirect as rd
from tessera.rdna_fragment_wire import repack_codes

_ORACLE = None
_ORACLE_DIR = None


def load_host_oracle():
    """Compile the shared probe-derived host WMMA bound oracle from test_rdna_regdirect.hip."""
    global _ORACLE, _ORACLE_DIR
    if _ORACLE is not None:
        return _ORACLE
    root = Path(__file__).resolve().parents[2]
    _ORACLE_DIR = TemporaryDirectory(prefix="rdna-two-term-oracle-")
    atexit.register(_ORACLE_DIR.cleanup)
    so = Path(_ORACLE_DIR.name) / "host.so"
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-x", "c++", "-std=c++17", "-O2", "-shared", "-fPIC",
         "-I", root / "src/tessera/serving/csrc", root / "tests/csrc/test_rdna_regdirect.hip",
         "-o", so],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.rdna_wmma_bounds.restype = None
    lib.rdna_wmma_bounds.argtypes = [ctypes.c_size_t, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 5
    _ORACLE = lib
    return lib


class Comparisons:
    """Require bit parity on gfx1201 and exact/bounded parity on gfx1151, reporting counts separately."""

    def __init__(self):
        self.counts = dict(exact_comparisons=0, banded_comparisons=0, peak_bf16_ulps=0)

    def check(self, got, want, *bounds):
        got = got.cpu()
        assert got.shape == want.shape and got.dtype == want.dtype
        word = {torch.bfloat16: torch.int16, torch.float32: torch.int32, torch.uint8: torch.uint8}[got.dtype]
        actual, expected = got.view(word), want.view(word)
        different = actual != expected
        count = int(different.sum())
        peak = 0
        if count:
            assert bounds, f"{count} bitwise mismatches in an exact comparison"
            lo, hi = bounds
            allowed = (lo < hi) & (got >= lo) & (got <= hi)
            bad = different & ~allowed
            assert not bad.any(), (got[bad][:4], want[bad][:4], lo[bad][:4], hi[bad][:4])

            def ordered(words):
                words = words[different].long()
                return torch.where(words < 0, -(words & torch.iinfo(word).max), words)

            peak = int((ordered(actual) - ordered(expected)).abs().max())
            if got.dtype == torch.bfloat16:
                self.counts["peak_bf16_ulps"] = max(self.counts["peak_bf16_ulps"], peak)
        exact = got.numel() - count
        self.counts["exact_comparisons"] += exact
        self.counts["banded_comparisons"] += count
        return exact, count, peak


class RecordPartials(TorchDispatchMode):
    def __init__(self):
        self.scratch = None

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        out = op(*args, **(kwargs or {}))
        if op == torch.ops.aten.empty.memory_format and out.ndim == 4 and out.dtype == torch.float32:
            assert self.scratch is None
            self.scratch = out.fill_(float("nan"))
        return out

    def live_slices(self):
        if self.scratch is None:
            return 1
        finite = self.scratch.isfinite().flatten(1).cpu()
        written = int(finite.all(1).sum())
        assert finite[:written].all() and not finite[written:].any()
        return max(1, written)


def fixture(experts, projections, n, k, *, positive=False):
    codes = torch.randint(16, (experts, projections, n, k), dtype=torch.uint8)
    group = "down" if projections == 1 else "gate_up"
    wire = repack_codes(codes, [4] * k, projection_group=group, window_bits=10)
    # A rate-four symbol sets the low nibble. This table ignores the rest of the window.
    table = (torch.arange(16) + 1).float() / 8 if positive else (torch.arange(16) - 7).float() / 8
    weights = table[codes.long()].float()
    scales = torch.randint(1, 8, (experts, projections, n)).float() / 16
    return (wire.to("cuda"), table.repeat(64).to(torch.float8_e4m3fn).view(torch.uint8).cuda(),
            scales.cuda()), weights, scales


def dot_bounds(oracle, acts, weights, arch, splits):
    dot = acts[None] @ weights.transpose(1, 2)
    if arch != "gfx1151":
        return dot, None
    mass = acts.abs()[None] @ weights.abs().transpose(1, 2)
    left = acts[None, :, None, :]
    right = weights[:, None, :, :]
    negzero = (((left == 0) | (right == 0)) & (left.signbit() != right.signbit())).any(-1)
    lo = torch.empty_like(dot).contiguous()
    hi = torch.empty_like(dot).contiguous()
    tensors = [v.contiguous() for v in (dot, mass, negzero, lo, hi)]
    oracle.rdna_wmma_bounds(dot.numel(), acts.shape[-1], splits, *(v.data_ptr() for v in tensors))
    return dot, (lo, hi)


def two_term_reference(w, sw, hi, sh, lo, sl, active, ids, rw, mode, limit, *,
                       arch, splits=1, oracle=None, exp_device="cuda"):
    """Compute exact reference output and (on gfx1151) the probe-derived one's-complement BF16 bounds."""
    if arch == "gfx1151" and oracle is None:
        oracle = load_host_oracle()
    order = ids.flatten().argsort(stable=True)
    top = ids.shape[1]
    experts, p, n, _ = w.shape
    out = torch.empty(len(order), n, dtype=torch.bfloat16)
    bounded = arch == "gfx1151"
    out_lo = torch.empty_like(out) if bounded else None
    out_hi = torch.empty_like(out) if bounded else None
    hi_f32 = hi.float()
    lo_f32 = None if lo is None else lo.float()
    sh_flat = sh.reshape(-1).float()
    sl_flat = None if sl is None else sl.reshape(-1).float()
    rw_all = rw.flatten().float()

    for e in range(experts):
        pos = (ids.flatten()[order] == e).nonzero().flatten()
        if not len(pos):
            continue
        flat = order[pos]
        idx = (flat // top, pos, flat)[mode]
        w_e = w[e].float()
        sw_e = sw[e, :, None, :].float()
        sh_e = sh_flat[idx][None, :, None]
        rw_flat = rw_all[flat, None]
        hi_dot, hi_band = dot_bounds(oracle, hi_f32[idx], w_e, arch, splits)
        dot = hi_dot * sh_e
        act_e = active[pos][None, :, None]
        lo_band = None
        sl_e = None
        if lo_f32 is not None and act_e.any():
            sl_e = sl_flat[idx][None, :, None]
            lo_dot, lo_band = dot_bounds(oracle, lo_f32[idx], w_e, arch, splits)
            add_mask = act_e & ((sl_e != 0) | (lo_dot != 0))
            dot = torch.where(add_mask, dot + lo_dot * sl_e, dot)
        scaled = dot * sw_e
        if p == 1:
            out[flat] = (scaled[0] * rw_flat).bfloat16()
        else:
            gate, up = scaled.bfloat16().float().to(exp_device)
            gate = gate.clamp(max=limit)
            up = up.clamp(-limit, limit)
            out[pos] = ((gate / (1 + (-gate).exp())) * up).bfloat16().cpu()

        if bounded:
            hi_lo, hi_hi = hi_band
            t_hi_lo = torch.minimum(hi_lo * sh_e, hi_hi * sh_e)
            t_hi_hi = torch.maximum(hi_lo * sh_e, hi_hi * sh_e)
            if lo_band is not None:
                lo_lo, lo_hi = lo_band
                t_lo_lo = torch.minimum(lo_lo * sl_e, lo_hi * sl_e)
                t_lo_hi = torch.maximum(lo_lo * sl_e, lo_hi * sl_e)
                comb_lo = torch.where(act_e, t_hi_lo + t_lo_lo, t_hi_lo)
                comb_hi = torch.where(act_e, t_hi_hi + t_lo_hi, t_hi_hi)
            else:
                comb_lo, comb_hi = t_hi_lo, t_hi_hi
            sc_lo = torch.minimum(comb_lo * sw_e, comb_hi * sw_e)
            sc_hi = torch.maximum(comb_lo * sw_e, comb_hi * sw_e)
            if p == 1:
                out_lo[flat] = torch.minimum(sc_lo[0] * rw_flat, sc_hi[0] * rw_flat).bfloat16()
                out_hi[flat] = torch.maximum(sc_lo[0] * rw_flat, sc_hi[0] * rw_flat).bfloat16()
            else:
                ends = torch.stack((sc_lo, sc_hi)).bfloat16().to(exp_device).float()
                gate = ends[:, 0].clamp(max=limit)
                up = ends[:, 1].clamp(-limit, limit)
                corners = ((gate[:, None, None] / (1 + (-gate[None, :, None]).exp())) * up[None, None, :])
                corners = corners.flatten(0, 2).bfloat16().cpu()
                out_lo[pos] = corners.amin(0)
                out_hi[pos] = corners.amax(0)
    return (out, out_lo, out_hi) if bounded else (out,)


def reference(w, sw, acts, ids, rw, mode, limit, *, exp_device="cuda"):
    order = ids.flatten().argsort(stable=True)
    top = ids.shape[1]
    experts, p, n, _ = w.shape
    out = torch.empty(len(order), n, dtype=torch.bfloat16)
    for e in range(experts):
        pos = (ids.flatten()[order] == e).nonzero().flatten()
        if not len(pos):
            continue
        flat = order[pos]
        idx = (flat // top, pos, flat)[mode]
        dots = (acts[idx] @ w[e].double().transpose(1, 2) * sw[e, :, None, :].double()).float()
        if p == 1:
            out[flat] = (dots[0] * rw.flatten()[flat, None]).bfloat16()
        else:
            gate, up = dots.bfloat16().float().to(exp_device)
            gate = gate.clamp(max=limit)
            up = up.clamp(-limit, limit)
            out[pos] = ((gate / (1 + (-gate).exp())) * up).bfloat16().cpu()
    return out


def active_rows(ids, experts, dense, *, bm=None):
    counts = ids.flatten().bincount(minlength=experts)
    if dense:
        mt_one = len(ids) <= 16
    else:
        if bm is None:
            peak = int(counts.max().item()) if len(counts) else 0
            bm = 32 if peak > 16 else 16
        mt_one = bm == 16
    # Group by expert in sorted output order. Only the last short tile can use its high rows.
    return torch.cat([torch.arange(int(count)) >= int(count) - int(count) % 16
                      if mt_one and 0 < count % 16 <= 8 else torch.zeros(int(count), dtype=torch.bool)
                      for count in counts])


def fixture_scales(rows, *, positive=False):
    # Positive-only K=560 sums are ~2000; power-of-two scaling keeps P=2 inside the active SwiGLU curve (< 3.125).
    divisors = (2048, 65536) if positive else (16, 512)
    return tuple(torch.randint(1, 8, (rows, 1)).float() / d for d in divisors)


def check_case(args, w, sw, ids, rw, mode, dense, *, arch, oracle, comparisons,
               positive=False, require_split=False):
    p, n, k = w.shape[1:]
    routing = None if dense else rd.route(ids.cuda(), rw.cuda(), len(w))
    bm = None if dense else rd._routed_bm(routing, p)
    rows = len(ids) if mode == 0 else ids.numel()
    hi, lo = (torch.randint(1, 7, (2, rows, k)) if positive else torch.randint(-6, 7, (2, rows, k))).to(torch.float8_e4m3fn)
    sh, sl = fixture_scales(rows, positive=positive)
    options = dict(routing=routing, a_row_mode=mode, limit=3.125)
    inputs = (*args, hi.cuda(), sh.cuda())

    with RecordPartials() as single_rec:
        single = rd.forward(*inputs, **options)
    single_splits = single_rec.live_slices()
    if single_rec.scratch is not None:
        assert single_rec.scratch.shape[-1] == n

    with RecordPartials() as zero_rec:
        zero = rd.forward(*inputs, **options, x_lo=torch.zeros_like(inputs[-2]), a_scale_lo=torch.zeros_like(inputs[-1]))
    zero_splits = zero_rec.live_slices()

    with RecordPartials() as pair_rec:
        actual = rd.forward(*inputs, **options, x_lo=lo.cuda(), a_scale_lo=sl.cuda())
    pair_splits = pair_rec.live_slices()
    if require_split:
        assert pair_splits > 1, f"expected multi-slice Split-K for P={p} K={k} routes={ids.numel()}, got splits={pair_splits}"

    active = active_rows(ids, len(w), dense, bm=bm)
    paired_expected = (len(ids) <= 8 if dense else bm == 16) and ids.numel() > 0
    for rec in (zero_rec, pair_rec):
        if rec.scratch is not None:
            assert rec.scratch.shape[-1] == n * (2 if paired_expected else 1)

    no_active = torch.zeros_like(active)
    single_ref = two_term_reference(
        w, sw, hi, sh, None, None, no_active, ids, rw, mode, options["limit"],
        arch=arch, splits=single_splits, oracle=oracle,
    )
    comparisons.check(single, *single_ref)
    if arch == "gfx1201" or single_splits == zero_splits:
        assert torch.equal(single.view(torch.int16), zero.view(torch.int16))
    else:
        zero_ref = two_term_reference(
            w, sw, hi, sh, None, None, no_active, ids, rw, mode, options["limit"],
            arch=arch, splits=zero_splits, oracle=oracle,
        )
        comparisons.check(zero, *zero_ref)

    pair_ref = two_term_reference(
        w, sw, hi, sh, lo, sl, active, ids, rw, mode, options["limit"],
        arch=arch, splits=pair_splits, oracle=oracle,
    )
    exact, banded, peak = comparisons.check(actual, *pair_ref)
    if positive:
        assert banded == 0, f"positive-only fixture had {banded} banded comparisons"
    if active.any():
        assert not torch.equal(single.cpu(), actual.cpu())
    print(f"P={p} K={k} routes={ids.numel()} mode={mode} dense={dense} splits={pair_splits} "
          f"residual_routes={int(active.sum())} exact={exact} banded={banded} peak_bf16_ulps={peak}", flush=True)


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
    oracle = load_host_oracle() if args.arch == "gfx1151" else None
    comparisons = Comparisons()
    torch.manual_seed(8273)
    for k in (112, 560):  # Seven groups use one slice. 35 groups use multiple slices for short shapes.
        for p in (1, 2):
            case = fixture(1, p, 67, k)
            for m in (1, 4, 8, 9, 16, 17):
                ids = torch.zeros((m, 1), dtype=torch.long)
                check_case(*case, ids, torch.ones(ids.shape), 0, True,
                           arch=args.arch, oracle=oracle, comparisons=comparisons)
    # Positive-only fixtures must remain strictly bit-exact even on gfx1151.
    for p in (1, 2):
        pos_case = fixture(1, p, 67, 560, positive=True)
        ids = torch.zeros((4, 1), dtype=torch.long)
        check_case(*pos_case, ids, torch.ones(ids.shape), 0, True,
                   arch=args.arch, oracle=oracle, comparisons=comparisons, positive=True)
    for k in (112, 560):
        case, _, _ = fixture(1, 1, 17, k)
        zero = torch.zeros((1, k), dtype=torch.uint8, device="cuda")
        scale = torch.zeros(1, device="cuda")
        signed = rd.forward(*case, zero, -torch.ones_like(scale), x_lo=zero, a_scale_lo=scale)
        assert (signed.view(torch.int16) == -32768).all()
        nan = rd.forward(*case, zero, scale, x_lo=torch.full_like(zero, 127), a_scale_lo=scale)
        assert nan.isnan().all()
    # Mixed active/inactive experts on bm=16 (peak<=16) for both single-slice and routed Split-K,
    # plus wider routed tiles (bm=32 and bm=64) that fall back cleanly to single-term.
    routed_cases = [
        ([8, 9, 15, 2], (112, 560)),
        ([8, 9, 21, 2], (112,)),
        ([2, 36], (112,)),
    ]
    for counts, ks in routed_cases:
        ids = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
        ids = ids[torch.randperm(len(ids))].reshape(-1, 2)
        rw = torch.randint(1, 16, ids.shape).float() / 16
        for k in ks:
            for p in (1, 2):
                case = fixture(len(counts), p, 67, k)
                for mode in range(3):
                    check_case(*case, ids, rw, mode, False,
                               arch=args.arch, oracle=oracle, comparisons=comparisons,
                               require_split=(counts == [8, 9, 15, 2] and k == 560))
    # Under graph capture, route() sizes bm from ceil(routes/experts), so [24, 2, 1, 1] stays on bm=16
    # and expert 0 exercises the multi-tile tail branch (tile 0: 24->single, tile 1: 8->two-term).
    tail_counts = [24, 2, 1, 1]
    tail_ids = torch.repeat_interleave(torch.arange(len(tail_counts)), torch.tensor(tail_counts))
    tail_ids = tail_ids[torch.randperm(len(tail_ids))].reshape(-1, 2)
    tail_rw = torch.randint(1, 16, tail_ids.shape).float() / 16
    tail_active = active_rows(tail_ids, len(tail_counts), False, bm=16)
    assert int(tail_active.sum()) == 12
    tail_ids_d, tail_rw_d = tail_ids.cuda(), tail_rw.cuda()
    for p in (1, 2):
        case_args, w, sw = fixture(len(tail_counts), p, 67, 112)
        hi, lo = torch.randint(-6, 7, (2, len(tail_ids), 112)).to(torch.float8_e4m3fn)
        sh, sl = fixture_scales(len(tail_ids))
        hi_d, lo_d, sh_d, sl_d = hi.cuda(), lo.cuda(), sh.cuda(), sl.cuda()
        # Warm up eager before capturing to keep graph capture free of allocator/JIT init.
        warm_routing = rd.route(tail_ids_d, tail_rw_d, len(w))
        rd.forward(*case_args, hi_d, sh_d, routing=warm_routing, a_row_mode=0, limit=3.125)
        rd.forward(*case_args, hi_d, sh_d, routing=warm_routing, a_row_mode=0, limit=3.125, x_lo=lo_d, a_scale_lo=sl_d)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cap_routing = rd.route(tail_ids_d, tail_rw_d, len(w))
            assert rd._routed_bm(cap_routing, p) == 16
            cap_single = rd.forward(*case_args, hi_d, sh_d, routing=cap_routing, a_row_mode=0, limit=3.125)
            cap_actual = rd.forward(*case_args, hi_d, sh_d, routing=cap_routing, a_row_mode=0, limit=3.125,
                                    x_lo=lo_d, a_scale_lo=sl_d)
        graph.replay()
        torch.cuda.synchronize()
        single_ref = two_term_reference(
            w, sw, hi, sh, None, None, torch.zeros_like(tail_active), tail_ids, tail_rw, 0, 3.125,
            arch=args.arch, splits=1, oracle=oracle,
        )
        pair_ref = two_term_reference(
            w, sw, hi, sh, lo, sl, tail_active, tail_ids, tail_rw, 0, 3.125,
            arch=args.arch, splits=1, oracle=oracle,
        )
        comparisons.check(cap_single, *single_ref)
        exact, banded, peak = comparisons.check(cap_actual, *pair_ref)
        order = tail_ids.flatten().argsort(stable=True)
        row_idx = order if p == 1 else torch.arange(len(order))
        # Expert 0 tile 0 (sorted 0..15) stays single-term; expert 0 tail tile (sorted 16..23) gets two-term.
        assert torch.equal(cap_single.cpu()[row_idx[:16]], cap_actual.cpu()[row_idx[:16]])
        assert not torch.equal(cap_single.cpu()[row_idx[16:24]], cap_actual.cpu()[row_idx[16:24]])
        print(f"CAPTURED_TAIL P={p} K=112 routes={tail_ids.numel()} bm=16 residual_routes={int(tail_active.sum())} "
              f"exact={exact} banded={banded} peak_bf16_ulps={peak}", flush=True)
    counts = comparisons.counts
    print(f"PASS arch={args.arch} exact_comparisons={counts['exact_comparisons']} "
          f"banded_comparisons={counts['banded_comparisons']} peak_bf16_ulps={counts['peak_bf16_ulps']}", flush=True)
    measure()


if __name__ == "__main__":
    main()
