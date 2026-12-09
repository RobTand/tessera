"""W4A8 RDNA launch plans and exact outputs at Qwen4-35B-A3B shapes.

The host checks run on any machine. The device checks need gfx1201 or gfx1151.
"""
import ctypes
import os
from pathlib import Path
import subprocess

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EXPERTS, TOP_K, HIDDEN, INTER = 256, 8, 2048, 512
# (rows, K) of the dense projections, including the tied 248,320-row vocabulary head.
DENSE = ((2048, 2048), (2048, 6144), (6144, 2048), (4096, 2048), (248320, 2048))
# (name, projections, rows, K) of one routed expert.
ROUTED = (("w13", 2, INTER, HIDDEN), ("w2", 1, HIDDEN, INTER))
DECODE, PREFILL = (1, 4, 8, 16, 32), (512, 1024, 2048)


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    so = tmp_path_factory.mktemp("qwen4") / "roofline.so"
    subprocess.run([os.environ.get("CXX", "c++"), "-x", "c++", "-std=c++17", "-O2", "-shared", "-fPIC",
                    "-I", ROOT / "src/tessera/serving/csrc", ROOT / "tests/csrc/test_rdna4_qwen4_roofline.cpp",
                    "-o", so], check=True)
    lib = ctypes.CDLL(str(so))
    lib.qwen4_routed_checks.argtypes = [ctypes.c_int] * 6 + [ctypes.POINTER(ctypes.c_int),
                                        ctypes.POINTER(ctypes.c_longlong), ctypes.c_char_p, ctypes.c_size_t]
    lib.qwen4_dense_checks.argtypes = [ctypes.c_int] * 3 + [ctypes.POINTER(ctypes.c_longlong),
                                       ctypes.c_char_p, ctypes.c_size_t]
    lib.qwen4_topk_waves.argtypes = [ctypes.c_longlong, ctypes.c_int, ctypes.c_int]
    return lib


def expert_ids(tokens, spread):
    """Spread: token t takes experts 8t..8t+7 (mod 256), each distinct up to 32 tokens.
    Concentrated: every token takes experts 0..7."""
    return (torch.arange(tokens)[:, None] * (TOP_K if spread else 0) + torch.arange(TOP_K)) % EXPERTS


def routed_widths(ids, projections, paired):
    """Live expert counts and the M tile widths that forward can pick for these routes: eager
    routing sizes them from the largest expert count, graph capture from the average count."""
    from tessera import rdna_regdirect as rd
    from tessera.routed_class_dispatch import RDNA_ROUTE_WIDTHS, _rdna_route_planes, _rdna_routing

    planes = _rdna_route_planes(ids, torch.ones(ids.shape), EXPERTS)
    widths = set()
    for peak in (planes[5], torch.tensor(-(-ids.numel() // EXPERTS))):
        routing = _rdna_routing(ids, (*planes[:5], peak), EXPERTS, RDNA_ROUTE_WIDTHS, TOP_K, True, "")
        widths.add(rd._routed_bm(routing, projections, paired=paired))
    return torch.diff(planes[0])[:EXPERTS].tolist(), sorted(widths)


def run(check, *args):
    stats = (ctypes.c_longlong * 4)()
    report = ctypes.create_string_buffer(8192)
    failures = check(*args, stats, report, len(report))
    assert failures == 0, report.value.decode()
    return list(stats)


@pytest.mark.parametrize("tokens", DECODE + PREFILL)
@pytest.mark.parametrize("spread", [True, False], ids=["spread", "concentrated"])
@pytest.mark.parametrize("paired", [False, True], ids=["T1", "T2"])
def test_routed_plan_needs_no_slice_fold(host, tokens, spread, paired):
    """Every planned routed launch covers the live tiles one block each, so folding idle Y slices
    (rdna_regdirect_bf16 and _a4 do) has no tile to give them. Prefill plans one slice."""
    for name, projections, rows, k in ROUTED:
        counts, widths = routed_widths(expert_ids(tokens, spread), projections, paired)
        for bm in widths:
            launches, split, most, idle = run(host.qwen4_routed_checks, rows, k // 16, projections, bm, int(paired),
                                              EXPERTS, (ctypes.c_int * EXPERTS)(*counts))
            print(f"{name} tokens={tokens} {'spread' if spread else 'concentrated'} {'T2' if paired else 'T1'} "
                  f"bm={bm} launches={launches} split_launches={split} max_splits={most} max_idle_y_blocks={idle}")
            assert launches > 0
            if tokens == DECODE[0]:
                assert split > 0, "one decode token must plan Split-K, or the fold check above is vacuous"
            if tokens in PREFILL:
                assert split == 0, "prefill must not pay for Split-K partials and a reducer"


@pytest.mark.parametrize("m", DECODE + PREFILL)
def test_dense_plan_is_canonical(host, m):
    for rows, k in DENSE:
        launches, split, most, fewest = run(host.qwen4_dense_checks, rows, k // 16, m)
        print(f"dense [{rows}, {k}] M={m} launches={launches} split_launches={split} max_splits={most} "
              f"min_blocks={fewest}")
        assert launches > 0


def test_topk_route_wave_plan(host):
    """At E=256 the fused kernel routes up to 8 tokens, one per wave; from 16 tokens the split path
    is faster on gfx1201 and gfx1151 (#2588: 14.3 against 16.6 us at 8 tokens, 62 against 18 us at 16
    on gfx1201)."""
    for tokens in DECODE + PREFILL:
        waves = host.qwen4_topk_waves(tokens, EXPERTS, TOP_K)
        print(f"topk E={EXPERTS} top_k={TOP_K} tokens={tokens} waves={waves} "
              f"tokens_per_wave={-(-tokens // waves) if waves else 'split'}")
        assert waves == (tokens if tokens <= 8 else 0), tokens


def _device_arch():
    from tessera import rdna_quant

    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm device")
    arch = rdna_quant.probed_platform_token(0, torch)
    if arch not in rdna_quant.SUPPORTED_RDNA_ARCHS:
        pytest.skip("requires gfx1151 or gfx1201")
    return arch


@pytest.mark.parametrize("scoring", ["sigmoid", "softmax"])
def test_topk_route_matches_reference_on_rdna(scoring):
    """E=256 top_k=8 tables equal the torch reference on the fused path (up to 1024 tokens) and the
    split path (2048 tokens)."""
    import _rdna_route_checks
    from tessera import rdna_regdirect as rd
    from tessera.routed_class_dispatch import RDNA_ROUTE_SCORES, _rdna_topk_route_planes

    _device_arch()
    ext = rd._extension(torch.empty(1, device="cuda"))
    rng = torch.Generator().manual_seed(4256)
    bias = (torch.randn(EXPERTS, generator=rng) / 8).cuda()
    for tokens in DECODE + PREFILL:
        raw = torch.randn(tokens, EXPERTS, generator=rng)
        raw.view(-1)[::7] = raw.view(-1)[::7].round()  # exact ties
        for dtype in (torch.float32, torch.bfloat16):
            logits = raw.to("cuda", dtype)
            for options in (dict(renormalize=True, routed_scaling_factor=1.),
                            dict(renormalize=True, routed_scaling_factor=2.5, bias=bias)):
                got = ext.topk_route_pack(logits, TOP_K, RDNA_ROUTE_SCORES[scoring], **options)
                _rdna_route_checks.same_tables(got, _rdna_topk_route_planes(logits, top_k=TOP_K,
                                                                            scoring_func=scoring, **options))


# Positive E4M3 weights and activations keep every product and every partial sum exact in FP32,
# so the reference needs no summation order and both targets must match it bit for bit.
# Column rates: four 16-column groups at each rate 2, 3, 5, 6, 7 and 8, and eight at rate 4.
RATES = tuple(r for r in (2, 3, 5, 6, 7, 8) for _ in range(64)) + (4,) * 128
WINDOW, ROWS, LIMIT = 12, 67, 1.73


def _fixture(experts, projections):
    from tessera.rdna_fragment_wire import decode_rdna_fragment, repack_codes

    rng = torch.Generator().manual_seed(2567 + experts + projections)
    cols = torch.tensor(RATES)
    codes = torch.randint(256, (experts, projections, ROWS, cols.numel()), dtype=torch.uint8, generator=rng)
    codes &= ((1 << cols) - 1).to(torch.uint8)
    start = torch.randint(1, 1 << WINDOW, (experts, projections, cols.numel()), generator=rng)
    wire = repack_codes(codes, [RATES] * experts, projection_group="down" if projections == 1 else "gate_up",
                        window_bits=WINDOW, start_state=start)
    palette = torch.tensor([.5, 1., 1.5, 2.]).to(torch.float8_e4m3fn).view(torch.uint8)
    table = palette[torch.randint(4, (1 << WINDOW,), generator=rng)]
    w = decode_rdna_fragment(wire, table).view(torch.float8_e4m3fn).float()
    # Dots lie in [256, 2048]. Row scales near 2**-10 keep most SwiGLU inputs inside LIMIT.
    sw = (.5 + torch.rand(experts, projections, ROWS, generator=rng)) / 1024
    return wire, table, sw, w


def _activations(tokens, k, seed):
    rng = torch.Generator().manual_seed(seed)
    x = (1 + torch.randint(2, (tokens, k), generator=rng)).to(torch.float8_e4m3fn)
    return x, .25 + torch.rand(tokens, generator=rng)


def _expected(dots, scales, sw, weight, projections):
    """dots and scales: one entry per term. Matches the kernel epilogue in FP32 then BF16."""
    dot = dots[0] * scales[0][:, None, None]
    if len(dots) == 2:
        dot = dot + dots[1] * scales[1][:, None, None]
    scaled = dot * sw
    if projections == 1:
        return (scaled[:, 0] * weight[:, None]).bfloat16()
    gate = scaled[:, 0].bfloat16().float().cuda().clamp(max=LIMIT)
    up = scaled[:, 1].bfloat16().float().cuda().clamp(-LIMIT, LIMIT)
    return ((gate / (1 + (-gate).exp())) * up).bfloat16().cpu()


@pytest.mark.parametrize("projections", [1, 2])
def test_exact_fixture_premises(projections):
    """The device fixture's premises, checked on CPU: the stack takes per-expert rates, every
    weight is positive, FP32 dots equal FP64 dots, and most SwiGLU inputs lie inside LIMIT."""
    _, _, sw, w = _fixture(1, projections)
    assert (w > 0).all()
    x, sa = _activations(40, len(RATES), 47)
    dot = torch.einsum("rk,pnk->rpn", x.float(), w[0])
    assert torch.equal(dot, torch.einsum("rk,pnk->rpn", x.double(), w[0].double()).float())
    scaled = dot * sa[:, None, None] * sw[0]
    assert (scaled.abs() < LIMIT).float().mean() > .5 and scaled.unique().numel() > 100


def _same(got, want):
    got = got.cpu()
    assert got.shape == want.shape
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize("projections", [1, 2])
@pytest.mark.parametrize("terms", [1, 2], ids=["T1", "T2"])
def test_every_rate_exact_dense_and_routed_on_rdna(projections, terms):
    """Rates 2 through 8 in one stack: dense one-, two- and four-subtile tiles and E=256 top_k=8
    routes, spread and concentrated."""
    from tessera import rdna_regdirect as rd

    _device_arch()
    k = len(RATES)
    for experts in (1, EXPERTS):
        wire, table, sw, w = _fixture(experts, projections)
        gpu, tab, sw_d = wire.to("cuda"), table.cuda(), sw.cuda()
        cases = [(m, None) for m in (1, 8, 16, 17, 40)] if experts == 1 else \
                [(tokens, spread) for tokens in (1, 32) for spread in (True, False)]
        for tokens, spread in cases:
            x, sa = _activations(tokens, k, tokens + 7 * terms)
            x_lo, sa_lo = _activations(tokens, k, tokens + 101)
            pair = {} if terms == 1 else dict(x_lo=x_lo.cuda(), a_scale_lo=sa_lo.cuda())
            if spread is None:
                got = rd.forward(gpu, tab, sw_d, x.cuda(), sa.cuda(), limit=LIMIT, **pair)
                experts_of, tokens_of, weight = torch.zeros(tokens, dtype=torch.long), torch.arange(tokens), \
                    torch.ones(tokens)
            else:
                ids = expert_ids(tokens, spread)
                rw = (torch.arange(ids.numel()).reshape(ids.shape) % 13 + 1) / 16
                routing = rd.route(ids.cuda(), rw.cuda(), EXPERTS)
                got = rd.forward(gpu, tab, sw_d, x.cuda(), sa.cuda(), routing=routing, a_row_mode=0, limit=LIMIT,
                                 **pair)
                order = routing.flat_sorted.long().cpu()
                flat = order if projections == 2 else torch.arange(ids.numel())
                experts_of, tokens_of, weight = ids.flatten()[flat], flat // TOP_K, rw.flatten()[flat]
            terms_x = (x, x_lo)[:terms]
            dots = [torch.einsum("rk,rpnk->rpn", t.float()[tokens_of], w[experts_of]) for t in terms_x]
            want = _expected(dots, [sa[tokens_of], sa_lo[tokens_of]][:terms], sw[experts_of], weight, projections)
            _same(got, want)
