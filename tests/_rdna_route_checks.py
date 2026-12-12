"""Shared RDNA route_pack checks, run once per binding by its own test file."""
from types import SimpleNamespace

import pytest

from tessera.errors import GrammarError


def native_pack_wiring(rd, monkeypatch, widths):
    """On ROCm, route() builds every table with one native route_pack call."""
    torch = pytest.importorskip("torch")
    from tessera.routed_class_dispatch import _rdna_route_planes

    ids = torch.tensor([[1, 0, 3], [3, 1, 0], [0, 0, 2], [3, 3, 1]])
    weights = torch.linspace(-1., 1., 12).reshape(3, 4).t()._neg_view()  # neither contiguous nor resolved
    expected = _rdna_route_planes(ids, weights.contiguous().resolve_neg(), 4)
    big_ids = ids.repeat(2, 1)  # 24 > 16 routes -> checks stream capture
    big_w = weights.contiguous().resolve_neg().repeat(2, 1)
    big_expected = _rdna_route_planes(big_ids, big_w, 4)
    calls = []

    def route_pack(*args):
        calls.append(args)
        return expected

    native = SimpleNamespace(route_pack=route_pack, route_pack_max_experts=4)
    monkeypatch.setattr(rd, "_extension", lambda _: native)
    monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setattr(torch.Tensor, "device", property(lambda _: torch.device("cuda", 0)))
    routing = rd.route(ids, weights, 4)
    assert len(calls) == 1
    packed_ids, packed_weights, experts = calls[0]
    assert packed_ids.is_contiguous() and packed_weights.is_contiguous() and not packed_weights.is_neg()
    assert experts == 4 and torch.equal(packed_weights, weights.contiguous().resolve_neg())
    assert routing.offsets is expected[0] and routing.flat_sorted is expected[1] and routing.rw_sorted is expected[2]
    assert set(routing.prefixes) == widths  # peak 4
    # An expert_inverse reaches the native sort as a fourth argument.
    inverse = torch.tensor([1, 0, 3, 2], dtype=torch.int32)
    rd.route(ids, weights, 4, expert_inverse=inverse)
    assert len(calls) == 2 and len(calls[1]) == 4 and torch.equal(calls[1][3], inverse)
    # Multi-GPU capture queries is_current_stream_capturing() under expert_ids.device.
    seen_devices = []

    class FakeDeviceCtx:
        def __init__(self, dev):
            self.dev = dev
        def __enter__(self):
            seen_devices.append(self.dev)
        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(torch.cuda, "device", FakeDeviceCtx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(native, "route_pack", lambda *a: big_expected)
    rd.route(big_ids, big_w, 4)
    assert seen_devices == [torch.device("cuda", 0)]
    # Device mismatch raises GrammarError before calling native route_pack.
    monkeypatch.setattr(torch.Tensor, "device", property(
        lambda t: torch.device("cuda", 1) if t.is_floating_point() else torch.device("cuda", 0)))
    with pytest.raises(GrammarError, match="device"):
        rd.route(ids, weights, 4)


def _route_pack_cases():
    torch = pytest.importorskip("torch")

    rng = torch.Generator().manual_seed(2433)
    for experts in (1, 8, 32, 256, 512, 4095, 16383):
        for routes in (0, 1, 7, 16, 17, 31, 33, 100, 512, 4096, 70001):
            if experts > 4095 and routes > 4096:  # E=4095 at 70001 routes caps W at 4 by LDS
                continue
            top_k = 4 if routes % 4 == 0 and routes else 1
            uniform = torch.randint(experts, (routes,), generator=rng)
            hot = torch.where(torch.rand(routes, generator=rng) < .9, experts - 1, uniform)
            yield experts, uniform.reshape(-1, top_k)
            yield experts, hot.reshape(-1, top_k)
            yield experts, torch.full((routes // top_k, top_k), experts // 2)
        bad = torch.randint(experts, (40,), generator=rng)
        bad[[3, 17, 38]] = torch.tensor([-1, experts, 2**40 if experts == 1 else -7])
        yield experts, bad.reshape(-1, 1)


def matches_torch_tables(rd):
    """route_pack equals the torch tables bit for bit; the public route resolves its inputs."""
    torch = pytest.importorskip("torch")
    from tessera import rdna_quant
    from tessera.routed_class_dispatch import RDNA_ROUTE_WIDTHS, _rdna_route_planes, rdna_route

    if rdna_quant.probed_platform_token(0, torch) not in rdna_quant.SUPPORTED_RDNA_ARCHS:
        pytest.skip("requires gfx1151 or gfx1201")
    ext = rd._extension(torch.empty(1, device="cuda"))
    assert ext.route_pack_max_experts == 16383
    names = ("offsets", "flat_sorted", "rw_sorted", "prefixes", "valid", "peak")
    rng = torch.Generator().manual_seed(9)
    checked = 0
    for experts, ids in _route_pack_cases():
        raw = torch.randn(ids.shape, generator=rng)
        raw.view(-1)[::5] = -0.
        specials = torch.tensor([float("nan"), float("inf"), -float("inf"), 1e-6, -3e-5, 1e-40])
        slots = raw.view(-1)[1::7]
        slots.copy_(specials.repeat(slots.numel() // 6 + 1)[:slots.numel()])
        for id_dtype in (torch.int32, torch.int64):
            for w_dtype in (torch.float32, torch.bfloat16, torch.float16):
                if (id_dtype, w_dtype) != (torch.int64, torch.float32) and ids.numel() > 4096:
                    continue
                if id_dtype == torch.int32 and ids.numel() and ids.abs().max() >= 2**31:
                    continue
                i, w = ids.to("cuda", id_dtype), raw.to("cuda", w_dtype)
                got = ext.route_pack(i, w, experts)
                want = _rdna_route_planes(i, w, experts)
                assert got[3].shape == (len(RDNA_ROUTE_WIDTHS), experts + 1)
                for name, a, b in zip(names, got, want):
                    if name == "rw_sorted":
                        a, b = a.view(torch.int32), b.view(torch.int32)
                    assert a.dtype == (torch.int32 if name in ("peak", "rw_sorted") else b.dtype), name
                    assert torch.equal(a.long() if name == "peak" else a, b.long() if name == "peak" else b), (
                        name, experts, ids.shape, id_dtype, w_dtype)
                checked += 1
    assert checked > 500
    for experts, ids in _route_pack_cases():
        if experts > 512 or ids.numel() > 4096:
            continue
        inverse = torch.randperm(experts, generator=rng).int()
        inverse[experts // 3] = experts if experts % 2 else -1
        i, w, inv = ids.to("cuda"), torch.randn(ids.shape, generator=rng).cuda(), inverse.cuda()
        got, want = ext.route_pack(i, w, experts, inv), _rdna_route_planes(i, w, experts, inv)
        same_tables(got, want)
    # The public route resolves lazy negation and layout before the native boundary.
    ids = torch.arange(96, device="cuda").reshape(32, 3) % 7
    weights = torch.randn(3, 32, device="cuda", dtype=torch.bfloat16).t()._neg_view()
    got, want = rd.route(ids, weights, 7), rdna_route(ids.cpu(), weights.cpu(), 7, RDNA_ROUTE_WIDTHS)
    for name in ("offsets", "flat_sorted", "rw_sorted"):
        assert torch.equal(getattr(got, name).cpu(), getattr(want, name)), name
    assert all(torch.equal(got.superblocks(bm).cpu(), want.superblocks(bm)) for bm in got.prefixes)
    # Beyond the native bound, route keeps the torch tables.
    big = rd.route(ids, weights, ext.route_pack_max_experts + 1)
    assert torch.equal(big.flat_sorted.cpu(), want.flat_sorted) and big.offsets.numel() == 16385
    with pytest.raises(GrammarError, match="0 <= expert_ids < 7"):
        rd.route(torch.full((17, 1), 7, device="cuda"), torch.ones(17, 1, device="cuda"), 7)
    ones = torch.ones(ids.shape, device="cuda")
    for args, message in (((ids, ones._neg_view(), 7), "lazy negative"),
                          ((ids, ones.double(), 7), "FP32, BF16 or FP16"),
                          ((ids.t(), ones.t(), 7), "contiguous int32 or int64"),
                          ((ids, ones, 16384), r"\[1, 16383\]")):
        with pytest.raises(RuntimeError, match=message):
            ext.route_pack(*args)


def topk_native_wiring(rd, monkeypatch, widths):
    """On ROCm, topk_route builds every table with one native topk_route_pack call. It checks IDs
    only when an expert_inverse that the caller did not validate could map one out of range."""
    torch = pytest.importorskip("torch")
    from tessera.routed_class_dispatch import _rdna_topk_route_planes

    logits = torch.linspace(-2., 2., 16).reshape(4, 4).bfloat16().t()._neg_view()  # neither contiguous nor resolved
    resolved = logits.contiguous().resolve_neg()
    bias = torch.tensor([.5, -.25, 0., 1.])
    inverse = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
    options = dict(top_k=2, scoring_func="softmax", renormalize=False, routed_scaling_factor=2.5, bias=bias)
    small = _rdna_topk_route_planes(resolved, **options, expert_inverse=inverse)
    big = _rdna_topk_route_planes(resolved.repeat(3, 1), **options, expert_inverse=inverse)  # 24 > 16 routes
    bad = _rdna_topk_route_planes(resolved.repeat(3, 1), **options, expert_inverse=torch.full((4,), 4))
    calls, checks = [], []

    def topk_route_pack(*args, **kwargs):
        calls.append((args, kwargs))
        return small if args[0].shape[0] == 4 else big

    native = SimpleNamespace(topk_route_pack=topk_route_pack, route_pack_max_experts=4)
    monkeypatch.setattr(rd, "_extension", lambda _: native)
    monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setattr(torch.Tensor, "device", property(lambda _: torch.device("cuda", 0)))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch, "_assert_async", lambda valid, message: checks.append(message))
    monkeypatch.setattr(torch.cuda, "device", lambda _: __import__("contextlib").nullcontext())
    capturing = [False]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    for rows, capture in ((logits, False), (resolved.repeat(3, 1), True)):
        capturing[0] = capture
        want = small if rows.shape[0] == 4 else big
        for expert_inverse, want_checks in ((None, 0), (inverse, 1)):
            calls.clear()
            checks.clear()
            routing = rd.topk_route(rows, **options, expert_inverse=expert_inverse)
            assert len(calls) == 1 and len(checks) == want_checks, (capture, expert_inverse)
            (packed, top_k, scoring), kwargs = calls[0]
            assert packed.is_contiguous() and not packed.is_neg() and torch.equal(packed, rows.contiguous().resolve_neg())
            assert (top_k, scoring, kwargs["renormalize"], kwargs["routed_scaling_factor"]) == (2, 1, False, 2.5)
            assert torch.equal(kwargs["bias"], bias)
            assert (kwargs["expert_inverse"] is None) == (expert_inverse is None)
            assert routing.offsets is want[0] and routing.flat_sorted is want[1] and routing.rw_sorted is want[2]
            assert set(routing.prefixes) == widths  # a peak of at most 6 keeps the same widths
    with pytest.raises(TypeError):
        rd.topk_route(logits, **options, expert_inverse=inverse, trusted_inverse=True)
    # An eager route reads the peak, so an inverse that maps out of range raises by name.
    capturing[0] = False
    checks.clear()
    native.topk_route_pack = lambda *args, **kwargs: bad
    with pytest.raises(GrammarError, match="expert_inverse"):
        rd.topk_route(resolved.repeat(3, 1), **options, expert_inverse=inverse)
    assert not checks



def same_tables(got, want):
    """Equal route tables, with rw_sorted compared by FP32 bits and any NaN matching any NaN."""
    torch = pytest.importorskip("torch")
    for name, a, b in zip(("offsets", "flat_sorted", "rw_sorted", "prefixes", "valid", "peak"), got, want):
        if name == "rw_sorted":
            nan = a.isnan()
            assert torch.equal(nan, b.isnan()), name
            a, b = a.masked_fill(nan, 0).view(torch.int32), b.masked_fill(nan, 0).view(torch.int32)
        assert torch.equal(a.long(), b.long()), name


def topk_matches_reference(rd):
    """topk_route_pack equals _rdna_topk_route_planes on the device, on both the fused and the split path."""
    torch = pytest.importorskip("torch")
    from tessera import rdna_quant
    from tessera.routed_class_dispatch import RDNA_ROUTE_SCORES, _rdna_topk_route_planes

    if rdna_quant.probed_platform_token(0, torch) not in rdna_quant.SUPPORTED_RDNA_ARCHS:
        pytest.skip("requires gfx1151 or gfx1201")
    ext = rd._extension(torch.empty(1, device="cuda"))
    for tokens in (1, 64):  # Fused and split selection.
        for score, row, bias in ((0, [-100., -101.], None), (1, [0., -200., -201.], [0., 2., 2.])):
            logits = torch.tensor(row, device="cuda").repeat(tokens, 1)
            correction = None if bias is None else torch.tensor(bias, device="cuda")
            for k in (1, 2):
                got = ext.topk_route_pack(logits, k, score, True, 1., correction)
                weights = got[2][got[1].long().argsort()].view(tokens, k)
                assert weights.isfinite().all()
                torch.testing.assert_close(weights.sum(1), torch.ones(tokens, device="cuda"))
                expected = torch.tensor([0., -1.], device="cuda")[:k].softmax(0)
                torch.testing.assert_close(weights, expected.expand_as(weights))
    rng = torch.Generator().manual_seed(2492)
    checked = 0
    for experts, top_k, token_counts in ((1, 1, (0, 3)), (5, 5, (4,)), (32, 4, (1, 4, 8, 32, 64, 2725, 2726)),
                                         (33, 8, (9,)), (64, 6, (33,)), (128, 8, (32,)), (300, 16, (5,)),
                                         (16383, 16, (2,))):
        for tokens in token_counts:
            raw = torch.randn(tokens, experts, generator=rng)
            raw.view(-1)[::7] = raw.view(-1)[::7].round()  # exact ties
            raw.view(-1)[1::11] = -0.
            bias = torch.randn(experts, generator=rng) / 8
            perm = torch.randperm(experts, generator=rng).int()
            bad = perm.clone()
            bad[experts // 2] = experts
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                for scoring in RDNA_ROUTE_SCORES:
                    for options in (dict(renormalize=True, routed_scaling_factor=1.),
                                    dict(renormalize=False, routed_scaling_factor=2.5, bias=bias.cuda()),
                                    dict(renormalize=True, routed_scaling_factor=2.5, bias=bias.cuda(),
                                         expert_inverse=perm.cuda()),
                                    dict(renormalize=True, routed_scaling_factor=1., expert_inverse=bad.cuda())):
                        logits = raw.to("cuda", dtype)
                        got = ext.topk_route_pack(logits, top_k, RDNA_ROUTE_SCORES[scoring], **options)
                        want = _rdna_topk_route_planes(logits, top_k=top_k, scoring_func=scoring, **options)
                        same_tables(got, want)
                        checked += 1
    assert checked > 300
    ones = torch.ones(4, 8, device="cuda")
    for args, message in (((ones._neg_view(), 2, 0, True, 1.), "lazy negative|contiguous"),
                          ((ones.double(), 2, 0, True, 1.), "FP32, BF16 or FP16"),
                          ((ones, 9, 0, True, 1.), "top_k"), ((ones, 17, 0, True, 1.), "top_k"),
                          ((ones, 2, 2, True, 1.), "scoring"),
                          ((ones, 2, 0, True, float("nan")), "routed_scaling_factor"),
                          ((ones, 2, 0, True, float("inf")), "routed_scaling_factor"),
                          ((ones, 2, 0, True, float("-inf")), "routed_scaling_factor"),
                          ((ones, 2, 0, True, 1e39), "routed_scaling_factor"),
                          ((ones, 2, 0, True, -1e39), "routed_scaling_factor")):
        with pytest.raises(RuntimeError, match=message):
            ext.topk_route_pack(*args)
    with pytest.raises(RuntimeError, match="bias"):
        ext.topk_route_pack(ones, 2, 0, True, 1., ones[0].half())
    with pytest.raises(RuntimeError, match="expert_inverse"):
        ext.topk_route_pack(ones, 2, 0, True, 1., None, torch.arange(8, device="cuda"))
