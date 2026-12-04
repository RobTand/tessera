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
