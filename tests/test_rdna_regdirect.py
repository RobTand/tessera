"""The Wave32 packer, independent window replay and native build boundary."""
import ctypes
from dataclasses import fields
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

import _rdna_route_checks
from _rdna_gate_up_sweep import GATE_UP_BATCHES
from _rdna_wmma_bounds import negative_zero_mask, wmma_bounds

torch = pytest.importorskip("torch")
from tessera.decode import replay_window
from tessera.errors import GrammarError
from tessera.wire import pack_body, unpack_body


def sample(steps, projections, rows, window):
    rng = torch.Generator().manual_seed(7521)
    rates = tuple(r for r in steps for _ in range(16))
    codes = torch.stack([torch.randint(1 << r, (projections, rows), generator=rng) for r in rates], -1)
    start = torch.randint(1, 1 << window, (projections, len(rates)), generator=rng)
    tables = torch.randint(256, (projections, 1 << window), dtype=torch.uint8, generator=rng)
    return codes, start, tables, rates


@pytest.mark.parametrize("window", range(10, 15))
@pytest.mark.parametrize("group,projections", [("down", 1), ("gate_up", 2)])
def test_disk_and_wave32_coordinates(window, group, projections):
    from tessera.rdna_fragment_wire import decode_rdna_fragment, repack_fragment

    steps = (8, 3, 4, 1, 7, 4, 2, 6, 5)
    rows = 139
    codes, start, tables, rates = sample(steps, projections, rows, window)
    planes = [pack_body(c, rates) for c in codes]
    wire = repack_fragment(planes, rates, rows=rows, cols=len(rates), projection_group=group,
                           window_bits=window, initial_state=torch.zeros_like(start), start_state=start)
    decoded = decode_rdna_fragment(wire, tables)
    shared = decode_rdna_fragment(wire, tables[:1])
    order = sorted(range(len(steps)), key=steps.__getitem__)
    assert wire.kperm.tolist() == [order]
    assert wire.rate_offsets[0].diff().tolist() == [steps[i] for i in order]
    stride = sum(steps) * 32
    assert wire.expert_offsets.tolist() == [0, 3 * projections * stride]
    assert decoded.shape == (1, projections, rows, len(rates))
    for p, plane in enumerate(planes):
        body = unpack_body(plane, rates, rows, device="cpu")
        for s, g in enumerate(order):
            r, columns = steps[g], slice(g * 16, (g + 1) * 16)
            states = replay_window(body[:, columns], window, r, start[p, columns])
            assert torch.equal(decoded[0, p, :, columns], tables[p][states])
            assert torch.equal(shared[0, p, :, columns], tables[0][states])
            assert torch.equal(wire.seeds[0, 0, p, s, 0], start[p, columns])
            # Read a physical dword without using the CPU decoder or its bit extractor.
            for t, b, u, h, j in [(0, 3, 8, 1, 7), (1, 1, 15, 0, 2), (2, 0, 10, 1, 5)]:
                base = (t * projections + p) * stride + 32 * sum(steps[i] for i in order[:s])
                lane = u + 16 * h
                stream = sum((int(wire.words[base + q * 32 + lane]) & 0xffffffff) << (32 * q)
                             for q in range(r))
                assert (stream >> ((8 * b + j) * r)) & ((1 << r) - 1) == body[t * 64 + b * 16 + u, g * 16 + h * 8 + j]
    assert wire.seeds.nbytes == 32 * projections * len(steps)
    assert wire.residency_bytes() == (4 * 3 * projections * stride + wire.seeds.nbytes
                                      + 4 * (2 * len(steps) + 1) + 16)
    assert wire.residency_bytes() == sum(t.nbytes for f in fields(wire)
                                         if isinstance(t := getattr(wire, f.name), torch.Tensor))


@pytest.mark.parametrize("window", range(10, 15))
def test_tile_rows_preserves_every_window_state(window):
    from tessera.rdna_fragment_wire import decode_rdna_fragment, repack_codes

    steps = (8, 3, 4, 1, 7, 2, 6, 5)
    codes, start, _, rates = sample(steps, 2, 192, window)
    wire = repack_codes(codes, rates, projection_group="gate_up", window_bits=window, initial_state=start)
    states = torch.stack([torch.cat([replay_window(body, window, r, seed)
                          for r, body, seed in zip(steps, plane.split(16, -1), initial.split(16))], -1)
                          for plane, initial in zip(codes, start)])
    table = torch.arange(1 << window)
    for tiles, shape in (([0, 1], (1, 1)), ([0], (1, 1)), ([2, 0], (2, 4)), ([1], (1, 4))):
        sub = wire.tile_rows(tiles)
        s, waves = shape
        assert sub.seeds.shape == (1, s, 2, len(steps), waves, 16)
        want = states.reshape(2, 3, 64, -1)[:, tiles].flatten(1, 2)
        for shift in (0, 8):
            assert torch.equal(decode_rdna_fragment(sub, (table >> shift).byte())[0], (want >> shift).byte())
        if waves == 4:
            before = torch.cat((start[:, None], states[:, :-1]), 1)[:, ::16]
            expected = before.reshape(2, 3, 4, len(steps), 16)[:, tiles].permute(1, 0, 3, 2, 4)
            assert torch.equal(sub.seeds[0], expected[:, :, wire.kperm[0].long()])
            assert torch.equal(sub.tile_rows([0]).seeds, sub.seeds[:, :1])


@pytest.mark.parametrize("rows", [1, 16, 63, 64, 65])
def test_experts_with_different_strides_and_initial_states(rows):
    from tessera.rdna_fragment_wire import decode_rdna_fragment, repack_codes
    from tessera.rdna_regdirect import resident_bytes

    cases = [sample(steps, 1, rows, 12) for steps in [(1, 1), (8, 3)]]
    codes, starts, tables, rates = zip(*cases)
    wire = repack_codes(torch.stack(codes), rates, projection_group="down", window_bits=12,
                        initial_state=torch.stack(starts))
    assert wire.seeds.shape == (2, 1, 1, 2, 1, 16)
    decoded = decode_rdna_fragment(wire, torch.stack(tables))
    shared_table = tables[0][0]
    shared = decode_rdna_fragment(wire, shared_table.expand(2, 1, -1))
    for te in (0, 1, 2):
        assert resident_bytes(rows, rates, projection_group="down", window_bits=12,
                              table_experts=te, tables_per_expert=1) == (
            wire.residency_bytes() + te * shared_table.nbytes + 4 * len(cases) * rows)
    for e, (body, start, tab, schedule) in enumerate(cases):
        for k in (0, 16):
            cols = slice(k, k + 16)
            states = replay_window(body[0, :, cols], 12, schedule[k], start[0, cols])
            assert torch.equal(decoded[e, 0, :, cols], tab[0, states])
            assert torch.equal(shared[e, 0, :, cols], shared_table[states])


@pytest.mark.parametrize("change,error", [("rate", "rate"), ("mixed", "16"), ("window", "window"),
                                          ("start", "state"), ("code", "code")])
def test_repack_refusals(change, error):
    from tessera.rdna_fragment_wire import repack_codes

    body, start, _, rates = sample((2,), 1, 17, 10)
    if change == "rate":
        rates = (9,) * 16
    elif change == "mixed":
        rates = (1,) + rates[1:]
    elif change == "start":
        start[0, 0] = 1024
    elif change == "code":
        body[0, 0, 0] = 4
    with pytest.raises(GrammarError, match=error):
        repack_codes(body, rates, projection_group="down", window_bits=9 if change == "window" else 10,
                     start_state=start)


@pytest.fixture(scope="session")
def host_oracle(tmp_path_factory):
    root = Path(__file__).resolve().parents[1]
    so = tmp_path_factory.mktemp("rdna") / "host.so"
    subprocess.run([os.environ.get("CXX", "c++"), "-x", "c++", "-std=c++17", "-O2", "-shared", "-fPIC",
                    "-I", root / "src/tessera/serving/csrc", root / "tests/csrc/test_rdna_regdirect.hip",
                    "-o", so], check=True)
    lib = ctypes.CDLL(str(so))
    lib.rdna_launch_checks.restype = ctypes.c_int
    lib.rdna_launch_checks.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.rdna_lds_bytes.restype = ctypes.c_int
    lib.rdna_lds_bytes.argtypes = [ctypes.c_int] * 4
    lib.rdna_window_checks.restype = ctypes.c_int
    lib.rdna_window_checks.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    return lib


def test_native_ue8m0_bits(host_oracle):
    from tessera.wire import mx_scales_from_plane

    decode = host_oracle.rdna_mx_bits
    decode.restype = ctypes.c_uint32
    assert [decode(b) for b in range(255)] == mx_scales_from_plane(torch.arange(255, dtype=torch.uint8)).view(torch.int32).tolist()
    assert decode(255) == 0x7fc00000


def test_packed_windows_match_the_closed_form(host_oracle):
    report = ctypes.create_string_buffer(4096)
    assert host_oracle.rdna_window_checks(report, len(report)) == 0, report.value.decode()


def test_lds_budget(host_oracle):
    from tessera.rdna_regdirect import lds_bytes, resident_bytes

    with pytest.raises(TypeError, match="arch"):
        lds_bytes(14, 1)
    for window in range(10, 15):
        for tables in (1, 2):
            for arch in ("gfx1201", "gfx1151"):
                for dump in (False, True):
                    py_bytes = lds_bytes(window, tables, arch=arch, dump=dump)
                    cpp_bytes = host_oracle.rdna_lds_bytes(window, tables, int(arch == "gfx1151"), int(dump))
                    assert py_bytes == cpp_bytes
            assert lds_bytes(window, tables, arch="gfx1201") == tables * 2 ** window
            assert lds_bytes(window, tables, arch="gfx1151", dump=True) == tables * 2 ** window
            half = tables * 2 ** (window + 1)
            blocks = min(8, 2 * (65536 // half))
            keep_lut = min(8, 2 * (65536 // (half + 512))) == blocks
            assert lds_bytes(window, tables, arch="gfx1151") == half + 512 * keep_lut
    with pytest.raises(GrammarError, match="integer"):
        resident_bytes(1.5, (4,) * 16, projection_group="down", window_bits=12)
    with pytest.raises(GrammarError, match="tables"):
        lds_bytes(14, 1.0, arch="gfx1201")

    report = ctypes.create_string_buffer(4096)
    failures = host_oracle.rdna_launch_checks(report, len(report))
    assert failures == 0, report.value.decode()


def test_build_refusals(monkeypatch):
    from tessera import rdna_regdirect as rd

    cpu = torch.empty(1)
    monkeypatch.setenv("TESSERA_LOAD_BUILT", "")
    with pytest.raises(RuntimeError, match="tessera_rdna_regdirect: TESSERA_LOAD_BUILT"):
        rd._extension(cpu)
    monkeypatch.delenv("TESSERA_LOAD_BUILT")
    with pytest.raises(ValueError, match="ROCm"):
        rd._extension(cpu)
    monkeypatch.setattr(torch.version, "hip", "7.1")
    monkeypatch.setattr(rd.rdna_quant, "probed_platform_token", lambda device, torch: "gfx1100")
    with pytest.raises(ValueError, match="gfx1151.*gfx1201.*gfx1100"):
        rd._extension(SimpleNamespace(is_cuda=True, device="cuda:0"))


def test_read_only_source_staging(monkeypatch, tmp_path):
    from tessera import rdna_regdirect as rd
    from _rdna_staging_check import assert_stages_and_hashes_transitive_includes

    assert_stages_and_hashes_transitive_includes(rd, monkeypatch, tmp_path)


@pytest.mark.parametrize("limit", [float("nan"), -float("inf"), 0., -1.])
def test_rejects_invalid_limit(monkeypatch, limit):
    from tessera import rdna_regdirect as rd
    from tessera.rdna_fragment_wire import repack_codes

    body, _, table, rates = sample((4,), 2, 1, 10)
    wire = repack_codes(body, rates, projection_group="gate_up", window_bits=10)
    monkeypatch.setattr(rd, "_extension", lambda x: SimpleNamespace(run=lambda *args: None))
    with pytest.raises(GrammarError, match="swiglu_limit"):
        rd.forward(wire, table, torch.ones(1, 2, 1), torch.zeros(1, 16, dtype=torch.uint8),
                   torch.ones(1), limit=limit)


def reference_swiglu(gate, up, limit):
    # Evaluate exp on the same GPU as the kernel. The dot products come from CPU window replay.
    gate = gate.to("cuda", dtype=torch.float32).clamp(max=limit)
    up = up.to("cuda", dtype=torch.float32).clamp(-limit, limit)
    return ((gate / (1 + (-gate).exp())) * up).bfloat16().cpu()


def dot_products(a, b, arch):
    dot = a @ b
    if arch != "gfx1151":
        return dot, None
    return dot, (a.abs() @ b.abs(), negative_zero_mask(a, b), a.shape[-1])


def raw_reference(products, splits):
    """Use the same FP32 bounds that the standalone HIP atom probe checks on silicon."""
    dot, model = products
    if model is None:
        return (dot,)
    return dot, *wmma_bounds("gfx1151", dot, *model, splits)


def projection_reference(raw, sa, sw, *, limit=None, weight=1.):
    dot, *bounds = raw
    scaled = (dot * sa) * sw
    want = ((scaled[0] * weight).bfloat16() if limit is None else
            reference_swiglu(*scaled.bfloat16(), limit))
    if not bounds:
        return (want,)
    ends = (torch.stack(bounds) * sa) * sw
    if limit is None:
        bounds = (ends[:, 0] * weight).bfloat16()
    else:
        # Bound numerator, positive denominator and up independently across the two endpoints.
        ends = ends.bfloat16().cuda().float()
        gate = ends[:, 0].clamp(max=limit)
        up = ends[:, 1].clamp(-limit, limit)
        bounds = ((gate[:, None, None] / (1 + (-gate[None, :, None]).exp())) * up[None, None, :])
        bounds = bounds.flatten(0, 2).bfloat16().cpu()
    return want, bounds.amin(0), bounds.amax(0)


class Comparisons:
    def __init__(self):
        self.counts = dict(exact_comparisons=0, banded_comparisons=0, peak_fp32_ulps=0, peak_bf16_ulps=0)

    def check(self, got, want, *bounds):
        got = got.cpu()
        assert got.shape == want.shape and got.dtype == want.dtype
        word = {torch.bfloat16: torch.int16, torch.float32: torch.int32, torch.uint8: torch.uint8}[got.dtype]
        actual, expected = got.view(word), want.view(word)
        different = actual != expected
        count = int(different.sum())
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
            key = "peak_fp32_ulps" if got.dtype == torch.float32 else "peak_bf16_ulps"
            self.counts[key] = max(self.counts[key], peak)
        self.counts["exact_comparisons"] += got.numel() - count
        self.counts["banded_comparisons"] += count


@pytest.fixture
def comparisons(request, capsys):
    comparisons = Comparisons()
    yield comparisons
    counts = comparisons.counts
    request.node.user_properties.extend(counts.items())
    with capsys.disabled():
        print(request.node.name, *(f"{k}={v}" for k, v in counts.items()))


def test_cancelling_wmma_residual():
    # Columns exercise cancellation, a negative zero term, a positive dot and zero mass.
    a = torch.zeros(1, 16)
    a[0, :2] = 1
    b = torch.zeros(16, 4)
    b[:3] = torch.tensor([[1, 1, 1, -0.], [-1, 0, 0, 0], [0, -1, 0, 0]])
    products = dot_products(a, b, "gfx1151")
    want, lo, hi = raw_reference(products, 1)
    assert products[1][1].tolist() == [[False, True, False, True]]
    up = torch.nextafter(want, torch.full_like(want, float("inf")))
    probe = torch.tensor([[-2.**-24, up[0, 1], 1., 0.]])
    check = Comparisons()
    check.check(probe, want, lo, hi)
    assert check.counts["banded_comparisons"] == check.counts["exact_comparisons"] == 2
    assert hi[0, 1] == up[0, 1] and torch.equal(lo[0, 2:], hi[0, 2:])
    with pytest.raises(AssertionError):
        check.check(probe, *raw_reference(dot_products(a, b, "gfx1201"), 1))
    for i in range(4):
        bad = probe.clone()
        bad[0, i] = torch.nextafter(hi[0, i], torch.tensor(float("inf")))
        with pytest.raises(AssertionError):
            check.check(bad, want, lo, hi)
    # The same repeated products have a shorter WMMA accumulation chain with four slices.
    long = dot_products(a.repeat(1, 4), b.repeat(4, 1), "gfx1151")
    assert raw_reference(long, 4)[2][0, 0] < raw_reference(long, 1)[2][0, 0]


@pytest.mark.parametrize("counts,single,paired", [
    ([8] * 8, (16, 16), (8, 8)), ([16] * 8, (16, 16), (16, 16)),
    ([0] * 4 + [32] * 4, (32, 32), (32, 16)), ([0] * 6 + [64] * 2, (64, 32), (32, 16)),
    ([0, 0, 65, 0, 0, 0, 0, 0], (64, 32), (32, 16)),
])
def test_route_width_uses_live_expert_counts(monkeypatch, counts, single, paired):
    from tessera import rdna_regdirect as rd
    from tessera.rdna_fragment_wire import repack_codes

    ids = torch.repeat_interleave(torch.arange(8), torch.tensor(counts))[:, None]
    routing = rd.route(ids, torch.ones_like(ids).float(), 8)
    calls = []
    monkeypatch.setattr(rd, "_extension", lambda _: SimpleNamespace(run=lambda *args: calls.append(args)))
    for p, group in ((1, "down"), (2, "gate_up")):
        w = repack_codes(torch.zeros(8, p, 1, 16, dtype=torch.uint8), (1,) * 16,
                         projection_group=group, window_bits=10)
        x, scale = torch.zeros(ids.numel(), 16, dtype=torch.uint8), torch.ones(ids.numel())
        for widths, residual in ((single, {}), (paired, dict(x_lo=x, a_scale_lo=scale))):
            rd.forward(w, torch.zeros(1024, dtype=torch.uint8), torch.ones(8, p, 1), x, scale,
                       routing=routing, **residual)
            width = widths[p - 1]
            assert calls[-1][-1] == width
            tiles = torch.tensor([0, *((n + width - 1) // width for n in counts)])
            assert torch.equal(calls[-1][2][2], tiles.cumsum(0))


@pytest.mark.parametrize("bad", [-1, 8])
def test_route_rejects_bad_expert_id(bad):
    from tessera import rdna_regdirect as rd
    with pytest.raises(GrammarError, match="expert_ids.*8"):
        rd.route(torch.tensor([[7, bad]]), torch.ones(1, 2), 8)


def test_route_rejects_narrow_ids_before_sentinel():
    from tessera import rdna_regdirect as rd
    with pytest.raises(GrammarError, match="expert_ids must be int32 or int64"):
        rd.route(torch.tensor([[0]], dtype=torch.int8), torch.ones(1, 1), 128)


@pytest.mark.parametrize("peak,prefixes,paired_down,paired_gate", [
    (8, (8, 16), 8, 8), (9, (16,), 16, 16), (17, (16, 32), 32, 16), (33, (16, 32, 64), 32, 16),
])
@pytest.mark.parametrize("capture", [False, True], ids=["eager", "capture"])
def test_route_eager_and_capture_widths(monkeypatch, capture, peak, prefixes, paired_down, paired_gate):
    from tessera import rdna_regdirect as rd

    with torch.inference_mode():
        ids = (torch.full((8 * peak,), 7) if capture else torch.arange(8 * peak) % 8)[:, None]
        weights = torch.ones_like(ids).float()
    if capture:
        # Run the real sort, count and prefix ops on CPU while exercising the CUDA capture branch.
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        monkeypatch.setattr(torch.Tensor, "item", lambda _: pytest.fail("route read a scalar during capture"))
    routing = rd.route(ids, weights, 8)
    assert tuple(routing.prefixes) == prefixes
    assert routing.offsets.tolist() == ([0] * 8 if capture else list(range(0, 8 * peak, peak))) + [8 * peak]
    assert rd._routed_bm(routing, 1, paired=True) == paired_down
    assert rd._routed_bm(routing, 2, paired=True) == paired_gate


def test_route_builds_tables_with_one_native_pack_on_rocm(monkeypatch):
    from tessera import rdna_regdirect as rd

    _rdna_route_checks.native_pack_wiring(rd, monkeypatch, {8, 16})


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires a ROCm device")
def test_route_pack_matches_torch_tables():
    from tessera import rdna_regdirect as rd

    _rdna_route_checks.matches_torch_tables(rd)


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires a ROCm device")
@pytest.mark.parametrize("routes", [12, 64])
def test_route_pack_graph_replays_new_ids(routes):
    from tessera import rdna_regdirect as rd
    from tessera.routed_class_dispatch import _rdna_route_planes

    if rd.rdna_quant.probed_platform_token(0, torch) not in rd.rdna_quant.SUPPORTED_RDNA_ARCHS:
        pytest.skip("requires gfx1151 or gfx1201")
    ids = torch.zeros((routes // 4, 4), dtype=torch.int64, device="cuda")
    weights = torch.linspace(-2., 2., routes, device="cuda", dtype=torch.bfloat16).reshape_as(ids)
    rd.route(ids, weights, 32)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        index = rd.route(ids, weights, 32)
    for current in (torch.arange(routes) % 32, torch.full((routes,), 31), torch.arange(routes).flip(0) % 5):
        ids.copy_(current.reshape_as(ids))
        graph.replay()
        want = _rdna_route_planes(ids, weights, 32)
        assert torch.equal(index.offsets, want[0]) and torch.equal(index.flat_sorted, want[1])
        assert torch.equal(index.rw_sorted, want[2])
        assert all(torch.equal(index.superblocks(bm), want[3][r]) for r, bm in enumerate((8, 16, 32, 64))
                   if bm in index.prefixes)


def test_topk_route_builds_tables_with_one_native_launch_on_rocm(monkeypatch):
    from tessera import rdna_regdirect as rd

    _rdna_route_checks.topk_native_wiring(rd, monkeypatch, {8, 16})


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires a ROCm device")
def test_topk_route_pack_matches_reference():
    from tessera import rdna_regdirect as rd

    _rdna_route_checks.topk_matches_reference(rd)


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires a ROCm device")
@pytest.mark.parametrize("tokens", [3, 32])
def test_topk_route_graph_replays_new_logits(tokens):
    from tessera import rdna_regdirect as rd
    from tessera.routed_class_dispatch import _rdna_topk_route_planes

    if rd.rdna_quant.probed_platform_token(0, torch) not in rd.rdna_quant.SUPPORTED_RDNA_ARCHS:
        pytest.skip("requires gfx1151 or gfx1201")
    logits = torch.zeros(tokens, 32, device="cuda", dtype=torch.bfloat16)
    bias = torch.linspace(-.25, .25, 32, device="cuda")
    rd.topk_route(logits, top_k=4, bias=bias, routed_scaling_factor=2.5)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        index = rd.topk_route(logits, top_k=4, bias=bias, routed_scaling_factor=2.5)
    rng = torch.Generator().manual_seed(tokens)
    for _ in range(3):
        logits.copy_(torch.randn(logits.shape, generator=rng))
        graph.replay()
        want = _rdna_topk_route_planes(logits, top_k=4, bias=bias, routed_scaling_factor=2.5)
        assert torch.equal(index.offsets, want[0]) and torch.equal(index.flat_sorted, want[1])
        assert torch.equal(index.rw_sorted.view(torch.int32), want[2].view(torch.int32))
        assert all(torch.equal(index.superblocks(bm), want[3][r]) for r, bm in enumerate((8, 16, 32, 64))
                   if bm in index.prefixes)


def _naive_topk(logits, top_k, scoring_func="sigmoid", renormalize=True, routed_scaling_factor=1., bias=None):
    """Per-token oracle: rank experts by (is a number, score, -expert), as Python compares tuples."""
    ids, weights = [], []
    for row in logits.float():
        if scoring_func == "softmax":
            ex = torch.exp(row - row.max())
            lanes = [torch.tensor(0.)] * 32
            for e, value in enumerate(ex):
                lanes[e % 32] = lanes[e % 32] + value
            for d in (16, 8, 4, 2, 1):
                lanes = [lanes[lane] + lanes[lane ^ d] for lane in range(32)]
            score = ex / lanes[0]
        else:
            score = 1 / (1 + torch.exp(-row))
        select = score if bias is None else score + bias
        rank = sorted(range(row.numel()), reverse=True, key=lambda e: (
            not select[e].isnan(), 0. if select[e].isnan() else float(select[e]), -e))[:top_k]
        chosen = score[rank]
        if renormalize:
            total = torch.tensor(0.)
            for value in chosen:
                total = total + value
            chosen = chosen / total
        if routed_scaling_factor != 1:
            chosen = chosen * torch.tensor(routed_scaling_factor)
        ids.append(rank)
        weights.append(chosen)
    if not ids:
        return torch.empty(0, top_k, dtype=torch.long), torch.empty(0, top_k)
    return torch.tensor(ids), torch.stack(weights)


def _route_ids(planes):
    """Undo the sort: the bin and the weight of every flat route."""
    offsets, flat, rw = planes[:3]
    bins = torch.repeat_interleave(torch.arange(offsets.numel()), torch.diff(offsets, append=torch.tensor([flat.numel()])))
    ids, weights = torch.empty_like(bins), torch.empty_like(rw)
    ids[flat.long()], weights[flat.long()] = bins, rw
    return ids, weights


@pytest.mark.parametrize("scoring_func", ["sigmoid", "softmax"])
def test_topk_route_planes_match_a_per_token_oracle(scoring_func):
    from tessera.routed_class_dispatch import _rdna_route_planes, _rdna_topk_route_planes

    rng = torch.Generator().manual_seed(2492)
    specials = torch.tensor([float("nan"), -float("inf"), float("inf")])
    empty = torch.empty(0, 33)
    ids, weights = _naive_topk(empty, 8, scoring_func)
    _rdna_route_checks.same_tables(_rdna_topk_route_planes(empty, top_k=8, scoring_func=scoring_func),
                                   _rdna_route_planes(ids, weights, 33))
    checked = 0
    for experts, top_k in ((1, 1), (5, 5), (33, 8), (64, 16)):
        raw = torch.randn(9, experts, generator=rng)
        raw.view(-1)[::3] = raw.view(-1)[::3].round()  # exact ties
        raw.view(-1)[1::5] = -0.
        slots = raw.view(-1)[2::7]
        slots.copy_(specials.repeat(slots.numel())[:slots.numel()])
        raw[0] = float("nan")  # a token with no number
        bias = torch.randn(experts, generator=rng) / 8
        perm = torch.randperm(experts, generator=rng).int()
        bad = perm.clone()
        bad[-1] = -1
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            logits = raw.to(dtype)
            for options in (dict(), dict(renormalize=False, routed_scaling_factor=2.5, bias=bias),
                            dict(routed_scaling_factor=2.5, bias=bias)):
                ids, weights = _naive_topk(logits, top_k, scoring_func, **options)
                for inverse in (None, perm, bad):
                    got = _rdna_topk_route_planes(logits, top_k=top_k, scoring_func=scoring_func,
                                                  expert_inverse=inverse, **options)
                    _rdna_route_checks.same_tables(got, _rdna_route_planes(ids, weights, experts, inverse))
                    checked += 1
    assert checked == 108


def test_grouped_sigmoid_bias_keeps_fp32_before_selection():
    from tessera.routed_class_dispatch import _rdna_topk_route_planes

    logits = torch.tensor([[0., 2. ** -8]], dtype=torch.bfloat16)
    bias = torch.tensor([2. ** -11, 0.])
    assert (logits.sigmoid() + bias).argmax().item() == 0
    assert (logits.float().sigmoid() + bias).argmax().item() == 1
    ids, _ = _route_ids(_rdna_topk_route_planes(logits, top_k=1, bias=bias))
    assert ids.tolist() == [1]


def test_topk_route_planes_select_numbers_then_score_then_lower_expert():
    from tessera.routed_class_dispatch import _rdna_topk_route_planes

    nan, inf = float("nan"), float("inf")
    logits = torch.tensor([[0., -0., 1., 1.], [nan, -inf, nan, 0.], [nan, nan, nan, nan]])
    ids, weights = _route_ids(_rdna_topk_route_planes(logits, top_k=3, renormalize=False))
    assert ids.reshape(3, 3).tolist() == [[2, 3, 0], [3, 1, 0], [0, 1, 2]]
    assert weights[3:5].tolist() == [.5, 0.] and weights[6:].isnan().all()
    # The bias moves the selection, never the weights.
    flat = torch.zeros(1, 4)
    bias = torch.tensor([0., .1, 0., .2])
    for renormalize, scale, weight in ((False, 1., .5), (True, 1., .5), (True, 2.5, 1.25)):
        ids, weights = _route_ids(_rdna_topk_route_planes(flat, top_k=2, bias=bias, renormalize=renormalize,
                                                          routed_scaling_factor=scale))
        assert ids.tolist() == [3, 1] and weights.tolist() == [weight, weight]


@pytest.mark.parametrize("experts, options, message", [
    (4, dict(top_k=0), "top_k"), (4, dict(top_k=5), "top_k"), (32, dict(top_k=17), "top_k"),
    (4, dict(top_k=True), "top_k"), (4, dict(top_k=2, scoring_func="relu"), "scoring_func"),
    (4, dict(top_k=2, bias=torch.zeros(4, dtype=torch.float16)), "bias"),
    (4, dict(top_k=2, bias=torch.zeros(3)), "bias"),
    (4, dict(top_k=2, expert_inverse=torch.arange(4)), "expert_inverse"),
])
def test_topk_route_refuses_by_name(experts, options, message):
    from tessera import rdna_regdirect as rd

    with pytest.raises(GrammarError, match=message):
        rd.topk_route(torch.zeros(3, experts), **options)
    for logits in (torch.zeros(3, 4, dtype=torch.int32), torch.zeros(3, 4, 1), torch.zeros(3, 0)):
        with pytest.raises(GrammarError, match="router_logits"):
            rd.topk_route(logits, top_k=1)


def test_route_maps_expert_inverse_inside_the_sort():
    from tessera import rdna_regdirect as rd
    from tessera.routed_class_dispatch import RDNA_ROUTE_WIDTHS, rdna_route

    ids = torch.tensor([[0, 3], [2, 1], [3, 3]])
    weights = torch.linspace(-1., 1., 6).reshape(3, 2)
    inverse = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
    got = rd.route(ids, weights, 4, expert_inverse=inverse)
    want = rdna_route(inverse.long()[ids], weights, 4, RDNA_ROUTE_WIDTHS)
    for name in ("offsets", "flat_sorted", "rw_sorted"):
        assert torch.equal(getattr(got, name), getattr(want, name)), name
    with pytest.raises(GrammarError, match="expert_inverse"):
        rd.route(ids, weights, 4, expert_inverse=torch.tensor([2, 0, 4, 1], dtype=torch.int32))
    with pytest.raises(GrammarError, match="expert_inverse"):
        rd.route(ids, weights, 4, expert_inverse=inverse.long())


@pytest.mark.parametrize("field", ["x", "a_scale", "w_scale", "routed", "shared"])
def test_dtype_refusal_precedes_jit(monkeypatch, field):
    from tessera import rdna_regdirect as rd
    monkeypatch.setattr(rd, "_extension", lambda _: pytest.fail("JIT before dtype validation"))
    with pytest.raises(GrammarError, match=field):
        if field in ("routed", "shared"):
            rd.token_sum(torch.ones(1, 1, dtype=torch.float32 if field == "routed" else torch.bfloat16), 1,
                         shared=torch.ones(1, 1) if field == "shared" else None)
        else:
            rd.forward(None, None, torch.ones(1, dtype=torch.int32 if field == "w_scale" else torch.float32),
                       torch.ones(1, 16, dtype=torch.float32 if field == "x" else torch.uint8),
                       torch.ones(1, dtype=torch.int32 if field == "a_scale" else torch.float32))


@pytest.mark.parametrize("field", ["x", "x_lo", "a_scale", "a_scale_lo", "w_scale", "rw_sorted", "routed", "shared"])
def test_lazy_negative_input_reaches_native_as_physical_bytes(monkeypatch, field):
    from dataclasses import replace
    from tessera import rdna_regdirect as rd
    from tessera.rdna_fragment_wire import repack_codes

    calls = []
    monkeypatch.setattr(rd, "_extension", lambda _: SimpleNamespace(
        run=lambda *args: calls.append(args), reduce=lambda *args: calls.append(args)))
    if field in ("routed", "shared"):
        args = {name: torch.tensor([[1., -0.]], dtype=torch.bfloat16) for name in ("routed", "shared")}
        source = args[field]
        args[field] = source._neg_view()
        rd.token_sum(**args, top_k=1)
        actual = calls[0][0] if field == "routed" else calls[0][1][0]
    else:
        wire = repack_codes(torch.zeros(1, 1, 1, 16, dtype=torch.uint8), [1] * 16,
                            projection_group="down", window_bits=10)
        q = torch.tensor([[1., -0.] * 8]).to(torch.float8_e4m3fn)
        args = dict(x=q, x_lo=q, a_scale=torch.ones(1), a_scale_lo=torch.ones(1), w_scale=torch.ones(1, 1, 1))
        routing = rd.route(torch.zeros(1, 1, dtype=torch.int64), torch.ones(1, 1), 1)
        if field == "rw_sorted":
            source = routing.rw_sorted
            routing = replace(routing, rw_sorted=source._neg_view())
        else:
            source = args[field]
            args[field] = source._neg_view()
        rd.forward(wire, torch.zeros(1024, dtype=torch.uint8), **args, routing=routing)
        actual = calls[0][2][-1] if field == "rw_sorted" else dict(zip(
            ("x", "a_scale", "w_scale", "x_lo", "a_scale_lo"), calls[0][1]))[field]
    assert not actual.is_neg()
    if source.dtype == torch.float8_e4m3fn:
        expected = source.view(torch.uint8) ^ 0x80
    else:
        expected = (-source).view(torch.uint8)
    assert torch.equal(actual.view(torch.uint8), expected)


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires a ROCm device")
def test_lazy_negative_forward_and_token_sum_on_rdna():
    from tessera import rdna_regdirect as rd
    from tessera.rdna_fragment_wire import repack_codes

    if rd.rdna_quant.probed_platform_token(0, torch) not in rd.rdna_quant.SUPPORTED_RDNA_ARCHS:
        pytest.skip("requires gfx1151 or gfx1201")
    wire = repack_codes(torch.zeros(1, 1, 5, 16, dtype=torch.uint8), [1] * 16,
                        projection_group="down", window_bits=10).to("cuda")
    q = torch.ones(2, 16, device="cuda").to(torch.float8_e4m3fn)
    table = q.view(torch.uint8)[0, 0].expand(1024).contiguous()
    sw, sa = torch.ones(1, 1, 5, device="cuda"), torch.ones(2, device="cuda")
    y = rd.forward(wire, table, sw, q, sa)
    neg = rd.forward(wire, table, sw, q._neg_view(), sa)
    assert torch.equal(neg, -y)
    shared = torch.full((1, 5), 3., device="cuda", dtype=torch.bfloat16)
    actual = rd.token_sum(y._neg_view(), 2, shared=shared._neg_view())
    assert torch.equal(actual, -rd.token_sum(y, 2, shared=shared))


def test_lazy_negative_uint8_and_noncontig_not_mangled(monkeypatch):
    from tessera import rdna_regdirect as rd
    from tessera.rdna_fragment_wire import repack_codes

    calls = []
    monkeypatch.setattr(rd, "_extension", lambda _: SimpleNamespace(run=lambda *args: calls.append(args)))
    wire = repack_codes(torch.zeros(1, 1, 1, 16, dtype=torch.uint8), [1] * 16,
                        projection_group="down", window_bits=10)
    x_u8 = torch.full((1, 16), 0x38, dtype=torch.uint8)
    rd.forward(wire, torch.zeros(1024, dtype=torch.uint8), torch.ones(1, 1, 1), x_u8._neg_view(), torch.ones(1))
    assert calls[-1][1][0].is_neg()
    s_nc = torch.arange(4, dtype=torch.float32)[::2]
    assert not s_nc.is_contiguous()
    rd.forward(wire, torch.zeros(1024, dtype=torch.uint8), torch.ones(1, 1, 1),
               torch.zeros(2, 16, dtype=torch.uint8), s_nc._neg_view())
    assert calls[-1][1][1].is_neg() and not calls[-1][1][1].is_contiguous()


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires a ROCm device")
def test_native_refuses_lazy_negative_views_on_rdna():
    from tessera import rdna_regdirect as rd
    from tessera.rdna_fragment_wire import repack_codes

    if rd.rdna_quant.probed_platform_token(0, torch) not in rd.rdna_quant.SUPPORTED_RDNA_ARCHS:
        pytest.skip("requires gfx1151 or gfx1201")
    wire = repack_codes(torch.zeros(1, 1, 5, 16, dtype=torch.uint8), [1] * 16,
                        projection_group="down", window_bits=10).to("cuda")
    table = torch.full((1, 1, 1024), 0x38, dtype=torch.uint8, device="cuda")
    sw = torch.ones(1, 1, 5, device="cuda")
    x_u8 = torch.full((2, 16), 0x38, dtype=torch.uint8, device="cuda")
    sa = torch.ones(2, device="cuda")
    ext = rd._extension(x_u8)

    with pytest.raises(RuntimeError, match="negative view"):
        rd.forward(wire, table, sw, x_u8._neg_view(), sa)
    # One group at rate 1: words holds exactly the 32 entries of the smallest plane. One entry less is refused.
    dumped = rd.dump(wire, table)
    with pytest.raises(RuntimeError, match="words need"):
        ext.run([wire.words[:-1], *wire.planes()[1:], table], (), (), dumped, 5, 10, 1, 0, float("inf"))

    for rows_n in (2, 0):
        xr, sar = x_u8[:rows_n], sa[:rows_n]
        ids = torch.zeros(rows_n, 1, dtype=torch.int32, device="cuda")
        routing = rd.route(ids, torch.ones(rows_n, 1, device="cuda"), 1)
        weights = [*wire.planes(), table]
        inputs = [xr, sar, sw, xr, sar]
        route_idx = [routing.offsets, routing.flat_sorted, routing.superblocks(8), routing.rw_sorted]
        out = torch.empty((rows_n, 5), device="cuda", dtype=torch.bfloat16)

        with pytest.raises(RuntimeError, match="negative view"):
            ext.run(weights, inputs, route_idx, out._neg_view(), 5, 10, 1, 1, float("inf"), 8)
        for i in range(len(weights)):
            bad = list(weights)
            bad[i] = bad[i]._neg_view()
            with pytest.raises(RuntimeError, match="negative view"):
                ext.run(bad, inputs, route_idx, out, 5, 10, 1, 1, float("inf"), 8)
        for i in range(len(inputs)):
            bad = list(inputs)
            bad[i] = bad[i]._neg_view()
            with pytest.raises(RuntimeError, match="negative view"):
                ext.run(weights, bad, route_idx, out, 5, 10, 1, 1, float("inf"), 8)
        for i in range(len(route_idx)):
            bad = list(route_idx)
            bad[i] = bad[i]._neg_view()
            with pytest.raises(RuntimeError, match="negative view"):
                ext.run(weights, inputs, bad, out, 5, 10, 1, 1, float("inf"), 8)

        routed = torch.ones((rows_n, 5), device="cuda", dtype=torch.bfloat16)
        shared = torch.ones((rows_n, 5), device="cuda", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="negative view"):
            ext.reduce(routed, [shared], out._neg_view(), 1)
        with pytest.raises(RuntimeError, match="negative view"):
            ext.reduce(routed._neg_view(), [shared], out, 1)
        with pytest.raises(RuntimeError, match="negative view"):
            ext.reduce(routed, [shared._neg_view()], out, 1)


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires a ROCm device")
def test_wheel_entry_points_on_rdna(comparisons):
    from tessera import rdna_regdirect as rd
    from tessera.rdna_fragment_wire import decode_rdna_fragment, repack_codes

    arch = rd.rdna_quant.probed_platform_token(0, torch)
    if arch not in rd.rdna_quant.SUPPORTED_RDNA_ARCHS:
        pytest.skip("requires gfx1151 or gfx1201")
    rows, m, top = 79, 17, 2
    a = torch.arange(m * 32).reshape(m, 32).remainder(7).sub(3).to(torch.float8_e4m3fn)
    sa = 0.15 + torch.arange(m) * 0.02
    ids = torch.tensor([[2, 0] if i % 3 else [0, 0] for i in range(m)])
    weight = (torch.arange(m * top).reshape(m, top) + 1) / 37
    index = rd.route(ids.cuda(), weight.cuda(), 4)
    order = torch.argsort(ids.flatten(), stable=True)
    palette = torch.tensor([0.25, -0.5, 1., -1.5, 2.]).to(torch.float8_e4m3fn).view(torch.uint8)
    for p, group in [(1, "down"), (2, "gate_up")]:
        window = 12 if p == 1 else 14
        tab = palette.repeat((2**window + 4) // 5)[:2**window]
        cases = [sample(r, p, rows, window) for r in [(1, 4), (8, 2), (6, 3), (5, 7)]]
        bodies, starts, _, rates = zip(*cases)
        fw = repack_codes(torch.stack(bodies), rates, projection_group=group, window_bits=window, start_state=torch.stack(starts))
        gpu, t = fw.to("cuda"), tab.cuda()
        decoded = decode_rdna_fragment(fw, tab)
        comparisons.check(rd.dump(gpu, t.expand(4, p, -1)), decoded)
        w = decoded.view(torch.float8_e4m3fn).float()
        sw = 0.7 + torch.arange(4 * p * rows).reshape(4, p, rows) * 0.017
        y = rd.forward(gpu, t, sw.cuda(), a.cuda(), sa.cuda(), routing=index, a_row_mode=0, limit=1.73)
        flat = order if p == 2 else torch.arange(m * top)
        experts, tokens = ids.flatten()[flat], flat // top
        act = a.float()[tokens, :, None]
        mat = w[experts]
        raw = raw_reference(dot_products(mat, act[:, None], arch), 1)
        reference = projection_reference([v.squeeze(-1).transpose(0, 1) for v in raw],
                                         sa[tokens, None], sw[experts].transpose(0, 1),
                                         limit=1.73 if p == 2 else None, weight=weight.flatten()[flat, None])
        comparisons.check(y, *reference)
        assert rd.forward(gpu, t, sw.cuda(), a.cuda()[:0], sa.cuda()[:0],
                          routing=rd.route(ids.cuda()[:0], weight.cuda()[:0], 4), a_row_mode=0).shape == (0, rows)
        assert rd.forward(gpu, t, sw.cuda(), a.cuda()[:0], sa.cuda()[:0],
                          routing=rd.route(ids.cuda()[:0], weight.cuda()[:0], 4), a_row_mode=0,
                          x_lo=a.cuda()[:0], a_scale_lo=sa.cuda()[:0]).shape == (0, rows)
        if p == 1:
            # The route sum must reproduce the actual BF16 inputs exactly on both targets.
            total = y.cpu().reshape(m, top, rows).float().sum(1).bfloat16()
            comparisons.check(rd.token_sum(y, top), total)
            shared = torch.linspace(-2, 2, m * rows).reshape(m, rows).bfloat16()
            comparisons.check(rd.token_sum_shared(y, shared.cuda(), top), total + shared)
    tab = tab[:4096]
    dense, state, _, rates = sample((3, 4), 1, rows, 12)
    one = repack_codes(dense, rates, projection_group="down", window_bits=12, start_state=state)
    scale = torch.ones(1, 1, rows, device="cuda")
    actual = rd.forward(one.to("cuda"), tab.cuda(), scale, a.cuda(), sa.cuda())
    w = decode_rdna_fragment(one, tab)[0, 0].view(torch.float8_e4m3fn).float()
    raw = raw_reference(dot_products(a.float(), w.T[None], arch), 1)
    comparisons.check(actual, *projection_reference(raw, sa[:, None], 1.))

    tokens = 16 * 257
    ids = (torch.arange(tokens) % 2).reshape(-1, 1)
    index = rd.route(ids.cuda(), torch.ones_like(ids, dtype=torch.float32).cuda(), 2)
    wire = repack_codes(torch.zeros(2, 2, 65, 16, dtype=torch.uint8), [1] * 16,
                        projection_group="gate_up", window_bits=10).to("cuda")
    tables = torch.tensor([0.5, 1.]).to(torch.float8_e4m3fn).view(torch.uint8)
    tables = tables[:, None, None].expand(2, 1, 1024).contiguous()
    x = (torch.arange(tokens) % 3).float()[:, None].repeat(1, 16)
    x[17, 0] = float("nan")
    dots = (x.sum(1) * tables[:, 0, 0].view(torch.float8_e4m3fn).float()[ids[:, 0]]).bfloat16().float()
    order = ids[:, 0].argsort(stable=True)
    for limit in (1.5, float("inf")):
        result = rd.forward(wire, tables.cuda(), torch.ones(2, 2, 65, device="cuda"),
                            x.to(torch.float8_e4m3fn).cuda(), torch.ones(tokens, device="cuda"),
                            routing=index, limit=limit)
        expected = reference_swiglu(dots, dots, limit)[order]
        expected.view(torch.int16)[expected.isnan()] = 0x7fff
        comparisons.check(result, expected[:, None].expand(-1, 65))


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires a ROCm device")
def test_dense_split_k_matches_one_slice_and_window_replay(comparisons):
    from torch.utils._python_dispatch import TorchDispatchMode
    from tessera import rdna_regdirect as rd
    from tessera.rdna_fragment_wire import decode_rdna_fragment, repack_codes

    arch = rd.rdna_quant.probed_platform_token(0, torch)
    if arch not in rd.rdna_quant.SUPPORTED_RDNA_ARCHS:
        pytest.skip("requires gfx1151 or gfx1201")

    class RecordPartials(TorchDispatchMode):
        scratch = None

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

    steps = (8, 1, 3, 4, 2, 7, 5, 6) * 16 + (1, 4, 8)
    k, n = 16 * len(steps), 67
    # A contiguous view with a one-byte offset exercises the direct-load alignment boundary.
    xbytes = torch.empty(65 * k + 1, dtype=torch.uint8, device="cuda")[1:].view(65, k)
    x = torch.arange(65 * k).reshape(65, k) % 5 - 2
    # Group zero has rate eight and sorts to index 114. Its nonzero term is in
    # zero-based slice 14/16 or 3/4. Signed weights also give this row negative-zero products.
    x[0].zero_()
    x[0, 0] = 1
    x = x.to(torch.float8_e4m3fn)
    xbytes.copy_(x.view(torch.uint8))
    sa = torch.linspace(.125, .25, 65)
    for p, group in ((1, "down"), (2, "gate_up")):
        codes, start, _, rates = sample(steps, p, n, 14)
        fw = repack_codes(codes, rates, projection_group=group, window_bits=14, start_state=start)
        tables = ((torch.arange(p * 2**14).reshape(p, -1) % 7 - 3) * .5).to(torch.float8_e4m3fn).view(torch.uint8)
        w = decode_rdna_fragment(fw, tables)[0].view(torch.float8_e4m3fn).float()
        wire = fw.to("cuda")
        table = torch.empty(tables.numel() + 1, device="cuda", dtype=torch.uint8)[1:].view_as(tables)
        table.copy_(tables)
        sw = torch.linspace(.25, 1., p * n).reshape(1, p, n)
        mat = w.transpose(1, 2)
        products = dot_products(x.float(), mat, arch)
        references = {}

        def reference(splits):
            if splits not in references:
                references[splits] = projection_reference(raw_reference(products, splits),
                                                          sa[:, None], sw[0, :, None, :],
                                                          limit=float("inf") if p == 2 else None)
            return references[splits]

        ntiles = (n - 1) // 64 + 1
        limit = min(32, len(fw.kperm[0]) // 8, 256 // ntiles)
        parts = 1 if limit < 2 else 1 << (limit.bit_length() - 1)
        single = rd.forward(wire, table, sw.cuda(), xbytes, sa.cuda())
        comparisons.check(single, *reference(parts))
        for m in (1, 2, 4, 8, 16, 17, 32, 33, 64, 65):
            args = (wire, table, sw.cuda(), xbytes[:m], sa[:m].cuda())
            with RecordPartials() as dense_call:
                dense = rd.forward(*args)
            splits = dense_call.live_slices()
            assert splits >= 2 and splits <= parts and splits & (splits - 1) == 0
            scratch = dense_call.scratch
            assert scratch is not None and scratch.shape == (splits, p, m, n)
            perm = fw.kperm[0].long()
            for i in range(splits):
                groups = perm[i * len(perm) // splits:(i + 1) * len(perm) // splits]
                cols = (groups[:, None] * 16 + torch.arange(16)).flatten()
                act, mat_slice = x.float()[:m, cols], w[:, :, cols].transpose(1, 2)
                comparisons.check(scratch[i], *raw_reference(dot_products(act, mat_slice, arch), parts // splits))
            ids = torch.zeros(m, 1, device="cuda", dtype=torch.int32)
            with RecordPartials() as routed_call:
                routed = rd.forward(*args, routing=rd.route(ids, torch.ones_like(ids).float(), 1),
                                    a_row_mode=0, mul_weight=False)
            routed_splits = routed_call.live_slices()
            assert routed_splits >= 1 and routed_splits <= parts and routed_splits & (routed_splits - 1) == 0
            if m <= (16 if m <= 16 else 32 if p == 2 or m <= 32 else 64):
                assert routed_splits == splits
            comparisons.check(routed, single[:m].cpu())
            comparisons.check(dense, single[:m].cpu())
            for result in (dense, routed):
                comparisons.check(result, *(v[:m] for v in reference(parts)))


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires a ROCm device")
def test_split_k_order_invariant_across_batches_and_routing():
    """Verify #1864: fixed per-layer canonical Split-K order eliminates batch-size and routing drift."""
    from torch.utils._python_dispatch import TorchDispatchMode
    from tessera import rdna_regdirect as rd
    from tessera.rdna_fragment_wire import repack_codes

    arch = rd.rdna_quant.probed_platform_token(0, torch)
    if arch not in rd.rdna_quant.SUPPORTED_RDNA_ARCHS:
        pytest.skip("requires gfx1151 or gfx1201")

    class RecordPartials(TorchDispatchMode):
        scratch = None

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

    n, g = 4096, 256
    k = 16 * g
    # Rate-4 wire where low nibble == 1 selects 448.0 (0x7e) and all other nibbles select 1.0 (0x38).
    table = torch.full((4096,), 0x38, dtype=torch.uint8)
    table[1::16] = 0x7E
    codes = torch.zeros((1, 1, n, k), dtype=torch.uint8)
    for grp in (0, 128, 192):
        codes[:, :, :, grp * 16] = 1
    fw = repack_codes(codes, [4] * k, projection_group="down", window_bits=12)
    wire_d, tab_d = fw.to("cuda"), table.cuda()
    sw_d = torch.ones((1, 1, n), device="cuda")

    # Row A separates 4-part vs 2-part/1-part: P0=+200704, P1=+0.5, P2=0, P3=-200704 -> tree=0.5 (0x3f00), 2-part=0.0.
    # Row B separates balanced binary tree from left-fold: P0=+0.0078125 (at g=1), P1=0, P2=+200704, P3=-200704
    # -> binary tree = 0.0078125 (0x3c00), left-fold = 0.0 (0x0000).
    row_a = torch.zeros((k,), dtype=torch.uint8)
    row_a[0] = 0x7E
    row_a[64 * 16:128 * 16:16] = 0x04  # 2^-7 = 0.0078125
    row_a[192 * 16] = 0xFE
    row_b = torch.zeros((k,), dtype=torch.uint8)
    row_b[16] = 0x04
    row_b[128 * 16] = 0x7E
    row_b[192 * 16] = 0xFE
    pair_rows = torch.stack((row_a, row_b), dim=0)

    seen_slices = set()
    ref_dense = None
    for m in (2, 16, 32, 64, 128, 256):
        x = pair_rows.repeat(m // 2, 1).cuda()
        sa = torch.ones((m,), device="cuda")
        with RecordPartials() as rec:
            y = rd.forward(wire_d, tab_d, sw_d, x, sa)
        seen_slices.add(rec.live_slices())
        y_bits = y.view(torch.int16).cpu()
        if ref_dense is None:
            ref_dense = y_bits[:2]
            if arch == "gfx1201":
                want_a = torch.tensor(0.5, dtype=torch.bfloat16).view(torch.int16).item()
                want_b = torch.tensor(0.0078125, dtype=torch.bfloat16).view(torch.int16).item()
                assert (ref_dense[0] == want_a).all(), f"row A got {ref_dense[0, 0].item():#x} expected {want_a:#x}"
                assert (ref_dense[1] == want_b).all(), f"row B got {ref_dense[1, 0].item():#x} expected {want_b:#x}"
        assert torch.equal(y_bits, ref_dense.repeat(m // 2, 1)), f"dense drift at M={m}"
    assert len(seen_slices) >= 2 and 1 in seen_slices, f"expected varying live_slices including 1, got {sorted(seen_slices)}"

    # Paired two-term FP8: high term = Row A, low term = Row B must also stay invariant across M=2..64.
    ref_paired = None
    paired_slices = set()
    for m in (2, 8, 32, 64):
        x_hi = row_a.unsqueeze(0).repeat(m, 1).cuda()
        x_lo = row_b.unsqueeze(0).repeat(m, 1).cuda()
        sa = torch.ones((m,), device="cuda")
        with RecordPartials() as rec:
            y = rd.forward(wire_d, tab_d, sw_d, x_hi, sa, x_lo=x_lo, a_scale_lo=sa)
        paired_slices.add(rec.live_slices())
        y_bits = y.view(torch.int16).cpu()
        if ref_paired is None:
            ref_paired = y_bits[:1]
            if arch == "gfx1201":
                want_p = torch.tensor(0.5078125, dtype=torch.bfloat16).view(torch.int16).item()
                assert (ref_paired[0] == want_p).all()
        assert torch.equal(y_bits, ref_paired.repeat(m, 1)), f"paired dense drift at M={m}"
    assert len(paired_slices) >= 2, f"expected varying paired live_slices, got {sorted(paired_slices)}"

    # Routed E=4: expert 0 gets 2 rows alone, 2 rows alongside 62 rows to expert 1, or 128 rows.
    e_codes = codes.expand(4, 1, n, k).contiguous()
    fw_e = repack_codes(e_codes, [4] * k, projection_group="down", window_bits=12).to("cuda")
    sw_e = torch.ones((4, 1, n), device="cuda")
    routed_slices = set()
    for ids_list, check_rows in (([0, 0], 2), ([0, 0] + [1] * 62, 2), ([0] * 128, 128)):
        ids = torch.tensor(ids_list, dtype=torch.int32, device="cuda")[:, None]
        rw = torch.ones((len(ids_list), 1), device="cuda")
        x = pair_rows.repeat(len(ids_list) // 2, 1).cuda()
        sa = torch.ones((len(ids_list),), device="cuda")
        routing = rd.route(ids, rw, 4)
        with RecordPartials() as rec:
            y = rd.forward(fw_e, tab_d, sw_e, x, sa, routing=routing, a_row_mode=0)
        routed_slices.add(rec.live_slices())
        assert torch.equal(y[:check_rows].view(torch.int16).cpu(), ref_dense.repeat(check_rows // 2, 1)), (
            f"routed drift for routes={len(ids_list)}"
        )
    assert len(routed_slices) >= 2 and 1 in routed_slices, (
        f"expected varying routed live_slices including 1, got {sorted(routed_slices)}"
    )

    # Gate/up (P=2, N=1408, G=256 -> canonical_parts=8): verify invariance across splits 8 -> 4 -> 2 -> 1.
    n_gu = 1408
    gu_codes = torch.zeros((1, 2, n_gu, k), dtype=torch.uint8)
    for grp in (0, 128, 192):
        gu_codes[:, :, :, grp * 16] = 1
    fw_gu = repack_codes(gu_codes, [4] * k, projection_group="gate_up", window_bits=12).to("cuda")
    sw_gu = torch.ones((1, 2, n_gu), device="cuda")
    gu_slices = set()
    ref_gu = None
    for m in GATE_UP_BATCHES:
        x = pair_rows.repeat(m // 2, 1).cuda()
        sa = torch.ones((m,), device="cuda")
        with RecordPartials() as rec:
            y = rd.forward(fw_gu, tab_d, sw_gu, x, sa)
        gu_slices.add(rec.live_slices())
        y_bits = y.view(torch.int16).cpu()
        if ref_gu is None:
            ref_gu = y_bits[:2]
        assert torch.equal(y_bits, ref_gu.repeat(m // 2, 1)), f"gate_up dense drift at M={m}"
    assert len(gu_slices) >= 3 and 1 in gu_slices, f"expected varying gate_up slices including 1, got {sorted(gu_slices)}"


@pytest.mark.parametrize("prefix, count", [("", 44), (".L", 43)])
def test_num_vgpr_directive_across_rocm_spellings(prefix, count):
    from csrc.check_rdna_regdirect import num_vgpr

    text = f"\t.set {prefix}kern.num_vgpr, {count}\n\t.set {prefix}other.num_vgpr, 7\n"
    assert num_vgpr(text, "kern") == count


@pytest.mark.parametrize("text", ["", "\t.set .Lother.num_vgpr, 7\n", "\t.set xkern.num_vgpr, 7\n"])
def test_num_vgpr_missing_directive_names_the_kernel(text):
    from csrc.check_rdna_regdirect import num_vgpr

    with pytest.raises(ValueError, match="kern: missing .set"):
        num_vgpr(text, "kern")


def test_topk_route_uses_fp32_under_default_fp64():
    from tessera.routed_class_dispatch import rdna_topk_route

    logits = torch.randn(8, 35, dtype=torch.float32, generator=torch.Generator().manual_seed(2492))
    saved = torch.get_default_dtype()
    try:
        for score in ("softmax", "sigmoid"):
            for renorm in (False, True):
                options = dict(top_k=4, scoring_func=score, renormalize=renorm)
                torch.set_default_dtype(torch.float32)
                expected = rdna_topk_route(logits, (16,), **options)
                torch.set_default_dtype(torch.float64)
                actual = rdna_topk_route(logits, (16,), **options)
                for name in ("offsets", "flat_sorted", "rw_sorted"):
                    assert torch.equal(getattr(actual, name), getattr(expected, name))
                assert torch.equal(actual.superblocks(16), expected.superblocks(16))
    finally:
        torch.set_default_dtype(saved)


@pytest.mark.parametrize("scoring", ["sigmoid", "softmax"])
def test_zero_mass_routes_keep_selected_logit_ratios(scoring):
    from tessera.routed_class_dispatch import _rdna_topk_route_planes

    softmax = scoring == "softmax"
    x = torch.tensor([[0., -200., -201.] if softmax else [-100., -101., -102.]])
    options = dict(scoring_func=scoring, bias=torch.tensor([0., 2., 2.]) if softmax else None)
    for k in (1, 2):
        ids, weights = _route_ids(_rdna_topk_route_planes(x, top_k=k, **options))
        assert ids.tolist() == list(range(int(softmax), int(softmax) + k))
        assert weights.isfinite().all() and weights.sum().item() == pytest.approx(1.)
        torch.testing.assert_close(weights, torch.tensor([0., -1.])[:k].softmax(0))
        raw = _rdna_topk_route_planes(x, top_k=k, renormalize=False, **options)
        assert not raw[2].any()


# `hipcc --version` of the void venv SDK and of the celestia host, from the logs of #2460 and #3021.
VOID_HIPCC = ("HIP version: 7.13.60980-c76140fa27\nAMD clang version 23.0.0git (https://github.com/ROCm/llvm-project.git "
              "7beee31bc454a713137a7194c43f61c4525ebff4+PATCHED:2506c552d8428e2cc1778bef048b20f818e06bb3)")
HOST_HIPCC = "HIP version: 7.1.52801-9999\nUbuntu clang version 21.1.8 (6ubuntu1)"
CSRC = Path(__file__).resolve().parent / "csrc"


def attested_hipcc():
    from _rdna_hipcc_version import RECEIPT
    return json.loads(RECEIPT.read_text())["compiler"]


def test_isa_audit_accepts_the_serve_compiler():
    from _rdna_hipcc_version import check_hipcc_version, normalize_hipcc_version

    attested = attested_hipcc()
    assert normalize_hipcc_version(attested + "\nTarget: x86_64-unknown-linux-gnu\nThread model: posix\n") == attested
    for target, compiler in (("gfx1201", attested), ("gfx1151", attested), ("gfx1151", VOID_HIPCC)):
        check_hipcc_version(compiler, target)


@pytest.mark.parametrize("target,compiler,reason", [
    ("gfx1201", HOST_HIPCC, "gfx1201: hipcc is"), ("gfx1151", HOST_HIPCC, "'AMD clang version 23.'"),
    ("gfx1201", VOID_HIPCC, "gfx1201: hipcc is"),
    ("gfx1151", VOID_HIPCC.replace("AMD clang", "clang"), "'AMD clang version 23.'"),
    ("gfx1151", VOID_HIPCC.replace("version 23.", "version 22."), "'AMD clang version 23.'"),
    ("gfx1151", VOID_HIPCC.partition("\n")[2], "'HIP version:' line"),
    ("gfx1200", None, "unknown RDNA target 'gfx1200'")])
def test_isa_audit_refuses_another_compiler_by_name(target, compiler, reason):
    from _rdna_hipcc_version import RECEIPT, check_hipcc_version

    compiler = compiler or attested_hipcc()
    with pytest.raises(ValueError) as refusal:
        check_hipcc_version(compiler, target)
    assert reason in str(refusal.value)
    if target != "gfx1200":
        assert repr(compiler) in str(refusal.value) and RECEIPT.name in str(refusal.value)
        assert target != "gfx1201" or repr(attested_hipcc()) in str(refusal.value)


@pytest.mark.parametrize("receipt_compiler", ["", HOST_HIPCC])
def test_isa_audit_refuses_a_receipt_without_the_serve_compiler(receipt_compiler):
    from _rdna_hipcc_version import check_hipcc_version

    with pytest.raises(ValueError, match="no 'compiler' field with an 'AMD clang version' line"):
        check_hipcc_version(VOID_HIPCC, "gfx1151", receipt_compiler=receipt_compiler)


@pytest.mark.parametrize("target", ["gfx1151", "gfx1201"])
@pytest.mark.parametrize("script,args", [
    (CSRC / "check_rdna_regdirect_a4.py", ("--target", None)), (CSRC / "check_rdna_regdirect.py", (None,)),
    (CSRC / "check_rdna_regdirect_bf16.py", ("--target", None)), (CSRC / "rdna_window_isa.py", (None, "out"))],
    ids=lambda value: getattr(value, "stem", None))
def test_isa_audits_check_the_compiler_before_they_compile(script, args, target, tmp_path):
    from _rdna_hipcc_version import RECEIPT

    hipcc = tmp_path / "bin/hipcc"
    hipcc.parent.mkdir()
    # The stand-in compiler records each call that is not `--version`, then fails it.
    hipcc.write_text('#!/bin/sh\nif [ "$1" = --version ]; then cat "$0.version"; else echo "$@" >> "$0.calls"; exit 1; fi\n')
    hipcc.chmod(0o755)
    calls = tmp_path / "bin/hipcc.calls"

    def audit(compiler):
        (tmp_path / "bin/hipcc.version").write_text(compiler + "\nTarget: x86_64-unknown-linux-gnu\n")
        return subprocess.run([sys.executable, script, *(arg or target for arg in args)],
                              cwd=tmp_path, capture_output=True, text=True,
                              env=dict(os.environ, PATH=f"{hipcc.parent}{os.pathsep}{os.environ['PATH']}"))

    refused = audit(HOST_HIPCC)
    assert refused.returncode == 1 and not calls.exists() and not (tmp_path / "out").exists()
    assert f"ValueError: {target}: hipcc is {HOST_HIPCC!r}" in refused.stderr and RECEIPT.name in refused.stderr
    assert audit(attested_hipcc()).returncode == 1
    assert f"--offload-arch={target}" in calls.read_text()
