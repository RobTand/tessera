"""Check BF16 fragment storage, independent window replay and the Wave32 entry points."""
from dataclasses import replace
from math import inf
import os
from pathlib import Path
import subprocess
import sys

import pytest

import _rdna_route_checks

from _rdna_gate_up_sweep import GATE_UP_BATCHES

from _rdna_wmma_bounds import negative_zero_mask, wmma_bounds
from tessera.errors import GrammarError


@pytest.fixture
def rd():
    from tessera import rdna_regdirect_bf16
    return rdna_regdirect_bf16


def rates(steps):
    return tuple(rate for rate in steps for _ in range(16))


def test_torch_free_price(rd):
    script = """
import sys
from tessera.rdna_regdirect_bf16 import physical_table_counts, resident_bytes
assert physical_table_counts([[b"a", b"b"], [b"a", b"b"]]) == (1, 2)
assert physical_table_counts([[b"a", b"a"], [b"b", b"b"]]) == (2, 1)
r = [8]*16 + [3]*16
assert resident_bytes(65, r, experts=2, projection_group='gate_up', window_bits=14,
                      table_experts=0) == 128*2*2*22 + 32*2*2*2 + 4*2*5 + 8*3 + 4*2*2*65
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize("field,value", [
    ("window_bits", 9), ("window_bits", 15), ("rows", 0), ("rows", 1.5),
    ("rates", [3] * 15), ("rates", [1] * 15 + [2]), ("rates", [0] * 16),
    ("rates", [9] * 16), ("rates", [4.] * 16), ("projection_group", "other"),
    ("table_experts", 3), ("tables_per_expert", 3), ("experts", -1),
])
def test_price_refusals(rd, field, value):
    args = dict(rows=1, rates=[4]*16, projection_group="down", window_bits=12)
    args[field] = value
    with pytest.raises(GrammarError):
        rd.resident_bytes(**args)


def test_launch_plan(rd, tmp_path):
    root = Path(__file__).resolve().parents[1]
    binary = tmp_path / "launch_plan"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-x", "c++", "-I",
                    root / "src/tessera/serving/csrc", root / "tests/csrc/test_rdna_regdirect_bf16.hip",
                    "-o", binary], check=True)
    subprocess.run([binary], check=True)


def test_gate_up_batches_reach_one_slice_and_vary_on_both_arches(tmp_path):
    root = Path(__file__).resolve().parents[1]
    binary = tmp_path / "gate_up_splits"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-x", "c++", "-I", root / "src/tessera/serving/csrc",
                    root / "tests/csrc/rdna_gate_up_splits.cpp", "-o", binary], check=True)
    plan = subprocess.run([binary, *map(str, GATE_UP_BATCHES)], check=True, capture_output=True, text=True).stdout
    seen = {}
    for line in plan.splitlines():
        backend, wgps, alu, _, splits = line.split()
        seen.setdefault((backend, wgps, alu), set()).add(int(splits))
    assert len(seen) == 2 * 2 * 14
    for key, slices in seen.items():
        assert len(slices) >= 3 and 1 in slices, f"{key}: gate_up batches {GATE_UP_BATCHES} plan slices {sorted(slices)}"


def make_unit(steps, n, window, seed, table=None):
    """Write MSB-first 512-row source chunks. Replay codes in original column order."""
    torch = pytest.importorskip("torch")
    import numpy as np
    from tessera.kernel_window_gemv import Plan, WindowGemvUnit
    from window_pack_reference import pack_bitstream

    rng = np.random.default_rng(seed)
    schedule = rates(steps)
    k = len(schedule)
    body = rng.integers(0, 256, (n, k), dtype=np.uint16) % (1 << np.array(schedule))
    start = rng.integers(1, 1 << window, k, dtype=np.int32)
    rep = pack_bitstream(torch.from_numpy(body), schedule)
    if table is None:
        table = torch.from_numpy(rng.integers(-8, 9, 1 << window)).bfloat16() * .25
    scale = torch.linspace(.125, 1., n) + seed / 2048
    unit = WindowGemvUnit(rep, table, scale, window, Plan(), family="value",
                          initial_state=torch.from_numpy(start), row_offset=7)
    states = np.empty((n, k), dtype=np.int32)
    state = start
    for i in range(n):
        state = ((state << schedule) | body[i]) & ((1 << window) - 1)
        states[i] = state
    return unit, table.view(torch.bfloat16)[torch.from_numpy(states).long()]


@pytest.mark.parametrize("window", range(10, 15))
@pytest.mark.parametrize("shared", [True, False])
def test_window_stack_roundtrip(rd, window, shared):
    torch = pytest.importorskip("torch")
    n = 67
    tables = torch.arange(1 << window, dtype=torch.int32).to(torch.uint16)
    tables[:4] = torch.tensor([0, 0x8000, 0x7fc1, 0x7fc2], dtype=torch.uint16)
    steps = (8, 1, 7, 3, 6, 4, 2, 5)
    experts, want = [], []
    for e in range(2):
        pair = [make_unit(steps[e:]+steps[:e], n, window, e*2+p, tables.clone() if shared else None) for p in range(2)]
        experts.append(tuple(unit for unit, _ in pair))
        want.append(torch.stack([w for _, w in pair]))
    if shared:
        assert len({u.table.data_ptr() for pair in experts for u in pair}) == 4
    axes = dict(table_experts=1, tables_per_expert=1) if shared else {}
    weight = rd.repack_bf16_stack(experts, **axes)
    assert weight.wire.seeds.shape == (2, 1, 2, len(steps), 1, 16)
    assert torch.equal(rd.dump(weight).view(torch.int16), torch.stack(want).view(torch.int16))
    et = pt = 1 if shared else 2
    assert weight.tables.shape == (et, pt, 1 << window)
    schedules = [pair[0].rep.rates for pair in experts]
    assert rd.prepared_bytes(weight) == rd.resident_bytes(n, schedules, projection_group="gate_up",
                        window_bits=window, table_experts=et, tables_per_expert=pt)
    if shared:
        unit = experts[0][0]
        other = rd.repack_bf16_unit(replace(unit, table=unit.table.clone()), tables=weight.tables, table_experts=0)
        assert other.tables.data_ptr() == weight.tables.data_ptr()
        assert rd.prepared_bytes(weight, other) - rd.prepared_bytes(weight) == rd.resident_bytes(
            n, schedules[0], projection_group="down", window_bits=window, table_experts=0)
    assert torch.equal(weight.scales, torch.stack([torch.stack([u.scale for u in pair]) for pair in experts]))


def test_default_table_storage_and_explicit_sharing(rd):
    torch = pytest.importorskip("torch")
    a, _ = make_unit((4,), 2, 10, 0)
    stack = [(a, a), (a, a)]
    args = dict(projection_group="gate_up", window_bits=10, experts=2)
    full = rd.repack_bf16_stack(stack)
    assert full.tables.shape[:2] == (2, 2)
    assert rd.prepared_bytes(full) == rd.resident_bytes(a.rows, a.rep.rates, **args)
    single = rd.repack_bf16_unit(a)
    other = rd.repack_bf16_unit(a)
    price = rd.resident_bytes(a.rows, a.rep.rates, projection_group="down", window_bits=10)
    assert rd.prepared_bytes(single, other) == 2 * price
    # Only the sign of one zero differs between the two tables.
    a.table[0] = 0.
    b = replace(a, table=a.table.clone())
    b.table[0] = -0.
    for pairs, axes in (([(a, b), (a, b)], (1, 2)), ([(a, a), (b, b)], (2, 1))):
        assert rd.physical_table_counts([[u.table for u in pair] for pair in pairs]) == axes
        counts = dict(table_experts=axes[0], tables_per_expert=axes[1])
        prepared = rd.repack_bf16_stack(pairs, **counts)
        assert tuple(prepared.tables.shape[:2]) == axes
        assert rd.prepared_bytes(prepared) == rd.resident_bytes(a.rows, a.rep.rates, **args, **counts)
        field = "table_experts" if axes[0] == 2 else "tables_per_expert"
        with pytest.raises(GrammarError, match=field):
            rd.repack_bf16_stack(pairs, **{field: 1})
        with pytest.raises(GrammarError, match=field):
            rd.repack_bf16_stack(pairs, tables=prepared.tables, **{field: 1})
    with pytest.raises(GrammarError, match="table_experts=0"):
        rd.repack_bf16_stack(stack, table_experts=0)


def test_preparation_refusals(rd):
    torch = pytest.importorskip("torch")
    unit, _ = make_unit((4, 2), 17, 12, 1)
    for field, value in [("family", "e4m3"), ("table", unit.table.float()), ("table", unit.table[:-1]),
                         ("window_bits", 9), ("scale", unit.scale[:-1]), ("scale", unit.scale.bfloat16()),
                         ("scale", torch.ones(34)[::2])]:
        with pytest.raises(GrammarError, match="window_bits|family|scale|table"):
            rd.repack_bf16_unit(replace(unit, **{field: value}))
    with pytest.raises(GrammarError, match="table words"):
        rd.repack_bf16_unit(unit, tables=torch.full((1, 1, 4096), 3., dtype=torch.bfloat16))
    other, _ = make_unit((1, 4), 17, 12, 2)
    with pytest.raises(GrammarError, match="rates"):
        rd.repack_bf16_stack([(unit, other)])


def test_loader_and_input_boundary(rd, monkeypatch):
    torch = pytest.importorskip("torch")
    from tessera import rdna_quant
    from types import SimpleNamespace

    unit, _ = make_unit((1,), 3, 10, 2)
    wt = rd.repack_bf16_unit(unit)
    pair = rd.repack_bf16_stack([(unit, unit)])
    x = torch.ones(1, 16, dtype=torch.bfloat16)
    monkeypatch.setenv("TESSERA_LOAD_BUILT", "1")
    with pytest.raises(RuntimeError, match="TESSERA_LOAD_BUILT"):
        rd.dense(x, wt)
    monkeypatch.delenv("TESSERA_LOAD_BUILT")
    with pytest.raises(ValueError, match="ROCm"):
        rd.dense(x, wt)
    with pytest.raises(ValueError, match="ROCm"):
        rd.token_sum(x, 1)
    monkeypatch.setattr(torch.version, "hip", "7.1")
    fake = SimpleNamespace(is_cuda=True, device="cuda:0")
    monkeypatch.setattr(rdna_quant, "probed_platform_token", lambda *_: "gfx1100")
    with pytest.raises(ValueError, match="gfx1100"):
        rd._extension(fake)
    monkeypatch.setattr(rdna_quant, "probed_platform_token", lambda *_: "gfx1151")
    monkeypatch.setattr(rdna_quant, "_load", lambda *args: args)
    arch, sources, flags = rd._extension(fake)
    assert arch == "gfx1151" and sources == (
        "rdna_regdirect_bf16.cu", "rdna_regdirect_bf16.cuh", "rdna_regdirect_common.cuh"
    )
    assert "-ffp-contract=off" in flags
    monkeypatch.setattr(rd, "_extension", lambda *_: pytest.fail("loaded before validation"))
    with pytest.raises(GrammarError, match="routing_weights must be floating point"):
        rd.route(torch.zeros(1, 1, dtype=torch.int32), torch.ones(1, 1, dtype=torch.int32), 1)
    with pytest.raises(GrammarError, match="kperm"):
        rd.dense(x, replace(wt, wire=replace(wt.wire, kperm=wt.wire.kperm.long())))
    for limit in (-inf, 0, -1., float("nan")):
        with pytest.raises(GrammarError, match="limit"):
            rd.dense_gate_up(x, pair, limit=limit)
    for bad in (x.float(), x[:, :2], x.expand(3, -1)):
        with pytest.raises(GrammarError):
            rd.dense(bad, wt)
    with pytest.raises(GrammarError, match="scale"):
        rd.dense(x, replace(wt, scales=wt.scales[..., :1]))
    with pytest.raises(GrammarError):
        rd.token_sum_shared(x, x.float(), 1)


def test_read_only_source_staging(rd, monkeypatch, tmp_path):
    from _rdna_staging_check import assert_stages_and_hashes_transitive_includes

    assert_stages_and_hashes_transitive_includes(rd, monkeypatch, tmp_path)


def test_routing_peak_and_capture(rd, monkeypatch):
    torch = pytest.importorskip("torch")
    ids = torch.full((64, 1), 2, dtype=torch.int32)
    weights = torch.ones_like(ids, dtype=torch.float32)
    with torch.inference_mode():
        eager = rd.route(ids, weights, 8)
        assert eager.superblocks(64).tolist() == [0, 0, 0, 1, 1, 1, 1, 1, 1]
        assert eager.superblocks(32)[-1].item() == 2
        with monkeypatch.context() as capture:
            capture.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
            capture.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
            captured = rd.route(ids, weights, 8)
        assert set(captured.prefixes) == {16}
        ids[0] = -1
        for n in (4, 64):
            with pytest.raises(GrammarError, match="RDNA expert_ids must satisfy 0 <= expert_ids < 8"):
                rd.route(ids[:n], weights[:n], 8)


def live():
    torch = pytest.importorskip("torch")
    from tessera.rdna_quant import SUPPORTED_RDNA_ARCHS, probed_platform_token
    arch = probed_platform_token(0, torch) if torch.version.hip and torch.cuda.is_available() else None
    if arch not in SUPPORTED_RDNA_ARCHS:
        pytest.skip("requires live ROCm gfx1151 or gfx1201")
    return torch, arch


@pytest.mark.parametrize("groups", [2, 35, 256])
def test_chained_wmma_residual(groups):
    from math import expm1, log1p

    torch = pytest.importorskip("torch")
    dot = torch.tensor([0., -2., 2.])
    mass = torch.full_like(dot, 2.)
    k = 16 * groups
    negative_zero = torch.zeros_like(dot, dtype=torch.bool)
    lo, hi = wmma_bounds("gfx1151", dot, mass, negative_zero, k)
    # Put all mass in the first atom. The next atoms can propagate its error in C.
    eps = 2.**-22
    propagated = 2 * expm1(groups * log1p(eps))
    gap = 2 * (groups + .5) * eps
    assert propagated <= hi[0].item() < gap
    assert propagated <= -lo[0].item() < gap
    split_lo, split_hi = wmma_bounds("gfx1151", dot, mass, negative_zero, k, splits=2)
    assert lo[0] < split_lo[0] < 0 < split_hi[0] < hi[0]
    assert torch.equal(lo[1:], dot[1:]) and torch.equal(hi[1:], dot[1:])
    assert all(torch.equal(v, dot) for v in wmma_bounds("gfx1201", dot, mass, negative_zero, k))


def test_signed_zero_rounding_neighbors():
    torch = pytest.importorskip("torch")
    # The odd and even midpoints choose different neighbors at an exact tie.
    exact = torch.tensor([0x3fa37fff, 0x3fa38000, 0x3fa08001], dtype=torch.int32).view(torch.float32)
    dot = torch.full_like(exact, 1.5)
    scale = exact / dot
    assert torch.equal(dot * scale, exact)
    mixed = torch.ones_like(dot, dtype=torch.bool)
    for sign in (1, -1):
        lo, hi = wmma_bounds("gfx1151", sign * dot, dot, mixed, 32)
        low_words = torch.tensor([0x3fa3, 0x3fa3, 0x3fa0], dtype=torch.int16).view(torch.bfloat16)
        high_words = torch.tensor([0x3fa4, 0x3fa4, 0x3fa1], dtype=torch.int16).view(torch.bfloat16)
        assert torch.equal((lo * scale).bfloat16(), low_words if sign == 1 else -high_words)
        assert torch.equal((hi * scale).bfloat16(), high_words if sign == 1 else -low_words)
        assert all(torch.equal(v, sign * dot) for v in
                   wmma_bounds("gfx1151", sign * dot, dot, ~mixed, 32))
    lo, hi = wmma_bounds("gfx1151", dot, 2 * dot, ~mixed, 32)
    combined = wmma_bounds("gfx1151", dot, 2 * dot, mixed, 32)
    for actual, edge, end in zip(combined, (lo, hi), (-inf, inf)):
        assert torch.equal(actual, torch.nextafter(edge, torch.full_like(edge, end)))

    left = torch.tensor([[1., 0., -0.], [-2., -0., 1.]])
    right = torch.tensor([[-1., 3., 1.], [2., 5., -0.], [-3., 4., -3.]])
    for a, b in ((left, right), (torch.stack((left, -left)), right), (left, torch.stack((right, -right)))):
        terms = a[..., :, :, None] * b[..., None, :, :]
        assert torch.equal(negative_zero_mask(a, b), ((terms == 0) & terms.signbit()).any(-2))


def projection_bounds(torch, arch, dots, mass, negative_zero, k, scales, *, weights=1., limit=inf):
    """Bound signed WMMA cancellation before each BF16 rounding and the SwiGLU epilogue."""
    low, high = ((v * scales * weights).cuda().bfloat16()
                 for v in wmma_bounds(arch, dots, mass, negative_zero, k))
    if len(dots) == 1:
        return low[0], high[0]
    gates = [v[0].float().clamp(max=limit) for v in (low, high)]
    ups = [v[1].float().clamp(-limit, limit) for v in (low, high)]
    # The positive denominator decreases with gate. All eight corners bound the product.
    corners = torch.stack([g / (1 + (-h).exp()) * u for g in gates for h in gates for u in ups])
    return corners.amin(0).bfloat16(), corners.amax(0).bfloat16()


def check_bounds(torch, got, low, high):
    if torch.equal(low, high):
        assert torch.equal(got, low)
    else:
        assert ((low <= got) & (got <= high)).all()


def test_live_routes(rd):
    torch, arch = live()
    n, m, top = 67, 33, 2
    experts = [[make_unit((8, 2), n, 14, 2*e+p) for p in range(2)] for e in range(3)]
    gates = rd.repack_bf16_stack([tuple(u for u, _ in pair) for pair in experts], device="cuda")
    down = rd.repack_bf16_stack([pair[0][0] for pair in experts], device="cuda")
    xs = (torch.arange(m*32).reshape(m, 32) % 5 - 2).bfloat16()
    ids = (torch.arange(m*top).reshape(m, top) % 3 != 0).long() * 2
    weights = torch.linspace(.125, 1., m*top).reshape(m, top)
    ids_buf, rw_buf = ids.cuda(), weights.cuda()
    slots = rd.route(ids_buf, rw_buf, len(experts))
    order = ids.flatten().argsort(stable=True)
    replay_x = xs.repeat_interleave(top, dim=0).float()[None, :, None, :]
    tiles = torch.stack([torch.stack([w.T for _, w in experts[e]]) for e in ids.flatten()]).transpose(0, 1).float()
    dots = (replay_x @ tiles).squeeze(-2)
    mass = (replay_x.abs() @ tiles.abs()).squeeze(-2)
    negzero = negative_zero_mask(replay_x, tiles).squeeze(-2)
    k = xs.shape[-1]
    scales = torch.stack([torch.stack([u.scale for u, _ in experts[e]]) for e in ids.flatten()]).transpose(0, 1)
    assert torch.equal(rd.dump(gates).cpu(), torch.stack([torch.stack([w for _, w in pair]) for pair in experts]))
    y = rd.routed_gate_up(xs.cuda(), gates, slots, limit=2.)
    check_bounds(torch, y, *projection_bounds(
        torch, arch, dots[:, order], mass[:, order], negzero[:, order], k, scales[:, order], limit=2.))
    vals = rd.routed_down(xs[order//top].cuda(), down, slots)
    unweighted = rd.routed_down(xs.repeat_interleave(top, dim=0).cuda(), down, slots,
                                sorted_input=False, mul_weight=False)
    check_bounds(torch, unweighted, *projection_bounds(torch, arch, dots[:1], mass[:1], negzero[:1], k, scales[:1]))
    rw = weights.reshape(-1, 1)
    check_bounds(torch, vals, *projection_bounds(torch, arch, dots[:1], mass[:1], negzero[:1], k, scales[:1], weights=rw))
    # Capture rejects a synchronous device-to-host transfer. Prepare all inputs before capture.
    acts = xs.cuda()
    flat_acts = acts.repeat_interleave(top, dim=0)
    with torch.inference_mode(), torch.cuda.device(acts.device):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = rd.route(ids_buf, rw_buf, len(experts))
            sorted_y = rd.routed_gate_up(acts, gates, captured, limit=2.)
            flat_y = rd.routed_down(flat_acts, down, captured, sorted_input=False)
            summed = rd.token_sum(flat_y, top)
        graph.replay()
        assert torch.equal(sorted_y, y)
        assert torch.equal(flat_y, vals)
        assert torch.equal(summed, rd.token_sum(vals, top))
        ids_buf.copy_(torch.arange(m * top, device=acts.device).view(m, top) % len(experts))
        graph.replay()
        balanced = rd.route(ids_buf, rw_buf, len(experts))
        assert torch.equal(sorted_y, rd.routed_gate_up(acts, gates, balanced, limit=2.))
        expected = rd.routed_down(flat_acts, down, balanced, sorted_input=False)
        assert not torch.equal(expected, vals)
        assert torch.equal(flat_y, expected)
        assert torch.equal(summed, rd.token_sum(expected, top))
    total = vals.cpu().reshape(m, top, n).float().sum(1).bfloat16()
    assert torch.equal(rd.token_sum(vals, top).cpu(), total)
    assert torch.equal(rd.token_sum_shared(vals, total.cuda(), top).cpu(), total + total)


def test_live_dense_and_split_k(rd):
    torch, arch = live()
    from tessera.alphabet import BF16_GRID
    from tessera.bf16_route import prepare_bf16_unit, stream_bf16
    from tessera.export import encode_linear_planes
    from tessera.kernel_window_gemv import Plan, WindowGemvUnit, repack_window_body
    from tessera.unit_artifact import parse_unit_artifact

    fixture = torch.randn((32, 32), generator=torch.Generator().manual_seed(67))
    exported, _, _ = encode_linear_planes(fixture, grid=BF16_GRID, q256=1024, window_bits=10,
                                           name="rdna-bf16", verify=False)
    parsed = parse_unit_artifact(exported.blob, device="cpu").unit
    streamed = prepare_bf16_unit(parsed)
    tile, scales = stream_bf16(streamed)
    source = WindowGemvUnit(repack_window_body(parsed.body_bits, parsed.rates), streamed.table,
                            scales, parsed.window_bits, Plan(), family="value")
    prepared = rd.repack_bf16_unit(source, device="cuda")
    price = dict(projection_group="down", window_bits=source.window_bits)
    charge = rd.resident_bytes(source.rows, source.rep.rates, **price)
    assert rd.prepared_bytes(prepared) == charge
    borrowed = rd.repack_bf16_unit(source, device="cuda", tables=prepared.tables, table_experts=0)
    assert rd.prepared_bytes(prepared, borrowed) == charge + rd.resident_bytes(
        source.rows, source.rep.rates, table_experts=0, **price)
    dumped = rd.dump(prepared)
    assert torch.equal(dumped[0, 0].cpu().view(torch.int16), tile.view(torch.int16))
    bad_tables = prepared.tables.repeat(1, 2, 1)
    with pytest.raises(RuntimeError, match="invalid RDNA table projection count"):
        rd._extension(dumped).run((*prepared.wire.planes(), bad_tables), (), (), dumped, source.rows,
                                  source.window_bits, 1, 0, inf)
    tiles, groups = (source.rows + 63) // 64, prepared.wire.seeds.shape[3]
    short = prepared.wire.words[:32 * tiles * groups - 1]  # one entry below each group at rate 1
    with pytest.raises(RuntimeError, match="words need"):
        rd._extension(dumped).run((short, *prepared.wire.planes()[1:], prepared.tables), (), (), dumped, source.rows,
                                  source.window_bits, 1, 0, inf)
    eye = torch.eye(32, device="cuda", dtype=torch.bfloat16)
    got = rd.dense(eye, prepared).cpu()
    dot = tile.float().T
    lo, hi = wmma_bounds(arch, dot, dot.abs(), negative_zero_mask(eye.cpu().float(), dot), eye.shape[-1])
    check_bounds(torch, got, (lo * scales).bfloat16(), (hi * scales).bfloat16())

    n, m = 65, 65
    steps = (8, 1, 3, 7, 2, 5, 4, 6) * 4 + (3,)
    k = 16 * len(steps)
    cases = [make_unit(steps, n, 14, p) for p in range(2)]
    # This contiguous view starts two bytes into its allocation.
    x = torch.empty(m*k+1, device="cuda", dtype=torch.bfloat16)[1:].view(m, k)
    x.copy_((torch.arange(m*k).view(m, k) % 7 - 3).bfloat16())
    for p in (1, 2):
        wt = rd.repack_bf16_stack([tuple(unit for unit, _ in cases[:p])], device="cuda")
        acts = x.cpu().float()
        tiles = torch.stack([w.T for _, w in cases[:p]]).float()
        scales = torch.stack([unit.scale for unit, _ in cases[:p]])[:, None, :]
        low, high = projection_bounds(torch, arch, acts @ tiles, acts.abs() @ tiles.abs(),
                                      negative_zero_mask(acts, tiles), k, scales)
        for batch in (0, 1, 16, 17, 32, 33, 65):
            got = (rd.dense if p == 1 else rd.dense_gate_up)(x[:batch], wt)
            ids = torch.zeros(batch, 1, device="cuda", dtype=torch.int32)
            route = rd.route(ids, torch.ones_like(ids).float(), 1)
            single = (rd.routed_down if p == 1 else rd.routed_gate_up)(x[:batch], wt, route)
            check_bounds(torch, got, low[:batch], high[:batch])
            check_bounds(torch, single, low[:batch], high[:batch])
            if arch == "gfx1201":
                assert torch.equal(got, single)


def test_lazy_negative_views_cpu_and_boundary(rd, monkeypatch):
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")

    unit, _ = make_unit((4,), 4, 10, 3)
    wt = rd.repack_bf16_unit(unit)
    with pytest.raises(GrammarError, match="negative view"):
        rd.repack_bf16_unit(unit, tables=wt.tables._neg_view())
    neg_unit = rd.repack_bf16_unit(replace(unit, table=unit.table._neg_view()))
    assert torch.equal(rd.dump(neg_unit), -rd.dump(wt))
    assert torch.equal(rd.dump(replace(wt, tables=wt.tables._neg_view())), -rd.dump(wt))

    calls = []
    monkeypatch.setattr(rd, "_extension", lambda _: SimpleNamespace(
        run=lambda *args: calls.append(args), reduce=lambda *args: calls.append(args)))
    x = torch.tensor([[1., -0.] * 8], dtype=torch.bfloat16)
    routing = rd.route(torch.zeros(1, 1, dtype=torch.int32), torch.ones(1, 1), 1)
    rd.routed_down(
        x._neg_view(),
        replace(wt, tables=wt.tables._neg_view(), scales=wt.scales._neg_view()),
        replace(routing, rw_sorted=routing.rw_sorted._neg_view()),
    )
    got_wire, got_in, got_route = calls[-1][:3]
    assert not got_wire[-1].is_neg() and torch.equal(got_wire[-1].view(torch.uint8), (-wt.tables).view(torch.uint8))
    assert not got_in[0].is_neg() and torch.equal(got_in[0].view(torch.uint8), (-x).view(torch.uint8))
    assert not got_in[1].is_neg() and torch.equal(got_in[1].view(torch.uint8), (-wt.scales).view(torch.uint8))
    assert not got_route[-1].is_neg() and torch.equal(got_route[-1].view(torch.uint8), (-routing.rw_sorted).view(torch.uint8))

    # Integer wire planes must not be two's-complement mangled.
    rd.dense(x, replace(wt, wire=replace(wt.wire, words=wt.wire.words._neg_view())))
    assert calls[-1][0][0].is_neg()

    routed = torch.tensor([[1., -2.]], dtype=torch.bfloat16)
    shared = torch.tensor([[3., -0.]], dtype=torch.bfloat16)
    rd.token_sum(routed._neg_view(), 1, shared=shared._neg_view())
    assert not calls[-1][0].is_neg() and torch.equal(calls[-1][0].view(torch.uint8), (-routed).view(torch.uint8))
    assert not calls[-1][1][0].is_neg() and torch.equal(calls[-1][1][0].view(torch.uint8), (-shared).view(torch.uint8))


def test_lazy_negative_views_on_rdna(rd):
    torch, _ = live()
    unit, _ = make_unit((4,), 4, 10, 5, table=torch.ones(1024, dtype=torch.bfloat16))
    unit = replace(unit, scale=torch.ones(4, dtype=torch.float32))
    wt = rd.repack_bf16_unit(unit, device="cuda")
    x = torch.ones((2, 16), device="cuda", dtype=torch.bfloat16)
    routing = rd.route(torch.zeros((2, 1), dtype=torch.int32, device="cuda"),
                       torch.full((2, 1), 0.5, device="cuda"), 1)

    y = rd.dense(x, wt)
    assert torch.equal(rd.dense(x._neg_view(), wt), -y)
    assert torch.equal(rd.dense(x, replace(wt, scales=wt.scales._neg_view())), -y)
    assert torch.equal(rd.dense(x, replace(wt, tables=wt.tables._neg_view())), -y)
    assert torch.equal(rd.dump(replace(wt, tables=wt.tables._neg_view())), -rd.dump(wt))
    down = rd.routed_down(x, wt, routing)
    assert torch.equal(rd.routed_down(x, wt, replace(routing, rw_sorted=routing.rw_sorted._neg_view())), -down)
    shared = torch.full((1, 4), 3., device="cuda", dtype=torch.bfloat16)
    assert torch.equal(rd.token_sum(down._neg_view(), 2, shared=shared._neg_view()),
                       -rd.token_sum(down, 2, shared=shared))

    ext = rd._extension(x)
    for rows_n in (2, 0):
        xr = x[:rows_n]
        r = rd.route(torch.zeros((rows_n, 1), dtype=torch.int32, device="cuda"),
                     torch.ones((rows_n, 1), device="cuda"), 1)
        weights = [*wt.wire.planes(), wt.tables]
        inputs = [xr, wt.scales]
        route_idx = [r.offsets, r.flat_sorted, r.superblocks(16), r.rw_sorted]
        out = torch.empty((rows_n, 4), device="cuda", dtype=torch.bfloat16)

        with pytest.raises(RuntimeError, match="negative view"):
            ext.run(weights, inputs, route_idx, out._neg_view(), 4, 10, 1, 1, inf, 16)
        for i in range(len(weights)):
            bad = list(weights)
            bad[i] = bad[i]._neg_view()
            with pytest.raises(RuntimeError, match="negative view"):
                ext.run(bad, inputs, route_idx, out, 4, 10, 1, 1, inf, 16)
        for i in range(len(inputs)):
            bad = list(inputs)
            bad[i] = bad[i]._neg_view()
            with pytest.raises(RuntimeError, match="negative view"):
                ext.run(weights, bad, route_idx, out, 4, 10, 1, 1, inf, 16)
        for i in range(len(route_idx)):
            bad = list(route_idx)
            bad[i] = bad[i]._neg_view()
            with pytest.raises(RuntimeError, match="negative view"):
                ext.run(weights, inputs, bad, out, 4, 10, 1, 1, inf, 16)

        routed = torch.ones((rows_n, 4), device="cuda", dtype=torch.bfloat16)
        sh = torch.ones((rows_n, 4), device="cuda", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="negative view"):
            ext.reduce(routed, [sh], out._neg_view(), 1)
        with pytest.raises(RuntimeError, match="negative view"):
            ext.reduce(routed._neg_view(), [sh], out, 1)
        with pytest.raises(RuntimeError, match="negative view"):
            ext.reduce(routed, [sh._neg_view()], out, 1)


def test_split_k_order_invariant_across_batches_and_routing(rd):
    """Non-associative FP32 cancellation must produce identical BF16 bits across M and routing."""
    torch, arch = live()
    from torch.utils._python_dispatch import TorchDispatchMode
    from tessera.kernel_window_gemv import Plan, WindowGemvUnit
    from window_pack_reference import pack_bitstream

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

    n, g, window = 4096, 256, 12
    k = 16 * g
    # Table maps even states -> 1.0 and odd states -> 4096.0.
    table = torch.where(
        (torch.arange(1 << window) & 1) == 1,
        torch.tensor(4096., dtype=torch.bfloat16),
        torch.tensor(1., dtype=torch.bfloat16),
    )

    def make_cancel_unit(rows):
        body = torch.zeros((rows, k), dtype=torch.uint16)
        for grp in (0, 128, 192):
            body[:, grp * 16] = 1
        rep = pack_bitstream(body, (4,) * k)
        return WindowGemvUnit(
            rep, table, torch.ones(rows, dtype=torch.float32), window, Plan(),
            family="value", initial_state=torch.zeros(k, dtype=torch.int32),
        )

    unit = make_cancel_unit(n)
    wt_d = rd.repack_bf16_unit(unit, device="cuda")

    # 4096 * 4096 = 2^24 (ULP = 2.0, half-ULP = 1.0):
    #   Row A: P0=+2^24 (g=0), P1=+32.0 (64 x 0.5 in g=64..127), P2=0, P3=-2^24 (g=192) -> tree=32.0, 2-part/1-part=0.0.
    #   Row B: P0=+0.5 (g=1), P1=0, P2=+2^24 (g=128), P3=-2^24 (g=192) -> tree=0.5, left-fold/1-part=0.0.
    row_a = torch.zeros((k,), dtype=torch.bfloat16)
    row_a[0] = 4096.
    row_a[64 * 16:128 * 16:16] = 0.5
    row_a[192 * 16] = -4096.
    row_b = torch.zeros((k,), dtype=torch.bfloat16)
    row_b[16] = 0.5
    row_b[128 * 16] = 4096.
    row_b[192 * 16] = -4096.
    pair_rows = torch.stack((row_a, row_b), dim=0)

    seen_slices = set()
    ref_dense = None
    for m in (2, 16, 32, 64, 128, 256):
        x = pair_rows.repeat(m // 2, 1).cuda()
        with RecordPartials() as rec:
            y = rd.dense(x, wt_d)
        seen_slices.add(rec.live_slices())
        y_bits = y.view(torch.int16).cpu()
        if ref_dense is None:
            ref_dense = y_bits[:2]
            if arch == "gfx1201":
                want_a = torch.tensor(32., dtype=torch.bfloat16).view(torch.int16).item()
                want_b = torch.tensor(0.5, dtype=torch.bfloat16).view(torch.int16).item()
                assert (ref_dense[0] == want_a).all(), f"row A got {ref_dense[0, 0].item():#x} expected {want_a:#x}"
                assert (ref_dense[1] == want_b).all(), f"row B got {ref_dense[1, 0].item():#x} expected {want_b:#x}"
        assert torch.equal(y_bits, ref_dense.repeat(m // 2, 1)), f"W4A16 dense drift at M={m}"
    assert len(seen_slices) >= 2 and 1 in seen_slices, f"expected varying live_slices including 1, got {sorted(seen_slices)}"

    # Routed E=4: expert 0 gets 2 rows alone, 2 rows alongside 62 rows to expert 1, or 128 rows.
    wt_e = rd.repack_bf16_stack([unit] * 4, table_experts=1, tables_per_expert=1, device="cuda")
    routed_slices = set()
    for ids_list, check_rows in (([0, 0], 2), ([0, 0] + [1] * 62, 2), ([0] * 128, 128)):
        ids = torch.tensor(ids_list, dtype=torch.int32, device="cuda")[:, None]
        rw = torch.ones((len(ids_list), 1), device="cuda")
        x = pair_rows.repeat(len(ids_list) // 2, 1).cuda()
        routing = rd.route(ids, rw, 4)
        with RecordPartials() as rec:
            y = rd.routed_down(x, wt_e, routing, sorted_input=False)
        routed_slices.add(rec.live_slices())
        assert torch.equal(y[:check_rows].view(torch.int16).cpu(), ref_dense.repeat(check_rows // 2, 1)), (
            f"W4A16 routed drift for routes={len(ids_list)}"
        )
    assert len(routed_slices) >= 2 and 1 in routed_slices, (
        f"expected varying routed live_slices including 1, got {sorted(routed_slices)}"
    )

    # Gate/up (P=2, N=1408, G=256 -> canonical_parts=8): verify invariance across slices including 1.
    u_gu = make_cancel_unit(1408)
    wt_gu = rd.repack_bf16_stack([(u_gu, u_gu)], table_experts=1, tables_per_expert=1, device="cuda")
    gu_slices = set()
    ref_gu = None
    for m in GATE_UP_BATCHES:
        x = pair_rows.repeat(m // 2, 1).cuda()
        with RecordPartials() as rec:
            y = rd.dense_gate_up(x, wt_gu)
        gu_slices.add(rec.live_slices())
        y_bits = y.view(torch.int16).cpu()
        if ref_gu is None:
            ref_gu = y_bits[:2]
        assert torch.equal(y_bits, ref_gu.repeat(m // 2, 1)), f"W4A16 gate_up dense drift at M={m}"
    assert len(gu_slices) >= 3 and 1 in gu_slices, f"expected varying gate_up slices including 1, got {sorted(gu_slices)}"


def test_route_builds_tables_with_one_native_pack_on_rocm(rd, monkeypatch):
    _rdna_route_checks.native_pack_wiring(rd, monkeypatch, {16})


def test_route_pack_matches_torch_tables(rd):
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm device")
    _rdna_route_checks.matches_torch_tables(rd)


def test_topk_route_builds_tables_with_one_native_launch_on_rocm(rd, monkeypatch):
    _rdna_route_checks.topk_native_wiring(rd, monkeypatch, {16})


def test_topk_route_pack_matches_reference(rd):
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm device")
    _rdna_route_checks.topk_matches_reference(rd)
