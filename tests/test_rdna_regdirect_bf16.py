"""Check BF16 fragment storage, independent window replay and the Wave32 entry points."""
from dataclasses import replace
from math import inf, ldexp
import os
from pathlib import Path
import subprocess
import sys

import pytest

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
                      table_experts=0) == 128*2*2*(22+4) + 4*2*5 + 8*3 + 4*2*2*65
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
    with pytest.raises(GrammarError, match="routing_weights"):
        rd.route(torch.zeros(1, 1, dtype=torch.int32), torch.ones(1, 1, dtype=torch.bfloat16), 1)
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
    from hashlib import sha256
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")
    from torch.utils import cpp_extension
    from tessera import rdna_quant
    from tessera.jit_build_lock import GUARDED_BUILD_SUFFIX

    build = tmp_path / ("ext" + GUARDED_BUILD_SUFFIX)
    build.mkdir()
    monkeypatch.setattr(cpp_extension, "_get_build_directory", lambda *a, **k: str(build))
    monkeypatch.setattr(rdna_quant, "ensure_toolchain_on_path", lambda *_: None)
    monkeypatch.setattr(torch.version, "hip", "7.1")
    monkeypatch.setattr(rdna_quant, "probed_platform_token", lambda *_: "gfx1151")
    pinned = []
    monkeypatch.setattr(rdna_quant, "pin_build_arch", lambda arch, _: pinned.append(arch))
    monkeypatch.setattr(cpp_extension, "load", lambda **settings: settings)
    rdna_quant._load.cache_clear()
    try:
        call = rd._extension(SimpleNamespace(is_cuda=True, device="cuda:0"))
    finally:
        rdna_quant._load.cache_clear()
    assert pinned == ["gfx1151"]
    assert call["sources"] == [str(build / "rdna_regdirect_bf16.cu")]
    assert "--offload-arch=gfx1151" in call["extra_cuda_cflags"]
    source = Path(rd.__file__).parent / "serving" / "csrc"
    files = ["rdna_regdirect_bf16.cu", "rdna_regdirect_bf16.cuh", "rdna_regdirect_common.cuh", "rdna_wmma.cuh"]
    contents = [(source / name).read_bytes() for name in files]
    assert [(build / name).read_bytes() for name in files] == contents
    assert sha256(b"".join(sha256(data).digest() for data in contents)).hexdigest() in call["name"]


def test_routing_peak_and_capture(rd):
    torch = pytest.importorskip("torch")
    ids = torch.full((64, 1), 2, dtype=torch.int32)
    weights = torch.ones_like(ids, dtype=torch.float32)
    with torch.inference_mode():
        eager = rd._route_index(ids, weights, 8, capture=False)
        assert eager.superblocks(64).tolist() == [0, 0, 0, 1, 1, 1, 1, 1, 1]
        assert eager.superblocks(32)[-1].item() == 2
        captured = rd._route_index(ids, weights, 8, capture=True)
        assert set(captured.prefixes) == {16}
        ids[0] = -1
        for n in (4, 64):
            with pytest.raises(GrammarError, match="expert_ids must lie within the expert stack"):
                rd._route_index(ids[:n], weights[:n], 8, capture=False)


def live():
    torch = pytest.importorskip("torch")
    from tessera.rdna_quant import SUPPORTED_RDNA_ARCHS, probed_platform_token
    arch = probed_platform_token(0, torch) if torch.version.hip and torch.cuda.is_available() else None
    if arch not in SUPPORTED_RDNA_ARCHS:
        pytest.skip("requires live ROCm gfx1151 or gfx1201")
    return torch, arch


def wmma_bounds(torch, arch, dot, mass, groups, *, signed_zero=None):
    if arch != "gfx1151":
        return dot, dot
    if signed_zero is not None:
        # An identity row has one selected product. Negative zero terms can shift it by one FP32 ULP.
        return tuple(torch.where(signed_zero, torch.nextafter(dot, torch.full_like(dot, end)), dot)
                     for end in (-inf, inf))
    # gfx1151.wmma.ones_complement.v1 (tests/csrc/check_rdna_wmma_arith.py, #1873).
    # At each atom, |incoming exact dot| + group mass <= total mass. Earlier error may
    # grow by 1 + eps. For G <= 256, (1 + eps)**G - 1 <= (G + 1)*eps, eps = 2**-22.
    error = ldexp(1., -22) * (groups + 1) * mass * (mass > dot.abs())
    return dot - error, dot + error


@pytest.mark.parametrize("groups", [2, 35, 256])
def test_chained_wmma_residual(groups):
    from math import expm1, log1p

    torch = pytest.importorskip("torch")
    dot = torch.tensor([0., -2., 2.])
    mass = torch.full_like(dot, 2.)
    lo, hi = wmma_bounds(torch, "gfx1151", dot, mass, groups)
    # Put all mass in the first atom. The next atoms can propagate its error in C.
    eps = 2.**-22
    propagated = 2 * expm1(groups * log1p(eps))
    budget = 2 * (groups + 1) * eps
    assert propagated <= hi[0].item() <= budget
    assert propagated <= -lo[0].item() <= budget
    assert torch.equal(lo[1:], dot[1:]) and torch.equal(hi[1:], dot[1:])
    assert all(torch.equal(v, dot) for v in wmma_bounds(torch, "gfx1201", dot, mass, groups))


def test_signed_zero_rounding_neighbors():
    torch = pytest.importorskip("torch")
    # The odd and even midpoints choose different neighbors at an exact tie.
    exact = torch.tensor([0x3fa37fff, 0x3fa38000, 0x3fa08001], dtype=torch.int32).view(torch.float32)
    dot = torch.full_like(exact, 1.5)
    scale = exact / dot
    assert torch.equal(dot * scale, exact)
    mixed = torch.ones_like(dot, dtype=torch.bool)
    for sign in (1, -1):
        lo, hi = wmma_bounds(torch, "gfx1151", sign * dot, dot, 2, signed_zero=mixed)
        low_words = torch.tensor([0x3fa3, 0x3fa3, 0x3fa0], dtype=torch.int16).view(torch.bfloat16)
        high_words = torch.tensor([0x3fa4, 0x3fa4, 0x3fa1], dtype=torch.int16).view(torch.bfloat16)
        assert torch.equal((lo * scale).bfloat16(), low_words if sign == 1 else -high_words)
        assert torch.equal((hi * scale).bfloat16(), high_words if sign == 1 else -low_words)
        assert all(torch.equal(v, sign * dot) for v in
                   wmma_bounds(torch, "gfx1151", sign * dot, dot, 2, signed_zero=~mixed))


def projection_bounds(torch, arch, dots, mass, groups, scales, *, weights=1., limit=inf):
    """Bound signed WMMA cancellation before each BF16 rounding and the SwiGLU epilogue."""
    low, high = ((v * scales * weights).cuda().bfloat16() for v in wmma_bounds(torch, arch, dots, mass, groups))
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
    def products(absolute):
        return torch.stack([torch.stack([(w.float().abs() @ xs[f//top].float().abs() if absolute
                                          else w.float() @ xs[f//top].float()) for _, w in experts[e]])
                            for f, e in enumerate(ids.flatten())]).transpose(0, 1)

    dots, mass = products(False), products(True)
    groups = xs.shape[1] // 16
    scales = torch.stack([torch.stack([u.scale for u, _ in experts[e]]) for e in ids.flatten()]).transpose(0, 1)
    assert torch.equal(rd.dump(gates).cpu(), torch.stack([torch.stack([w for _, w in pair]) for pair in experts]))
    y = rd.routed_gate_up(xs.cuda(), gates, slots, limit=2.)
    check_bounds(torch, y, *projection_bounds(torch, arch, dots[:, order], mass[:, order], groups, scales[:, order], limit=2.))
    vals = rd.routed_down(xs[order//top].cuda(), down, slots)
    unweighted = rd.routed_down(xs.repeat_interleave(top, dim=0).cuda(), down, slots,
                                sorted_input=False, mul_weight=False)
    check_bounds(torch, unweighted, *projection_bounds(torch, arch, dots[:1], mass[:1], groups, scales[:1]))
    rw = weights.reshape(-1, 1)
    check_bounds(torch, vals, *projection_bounds(torch, arch, dots[:1], mass[:1], groups, scales[:1], weights=rw))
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
    eye = torch.eye(32, device="cuda", dtype=torch.bfloat16)
    got = rd.dense(eye, prepared).cpu()
    dot = tile.float()
    exact = dot * scales[:, None]
    if arch == "gfx1151":
        # Zero times a negative weight contributes -0. One residual can tip an exact BF16 tie.
        signs = dot.signbit()
        mixed = signs.any(1) & ~signs.all(1)
        lo, hi = wmma_bounds(torch, arch, dot, dot.abs(), dot.shape[1] // 16,
                             signed_zero=mixed[:, None])
        check_bounds(torch, got, (lo * scales[:, None]).T.bfloat16(), (hi * scales[:, None]).T.bfloat16())
    else:
        assert torch.equal(got, exact.T.bfloat16())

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
        dots = torch.stack([acts @ w.float().T for _, w in cases[:p]])
        mass = torch.stack([acts.abs() @ w.float().abs().T for _, w in cases[:p]])
        scales = torch.stack([unit.scale for unit, _ in cases[:p]])[:, None, :]
        low, high = projection_bounds(torch, arch, dots, mass, len(steps), scales)
        for batch in (0, 1, 16, 17, 32, 33, 65):
            got = (rd.dense if p == 1 else rd.dense_gate_up)(x[:batch], wt)
            ids = torch.zeros(batch, 1, device="cuda", dtype=torch.int32)
            route = rd.route(ids, torch.ones_like(ids).float(), 1)
            single = (rd.routed_down if p == 1 else rd.routed_gate_up)(x[:batch], wt, route)
            check_bounds(torch, got, low[:batch], high[:batch])
            check_bounds(torch, single, low[:batch], high[:batch])
            if arch == "gfx1201":
                assert torch.equal(got, single)
