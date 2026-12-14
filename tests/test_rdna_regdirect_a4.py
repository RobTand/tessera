"""Compare the RDNA W4A4 fragment to the original column streams and scale plane."""
from dataclasses import replace
from pathlib import Path
import os
import subprocess
from types import SimpleNamespace

import pytest

import _rdna_route_checks

from tessera.errors import GrammarError


@pytest.fixture
def rd():
    import tessera.rdna_regdirect_a4 as module
    return module


def test_byte_price(rd):
    rates = [1] * 16 + [8] * 16
    # Two tiles, three experts, two projections and two K groups.
    planes = 3 * 2 * (2 * 64 * 9 + 2 * (32 + 2 * 32))
    indices = 4 * 3 * (2 * 2 + 1) + 8 * 4
    for te in (0, 1, 3):
        for nt in (1, 2):
            assert rd.resident_bytes(66, rates, projection_group="gate_up", window_bits=14,
                                     experts=3, table_experts=te, tables_per_expert=nt) == (
                planes + indices + 3 * 2 * (16 + 4) + te * nt * 16384)


@pytest.mark.parametrize("field,value,match", [
    ("rows", 1, "rows"), ("rows", 1.5, "rows"), ("rates", (1,) * 17, "16"),
    ("rates", (2,) * 15 + (3,), "16"), ("rates", (9,) * 16, "rate"),
    ("rates", (1.5,) * 16, "rate"), ("window_bits", 15, "window"),
    ("projection_group", "gate", "projection"), ("experts", 0, "expert"),
    ("tables_per_expert", 2, "table"), ("table_experts", 2, "table")])
def test_price_refusals(rd, field, value, match):
    args = dict(rows=16, rates=(1,) * 16, projection_group="down", window_bits=10)
    args[field] = value
    with pytest.raises(GrammarError, match=match):
        rd.resident_bytes(**args)


def test_launch_geometry(rd, tmp_path):
    root = Path(__file__).resolve().parents[1]
    exe = tmp_path / "launch_shape"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-x", "c++", "-I", root / "src/tessera/serving/csrc",
                    root / "tests/csrc/test_rdna_regdirect_a4.hip", "-o", exe], check=True)
    subprocess.run([exe], check=True)


def sample(steps, n=134, l=14, seed=1, half=16):
    torch = pytest.importorskip("torch")
    from tessera.compact_prep import WindowLutUnit
    from tessera.decode import replay_window
    from tessera.lane_planes import pack_scale_nibbles
    from window_pack_reference import pack_bitstream

    rng = torch.Generator().manual_seed(seed)
    k = 16 * len(steps)
    rates = tuple(r for r in steps for _ in range(16))
    body = torch.stack([torch.randint(1 << r, (n // 2,), generator=rng) for r in rates], -1)
    initial = torch.randint(1 << l, (k,), generator=rng)
    tab = torch.randint(256, (1 << l,), dtype=torch.uint8, generator=rng)
    scales = torch.randint(16, (n, k // half), generator=rng)
    lut = torch.arange(0x30, 0x40, dtype=torch.uint8)
    unit = WindowLutUnit(pack_bitstream(body, rates), tab, pack_scale_nibbles(scales, n, k, half),
                         lut, 0.5 * seed, l, n, k, 2, half, initial.int(), 0)
    pairs = torch.cat([tab[replay_window(b, l, r, s)] for r, b, s in
                       zip(steps, body.split(16, -1), initial.split(16))], -1)
    codes = torch.stack((pairs >> 4, pairs & 15), 1).reshape(n, k)
    return unit, codes, lut[scales]


@pytest.mark.parametrize("l", range(10, 15))
def test_all_rates_and_physical_storage(rd, l):
    torch = pytest.importorskip("torch")
    first = (7, 1, 8, 3, 5, 2, 6, 4, 1)
    a, wa, sa = sample(first, l=l)
    b, wb, sb = sample(tuple(reversed(first)), l=l, seed=2)
    for distinct in (False, True):
        u = replace(a, codes=a.codes ^ 0xff) if distinct else a
        v = replace(b, codes=b.codes ^ 0xff) if distinct else b
        wire = rd.repack_a4_stack([(a, u), (b, v)], tables_per_expert=1 + distinct)
        assert wire.seeds.shape == (2, 1, 2, len(first), 16)
        assert torch.equal(rd.decode_a4_fragment(wire), torch.stack([
            torch.stack((w, w ^ (15 if distinct else 0))) for w in (wa, wb)]))
        assert wire.kperm[0].tolist() == sorted(range(len(first)), key=first.__getitem__)
        for e, scale in enumerate((sa, sb)):
            for p in range(2):
                packed = wire.scale_plane[e, :, p].transpose(0, 1).reshape(len(first), -1)
                plane = torch.stack((packed >> 4, packed & 15), -1).flatten(1)[:, :a.rows]
                assert torch.equal(wire.scale_lut[e, p][plane.long()], scale.T)
        opts = dict(projection_group="gate_up", window_bits=l, tables_per_expert=1 + distinct)
        rates = [a.rep.rates, b.rep.rates]
        physical = sum(t.untyped_storage().nbytes() for t in wire.planes())
        assert rd.prepared_bytes(wire) == rd.resident_bytes(a.rows, rates, **opts) == physical
        assert rd.resident_bytes(a.rows, rates, table_experts=0, **opts) == physical - wire.tables.nbytes
    one = rd.repack_a4_unit(a)
    shared = rd.repack_a4_stack([(a,), (a,)], tables=one.tables)
    assert shared.tables.data_ptr() == one.tables.data_ptr()
    assert rd.prepared_bytes(one, shared) == rd.prepared_bytes(one) + rd.prepared_bytes(shared) - one.tables.nbytes


def test_word_lines_and_selected_tiles(rd):
    torch = pytest.importorskip("torch")
    rates = (8, 1, 7, 2, 6, 3, 5, 4)
    a, wa, _ = sample(rates, n=192)
    b, wb, _ = sample(rates[::-1], n=192, seed=2)
    wire = rd.repack_a4_stack([(a, a), (b, b)])
    # Each line must match the same word from 16 independent source columns.
    lines = wire.words.view(2, 3, 2, -1, 16)
    for expert, unit in enumerate((a, b)):
        for r, _, _, base in unit.rep.runs.tolist():
            cols = unit.rep.words[base:base + 16 * 16 * r].view(16, 16, r)
            lo = (r - 1) * r // 2
            assert torch.equal(lines[expert, :, 0, lo:lo+r], cols[:, :3].permute(1, 2, 0))
    expected = torch.stack((wa, wb))[:, None].expand(-1, 2, -1, -1)
    for tiles in ([0, 1], [2, 0], [2, 1, 0], [1], [0, 2]):
        sub = wire.tile_rows(tiles)
        rd._wire(sub)
        assert sub.seeds.shape == (2, 1 if tiles == [0, 1] else len(tiles), 2, len(rates), 16)
        rows = torch.cat([expected[:, :, k*64:(k+1)*64] for k in tiles], 2)
        assert torch.equal(rd.decode_a4_fragment(sub), rows)
        assert torch.equal(rd.decode_a4_fragment(sub.tile_rows([0])), rows[:, :, :64])


def test_identity_requires_every_table_and_current_version(rd, monkeypatch):
    torch = pytest.importorskip("torch")
    unit, _, _ = sample((8,), l=10)
    unit = replace(unit, codes=torch.arange(1024).byte())
    with torch.inference_mode():
        wire = rd.repack_a4_stack([(unit, unit)] * 2)
    with monkeypatch.context() as warm:
        warm.setattr(torch, "equal", lambda *_: pytest.fail("read a prepared table again"))
        assert rd._is_identity_table(wire.tables, 10)
    assert not rd._is_identity_table(wire.tables, 11)
    changed = replace(wire, tables=wire.tables.clone())
    changed.tables[-1, -1, -1] ^= 1
    assert not rd._is_identity_table(changed.tables, 10)
    calls = []
    monkeypatch.setattr(rd, "_extension", lambda _: SimpleNamespace(
        run=lambda *args, identity_table: calls.append(identity_table)))
    rd.dump(wire)
    rd.dump(changed)
    wire.tables[-1, -1, -1] ^= 1
    rd.dump(wire)
    assert calls == [True, False, False]
    with torch.inference_mode():
        bank = changed.tables.clone()
        bank[-1, -1, -1] ^= 1
        assert rd._is_identity_table(bank, 10)
        bank[0, 0, 0] ^= 1
        assert not rd._is_identity_table(bank, 10)


def test_serialized_window(rd):
    torch = pytest.importorskip("torch")
    from tessera.compact_prep import parse_compact_wire
    from tessera.decode import replay_window
    from tessera.unit_artifact import _window_unit
    from window_lut_reference import prepare_reference, window_blob

    disk = parse_compact_wire(window_blob(512, rows=128, cols=256), "cpu")
    unit = prepare_reference(disk)
    src = _window_unit(disk.metadata, "cpu").unit
    pairs = src.window_codes.long()[replay_window(src.body_bits, 14, 4)]
    codes = torch.stack((pairs >> 4, pairs & 15), 1).reshape(128, 256).byte()
    assert torch.equal(rd.decode_a4_fragment(rd.repack_a4_unit(unit))[0, 0], codes)


def test_api_validation_and_loader(rd, monkeypatch):
    torch = pytest.importorskip("torch")
    from tessera import rdna_quant
    unit, _, _ = sample((3,), n=2)
    for field, value in [("arity", 1), ("half", 32), ("initial_state", torch.full((16,), 1 << 14)),
                         ("codes", unit.codes.float()), ("scale_plane", unit.scale_plane[:0]),
                         ("scale_lut", unit.scale_lut[:2])]:
        with pytest.raises(GrammarError, match=field):
            rd.repack_a4_unit(replace(unit, **{field: value}))
    down, gu = rd.repack_a4_unit(unit), rd.repack_a4_stack([(unit, unit)])
    x, s = torch.zeros(1, 8, dtype=torch.uint8), torch.zeros(1, 1, dtype=torch.uint8)
    with monkeypatch.context() as guard:
        guard.setattr(rd, "_extension", lambda *_: pytest.fail("loaded before validation"))
        for invalid in (0, -1, float("nan"), float("inf")):
            with pytest.raises(GrammarError, match="input_global"):
                rd.dense(down, x, s, input_global=invalid)
            with pytest.raises(GrammarError, match="swiglu_limit"):
                rd.dense_gate_up(gu, x, s, limit=invalid)
        for bad_x, bad_s in ((x.float(), s), (x[:, :-1], s), (x, s.float()), (x, s[:0])):
            with pytest.raises(GrammarError, match="activat"):
                rd.dense(down, bad_x, bad_s)
    monkeypatch.delenv("TESSERA_LOAD_BUILT", raising=False)
    with pytest.raises(ValueError, match="ROCm"):
        rd.dense(down, x, s)
    monkeypatch.setattr(torch.version, "hip", "7.1")
    monkeypatch.setattr(rdna_quant, "probed_platform_token", lambda *_: "gfx1100")
    faux = SimpleNamespace(is_cuda=True, device="cuda:0")
    with pytest.raises(ValueError, match="gfx1100"):
        rd._extension(faux)
    monkeypatch.setattr(rdna_quant, "probed_platform_token", lambda *_: "gfx1151")
    monkeypatch.setattr(rdna_quant, "_load", lambda *args: args)
    assert rd._extension(faux) == (
        "gfx1151",
        ("rdna_regdirect_a4.cu", "rdna_regdirect_a4.cuh", "rdna_regdirect_common.cuh", "rdna_quant.cuh"),
        ("-ffp-contract=off",),
    )


def test_read_only_source_staging(rd, monkeypatch, tmp_path):
    from _rdna_staging_check import assert_stages_and_hashes_transitive_includes

    assert_stages_and_hashes_transitive_includes(rd, monkeypatch, tmp_path)


@pytest.mark.parametrize("routed", [False, True])
def test_gate_quant_refusals(rd, monkeypatch, routed):
    op = rd.routed_gate_up_quant if routed else rd.dense_gate_up_quant
    torch = pytest.importorskip("torch")
    unit, _, _ = sample((4,), n=16, l=10)
    wire = rd.repack_a4_stack([(unit, unit)])
    x = torch.zeros((2, 8), dtype=torch.uint8)
    s = torch.ones((2, 1), dtype=torch.uint8)
    args = (rd.route(torch.zeros(2, 1, dtype=torch.int32), torch.ones(2, 1), 1),) if routed else ()
    monkeypatch.delenv("TESSERA_LOAD_BUILT", raising=False)
    with pytest.raises(ValueError, match="ROCm"):
        op(wire, x, s.view(torch.float8_e4m3fn), *args, output_global=1.75)
    monkeypatch.setattr(rd, "_extension", lambda *_: pytest.fail("loaded before validation"))
    for value in (None, False, 0, -1, float("inf"), float("nan"), 1e-50, 1e50):
        with pytest.raises(GrammarError, match="output_global"):
            op(wire, x, s, *args, output_global=value)
    with pytest.raises(GrammarError, match="rows.*16"):
        op(replace(wire, rows=14), x, s, *args)
    with pytest.raises(GrammarError, match="projection"):
        op(rd.repack_a4_unit(unit), x, s, *args)
    with pytest.raises(GrammarError, match="activation scales"):
        op(wire, x, s.float(), *args)


def test_down_sum_refusals(rd, monkeypatch):
    op = rd.routed_down_sum
    torch = pytest.importorskip("torch")
    unit, _, _ = sample((4,), n=18, l=10)
    down = rd.repack_a4_unit(unit)
    routing = rd.route(torch.zeros(2, 4, dtype=torch.int32), torch.ones(2, 4), 1)
    x = torch.zeros((8, 8), dtype=torch.uint8)
    s = torch.ones((8, 1), dtype=torch.uint8)
    monkeypatch.delenv("TESSERA_LOAD_BUILT", raising=False)
    with pytest.raises(ValueError, match="ROCm"):
        op(down, x, s, routing, shared=torch.zeros(2, 18, dtype=torch.bfloat16))
    monkeypatch.setattr(rd, "_extension", lambda *_: pytest.fail("loaded before validation"))
    for shared in (torch.zeros(8, 18, dtype=torch.bfloat16), torch.zeros(2, 18),
                   torch.zeros(2, 36, dtype=torch.bfloat16)[:, ::2],
                   torch.empty(2, 18, device="meta", dtype=torch.bfloat16)):
        with pytest.raises(GrammarError, match="shared"):
            op(down, x, s, routing, shared=shared)
    with pytest.raises(GrammarError, match="projection"):
        op(rd.repack_a4_stack([(unit, unit)]), x, s, routing)
    with pytest.raises(GrammarError, match="route"):
        op(down, x[:2], s[:2], routing)


@pytest.mark.parametrize("op", ["token_sum", "routed_down_sum"])
def test_sum_reads_negative_views(rd, monkeypatch, op):
    torch = pytest.importorskip("torch")
    shared = torch.full((1, 16), 3, dtype=torch.bfloat16)
    routed = torch.arange(32, dtype=torch.bfloat16).reshape(2, 16)

    def check_storage(tensor, expected):
        raw = tensor.new_empty(0).set_(tensor.untyped_storage(), tensor.storage_offset(), tensor.shape, tensor.stride())
        assert torch.equal(raw, expected), "native code reads unnegated tensor storage"

    def run(*args, identity_table):
        assert not identity_table
        check_storage(args[-1], shared.neg())

    def reduce(tensor, add, *_):
        check_storage(tensor, routed.neg())
        check_storage(add[0], shared.neg())

    monkeypatch.setattr(rd, "_extension", lambda _: SimpleNamespace(run=run, reduce=reduce))
    negative = torch._neg_view(shared)
    if op == "token_sum":
        rd.token_sum(torch._neg_view(routed), 2, shared=negative)
    else:
        unit, _, _ = sample((4,), n=16, l=10)
        routing = rd.route(torch.zeros(1, 2, dtype=torch.int32), torch.ones(1, 2), 1)
        x = torch.zeros((2, 8), dtype=torch.uint8)
        s = torch.ones((2, 1), dtype=torch.uint8)
        rd.routed_down_sum(rd.repack_a4_unit(unit), x, s, routing, shared=negative)


def live():
    torch = pytest.importorskip("torch")
    from tessera.rdna_quant import probed_platform_token
    if not torch.version.hip or not torch.cuda.is_available() or probed_platform_token(0, torch) not in {"gfx1151", "gfx1201"}:
        pytest.skip("requires a gfx1151 or gfx1201 ROCm device")
    return torch


def e2m1(nib):
    import torch
    mag = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=nib.device)[(nib & 7).long()]
    return torch.where(nib < 8, mag, -mag)


def test_fused_graph_parity(rd):
    dense, gate, down = rd.dense_gate_up_quant, rd.routed_gate_up_quant, rd.routed_down_sum
    torch = live()
    from tessera.rdna_quant import e2m1_group16_ue4m3_static as quant

    unit, _, _ = sample((4,) * 32, n=80, l=12)
    experts = [replace(unit, global_scale=(e + 1) / 128) for e in range(4)]
    single = rd.repack_a4_stack([(unit, unit)]).to("cuda")
    gu = rd.repack_a4_stack([(u, u) for u in experts]).to("cuda")
    dn = rd.repack_a4_stack([(u,) for u in experts]).to("cuda")
    gen = torch.Generator().manual_seed(913)
    x = torch.randint(256, (8, 256), generator=gen, dtype=torch.uint8).cuda()
    s = torch.full((8, 32), 0x38, dtype=torch.uint8, device="cuda")
    s[0] = 0
    s[1, 0] = 0x7f
    ids = torch.zeros((4, 2), dtype=torch.int32, device="cuda")
    rw = torch.tensor([[.5, -.25], [.125, 2.], [-1., .25], [.75, -.5]], device="cuda")
    shared = torch.randn((4, 80), generator=gen).bfloat16().cuda()
    ext = rd._extension(x)
    q, sb = x.new_empty((8, 40)), s.new_empty((8, 5))
    for wire, n, global_scale, reason in ((dn, 80, 1., "projection"), (single, 78, 1., "rows.*16"),
                                          (single, 80, float("nan"), "output_global")):
        with pytest.raises(RuntimeError, match=reason):
            ext.run(wire.planes(), (x, s), (), q, n, 12, 1, float("inf"), 1., 0, sb, global_scale)
    with pytest.raises(RuntimeError, match="output scales"):
        ext.run(single.planes(), (x, s), (), q, 80, 12, 1, float("inf"), 1., 0, sb.float(), 1.)
    empty = rd.route(ids[:0], rw[:0], len(experts))
    assert down(dn, x[:0], s[:0], empty, shared=shared[:0]).shape == (0, 80)
    for m in (0, 4):
        got = dense(single, x[:m], s[:m], output_global=1.75, limit=2.125)
        want = quant(rd.dense_gate_up(single, x[:m], s[:m], limit=2.125), 1.75)
        assert all(a.dtype == torch.uint8 and torch.equal(a, b) for a, b in zip(got, want, strict=True))
        if m == 4:
            # Row 1 carries s[1, 0] = 0x7f (all-NaN output groups): scale 0x7f and E2M1 nibble 7 everywhere.
            assert (got[1][1] == 0x7F).all() and (got[0][1] == 0x77).all()
    # Mixed NaN + finite group in fused GateQuant (single output column n=3 has NaN weight scale),
    # covering both single-slice producer write_quant<1> (G=8) and Split-K reducer write_quant<4> (G=32).
    from tessera.lane_planes import pack_scale_nibbles
    for g_steps in (8, 32):
        u_base, _, _ = sample((4,) * g_steps, n=80, l=12)
        mixed_idx = torch.zeros((80, g_steps), dtype=torch.int64)
        mixed_idx[3, 0] = 1
        mixed_lut = torch.full((16,), 0x38, dtype=torch.uint8)
        mixed_unit = replace(u_base, scale_plane=pack_scale_nibbles(mixed_idx, 80, 16 * g_steps),
                             scale_lut=mixed_lut)
        mixed_wire = rd.repack_a4_stack([(mixed_unit, mixed_unit)]).to("cuda")
        # Fault-inject one NaN scale byte on device (repack_a4_stack rightly refuses non-finite weight LUTs).
        mixed_wire.scale_lut[0, 0, 1] = 0x7F
        x_g = x[:4, :8 * g_steps].contiguous()
        s_fin = torch.full((4, g_steps), 0x38, dtype=torch.uint8, device="cuda")
        gate_mixed = rd.dense_gate_up(mixed_wire, x_g, s_fin, limit=2.125)
        assert gate_mixed[:, 3].isnan().all() and gate_mixed[:, :3].isfinite().all() and gate_mixed[:, 4:16].isfinite().all()
        got_mixed = dense(mixed_wire, x_g, s_fin, output_global=1.75, limit=2.125)
        want_mixed = quant(gate_mixed, 1.75)
        assert all(torch.equal(a, b) for a, b in zip(got_mixed, want_mixed, strict=True))
        assert (got_mixed[1][:, 0] > 0).all() and (got_mixed[1][:, 0] < 0x7F).all()
        assert ((got_mixed[0][:, 1] >> 4) == 7).all()

    def project():
        r = rd.route(ids, rw, len(experts))
        gc, gs = gate(gu, x[:4], s[:4], r, output_global=1.75, limit=2.125)
        rc, rs = quant(rd.routed_gate_up(gu, x[:4], s[:4], r, limit=2.125), 1.75)
        flat = rd.routed_down(dn, x, s, r)
        return ((gc, rc), (gs, rs), *((down(dn, x, s, r, shared=h), rd.token_sum(flat, 2, shared=h))
                                     for h in (None, shared)))

    project()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = project()
    for current in ([[2, 0], [3, 1], [2, 2], [1, 0]], [[3, 3]] * 4):
        ids.copy_(torch.tensor(current, dtype=ids.dtype))
        eager = project()
        graph.replay()
        for (a, b), (c, d) in zip(replay, eager, strict=True):
            for actual in (a, b, c):
                assert torch.equal(actual.view(torch.uint8), d.view(torch.uint8))


def test_gfx1201_gfx1151_entry_points(rd):
    torch = live()
    from tessera.rdna_quant import e2m1_group16_ue4m3_static
    from tessera.compact_prep import parse_compact_wire
    from window_lut_reference import prepare_reference, window_blob

    source = prepare_reference(parse_compact_wire(window_blob(512, rows=128, cols=256), "cpu"))
    wire = rd.repack_a4_unit(source)
    assert torch.equal(rd.dump(wire.to("cuda")).cpu(), rd.decode_a4_fragment(wire))
    steps = (8, 1, 7, 3, 4, 2, 6, 5)
    pairs = [sample(steps, n=70, seed=i) for i in (1, 2, 3, 4)]
    m, k, top = 37, len(steps) * 16, 2
    from tessera.rdna_quant import probed_platform_token
    rdna3 = probed_platform_token(0, torch) == "gfx1151"
    if rdna3:
        pairs = [(replace(u, codes=u.codes & 0x77), w & 7, sb) for u, w, sb in pairs]
    x = ((torch.arange(m * k, device="cuda").reshape(m, k) % 13 - 6) * .5).half()
    ac, sc = e2m1_group16_ue4m3_static(x.abs() if rdna3 else x, 2.)
    a = e2m1(torch.stack((ac & 15, ac >> 4), -1).flatten(1)).cpu()
    a *= sc.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1).cpu()
    def dots(case):
        u, nib, sb = case
        w = e2m1(nib) * sb.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)
        return (a @ w.T) * (u.global_scale / 2.)
    def activate(gate, up):
        g = gate.bfloat16().cuda().float().clamp(max=1.75)
        u = up.bfloat16().cuda().float().clamp(-1.75, 1.75)
        return ((g / (1 + (-g).exp())) * u).bfloat16().cpu()
    ids = torch.tensor([[0, 1] if i % 4 else [0, 0] for i in range(m)])
    rw = torch.linspace(.125, .5, m * top).reshape(m, top)
    routes = rd.route(ids.cuda(), rw.cuda(), 2)
    order = ids.flatten().argsort(stable=True)
    projections = [dots(s) for s in pairs]
    down = rd.repack_a4_unit(pairs[0][0]).to("cuda")
    gu = rd.repack_a4_stack([(pairs[0][0], pairs[1][0])]).to("cuda")
    assert torch.equal(rd.dense(down, ac, sc, input_global=2.).cpu(), projections[0].bfloat16())
    bf = (a / 2).bfloat16().cuda()
    assert torch.equal(rd.dense_bf16(down, bf).cpu(), projections[0].bfloat16())
    acts = [activate(*projections[i:i+2]) for i in (0, 2)]
    assert torch.equal(rd.dense_gate_up_bf16(gu, bf, limit=1.75).cpu(), acts[0])
    # At 33 rows the last BM=32 item has one live row and a whole padded M tile.
    for rows in (16, 33, m):
        actual = rd.dense_gate_up(gu, ac[:rows], sc[:rows], input_global=2., limit=1.75)
        assert torch.equal(actual.cpu(), acts[0][:rows])
    gu = rd.repack_a4_stack([(pairs[i][0], pairs[i+1][0]) for i in (0, 2)]).to("cuda")
    down = rd.repack_a4_stack([(pairs[i][0],) for i in (0, 2)]).to("cuda")
    expected = torch.stack([acts[ids.flatten()[f]][f // top] for f in order])
    assert torch.equal(rd.routed_gate_up(gu, ac, sc, routes, input_global=2., limit=1.75).cpu(), expected)
    assert torch.equal(rd.routed_gate_up_bf16(gu, bf, routes, limit=1.75).cpu(), expected)
    token = (order // top).cuda()
    actual = rd.routed_down(down, ac[token], sc[token], routes, input_global=2.)
    flat = torch.stack([(projections[2 * ids.flatten()[f]][f // top] * rw.flatten()[f]).bfloat16()
                        for f in range(m * top)])
    assert torch.equal(actual.cpu(), flat)
    assert torch.equal(rd.routed_down_bf16(down, bf[token], routes).cpu(), flat)
    total = flat.reshape(m, top, -1).float().sum(1).bfloat16()
    assert torch.equal(rd.token_sum(actual, top).cpu(), total)
    shared = torch.linspace(-2, 2, total.numel()).reshape_as(total).bfloat16()
    gpu_shared = shared.cuda()
    assert torch.equal(rd.token_sum_shared(actual, gpu_shared, top).cpu(), total + shared)
    assert torch.equal(rd.routed_down_sum_bf16(down, bf[token], routes, shared=gpu_shared).cpu(), total + shared)
    for negative in (gpu_shared.neg(), torch._neg_view(gpu_shared)):
        summed = rd.routed_down_sum(down, ac[token], sc[token], routes, input_global=2., shared=negative)
        assert torch.equal(summed.cpu(), total - shared)
        summed = rd.token_sum(torch._neg_view(actual), top, shared=negative)
        assert torch.equal(summed.cpu(), -total - shared)


def test_route_graph_replays_new_ids(rd):
    torch = live()
    ids = torch.zeros((64, 1), dtype=torch.int32, device="cuda")
    rw = torch.arange(64, device=ids.device, dtype=torch.float32).reshape_as(ids)
    rd.route(ids, rw, 4)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        index = rd.route(ids, rw, 4)
    assert set(index.prefixes) == {16}
    for current in (torch.arange(64) % 4, torch.full((64,), 3)):
        ids.copy_(current.reshape_as(ids))
        graph.replay()
        order = current.argsort(stable=True)
        ends = current.bincount(minlength=4).cumsum(0)
        assert index.offsets.tolist() == [0, *ends.tolist()]
        assert index.flat_sorted.tolist() == order.tolist()
        assert index.rw_sorted.tolist() == order.float().tolist()
        blocks = ((current.bincount(minlength=4) + 15) // 16).cumsum(0)
        assert index.superblocks(16).tolist() == [0, *blocks.tolist()]


def test_routed_projections_replay_new_experts(rd):
    torch = live()
    from tessera.rdna_quant import e2m1_group16_ue4m3_static

    # Constant positive operands give exact FP32 partial sums for each slice count.
    source, _, _ = sample((4,) * 64, n=1024, l=12)
    unit = replace(source, codes=torch.full_like(source.codes, 0x22),
                   scale_lut=torch.full_like(source.scale_lut, 0x38))
    experts = [replace(unit, global_scale=(e + 1) / 1024) for e in range(4)]
    gu = rd.repack_a4_stack([(u, u) for u in experts]).to("cuda")
    down = rd.repack_a4_stack([(u,) for u in experts]).to("cuda")
    bank = rd.repack_a4_stack([(u,) for u in experts], table_index=(1, 0, 1, 0)).to("cuda")
    ids = torch.zeros((4, 1), device="cuda", dtype=torch.int32)
    rw = torch.ones_like(ids, dtype=torch.float32)
    codes = torch.full((4, 512), 0x22, device="cuda", dtype=torch.uint8)
    scales = torch.full((4, 64), 0x38, device="cuda", dtype=torch.uint8)

    def project():
        routes = rd.route(ids, rw, len(experts))
        gate = rd.routed_gate_up(gu, codes, scales, routes)
        ac, sc = e2m1_group16_ue4m3_static(gate, 1.)
        return (routes.superblocks(16), gate, rd.routed_down(down, ac, sc, routes),
                rd.routed_down_sum_bf16(bank, gate, routes))

    skew = project()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = project()
    for current, items in (([3, 1, 0, 2], 4), ([0, 0, 0, 0], 1)):
        ids.copy_(torch.tensor(current, dtype=ids.dtype).reshape_as(ids))
        eager = project()
        assert eager[0][-1].item() == items
        if items == 4:
            assert all(not torch.equal(before, after) for before, after in zip(skew[1:], eager[1:]))
        graph.replay()
        assert all(torch.equal(actual, expected) for actual, expected in zip(replay, eager))


def test_gfx1201_gfx1151_split_k(rd):
    torch = live()
    # Powers of two and small integers give exact FP32 sums in either reduction order.
    steps = (7, 2, 1, 8, 5, 4, 6, 3) * 4 + (2,)
    u, w, _ = sample(steps, n=66)
    a = torch.randint(256, (65, len(steps) * 8), generator=torch.Generator().manual_seed(31),
                      dtype=torch.uint8)
    from tessera.rdna_quant import probed_platform_token
    if probed_platform_token(0, torch) == "gfx1151":
        u, w, a = replace(u, codes=u.codes & 0x77), w & 7, a & 0x77
    wire = rd.repack_a4_unit(replace(u, scale_lut=torch.full_like(u.scale_lut, 0x38))).to("cuda")
    scales = torch.full((65, len(steps)), 0x38, device="cuda", dtype=torch.uint8)
    ref = (e2m1(torch.stack((a & 15, a >> 4), -1).flatten(1)) @ e2m1(w).T * u.global_scale).bfloat16()
    ids = torch.zeros((65, 1), dtype=torch.int32, device="cuda")
    routes = rd.route(ids, torch.ones_like(ids, dtype=torch.float32), 1)
    one = rd.routed_down(wire, a.cuda(), scales, routes)
    assert torch.equal(one.cpu(), ref)
    for m in (1, 16, 17, 32):
        assert torch.equal(rd.dense(wire, a[:m].cuda(), scales[:m]), one[:m])


def test_gfx1201_gfx1151_signed_cancellation(rd):
    torch = live()
    from tessera.rdna_quant import probed_platform_token
    from window_pack_reference import pack_bitstream

    unit, _, _ = sample((8,), n=2, l=10)
    # The first two activation columns equal +1. Each weight row reads two
    # products of magnitude one. Its sign comes from the second table byte.
    codes = torch.zeros(1, 8, device="cuda", dtype=torch.uint8)
    codes[0, 0] = 0x22
    scales = torch.full((1, 1), 0x38, device="cuda", dtype=torch.uint8)
    for second in (0x22, 0xaa):
        body = torch.zeros(1, 16, dtype=torch.uint8)
        body[0, :2] = torch.tensor([0x22, second])
        u = replace(unit, rep=pack_bitstream(body, (8,) * 16),
                    codes=torch.arange(1024).byte(), initial_state=torch.zeros(16, dtype=torch.int32),
                    scale_lut=torch.full((16,), 0x38, dtype=torch.uint8), global_scale=1.)
        result = rd.dense(rd.repack_a4_unit(u, device="cuda"), codes, scales).float()
        if second == 0x22:
            assert torch.equal(result, torch.full_like(result, 2.))
        elif probed_platform_token(0, torch) == "gfx1151":
            # The aligned +1 and -1 products may leave one negative half-ulp at 1.
            assert torch.all((result >= -(2. ** -24)) & (result <= 0))
        else:
            assert torch.equal(result, torch.zeros_like(result))


def test_initial_state_omitted_at_origin(rd):
    torch = pytest.importorskip("torch")
    from tessera.decode import replay_window
    from tessera.kernel_window_gemv import unpack_tile_words

    unit, _, _ = sample((7, 1), n=70)
    unit = replace(unit, initial_state=None)
    wire = rd.repack_a4_unit(unit)
    assert wire.seeds[0, 0].count_nonzero() == 0
    body = unpack_tile_words(unit.rep)
    pairs = torch.cat([unit.codes[replay_window(group, unit.window_bits, r)]
                       for group, r in zip(body.split(16, dim=1), (7, 1))], dim=1)
    expected = torch.stack((pairs >> 4, pairs & 15), dim=1).reshape(unit.rows, unit.cols)
    assert torch.equal(rd.decode_a4_fragment(wire)[0, 0], expected)
    with pytest.raises(GrammarError, match="initial_state.*row_offset"):
        rd.repack_a4_unit(replace(unit, row_offset=64))


def test_table_sharing_contract(rd):
    torch = pytest.importorskip("torch")
    a, _, _ = sample((4,), n=2, l=10)
    b = replace(a, codes=a.codes ^ 255)
    price = dict(projection_group="gate_up", experts=2, window_bits=10)
    for stack in ([(a, a), (a, a)], [(a, b), (a, b)], [(a, a), (b, b)]):
        full = rd.repack_a4_stack(stack)
        assert rd.prepared_bytes(full) == rd.resident_bytes(2, a.rep.rates, **price)
        et, pt = rd.physical_table_counts([[u.codes for u in row] for row in stack])
        for counts in ((et, pt), (2, pt), (et, 2), (2, 2)):
            axes = dict(table_experts=counts[0], tables_per_expert=counts[1])
            w = rd.repack_a4_stack(stack, **axes)
            assert tuple(w.tables.shape[:2]) == counts
            assert rd.prepared_bytes(w) == rd.resident_bytes(2, a.rep.rates, **price, **axes)
    for stack, field in (([(a, a), (b, b)], "table_experts"), ([(a, b)], "tables_per_expert")):
        with pytest.raises(GrammarError, match=field):
            rd.repack_a4_stack(stack, **{field: 1})
    bank = torch.stack((a.codes, b.codes))[None]
    with pytest.raises(GrammarError, match="tables_per_expert"):
        rd.repack_a4_stack([(a, b)], tables=bank, tables_per_expert=1)
    with pytest.raises(GrammarError, match="device"):
        rd.repack_a4_unit(a, tables=a.codes, device="meta")


def test_table_counts_without_torch(rd):
    assert rd.physical_table_counts([[b'a', b'b'], [b'a', b'b']]) == (1, 2)
    assert rd.physical_table_counts([[b'a', b'a'], [b'b', b'b']]) == (2, 1)


@pytest.mark.parametrize("value", [True, "1"])
def test_positive_fp32_type(rd, value):
    with pytest.raises(GrammarError, match="input_global"):
        rd._positive_fp32(value, "input_global")


@pytest.mark.parametrize("plane,slot,value", [
    ("expert_offsets", (0,), 1), ("expert_offsets", (1,), 2**60),
    ("rate_offsets", (0, 0), 1), ("rate_offsets", (0, 1), 9),
    ("kperm", (0, 0), -1), ("kperm", (0, 0), 1)])
def test_invalid_fragment_index(rd, plane, slot, value):
    unit, _, _ = sample((1, 2), n=2)
    wire = rd.repack_a4_unit(unit)
    assert rd._wire(wire) == (1, 1, 2)
    getattr(wire, plane)[slot] = value
    with pytest.raises(GrammarError, match=plane):
        rd._wire(wire)


@pytest.mark.parametrize("bad", [-1, 2])
def test_route_expert_id_bounds(rd, bad):
    torch = pytest.importorskip("torch")
    ids = torch.tensor([[0, 1]])
    weights = torch.ones_like(ids, dtype=torch.float)
    assert rd.route(ids, weights, 2).offsets.tolist() == [0, 1, 2]
    ids[0, 1] = bad
    with pytest.raises(GrammarError, match="expert_ids"):
        rd.route(ids, weights, 2)


def test_inference_fragment_checks_indices_once(rd, monkeypatch):
    torch = pytest.importorskip("torch")
    unit, _, _ = sample((1, 2), n=2)
    source = rd.repack_a4_unit(unit)
    with torch.inference_mode():
        names = ("expert_offsets", "rate_offsets", "kperm")
        wire = replace(source, **{name: getattr(source, name).clone() for name in names})
        assert rd._wire(wire) == (1, 1, 2)
        with monkeypatch.context() as warm:
            warm.setattr(torch.Tensor, "tolist", lambda _: pytest.fail("warm forward read indices on the host"))
            assert rd._wire(wire) == (1, 1, 2)
        wire.kperm[0, 0] = -1
        with pytest.raises(GrammarError, match="kperm"):
            rd._wire(wire)


def test_skewed_expert_tile_widths(rd):
    torch = pytest.importorskip("torch")
    ids = torch.tensor([[2]] * 33 + [[3]], dtype=torch.int32)
    index = rd.route(ids, torch.ones_like(ids, dtype=torch.float32), 16)
    for width, hot in ((16, 3), (32, 2), (64, 1)):
        assert index.superblocks(width).tolist() == [0, 0, 0, hot] + [hot + 1] * 13
    with pytest.raises(GrammarError, match="expert_ids must be int32 or int64"):
        rd.route(ids.to(torch.int8), torch.ones_like(ids).float(), 256)


@pytest.mark.parametrize("prefixes", [None, {}, {8: None}, {64: None}, {16: None}])
def test_bad_gate_prefixes(rd, prefixes, monkeypatch):
    torch = pytest.importorskip("torch")
    unit, _, _ = sample((3,), n=2)
    wire = rd.repack_a4_stack([(unit, unit)])
    x = torch.zeros((1, 8), dtype=torch.uint8)
    routing = rd.route(torch.zeros((1, 1), dtype=torch.int32), torch.ones(1, 1), 1)
    monkeypatch.setattr(rd, "_extension", lambda *_: pytest.fail("loaded before validation"))
    with pytest.raises(GrammarError, match="prefixes"):
        rd.routed_gate_up(wire, x, x[:, :1], replace(routing, prefixes=prefixes))


def test_unaligned_words(rd):
    torch = pytest.importorskip("torch")
    unit, _, _ = sample((3,), n=2)
    wire = rd.repack_a4_unit(unit)
    words = torch.empty(wire.words.numel() + 1, dtype=torch.int32)[1:]
    words.copy_(wire.words)
    with pytest.raises(GrammarError, match="words.*16"):
        rd._wire(replace(wire, words=words))
    seeds = wire.seeds.new_empty(wire.seeds.numel() + 1)[1:].view_as(wire.seeds)
    with pytest.raises(GrammarError, match="seeds.*8"):
        rd._wire(replace(wire, seeds=seeds.copy_(wire.seeds)))


def test_lazy_negative_fp8_scales_and_uint8_passthrough(rd, monkeypatch):
    torch = pytest.importorskip("torch")
    unit, _, _ = sample((4,), n=16, l=10)
    wire = rd.repack_a4_unit(unit)
    calls = []
    monkeypatch.setattr(rd, "_extension", lambda _: SimpleNamespace(run=lambda *args, identity_table: calls.append(args)))
    x = torch.full((2, 8), 0x22, dtype=torch.uint8)
    s_fp8 = torch.full((2, 1), 1., dtype=torch.float8_e4m3fn)
    routing = rd.route(torch.zeros(2, 1, dtype=torch.int32), torch.ones(2, 1), 1)

    # FP8 activation scales, weight_global and rw_sorted must resolve to exact negated physical bytes.
    neg_wire = replace(wire, weight_global=wire.weight_global._neg_view())
    neg_route = replace(routing, rw_sorted=routing.rw_sorted._neg_view())
    rd.routed_down(neg_wire, x, s_fp8._neg_view(), neg_route)
    got_wire, got_in, got_route = calls[-1][:3]
    assert not got_wire[-1].is_neg() and torch.equal(got_wire[-1], -wire.weight_global)
    assert not got_in[1].is_neg() and torch.equal(got_in[1], s_fp8.view(torch.uint8) ^ 0x80)
    assert not got_route[-1].is_neg() and torch.equal(got_route[-1], -routing.rw_sorted)

    # Packed uint8 activation codes and integer wire planes must not be two's-complement mangled.
    rd.dense(replace(wire, words=wire.words._neg_view()), x._neg_view(), s_fp8.view(torch.uint8)._neg_view())
    assert calls[-1][0][0].is_neg() and calls[-1][1][0].is_neg() and calls[-1][1][1].is_neg()

    # All-zero shared table bank would pass torch.equal under _neg_view() unless rejected at pack time.
    zero_unit = replace(unit, codes=torch.zeros_like(unit.codes))
    zero_wire = rd.repack_a4_unit(zero_unit)
    with pytest.raises(GrammarError, match="negative view"):
        rd.repack_a4_unit(zero_unit, tables=zero_wire.tables._neg_view())
    with pytest.raises(GrammarError, match="negative view"):
        rd.repack_a4_unit(replace(unit, codes=unit.codes._neg_view()))


def test_native_refuses_lazy_negative_views_on_rdna(rd):
    torch = live()
    unit, _, _ = sample((4,), n=16, l=10)
    unit = replace(unit, codes=torch.full_like(unit.codes, 0x22),
                   scale_lut=torch.full_like(unit.scale_lut, 0x38), global_scale=1.)
    dn = rd.repack_a4_unit(unit).to("cuda")
    gu = rd.repack_a4_stack([(unit, unit)]).to("cuda")
    x = torch.full((2, 8), 0x22, dtype=torch.uint8, device="cuda")
    s = torch.full((2, 1), 0x38, dtype=torch.uint8, device="cuda")
    ext = rd._extension(x)

    # Python FP8 a_scales._neg_view() resolves sign bit cleanly; packed uint8 a_codes._neg_view() is refused.
    y = rd.dense(dn, x, s)
    assert torch.equal(rd.dense(dn, x, s.view(torch.float8_e4m3fn)._neg_view()), -y)
    with pytest.raises(RuntimeError, match="negative view"):
        rd.dense(dn, x._neg_view(), s)

    for rows_n in (2, 0):
        xr, sr = x[:rows_n], s[:rows_n]
        routing = rd.route(torch.zeros((rows_n, 1), dtype=torch.int32, device="cuda"),
                           torch.ones((rows_n, 1), device="cuda"), 1)
        weights = list(dn.planes())
        route_idx = [routing.offsets, routing.flat_sorted, routing.superblocks(16), routing.rw_sorted]
        out = torch.empty((rows_n, 16), device="cuda", dtype=torch.bfloat16)
        shared = torch.ones((rows_n, 16), device="cuda", dtype=torch.bfloat16)

        with pytest.raises(RuntimeError, match="negative view"):
            ext.run(weights, [xr, sr], route_idx, out._neg_view(), 16, 10, 1, float("inf"), 1., 16)
        with pytest.raises(RuntimeError, match="negative view"):
            ext.run(weights, [xr, sr], route_idx, out, 16, 10, 1, float("inf"), 1., 16, None, 1., True, shared._neg_view())
        for i in range(len(weights)):
            bad = list(weights)
            bad[i] = bad[i]._neg_view()
            with pytest.raises(RuntimeError, match="negative view"):
                ext.run(bad, [xr, sr], route_idx, out, 16, 10, 1, float("inf"), 1., 16)
        for i in range(2):
            bad = [xr, sr]
            bad[i] = bad[i]._neg_view()
            with pytest.raises(RuntimeError, match="negative view"):
                ext.run(weights, bad, route_idx, out, 16, 10, 1, float("inf"), 1., 16)
        for i in range(len(route_idx)):
            bad = list(route_idx)
            bad[i] = bad[i]._neg_view()
            with pytest.raises(RuntimeError, match="negative view"):
                ext.run(weights, [xr, sr], bad, out, 16, 10, 1, float("inf"), 1., 16)

        q_out = torch.empty((rows_n, 8), device="cuda", dtype=torch.uint8)
        q_scales = torch.empty((rows_n, 1), device="cuda", dtype=torch.uint8)
        with pytest.raises(RuntimeError, match="negative view"):
            ext.run(list(gu.planes()), [xr, sr], (), q_out._neg_view(), 16, 10, 1, float("inf"), 1., 0, q_scales, 1.)
        with pytest.raises(RuntimeError, match="negative view"):
            ext.run(list(gu.planes()), [xr, sr], (), q_out, 16, 10, 1, float("inf"), 1., 0, q_scales._neg_view(), 1.)

        routed = torch.ones((rows_n, 16), device="cuda", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="negative view"):
            ext.reduce(routed, [shared], out._neg_view(), 1)
        with pytest.raises(RuntimeError, match="negative view"):
            ext.reduce(routed._neg_view(), [shared], out, 1)
        with pytest.raises(RuntimeError, match="negative view"):
            ext.reduce(routed, [shared._neg_view()], out, 1)


_BAD_WORDS = {"short": lambda words: words[:-1], "rank 2": lambda words: words.view(1, -1), "empty": lambda words: words[:0]}


@pytest.mark.parametrize("plane,change,reason", [
    (0, "short", "words need"), (0, "rank 2", "words need"), (0, "empty", "words need"),
    (1, 1, "fragment metadata"), (1, 4, "fragment metadata"), (2, 1, "fragment metadata"),
    (3, 1, "fragment metadata"), (4, 0, "fragment metadata"), (5, 0, "table shape"), (5, 2, "table shape"),
    (6, 4, "scale shape"), (7, 2, "scale shape"), (8, 1, "scale shape"),
])
def test_native_run_refuses_plane_extents_on_rdna(rd, plane, change, reason):
    """#3021: the kernel reads each plane by raw pointer, so the native entry refuses an extent the seeds do not give.

    A bad plane holds the valid plane two times along one axis, or is a view of the valid words. Thus a kernel
    that runs reads nothing outside it. The exception is empty words: their data pointer is null.
    """
    torch = live()
    unit, _, _ = sample((1,), n=16, l=10)  # one group at rate 1: words holds exactly the smallest extent
    planes = list(rd.repack_a4_unit(unit).to("cuda").planes())
    out = torch.empty((1, 1, 16, 16), device="cuda", dtype=torch.uint8)
    run = rd._extension(out).run
    run(planes, (), (), out, 16, 10, 1, float("inf"), 1., 0)
    bad = planes[plane]
    planes[plane] = _BAD_WORDS[change](bad) if plane == 0 else torch.cat((bad, bad), change).contiguous()
    with pytest.raises(RuntimeError, match=reason):
        run(planes, (), (), out, 16, 10, 1, float("inf"), 1., 0)


def test_split_k_order_invariant_across_batches_and_routing(rd):
    """Non-associative FP32 cancellation must produce identical outputs across M, routing, and fused ops."""
    torch = live()
    from torch.utils._python_dispatch import TorchDispatchMode
    from tessera.compact_prep import WindowLutUnit
    from tessera.lane_planes import pack_scale_nibbles
    from tessera.rdna_quant import probed_platform_token
    from window_pack_reference import pack_bitstream

    arch = probed_platform_token(0, torch)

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
    # Every weight nibble decodes to +4.0 (0x66). scale_lut[0]=1.0 (0x38), scale_lut[1]=256.0 (0x78).
    # Groups {0, 128, 192} use scale_lut[1] -> w=+1024.0; all other groups use scale_lut[0] -> w=+4.0.
    tab = torch.full((1 << window,), 0x66, dtype=torch.uint8)
    lut = torch.full((16,), 0x38, dtype=torch.uint8)
    lut[1] = 0x78

    def make_cancel_unit(rows):
        body = torch.zeros((rows // 2, k), dtype=torch.uint8)
        rep = pack_bitstream(body, (4,) * k)
        s_idx = torch.zeros((rows, g), dtype=torch.int64)
        for grp in (0, 128, 192):
            s_idx[:, grp] = 1
        return WindowLutUnit(
            rep, tab, pack_scale_nibbles(s_idx, rows, k), lut, 1.0,
            window, rows, k, 2, 16, torch.zeros(k, dtype=torch.int32), 0,
        )

    unit = make_cancel_unit(n)
    wt_d = rd.repack_a4_unit(unit).to("cuda")

    # 16 * 1024 * 1024 = 2^24 (ULP = 2.0, half-ULP = 1.0):
    #   Row A: P0=+2^24 (g=0), P1=+32.0 (64 x 0.125 * 4.0 in g=64..127), P2=0, P3=-2^24 (g=192) -> tree=32.0.
    #   Row B: P0=+0.5 (g=1 col 0: 0.125 * 4.0), P1=0, P2=+2^24 (g=128), P3=-2^24 (g=192) -> tree=0.5.
    row_a_x = torch.zeros((k // 2,), dtype=torch.uint8)
    row_a_s = torch.full((g,), 0x38, dtype=torch.uint8)
    row_a_x[0:8] = 0x66
    row_a_s[0] = 0x78
    row_a_x[64 * 8:128 * 8:8] = 0x01
    row_a_s[64:128] = 0x28
    row_a_x[192 * 8:193 * 8] = 0xEE
    row_a_s[192] = 0x78

    row_b_x = torch.zeros((k // 2,), dtype=torch.uint8)
    row_b_s = torch.full((g,), 0x38, dtype=torch.uint8)
    row_b_x[8] = 0x01
    row_b_s[1] = 0x28
    row_b_x[128 * 8:129 * 8] = 0x66
    row_b_s[128] = 0x78
    row_b_x[192 * 8:193 * 8] = 0xEE
    row_b_s[192] = 0x78

    pair_x = torch.stack((row_a_x, row_b_x), dim=0)
    pair_s = torch.stack((row_a_s, row_b_s), dim=0)

    seen_slices = set()
    ref_dense = None
    for m in (2, 16, 32, 64, 128, 256):
        x = pair_x.repeat(m // 2, 1).cuda()
        s = pair_s.repeat(m // 2, 1).cuda()
        with RecordPartials() as rec:
            y = rd.dense(wt_d, x, s)
        seen_slices.add(rec.live_slices())
        y_bits = y.view(torch.int16).cpu()
        if ref_dense is None:
            ref_dense = y_bits[:2]
            if arch == "gfx1201":
                want_a = torch.tensor(32., dtype=torch.bfloat16).view(torch.int16).item()
                want_b = torch.tensor(0.5, dtype=torch.bfloat16).view(torch.int16).item()
                assert (ref_dense[0] == want_a).all(), f"row A got {ref_dense[0, 0].item():#x} expected {want_a:#x}"
                assert (ref_dense[1] == want_b).all(), f"row B got {ref_dense[1, 0].item():#x} expected {want_b:#x}"
        assert torch.equal(y_bits, ref_dense.repeat(m // 2, 1)), f"W4A4 dense drift at M={m}"
    assert len(seen_slices) >= 2 and 1 in seen_slices, f"expected varying live_slices including 1, got {sorted(seen_slices)}"

    # Routed down & routed_down_sum (E=4): verify invariance across live split collapse and token sum.
    wt_e = rd.repack_a4_stack([(unit,)] * 4, table_experts=1, tables_per_expert=1).to("cuda")
    routed_slices = set()
    sum_slices = set()
    for ids_list, check_rows in (([0, 0], 2), ([0, 0] + [1] * 62, 2), ([0] * 128, 128)):
        ids = torch.tensor(ids_list, dtype=torch.int32, device="cuda")[:, None]
        rw = torch.ones((len(ids_list), 1), device="cuda")
        x = pair_x.repeat(len(ids_list) // 2, 1).cuda()
        s = pair_s.repeat(len(ids_list) // 2, 1).cuda()
        routing = rd.route(ids, rw, 4)
        with RecordPartials() as rec:
            y = rd.routed_down(wt_e, x, s, routing)
        routed_slices.add(rec.live_slices())
        assert torch.equal(y[:check_rows].view(torch.int16).cpu(), ref_dense.repeat(check_rows // 2, 1)), (
            f"W4A4 routed_down drift for routes={len(ids_list)}"
        )
        with RecordPartials() as rec_sum:
            y_sum = rd.routed_down_sum(wt_e, x, s, routing)
        sum_slices.add(rec_sum.live_slices())
        assert torch.equal(y_sum[:check_rows].view(torch.int16).cpu(), ref_dense.repeat(check_rows // 2, 1)), (
            f"W4A4 routed_down_sum drift for routes={len(ids_list)}"
        )
    assert len(routed_slices) >= 2 and 1 in routed_slices, f"expected varying routed slices, got {sorted(routed_slices)}"
    assert len(sum_slices) >= 2 and 1 in sum_slices, f"expected varying routed_down_sum slices, got {sorted(sum_slices)}"

    # Gate/up BF16 + fused GateQuant (P=2, N=1408, G=256 -> canonical_parts=8) across dense & routed.
    u_gu = make_cancel_unit(1408)
    wt_gu = rd.repack_a4_stack([(u_gu, u_gu)], table_experts=1, tables_per_expert=1).to("cuda")
    gu_slices = set()
    ref_gu, ref_qc, ref_qs = None, None, None
    for m in (2, 16, 64, 128, 256, 512):
        x = pair_x.repeat(m // 2, 1).cuda()
        s = pair_s.repeat(m // 2, 1).cuda()
        with RecordPartials() as rec:
            y = rd.dense_gate_up(wt_gu, x, s)
        gu_slices.add(rec.live_slices())
        qc, qs = rd.dense_gate_up_quant(wt_gu, x, s, output_global=1.0)
        y_bits, qc_cpu, qs_cpu = y.view(torch.int16).cpu(), qc.cpu(), qs.cpu()
        if ref_gu is None:
            ref_gu, ref_qc, ref_qs = y_bits[:2], qc_cpu[:2], qs_cpu[:2]
        assert torch.equal(y_bits, ref_gu.repeat(m // 2, 1)), f"W4A4 gate_up drift at M={m}"
        assert torch.equal(qc_cpu, ref_qc.repeat(m // 2, 1)), f"W4A4 gate_up_quant codes drift at M={m}"
        assert torch.equal(qs_cpu, ref_qs.repeat(m // 2, 1)), f"W4A4 gate_up_quant scales drift at M={m}"
    assert len(gu_slices) >= 3 and 1 in gu_slices, f"expected varying gate_up slices including 1, got {sorted(gu_slices)}"

    wt_gu_e = rd.repack_a4_stack([(u_gu, u_gu)] * 4, table_experts=1, tables_per_expert=1).to("cuda")
    rgu_slices = set()
    for ids_list, check_rows in (([0, 0], 2), ([0, 0] + [1] * 62, 2), ([0] * 768, 768)):
        ids = torch.tensor(ids_list, dtype=torch.int32, device="cuda")[:, None]
        rw = torch.ones((len(ids_list), 1), device="cuda")
        x = pair_x.repeat(len(ids_list) // 2, 1).cuda()
        s = pair_s.repeat(len(ids_list) // 2, 1).cuda()
        routing = rd.route(ids, rw, 4)
        with RecordPartials() as rec:
            qc, qs = rd.routed_gate_up_quant(wt_gu_e, x, s, routing, output_global=1.0)
        rgu_slices.add(rec.live_slices())
        assert torch.equal(qc[:check_rows].cpu(), ref_qc.repeat(check_rows // 2, 1)), (
            f"W4A4 routed_gate_up_quant codes drift for routes={len(ids_list)}"
        )
        assert torch.equal(qs[:check_rows].cpu(), ref_qs.repeat(check_rows // 2, 1)), (
            f"W4A4 routed_gate_up_quant scales drift for routes={len(ids_list)}"
        )
    assert len(rgu_slices) >= 2 and 1 in rgu_slices, f"expected varying routed_gate_up_quant slices, got {sorted(rgu_slices)}"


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


@pytest.mark.parametrize("half", [16, 32, 64, 128, 256])
def test_original_scale_groups_across_sorted_slots(rd, half):
    torch = pytest.importorskip("torch")
    from tessera.alphabet import E2M1_VALUES

    unit, codes, scales = sample((7, 1, 6, 2, 5, 3, 8, 4) * 4, half=half)
    wire = rd.repack_a4_unit(unit)
    assert wire.half == half and wire.scale_plane.shape == (1, 3, 1, 512 // half, 32)
    assert torch.equal(rd.decode_a4_fragment(wire)[0, 0], codes)
    assert rd.resident_bytes(unit.rows, unit.rep.rates, projection_group="down", window_bits=14,
                             half=half) == rd.prepared_bytes(wire)
    ids = torch.tensor([133, 64, 65, 0, 63])
    values = torch.tensor(E2M1_VALUES)[codes.long()]
    scale = scales.view(torch.float8_e4m3fn).float().repeat_interleave(half, dim=1)
    assert torch.equal(rd.gather(ids, wire), (values * scale * unit.global_scale)[ids].bfloat16())
    other = replace(unit, half=32 if half == 16 else 16)
    for stack in ([(unit, other)], [(unit,), (other,)]):
        with pytest.raises(GrammarError, match="half"):
            rd.repack_a4_stack(stack)


@pytest.mark.parametrize("half", [128, 256])
def test_live_coarse_scale_groups(rd, half):
    from tessera.rdna_quant import probed_platform_token

    torch = live()
    unit, codes, scales = sample((7, 1, 6, 2, 5, 3, 8, 4) * 4, half=half)
    if probed_platform_token(0, torch) == "gfx1151":
        # Keep zero products positive for the bit-exact WMMA check.
        unit, codes = replace(unit, codes=unit.codes & 0x77), codes & 7
    wire = rd.repack_a4_unit(unit).to("cuda")
    ids = torch.tensor([0, 1, 64, 133], device="cuda")
    weights = e2m1(codes) * scales.view(torch.float8_e4m3fn).float().repeat_interleave(half, 1)
    assert torch.equal(rd.gather(ids, wire).cpu(), (weights[ids.cpu()] * unit.global_scale).bfloat16())
    x = torch.eye(unit.cols, dtype=torch.bfloat16, device="cuda")
    assert torch.equal(rd.dense_bf16(wire, x).cpu(), (weights.T * unit.global_scale).bfloat16())


def test_bf16_operand_boundary(rd, monkeypatch):
    torch = pytest.importorskip("torch")
    wire = rd.repack_a4_unit(sample((4,), n=16)[0])
    x = torch.zeros(2, 16, dtype=torch.bfloat16)
    monkeypatch.setattr(rd, "_extension", lambda *_: pytest.fail("loaded before validation"))
    for bad in (x.half(), x.reshape(1, -1), x[:, ::2], x.to("meta"), torch.zeros(33).bfloat16()[1:].view_as(x)):
        with pytest.raises(GrammarError, match="activation"):
            rd.dense_bf16(wire, bad)
    with pytest.raises(GrammarError, match="overlap"):
        rd.dense_bf16(wire, x, out=x)
    with pytest.raises(GrammarError, match="negative"):
        rd.dense_bf16(wire, x, out=x.clone()._neg_view())
