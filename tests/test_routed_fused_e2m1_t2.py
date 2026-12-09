"""Two-term WINDOW consumers use both partners at every row count."""
from dataclasses import replace

import pytest
import torch

import fused_bound as fb
from tessera import multi_term_nvfp4 as stock
from tessera import routed_fused_e2m1 as window
from tessera.errors import GrammarError
from tessera.serving.residency import resident_storage_bytes


gpu = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1),
                         reason="the block-scaled FP4 instruction is sm_121a")
H, I = 512, 256


def _random(rows, cols, seed):
    return torch.randn(rows, cols, generator=torch.Generator().manual_seed(seed)).cuda().bfloat16()


def _encode_weight(weight, rate):
    from tessera.alphabet import E2M1_GRID, tuple_grid
    from tessera.export import encode_linear
    from tessera.manifest import BodyKind, ScalePlaneKind

    return encode_linear(weight.float() * .02, grid=tuple_grid(E2M1_GRID, 2),
                         q256=rate, body=BodyKind.WINDOW, scale_plane=ScalePlaneKind.LUT, window_bits=14).blob


def _encode(rows, cols, rate, seed):
    return _encode_weight(_random(rows, cols, seed), rate)


def _unit(blob, **cut):
    from tessera.compact_prep import prepare_window_lut_compact
    from tessera.unit_artifact import parse_compact_wire

    return prepare_window_lut_compact(parse_compact_wire(blob, device="cuda"), device="cuda",
                                      **{"tail": window.TAIL_TUPLES, **cut})


def _ref_weight(blob):
    from tessera.decode import reconstruct_unit
    from tessera.unit_artifact import parse_unit_artifact

    parsed = parse_unit_artifact(blob, device="cuda")
    return reconstruct_unit(replace(parsed.unit, scale_global=1.), parsed.grid, parsed.code).double()


def _bundles(projections, rate, cut=None):
    from tessera.native_window_moe import WindowUnitAxis
    from tessera.serving.nvfp4_moe_route import _window_bundles

    experts = len(projections[0])
    axes = {"w13": WindowUnitAxis(experts, ["gate_proj", "up_proj"], family="e2m1"),
            "w2": WindowUnitAxis(experts, ["down_proj"], family="e2m1")}
    roles = (("w13", "gate_proj"), ("w13", "up_proj"), ("w2", "down_proj"))
    for (group, part), blobs in zip(roles, projections, strict=True):
        for e, blob in enumerate(blobs):
            axes[group].put(part, e, _unit(blob, tail=window.TAIL_TUPLES,
                                           **{"cols" if group == "w2" else "rows": cut}))
    bundles = _window_bundles(axes, experts, [{"start": 0, "end": experts, "q256": {"w13": [rate, rate], "w2": [rate]}}])
    return bundles.gate, bundles.up, bundles.down


def _stack(rate):
    projections = [[_encode(rows, cols, rate, rate + 4 * role + e) for e in range(4)]
                   for role, (rows, cols) in enumerate(((I, H), (I, H), (H, I)))]
    return _bundles(projections, rate), [[_ref_weight(blob) for blob in blobs] for blobs in projections]


def test_t2_entry_points():
    assert callable(window.dense_forward_t2)
    assert callable(window.dense_forward_quantized_t2)


@pytest.mark.parametrize("gs", [0.0, 1.0])
def test_prepare_dense_roles_t2_refuses_static_global(gs):
    with pytest.raises(GrammarError, match="refuses static gs"):
        window.prepare_dense_roles((), gs, two_term_act=True)


def test_static_t1_refuses_missing_global():
    with pytest.raises(GrammarError, match="gs13.*required"):
        window._static_global(None, torch.device("cpu"), "gs13")
    with pytest.raises(GrammarError, match="gs.*required"):
        window.prepare_dense_roles((), two_term_act=False)


@pytest.fixture(scope="module")
def valid_bundles():
    return _stack(448)[0]


@gpu
@pytest.mark.parametrize("part", ["gate", "up", "down"])
@pytest.mark.parametrize("value", [0., -1., float("nan"), float("inf")])
def test_routed_t2_refuses_weight_global(valid_bundles, part, value):
    roles = dict(zip(("gate", "up", "down"), valid_bundles, strict=True))
    scale = roles[part].global_all.clone()
    scale[-1] = value
    roles[part] = replace(roles[part], global_all=scale)
    with pytest.raises(GrammarError, match=rf"{part} global_all.*finite positive"):
        window.FusedRoutedE2M1MoE.from_bundles(**roles, two_term_act=True)


@gpu
@pytest.mark.parametrize("field", ["gs13", "gs2"])
def test_routed_t2_refuses_static_global(valid_bundles, field):
    with pytest.raises(GrammarError, match=field):
        window.FusedRoutedE2M1MoE.from_bundles(*valid_bundles, two_term_act=True, **{field: 1.})


@gpu
def test_library_checks_t2_geometry(monkeypatch):
    lib = window._ext()
    monkeypatch.setattr(lib, "BM_T2", window.BM_T2 + 1)
    with pytest.raises(GrammarError, match="BM_T2"):
        window._check_library(lib, lib.A_PREFETCH)
    monkeypatch.delattr(lib, "BM_T2")
    with pytest.raises(GrammarError, match="BM_T2"):
        window._check_library(lib, lib.A_PREFETCH)


@gpu
@pytest.mark.parametrize("mode", [0, 1])
def test_raw_gate_up_ignores_route_weight(valid_bundles, mode):
    moe = window.FusedRoutedE2M1MoE.from_bundles(*valid_bundles, two_term_act=True)
    ids = torch.arange(moe.experts, device=moe.device).view(-1, 1)
    rw = torch.zeros_like(ids, dtype=torch.float32)
    routing = moe._routing(ids, rw)
    x = _random(len(ids), H, 2170)
    expected = moe.gate_up(x, ids, rw) if mode else moe.swiglu(x, ids, rw)
    assert expected.count_nonzero() > 0
    q, sf, a = window.quantize_t2(x)
    out = torch.empty_like(expected)
    moe._launch(mode, q, sf, routing, a_row_mode=0, mul_weight=True, limit=float("inf"), out=out, globals_=a)
    assert torch.equal(out, expected)


@gpu
def test_quantizer_bytes():
    quantize = window.quantize_t2
    x = _random(9, 512, 2170)
    x[0].zero_()
    x[0, ::2] = -0.
    x[1].fill_(2. ** -133)
    x[1, 1::2].neg_()
    x[2, 0] = torch.finfo(x.dtype).max
    x[3] *= 2. ** -120
    for view in (x, x._neg_view(), x[:, ::2], x.reshape(64, 72).T):
        want = stock.quantize_nvfp4_multi_term(view.resolve_neg().contiguous(), 2)
        native = stock.quantize_nvfp4_multi_term_cuda(view.resolve_neg().contiguous(), 2)
        got = quantize(view)
        for a, b, c in zip(got, want, native, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            assert torch.equal(a.view(torch.uint8), c.view(torch.uint8))


def _inputs(m, k):
    x = torch.zeros(m, k, dtype=torch.bfloat16, device="cuda")
    for n, v in ((0, 13), (1, 2.125), (k // 2, 0.375), (k - 1, -1.4375)):
        x[:, n] = v
    return x * (torch.arange(m, device="cuda") % 11 + 1).to(x.dtype)[:, None]


def _project(x, weight, w):
    q, sf, a = stock.quantize_nvfp4_multi_term(x.resolve_neg().contiguous(), 2)
    dots = stock._decode(q, sf, torch.float64) @ weight.T
    terms = dots * w.double() * a.double().reciprocal()[:, :, None]
    return terms.sum(0)


@gpu
@pytest.mark.parametrize("rows,rate", [(32, 128), (128, 448), (384, 1024)])
def test_dense_partners(rows, rate):
    prepare = window.prepare_dense_role_t2
    blob = _encode(rows, H, rate, rows)
    unit = _unit(blob)
    role = prepare(unit)
    t1 = window.prepare_dense_role(unit, 1.25)
    assert resident_storage_bytes(role.named_tensors()) <= resident_storage_bytes(t1.named_tensors())
    w = _ref_weight(blob)
    for m in (1, 7, 8, 9, 31, 32, 33, 100, 300):
        x = _inputs(m, H)._neg_view()
        want = stock.round_fp64_to_bf16(_project(x, w, role.weight_global))
        quant = window.quantize_t2(x)
        for split in range(1, window.dense_split_max(H) + 1):
            buf = torch.full((m, rows + 4), -99., dtype=x.dtype, device=x.device)
            counts = torch.zeros(2, device=x.device, dtype=torch.long)
            got = window.dense_forward_quantized_t2(role, *quant, k_split=split,
                                                    out=buf[:, :rows], counters=counts)
            assert counts.tolist() == [m, m]
            assert torch.equal(got, want)
            assert (buf[:, rows:] == -99.).all()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay = window.dense_forward_t2(role, x, k_split=split)
        graph.replay()
        assert torch.equal(replay, want)


@gpu
def test_dense_random_full_k():
    blob = _encode(128, H, 448, 2141)
    role = window.prepare_dense_role_t2(_unit(blob))
    x = _random(65, H, 2142)
    assert x.unique(dim=0).size(0) == len(x)
    q, sf, a = stock.quantize_nvfp4_multi_term(x, 2)
    terms = stock._decode(q, sf, torch.float64) / a.double().unsqueeze(-1)
    assert terms.unflatten(-1, (-1, window.BK)).ne(0).any(-1).all()
    weight = _ref_weight(blob) * role.weight_global.double()
    ref = (terms @ weight.T).sum(0)
    sigma = (terms.abs() @ weight.abs().T).sum(0)
    for split in range(1, window.dense_split_max(H) + 1):
        acc = sigma * (fb.gamma(H + split, fb.U_ACC) + fb.gamma(H + 4, fb.U64))
        bound = acc + .5 * fb.bf16_ulp(ref.abs() + acc)
        got = window.dense_forward_t2(role, x, k_split=split)
        assert ((got.double() - ref).abs() <= bound).all()


@gpu
def test_tp_cuts_use_carried_state_and_full_k_terms():
    # Shift by one scale group so a rank that reads the other rank's columns fails.
    half = H // 2
    rate = 512
    left_weight = _random(H, half, 2173)
    down = _encode_weight(torch.cat((left_weight, left_weight.roll(16, 1)), dim=1), rate)
    projections = ([_encode(H, H, rate, 2174)], [_encode(H, H, rate, 2175)], [down])
    weight = _ref_weight(down)
    assert torch.equal(weight[:, :half].roll(16, 1), weight[:, half:])
    assert not torch.equal(weight[:, :half], weight[:, half:])
    ctor = window.FusedRoutedE2M1MoE.from_bundles
    whole = ctor(*_bundles(projections, rate), two_term_act=True)
    ids = torch.zeros((33, 1), device="cuda", dtype=torch.long)
    rw = torch.linspace(-1., -.25, len(ids), device="cuda")[:, None]
    gate_x = _random(len(ids), H, 2176)
    gate, up = whole.gate_up(gate_x, ids, rw).chunk(2, -1)

    left = _inputs(len(ids), half)
    # Both ranks contribute. Their sums are 2 or 1/2 times the left dot, exact across BF16 boundaries.
    right = left.roll(16, 1)
    right[1::2] *= -.5
    x = torch.cat((left, right), dim=1)
    q, sf, a = window.quantize_t2(x)
    assert (a[:, 1::2] != window.quantize_t2(right)[2][:, 1::2]).all()
    dense = window.prepare_dense_role_t2(_unit(down))
    full = window.dense_forward_quantized_t2(dense, q, sf, a)
    full_down = whole.down_routes(x, ids, rw)
    ref = _project(x, weight, dense.weight_global)
    assert torch.equal(full, stock.round_fp64_to_bf16(ref))
    assert torch.equal(full_down, stock.round_fp64_to_bf16(ref * rw.double()))
    dense_parts, down_parts = [], []
    for start, end in ((0, half), (half, H)):
        cut = (start, end)
        part = ctor(*_bundles(projections, rate, cut), two_term_act=True)
        if start:
            assert part.gate.has_init.any() and part.up.has_init.any()
        for got, uncut in zip(part.gate_up(gate_x, ids, rw).chunk(2, -1), (gate, up), strict=True):
            assert torch.equal(got.view(torch.int16), uncut[..., start:end].view(torch.int16))
        terms = (q[..., start // 2:end // 2].contiguous(), sf[..., start // 16:end // 16].contiguous(), a)
        role = window.prepare_dense_role_t2(_unit(down, cols=cut))
        dense_parts.append(window.dense_forward_quantized_t2(role, *terms))
        down_parts.append(part.down_routes(terms, ids, rw))
    for (rank0, rank1), uncut in ((dense_parts, full), (down_parts, full_down)):
        assert rank0.count_nonzero() and rank1.count_nonzero()
        assert torch.equal(rank0.float() + rank1.float(), uncut.float())


@gpu
def test_dense_cut_and_refusals():
    prepare = window.prepare_dense_role_t2
    blob = _encode(512, 512, 448, 2171)
    part = prepare(_unit(blob, rows=(256, 384)))
    whole = prepare(_unit(blob))
    x = _random(33, 512, 2172)
    for split in (1, window.dense_split_max(512)):
        assert torch.equal(window.dense_forward_t2(part, x, k_split=split),
                           window.dense_forward_t2(whole, x, k_split=split)[:, 256:384])
    q, sf, a = window.quantize_t2(x)
    # With every high code zero, only the low partners can produce this output.
    no_hi = torch.stack((torch.zeros_like(q[0]), q[1]))
    counts = torch.zeros(2, dtype=torch.int64, device=x.device)
    got = window.dense_forward_quantized_t2(part, no_hi, sf, a, counters=counts)
    assert torch.count_nonzero(got) > 0
    assert counts.tolist() == [len(x), len(x)]
    # A tiny low term puts the FP64 sum just above a tie that FP32 rounds down.
    weight = _ref_weight(blob)
    mantissa, _ = torch.frexp(weight.abs())
    row, col = torch.nonzero(mantissa == .5)[0].tolist()
    tie = replace(whole, weight_global=(1.00390625 / weight[row, col].abs()).float().reshape(1))
    codes = q.new_zeros((2, 1, whole.cols // 2))
    shift = 4 * (col % 2)
    codes[:, 0, col // 2] = 2 << shift
    scales = sf.new_full((2, 1, whole.cols // 16), 0x38)
    globals_ = a.new_tensor([[1.], [2. ** 40]])
    sign = weight[row, col].sign().item()
    for split in (1, window.dense_split_max(whole.cols)):
        exact = window.dense_forward_quantized_t2(tie, codes, scales, globals_, k_split=split)
        assert exact[0, row].item() == sign * 1.0078125
    for kwargs in ({"k_split": 5}, {"k_split": 1.5}, {"counters": a}):
        with pytest.raises((RuntimeError, GrammarError), match=next(iter(kwargs))):
            window.dense_forward_quantized_t2(part, q, sf, a, **kwargs)
    with pytest.raises((RuntimeError, GrammarError), match="packed|x"):
        window.dense_forward_quantized_t2(part, q.to(torch.int32), sf, a)
    with pytest.raises((RuntimeError, GrammarError), match="contiguous"):
        window.dense_forward_quantized_t2(part, q, sf, a.T.contiguous().T)
    with pytest.raises((RuntimeError, GrammarError), match="align"):
        window.dense_forward_quantized_t2(part, q.new_empty(q.numel() + 1)[1:].view_as(q), sf, a)


@gpu
@pytest.mark.parametrize("rate", [448, 1024])
def test_routed_stages(rate):
    ctor = window.FusedRoutedE2M1MoE.from_bundles
    bundles, (wg, wu, wd) = _stack(rate)
    moe = ctor(*bundles, two_term_act=True)
    t1 = ctor(*bundles, gs13=1., gs2=2.)
    assert moe.resident_bytes() <= t1.resident_bytes()
    assert window._ext().BM_T2 == window.BM_T2 == 32
    assert window._ext().smem_bytes(0, 16) <= 101376
    counts = torch.zeros(4, device="cuda", dtype=torch.int64)
    for sizes in ((4, 5, 8, 9), (1, 32, 33, 100)):
        ids = torch.arange(4).repeat_interleave(torch.tensor(sizes))
        ids = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(rate))].cuda().reshape(-1, 2)
        rw = torch.linspace(.125, 1., ids.numel(), device="cuda").reshape_as(ids)._neg_view()
        x = _inputs(len(ids), H)._neg_view()
        gu = moe.gate_up(x, ids, rw, counters=counts)
        assert counts.tolist() == [ids.numel(), ids.numel(), 0, 0]
        for role, weights, result in zip(bundles[:2], (wg, wu), gu.chunk(2, -1), strict=True):
            for e, weight in enumerate(weights):
                token, route = torch.where(ids == e)
                want = stock.round_fp64_to_bf16(_project(x[token], weight, role.global_all[e]))
                assert torch.equal(want, result[token, route])
        down_x = _inputs(ids.numel(), I)
        down = moe.down_routes(down_x, ids, rw, counters=counts)
        assert counts.tolist() == [ids.numel()] * 4
        flat = torch.empty((ids.numel(), H), device="cuda", dtype=x.dtype)
        for e, weight in enumerate(wd):
            sel, = torch.where(ids.flatten() == e)
            raw = _project(down_x[sel], weight, bundles[2].global_all[e])
            flat[sel] = stock.round_fp64_to_bf16(raw * rw.flatten()[sel, None].double())
        assert torch.equal(down, flat.reshape(len(ids), 2, -1).float().sum(1).bfloat16())
        counts.zero_()
        act = moe.swiglu(x, ids, rw, limit=0.5)
        g, u = gu.flatten(0, 1).float().chunk(2, -1)
        g = g.clamp_max(.5)
        flat_act = ((g / (1 + torch.exp(-g))) * u.clamp(-.5, .5)).bfloat16()
        routing = moe._routing(ids, rw)
        assert torch.equal(act, flat_act[routing.flat_sorted.long()])
        expected = moe.down_routes(flat_act, ids, rw)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = moe(x, ids, rw, swiglu_limit=.5, counters=counts)
        graph.replay()
        assert counts.tolist() == [ids.numel()] * 4
        assert torch.equal(out, expected)
        counts.zero_()

    with pytest.raises(GrammarError, match="x must be contiguous"):
        moe.gate_up(x.T.contiguous().T, ids, rw)
    with pytest.raises(GrammarError, match="routing_weights"):
        moe.down_routes(down_x, ids, rw.double())
    with pytest.raises(GrammarError, match="expert_ids"):
        moe.gate_up(x, ids.T.contiguous().T, rw)
    bundles[0].global_all[0] = float("nan")
    bundles[1].global_all[1] = float("nan")
    sorted_ids = ids.flatten()[routing.flat_sorted.long()]
    assert torch.equal(moe.swiglu(x, ids, rw, limit=.5).isnan(), (sorted_ids < 2)[:, None].expand(-1, I))
