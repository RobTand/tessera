"""Tests for Wave-4 PR 4: batched CUDA C++ LUT swap passes, batched elimination,
and batched ``_fit_lut`` coordination in ``encode_units``.

Verifies bit-for-bit parity against both the Triton fused path
(``_cuda_ext`` patched to ``None``) and the PyTorch reference
(``_lut_swap_passes_reference`` / ``TESSERA_LUT_FUSED=0``), plus C++ rank,
overlap, device-table, and capture validation, invalid-bracket refusal,
mixed-device deferred-scale fallback, batched tripwire fallback,
``torch.inference_mode()`` / ``requires_grad`` safety, and multi-unit
``encode_linears`` wire-byte parity.
"""

from __future__ import annotations

import dataclasses
import struct
import warnings

import pytest
import torch

import tessera.encode as enc
import tessera.lut_fused as lf
from tessera.alphabet import E2M1_GRID, tuple_grid
from tessera.compensate import block_ldl, regularize_hessian
from tessera.export import encode_linear, encode_linears

cuda = pytest.mark.skipif(not lf.fused_available(), reason="requires CUDA and Triton")
#: The swap passes replicate torch's CUDA float32 ``sum``; ``lut_swap_refusal`` refuses a
#: ROCm torch, whose ``sum`` reduces in another order (tessera#481).
cuda_sum = pytest.mark.skipif(not lf.fused_available() or bool(torch.version.hip),
                              reason="the LUT swap replica is torch's CUDA sum order")
K2 = tuple_grid(E2M1_GRID, 2)
FIRST = enc.E4M3_NORMAL_BYTES[0]


def _bits(x) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _unit(n: int, seed: int, dead_frac: float = 0.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    t = torch.exp(torch.randn(n, device="cuda", generator=g) * 0.7)
    w = torch.exp(torch.randn(n, device="cuda", generator=g) * 1.2)
    if dead_frac > 0.0:
        w = torch.where(torch.rand(n, device="cuda", generator=g) < dead_frac,
                        torch.zeros_like(w), w)
    return t.contiguous(), w.contiguous()


def _global_scale(t: torch.Tensor) -> float:
    return float(2.0 ** (torch.floor(torch.log2(t.max())).item() - 6.0))


def _ext():
    ext = lf._cuda_ext(torch.device("cuda"))
    assert ext is not None, f"CUDA lut_fused extension failed to load: {lf._cuda_ext_status('cuda')}"
    return ext


@cuda_sum
@pytest.mark.parametrize("n", [128, 131, 1000, 130560, 130561, 229376])
def test_cuda_position_costs_bit_exact_across_lanes_blocks_and_alignment(n, monkeypatch):
    """CUDA C++ ``position_costs`` matches ``encode._lut_cost`` bit-for-bit across
    all lane counts (32..512), single/multi-block plans, and unaligned slices."""
    ext = _ext()
    assert ext is not None
    # Extra 1-element prefix tests the non-16-byte-aligned scalar load fallback.
    s_full, w_full = _unit(n + 1, seed=n + 17)
    for offset in (0, 1):
        s = s_full[offset : offset + n]
        w = w_full[offset : offset + n]
        grid = enc.e4m3_positive_values("cuda") * _global_scale(s)
        pick = torch.randperm(grid.numel(), generator=torch.Generator().manual_seed(n + offset)).cuda()
        table, values = grid[pick[:16]], grid[pick[16:36]].sort().values
        monkeypatch.delenv("TESSERA_LUT_FUSED_TILE", raising=False)
        got = lf.position_costs(s, w, table, values, 5)
        with monkeypatch.context() as m:
            m.setattr(lf, "_cuda_ext", lambda device: None)
            tri = lf.position_costs(s, w, table, values, 5)
        assert torch.equal(got.view(torch.int32), tri.view(torch.int32))
        for u in (0, 7, values.numel() - 1):
            trial = table.clone()
            trial[5] = values[u]
            want = enc._lut_cost(s, w, trial)
            assert _bits(got[u]) == _bits(want)


@cuda_sum
def test_batched_eliminate_and_swap_passes_match_serial_and_reference(monkeypatch):
    """``eliminate_fused_batched`` and ``swap_passes_fused_batched`` match serial
    Triton and PyTorch reference bit-for-bit across mixed brackets, dead halves,
    mixed lane widths, and swap caps."""
    _ext()
    grid_all = enc.e4m3_positive_values("cuda")
    specs = [
        (4096, 101, 0.0, 32),
        (4096, 102, 0.0, 32),
        (4096, 103, 0.0, 1),   # exercises final-check path when swaps cap is hit
        (4096, 104, 0.0, 0),   # swaps == 0 identity pass-through
        (131, 105, 0.0, 32),   # LANES=32 distinct lane group
        (130561, 106, 0.0, 32),  # multi-block stage_batched_kernel path
        (4096, 107, 0.25, 32),  # dead halves (different live n)
    ]
    raw = []
    for n, seed, dead, swaps in specs:
        t, w = _unit(n, seed, dead_frac=dead)
        gs = _global_scale(t)
        gv = grid_all * gs
        live = w > 0
        s, ww = t[live].contiguous(), w[live].contiguous()
        lo, hi = float(s.min()), float(s.max())
        first = max(int((gv < lo).sum()) - 1, 0)
        last = min(int((gv <= hi).sum()) + 1, gv.numel())
        while last - first < 16:
            if first > 0:
                first -= 1
            if last - first < 16 and last < gv.numel():
                last += 1
        cands = torch.arange(first + FIRST, last + FIRST, dtype=torch.long, device="cuda")
        tab = gv[first:last]
        raw.append((s, ww, tab, cands, gv, first, last, swaps))

    # 1. Batched eliminate on the 4 matching-n units (n=4096)
    same_n = raw[:4]
    kept_batched = lf.eliminate_fused_batched(
        [x[0] for x in same_n], [x[1] for x in same_n], [x[2] for x in same_n], 16,
    )
    kept_serial = [lf.eliminate_fused(x[0], x[1], x[2], 16) for x in same_n]
    for kb, ks in zip(kept_batched, kept_serial):
        assert torch.equal(kb, ks)

    # 2. Batched swap passes across ALL 7 units (mixed lanes, multi-block, swaps=0/1/32)
    items = []
    for idx, (s, ww, tab, cands, gv, first, last, swaps) in enumerate(raw):
        kept = kept_batched[idx] if idx < 4 else lf.eliminate_fused(s, ww, tab, 16)
        items.append((s, ww, tab[kept].contiguous(), cands[kept].contiguous(), gv, first, last, swaps))

    monkeypatch.delenv("TESSERA_LUT_FUSED_TILE", raising=False)
    before_fused = lf.STATS["fused"]
    got_batched = lf.swap_passes_fused_batched(items)
    # 6 items run swaps > 0; 1 item has swaps == 0 (must return exact input objects).
    assert got_batched[3][0] is items[3][2] and got_batched[3][1] is items[3][3]
    assert lf.STATS["fused"] == before_fused + 6

    with monkeypatch.context() as m:
        m.setattr(lf, "_cuda_ext", lambda device: None)
        got_triton = [lf.swap_passes_fused(*it) for it in items]
    got_ref = [enc._lut_swap_passes_reference(*it) for it in items]
    for idx, (gb, gt, gr) in enumerate(zip(got_batched, got_triton, got_ref)):
        assert gb is not None and gt is not None, f"unit {idx} tripped"
        assert torch.equal(gb[0].view(torch.int32), gt[0].view(torch.int32)), f"table triton {idx}"
        assert torch.equal(gb[1], gt[1]), f"bytes triton {idx}"
        assert torch.equal(gb[0].view(torch.int32), gr[0].view(torch.int32)), f"table ref {idx}"
        assert torch.equal(gb[1], gr[1]), f"bytes ref {idx}"


@cuda
def test_cuda_lut_nonfinite_and_capture_fallback_and_validation(monkeypatch):
    """Non-finite inputs fall back cleanly, graph capture falls back to Triton
    in ``position_costs``, invalid brackets are refused at the batched
    elimination boundary, and C++ entry points validate ranks, aliasing,
    device tables before touching scratch, and capture before launching."""
    ext = _ext()
    s, w = _unit(256, seed=201)
    gs = _global_scale(s)
    gv = enc.e4m3_positive_values("cuda") * gs
    tab = gv[:16].contiguous()
    cands = torch.arange(FIRST, FIRST + 16, dtype=torch.long, device="cuda")

    # Non-finite target triggers fallback (returns None, bumps STATS["nonfinite"]).
    s_nan = s.clone()
    s_nan[0] = float("nan")
    nf_before = lf.STATS["nonfinite"]
    res_nf = lf.swap_passes_fused_batched([(s_nan, w, tab, cands, gv, 0, 40, 4)])
    assert res_nf == [None]
    assert lf.STATS["nonfinite"] == nf_before + 1

    # eliminate_fused_batched refuses brackets exceeding _ELIMINATE_VEC or below entries.
    wide_tab = torch.linspace(0.1, 4.0, 129, dtype=torch.float32, device="cuda")
    narrow_tab = gv[:8].contiguous()
    with pytest.raises(ValueError, match="refused unit 0"):
        lf.eliminate_fused_batched([s, s], [w, w], [wide_tab, gv[:32].contiguous()], 16)
    with pytest.raises(ValueError, match="refused unit 1"):
        lf.eliminate_fused_batched([s, s], [w, w], [gv[:32].contiguous(), narrow_tab], 16)

    # C++ refuses aliased output/input buffer, invalid lanes, and wrong tensor ranks.
    vals = gv[16:32].contiguous()
    out = torch.empty(16, dtype=torch.float32, device="cuda")
    plan = lf._plan(s)
    with pytest.raises(RuntimeError, match="overlaps"):
        ext.position_costs_cuda(s, w, tab, vals, vals, out, 0,
                                plan.lanes, plan.blocks, plan.step, plan.vectors)
    with pytest.raises(RuntimeError, match="lanes must be one of"):
        ext.position_costs_cuda(s, w, tab, vals, out, out, 0,
                                48, plan.blocks, plan.step, plan.vectors)
    with pytest.raises(RuntimeError, match="must be 1-D"):
        ext.position_costs_cuda(s.view(1, -1), w, tab, vals, out, out, 0,
                                plan.lanes, plan.blocks, plan.step, plan.vectors)

    # C++ init_unused_batched_cuda and swap_pass_batched_cuda validate device tables
    # before writing scratch: bad inuse zeroes unwritten tail and sets flags[1]=1;
    # bad cand sets flags[1]=1 and leaves the dist sentinel untouched.
    bracket = 40
    entries = 16
    ntrial = bracket - entries
    grid = gv[:bracket].contiguous()
    inuse_bad = torch.ones(bracket, dtype=torch.int8, device="cuda")
    unused = torch.full((ntrial,), 99, dtype=torch.int32, device="cuda")
    vals_u = torch.full((ntrial,), -55.0, dtype=torch.float32, device="cuda")
    flags = torch.zeros(3, dtype=torch.int32, device="cuda")
    ext.init_unused_batched_cuda([inuse_bad], [unused], [vals_u], [grid], [flags])
    assert int(flags[1].item()) == 1
    assert torch.equal(unused, torch.zeros_like(unused))
    assert torch.equal(vals_u, torch.zeros_like(vals_u))

    dist = torch.full((s.numel(),), -123.0, dtype=torch.float32, device="cuda")
    cand = torch.arange(entries, dtype=torch.int32, device="cuda")
    cost = torch.zeros(ntrial, dtype=torch.float32, device="cuda")
    blk = torch.zeros(ntrial * plan.blocks, dtype=torch.float32, device="cuda") if plan.blocks > 1 else cost
    base = torch.tensor(1.0, dtype=torch.float64, device="cuda")
    running = enc._lut_cost(s, w, tab)
    with pytest.raises(RuntimeError, match="must be 0-D"):
        ext.swap_pass_batched_cuda(
            [s], [w], [dist], [tab.clone()], [cand], [inuse_bad],
            [unused], [vals_u], [grid], [cost], [blk], [base.view(1)], [flags], [None],
            [running], False, plan.lanes, [plan.blocks], [plan.step], [plan.vectors],
        )
    # flags[1] already 1 from init_unused: pass must not touch dist.
    ext.swap_pass_batched_cuda(
        [s], [w], [dist], [tab.clone()], [cand], [inuse_bad],
        [unused], [vals_u], [grid], [cost], [blk], [base], [flags], [None],
        [running], False, plan.lanes, [plan.blocks], [plan.step], [plan.vectors],
    )
    assert bool((dist == -123.0).all())

    # Valid inuse/unused but out-of-range cand[0] = 999: validate_pass_batched_kernel
    # flags it before dist_batched_kernel writes scratch.
    inuse_ok = torch.zeros(bracket, dtype=torch.int8, device="cuda")
    inuse_ok[:entries] = 1
    flags_c = torch.zeros(3, dtype=torch.int32, device="cuda")
    ext.init_unused_batched_cuda([inuse_ok], [unused], [vals_u], [grid], [flags_c])
    assert int(flags_c[1].item()) == 0
    cand_bad = cand.clone()
    cand_bad[0] = 999
    ext.swap_pass_batched_cuda(
        [s], [w], [dist], [tab.clone()], [cand_bad], [inuse_ok],
        [unused], [vals_u], [grid], [cost], [blk], [base], [flags_c], [None],
        [running], False, plan.lanes, [plan.blocks], [plan.step], [plan.vectors],
    )
    assert int(flags_c[1].item()) == 1
    assert bool((dist == -123.0).all())

    # Direct C++ position_costs_cuda refuses stream capture BEFORE launching kernels.
    out_cap = torch.full((16,), -77.0, dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()
    cap_stream = torch.cuda.Stream()
    g_bad = torch.cuda.CUDAGraph()
    with torch.cuda.stream(cap_stream):
        g_bad.capture_begin(capture_error_mode="thread_local")
        try:
            with pytest.raises(RuntimeError, match="stream capture"):
                ext.position_costs_cuda(s, w, tab, vals, out_cap, out_cap, 0,
                                        plan.lanes, plan.blocks, plan.step, plan.vectors)
        finally:
            g_bad.capture_end()
    torch.cuda.synchronize()
    assert bool((out_cap == -77.0).all())

    # Stream capture falls back cleanly to Triton in position_costs without C++ capture error.
    monkeypatch.delenv("TESSERA_LUT_FUSED_TILE", raising=False)
    # Warm Triton path first so capture records launches without JIT.
    with monkeypatch.context() as m:
        m.setattr(lf, "_cuda_ext", lambda device: None)
        ref = lf.position_costs(s, w, tab, vals, 0)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cap_out = lf.position_costs(s, w, tab, vals, 0)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(cap_out.view(torch.int32), ref.view(torch.int32))


@cuda
@pytest.mark.parametrize("check,scale,tripped", [(True, 2.0, 1), (True, 1.0, 0), (False, 2.0, 0)])
def test_a_pass_starts_from_torchs_running_cost_and_holds_the_base_to_it(check, scale, tripped):
    """``running`` (torch's ``_lut_cost`` of the table) is a pass's starting base.  With
    ``check`` a base other than it trips the unit before any scratch is written."""
    ext = _ext()
    s, w = _unit(256, seed=503)
    grid = (enc.e4m3_positive_values("cuda") * _global_scale(s))[:40].contiguous()
    tab = grid[:16].contiguous()
    plan = lf._plan(s)
    running = enc._lut_cost(s, w, tab)
    inuse = torch.zeros(40, dtype=torch.int8, device="cuda")
    inuse[:16] = 1
    unused = torch.empty(24, dtype=torch.int32, device="cuda")
    vals = torch.empty(24, device="cuda")
    flags = torch.tensor([1, 0, 0], dtype=torch.int32, device="cuda")
    ext.init_unused_batched_cuda([inuse], [unused], [vals], [grid], [flags])
    dist = torch.full((s.numel(),), -123.0, device="cuda")
    cost = torch.empty(24, device="cuda")
    blk = torch.empty(24 * plan.blocks, device="cuda") if plan.blocks > 1 else cost
    base = torch.tensor(float(running) * scale, dtype=torch.float64, device="cuda")
    ext.swap_pass_batched_cuda(
        [s], [w], [dist], [tab.clone()], [torch.arange(16, dtype=torch.int32, device="cuda")],
        [inuse], [unused], [vals], [grid], [cost], [blk], [base], [flags], [None], [running],
        check, plan.lanes, [plan.blocks], [plan.step], [plan.vectors],
    )
    assert int(flags[1]) == tripped
    assert bool((dist == -123.0).all()) == bool(tripped)
    if tripped:
        assert float(base) == float(running) and int(flags[0]) == 0
    else:
        assert float(base) <= float(running)


@cuda
def test_outputs_are_disjoint_across_units_and_inputs_may_share():
    """The overlap check spans the whole batch: one unit's output may not touch another
    unit's output or input, and units may read one input."""
    ext = _ext()
    grid = torch.linspace(1.0, 2.0, 40, device="cuda")

    def unit():
        inuse = torch.zeros(40, dtype=torch.int8, device="cuda")
        inuse[:16] = 1
        return (inuse, torch.empty(24, dtype=torch.int32, device="cuda"),
                torch.empty(24, device="cuda"), torch.zeros(3, dtype=torch.int32, device="cuda"))

    a, b = unit(), unit()
    ext.init_unused_batched_cuda([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], [grid, grid],
                                 [a[3], b[3]])
    assert torch.equal(a[2], grid[16:]) and torch.equal(b[2], grid[16:])
    with pytest.raises(RuntimeError, match="flags overlaps flags"):
        ext.init_unused_batched_cuda([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], [grid, grid],
                                     [a[3], a[3]])
    wide = torch.linspace(1.0, 2.0, 64, device="cuda")
    with pytest.raises(RuntimeError, match="grid overlaps vals"):
        ext.init_unused_batched_cuda([a[0], b[0]], [a[1], b[1]], [a[2], wide[30:54]],
                                     [wide[:40], grid], [a[3], b[3]])


@cuda_sum
def test_run_lut_fits_mixed_device_deferred_scale_and_batched_tripwire(monkeypatch):
    """Mixed-device ``_run_lut_fits`` with deferred ``global_scale=None`` does not
    crash on ``torch.stack``, and a single tripped unit inside a batched
    ``_run_lut_fits`` call falls back to ``_lut_swap_passes_reference`` while the
    remaining units keep their fused results."""
    _ext()
    # 1. Mixed-device deferred global_scale=None fallback.
    t_cuda, w_cuda = _unit(512, seed=401)
    t_cpu, w_cpu = t_cuda.cpu(), w_cuda.cpu()
    mixed = enc._run_lut_fits([
        enc._LutFit(t_cpu, w_cpu, None, 16),
        enc._LutFit(t_cuda, w_cuda, None, 16),
    ])
    ref_cpu = enc._fit_lut(t_cpu, w_cpu, _global_scale(t_cpu), 16)
    ref_cuda = enc._fit_lut(t_cuda, w_cuda, _global_scale(t_cuda), 16)
    assert torch.equal(mixed[0][0], ref_cpu[0]) and torch.equal(mixed[0][1], ref_cpu[1])
    assert torch.equal(mixed[1][0], ref_cuda[0]) and torch.equal(mixed[1][1], ref_cuda[1])

    # 2. Batched tripwire seam at B=3: all 3 units share lanes=512 (one C++ batch);
    #    unit 1 (same proven seed=6, n=229376 unit as test_lut_fused.py) uses a
    #    wrong reduction plan (blocks=1) so the real C++ first-trial tripwire
    #    returns None for unit 1 while units 0 & 2 stay fused; all 3 match
    #    TESSERA_LUT_FUSED=0 reference bit-for-bit.
    u0 = _unit(4096, seed=410)
    u1 = _unit(229376, seed=6)
    u2 = _unit(4096, seed=412)
    reqs = [enc._LutFit(t, w, _global_scale(t), 16) for t, w in (u0, u1, u2)]
    with monkeypatch.context() as m:
        m.setenv("TESSERA_LUT_FUSED", "0")
        refs = [enc._fit_lut(r.targets, r.weights, r.global_scale, r.entries) for r in reqs]

    real_plan = lf._plan
    right1 = real_plan(u1[0])
    assert real_plan(u0[0]).lanes == right1.lanes == real_plan(u2[0]).lanes
    wrong1 = dataclasses.replace(
        right1, blocks=1, step=right1.lanes,
        vectors=-(-(right1.n // 4) // right1.lanes),
    )

    def _bad_plan_for_u1(targets):
        if targets.numel() == u1[0].numel():
            return wrong1
        return real_plan(targets)

    monkeypatch.delenv("TESSERA_LUT_FUSED_TILE", raising=False)
    monkeypatch.setenv("TESSERA_LUT_FUSED", "1")
    monkeypatch.setattr(lf, "_plan", _bad_plan_for_u1)
    monkeypatch.setitem(lf.STATS, "tripped", 0)
    fused_before = lf.STATS["fused"]
    with pytest.warns(RuntimeWarning, match="differed from torch"):
        got = enc._run_lut_fits(reqs)
    assert lf.STATS["tripped"] == 1
    assert lf.STATS["fused"] == fused_before + 2
    for idx, (ref_item, got_item) in enumerate(zip(refs, got)):
        assert torch.equal(got_item[0], ref_item[0]), f"tripwire bytes {idx}"
        assert torch.equal(got_item[1].view(torch.int32), ref_item[1].view(torch.int32)), f"tripwire table {idx}"


@cuda_sum
def test_encode_linears_batched_lut_bit_exact_with_and_without_metric(monkeypatch):
    """End-to-end ``encode_linears`` (B=4) matches solo ``encode_linear`` and
    Triton fallback byte-for-byte with plain and 1-D/2-D metric refits, plus
    under ``torch.inference_mode()`` and with ``requires_grad=True`` inputs,
    and exercises both batched ``_run_lut_fits`` and CUDA C++ ``swap_pass_batched_cuda``."""
    ext = _ext()
    rows, cols, B = 64, 128, 4
    g = torch.Generator(device="cpu").manual_seed(303)
    ws = [(torch.randn(rows, cols, generator=g) * 0.03).to(device="cuda", dtype=torch.bfloat16).contiguous()
          for _ in range(B)]
    h = torch.eye(cols, dtype=torch.float32) + 0.01 * torch.randn(cols, cols, generator=g)
    h = regularize_hessian((h.T @ h).cuda())
    ldl = block_ldl(h, block=32)
    names = [f"u{i}" for i in range(B)]

    for metric in (None, torch.diag(h), h):
        with monkeypatch.context() as m:
            m.setattr(lf, "_cuda_ext", lambda device: None)
            ref_solo = [
                encode_linear(
                    ws[i], name=names[i], grid=K2, q256=896, ldl=ldl, ldl_block=32,
                    scale_refit=4, refit_metric=metric, verify=True,
                )
                for i in range(B)
            ]
        cpp_batches: list[int] = []
        fit_batches: list[int] = []

        class _SpyExt:
            def __getattr__(self, name):
                return getattr(ext, name)

            def swap_pass_batched_cuda(self, s_l, *args, **kwargs):
                cpp_batches.append(len(s_l))
                return ext.swap_pass_batched_cuda(s_l, *args, **kwargs)

        real_run = enc._run_lut_fits

        def _spy_run(reqs):
            fit_batches.append(len(reqs))
            return real_run(reqs)

        spy_ext = _SpyExt()
        fused_before = lf.STATS["fused"]
        with monkeypatch.context() as m:
            m.delenv("TESSERA_LUT_FUSED_TILE", raising=False)
            m.setattr(lf, "_cuda_ext", lambda device: spy_ext)
            m.setattr(enc, "_run_lut_fits", _spy_run)
            got_batch = encode_linears(
                ws, names=names, grid=K2, q256=896, ldl=[ldl] * B, ldl_block=32,
                scale_refit=4, refit_metric=None if metric is None else [metric] * B, verify=True,
            )
        assert any(sz == B for sz in fit_batches), f"expected batched _run_lut_fits(B={B}), got {fit_batches}"
        assert any(sz > 1 for sz in cpp_batches), f"expected batched CUDA C++ swap calls, got {cpp_batches}"
        assert lf.STATS["fused"] > fused_before
        for s_u, b_u in zip(ref_solo, got_batch):
            assert b_u.blob == s_u.blob
        if metric is None:
            with torch.inference_mode():
                got_inf = encode_linears(
                    ws, names=names, grid=K2, q256=896, ldl=[ldl] * B, ldl_block=32,
                    scale_refit=4, verify=True,
                )
            for s_u, i_u in zip(ref_solo, got_inf):
                assert i_u.blob == s_u.blob
            ws_grad = [w.detach().clone().requires_grad_(True) for w in ws]
            got_grad = encode_linears(
                ws_grad, names=names, grid=K2, q256=896, ldl=[ldl] * B, ldl_block=32,
                scale_refit=4, verify=True,
            )
            for s_u, g_u in zip(ref_solo, got_grad):
                assert g_u.blob == s_u.blob


@cuda
def test_duplicate_candidate_bytes_sets_deterministic_first_cost_and_falls_back(monkeypatch):
    """Duplicate candidate bytes trigger validation failure (`flags[1]=1`),
    overwrite `first_cost[0]` with deterministic NaN instead of leaving it
    unwritten, and return `None` via the tripwire through Python wrappers."""
    ext = _ext()
    s, w = _unit(256, seed=501)
    gs = _global_scale(s)
    gv = enc.e4m3_positive_values("cuda") * gs
    bracket = 40
    entries = 16
    ntrial = bracket - entries
    grid = gv[:bracket].contiguous()
    tab = grid[:entries].contiguous()
    plan = lf._plan(s)

    # 1. Direct C++ check: valid inuse/unused (flags[1]=0 after init_unused),
    #    then duplicate cand[1] == cand[0] triggers validate_pass_batched_kernel
    #    (flags[1]=1) and accept_batched_kernel overwrites pre-filled first_cost[0]=123.0
    #    with deterministic quiet NaN while leaving dist untouched.
    inuse = torch.zeros(bracket, dtype=torch.int8, device="cuda")
    inuse[:entries] = 1
    unused = torch.zeros(ntrial, dtype=torch.int32, device="cuda")
    vals_u = torch.zeros(ntrial, dtype=torch.float32, device="cuda")
    flags = torch.zeros(3, dtype=torch.int32, device="cuda")
    ext.init_unused_batched_cuda([inuse], [unused], [vals_u], [grid], [flags])
    assert int(flags[1].item()) == 0
    cand_dup = torch.arange(entries, dtype=torch.int32, device="cuda")
    cand_dup[1] = cand_dup[0]
    dist = torch.full((s.numel(),), -123.0, dtype=torch.float32, device="cuda")
    cost = torch.zeros(ntrial, dtype=torch.float32, device="cuda")
    blk = torch.zeros(ntrial * plan.blocks, dtype=torch.float32, device="cuda") if plan.blocks > 1 else cost
    base = torch.tensor(1.0, dtype=torch.float64, device="cuda")
    first_cost = torch.tensor([123.0], dtype=torch.float32, device="cuda")
    ext.swap_pass_batched_cuda(
        [s], [w], [dist], [tab.clone()], [cand_dup], [inuse],
        [unused], [vals_u], [grid], [cost], [blk], [base], [flags], [first_cost],
        [enc._lut_cost(s, w, tab)], False, plan.lanes, [plan.blocks], [plan.step], [plan.vectors],
    )
    assert int(flags[1].item()) == 1
    assert bool(torch.isnan(first_cost[0]))
    assert bool((dist == -123.0).all())

    # 2. Python wrapper check (solo and batched): duplicate candidate_bytes
    #    falls back cleanly via tripwire without reading unwritten memory.
    cands_dup = torch.arange(FIRST, FIRST + entries, dtype=torch.long, device="cuda")
    cands_dup[1] = cands_dup[0]
    monkeypatch.delenv("TESSERA_LUT_FUSED_TILE", raising=False)
    monkeypatch.setitem(lf.STATS, "tripped", 0)
    with pytest.warns(RuntimeWarning, match="differed from torch"):
        solo = lf.swap_passes_fused(s, w, tab, cands_dup, gv, 0, bracket, 4)
    assert solo is None
    assert lf.STATS["tripped"] == 1
    batched = lf.swap_passes_fused_batched([(s, w, tab, cands_dup, gv, 0, bracket, 4)])
    assert batched == [None]
    assert lf.STATS["tripped"] == 2


@cuda_sum
def test_unusable_extensions_dir_falls_back_to_triton(tmp_path, monkeypatch):
    """An unusable `TORCH_EXTENSIONS_DIR` stays inside `_load_cuda_extension`'s
    failure boundary (`build_failed`), emits a warning, and falls back to Triton."""
    s, w = _unit(256, seed=502)
    gs = _global_scale(s)
    gv = enc.e4m3_positive_values("cuda") * gs
    bracket = 40
    entries = 16
    tab = gv[:entries].contiguous()
    vals = gv[entries:bracket].contiguous()
    cands = torch.arange(FIRST, FIRST + entries, dtype=torch.long, device="cuda")
    ref_costs = torch.stack([
        enc._lut_cost(s, w, torch.cat([vals[u:u + 1], tab[1:]])) for u in range(vals.numel())
    ])
    ref_tab, ref_cands = enc._lut_swap_passes_reference(s, w, tab, cands, gv, 0, bracket, 4)

    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.delenv("TESSERA_LUT_FUSED_TILE", raising=False)
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(blocker))
    monkeypatch.setattr(lf, "_CUDA_EXT_CACHE", {})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        status, payload = lf._cuda_ext_status("cuda")
    assert status == "build_failed"
    assert isinstance(payload, OSError)
    assert any(
        issubclass(w.category, RuntimeWarning)
        and "CUDA C++ extension build failed" in str(w.message)
        for w in caught
    ), f"expected build_failed RuntimeWarning, got {[str(w.message) for w in caught]}"

    got_costs = lf.position_costs(s, w, tab, vals, 0)
    assert torch.equal(got_costs.view(torch.int32), ref_costs.view(torch.int32))
    got = lf.swap_passes_fused(s, w, tab, cands, gv, 0, bracket, 4)
    assert got is not None
    assert torch.equal(got[0].view(torch.int32), ref_tab.view(torch.int32))
    assert torch.equal(got[1], ref_cands)
