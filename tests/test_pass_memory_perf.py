"""Tests for Wave-4 PR 3: zero-redundant-copy stacked passes and compact block scales.

``encode._run_pass`` used to re-stack immutable ``base`` every pass, expand and
stack ``[B, rows, cols]`` block scales and weights every pass, stack all four
``[B, steps, cols]`` output planes on every pass (even intermediate passes
whose planes are immediately overwritten after refit), and copy all four planes
back after every pass.

These tests verify both the allocation/stack reduction contract and bit-for-bit
equivalence across TCQ, WINDOW, mixed-rate, completion > 0, S6B, LUT, MX,
CHANNEL, unaligned LDLQ/half fallbacks, release, and CUDA.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

import tessera.encode as enc
from tessera.alphabet import BF16_GRID, E2M1_GRID, E4M3_GRID, build_forest, tuple_grid
from tessera.compensate import block_ldl, regularize_hessian
from tessera.encode import _Pass, _encode_unit_steps, _run_pass, encode_unit, encode_units
from tessera.errors import GrammarError
from tessera.export import encode_linear, encode_linears
from tessera.linear_encoding import DEFAULT_CODE, _stage_framing_planes
from tessera.manifest import BodyKind, ScalePlaneKind

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

K2 = tuple_grid(E2M1_GRID, 2)


def _weights(rows: int, cols: int, seed: int, device: str = "cpu", dtype=torch.bfloat16) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(rows, cols, generator=g) * 0.05).to(device=device, dtype=dtype).contiguous()


def _ldl(cols: int, block: int, seed: int, device: str = "cpu") -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.eye(cols, dtype=torch.float32) + 0.02 * torch.randn(cols, cols, generator=g)
    h = regularize_hessian((a.T @ a).to(device))
    return block_ldl(h, block=block)


def _assert_same_unit(a, b) -> None:
    for field in dataclasses.fields(a):
        va, vb = getattr(a, field.name), getattr(b, field.name)
        if isinstance(va, torch.Tensor):
            assert va.dtype == vb.dtype and va.shape == vb.shape, field.name
            assert torch.equal(va.cpu(), vb.cpu()), field.name
        elif isinstance(va, float):
            assert va.hex() == vb.hex(), field.name
        else:
            assert va == vb, field.name


def test_intermediate_refit_passes_skip_plane_writes_and_use_compact_scale():
    """Passes before the final pass yield ``need_planes=False`` and compact
    ``scale_repeat=half``, leaving caller plane buffers untouched while
    computing bit-identical ``units``."""
    rows, cols, half = 16, 64, 16
    forest = build_forest(7, grid=K2)
    rates = (7,) * cols
    w0, w1 = _weights(rows, cols, 11), _weights(rows, cols, 12)
    l0 = _ldl(cols, 32, 21)

    g0 = _encode_unit_steps(
        w0, forest, rates, DEFAULT_CODE, span=2, completion=0, half=half,
        scale_plane=ScalePlaneKind.LUT, trellis_weighting="scale",
        scale_refit=3, ldl=l0, ldl_block=32,
    )
    g1 = _encode_unit_steps(
        w1, forest, rates, DEFAULT_CODE, span=2, completion=0, half=half,
        scale_plane=ScalePlaneKind.LUT, trellis_weighting="scale",
        scale_refit=3, ldl=l0, ldl_block=32,
    )
    try:
        p0, p1 = g0.send(None), g1.send(None)
        assert isinstance(p0, _Pass) and isinstance(p1, _Pass)
        assert p0.need_planes is False and p1.need_planes is False
        assert p0.scale_repeat == half and p1.scale_repeat == half
        assert p0.scale.shape == (rows, cols // half)
        assert p0.weights is not None and p0.weights.shape == (rows, cols // half)
        assert p0.same_pass_as(p1)
        assert not p0.same_pass_as(dataclasses.replace(p1, need_planes=True))
        assert not p0.same_pass_as(dataclasses.replace(p1, scale_repeat=1))

        # Sentinel-fill caller planes; ``need_planes=False`` must not write them.
        sentinels = []
        for p in (p0, p1):
            for idx, pl in enumerate(p.planes):
                pl.fill_(7 + idx)
                sentinels.append(pl.clone())
        ans_fast = _run_pass([p0, p1], None)
        for pl, snap in zip([pl for p in (p0, p1) for pl in p.planes], sentinels):
            assert torch.equal(pl, snap), "intermediate pass unexpectedly wrote caller plane"

        # Reference comparison with expanded scale and need_planes=True.
        ref_passes = [
            dataclasses.replace(
                p,
                scale=p.scale.repeat_interleave(half, dim=1),
                weights=p.weights.repeat_interleave(half, dim=1),
                planes=tuple(pl.clone() for pl in p.planes),
                need_planes=True,
                scale_repeat=1,
            )
            for p in (p0, p1)
        ]
        ans_ref = _run_pass(ref_passes, None)
        for (u_fast, _), (u_ref, _) in zip(ans_fast, ans_ref):
            assert torch.equal(u_fast, u_ref)

        # Advance to pass 2 (final pass): must set ``need_planes=True``.
        for step_idx in range(2):
            p0 = g0.send(ans_fast[0])
            p1 = g1.send(ans_fast[1])
            assert p0.need_planes is (step_idx == 1)
            assert p1.need_planes is (step_idx == 1)
            ans_fast = _run_pass([p0, p1], None)
    finally:
        g0.close()
        g1.close()


def test_run_pass_caches_base_and_eliminates_plane_and_full_scale_stacks(monkeypatch):
    """Across 4 refit passes of a 2-unit LUT/LDLQ batch, ``_run_pass`` must:
    - stack ``base`` ([2, rows, cols]) at most once,
    - never stack any output plane ([2, steps, cols]), and
    - stack ``scale`` and ``weights`` at compact [2, rows, cols // half] width.
    """
    rows, cols, half = 16, 64, 16
    steps = rows // 2
    forest = build_forest(7, grid=K2)
    rates = (7,) * cols
    ws = [_weights(rows, cols, 31), _weights(rows, cols, 32)]
    ldl = _ldl(cols, 32, 41)

    orig_stack = torch.stack
    stack_shapes: list[tuple[tuple[int, ...], torch.dtype]] = []

    def spy_stack(tensors, *args, **kwargs):
        out = orig_stack(tensors, *args, **kwargs)
        stack_shapes.append((tuple(out.shape), out.dtype))
        return out

    monkeypatch.setattr(torch, "stack", spy_stack)
    got = encode_units(
        ws, forest, rates, DEFAULT_CODE, span=2, completion=0, half=half,
        scale_plane=ScalePlaneKind.LUT, trellis_weighting="scale",
        scale_refit=4, ldl=[ldl, ldl], ldl_block=32,
    )
    assert len(got) == 2

    base_stacks = [s for s in stack_shapes if s == ((2, rows, cols), torch.float32)]
    plane_stacks = [s for s in stack_shapes if s[0] == (2, steps, cols)]
    compact_stacks = [s for s in stack_shapes if s == ((2, rows, cols // half), torch.float32)]
    assert len(base_stacks) == 1, f"expected 1 cached base stack across 4 passes, got {len(base_stacks)}"
    assert len(plane_stacks) == 0, f"expected 0 output-plane stacks, got {plane_stacks}"
    # 4 passes x (scale + weights) = 8 compact stacks.
    assert len(compact_stacks) == 8, f"expected 8 compact scale/weight stacks, got {len(compact_stacks)}"


def test_run_pass_base_cache_invalidates_on_in_place_mutation():
    """Mutating a base tensor in place bumps ``_version`` and invalidates the
    ``_run_pass`` base cache rather than silently serving stale weights."""
    rows, cols, half = 16, 64, 16
    forest = build_forest(7, grid=K2)
    rates = (7,) * cols
    w0, w1 = _weights(rows, cols, 51), _weights(rows, cols, 52)
    g0 = _encode_unit_steps(
        w0, forest, rates, DEFAULT_CODE, span=2, completion=0, half=half,
        scale_plane=ScalePlaneKind.LUT, trellis_weighting="scale", scale_refit=1,
    )
    g1 = _encode_unit_steps(
        w1, forest, rates, DEFAULT_CODE, span=2, completion=0, half=half,
        scale_plane=ScalePlaneKind.LUT, trellis_weighting="scale", scale_refit=1,
    )
    try:
        p0, p1 = g0.send(None), g1.send(None)
        cache: dict = {}
        _run_pass([p0, p1], None, _cache=cache)
        cached_tensor = cache["base"]
        _run_pass([p0, p1], None, _cache=cache)
        assert cache["base"] is cached_tensor

        # In-place mutation of base[0] must invalidate the cache entry.
        p0.base.mul_(-1.0)
        mut_ans = _run_pass([p0, p1], None, _cache=cache)
        fresh_ans = _run_pass([p0, p1], None, _cache=None)
        assert cache["base"] is not cached_tensor
        assert torch.equal(mut_ans[0][0], fresh_ans[0][0])
        assert torch.equal(mut_ans[1][0], fresh_ans[1][0])
    finally:
        g0.close()
        g1.close()


def _run_with_expanded_planes_reference(fn, monkeypatch):
    """Run ``fn()`` while forcing every ``_Pass`` back to the pre-PR3 contract
    (``need_planes=True``, ``scale_repeat=1``, expanded scales/weights, no cache)."""
    orig_run_pass = enc._run_pass

    def _expanded_run_pass(passes, nonfinite, _cache=None):
        ref_passes = []
        for p in passes:
            sr = p.scale_repeat
            sc = p.scale.repeat_interleave(sr, dim=1) if sr > 1 else p.scale
            wt = (p.weights.repeat_interleave(sr, dim=1)
                  if (sr > 1 and p.weights is not None) else p.weights)
            ref_passes.append(dataclasses.replace(
                p, scale=sc, weights=wt, need_planes=True, scale_repeat=1,
            ))
        return orig_run_pass(ref_passes, nonfinite, _cache=None)

    with monkeypatch.context() as m:
        m.setattr(enc, "_run_pass", _expanded_run_pass)
        return fn()


def test_encode_units_under_inference_mode_matches_eager():
    """Batched ``encode_units`` must succeed and stay bit-exact both inside
    ``torch.inference_mode()`` (BF16 weights -> inference fp32 base) and when
    given pre-built fp32 inference tensors outside ``inference_mode``."""
    rows, cols, half = 16, 64, 16
    forest = build_forest(7, grid=K2)
    rates = (7,) * cols
    ws_bf16 = [_weights(rows, cols, 101), _weights(rows, cols, 102)]
    ldl = _ldl(cols, 32, 103)

    eager = encode_units(
        ws_bf16, forest, rates, DEFAULT_CODE, span=2, completion=0, half=half,
        scale_plane=ScalePlaneKind.LUT, trellis_weighting="scale",
        scale_refit=2, ldl=[ldl, ldl], ldl_block=32,
    )
    # Case A: encode_units inside torch.inference_mode() on BF16 weights.
    with torch.inference_mode():
        inside_inf = encode_units(
            ws_bf16, forest, rates, DEFAULT_CODE, span=2, completion=0, half=half,
            scale_plane=ScalePlaneKind.LUT, trellis_weighting="scale",
            scale_refit=2, ldl=[ldl, ldl], ldl_block=32,
        )
    for e, u in zip(eager, inside_inf):
        _assert_same_unit(e, u)

    # Case B: fp32 inference weights passed outside torch.inference_mode().
    with torch.inference_mode():
        ws_fp32_inf = [w.float().clone() for w in ws_bf16]
    assert all(w.is_inference() for w in ws_fp32_inf)
    outside_inf = encode_units(
        ws_fp32_inf, forest, rates, DEFAULT_CODE, span=2, completion=0, half=half,
        scale_plane=ScalePlaneKind.LUT, trellis_weighting="scale",
        scale_refit=2, ldl=[ldl, ldl], ldl_block=32,
    )
    for e, u in zip(eager, outside_inf):
        _assert_same_unit(e, u)


def test_compact_scale_and_need_planes_bit_exact_across_modes(monkeypatch):
    """Bit-for-bit parity against both solo ``B=1`` AND forced expanded
    ``need_planes=True, scale_repeat=1`` across TCQ/WINDOW, mixed rates (slice
    and tensor indices), completion > 0, S6B/LUT/MX, unaligned LDLQ/half,
    narrow cols < half, release, and deduplicated LDL check."""
    observed: list[tuple[bool, int]] = []
    orig_run_pass = enc._run_pass

    def _spy_run_pass(passes, release, _cache=None):
        for p in passes:
            observed.append((p.need_planes, p.scale_repeat))
        return orig_run_pass(passes, release, _cache=_cache)

    # 1. E2M1x2 LUT + LDLQ (4 refits, shared ldl)
    ws_k2 = [_weights(16, 64, 61), _weights(16, 64, 62)]
    ldl64 = _ldl(64, 32, 63)
    with monkeypatch.context() as m:
        m.setattr(enc, "_run_pass", _spy_run_pass)
        solo = [encode_linear(w, name=f"u{i}", grid=K2, q256=896, ldl=ldl64, ldl_block=32, scale_refit=4, verify=True)
                for i, w in enumerate(ws_k2)]
        batch = encode_linears(ws_k2, names=["u0", "u1"], grid=K2, q256=896, ldl=[ldl64, ldl64], ldl_block=32, scale_refit=4, verify=True)
    assert any(not np_ for np_, _ in observed), "expected need_planes=False on intermediate passes"
    assert any(sr > 1 for _, sr in observed), "expected compact scale_repeat > 1"
    ref_batch = _run_with_expanded_planes_reference(
        lambda: encode_linears(ws_k2, names=["u0", "u1"], grid=K2, q256=896, ldl=[ldl64, ldl64], ldl_block=32, scale_refit=4, verify=True),
        monkeypatch,
    )
    for s, b, r in zip(solo, batch, ref_batch):
        assert s.blob == b.blob == r.blob

    # 2. Mixed-rate step-2 slice (E4M3@896) and irregular rate tensor index, both with LUT + LDLQ
    f3, f4 = build_forest(3, grid=E4M3_GRID), build_forest(4, grid=E4M3_GRID)
    forests_mix = {3: f3, 4: f4}
    step2_rates = tuple(3 if i % 2 == 0 else 4 for i in range(64))
    irreg_rates = tuple(3 if (i % 5 in (0, 2)) else 4 for i in range(64))
    ws_s = [_weights(8, 64, 71), _weights(8, 64, 72)]
    for rates in (step2_rates, irreg_rates):
        u_solo = [encode_unit(w, forests_mix, rates, DEFAULT_CODE, scale_plane=ScalePlaneKind.LUT,
                              trellis_weighting="scale", scale_refit=2, completion=0, ldl=ldl64, ldl_block=32)
                  for w in ws_s]
        u_batch = encode_units(ws_s, forests_mix, rates, DEFAULT_CODE, scale_plane=ScalePlaneKind.LUT,
                               trellis_weighting="scale", scale_refit=2, completion=0, ldl=[ldl64, ldl64], ldl_block=32)
        u_ref = _run_with_expanded_planes_reference(
            lambda: encode_units(ws_s, forests_mix, rates, DEFAULT_CODE, scale_plane=ScalePlaneKind.LUT,
                                 trellis_weighting="scale", scale_refit=2, completion=0, ldl=[ldl64, ldl64], ldl_block=32),
            monkeypatch,
        )
        for s, b, r in zip(u_solo, u_batch, u_ref):
            _assert_same_unit(s, b)
            _assert_same_unit(b, r)

    # 3. completion=1 (writes_completion=True) with LUT + LDLQ + 2 refits
    f_c = build_forest(2, grid=E2M1_GRID)
    c_rates = (2,) * 64
    u_solo = [encode_unit(w, f_c, c_rates, DEFAULT_CODE, scale_plane=ScalePlaneKind.LUT,
                          trellis_weighting="scale", scale_refit=2, completion=1, ldl=ldl64, ldl_block=32)
              for w in ws_s]
    u_batch = encode_units(ws_s, f_c, c_rates, DEFAULT_CODE, scale_plane=ScalePlaneKind.LUT,
                           trellis_weighting="scale", scale_refit=2, completion=1, ldl=[ldl64, ldl64], ldl_block=32)
    u_ref = _run_with_expanded_planes_reference(
        lambda: encode_units(ws_s, f_c, c_rates, DEFAULT_CODE, scale_plane=ScalePlaneKind.LUT,
                             trellis_weighting="scale", scale_refit=2, completion=1, ldl=[ldl64, ldl64], ldl_block=32),
        monkeypatch,
    )
    for s, b, r in zip(u_solo, u_batch, u_ref):
        _assert_same_unit(s, b)
        _assert_same_unit(b, r)

    # 4. Unaligned ldl_block (8 < half=16) and narrow cols < half (rows=8, cols=8, half=16)
    ldl8 = _ldl(64, 8, 75)
    f_e2 = build_forest(3, grid=E2M1_GRID)
    u_solo = [encode_unit(w, f_e2, (3,) * 64, DEFAULT_CODE, scale_plane=ScalePlaneKind.LUT,
                          trellis_weighting="scale", scale_refit=2, completion=0, ldl=ldl8, ldl_block=8)
              for w in ws_s]
    u_batch = encode_units(ws_s, f_e2, (3,) * 64, DEFAULT_CODE, scale_plane=ScalePlaneKind.LUT,
                           trellis_weighting="scale", scale_refit=2, completion=0, ldl=[ldl8, ldl8], ldl_block=8)
    u_ref = _run_with_expanded_planes_reference(
        lambda: encode_units(ws_s, f_e2, (3,) * 64, DEFAULT_CODE, scale_plane=ScalePlaneKind.LUT,
                             trellis_weighting="scale", scale_refit=2, completion=0, ldl=[ldl8, ldl8], ldl_block=8),
        monkeypatch,
    )
    for s, b, r in zip(u_solo, u_batch, u_ref):
        _assert_same_unit(s, b)
        _assert_same_unit(b, r)

    ws_narrow = [_weights(8, 8, 81), _weights(8, 8, 82)]
    u_solo = [encode_unit(w, f_e2, (3,) * 8, DEFAULT_CODE, scale_plane=ScalePlaneKind.LUT,
                          trellis_weighting="scale", scale_refit=2, completion=0, half=16)
              for w in ws_narrow]
    u_batch = encode_units(ws_narrow, f_e2, (3,) * 8, DEFAULT_CODE, scale_plane=ScalePlaneKind.LUT,
                           trellis_weighting="scale", scale_refit=2, completion=0, half=16)
    for s, b in zip(u_solo, u_batch):
        _assert_same_unit(s, b)

    # 5. S6B, MX, WINDOW+LUT, and release (each verified against expanded need_planes=True)
    for sp in (ScalePlaneKind.S6B, ScalePlaneKind.MX):
        g_grid = E4M3_GRID if sp is ScalePlaneKind.MX else E2M1_GRID
        f_sp = build_forest(3, grid=g_grid)
        u_solo = [encode_unit(w, f_sp, (3,) * 64, DEFAULT_CODE, scale_plane=sp,
                              trellis_weighting="scale", scale_refit=2, completion=0)
                  for w in ws_s]
        u_batch = encode_units(ws_s, f_sp, (3,) * 64, DEFAULT_CODE, scale_plane=sp,
                               trellis_weighting="scale", scale_refit=2, completion=0)
        u_ref = _run_with_expanded_planes_reference(
            lambda sp=sp, f_sp=f_sp: encode_units(ws_s, f_sp, (3,) * 64, DEFAULT_CODE, scale_plane=sp,
                                                  trellis_weighting="scale", scale_refit=2, completion=0),
            monkeypatch,
        )
        for s, b, r in zip(u_solo, u_batch, u_ref):
            _assert_same_unit(s, b)
            _assert_same_unit(b, r)

    u_solo = [encode_unit(w, E4M3_GRID, step2_rates, DEFAULT_CODE, body=BodyKind.WINDOW,
                          window_bits=6, scale_plane=ScalePlaneKind.LUT,
                          trellis_weighting="scale", scale_refit=2, completion=0)
              for w in ws_s]
    u_batch = encode_units(ws_s, E4M3_GRID, step2_rates, DEFAULT_CODE, body=BodyKind.WINDOW,
                           window_bits=6, scale_plane=ScalePlaneKind.LUT,
                           trellis_weighting="scale", scale_refit=2, completion=0)
    u_ref = _run_with_expanded_planes_reference(
        lambda: encode_units(ws_s, E4M3_GRID, step2_rates, DEFAULT_CODE, body=BodyKind.WINDOW,
                             window_bits=6, scale_plane=ScalePlaneKind.LUT,
                             trellis_weighting="scale", scale_refit=2, completion=0),
        monkeypatch,
    )
    for s, b, r in zip(u_solo, u_batch, u_ref):
        _assert_same_unit(s, b)
        _assert_same_unit(b, r)

    u_solo = [encode_unit(w, f_e2, (3,) * 64, DEFAULT_CODE, scale_plane=ScalePlaneKind.LUT,
                          trellis_weighting="scale", scale_refit=2, completion=0,
                          released_positions=4, superblock=64)
              for w in ws_s]
    u_batch = encode_units(ws_s, f_e2, (3,) * 64, DEFAULT_CODE, scale_plane=ScalePlaneKind.LUT,
                           trellis_weighting="scale", scale_refit=2, completion=0,
                           released_positions=4, superblock=64)
    u_ref = _run_with_expanded_planes_reference(
        lambda: encode_units(ws_s, f_e2, (3,) * 64, DEFAULT_CODE, scale_plane=ScalePlaneKind.LUT,
                             trellis_weighting="scale", scale_refit=2, completion=0,
                             released_positions=4, superblock=64),
        monkeypatch,
    )
    for s, b, r in zip(u_solo, u_batch, u_ref):
        _assert_same_unit(s, b)
        _assert_same_unit(b, r)

    # 6. Deduplicated LDL diagonal check still refuses a bad distinct LDL
    bad_ldl = ldl64.clone()
    bad_ldl[0, 1] = 0.5
    with pytest.raises(GrammarError, match="diagonal blocks are not the identity"):
        encode_units(ws_k2, build_forest(7, grid=K2), (7,) * 64, DEFAULT_CODE,
                     span=2, completion=0, scale_plane=ScalePlaneKind.LUT,
                     scale_refit=1, ldl=[ldl64, bad_ldl], ldl_block=32)


def test_staging_a_window_batch_for_the_wire_computes_no_codes():
    """tessera#2964: ``_stage_framing_planes`` copies each unit; it does not ``replace`` it.

    ``dataclasses.replace`` reads every field, so it computed each window
    unit's int64 codes and kept them on the copy that packing reads.  Called
    directly here: the encoder stages only a CUDA batch.
    Pre-fix: ``assert [False, False] == [True, True]``.
    """
    weights = [_weights(64, 512, s, dtype=torch.float32) for s in (0, 1)]
    units = encode_units(weights, E4M3_GRID, (4,) * 512, DEFAULT_CODE, body=BodyKind.WINDOW,
                         window_bits=8, scale_plane=ScalePlaneKind.CHANNEL, scale_refit=1)
    framed = _stage_framing_planes(units)
    assert [vars(unit)["codes"] is None for unit in framed] == [True, True]
    for unit, staged in zip(units, framed):
        for plane in ("anchors", "body_bits", "codes", "window_codes", "scale_rows"):
            assert torch.equal(getattr(staged, plane), getattr(unit, plane)), plane


@cuda
def test_cuda_compact_scale_and_need_planes_bit_exact(monkeypatch):
    """CUDA parity across E2M1x2@896 (LUT+TCQ), E4M3@896 (mixed-rate WINDOW),
    and BF16@1024 (CHANNEL+WINDOW) with LDLQ and 4 refits, verifying compact
    scales and skipped intermediate planes against the expanded reference."""
    observed: list[tuple[bool, int]] = []
    orig_run_pass = enc._run_pass

    def _spy_run_pass(passes, release, _cache=None):
        for p in passes:
            observed.append((p.need_planes, p.scale_repeat))
        return orig_run_pass(passes, release, _cache=_cache)

    for grid, q256, rows, cols in (
        (K2, 896, 64, 128),
        (E4M3_GRID, 896, 32, 128),
        (BF16_GRID, 1024, 32, 128),
    ):
        ws = [_weights(rows, cols, 91, "cuda"), _weights(rows, cols, 92, "cuda")]
        ldl = _ldl(cols, 32, 93, "cuda")
        with monkeypatch.context() as m:
            m.setattr(enc, "_run_pass", _spy_run_pass)
            solo = [encode_linear(w, name=f"u{i}", grid=grid, q256=q256, ldl=ldl, ldl_block=32, scale_refit=4, verify=True)
                    for i, w in enumerate(ws)]
            batch = encode_linears(ws, names=["u0", "u1"], grid=grid, q256=q256, ldl=[ldl, ldl], ldl_block=32, scale_refit=4, verify=True)
        ref_batch = _run_with_expanded_planes_reference(
            lambda ws=ws, grid=grid, q256=q256, ldl=ldl: encode_linears(
                ws, names=["u0", "u1"], grid=grid, q256=q256, ldl=[ldl, ldl], ldl_block=32, scale_refit=4, verify=True
            ),
            monkeypatch,
        )
        for s, b, r in zip(solo, batch, ref_batch):
            assert s.blob == b.blob == r.blob
    assert any(not np_ for np_, _ in observed), "expected need_planes=False on CUDA"
    assert any(sr > 1 for _, sr in observed), "expected compact scale_repeat > 1 on CUDA"
