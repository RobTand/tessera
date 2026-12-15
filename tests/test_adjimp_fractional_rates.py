"""2D Kronecker-Fisher H[j,j] * sum_i hout_diag[i] * W[i,j]^2 importance-placed
adjacent (r, r+1) column rates (#2727, promoted in #2948).

Verifies:
  (a) Exact rate histogram equality Counter(rates) == Counter(bresenham_rate_schedule(...)),
      superblock quota compliance (doc S6), and 0 B wire plane region delta.
  (b) Calibrated non-uniform Hessian/LDL assigns r_lo+1 to the exact top-n_hi
      H[j,j] * sum_i hout_diag[i] * W[i,j]^2 columns (falling back to
      H[j,j] * ||W[:,j]||^2 when row_weight is None or constant) and strictly
      lowers true FP64 Hessian MSE vs blind Bresenham across BF16, E4M3, and E2M1x2.
  (c) Uncalibrated (ldl=None / ActivationSource(ldlq_sigma=None)) and all-zero H
      fall back deterministically to bresenham_rate_schedule (ArrangementMode.BRESENHAM).
  (d) Wire round-trip, cached_unit intake, batched encode_linears bit-exactness
      with distinct per-unit schedules, serving-lane run_pair_values / block_desc
      / chunk_desc acceptance, and encoder_fixture_id sensitivity.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
import hashlib

import pytest
import torch

from tessera import cached_unit, encoder_identity as ei
from tessera.alphabet import BF16_GRID, E2M1_GRID, E4M3_GRID, tuple_grid
from tessera.compact_prep import _repack_window_compact
from tessera.container import parse
from tessera.decode import reconstruct_unit
from tessera.encode import encode_unit
from tessera.errors import GrammarError
from tessera.export import (
    DEFAULT_CODE,
    ActivationSource,
    encode_linear,
    encode_linear_planes,
    encode_linears_planes,
    served_recipe,
    wire_recipe,
)
from tessera.export_serving import require_plannable_unit_layout
from tessera.grammar import (
    bresenham_rate_schedule,
    importance_rate_schedule,
    superblock_quota_ok,
    validate_rate_schedule,
)
from tessera.manifest import (
    ArrangementMode,
    BodyKind,
    RotationState,
    ScalePlaneKind,
    body_rate_cap,
)
from tessera.routed_fused import block_desc, perm_reason
from tessera.routed_fused_e2m1 import chunk_desc
from tessera.unit_artifact import parse_unit_artifact, parse_unit_metadata, read_unit_artifact
from tessera.window_layout import run_pair_values, window_column_runs
from tessera.wire import pack_bodies, pack_body
from tessera.wire_recipes import _recipe_kwargs

K2 = tuple_grid(E2M1_GRID, 2)
PROVENANCE = {
    "text_sha256": "0" * 64,
    "fit_tokens": 256,
    "fit_ids_sha256": "1" * 64,
}


def _spiky_weight_and_hessian(rows: int, cols: int, *, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic correlated (W, H) with strong non-uniform post-LDL D32*W^2 contrast."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randn(rows, cols, generator=g, dtype=torch.float32) * 0.05
    # Create strong non-uniform activation + weight column importance that does NOT
    # align with Bresenham's alternating pattern.
    x = torch.randn(4 * cols, cols, generator=g, dtype=torch.float32)
    mix = torch.eye(cols) + 0.15 * torch.randn(cols, cols, generator=g, dtype=torch.float32) / (cols ** 0.5)
    x = x @ mix
    col_gain = torch.ones(cols, dtype=torch.float32)
    # Place hot columns in contiguous clusters (worst case for blind alternating Bresenham).
    hot_idx = [j for j in range(cols) if (j % 32) < 8]
    col_gain[hot_idx] = 6.0
    x = x * col_gain.unsqueeze(0)
    w[:, hot_idx] *= 2.0
    h = ((x.T @ x) / x.shape[0]).contiguous()
    return w.contiguous(), h


def _hessian_mse(w: torch.Tensor, w_hat: torch.Tensor, h: torch.Tensor) -> float:
    err = w_hat.to(torch.float64) - w.to(torch.float64)
    return float(((err @ h.to(torch.float64)) * err).sum().item())


@pytest.mark.parametrize(
    "root,cols,cap",
    [
        (Fraction(5, 2), 64, 8),
        (Fraction(13, 4), 128, 8),
        (Fraction(7, 2), 256, 8),
        (Fraction(13, 4), 384, 8),
        (Fraction(5, 2), 512, 8),
        (Fraction(17, 4), 768, 8),
        (Fraction(9, 2), 512, 8),
        (Fraction(13, 2), 512, 8),
        (Fraction(3, 1), 256, 8),
    ],
)
def test_importance_rate_schedule_preserves_counts_superblock_quota_and_tie_breaking(root, cols, cap):
    g = torch.Generator(device="cpu").manual_seed(cols * 31 + root.numerator)
    scores = torch.rand(cols, generator=g, dtype=torch.float64).tolist()
    canonical = bresenham_rate_schedule(root, cols, cap=cap)
    placed = importance_rate_schedule(root, scores, cap=cap)

    assert len(placed) == cols
    assert Counter(placed) == Counter(canonical)
    validate_rate_schedule(placed, root, cap=cap)
    assert superblock_quota_ok(placed, 256, root)

    if root.denominator == 1:
        assert placed == canonical
    else:
        r_lo = root.numerator // root.denominator
        r_hi = r_lo + 1
        for start in range(0, cols, 256):
            stop = min(start + 256, cols)
            k_hi = int((root - r_lo) * (stop - start))
            expected_hi = set(
                sorted(range(start, stop), key=lambda c: (-scores[c], c))[:k_hi]
            )
            actual_hi = {c for c in range(start, stop) if placed[c] == r_hi}
            assert actual_hi == expected_hi
            assert all(placed[c] == r_lo for c in range(start, stop) if c not in actual_hi)

    # Exact deterministic ascending column-index tie-breaking when all scores tie.
    tied = importance_rate_schedule(root, [1.0] * cols, cap=cap)
    assert Counter(tied) == Counter(canonical)
    if root.denominator != 1:
        r_lo = root.numerator // root.denominator
        r_hi = r_lo + 1
        for start in range(0, cols, 256):
            stop = min(start + 256, cols)
            k_hi = int((root - r_lo) * (stop - start))
            assert tied[start:stop] == (r_hi,) * k_hi + (r_lo,) * (stop - start - k_hi)


def test_importance_rate_schedule_rejects_nonfinite_scores():
    with pytest.raises(GrammarError, match="finite"):
        importance_rate_schedule(Fraction(5, 2), [float("nan")] + [1.0] * 15, cap=8)
    with pytest.raises(GrammarError, match="finite"):
        importance_rate_schedule(Fraction(5, 2), [float("inf")] + [1.0] * 15, cap=8)


def test_default_ldl_preserves_calibration_on_one_16_column_group():
    w = torch.ones(8, 16)
    h = torch.diag(torch.arange(1, 17).float())
    source = ActivationSource({"u": h}, PROVENANCE, refit_objective="plain")
    kw = source.for_unit("u.weight", 16, scale_plane=ScalePlaneKind.CHANNEL)
    assert source.block_for(h) == kw["ldl_block"] == 16
    assert torch.equal(kw["hessian_diag"], h.diagonal())
    args = dict(grid=E4M3_GRID, q256=640, name="u.weight", scale_refit=0, **kw)
    wire, unit, forests = encode_linear_planes(w, **args)
    assert encode_linear(w, **args).blob == wire.blob
    parsed = parse_unit_artifact(wire.blob)
    assert parsed.manifest.rates == (2,) * 8 + (3,) * 8
    identity = cached_unit.encoding_input_identity(w, "u.weight", E4M3_GRID, 640, activation=source)
    record = cached_unit.make_unit_record(wire.blob, identity, filename="u.wire")
    assert cached_unit.verify_cached_unit(wire.blob, record, identity).manifest.rates == unit.rates
    assert torch.equal(reconstruct_unit(parsed.unit, parsed.forests, parsed.code),
                       reconstruct_unit(unit, forests, DEFAULT_CODE))

    for n in (8, 24, 48):
        with pytest.raises(GrammarError, match="multiple of the LDL block 32"):
            ActivationSource({"u": torch.eye(n)}, PROVENANCE).for_unit("u", n)
    for value, reason in ((3.0, "Cholesky"), (float("inf"), "finite")):
        bad = torch.eye(16)
        bad[0, 1] = bad[1, 0] = value
        with pytest.raises(GrammarError, match=reason):
            ActivationSource({"u": bad}, PROVENANCE).for_unit("u", 16)


@pytest.mark.parametrize(
    "label,grid,q256,use_served",
    [
        ("bf16-2.50", BF16_GRID, 640, False),
        ("e4m3-3.25", E4M3_GRID, 832, False),
        ("e2m1x2-2.25-subcap", K2, 576, False),
        ("e2m1x2-3.25-served", K2, 832, True),
    ],
)
def test_calibrated_fractional_assigns_top_hdiag_columns_and_lowers_hessian_mse(
    label, grid, q256, use_served
):
    rows, cols, block = 8, 64, 32
    w, h = _spiky_weight_and_hessian(rows, cols, seed=42)
    recipe = served_recipe(grid, q256) if use_served else wire_recipe(grid, q256)
    source = ActivationSource({"u": h}, PROVENANCE, ldlq_block=block)
    kw = source.for_unit("u.weight", cols, scale_plane=recipe.scale_plane)

    # Encode via calibrated production path (should pick adjImp automatically).
    exported, unit, forests = encode_linear_planes(
        w,
        grid=grid,
        q256=q256,
        name="u.weight",
        scale_refit=1,
        **_recipe_kwargs(recipe),
        **kw,
    )
    art = parse(exported.blob)
    manifest = art.manifest
    root = Fraction(q256 * grid.arity, 256)
    cap = body_rate_cap(recipe.body, grid)
    canonical = bresenham_rate_schedule(root, cols, cap=cap)

    # (a) Exact rate histogram equality & superblock quota compliance.
    assert Counter(manifest.rates) == Counter(canonical)
    assert superblock_quota_ok(manifest.rates, 256, root)
    assert manifest.rates != canonical
    assert manifest.arrangement is ArrangementMode.STORED

    # (b) Exact diagonal-H H[j,j]*||W[:,j]||^2 top-n_hi column placement.
    expected_scores = (h.diagonal().to(torch.float64) * w.pow(2).sum(dim=0, dtype=torch.float64)).tolist()
    expected_rates = importance_rate_schedule(root, expected_scores, cap=cap)
    assert manifest.rates == expected_rates
    assert unit.rates == expected_rates

    # Wire round-trip parity.
    w_hat_adj = read_unit_artifact(exported.blob)
    assert torch.equal(w_hat_adj, reconstruct_unit(unit, forests, DEFAULT_CODE))

    # Compare against blind Bresenham with identical LDL + refit settings.
    unit_bres = encode_unit(
        w,
        forests,
        canonical,
        DEFAULT_CODE,
        scale_refit=1,
        trellis_weighting="scale",
        body=recipe.body,
        span=recipe.span,
        scale_plane=recipe.scale_plane,
        window_bits=recipe.window_bits,
        window_seed=recipe.window_seed,
        window_sigma=recipe.window_sigma,
        channel_sigma=recipe.channel_sigma,
        ldl=kw["ldl"],
        ldl_block=kw["ldl_block"],
        refit_metric=kw.get("refit_metric"),
    )
    w_hat_bres = reconstruct_unit(unit_bres, forests, DEFAULT_CODE)
    mse_adj = _hessian_mse(w, w_hat_adj, h)
    mse_bres = _hessian_mse(w, w_hat_bres, h)
    # Also verify cached_unit identity uses default scale_refit/recipe cleanly:
    # print receipt for BuildBuddy log inspection when run with -s.
    assert mse_adj < mse_bres * 0.85, (
        f"{label}: expected adjImp H-MSE ({mse_adj:.6e}) strictly lower than "
        f"blind Bresenham ({mse_bres:.6e})"
    )

    # Zero wire plane-region byte delta vs uncalibrated Bresenham.
    exported_uncal, _, _ = encode_linear_planes(
        w,
        grid=grid,
        q256=q256,
        name="u.weight",
        scale_refit=0,
        **_recipe_kwargs(recipe),
    )
    assert exported.exact_bytes == exported_uncal.exact_bytes

    # (d) Serving-lane run_pair_values, _repack_window_compact, perm_reason, block_desc/chunk_desc.
    runs, _ = window_column_runs(manifest.rates)
    pair, reason = run_pair_values(runs, cols)
    assert reason is None and pair is not None
    expected_hist = [(r, canonical.count(r)) for r in sorted(set(canonical))]
    assert [(r, n) for r, _, n, _ in runs] == expected_hist
    rep = _repack_window_compact(parse_unit_metadata(exported.blob), (0, rows), (0, cols), "cpu")
    assert perm_reason(rep.perm, int(pair[2]), cols) is None
    if grid.arity == 2:
        desc = chunk_desc(rep.perm.reshape(1, -1), int(pair[2]), cols)
        assert desc.shape == (1, cols // 64, 4)
    else:
        bdesc = block_desc(rep.perm.reshape(1, -1), int(pair[2]), cols)
        assert bdesc.shape == (1, cols // 32, 12)

    # Cached-unit intake accepts calibrated adjImp wire (for served recipes) and refuses uncalibrated.
    if use_served or grid in (BF16_GRID, E4M3_GRID):
        identity = cached_unit.encoding_input_identity(w, "u.weight", grid, q256, activation=source)
        record = cached_unit.make_unit_record(exported.blob, identity, filename="u.wire")
        accepted = cached_unit.verify_cached_unit(exported.blob, record, identity)
        assert accepted.manifest.rates == expected_rates

        uncal_identity = cached_unit.encoding_input_identity(w, "u.weight", grid, q256, activation=None)
        with pytest.raises(ValueError, match="rate schedule differs"):
            cached_unit.make_unit_record(exported.blob, uncal_identity, filename="u.wire")


def test_multi_superblock_preserves_superblock_quota_and_tp_plannability():
    rows, cols, q256 = 8, 512, 640
    g = torch.Generator(device="cpu").manual_seed(99)
    w = torch.randn(rows, cols, generator=g, dtype=torch.float32)
    # Normalize column energy so D32*W^2 contrast follows diag directly.
    w = (w / w.norm(dim=0, keepdim=True)) * 0.05
    # Put all extreme outliers inside superblock 0 [0:256] so unconstrained global top-k
    # would violate superblock_quota_ok.
    diag = torch.ones(cols, dtype=torch.float32)
    diag[:256] = 100.0
    diag[:64] = 500.0
    diag[256:320] = 20.0
    h = torch.diag(diag)

    source = ActivationSource({"u": h}, PROVENANCE, ldlq_block=32)
    kw = source.for_unit("u.weight", cols, scale_plane=ScalePlaneKind.CHANNEL)
    exported = encode_linear(
        w,
        grid=E4M3_GRID,
        q256=q256,
        name="u.weight",
        window_bits=8,
        scale_refit=1,
        **kw,
    )
    manifest = parse(exported.blob).manifest
    root = Fraction(q256, 256)
    canonical = bresenham_rate_schedule(root, cols, cap=8)
    assert Counter(manifest.rates) == Counter(canonical)
    assert superblock_quota_ok(manifest.rates, 256, root)
    assert sum(1 for r in manifest.rates[:256] if r == 3) == 128
    assert sum(1 for r in manifest.rates[256:] if r == 3) == 128
    assert all(r == 3 for r in manifest.rates[:64])
    assert all(r == 3 for r in manifest.rates[256:320])

    # Must satisfy TP=1 and TP=2 routed layout planning.
    layout = {
        "group": "w2",
        "projection": "down_proj",
        "rows": rows,
        "cols": cols,
        "rates": manifest.rates,
        "window_bits": int(manifest.window_bits),
    }
    require_plannable_unit_layout(layout, q256, "u.weight", manifest=manifest)


@pytest.mark.parametrize(
    "grid,q256",
    [(BF16_GRID, 640), (E4M3_GRID, 832), (K2, 576)],
)
def test_uncalibrated_and_ldlq_off_fall_back_deterministically_to_bresenham(grid, q256):
    rows, cols = 16, 64
    w, h = _spiky_weight_and_hessian(rows, cols, seed=7)
    recipe = served_recipe(grid, q256)
    root = Fraction(q256 * grid.arity, 256)
    cap = body_rate_cap(recipe.body, grid)
    canonical = bresenham_rate_schedule(root, cols, cap=cap)

    exported = encode_linear(
        w,
        grid=grid,
        q256=q256,
        name="u.weight",
        body=BodyKind.WINDOW,
        span=1,
        scale_plane=recipe.scale_plane,
        window_bits=8,
        scale_refit=0,
    )
    manifest = parse(exported.blob).manifest
    assert manifest.rates == canonical
    assert manifest.arrangement is ArrangementMode.BRESENHAM

    # ActivationSource with ldlq_sigma=None (ldl=None) also falls back deterministically.
    source_no_ldl = ActivationSource({"u": h}, PROVENANCE, ldlq_sigma=None)
    kw = source_no_ldl.for_unit("u.weight", cols, scale_plane=recipe.scale_plane)
    assert "ldl" not in kw
    exported_no_ldl = encode_linear(
        w,
        grid=grid,
        q256=q256,
        name="u.weight",
        body=BodyKind.WINDOW,
        span=1,
        scale_plane=recipe.scale_plane,
        window_bits=8,
        scale_refit=1,
        **kw,
    )
    manifest_no_ldl = parse(exported_no_ldl.blob).manifest
    assert manifest_no_ldl.rates == canonical
    assert manifest_no_ldl.arrangement is ArrangementMode.BRESENHAM


@pytest.mark.parametrize(
    "grid,q256,body,plane,span,completion",
    [
        (E4M3_GRID, 640, BodyKind.WINDOW, ScalePlaneKind.CHANNEL, 1, 0),
        (BF16_GRID, 832, BodyKind.WINDOW, ScalePlaneKind.CHANNEL, 1, 0),
        (K2, 576, BodyKind.WINDOW, ScalePlaneKind.LUT, 1, 0),
        (E2M1_GRID, 384, BodyKind.TCQ, ScalePlaneKind.LUT, 2, 0),
        (E2M1_GRID, 384, BodyKind.TCQ, ScalePlaneKind.LUT, 2, 1),
    ],
)
def test_batched_encode_linears_matches_single_unit_bit_exact_with_distinct_schedules(
    grid, q256, body, plane, span, completion
):
    rows, cols, block = 16, 32, 16
    weights, hessians = [], {}
    for i in range(3):
        w_i, h_i = _spiky_weight_and_hessian(rows, cols, seed=100 + i)
        # Rotate column indices per unit so each unit has a genuinely distinct rate schedule.
        shift = (i * 7) % cols
        w_i = torch.roll(w_i, shifts=shift, dims=1).contiguous()
        h_i = torch.roll(torch.roll(h_i, shifts=shift, dims=0), shifts=shift, dims=1).contiguous()
        weights.append(w_i)
        hessians[f"u{i}"] = h_i

    source = ActivationSource(hessians, PROVENANCE, ldlq_block=block)
    per_unit = [source.for_unit(f"u{i}.weight", cols, scale_plane=plane) for i in range(3)]
    common = dict(
        grid=grid,
        q256=q256,
        body=body,
        span=span,
        scale_plane=plane,
        window_bits=8 if body is BodyKind.WINDOW else 0,
        completion=completion,
        scale_refit=2,
        verify=True,
    )
    alone = [
        encode_linear_planes(w, name=f"u{i}.weight", **common, **kw)
        for i, (w, kw) in enumerate(zip(weights, per_unit))
    ]
    batched = encode_linears_planes(
        weights,
        names=[f"u{i}.weight" for i in range(3)],
        per_unit=per_unit,
        **common,
    )

    assert len({u.rates for _, u, _ in batched}) == 3, "units must have distinct schedules"
    for (exp_a, unit_a, _), (exp_b, unit_b, _) in zip(alone, batched):
        assert exp_b.blob == exp_a.blob
        assert unit_b.rates == unit_a.rates
        assert torch.equal(unit_b.codes, unit_a.codes)
        assert unit_b.sse == unit_a.sse

    # Rate allocation uses the original diagonal. The refit uses the damped matrix.
    if plane is ScalePlaneKind.CHANNEL:
        direct = encode_linear_planes(
            weights[0],
            name="u0.weight",
            ldl=per_unit[0]["ldl"],
            ldl_block=per_unit[0]["ldl_block"],
            hessian_diag=hessians["u0"].diagonal(),
            refit_metric=per_unit[0]["refit_metric"],
            **common,
        )
        assert direct[0].blob == alone[0][0].blob
        assert direct[1].rates == alone[0][1].rates


def test_encoder_identity_moves_when_fractional_importance_reverts_to_bresenham(monkeypatch):
    import tessera.linear_encoding as le

    witness = next(c for c in ei.fixtures() if c.label == "e4m3-640/channel+activation-fractional")
    assert witness.activation and witness.scale_refit == 0
    seen_scale_refit: list = []
    orig_encode = le.encode_linear_planes

    def record_scale_refit(*args, **kwargs):
        seen_scale_refit.append(kwargs.get("scale_refit"))
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr(le, "encode_linear_planes", record_scale_refit)
    with ei._fixture_build():
        current_contribution = ei._identity_contribution(witness)
    assert seen_scale_refit == [0], "scale_refit=0 must be forwarded even when activation=True"
    assert current_contribution != b"", "post-#2727 witness must diverge from pre-#2727 baseline"

    def blind_bresenham(root, scores, cap=None, *, superblock_columns=256):
        return bresenham_rate_schedule(root, len(scores), cap=cap)

    monkeypatch.setattr(le, "importance_rate_schedule", blind_bresenham)
    with ei._fixture_build():
        reverted_contribution = ei._identity_contribution(witness)
    assert reverted_contribution == b"", "reverting to blind Bresenham must match the pre-#2727 baseline"


def test_working_basis_rotation_and_diagonals_score_in_transported_basis():
    from tessera.diagonals import apply_rotation, fit_diagonals, rotation_block_for, transport_metric

    rows, cols, block, q256 = 16, 64, 32, 384
    w, h = _spiky_weight_and_hessian(rows, cols, seed=31)
    source = ActivationSource({"u": h}, PROVENANCE, ldlq_block=block)
    kw = source.for_unit(
        "u.weight",
        cols,
        scale_plane=ScalePlaneKind.LUT,
        rotation=RotationState.R_IN_ONLY,
        with_diagonals=True,
        weight=w,
    )
    exported, unit, _ = encode_linear_planes(
        w,
        grid=E2M1_GRID,
        q256=q256,
        name="u.weight",
        rotation=RotationState.R_IN_ONLY,
        with_diagonals=True,
        scale_refit=2,
        **kw,
    )
    rot, _ = apply_rotation(w, RotationState.R_IN_ONLY)
    fitted = fit_diagonals(rot)
    h_work = transport_metric(h, RotationState.R_IN_ONLY, rotation_block_for(RotationState.R_IN_ONLY, cols), fitted)
    d_work = h_work.diagonal()
    w_eff = rot.to(torch.float64) / fitted.su.to(torch.float64).unsqueeze(0)
    expected_scores = (d_work.to(torch.float64) * w_eff.square().sum(dim=0)).tolist()
    root = Fraction(q256, 256)
    expected_rates = importance_rate_schedule(root, expected_scores, cap=3)
    assert unit.rates == expected_rates
    assert parse(exported.blob).manifest.rates == expected_rates


def test_hessian_diag_validation_fails_closed():
    w = torch.randn(16, 32, generator=torch.Generator().manual_seed(3))
    eye = torch.eye(32)
    with pytest.raises(GrammarError, match="hessian_diag must be a 1-D tensor"):
        encode_linear(w, grid=E4M3_GRID, q256=1024, ldl=eye, ldl_block=32, hessian_diag=torch.ones(16), scale_refit=0)
    with pytest.raises(GrammarError, match="hessian_diag must be a 1-D tensor"):
        encode_linear(w, grid=E4M3_GRID, q256=640, ldl=eye, ldl_block=32, hessian_diag=torch.ones(2, 32), scale_refit=0)
    with pytest.raises(GrammarError, match="finite non-negative"):
        encode_linear(w, grid=E4M3_GRID, q256=640, ldl=eye, ldl_block=32,
                      hessian_diag=torch.tensor([float("nan")] + [1.0] * 31), scale_refit=0)
    with pytest.raises(GrammarError, match="finite non-negative"):
        encode_linear(w, grid=E4M3_GRID, q256=640, ldl=eye, ldl_block=32,
                      hessian_diag=torch.tensor([-1.0] + [1.0] * 31), scale_refit=0)


@pytest.mark.parametrize("rows,span", [(16, 1), (7, 1), (10, 2)])
def test_pack_bodies_per_unit_schedules_match_pack_body(rows, span):
    g = torch.Generator(device="cpu").manual_seed(rows * 17 + span)
    r0 = (2, 3, 2, 3, 2, 2, 3, 3)
    r1 = (3, 3, 3, 3, 2, 2, 2, 2)
    r2 = (2, 2, 2, 2, 3, 3, 3, 3)
    bodies = [
        torch.stack([torch.randint(0, 1 << r, (rows,), generator=g, dtype=torch.uint8) for r in rs], dim=1)
        for rs in (r0, r1, r2)
    ]
    batched = pack_bodies(bodies, [r0, r1, r2], span=span)
    separate = [pack_body(b, rs, span=span) for b, rs in zip(bodies, (r0, r1, r2))]
    assert batched == separate


def test_require_plannable_unit_layout_refuses_non_adjacent_rates():
    """#2939: non-adjacent STORED rates (2, 4) with the exact same (sum=640, distinct=2)
    as q256=640 canonical (2, 3) must be refused by the native run-pair rule before write."""
    non_adjacent = {
        "group": "w13", "projection": "gate_proj", "rows": 32, "cols": 256,
        "rates": (2,) * 192 + (4,) * 64, "window_bits": 14,
    }
    assert (sum(non_adjacent["rates"]), len(set(non_adjacent["rates"]))) == (640, 2)
    with pytest.raises(SystemExit, match="not adjacent"):
        require_plannable_unit_layout(non_adjacent, 640, "nonadj.weight")


def test_require_plannable_unit_layout_honors_fit_tp_size_and_arity():
    """#2939: post-wire routed layout check enforces the requested fit_tp_size
    (not hardcoded TP1/TP2), supports E2M1 arity=2, and refuses bad inputs by name."""
    # 1. 256-col STORED down unit: valid at TP1 (refused at TP2 by 256-col granularity).
    rows, cols, q256 = 32, 256, 640
    g = torch.Generator().manual_seed(2939)
    w = torch.randn(rows, cols, generator=g) * 0.05
    d_diag = torch.cat([torch.full((64,), 10.0), torch.full((192,), 0.1)])
    exported_256 = encode_linear(
        w, grid=E4M3_GRID, q256=q256, name="u256.weight",
        window_bits=8, scale_refit=0, ldl=torch.eye(cols), ldl_block=cols, hessian_diag=d_diag,
    )
    m256 = parse(exported_256.blob).manifest
    layout_256 = {
        "group": "w2", "projection": "down_proj", "rows": rows, "cols": cols,
        "rates": m256.rates, "window_bits": int(m256.window_bits),
    }
    require_plannable_unit_layout(layout_256, q256, "u256.weight", manifest=m256, fit_tp_size=1)
    with pytest.raises(SystemExit, match="TP2 column cut is refused"):
        require_plannable_unit_layout(layout_256, q256, "u256.weight", manifest=m256, fit_tp_size=2)

    # 2. 512-col STORED down unit: valid at TP1/TP2, refused at TP4 (512 // 4 = 128 < 256).
    cols512 = 512
    w512 = torch.randn(rows, cols512, generator=g) * 0.05
    d512 = torch.cat([torch.full((64,), 10.0), torch.full((192,), 0.1)] * 2)
    exported_512 = encode_linear(
        w512, grid=E4M3_GRID, q256=q256, name="u512.weight",
        window_bits=8, scale_refit=0, ldl=torch.eye(cols512), ldl_block=256, hessian_diag=d512,
    )
    m512 = parse(exported_512.blob).manifest
    layout_512 = {
        "group": "w2", "projection": "down_proj", "rows": rows, "cols": cols512,
        "rates": m512.rates, "window_bits": int(m512.window_bits),
    }
    require_plannable_unit_layout(layout_512, q256, "u512.weight", manifest=m512, fit_tp_size=2)
    with pytest.raises(SystemExit, match="TP4 column cut is refused"):
        require_plannable_unit_layout(layout_512, q256, "u512.weight", manifest=m512, fit_tp_size=4)

    # 3. E2M1 arity=2 per-code root (q256=320 -> root=2.5 -> rates in {2, 3}).
    e2m1_layout = {
        "group": "w2", "projection": "down_proj", "rows": 16, "cols": 256,
        "rates": (3,) * 128 + (2,) * 128, "window_bits": 14,
    }
    require_plannable_unit_layout(e2m1_layout, 320, "e2m1.weight", fit_tp_size=1, arity=2)

    # 4. Bad fit_tp_size / arity fail closed by name.
    with pytest.raises(SystemExit, match="fit_tp_size"):
        require_plannable_unit_layout(layout_256, q256, "u256.weight", fit_tp_size=True)
    with pytest.raises(SystemExit, match="fit_tp_size"):
        require_plannable_unit_layout(layout_256, q256, "u256.weight", fit_tp_size=0)
    with pytest.raises(SystemExit, match="arity"):
        require_plannable_unit_layout(layout_256, q256, "u256.weight", fit_tp_size=1, arity=False)


def test_export_serving_refuses_unshardable_uniform_bresenham_tp2(tmp_path, monkeypatch):
    """P1 #2: uniform Bresenham E4M3 R897 (256-col granularity) must be refused
    at export for --fit-tp-size 2 rather than writing an unloadable TP2 checkpoint."""
    import json
    import sys
    from functools import partial
    from safetensors.torch import save_file
    from tessera import export_serving as export

    stack = "model.layers.0.mlp.experts"
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 1, "hidden_size": 256, "moe_intermediate_size": 256, "num_experts": 1,
    }))
    gen = torch.Generator().manual_seed(29392)
    save_file(
        {f"{stack}.0.{p}.weight": (torch.randn(256, 256, generator=gen) * 0.02).bfloat16()
         for p in ("gate_proj", "up_proj", "down_proj")},
        str(src / "model.safetensors"),
    )
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({stack: {"grid": "E4M3", "q256": 897, "source_layout": "unpacked_per_expert"}}))
    monkeypatch.setattr(export, "encode_linear_planes",
                        partial(export.encode_linear_planes, scale_refit=0))
    out1 = tmp_path / "out_tp1"
    monkeypatch.setattr(sys, "argv", [
        "export_serving", str(src), str(out1),
        "--plan-json", str(plan), "--device", "cpu",
        "--fit-tp-size", "1", "--allow-unserveable", "--allow-unrouted", "--no-verify",
    ])
    export.main()
    out2 = tmp_path / "out_tp2"
    monkeypatch.setattr(sys, "argv", [
        "export_serving", str(src), str(out2),
        "--plan-json", str(plan), "--device", "cpu",
        "--fit-tp-size", "2", "--allow-unserveable", "--allow-unrouted", "--no-verify",
    ])
    with pytest.raises(SystemExit, match="TP2 column cut is refused"):
        export.main()


def test_kronecker_fisher_column_score_uses_hdiag_and_hout_diag():
    """#2948: fractional column ranking uses H[j,j] * sum_i hout_diag[i] * W[i,j]^2,
    falls back cleanly to H[j,j] * ||W[:,j]||^2 when row_weight is None or constant,
    is invariant to positive scalar rescaling of hout_diag, and matches single-unit
    encode_linear bit-exact in batched encode_linears_planes."""
    rows, cols, block, q256 = 16, 64, 32, 640
    # Construct correlated rank-deficient H where cols 32..63 have larger H[j,j]
    # than cols 0..31, while post-LDL Schur pivots collapse on cols 32..63.
    g = torch.Generator(device="cpu").manual_seed(2948)
    basis = torch.randn(32, 32, generator=g, dtype=torch.float32)
    x_first = basis
    x_second = 1.5 * basis + 0.01 * torch.randn(32, 32, generator=g, dtype=torch.float32)
    x = torch.cat([x_first, x_second], dim=1)
    h = ((x.T @ x) / x.shape[0]).contiguous()
    h_diag = h.diagonal().to(torch.float64)
    assert float(h_diag[32:].mean()) > 1.8 * float(h_diag[:32].mean())

    # Put energy on rows 0..7 in cols 0..31 and on rows 8..15 in cols 32..63 so
    # weighting rows 0..7 flips which columns win the upper rate.
    w = torch.zeros(rows, cols, dtype=torch.float32)
    w[:8, :32] = 0.08 + 0.01 * torch.randn(8, 32, generator=g)
    w[8:, 32:] = 0.08 + 0.01 * torch.randn(8, 32, generator=g)
    hout = torch.cat([torch.full((8,), 100.0), torch.full((8,), 1.0)])

    root = Fraction(q256, 256)
    cap = body_rate_cap(BodyKind.WINDOW, E4M3_GRID)

    # 1. row_weight=None -> H[j,j] * ||W[:,j]||^2 (cols 32..63 dominate via larger H[j,j]).
    src_unw = ActivationSource({"u": h}, PROVENANCE, ldlq_block=block)
    kw_unw = src_unw.for_unit("u.weight", cols, scale_plane=ScalePlaneKind.CHANNEL)
    assert "hessian_diag" in kw_unw and "ldl_diag" not in kw_unw
    exp_unw = encode_linear(
        w, grid=E4M3_GRID, q256=q256, name="u.weight", window_bits=8, scale_refit=0,
        ldl=kw_unw["ldl"], ldl_block=kw_unw["ldl_block"], hessian_diag=kw_unw["hessian_diag"],
    )
    want_unw = importance_rate_schedule(
        root, (h_diag * w.square().sum(dim=0, dtype=torch.float64)).tolist(), cap=cap,
    )
    assert parse(exp_unw.blob).manifest.rates == want_unw
    assert sum(1 for r in want_unw[32:] if r == 3) > sum(1 for r in want_unw[:32] if r == 3)

    # 2. Constant row_weight is bit-exact identical to row_weight=None.
    src_const = ActivationSource(
        {"u": h}, PROVENANCE, ldlq_block=block, hout_diags={"u": torch.full((rows,), 3.5)},
    )
    kw_const = src_const.for_unit("u.weight", cols, scale_plane=ScalePlaneKind.CHANNEL)
    exp_const = encode_linear(
        w, grid=E4M3_GRID, q256=q256, name="u.weight", window_bits=8, scale_refit=0,
        ldl=kw_const["ldl"], ldl_block=kw_const["ldl_block"],
        hessian_diag=kw_const["hessian_diag"], row_weight=kw_const.get("row_weight"),
    )
    assert exp_const.blob == exp_unw.blob

    # 3. Non-uniform hout_diag -> H[j,j] * sum_i hout_diag[i] * W[i,j]^2 flips top columns to 0..31.
    src_hout = ActivationSource({"u": h}, PROVENANCE, ldlq_block=block, hout_diags={"u": hout})
    kw_hout = src_hout.for_unit("u.weight", cols, scale_plane=ScalePlaneKind.CHANNEL)
    exp_hout = encode_linear(
        w, grid=E4M3_GRID, q256=q256, name="u.weight", window_bits=8, scale_refit=0,
        ldl=kw_hout["ldl"], ldl_block=kw_hout["ldl_block"],
        hessian_diag=kw_hout["hessian_diag"], row_weight=kw_hout["row_weight"],
    )
    rw_norm = hout.to(torch.float64) / hout.to(torch.float64).max()
    want_hout = importance_rate_schedule(
        root, (h_diag * (w.to(torch.float64).square() * rw_norm.unsqueeze(1)).sum(dim=0)).tolist(), cap=cap,
    )
    assert parse(exp_hout.blob).manifest.rates == want_hout
    assert want_hout != want_unw
    assert sum(1 for r in want_hout[:32] if r == 3) > sum(1 for r in want_hout[32:] if r == 3)

    # 4. Positive scalar rescaling (1e-20, 1e+20) preserves exact blobs without underflow/overflow.
    for scale in (1e-20, 1e20):
        src_s = ActivationSource(
            {"u": h}, PROVENANCE, ldlq_block=block,
            hout_diags={"u": hout.to(torch.float64) * scale},
        )
        kw_s = src_s.for_unit("u.weight", cols, scale_plane=ScalePlaneKind.CHANNEL)
        exp_s = encode_linear(
            w, grid=E4M3_GRID, q256=q256, name="u.weight", window_bits=8, scale_refit=0,
            ldl=kw_s["ldl"], ldl_block=kw_s["ldl_block"],
            hessian_diag=kw_s["hessian_diag"], row_weight=kw_s["row_weight"],
        )
        assert exp_s.blob == exp_hout.blob

    # 5. Batched encode_linears_planes with distinct per-unit hout_diags matches single-unit bit-exact.
    hout_flip = hout.flip(0)
    src_batch = ActivationSource(
        {"u0": h, "u1": h}, PROVENANCE, ldlq_block=block,
        hout_diags={"u0": hout, "u1": hout_flip},
    )
    per_unit = [src_batch.for_unit(f"u{i}.weight", cols, scale_plane=ScalePlaneKind.CHANNEL) for i in range(2)]
    alone = [
        encode_linear_planes(w, grid=E4M3_GRID, q256=q256, name=f"u{i}.weight",
                             window_bits=8, scale_refit=1, **per_unit[i])
        for i in range(2)
    ]
    batched = encode_linears_planes(
        [w, w], names=["u0.weight", "u1.weight"], grid=E4M3_GRID, q256=q256,
        window_bits=8, scale_refit=1, per_unit=per_unit,
    )
    assert alone[0][1].rates != alone[1][1].rates
    for (ea, ua, _), (eb, ub, _) in zip(alone, batched):
        assert eb.blob == ea.blob and ub.rates == ua.rates


def test_zero_hessian_falls_back_to_bresenham_instead_of_front_loading():
    """#2948: an all-zero Hessian (dead expert) has zero column-importance signal and
    falls back cleanly to canonical Bresenham rather than front-loading upper rates."""
    rows, cols, q256 = 16, 64, 640
    g = torch.Generator(device="cpu").manual_seed(29481)
    w = torch.randn(rows, cols, generator=g, dtype=torch.float32) * 0.05
    h_zero = torch.zeros(cols, cols, dtype=torch.float32)
    canonical = bresenham_rate_schedule(Fraction(q256, 256), cols, cap=8)

    src = ActivationSource({"u": h_zero}, PROVENANCE, ldlq_block=32)
    kw = src.for_unit("u.weight", cols, scale_plane=ScalePlaneKind.CHANNEL)
    exp_src = encode_linear(w, grid=E4M3_GRID, q256=q256, name="u.weight", window_bits=8, scale_refit=1, **kw)
    m_src = parse(exp_src.blob).manifest
    assert m_src.rates == canonical and m_src.arrangement is ArrangementMode.BRESENHAM

    exp_direct = encode_linear(
        w, grid=E4M3_GRID, q256=q256, name="u.weight", window_bits=8, scale_refit=0,
        ldl=kw["ldl"], ldl_block=kw["ldl_block"], hessian_diag=torch.zeros(cols),
    )
    m_dir = parse(exp_direct.blob).manifest
    assert m_dir.rates == canonical and m_dir.arrangement is ArrangementMode.BRESENHAM


def test_hessian_diag_validation_refuses_negative_even_on_zero_column_and_bad_types():
    """#2948: invalid hessian_diag fails closed even when the offending column has W[:, j] == 0."""
    w = torch.randn(16, 32, generator=torch.Generator().manual_seed(29482))
    w[:, 0] = 0.0
    eye = torch.eye(32)
    with pytest.raises(GrammarError, match="hessian_diag must be a 1-D tensor"):
        encode_linear(w, grid=E4M3_GRID, q256=1024, ldl=eye, ldl_block=32,
                      hessian_diag=torch.ones(16), scale_refit=0)
    with pytest.raises(GrammarError, match="real floating-point"):
        encode_linear(w, grid=E4M3_GRID, q256=640, ldl=eye, ldl_block=32,
                      hessian_diag=torch.ones(32, dtype=torch.int64), scale_refit=0)
    with pytest.raises(GrammarError, match="lazily negated"):
        encode_linear(w, grid=E4M3_GRID, q256=640, ldl=eye, ldl_block=32,
                      hessian_diag=torch._neg_view(torch.ones(32)), scale_refit=0)
    with pytest.raises(GrammarError, match="finite non-negative"):
        encode_linear(w, grid=E4M3_GRID, q256=640, ldl=eye, ldl_block=32,
                      hessian_diag=torch.tensor([-1.0] + [1.0] * 31), scale_refit=0)
    with pytest.raises(GrammarError, match="finite non-negative"):
        encode_linear(w, grid=E4M3_GRID, q256=640, ldl=eye, ldl_block=32,
                      hessian_diag=torch.tensor([float("nan")] + [1.0] * 31), scale_refit=0)


def test_encoder_identity_moves_from_post_ldl_to_hdiag():
    """#2948: the e4m3-640/channel+activation-fractional witness diverges from both
    pre-#2727 blind Bresenham and #2727 post-LDL scoring, moving encoder_fixture_id()."""
    witness = next(c for c in ei.fixtures() if c.label == "e4m3-640/channel+activation-fractional")
    with ei._fixture_build():
        blob = ei._fixture_blob(witness)
        contrib = ei._identity_contribution(witness)
    assert contrib != b""
    w = ei._fixture_weight()
    h = ei._fixture_hessian()
    root = Fraction(witness.q256, 256)
    want_hdiag = importance_rate_schedule(
        root, (h.diagonal().to(torch.float64) * w.square().sum(dim=0, dtype=torch.float64)).tolist(),
        cap=8,
    )
    assert parse(blob).manifest.rates == want_hdiag


def test_r1_fp64_squaring_extreme_magnitudes_and_stacked_row_weight():
    """R1 P0-1 & P0-2: widen weights to float64 before squaring (preserving FP64 tie breaks
    and avoiding 1e-24 underflow / 1e20 overflow), and refuse bare stacked row_weight tensors."""
    from tessera.activation_source import column_importance_tensor

    rows, cols = 16, 32
    eye = torch.eye(cols)
    eps = torch.finfo(torch.float32).eps
    w = torch.full((rows, cols), 0.125, dtype=torch.float32)
    w[:2] = 1.0
    w[0, cols // 2 :] += eps
    w[1, cols // 2 :] -= eps
    rw = torch.ones(rows, dtype=torch.float64)
    rw[2:] = 0.5
    scores, _ = column_importance_tensor(w, ldl=eye, ldl_block=cols, hessian_diag=eye.diagonal(), row_weight=rw)
    assert float(scores[-1]) > float(scores[0])
    exp = encode_linear(w, grid=E4M3_GRID, q256=640, window_bits=8, scale_refit=0,
                        ldl=eye, ldl_block=cols, hessian_diag=eye.diagonal(), row_weight=rw)
    assert parse(exp.blob).manifest.rates == (2,) * 16 + (3,) * 16

    for mag in (1e-24, 1e20):
        x = torch.zeros(rows, cols, dtype=torch.float32)
        x[0, 0] = mag
        s, _ = column_importance_tensor(x, ldl=eye, ldl_block=cols, hessian_diag=eye.diagonal())
        assert s[0].item() == x.double()[0, 0].square().item()

    with pytest.raises(GrammarError, match="row_weight: expected a per-unit sequence"):
        encode_linears_planes(
            [w, w], grid=E4M3_GRID, q256=640, window_bits=8, scale_refit=0,
            ldl=[eye, eye], ldl_block=cols, hessian_diag=[eye.diagonal(), eye.diagonal()],
            row_weight=torch.ones(2, rows, dtype=torch.float64),
        )


def test_r1_unconditional_diag_metric_and_rotated_psd_parity():
    """R1 P0-3, P0-4, P1-5, P1-6: refuse invalid hessian_diag & 2-D refit_metric on ALL rungs
    and calibration modes, refuse corrupt/indefinite Hessians across rotation, and match
    ActivationSource.for_unit bit-exact against direct refit_metric on rank-deficient rotated PSD H."""
    from tessera.diagonals import rotation_block_for, transport_metric

    rows, cols = 16, 32
    g = torch.Generator(device="cpu").manual_seed(29483)
    w = torch.randn(rows, cols, generator=g, dtype=torch.float32) * 0.1
    w[:, 0] = 0.0
    eye = torch.eye(cols)

    # P1-5: invalid explicit hessian_diag refused on integer rungs (q1024) and uncalibrated (ldl=None).
    for bad_val in (-1.0, float("inf"), float("nan")):
        d = torch.ones(cols)
        d[0] = bad_val
        with pytest.raises(GrammarError, match="finite non-negative"):
            encode_linear(w, grid=E4M3_GRID, q256=1024, window_bits=8, scale_refit=0,
                          ldl=eye, ldl_block=cols, hessian_diag=d)
        with pytest.raises(GrammarError, match="finite non-negative"):
            encode_linear(w, grid=E4M3_GRID, q256=640, window_bits=8, scale_refit=0,
                          hessian_diag=d)

    # P0-4: invalid 2-D refit_metric refused at q1024, beside positive hessian_diag, int, and lazy neg.
    h_neg = eye.clone()
    h_neg[0, 0] = -0.001
    with pytest.raises(GrammarError, match="refit_metric diagonal must contain finite non-negative"):
        encode_linear(w, grid=E4M3_GRID, q256=1024, window_bits=8, scale_refit=1,
                      ldl=eye, ldl_block=cols, refit_metric=h_neg)
    with pytest.raises(GrammarError, match="refit_metric diagonal must contain finite non-negative"):
        encode_linear(w, grid=E4M3_GRID, q256=640, window_bits=8, scale_refit=1,
                      ldl=eye, ldl_block=cols, refit_metric=h_neg, hessian_diag=eye.diagonal())
    with pytest.raises(GrammarError, match="real floating-point"):
        encode_linear(w, grid=E4M3_GRID, q256=640, window_bits=8, scale_refit=0,
                      ldl=eye, ldl_block=cols, refit_metric=-torch.eye(cols, dtype=torch.int64))
    with pytest.raises(GrammarError, match="lazily negated"):
        encode_linear(w, grid=E4M3_GRID, q256=640, window_bits=8, scale_refit=0,
                      ldl=eye, ldl_block=cols, refit_metric=torch._neg_view(eye))

    # P0-3: rotation neither hides a negative source diagonal nor clamps an indefinite rotated diagonal.
    with pytest.raises(GrammarError, match="Hessian diagonal must contain finite non-negative"):
        ActivationSource({"u": h_neg}, PROVENANCE, ldlq_block=cols).for_unit(
            "u.weight", cols, scale_plane=ScalePlaneKind.CHANNEL, rotation=RotationState.R_IN_ONLY,
        )
    h_indef = eye - torch.ones_like(eye) * (1.01 / cols)
    with pytest.raises(GrammarError, match="transported Hessian diagonal must contain finite non-negative"):
        ActivationSource({"u": h_indef}, PROVENANCE, ldlq_block=cols).for_unit(
            "u.weight", cols, scale_plane=ScalePlaneKind.CHANNEL, rotation=RotationState.R_IN_ONLY,
        )

    # P1-6: exact rank-1 integer PSD outer product under R_IN_ONLY has zero negative dust and
    # matches direct encoding with the transported allocation diagonal.
    g2 = torch.Generator(device="cpu").manual_seed(0)
    v = torch.randint(-20, 20, (cols,), generator=g2).float()
    v[-1] = -v[:-1].sum()
    h_psd = v[:, None] * v[None, :]
    hw = transport_metric(h_psd, RotationState.R_IN_ONLY, rotation_block_for(RotationState.R_IN_ONLY, cols))
    assert float(hw.diagonal().min()) >= 0.0
    kw = ActivationSource({"u": h_psd}, PROVENANCE, ldlq_block=cols).for_unit(
        "u.weight", cols, scale_plane=ScalePlaneKind.CHANNEL, rotation=RotationState.R_IN_ONLY,
    )
    def encode(**metrics):
        return encode_linear(w, grid=E4M3_GRID, q256=640, window_bits=8, scale_refit=1,
                             name="u.weight", rotation=RotationState.R_IN_ONLY, **metrics).blob

    assert encode(**kw) == encode(**dict(kw, hessian_diag=hw.diagonal()))
    # Without an explicit allocation diagonal, use the supplied metric's own diagonal.
    direct = {k: val for k, val in kw.items() if k != "hessian_diag"}
    assert encode(**direct) == encode(**direct, hessian_diag=direct["refit_metric"].diagonal())





def test_column_importance_reuses_one_host_vector_across_rates(monkeypatch):
    import tessera.linear_encoding as le
    from tessera.export import prepare_column_importance_scores

    w, h = _spiky_weight_and_hessian(16, 64, seed=3119)
    transform = dict(rotation=RotationState.R_IN_ONLY, with_diagonals=True)
    source = ActivationSource({"u": h}, PROVENANCE, refit_objective="plain",
                              hout_diags={"u": torch.arange(1., 17.)})
    kw = source.for_unit("u", 64, scale_plane=ScalePlaneKind.LUT, weight=w, **transform)
    opts = dict(grid=E4M3_GRID, window_bits=6, scale_plane=ScalePlaneKind.LUT,
                scale_refit=0, **transform)
    calls = []
    ei.encoder_fixture_id()
    compute = le.column_importance_tensor

    def count(*args, **kwargs):
        calls.append(1)
        return compute(*args, **kwargs)

    monkeypatch.setattr(le, "column_importance_tensor", count)
    rungs = (320, 448, 576, 704, 832, 768)
    baseline = [encode_linear_planes(w, q256=q, **opts, **kw) for q in rungs]
    assert len(calls) == 5
    calls.clear()
    scores, = prepare_column_importance_scores([w], per_unit=[kw], **transform)
    assert isinstance(scores.scores, tuple)
    for q, (exported, unit, _) in zip(rungs, baseline):
        result, actual, _ = encode_linear_planes(w, q256=q, column_importance=scores, **opts, **kw)
        assert actual.rates == unit.rates
        assert result.blob == exported.blob
    assert len(calls) == 1
    batch = [w, torch.zeros_like(w)]
    extras = [kw, kw]
    prepared = prepare_column_importance_scores(batch, per_unit=extras)
    assert prepared[1].scores is None
    opts = dict(grid=E4M3_GRID, q256=640, window_bits=6, scale_refit=0, per_unit=extras)
    ordinary = encode_linears_planes(batch, **opts)
    reused = encode_linears_planes(batch, column_importance=prepared, **opts)
    assert [u.blob for u, _, _ in reused] == [u.blob for u, _, _ in ordinary]
    assert reused[1][1].rates == bresenham_rate_schedule(Fraction(5, 2), 64, cap=8)


def test_column_importance_binds_every_tensor_and_setting():
    from dataclasses import replace
    from tessera.export import prepare_column_importance_scores

    w, h = _spiky_weight_and_hessian(16, 32)
    inputs = dict(ldl=[torch.eye(32)], hessian_diag=[h.diagonal().clone()],
                  refit_metric=[h], row_weight=[torch.arange(1., 17.)])
    opts = dict(grid=E4M3_GRID, q256=768, scale_refit=0)
    prepared = prepare_column_importance_scores([w], **inputs)

    with pytest.raises((TypeError, GrammarError), match="scores|column_importance"):
        forged = replace(prepared[0], scores=None)
        encode_linears_planes([w], grid=E4M3_GRID, q256=640, scale_refit=1,
                              column_importance=[forged], **inputs)
    for change in (dict(ldl_block=16), dict(rotation=RotationState.R_IN_ONLY),
                   dict(with_diagonals=True), dict(column_importance=[]), dict(column_importance=[None]),
                   dict(ldl=[inputs["ldl"][0].clone()]), dict(row_weight=[None])):
        with pytest.raises(GrammarError, match="column_importance"):
            encode_linears_planes([w], **(opts | inputs | dict(column_importance=prepared) | change))
    for tensor in [w, *(seq[0] for seq in inputs.values())]:
        handles = prepare_column_importance_scores([w], **inputs)
        tensor.add_(0)
        with pytest.raises(GrammarError, match="column_importance"):
            encode_linears_planes([w], column_importance=handles, **opts, **inputs)
    with torch.inference_mode(), pytest.raises(GrammarError, match="version"):
        prepare_column_importance_scores([w.clone()], **inputs)
    for key, bad in (("row_weight", torch.zeros(16)), ("hessian_diag", -torch.ones(32)),
                     ("refit_metric", torch.full((32,), float("inf"))), ("refit_metric", -torch.eye(32))):
        with pytest.raises(GrammarError, match=key):
            prepare_column_importance_scores([w], **(inputs | {key: [bad]}))
