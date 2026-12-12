"""Schema minor 3: the per-channel scale plane, and the wire recipe.

The 8-bit headline (``docs/measurements/tessera-window-body-2026-09-02.md``)
was measured under one scale per output row -- the layout the FP8 tensor
core consumes -- and the wire could not spell it.  Now it can, with elements
it already had: ``ScalePlaneKind.CHANNEL`` puts the row scale on the DIAG_SV
plane (one fp16 per row) over the unit's fp32 global, with SCALE_BASE,
SCALE_REFINE and DIAG_SU absent.  These tests hold the seam to what the
measurement relied on and to what the earlier minors promised:

  * the seam round-trips on both tiles and both bodies, the header says
    minor 3, the accountant agrees with the bytes to the bit, and the reader
    needs nothing but bytes;
  * an E4M3 unit materialises into the stock per-channel FP8 pair, exactly;
  * the refit is monotone; the profile id binds the plane kind; the reader
    fails closed on a manifest whose plane counts disagree with the kind and
    on a header too old to name the plane;
  * every S6b/LUT artifact keeps its bytes and its minor;
  * the window body may spend the grid's whole width (its shaping is not a
    code bit), and the exporter's defaults are ``wire_recipe``'s.
"""
from fractions import Fraction

import pytest
import torch

from tessera.alphabet import BF16_GRID, E2M1_GRID, E4M3_GRID, build_forest, tuple_grid
from tessera.calculator import terminal_rate
from tessera.container import parse, serialize
from tessera.decode import materialize_fp8, reconstruct_unit, unit_scale_field
from tessera.encode import encode_unit, encode_units
from tessera.errors import GrammarError, ManifestError, TesseraError
from tessera.export import (
    ActivationSource,
    TCQ_RECIPE,
    WireRecipe,
    _plan_for,
    encode_linear,
    encode_linear_planes,
    encode_linears_planes,
    encode_settings_from_config,
    export_checkpoint,
    read_checkpoint_config,
    wire_recipe,
)
from tessera.grammar import bresenham_rate_schedule, root_from_q256
from tessera.manifest import BodyKind, Manifest, ScalePlane, ScalePlaneKind
from tessera.planes import PlaneKind, PlaneLayout
from tessera.scale_channel import (
    _ChannelRefit, _run_channel_refits,
    _ChannelInit, _initial_targets, _run_channel_inits, channel_global, check_row_weight,
    default_channel_sigma, initial_channel_scale, refit_channel_scale)
from tessera.trellis import ConvCode
from tessera.unit_artifact import build_unit_artifact, encoder_profile_id, read_unit_artifact

CODE = ConvCode(memory=6)
K2 = tuple_grid(E2M1_GRID, 2)
CHANNEL = ScalePlaneKind.CHANNEL
WINDOW = BodyKind.WINDOW


def _weights(rows=64, cols=512, seed=0):
    torch.manual_seed(seed)
    return torch.randn(rows, cols) * 0.02


def _elements(blob: bytes, kind: PlaneKind) -> int:
    art = parse(blob)
    return art.terminal.plane_elements[art.manifest.plane_order.index(kind)]


def _forests(grid, rates):
    from tessera.alphabet import GAUSSIAN_SOURCE

    sigma = default_channel_sigma(grid)
    return {r: build_forest(r, samples=GAUSSIAN_SOURCE(1 << 14, sigma), grid=grid)
            for r in sorted(set(rates))}


# ------------------------------------------------------------- round trip


@pytest.mark.parametrize(
    "grid,q256,body,window",
    [
        (E4M3_GRID, 4 * 256, WINDOW, 8),
        (E4M3_GRID, int(4.5 * 256), BodyKind.TCQ, 0),
        (K2, 7 * 256, WINDOW, 10),
        (K2, int(3.5 * 256), BodyKind.TCQ, 0),
        (E2M1_GRID, 3 * 256, BodyKind.TCQ, 0),
        (E2M1_GRID, 2 * 256, WINDOW, 6),
    ],
)
def test_wire_round_trip_of_a_channel_plane(grid, q256, body, window):
    w = _weights()
    rows, cols = w.shape
    cap = grid.payload_bits if body is WINDOW else grid.rate_cap
    rates = bresenham_rate_schedule(root_from_q256(q256), cols, cap=cap)
    forest = grid if body is WINDOW else _forests(grid, rates)
    unit = encode_unit(w, forest, rates, CODE, body=body, window_bits=window,
                       scale_plane=CHANNEL, scale_refit=1, completion=0)
    assert unit.scale_rows is not None and unit.scale_rows.dtype == torch.float16
    assert unit.scale_rows.numel() == rows
    assert unit.scale_base.numel() == 0 and unit.scale_refine.numel() == 0
    # This assertion prices the CHANNEL record, not the encoder-identity
    # envelope.  Ask for the born-against spelling explicitly.
    manifest, region, blob = build_unit_artifact(
        unit, "unit0", forest, q256, CODE, fixture_id=None, layout=PlaneLayout.LEGACY
    )
    recovered = read_unit_artifact(blob)
    assert torch.equal(recovered, reconstruct_unit(unit, forest, CODE))
    assert blob[10] == 3, "schema minor 3"
    with pytest.raises(ManifestError, match="LEGACY"):
        manifest.encode(schema_minor=7)
    art = parse(blob)
    assert art.manifest.scale_plane.kind is CHANNEL
    assert art.manifest.scale_plane.table == b""
    assert float(art.manifest.scale_plane.global_scale) == unit.scale_global
    assert _elements(blob, PlaneKind.SCALE_BASE) == 0
    assert _elements(blob, PlaneKind.SCALE_REFINE) == 0
    assert _elements(blob, PlaneKind.DIAG_SU) == 0
    assert _elements(blob, PlaneKind.DIAG_SV) == rows
    # the decoded weight is value(code) * global * sv[row], nothing else
    expected_scale = unit.scale_rows.float() * unit.scale_global
    field = unit_scale_field(unit, rows, cols)
    assert torch.equal(field[:, 0], expected_scale)
    # the accountant prices the plane exactly as the wire charges it
    predicted = terminal_rate(
        q256, rows, cols, with_scale_base=False, with_scale_refine=False,
        with_row_scale=True, cap=cap, arity=grid.arity,
        window_bits=window if body is WINDOW else 0,
    )
    # ``terminal_rate`` sizes the window table but not a TCQ forest's blob
    # planes (per-unit ALPHABET/DESCENDANT bytes, negligible at real widths).
    table_bits = (8 << window) if body is WINDOW else 8 * (
        _elements(blob, PlaneKind.ALPHABET) + _elements(blob, PlaneKind.DESCENDANT))
    forest_bits = 0 if body is WINDOW else table_bits
    assert predicted + Fraction(forest_bits, w.numel()) == art.terminal.exact_bpp
    body_bits = sum(rates) * (rows // grid.arity)
    completion_bits = _elements(blob, PlaneKind.COMPLETION)
    assert art.terminal.exact_bpp == Fraction(
        table_bits + body_bits + completion_bits + 16 * rows, w.numel()
    )


def test_the_refit_is_monotone_and_the_rows_land_on_stored_words():
    w = _weights(rows=32, cols=256)
    rates = (4,) * 256
    errs = []
    for refit in (0, 1, 3):
        unit = encode_unit(w, E4M3_GRID, rates, CODE, body=WINDOW, window_bits=8,
                           scale_plane=CHANNEL, scale_refit=refit)
        hat = reconstruct_unit(unit, E4M3_GRID, None)
        errs.append(float((hat - w).norm()))
    assert errs[1] <= errs[0] and errs[2] <= errs[1]
    # one least-squares step on random codes never worsens a row
    units = torch.randn(32, 256)
    stored = torch.full((32,), 1.0, dtype=torch.float16)
    before = ((w - units * (stored.float() * 0.5).unsqueeze(1)) ** 2).sum(1)
    new_stored, new_eff = refit_channel_scale(w, units, stored, 0.5)
    after = ((w - units * new_eff.unsqueeze(1)) ** 2).sum(1)
    assert torch.all(after <= before + 1e-9)
    assert torch.equal(new_eff, new_stored.float() * 0.5)


def test_rank_one_refit_bounds_each_landed_row():
    # u = (1, 0) makes the first column the Euclidean optimum. The
    # second column sets the independent rank-one optimum via w @ x.
    x = torch.tensor([1 / 1024, 1.])
    c = torch.tensor([.0256, -.25, .75, .75, .7504, .75])
    target = torch.tensor([44.6, 3., .125, 3., 3., -1.])
    work = torch.stack((c, (target - c) / 1024), dim=1)
    units = torch.tensor([[1., 0.]]).expand_as(work)
    stored = torch.tensor([.02, 1., 1., .5, .5, 1.], dtype=torch.float16)
    req = _ChannelRefit(work, units, stored, 1., torch.outer(x, x), None)
    requests = [req, req._replace(metric=None), req._replace(metric=torch.tensor([1., 0.]))]
    for r, batch in zip(requests, _run_channel_refits(requests), strict=True):
        single = refit_channel_scale(*r)
        assert all(torch.equal(a, b) for a, b in zip(single, batch))
    _, scale = refit_channel_scale(*req)
    old = stored.float()
    assert torch.all((scale - c).abs() <= (old - c).abs()), scale
    assert torch.all((work - units * scale[:, None]).square().sum(1)
                     <= (work - units * old[:, None]).square().sum(1))
    # The fifth upper endpoint rounds outward. Take the next word inside.
    assert torch.equal(scale[1:], torch.tensor([1., .5, 1., 1., 1.]))
    assert scale[0] > old[0]


def test_frozen_channel_codes_take_the_lowest_admissible_word():
    # H measures column two. Row two has Euclidean optimum 3/4, so
    # moving below 1/2 would increase its error from the old scale of 1.
    work = torch.tensor([[-1., -1.], [0., 0.], [2.5, -1.], [1., -1.]])
    units = torch.ones_like(work)
    units[-1].zero_()
    stored = torch.full((4,), 2., dtype=torch.float16)
    req = _ChannelRefit(work, units, stored, .5, torch.diag(torch.tensor([0., 1.])), None)
    assert torch.equal(refit_channel_scale(*req)[0], stored)
    final = req._replace(final=True)
    requests = [req, final, final._replace(floor=torch.full((4,), .25)),
                final._replace(metric=None)]
    low = 2. ** -15
    expected = [[1.] * 4, [low, low, .5, 1.], [.25, .25, .5, 1.], [low, low, .75, 1.]]
    for r, target, batch in zip(requests, expected, _run_channel_refits(requests), strict=True):
        single = refit_channel_scale(*r)
        assert torch.equal(single[1], torch.tensor(target))
        assert all(torch.equal(a, b) for a, b in zip(single, batch))


def test_only_the_last_channel_pass_can_collapse_a_negative_correlation(monkeypatch):
    import tessera.encode as enc

    # A table of -1 forces negative correlation on both real trellis passes.
    table, run = enc.window_table, enc._run_pass
    monkeypatch.setattr(enc, "window_table", lambda *a, **k: torch.full_like(table(*a, **k), 0xb8))
    scales = []

    def record(passes, *args, **kwargs):
        scales.append(torch.stack([p.scale for p in passes]))
        return run(passes, *args, **kwargs)

    monkeypatch.setattr(enc, "_run_pass", record)
    w = torch.ones(16, 32)
    args = E4M3_GRID, (4,) * 32, CODE
    kw = dict(body=WINDOW, window_bits=8, scale_plane=CHANNEL, scale_refit=2)
    one = encode_unit(w, *args, **kw)
    joined = encode_units([w, 2 * w], *args, **kw)
    assert len(scales) == 4
    assert torch.equal(scales[0], scales[1]) and torch.equal(scales[2], scales[3])
    assert _same_encode(one, joined[0])
    for unit in joined:
        assert (unit.scale_rows == 2. ** -14).all()


@pytest.mark.parametrize("q256", [768, 1024])
def test_low_rank_channel_encode_preserves_row_error_and_batch_bytes(q256):
    # One LDL block leaves the first pass unchanged. Pick a direction
    # almost orthogonal to its decoded row to amplify the raw refit.
    weight = (torch.randn(16, 32, generator=torch.Generator().manual_seed(0)) * .02).bfloat16()
    options = dict(grid=BF16_GRID, q256=q256)
    initial = encode_linear_planes(weight, scale_refit=0, **options)[0]
    decoded = read_unit_artifact(initial.blob).double()
    w, u = weight.double()[0], decoded[0]
    residual = w - u * (w @ u) / (u @ u)
    x = residual + u * (residual @ residual) / (128 * (u @ u))
    inputs = torch.cat((x[None], torch.eye(32)[:7])).float()
    names = ["r1", "r2", "r4", "r8"]
    source = ActivationSource(
        {name: inputs[:n].T @ inputs[:n] for name, n in zip(names, (1, 2, 4, 8))},
        dict(_PROVENANCE, fit_tokens=8))
    metrics = [source.for_unit(name, 32, scale_plane=CHANNEL) for name in names]
    batch = encode_linears_planes([weight] * len(names), names=names, per_unit=metrics,
                                  scale_refit=1, **options)
    before = (decoded - weight).norm(dim=1) / weight.double().norm(dim=1)
    for name, kw, (joined, _, _) in zip(names, metrics, batch, strict=True):
        one = encode_linear_planes(weight, name=name, scale_refit=1, **kw, **options)[0]
        assert one.blob == joined.blob
        after = (read_unit_artifact(one.blob).double() - weight).norm(dim=1) / weight.double().norm(dim=1)
        assert torch.all(after <= before), (name, after.max().item(), before.max().item())


def test_materialize_fp8_is_the_stock_per_channel_tensor():
    w = _weights(rows=32, cols=256, seed=3)
    rates = (4,) * 256
    unit = encode_unit(w, E4M3_GRID, rates, CODE, body=WINDOW, window_bits=8,
                       scale_plane=CHANNEL, scale_refit=2)
    raw, scale = materialize_fp8(unit, E4M3_GRID, None)
    assert raw.dtype == torch.uint8 and raw.shape == (32, 256)
    assert scale.dtype == torch.float32 and scale.shape == (32,)
    assert not any(int(b) in (0x7F, 0xFF) for b in raw.flatten().tolist())
    served = raw.view(torch.float8_e4m3fn).float() * scale.unsqueeze(1)
    assert torch.equal(served, reconstruct_unit(unit, E4M3_GRID, None))
    with pytest.raises(GrammarError, match="per output row"):
        lut = encode_unit(w, E4M3_GRID, rates, CODE, body=WINDOW, window_bits=8,
                          scale_plane=ScalePlaneKind.LUT)
        materialize_fp8(lut, E4M3_GRID, None)


# ------------------------------------------------------ identity & refusals


def test_the_profile_id_binds_the_plane_kind():
    rates = (4,) * 512
    ids = {
        kind: encoder_profile_id(None, rates, E4M3_GRID, 1, kind, WINDOW, 8)
        for kind in ScalePlaneKind
    }
    assert len(set(ids.values())) == len(ScalePlaneKind)


def test_a_channel_plane_refuses_segment_2a_and_block_words():
    w = _weights()
    with pytest.raises(GrammarError, match="DIAG_SV"):
        encode_unit(w, E4M3_GRID, (4,) * 512, CODE, body=WINDOW, window_bits=8,
                    scale_plane=CHANNEL, with_diagonals=True)
    unit = encode_unit(w, E4M3_GRID, (4,) * 512, CODE, body=WINDOW, window_bits=8,
                       scale_plane=CHANNEL)
    unit.scale_refine = torch.zeros(4, dtype=torch.uint8)
    with pytest.raises(GrammarError, match="block-scale"):
        build_unit_artifact(unit, "unit0", E4M3_GRID, 4 * 256, CODE)


def test_the_reader_fails_closed_on_planes_that_disagree_with_the_kind():
    w = _weights()
    unit = encode_unit(w, E4M3_GRID, (4,) * 512, CODE, body=WINDOW, window_bits=8,
                       scale_plane=CHANNEL)
    manifest, region, blob = build_unit_artifact(
        unit, "unit0", E4M3_GRID, 4 * 256, CODE, fixture_id=None, layout=PlaneLayout.LEGACY
    )
    # a LUT unit's bytes relabelled as CHANNEL: the terminal declares a
    # refinement plane a CHANNEL plane cannot have
    lut = encode_unit(w, E4M3_GRID, (4,) * 512, CODE, body=WINDOW, window_bits=8,
                      scale_plane=ScalePlaneKind.LUT)
    lm, lregion, _ = build_unit_artifact(lut, "unit0", E4M3_GRID, 4 * 256, CODE)
    forged = Manifest(
        encoder_profile_id=encoder_profile_id(None, lm.rates, E4M3_GRID, 1, CHANNEL, WINDOW, 8),
        branch=lm.branch, geometry=lm.geometry, arrangement=lm.arrangement,
        rates=lm.rates, planes=lm.planes, terminals=lm.terminals,
        payload_digest=lm.payload_digest, span=1,
        scale_plane=ScalePlane.channel(lut.scale_global), body=WINDOW, window_bits=8,
    )
    with pytest.raises(GrammarError, match="block-scale"):
        read_unit_artifact(serialize(forged, lregion))
    # a header too old to name the plane
    stale = bytearray(blob)
    stale[10] = 2
    with pytest.raises(TesseraError):
        read_unit_artifact(bytes(stale))
    with pytest.raises(ManifestError, match="minor 3"):
        manifest.encode(2)


def test_the_span2_lane_refuses_a_channel_plane():
    pytest.importorskip("triton")
    from tessera.kernel import pack_unit_for_kernel

    w = _weights()
    forest = _forests(K2, (7,))
    unit = encode_unit(w, forest, (7,) * 512, CODE, span=2, scale_plane=CHANNEL,
                       completion=0)
    with pytest.raises(TesseraError):
        pack_unit_for_kernel(unit, forest[7], CODE)


@pytest.mark.parametrize("grid,rate,window", [(E4M3_GRID, 4, 8), (K2, 7, 8), (E4M3_GRID, 5, 10),
                                              (E4M3_GRID, 4, 14), (E4M3_GRID, 8, 14)],
                         ids=["e4m3-r4-L8", "k2-r7-L8", "e4m3-r5-L10",
                              "e4m3-r4-L14-the-default", "e4m3-r8-L14-the-ceiling"])
def test_the_window_lane_decodes_a_channel_plane(grid, rate, window):
    """The window GEMV under a CHANNEL plane: the reader's bytes, bit for bit.

    One-hot columns compare the kernel's decode against ``read_unit_artifact``
    with ``torch.equal`` (the row scale is an epilogue in the reader's own
    fp32 expression); a random vector holds the lane's ``rel < 1e-5``.
    """
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("the kernel lane runs on CUDA")
    from tessera.kernel import gemv_from_packed, pack_unit_for_kernel

    rows, cols = 256, 512
    w = _weights(rows, cols, seed=3).to("cuda")
    w[: rows // 8] *= 4.0
    rates = (rate,) * cols
    unit = encode_unit(w, grid, rates, CODE, body=WINDOW, window_bits=window,
                       scale_plane=CHANNEL, scale_refit=1, completion=0)
    _manifest, _region, blob = build_unit_artifact(
        unit, "unit0", grid, rate * 256, CODE, fixture_id=None, layout=PlaneLayout.LEGACY
    )
    assert blob[10] == 3
    reference = read_unit_artifact(blob, device="cuda")
    packed = pack_unit_for_kernel(unit, grid, CODE)
    assert packed["kind"] == "window" and packed["row_scale"] is not None
    assert packed["global_scale"] == 1.0 and packed["scale_table"] is None
    for k in (0, 1, 15, 16, 17, cols // 2, cols - 1):
        x = torch.zeros(cols, device="cuda")
        x[k] = 1.0
        got = gemv_from_packed(x, packed, lanes=8, split_k=4)
        assert torch.equal(got, reference[:, k]), f"column {k}"
    x = torch.randn(cols, device="cuda")
    got = gemv_from_packed(x, packed, lanes=8, split_k=4)
    expect = reference @ x
    assert (got - expect).norm() / expect.norm() < 1e-5


# ----------------------------------------------------- what did not change


def test_block_plane_artifacts_keep_their_bytes_and_their_minor():
    w = _weights()
    forests = {7: build_forest(7, grid=K2)}
    tcq = encode_unit(w, forests, (7,) * 512, CODE, span=2, scale_plane=ScalePlaneKind.LUT)
    m, _, blob = build_unit_artifact(
        tcq, "unit0", forests, 7 * 256, CODE, fixture_id=None, layout=PlaneLayout.LEGACY
    )
    assert blob[10] == 1 and m.schema_minor == 1 and tcq.scale_rows is None
    win = encode_unit(w, K2, (7,) * 512, CODE, body=WINDOW, window_bits=9,
                      scale_plane=ScalePlaneKind.LUT)
    m, _, blob = build_unit_artifact(
        win, "unit0", K2, 7 * 256, CODE, fixture_id=None, layout=PlaneLayout.LEGACY
    )
    assert blob[10] == 2 and m.schema_minor == 2
    legacy = encode_unit(w, forests, (7,) * 512, CODE)
    m, _, blob = build_unit_artifact(
        legacy, "unit0", forests, 7 * 256, CODE, fixture_id=None, layout=PlaneLayout.LEGACY
    )
    assert blob[10] == 0 and m.schema_minor == 0
    assert torch.equal(read_unit_artifact(blob), reconstruct_unit(legacy, forests, CODE))


# ------------------------------------------------ the window body's cap


def test_a_window_body_may_spend_the_grids_whole_width():
    w = _weights()
    rates, forest = _plan_for(K2, 4 * 256, 512, WINDOW)
    assert set(rates) == {8} and forest is K2
    unit = encode_unit(w, K2, rates, CODE, body=WINDOW, window_bits=12,
                       scale_plane=ScalePlaneKind.LUT)
    # the artifact declares the per-CODE rate: 8 bits per pair
    _, _, blob = build_unit_artifact(unit, "unit0", K2, 8 * 256, CODE)
    assert torch.equal(read_unit_artifact(blob), reconstruct_unit(unit, K2, None))
    with pytest.raises(GrammarError):
        _plan_for(K2, 4 * 256, 512, BodyKind.TCQ)      # the TCQ cap is one bit lower


# --------------------------------------------------------- the recipe


def test_the_exporter_writes_the_recipe_and_replays_it(tmp_path):
    from tessera.export import E2M1X2_SUBCAP_RECIPE, E4M3_RECIPE, tcq_cap_q256

    # E2M1 keeps the coset trellis; E2M1x2 is the window below its cap and
    # the coset trellis at it; E4M3 is the window over CHANNEL at every rung.
    assert wire_recipe(E2M1_GRID) == wire_recipe(E2M1_GRID, 512) == TCQ_RECIPE
    assert tcq_cap_q256(K2) == 896
    assert wire_recipe(K2) == wire_recipe(K2, 896) == TCQ_RECIPE
    assert wire_recipe(K2, 895) == wire_recipe(K2, 256) == E2M1X2_SUBCAP_RECIPE
    assert E2M1X2_SUBCAP_RECIPE.body is WINDOW and E2M1X2_SUBCAP_RECIPE.scale_plane is ScalePlaneKind.LUT
    assert wire_recipe(E4M3_GRID) == wire_recipe(E4M3_GRID, 1024) == E4M3_RECIPE
    assert E4M3_RECIPE.body is WINDOW and E4M3_RECIPE.scale_plane is CHANNEL
    assert E4M3_RECIPE.window_bits == 14 and E4M3_RECIPE.span == 1
    assert TCQ_RECIPE.body is BodyKind.TCQ and TCQ_RECIPE.span == 2
    assert TCQ_RECIPE.scale_plane is ScalePlaneKind.LUT
    with pytest.raises(GrammarError):
        WireRecipe(WINDOW, 1, ScalePlaneKind.LUT)            # no width
    with pytest.raises(GrammarError):
        WireRecipe(WINDOW, 2, ScalePlaneKind.LUT, window_bits=8)
    w = _weights()
    unit = encode_linear(w, grid=E4M3_GRID, q256=4 * 256, scale_refit=0)
    art = parse(unit.blob).manifest
    assert art.body is E4M3_RECIPE.body and art.span == E4M3_RECIPE.span
    assert art.scale_plane.kind is E4M3_RECIPE.scale_plane
    assert art.window_bits == E4M3_RECIPE.window_bits
    unit = encode_linear(w, grid=K2, q256=896, scale_refit=0)
    art = parse(unit.blob).manifest
    assert art.body is TCQ_RECIPE.body and art.span == TCQ_RECIPE.span

    plan = {"a": 4 * 256}
    export_checkpoint({"a": w}, plan, tmp_path, grid=E4M3_GRID, scale_refit=1,
                      body=WINDOW, window_bits=8, scale_plane=CHANNEL)
    config = read_checkpoint_config(tmp_path)
    assert config["scale"]["plane"] == "channel"
    assert config["scale"]["sigma"] == pytest.approx(default_channel_sigma(E4M3_GRID))
    settings = encode_settings_from_config(config)
    assert settings["scale_plane"] is CHANNEL and settings["body"] is WINDOW
    assert settings["channel_sigma"] == pytest.approx(default_channel_sigma(E4M3_GRID))
    replay = encode_linear(w, grid=E4M3_GRID, q256=4 * 256, verify=False, **settings)
    from tessera.export import load_tessera_weight

    assert torch.equal(load_tessera_weight(tmp_path, "a"), read_unit_artifact(replay.blob))
    # a config written before the plane existed still means what it meant
    old = encode_settings_from_config({"scale": {"plane": "lut16"}})
    assert old["scale_plane"] is ScalePlaneKind.LUT and old["channel_sigma"] is None


def test_the_initial_plane_keeps_every_row_inside_the_reach():
    """A row whose largest weight would land past the body's reach starts at
    the sigma that puts it exactly on the reach; rows inside it are the plain
    RMS start byte for byte (``tessera-dense-outlier-mechanism``)."""
    torch.manual_seed(3)
    work = torch.randn(6, 512)
    work[1, 7] = 30.0 * work[1].pow(2).mean().sqrt()       # a 30-sigma weight
    work[4, 100] = 9.0 * work[4].pow(2).mean().sqrt()      # a 9-sigma weight
    sigma, reach = 94.2, 384.0
    plain_stored, plain_eff, plain_global = initial_channel_scale(work, sigma)
    stored, eff, global_scale = initial_channel_scale(work, sigma, reach=reach)
    units = work.abs().amax(dim=1) / eff
    assert bool((units <= reach * (1 + 2.0 ** -10)).all()), units.tolist()
    rms = work.pow(2).mean(dim=1).sqrt()
    inside = (work.abs().amax(dim=1) * sigma <= reach * rms)
    assert inside.tolist() == [True, False, True, True, False, True]
    # Inside the reach the effective scale is the plain start, whatever the
    # global landed on; past it the row's largest weight lands on the reach.
    assert torch.allclose(eff[inside], plain_eff[inside], rtol=1e-6, atol=0)
    for r in (1, 4):
        assert abs(float(units[r]) - reach) / reach < 2.0 ** -9
    plain_units = work.abs().amax(dim=1) / plain_eff
    assert float(plain_units[1]) > reach and float(plain_units[4]) > reach
    assert initial_channel_scale(work, sigma, reach=None)[1].equal(plain_eff)
    with pytest.raises(GrammarError):
        initial_channel_scale(work, sigma, reach=0.0)


def test_a_raised_row_lands_at_or_inside_the_reach():
    """Issue #87: the reach start's lower bound is held exactly.

    ``initial_channel_scale`` raises a row whose loudest weight would land past
    the body's reach to ``scale = amax / reach``.  It first casts that scale to
    the nearest fp16 word, then steps upward if the word is below the bound;
    landing below it clips the very weight the raise exists for.  The source is
    heavy-tailed on purpose: a light-tailed fixture raises nothing and therefore
    asserts nothing.  There is no tolerance here because one fp16 ulp is the
    defect this test exists to catch.
    """
    from tessera.encode import grid_vector_table, window_table

    torch.manual_seed(87)
    rows, cols = 1024, 256
    w = torch.randn(rows, cols)
    w[torch.arange(rows), torch.randint(cols, (rows,))] *= torch.linspace(1.0, 40.0, rows)
    sigma = default_channel_sigma(E4M3_GRID)
    table = window_table(E4M3_GRID, 14, sigma=sigma, seed=0, half=16)
    reach = float(grid_vector_table(E4M3_GRID)[table.long()].abs().max())

    amax = w.abs().amax(dim=1)
    rms = w.pow(2).mean(dim=1).sqrt()
    over = amax * sigma > reach * rms
    assert 0 < int(over.sum()) < rows, "the fixture must raise some rows and not others"

    stored, effective, global_scale = initial_channel_scale(w, sigma, reach=reach)
    landed = amax[over] / effective[over]
    assert bool((landed <= reach).all()), (
        f"{int((landed > reach).sum())} of {int(over.sum())} raised rows land "
        f"past the reach; worst {float(landed.max()) / reach - 1:.3e} over"
    )

    # Rows the reach raise did not touch retain the ordinary RMS start byte for
    # byte.  Rounding those boundary rows upward would be a wider policy.
    from tessera.scale_channel import land_channel_scale

    plain, _ = land_channel_scale(rms / sigma, global_scale)
    assert torch.equal(stored[~over], plain[~over])

    # The raise is minimal: it lands at its floor or one fp16 ulp above it.
    floor = amax / reach
    assert bool((effective[over] >= floor[over]).all())
    assert bool((effective[over] <= floor[over] * (1 + 2.0 ** -10)).all())


def test_an_unraised_row_above_fp16s_range_is_refused_where_the_global_is_decided():
    """tessera#2841: a row louder than 65504 times the median binade has no
    fp16 word.  A raised row was refused; an unraised one was stored as 65504
    and its weights clipped.  Zero and quiet rows keep the ``2^-14`` floor."""
    torch.manual_seed(0)
    quiet = torch.randn(8, 64)
    quiet[5] = 0.0
    quiet[6] *= 2.0 ** -40
    loud = quiet.clone()
    loud[3] = 2.0 ** 20 * torch.where(torch.arange(64) % 2 == 0, 1.0, -1.0)
    for reach in (None, 4.0):
        stored, _, _ = initial_channel_scale(quiet, 1.0, reach)
        assert stored[5].item() == stored[6].item() == 2.0 ** -14
        with pytest.raises(GrammarError, match="1 of 8 row scales are above fp16's range") as single:
            initial_channel_scale(loud, 1.0, reach)
        with pytest.raises(GrammarError) as batch:
            _run_channel_inits([_ChannelInit(quiet, 1.0, reach), _ChannelInit(loud, 1.0, reach)])
        assert str(batch.value) == str(single.value)


def test_a_finite_row_whose_fp32_squares_overflow_is_refused_and_not_floored():
    """tessera#2856: the squares of a row with rms above 1.8e19 overflow fp32.
    The ``+inf`` scale was no valid row, so the range refusal did not see it
    and it landed on ``2^-14``.  A power of two scales the squares exactly, so
    each row whose squares fit keeps its bits, in each memory layout."""
    torch.manual_seed(0)
    binades = torch.tensor([1.0, 3.0, 2.0 ** 10, 1e6, 2.0 ** 40, 1e17])
    for work in (torch.randn(6, 64) * binades[:, None], (torch.randn(64, 6) * binades).T):
        assert torch.equal(_initial_targets(work, 1.0, None)[0], work.pow(2).mean(dim=1).sqrt())
    quiet = torch.randn(8, 64)
    quiet[5] = 0.0
    loud = quiet.clone()
    loud[3] *= 2e20
    assert bool(loud.isfinite().all()) and not bool(loud[3].pow(2).mean().isfinite())
    for reach in (None, 4.0):
        assert initial_channel_scale(quiet, 1.0, reach)[0][5].item() == 2.0 ** -14
        with pytest.raises(GrammarError, match="1 of 8 row scales are above fp16's range") as single:
            initial_channel_scale(loud, 1.0, reach)
        with pytest.raises(GrammarError, match="row scales are above fp16's range") as batch:
            _run_channel_inits([_ChannelInit(quiet, 1.0, reach), _ChannelInit(loud, 1.0, reach)])
        assert str(batch.value) == str(single.value)


@pytest.mark.parametrize("exponent", [-80, -130, -149])
def test_tiny_channel_rows_keep_their_rms_and_expose_an_unwritable_global(exponent):
    tiny = 2.0 ** exponent
    peak = torch.tensor([1.0, 0.0, 2.0 ** -63, tiny])
    work = peak[:, None].expand(-1, 16)
    assert torch.equal(_initial_targets(work, 1.0, None)[0], peak)
    assert _initial_targets(work, 2.0, 1.0)[0][-1] == tiny
    sparse = torch.zeros(2, 16)
    sparse[:, 0] = torch.tensor([2.0 ** -63 * (1 + 2.0 ** -23), tiny])
    assert _initial_targets(sparse, 1.0, None)[0].tolist() == [2.0 ** -65, tiny / 4]
    assert initial_channel_scale(work[2:3], 1.0)[2] == 2.0 ** -63
    with pytest.raises(GrammarError, match="CHANNEL global scale.*denominator"):
        initial_channel_scale(work[-1:], 1.0)
    with pytest.raises(GrammarError, match="CHANNEL global scale.*denominator"):
        _run_channel_inits([_ChannelInit(work[-1:], 1.0, None)])


def test_channel_global_refuses_a_median_below_the_wire_range():
    with pytest.raises(GrammarError, match="CHANNEL global scale.*denominator"):
        channel_global(torch.tensor([2.0 ** -64]))


def test_the_fp16_range_refusal_counts_bf16_row_scales_in_fp64():
    """bf16 rounds ``65504`` up to ``65536``, so a bf16 row scale of exactly
    that word was above the range and was not counted."""
    with pytest.raises(GrammarError, match="1 of 3 row scales are above fp16's range"):
        channel_global(torch.tensor([1.0, 1.0, 65536.0], dtype=torch.bfloat16))


@pytest.mark.parametrize("body,window,rate", [(WINDOW, 6, 2), (BodyKind.TCQ, 0, 3)])
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("loud", [0.02 * 2.0 ** 20, 2e20], ids=["fp16-range", "fp32-squares"])
def test_an_encode_refuses_an_unraised_row_above_fp16s_range(body, window, rate, count, loud):
    rates = (rate,) * 64
    forest = E2M1_GRID if body is WINDOW else _forests(E2M1_GRID, rates)
    weights = [_weights(rows=16, cols=64, seed=seed) for seed in range(count)]

    def run():
        return encode_units(weights, forest, rates, CODE, body=body, window_bits=window,
                            scale_plane=CHANNEL, scale_refit=1, completion=0)

    assert len(run()) == count
    weights[-1][3] = loud * torch.where(torch.arange(64) % 2 == 0, 1.0, -1.0)
    with pytest.raises(GrammarError, match="1 of 16 row scales are above fp16's range"):
        run()


@pytest.mark.parametrize("plane", [ScalePlaneKind.S6B, CHANNEL])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("count", [1, 2])
def test_a_tcq_body_refuses_nonfinite_weights_under_every_plane(plane, bad, count):
    """tessera#2841: only the MX plane checked its weights.  A TCQ body took
    NaN and inf into the trellis under the S6b and CHANNEL planes."""
    rates = (3,) * 64
    forests = _forests(E2M1_GRID, rates)
    weights = [_weights(rows=16, cols=64, seed=seed) for seed in range(count)]

    def run():
        return encode_units(weights, forests, rates, CODE, scale_plane=plane,
                            scale_refit=1, completion=0)

    assert len(run()) == count
    weights[-1][3, 40] = bad
    with pytest.raises(GrammarError, match="nonfinite"):
        run()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_refit_keeps_an_improvement_smaller_than_the_loss_ulp(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    # Exact binary inputs: the nearest fp16 word is 1, but subtracting two
    # rounded quadratic losses can erase its strict improvement.
    work = torch.tensor([[1 + 2**-11 - 2**-16]], device=device)
    units = torch.ones_like(work)
    stored = torch.tensor([1 + 2**-10], dtype=torch.float16, device=device)
    new_stored, effective = refit_channel_scale(work, units, stored, 1.0)
    assert new_stored.item() == 1.0
    old_loss = (work.double() - stored.double().reshape(-1, 1)).square().sum()
    new_loss = (work.double() - effective.double().reshape(-1, 1)).square().sum()
    assert new_loss < old_loss


# ---------------------------------------- output Fisher row weight (#2909)
#
# Pre-fix, on e9e959e00, every test below fails at import or at the first
# call: ``ImportError: cannot import name 'check_row_weight' from
# 'tessera.scale_channel'``.


def _row_weight(rows, seed=7):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(rows, generator=g) * 1.5).exp()


@pytest.mark.parametrize("bad,field", [
    (torch.ones(4, 1), "one positive factor"),
    (torch.ones(5), "one positive factor"),
    ([1.0] * 4, "one positive factor"),
    (torch.tensor([1.0, float("nan"), 1.0, 2.0]), "finite and strictly positive"),
    (torch.tensor([1.0, float("inf"), 1.0, 2.0]), "finite and strictly positive"),
    (torch.tensor([1.0, 0.0, 1.0, 2.0]), "finite and strictly positive"),
    (torch.tensor([1.0, -1.0, 1.0, 2.0]), "finite and strictly positive"),
    (torch._neg_view(-torch.arange(1.0, 5.0)), "lazily negated"),
    (torch.tensor([True, True, False, True]), "real floating-point"),
    (torch.arange(1, 5), "real floating-point"),
    (torch.tensor([1 + 3j, 2 + 4j, 1 + 0j, 2 + 0j]), "real floating-point"),
], ids=["rank", "length", "list", "nan", "inf", "zero", "negative", "is_neg",
        "bool", "integer", "complex"])
def test_a_row_weight_that_is_not_this_units_is_refused_by_name(bad, field):
    """One rule on every entry point: the direct check, the encoder, and the
    producer's ``ActivationSource`` (which may not know the row count yet).
    Pre-fix (58f6a3713) the producer cloned before checking, so a positive
    ``is_neg`` view was accepted there, and ``bool``/integer/complex weights
    were cast to fp32 instead of refused:
    ``Failed: DID NOT RAISE <class 'tessera.errors.GrammarError'>``."""

    with pytest.raises(GrammarError, match=field):
        check_row_weight(bad, 4)
    w = _weights(rows=4, cols=64)
    with pytest.raises(GrammarError, match=field):
        encode_unit(w, E4M3_GRID, (3,) * 64, CODE, body=WINDOW, window_bits=8,
                    scale_plane=CHANNEL, scale_refit=1, row_weight=bad)
    if not (isinstance(bad, torch.Tensor) and bad.ndim == 1 and bad.numel() == 5):
        with pytest.raises(GrammarError, match=field):
            ActivationSource({"a": torch.eye(64)}, _PROVENANCE, hout_diags={"a": bad})


_PROVENANCE = {"text_sha256": "0" * 64, "fit_tokens": 1024, "fit_ids_sha256": "1" * 64}


def test_an_empty_row_weight_is_none():
    """Pre-fix (58f6a3713): ``IndexError: index 0 is out of bounds for
    dimension 0 with size 0``."""
    assert check_row_weight(torch.empty(0), 0) is None


def test_a_row_weight_is_read_at_its_own_precision():
    """Pre-fix (58f6a3713) the check cast to fp32 before comparing, so a
    float64 weight differing below fp32's resolution collapsed to ``None``."""

    fine = torch.tensor([1.0, 1.0 + 2.0 ** -32], dtype=torch.float64)
    assert check_row_weight(fine, 2) is not None
    held = ActivationSource({"a": torch.eye(64)}, _PROVENANCE, hout_diags={"a": fine})
    assert held.hout_identity("a")["dtype"] == "torch.float64"


def test_a_constant_row_weight_is_no_weight():
    """``c * L`` has ``L``'s minimisers, so a constant vector is ``None``."""
    assert check_row_weight(None, 3) is None
    assert check_row_weight(torch.ones(3), 3) is None
    assert check_row_weight(torch.full((3,), 0.37, dtype=torch.float64), 3) is None
    rw = check_row_weight(torch.tensor([1.0, 2.0, 2.0], dtype=torch.float64), 3)
    assert rw.dtype == torch.float64 and rw.tolist() == [1.0, 2.0, 2.0]


def test_the_weighted_binade_centres_the_fisher_mass_and_holds_the_top_row():
    quiet, loud = [2.0 ** -10] * 10, [1.0] * 3
    scales = torch.tensor(quiet + loud)
    assert channel_global(scales) == 2.0 ** -10
    assert channel_global(scales, torch.ones(13)) == channel_global(scales)
    assert channel_global(scales, torch.tensor([1.0] * 10 + [100.0] * 3)) == 1.0
    # A weighted binade too low for the loudest row is raised to hold it,
    # never refused: the unweighted global accepts this tensor.
    scales = torch.tensor([2.0 ** -20] * 3 + quiet + [32.0])
    heavy_quiet = torch.tensor([100.0] * 3 + [1.0] * 11)
    assert channel_global(scales) == 2.0 ** -10
    assert channel_global(scales[:-1], heavy_quiet[:-1]) == 2.0 ** -20
    assert channel_global(scales, heavy_quiet) == 2.0 ** -10
    # The batch spelling agrees unit by unit, weighted beside unweighted.
    from tessera.scale_channel import _channel_globals

    stacked = torch.stack([scales, scales])
    assert _channel_globals(stacked, [None, heavy_quiet]) == [2.0 ** -10] * 2
    assert _channel_globals(stacked[:, :-1], [None, heavy_quiet[:-1]]) == [2.0 ** -10, 2.0 ** -20]


def _plane_body_unit(plane, body, weighting, row_weight, rows=16, cols=64):
    grid = {CHANNEL: E4M3_GRID, ScalePlaneKind.MX: E4M3_GRID,
            ScalePlaneKind.LUT: E2M1_GRID, ScalePlaneKind.S6B: E2M1_GRID}[plane]
    rates = (3,) * cols
    forest = grid if body is WINDOW else _forests(grid, rates)
    w = _weights(rows=rows, cols=cols, seed=11)
    w[2] *= 9.0
    return encode_unit(w, forest, rates, CODE, body=body,
                       window_bits=8 if body is WINDOW else 0, scale_plane=plane,
                       scale_refit=2, completion=0, trellis_weighting=weighting,
                       row_weight=row_weight)


def _same_encode(a, b):
    import dataclasses

    for field in dataclasses.fields(a):
        x, y = getattr(a, field.name), getattr(b, field.name)
        if isinstance(x, torch.Tensor) or isinstance(y, torch.Tensor):
            if x is None or y is None or not torch.equal(x, y):
                return False
        elif dataclasses.is_dataclass(x) and dataclasses.is_dataclass(y):
            if not _same_encode(x, y):
                return False
        elif x != y:
            return False
    return True


@pytest.mark.parametrize("grid,plane,rate", [(E4M3_GRID, CHANNEL, 5), (K2, ScalePlaneKind.LUT, 8)],
                         ids=["fp8", "nvfp4"])
@pytest.mark.parametrize("rare_majority", [False, True], ids=["isolated", "vocab"])
def test_window_protects_low_fisher_rows(grid, plane, rate, rare_majority):
    rows, cols = 32, 128
    w = torch.randn(rows, cols, generator=torch.Generator().manual_seed(42)) * .02
    if rare_majority:
        rw = torch.logspace(-12, -35, rows)
        rw[[0, 1, 6, 14, 19, 24, 31]] = 1.
    else:
        rw = torch.ones(rows)
        rw[17] = 1e-16
    args = grid, (rate,) * cols, CODE
    kw = dict(body=WINDOW, window_bits=12, scale_plane=plane, scale_refit=2,
              completion=0, trellis_weighting="scale")
    single = encode_unit(w, *args, row_weight=rw, **kw)
    batch = encode_units([w, w], *args, row_weight=[rw, None], **kw)
    assert _same_encode(single, batch[0])
    weighted, plain = (reconstruct_unit(u, grid, CODE).float() for u in batch)
    rel = (weighted - w).norm(dim=1) / w.norm(dim=1)
    assert rel.max() < .35, rel
    assert (torch.nn.functional.cosine_similarity(weighted, w) > .9).all()
    assert ((weighted - w).square().sum(1) @ rw) < ((plain - w).square().sum(1) @ rw)


@pytest.mark.parametrize("weighting", ["none", "scale"])
@pytest.mark.parametrize("body", list(BodyKind), ids=[b.name for b in BodyKind])
@pytest.mark.parametrize("plane", list(ScalePlaneKind), ids=[p.name for p in ScalePlaneKind])
def test_a_uniform_row_weight_is_the_unweighted_encode_on_every_plane_and_body(
        plane, body, weighting):
    """``ones`` and ``c * ones`` write the ``None`` unit field for field; a
    non-uniform weight moves it, so the argument is wired, not dropped."""
    rows = 16
    plain = _plane_body_unit(plane, body, weighting, None, rows)
    for uniform in (torch.ones(rows), torch.full((rows,), 3.25)):
        assert _same_encode(plain, _plane_body_unit(plane, body, weighting, uniform, rows))
    assert not _same_encode(plain, _plane_body_unit(plane, body, weighting, _row_weight(rows), rows))


@pytest.mark.parametrize("plane,body", [(CHANNEL, WINDOW), (ScalePlaneKind.LUT, BodyKind.TCQ)],
                         ids=["channel-window", "lut-tcq"])
def test_the_row_weight_lowers_the_error_it_weights(plane, body):
    """The objective ``sum_r w_r ||W_r - W_hat_r||^2``: rows share each
    column's trellis path, so weighting a few rows buys them error the
    unweighted encode spends elsewhere -- and the bytes stay readable."""
    rows, cols = 64, 128
    rw = torch.ones(rows)
    rw[:8] = 1e3
    grid = E4M3_GRID if plane is CHANNEL else E2M1_GRID
    rates = (3,) * cols
    forest = grid if body is WINDOW else _forests(grid, rates)
    w = _weights(rows=rows, cols=cols, seed=12)

    def weighted_error(row_weight):
        unit = encode_unit(w, forest, rates, CODE, body=body,
                           window_bits=8 if body is WINDOW else 0, scale_plane=plane,
                           scale_refit=2, completion=0, trellis_weighting="scale",
                           row_weight=row_weight)
        _, _, blob = build_unit_artifact(unit, "u", forest, 3 * 256, CODE, fixture_id=None)
        recovered = read_unit_artifact(blob)
        assert torch.equal(recovered, reconstruct_unit(unit, forest, CODE))
        return float(((w - recovered.float()).pow(2).sum(dim=1) * rw).sum())

    assert weighted_error(rw) < weighted_error(None)


def test_an_export_with_hout_diags_writes_weighted_bytes_and_says_so(tmp_path):
    """The export path end to end: ``export_checkpoint`` hands each unit its
    ``hout_diag`` through ``ActivationSource.for_unit``, the bytes move, and
    the config names the map; without the map the config has no such key.
    Pre-fix: ``TypeError: ActivationSource.__init__() got an unexpected
    keyword argument 'hout_diags'``."""
    from tessera.export import load_tessera_weight

    w = _weights(rows=32, cols=256, seed=13)
    x = torch.randn(1024, 256, generator=torch.Generator().manual_seed(14))
    provenance = {"text_sha256": "0" * 64, "fit_tokens": 1024, "fit_ids_sha256": "1" * 64}
    written = {}
    sources = {arm: ActivationSource({"a": x.T @ x / 1024}, provenance, ldlq_sigma=None,
                                     hout_diags=hout)
               for arm, hout in (("none", None), ("hout", {"a": _row_weight(32)}))}

    def export(arm, out):
        export_checkpoint({"a": w}, {"a": 4 * 256}, tmp_path / out, grid=E4M3_GRID,
                          scale_refit=1, body=WINDOW, window_bits=8, scale_plane=CHANNEL,
                          activation=sources[arm])
        return (read_checkpoint_config(tmp_path / out)["activation_aware"],
                load_tessera_weight(tmp_path / out, "a"))

    for arm in sources:
        written[arm] = export(arm, arm)
    assert "hout_diag_sha256" not in written["none"][0]
    assert written["hout"][0]["hout_diag_sha256"]
    assert not torch.equal(written["none"][1], written["hout"][1])
    # A caller's in-place write through ``hout_diags`` reaches neither the
    # bytes nor the config.  Pre-fix (58f6a3713) the write rewrote the held
    # vector, so the re-export wrote other bytes under the same
    # ``hout_diag_sha256``.
    held = sources["hout"].hout_diags["a"]
    held.copy_(held.flip(0))
    again = export("hout", "hout-after-write")
    assert again[0] == written["hout"][0]
    assert torch.equal(again[1], written["hout"][1])


@pytest.mark.parametrize("body", list(BodyKind), ids=[b.name for b in BodyKind])
def test_a_power_of_two_rescale_of_the_row_weight_writes_the_same_bytes(body):
    """``w``, ``2^106 w`` and ``2^-106 w`` are one objective, and every input
    here is finite (the largest, ``1000 * 2^106``, is far inside fp32).
    Pre-fix (58f6a3713) ``w * sv^2`` ran in fp32 before any normalisation, so
    with ``sv = 128`` the ``2^106`` arm's working weight overflowed to
    ``inf`` and wrote other bytes."""
    from tessera.diagonals import Diagonals

    rows, cols = 16, 64
    rates = (3,) * cols
    forest = E2M1_GRID if body is WINDOW else _forests(E2M1_GRID, rates)
    w = _weights(rows=rows, cols=cols, seed=15)
    diagonals = Diagonals(sv=torch.full((rows,), 128.0, dtype=torch.float16),
                          su=torch.ones(cols, dtype=torch.float16))
    base = torch.logspace(0, 3, rows)

    def encode(row_weight):
        return encode_unit(w, forest, rates, CODE, body=body,
                           window_bits=8 if body is WINDOW else 0,
                           scale_plane=ScalePlaneKind.LUT, scale_refit=2, completion=0,
                           trellis_weighting="scale", diagonals=diagonals,
                           row_weight=row_weight)

    plain = encode(base)
    for factor in (2.0 ** 106, 2.0 ** -106):
        assert _same_encode(plain, encode(base * factor)), factor


def test_the_weighted_binade_is_decided_exactly():
    """Pre-fix (58f6a3713) the weighted rank came from a float cumsum, which
    absorbed ``1e-12`` into ``2e12`` and picked row 0: ``assert 1.0 == 2.0``."""
    from tessera.scale_channel import _channel_globals

    scales = torch.tensor([1.0, 2.0, 4.0])
    light = torch.tensor([1e12, 1e12, 1e-12], dtype=torch.float64)
    assert channel_global(scales, light) == 2.0
    assert _channel_globals(torch.stack([scales, scales]), [None, light]) == [2.0, 2.0]
    # Pre-fix (dfdd0f4c9) dividing by peak ``3`` rounded ``1/3`` and ``2/3``
    # down before ``fsum``, returning ``4.0`` instead of exact lower median ``2.0``.
    exact_half = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    assert channel_global(scales, exact_half) == 2.0
    assert channel_global(scales, exact_half * (2.0 ** 106)) == 2.0
    assert channel_global(scales, torch.tensor([0.5e308, 1.0e308, 1.5e308], dtype=torch.float64)) == 2.0


def test_a_weighted_binade_lands_on_a_ratio_the_wire_can_write():
    """Pre-fix (58f6a3713) a weighted median at ``2^-70`` became a global
    whose ratio the manifest cannot write, where the unweighted global wrote
    cleanly."""
    deep = torch.tensor([2.0 ** -70, 2.0 ** -60, 2.0 ** -60])
    assert channel_global(deep) == 2.0 ** -60          # unweighted: unchanged
    landed = channel_global(deep, torch.tensor([100.0, 1.0, 1.0]))
    assert landed == 2.0 ** -63
    ScalePlane.channel(landed)                          # the manifest's own check


def test_terminal_id_binds_channel_global():
    from dataclasses import replace

    blob = encode_linear(_weights(8, 256), grid=E4M3_GRID, q256=1024, name="w", scale_refit=0).blob
    parsed = parse(blob)
    ids = []
    for global_scale in (1, 3):
        manifest = replace(parsed.manifest, scale_plane=ScalePlane.channel(global_scale))
        artifact = replace(parsed, manifest=manifest)
        assert artifact.terminal_id == manifest.terminal_ids()[artifact.terminal.slot_id]
        assert manifest.terminal_ids(version=1) == parsed.manifest.terminal_ids(version=1)
        ids.append(artifact.terminal_id)
    assert ids[0] != ids[1]


@pytest.mark.parametrize("bad", [float("nan"), 2.0**200])
@pytest.mark.parametrize("count", [1, 2])
def test_tcq_checks_the_used_ldl_blocks_in_float32(bad, count):
    factor = torch.eye(64, dtype=torch.float64)
    factor[0, 32] = bad
    args = [torch.zeros(2, 64)] * count, build_forest(1), (1,) * 64, CODE
    opts = dict(ldl=[factor] * count, ldl_block=32, scale_refit=0, completion=0)
    assert len(encode_units(*args, **opts)) == count
    factor[32, 0] = bad
    with pytest.raises(GrammarError, match="LDL.*finite"):
        encode_units(*args, **opts)


@pytest.mark.parametrize("bad", [float("nan"), 2.0**100])
def test_tcq_refuses_invalid_cost_even_without_sse(bad):
    from tessera.encode import viterbi_columns

    args = torch.tensor([[bad]]), build_forest(1), CODE, 0
    with pytest.raises(GrammarError, match="TCQ"):
        viterbi_columns(*args)
    flag = torch.tensor(False)
    anchors, _, cost = viterbi_columns(*args, want_sse=False, nonfinite=flag)
    assert flag and cost is None and 0 <= anchors.item() < 4
    _, bits, _ = viterbi_columns(*args, want_sse=False)
    assert bits.item() == -1
    viterbi_columns(torch.ones(1, 1), *args[1:], want_sse=False, nonfinite=flag)
    assert flag


def test_tcq_rejects_overflow_after_finite_ldl_feedback():
    factor = torch.eye(64)
    factor[32, 0] = 2.0**100
    with pytest.raises(GrammarError, match="TCQ"):
        encode_unit(_weights(rows=2, cols=64), build_forest(1), (1,) * 64, CODE,
                    ldl=factor, ldl_block=32, scale_refit=0, completion=0)


def test_bounded_row_weight_and_extreme_scale_normalize_together(monkeypatch):
    from tessera import encode

    run = encode.viterbi_columns
    observed = []

    def capture(*args, **kwargs):
        observed.append(kwargs["weights"])
        return run(*args, **kwargs)

    monkeypatch.setattr(encode, "viterbi_columns", capture)
    work = torch.full((32, 32), 6.)
    work[1] *= 2.0**-80
    mass = torch.full((32,), 2.0**-160, dtype=torch.float64)
    mass[0] = 1.
    encode_unit(work, build_forest(1), (1,) * 32, CODE, scale_headroom=1,
                trellis_weighting="scale", scale_refit=0, completion=0,
                row_weight=mass)
    expected = torch.full_like(work, 1 / 64)
    expected[0] = 1.
    expected[1] = torch.finfo(torch.float32).tiny
    assert torch.equal(observed[0], expected)


@pytest.mark.parametrize("field", ["refit_metric", "refit_metric_trailing"])
def test_direct_encode_refuses_nonfinite_off_diagonal(field):
    metric = torch.eye(32, dtype=torch.float64)
    metric[0, 1] = metric[1, 0] = 2.0**200
    with pytest.raises(GrammarError, match=field):
        encode_unit(torch.ones(2, 32), build_forest(1), (1,) * 32, CODE,
                    scale_plane=CHANNEL, scale_refit=1, completion=0, **{field: metric})


def test_median_overflow_keeps_the_smallest_tie_breaker():
    mass = torch.tensor([2.0**1023] * 4 + [2.0**-1000], dtype=torch.float64)
    assert channel_global(torch.tensor([1., 2., 4., 8., 16.]), mass) == 4.


def test_channel_refit_checks_off_diagonal_and_keeps_small_positive_curvature():
    units = torch.ones(1, 32)
    stored = torch.ones(1, dtype=torch.float16)
    metric = torch.eye(32) * 2.0**-120
    word, _ = refit_channel_scale(units * 2, units, stored, 1., metric=metric.diagonal())
    assert word.item() == 2.
    metric[0, 1] = metric[1, 0] = torch.nan
    with pytest.raises(GrammarError, match="finite"):
        refit_channel_scale(units * 2, units, stored, 1., metric=metric)


@pytest.mark.parametrize("plane", [CHANNEL, ScalePlaneKind.MX])
@pytest.mark.parametrize("completion", [0, 1])
def test_scales_use_only_the_columns_reachable_tcq_codes(plane, completion):
    from tessera.alphabet import AnchorForest

    def forest(rate, peak):
        n = 2 << rate
        levels = [[E4M3_GRID.values.index(peak * sign * (i + 1) / (n // 2))
                   for sign in (-1, 1) for i in range(start, start + n // 2)]
                  for start in (0, n // 2)]
        tail = [i for i in range(256) if i not in levels[0] + levels[1]]
        blocks = []
        for i, (root, child) in enumerate(zip(*levels)):
            block = [root, *tail[i::n]]
            block.insert(128 // n, child)
            blocks.append(tuple(block))
        return AnchorForest(rate, tuple(blocks), E4M3_GRID)

    forests = {1: forest(1, 1.), 2: forest(2, 4.)}
    schedules = [(1,) * 32, (2,) * 32, (1, 2) * 16]
    work = torch.ones(1, 32)
    units = encode_units([work] * 3, forests, schedules, CODE, completion=completion, scale_refit=0,
                         scale_plane=plane, channel_sigma=8. if plane == CHANNEL else None)
    for unit, expected in zip(units, [1., 0.25, 1.]):
        assert torch.equal(unit_scale_field(unit, 1, 32), work * (expected / 2**completion))
    if plane == ScalePlaneKind.MX:
        # At the larger scale the rate-2 columns cannot emit 0.5 grid units. The smaller scale
        # misses only the first column. A union of both alphabets ties.
        work[:, 1:] = 0.5 / 2**completion
        unit = encode_unit(work, forests, (1,) + (2,) * 31, CODE, completion=completion,
                           scale_refit=0, scale_plane=plane)
        assert (unit_scale_field(unit, 1, 32) == 0.5 / 2**completion).all()
