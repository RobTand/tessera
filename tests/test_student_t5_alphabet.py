"""WINDOW source distributions and per-unit selection.

https://github.com/RobTand/tessera/issues/3173.  The table is wire (the
ALPHABET plane), so these tests hold four things:

  * the source inverts the Student-t CDF, checked against a 50-digit
    incomplete-beta oracle, and refuses what it cannot build;
  * a Student-t unit decodes from its bytes to the encoder's reconstruction,
    at the Gaussian unit's size, and the Gaussian bytes do not move;
  * ``auto_student_t5`` keeps the table whose decoded bytes score lower under
    the caller's metric, and the screen alone keeps the second encode away;
  * the encoder objective is the source-space loss of the decoded bytes under
    a rotation and fitted diagonals.
"""
import math
from fractions import Fraction

import mpmath
import pytest
import torch

import tessera.alphabet as alphabet
import tessera.encode as encode_module
from tessera.activation_source import ActivationSource
from tessera.alphabet import (
    BF16_GRID, E2M1_GRID, E4M3_GRID, STUDENT_T5_SOURCE, _student_t5_quantiles, student_t5_source, tuple_grid,
)
from tessera.diagonals import apply_rotation, fit_diagonals, transport_metric
from tessera.encode import (
    DEFAULT_STUDENT_T5_KURTOSIS_THRESHOLD, _student_t5_init_reach, encode_unit, encode_units, row_excess_kurtosis,
    window_table, window_table_reach,
)
from tessera.errors import GrammarError
from tessera.grammar import bresenham_rate_schedule
from tessera.linear_encoding import encode_linear_planes, encode_linears_planes
from tessera.manifest import BodyKind, RotationState, ScalePlaneKind, body_rate_cap
from tessera.scale_channel import channel_scale_field, default_channel_sigma, initial_channel_scale
from tessera.trellis import ConvCode
from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact, read_unit_artifact

CODE = ConvCode(memory=6)
K2 = tuple_grid(E2M1_GRID, 2)
CHANNEL, LUT, MX = ScalePlaneKind.CHANNEL, ScalePlaneKind.LUT, ScalePlaneKind.MX
WINDOW = BodyKind.WINDOW
EPS32 = torch.finfo(torch.float32).eps
#: The float32 decode and transport put these losses within a few float32
#: roundings of the float64 value; a basis error moves them by O(1).
LOSS_RTOL = EPS32 ** 0.5
#: An E4M3 CHANNEL window unit at R=3 over L=8: small enough for the host.
E4M3_UNIT = dict(body=WINDOW, window_bits=8, scale_plane=CHANNEL, completion=0)


def _weight(rows, cols, *, df=None, seed=0):
    """Gaussian rows, or Student-t rows with ``df`` degrees of freedom."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(rows, cols, generator=g, dtype=torch.float64)
    if df is not None:
        z = z / (torch.randn(df, rows, cols, generator=g, dtype=torch.float64).square().mean(0)).sqrt()
    return (0.02 * z).float()


def _hessian(cols, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(4 * cols, cols, generator=g, dtype=torch.float64)
    x = x * torch.linspace(0.5, 3.0, cols, dtype=torch.float64)
    return ((x.T @ x) / x.shape[0]).float()


def _row_weight(rows):
    return torch.linspace(0.5, 2.0, rows, dtype=torch.float64)


def _blob(unit, grid, rate):
    """LADDER: a non-Gaussian table names its source at minor 11, which LEGACY cannot write."""
    return build_unit_artifact(unit, "unit0", grid, rate * 256, CODE, fixture_id=None)[2]


def _source_loss(weight, blob, metric, row_weight):
    """``sum_r S_r e_r M e_r^T`` over the error of the DECODED bytes, in float64."""
    e = weight.double() - read_unit_artifact(blob).double()
    if metric is None:
        per_row = e.square().sum(1)
    elif metric.ndim == 1:
        per_row = (e.square() * metric.double()).sum(1)
    else:
        per_row = ((e @ metric.double()) * e).sum(1)
    return float(per_row @ row_weight.double())


def _t5_tail(t):
    """``1 - F5(t)`` at the working precision: the regularised incomplete beta."""
    t = mpmath.mpf(t)
    return mpmath.betainc(mpmath.mpf(5) / 2, mpmath.mpf(1) / 2, 0, 5 / (5 + t * t), regularized=True) / 2


def _t5_density(t):
    t = mpmath.mpf(t)
    return 8 / (3 * mpmath.pi * mpmath.sqrt(5)) * (1 + t * t / 5) ** -3


# ------------------------------------------------------------------ source


@pytest.mark.parametrize("count", [3, 7, 1 << 10, 1 << 14])
def test_student_t5_quantiles_invert_the_closed_form_cdf(count):
    q = _student_t5_quantiles(count)
    assert len(q) == count and all(a < b for a, b in zip(q, q[1:]))
    assert all(q[i] == -q[count - 1 - i] for i in range(count))
    if count % 2:
        assert q[count // 2] == 0.0
    lower = range(count // 2)
    if count > 1 << 10:
        lower = sorted({*range(64), *range(64, count // 2, 61), count // 2 - 1})
    with mpmath.workdps(50):
        for i in lower:
            p = mpmath.mpf(2 * i + 1) / (2 * count)
            excess = _t5_tail(-q[i]) - p
            # The issue's residual bar: |F5(t) - u| <= 1e-15.
            assert abs(float(excess)) <= 1e-15, i
            # The issue's bar against scipy's t.ppf: |t - t*| < 1e-14.
            assert abs(float(excess / _t5_density(-q[i]))) < 1e-14, i


def test_student_t5_source_scales_to_rms_sigma_and_refuses_what_it_cannot_build():
    assert STUDENT_T5_SOURCE is student_t5_source
    for sigma in (1.0, 0.37, 3):
        sample = student_t5_source(1 << 12, sigma)
        rms = math.sqrt(math.fsum(x * x for x in sample) / len(sample))
        assert rms == pytest.approx(sigma, rel=4 * EPS32 ** 2)
        assert sample == tuple(-x for x in reversed(sample))
    assert student_t5_source(1, 2.0) == (0.0,)
    for count in (0, -1, 2.0, True, None):
        with pytest.raises(GrammarError, match="count"):
            student_t5_source(count)
    for sigma in (0.0, -1.0, math.nan, math.inf, True, "1"):
        with pytest.raises(GrammarError, match="sigma"):
            student_t5_source(16, sigma)


def _check_sample(values, sigma):
    assert all(a < b for a, b in zip(values, values[1:]))
    assert values == tuple(-x for x in reversed(values))
    rms = math.sqrt(math.fsum(x * x for x in values) / len(values))
    assert rms == pytest.approx(sigma, rel=4 * math.ulp(1.0))


def test_window_source_quantiles():
    for count in (1, 32, 33):
        for sigma in (0.37, 1.0, 3):
            assert alphabet.student_t_source(count, 5, sigma) == student_t5_source(count, sigma)
    assert alphabet.student_t_source(1, 3) == alphabet.laplace_source(1) == (0.0,)
    assert alphabet.LAPLACE_SOURCE is alphabet.laplace_source
    for count in (32, 33):
        laplace = alphabet.laplace_source(count, 0.37)
        _check_sample(laplace, 0.37)
        for i in range(count // 2):
            assert laplace[i] / laplace[0] == pytest.approx(math.log(count / (2 * i + 1)) / math.log(count),
                                                           rel=1e-14)
        for nu in (2.001, 2.5, 3, 4, 1e6, 1e16, 1e30, 1e300):
            sample = alphabet.student_t_source(count, nu, 0.37)
            _check_sample(sample, 0.37)
            if nu >= 1e6:
                normal = alphabet.GAUSSIAN_SOURCE(count)
                rms = math.sqrt(math.fsum(x * x for x in normal) / count)
                assert sample == pytest.approx([x * 0.37 / rms for x in normal], abs=max(2 / nu, 1e-14))
            if nu in (3, 4):
                raw = alphabet._student_t_quantiles(count, nu)
                for i, t in enumerate(raw):
                    sine = t / math.sqrt(nu + t * t)
                    cdf = (0.5 + (math.atan(t / math.sqrt(3)) + t * math.sqrt(3) / (3 + t * t)) / math.pi
                           if nu == 3 else 0.5 + sine * (3 - sine * sine) / 4)
                    assert abs(cdf - (i + 0.5) / count) < 2e-15
                assert sample == pytest.approx([x * sample[0] / raw[0] for x in raw], rel=1e-14)
    for p in (1e-100, 1e-10, 0.5 / 16384, 0.01, 0.1, 0.25, 0.49, 0.499):
        assert abs(alphabet._t_tail_quantile(p, 5.0) / alphabet._t5_tail_quantile(p) - 1) < 1e-13
    # The density can underflow while the upper tail still fits in float64.
    with mpmath.workdps(50):
        nu = mpmath.mpf(2.0001)
        t = mpmath.mpf(alphabet._t_tail_quantile(1e-300, float(nu)))
        p = mpmath.betainc(nu / 2, 0.5, 0, nu / (nu + t * t), regularized=True) / 2
        assert abs(p / 1e-300 - 1) < 1e-12
    assert alphabet._t_upper_tail(1e300, 2.0001) == 0.0
    assert alphabet._t_upper_tail(1e300, 1e300) == 0.0


def test_window_source_arguments():
    with pytest.raises(GrammarError, match="window_source_kurtosis_threshold"):
        encode_module._validate_window_source_kurtosis_threshold(10**309, "auto_student_t5")
    for nu in (2, 1.5, math.nan, math.inf, -math.inf, True, "3", 10**309):
        with pytest.raises(GrammarError, match="nu"):
            alphabet.student_t_source(1, nu)
    for sample in (alphabet.laplace_source, lambda n, sigma: alphabet.student_t_source(n, 3, sigma)):
        for count in (-1, 0, True, 1.5, None):
            with pytest.raises(GrammarError, match="count"):
                sample(count, 1)
        for sigma in (-1, 0, True, math.nan, math.inf, -math.inf, "1", 10**309):
            with pytest.raises(GrammarError, match="sigma"):
                sample(1, sigma)


def test_window_source_grammar():
    validate = encode_module.validate_window_source
    for raw, expected in (
        ("student_t:5", "student_t5"), ("student_t:5.0", "student_t5"), ("student_t:3.0", "student_t:3"),
        ("student_t:2.50", "student_t:2.5"), ("student_t:1e16", "student_t:1e+16"),
        ("auto:gaussian,student_t:5", "auto_student_t5"),
        ("auto:gaussian,student_t:3,student_t:5,laplace", "auto:gaussian,student_t:3,student_t5,laplace"),
    ):
        assert validate(raw, allow_auto=True) == validate(expected, allow_auto=True) == expected
        if raw.startswith("auto:"):
            with pytest.raises(GrammarError, match="window_source"):
                validate(raw)
    eight = "auto:" + ",".join(f"student_t:{i}" for i in range(6, 14))
    assert len(encode_module.window_source_candidates(eight)) == 8
    for bad in (None, True, 5, " gaussian", "auto:", "auto:gaussian", "auto:gaussian,",
                "auto:gaussian,auto_student_t5", "auto:gaussian,auto:laplace,student_t5", "auto:gaussian, gaussian",
                "auto:gaussian,gaussian", "auto:student_t5,student_t:5", "auto:student_t:3,student_t:3.0",
                eight + ",laplace", *("student_t:" + s for s in
                ("", "2", "05", "+3", "3.", ".5", "inf", "nan", "3_0", "1e999", "3 ", " 3"))):
        with pytest.raises(GrammarError, match="window_source"):
            validate(bad, allow_auto=True)


def test_row_excess_kurtosis_reads_row_shape_and_not_row_scale():
    gaussian, heavy = _weight(64, 512, seed=1), _weight(64, 512, df=5, seed=2)
    k_gaussian, k_heavy = row_excess_kurtosis(gaussian), row_excess_kurtosis(heavy)
    # Six sampling standard deviations of n Gaussian draws' excess kurtosis.
    assert abs(k_gaussian) < 6 * math.sqrt(24 / gaussian.numel())
    assert k_heavy > DEFAULT_STUDENT_T5_KURTOSIS_THRESHOLD
    # A few float32 roundings in each z, raised to the fourth power.
    rowed = heavy * torch.logspace(-2, 2, 64)[:, None]
    assert row_excess_kurtosis(rowed) == pytest.approx(k_heavy, rel=64 * EPS32)
    assert row_excess_kurtosis(torch.cat([heavy, torch.zeros(8, 512)])) == k_heavy
    assert row_excess_kurtosis(torch.zeros(4, 8)) == 0.0
    assert row_excess_kurtosis(torch.zeros(4, 0)) == 0.0
    assert row_excess_kurtosis(torch.ones(4, 8)) == 0.0


# ------------------------------------------------------------------- table


def test_window_table_refuses_a_source_it_cannot_build_by_name():
    for flag in (True, False):
        with pytest.raises(GrammarError, match="sigma"):
            window_table(E4M3_GRID, 8, sigma=flag)
        with pytest.raises(GrammarError, match="sigma"):
            window_table_reach(E4M3_GRID, 8, sigma=flag)
    with pytest.raises(GrammarError, match="GROUP_SCALED_SOURCE"):
        window_table(E4M3_GRID, 8, sigma=None, window_source="student_t5")
    for bad in ("auto_student_t5", "cauchy", None):
        with pytest.raises(GrammarError, match="window_source"):
            window_table(E4M3_GRID, 8, sigma=1.0, window_source=bad)
        with pytest.raises(GrammarError, match="window_source"):
            window_table_reach(E4M3_GRID, 8, sigma=1.0, window_source=bad)


@pytest.mark.parametrize("model", ["student_t5", "student_t:3", "laplace"])
def test_student_t5_initial_row_scale_reads_the_dense_shoulder_not_the_peak(model):
    sigma = 1.0
    student = dict(sigma=sigma, window_source=model)
    codes = window_table(BF16_GRID, 14, **student)
    reach = window_table_reach(BF16_GRID, 14, **student)
    if model == "student_t5":
        assert reach.requested == float(torch.tensor(student_t5_source(1 << 14, sigma)).abs().max())
    shoulder = _student_t5_init_reach(BF16_GRID, codes)
    assert 0 < shoulder < reach.realised
    gaussian_peak = window_table_reach(BF16_GRID, 14, sigma=sigma).realised

    rows, cols = 8, 64
    w = _weight(rows, cols, seed=5)
    rms0 = float(w[0].square().mean().sqrt())
    w[0, 5] = 7.0 * rms0
    rms0, amax0 = float(w[0].square().mean().sqrt()), float(w[0].abs().max())
    # The fixture's outlier row is inside the table peak at its RMS start,
    # so only the shoulder raises it.
    assert amax0 / reach.realised < rms0 / sigma < amax0 / shoulder
    rates = (3,) * cols
    common = dict(body=WINDOW, window_bits=14, scale_plane=CHANNEL, channel_sigma=sigma, scale_refit=0,
                  completion=0)
    row_scale = {}
    for source in ("gaussian", model):
        unit = encode_unit(w, BF16_GRID, rates, CODE, window_source=source, **common)
        row_scale[source] = channel_scale_field(unit.scale_rows, unit.scale_global, rows, cols)[:, 0]
    assert float(row_scale[model][0]) * shoulder >= amax0
    assert float(row_scale[model][0]) > rms0 / sigma
    # The Gaussian table's row scale still starts from its realised peak.
    start = initial_channel_scale(w, sigma, gaussian_peak)
    assert torch.equal(row_scale["gaussian"], channel_scale_field(start[0], start[2], rows, cols)[:, 0])


@pytest.mark.parametrize("plane", [CHANNEL, MX], ids=["channel", "mx-window-sigma"])
def test_student_t5_table_rides_the_alphabet_plane_and_gaussian_bytes_do_not_move(plane):
    w = _weight(32, 128, df=5, seed=3)
    sigma = default_channel_sigma(E4M3_GRID)
    common = dict(stamp=lambda: None, grid=E4M3_GRID, q256=768, body=WINDOW, window_bits=8,
                  scale_plane=plane, scale_refit=0)
    if plane is MX:
        common["window_sigma"] = sigma
    before = encode_linear_planes(w, **common)
    explicit = encode_linear_planes(w, window_source="gaussian", **common)
    # verify=True: the Student-t bytes decode to the encoder's reconstruction.
    student = encode_linear_planes(w, window_source="student_t5", **common)
    after = encode_linear_planes(w, **common)
    assert before[0].blob == explicit[0].blob == after[0].blob
    assert student[0].blob != before[0].blob
    # The planes keep their size; only the manifest grows, by the minor-11 source record (#3178).
    from tessera.container import parse

    plain, named = parse(before[0].blob), parse(student[0].blob)
    assert len(named.plane_region) == len(plain.plane_region) and student[0].exact_bytes == before[0].exact_bytes
    assert (student[0].blob[10], named.manifest.reach.window_source) == (11, "student_t5")
    assert getattr(plain.manifest.reach, "window_source", None) is None
    table = window_table(E4M3_GRID, 8, sigma=sigma, seed=student[1].window_seed,
                         half=32 if plane is MX else 16, window_source="student_t5")
    assert torch.equal(parse_unit_artifact(student[0].blob).unit.window_codes, table)
    assert not torch.equal(parse_unit_artifact(before[0].blob).unit.window_codes, table)


def test_student_t5_refuses_a_unit_without_a_sigma_and_auto_encodes_it_gaussian():
    heavy = _weight(32, 128, df=5, seed=4)
    assert row_excess_kurtosis(heavy) > DEFAULT_STUDENT_T5_KURTOSIS_THRESHOLD
    tcq = dict(scale_plane=CHANNEL, completion=0)
    with pytest.raises(GrammarError, match="student_t5"):
        encode_unit(heavy, K2, (7,) * 128, CODE, span=2, window_source="student_t5", **tcq)
    lut = dict(body=WINDOW, window_bits=9, scale_plane=LUT, scale_refit=0)
    with pytest.raises(GrammarError, match="student_t5"):
        encode_unit(heavy, K2, (5,) * 128, CODE, window_source="student_t5", **lut)
    gaussian = _blob(encode_unit(heavy, K2, (5,) * 128, CODE, **lut), K2, 5)
    auto = _blob(encode_unit(heavy, K2, (5,) * 128, CODE, window_source="auto_student_t5", **lut), K2, 5)
    assert auto == gaussian
    for bad in (math.nan, math.inf, True, "0.5"):
        with pytest.raises(GrammarError, match="window_source_kurtosis_threshold"):
            encode_unit(heavy, E4M3_GRID, (3,) * 128, CODE, window_source="auto_student_t5",
                        window_source_kurtosis_threshold=bad, scale_refit=0, **E4M3_UNIT)
    with pytest.raises(GrammarError, match="window_source"):
        encode_unit(heavy, E4M3_GRID, (3,) * 128, CODE, window_source="cauchy", scale_refit=0, **E4M3_UNIT)


# --------------------------------------------------------------- selection


def test_window_source_aliases_and_sigma_requirement():
    w = _weight(16, 128, df=3)
    for raw, alias in (("student_t:5", "student_t5"), ("auto:gaussian,student_t:5", "auto_student_t5")):
        blobs = [_blob(encode_unit(w, E4M3_GRID, (3,) * 128, CODE, window_source=s, scale_refit=0, **E4M3_UNIT),
                       E4M3_GRID, 3) for s in (raw, alias)]
        assert blobs[0] == blobs[1]
    table = encode_module._window_table_and_reach_cached
    window_table(E4M3_GRID, 8, sigma=1.0, window_source="student_t5")
    misses = table.cache_info().misses
    window_table(E4M3_GRID, 8, sigma=1.0, window_source="student_t:5")
    assert table.cache_info().misses == misses
    for rate, opts in ((7, dict(scale_plane=CHANNEL, span=2, completion=0)),
                       (5, dict(body=WINDOW, window_bits=9, scale_plane=LUT))):
        forest = {rate: alphabet.build_forest(rate, grid=K2)} if rate == 7 else K2

        def blob(source, threshold=None):
            return _blob(encode_unit(w, forest, (rate,) * 128, CODE, scale_refit=0, window_source=source,
                                     window_source_kurtosis_threshold=threshold, **opts), forest, rate)

        with pytest.raises(GrammarError, match="sigma"):
            blob("auto:student_t:3,laplace")
        assert blob("auto:gaussian,student_t:3,laplace", -2.5) == blob("gaussian")
        with pytest.raises(GrammarError, match="window_source_kurtosis_threshold"):
            blob("gaussian", 0.5)


def test_window_source_selection_and_verification_scales():
    weights = [_weight(32, 128, df=df, seed=7) for df in (3, None, 5)]
    sources = ("gaussian", "student_t:3", "laplace")

    def batch(ws, source, threshold=None, **options):
        scales = []
        units = encode_units(ws, E4M3_GRID, (3,) * 128, CODE, window_source=source, scale_refit=0, **options,
                             window_source_kurtosis_threshold=threshold, _verification_scales=scales, **E4M3_UNIT)
        assert len(units) == len(scales) == len(ws)
        return [(_blob(u, E4M3_GRID, 3), scale, repeat) for u, (scale, repeat) in zip(units, scales)]

    concrete = [batch(weights, source) for source in sources]
    auto = batch(weights, "auto:" + ",".join(sources))
    for i, w in enumerate(weights):
        choices = [items[i] for items in concrete]
        winner = min(choices, key=lambda item: _source_loss(w, item[0], None, torch.ones(32))) if (
            row_excess_kurtosis(w) > 0.5) else choices[0]
        assert auto[i][0] == winner[0] and auto[i][2] == winner[2]
        assert torch.equal(auto[i][1], winner[1])

    # At one E4M3 subnormal step of spread, all three tables have zero-cost paths.
    def tied(source, threshold=None):
        blob = batch([torch.zeros_like(weights[0])], source, threshold, window_sigma=E4M3_GRID.values[1])[0][0]
        assert not read_unit_artifact(blob).count_nonzero()
        return blob

    first = tied("student_t:3")
    assert first != tied("gaussian")
    for policy, base in (("auto:student_t:3,gaussian", "gaussian"), ("auto:student_t:3,laplace", "student_t:3")):
        assert tied(policy, 0) == tied(base)
        assert tied(policy, -1) == first


def test_auto_keeps_the_table_whose_decoded_bytes_score_lower():
    rows, cols = 32, 128
    metric, row_weight = _hessian(cols, seed=9), _row_weight(rows)
    common = dict(scale_refit=2, refit_metric=metric, row_weight=row_weight, **E4M3_UNIT)
    outcomes = set()
    # Heavy rows pass the screen; Gaussian rows are sent through it by a threshold below
    # every excess kurtosis (which is at least -2).
    for df, threshold in ((5, DEFAULT_STUDENT_T5_KURTOSIS_THRESHOLD), (None, -2.5)):
        w = _weight(rows, cols, df=df, seed=7)
        assert row_excess_kurtosis(w) > threshold
        blobs = {source: _blob(encode_unit(w, E4M3_GRID, (3,) * cols, CODE, window_source=source, **common),
                               E4M3_GRID, 3)
                 for source in ("gaussian", "student_t5")}
        # Only a non-Gaussian table names its source, at minor 11 (#3178).
        assert {source: blob[10] for source, blob in blobs.items()} == {"gaussian": 7, "student_t5": 11}
        losses = {source: _source_loss(w, blob, metric, row_weight) for source, blob in blobs.items()}
        winner = "student_t5" if losses["student_t5"] < losses["gaussian"] else "gaussian"
        auto = encode_unit(w, E4M3_GRID, (3,) * cols, CODE, window_source="auto_student_t5",
                           window_source_kurtosis_threshold=threshold, **common)
        assert _blob(auto, E4M3_GRID, 3) == blobs[winner], (df, losses)
        outcomes.add(winner)
    assert outcomes == {"gaussian", "student_t5"}


def test_power_of_two_scaling_moves_neither_the_screen_nor_the_choice():
    rows, cols = 32, 128
    # The heavy unit of the test above, which keeps the Student-t table there.
    w = _weight(rows, cols, df=5, seed=7)
    # Up: every row's peak squared overflows float32.  Down: the small squares are subnormal.
    up = 2.0 ** (65 - math.frexp(float(w.abs().amax(dim=1).min()))[1])
    down = 2.0 ** (-59 - math.frexp(float(w.abs().max()))[1])
    assert float((w * up).abs().max()) < torch.finfo(torch.float32).max
    k = row_excess_kurtosis(w)
    assert k > DEFAULT_STUDENT_T5_KURTOSIS_THRESHOLD
    assert row_excess_kurtosis(w * up) == k == row_excess_kurtosis(w * down)
    common = dict(scale_refit=2, refit_metric=_hessian(cols, seed=9), row_weight=_row_weight(rows),
                  window_source="auto_student_t5", **E4M3_UNIT)
    student = window_table(E4M3_GRID, 8, sigma=default_channel_sigma(E4M3_GRID), window_source="student_t5")
    for scale in (1.0, up, down):
        unit = encode_unit(w * scale, E4M3_GRID, (3,) * cols, CODE, **common)
        assert torch.equal(unit.window_codes, student), scale


def test_auto_screen_alone_keeps_the_second_encode_away(monkeypatch):
    def refuse(count, sigma):
        raise AssertionError("the screen let a Student-t table be built")

    monkeypatch.setattr(encode_module, "STUDENT_T5_SOURCE", refuse)
    w = _weight(32, 128, seed=8)
    assert row_excess_kurtosis(w) <= DEFAULT_STUDENT_T5_KURTOSIS_THRESHOLD
    # A seed no other test builds, so no cached table can stand in for the source.
    common = dict(window_seed=4099, scale_refit=0, **E4M3_UNIT)
    gaussian = _blob(encode_unit(w, E4M3_GRID, (3,) * 128, CODE, **common), E4M3_GRID, 3)
    auto = encode_unit(w, E4M3_GRID, (3,) * 128, CODE, window_source="auto_student_t5", **common)
    assert _blob(auto, E4M3_GRID, 3) == gaussian
    # The positive control: the same unit past the screen reaches the patched source.
    with pytest.raises(AssertionError, match="screen"):
        encode_unit(w, E4M3_GRID, (3,) * 128, CODE, window_source="auto_student_t5",
                    window_source_kurtosis_threshold=-2.5, **common)


def test_auto_batch_keeps_each_units_lower_scoring_table_and_verifies():
    rows, cols = 32, 128
    # Unit 0 is the heavy unit of the test above, which keeps the Student-t table there.
    weights = [_weight(rows, cols, df=5, seed=7), _weight(rows, cols, seed=12),
               _weight(rows, cols, df=3, seed=13), _weight(rows, cols, seed=14)]
    metric, row_weight = _hessian(cols, seed=9), _row_weight(rows)
    common = dict(stamp=lambda: None, grid=E4M3_GRID, q256=768, body=WINDOW, window_bits=8, window_seed=0,
                  scale_plane=CHANNEL, scale_refit=2, trellis_weighting="none")
    # verify=True reads every blob back against the scales of the encode it kept.
    batch = encode_linears_planes(weights, refit_metric=[metric] * 4, row_weight=[row_weight] * 4,
                                  window_source="auto_student_t5", **common)
    kept = []
    for w, (exported, _, _) in zip(weights, batch):
        alone = {source: encode_linear_planes(w, refit_metric=metric, row_weight=row_weight,
                                              window_source=source, **common)[0].blob
                 for source in ("gaussian", "student_t5", "auto_student_t5")}
        losses = {source: _source_loss(w, alone[source], metric, row_weight) for source in ("gaussian", "student_t5")}
        screened = row_excess_kurtosis(w) > DEFAULT_STUDENT_T5_KURTOSIS_THRESHOLD
        winner = "student_t5" if screened and losses["student_t5"] < losses["gaussian"] else "gaussian"
        assert exported.blob == alone["auto_student_t5"] == alone[winner], (screened, losses)
        kept.append(winner)
    assert set(kept) == {"gaussian", "student_t5"}, kept


@pytest.mark.parametrize("source", ["gaussian", "student_t5"])
@pytest.mark.parametrize("case", ["channel-full", "channel-diagonal", "channel-plain", "channel-rotated-full",
                                  "lut-rotated-diagonals-full", "lut-rotated-diagonals-plain"])
def test_encoder_objective_is_the_source_loss_of_the_decoded_bytes(case, source):
    rows, cols = 32, 128
    w = _weight(rows, cols, df=5, seed=15)
    H, row_weight = _hessian(cols, seed=16), _row_weight(rows)
    rotated = "rotated" in case
    rotation = RotationState.R_IN_ONLY if rotated else RotationState.NONE
    diagonals = fit_diagonals(apply_rotation(w, rotation)[0]) if "diagonals" in case else None
    oracle_metric = None if case.endswith("plain") else H.diagonal() if case.endswith("diagonal") else H
    metric = oracle_metric
    if oracle_metric is not None and (rotated or diagonals is not None):
        metric = transport_metric(H, rotation, diagonals=diagonals)
    if case.startswith("lut"):
        grid, rate, unit = K2, 5, dict(body=WINDOW, window_bits=9, scale_plane=LUT, window_sigma=2.0)
    else:
        grid, rate, unit = E4M3_GRID, 3, E4M3_UNIT
    sink = []
    encoded = encode_units(
        [w], grid, (rate,) * cols, CODE, rotation=rotation, diagonals=[diagonals], scale_refit=2,
        refit_metric=[metric], row_weight=[row_weight], window_source=source, _objectives=[sink], **unit,
    )[0]
    blob = _blob(encoded, grid, rate)
    objective = float(sink[0])
    assert objective == pytest.approx(_source_loss(w, blob, oracle_metric, row_weight), rel=LOSS_RTOL)
    # Negative controls: dropping the row weight, or reading the working metric
    # against source coordinates, moves the loss far past the tolerance.
    assert objective != pytest.approx(_source_loss(w, blob, oracle_metric, torch.ones(rows)), rel=LOSS_RTOL)
    if metric is not oracle_metric:
        assert objective != pytest.approx(_source_loss(w, blob, metric, row_weight), rel=LOSS_RTOL)


# ----------------------------------------------------------- rate schedule


def test_rate_schedule_bresenham_skips_the_importance_placement():
    rows, cols, q256 = 8, 64, 832
    g = torch.Generator().manual_seed(21)
    w = torch.randn(rows, cols, generator=g) * 0.05
    hot = [j for j in range(cols) if j % 32 < 8]
    w[:, hot] *= 2.0
    x = torch.randn(4 * cols, cols, generator=g)
    x[:, hot] *= 6.0
    h = (x.T @ x) / x.shape[0]
    provenance = {"text_sha256": "0" * 64, "fit_tokens": 256, "fit_ids_sha256": "1" * 64}
    kw = ActivationSource({"u": h}, provenance, ldlq_block=32, refit_objective="plain").for_unit("u.weight", cols, scale_plane=CHANNEL)
    common = dict(stamp=lambda: None, grid=E4M3_GRID, q256=q256, scale_refit=0, **E4M3_UNIT, **kw)
    canonical = bresenham_rate_schedule(Fraction(q256, 256), cols, cap=body_rate_cap(WINDOW, E4M3_GRID))
    assert encode_linear_planes(w, **common)[1].rates != canonical
    assert encode_linear_planes(w, rate_schedule="bresenham", **common)[1].rates == canonical
    with pytest.raises(GrammarError, match="rate_schedule"):
        encode_linear_planes(w, rate_schedule="even", **common)
    with pytest.raises(GrammarError, match="column_importance"):
        encode_linear_planes(w, rate_schedule="bresenham", column_importance=object(), **common)
