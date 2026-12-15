"""LDLQ and the metric-aware refit on the LUT plane -- the 4-bit route's wire.

The FP8 route got both levers first because its CHANNEL plane has no column
axis.  ``encode_unit`` refused them under a block plane on the reasoning that
the plane's within-row column spans "would have to be scheduled with the
blocks".  They do not: the plane is read once per pass, before the block loop,
and refit once after it, so the schedule and the plane never interleave.  This
file is the evidence for that, on the two bodies the E2M1x2 grid ships:

* the **TCQ cap wire** (``q256 = 896``, span 2, LUT16) -- the 4.0 bpp wire; and
* the **sub-cap window body** (``q256 < 896``, L=12, LUT16).

and for the block-scale refit's closed form: that it is the plain refit when
the metric is the identity, the diagonal form when the metric is diagonal, and
that on a Hessian with real off-block coupling it *moves* and *lowers the
metric's own error* -- the last because a Jacobi step that the monotone guard
rejects every pass would leave the arm encoding identically to LDLQ alone and
raise nothing.
"""
import pytest
import torch

from tessera.alphabet import E2M1_GRID, tuple_grid
from tessera.compensate import (block_ldl, block_penalty, choose_ldl_block,
                                regularize_hessian)
from tessera.encode import _lut_values, _refit_scales_lut
from tessera.errors import GrammarError
from tessera.export import (
    DEFAULT_CODE, DEFAULT_HALF, encode_linear, encode_linear_planes,
    tcq_cap_q256, wire_recipe)
from tessera.manifest import BodyKind, ScalePlaneKind

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the Viterbi is CUDA")

K2 = tuple_grid(E2M1_GRID, 2)
CAP = tcq_cap_q256(K2)          # 896: the 4.0 bpp wire
SUBCAP = 768                    # the window body's range
ROWS, COLS = 64, 256


def _weights(seed=0, rows=ROWS, cols=COLS, device="cuda"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(rows, cols, generator=g) * 0.02).to(
        device=device, dtype=torch.float32).contiguous()


def _hessian(cols=COLS, seed=1, device="cuda", coupling=1.0):
    """A PSD input Hessian with genuine off-BLOCK structure.

    A block-diagonal H would make the coordinate step exact and prove nothing
    about the guard, so the mixing matrix is dense and a few columns are made
    loud, which is the shape a real activation Hessian has.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(4 * cols, cols, generator=g)
    mix = torch.eye(cols) + coupling * torch.randn(cols, cols, generator=g) / cols ** 0.5
    x = x @ mix
    x[:, ::29] *= 5.0
    return ((x.T @ x) / x.shape[0]).to(device=device, dtype=torch.float32)


def _encode(w, q256, **kw):
    """The unit ``wire_recipe(E2M1x2, q256)`` resolves to.

    Through ``encode_linear_planes`` rather than ``encode_unit`` because the
    TCQ body needs its anchor forests built for the rung, and the point of
    these arms is the wire the exporter writes, not a hand-assembled one.
    """
    return encode_linear_planes(
        w.bfloat16(), grid=K2, q256=q256, name="u", verify=False, **kw)[1]


# --------------------------------------------------------------------------
# LDLQ is a schedule, not a second encoder -- on the block plane too.
# --------------------------------------------------------------------------


@cuda
@pytest.mark.parametrize("q256", [CAP, SUBCAP])
@pytest.mark.parametrize("block", [4, 32, 64, 128])
def test_identity_factor_is_the_plain_pass_on_the_lut_plane(q256, block):
    """A factor with no off-diagonal blocks compensates nothing, so it must
    encode bit for bit what the ordinary whole-matrix pass encodes -- codes,
    scale table, indices and the reported sse.

    The 4 is below this plane's ``DEFAULT_HALF`` scale group and is here on
    purpose (tessera#95): the plane is read once per pass before the block
    loop and refit once after it, so a block narrower than a scale group
    still quantises against exactly the plane the whole-matrix pass uses.
    """
    w = _weights()
    plain = _encode(w, q256, scale_refit=4)
    eye = torch.eye(COLS, device=w.device)
    same = _encode(w, q256, scale_refit=4, ldl=eye, ldl_block=block)
    assert torch.equal(plain.codes, same.codes)
    assert torch.equal(plain.scale_lut, same.scale_lut)
    assert torch.equal(plain.scale_refine, same.scale_refine)
    assert plain.scale_global == same.scale_global
    assert plain.sse == same.sse


@cuda
@pytest.mark.parametrize("q256", [CAP, SUBCAP])
def test_ldlq_moves_the_encode_and_keeps_the_wire(q256):
    """A real Hessian changes the codes, and the unit still serialises."""
    w = _weights(seed=5)
    L = block_ldl(regularize_hessian(_hessian(), sigma_reg=1.0), 32)
    plain = _encode(w, q256, scale_refit=4)
    ldlq = _encode(w, q256, scale_refit=4, ldl=L, ldl_block=32)
    assert not torch.equal(plain.codes, ldlq.codes)
    assert plain.codes.shape == ldlq.codes.shape
    assert plain.scale_refine.shape == ldlq.scale_refine.shape
    assert plain.scale_lut.numel() == ldlq.scale_lut.numel()
    again = _encode(w, q256, scale_refit=4, ldl=L, ldl_block=32)
    assert torch.equal(ldlq.codes, again.codes)          # deterministic


@cuda
@pytest.mark.parametrize("q256", [CAP, SUBCAP])
def test_a_block_below_the_planes_scale_group_is_one_this_path_can_choose(q256):
    """The production path's floor is 1, and the chooser can be told so.

    ``choose_ldl_block`` prices the block from the unit's own Hessian; on this
    path the caller passes ``floor=1`` because ``encode_unit`` shares one
    scale plane across every block.  The block that comes back is below the
    plane's own scale group, and this plane encodes it -- which is the whole
    of what tessera#95 restores.  ``compensate.compensated_targets`` is the
    caller that does have a scale-group floor; see ``test_compensate.py``.
    """
    w = _weights(seed=7)
    H = regularize_hessian(_hessian(seed=7), sigma_reg=1.0)
    b = choose_ldl_block(H, max_penalty=block_penalty(H, 4), floor=1)
    assert b < DEFAULT_HALF                      # below the plane's scale group
    ldlq = _encode(w, q256, scale_refit=4, ldl=block_ldl(H, b), ldl_block=b)
    plain = _encode(w, q256, scale_refit=4)
    assert ldlq.codes.shape == plain.codes.shape
    assert not torch.equal(ldlq.codes, plain.codes)   # it compensated something
    assert ldlq.scale_lut.numel() == plain.scale_lut.numel()   # same wire


@cuda
def test_the_block_size_guard_still_holds_under_a_block_plane():
    w = _weights(seed=3)
    H = regularize_hessian(_hessian(seed=3), sigma_reg=3.0)
    with pytest.raises(GrammarError, match="diagonal blocks are not the identity"):
        _encode(w, CAP, scale_refit=4, ldl=block_ldl(H, 32), ldl_block=64)
    with pytest.raises(GrammarError, match="not a multiple of the LDLQ block"):
        _encode(w, CAP, scale_refit=4, ldl=block_ldl(H, 64), ldl_block=96)
    _encode(w, CAP, scale_refit=4, ldl=block_ldl(H, 64), ldl_block=64)


# --------------------------------------------------------------------------
# The block-scale refit's closed form.
# --------------------------------------------------------------------------


def _lut_fixture(seed=0, rows=12, cols=64, half=16, device="cpu"):
    """A LUT plane and codes to refit it against, without running a trellis."""
    g = torch.Generator().manual_seed(seed)
    work = (torch.randn(rows, cols, generator=g) * 0.02).to(device)
    units = torch.randint(-6, 7, (rows, cols), generator=g).float().to(device)
    from tessera.encode import _pack_scales_lut
    table, index, effective, glob = _pack_scales_lut(work, half, peak=6.0)
    return work, units, half, table.to(device), index.to(device), effective.to(device), glob


def _cost(work, units, effective, half, M):
    e = work - effective.reshape(work.shape[0], -1).repeat_interleave(half, dim=1) * units
    return float(((e @ M) * e).sum())


@pytest.mark.parametrize("metric", ["hessian", None])
def test_the_shared_table_fit_reads_the_output_row_weights(metric):
    """tessera#231: under segment-2a diagonals the source output loss weights
    row ``r``'s working-coordinate quadratic by ``sv_r^2``.  Every per-row
    decision cancels the factor, but the sixteen-entry table is SHARED across
    rows, so the fit and the candidate comparison must read the weights --
    otherwise the plane is chosen for the balanced coordinates, not the
    objective.

    tessera#2909 puts the output Fisher weight on the same argument, and the
    plain refit (no metric) now reads it too.  Pre-fix the plain arm raised
    ``GrammarError: row_weight carries the metric-aware refit's source-basis
    sv^2 factors``."""
    rows = 12
    work, units, half, table, index, eff, glob = _lut_fixture(
        seed=21, rows=rows, cols=256)
    H = (_hessian(cols=256, seed=21, device="cpu", coupling=4.0) if metric
         else torch.eye(256))
    metric = H if metric else None
    rw = torch.ones(rows)
    rw[:2] = 1e4                    # two rows dominate the true objective
    plain = _refit_scales_lut(work, units, half, table, index, eff, glob,
                              metric=metric)
    weighted = _refit_scales_lut(work, units, half, table, index, eff, glob,
                                 metric=metric, row_weight=rw)

    def weighted_cost(effective):
        e = work - effective.reshape(rows, -1).repeat_interleave(
            half, dim=1) * units
        return float((((e @ H) * e) * rw[:, None]).sum())

    assert not torch.equal(weighted[2], plain[2])
    assert weighted_cost(weighted[2]) < weighted_cost(plain[2])


def test_encode_unit_weights_the_shared_fit_by_the_diagonal_rows(monkeypatch):
    """The plumbing half of the claim above: with fitted diagonals and a
    metric, ``encode_unit`` hands ``sv^2`` to the LUT refit; without
    diagonals it hands nothing and the refit is byte for byte what it was."""
    import tessera.encode as encode_mod
    from tessera.alphabet import build_forest
    from tessera.encode import encode_unit
    from tessera.trellis import ConvCode

    seen = []
    real = encode_mod._refit_scales_lut

    def spy(*args, **kw):
        seen.append(kw.get("row_weight"))
        return real(*args, **kw)

    monkeypatch.setattr(encode_mod, "_refit_scales_lut", spy)
    forest = build_forest(3, grid=E2M1_GRID)
    code = ConvCode(memory=6)
    g = torch.Generator().manual_seed(9)
    w = torch.randn(16, 64, generator=g) * 0.02
    w[3, :] *= 7.0                      # a loud row, so sv is not uniform
    x = torch.randn(256, 64, generator=g)
    H = (x.T @ x) / 256
    unit = encode_unit(w, forest, (3,) * 64, code, scale_plane=ScalePlaneKind.LUT,
                       with_diagonals=True, refit_metric=H, scale_refit=1)
    assert seen and seen[-1] is not None
    assert torch.allclose(seen[-1], unit.diagonals.sv.float().pow(2))
    seen.clear()
    encode_unit(w, forest, (3,) * 64, code, scale_plane=ScalePlaneKind.LUT,
                refit_metric=H, scale_refit=1)
    assert seen and seen[-1] is None
    # Regularise the source Fisher weights before the change of basis.
    rw = torch.linspace(0.5, 4.0, 16)
    for diagonals, metric in ((True, H), (True, None), (False, None)):
        seen.clear()
        unit = encode_unit(w, forest, (3,) * 64, code, scale_plane=ScalePlaneKind.LUT,
                           with_diagonals=diagonals, refit_metric=metric, scale_refit=1,
                           row_weight=rw)
        sv2 = unit.diagonals.sv.double().pow(2) if diagonals else 1.0
        expected = (3 * rw.double() + rw.double().mean()) * sv2
        expected /= expected.max()
        assert seen and seen[-1].dtype == torch.float32 and seen[-1].max() == 1
        assert torch.allclose(seen[-1].double(), expected, rtol=2 ** -23, atol=0)
    rw = torch.full((32,), 1e-35, dtype=torch.float64)
    rw[0] = 1e300
    encode_unit(w.repeat(2, 1), forest, (3,) * 64, code, scale_plane=ScalePlaneKind.LUT,
                scale_refit=1, row_weight=rw)
    assert seen[-1].tolist() == [1.] + [1 / 64] * 31


def test_a_row_weighted_plain_refit_refuses_a_half_across_two_rows():
    """One factor per half needs each half inside one row; a flat reshape
    across rows would weight a straddling half by neither row."""
    work, units, half, table, index, eff, glob = _lut_fixture(seed=3, rows=4, cols=24)
    with pytest.raises(GrammarError, match="not a multiple of 16"):
        _refit_scales_lut(work, units, half, table, index, eff, glob,
                          row_weight=torch.linspace(1, 2, 4))


def test_an_identity_metric_is_the_plain_refit():
    """The derivation's own claim: at ``H = I`` the cross-block terms vanish
    because blocks have disjoint support, and ``s* = <w,u>/<u,u>`` again."""
    work, units, half, table, index, eff, glob = _lut_fixture()
    plain = _refit_scales_lut(work, units, half, table, index, eff, glob)
    eye = torch.eye(work.shape[1])
    metric = _refit_scales_lut(work, units, half, table, index, eff, glob, metric=eye)
    assert torch.equal(plain[0], metric[0])
    assert torch.equal(plain[1], metric[1])
    assert torch.allclose(plain[2], metric[2], rtol=1e-6, atol=0)


def test_a_diagonal_metric_is_the_full_form_with_a_diagonal_hessian():
    work, units, half, table, index, eff, glob = _lut_fixture(seed=2)
    h = torch.rand(work.shape[1]) + 0.1
    a = _refit_scales_lut(work, units, half, table, index, eff, glob, metric=h)
    b = _refit_scales_lut(work, units, half, table, index, eff, glob, metric=torch.diag(h))
    assert torch.equal(a[1], b[1])
    assert torch.allclose(a[2], b[2], rtol=1e-5, atol=0)


def test_the_metric_refit_moves_scales_and_lowers_the_metric_cost():
    """The no-op this test exists to catch: a Jacobi step that the monotone
    guard rejects on every pass leaves the metric arm encoding *identically* to
    the arm without it, and raises nothing.  So assert both halves -- scales
    move, and the metric's own error strictly falls."""
    work, units, half, table, index, eff, glob = _lut_fixture(seed=4, cols=128)
    H = _hessian(cols=128, seed=4, device="cpu")
    before = _cost(work, units, eff, half, H)
    _, new_index, new_eff = _refit_scales_lut(
        work, units, half, table, index, eff, glob, metric=H)
    assert not torch.equal(new_index, index), "no scale moved: the guard rejected every step"
    assert _cost(work, units, new_eff, half, H) < before


def test_the_metric_refit_is_monotone_under_its_own_metric():
    """Whatever the metric, the plane never ends worse than it began under it:
    the plane the unit already has is one of the candidates."""
    work, units, half, table, index, eff, glob = _lut_fixture(seed=6, cols=128)
    h = torch.rand(128) + 0.05
    for metric in (h, _hessian(cols=128, seed=7, device="cpu"),
                   _hessian(cols=128, seed=8, device="cpu", coupling=4.0)):
        M = torch.diag(metric) if metric.ndim == 1 else metric
        _, _, new_eff = _refit_scales_lut(
            work, units, half, table, index, eff, glob, metric=metric)
        assert _cost(work, units, new_eff, half, M) <= _cost(work, units, eff, half, M) + 1e-9


def test_a_metric_refit_needs_its_blocks_inside_a_row():
    work, units, half, table, index, eff, glob = _lut_fixture(seed=9, rows=8, cols=64)
    with pytest.raises(GrammarError, match="within one row"):
        _refit_scales_lut(work, units, 24, table, index, eff, glob,
                          metric=torch.eye(64))


# --------------------------------------------------------------------------
# tessera#3149: the accept test between candidate planes.  A candidate's total
# ``sum A c^2 - 2 B c`` carries the dead constant ``-sum B^2 / A``, so a
# strictly better table whose gain is below one float32 ulp of that total read
# as equal -- or, summed in another order on another device, as worse.
# --------------------------------------------------------------------------

#: E4M3 scales.  Both tables hold every big block's scale and 2.0; only the
#: old one holds 1.0 and only the new one 1.125.
_OLD_LUT = (1.0, 2.0, 32.0, 40.0, 48.0, 56.0, 64.0, 72.0,
            80.0, 88.0, 96.0, 104.0, 112.0, 120.0, 128.0, 144.0)
_NEW_LUT = (1.125,) + _OLD_LUT[1:]
#: Per row: a big block whose target is a shared entry, then a small block.
#: The last small target is 2^-16 past the 1.0/1.125 midpoint, so the new
#: table is better there by exactly 2^-18 and equal on every other block.
_WITNESS_ROWS = ((32.0, 2.0), (40.0, 2.0), (48.0, 2.0), (56.0, 1.0625 + 2.0 ** -16))


def _witness(half, order):
    """One nonzero unit per block, so ``A = 1`` and ``B = target`` exactly in
    any summation order.  Returns the refit's inputs and its targets."""
    rows = [_WITNESS_ROWS[i] for i in order]
    work, units = torch.zeros(len(rows), 2 * half), torch.zeros(len(rows), 2 * half)
    for r, (big, small) in enumerate(rows):
        work[r, 0], work[r, half] = big, small
        units[r, 0] = units[r, half] = 1.0
    targets = [t for row in rows for t in row]
    landed = [_nearest_entry(t, _OLD_LUT) for t in targets]
    index = torch.tensor([_OLD_LUT.index(c) for c in landed], dtype=torch.uint8)
    return work, units, index, torch.tensor(landed), targets


def _nearest_entry(t, table):
    return min(table, key=lambda c: abs(c - t))


def _lut_bytes(table):
    return torch.tensor(table).to(torch.float8_e4m3fn).view(torch.uint8)


def _exact_cost(targets, table):
    """The plane's parabola in rational arithmetic: the oracle, not the code."""
    from fractions import Fraction

    total = Fraction(0)
    for t in map(Fraction, targets):
        c = Fraction(_nearest_entry(t, table))
        total += c * c - 2 * t * c
    return total


def _accept(work, units, half, index, eff, metric):
    """Run one refit with the fresh fit replaced by ``_NEW_LUT``.

    Sending the table through the step generator leaves the accept test the
    only policy under test; ``_fit_lut`` and its own cost are not involved.
    """
    from tessera.encode import _refit_scales_lut_steps

    h = None if metric == "plain" else torch.ones(work.shape[1])
    gen = _refit_scales_lut_steps(work, units, half, _lut_bytes(_OLD_LUT), index, eff, 1.0,
                                  metric=h)
    next(gen)
    with pytest.raises(StopIteration) as stop:
        gen.send((_lut_bytes(_NEW_LUT), torch.tensor(_NEW_LUT), 1.0))
    return stop.value.value


@pytest.mark.parametrize("metric", ["plain", "h^1"])
@pytest.mark.parametrize("half", [16, 32, 64, 128, 256])
def test_a_better_table_below_one_float32_ulp_of_the_total_is_taken(half, metric):
    """tessera#3149, mechanism (a).  The gain is exact and nonzero, and both
    float32 totals round to one value in every summation order, so the old
    strict ``new < old`` kept the worse table.  The factored float64 change
    of the one moved block sees it."""
    import math
    from fractions import Fraction

    work, units, index, eff, targets = _witness(half, range(len(_WITNESS_ROWS)))
    old, new = _exact_cost(targets, _OLD_LUT), _exact_cost(targets, _NEW_LUT)
    assert new - old == -Fraction(1, 2 ** 18)
    assert abs(new - old) < math.ulp(float(old)) * 2.0 ** 29 / 2, "not below float32's half ulp"
    t = torch.tensor(targets)
    totals = [(c * c - 2 * t * c).sum() for c in
              (torch.tensor([_nearest_entry(x, lut) for x in targets]) for lut in (_OLD_LUT, _NEW_LUT))]
    assert torch.equal(totals[0], totals[1]), "a float32 total can see this gain"

    got_bytes, _, got_eff = _accept(work, units, half, index, eff, metric)
    assert torch.equal(got_bytes, _lut_bytes(_NEW_LUT))
    assert got_eff.tolist() == [_nearest_entry(x, _NEW_LUT) for x in targets]


@pytest.mark.parametrize("metric", ["plain", "h^1"])
@pytest.mark.parametrize("half", [16, 32, 64, 128, 256])
def test_the_accept_decision_is_the_exact_one_in_every_block_order(half, metric):
    """tessera#3149, mechanism (b).  A device's reduction order is an order
    of the blocks; every order of the witness's rows must land on the plane
    the rational oracle picks, and the gain is held far above what a float64
    change can misjudge so the property is not luck."""
    import math
    from itertools import permutations

    for order in permutations(range(len(_WITNESS_ROWS))):
        work, units, index, eff, targets = _witness(half, order)
        old, new = _exact_cost(targets, _OLD_LUT), _exact_cost(targets, _NEW_LUT)
        assert abs(new - old) > 2.0 ** 20 * math.ulp(float(old))
        want = _NEW_LUT if new < old else _OLD_LUT
        got_bytes, _, got_eff = _accept(work, units, half, index, eff, metric)
        assert torch.equal(got_bytes, _lut_bytes(want)), order
        assert got_eff.tolist() == [_nearest_entry(x, want) for x in targets], order


@pytest.mark.parametrize("metric", ["plain", "h^1"])
def test_a_nan_change_never_takes_the_new_table(metric):
    """No mask hides a NaN: a block that keeps its scale still carries its
    ``A`` and ``B`` into the change, so a NaN there keeps the incumbent."""
    work, units, index, eff, _ = _witness(16, range(len(_WITNESS_ROWS)))
    units[0, 0] = float("nan")
    got_bytes, got_index, _ = _accept(work, units, 16, index, eff, metric)
    assert torch.equal(got_bytes, _lut_bytes(_OLD_LUT))
    assert torch.equal(got_index, index)


def test_the_fixed_sum_is_one_pairwise_tree_on_every_device():
    """The order is the declared tree and every add is an IEEE float64 add,
    so any device computes these exact floats: the oracle is plain Python."""
    import math

    from tessera import encode as enc

    def tree(xs):
        lanes = [0.0] * (1 << (max(len(xs), 1).bit_length() - 1))
        for i, x in enumerate(xs):
            lanes[i % len(lanes)] += x
        while len(lanes) > 1:
            lanes = [a + b for a, b in zip(lanes[:len(lanes) // 2], lanes[len(lanes) // 2:])]
        return lanes[0]

    g = torch.Generator().manual_seed(3149)
    for n in (0, 1, 2, 3, 5, 8, 127, 128, 129, 1000):
        x = torch.randn(n, generator=g, dtype=torch.float64) * 1e6
        got = enc._fixed_sum(x)
        assert got.dtype == torch.float64 and got.ndim == 0
        assert got.item() == tree(x.tolist()), n
    view = torch.randn(5, 3, generator=g, dtype=torch.float64).T
    kept = view.clone()
    assert enc._fixed_sum(view).item() == tree(view.reshape(-1).tolist())
    assert torch.equal(view, kept), "the sum wrote into its input"
    exact = torch.tensor([2.0 ** 53, 1.0, -(2.0 ** 53), 1.0], dtype=torch.float64)
    assert enc._fixed_sum(exact).item() == 2.0
    for poison in ([1.0, float("nan"), 2.0], [float("inf"), float("-inf")]):
        assert math.isnan(enc._fixed_sum(torch.tensor(poison, dtype=torch.float64)).item())


@pytest.mark.parametrize("site", ["pack", "plain", "h^1"])
@pytest.mark.parametrize("half", [16, 32, 64, 128, 256])
def test_the_per_block_sums_are_one_tree_on_every_device(half, site):
    """The fit's targets and weights rest on per-block sums -- the pack's
    energy, the refits' ``A`` and ``B``.  ``torch.sum`` orders them by device
    and CPU instruction set, so a CPU encode and a GPU encode differed there.
    Each sum must be the declared halving tree of float32 adds, read off the
    fit request the step yields."""
    from tessera.encode import _pack_scales_lut_steps, _refit_scales_lut_steps

    def tree(x):
        while x.shape[-1] > 1:
            x = x[..., :x.shape[-1] // 2] + x[..., x.shape[-1] // 2:]
        return x[..., 0]

    work, units, _, table, index, eff, glob = _lut_fixture(seed=half, rows=64, cols=2 * half, half=half)
    blocks = work.reshape(-1, half)
    if site == "pack":
        req = next(_pack_scales_lut_steps(work, half))
        assert torch.equal(req.weights, tree((blocks / req.targets[:, None]) ** 2))
        return
    h = torch.rand(2 * half, generator=torch.Generator().manual_seed(half)) + 0.1
    m = torch.ones_like(h) if site == "plain" else h
    U, M = units.reshape(-1, half), m.repeat(64).reshape(-1, half)
    A, B = tree(U * U * M), tree(blocks * U * M)
    req = next(_refit_scales_lut_steps(work, units, half, table, index, eff, glob,
                                       metric=None if site == "plain" else h))
    live = (A > 0) & (B > 0)
    assert int(live.sum()) > blocks.shape[0] // 4
    assert torch.equal(req.weights[live], A[live])
    assert torch.equal(req.targets[live], (B / A)[live])


# --------------------------------------------------------------------------
# End to end, through the exporter's own entry point.
# --------------------------------------------------------------------------


@cuda
@pytest.mark.parametrize("q256", [CAP, SUBCAP])
def test_both_levers_reach_the_bytes_on_the_four_bit_wire(q256):
    """Each lever alone, and the two together, must produce three encodings
    that differ from the baseline and from each other -- otherwise the arm is
    named after a setting that did nothing."""
    w = _weights(seed=8).bfloat16()
    H = _hessian(seed=8)
    L = block_ldl(regularize_hessian(H, sigma_reg=1.0), 32)
    base = encode_linear(w, grid=K2, q256=q256, name="x").blob
    ldlq = encode_linear(w, grid=K2, q256=q256, name="x", ldl=L, ldl_block=32).blob
    refit = encode_linear(w, grid=K2, q256=q256, name="x", refit_metric=H).blob
    both = encode_linear(w, grid=K2, q256=q256, name="x",
                         ldl=L, ldl_block=32, refit_metric=H).blob
    assert len({base, ldlq, refit, both}) == 4
    assert len(base) == len(ldlq) == len(refit) == len(both), "the wire is unchanged"


@cuda
def test_the_body_the_recipe_picks_is_the_body_measured():
    """The two arms above are the two bodies the grid ships, not one twice."""
    assert wire_recipe(K2, CAP).body is BodyKind.TCQ
    assert wire_recipe(K2, CAP).scale_plane is ScalePlaneKind.LUT
    assert wire_recipe(K2, SUBCAP).body is BodyKind.WINDOW
    assert wire_recipe(K2, SUBCAP).scale_plane is ScalePlaneKind.LUT


@cuda
def test_the_streaming_export_carries_a_hessian_onto_the_four_bit_wire(tmp_path):
    """``export_glm53_tessera.py``'s path, at its own grid.

    That driver streams shards through ``export_checkpoint_streaming`` on
    E2M1_K2, and it is the driver whose ``--hessian`` was withheld while the
    block plane refused both levers.  So pin the whole leg: the Hessian
    reaches the encoder (the bytes move), the wire does not grow, and the
    capture's identity lands in the config a merge guard reads.
    """
    import json

    from safetensors.torch import save_file

    from tessera.export import ActivationSource, export_checkpoint_streaming

    g = torch.Generator().manual_seed(21)
    tensors = {f"model.layers.0.mlp.{p}.weight": torch.randn(64, 256, generator=g).bfloat16()
               for p in ("gate_proj", "up_proj")}
    src = tmp_path / "src"
    src.mkdir()
    save_file({k: v.contiguous() for k, v in tensors.items()},
              str(src / "model.safetensors"), metadata={"format": "pt"})
    plan = {name: CAP for name in tensors}
    hessians = {ActivationSource.unit_name(n): _hessian(cols=256, seed=i, device="cpu")
                for i, n in enumerate(tensors)}
    provenance = {"source": "wikitext-2 train", "text_sha256": "c" * 64,
                  "fit_tokens": 16384, "fit_ids_sha256": "d" * 64}
    extra = {"source_model": str(src), "prismaquant_plan": "smoke", "inherits": {}}

    export_checkpoint_streaming(src, tmp_path / "plain", plan, grid=K2,
                                copy_aux=False, extra_config=extra)
    export_checkpoint_streaming(
        src, tmp_path / "aware", plan, grid=K2, copy_aux=False, extra_config=extra,
        activation=ActivationSource(hessians=hessians, provenance=provenance))

    plain = (tmp_path / "plain" / "model.safetensors").read_bytes()
    aware = (tmp_path / "aware" / "model.safetensors").read_bytes()
    assert plain != aware, "the Hessian was recorded but never reached the encoder"
    assert len(plain) == len(aware), "both levers are encoder-side; the wire is the same"
    config = json.loads((tmp_path / "aware" / "tessera_config.json").read_text())
    assert config["activation_aware"]["hessian"]["fit_ids_sha256"] == "d" * 64
    assert config["activation_aware"]["refit_objective"]["lut16"] == "h^1.0", (
        "the 4-bit route's own plane is what this export used, and the config "
        "must say which objective wrote the bytes")
    assert json.loads(
        (tmp_path / "plain" / "tessera_config.json").read_text())["activation_aware"] is None


@cuda
def test_the_refit_objective_reaches_the_lut_plane_and_changes_the_bytes(tmp_path):
    """A named objective the encoder ignores is the silent no-op this task closed.

    ``refit_objective`` is the one setting whose *value* the LUT plane's new
    code reads: ``"hessian"`` hands ``for_unit`` the whole matrix, ``"h^ALPHA"``
    a diagonal power, ``"plain"`` nothing at all.  If any two of those reached
    the same bytes, an arm named after one of them would be measuring another
    -- so assert all three are distinct, at the same length, and that the
    config records which one wrote them.
    """
    import json

    from safetensors.torch import save_file

    from tessera.export import ActivationSource, export_checkpoint_streaming

    g = torch.Generator().manual_seed(34)
    tensors = {"model.layers.0.mlp.gate_proj.weight":
               torch.randn(64, 256, generator=g).bfloat16()}
    src = tmp_path / "src"
    src.mkdir()
    save_file({k: v.contiguous() for k, v in tensors.items()},
              str(src / "model.safetensors"), metadata={"format": "pt"})
    plan = {name: CAP for name in tensors}
    hessians = {ActivationSource.unit_name(n): _hessian(cols=256, seed=7, device="cpu")
                for n in tensors}
    provenance = {"source": "wikitext-2 train", "text_sha256": "e" * 64,
                  "fit_tokens": 16384, "fit_ids_sha256": "f" * 64}

    blobs = {}
    for objective in ("plain", "h^1.0", "hessian"):
        out = tmp_path / objective.replace("^", "")
        export_checkpoint_streaming(
            src, out, plan, grid=K2, copy_aux=False,
            extra_config={"source_model": str(src), "inherits": {}},
            activation=ActivationSource(hessians=hessians, provenance=provenance,
                                        refit_objective=objective))
        blobs[objective] = (out / "model.safetensors").read_bytes()
        config = json.loads((out / "tessera_config.json").read_text())
        assert config["activation_aware"]["refit_objective"] == objective

    assert len(set(blobs.values())) == 3, (
        "two refit objectives wrote the same bytes: one of them is not being read")
    assert len({len(b) for b in blobs.values()}) == 1, "the refit never changes the wire"


def test_a_per_plane_objective_needs_the_plane_and_will_not_guess():
    """The map's two measured answers disagree, so a caller that does not say
    which plane it is encoding on cannot be handed either of them.

    This is the silent-no-op shape again, one level up: a ``for_unit`` that
    quietly picked (say) the CHANNEL entry would encode a LUT-plane unit at an
    objective measured somewhere else and raise nothing.
    """
    from tessera.export import DEFAULT_REFIT_OBJECTIVE, ActivationSource
    from tessera.manifest import ScalePlaneKind

    provenance = {"text_sha256": "a" * 64, "fit_tokens": 1024,
                  "fit_ids_sha256": "b" * 64}
    source = ActivationSource(hessians={}, provenance=provenance)
    assert source.refit_objective == DEFAULT_REFIT_OBJECTIVE

    with pytest.raises(GrammarError, match="scale plane"):
        source.objective_for(None)
    assert source.objective_for(ScalePlaneKind.LUT) == "h^1.0"
    assert source.objective_for(ScalePlaneKind.CHANNEL) == "hessian"
    assert source.objective_for(ScalePlaneKind.S6B) == "plain"

    # A plain string still means every plane, and needs no plane to resolve.
    assert ActivationSource(hessians={}, provenance=provenance,
                            refit_objective="plain").objective_for(None) == "plain"

    # A map that does not name the plane in use refuses rather than falling
    # back to another plane's measurement.
    partial = ActivationSource(hessians={}, provenance=provenance,
                               refit_objective={"channel": "hessian"})
    with pytest.raises(GrammarError, match="lut16"):
        partial.objective_for(ScalePlaneKind.LUT)


@cuda
def test_the_default_on_this_plane_is_the_arm_that_was_measured(tmp_path):
    """The exported default and the measured arm must be the same bytes.

    The served arm below was exported with an explicit ``--refit-metric
    h^1.0``, and the per-plane default was set to that value afterwards. If the
    default resolved to anything else on the LUT plane -- the CHANNEL entry,
    a fallback, the old single constant -- then the recipe the exporter applies
    by default would not be the recipe the receipt measured, and nothing would
    say so.
    """
    from safetensors.torch import save_file

    from tessera.export import ActivationSource, export_checkpoint_streaming

    g = torch.Generator().manual_seed(55)
    tensors = {"model.layers.0.mlp.gate_proj.weight":
               torch.randn(64, 256, generator=g).bfloat16()}
    src = tmp_path / "src"
    src.mkdir()
    save_file({k: v.contiguous() for k, v in tensors.items()},
              str(src / "model.safetensors"), metadata={"format": "pt"})
    plan = {name: CAP for name in tensors}
    hessians = {ActivationSource.unit_name(n): _hessian(cols=256, seed=3, device="cpu")
                for n in tensors}
    provenance = {"text_sha256": "a" * 64, "fit_tokens": 16384,
                  "fit_ids_sha256": "b" * 64}
    extra = {"source_model": str(src), "inherits": {}}

    out = {}
    for tag, objective in (("default", None), ("explicit", "h^1.0"),
                           ("full_h", "hessian")):
        kw = {} if objective is None else {"refit_objective": objective}
        d = tmp_path / tag
        export_checkpoint_streaming(
            src, d, plan, grid=K2, copy_aux=False, extra_config=extra,
            activation=ActivationSource(hessians=hessians, provenance=provenance, **kw))
        out[tag] = (d / "model.safetensors").read_bytes()

    assert out["default"] == out["explicit"], (
        "the LUT plane's default is not the h^1.0 arm the receipt measured")
    assert out["default"] != out["full_h"], (
        "the two objectives reach the same bytes, so the plane is not reading one")


# --------------------------------------------------------------------------
# Issue #35: the Gauss-Seidel sweep of the same block-scale refit.
#
# It is a different OPTIMISER for one objective, opt-in and encoder-side.  So
# the tests are of three kinds: it must still be monotone in the metric it
# claims to descend, it must be a strictly better STEP than the Jacobi one it
# replaces (that is the whole hypothesis, and it is checkable before any wire
# is involved), and it must refuse every context where it would silently be
# the parallel step under another name.
# --------------------------------------------------------------------------


def _step_record(fixture, H, gauss_seidel):
    """The refit's pre-landing point: step + line search, no table.

    Read out of the refit's own diagnostic sink rather than reimplemented,
    because a test that recomputes the arithmetic it is checking tests the
    test.
    """
    from tessera.encode import refit_diagnostics
    work, units, half, table, index, eff, glob = fixture
    with refit_diagnostics() as diag:
        _refit_scales_lut(work, units, half, table, index, eff, glob,
                          metric=H, gauss_seidel=gauss_seidel)
    assert len(diag) == 1
    return diag[0]


def test_gauss_seidel_is_a_strictly_better_step_than_jacobi():
    """The hypothesis, isolated from the table and the trellis.

    Under a coupled metric the sequential sweep solves each block against a
    residual that already carries the blocks before it, so the point the STEP
    reaches is better than the parallel step's.  ``stepped`` is that point and
    is the only leg #35 is about: what happens after it -- the non-positive
    revert and the sixteen-entry landing -- is common to both optimisers and
    can give the whole gain back, which is a measurement, not a bug in this
    assertion.
    """
    fixture = _lut_fixture(seed=11, cols=128)
    H = _hessian(cols=128, seed=11, device="cpu", coupling=4.0)
    jac = _step_record(fixture, H, False)
    gs = _step_record(fixture, H, True)
    assert jac["before"] == pytest.approx(gs["before"])
    assert gs["stepped"] < jac["stepped"] < gs["before"]


def test_gauss_seidel_is_monotone_under_its_own_metric():
    """The guard is the same guard: the plane the unit has is a candidate."""
    work, units, half, table, index, eff, glob = _lut_fixture(seed=12, cols=128)
    for H in (_hessian(cols=128, seed=12, device="cpu"),
              _hessian(cols=128, seed=13, device="cpu", coupling=4.0)):
        _, _, new_eff = _refit_scales_lut(
            work, units, half, table, index, eff, glob,
            metric=H, gauss_seidel=True)
        assert _cost(work, units, new_eff, half, H) <= _cost(work, units, eff, half, H) + 1e-9


def test_gauss_seidel_off_is_the_refit_that_was_there():
    """The byte claim, at the function it is made about."""
    work, units, half, table, index, eff, glob = _lut_fixture(seed=14, cols=128)
    H = _hessian(cols=128, seed=14, device="cpu", coupling=4.0)
    a = _refit_scales_lut(work, units, half, table, index, eff, glob, metric=H)
    b = _refit_scales_lut(work, units, half, table, index, eff, glob,
                          metric=H, gauss_seidel=False)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert torch.equal(a[2], b[2])


@cuda
def test_the_sweep_reaches_the_bytes_and_leaves_the_wire_alone():
    """An arm named after a setting that changed no byte is the failure this
    catches; a wire that changed length would be the other one."""
    w = _weights(seed=15).bfloat16()
    H = _hessian(seed=15)
    L = block_ldl(regularize_hessian(H, sigma_reg=1.0), 32)
    jac = encode_linear(w, grid=K2, q256=CAP, name="x",
                        ldl=L, ldl_block=32, refit_metric=H).blob
    gs = encode_linear(w, grid=K2, q256=CAP, name="x", ldl=L, ldl_block=32,
                       refit_metric=H, refit_gauss_seidel=True).blob
    assert jac != gs
    assert len(jac) == len(gs), "the wire is unchanged"


@cuda
def test_the_sweep_is_refused_where_it_would_be_the_parallel_step():
    """Every context where a sequential sweep computes the parallel numbers,
    refused by its own message rather than accepted as a silent no-op."""
    w = _weights(seed=16).bfloat16()
    H = _hessian(seed=16)
    h = H.diagonal() / H.diagonal().mean()
    with pytest.raises(GrammarError, match="without refit_metric"):
        encode_linear(w, grid=K2, q256=CAP, name="x", refit_gauss_seidel=True)
    with pytest.raises(GrammarError, match="separable"):
        encode_linear(w, grid=K2, q256=CAP, name="x",
                      refit_metric=h, refit_gauss_seidel=True)
    with pytest.raises(GrammarError, match="LUT plane"):
        encode_linear(w, grid=K2, q256=CAP, name="x", refit_metric=H,
                      scale_plane=ScalePlaneKind.CHANNEL, refit_gauss_seidel=True)


def test_the_diagnostic_sink_is_off_unless_asked_for():
    """It is a measurement instrument, not a side effect of encoding."""
    from tessera import encode as enc
    from tessera.encode import refit_diagnostics
    assert enc._REFIT_DIAG is None
    with refit_diagnostics() as diag:
        assert enc._REFIT_DIAG is diag
    assert enc._REFIT_DIAG is None


# --------------------------------------------------------------------------
# Issue #50: the coupled landing.  The refit's landing puts each block at the
# table entry nearest its OWN continuous target; once its neighbours have
# landed somewhere else that entry is no longer the block's conditional
# minimiser under a coupled metric.  ``coupled_landing`` re-assigns until it
# is.  Tests pin the property (no block left first-order improvable), the
# monotone cost, the off-is-identical claim, the sink's separation, and the
# refusals where the landing is already exact.
# --------------------------------------------------------------------------


def _remaining_gain(work, units, half, eff, table_bytes, glob, H):
    """``(sum of the exact per-block decreases still available, cost)``.

    A block's error with the others held is ``A_b (c_b - s_b)^2 + const``;
    the decrease from moving it to the table entry nearest ``s_b`` is exact.
    Summed over blocks it is the first-order money the landing left on the
    table -- zero, up to fp32 resolution on the cost, for a landing that is
    conditionally optimal block by block.  Blocks whose conditional optimum
    is non-positive are excluded: the refit holds them on purpose.
    """
    from tessera.encode import _lut_values
    rows, cols = work.shape
    nb = cols // half
    W, U = work.float(), units.float()
    Ub = U.reshape(rows, nb, half)
    C = eff.reshape(rows, nb)
    T = _lut_values(table_bytes, glob)
    Hd = torch.diagonal(H.reshape(nb, half, nb, half), dim1=0, dim2=2).permute(2, 0, 1)
    A = torch.einsum("rbi,bij,rbj->rb", Ub, Hd, Ub)
    E = W - C.repeat_interleave(half, dim=1) * U
    G = E @ H
    s = C + (G.reshape(rows, nb, half) * Ub).sum(dim=2) / A.clamp_min(1e-30)
    best = T[(s[:, :, None] - T[None, None, :]).abs().argmin(dim=2)]
    gain = A * ((C - s) ** 2 - (best - s) ** 2)
    # Blocks whose conditional optimum is non-positive are held by the refit's
    # revert rule, so they are not money the landing left on the table.
    gain = torch.where((A > 0) & (s > 0), gain, torch.zeros_like(gain)).clamp_min(0.0)
    return float(gain.sum()), float((G * E).sum())


def test_the_coupled_landing_leaves_no_block_first_order_improvable():
    """The property, on the fixture the sweep tests use.

    The separable landing leaves blocks that would lower the quadratic by
    moving one table entry over; the coupled landing leaves none beyond what
    fp32 can resolve on the cost -- the exact stop rule the sweep runs to.
    Asserting both halves is what makes this a test of the landing and not of
    the fixture.
    """
    work, units, half, table, index, eff, glob = _lut_fixture(seed=11, cols=128)
    H = _hessian(cols=128, seed=11, device="cpu", coupling=4.0)
    eps = torch.finfo(torch.float32).eps
    for gs in (False, True):
        sep = _refit_scales_lut(work, units, half, table, index, eff, glob,
                                metric=H, gauss_seidel=gs)
        cou = _refit_scales_lut(work, units, half, table, index, eff, glob,
                                metric=H, gauss_seidel=gs, coupled_landing=True)
        left_sep, cost_sep = _remaining_gain(work, units, half, sep[2], sep[0], glob, H)
        left_cou, cost_cou = _remaining_gain(work, units, half, cou[2], cou[0], glob, H)
        assert left_sep > 1e-3 * cost_sep, (
            "the separable landing left nothing to re-assign on this fixture; "
            "it cannot show the coupled one does anything")
        assert left_cou <= eps * cost_cou, (left_cou, cost_cou)
        assert cost_cou < cost_sep


def test_the_coupled_landing_is_monotone_and_below_the_separable_one():
    """Fourth candidate, at or below the third, never above the plane the
    unit already had -- the guard is the same guard."""
    for seed in (12, 13, 14):
        work, units, half, table, index, eff, glob = _lut_fixture(seed=seed, cols=128)
        H = _hessian(cols=128, seed=seed, device="cpu", coupling=4.0)
        before = _cost(work, units, eff, half, H)
        sep = _cost(work, units, _refit_scales_lut(
            work, units, half, table, index, eff, glob, metric=H, gauss_seidel=True)[2], half, H)
        cou = _cost(work, units, _refit_scales_lut(
            work, units, half, table, index, eff, glob, metric=H, gauss_seidel=True,
            coupled_landing=True)[2], half, H)
        assert cou <= sep + 1e-9 * sep
        assert sep <= before + 1e-9 * before


def test_a_sweep_the_full_cost_rejects_is_rolled_back():
    """tessera#232.  The sweep's local FP32 gains can disagree with the
    recomputed full quadratic on ill-conditioned inputs; the stop rule read
    the disagreement, broke -- and returned the mutated plane at the higher
    cost anyway.  A landing whose own check says "worse" keeps the incumbent.

    The issue's witness: two near-cancelling loud blocks under an H whose
    off-diagonal term is 1 - 2^-15.  In float64 the move genuinely helps;
    in the FP32 cost the function itself recomputes, it reads higher -- which
    is exactly the disagreement the rollback must catch, whatever the exact
    arithmetic would have said."""
    from tessera.encode import _coupled_landing

    W = torch.zeros(1, 32)
    W[0, 0], W[0, 16] = 32768.8515625, -32767.51953125
    U = torch.zeros(1, 32)
    U[0, 0] = U[0, 16] = 1
    Ub = U.reshape(1, 2, 16)
    H = torch.eye(32)
    H[0, 16] = H[16, 0] = 1 - 2 ** -15
    A = torch.ones(1, 2)
    table = torch.tensor([.5, .5625, .625, .6875, .75, .8125, .875, .9375,
                          1., 1.125, 1.25, 1.375, 1.5, 1.625, 1.75, 1.875])
    I = torch.tensor([[7, 3]])
    C = table[I]
    E = W - C.repeat_interleave(16, dim=1) * U
    before = float(((E @ H) * E).sum())
    new_C, new_I, after, record = _coupled_landing(
        W, U, Ub, H, A, C, I, table, 16, before)
    assert after <= before, (before, after)
    assert torch.equal(new_C, C) and torch.equal(new_I, I)
    assert record["cost"] == after and record["moves"] == 0


def test_the_caller_keeps_the_incumbent_when_the_coupled_cost_does_not_win(monkeypatch):
    """tessera#232's second half: the call site took the sweep's result on
    the reasoning that it is monotone by construction -- the construction the
    witness above broke.  The guard is the same accept test every other
    candidate passes: the sweep is returned only when its recomputed full
    cost wins."""
    import tessera.encode as encode_mod

    work, units, half, table, index, eff, glob = _lut_fixture(seed=18, cols=128)
    H = _hessian(cols=128, seed=18, device="cpu", coupling=4.0)
    sep = _refit_scales_lut(work, units, half, table, index, eff, glob,
                            metric=H, gauss_seidel=True)

    def worse(W, U, Ub, H_, A, C, I, table_, half_, start, row_weight=None):
        return C + 1.0, I, start + 1.0, {"cost": start + 1.0, "sweeps": 1,
                                         "moves": 1}

    monkeypatch.setattr(encode_mod, "_coupled_landing", worse)
    cou = _refit_scales_lut(work, units, half, table, index, eff, glob,
                            metric=H, gauss_seidel=True, coupled_landing=True)
    assert torch.equal(cou[0], sep[0])
    assert torch.equal(cou[1], sep[1])
    assert torch.equal(cou[2], sep[2])


def test_the_coupled_landing_off_is_the_refit_that_was_there():
    """The byte claim, at the function it is made about, for both sweep orders."""
    work, units, half, table, index, eff, glob = _lut_fixture(seed=15, cols=128)
    H = _hessian(cols=128, seed=15, device="cpu", coupling=4.0)
    for gs in (False, True):
        a = _refit_scales_lut(work, units, half, table, index, eff, glob, metric=H, gauss_seidel=gs)
        b = _refit_scales_lut(work, units, half, table, index, eff, glob, metric=H, gauss_seidel=gs,
                              coupled_landing=False)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])


def test_the_coupled_landing_is_a_no_op_under_a_separable_metric():
    """Under a 1-D metric nearest-in-linear already is each block's
    conditional minimiser, so the coupled sweep has nothing to move and the
    function returns the separable landing bit for bit.  ``encode_unit``
    refuses the flag there for exactly this reason; this pins the reason."""
    from tessera.encode import _refit_scales_lut_metric
    work, units, half, table, index, eff, glob = _lut_fixture(seed=16, cols=128)
    h = torch.rand(128) + 0.1
    a = _refit_scales_lut_metric(work, units, half, table, index, eff, glob, h)
    b = _refit_scales_lut_metric(work, units, half, table, index, eff, glob, h, coupled_landing=True)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])


@cuda
def test_the_trailing_mode_lands_the_last_refit_only():
    """``"trailing"`` leaves every inner pass's refit exactly as the plain
    full-H arm computed it and re-lands the last one; ``True`` re-lands them
    all.  Read from the sink, which records ``coupled`` only where the sweep
    ran, and from the inner passes matching the plain arm's to the float."""
    from tessera.encode import refit_diagnostics
    from tessera.encoder_identity import encoder_fixture_id
    # Identity fixtures also refit scales. Resolve them before observing only
    # this experiment's three refit passes in a fresh pytest worker.
    encoder_fixture_id()
    w = _weights(seed=20).bfloat16()
    H = _hessian(seed=20, coupling=4.0)
    kw = dict(grid=K2, q256=CAP, name="x", scale_refit=3, refit_metric=H,
              refit_gauss_seidel=True)
    runs = {}
    for mode in (False, "trailing", True):
        with refit_diagnostics() as sink:
            encode_linear(w, refit_coupled_landing=mode, **kw)
        runs[mode] = [dict(r) for r in sink]
    assert [len(r) for r in runs.values()] == [3, 3, 3]
    assert ["coupled" in r for r in runs[False]] == [False, False, False]
    assert ["coupled" in r for r in runs["trailing"]] == [False, False, True]
    assert ["coupled" in r for r in runs[True]] == [True, True, True]
    # The trailing run's inner passes ARE the plain run's inner passes, and
    # its last pass starts where the plain run's last pass started.
    for a, b in zip(runs[False][:2], runs["trailing"][:2]):
        assert a["before"] == b["before"] and a["landed"] == b["landed"]
    assert runs["trailing"][2]["before"] == runs[False][2]["before"]
    assert runs["trailing"][2]["landed"] == runs[False][2]["landed"]
    assert runs["trailing"][2]["coupled"] <= runs["trailing"][2]["landed"]
    with pytest.raises(GrammarError, match="expected False, True"):
        encode_linear(w, refit_coupled_landing="always", **kw)


def test_the_sink_keeps_the_separable_landing_next_to_the_coupled_one():
    """With the option on, the record's ``landed`` is still the separable
    landing and ``coupled`` is the plane returned -- so the instrument that
    found the loss can still read it after the fix.  With it off, no
    ``coupled`` key at all."""
    from tessera.encode import refit_diagnostics
    work, units, half, table, index, eff, glob = _lut_fixture(seed=17, cols=128)
    H = _hessian(cols=128, seed=17, device="cpu", coupling=4.0)
    with refit_diagnostics() as off:
        _refit_scales_lut(work, units, half, table, index, eff, glob, metric=H, gauss_seidel=True)
    with refit_diagnostics() as on:
        out = _refit_scales_lut(work, units, half, table, index, eff, glob, metric=H,
                                gauss_seidel=True, coupled_landing=True)
    assert "coupled" not in off[0]
    assert on[0]["landed"] == pytest.approx(off[0]["landed"])
    assert on[0]["coupled"] == pytest.approx(_cost(work, units, out[2], half, H), rel=1e-5)
    assert on[0]["coupled"] <= on[0]["landed"]
    assert on[0]["coupled_moves"] > 0 and on[0]["coupled_sweeps"] >= 1
    assert on[0]["candidate"].endswith("+coupled")


@cuda
def test_the_coupled_landing_reaches_the_bytes_and_leaves_the_wire_alone():
    w = _weights(seed=18).bfloat16()
    H = _hessian(seed=18)
    L = block_ldl(regularize_hessian(H, sigma_reg=1.0), 32)
    gs = encode_linear(w, grid=K2, q256=CAP, name="x", ldl=L, ldl_block=32,
                       refit_metric=H, refit_gauss_seidel=True).blob
    cou = encode_linear(w, grid=K2, q256=CAP, name="x", ldl=L, ldl_block=32,
                        refit_metric=H, refit_gauss_seidel=True, refit_coupled_landing=True).blob
    assert gs != cou
    assert len(gs) == len(cou), "the wire is unchanged"


@pytest.mark.parametrize("mode", [True, "every"])
def test_coupled_landing_refuses_a_separable_only_trailing_refit(mode):
    """With one refit only the trailing metric runs. An unused coupled base
    cannot make a coupled landing meaningful (issue #1243). CPU-only so the
    admission rule is checked without requiring a CUDA device."""
    from tessera.alphabet import build_forest
    from tessera.encode import encode_unit
    from tessera.trellis import ConvCode

    w = _weights(seed=19, rows=16, cols=64, device="cpu")
    H = _hessian(cols=64, seed=19, device="cpu")
    h = H.diagonal() / H.diagonal().mean()
    forest = build_forest(3, grid=E2M1_GRID)
    code = ConvCode(memory=6)
    with pytest.raises(
        GrammarError, match="refit_coupled_landing needs a metric that couples the blocks"
    ):
        encode_unit(w, forest, (3,) * 64, code, scale_plane=ScalePlaneKind.LUT,
                    scale_refit=1, refit_metric=H, refit_metric_trailing=h,
                    refit_coupled_landing=mode)


@cuda
def test_the_coupled_landing_is_refused_where_the_landing_is_already_exact():
    w = _weights(seed=19).bfloat16()
    H = _hessian(seed=19)
    h = H.diagonal() / H.diagonal().mean()
    with pytest.raises(GrammarError, match="without refit_metric"):
        encode_linear(w, grid=K2, q256=CAP, name="x", refit_coupled_landing=True)
    with pytest.raises(GrammarError, match="separable"):
        encode_linear(w, grid=K2, q256=CAP, name="x", refit_metric=h, refit_coupled_landing=True)
    with pytest.raises(GrammarError, match="no table"):
        encode_linear(w, grid=K2, q256=CAP, name="x", refit_metric=H,
                      scale_plane=ScalePlaneKind.CHANNEL, refit_coupled_landing=True)


# The landing ceiling (issue #50): what the sixteen-entry table costs.
# --------------------------------------------------------------------------


def test_the_landing_context_is_off_unless_asked_for():
    """It is a measurement instrument, not a side effect of encoding."""
    from tessera import encode as enc
    from tessera.encode import lut_landing

    assert enc._LUT_LANDING == "table" and enc._LUT_LANDING_SINK is None
    with lut_landing("none") as sink:
        assert enc._LUT_LANDING == "none" and enc._LUT_LANDING_SINK is sink
    assert enc._LUT_LANDING == "table" and enc._LUT_LANDING_SINK is None
    with pytest.raises(GrammarError, match="unknown LUT landing mode"):
        with lut_landing("continuous"):
            pass


def test_the_default_landing_is_the_refit_that_was_there():
    """The byte claim, at the function it is made about.

    A ceiling read is only believable if the arm it is read against is the
    encode that was already there, so ``"table"`` inside the context has to be
    identical to no context at all -- table bytes, index and effective scales.
    """
    from tessera.encode import lut_landing

    work, units, half, table, index, eff, glob = _lut_fixture(seed=50, cols=128)
    H = _hessian(cols=128, seed=50, device="cpu", coupling=4.0)
    a = _refit_scales_lut(work, units, half, table, index, eff, glob, metric=H)
    with lut_landing("table"):
        b = _refit_scales_lut(work, units, half, table, index, eff, glob, metric=H)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert torch.equal(a[2], b[2])


@pytest.mark.parametrize("mode", ["grid", "none"])
def test_a_free_landing_is_monotone_and_is_not_the_table(mode):
    """The two properties a ceiling arm has to have.

    **Monotone**: the plane the unit holds is still a candidate and the
    candidate is still scored on the full quadratic, so a free landing can
    never raise the metric's own error -- the same guarantee the wire arm has,
    which is what makes the pair a matched comparison rather than two encoders.

    **Not the table**: a mode that silently landed on the sixteen entries
    anyway would report a ceiling of exactly zero and look like a closed issue.
    """
    from tessera.encode import lut_landing

    work, units, half, table, index, eff, glob = _lut_fixture(seed=51, cols=128)
    H = _hessian(cols=128, seed=51, device="cpu", coupling=4.0)
    with lut_landing(mode):
        _, _, free = _refit_scales_lut(work, units, half, table, index, eff, glob,
                                       metric=H)
    assert _cost(work, units, free, half, H) <= _cost(work, units, eff, half, H) + 1e-9
    _, _, landed = _refit_scales_lut(work, units, half, table, index, eff, glob,
                                     metric=H)
    assert not torch.equal(free, landed)
    on_table = torch.isin(free, _lut_values(table, glob))
    if mode == "none":
        assert not bool(on_table.all()), "a continuous landing that lands on the table"
    else:
        # ``grid`` is E4M3 by construction, so what it must NOT be is confined
        # to the sixteen entries the unit's table holds.
        assert not bool(on_table.all())


@cuda
def test_a_free_landing_is_refused_where_it_would_mean_something_else():
    """Every context where the ceiling would be read off the wrong quantity,
    refused by its own message rather than accepted as a silent no-op."""
    from tessera.encode import lut_landing
    from tessera.encoder_identity import encoder_fixture_id

    # Resolve the process-wide identity before changing the encoder's mode.
    # A fresh xdist worker otherwise builds CHANNEL fixtures inside "none"
    # and observes that fixture's refusal instead of the requested unit's.
    encoder_fixture_id()

    w = _weights(seed=52).bfloat16()
    H = _hessian(seed=52)
    h = H.diagonal() / H.diagonal().mean()
    with lut_landing("none"):
        with pytest.raises(GrammarError, match="LUT plane"):
            encode_linear(w, grid=K2, q256=CAP, name="x", refit_metric=H,
                          scale_plane=ScalePlaneKind.CHANNEL)
        with pytest.raises(GrammarError, match="without refit_metric"):
            encode_linear(w, grid=K2, q256=CAP, name="x")
        with pytest.raises(GrammarError, match="scale_refit=0"):
            encode_linear(w, grid=K2, q256=CAP, name="x", refit_metric=h,
                          scale_refit=0)


@cuda
def test_the_sink_is_the_wire_on_a_table_arm_and_is_not_on_a_free_one():
    """The identity that licenses reading a ceiling arm off the sink at all.

    A ``table`` arm is the wire, so the reconstruction the encoder hands back
    must be the one ``stock_dequant`` recovers from the bytes.  A free landing
    builds a unit whose scale plane is NOT what it held, so the same comparison
    has to disagree -- if it agreed, the sink would be recording the landed
    plane and the ceiling would read zero for the wrong reason.
    """
    from tessera.encode import lut_landing
    from tessera.export import encode_linear_planes as _elp
    from tessera.stock import materialize_stock, stock_dequant

    w = _weights(seed=53).bfloat16()
    H = _hessian(seed=53)
    L = block_ldl(regularize_hessian(H, sigma_reg=1.0), 32)
    kw = dict(grid=K2, q256=CAP, name="x", verify=False, ldl=L, ldl_block=32,
              refit_metric=H)
    got = {}
    for mode in ("table", "none"):
        with lut_landing(mode) as sink:
            _, unit, forests = _elp(w, **kw)
        wire = stock_dequant(materialize_stock(unit, forests, DEFAULT_CODE))
        got[mode] = (sink, wire.to(sink["work_reconstruction"].device).float())
    sink, wire = got["table"]
    assert sink["serialisable"] is True
    assert torch.allclose(wire, sink["work_reconstruction"], rtol=0, atol=1e-6)
    sink, wire = got["none"]
    assert sink["serialisable"] is False
    assert not torch.allclose(wire, sink["work_reconstruction"], rtol=0, atol=1e-6)


# --------------------------------------------------------------------------
# Issue #76: the per-pass table fit stays -- it wins where the plane is far.
#
# The oracle run had ``new-table`` winning 16 of 72 passes, concentrated where
# the plane starts furthest from its optimum (12 on L2.down_proj, 4 more first
# passes elsewhere).  The drop condition -- "never wins outside L2-like units"
# -- already fails on that data, and the mechanism reproduces on CPU: on a
# fresh amax plane under a coupled metric the guard picks the freshly fitted
# table on every pass, under either optimiser.  Removing the candidate would
# regress exactly the passes where the plane has the most to gain, so this
# test pins the leg live: a majority of fresh-plane passes must land on the
# new table, read out of the refit's own diagnostic sink rather than
# reimplemented.
# --------------------------------------------------------------------------


def test_the_fresh_table_fit_wins_where_the_plane_starts_furthest():
    """Issue #76's keep-decision, as a regression test.

    Dropping the ``new-table`` candidate (the removal #76 contemplates) leaves
    the guard choosing between ``kept`` and ``old-table`` only, so this
    majority fails on that code and passes on this one.
    """
    from collections import Counter

    from tessera.encode import refit_diagnostics

    won = Counter()
    for seed in range(100, 108):
        work, units, half, table, index, eff, glob = _lut_fixture(seed=seed, cols=128)
        H = _hessian(cols=128, seed=seed + 500, device="cpu", coupling=4.0)
        for gs in (False, True):
            with refit_diagnostics() as diag:
                _refit_scales_lut(work, units, half, table, index, eff, glob,
                                  metric=H, gauss_seidel=gs)
            assert len(diag) == 1
            won[diag[0]["candidate"]] += 1
    assert won["new-table"] > won["old-table"] + won["kept"], won


def test_the_exact_fit_off_is_the_fit_that_was_there():
    """The byte claim, at the function it is made about (issue #50)."""
    work, units, half, table, index, eff, glob = _lut_fixture(seed=21, cols=128)
    H = _hessian(cols=128, seed=21, device="cpu", coupling=4.0)
    a = _refit_scales_lut(work, units, half, table, index, eff, glob, metric=H)
    b = _refit_scales_lut(work, units, half, table, index, eff, glob,
                          metric=H, exact_fit=False)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert torch.equal(a[2], b[2])


def test_the_exact_fit_never_raises_the_fit_it_replaces():
    """The DP solves ``_fit_lut``'s own objective exactly, so on the same
    targets it cannot cost more than the greedy -- which is the whole reason
    issue #50's arm can be read as "the solver's share" of the landing."""
    from tessera.encode import _fit_lut, _fit_lut_exact, _lut_cost

    g = torch.Generator().manual_seed(22)
    for trial in range(4):
        targets = torch.exp(torch.rand(3000, generator=g) * 2.5 - 3.0)
        weights = torch.rand(3000, generator=g).pow(2) + 1e-4
        _, greedy = _fit_lut(targets, weights, 1.0)
        _, exact = _fit_lut_exact(targets, weights, 1.0)
        t, w = targets.double(), weights.double()
        assert float(_lut_cost(t, w, exact.double())) <= \
            float(_lut_cost(t, w, greedy.double())) * (1 + 1e-12), trial


@cuda
def test_the_exact_fit_reaches_the_bytes_only_where_the_greedy_is_not_already_right():
    """Both halves of the mechanism's limit, pinned side by side.

    An arm named after a setting that changed no byte is one failure; a wire
    that changed length is the other.  But the honest third fact is *when* it
    changes bytes: on a plain Gaussian weight the greedy's table is already the
    optimum, and the flag is a no-op.  It only bites when the per-block amax
    field is clustered with gaps -- loud rows and loud columns -- which is
    where a greedy elimination can strand an entry.  Asserting only the first
    half would have hidden that, and the size of issue #50's arm turns on it.
    """
    H = _hessian(seed=23)
    L = block_ldl(regularize_hessian(H, sigma_reg=1.0), 32)
    h = H.diagonal() / H.diagonal().mean()

    def blobs(w):
        return (encode_linear(w, grid=K2, q256=CAP, name="x",
                              ldl=L, ldl_block=32, refit_metric=h).blob,
                encode_linear(w, grid=K2, q256=CAP, name="x", ldl=L, ldl_block=32,
                              refit_metric=h, refit_lut_exact=True).blob)

    smooth = _weights(seed=23).bfloat16()
    base, exact = blobs(smooth)
    assert base == exact, "on a smooth amax field the greedy is already optimal"

    clustered = _weights(seed=0).clone()
    clustered[::7] *= 12.0
    clustered[:, ::11] *= 5.0
    base, exact = blobs(clustered.bfloat16())
    assert base != exact, "a clustered amax field is where the greedy strands an entry"
    assert len(base) == len(exact), "the wire is unchanged"


@cuda
def test_the_exact_fit_is_refused_where_there_is_no_fit_to_solve():
    """Off the LUT plane and at ``scale_refit=0`` the flag would name an arm
    that did nothing; each is refused by its own message."""
    w = _weights(seed=24).bfloat16()
    H = _hessian(seed=24)
    h = H.diagonal() / H.diagonal().mean()
    with pytest.raises(GrammarError, match="no such table"):
        encode_linear(w, grid=K2, q256=CAP, name="x", refit_metric=h,
                      scale_plane=ScalePlaneKind.CHANNEL, refit_lut_exact=True)
    with pytest.raises(GrammarError, match="scale_refit=0"):
        encode_linear(w, grid=K2, q256=CAP, name="x", scale_refit=0,
                      refit_lut_exact=True)


@cuda
def test_a_mixed_plane_export_carries_the_sweep_where_it_belongs():
    """tessera#107: the export the flag used to be unusable on, encoded.

    ``ActivationSource`` is one object for a whole checkpoint, and
    ``experiments/export_tessera_serving.py`` reads ``(grid, q256)`` per
    member -- GLM's attention on E4M3/CHANNEL beside its experts on
    E2M1x2/LUT16 -- so a bare ``refit_gauss_seidel=True`` refuses at the first
    CHANNEL unit and the sweep cannot be measured on that model at all.  This
    walks the same loop twice: once with the bare flag, which must still
    refuse, and once with ``{"lut16": True}``, which must encode both units
    and move bytes on the LUT one **only**.  That last half is the point --
    a map that resolved to ``False`` everywhere would also "fix" the refusal,
    and would be the silent no-op the refusal exists to prevent.
    """
    from tessera.alphabet import E4M3_GRID
    from tessera.export import ActivationSource

    units = {"model.layers.0.self_attn.q_proj.weight": (E4M3_GRID, 4 * 256),
             "model.layers.0.mlp.experts.0.gate_proj.weight": (K2, CAP)}
    planes = {name: wire_recipe(grid, q).scale_plane
              for name, (grid, q) in units.items()}
    assert set(planes.values()) == {ScalePlaneKind.CHANNEL, ScalePlaneKind.LUT}, \
        "the fixture is only a receipt if the two units really sit on two planes"

    H = _hessian(seed=21, coupling=4.0)
    weights = {name: _weights(seed=21 + i).bfloat16()
               for i, name in enumerate(units)}
    common = dict(
        hessians={ActivationSource.unit_name(n): H for n in units},
        provenance={"text_sha256": "a" * 64, "fit_tokens": 4096,
                    "fit_ids_sha256": "b" * 64},
        refit_objective="hessian",       # the sweep needs a coupling metric
    )

    def run(source):
        out = {}
        for name, (grid, q256) in units.items():
            out[name] = encode_linear(
                weights[name], grid=grid, q256=q256, name=name,
                **source.for_unit(name, COLS, weights[name].device,
                                  scale_plane=planes[name])).blob
        return out

    # The bug: one bool over two planes refuses on the plane it is not for.
    with pytest.raises(GrammarError, match="CHANNEL plane has no block sweep"):
        run(ActivationSource(**common, refit_gauss_seidel=True))

    off = run(ActivationSource(**common))
    on = run(ActivationSource(**common, refit_gauss_seidel={"lut16": True}))
    for name, plane in planes.items():
        if plane is ScalePlaneKind.LUT:
            assert on[name] != off[name], (
                "the sweep did not reach the bytes on the plane it names")
            assert len(on[name]) == len(off[name]), "the wire is unchanged"
        else:
            assert on[name] == off[name], (
                "the sweep changed a plane the map did not name")
