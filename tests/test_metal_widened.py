"""Widened Qwen4 harvesting rungs on the Metal planes (tessera#2567).  Torch lane.

Dense BF16 rates above the routed lane's ``WINDOW_GEMM_RATE_MAX``, in Bresenham pairs that
hold every such rate; fused modules whose roles take different rungs; routed stacks whose
``w13`` and ``w2``, gate and up, or expert strata take different rungs.  No roster is restated: the run tables are
the contract's, the expected runs ``grammar.bresenham_rate_schedule``'s and the weights
``decode.reconstruct_unit``'s.  The ``.bytes`` lane omits torch and NumPy and collects 0 tests.
"""
from __future__ import annotations

from fractions import Fraction

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

import _metal_fixtures as fx  # noqa: E402
from tessera import metal_planes as mp  # noqa: E402
from tessera import metal_reference as ref  # noqa: E402
from tessera.errors import GrammarError  # noqa: E402
from tessera.grammar import bresenham_rate_schedule  # noqa: E402
from tessera.window_layout import TILE_ROWS  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

FORMATS = mp.served_metal_formats()


def _q256(family, root):
    """The rung whose root is ``root`` bits per code; a code holds ``code_arity`` weights."""
    q256 = Fraction(root) * 256 / FORMATS[family]["code_arity"]
    assert q256.denominator == 1, f"{root} bits per code is no integral q256 on {family}"
    return int(q256)


def _schedule(root, cols):
    return bresenham_rate_schedule(Fraction(root), cols, cap=None)


def _check_schedule(planes, root):
    """The planes' runs and column order are the Bresenham schedule of ``root``, stably sorted."""
    schedule = _schedule(root, planes.cols)
    assert [(r, n) for r, _, n, _ in planes.runs.tolist()] == [(r, schedule.count(r)) for r in sorted(set(schedule))]
    assert planes.perm.tolist() == sorted(range(planes.cols), key=lambda c: (schedule[c], c))


# ---------------------------------------------------------------------------
# dense rates above WINDOW_GEMM_RATE_MAX
# ---------------------------------------------------------------------------


def _wide_pairs():
    """Every second wide pair of each family plus its widest pair: covers every wide rate."""
    out = []
    for family in FORMATS:
        pairs = [t for g, t in WIDE if g == family and len(t) == 2]
        out.extend((family, t) for t in pairs[::2] + pairs[-1:] * (len(pairs) % 2 == 0))
    return out


#: Every contract run table a dense unit reads above the routed lane's rates.
WIDE = [(family, table) for family, fmt in FORMATS.items() for table in sorted(fmt["run_tables"])
        if max(table) > mp.WINDOW_GEMM_RATE_MAX]
PAIRS = _wide_pairs()
#: Two tiles of eight columns, three of them at a pair's upper rate: uneven, so a swapped run shows.
WIDE_COLS, UPPER = 8, Fraction(3, 8)


def _root(table):
    return Fraction(table[0]) + (UPPER if len(table) == 2 else 0)


def test_the_wide_pairs_hold_every_wide_rate_and_realize_their_tables():
    assert WIDE, "the contract serves a dense rate above WINDOW_GEMM_RATE_MAX"
    for family in {f for f, _ in WIDE}:
        wide = {r for f, t in WIDE if f == family for r in t if r > mp.WINDOW_GEMM_RATE_MAX}
        assert wide == set(range(mp.WINDOW_GEMM_RATE_MAX + 1, FORMATS[family]["max_rate"] + 1))
        assert wide <= {r for f, t in PAIRS if f == family for r in t}
    for family, table in WIDE:
        assert tuple(sorted(set(_schedule(_root(table), WIDE_COLS)))) == table


@pytest.mark.parametrize("family, table", PAIRS, ids=[f"{f}-{'-'.join(map(str, t))}" for f, t in PAIRS])
def test_a_wide_dense_unit_decodes_and_gathers_bit_exact(family, table):
    rows, cols = (TILE_ROWS + 32) * FORMATS[family]["code_arity"], WIDE_COLS
    blob, unit, forests = fx.encoded(family, rows, cols, _q256(family, _root(table)), 1)
    want = fx.reference(unit, forests)
    bank = mp.MetalTableBank()
    planes = mp.prepare_metal_unit(blob, bank)
    _check_schedule(planes, _root(table))
    assert planes.n_tiles == 2 and planes.tile_words == 16 * sum(_schedule(_root(table), cols))
    assert np.array_equal(fx.bits(ref.decode_metal_weights(planes, bank)), fx.bits(want))
    ids = fx.tau_ids(planes)
    assert np.array_equal(fx.bits(ref.gather_metal_rows(planes, bank, ids)), fx.bits(want[ids]))
    # A row cut three codes before the tile boundary: the cut's incoming state is live.
    r0 = (TILE_ROWS - 3) * planes.arity
    cut = mp.prepare_metal_unit(blob, bank, rows=(r0, rows))
    assert cut.row_offset == r0 and cut.initial_state.any()
    assert np.array_equal(fx.bits(ref.decode_metal_weights(cut, bank)), fx.bits(want[r0:]))
    ids = np.arange(cut.rows, dtype=np.int64)
    assert np.array_equal(fx.bits(ref.gather_metal_rows(cut, bank, ids)), fx.bits(want[r0:]))
    # No state of these units decodes to zero, so the sign of zero is forced: every fourth table
    # entry +0.0 in one bank and -0.0 in the other.  The weights differ only in those signs.
    assert (want != 0).all()
    decoded = []
    for negative in (False, True):
        forged = mp.MetalTableBank()
        forged._rows[planes.table_key] = mp._align16(
            fx.zero_some_entries(bank.get(planes.table_key), planes.grid_name, negative))
        decoded.append(ref.decode_metal_weights(planes, forged))
    positive, negative = decoded
    zero = positive == 0
    assert zero.any() and (np.signbit(negative[zero]) != np.signbit(positive[zero])).all()
    assert np.array_equal(fx.bits(negative[~zero]), fx.bits(positive[~zero]))
    for rate_max in sorted({mp.WINDOW_GEMM_RATE_MAX, max(table) - 1}):
        with pytest.raises(GrammarError, match="outside this lane's window GEMM rates"):
            mp.prepare_metal_unit(blob, mp.MetalTableBank(), rate_max=rate_max)
    with pytest.raises(GrammarError, match="outside this lane's window GEMM rates"):
        mp.prepare_metal_routed([{"w1": blob, "w3": blob, "w2": blob}], mp.MetalTableBank())


# ---------------------------------------------------------------------------
# fused modules whose roles take different rungs
# ---------------------------------------------------------------------------


def _rate(family, share):
    """``share`` of the family's widest rate, to a sixteenth: 11/14 of BF16's 14 is 11."""
    return Fraction(round(FORMATS[family]["max_rate"] * share * 16), 16)


#: ``(role, rows, share of the widest rate)``: q, k and v at three rungs, and four roles at four.
FUSED = {
    "qkv_proj": (("q_proj", 32, Fraction(11, 14)), ("k_proj", 16, Fraction(9, 14)), ("v_proj", 16, Fraction(4, 14))),
    "in_proj_qkvz": (("q", 16, Fraction(4, 14)), ("k", 16, Fraction(13, 28)), ("v", 16, Fraction(11, 14)),
                     ("z", 16, Fraction(1))),
}


@pytest.mark.parametrize("module", list(FUSED))
@pytest.mark.parametrize("family", list(FORMATS))
def test_a_fused_module_with_a_rung_per_role_decodes_each_role_bit_exact(family, module):
    roles = [(name, rows, _rate(family, share)) for name, rows, share in FUSED[module]]
    blob, want = fx.fused_module(family, [(name, rows, _q256(family, rate)) for name, rows, rate in roles])
    bank = mp.MetalTableBank()
    fused = mp.prepare_metal_fused(blob, bank)
    assert [name for name, _ in fused.roles] == [name for name, _, _ in roles]
    assert len({tuple(planes.runs[:, 0]) for _, planes in fused.roles}) == len(roles) > 2
    assert len(bank) == 1, "the roles of one family share its one table"
    for (name, planes), (_, rows, rate) in zip(fused.roles, roles):
        assert planes.rows == rows
        _check_schedule(planes, rate)
        assert np.array_equal(fx.bits(ref.decode_metal_weights(planes, bank)), fx.bits(want[name]))
        ids = np.array([0, 1, rows // 2, rows - 1], np.int64)
        assert np.array_equal(fx.bits(ref.gather_metal_rows(planes, bank, ids)), fx.bits(want[name][ids]))
    assert mp.metal_resident_bytes(fused, bank) == bank.total_bytes() + sum(
        mp.metal_resident_bytes(planes) for _, planes in fused.roles)


# ---------------------------------------------------------------------------
# routed stacks: w13 != w2, gate != up, and expert strata
# ---------------------------------------------------------------------------


#: ``(gate, up, down)`` shares of the routed lane's widest rate.
ROUTED = {
    "w13-above-w2": (Fraction(3, 4), Fraction(3, 4), Fraction(1, 2)),
    "gate-above-up": (Fraction(3, 4), Fraction(1, 2), Fraction(21, 32)),
}


def _routed_rate(share):
    return Fraction(round(mp.WINDOW_GEMM_RATE_MAX * share * 16), 16)


def _check_routed(stack, bank, weights, rates, ids):
    """Every expert's schedule and weights, the shared table and the SwiGLU chain of ``ids``."""
    assert len(bank) == 1 and stack.table_plan == ((1, 0), (1, 0), (1, 0)), "one table serves every rung (#2560)"
    for p, proj in enumerate(stack.projections):
        name = mp.ROUTED_PROJECTIONS[p]
        assert np.diff(proj.word_offsets).tolist() == [planes.words.size for planes in proj.experts]
        for e, planes in enumerate(proj.experts):
            _check_schedule(planes, rates[e][p])
            assert np.array_equal(fx.bits(ref.decode_metal_weights(planes, bank)), fx.bits(weights[e][name]))
    x = np.random.default_rng(3).standard_normal((len(ids), fx.HIDDEN)).astype(np.float32)
    got = ref.routed_swiglu_a16_reference(x, ids, stack, bank)
    w64 = [{name: w.astype(np.float64) for name, w in expert.items()} for expert in weights]
    for t, row in enumerate(ids.tolist()):
        for j, e in enumerate(row):
            assert np.array_equal(fx.bits(got[t, j]), fx.bits(fx.swiglu(x[t].astype(np.float64), w64[e]).astype(np.float32)))


@pytest.mark.parametrize("case", list(ROUTED))
@pytest.mark.parametrize("family", list(FORMATS))
def test_a_routed_stack_with_a_rung_per_projection_decodes_per_expert(family, case):
    shares = ROUTED[case]
    n = 2
    rates = [[_routed_rate(s) for s in shares]] * n
    q256 = {p: _q256(family, rate) for p, rate in zip(mp.ROUTED_PROJECTIONS, rates[0])}
    blobs, weights = fx.routed_experts(family, n_experts=n, q256=lambda e, p: q256[p])
    bank = mp.MetalTableBank()
    stack = mp.prepare_metal_routed(blobs, bank)
    assert stack.gate_up_lockstep == (shares[0] == shares[1])
    _check_routed(stack, bank, weights, rates, np.array([[0, 1], [1, 0]]))


#: Expert strata ``(experts, share of the routed lane's widest rate)``: an integral rung, a
#: fractional one and a low one.  A stack is in router order -- each manifest role names its
#: router ``expert`` beside its ``storage_expert`` slot -- so a stratum is not contiguous.
STRATA = (((0, 3), Fraction(1)), ((1, 4), Fraction(21, 32)), ((2, 5), Fraction(3, 8)))


@pytest.mark.parametrize("family", list(FORMATS))
def test_expert_strata_keep_each_experts_rung_and_share_one_table(family):
    share = {e: s for experts, s in STRATA for e in experts}
    rates = [[_routed_rate(share[e])] * len(mp.ROUTED_PROJECTIONS) for e in range(len(share))]
    blobs, weights = fx.routed_experts(family, n_experts=len(rates), q256=lambda e, p: _q256(family, rates[e][0]))
    bank = mp.MetalTableBank()
    stack = mp.prepare_metal_routed(blobs, bank)
    for proj in stack.projections:
        strides = [{proj.experts[e].words.size for e in experts} for experts, _ in STRATA]
        assert all(len(s) == 1 for s in strides) and len(set().union(*strides)) == len(STRATA), "one stride per stratum"
    ids = np.array([[experts[0], experts[-1]] for experts, _ in STRATA] + [[len(rates) - 1, 0]])
    _check_routed(stack, bank, weights, rates, ids)
    own = sum(mp.metal_resident_bytes(planes) - planes.words.nbytes for proj in stack.projections for planes in proj.experts)
    assert mp.metal_resident_bytes(stack, bank) == bank.total_bytes() + own + sum(
        proj.words.nbytes + proj.word_offsets.nbytes for proj in stack.projections), "each expert's words are counted once"
