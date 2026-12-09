"""The Metal kernels against ``metal_reference`` on Apple Silicon (tessera#2567).

MLX lane only: on any other host the module skips at its first line.  Every arm is held to its own
bound.  The GEMV's is Higham's ``gamma_n * |x| @ |W|.T`` with ``n`` counted from the kernel's
structure.  NAX accumulates in an order the hardware sets, so its ``n`` covers any order.  Float32
``gather_rows`` is bit-exact.
"""
from __future__ import annotations

import dataclasses
import math
import re
import shutil
import subprocess

import pytest

mx = pytest.importorskip("mlx.core", reason="MLX runs only on Apple Silicon (darwin arm64)")
if not mx.metal.is_available():
    pytest.skip("MLX Metal backend unavailable", allow_module_level=True)
np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

import _metal_fixtures as fx  # noqa: E402
import _metal_synth as sy  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

from tessera import metal_kernels as mk  # noqa: E402
from tessera import metal_modules as mm  # noqa: E402
from tessera import metal_ops as mo  # noqa: E402
from tessera import metal_planes as mp  # noqa: E402
from tessera import metal_reference as ref  # noqa: E402
from tessera.errors import GrammarError  # noqa: E402

U = 2.0 ** -24
DTYPES = {"float16": mx.float16, "bfloat16": mx.bfloat16, "float32": mx.float32}
#: |silu'(g)| <= 1.0998 everywhere; the SwiGLU's own FP32 roundings (exp, add, divide, multiply), generously
SILU_D, SILU_ROUNDINGS = 1.1, 8
_DECODED: dict = {}


def _weights(planes, bank) -> np.ndarray:
    key = (id(planes), planes.table_key)
    if key not in _DECODED:
        _DECODED[key] = (planes, ref.decode_metal_weights(planes, bank).astype(np.float64))
    return _DECODED[key][1]


def _gamma(n: int) -> float:
    return n * U / (1 - n * U)


def _gemv_n(cols: int, fam: int, s: int) -> int:
    """Lane chain, 5 butterfly levels, S - 1 merges, the oracle's own rounding, and for BF16 / E4M3
    (scale after the dot) the epilogue product plus the oracle's weight rounding ``fl32(v * s)``."""
    return math.ceil(cols / (32 * s)) + 5 + (s - 1) + 1 + (0 if fam == mk.FAM_E2M1 else 2)


def _nax_n(cols: int) -> int:
    """Any summation order of K products (K - 1 adds, one product rounding) plus the epilogue and the
    oracle's scale, weight and output roundings."""
    return cols + 8


def _bound(x: np.ndarray, w: np.ndarray, n: int) -> np.ndarray:
    return _gamma(n) * (np.abs(x.astype(np.float64)) @ np.abs(w).T)


def _np(a) -> np.ndarray:
    return np.array(a.astype(mx.float32) if a.dtype == mx.bfloat16 else a)


def _within(got, want: np.ndarray, bound: np.ndarray) -> "tuple[bool, float]":
    """NaN masks equal, and every finite element inside its bound; (ok, worst error / bound)."""
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    nan = np.isnan(want)
    if got.shape != want.shape or not np.array_equal(np.isnan(got), nan):
        return False, math.inf
    err = np.abs(got[~nan] - want[~nan])
    worst = float((err / np.maximum(bound[~nan], 1e-300)).max(initial=0.0))
    return bool((err <= bound[~nan]).all()), worst


def _bits(a) -> np.ndarray:
    return np.ascontiguousarray(a, np.float32).view(np.uint32)


def _dense_unit(family, kind="mixed", cut=True, seed=3):
    """An encoder-built unit past two 512-code tiles, the last partial, ``cols % 32 == 0``; a row cut
    gives it a non-zero ``initial_state``."""
    ar = fx.WIRE_FORMATS[family]["allowable_rungs"]["code_arity"]
    blob, _, _ = fx.encoded(family, 1100 * ar, 64, fx.rung(family, kind), seed)
    bank = mp.MetalTableBank()
    planes = mp.prepare_metal_unit(blob, bank, rows=(20 * ar, 1100 * ar) if cut else None)
    return planes, bank


@pytest.fixture(scope="module", params=fx.FAMILIES)
def dense(request):
    planes, bank = _dense_unit(request.param)
    assert planes.n_tiles == 3 and planes.code_rows % 512 and planes.initial_state.any()
    tables = mo.upload_metal_table_bank(bank)
    return planes, bank, mo.upload_metal_planes(planes, tables)


# ---------------------------------------------------------------------------
# the E4M3 NaN codes, everywhere a kernel reads an E4M3 byte
# ---------------------------------------------------------------------------


def test_the_e4m3_tables_a_kernel_reads_keep_the_nan_codes():
    codes = np.arange(256, dtype=np.uint8)[None]
    want = ref.e4m3fn_to_float32(codes)
    got = mo._kernel_table(mk.FAM_E4M3, codes, byte=False).view(np.float16).astype(np.float32)
    assert np.isnan(got[0, [0x7F, 0xFF]]).all() and np.array_equal(np.isnan(got), np.isnan(want))
    assert np.array_equal(_bits(got)[~np.isnan(want)], _bits(want)[~np.isnan(want)])
    assert np.array_equal(mo._kernel_table(mk.FAM_E4M3, codes, byte=True), codes)


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_e4m3_nan_codes_reach_every_path_as_nan(dtype):
    """Table codes 0x7F / 0xFF read through gather, the GEMV and P1 (fp8 operand at float16)."""
    planes, bank = sy.synth_planes("TESSERA_E4M3_K1", 1100, 64, 1408, seed=5, nan_codes=True)
    arrs = mo.upload_metal_planes(planes, mo.upload_metal_table_bank(bank))
    want_rows = ref.gather_metal_rows(planes, bank, np.arange(planes.rows))
    assert np.isnan(want_rows).any()
    got = np.array(mo.metal_gather_rows(arrs, mx.arange(planes.rows)))
    assert np.array_equal(np.isnan(got), np.isnan(want_rows))
    assert np.array_equal(_bits(got)[~np.isnan(got)], _bits(want_rows)[~np.isnan(want_rows)])
    w = _weights(planes, bank)
    for m, run in ((1, mo.metal_dense_gemv), (8, mo.metal_dense_prefill)):
        x = np.random.default_rng(m).standard_normal((m, planes.cols)).astype(np.float16)
        y = np.array(run(arrs, mx.array(x).astype(DTYPES[dtype]), mx.float32))
        ok, worst = _within(y, ref.dense_a16_reference(x, planes, bank), _bound(x, w, _nax_n(planes.cols)))
        assert ok, (run.__name__, worst)


def test_e2m1_scale_lut_nan_codes_give_the_oracles_nan_rows():
    planes, bank = sy.synth_planes("TESSERA_E2M1_K2", 1024, 64, 896, seed=7)
    lut = planes.scale_lut.copy()
    lut[[3, 11]] = [0x7F, 0xFF]
    planes = dataclasses.replace(planes, scale_lut=mp._frozen(lut))
    arrs = mo.upload_metal_planes(planes, mo.upload_metal_table_bank(bank))
    want = ref.gather_metal_rows(planes, bank, np.arange(planes.rows))
    got = np.array(mo.metal_gather_rows(arrs, mx.arange(planes.rows)))
    assert np.isnan(want).any() and np.array_equal(np.isnan(got), np.isnan(want))
    assert np.array_equal(_bits(got)[~np.isnan(got)], _bits(want)[~np.isnan(want)])
    x = np.random.default_rng(1).standard_normal((1, planes.cols)).astype(np.float32)
    y = np.array(mo.metal_dense(arrs, mx.array(x)))
    assert np.array_equal(np.isnan(y), np.isnan(ref.dense_a16_reference(x, planes, bank)))


# ---------------------------------------------------------------------------
# gather_rows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("size", ["compact", "multitile"])
@pytest.mark.parametrize("kind", ["uniform", "mixed", "wide"])
@pytest.mark.parametrize("family", fx.FAMILIES)
def test_gather_rows_is_bit_exact(family, kind, size):
    blob, _, _ = fx.unit(family, kind, size)
    bank = mp.MetalTableBank()
    tables = mo.upload_metal_table_bank(bank)
    for cut in (None, "rows"):
        rows = fx.shape(family, size)[0]
        planes = mp.prepare_metal_unit(blob, bank, rows=None if cut is None else (rows // 2 - rows // 2 % 2, rows))
        arrs = mo.upload_metal_planes(planes, tables)
        ids = np.unique(np.r_[0, 1, planes.rows - 1, np.arange(0, planes.rows, 7)])
        want = ref.gather_metal_rows(planes, bank, ids)
        for given in (ids, mx.array(ids.astype(np.int64)), mx.array(ids.astype(np.uint32))):
            got = np.array(mo.metal_gather_rows(arrs, given))
            assert np.array_equal(_bits(got), _bits(want)), (cut, type(given))


def test_gather_rows_of_out_of_range_device_ids_are_nan_and_host_ids_are_refused(dense):
    planes, bank, arrs = dense
    bad = mx.array(np.array([-1, 0, planes.rows, 2 ** 40, planes.rows - 1], np.int64))
    got = np.array(mo.metal_gather_rows(arrs, bad))
    assert np.isnan(got[[0, 2, 3]]).all() and not np.isnan(got[[1, 4]]).any()
    assert np.isnan(np.array(mo.metal_gather_rows(arrs, mx.array(np.array([2 ** 32 - 1], np.uint32))))).all()
    with pytest.raises(GrammarError, match=r"ids: every id must be in 0\.\."):
        mo.metal_gather_rows(arrs, np.array([0, planes.rows]))
    with pytest.raises(GrammarError, match="ids: expected a 1-D integer"):
        mo.metal_gather_rows(arrs, mx.zeros((2, 2), mx.int32))
    with pytest.raises(GrammarError, match="ids: expected a 1-D integer"):
        mo.metal_gather_rows(arrs, mx.array([0.0]))
    for empty in (np.zeros(0, np.int64), mx.zeros((0,), mx.int32), []):
        assert mo.metal_gather_rows(arrs, empty).shape == (0, planes.cols)


def test_a_float16_gather_that_could_overflow_is_refused_by_name():
    planes, bank = sy.synth_planes("TESSERA_E4M3_K1", 512, 32, 1024, row_scale=2.0e4)
    arrs = mo.upload_metal_planes(planes, mo.upload_metal_table_bank(bank))
    assert arrs.max_abs_weight > mo.FP16_MAX
    with pytest.raises(GrammarError, match="out_dtype float16"):
        mo.metal_gather_rows(arrs, [0], out_dtype=mx.float16)
    with pytest.raises(GrammarError, match="out_dtype float16"):
        mm.TesseraMetalEmbedding(mp.MetalTiedVocab(planes), mo.upload_metal_table_bank(bank), dtype=mx.float16)
    assert not np.isinf(np.array(mo.metal_gather_rows(arrs, [0], out_dtype=mx.bfloat16).astype(mx.float32))).any()


def test_a_subnormal_scale_is_refused_at_upload():
    planes, bank = sy.synth_planes("TESSERA_BF16_K1", 512, 32, 1024)
    rs = planes.row_scale.copy()
    rs[3] = 1e-39
    with pytest.raises(GrammarError, match="row_scale: 1 value"):
        mo.upload_metal_planes(dataclasses.replace(planes, row_scale=mp._frozen(rs)), mo.upload_metal_table_bank(bank))


# ---------------------------------------------------------------------------
# dense: the GEMV and P1 against the oracle
# ---------------------------------------------------------------------------

PATHS = {"gemv": mo.metal_dense_gemv, "p1": mo.metal_dense_prefill}


def _dense_case(planes, bank, arrs, m, dtype, path, seed=0):
    x = np.random.default_rng(seed + m).standard_normal((m, planes.cols)).astype(np.float32)
    xm = mx.array(x).astype(DTYPES[dtype])
    x = _np(xm)
    run = PATHS[path]
    y = run(arrs, mx.contiguous(xm), mx.float32)
    n = _gemv_n(planes.cols, arrs.fam, mo.gemv_cfg(arrs.arity, m).s) if path == "gemv" else _nax_n(planes.cols)
    ok, worst = _within(np.array(y), ref.dense_a16_reference(x, planes, bank), _bound(x, _weights(planes, bank), n))
    return ok, worst, xm, y


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("m", sorted({0, 1, 2, mo.GEMV_M_MAX, mo.GEMV_M_MAX + 1, 8, 20, 33, 64, 192, 256}))
def test_dense_matches_the_oracle_on_the_path_it_dispatches(dense, m, dtype):
    planes, bank, arrs = dense
    want_path = "gemv" if m <= mo.GEMV_M_MAX else "p1"
    assert mo.dense_path(arrs, m) == want_path
    xm = mx.array(np.random.default_rng(m).standard_normal((m, planes.cols)).astype(np.float32)).astype(DTYPES[dtype])
    y = mo.metal_dense(arrs, xm.reshape(1, m, planes.cols))
    assert y.shape == (1, m, planes.rows) and y.dtype == DTYPES[dtype]
    if m == 0:
        return
    ok, worst, _, y32 = _dense_case(planes, bank, arrs, m, dtype, want_path)
    assert ok, worst
    assert np.array_equal(_np(y.reshape(m, planes.rows)), _np(y32.astype(DTYPES[dtype]))), "OT(fp32 result)"


@pytest.mark.parametrize("path,m", [("gemv", 33), ("gemv", 3), ("p1", 1), ("p1", 70)])
def test_every_dense_path_serves_any_m(dense, path, m):
    planes, bank, arrs = dense
    ok, worst, _, _ = _dense_case(planes, bank, arrs, m, "float16", path)
    assert ok, worst


@pytest.mark.parametrize("rows,cols,two_tiles", [(mo.GEMV_WIDE, mo.GEMV_WIDE, "gemv"),
                                                 (mo.GEMV_WIDE, mo.GEMV_WIDE // 2, "p1"),
                                                 (mo.GEMV_WIDE // 2, mo.GEMV_WIDE, "p1")])
def test_a_wide_unit_keeps_the_gemv_for_two_activation_tiles(rows, cols, two_tiles):
    planes, bank = sy.synth_planes("TESSERA_BF16_K1", rows, cols, 1024, initial_state=False)
    arrs = mo.upload_metal_planes(planes, mo.upload_metal_table_bank(bank))
    assert [mo.dense_path(arrs, m) for m in range(1, 2 * mo.MT_MAX + 2)] == \
        ["gemv"] * mo.MT_MAX + [two_tiles] * mo.MT_MAX + ["p1"]


@pytest.mark.parametrize("cfg", [mk.DecodeCfg(32, 1, 1, 4), mk.DecodeCfg(16, 1, 4, 2), mk.DecodeCfg(4, 2, 8, 1),
                                 mk.DecodeCfg(8, 4, 2, 2)])
def test_gemv_schedules_hold_their_own_bound(dense, cfg):
    planes, bank, arrs = dense
    m = cfg.mt + 1
    x = np.random.default_rng(9).standard_normal((m, planes.cols)).astype(np.float32)
    y = mo.metal_dense_gemv(arrs, mx.array(x), mx.float32, cfg)
    ok, worst = _within(np.array(y), ref.dense_a16_reference(x, planes, bank),
                        _bound(x, _weights(planes, bank), _gemv_n(planes.cols, arrs.fam, cfg.s)))
    assert ok, worst


def _widened_run_tables():
    """The contract's BF16 run tables that reach a rate of 9 or more (9..14 bits per weight)."""
    tables = mp.served_metal_formats()["TESSERA_BF16_K1"]["run_tables"]
    return sorted(t for t in tables if max(t) >= 9)


@pytest.mark.parametrize("run_table", _widened_run_tables())
def test_widened_bf16_rates_decode_on_every_path(run_table):
    cols = 64
    rates = np.resize(np.array(run_table), cols)
    planes, bank = sy.synth_planes("TESSERA_BF16_K1", 1100, cols, 1024, seed=sum(run_table), rates=rates)
    assert tuple(planes.runs[:, 0]) == tuple(run_table)
    arrs = mo.upload_metal_planes(planes, mo.upload_metal_table_bank(bank))
    ids = np.r_[0, 1, 511, 512, 513, planes.rows - 1]
    assert np.array_equal(_bits(np.array(mo.metal_gather_rows(arrs, ids))), _bits(ref.gather_metal_rows(planes, bank, ids)))
    for path, m in (("gemv", 1), ("p1", 8)):
        ok, worst, _, _ = _dense_case(planes, bank, arrs, m, "bfloat16", path)
        assert ok, (path, worst)


def test_dense_is_bitwise_deterministic(dense):
    planes, _, arrs = dense
    for m in (1, 8, 192):
        x = mx.array(np.random.default_rng(m).standard_normal((m, planes.cols)).astype(np.float16))
        a, b = mo.metal_dense(arrs, x, mx.float32), mo.metal_dense(arrs, x, mx.float32)
        assert np.array_equal(_bits(np.array(a)), _bits(np.array(b)))


@pytest.mark.parametrize("rows", [200, 1100])
@pytest.mark.parametrize("family", fx.FAMILIES)
def test_a_cut_last_tile_gives_every_dense_path_the_whole_tiles_bits(family, rows):
    """tessera#2695: the same words with the last tile cut give gather and every dense path the same bits."""
    whole, bank = sy.synth_planes(family, rows, 64, fx.rung(family, "mixed"), seed=rows, cut=False)
    cut = sy.cut_tail(whole, bank)
    assert cut.rows_p < whole.rows_p and cut.words.size < whole.words.size
    tables = mo.upload_metal_table_bank(bank)
    a, b = (mo.upload_metal_planes(p, tables) for p in (whole, cut))
    ids = np.arange(rows)
    assert np.array_equal(_bits(np.array(mo.metal_gather_rows(a, ids))), _bits(np.array(mo.metal_gather_rows(b, ids))))
    for path, m in (("gemv", 1), ("gemv", 4), ("p1", 8), ("p1", 40)):
        x = mx.array(np.random.default_rng(m).standard_normal((m, 64)).astype(np.float16))
        ya, yb = (np.array(PATHS[path](arrs, x, mx.float32)) for arrs in (a, b))
        assert np.array_equal(_bits(ya), _bits(yb)), path


def test_a_kernel_item_past_the_rows_the_words_hold_is_refused_by_name():
    planes, bank = sy.synth_planes("TESSERA_E2M1_K2", 1100, 64, fx.rung("TESSERA_E2M1_K2", "mixed"))
    arrs = mo.upload_metal_planes(planes, mo.upload_metal_table_bank(bank))
    assert (arrs.code_rows, arrs.rows_p) == (550, 576)
    x = mx.zeros((8, 64), mx.float16)
    with pytest.raises(GrammarError, match="decode rb128_mt1_s1_g1: items of 128 code rows"):
        mo.metal_dense_gemv(arrs, x[:1], mx.float32, mk.DecodeCfg(128, 1, 1, 1))
    stack, sbank = sy.synth_routed("TESSERA_E2M1_K2", E, HIDDEN, INTER, fx.rung("TESSERA_E2M1_K2", "mixed"))
    ra = mo.upload_metal_routed_stack(stack, mo.upload_metal_table_bank(sbank))
    assert (ra.gate.code_rows, ra.gate.rows_p) == (INTER // 2, 64)
    with pytest.raises(GrammarError, match="NAX tn 256: items of 128 code rows"):
        mo.metal_routed_swiglu(ra, mx.zeros((2, HIDDEN), mx.float16), mx.zeros((2, K_SLOTS), mx.int32),
                               plan=mo.RoutedPlan("nax", tm=16, tn=256))


@pytest.mark.parametrize("mutate", ["word", "table"])
def test_a_mutated_plane_fails_parity(mutate):
    """Negative control: the bound catches one flipped word or a perturbed table row."""
    planes, bank = sy.synth_planes("TESSERA_E4M3_K1", 1100, 64, 1408, seed=11)
    if mutate == "word":
        words = planes.words.copy()
        words[words.size // 3] ^= 0x00F0F0F0
        bad = sy.with_words(planes, words)
    else:
        row = bank.get(planes.table_key).copy()
        row[np.arange(0, row.size, 64)] ^= 0x08
        bad = dataclasses.replace(planes, table_key=sy.add_table(bank, row))
    arrs = mo.upload_metal_planes(bad, mo.upload_metal_table_bank(bank))
    x = np.random.default_rng(2).standard_normal((1, planes.cols)).astype(np.float32)
    y = np.array(mo.metal_dense(arrs, mx.array(x)))
    ok, _ = _within(y, ref.dense_a16_reference(x, planes, bank),
                    _bound(x, _weights(planes, bank), _gemv_n(planes.cols, mk.FAM_E4M3, 2)))
    assert not ok


def test_an_over_budget_threadgroup_schedule_is_refused_by_name():
    with pytest.raises(ValueError, match=r"tk_linear_dense_bf16_rb32_mt16_s8_g4.*threadgroup memory exceed the 32768 B"):
        mk.decode_kernel("linear", "dense", (mk.FAM_BF16,), mk.DecodeCfg(32, 16, 8, 4), 14, 512, 1, 4, False)
    with pytest.raises(ValueError, match=r"tk_nax_linear_sorted_bf16_float_tm128_tn256.*exceed the 32768 B"):
        mk.nax_kernel("linear", "sorted", (mk.FAM_BF16,), "float", 128, 256, 14, 512, 1, 4, False)
    assert mk.threadgroup_bytes("threadgroup float a[16];\n threadgroup uchar b[8];") == 72
    with pytest.raises(ValueError, match="matched"):
        mk.threadgroup_bytes("threadgroup float a[4][4];")


# ---------------------------------------------------------------------------
# routed experts
# ---------------------------------------------------------------------------

E, K_SLOTS, HIDDEN, INTER = 8, 2, 64, 96
STACKS = {
    "lockstep": dict(),
    "not_lockstep": dict(lockstep=False),
    "w13_ne_w2": dict(q256="split"),
    "strata": dict(strata=True),
    "per_expert_tables": dict(per_expert_tables=True),
}
SPLIT = {"TESSERA_BF16_K1": (1024, 1024, 768), "TESSERA_E4M3_K1": (1408, 1408, 1024), "TESSERA_E2M1_K2": (896, 896, 512)}
STRATA = {"TESSERA_BF16_K1": (768, 1024, 1280, 896), "TESSERA_E4M3_K1": (1024, 1408, 768, 1152),
          "TESSERA_E2M1_K2": (448, 896, 640, 1024)}


def _stack(family, kind):
    opts = dict(STACKS[kind])
    q256 = SPLIT[family] if opts.pop("q256", None) else fx.rung(family, "mixed")
    if opts.pop("strata", False):
        opts["strata"] = STRATA[family] * (E // 4)
    return sy.synth_routed(family, E, HIDDEN, INTER, q256, seed=len(kind), **opts)


def _routed_bound(x, ids, stack, bank, plan):
    """Per element of ``[T, k, H]``: gate/up bounds through SwiGLU, then down over ``h`` and its bound."""
    gate, up, down = stack.projections
    hidden, inter, n_experts = gate.experts[0].cols, down.experts[0].cols, len(gate.experts)
    n_gu = _gemv_n(hidden, 0, plan.gate_up.s) if plan.path == "decode" else _nax_n(hidden)
    n_d = _gemv_n(inter, 0, plan.down.s) if plan.path == "decode" else _nax_n(inter)
    out = np.zeros(ids.shape + (hidden,))
    x = x.astype(np.float64)
    for e in np.unique(ids[(ids >= 0) & (ids < n_experts)]):
        tok, slot = np.nonzero(ids == e)
        wg, wu, wd = (_weights(p.experts[e], bank) for p in (gate, up, down))
        xe = x[tok]
        g, u = xe @ wg.T, xe @ wu.T
        bg, bu = _bound(xe, wg, n_gu), _bound(xe, wu, n_gu)
        sg = g / (1 + np.exp(-g))
        bh = (SILU_D * bg * (np.abs(u) + bu) + np.abs(sg) * bu
              + SILU_ROUNDINGS * U * (np.abs(sg) + SILU_D * bg) * (np.abs(u) + bu))
        out[tok, slot] = bh @ np.abs(wd).T + _bound(np.abs(sg * u) + bh, wd, n_d)
    return out


@pytest.mark.parametrize("t", [1, 4, 6, 8, 16])
@pytest.mark.parametrize("kind", list(STACKS))
@pytest.mark.parametrize("family", fx.FAMILIES)
def test_routed_swiglu_matches_the_oracle(family, kind, t):
    stack, bank = _stack(family, kind)
    tables = mo.upload_metal_table_bank(bank)
    ra = mo.upload_metal_routed_stack(stack, tables)
    assert ra.lockstep == (kind != "not_lockstep")
    plan = mo.routed_plan(ra, t, K_SLOTS)
    assert plan.path == ("nax" if t * K_SLOTS > mo.NAX_ABOVE[ra.gate.fam] * E else "decode")
    rng = np.random.default_rng(t)
    ids = np.stack([rng.choice(E, K_SLOTS, replace=False) for _ in range(t)]).astype(np.int32)
    x = rng.standard_normal((t, HIDDEN)).astype(np.float16)
    want = ref.routed_swiglu_a16_reference(x.astype(np.float32), ids, stack, bank)
    y = mo.metal_routed_swiglu(ra, mx.array(x), mx.array(ids), mx.float32)
    ok, worst = _within(np.array(y), want, _routed_bound(x, ids, stack, bank, plan))
    assert ok, worst
    again = mo.metal_routed_swiglu(ra, mx.array(x), mx.array(ids), mx.float32)
    assert np.array_equal(_bits(np.array(y)), _bits(np.array(again))), "two routings, two answers"


@pytest.mark.parametrize("t", [1, 4, 16])
@pytest.mark.parametrize("family", fx.FAMILIES)
def test_a_cut_routed_stack_gives_the_whole_stacks_bits(family, t):
    """tessera#2695: decode (direct and sorted) and NAX read a stack whose units' last tiles are cut
    to the same bits as the whole stack."""
    q256 = fx.rung(family, "mixed")
    (whole, wbank), (cut, cbank) = (sy.synth_routed(family, E, HIDDEN, INTER, q256, seed=5, cut=c) for c in (False, True))
    assert all(c.words.size < w.words.size for c, w in zip(cut.projections, whole.projections))
    rng = np.random.default_rng(t)
    ids = np.stack([rng.choice(E, K_SLOTS, replace=False) for _ in range(t)]).astype(np.int32)
    x = mx.array(rng.standard_normal((t, HIDDEN)).astype(np.float16))
    ys = [np.array(mo.metal_routed_swiglu(mo.upload_metal_routed_stack(s, mo.upload_metal_table_bank(b)), x,
                                          mx.array(ids), mx.float32)) for s, b in ((whole, wbank), (cut, cbank))]
    assert np.array_equal(_bits(ys[0]), _bits(ys[1]))


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("t", [8, 16])
@pytest.mark.parametrize("family", fx.FAMILIES)
def test_routed_swiglu_matches_the_oracle_for_bf16_and_fp32_activations(family, t, dtype):
    stack, bank = _stack(family, "lockstep")
    ra = mo.upload_metal_routed_stack(stack, mo.upload_metal_table_bank(bank))
    plan = mo.routed_plan(ra, t, K_SLOTS)
    rng = np.random.default_rng(100 + t)
    ids = np.stack([rng.choice(E, K_SLOTS, replace=False) for _ in range(t)]).astype(np.int32)
    xm = mx.array(rng.standard_normal((t, HIDDEN)).astype(np.float32)).astype(DTYPES[dtype])
    x = _np(xm)
    want = ref.routed_swiglu_a16_reference(x, ids, stack, bank)
    y = mo.metal_routed_swiglu(ra, xm, mx.array(ids), mx.float32)
    ok, worst = _within(np.array(y), want, _routed_bound(x, ids, stack, bank, plan))
    assert ok, (dtype, t, worst)


@pytest.mark.parametrize("family", fx.FAMILIES)
def test_routed_swiglu_nax_tm32_and_non_kt_fallback(family):
    stack, bank = _stack(family, "lockstep")
    ra = mo.upload_metal_routed_stack(stack, mo.upload_metal_table_bank(bank))
    t = (mo.NAX_TM_SMALL_MAX + 2) * E // K_SLOTS
    plan = mo.routed_plan(ra, t, K_SLOTS)
    assert plan.path == "nax" and plan.tm == 32
    rng = np.random.default_rng(72)
    ids = np.stack([rng.choice(E, K_SLOTS, replace=False) for _ in range(t)]).astype(np.int32)
    x = rng.standard_normal((t, HIDDEN)).astype(np.float16)
    want = ref.routed_swiglu_a16_reference(x.astype(np.float32), ids, stack, bank)
    y = mo.metal_routed_swiglu(ra, mx.array(x), mx.array(ids), mx.float32)
    ok, worst = _within(np.array(y), want, _routed_bound(x, ids, stack, bank, plan))
    assert ok, ("tm32", worst)

    non_kt_inter = 48
    assert non_kt_inter % mk.KT != 0
    s2, b2 = sy.synth_routed(family, E, HIDDEN, non_kt_inter, fx.rung(family, "mixed"), seed=19)
    ra2 = mo.upload_metal_routed_stack(s2, mo.upload_metal_table_bank(b2))
    p2 = mo.routed_plan(ra2, 16, K_SLOTS)
    assert p2.path == "decode" and p2.gate_up.mt == mo.MT_MAX
    assert mo.routed_plan(ra2, 256, K_SLOTS).gate_up.mt == mo.MT_MAX
    ids2 = np.stack([rng.choice(E, K_SLOTS, replace=False) for _ in range(16)]).astype(np.int32)
    x2 = rng.standard_normal((16, HIDDEN)).astype(np.float16)
    want2 = ref.routed_swiglu_a16_reference(x2.astype(np.float32), ids2, s2, b2)
    y2 = mo.metal_routed_swiglu(ra2, mx.array(x2), mx.array(ids2), mx.float32)
    ok2, worst2 = _within(np.array(y2), want2, _routed_bound(x2, ids2, s2, b2, p2))
    assert ok2, ("non_kt", worst2)


@pytest.mark.parametrize("t", [1, 8, 16])
@pytest.mark.parametrize("family", fx.FAMILIES)
def test_routed_ids_out_of_range_are_nan_rows_and_read_nothing(family, t):
    stack, bank = _stack(family, "lockstep")
    ra = mo.upload_metal_routed_stack(stack, mo.upload_metal_table_bank(bank))
    rng = np.random.default_rng(3)
    ids = np.stack([rng.choice(E, K_SLOTS, replace=False) for _ in range(t)]).astype(np.int64)
    ids[0, 0], ids[-1, -1] = -1, E
    x = rng.standard_normal((t, HIDDEN)).astype(np.float16)
    y = np.array(mo.metal_routed_swiglu(ra, mx.array(x), mx.array(ids), mx.float32))
    bad = (ids < 0) | (ids >= E)
    assert np.isnan(y[bad]).all() and not np.isnan(y[~bad]).any()
    good = np.where(bad, 0, ids)
    want = ref.routed_swiglu_a16_reference(x.astype(np.float32), good, stack, bank)
    ok, worst = _within(y[~bad], want[~bad], _routed_bound(x, good, stack, bank, mo.routed_plan(ra, t, K_SLOTS))[~bad])
    assert ok, worst


def test_routed_tables_follow_the_plan_as_objects():
    stack, bank = _stack("TESSERA_E4M3_K1", "lockstep")
    tables = mo.upload_metal_table_bank(bank)
    ra = mo.upload_metal_routed_stack(stack, tables)
    assert ra.gate.lut is ra.up.lut is ra.down.lut and ra.gate.tstride == 0 and len(tables) == 2
    per, bank2 = _stack("TESSERA_E4M3_K1", "per_expert_tables")
    rp = mo.upload_metal_routed_stack(per, mo.upload_metal_table_bank(bank2))
    assert rp.gate.tstride == 1 << 14 and rp.gate.lut.shape == (E, 1 << 14)


def test_routed_empty_calls():
    stack, bank = _stack("TESSERA_BF16_K1", "lockstep")
    ra = mo.upload_metal_routed_stack(stack, mo.upload_metal_table_bank(bank))
    assert mo.metal_routed_swiglu(ra, mx.zeros((0, HIDDEN)), mx.zeros((0, 2), mx.int32)).shape == (0, 2, HIDDEN)
    assert mo.metal_routed_swiglu(ra, mx.zeros((3, HIDDEN)), mx.zeros((3, 0), mx.int32)).shape == (3, 0, HIDDEN)


# ---------------------------------------------------------------------------
# the mlx.nn modules: the metal_serve swap contract
# ---------------------------------------------------------------------------


def _assert_holds_no_weights(module):
    assert tree_flatten(module.parameters()) == [] and module.children() == {}
    module.load_weights([], strict=True)
    with pytest.raises(ValueError):
        module.load_weights([("weight", mx.zeros((1,)))], strict=True)


@pytest.mark.parametrize("family", fx.FAMILIES)
def test_linear_serves_one_unit_or_a_fused_unit(family):
    blob, weights = fx.fused_blob_with_weights(family, names=("q_proj", "k_proj", "v_proj"))
    bank = mp.MetalTableBank()
    fused = mp.prepare_metal_fused(blob, bank)
    tables = mm.upload_tables(bank)
    x = np.random.default_rng(0).standard_normal((2, 3, 32)).astype(np.float32)
    want = np.concatenate([x @ weights[n].T for n in ("q_proj", "k_proj", "v_proj")], axis=-1)
    for given in (fused, tuple(p for _, p in fused.roles), [p for _, p in fused.roles]):
        lin = mm.TesseraMetalLinear(given, tables)
        _assert_holds_no_weights(lin)
        y = np.array(lin(mx.array(x)))
        assert y.shape == (2, 3, 48) and lin.calls == 1
        assert np.abs(y - want).max() <= 1e-4 * np.abs(want).max()
    single = mm.TesseraMetalLinear(fused.roles[0][1], tables)
    assert np.allclose(np.array(single(mx.array(x))), want[..., :16], rtol=0, atol=1e-4 * np.abs(want).max())


def test_switch_glu_and_embedding_hold_no_weights_and_count_calls():
    stack, bank = _stack("TESSERA_BF16_K1", "lockstep")
    tables = mm.upload_tables(bank)
    glu = mm.TesseraMetalSwitchGLU(stack, tables)
    _assert_holds_no_weights(glu)
    ids = mx.array(np.array([[[1, 3], [0, 7]]], np.int32))
    y = glu(mx.zeros((1, 2, HIDDEN), mx.float16), ids)
    assert y.shape == (1, 2, K_SLOTS, HIDDEN) and glu.calls == 1

    planes, vbank = sy.synth_planes("TESSERA_E2M1_K2", 1100, 64, 896, seed=4)
    emb = mm.TesseraMetalEmbedding(mp.MetalTiedVocab(planes), mm.upload_tables(vbank))
    _assert_holds_no_weights(emb)
    ids = mx.array(np.array([[0, 5, 1099], [7, 8, 9]], np.int32))
    rows = emb(ids)
    assert rows.shape == (2, 3, 64) and rows.dtype == mx.bfloat16 and emb.calls == 1
    want = ref.gather_metal_rows(planes, vbank, np.array(ids).reshape(-1)).reshape(2, 3, 64)
    assert np.array_equal(_np(rows), _np(mx.array(want).astype(mx.bfloat16)))
    x = mx.array(np.random.default_rng(1).standard_normal((1, 64)).astype(np.float16))
    logits = emb.as_linear(x)
    assert logits.shape == (1, 1100) and emb.linear_calls == 1
    assert np.array_equal(_np(logits), _np(mo.metal_dense(emb._unit, x)))
    parent = nn.Module()
    parent.embed, parent.norm = emb, nn.RMSNorm(64)
    assert [k for k, _ in tree_flatten(parent.parameters())] == ["norm.weight"]
    parent.load_weights([("norm.weight", mx.ones((64,)))], strict=True)


# ---------------------------------------------------------------------------
# the compiler audit: every kernel the dispatch emits, built with -Wall -Wextra
# ---------------------------------------------------------------------------


def _dispatch_roster(family):
    """One call per kernel variant the dispatch can emit for ``family`` at its units' rate ceiling, at each
    activation dtype: dense (GEMV mt 1 / 2 / 4, P2 tm 16 / 32 / 64, P1), gather, and routed (direct;
    sorted mt 1 / 2 / 4, which a K % 32 != 0 stack reaches; NAX tm 16 / 32; lockstep and not) with int32
    and uint32 ids.  For BF16, also every widened rate ceiling 9..14 of the contract's run tables on each dense
    path and gather (float16)."""
    planes, bank = _dense_unit(family)
    arrs = mo.upload_metal_planes(planes, mo.upload_metal_table_bank(bank))
    calls = [lambda d=d, i=i: mo.metal_gather_rows(arrs, i, out_dtype=d)
             for d in (mx.float32, mx.bfloat16) for i in ([0, 1], mx.array(np.array([0, 1], np.uint32)))]
    dense_ms = sorted({1, 2, mo.GEMV_M_MAX, mo.GEMV_M_MAX + 1, 20, 192})
    routed_ts = (1, E // K_SLOTS, 3 * E // (2 * K_SLOTS), 2 * E // K_SLOTS, 3 * E // K_SLOTS,
                 (mo.NAX_TM_SMALL_MAX + 2) * E // K_SLOTS)
    routed = []
    for kind in ("lockstep", "not_lockstep"):
        stack, sbank = _stack(family, kind)
        nkt_stack, nkt_bank = sy.synth_routed(
            family, E, HIDDEN, 48, fx.rung(family, "mixed"), seed=19, lockstep=(kind == "lockstep"))
        routed.append((mo.upload_metal_routed_stack(stack, mo.upload_metal_table_bank(sbank)),
                       mo.upload_metal_routed_stack(nkt_stack, mo.upload_metal_table_bank(nkt_bank))))
    for dtype in DTYPES.values():
        calls += [lambda m=m, d=dtype: mo.metal_dense(arrs, mx.zeros((m, planes.cols), d)) for m in dense_ms]
        for ra, nkt in routed:
            calls += [lambda t=t, d=dtype, ra=ra, ids=ids: mo.metal_routed_swiglu(
                ra, mx.zeros((t, HIDDEN), d), mx.array(np.tile(np.arange(K_SLOTS, dtype=ids), (t, 1))))
                for t in routed_ts for ids in (np.int32, np.uint32)]
            calls.append(lambda d=dtype, nkt=nkt: mo.metal_routed_swiglu(
                nkt, mx.zeros((4 * E // K_SLOTS, HIDDEN), d),
                mx.array(np.tile(np.arange(K_SLOTS, dtype=np.int32), (4 * E // K_SLOTS, 1)))))
    if family == "TESSERA_BF16_K1":
        widest = {max(t): t for t in _widened_run_tables()}
        for run_table in widest.values():
            wide, wbank = sy.synth_planes(family, 1100, 64, 1024, rates=np.resize(np.array(run_table), 64))
            warrs = mo.upload_metal_planes(wide, mo.upload_metal_table_bank(wbank))
            calls.append(lambda a=warrs: mo.metal_gather_rows(a, [0, 1]))
            calls += [lambda a=warrs, m=m: mo.metal_dense(a, mx.zeros((m, 64), mx.float16))
                      for m in (1, mo.GEMV_M_MAX + 1)]
    return calls


def test_every_emitted_kernel_compiles_without_a_warning(tmp_path, monkeypatch, capfd):
    xcrun = shutil.which("xcrun")
    assert xcrun, "the Metal compiler audit needs xcrun (Xcode)"
    original, names = mx.fast.metal_kernel, set()

    def verbose(**kw):
        names.add(kw["name"])
        kern = original(**kw)
        return lambda **call: kern(**call, verbose=True)
    monkeypatch.setattr(mx.fast, "metal_kernel", verbose)
    for factory in (mk.gather_kernel, mk.decode_kernel, mk.route_kernel, mk.nax_kernel, mk.chunk_decode_kernel,
                    mk.chunk_nax_kernel):
        factory.cache_clear()
    capfd.readouterr()
    for family in fx.FAMILIES:
        for call in _dispatch_roster(family):
            mx.eval(call())
    text = capfd.readouterr().out
    for factory in (mk.gather_kernel, mk.decode_kernel, mk.route_kernel, mk.nax_kernel, mk.chunk_decode_kernel,
                    mk.chunk_nax_kernel):
        factory.cache_clear()
    blocks = dict(re.findall(r"Generated source code for `([^`]+)`:\s*\n(?:```[a-z]*\n)?(.*?)(?=\n```|\n[^\n]*Generated source code for|\Z)",
                             text, re.S))
    assert names and set(blocks) == names, sorted(names ^ set(blocks))
    failures = {}
    for name, body in blocks.items():
        path = tmp_path / f"{name}.metal"
        path.write_text("#include <metal_stdlib>\ntypedef half float16_t;\ntypedef bfloat bfloat16_t;\n" + body)
        res = subprocess.run([xcrun, "-sdk", "macosx", "metal", "-std=metal4.1", "-Wall", "-Wextra", "-c", str(path),
                              "-o", str(path.with_suffix(".air"))], capture_output=True, text=True)
        if res.returncode or "warning:" in res.stderr:
            failures[name] = res.stderr[:2000]
    print(f"metal audit: {len(blocks)} kernels, {len(failures)} with an error or warning")
    assert not failures, failures
