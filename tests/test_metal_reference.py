"""The Metal planes' oracle against the reference decoder (tessera#2567).

Torch lane; the ``.bytes`` lane omits torch and NumPy and collects 0 tests.  ``metal_reference``
reads the tile-word planes bit by bit; ``decode.reconstruct_unit`` is the weights it must equal,
bit for bit (``-0.0`` and ``+0.0`` are different bits).
"""
from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

import _metal_fixtures as fx  # noqa: E402
from tessera import metal_planes as mp  # noqa: E402
from tessera import metal_reference as ref  # noqa: E402
from tessera.errors import GrammarError  # noqa: E402

CUTS = {"whole": ((0, None), (0, None)), "rows": ((0.5, None), (0, None)),
        "cols": ((0, None), (0, 0.5)), "both": ((0.5, None), (0.5, None))}


def _cut(kind, rows, cols):
    (r0, _), (c0, _) = CUTS[kind]
    r0, c0 = int(r0 * rows), int(c0 * cols)
    return (r0, rows), (c0, cols)


def _bits(a):
    return np.ascontiguousarray(a, np.float32).view(np.uint32)


def _weights(family, kind="uniform", size="compact", seed=1):
    """``(blob, reference weights float32 [rows, cols])``."""
    blob, unit, forests = fx.unit(family, kind, size, seed=seed)
    return blob, fx.reference(unit, forests)


# ---------------------------------------------------------------------------
# the value tables
# ---------------------------------------------------------------------------


def test_e4m3_bytes_are_the_hardware_floats():
    codes = np.arange(256, dtype=np.uint8)
    torch_value = torch.from_numpy(codes.copy()).view(torch.float8_e4m3fn).float().numpy()
    got = ref.e4m3fn_to_float32(codes)
    nan = np.isnan(torch_value)
    assert nan[0x7F] and nan[0xFF] and int(nan.sum()) == 2
    assert np.isnan(got[nan]).all()
    assert np.array_equal(_bits(got)[~nan], _bits(torch_value)[~nan])
    assert ref.e4m3fn_to_float32(np.array([0x7E, 0xFE, 0x80, 0x00], np.uint8)).tolist() == [
        448.0, -448.0, -0.0, 0.0]
    assert math.copysign(1, float(ref.e4m3fn_to_float32(np.uint8(0x80)))) == -1


def test_bf16_bits_are_the_hardware_floats():
    bits = np.arange(-(1 << 15), 1 << 15, dtype=np.int16)
    want = torch.from_numpy(bits.copy()).view(torch.bfloat16).float().numpy()
    got = ref.bf16_int16_to_float32(bits)
    nan = np.isnan(want)
    assert np.array_equal(_bits(got)[~nan], _bits(want)[~nan]) and np.isnan(got[nan]).all()
    assert _bits(ref.bf16_int16_to_float32(np.array([0, -(1 << 15)], np.int16))).tolist() == [0, 0x80000000]


def test_e2m1_nibbles_are_the_hardware_floats():
    want = ref.e2m1_nibble_to_float32(np.arange(16, dtype=np.uint8))
    assert want.tolist() == [0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6]
    assert math.copysign(1, want[8]) == -1 and math.copysign(1, want[0]) == 1


# ---------------------------------------------------------------------------
# decode and gather against reconstruct_unit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cut", list(CUTS))
@pytest.mark.parametrize("kind", ["uniform", "mixed"])
@pytest.mark.parametrize("family", fx.FAMILIES)
def test_decode_is_bit_exact_against_the_reference_decoder(family, kind, cut):
    blob, want = _weights(family, kind)
    (r0, r1), (c0, c1) = _cut(cut, *want.shape)
    bank = mp.MetalTableBank()
    planes = mp.prepare_metal_unit(blob, bank, rows=(r0, r1), cols=(c0, c1))
    assert (planes.row_offset != 0) == (cut in ("rows", "both")) and planes.initial_state.any() == (planes.row_offset != 0)
    got = ref.decode_metal_weights(planes, bank)
    assert got.dtype == np.float32 and got.shape == (r1 - r0, c1 - c0)
    assert np.array_equal(_bits(got), _bits(want[r0:r1, c0:c1]))


@pytest.mark.parametrize("kind", ["uniform", "mixed", "wide"])
@pytest.mark.parametrize("family", fx.FAMILIES)
def test_decode_is_bit_exact_over_more_than_one_tile(family, kind):
    blob, want = _weights(family, kind, "multitile")
    bank = mp.MetalTableBank()
    planes = mp.prepare_metal_unit(blob, bank)
    assert planes.n_tiles == 2
    assert np.array_equal(_bits(ref.decode_metal_weights(planes, bank)), _bits(want))
    half = planes.rows // 2 - planes.rows // 2 % 2
    cut = mp.prepare_metal_unit(blob, bank, rows=(half, planes.rows))
    assert np.array_equal(_bits(ref.decode_metal_weights(cut, bank)), _bits(want[half:]))


def _zero_some_entries(table, grid_name, negative):
    """The table with every fourth state's value ``+0.0`` (or ``-0.0``): a nibble at a time on the pair grid."""
    table = table.copy()
    zero = {"BF16": -(1 << 15), "E4M3": 0x80}.get(grid_name, 0x88) if negative else 0
    table[np.arange(table.size) % 4 == 0] = zero
    return table


@pytest.mark.parametrize("family", fx.FAMILIES)
def test_a_negative_zero_keeps_its_sign_bit_through_decode_and_gather(family):
    """Two tables that differ only in the sign of their zeros decode to weights that differ only in the sign of their zeros."""
    blob, want = _weights(family, "mixed")
    bank = mp.MetalTableBank()
    planes = mp.prepare_metal_unit(blob, bank)
    banks = []
    for negative in (False, True):
        banks.append(mp.MetalTableBank())
        banks[-1]._rows[planes.table_key] = mp._align16(
            _zero_some_entries(bank.get(planes.table_key), planes.grid_name, negative))
    ids = np.arange(planes.rows, dtype=np.int64)
    for read in (lambda b: ref.decode_metal_weights(planes, b), lambda b: ref.gather_metal_rows(planes, b, ids)):
        positive, negative = (read(b) for b in banks)
        zero = positive == 0
        assert zero.any() and not np.signbit(positive[zero]).any()
        flipped = np.signbit(negative[zero])
        assert (negative[zero] == 0).all() and flipped.any()
        assert flipped.all() or planes.arity == 2, "a pair's other row may be an untouched +0"
        assert np.array_equal(_bits(negative[~zero]), _bits(positive[~zero]))
        assert np.array_equal(_bits(positive[~zero]), _bits(want[~zero])), "every other state is untouched"
        assert not np.array_equal(_bits(positive), _bits(negative)), "+0.0 and -0.0 are different bits"


def _tau_ids(planes):
    """Rows at code row 0, inside the first ``tau`` codes, across the tile boundary and at the end."""
    rate = int(planes.runs[-1, 0])
    tau = -(-planes.window_bits // rate)
    codes = [0, 1, tau - 1, tau, tau + 1, 509, 510, 511, 512, 513, 514, 515, planes.code_rows - 1]
    rows = [c * planes.arity + o for c in codes if 0 <= c < planes.code_rows for o in range(planes.arity)]
    return np.array(sorted(set(rows)), np.int64)


@pytest.mark.parametrize("cut, kind", [("whole", "uniform"), ("whole", "mixed"), ("whole", "wide"),
                                       ("rows", "uniform"), ("rows", "mixed"), ("both", "uniform"), ("both", "mixed")])
@pytest.mark.parametrize("family", fx.FAMILIES)
def test_gather_is_bit_exact_against_the_reference_decoder(family, kind, cut):
    size = "multitile" if cut == "whole" else "compact"
    blob, want = _weights(family, kind, size)
    (r0, r1), (c0, c1) = _cut(cut, *want.shape)
    bank = mp.MetalTableBank()
    planes = mp.prepare_metal_unit(blob, bank, rows=(r0, r1), cols=(c0, c1))
    ids = _tau_ids(planes) if size == "multitile" else np.arange(planes.rows, dtype=np.int64)
    ids = np.concatenate([ids, ids[::-1]])
    got = ref.gather_metal_rows(planes, bank, ids)
    assert got.dtype == np.float32 and got.shape == (ids.size, planes.cols)
    assert np.array_equal(_bits(got), _bits(want[r0:r1, c0:c1][ids]))
    assert np.array_equal(_bits(got), _bits(ref.decode_metal_weights(planes, bank)[ids]))


def test_gather_reads_odd_and_even_rows_of_a_code_pair():
    family = "TESSERA_E2M1_K2"
    blob, want = _weights(family, "mixed", "multitile")
    bank = mp.MetalTableBank()
    planes = mp.prepare_metal_unit(blob, bank)
    assert planes.arity == 2
    for ids in ([0], [1], [2 * 511], [2 * 511 + 1], [2 * 512], [2 * 512 + 1], [planes.rows - 1]):
        got = ref.gather_metal_rows(planes, bank, np.array(ids))
        assert np.array_equal(_bits(got), _bits(want[ids]))
    assert ref.gather_metal_rows(planes, bank, np.array([], np.int64)).shape == (0, planes.cols)


@pytest.mark.parametrize("ids, match", [
    (np.array([-1]), "ids"), (np.array([64]), "ids"), (np.array([0.0]), "ids"),
    (np.array([[0]]), "ids"), (np.array([True]), "ids"), (np.array(["a"]), "ids"), ([0, 64], "ids")])
def test_gather_refuses_a_bad_id_by_name(ids, match):
    blob, _ = _weights("TESSERA_BF16_K1")
    bank = mp.MetalTableBank()
    planes = mp.prepare_metal_unit(blob, bank)
    with pytest.raises(GrammarError, match=match):
        ref.gather_metal_rows(planes, bank, ids)


def test_the_oracle_refuses_a_forged_plane_before_reading_it():
    import dataclasses

    blob, _ = _weights("TESSERA_E4M3_K1")
    bank = mp.MetalTableBank()
    planes = mp.prepare_metal_unit(blob, bank)
    forged = dataclasses.replace(planes, perm=mp._align16(np.zeros_like(planes.perm)))
    for fn in (lambda: ref.decode_metal_weights(forged, bank), lambda: ref.gather_metal_rows(forged, bank, np.array([0]))):
        with pytest.raises(GrammarError, match="not a permutation"):
            fn()


# ---------------------------------------------------------------------------
# A16 math
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", fx.FAMILIES)
def test_dense_a16_is_the_float64_product_of_the_reference_weights(family):
    blob, want = _weights(family)
    bank = mp.MetalTableBank()
    planes = mp.prepare_metal_unit(blob, bank)
    rng = np.random.default_rng(0)
    for x in (rng.standard_normal((3, planes.cols)).astype(np.float32),
              rng.standard_normal((2, 5, planes.cols)).astype(np.float16),
              rng.standard_normal(planes.cols)):
        got = ref.dense_a16_reference(x, planes, bank)
        assert got.dtype == np.float32 and got.shape == (*x.shape[:-1], planes.rows)
        assert np.array_equal(_bits(got), _bits((x.astype(np.float64) @ want.astype(np.float64).T)))
    with pytest.raises(GrammarError, match="x:"):
        ref.dense_a16_reference(np.zeros((1, planes.cols + 1), np.float32), planes, bank)
    with pytest.raises(GrammarError, match="x:"):
        ref.dense_a16_reference(np.zeros((1, planes.cols), np.int32), planes, bank)


@pytest.mark.parametrize("family", fx.FAMILIES)
def test_fused_per_role_rungs_and_tied_vocab_decode_bit_exact(family):
    """Per-role fused containers (different q256 rungs) and tied vocabularies decode bit-exact."""
    blob, want_roles = fx.fused_blob_with_weights(family, ("gate_proj", "up_proj"), ("uniform", "mixed"))
    bank = mp.MetalTableBank()
    fused = mp.prepare_metal_fused(blob, bank)
    role_runs = []
    for role_name, planes in fused.roles:
        role_runs.append(tuple(int(r) for r in planes.runs[:, 0]))
        assert np.array_equal(_bits(ref.decode_metal_weights(planes, bank)), _bits(want_roles[role_name]))
    assert len(set(role_runs)) == 2, "fused members carry distinct per-role q256 rate tables"

    vocab_blob, vocab_want = _weights(family, "mixed", "multitile")
    vocab = mp.prepare_metal_tied_vocab(vocab_blob, bank)
    assert np.array_equal(_bits(ref.decode_metal_weights(vocab.planes, bank)), _bits(vocab_want))
    ids = np.array([0, 1, 511, 512, 513, vocab_want.shape[0] - 1], dtype=np.int64)
    assert np.array_equal(_bits(ref.gather_metal_rows(vocab.planes, bank, ids)), _bits(vocab_want[ids]))


def _simulate_gemv(x_f32: np.ndarray, w_f32: np.ndarray, k_splits: int, dtype=np.float32) -> np.ndarray:
    """Simulate the ``dtype`` lane accumulation + 5-level butterfly + sequential S-split merge."""
    m, k = x_f32.shape
    rows = w_f32.shape[0]
    x64, w64 = x_f32.astype(np.float64), w_f32.astype(np.float64)
    partials = np.zeros((k_splits, m, rows), dtype=dtype)
    chunk = math.ceil(k / k_splits)
    for s in range(k_splits):
        k0, k1 = s * chunk, min(k, (s + 1) * chunk)
        lanes = np.zeros((m, rows, 32), dtype=dtype)
        for col in range(k0, k1):
            lane = (col - k0) & 31
            # A float64 multiply (exact for two float32s) and add, then one cast to ``dtype``: the add
            # rounds twice, not once as an FMA does, and the result still sits inside the Higham bound.
            lanes[:, :, lane] = (x64[:, col:col + 1] * w64[:, col][None, :] + lanes[:, :, lane].astype(np.float64)).astype(dtype)
        for stride in (16, 8, 4, 2, 1):
            lanes[:, :, :stride] = (lanes[:, :, :stride] + lanes[:, :, stride:2 * stride]).astype(dtype)
        partials[s] = lanes[:, :, 0]
    acc = partials[0].copy()
    for s in range(1, k_splits):
        acc = (acc + partials[s]).astype(dtype)
    return acc


@pytest.mark.parametrize("k_splits", [1, 2, 4])
@pytest.mark.parametrize("family", fx.FAMILIES)
def test_the_higham_bound_covers_the_simulated_fp32_gemv(family, k_splits):
    blob, want = _weights(family)
    bank = mp.MetalTableBank()
    planes = mp.prepare_metal_unit(blob, bank)
    x = np.random.default_rng(1).standard_normal((2, planes.cols)).astype(np.float32)
    bound = ref.higham_gemv_bound(x, planes, bank, k_splits=k_splits)
    exact = x.astype(np.float64) @ want.astype(np.float64).T
    err = np.abs(_simulate_gemv(x, want, k_splits).astype(np.float64) - exact)
    assert (bound > 0).all() and (err <= bound).all()
    # Negative control: the same lanes, tree and merge accumulated in float16 owe the float32 bound nothing.
    low = np.abs(_simulate_gemv(x, want, k_splits, np.float16).astype(np.float64) - exact)
    assert (low > bound).any(), "the bound must be tight enough to refuse a float16 accumulator"
    with pytest.raises(GrammarError, match="k_splits"):
        ref.higham_gemv_bound(x, planes, bank, k_splits=0)
    with pytest.raises(GrammarError, match="Higham bound undefined"):
        ref.higham_gemv_bound(x, planes, bank, k_splits=1 << 24)


def _expert_weights(family, odd_seed):
    blobs, weights = fx.routed_experts(family, odd_seed=odd_seed)
    return blobs, [{p: w.astype(np.float64) for p, w in expert.items()} for expert in weights]


def _swiglu(x, w):
    g = w["gate_proj"] @ x
    return w["down_proj"] @ (g / (1 + np.exp(-g)) * (w["up_proj"] @ x))


@pytest.mark.parametrize("odd_seed", [None, 5], ids=["shared-tables", "per-expert-tables"])
@pytest.mark.parametrize("family", fx.FAMILIES)
def test_routed_swiglu_is_the_float64_chain_of_the_reference_weights(family, odd_seed):
    blobs, want = _expert_weights(family, odd_seed)
    bank = mp.MetalTableBank()
    stack = mp.prepare_metal_routed(blobs, bank)
    assert (stack.table_plan[1][0] != 1) == (odd_seed is not None)
    rng = np.random.default_rng(2)
    x = rng.standard_normal((3, fx.HIDDEN)).astype(np.float32)
    ids = np.array([[0, 1], [1, 3], [2, 2]])
    got = ref.routed_swiglu_a16_reference(x, ids, stack, bank)
    assert got.dtype == np.float32 and got.shape == (3, 2, fx.HIDDEN)
    for t in range(3):
        for j in range(2):
            expect = _swiglu(x[t].astype(np.float64), want[ids[t, j]]).astype(np.float32)
            assert np.array_equal(_bits(got[t, j]), _bits(expect))


def test_routed_swiglu_refuses_a_bad_expert_or_shape_by_name():
    blobs, _ = _expert_weights("TESSERA_BF16_K1", None)
    bank = mp.MetalTableBank()
    stack = mp.prepare_metal_routed(blobs, bank)
    x = np.zeros((2, fx.HIDDEN), np.float32)
    for ids in (np.array([[4], [0]]), np.array([[-1], [0]]), np.array([[0.0], [0.0]]), np.array([0, 1]), np.array([[0]])):
        with pytest.raises(GrammarError, match="topk_ids"):
            ref.routed_swiglu_a16_reference(x, ids, stack, bank)
    with pytest.raises(GrammarError, match="x:"):
        ref.routed_swiglu_a16_reference(np.zeros((2, fx.HIDDEN + 16), np.float32), np.array([[0], [0]]), stack, bank)
