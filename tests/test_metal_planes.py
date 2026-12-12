"""Apple Silicon Metal prepared planes (tessera#2567): bytes, tables, refusals.

Torch lane; the ``.bytes`` lane omits torch and NumPy and collects 0 tests.  Nothing here runs
on a GPU: the planes are held against the bytes ``compact_prep`` prepares and the tables
``unit_codec`` serves, and the decode is held in ``test_metal_reference.py``.
"""
from __future__ import annotations

import dataclasses
import importlib
import sys
from importlib.abc import MetaPathFinder

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

import _metal_fixtures as fx  # noqa: E402
from tessera import metal_planes as mp  # noqa: E402
from tessera.compact_prep import prepare_window_compact, prepare_window_lut_compact  # noqa: E402
from tessera.errors import GrammarError  # noqa: E402
from tessera.serving.contract import cached_serving_contract  # noqa: E402
from tessera.unit_codec import parse_compact_wire, served_table_sha256  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _prepared(family, kind="uniform", size="compact", bank=None, **kw):
    bank = bank or mp.MetalTableBank()
    return mp.prepare_metal_unit(fx.unit(family, kind, size)[0], bank, **kw), bank


def _repacked(family, blob, **cut):
    wire = parse_compact_wire(blob, device="cpu", name="w")
    if fx.WIRE_FORMATS[family]["allowable_rungs"]["wire"]["plane"] == "lut16":
        return prepare_window_lut_compact(wire, device="cpu", tail=mp.TAIL_ROWS // wire.metadata.grid.arity, **cut)
    return prepare_window_compact(wire, device="cpu", rate_max=mp.served_metal_formats()[family]["max_rate"], **cut)


# ---------------------------------------------------------------------------
# what the contract admits
# ---------------------------------------------------------------------------


def test_the_served_formats_are_the_contracts():
    formats = mp.served_metal_formats()
    wire_formats = [f for f in cached_serving_contract()["formats"] if f["kind"] == "tessera_wire"]
    assert set(formats) == {f["family"] for f in wire_formats} == set(fx.FAMILIES)
    for f in wire_formats:
        got, wire = formats[f["family"]], f["allowable_rungs"]["wire"]
        assert (got["grid"], got["body"], got["span"], got["plane"], got["window_bits"]) == (
            f["grid"], wire["body"], wire["span"], wire["plane"], wire["window_bits"])
        assert got["code_arity"] == f["allowable_rungs"]["code_arity"]
        assert got["run_tables"] == frozenset(tuple(r) for r in f["allowable_rungs"]["run_tables"])
        assert got["max_rate"] == max(r for run in f["allowable_rungs"]["run_tables"] for r in run)


@pytest.mark.parametrize("family", fx.FAMILIES)
def test_an_unserved_wire_is_refused_by_name(family):
    """A research window width is in no served format."""
    blob, _, _ = fx.encoded(family, 16, 32, fx.rung(family, "uniform"), 1, window_bits=12)
    with pytest.raises(GrammarError, match="in no served format"):
        mp.prepare_metal_unit(blob, mp.MetalTableBank())


def test_a_post_decode_transform_is_refused_by_name(monkeypatch):
    from tessera.diagonals import Diagonals

    family = "TESSERA_BF16_K1"
    wire = parse_compact_wire(fx.unit(family)[0], device="cpu", name="w")
    ones = lambda n: torch.ones(n, dtype=torch.float16)  # noqa: E731
    for change, match in ((dict(diagonals=Diagonals(sv=ones(16), su=ones(512))), "diagonals"),
                          (dict(n_released=1), "released positions")):
        forged = dataclasses.replace(wire, metadata=dataclasses.replace(wire.metadata, **change))
        with pytest.raises(GrammarError, match=match):
            mp._planes_of(forged, mp.MetalTableBank(), None, None, None, "w")


@pytest.mark.parametrize("family", fx.FAMILIES)
def test_the_contracts_widest_rate_is_prepared_by_default_and_refused_below_it(family):
    blob, unit, _ = fx.unit(family, "wide", "multitile")
    top = mp.served_metal_formats()[family]["max_rate"]
    planes = mp.prepare_metal_unit(blob, mp.MetalTableBank())
    assert planes.runs[-1, 0] == top == max(int(r) for r in unit.rates)
    with pytest.raises(GrammarError, match="rate"):
        mp.prepare_metal_unit(blob, mp.MetalTableBank(), rate_max=top - 1)
    assert (top > mp.WINDOW_GEMM_RATE_MAX) == (family == "TESSERA_BF16_K1")
    if top > mp.WINDOW_GEMM_RATE_MAX:
        with pytest.raises(GrammarError, match="rate"):
            mp.prepare_metal_routed([{"w1": blob, "w3": blob, "w2": blob}], mp.MetalTableBank())
        with pytest.raises(GrammarError, match="routed rate_max"):
            mp.prepare_metal_routed([{"w1": blob, "w3": blob, "w2": blob}], mp.MetalTableBank(), rate_max=top)


def test_a_routed_stack_takes_rate_max_none_as_the_window_gemm_max():
    blobs, _ = fx.routed_experts("TESSERA_E2M1_K2", n_experts=2)
    got = mp.prepare_metal_routed(blobs, mp.MetalTableBank(), rate_max=None)
    want = mp.prepare_metal_routed(blobs, mp.MetalTableBank(), rate_max=mp.WINDOW_GEMM_RATE_MAX)
    assert np.array_equal(got.projections[0].words, want.projections[0].words)


def test_a_rate_above_the_contracts_is_refused():
    family = "TESSERA_E4M3_K1"
    with pytest.raises(GrammarError, match="above the contract's"):
        _prepared(family, rate_max=mp.served_metal_formats()[family]["max_rate"] + 1)
    blob = fx.unit("TESSERA_BF16_K1")[0]
    with pytest.raises(GrammarError, match="rates"):
        mp.prepare_metal_unit(blob, mp.MetalTableBank(), rate_max=2)


# ---------------------------------------------------------------------------
# the planes are the prepared bytes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("size", ["compact", "multitile"])
@pytest.mark.parametrize("kind", ["uniform", "mixed"])
@pytest.mark.parametrize("family", fx.FAMILIES)
def test_the_words_are_the_prepared_words_byte_for_byte(family, kind, size):
    planes, bank = _prepared(family, kind, size)
    unit = _repacked(family, fx.unit(family, kind, size)[0])
    rep = unit.rep
    assert planes.words.tobytes() == rep.words.numpy().tobytes()
    for field in ("tile_words", "n_tiles", "rows_p"):
        assert getattr(planes, field) == int(getattr(rep, field))
    assert np.array_equal(planes.perm, rep.perm.numpy()) and np.array_equal(planes.runs, rep.runs.numpy())
    assert np.array_equal(planes.initial_state, unit.initial_state.numpy())
    assert planes.code_rows == int(rep.rows) and planes.rows * 1 == planes.code_rows * planes.arity
    assert (len(set(fx.unit(family, kind, size)[1].rates)) > 1) == (kind == "mixed")
    assert (planes.n_tiles > 1) == (size == "multitile")
    assert planes.family == family and planes.grid_name == fx.WIRE_FORMATS[family]["grid"]
    mp.validate_metal_planes(planes, bank)


@pytest.mark.parametrize("size", ["compact", "multitile"])
@pytest.mark.parametrize("family", fx.FAMILIES)
def test_an_e2m1_units_last_tile_is_cut_to_whole_kernel_items(family, size):
    """tessera#2695: a LUT (E2M1) unit holds whole tiles, then a last tile of whole ``TAIL_ROWS // arity``
    code rows; a CHANNEL unit (``prepare_window_compact``) keeps whole tiles."""
    planes, _ = _prepared(family, "mixed", size)
    tail = mp.TAIL_ROWS // planes.arity if planes.row_scale is None else mp.TILE_ROWS
    assert planes.rows_p == -(-planes.code_rows // tail) * tail
    assert planes.words.size == planes.rows_p * planes.tile_words // mp.TILE_ROWS


@pytest.mark.parametrize("family", fx.FAMILIES)
def test_a_last_tile_is_held_whole_or_cut_to_whole_kernel_items(family):
    planes, bank = _prepared(family, "mixed", "multitile")
    tail = mp.TAIL_ROWS // planes.arity
    held = lambda rows_p: _replace(planes, rows_p=rows_p, n_tiles=-(-rows_p // mp.TILE_ROWS), words=_writable_copy(
        np.zeros(rows_p * planes.tile_words // mp.TILE_ROWS, np.int32)))
    least = -(-planes.code_rows // tail) * tail
    for rows_p in range(least, planes.n_tiles * mp.TILE_ROWS + 1, tail):
        mp.validate_metal_planes(held(rows_p), bank)
    for rows_p in (least - tail, least + 32, -(-planes.code_rows // mp.TILE_ROWS) * mp.TILE_ROWS + tail):
        with pytest.raises(GrammarError, match="rows_p"):
            mp.validate_metal_planes(held(rows_p), bank)


@pytest.mark.parametrize("family", fx.FAMILIES)
def test_a_cut_unit_keeps_its_incoming_state(family):
    blob = fx.unit(family)[0]
    bank = mp.MetalTableBank()
    planes = mp.prepare_metal_unit(blob, bank, rows=(8, 16), cols=(0, 512))
    unit = _repacked(family, blob, rows=(8, 16), cols=(0, 512))
    assert planes.row_offset == 8 and planes.rows == 8 and planes.initial_state.any()
    assert np.array_equal(planes.initial_state, unit.initial_state.numpy())
    assert planes.words.tobytes() == unit.rep.words.numpy().tobytes()


@pytest.mark.parametrize("family", fx.FAMILIES)
def test_the_scale_fields_are_the_prepared_ones(family):
    planes, _ = _prepared(family)
    unit = _repacked(family, fx.unit(family)[0])
    if planes.row_scale is not None:
        assert planes.scale_plane is planes.scale_lut is planes.global_scale is planes.half is None
        assert planes.row_scale.tobytes() == unit.scale.numpy().tobytes()
    else:
        assert planes.scale_plane.tobytes() == unit.scale_plane.numpy().tobytes()
        assert planes.scale_lut.tobytes() == unit.scale_lut.numpy().tobytes()
        assert (planes.global_scale, planes.half) == (unit.global_scale, unit.half)


@pytest.mark.parametrize("family", fx.FAMILIES)
def test_every_array_is_read_only_aligned_and_exactly_typed(family):
    planes, bank = _prepared(family)
    arrays = [planes.words, planes.perm, planes.runs, planes.initial_state, bank.get(planes.table_key)]
    arrays += [a for a in (planes.row_scale, planes.scale_plane, planes.scale_lut) if a is not None]
    for arr in arrays:
        assert not arr.flags.writeable and arr.flags.c_contiguous and arr.ctypes.data % 16 == 0
    assert planes.words.dtype == planes.perm.dtype == planes.runs.dtype == np.int32
    assert bank.get(planes.table_key).dtype == (np.int16 if planes.grid_name == "BF16" else np.uint8)
    assert bank.get(planes.table_key).shape == (1 << planes.window_bits,)


@pytest.mark.parametrize("offset", [0, 1, 3, 7, 13])
def test_align16_puts_any_array_on_a_boundary(offset):
    raw = np.arange(64, dtype=np.uint8)
    arr = raw[offset:offset + 16].view(np.uint8)
    out = mp._align16(arr)
    assert out.ctypes.data % 16 == 0 and out.flags.c_contiguous and np.array_equal(out, arr)
    assert mp._align16(np.empty(0, np.int32)).size == 0


# ---------------------------------------------------------------------------
# the table bank
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", fx.FAMILIES)
def test_the_bank_holds_a_distinct_table_once_under_its_served_key(family):
    bank = mp.MetalTableBank()
    keys = set()
    for kind, size in (("uniform", "compact"), ("mixed", "compact"), ("uniform", "multitile")):
        metadata = parse_compact_wire(fx.unit(family, kind, size)[0], device="cpu", name="w").metadata
        keys.add(bank.intern(metadata))
        assert bank.intern(metadata) in bank
    assert keys == {served_table_sha256(metadata)}, "equal recipe, equal table"
    assert len(bank) == 1 and bank.keys() == tuple(keys) and bank.total_bytes() == bank.get(keys.pop()).nbytes
    with pytest.raises(GrammarError, match="not in the table bank"):
        bank.get("0" * 64)


def test_the_bank_refuses_a_second_table_under_one_key():
    family = "TESSERA_E4M3_K1"
    bank = mp.MetalTableBank()
    metadata = parse_compact_wire(fx.unit(family)[0], device="cpu", name="w").metadata
    key = bank.intern(metadata)
    forged = bank._rows[key].copy()
    forged[0] ^= 1
    bank._rows[key] = forged
    with pytest.raises(GrammarError, match="differs from the held one"):
        bank.intern(metadata)


@pytest.mark.parametrize("family", fx.FAMILIES)
def test_a_fused_container_shares_the_banks_table(family):
    bank = mp.MetalTableBank()
    fused = mp.prepare_metal_fused(fx.fused_blob(family, ("gate_proj", "up_proj", "down_proj")), bank)
    assert [name for name, _ in fused.roles] == ["gate_proj", "up_proj", "down_proj"]
    assert len({planes.table_key for _, planes in fused.roles}) == len(bank) == 1
    for _, planes in fused.roles:
        mp.validate_metal_planes(planes, bank)


def test_a_fused_container_with_no_member_or_mismatched_rows_is_refused():
    from tessera.fused_frame import pack_fused

    with pytest.raises(GrammarError, match="at least one role"):
        mp.MetalFusedUnit(())
    with pytest.raises(GrammarError, match="fused"):
        mp.prepare_metal_fused(b"", mp.MetalTableBank())
    blob, _, _ = fx.encoded("TESSERA_BF16_K1", 16, 32, fx.rung("TESSERA_BF16_K1", "uniform"), 7)
    bad = pack_fused([("gate_proj", 32, blob)])
    with pytest.raises(GrammarError, match="fused member rows 32 disagrees with unit rows 16"):
        mp.prepare_metal_fused(bad, mp.MetalTableBank())


@pytest.mark.parametrize("other_family, other_cols", [("TESSERA_E4M3_K1", 32), ("TESSERA_BF16_K1", 64)],
                         ids=["family", "cols"])
def test_a_fused_container_whose_roles_differ_in_family_or_width_is_refused(other_family, other_cols):
    """A fused module's roles share a family and an input width (``FUSED_MODULE_FIELDS``)."""
    from tessera.fused_frame import pack_fused

    q = fx.encoded("TESSERA_BF16_K1", 16, 32, fx.rung("TESSERA_BF16_K1", "uniform"), 7)[0]
    k = fx.encoded(other_family, 16, other_cols, fx.rung(other_family, "uniform"), 8)[0]
    with pytest.raises(GrammarError, match=r"fused roles disagree on \(family, cols\)"):
        mp.prepare_metal_fused(pack_fused([("q_proj", 16, q), ("k_proj", 16, k)]), mp.MetalTableBank())


def test_a_fused_unit_with_duplicate_role_names_is_refused():
    planes, _ = _prepared("TESSERA_BF16_K1")
    with pytest.raises(GrammarError, match="duplicate name"):
        mp.MetalFusedUnit((("q_proj", planes), ("q_proj", planes)))


def test_validate_metal_planes_refuses_scale_plane_form_disagreeing_with_family():
    e2m1, e2m1_bank = _prepared("TESSERA_E2M1_K2")
    bad_channel = dataclasses.replace(
        e2m1, row_scale=np.ones(e2m1.rows, np.float32),
        scale_plane=None, scale_lut=None, global_scale=None, half=None)
    with pytest.raises(GrammarError, match="scale plane 'lut16', not CHANNEL row_scale"):
        mp.validate_metal_planes(bad_channel, e2m1_bank)
    bf16, bf16_bank = _prepared("TESSERA_BF16_K1")
    bad_lut = dataclasses.replace(
        bf16, row_scale=None, scale_plane=np.zeros(bf16.cols // 16 * (bf16.rows // 2), np.uint8),
        scale_lut=np.ones(16, np.uint8), global_scale=1.0, half=16)
    with pytest.raises(GrammarError, match="scale plane 'channel' and requires row_scale"):
        mp.validate_metal_planes(bad_lut, bf16_bank)


@pytest.mark.parametrize("family", fx.FAMILIES)
def test_a_routed_stack_holds_one_table_per_shared_projection(family):
    blobs, _ = fx.routed_experts(family)
    bank = mp.MetalTableBank()
    stack = mp.prepare_metal_routed(blobs, bank)
    assert len(bank) == 1
    assert stack.table_plan == ((1, 0), (1, 0), (1, 0))
    assert [len(keys) for keys in stack.table_keys] == [1, 1, 1]
    assert stack.table_keys[1] == stack.table_keys[2] == stack.table_keys[0]
    mp.validate_metal_routed_stack(stack, bank)


@pytest.mark.parametrize("family", fx.FAMILIES)
def test_one_expert_with_its_own_table_falls_back_to_a_row_per_expert(family):
    blobs, _ = fx.routed_experts(family, odd_seed=5)
    bank = mp.MetalTableBank()
    stack = mp.prepare_metal_routed(blobs, bank)
    n = len(blobs)
    assert len(bank) == 2
    assert stack.table_plan == ((1, 0), (n, 1), (1, 0)), "up_proj holds n rows; down_proj reads gate_proj's"
    assert [len(k) for k in stack.table_keys] == [1, n, 1]
    assert len(set(stack.table_keys[1])) == 2
    assert stack.table_keys[2] == stack.table_keys[0]
    mp.validate_metal_routed_stack(stack, bank)


def test_a_routed_stack_whose_projections_differ_in_family_is_refused():
    """``w13`` and ``w2`` are groups of one expert stack, so they share its family (``FUSED_MODULE_FIELDS``)."""
    gate_up, _ = fx.routed_experts("TESSERA_E4M3_K1", n_experts=2)
    down, _ = fx.routed_experts("TESSERA_BF16_K1", n_experts=2)
    blobs = [{**g, "down_proj": d["down_proj"]} for g, d in zip(gate_up, down)]
    with pytest.raises(GrammarError, match="down TESSERA_BF16_K1: a routed stack's projections share one family"):
        mp.prepare_metal_routed(blobs, mp.MetalTableBank())


@pytest.fixture(scope="module")
def routed():
    family = "TESSERA_BF16_K1"
    bank = mp.MetalTableBank()
    blobs, _ = fx.routed_experts(family, odd_seed=5)
    return family, bank, mp.prepare_metal_routed(blobs, bank)


def test_source_and_canonical_projection_names_make_one_stack(routed):
    family, _, stack = routed
    blobs, _ = fx.routed_experts(family, odd_seed=5)
    renamed = [dict(zip(("w1", "w3", "w2"), (b["gate_proj"], b["up_proj"], b["down_proj"]))) for b in blobs]
    again = mp.prepare_metal_routed(renamed, mp.MetalTableBank())
    for a, b in zip(stack.projections, again.projections):
        assert a.words.tobytes() == b.words.tobytes()
    with pytest.raises(GrammarError, match="expected exactly"):
        mp.prepare_metal_routed([{"w1": b"", "w3": b""}], mp.MetalTableBank())
    with pytest.raises(GrammarError, match="at least one expert"):
        mp.prepare_metal_routed([], mp.MetalTableBank())


def test_experts_are_views_of_one_aligned_allocation(routed):
    _, bank, stack = routed
    for proj in stack.projections:
        n = len(proj.experts)
        assert proj.word_offsets.dtype == np.int64 and proj.word_offsets.shape == (n + 1,)
        assert (proj.word_offsets % 4 == 0).all() and proj.words.ctypes.data % 16 == 0
        for e, planes in enumerate(proj.experts):
            assert planes.words.base is not None and np.shares_memory(planes.words, proj.words)
            assert planes.words.ctypes.data == proj.words.ctypes.data + 4 * int(proj.word_offsets[e])
            assert planes.words.ctypes.data % 16 == 0 and not planes.words.flags.writeable
    sizes = sum(p.words.size for proj in stack.projections for p in proj.experts)
    pads = sum(proj.words.size for proj in stack.projections) - sizes
    assert 0 <= pads < 3 * 4 * len(stack.projections[0].experts)
    assert mp.metal_resident_bytes(stack) == sum(proj.words.nbytes + proj.word_offsets.nbytes for proj in stack.projections) \
        + sum(p.perm.nbytes + p.runs.nbytes + p.initial_state.nbytes + p.row_scale.nbytes
              for proj in stack.projections for p in proj.experts)


def test_the_expert_words_are_the_prepared_words(routed):
    family, _, stack = routed
    blobs, _ = fx.routed_experts(family, odd_seed=5)
    for proj_name, proj in zip(mp.ROUTED_PROJECTIONS, stack.projections):
        for planes, blob in zip(proj.experts, (b[proj_name] for b in blobs)):
            assert planes.words.tobytes() == _repacked(family, blob).rep.words.numpy().tobytes()


def test_gate_and_up_are_in_lockstep_when_their_columns_share_rates(routed):
    _, _, stack = routed
    assert stack.gate_up_lockstep
    gate, up = stack.projections[:2]
    other = dataclasses.replace(up.experts[0], perm=up.experts[0].perm[::-1].copy())
    forged = dataclasses.replace(stack, projections=(gate, dataclasses.replace(up, experts=(other, *up.experts[1:])), stack.projections[2]))
    assert not forged.gate_up_lockstep


def test_a_tied_vocab_is_one_allocation():
    bank = mp.MetalTableBank()
    vocab = mp.prepare_metal_tied_vocab(fx.unit("TESSERA_BF16_K1", "uniform", "multitile")[0], bank)
    mp.validate_metal_planes(vocab.planes, bank)
    once = mp.metal_resident_bytes(vocab, bank)
    assert once == mp.metal_resident_bytes((vocab, vocab, vocab.planes), bank)
    assert once == sum(a.nbytes for a in (vocab.planes.words, vocab.planes.perm, vocab.planes.runs,
                                          vocab.planes.initial_state, vocab.planes.row_scale)) + bank.total_bytes()


def test_resident_bytes_count_shared_storage_once():
    bank = mp.MetalTableBank()
    one = mp.prepare_metal_unit(fx.unit("TESSERA_E2M1_K2")[0], bank)
    two = mp.prepare_metal_unit(fx.unit("TESSERA_E2M1_K2", "mixed")[0], bank)
    assert len(bank) == 1
    assert mp.metal_resident_bytes((one, two), bank) == mp.metal_resident_bytes(one) + mp.metal_resident_bytes(two) \
        + bank.total_bytes()
    assert mp.metal_resident_bytes((one, two)) == mp.metal_resident_bytes(one) + mp.metal_resident_bytes(two)
    assert mp.metal_resident_bytes(bank) == bank.total_bytes()


# ---------------------------------------------------------------------------
# refusals, by name
# ---------------------------------------------------------------------------


def _replace(planes, **changes):
    return dataclasses.replace(planes, **changes)


def _writable_copy(arr):
    return mp._align16(arr.copy())


def _unaligned(arr):
    """``arr`` (int32) stored four bytes past a 16-byte boundary."""
    raw = np.empty(arr.nbytes + 32, np.uint8)
    start = -raw.ctypes.data % 16 + 4
    out = raw[start:start + arr.nbytes].view(arr.dtype).reshape(arr.shape)
    out[...] = arr
    assert out.ctypes.data % 16 == 4
    return out


def _runs(planes, delta):
    return _writable_copy((planes.runs + np.asarray(delta, np.int32)).astype(np.int32))


GUARDS = [
    ("words dtype", lambda p, b: _replace(p, words=p.words.astype(np.uint32)), "words"),
    ("words rank", lambda p, b: _replace(p, words=p.words.reshape(1, -1)), "words"),
    ("words not contiguous", lambda p, b: _replace(p, words=np.repeat(p.words, 2)[::2]), "words"),
    ("words unaligned", lambda p, b: _replace(p, words=_unaligned(p.words)), "words: not 16-byte aligned"),
    ("words short", lambda p, b: _replace(p, words=_writable_copy(p.words[:-4])), "words"),
    ("perm dtype", lambda p, b: _replace(p, perm=p.perm.astype(np.int64)), "perm"),
    ("perm not a permutation", lambda p, b: _replace(p, perm=_writable_copy(np.zeros_like(p.perm))), "not a permutation"),
    ("runs shape", lambda p, b: _replace(p, runs=_writable_copy(p.runs[:, :3])), "runs"),
    ("runs empty", lambda p, b: _replace(p, runs=_writable_copy(p.runs[:0])), "runs"),
    ("runs rate order", lambda p, b: _replace(p, runs=_writable_copy(np.vstack([p.runs[:1], p.runs[:1]]))), "runs"),
    ("runs rate zero", lambda p, b: _replace(p, runs=_writable_copy((p.runs * np.int32([0, 1, 1, 1])).astype(np.int32))), "runs: rate 0"),
    ("runs col0", lambda p, b: _replace(p, runs=_runs(p, [0, 1, 0, 0])), "runs"),
    ("runs word0", lambda p, b: _replace(p, runs=_runs(p, [0, 0, 0, 1])), "runs"),
    ("runs cover fewer columns", lambda p, b: _replace(p, runs=_runs(p, [0, 0, -1, 0])), "runs"),
    ("runs rate above contract max", lambda p, b: _replace(
        p, runs=_writable_copy(np.array([[mp.served_metal_formats()[p.family]["max_rate"] + 1, 0, p.cols, 0]], np.int32))),
     "runs: rate"),
    ("runs non-adjacent run table", lambda p, b: _replace(
        p,
        runs=_writable_copy(np.array([[1, 0, p.cols // 2, 0], [3, p.cols // 2, p.cols - p.cols // 2, (p.cols // 2) * 16]], np.int32)),
        tile_words=(p.cols // 2) * 16 + (p.cols - p.cols // 2) * 48,
        words=_writable_copy(np.zeros(p.rows_p * ((p.cols // 2) * 16 + (p.cols - p.cols // 2) * 48) // 512, np.int32))),
     "run_tables"),
    ("runs tile_words mismatch", lambda p, b: _replace(
        p, tile_words=p.tile_words + 16, words=_writable_copy(np.zeros(p.rows_p * (p.tile_words + 16) // 512, np.int32))),
     "words per tile"),
    ("initial_state out of range", lambda p, b: _replace(p, initial_state=_writable_copy(np.full_like(p.initial_state, 1 << p.window_bits))), "initial_state"),
    ("initial_state negative", lambda p, b: _replace(p, initial_state=_writable_copy(np.full_like(p.initial_state, -1))), "initial_state"),
    ("missing table_key", lambda p, b: _replace(p, table_key="0" * 64), "not in the table bank"),
    ("arity", lambda p, b: _replace(p, arity=3), "arity"),
    ("arity wrong for family", lambda p, b: _replace(
        p, arity=2 if p.arity == 1 else 1, code_rows=p.rows // (2 if p.arity == 1 else 1)), "contract arity"),
    ("rows zero", lambda p, b: _replace(p, rows=0), "rows"),
    ("rows bool", lambda p, b: _replace(p, rows=True), "expected an integer"),
    ("code_rows", lambda p, b: _replace(p, code_rows=p.code_rows + 1), "code_rows"),
    ("rows_p", lambda p, b: _replace(p, rows_p=p.rows_p + 512), "rows_p"),
    ("n_tiles", lambda p, b: _replace(p, n_tiles=p.n_tiles + 1), "rows_p"),
    ("negative row_offset", lambda p, b: _replace(p, row_offset=-1), "row_offset"),
    ("unknown family", lambda p, b: _replace(p, family="TESSERA_NOPE"), "no served format"),
    ("grid_name mismatch", lambda p, b: _replace(p, grid_name="WRONG"), "these planes say WRONG"),
    ("window_bits", lambda p, b: _replace(p, window_bits=p.window_bits - 2), "window_bits"),
]


@pytest.mark.parametrize("family", fx.FAMILIES)
@pytest.mark.parametrize("name, forge, match", GUARDS, ids=[g[0] for g in GUARDS])
def test_a_forged_plane_is_refused_by_name(family, name, forge, match):
    planes, bank = _prepared(family)
    mp.validate_metal_planes(planes, bank)
    with pytest.raises(GrammarError, match=match):
        mp.validate_metal_planes(forge(planes, bank), bank)


def _wrong_table(dtype=None, size=None):
    def forge(planes, bank):
        table = bank.get(planes.table_key)
        bad = mp._align16(table.astype(dtype or table.dtype)[:size])
        other = mp.MetalTableBank()
        other._rows[planes.table_key] = bad
        return planes, other
    return forge


@pytest.mark.parametrize("family", fx.FAMILIES)
@pytest.mark.parametrize("dtype, size", [(np.float32, None), (None, 100), (np.int32, None)], ids=["float", "short", "wide"])
def test_a_table_of_the_wrong_dtype_or_width_is_refused(family, dtype, size):
    planes, bank = _prepared(family)
    planes, other = _wrong_table(dtype, size)(planes, bank)
    with pytest.raises(GrammarError, match="table"):
        mp.validate_metal_planes(planes, other)


def test_a_table_of_the_other_integer_type_is_refused():
    """``E4M3`` rows are ``uint8`` and ``BF16`` rows ``int16``; a row of the other family's type is not read."""
    for family, other_dtype in (("TESSERA_BF16_K1", np.uint8), ("TESSERA_E4M3_K1", np.int16)):
        planes, bank = _prepared(family)
        swapped = mp.MetalTableBank()
        swapped._rows[planes.table_key] = mp._align16(bank.get(planes.table_key).astype(other_dtype))
        with pytest.raises(GrammarError, match="table"):
            mp.validate_metal_planes(planes, swapped)


def test_scale_fields_are_exclusive_and_exact():
    channel, bank = _prepared("TESSERA_E4M3_K1")
    lut, lut_bank = _prepared("TESSERA_E2M1_K2")
    for planes, kw, match in (
        (channel, dict(row_scale=_writable_copy(channel.row_scale.astype(np.float64))), "row_scale"),
        (channel, dict(row_scale=_writable_copy(np.full_like(channel.row_scale, np.nan))), "non-finite"),
        (channel, dict(row_scale=_writable_copy(channel.row_scale[:-1])), "row_scale"),
        (channel, dict(global_scale=1.0), "no LUT scale fields"),
        (channel, dict(row_scale=None), "scale plane 'channel' and requires row_scale"),
        (lut, dict(scale_plane=_writable_copy(lut.scale_plane[:-1])), "scale_plane"),
        (lut, dict(scale_lut=_writable_copy(lut.scale_lut[:8])), "scale_lut"),
        (lut, dict(global_scale=float("inf")), "global_scale"),
        (lut, dict(global_scale=0.0), "global_scale"),
        (lut, dict(global_scale=-1.0), "global_scale"),
        (lut, dict(half=0), "half"),
        (lut, dict(half=24), "half"),
        (lut, dict(half=None), "LUT scale fields"),
        (lut, dict(row_scale=_writable_copy(np.ones(lut.rows, np.float32))), "scale plane 'lut16', not CHANNEL row_scale"),
    ):
        with pytest.raises(GrammarError, match=match):
            mp.validate_metal_planes(_replace(planes, **kw), bank if planes is channel else lut_bank)


def test_an_e2m1_scale_byte_is_served_only_as_a_finite_nonnegative_e4m3_value():
    """Bytes 0 to 126, as the RDNA A4 lane: 127 and 255 are NaN and 128 to 254 are negative (tessera#3022)."""
    planes, bank = _prepared("TESSERA_E2M1_K2")
    values = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    served = (torch.isfinite(values) & ~torch.signbit(values)).tolist()
    assert served == [byte <= 126 for byte in range(256)]
    for byte in range(256):
        lut = planes.scale_lut.copy()
        lut[byte % 16] = byte
        forged = _replace(planes, scale_lut=mp._frozen(lut))
        if served[byte]:
            mp.validate_metal_planes(forged, bank)
        else:
            with pytest.raises(GrammarError, match=f"scale_lut: byte {byte:#04x} is above 0x7e"):
                mp.validate_metal_planes(forged, bank)


@pytest.mark.parametrize("family, field, value", [
    ("TESSERA_E2M1_K2", "scale_lut", 0x7F), ("TESSERA_E2M1_K2", "scale_lut", 0xB8), ("TESSERA_E4M3_K1", "row_scale", np.nan),
], ids=["nan-scale-byte", "negative-scale-byte", "nan-row-scale"])
def test_a_masked_array_cannot_hide_a_value_from_the_validator(family, field, value):
    """A ``MaskedArray`` reduces over its unmasked entries only, and the upload and the oracle read the raw storage."""
    planes, bank = _prepared(family)
    raw = _writable_copy(getattr(planes, field))
    raw[5] = value
    hidden = np.ma.masked_array(raw, mask=np.arange(raw.size) == 5)
    assert hidden.ctypes.data == raw.ctypes.data and np.ma.is_masked(hidden[5])
    with pytest.raises(GrammarError, match=f"{field}: expected a 1-D C-contiguous"):
        mp.validate_metal_planes(_replace(planes, **{field: hidden}), bank)


# -- routed stacks -----------------------------------------------------------


def _forge_projection(stack, p, **changes):
    projections = list(stack.projections)
    projections[p] = dataclasses.replace(projections[p], **changes)
    return dataclasses.replace(stack, projections=tuple(projections))


def _forge_offsets(offsets):
    def forge(stack, bank):
        return _forge_projection(stack, 0, word_offsets=mp._align16(np.asarray(offsets(stack.projections[0].word_offsets), np.int64)))
    return forge


def _other_shape(bank):
    """A unit of another shape and the same family (BF16 compact, 16x512)."""
    return mp.prepare_metal_unit(fx.unit("TESSERA_BF16_K1")[0], bank)


def _held_otherwise(planes):
    """``planes`` holding one kernel item more of its last tile (one less when it is whole), zero words."""
    tail = mp.TAIL_ROWS // planes.arity
    rows_p = planes.rows_p + (tail if planes.rows_p % mp.TILE_ROWS else -tail)
    return dataclasses.replace(planes, rows_p=rows_p, words=mp._align16(
        np.zeros(rows_p * planes.tile_words // mp.TILE_ROWS, np.int32)))


def _without_last_up_expert(s, b):
    up = s.projections[1]
    return dataclasses.replace(s, projections=(s.projections[0], mp._projection("up_proj", up.experts[:-1]), s.projections[2]))


def _forge_plan(plan):
    return lambda s, b: dataclasses.replace(s, table_plan=plan)


ROUTED_GUARDS = [
    ("offsets not rising", _forge_offsets(lambda o: o * 0), "word_offsets: must rise strictly"),
    ("offsets unaligned", _forge_offsets(lambda o: o + [0, 1, 1, 1, 0][:o.size]), "every expert must start on a 16-byte boundary"),
    ("offsets past the end", _forge_offsets(lambda o: o + [0, 0, 0, 0, 4]), "word_offsets: must rise strictly"),
    ("offsets short", _forge_offsets(lambda o: o[:-1]), "word_offsets: shape"),
    ("offsets dtype", lambda s, b: _forge_projection(s, 0, word_offsets=s.projections[0].word_offsets.astype(np.int32)),
     "word_offsets: expected a 1-D C-contiguous int64"),
    ("expert not in the allocation", lambda s, b: _forge_projection(
        s, 0, experts=(dataclasses.replace(s.projections[0].experts[0], words=mp._align16(s.projections[0].experts[0].words.copy())),
                       *s.projections[0].experts[1:])), "not the view of words"),
    ("expert missing", _without_last_up_expert, "up_proj: 3 experts, gate_proj has 4"),
    ("rows disagree", lambda s, b: _forge_projection(s, 0, **vars(mp._projection("gate_proj", [
        s.projections[0].experts[0], _other_shape(b), *s.projections[0].experts[2:]]))), "rows/cols/family/rows_p differ from expert 0"),
    ("an expert holds other rows", lambda s, b: _forge_projection(s, 0, **vars(mp._projection("gate_proj", [
        s.projections[0].experts[0], _held_otherwise(s.projections[0].experts[1]), *s.projections[0].experts[2:]]))),
     "rows/cols/family/rows_p differ from expert 0"),
    ("gate and up hold other rows", lambda s, b: dataclasses.replace(s, projections=(
        s.projections[0], mp._projection("up_proj", [_held_otherwise(e) for e in s.projections[1].experts]), s.projections[2])),
     "gate rows_p .*, up rows_p"),
    ("gate and up differ in shape", lambda s, b: dataclasses.replace(s, projections=(s.projections[0], s.projections[2], s.projections[2])),
     "gate and up are"),
    ("down is not the transpose", lambda s, b: dataclasses.replace(s, projections=(s.projections[0], s.projections[1], s.projections[1])),
     "gate and up are"),
    ("a plan of one row over two tables", _forge_plan(((1, 0), (1, 1), (1, 0))), "up_proj: holds one table but its experts read 2 distinct tables"),
    ("a plan that reads a table held differently", _forge_plan(((1, 0), (4, 0), (1, 0))), "up_proj: reads gate_proj's tables but holds different keys"),
    ("a plan that is not the experts'", _forge_plan(((1, 0), (4, 1), (1, 2))), "table_plan .* is not the plan of the experts' keys"),
    ("keys of one row for a plan of four", lambda s, b: dataclasses.replace(s, table_keys=(s.table_keys[0], s.table_keys[1][:1], s.table_keys[2])),
     "up_proj: table_keys do not match what its experts read"),
    ("a plan of the wrong length", lambda s, b: dataclasses.replace(s, table_plan=s.table_plan[:2]), "one entry per projection"),
    ("three projections only", lambda s, b: dataclasses.replace(s, projections=s.projections[:2]), "a routed stack holds"),
    ("no experts", lambda s, b: _forge_projection(s, 0, experts=()), "gate_proj: no experts"),
    ("negative owner", _forge_plan(((1, 0), (4, -1), (1, 0))), "table_plan owner -1 is outside"),
]


def test_routed_validator_refuses_rate_above_window_gemm_max(routed):
    family, bank, stack = routed
    wide_blob, _, _ = fx.encoded(family, fx.INTER, fx.HIDDEN, fx.rung(family, "wide"), 99)
    wide_planes = mp.prepare_metal_unit(wide_blob, bank)
    mp.validate_metal_planes(wide_planes, bank)
    assert int(wide_planes.runs[-1, 0]) > mp.WINDOW_GEMM_RATE_MAX
    gate = stack.projections[0]
    forged_gate = mp._projection("gate_proj", [wide_planes, *gate.experts[1:]])
    forged = dataclasses.replace(stack, projections=(forged_gate, *stack.projections[1:]))
    with pytest.raises(GrammarError, match="WINDOW_GEMM_RATE_MAX"):
        mp.validate_metal_routed_stack(forged, bank)


@pytest.mark.parametrize("name, forge, match", ROUTED_GUARDS, ids=[g[0] for g in ROUTED_GUARDS])
def test_a_forged_routed_stack_is_refused_by_name(routed, name, forge, match):
    _, bank, stack = routed
    mp.validate_metal_routed_stack(stack, bank)
    with pytest.raises(GrammarError, match=match):
        mp.validate_metal_routed_stack(forge(stack, bank), bank)


def test_a_table_missing_from_the_bank_is_refused_by_name(routed):
    _, _, stack = routed
    with pytest.raises(GrammarError, match="not in the table bank"):
        mp.validate_metal_routed_stack(stack, mp.MetalTableBank())


def test_pad_words_are_what_the_offsets_leave_after_each_expert(routed):
    _, _, stack = routed
    assert all(proj.pad_words == (0,) * len(proj.experts) for proj in stack.projections)
    assert _padded_projection().pad_words == (2, 3, 0)


def _padded_projection(sizes=(6, 5, 8)):
    """Experts whose words are not whole 16-byte blocks (no wire's are: ``tile_words`` is a multiple of 16)."""
    planes, _ = _prepared("TESSERA_BF16_K1")
    return mp._projection("gate_proj", [
        dataclasses.replace(planes, words=mp._align16(np.arange(1, n + 1, dtype=np.int32))) for n in sizes])


def test_an_expert_whose_words_are_not_a_whole_block_is_padded_with_zeros():
    proj = _padded_projection()
    assert proj.word_offsets.tolist() == [0, 8, 16, 24] and proj.words.size == 24
    assert proj.words.tolist() == [1, 2, 3, 4, 5, 6, 0, 0, 1, 2, 3, 4, 5, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    for e, n in enumerate((6, 5, 8)):
        assert proj.experts[e].words.tolist() == list(range(1, n + 1)) and np.shares_memory(proj.experts[e].words, proj.words)
    mp._check_routed_projection("gate_proj", proj)


def test_a_padding_word_that_is_not_zero_is_refused():
    proj = _padded_projection()
    words = mp._align16(proj.words.copy())
    words[7] = 1
    views = tuple(dataclasses.replace(p, words=words[int(proj.word_offsets[i]):int(proj.word_offsets[i]) + p.words.size])
                  for i, p in enumerate(proj.experts))
    with pytest.raises(GrammarError, match="padding words are not zero"):
        mp._check_routed_projection("gate_proj", dataclasses.replace(proj, words=words, experts=views))


# ---------------------------------------------------------------------------
# the host, and what the import graph keeps out
# ---------------------------------------------------------------------------


def test_the_host_is_described_without_importing_mlx(monkeypatch, tmp_path):
    for name in [m for m in sys.modules if m.split(".")[0] == "mlx"]:
        monkeypatch.delitem(sys.modules, name)
    info = mp.metal_host_info()
    assert set(info) == {"platform", "machine", "is_apple_silicon", "mlx_available"}
    assert info["is_apple_silicon"] is mp.is_apple_silicon() is (sys.platform == "darwin" and info["machine"] == "arm64")
    assert isinstance(info["mlx_available"], bool)
    assert not [m for m in sys.modules if m.split(".")[0] == "mlx"]
    fake = tmp_path / "mlx"
    fake.mkdir()
    (fake / "__init__.py").write_text("raise AssertionError('mlx must not be imported')\n", encoding="utf-8")
    (fake / "core.py").write_text("raise AssertionError('mlx.core must not be imported')\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    assert mp.metal_host_info()["mlx_available"] is True
    assert not [m for m in sys.modules if m.split(".")[0] == "mlx"]
    monkeypatch.setattr(mp.sys, "platform", "linux")
    assert not mp.is_apple_silicon()
    monkeypatch.setattr(mp.sys, "platform", "darwin")
    monkeypatch.setattr(mp.platform, "machine", lambda: "arm64")
    assert mp.is_apple_silicon() and mp.metal_host_info()["machine"] == "arm64"
    monkeypatch.setattr(mp.platform, "machine", lambda: "x86_64")
    assert not mp.is_apple_silicon()


BLOCKED = ("triton", "vllm", "mlx")
LOADED_ONLY_BY_THE_KERNEL_LANES = ("tessera.kernel_wire", "tessera.routed_fused")


def test_preparing_planes_imports_no_triton_vllm_or_mlx(monkeypatch):
    import tessera

    class Blocker(MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in BLOCKED:
                raise ImportError(f"blocked: {name}")

    family = "TESSERA_E2M1_K2"
    blobs, _ = fx.routed_experts(family, n_experts=2)
    unit, fused, vocab = fx.unit(family)[0], fx.fused_blob(family), fx.unit("TESSERA_BF16_K1")[0]
    for name in [m for m in sys.modules if m.split(".")[0] in BLOCKED or m in LOADED_ONLY_BY_THE_KERNEL_LANES]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.delattr(tessera, "kernel_wire", raising=False)
    monkeypatch.delattr(tessera, "routed_fused", raising=False)
    monkeypatch.setattr(sys, "meta_path", [Blocker(), *sys.meta_path])
    for name in BLOCKED:
        with pytest.raises(ImportError, match="blocked"):
            importlib.import_module(name)
    bank = mp.MetalTableBank()
    mp.prepare_metal_unit(unit, bank)
    mp.prepare_metal_fused(fused, bank)
    mp.prepare_metal_routed(blobs, bank)
    mp.prepare_metal_tied_vocab(vocab, bank)
    assert not [m for m in sys.modules if m.split(".")[0] in BLOCKED or m in LOADED_ONLY_BY_THE_KERNEL_LANES]


@pytest.mark.parametrize("bits", [1, -32767])
def test_bf16_subnormal_operand_with_normal_product(bits):
    planes, bank = _prepared("TESSERA_BF16_K1")
    table = bank.get(planes.table_key).copy()
    table[0] = bits
    bank._rows[planes.table_key] = table
    with pytest.raises(GrammarError, match="BF16"):
        mp.validate_metal_planes(dataclasses.replace(planes, row_scale=np.full(planes.rows, 256, np.float32)), bank)


@pytest.mark.parametrize("scale", [2.**-130, 2.**-200, 2.**128])
def test_e2m1_requires_a_normal_fp32_operand(scale):
    planes, bank = _prepared("TESSERA_E2M1_K2")
    with pytest.raises(GrammarError, match="global_scale"):
        mp.validate_metal_planes(dataclasses.replace(planes, scale_lut=np.full(16, 0x60, np.uint8),
                                                      global_scale=scale), bank)
