"""The CPU window repack (tessera#2567): packed BODY bits -> the tile-word layout.

``window_repack_cpu.repack_window_stream_cpu`` is the CPU/NumPy executor of
the documented tile-word layout, paired with
``kernel_wire.window_repack_stream_cuda`` on CUDA.  Two halves:

* **NumPy only** (needs NumPy and no torch; runs in the torch lane because the
  no-torch ``.bytes`` lane omits NumPy): the packer against a bit-by-bit oracle
  written here -- every integer rate, tail zeroing, cuts, in-place group slices,
  64-bit bit offsets -- and every refusal, before any byte is written.
* **Torch CPU**: ``prepare_window_compact`` / ``prepare_window_lut_compact`` on
  ``device="cpu"`` read back, from the persisted words, exactly the weights the
  reference decoder reconstructs, without importing ``triton`` or ``vllm``.
"""
from __future__ import annotations

import importlib
import sys

import numpy as np
import pytest

from tessera.errors import GrammarError
from tessera.window_layout import DENSE_WINDOW_RATE_MAX, window_column_runs

RATES = tuple(range(1, DENSE_WINDOW_RATE_MAX + 1))


def _repack(plane, **kwargs):
    # Imported per call so a missing module fails each test on its own line.
    from tessera.window_repack_cpu import repack_window_stream_cpu

    return repack_window_stream_cpu(plane, **kwargs)


# ---------------------------------------------------------------------------
# the oracle: one tile of one column, bit by bit, packed MSB-first into words
# ---------------------------------------------------------------------------


def _oracle(plane, *, col_starts, perm, row0, rows_local, rate, group_col0, group_byte0,
            n_cols, n_tiles, tile_bytes, tile_rows=512, out=None, chunk_bytes=None):
    """What the group's bytes must be: a column's tile is ``tile_rows * rate``
    stream bits from ``start + (row0 + g * tile_rows) * rate``, the bits of
    codes at or past ``rows_local`` zero, 32 to a word with the earliest bit
    the word's MSB, the words in the host's int32 order."""
    out = np.zeros(n_tiles * tile_bytes, np.uint8) if out is None else out.copy()
    words = out.view(np.uint32).reshape(n_tiles, tile_bytes // 4)
    chunk_words = tile_rows // 32 * rate
    weight = np.uint64(1) << np.arange(31, -1, -1, dtype=np.uint64)
    for j in range(n_cols):
        start = int(col_starts[perm[group_col0 + j]])
        for g in range(n_tiles):
            first = start + (row0 + g * tile_rows) * rate
            nbits = tile_rows * rate
            seg = np.zeros((first % 8 + nbits + 7) // 8, np.uint8)
            have = plane[first // 8:first // 8 + seg.size]
            seg[:have.size] = have
            bits = np.unpackbits(seg)[first % 8:first % 8 + nbits].copy()
            bits[max(0, min(nbits, (rows_local - g * tile_rows) * rate)):] = 0
            word0 = group_byte0 // 4 + j * chunk_words
            words[g, word0:word0 + chunk_words] = (bits.reshape(-1, 32).astype(np.uint64) * weight).sum(1)
    return out


def _case(rate, *, tile_rows=64, rows_local=None, row0=7, n_cols=5, seed=0, **over):
    """A parent of ``n_cols`` rate-``rate`` columns and a cut that starts at
    ``row0`` with ``rows_local`` rows; the cut leaves parent rows after it."""
    rng = np.random.default_rng(seed + rate)
    rows_local = tile_rows * 3 // 2 + 5 if rows_local is None else rows_local
    rows_total = row0 + rows_local + 11
    plane = rng.integers(0, 256, (n_cols * rate * rows_total + 7) // 8, dtype=np.uint8)
    n_tiles = -(-rows_local // tile_rows)
    chunk = tile_rows // 8 * rate
    kwargs = dict(
        col_starts=np.arange(n_cols, dtype=np.int64) * rate * rows_total,
        perm=rng.permutation(n_cols).astype(np.int32), row0=row0, rows_local=rows_local,
        rate=rate, group_col0=0, group_byte0=0, n_cols=n_cols, n_tiles=n_tiles,
        chunk_bytes=chunk, tile_bytes=n_cols * chunk, tile_rows=tile_rows)
    kwargs.update(over)
    return plane, kwargs


def _expected(plane, kwargs, out=None):
    want = {k: v for k, v in kwargs.items() if k != "chunk_bytes"}
    return _oracle(plane, out=out, **want)


# ---------------------------------------------------------------------------
# NumPy: the layout
# ---------------------------------------------------------------------------


def test_the_layout_by_hand():
    """Four stream bytes are one word with the earliest byte most significant,
    whatever the host's byte order: the word is the number 0x01020304."""
    plane = np.array([1, 2, 3, 4, 5, 6, 7, 8], np.uint8)
    got = _repack(plane, col_starts=np.zeros(1, np.int64), perm=np.zeros(1, np.int32), row0=0,
                  rows_local=32, rate=1, group_col0=0, group_byte0=0, n_cols=1, n_tiles=1,
                  chunk_bytes=4, tile_bytes=4, tile_rows=32)
    assert got.view(np.uint32).tolist() == [0x01020304]


@pytest.mark.parametrize("tile_rows", [32, 512])
@pytest.mark.parametrize("rate", RATES)
def test_every_rate_is_the_oracle(rate, tile_rows):
    """Two tiles, the second partial, a nonzero ``row0``, a shuffled ``perm``."""
    plane, kwargs = _case(rate, tile_rows=tile_rows)
    assert kwargs["n_tiles"] == 2 and kwargs["rows_local"] % tile_rows
    assert _repack(plane, **kwargs).tobytes() == _expected(plane, kwargs).tobytes()


@pytest.mark.parametrize("rate", [3, 8, 14])
def test_a_whole_tile_cut_has_no_tail_to_zero(rate):
    plane, kwargs = _case(rate, rows_local=128, tile_rows=64)
    assert _repack(plane, **kwargs).tobytes() == _expected(plane, kwargs).tobytes()


def test_the_tail_is_zero_and_the_last_valid_bit_is_kept():
    """Parent bits follow the cut, so only the mask can zero the tail: rate 5
    over 70 rows leaves the second tile's bits from code 6 on zero."""
    plane = np.full(64, 0xFF, np.uint8)
    got = _repack(plane, col_starts=np.zeros(1, np.int64), perm=np.zeros(1, np.int32), row0=0,
                  rows_local=70, rate=5, group_col0=0, group_byte0=0, n_cols=1, n_tiles=2,
                  chunk_bytes=40, tile_bytes=40, tile_rows=64)
    stream = np.unpackbits(got[40:].view(np.uint32).astype(">u4").view(np.uint8))
    assert stream.tolist() == [1] * 30 + [0] * (64 * 5 - 30)


def test_mixed_rates_fill_one_buffer_group_by_group():
    """The loader's shape: one shared destination, each rate group writes only
    its own slice of every tile, and the union is the whole buffer."""
    rates = (3, 3, 5, 1, 14, 5, 7, 2, 14)
    rng = np.random.default_rng(5)
    rows_local, row0, tile_rows = 600, 9, 512
    rows_total = row0 + rows_local + 3
    starts = np.concatenate([[0], np.cumsum([r * rows_total for r in rates])])[:-1].astype(np.int64)
    plane = rng.integers(0, 256, sum(rates) * rows_total // 8 + 1, dtype=np.uint8)
    order = sorted(range(len(rates)), key=lambda c: (rates[c], c))
    perm = np.array(order, np.int32)
    runs, tile_words = window_column_runs(rates)
    n_tiles = -(-rows_local // tile_rows)
    out = np.full(n_tiles * tile_words * 4, 0xA5, np.uint8)
    want = np.zeros_like(out)
    for rate, col0, count, word0 in runs:
        kwargs = dict(col_starts=starts, perm=perm, row0=row0, rows_local=rows_local, rate=rate,
                      group_col0=col0, group_byte0=word0 * 4, n_cols=count, n_tiles=n_tiles,
                      chunk_bytes=tile_rows // 8 * rate, tile_bytes=tile_words * 4, tile_rows=tile_rows)
        assert _repack(plane, out=out, **kwargs) is out
        want = _expected(plane, kwargs, out=want)
    assert out.tobytes() == want.tobytes()


def test_a_group_writes_only_its_own_slices():
    plane, kwargs = _case(5, n_cols=4)
    chunk, tile_bytes = kwargs["chunk_bytes"], 4 * kwargs["chunk_bytes"]
    mine = dict(kwargs, n_cols=2, group_col0=1, group_byte0=chunk, tile_bytes=tile_bytes)
    out = np.full(kwargs["n_tiles"] * tile_bytes, 0xA5, np.uint8)
    _repack(plane, out=out, **mine)
    tiles = out.reshape(kwargs["n_tiles"], tile_bytes)
    assert (tiles[:, :chunk] == 0xA5).all() and (tiles[:, 3 * chunk:] == 0xA5).all()
    want = _expected(plane, mine, out=np.full_like(out, 0xA5)).reshape(tiles.shape)
    assert (tiles == want).all() and not (tiles[:, chunk:3 * chunk] == 0xA5).all()


def test_without_out_the_rest_of_the_buffer_is_zero():
    plane, kwargs = _case(4, n_cols=3)
    chunk = kwargs["chunk_bytes"]
    mine = dict(kwargs, n_cols=1, group_col0=2, group_byte0=2 * chunk)
    got = _repack(plane, **mine).reshape(kwargs["n_tiles"], 3 * chunk)
    assert got.dtype == np.uint8 and not got[:, :2 * chunk].any() and got[:, 2 * chunk:].any()


def test_empty_cuts():
    plane, kwargs = _case(6)
    sentinel = np.full(kwargs["n_tiles"] * kwargs["tile_bytes"], 0xA5, np.uint8)
    assert _repack(plane, out=sentinel, **dict(kwargs, n_cols=0)) is sentinel
    assert (sentinel == 0xA5).all(), "no columns, no writes"
    none = _repack(plane, **dict(kwargs, n_tiles=0))
    assert none.shape == (0,) and none.dtype == np.uint8
    zeroed = _repack(plane, out=sentinel, **dict(kwargs, rows_local=0))
    assert not zeroed.any(), "zero rows: every code is past the cut"
    assert _repack(np.zeros(1, np.uint8), **dict(kwargs, rows_local=0, row0=0,
                                                 col_starts=np.zeros(5, np.int64))).shape == sentinel.shape


def test_bit_offsets_past_2_pow_31_are_not_truncated():
    """Column starts at 2**31 bits and beyond: only int64 arithmetic reads the
    right bytes.  The plane is 256 MiB of lazily zeroed pages."""
    rate, tile_rows = 3, 32
    plane = np.zeros(2 ** 28 + 64, np.uint8)
    rng = np.random.default_rng(31)
    plane[2 ** 28 - 8:] = rng.integers(1, 256, 72, dtype=np.uint8)
    for start in (2 ** 31 - 8 * 8, 2 ** 31 + 5, 2 ** 31 + 8 * 8 + 3):
        kwargs = dict(col_starts=np.array([start], np.int64), perm=np.zeros(1, np.int32), row0=0,
                      rows_local=tile_rows, rate=rate, group_col0=0, group_byte0=0, n_cols=1, n_tiles=1,
                      chunk_bytes=tile_rows // 8 * rate, tile_bytes=tile_rows // 8 * rate, tile_rows=tile_rows)
        got = _repack(plane, **kwargs)
        assert got.tobytes() == _expected(plane, kwargs).tobytes(), start
        assert got.any()


# ---------------------------------------------------------------------------
# NumPy: refusals, before any byte is written
# ---------------------------------------------------------------------------


def _guard_case():
    plane, kwargs = _case(5, n_cols=4)
    kwargs["out"] = np.full(kwargs["n_tiles"] * kwargs["tile_bytes"], 0xA5, np.uint8)
    return plane, kwargs


def _bad(**changes):
    return lambda plane, kwargs: (changes.get("plane", plane), {**kwargs, **{k: v for k, v in changes.items() if k != "plane"}})


REFUSALS = [
    ("plane", _bad(plane=np.zeros(16, np.int8))),
    ("plane", _bad(plane=np.zeros(16, np.uint16))),
    ("plane", _bad(plane=np.zeros((4, 4), np.uint8))),
    ("plane", _bad(plane=np.zeros(32, np.uint8)[::2])),
    ("plane", _bad(plane=np.zeros(0, np.uint8))),
    ("col_starts", _bad(col_starts=np.zeros(4, np.int32))),
    ("col_starts", _bad(col_starts=np.zeros(4, np.uint64))),
    ("col_starts", _bad(col_starts=np.zeros(8, np.int64)[::2])),
    ("col_starts", _bad(col_starts=np.array([0, -1, 0, 0], np.int64))),
    ("perm", _bad(perm=np.arange(4, dtype=np.int64))),
    ("perm", _bad(perm=np.arange(8, dtype=np.int32)[::2])),
    ("perm", _bad(perm=np.array([0, 1, 2, 4], np.int32))),
    ("perm", _bad(perm=np.array([0, 1, -1, 3], np.int32))),
    ("perm", _bad(group_col0=1)),
    ("out", _bad(out=np.zeros(1, np.int8))),
    ("out", _bad(out=np.zeros(1, np.uint8))),
    ("out", _bad(out=np.zeros(2 * 2 * 4 * 40, np.uint8)[::2])),
    ("rate", _bad(rate=0)),
    ("tile_rows", _bad(tile_rows=0)),
    ("tile_rows", _bad(tile_rows=48)),
    ("chunk_bytes", _bad(chunk_bytes=39)),
    ("row0", _bad(row0=-1)),
    ("rows_local", _bad(rows_local=-1)),
    ("n_cols", _bad(n_cols=-1)),
    ("n_tiles", _bad(n_tiles=-1)),
    ("group_col0", _bad(group_col0=-1)),
    ("group_byte0", _bad(group_byte0=-1)),
    ("group_byte0: 2 is not a multiple of 4", _bad(group_byte0=2, n_cols=1)),
    ("group_byte0", _bad(group_byte0=8)),
    ("tile_bytes|group_byte0", _bad(tile_bytes=159)),
    ("plane", _bad(rows_local=10 ** 6)),
    ("rate", _bad(rate=2.0)),
]


@pytest.mark.parametrize("field, mutate", REFUSALS, ids=[f"{f}-{i}" for i, (f, _) in enumerate(REFUSALS)])
def test_a_bad_call_is_refused_by_name_and_writes_nothing(field, mutate):
    plane, kwargs = _guard_case()
    assert _repack(plane, **kwargs) is kwargs["out"], "the unmutated call is accepted"
    plane, kwargs = _guard_case()
    out = kwargs["out"]
    plane, kwargs = mutate(plane, kwargs)
    if kwargs["out"] is out:
        before = out.copy()
    with pytest.raises(GrammarError, match=field):
        _repack(plane, **kwargs)
    if kwargs["out"] is out:
        assert out.tobytes() == before.tobytes(), "a refusal precedes every write"


@pytest.mark.parametrize("empty", ["n_cols", "n_tiles"])
def test_the_empty_early_return_still_checks_the_operands(empty):
    plane, kwargs = _case(5)
    with pytest.raises(GrammarError, match="plane"):
        _repack(plane.astype(np.int8), **dict(kwargs, **{empty: 0}))
    with pytest.raises(GrammarError, match="col_starts"):
        _repack(plane, **dict(kwargs, **{empty: 0}, col_starts=kwargs["col_starts"].astype(np.int32)))


def test_plane_and_out_may_not_overlap():
    plane, kwargs = _case(5, n_cols=2)
    size = kwargs["n_tiles"] * kwargs["tile_bytes"]
    big = np.concatenate([plane, np.zeros(size, np.uint8)])
    for lo in (0, plane.size - 1):
        with pytest.raises(GrammarError, match="out"):
            _repack(big, out=big[lo:lo + size], **kwargs)
    assert _repack(big[:plane.size], out=big[plane.size:plane.size + size], **kwargs).size == size


def test_inputs_col_starts_and_perm_may_not_overlap_out():
    plane, kwargs = _case(5, n_cols=2)
    size = kwargs["n_tiles"] * kwargs["tile_bytes"]
    backing = np.zeros(max(size, 64), np.uint8)
    col_starts = backing[:16].view(np.int64)
    col_starts[:] = kwargs["col_starts"]
    with pytest.raises(GrammarError, match="out"):
        _repack(plane, out=backing[:size], **dict(kwargs, col_starts=col_starts))
    perm = backing[:8].view(np.int32)
    perm[:] = kwargs["perm"]
    with pytest.raises(GrammarError, match="out"):
        _repack(plane, out=backing[:size], **dict(kwargs, perm=perm))


def test_rows_local_above_tile_capacity_clamps_without_overflow():
    plane, kwargs = _case(5, rows_local=128, tile_rows=64)
    want = _repack(plane, **kwargs)
    got = _repack(plane, **dict(kwargs, rows_local=1 << 64))
    assert got.tobytes() == want.tobytes()


def test_a_column_that_runs_past_the_plane_is_refused():
    """The valid bits of every referenced column lie inside the plane."""
    plane, kwargs = _case(5)
    with pytest.raises(GrammarError, match="plane"):
        _repack(plane[:-8], **kwargs)
    _repack(plane[:-1], **dict(kwargs, rows_local=kwargs["rows_local"] - 2))


# ---------------------------------------------------------------------------
# torch CPU: prepare_window_compact / prepare_window_lut_compact on device="cpu"
# ---------------------------------------------------------------------------


_ENCODED: dict = {}


def _encode(grid, rows, cols, q256, seed, **kwargs):
    """``(blob, EncodedUnit, forests)``; an encode takes seconds, so each is made once."""
    key = (grid.name, rows, cols, q256, seed, tuple(sorted(kwargs.items())))
    if key not in _ENCODED:
        import torch

        from tessera.export import encode_linear_planes

        torch.manual_seed(seed)
        weight = (torch.randn(rows, cols) * 0.02).contiguous()
        exported, unit, forests = encode_linear_planes(
            weight, grid=grid, q256=q256, name="w", verify=False, scale_refit=0, **kwargs)
        _ENCODED[key] = (exported.blob, unit, forests)
    return _ENCODED[key]


def _codes_from_words(rep):
    """Every (row, column) code read back from the persisted words by the
    documented layout: a tile's column chunk is ``16 * rate`` words, MSB-first,
    tiles in sequence.  int64 ``[rows, cols]`` in ORIGINAL column order."""
    words = rep.words.numpy().view(np.uint32)
    out = np.zeros((int(rep.rows), int(rep.cols)), np.int64)
    tile_words = int(rep.tile_words)
    for rate, col0, n, word0 in rep.runs.tolist():
        weight = 1 << np.arange(rate - 1, -1, -1)
        for j in range(n):
            base = word0 + j * 16 * rate
            bits = np.concatenate([
                np.unpackbits(words[t * tile_words + base:t * tile_words + base + 16 * rate]
                              .astype(">u4").view(np.uint8))
                for t in range(int(rep.n_tiles))])
            codes = bits[:int(rep.rows) * rate].reshape(-1, rate).astype(np.int64) @ weight
            out[:, int(rep.perm[col0 + j])] = codes
    return out


def _states(rep, initial_state, window_bits):
    """The window state of every row: ``state = ((state << R) | code) mod 2^L``
    from the cut's incoming state (original column order)."""
    codes = _codes_from_words(rep)
    rates = np.zeros(codes.shape[1], np.int64)
    for rate, col0, n, _ in rep.runs.tolist():
        rates[rep.perm[col0:col0 + n].numpy().astype(np.int64)] = rate
    state = initial_state.numpy().astype(np.int64)
    out = np.zeros_like(codes)
    for row in range(codes.shape[0]):
        state = ((state << rates) | codes[row]) & ((1 << window_bits) - 1)
        out[row] = state
    return out


def _cut(kind, shape):
    """The (rows, cols) ranges of a whole unit and of the TP2-style halves."""
    r0, c0 = {"whole": (0, 0), "rows": (shape[0] // 2, 0), "cols": (0, shape[1] // 2),
              "both": (shape[0] // 2, shape[1] // 2)}[kind]
    return (r0, shape[0]), (c0, shape[1])


KINDS = ["whole", "rows", "cols", "both"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("grid_name, q256, rate_max", [
    ("BF16", 768, 14), ("BF16", 896, 14), ("E4M3", 1536, 8)])
def test_channel_window_reads_back_as_the_reference_weights(grid_name, q256, rate_max, kind):
    """Words, table, scale and incoming state rebuild the reference decoder's
    weights bit for bit, over the whole unit and over row/column cuts."""
    torch = pytest.importorskip("torch")
    from tessera.alphabet import BF16_GRID, E4M3_GRID
    from tessera.compact_prep import prepare_window_compact
    from tessera.decode import reconstruct_unit
    from tessera.unit_artifact import parse_compact_wire

    rows, cols = 64, 512
    blob, encoded, forests = _encode(E4M3_GRID if grid_name == "E4M3" else BF16_GRID, rows, cols, q256, seed=q256)
    rates = tuple(int(r) for r in encoded.rates)
    assert (len(set(rates)) > 1) == (q256 == 896), "the mixed rung is two rate groups"
    want = reconstruct_unit(encoded, forests, None)
    wire = parse_compact_wire(blob, device="cpu", name="w")
    (r0, r1), (c0, c1) = _cut(kind, (rows, cols))
    unit = prepare_window_compact(wire, device="cpu", rows=(r0, r1), cols=(c0, c1), rate_max=rate_max)
    assert unit.rep.words.device.type == "cpu" and unit.rep.words.dtype == torch.int32
    assert int(unit.rep.rows) == r1 - r0 and int(unit.rep.cols) == c1 - c0
    assert int(unit.row_offset) == r0
    if kind in ("rows", "both"):
        assert bool(unit.initial_state.any()), "a row cut inherits a register"
    states = _states(unit.rep, unit.initial_state, int(unit.window_bits))
    weights = unit.table.float()[torch.from_numpy(states)] * unit.scale[:, None]
    assert torch.equal(weights, want[r0:r1, c0:c1].float())
    assert unit.initial_state.dtype == torch.int32 and unit.initial_state.numel() == c1 - c0


def test_rows_past_one_tile_and_every_rate_up_to_the_dense_bound():
    """A 14-bit rate over more than a tile: the words equal the oracle's."""
    torch = pytest.importorskip("torch")
    from tessera.alphabet import BF16_GRID
    from tessera.compact_prep import prepare_window_compact
    from tessera.unit_artifact import parse_compact_wire

    blob, encoded, _ = _encode(BF16_GRID, 576, 16, 3584, seed=14)
    rates = tuple(int(r) for r in encoded.rates)
    assert max(rates) == DENSE_WINDOW_RATE_MAX
    wire = parse_compact_wire(blob, device="cpu", name="w")
    unit = prepare_window_compact(wire, device="cpu", rate_max=DENSE_WINDOW_RATE_MAX)
    assert int(unit.rep.n_tiles) == 2
    assert torch.equal(torch.from_numpy(_codes_from_words(unit.rep)), encoded.body_bits.to(torch.int64))
    with pytest.raises(GrammarError, match="rates"):
        prepare_window_compact(wire, device="cpu")


@pytest.mark.parametrize("device_arg", ["cpu", "torch"])
def test_the_device_is_a_string_or_a_device(device_arg):
    torch = pytest.importorskip("torch")
    from tessera.alphabet import BF16_GRID
    from tessera.compact_prep import _repack_window_compact, prepare_window_compact
    from tessera.unit_artifact import parse_compact_wire

    blob, encoded, _ = _encode(BF16_GRID, 64, 512, 768, seed=768)
    wire = parse_compact_wire(blob, device="cpu", name="w")
    unit = prepare_window_compact(wire, device=torch.device("cpu") if device_arg == "torch" else "cpu")
    assert torch.equal(torch.from_numpy(_codes_from_words(unit.rep)), encoded.body_bits.to(torch.int64))
    with pytest.raises(GrammarError, match="device=meta"):
        _repack_window_compact(wire.metadata, (0, 64), (0, 512), "meta")


@pytest.mark.parametrize("kind", ["whole", "rows"])
def test_scratch_is_reused_and_a_stale_buffer_changes_nothing(kind):
    torch = pytest.importorskip("torch")
    from tessera.alphabet import BF16_GRID
    from tessera.compact_prep import prepare_window_compact
    from tessera.unit_artifact import parse_compact_wire

    blob, _, _ = _encode(BF16_GRID, 64, 512, 896, seed=896)
    wire = parse_compact_wire(blob, device="cpu", name="w")
    rows = None if kind == "whole" else (32, 64)
    want = prepare_window_compact(wire, device="cpu", rows=rows)
    assert len(set(wire.metadata.rates)) > 1, "two rate groups share the destination"
    scratch: dict = {}
    first = prepare_window_compact(wire, device="cpu", rows=rows, scratch=scratch)
    assert torch.equal(first.rep.words, want.rep.words)
    scratch["window_repack"].fill_(-1)
    second = prepare_window_compact(wire, device="cpu", rows=rows, scratch=scratch)
    assert torch.equal(second.rep.words, want.rep.words), "the groups' union is the whole buffer"
    assert second.rep.words.data_ptr() == first.rep.words.data_ptr(), "one reused destination"
    assert torch.equal(second.initial_state, want.initial_state)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("q256", [448, 704])
def test_lut_window_reads_back_as_the_reference_codes(q256, kind):
    torch = pytest.importorskip("torch")
    from tessera.alphabet import E2M1_GRID, tuple_grid
    from tessera.compact_prep import prepare_window_lut_compact
    from tessera.decode import decode_codes_mixed
    from tessera.lane_planes import lut_scale_bytes, pack_scale_nibbles
    from tessera.manifest import BodyKind, ScalePlaneKind
    from tessera.unit_artifact import parse_compact_wire

    rows, cols = 64, 512
    blob, encoded, forests = _encode(tuple_grid(E2M1_GRID, 2), rows, cols, q256, seed=q256,
                                     body=BodyKind.WINDOW, scale_plane=ScalePlaneKind.LUT, window_bits=14)
    steps = encoded.body_bits.shape[0]
    wire = parse_compact_wire(blob, device="cpu", name="w")
    (r0, r1), (c0, c1) = _cut(kind, (rows, cols))
    unit = prepare_window_lut_compact(wire, device="cpu", rows=(r0, r1), cols=(c0, c1))
    assert (unit.rows, unit.cols, int(unit.rep.rows)) == (r1 - r0, c1 - c0, (r1 - r0) // 2)
    states = torch.from_numpy(_states(unit.rep, unit.initial_state, int(unit.window_bits)))
    want = decode_codes_mixed(encoded, forests, None)[r0 // 2:r1 // 2, c0:c1]
    assert torch.equal(unit.codes[states].to(torch.int64), want.to(torch.int64))
    assert steps == rows // 2
    assert torch.equal(unit.scale_lut, lut_scale_bytes(encoded.scale_lut, "cpu"))
    if kind == "whole":
        assert torch.equal(unit.scale_plane, pack_scale_nibbles(encoded.scale_refine, rows, cols, int(encoded.half)))


def test_the_cpu_path_imports_neither_triton_nor_vllm(monkeypatch):
    """With ``triton`` and ``vllm`` unimportable and ``kernel_wire`` unloaded,
    both preparers still build their units on the CPU."""
    pytest.importorskip("torch")
    from importlib.abc import MetaPathFinder

    from tessera.alphabet import BF16_GRID, E2M1_GRID, tuple_grid
    from tessera.compact_prep import prepare_window_compact, prepare_window_lut_compact
    from tessera.manifest import BodyKind, ScalePlaneKind
    from tessera.unit_artifact import parse_compact_wire

    value, _, _ = _encode(BF16_GRID, 64, 512, 768, seed=768)
    lut, _, _ = _encode(tuple_grid(E2M1_GRID, 2), 64, 512, 448, seed=448, body=BodyKind.WINDOW,
                        scale_plane=ScalePlaneKind.LUT, window_bits=14)
    wires = [parse_compact_wire(blob, device="cpu", name="w") for blob in (value, lut)]

    class Blocker(MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in ("triton", "vllm"):
                raise ImportError(f"blocked: {name}")

    import tessera

    for name in [m for m in sys.modules if m.split(".")[0] in ("triton", "vllm") or m == "tessera.kernel_wire"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.delattr(tessera, "kernel_wire", raising=False)
    monkeypatch.setattr(sys, "meta_path", [Blocker(), *sys.meta_path])
    with pytest.raises(ImportError, match="blocked"):
        importlib.import_module("triton")
    prepare_window_compact(wires[0], device="cpu")
    prepare_window_lut_compact(wires[1], device="cpu")
    assert not [m for m in sys.modules if m.split(".")[0] in ("triton", "vllm") or m == "tessera.kernel_wire"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("grid_name, q256", [("E4M3", 880), ("BF16", 656), ("E2M1x2", 272), ("E2M1x2", 448)])
def test_importance_placed_stored_window_repacks_bit_exact_on_cpu(grid_name, q256, kind):
    """Non-Bresenham importance-placed (STORED) wires at step-16 rungs repack
    bit-for-bit through repack_window_stream_cpu across whole and TP-style cuts."""
    torch = pytest.importorskip("torch")
    from tessera.alphabet import BF16_GRID, E2M1_GRID, E4M3_GRID, tuple_grid
    from tessera.compact_prep import prepare_window_compact, prepare_window_lut_compact
    from tessera.decode import decode_codes_mixed, reconstruct_unit
    from tessera.export import encode_linear_planes
    from tessera.manifest import ArrangementMode, BodyKind, ScalePlaneKind
    from tessera.unit_artifact import parse_compact_wire

    rows, cols = 64, 512
    key = ("stored_imp", grid_name, q256)
    if key not in _ENCODED:
        torch.manual_seed(q256)
        weight = (torch.randn(rows, cols) * 0.02).contiguous()
        # Concentrate importance in the first 64 columns of each 256-col superblock
        # so importance_rate_schedule produces a strictly non-Bresenham STORED layout.
        hessian_diag = torch.cat([torch.full((64,), 100.0), torch.full((192,), 0.01)] * 2)
        grid = {"E4M3": E4M3_GRID, "BF16": BF16_GRID, "E2M1x2": tuple_grid(E2M1_GRID, 2)}[grid_name]
        extra = ({"body": BodyKind.WINDOW, "scale_plane": ScalePlaneKind.LUT, "window_bits": 14}
                 if grid_name == "E2M1x2" else {})
        exported, encoded, forests = encode_linear_planes(
            weight, grid=grid, q256=q256, name="w_imp", verify=False, scale_refit=0,
            ldl=torch.eye(cols), ldl_block=256, hessian_diag=hessian_diag, **extra,
        )
        _ENCODED[key] = (exported.blob, encoded, forests)
    blob, encoded, forests = _ENCODED[key]
    wire = parse_compact_wire(blob, device="cpu", name="w_imp")
    assert wire.metadata.manifest.arrangement is ArrangementMode.STORED
    rates = wire.metadata.rates
    assert len(set(rates)) == 2
    assert sum(rates[:64]) > sum(rates[192:256]), "importance schedule must concentrate higher rates"

    (r0, r1), (c0, c1) = _cut(kind, (rows, cols))
    if grid_name == "E2M1x2":
        unit = prepare_window_lut_compact(wire, device="cpu", rows=(r0, r1), cols=(c0, c1))
        states = torch.from_numpy(_states(unit.rep, unit.initial_state, int(unit.window_bits)))
        want = decode_codes_mixed(encoded, forests, None)[r0 // 2:r1 // 2, c0:c1]
        assert torch.equal(unit.codes[states].to(torch.int64), want.to(torch.int64))
    else:
        unit = prepare_window_compact(wire, device="cpu", rows=(r0, r1), cols=(c0, c1))
        states = _states(unit.rep, unit.initial_state, int(unit.window_bits))
        want = reconstruct_unit(encoded, forests, None)[r0:r1, c0:c1].float()
        weights = unit.table.float()[torch.from_numpy(states)] * unit.scale[:, None]
        assert torch.equal(weights, want)

