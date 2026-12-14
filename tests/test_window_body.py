"""Schema minor 2: the window body.

One wire change behind one measurement
(``docs/measurements/tessera-window-body-2026-09-02.md``): on the hardware
tile, a trellis whose reconstruction at a position is a table lookup on the
last L bits of the column's stream (Tseng et al.'s bitshift trellis) beats
the shaped convolutional trellis by 1.2-1.3x below the E2M1x2 cap and on
E4M3 under a per-channel plane, and at L=14 beats EXL3 K4 in output space
at 4.0 bpp.  These tests hold the implementation to what the measurement
relied on:

  * ``viterbi_window`` is *exact* -- its summed squared error equals the
    exhaustive search over every bit string, with and without weights, at
    arity 1 and 2 -- and it starts from state 0, as the decoder assumes;
  * ``replay_window`` lands on the encoder's states from the bits alone;
  * the seam round-trips: the table rides the ALPHABET plane, DESCENDANT and
    COMPLETION are empty, the header says minor 2, the accountant agrees
    with the bytes to the bit, and the reader needs nothing but bytes;
  * every TCQ artifact is untouched: same bytes, same minor, same profile id;
  * the profile id binds the body kind, the width and the reach terms that
    move bytes (issue #77), the reader fails closed on a manifest that
    disagrees with it or a table outside the grid,
    and the kernel lane decodes the body at the wire's own bytes
    (``tests/test_kernel_window.py``);
  * the exporter records the body and replays a config at its own meaning.
"""
import itertools
from fractions import Fraction

import pytest
import torch

from tessera.alphabet import (
    BF16_GRID,
    E2M1_GRID,
    E4M3_GRID,
    build_forest,
    tuple_grid,
)
from tessera.calculator import terminal_rate
from tessera.container import SCHEMA_MINOR, parse, serialize
from tessera.decode import decode_codes_mixed, reconstruct_unit, replay_window
from tessera.encode import (
    encode_unit,
    encode_units,
    grid_vector_table,
    viterbi_window,
    window_table,
    window_table_reach,
)
from tessera.errors import GrammarError, ManifestError, TesseraError
from tessera.export import (
    DEFAULT_BODY,
    DEFAULT_WINDOW_BITS,
    encode_linear,
    encode_settings_from_config,
    export_checkpoint,
    read_checkpoint_config,
)
from tessera.grammar import bresenham_rate_schedule, root_from_q256
from tessera.scale_channel import default_channel_sigma, initial_channel_scale
from tessera.manifest import WINDOW_BITS_MAX, BodyKind, ScalePlaneKind
from tessera.planes import PlaneKind, PlaneLayout
from tessera.trellis import ConvCode
from tessera.unit_artifact import (
    build_unit_artifact,
    encoder_profile_id,
    read_unit_artifact,
)

CODE = ConvCode(memory=6)
K2 = tuple_grid(E2M1_GRID, 2)
WINDOW = BodyKind.WINDOW


def _weights(rows=64, cols=512, seed=0):
    torch.manual_seed(seed)
    return torch.randn(rows, cols) * 0.02


def _elements(blob: bytes, kind: PlaneKind) -> int:
    art = parse(blob)
    return art.terminal.plane_elements[art.manifest.plane_order.index(kind)]


# ------------------------------------------------------------ the trellis


def _exhaustive(targets, vectors, window, rate, weights=None):
    """Every bit string of a column, from state 0: the oracle the Viterbi must match."""
    steps = targets.shape[0] // vectors.shape[1]
    arity = vectors.shape[1]
    mask = (1 << window) - 1
    total = 0.0
    for col in range(targets.shape[1]):
        best = None
        for bits in itertools.product(range(1 << rate), repeat=steps):
            state, cost = 0, 0.0
            for step, new in enumerate(bits):
                state = ((state << rate) | new) & mask
                for k in range(arity):
                    row = step * arity + k
                    err = float(targets[row, col] - vectors[state, k]) ** 2
                    if weights is not None:
                        err *= float(weights[row, col])
                    cost += err
            best = cost if best is None else min(best, cost)
        total += best
    return total


@pytest.mark.parametrize("rate,window,arity", [(1, 3, 1), (2, 4, 1), (2, 5, 2), (3, 5, 1), (3, 3, 1)])
def test_window_viterbi_is_the_exhaustive_search(rate, window, arity):
    torch.manual_seed(rate * 10 + window + arity)
    steps, cols = 5, 3
    vectors = torch.randn(1 << window, arity)
    targets = torch.randn(steps * arity, cols)
    states, sse = viterbi_window(targets, vectors, window, rate)
    assert states.shape == (steps, cols)
    assert sse == pytest.approx(_exhaustive(targets, vectors, window, rate), rel=1e-5)
    # the states are a legal path from state 0 and cost exactly ``sse``
    bits = states & ((1 << rate) - 1)
    assert torch.equal(replay_window(bits, window, rate), states)
    hat = vectors[states].permute(0, 2, 1).reshape(steps * arity, cols)
    assert float(((hat - targets) ** 2).sum()) == pytest.approx(sse, rel=1e-5)


def test_window_viterbi_honours_per_position_weights():
    torch.manual_seed(3)
    vectors = torch.randn(16, 1)
    targets = torch.randn(4, 2)
    weights = torch.rand(4, 2) + 0.1
    _, sse = viterbi_window(targets, vectors, 4, 2, weights=weights)
    assert sse == pytest.approx(_exhaustive(targets, vectors, 4, 2, weights), rel=1e-5)


def test_window_viterbi_is_chunk_invariant():
    torch.manual_seed(4)
    vectors = torch.randn(256, 1)
    targets = torch.randn(32, 40)
    a, sa = viterbi_window(targets, vectors, 8, 3, chunk=7)
    b, sb = viterbi_window(targets, vectors, 8, 3, chunk=512)
    assert torch.equal(a, b) and sa == pytest.approx(sb)


def test_window_viterbi_refuses_a_rate_the_window_cannot_hold():
    with pytest.raises(GrammarError, match="does not fit"):
        viterbi_window(torch.zeros(4, 1), torch.zeros(8, 1), 3, 4)
    with pytest.raises(GrammarError, match="states"):
        viterbi_window(torch.zeros(4, 1), torch.zeros(8, 1), 4, 2)


def test_replay_window_is_the_shift_register():
    torch.manual_seed(5)
    for rate, window in ((1, 6), (3, 7), (4, 4), (7, 9)):
        bits = torch.randint(0, 1 << rate, (12, 3))
        states = replay_window(bits, window, rate)
        mask = (1 << window) - 1
        for col in range(3):
            state = 0
            for step in range(12):
                state = ((state << rate) | int(bits[step, col])) & mask
                assert int(states[step, col]) == state


# --------------------------------------------------------------- the table


def test_window_table_is_deterministic_snapped_and_cached():
    a = window_table(K2, 10, seed=1)
    b = window_table(K2, 10, seed=1)
    assert torch.equal(a, b) and a.numel() == 1024 and a.dtype == torch.uint8
    assert int(a.max()) < K2.size
    assert not torch.equal(a, window_table(K2, 10, seed=2))
    assert not torch.equal(a, window_table(K2, 10, seed=1, sigma=2.0))
    a[0] = 255                                   # a caller's copy, never the cache's
    assert int(window_table(K2, 10, seed=1)[0]) < K2.size
    # E4M3's duplicate slots are never chosen: ties fall to the lower, legal byte
    e = window_table(E4M3_GRID, 12)
    assert not bool(((e == 0x7F) | (e == 0xFF) | (e == 0x80)).any())
    with pytest.raises(GrammarError):
        window_table(K2, WINDOW_BITS_MAX + 1)
    # narrower than a half: order statistics of one half's worth, no crash
    for bits in (1, 2, 3):
        small = window_table(E2M1_GRID, bits)
        assert small.numel() == 1 << bits and int(small.max()) < E2M1_GRID.size
        assert window_table(K2, bits, sigma=1.0).numel() == 1 << bits
    with pytest.raises(GrammarError, match="sigma"):
        window_table(K2, 8, sigma=0.0)


def test_the_table_says_what_spread_the_grid_actually_delivered():
    """#84: a grid has a peak, so past a point the table stops widening.

    The clamp is not a defect -- an alphabet is allowed to end -- but it was
    silent, and a sweep that reports only the realised reach reads the flat
    curve past the clamp as "the axis stopped mattering".  It has not: on
    ``L2.mlp.down_proj`` at R2048 the h error runs 1.41x at ratio 1.75 and
    1.99x at 4.0 with the realised reach pinned at 4.7568 row-RMS throughout.
    What moves there is the table's *interior*, and ``saturated`` is the
    number that shows it.
    """
    base = default_channel_sigma(E4M3_GRID)
    inside = window_table_reach(E4M3_GRID, 14, sigma=base, seed=0)
    assert inside.realised == 384.0 and inside.saturated == 0
    # Snapping can round the outermost quantile *up*, so "delivered" sits
    # just above 1 while nothing has clamped.
    assert 1.0 < inside.delivered < 1.05

    wide = [window_table_reach(E4M3_GRID, 14, sigma=r * base, seed=0)
            for r in (1.25, 1.5, 2.0, 4.0)]
    # Realised reach saturates at the grid's peak and never moves again ...
    assert [w.realised for w in wide] == [448.0] * 4
    # ... while the request keeps growing, so what was delivered keeps falling
    assert [round(w.delivered, 3) for w in wide] == [0.949, 0.791, 0.593, 0.297]
    # ... and the interior keeps deforming, which is the part the reach hides.
    assert [w.saturated for w in wide] == [4, 36, 358, 4120]
    assert all(a.saturated < b.saturated for a, b in zip(wide, wide[1:]))

    # BF16 has ~120 binades of margin at each end, so nothing clamps there.
    bf16 = [window_table_reach(BF16_GRID, 14, sigma=s, seed=0) for s in (1.0, 4.0)]
    assert [b.saturated for b in bf16] == [0, 0]
    assert all(0.99 < b.delivered <= 1.0 for b in bf16)


def test_the_encoder_records_the_spread_the_grid_delivered():
    """The clamp happens in the encoder, so the encoder is what records it."""
    w = _weights()
    base = default_channel_sigma(E4M3_GRID)
    rates = (4,) * w.shape[1]
    common = dict(body=WINDOW, window_bits=10,
                  scale_plane=ScalePlaneKind.CHANNEL, scale_refit=1)
    honoured = encode_unit(w, E4M3_GRID, rates, CODE, **common)
    assert honoured.table_reach is not None
    assert honoured.table_reach.saturated == 0
    clamped = encode_unit(w, E4M3_GRID, rates, CODE, **common,
                          window_sigma=4.0 * base)
    assert clamped.table_reach.realised == 448.0
    assert clamped.table_reach.delivered < 0.4
    assert clamped.table_reach.saturated > 0
    # Diagnostic, never wire: the field decides no byte, so a table that
    # clamped and one that did not are told apart only by their contents.
    assert honoured.table_reach != clamped.table_reach


# --------------------------------------------------------------- the seam


def test_replay_lands_on_the_encoders_states_over_mixed_rates():
    w = _weights()
    rates = bresenham_rate_schedule(root_from_q256(int(4.5 * 256)), 512, cap=7)
    assert set(rates) == {4, 5}
    unit = encode_unit(w, E4M3_GRID, rates, CODE, body=WINDOW, window_bits=8,
                       scale_plane=ScalePlaneKind.LUT, scale_refit=1)
    assert unit.body is WINDOW and unit.window_bits == 8 and unit.span == 1
    assert unit.completion_limit == 0 and not unit.completion_bits.any()
    for rate in (4, 5):
        which = torch.tensor([j for j, r in enumerate(rates) if r == rate])
        assert torch.equal(replay_window(unit.body_bits[:, which], 8, rate), unit.anchors[:, which])
    assert torch.equal(unit.codes, unit.window_codes.long()[unit.anchors])


def test_a_window_encode_holds_five_bytes_a_position_into_its_first_viterbi(monkeypatch):
    """tessera#2964: an int32 state and the body byte, and no int64 code plane.

    The planes ``_encode_unit_steps`` gives its first trellis pass are what a
    whole lm_head [248320, 2048] holds before it runs anything: 2.54 GB at 5
    bytes a position, not 8.65 GB at 17.  COMPLETION is one shared int64 zero.

    Pre-fix: ``AssertionError: 17.0 bytes a position``.
    """
    import tessera.encode as encode_mod

    held = []
    run_pass = encode_mod._run_pass

    def first_planes(passes, nonfinite, **kw):
        storages = {plane.untyped_storage().data_ptr(): plane.untyped_storage().nbytes()
                    for p in passes for plane in p.planes if plane is not None}
        held.append(sum(storages.values()))
        return run_pass(passes, nonfinite, **kw)

    monkeypatch.setattr(encode_mod, "_run_pass", first_planes)
    w = _weights()
    encode_unit(w, E4M3_GRID, (4,) * 512, CODE, body=WINDOW, window_bits=8,
                scale_plane=ScalePlaneKind.CHANNEL, scale_refit=1)
    per_position = (held[0] - torch.long.itemsize) / w.numel()
    assert per_position == torch.int32.itemsize + torch.uint8.itemsize, f"{per_position} bytes a position"


@pytest.mark.parametrize("released", [0, 96])
def test_a_window_unit_stores_its_states_and_computes_its_codes(released):
    """tessera#2964: a window unit stores no code plane unless a release moved codes.

    ``codes`` is read off the table and the states.  The expectation is built
    from the table, the states and the release planes, not from the encoder.
    Pre-fix: ``AssertionError: ['anchors', 'codes']`` -- the two int64
    ``[steps, cols]`` planes the unit held.
    """
    grid, rate = (E2M1_GRID, 3) if released else (E4M3_GRID, 4)
    unit = encode_unit(_weights(), grid, (rate,) * 512, CODE, body=WINDOW, window_bits=8,
                       scale_plane=ScalePlaneKind.LUT, scale_refit=1, released_positions=released)
    stored = [name for name, value in vars(unit).items()
              if isinstance(value, torch.Tensor) and value.dtype == torch.long
              and value.untyped_storage().nbytes() >= 8 * unit.body_bits.numel()]
    assert stored == (["codes"] if released else []), stored
    assert unit.anchors.dtype == torch.int32 and unit.released_positions == released
    want = unit.window_codes.long()[unit.anchors.long()].reshape(-1)
    want[unit.release_index] = unit.release_code
    codes = unit.codes
    assert codes.dtype == torch.long and torch.equal(codes.reshape(-1), want)
    assert (unit.codes is codes) == bool(released)      # computed on each read, never kept


#: ``(grid, rate mixes, settings)`` per arity: the arity-2 case decodes two
#: rows a step, so a slab boundary splits the output at ``2 * r0``.
_SLAB_CASES = {
    "e4m3": (E4M3_GRID, (4.3, 4.7),
             dict(window_bits=8, scale_plane=ScalePlaneKind.CHANNEL, scale_refit=1)),
    "e2m1x2": (K2, (6.3, 6.7),
               dict(window_bits=10, scale_plane=ScalePlaneKind.LUT, scale_refit=0)),
}


@pytest.mark.parametrize("case", sorted(_SLAB_CASES))
@pytest.mark.parametrize("per_unit", [False, True], ids=["uniform", "per-unit"])
def test_the_window_epilogue_is_slab_invariant_and_holds_one_slab(monkeypatch, per_unit, case):
    """tessera#2964: the epilogue writes a slab of steps at a time, and no slab moves a bit.

    A batch of two at an irregular rate mix -- columns with no stride, so the
    planes are written through an index tensor -- is encoded at the default
    slab and at one that splits every rate group, some with a short last
    slab, at arity 1 and 2.  Every pass's decoded units, every plane, the sse
    and the wire agree bit for bit.  Then the largest int64 an index or a mask
    makes must fit the slab; before, it was a whole state.

    Pre-fix: ``AssertionError: 368640 > 20000`` (e4m3, uniform),
    ``184320 > 20000`` (e4m3, per-unit), ``184320 > 20000`` (e2m1x2,
    uniform) and ``92160 > 20000`` (e2m1x2, per-unit).
    """
    from torch.utils._python_dispatch import TorchDispatchMode

    import tessera.encode as encode_mod

    class LargestInt64(TorchDispatchMode):
        nbytes = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if (func.overloadpacket in (torch.ops.aten.index, torch.ops.aten.bitwise_and)
                    and out.dtype == torch.long):
                self.nbytes = max(self.nbytes, out.numel() * out.element_size())
            return out

    decoded = []
    run_pass = encode_mod._run_pass

    def keep_units(passes, nonfinite, **kw):
        answer = run_pass(passes, nonfinite, **kw)
        decoded.append([units.clone() for units, _ in answer])
        return answer

    monkeypatch.setattr(encode_mod, "_run_pass", keep_units)
    grid, mixes, settings = _SLAB_CASES[case]
    weights = [_weights(seed=s) for s in (0, 1)]
    q256 = [int(q * 256) for q in (mixes if per_unit else mixes[:1] * 2)]
    rates = [bresenham_rate_schedule(root_from_q256(q), 512, cap=7) for q in q256]

    def encode():
        return encode_units(weights, grid, rates, CODE, body=WINDOW, **settings)

    whole = encode()
    # At least one step of the widest group a batch of two can make (2 x 512
    # int64 columns), and less than every group's whole state.
    slab = 20_000
    monkeypatch.setattr(encode_mod, "_WINDOW_EPILOGUE_BYTES", slab, raising=False)
    sliced = encode()
    half = len(decoded) // 2
    for at_whole, at_slab in zip(decoded[:half], decoded[half:]):
        assert all(torch.equal(a, b) for a, b in zip(at_whole, at_slab))
    for one, other, q in zip(whole, sliced, q256):
        for plane in ("anchors", "body_bits", "codes"):
            assert torch.equal(getattr(one, plane), getattr(other, plane)), plane
        assert one.sse.hex() == other.sse.hex()
        assert (build_unit_artifact(one, "u", grid, q, CODE)[2]
                == build_unit_artifact(other, "u", grid, q, CODE)[2])
    with LargestInt64() as mode:
        encode()
    assert mode.nbytes <= slab, f"{mode.nbytes} > {slab}"


@pytest.mark.parametrize(
    "grid,q256,window,plane,diagonals",
    [
        (K2, 7 * 256, 9, ScalePlaneKind.LUT, False),
        (K2, 6 * 256, 10, ScalePlaneKind.LUT, True),
        (K2, 6 * 256 + 128, 10, ScalePlaneKind.S6B, False),
        (E4M3_GRID, 4 * 256, 8, ScalePlaneKind.LUT, False),
        (E4M3_GRID, int(4.5 * 256), 7, ScalePlaneKind.S6B, True),
        (E2M1_GRID, 3 * 256, 6, ScalePlaneKind.LUT, False),
    ],
)
def test_wire_round_trip_of_a_window_body(grid, q256, window, plane, diagonals):
    w = _weights()
    rates = bresenham_rate_schedule(root_from_q256(q256), 512, cap=grid.rate_cap)
    unit = encode_unit(w, grid, rates, CODE, body=WINDOW, window_bits=window,
                       scale_plane=plane, with_diagonals=diagonals, scale_refit=1)
    # This assertion pins the WINDOW record's own lowest minor, not the
    # independent encoder-identity envelope.
    manifest, region, blob = build_unit_artifact(
        unit, "unit0", grid, q256, CODE, fixture_id=None, layout=PlaneLayout.LEGACY
    )
    assert torch.equal(read_unit_artifact(blob), reconstruct_unit(unit, grid, None))
    assert blob[10] == 2, "schema minor 2"
    art = parse(blob)
    assert art.manifest.body is WINDOW and art.manifest.window_bits == window
    assert art.manifest.span == 1 and art.manifest.scale_plane.kind is plane
    assert art.terminal.exact_bytes == len(region)
    assert _elements(blob, PlaneKind.ALPHABET) == 1 << window
    assert _elements(blob, PlaneKind.DESCENDANT) == 0
    assert _elements(blob, PlaneKind.COMPLETION) == 0
    assert region[: 1 << window] == bytes(unit.window_codes.tolist())
    # the accountant prices the table exactly as the wire charges it
    rows, cols = w.shape
    predicted = terminal_rate(
        q256, rows, cols, with_scale_base=plane is ScalePlaneKind.S6B,
        with_scale_refine=True, with_diagonals=diagonals, cap=grid.rate_cap,
        arity=grid.arity, window_bits=window,
    )
    assert predicted == art.terminal.exact_bpp
    assert art.terminal.exact_bpp - Fraction(8 << window, w.numel()) == Fraction(
        sum(rates) * (rows // grid.arity) + (rows * cols // 16) * (4 + (4 if plane is ScalePlaneKind.S6B else 0))
        + (16 * (rows + cols) if diagonals else 0), w.numel()
    )


def test_a_window_body_refuses_what_it_has_no_meaning_for():
    w = _weights()
    with pytest.raises(GrammarError, match="span"):
        encode_unit(w, K2, (7,) * 512, CODE, body=WINDOW, window_bits=9, span=2)
    with pytest.raises(GrammarError, match="completion"):
        encode_unit(w, K2, (6,) * 512, CODE, body=WINDOW, window_bits=9, completion=1)
    with pytest.raises(GrammarError, match="cannot hold"):
        encode_unit(w, K2, (7,) * 512, CODE, body=WINDOW, window_bits=6)
    with pytest.raises(GrammarError, match="only meaningful"):
        encode_unit(w, {7: build_forest(7, grid=K2)}, (7,) * 512, CODE, window_bits=9)
    with pytest.raises(GrammarError, match="forests"):
        encode_unit(w, K2, (7,) * 512, CODE)                 # TCQ needs its forests
    with pytest.raises(GrammarError, match="table"):
        unit = encode_unit(w, K2, (7,) * 512, CODE, body=WINDOW, window_bits=9)
        unit.window_codes = None
        build_unit_artifact(unit, "unit0", K2, 7 * 256, CODE)


# ----------------------------------------------------- what did not change


def test_tcq_artifacts_are_byte_identical_and_keep_their_minor():
    w = _weights()
    unit = encode_unit(w, {7: build_forest(7, grid=K2)}, (7,) * 512, CODE)
    assert unit.body is BodyKind.TCQ and unit.window_bits == 0 and unit.window_codes is None
    manifest, _, blob = build_unit_artifact(
        unit, "unit0", {7: build_forest(7, grid=K2)}, 7 * 256, CODE,
        fixture_id=None, layout=PlaneLayout.LEGACY,
    )
    assert blob[10] == 0 and manifest.schema_minor == 0
    assert manifest.body is BodyKind.TCQ and manifest.window_bits == 0
    assert manifest.encode() == manifest.encode(0) == manifest.encode(1)[: len(manifest.encode(0))]
    span2 = encode_unit(w, {7: build_forest(7, grid=K2)}, (7,) * 512, CODE, span=2,
                        scale_plane=ScalePlaneKind.LUT)
    m2, _, blob2 = build_unit_artifact(
        span2, "unit0", {7: build_forest(7, grid=K2)}, 7 * 256, CODE,
        fixture_id=None, layout=PlaneLayout.LEGACY,
    )
    assert blob2[10] == 1 and m2.schema_minor == 1
    # a minor-2 manifest cannot be squeezed into minor 1
    win = encode_unit(w, K2, (7,) * 512, CODE, body=WINDOW, window_bits=9)
    mw, _, _ = build_unit_artifact(
        win, "unit0", K2, 7 * 256, CODE, fixture_id=None, layout=PlaneLayout.LEGACY
    )
    assert mw.schema_minor == 2
    with pytest.raises(ManifestError, match="needs minor 2"):
        mw.encode(1)
    with pytest.raises(ManifestError, match="only meaningful"):
        manifest.__class__(**{**manifest.__dict__, "window_bits": 9})
    with pytest.raises(ManifestError, match="span must be 1"):
        mw.__class__(**{**mw.__dict__, "span": 2})
    with pytest.raises(ManifestError, match="cannot hold"):
        mw.__class__(**{**mw.__dict__, "window_bits": 6})


def test_profile_id_binds_the_body_its_width_and_the_reach_terms():
    rates = (7,) * 8
    base = encoder_profile_id(CODE, rates, K2)
    assert encoder_profile_id(CODE, rates, K2, 1, ScalePlaneKind.S6B, BodyKind.TCQ, 0) == base
    w9 = encoder_profile_id(CODE, rates, K2, 1, ScalePlaneKind.S6B, WINDOW, 9)
    w10 = encoder_profile_id(CODE, rates, K2, 1, ScalePlaneKind.S6B, WINDOW, 10)
    assert len({base, w9, w10}) == 3
    # no convolutional code is involved, so none is bound
    assert encoder_profile_id(None, rates, K2, 1, ScalePlaneKind.S6B, WINDOW, 9) == w9
    assert encoder_profile_id(ConvCode(3), rates, K2, 1, ScalePlaneKind.S6B, WINDOW, 9) == w9
    assert encoder_profile_id(None, rates, K2, 1, ScalePlaneKind.LUT, WINDOW, 9) != w9
    # the reach spellings bind where they move bytes (issue #77): a window
    # table's seed and spread under a WINDOW body, the row spread under a
    # CHANNEL plane -- and default spellings reproduce the old digest, which
    # is what keeps every default artifact byte-identical across minor 5.
    assert encoder_profile_id(None, rates, K2, 1, ScalePlaneKind.S6B, WINDOW, 9,
                              0, None, None) == w9
    assert encoder_profile_id(None, rates, K2, 1, ScalePlaneKind.S6B, WINDOW, 9,
                              1, None, None) != w9
    assert encoder_profile_id(None, rates, K2, 1, ScalePlaneKind.S6B, WINDOW, 9,
                              0, 1.0, None) != w9
    assert encoder_profile_id(None, rates, K2, 1, ScalePlaneKind.S6B, WINDOW, 9,
                              0, None, 1.0) == w9
    assert encoder_profile_id(None, rates, K2, 1, ScalePlaneKind.CHANNEL, WINDOW, 9,
                              0, None, 1.0) != encoder_profile_id(
                                  None, rates, K2, 1, ScalePlaneKind.CHANNEL, WINDOW, 9)
    with pytest.raises(GrammarError, match="span 1"):
        encoder_profile_id(None, rates, K2, 2, ScalePlaneKind.S6B, WINDOW, 9)
    with pytest.raises(GrammarError, match="convolutional"):
        encoder_profile_id(None, rates, K2)


def test_the_reader_fails_closed_on_a_manifest_that_disagrees_with_the_profile():
    w = _weights()
    unit = encode_unit(w, K2, (7,) * 512, CODE, body=WINDOW, window_bits=9)
    manifest, region, _ = build_unit_artifact(unit, "unit0", K2, 7 * 256, CODE)
    # the same bytes, a manifest claiming a different width: refused, never
    # decoded against a table that is not there
    lying = manifest.__class__(**{**manifest.__dict__, "window_bits": 10})
    with pytest.raises(TesseraError):
        read_unit_artifact(serialize(lying, region))
    # a manifest claiming a TCQ body over a window profile: no code matches
    tcq = manifest.__class__(**{**manifest.__dict__, "body": BodyKind.TCQ, "window_bits": 0})
    with pytest.raises(TesseraError):
        read_unit_artifact(serialize(tcq, region))


def test_a_table_outside_the_grid_is_refused_before_it_indexes_anything():
    w = _weights()
    unit = encode_unit(w, E2M1_GRID, (3,) * 512, CODE, body=WINDOW, window_bits=6)
    unit.window_codes = unit.window_codes.clone()
    unit.window_codes[5] = 16                    # E2M1 has sixteen codes: 0..15
    with pytest.raises(GrammarError, match="outside"):
        decode_codes_mixed(unit, E2M1_GRID, None)
    with pytest.raises(GrammarError, match="outside"):
        build_unit_artifact(unit, "unit0", E2M1_GRID, 3 * 256, CODE)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernel lane is a CUDA path")
def test_the_kernel_lane_decodes_a_window_body():
    """The lane packs a window body and decodes it to the reader's weights.

    It refused one until the shift-register GEMV landed; the decode itself
    lives in ``tests/test_kernel_window.py``, which is where the widths, the
    grids, the scale planes and the shapes are swept.  This is the seam
    check: a window unit reaches the kernel lane at all, and it accepts a
    bare grid where a TCQ unit hands it a forest.
    """
    from tessera.kernel import gemv_from_packed, pack_unit_for_kernel

    w = _weights(rows=256, cols=512).cuda()
    unit = encode_unit(w, K2, (7,) * 512, CODE, body=WINDOW, window_bits=9,
                       scale_plane=ScalePlaneKind.LUT, scale_refit=0)
    packed = pack_unit_for_kernel(unit, K2, CODE)
    assert packed["kind"] == "window" and packed["window_bits"] == 9
    reference = reconstruct_unit(unit, K2, None).float()
    x = torch.zeros(512, device="cuda")
    x[3] = 1.0
    assert torch.equal(gemv_from_packed(x, packed, lanes=8, split_k=4), reference[:, 3])


# ---------------------------------------------------------------- exporter


def test_the_default_is_per_grid_and_the_constants_are_the_coset_recipes():
    """``DEFAULT_BODY``/``DEFAULT_WINDOW_BITS`` spell the coset-trellis recipe
    (E2M1, and E2M1x2 at its cap).  The window body flipped on 2026-09-02
    for E4M3 and for E2M1x2 below the cap, once the kernel lane decoded it
    and the fused Viterbi encoded it."""
    from tessera.alphabet import E4M3_GRID
    from tessera.export import wire_recipe

    assert DEFAULT_BODY is BodyKind.TCQ and DEFAULT_WINDOW_BITS == 0
    assert wire_recipe(E4M3_GRID, 1024).body is WINDOW
    assert wire_recipe(K2, 6 * 128).body is WINDOW and wire_recipe(K2, 7 * 128).body is BodyKind.TCQ


def test_encode_linear_and_the_config_carry_the_window_body(tmp_path):
    w = _weights().bfloat16()
    exported = encode_linear(w, grid=K2, q256=6 * 128, name="w", body=WINDOW, window_bits=10,
                             window_seed=7, window_sigma=2.5)
    art = parse(exported.blob)
    # A non-default reach spelling needs minor 5 (issue #77); the record's own
    # lower bound is pinned on the LEGACY layout in ``test_profile_reach``.
    # A live header is the current minor: since minor 7 the plane layout, not
    # the reach record or the identity field, is what sets it.
    assert exported.blob[10] == art.manifest.schema_minor == SCHEMA_MINOR
    assert art.manifest.body is WINDOW and art.manifest.window_bits == 10
    assert art.manifest.reach is not None
    assert (art.manifest.reach.window_seed, art.manifest.reach.window_sigma,
            art.manifest.reach.channel_sigma) == (7, 2.5, None)
    export_checkpoint({"w": w}, {"w": 6 * 128}, tmp_path, grid=K2, body=WINDOW,
                      window_bits=10, window_seed=7, window_sigma=2.5)
    config = read_checkpoint_config(tmp_path)
    assert config["body"] == {"kind": "window", "window_bits": 10, "seed": 7, "sigma": 2.5}
    settings = encode_settings_from_config(config)
    assert (settings["body"], settings["window_bits"], settings["window_seed"],
            settings["window_sigma"]) == (WINDOW, 10, 7, 2.5)
    # a config written before the field existed (and before the per-rung
    # recipe table that now carries it too) means the TCQ body
    legacy = {k: v for k, v in config.items() if k not in ("body", "wire")}
    s = encode_settings_from_config(legacy)
    assert (s["body"], s["window_bits"], s["window_seed"], s["window_sigma"]) == (BodyKind.TCQ, 0, 0, None)
    with pytest.raises(GrammarError, match="body kind"):
        encode_settings_from_config({**config, "body": {"kind": "hash"}})
    with pytest.raises(GrammarError, match="completion"):
        encode_linear(w, grid=K2, q256=6 * 128, body=WINDOW, window_bits=10, completion=1)
    # the recipe writes the window body below the E2M1x2 cap and the coset
    # trellis at it, and the config says which -- per rung, in its table
    export_checkpoint({"w": w}, {"w": 7 * 128}, tmp_path / "tcq", grid=K2)
    assert read_checkpoint_config(tmp_path / "tcq")["body"]["kind"] == "tcq"
    export_checkpoint({"w": w}, {"w": 6 * 128}, tmp_path / "sub", grid=K2)
    sub = read_checkpoint_config(tmp_path / "sub")
    assert sub["body"]["kind"] == "window" and sub["body"]["window_bits"] == 12


# ----------------------------------------------------------------- quality


def test_the_window_body_beats_the_trellis_below_the_cap():
    """The measurement the wire exists for, at test scale: E2M1x2 at rate 6
    (3.0 body bits per weight), a 2^10 table against the span-1 coset
    trellis with the same plane and refits.  Measured 1.19x at L=10 on a
    256x1024 Gaussian; the bar here is loose because the matrix is small."""
    w = _weights(rows=128, cols=512, seed=1)
    rates = (6,) * 512
    forests = {6: build_forest(6, grid=K2)}
    tcq = encode_unit(w, forests, rates, CODE, scale_plane=ScalePlaneKind.LUT,
                      scale_refit=2, completion=0, trellis_weighting="scale")
    win = encode_unit(w, K2, rates, CODE, scale_plane=ScalePlaneKind.LUT, scale_refit=2,
                      body=WINDOW, window_bits=10, trellis_weighting="scale")
    err = lambda unit, f: float(((reconstruct_unit(unit, f, CODE if f is forests else None) - w) ** 2).sum())
    assert err(win, K2) < 0.92 * err(tcq, forests)


def test_the_channel_sigma_is_a_gauge_up_to_powers_of_two():
    """Halving the table sigma changes nothing the encoder can see.

    Both legs of the CHANNEL start scale with ``1/sigma`` -- a row inside the
    reach starts at ``rms/sigma``, a row past it at ``reach*rms/amax``, and the
    reach is itself proportional to sigma -- and ``channel_global`` returns a
    power of two.  So under ``sigma -> sigma/2`` every stored fp16 row word is
    *bit-identical*, only the global's exponent moves, and every table value
    halves exactly.  The encode is gauge-equivalent, not approximately so.

    This is why #89's two dyadic arms agree to twelve decimals in ``wt``, and
    why its non-dyadic arms cannot be compared to them as if sigma were a
    continuous knob: off the dyadic lattice, three quarters of the rows land on
    a different fp16 word and the E4M3 snap in the table moves too.

    The gauge only runs **downward** without further argument.  Upward it holds
    until the table clamps on the grid's peak, which is exactly why #89 flags
    ``m=2`` as not a clean gauge arm.
    """
    torch.manual_seed(0)
    w = torch.randn(97, 512)
    w[3] *= 40.0                                    # a row that needs the reach
    base = default_channel_sigma(E4M3_GRID)
    gv = grid_vector_table(E4M3_GRID).squeeze(-1).float()

    def leg(sigma):
        codes = window_table(E4M3_GRID, 10, sigma=sigma, seed=0, half=16)
        vals = gv[codes.long()]
        reach = float(vals.abs().max())
        stored, effective, glob = initial_channel_scale(w, sigma, reach=reach)
        return vals, reach, stored, effective, glob

    ref = leg(base)
    for k in (0.5, 0.25):
        arm = leg(base * k)
        assert torch.equal(ref[2], arm[2]), f"the fp16 row words moved at k={k}"
        assert arm[4] == ref[4] / k                 # only the exponent moved
        torch.testing.assert_close(arm[3], ref[3] / k, rtol=0, atol=0)
        torch.testing.assert_close(arm[0], ref[0] * k, rtol=0, atol=0)
        assert arm[1] == ref[1] * k

    # The gauge runs out where the table does.  Scaled far enough down, the
    # innermost quantiles reach the grid's smallest magnitude and snap onto it
    # instead of halving through it, so a few entries stop scaling -- 2 of 1024
    # at k=1/8 here, both within eight steps of the floor, and 1.4e-11 of the
    # table's energy.  This is the whole of the "about 2 of 16384" caveat.
    deep = leg(base * 0.125)
    off_by = (deep[0] - ref[0] * 0.125).abs()
    stuck = off_by > 0
    assert 0 < int(stuck.sum()) <= 8
    floor = min(abs(float(v)) for v in E4M3_GRID.values if v != 0)
    assert float(deep[0].abs()[stuck].max()) <= 8 * floor
    assert float((off_by ** 2).sum() / ((ref[0] * 0.125) ** 2).sum()) < 1e-9

    # Off the lattice both quantities move, and neither moves by much: the
    # words shift by an ulp and the table's snap by well under a percent.
    off = leg(base * 0.75)
    moved = int((off[2].float() * off[4] * 0.75 != ref[2].float() * ref[4]).sum())
    assert moved > w.shape[0] // 2, "expected most rows to land on another word"
    rel = ((off[0] / 0.75 - ref[0]) ** 2).sum() / (ref[0] ** 2).sum()
    assert float(rel) < 1e-2, "the snap should move by well under a percent"


def test_the_reach_report_counts_table_entries_not_grid_vectors():
    """#89's ``size`` and ``saturated_fraction`` are per *entry*.

    ``_window_table_cpu`` returns the code array -- one code per table slot,
    shape ``[size]`` -- and it is ``grid_vector_table(grid)[codes]`` that
    carries the arity, shape ``[size, arity]``.  ``saturated`` is already
    counted over that array's per-entry ``amax``, so dividing the denominator
    by the arity halved ``size`` and *doubled* the fraction on every arity>1
    grid, where it could then exceed 1.0 and read as "more entries saturated
    than exist".

    Live path, not a corner: ``E2M1X2_SUBCAP_RECIPE`` is a WINDOW body on the
    arity-2 grid, and ``wire_recipe`` returns it for every rung below the
    E2M1x2 cap.  Both arities must report the same ``2^L``.
    """
    from tessera.alphabet import E2M1_GRID, tuple_grid
    from tessera.encode import window_table_reach

    pair = tuple_grid(E2M1_GRID, 2)
    assert pair.arity == 2
    for grid in (E2M1_GRID, pair):
        assert window_table_reach(grid, 12, sigma=1.0).size == 4096

    # A spread wide enough to clamp: the fraction is a fraction of the table,
    # so it stays in [0, 1] and its numerator is the reported count.
    wide = window_table_reach(pair, 12, sigma=8.0)
    assert 0.0 < wide.saturated_fraction <= 1.0
    assert wide.saturated == round(wide.saturated_fraction * wide.size)
    assert window_table_reach(pair, 12, sigma=1.0).saturated_fraction == 0.0


def test_window_table_cpu_returns_isolated_copy():
    """Mutating a CPU table from ``window_table(..., device='cpu')`` must not poison the cache."""
    from tessera.alphabet import E2M1_GRID

    reach_before = window_table_reach(E2M1_GRID, 6, sigma=1.0, seed=0, half=16)
    wt = window_table(E2M1_GRID, 6, sigma=1.0, seed=0, half=16, device="cpu")
    expected = wt.clone()
    wt.zero_()
    assert torch.equal(
        window_table(E2M1_GRID, 6, sigma=1.0, seed=0, half=16, device="cpu"),
        expected,
    )
    assert window_table_reach(E2M1_GRID, 6, sigma=1.0, seed=0, half=16) == reach_before


def test_window_points_and_table_cpu_ignore_default_dtype_and_device():
    """Cached CPU window points/tables must not depend on process default dtype or device."""
    from tessera.alphabet import E2M1_GRID, GAUSSIAN_SOURCE
    from tessera.encode import _window_points_cpu, _window_table_cpu

    size = 1 << 6
    q = torch.tensor(GAUSSIAN_SOURCE(size, 1.0), device="cpu", dtype=torch.float32)
    gen = torch.Generator().manual_seed(102)
    ref_pts = q[torch.randperm(size, generator=gen, device="cpu")].unsqueeze(1)
    ref_tbl = torch.cdist(
        ref_pts, torch.tensor(E2M1_GRID.values, device="cpu", dtype=torch.float32).unsqueeze(1)
    ).argmin(dim=1).to(torch.uint8)

    old_default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float16)
        with torch.device("meta"):
            pts = _window_points_cpu(E2M1_GRID, 6, 1.0, 102, 16)
            tbl = _window_table_cpu(E2M1_GRID, 6, 1.0, 102, 16)
        assert pts.device.type == "cpu" and pts.dtype == torch.float32
        assert tbl.device.type == "cpu"
        assert torch.equal(pts, ref_pts)
        assert torch.equal(tbl, ref_tbl)
    finally:
        torch.set_default_dtype(old_default)


def test_bf16_and_e2m1x2_warm_caches_avoid_payload_walks_snapshots_and_hashing(monkeypatch):
    """Warm BF16 and E2M1x2 calls must not walk payloads, snapshot grids, or rehash digests."""
    import hashlib
    from tessera import alphabet, scale_channel
    from tessera.alphabet import E2M1_GRID, PayloadGrid, tuple_grid
    from tessera.encode import grid_value_table

    pair = tuple_grid(E2M1_GRID, 2)
    w = torch.randn(16, 16, generator=torch.Generator().manual_seed(7)) * 0.02
    bf16_sigma = default_channel_sigma(BF16_GRID)
    pair_sigma = default_channel_sigma(pair)
    expected_bf16 = torch.tensor(BF16_GRID.values, dtype=torch.float32).reshape(BF16_GRID.size, 1)
    expected_pair = torch.tensor(pair.values, dtype=torch.float32).reshape(pair.size, pair.arity)

    for grid in (BF16_GRID, pair):
        _ = grid_vector_table(grid)
        _ = window_table(grid, 8, sigma=1.0, seed=0, half=16)
        _ = window_table_reach(grid, 8, sigma=1.0, seed=0, half=16)
    _ = grid_value_table(BF16_GRID)
    wt_bf16_warm = window_table(BF16_GRID, 8, sigma=1.0, seed=0, half=16)
    expected_realised = float(expected_bf16[wt_bf16_warm.long()].abs().max())
    u1 = encode_unit(
        w, BF16_GRID, [4] * 16, None,
        scale_plane=ScalePlaneKind.CHANNEL,
        body=BodyKind.WINDOW, window_bits=8, channel_sigma=1.0, scale_refit=0,
    )

    counts = {"hash": 0, "values_tensor": 0, "sigma": 0, "snapshot": 0, "sha256": 0}
    orig_hash = PayloadGrid.__hash__
    orig_tensor = torch.tensor
    orig_sigma = scale_channel._default_sigma
    orig_snapshot = getattr(alphabet, "_snapshot_fields", None)
    orig_sha256 = hashlib.sha256

    def counted_hash(self):
        counts["hash"] += 1
        return orig_hash(self)

    def counted_tensor(data, *args, **kwargs):
        if data is BF16_GRID.values or data is pair.values:
            counts["values_tensor"] += 1
        return orig_tensor(data, *args, **kwargs)

    def counted_sigma(*args, **kwargs):
        counts["sigma"] += 1
        return orig_sigma(*args, **kwargs)

    def counted_snapshot(*args, **kwargs):
        counts["snapshot"] += 1
        return orig_snapshot(*args, **kwargs)

    def counted_sha256(*args, **kwargs):
        counts["sha256"] += 1
        return orig_sha256(*args, **kwargs)

    monkeypatch.setattr(PayloadGrid, "__hash__", counted_hash)
    monkeypatch.setattr(torch, "tensor", counted_tensor)
    monkeypatch.setattr(scale_channel, "_default_sigma", counted_sigma)
    if orig_snapshot is not None:
        monkeypatch.setattr(alphabet, "_snapshot_fields", counted_snapshot)
    monkeypatch.setattr(hashlib, "sha256", counted_sha256)

    pair2 = tuple_grid(E2M1_GRID, 2)
    assert pair2 is not pair and pair2 == pair
    assert default_channel_sigma(BF16_GRID) == bf16_sigma
    assert default_channel_sigma(pair2) == pair_sigma
    gv_bf16 = grid_vector_table(BF16_GRID)
    g1_bf16 = grid_value_table(BF16_GRID)
    gv_pair = grid_vector_table(pair2)
    wt_bf16 = window_table(BF16_GRID, 8, sigma=1.0, seed=0, half=16)
    wr_bf16 = window_table_reach(BF16_GRID, 8, sigma=1.0, seed=0, half=16)
    _ = window_table(pair2, 8, sigma=1.0, seed=0, half=16)
    _ = window_table_reach(pair2, 8, sigma=1.0, seed=0, half=16)
    u2 = encode_unit(
        w, BF16_GRID, [4] * 16, None,
        scale_plane=ScalePlaneKind.CHANNEL,
        body=BodyKind.WINDOW, window_bits=8, channel_sigma=1.0, scale_refit=0,
    )

    assert counts == {"hash": 0, "values_tensor": 0, "sigma": 0, "snapshot": 0, "sha256": 0}, counts
    assert orig_snapshot is not None
    assert torch.equal(gv_bf16, expected_bf16)
    assert torch.equal(g1_bf16, expected_bf16.squeeze(1))
    assert torch.equal(gv_pair, expected_pair)
    assert torch.equal(wt_bf16, wt_bf16_warm)
    assert wr_bf16.realised == expected_realised
    assert wr_bf16 == u1.table_reach == u2.table_reach
    assert torch.equal(u1.codes, u2.codes)
    assert torch.equal(u1.scale_rows, u2.scale_rows)
    assert u1.scale_global == u2.scale_global


def test_grid_cache_safety_semantics_fake_tensor_and_live_channel_reach(monkeypatch):
    """Caches preserve PyTorch semantics, subclass safety, FakeTensorMode, and live reach."""
    from dataclasses import replace
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
    from torch._subclasses.functional_tensor import FunctionalTensorMode
    from torch.overrides import TorchFunctionMode
    import tessera.encode as enc
    from tessera._encode_tables import (
        _grid_peak,
        _grid_vector_table_cached,
        _grid_vector_table_cpu,
    )
    from tessera.alphabet import E2M1_GRID, PayloadGrid, SERIALISABLE_GRIDS, grid_cache_key
    from tessera.encode import (
        _window_points_cached,
        _window_points_cpu,
        _window_table_and_reach_cached,
        _window_table_cpu,
        grid_value_table,
    )

    for grid in SERIALISABLE_GRIDS.values():
        for dtype in (torch.float32, torch.float64):
            expected = torch.tensor(grid.values, dtype=dtype).reshape(grid.size, grid.arity)
            got = grid_vector_table(grid, dtype=dtype)
            assert torch.equal(got, expected)
            got.fill_(123.0)
            assert torch.equal(grid_vector_table(grid, dtype=dtype), expected)
        if grid.arity == 1:
            expected_1d = torch.tensor(grid.values, dtype=torch.float32)
            got_1d = grid_value_table(grid)
            assert torch.equal(got_1d, expected_1d)
            got_1d.fill_(123.0)
            assert torch.equal(grid_value_table(grid), expected_1d)

    # PyTorch dtype/device semantics: integer dtype=None, int64 > 2^53 precision, torch.device("meta").
    int_grid = PayloadGrid("int-grid", (0, 1, 2, 3))
    inferred = grid_vector_table(int_grid, dtype=None)
    assert inferred.dtype == torch.int64
    assert torch.equal(inferred, torch.tensor([[0], [1], [2], [3]], dtype=torch.int64))
    big_a = PayloadGrid("big-int", (1 << 53, 0, 1, 2))
    big_b = PayloadGrid("big-int", ((1 << 53) + 1, 0, 1, 2))
    assert not torch.equal(
        grid_vector_table(big_a, dtype=torch.int64),
        grid_vector_table(big_b, dtype=torch.int64),
    )
    with torch.device("meta"):
        meta_tbl = grid_vector_table(E2M1_GRID)
    assert meta_tbl.device.type == "meta"
    assert meta_tbl.shape == (E2M1_GRID.size, 1)

    neg_keys_grid = PayloadGrid("neg-keys", (0.0, 1.0, 2.0, 3.0), keys=((-1,), (0,), (1,), (2,)))
    surrogate_grid = PayloadGrid(chr(0xD800), (0.0, 1.0, 2.0, 3.0))
    huge_int_grid = PayloadGrid("huge-int", (0.0, 1.0, 2.0, 10**400))
    assert grid_cache_key(huge_int_grid) is None
    huge_meta = grid_vector_table(huge_int_grid, device="meta")
    assert huge_meta.device.type == "meta" and huge_meta.shape == (4, 1)
    for uncacheable in (neg_keys_grid, surrogate_grid):
        assert grid_cache_key(uncacheable) is None
        assert torch.equal(
            grid_vector_table(uncacheable),
            torch.tensor([[0.0], [1.0], [2.0], [3.0]], dtype=torch.float32),
        )
        assert default_channel_sigma(uncacheable) > 0.0
        assert window_table(uncacheable, 4, sigma=1.0, seed=0, half=16).shape == (16,)
        assert window_table_reach(uncacheable, 4, sigma=1.0, seed=0, half=16).size == 16

    # Mutating a returned GridCacheKey's grid shell or tuple_grid(E2M1_GRID, 2) must not
    # poison the registered snapshot or SERIALISABLE_GRIDS.
    from tessera.alphabet import grid_digest, tuple_grid

    e2m1_expected = torch.tensor(E2M1_GRID.values, dtype=torch.float32).reshape(E2M1_GRID.size, 1)
    reg_key = grid_cache_key(E2M1_GRID)
    assert reg_key is not None
    object.__setattr__(reg_key.grid, "values", (0.0,) * E2M1_GRID.size)
    _grid_vector_table_cached.cache_clear()
    assert torch.equal(grid_vector_table(E2M1_GRID), e2m1_expected)

    pair_copy = tuple_grid(E2M1_GRID, 2)
    pair_digest = grid_digest(pair_copy)
    pair_orig_values = pair_copy.values
    object.__setattr__(pair_copy, "values", (0.0,) * len(pair_orig_values))
    assert SERIALISABLE_GRIDS[pair_digest].values == pair_orig_values
    assert grid_digest(SERIALISABLE_GRIDS[pair_digest]) == pair_digest
    assert tuple_grid(E2M1_GRID, 2).values == pair_orig_values

    # Mutating a returned WindowTableReach must not poison the cached reach used by CHANNEL.
    r_mut = window_table_reach(E2M1_GRID, 6, sigma=1.0, seed=0, half=16)
    r_orig = r_mut.realised
    object.__setattr__(r_mut, "realised", 0.0)
    assert window_table_reach(E2M1_GRID, 6, sigma=1.0, seed=0, half=16).realised == r_orig

    # grid_value_table must return a standalone 1-D tensor (not a view) supporting detach_().
    val_tbl = grid_value_table(E2M1_GRID)
    assert val_tbl._base is None
    val_tbl.detach_()

    # Two-argument _nearest_scalar_code must agree with points.device (including CUDA scopes).
    cpu_code = enc._nearest_scalar_code(torch.tensor([0.5]), BF16_GRID)
    assert cpu_code.device.type == "cpu"
    if torch.cuda.is_available():
        with torch.device("cuda"):
            cuda_code = enc._nearest_scalar_code(torch.tensor([0.5]), BF16_GRID)
        assert cuda_code.device.type == "cuda"
        assert int(cuda_code.cpu()) == int(cpu_code)

    # Non-builtin float subclass with lying __float__ must bypass cache and match PyTorch's C double.
    class LyingFloat(float):
        def __float__(self):
            return 0.75

    sub_vals = tuple(LyingFloat(v) if v == 0.5 else v for v in E2M1_GRID.values)
    sub_grid = replace(E2M1_GRID, values=sub_vals)
    assert grid_cache_key(sub_grid) is None
    assert torch.equal(grid_vector_table(sub_grid), e2m1_expected)
    assert torch.equal(grid_vector_table(E2M1_GRID), e2m1_expected)

    # TorchFunctionMode must not poison process-wide tensor, reach, or sigma caches on a cold miss.
    class ScaleTensorMode(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            return out * 2.0 if func is torch.tensor else out

    from tessera.scale_channel import _default_sigma_cached

    baseline_sigma = default_channel_sigma(E2M1_GRID)
    baseline_wt = window_table(E2M1_GRID, 6, sigma=1.0, seed=0, half=16)
    baseline_reach = window_table_reach(E2M1_GRID, 6, sigma=1.0, seed=0, half=16)
    _grid_vector_table_cached.cache_clear()
    _default_sigma_cached.cache_clear()
    _window_points_cached.cache_clear()
    _window_table_and_reach_cached.cache_clear()
    with ScaleTensorMode():
        scaled = grid_vector_table(E2M1_GRID)
        assert torch.equal(scaled, e2m1_expected * 2.0)
        _ = default_channel_sigma(E2M1_GRID)
        _ = window_table(E2M1_GRID, 6, sigma=1.0, seed=0, half=16)
        _ = window_table_reach(E2M1_GRID, 6, sigma=1.0, seed=0, half=16)
    assert torch.equal(grid_vector_table(E2M1_GRID), e2m1_expected)
    assert default_channel_sigma(E2M1_GRID) == baseline_sigma
    assert torch.equal(window_table(E2M1_GRID, 6, sigma=1.0, seed=0, half=16), baseline_wt)
    assert window_table_reach(E2M1_GRID, 6, sigma=1.0, seed=0, half=16) == baseline_reach

    # PreDispatch modes (separate stack from regular dispatch) must also bypass all caches.
    _grid_vector_table_cached.cache_clear()
    _default_sigma_cached.cache_clear()
    _window_points_cached.cache_clear()
    _window_table_and_reach_cached.cache_clear()
    with FunctionalTensorMode(pre_dispatch=True):
        _ = grid_vector_table(E2M1_GRID)
        _ = default_channel_sigma(E2M1_GRID)
        _ = window_table(E2M1_GRID, 6, sigma=1.0, seed=0, half=16)
    assert _grid_vector_table_cached.cache_info().currsize == 0
    assert _default_sigma_cached.cache_info().currsize == 0
    assert _window_points_cached.cache_info().currsize == 0
    assert _window_table_and_reach_cached.cache_info().currsize == 0

    # FakeTensorMode must not pollute cache, fail on warm hit, or run reach under window_table.
    _grid_vector_table_cached.cache_clear()
    _window_points_cached.cache_clear()
    _window_table_and_reach_cached.cache_clear()
    with FakeTensorMode():
        fake_cold = grid_vector_table(E2M1_GRID)
        fake_wt = window_table(E2M1_GRID, 6, sigma=1.0, seed=0, half=16)
        assert isinstance(fake_cold, FakeTensor) and fake_cold.shape == (E2M1_GRID.size, 1)
        assert isinstance(fake_wt, FakeTensor) and fake_wt.shape == (64,)
    assert torch.equal(grid_vector_table(E2M1_GRID), e2m1_expected)
    assert torch.equal(window_table(E2M1_GRID, 6, sigma=1.0, seed=0, half=16), baseline_wt)
    with FakeTensorMode():
        fake_warm = grid_vector_table(E2M1_GRID)
        fake_wt_warm = window_table(E2M1_GRID, 6, sigma=1.0, seed=0, half=16)
        assert isinstance(fake_warm, FakeTensor) and fake_warm.shape == (E2M1_GRID.size, 1)
        assert isinstance(fake_wt_warm, FakeTensor) and fake_wt_warm.shape == (64,)

    # CHANNEL scaling and unit.table_reach must bind to the live window_table return value.
    w = torch.randn(16, 16, generator=torch.Generator().manual_seed(11)) * 0.02
    with monkeypatch.context() as mp:
        mp.setattr(enc, "window_table", lambda grid, wb, **kw: torch.zeros(1 << wb, dtype=torch.uint8))
        with pytest.raises(GrammarError):
            encode_unit(
                w, E2M1_GRID, [3] * 16, None,
                scale_plane=ScalePlaneKind.CHANNEL,
                body=BodyKind.WINDOW, window_bits=6, channel_sigma=1.0, scale_refit=0,
            )
    code_peak = E2M1_GRID.values.index(max(E2M1_GRID.values))
    with monkeypatch.context() as mp:
        mp.setattr(
            enc, "window_table",
            lambda grid, wb, **kw: torch.full((1 << wb,), code_peak, dtype=torch.uint8),
        )
        u_live = encode_unit(
            w, E2M1_GRID, [3] * 16, None,
            scale_plane=ScalePlaneKind.CHANNEL,
            body=BodyKind.WINDOW, window_bits=6, channel_sigma=1.0, scale_refit=0,
        )
    assert u_live.table_reach.realised == 6.0
    assert u_live.table_reach.saturated == u_live.table_reach.size == 64

    # Cold population inside torch.inference_mode must keep the cached tensors themselves non-inference.
    _window_points_cached.cache_clear()
    _window_table_and_reach_cached.cache_clear()
    values = list(E2M1_GRID.values)
    custom = replace(E2M1_GRID, name="custom-cache-test", values=values)
    with torch.inference_mode():
        _ = _window_points_cpu(custom, 6, 1.0, 3, 16)
        _ = grid_vector_table(custom)
        _ = default_channel_sigma(custom)
        wt_in = window_table(custom, 6, sigma=1.0, seed=3, half=16)
        wr_in = window_table_reach(custom, 6, sigma=1.0, seed=3, half=16)

    assert not _grid_vector_table_cpu(custom, torch.float32).is_inference()
    assert not _window_points_cpu(custom, 6, 1.0, 3, 16).is_inference()
    assert not _window_table_cpu(custom, 6, 1.0, 3, 16).is_inference()
    assert torch.equal(window_table(custom, 6, sigma=1.0, seed=3, half=16), wt_in)
    assert window_table_reach(custom, 6, sigma=1.0, seed=3, half=16) == wr_in

    # grid_cache_key snapshots mutable payloads before digesting, preventing cross-mutation poisoning.
    alias_values = list(E2M1_GRID.values)
    alias_grid = replace(E2M1_GRID, values=alias_values)
    snap_key = grid_cache_key(alias_grid)
    assert snap_key is not None
    alias_values[alias_values.index(max(alias_values))] = 99.0
    assert max(abs(v) for v in snap_key.grid.values) == max(abs(v) for v in E2M1_GRID.values)
    assert _grid_peak(E2M1_GRID) == max(abs(v) for v in E2M1_GRID.values)

    # Content-addressed invalidation at the exact same window_bits/sigma/seed/half key.
    peak_before = _grid_peak(custom)
    sigma_before = default_channel_sigma(custom)
    wr_before = window_table_reach(custom, 6, sigma=8.0, seed=3, half=16)
    peak_idx = values.index(max(values))
    values[peak_idx] = 24.0
    assert _grid_peak(custom) == 24.0 and peak_before != 24.0
    assert float(grid_vector_table(custom).max()) == 24.0
    assert default_channel_sigma(custom) != sigma_before
    wr_after = window_table_reach(custom, 6, sigma=8.0, seed=3, half=16)
    wt_after = window_table(custom, 6, sigma=8.0, seed=3, half=16)
    assert wr_after.realised == 24.0 and wr_before.realised == 6.0
    assert int((wt_after == peak_idx).sum()) > 0
