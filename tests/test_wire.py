"""The seam tests: bits to bytes to bits, and bytes to weights.

These are the only tests in the suite that exercise a *serialised* artifact.
Everything else round-trips tensors, which cannot see bit order, per-superblock
counts, sub-byte padding, or whether the artifact is self-describing at all.
"""

import os
import struct
import warnings
from unittest import mock

import numpy as np
import pytest
import torch

from tessera.alphabet import SERIALISABLE_GRIDS, build_forest
from tessera.container import parse
from tessera.decode import materialize_nvfp4, reconstruct_unit
from tessera.encode import _pack_scales, encode_unit
from tessera.errors import GrammarError
from tessera.grammar import (
    alphabet_size,
    bresenham_rate_schedule,
    completion_capacity,
    root_from_q256,
)
from tessera.trellis import (
    _ODS_GENERATORS,
    SUBSET_COUNT,
    ConvCode,
    replayable_codes,
)
from tessera.grammar import release_quota, superblock_widths
from tessera.unit_artifact import (
    build_unit_artifact,
    encoder_profile_id,
    parse_unit_artifact,
    read_unit_artifact,
)
from tessera.wire import (
    field_widths,
    nvfp4_scale_bytes,
    pack_body,
    pack_fp16,
    pack_uniform,
    scales_from_planes,
    unpack_body,
    unpack_fp16,
    unpack_uniform,
)

CODE = ConvCode(memory=6)
FORESTS = {rate: build_forest(rate) for rate in (1, 2, 3)}


def _unit(rows=64, cols=512, q256=640, released=0, seed=0, diagonals=True):
    torch.manual_seed(seed)
    weights = torch.randn(rows, cols) * 0.02
    rates = bresenham_rate_schedule(root_from_q256(q256), cols)
    # These tests re-derive the amax plane from the weights with
    # ``_pack_scales`` and hold the unit to it, so they run the encoder without
    # its scale refit; ``test_scale_refit.py`` covers the refit plane.
    unit = encode_unit(
        weights, FORESTS, rates, CODE,
        with_diagonals=diagonals, released_positions=released, scale_refit=0,
    )
    return weights, unit


# ---------------------------------------------------------------- bit packing


@pytest.mark.parametrize("width", [1, 2, 3, 4, 8, 16])
def test_uniform_pack_round_trips(width):
    values = torch.randint(0, 1 << width, (257,))
    blob = pack_uniform(values, width)
    assert len(blob) == (257 * width + 7) // 8
    assert torch.equal(unpack_uniform(blob, 257, width), values)


def test_pack_is_msb_first():
    """MSB-first is not a preference: verify_plane_region's pad-bit check
    assumes the slack lands in the *low* bits of the final content byte."""
    assert pack_uniform(torch.tensor([1]), 4) == b"\x10"
    assert pack_uniform(torch.tensor([0b101]), 3) == b"\xa0"


def test_uniform_pack_refuses_overwide_values():
    with pytest.raises(GrammarError, match="out of range"):
        pack_uniform(torch.tensor([16]), 4)


def test_body_pack_round_trips_mixed_rates():
    rates = bresenham_rate_schedule(root_from_q256(640), 512)
    body = torch.stack([
        torch.randint(0, 1 << r, (64,)) for r in rates
    ], dim=1)
    blob = pack_body(body, rates)
    assert len(blob) == (sum(rates) * 64 + 7) // 8
    assert torch.equal(unpack_body(blob, rates, 64), body)


def test_body_pack_handles_zero_width_columns():
    """At R=3, c = 3-R = 0, so a full COMPLETION plane is entirely zero-width.
    That is the commonest case in the format, not an edge case."""
    rates = (0,) * 16
    body = torch.zeros(8, 16, dtype=torch.long)
    assert pack_body(body, rates) == b""
    assert torch.equal(unpack_body(b"", rates, 8), body)


# ------------------------------------------------------------------ §6b codec


def test_scales_from_planes_is_bit_exact():
    """S6b's round trip is what the doc says T-nvfp4-class is conjectural
    without.  Not 'close': equal."""
    weights, unit = _unit(diagonals=False)
    _, _, effective = _pack_scales(weights.float(), 32, 16)
    assert torch.equal(
        scales_from_planes(unit.scale_base, unit.scale_refine), effective
    )


def test_scales_from_planes_checks_plane_agreement():
    _, unit = _unit()
    with pytest.raises(GrammarError, match="do not match"):
        scales_from_planes(unit.scale_base, unit.scale_refine[:-3])


def test_nvfp4_scale_plane_is_an_exact_relabelling():
    """The E4M3 block scale times the po2 global scale reproduces the S6b
    number exactly -- so the Tessera decode and the compressed-tensors artifact
    hold the identical value, which is principle 8's rendering identity."""
    _, unit = _unit()
    effective = scales_from_planes(unit.scale_base, unit.scale_refine)
    packed, global_scale = nvfp4_scale_bytes(unit.scale_base, unit.scale_refine)
    as_float = packed.view(torch.float8_e4m3fn).to(torch.float32) * global_scale
    assert torch.equal(as_float, effective.float())


def test_global_scale_is_a_power_of_two():
    """A non-po2 global scale (the usual amax/448) would reintroduce rounding
    and break the exactness above."""
    _, unit = _unit()
    _, global_scale = nvfp4_scale_bytes(unit.scale_base, unit.scale_refine)
    mantissa, _ = torch.frexp(torch.tensor(global_scale))
    assert float(mantissa) == 0.5


def test_materialized_nibbles_are_all_legal():
    _, unit = _unit()
    packed, scales, _ = materialize_nvfp4(unit.codes, unit.scale_base, unit.scale_refine)
    assert packed.dtype is torch.uint8 and scales.dtype is torch.uint8
    assert packed.shape == (64, 256) and scales.shape == (64, 32)


def test_an_all_zero_group_takes_the_quietest_nonzero_groups_base():
    """tessera#2841: an all-zero group's amax was clamped to ``1e-30``, about
    97 binades under its neighbours, and no E4M3 plane holds that span.  It
    takes the quietest nonzero group's amax; a nonzero group keeps its byte."""
    torch.manual_seed(0)
    weights = torch.randn(4, 128) * 0.02
    before = _pack_scales(weights, 32, 16)
    weights[1, 32:64] = 0.0             # group 5
    weights[2, 96:112] = 0.0            # the first half of group 11
    base, refine, _ = _pack_scales(weights, 32, 16)
    amax = weights.reshape(-1, 32).abs().amax(dim=1)
    quietest = int(amax.masked_fill(amax == 0, float("inf")).argmin())
    assert int(base[5]) == int(base[quietest])
    assert refine.reshape(-1, 2)[5].tolist() == [0, 0] and int(refine.reshape(-1, 2)[11, 0]) == 0
    live = (torch.arange(16) != 5) & (torch.arange(16) != 11)
    assert torch.equal(base[live], before[0][live])
    nvfp4_scale_bytes(base, refine)
    # A unit with no nonzero group has no neighbour to borrow from.
    zero_base, _, _ = _pack_scales(torch.zeros(2, 64), 32, 16)
    assert set(zero_base.tolist()) == {int(torch.log2(torch.tensor(1e-30 / 6.0)).floor()) + 127}
    # A unit with no rows has no group at all.
    assert [plane.numel() for plane in _pack_scales(torch.zeros(0, 64), 32, 16)] == [0, 0, 0]


@pytest.mark.parametrize("refit", [0, 4])
def test_all_zero_groups_encode_materialize_and_decode_to_zero(refit):
    """Columns 32..63 are zero in every row, so the all-zero code path costs
    nothing in those columns and the trellis takes it.  A zero group inside
    live columns shares its columns' paths and is not held to exact zero."""
    torch.manual_seed(0)
    weights = torch.randn(16, 128) * 0.02
    weights[:, 32:64] = 0.0
    weights[5, 96:128] = 0.0
    rates = bresenham_rate_schedule(root_from_q256(640), 128)
    unit = encode_unit(weights, FORESTS, rates, CODE, scale_refit=refit)
    packed, scales, _ = materialize_nvfp4(unit.codes, unit.scale_base, unit.scale_refine)
    assert packed.shape == (16, 64) and scales.shape == (16, 8)
    back = reconstruct_unit(unit, FORESTS, CODE)
    assert bool(back.isfinite().all()) and not bool(back[:, 32:64].any())
    _, _, blob = build_unit_artifact(unit, "zero-groups", FORESTS, 640, CODE)
    assert torch.equal(read_unit_artifact(blob), back)


# -------------------------------------------------------------- the full seam


@pytest.mark.parametrize(
    "q256,released", [(256, 0), (640, 0), (640, 3000), (768, 5000), (768, 0)]
)
def test_wire_round_trip_is_exact(q256, released):
    """Encode -> pack -> serialise -> parse -> unpack -> decode, and the
    weights that come back off the bytes equal the ones the tensor-level
    inverse produces.  This is the test that makes 1a/1b and the encoder one
    artifact instead of two."""
    _, unit = _unit(q256=q256, released=released)
    reference = reconstruct_unit(unit, FORESTS, CODE)
    _, _, blob = build_unit_artifact(unit, "unit0", FORESTS, q256, CODE)
    assert torch.equal(read_unit_artifact(blob), reference)


@pytest.mark.parametrize("cols", [32, 64, 96, 128, 256])
def test_a_rotated_unit_round_trips_at_every_column_width(cols):
    """tessera#210: the wire carries no rotation-block field, so the reader
    must re-derive the block from the same canonical rule the encoder used
    (largest power of two dividing the width, capped at 128) instead of
    assuming 128.  Below 128 columns the assumption was a reshape error; at a
    non-power-of-two multiple it substituted a rotation the encoder never
    applied."""
    from tessera.manifest import RotationState

    torch.manual_seed(3)
    weights = torch.randn(8, cols) * 0.02
    unit = encode_unit(
        weights, {3: FORESTS[3]}, (3,) * cols, CODE,
        rotation=RotationState.R_IN_ONLY, scale_refit=0,
    )
    reference = reconstruct_unit(unit, FORESTS[3], CODE)
    _, _, blob = build_unit_artifact(unit, "unit0", {3: FORESTS[3]}, 768, CODE)
    assert torch.equal(read_unit_artifact(blob), reference)


def test_a_rotated_window_body_round_trips_below_the_hadamard_cap():
    """The window parser rebuilt rotation_block=128 unconditionally too; the
    rule is one rule for both body encodings (tessera#210)."""
    from tessera.alphabet import E2M1_GRID
    from tessera.manifest import BodyKind, RotationState

    torch.manual_seed(4)
    weights = torch.randn(8, 64) * 0.02
    unit = encode_unit(
        weights, E2M1_GRID, (3,) * 64, CODE, body=BodyKind.WINDOW,
        window_bits=6, rotation=RotationState.R_IN_ONLY, scale_refit=1,
    )
    assert unit.rotation_block == 64
    reference = reconstruct_unit(unit, E2M1_GRID, None)
    _, _, blob = build_unit_artifact(unit, "unit0", E2M1_GRID, 768, CODE)
    assert torch.equal(read_unit_artifact(blob), reference)


def test_the_writer_refuses_a_rotation_block_the_wire_cannot_carry():
    """The block is derived, never stored: a unit rotated at any other block
    would read back under a substituted rotation and decode to plausible
    wrong weights, so the writer refuses it by name (tessera#210)."""
    import dataclasses

    from tessera.manifest import RotationState

    torch.manual_seed(5)
    weights = torch.randn(8, 64) * 0.02
    unit = encode_unit(
        weights, {3: FORESTS[3]}, (3,) * 64, CODE,
        rotation=RotationState.R_IN_ONLY, scale_refit=0,
    )
    bad = dataclasses.replace(unit, rotation_block=32)
    with pytest.raises(GrammarError, match="rotation_block"):
        build_unit_artifact(bad, "unit0", {3: FORESTS[3]}, 768, CODE)


def test_reader_takes_bytes_and_nothing_else():
    """No forests, no scale tensor, no ConvCode passed alongside.  If the
    reader needed the encoder's context the format would not be a format."""
    _, unit = _unit(q256=640, released=1000)
    _, _, blob = build_unit_artifact(unit, "unit0", FORESTS, 640, CODE)
    assert read_unit_artifact(blob).shape == (64, 512)


def test_artifact_parses_as_a_declared_terminal():
    _, unit = _unit()
    manifest, region, blob = build_unit_artifact(unit, "unit0", FORESTS, 640, CODE)
    art = parse(blob)
    assert art.terminal.slot_id == "t-nvfp4"
    assert art.terminal.exact_bytes == len(region)


def test_release_placement_is_recovered_not_stored():
    """The RELEASE plane stores 4 bits of *code* per position and no index --
    that is where its rate advantage comes from.  The reader has to rebuild
    S9's order from the pre-release decode, so a wrong order would corrupt
    exactly the released positions and nothing else."""
    _, unit = _unit(q256=640, released=2000)
    _, _, blob = build_unit_artifact(unit, "unit0", FORESTS, 640, CODE)
    recovered = read_unit_artifact(blob)
    assert torch.equal(recovered, reconstruct_unit(unit, FORESTS, CODE))


def test_release_reaches_a_trailing_partial_superblock():
    """A 640-column unit has three superblocks -- 256, 256, 128 -- and the
    layout gives the last one a granule.  The release quota used to run over
    ``cols // superblock`` blocks, a floor, so positions 512..639 were
    unreachable: the unit paid for a granule release could never populate.
    Encoder and decoder floored alike, so the round trip never noticed; the
    only way to see it is to look at *which* superblocks were placed in.
    """
    cols, superblock = 640, 256
    _, unit = _unit(cols=cols, q256=640, released=8)
    blocks = sorted(set(((unit.release_index % cols) // superblock).tolist()))
    assert blocks == [0, 1, 2]
    _, _, blob = build_unit_artifact(unit, "unit0", FORESTS, 640, CODE)
    assert torch.equal(read_unit_artifact(blob), reconstruct_unit(unit, FORESTS, CODE))


@pytest.mark.parametrize("cols", [320, 384, 512, 640, 768])
@pytest.mark.parametrize("released", [0, 1, 64, 3000])
def test_release_placement_survives_the_bytes_at_every_width(cols, released):
    """The writer's quota and the reader's respread are the same function.

    The reader regenerates a whole unit's placement from the *total* alone
    (``unit_codec._release_placement``), so the two sides agree only if they
    apportion that total the same way.  Element for element, not as a set and
    not merely as a decode: a placement that recovered the same positions in a
    different order would still be a drift, because the RELEASE plane's codes
    are stored in placement order and nothing else names them.
    """
    rows = 64
    _, unit = _unit(rows=rows, cols=cols, q256=640, released=released)
    assert unit.released_positions == released
    assert unit.release_index.numel() == released
    _, _, blob = build_unit_artifact(unit, "unit0", FORESTS, 640, CODE)
    recovered = parse_unit_artifact(blob).unit
    assert torch.equal(recovered.release_index, unit.release_index)
    assert torch.equal(recovered.release_code, unit.release_code)
    assert torch.equal(read_unit_artifact(blob), reconstruct_unit(unit, FORESTS, CODE))
    # ...and the placement is the quota's, superblock for superblock.
    superblock = 256
    counts = release_quota(released, cols, superblock)
    placed = ((unit.release_index % cols) // superblock).tolist()
    assert tuple(placed.count(b) for b in range(len(counts))) == counts


@pytest.mark.parametrize("cols", [320, 640])
def test_release_fills_the_unit_where_an_equal_count_quota_refused(cols):
    """Issue #27, fail-before.  An equal *count* per superblock asks a narrow
    trailing block for the same number of releases as a full one -- up to
    ``superblock_columns`` times the density -- and so overruns it long before
    the unit is full: on 8x640 the equal-count quota refused at a total of
    4000 of 5120 positions, and on 64x320 at 12000 of 20480.  The
    width-proportional quota holds the *density* equal instead, so every total
    the unit has positions for is placeable, up to and including all of them.
    """
    rows = 8
    positions = rows * cols
    for released in (positions // 2, positions - 1, positions):
        _, unit = _unit(rows=rows, cols=cols, q256=640, released=released)
        assert unit.release_index.numel() == released
        assert len(set(unit.release_index.tolist())) == released
        _, _, blob = build_unit_artifact(unit, "unit0", FORESTS, 640, CODE)
        assert torch.equal(
            parse_unit_artifact(blob).unit.release_index, unit.release_index
        )


def test_release_refuses_more_positions_than_the_unit_has():
    """What the overrun guard is *for*, once the quota is width-proportional.

    At a legal total the guard cannot fire -- a superblock's share of
    ``total <= rows * cols`` is at most its ``rows * width`` positions, which
    ``tests/test_grammar.py`` proves directly over every width.  What is left
    for it to catch is an *illegal* total: asking for more releases than the
    unit has positions, which it refuses at the first superblock whose share
    overruns, before the layout's own range check ever sees the count.
    """
    with pytest.raises(GrammarError, match="superblock 0 releases 2049 of 2048"):
        _unit(rows=8, cols=640, q256=640, released=8 * 640 + 1)


def test_release_density_is_equal_across_a_partial_superblock():
    """The principle ``layout._superblock_counts`` already applies to BODY and
    COMPLETION -- "a granule's count has to be the bits that granule's columns
    actually carry" -- read for RELEASE, whose per-position quantity is
    positions.  A 640-column unit's last superblock is half-width and takes
    half the releases, not the same number.
    """
    rows, cols, superblock = 8, 640, 256
    _, unit = _unit(rows=rows, cols=cols, q256=640, released=4000)
    widths = superblock_widths(cols, superblock)
    assert widths == (256, 256, 128)
    placed = ((unit.release_index % cols) // superblock).tolist()
    counts = [placed.count(b) for b in range(len(widths))]
    assert counts == [1600, 1600, 800]
    density = {c / (rows * w) for c, w in zip(counts, widths)}
    assert density == {4000 / (rows * cols)}


def test_decoder_derives_its_own_scale():
    """reconstruct_unit with no scale argument must equal the encoder's."""
    weights, unit = _unit(diagonals=False)
    _, _, effective = _pack_scales(weights.float(), 32, 16)
    explicit = torch.repeat_interleave(effective, 16).reshape(64, 512)
    assert torch.equal(
        reconstruct_unit(unit, FORESTS, CODE),
        reconstruct_unit(unit, FORESTS, CODE, explicit),
    )


# ------------------------------------------------------- the code is wire


def test_encoder_profile_commits_to_the_convolutional_code():
    """Two encoders disagreeing on memory or generators emit streams that
    decode to each other's nonsense, silently.  trellis.py claims the profile
    id covers them; this is what makes that true."""
    rates = (3,) * 8
    ids = {encoder_profile_id(ConvCode(memory=m), rates) for m in (3, 4, 5, 6, 8)}
    assert len(ids) == 5
    custom = ConvCode(memory=3, generators=(0o7, 0o5))
    assert encoder_profile_id(custom, rates) != encoder_profile_id(ConvCode(3), rates)


def test_a_superseded_default_generator_pair_still_reads_back():
    """Fixing a default generator pair must not orphan the artifacts written
    under it.  ``(0o5, 0o7)`` shipped as the memory-3 default; the reader's
    profile-id search covers superseded pairs, so those bytes decode with
    exactly the machine that wrote them -- digest-verified, never assumed --
    while the pair is no longer any encoder's default."""
    old = ConvCode(memory=3, generators=(0o5, 0o7))
    assert ConvCode(memory=3) != old  # superseded, not the default
    torch.manual_seed(0)
    weights = torch.randn(64, 512) * 0.02
    rates = bresenham_rate_schedule(root_from_q256(640), 512)
    unit = encode_unit(weights, FORESTS, rates, old, scale_refit=0)
    _, _, blob = build_unit_artifact(unit, "unit0", FORESTS, 640, old)
    parsed = parse_unit_artifact(blob)
    assert parsed.code == old
    assert torch.equal(read_unit_artifact(blob), reconstruct_unit(unit, FORESTS, old))


def test_reader_fails_closed_on_an_unknown_trellis():
    _, unit = _unit()
    manifest, region, blob = build_unit_artifact(unit, "unit0", FORESTS, 640, CODE)
    from dataclasses import replace as dc_replace
    from tessera.container import serialize

    forged = dc_replace(manifest, encoder_profile_id=bytes(32))
    with pytest.raises(GrammarError, match=r"matches no \(convolutional code, payload grid\) pair"):
        read_unit_artifact(serialize(forged, region))


def test_the_writer_refuses_a_code_the_reader_cannot_replay():
    """tessera#295: the writer hashed *any* pair it was handed while the reader
    recovers only ``replayable_codes()``, so an encoder-supported pair produced
    bytes the same version cannot load -- the reader's ``GrammarError`` arriving
    in somebody else's process, from an artifact this tree wrote.

    ``(0o17, 0o15)`` is the memory-3 published pair with its two output taps
    reversed: a legal rate-1/2 code the encoder and the tensor decoder both
    serve, and one no reader can name, because the wire carries no generator
    field.  Refused where the bytes are decided, by the generators.
    """
    unreadable = ConvCode(memory=3, generators=(0o17, 0o15))
    assert unreadable not in set(replayable_codes())
    forests = {3: build_forest(3)}
    weights = torch.randn(
        (8, 32), generator=torch.Generator().manual_seed(0)) * 0.02
    unit = encode_unit(weights, forests, (3,) * 32, unreadable, scale_refit=0)
    # Research encode/decode stays available: only the artifact writer refuses.
    assert torch.isfinite(reconstruct_unit(unit, forests, unreadable)).all()
    with pytest.raises(GrammarError, match=r"0o17,0o15"):
        build_unit_artifact(
            unit, "explicit-generators", forests, 768, unreadable,
            fixture_id=None,
        )


@pytest.mark.parametrize(
    "code",
    tuple(replayable_codes()),
    ids=lambda c: f"m{c.memory}-g{'_'.join(oct(g)[2:] for g in c.generators)}",
)
def test_every_replayable_code_still_writes_and_reads_back(code):
    """The guard is exactly the reader's roster, not a narrower one: every pair
    ``replayable_codes()`` yields -- each memory order's published default and
    the superseded memory-3 pair -- still writes and parses back to itself.
    Derived from the registry rather than restated, so a pair added there is
    covered the day it is added (AGENTS rule 3)."""
    forests = {3: build_forest(3)}
    weights = torch.randn(
        (8, 32), generator=torch.Generator().manual_seed(1)) * 0.02
    unit = encode_unit(weights, forests, (3,) * 32, code, scale_refit=0)
    _m, _r, blob = build_unit_artifact(
        unit, "replayable", forests, 768, code, fixture_id=None)
    parsed = parse_unit_artifact(blob)
    assert parsed.code == code
    assert torch.equal(
        read_unit_artifact(blob), reconstruct_unit(unit, forests, code))


def test_the_writers_acceptance_is_the_readers_search():
    """One rule, one home (AGENTS rule 4).  ``trellis.is_replayable_code`` is
    the question ``read_unit_artifact``'s digest search answers, so the two
    cannot drift into a writer that publishes what no reader recovers."""
    from tessera.trellis import is_replayable_code

    roster = frozenset(replayable_codes())
    assert roster and all(is_replayable_code(code) for code in roster)
    # A pair one transposition or one tap away from a published default is a
    # different machine, and the digest names it exactly -- so it is not
    # replayable unless the registry itself carries it.
    for code in roster:
        for other in (code.generators[::-1], (code.generators[0] ^ 1,
                                              code.generators[1])):
            near = ConvCode(memory=code.memory, generators=tuple(other))
            assert is_replayable_code(near) is (near in roster), near


def test_a_window_body_is_untouched_by_the_convolutional_code():
    """A WINDOW body binds no code -- ``encoder_profile_id`` writes
    ``body:window,L=...`` and never a ``conv:`` part -- so the writer's new
    refusal must not reach the E4M3/BF16 window units the serving lane ships.
    The same unit written under the default pair and under a pair no reader can
    replay is the same bytes."""
    import pathlib

    legacy = pathlib.Path(__file__).parent / "data" / "legacy"
    parsed = parse_unit_artifact(
        (legacy / "e4m3-1024-window-channel-256c.tessera").read_bytes())
    assert parsed.code is None
    blobs = {
        code: build_unit_artifact(
            parsed.unit, parsed.manifest.branch.unit_id, parsed.forests,
            parsed.manifest.branch.root_q256, code, fixture_id=None,
        )[2]
        for code in (ConvCode(), ConvCode(memory=3, generators=(0o17, 0o15)))
    }
    assert len(set(blobs.values())) == 1


def _blob_with_alphabet_corrupted(corrupt):
    """A byte-self-consistent artifact whose ALPHABET plane was rewritten by
    ``corrupt(alphabet_bytes)`` at build time -- hashes, descriptors and the
    terminal all agree with the corrupted bytes, so only *semantic* validation
    can refuse it.  The mixed 2/3 schedule puts two rates on the plane."""
    from tessera import unit_codec

    _, unit = _unit(diagonals=False)
    real = unit_codec._forest_planes

    def planes(rates, forests):
        alphabet, descendant = real(rates, forests)
        return corrupt(alphabet), descendant

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(unit_codec, "_forest_planes", planes)
        _, _, blob = build_unit_artifact(
            unit, "alphabet-contradiction", FORESTS, 640, CODE, fixture_id=None
        )
    return blob


@pytest.mark.parametrize("corrupt, shape", [
    # Every byte outside the 16-code grid -- the audit's case (tessera#209).
    (lambda a: bytes(0xFF for _ in a), "out-of-grid"),
    # Every byte a legal grid code, but the first two anchors swapped: only a
    # reader that checks ALPHABET against the DESCENDANT tree roots sees it.
    (lambda a: bytes([a[1], a[0]]) + a[2:], "in-grid contradiction"),
])
def test_the_alphabet_plane_is_read_not_just_skipped(corrupt, shape):
    """tessera#209: ``_read_forest_planes`` sliced only DESCENDANT and stepped
    ``a_off`` past ALPHABET without reading a byte, so an artifact whose
    ALPHABET plane contradicted its own descendant forest was accepted -- with
    all hashes agreeing -- and decoded exactly as if the plane said what it
    should.  The plane declares the anchors; the wire grammar is closed, so
    two authoritative descriptions of one forest must not be allowed to
    disagree."""
    blob = _blob_with_alphabet_corrupted(corrupt)
    with pytest.raises(GrammarError, match="ALPHABET"):
        read_unit_artifact(blob)


def test_a_short_alphabet_plane_still_refuses_by_the_totals_not_a_crash():
    """A manifest may declare an ALPHABET extent smaller than the schedule
    needs, so a *short* slice can reach the per-rate loop.  That case has its
    own refusal -- the exact plane-totals check -- and the anchor-agreement
    gate must fall through to it: a prefix-agreeing truncation must not turn
    the mismatch reporter into an unnamed IndexError."""
    from tessera import unit_codec

    alphabet, descendant = unit_codec._forest_planes((2, 3), FORESTS)
    with pytest.raises(GrammarError, match="forest planes hold"):
        unit_codec._read_forest_planes((2, 3), alphabet[:-1], descendant)


@pytest.mark.parametrize("q256,released", [(640, 0), (768, 2000), (256, 500)])
def test_wire_round_trip_without_diagonals(q256, released):
    """The *recommended* recipe has segment 2a off, so it is the configuration
    that most needs a wire path.  It had none: build_unit_artifact refused a
    unit with no diagonals, and every other test here passes diagonals=True."""
    _, unit = _unit(q256=q256, released=released, diagonals=False)
    reference = reconstruct_unit(unit, FORESTS, CODE)
    _, region, blob = build_unit_artifact(unit, "unit0", FORESTS, q256, CODE)
    assert torch.equal(read_unit_artifact(blob), reference)


def test_absent_diagonals_shrink_the_artifact_by_their_exact_size():
    """Absent is not the same as truncated away: the planes must not be
    declared at all, or every offset after DIAG_SU is wrong."""
    _, with_d = _unit(q256=640, diagonals=True)
    _, without = _unit(q256=640, diagonals=False)
    _, region_a, _ = build_unit_artifact(with_d, "u", FORESTS, 640, CODE)
    _, region_b, _ = build_unit_artifact(without, "u", FORESTS, 640, CODE)
    assert len(region_a) - len(region_b) == 2 * (64 + 512)  # 16 bits per channel


@pytest.mark.parametrize("memory", [3, 4, 5, 6, 8])
def test_fused_replay_equals_the_eager_path_bit_for_bit(memory):
    """The fused path is an optimisation, so it owes an exact match.

    ``TESSERA_FUSED_REPLAY=0`` selects the eager chain; the compiled one must
    agree on every position, or the decoder's output depends on whether
    inductor was available -- which is the same class of bug as a producer and
    consumer disagreeing about the wire.
    """
    from tessera.decode import replay_body

    device = "cuda" if torch.cuda.is_available() else "cpu"
    code = ConvCode(memory=memory)
    for rate in (1, 2, 3):
        forest = build_forest(rate)
        bits = torch.randint(0, 1 << rate, (129, 96), device=device, dtype=torch.uint8)
        # No ``cache_clear()`` around the toggle: the env var is read per call.
        with mock.patch.dict(os.environ, {"TESSERA_FUSED_REPLAY": "0"}):
            eager = replay_body(bits, forest, code)
        fused = replay_body(bits, forest, code)
        assert torch.equal(eager, fused)


def test_a_nine_bit_register_replays_at_span_1_as_the_code_steps():
    """tessera#2840: the span-1 fast path keeps the register in ``uint8``.  A
    ``memory = 9`` state has nine bits, so the shift dropped the newest select
    bit (state bit 8) and every subset that a generator reads through that bit
    was wrong.  The oracle is ``ConvCode.step`` itself, one position at a time.
    """
    from tessera.decode import replay_body
    from tessera.trellis import TCQ

    code = ConvCode(memory=9, generators=(0o1167, 0o1545))
    # A tap on state bit 8 is what makes the dropped bit visible.
    assert any(tap >> (code.memory - 1) & 1 for tap in code.generators)
    forest = build_forest(2)
    subsets = TCQ(forest, code).subsets
    torch.manual_seed(2840)
    bits = torch.randint(0, 1 << forest.rate, (48, 5), dtype=torch.uint8)
    expected = torch.empty(bits.shape, dtype=torch.long)
    for col in range(bits.shape[1]):
        state = 0
        for row in range(bits.shape[0]):
            word = int(bits[row, col])
            state, subset = code.step(state, word >> (forest.rate - 1))
            expected[row, col] = subsets[subset][word & ((1 << (forest.rate - 1)) - 1)]
    assert torch.equal(replay_body(bits, forest, code), expected)


def test_an_unwritable_global_scale_is_refused_where_the_field_has_a_name():
    """A scale the codec cannot write is refused by the plane, not by the codec.

    ``ScalePlane`` already refuses a global scale that is not exactly
    representable as a float.  That is a weaker condition than the wire's:
    ``Fraction(3.7e-5)`` IS float-exact and has a 68-bit denominator, so it
    passed construction and then failed deep inside ``canonical.Writer.ratio``
    with ``value exceeds 64-bit domain: 147573952589676412928`` -- a codec error
    naming a 21-digit integer, with no mention of a scale, a plane, or a unit.
    The first person to hit it reads that and looks in the codec (#33).

    Dyadic rationals of modest denominator -- what every shipped plane snaps to
    -- stay legal, including ones that are not powers of two.  A power of two
    is not exempt: ``2**-131``, where a LUT plane on the BF16 grid puts its
    global (the targets are normalised by the grid's 2**128 peak), is dyadic,
    float-exact, and has a 132-bit denominator.  It is refused by the same
    rule, by name, and the message says which of the two roads led here.
    """
    from fractions import Fraction

    from tessera.errors import ManifestError
    from tessera.manifest import ScalePlane

    for good in (2.0**-10, 2.0**-12, 0.75, 1.0, 2.0**20, 2.0**-63, 2.0**62):
        assert ScalePlane.channel(good).global_scale == Fraction(good)
        assert ScalePlane.lut(bytes([0x30, 0x38]), good).global_scale == Fraction(good)

    for maker, field in ((lambda g: ScalePlane.channel(g), "CHANNEL"),
                         (lambda g: ScalePlane.lut(bytes([0x30, 0x38]), g), "LUT")):
        with pytest.raises(ManifestError, match=f"{field} global scale.*numerator"):
            maker(2.0**63)
        with pytest.raises(ManifestError) as excinfo:
            maker(3.7e-5)
        message = str(excinfo.value)
        # The three things the codec's message could not say.
        assert f"{field} global scale" in message
        assert "3.7e-05" in message
        assert "denominator" in message
        with pytest.raises(ManifestError) as excinfo:
            maker(2.0**-131)
        message = str(excinfo.value)
        assert f"{field} global scale" in message
        assert "132 bits" in message
        assert "exponent the codec's varint cannot hold" in message
        # One message for two planes: it names no mechanism that is only one
        # plane's.  The CHANNEL global is the median row scale's binade and
        # never sees a grid peak; the LUT derivation lives on _pack_scales_lut.
        assert "grid's peak" not in message


# ------------------------------------------------- the E4M3 plane's top binade
def _scale_plane(scale_base, scale_refine):
    return (
        torch.tensor(scale_base, dtype=torch.uint8),
        torch.tensor(scale_refine, dtype=torch.uint8),
    )


def test_a_fifteen_binade_span_is_legal_unless_the_top_word_is_nan():
    """E4M3FN holds exponents 1..15, and ``e=15, m=7`` is its NaN.  A unit
    whose scales span exactly fifteen binades after the power-of-two shift is
    therefore representable unless a half at the top binade carries mantissa
    7.  The gate that decides this ran a numpy keyword against a torch tensor
    and raised ``TypeError`` on every fifteen-binade unit, legal or not."""
    # Exponents 0 and 14 (base 120 is ``e=0``); halves per group = 2.
    base = [120, 134]
    plane, global_scale = nvfp4_scale_bytes(*_scale_plane(base, [0, 0, 0, 0]))
    assert global_scale == 0.5
    assert plane.tolist() == [1 << 3, 1 << 3, 15 << 3, 15 << 3]

    # Mantissa 7 below the top binade is a normal E4M3 number.
    plane, _ = nvfp4_scale_bytes(*_scale_plane(base, [7, 7, 0, 0]))
    assert plane.tolist() == [(1 << 3) | 7, (1 << 3) | 7, 15 << 3, 15 << 3]

    # Mantissa 7 at the top binade is 0x7F, which E4M3FN reads as NaN.
    with pytest.raises(GrammarError, match="span 15"):
        nvfp4_scale_bytes(*_scale_plane(base, [0, 0, 0, 7]))


# ------------------------------------------------ the reserved E8M0 base word


def test_a_reserved_scale_base_word_is_refused_at_write_by_name():
    """tessera#208: SCALE_BASE is packed by ``pack_uniform``, which checks
    width and nothing else, so the reserved E8M0 word 0xFF -- refused by the
    scalar codec (``fp8.e8m0_decode``) -- sailed onto the wire, where
    ``scales_from_planes`` reads it as 2**128 and the unit reconstructs
    nonfinite.  The refusal belongs where the bytes are decided: at write,
    by field name."""
    from tessera.errors import ScaleCodecError

    _, unit = _unit(diagonals=False)
    unit.scale_base[0] = 255
    with pytest.raises(ScaleCodecError, match="SCALE_BASE.*0xFF"):
        build_unit_artifact(unit, "reserved-base", FORESTS, 640, CODE,
                            fixture_id=None)


def test_a_reserved_scale_base_word_on_disk_is_refused_at_read():
    """The same word already on disk must not decode silently either: an
    artifact written by a nonconforming encoder is byte-self-consistent --
    every hash agrees with the reserved word -- so only the reader's own
    scale-domain gate can catch it (tessera#208's audit built exactly this
    artifact and readback held 32 nonfinite weights)."""
    from tessera import unit_codec
    from tessera.errors import ScaleCodecError

    _, unit = _unit(diagonals=False)
    unit.scale_base[0] = 255
    with pytest.MonkeyPatch.context() as patch:
        # Simulate the nonconforming writer: disarm the write-side gate, so
        # the artifact carries the reserved word with consistent hashes.
        patch.setattr(unit_codec, "require_legal_scale_base",
                      lambda *args, **kwargs: None, raising=False)
        _, _, blob = build_unit_artifact(unit, "reserved-base", FORESTS, 640,
                                         CODE, fixture_id=None)
    with pytest.raises(ScaleCodecError, match="SCALE_BASE.*0xFF"):
        read_unit_artifact(blob)
    with pytest.raises(ScaleCodecError, match="SCALE_BASE.*0xFF"):
        unit_codec.parse_unit_metadata(blob)


def test_the_scale_base_domain_is_exactly_the_scalar_codecs():
    """The tensor gate derives its legal set from the normative scalar codec
    rather than restating it: every byte ``fp8.e8m0_decode`` decodes passes,
    every byte it refuses is refused by the tensor path too, and the empty
    plane a CHANNEL or LUT unit carries passes trivially."""
    from tessera.errors import ScaleCodecError
    from tessera.fp8 import e8m0_decode
    from tessera.wire import require_legal_scale_base

    legal, reserved = [], []
    for byte in range(256):
        try:
            e8m0_decode(byte)
            legal.append(byte)
        except ScaleCodecError:
            reserved.append(byte)
    require_legal_scale_base(torch.tensor(legal, dtype=torch.uint8), "test")
    require_legal_scale_base(torch.zeros(0, dtype=torch.uint8), "test")
    assert reserved  # the codec does reserve a word; the gate must see it
    for byte in reserved:
        with pytest.raises(ScaleCodecError, match="SCALE_BASE"):
            require_legal_scale_base(
                torch.tensor([byte], dtype=torch.uint8), "test"
            )


@pytest.mark.parametrize("half", [0, 1])
def test_an_s6b_word_that_composes_the_reserved_binade_is_refused(half):
    """tessera#2840: ``(E, d=1)`` is the binade of ``(E + 1, d=0)``, so base
    0xFE with a set delta bit composes the reserved word and
    ``scales_from_planes`` reads ``2**128``: ``inf`` in fp32, behind a gate
    that looked at the base byte alone.  ``(0xFE, d=0)`` is ``2**127`` and
    stays legal at every mantissa.  Refused at write and at read, on either
    half of the group."""
    from tessera import unit_codec
    from tessera.errors import ScaleCodecError

    _, unit = _unit(diagonals=False)
    group = 5
    unit.scale_base[group] = 254
    unit.scale_refine[2 * group : 2 * group + 2] = 7
    assert bool(torch.isfinite(scales_from_planes(unit.scale_base, unit.scale_refine)).all())
    _, _, legal = build_unit_artifact(unit, "top-binade", FORESTS, 640, CODE, fixture_id=None)
    unit_codec.parse_unit_metadata(legal)

    unit.scale_refine[2 * group + half] = 8
    decoded = scales_from_planes(unit.scale_base, unit.scale_refine)
    assert torch.isinf(decoded).nonzero().flatten().tolist() == [2 * group + half]
    refused = f"SCALE_REFINE.*first at group {group}"
    with pytest.raises(ScaleCodecError, match=refused):
        build_unit_artifact(unit, "past-the-top", FORESTS, 640, CODE, fixture_id=None)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(unit_codec, "require_legal_scale_base", lambda *args, **kwargs: None)
        _, _, blob = build_unit_artifact(unit, "past-the-top", FORESTS, 640, CODE, fixture_id=None)
    with pytest.raises(ScaleCodecError, match=refused):
        read_unit_artifact(blob)
    with pytest.raises(ScaleCodecError, match=refused):
        unit_codec.parse_unit_metadata(blob)


def test_the_s6b_pair_gate_reads_each_plane_form_and_a_missing_word_as_zero():
    """The writer holds one nibble per element and the reader holds the packed
    plane, where ``pack_uniform`` puts the even half in the high nibble.  A
    refinement prefix carries no word for its last halves, and those sit at
    ``d = 0``.  The count of halves per group is the caller's geometry."""
    from tessera.errors import ScaleCodecError
    from tessera.wire import require_legal_scale_base

    base = torch.tensor([127, 254, 254], dtype=torch.uint8)

    def forms(refine):
        return (base, refine), (pack_uniform(base, 8), pack_uniform(refine, 4))

    for half in (2, 3, 4, 5):
        # ``d = 1`` under base 127 and ``d = 0`` under 0xFE are both legal.
        refine = torch.tensor([15, 15, 7, 7, 7, 7], dtype=torch.uint8)
        for base_form, refine_form in forms(refine):
            require_legal_scale_base(base_form, "test", refine_form)
        refine[half] = 15
        for base_form, refine_form in forms(refine):
            with pytest.raises(ScaleCodecError, match=f"1 group.s., first at group {half // 2}"):
                require_legal_scale_base(base_form, "test", refine_form)
    # ``refine`` sets the delta bit of half 5; a four-word prefix has no word there.
    for base_form, refine_form in forms(refine[:4]):
        require_legal_scale_base(base_form, "test", refine_form)
    # Three halves per group: halves 3..5 belong to group 1.
    thirds = torch.tensor([8, 8, 8, 0, 0, 8], dtype=torch.uint8)
    with pytest.raises(ScaleCodecError, match="first at group 1"):
        require_legal_scale_base(base[:2], "test", thirds, 3)
    require_legal_scale_base(base[:2], "test", thirds[:5], 3)

def test_the_diagonal_planes_are_little_endian_by_the_format_not_by_the_host():
    """``pack_fp16``/``unpack_fp16`` document "little-endian" and wrote the
    host's order.  Every box this has run on is little-endian, so the pin is
    what the docstring already promised rather than a caught regression: on a
    big-endian host the old pair round-tripped against itself and against no
    other reader, which is the one thing a wire format may not do.
    ``unit_artifact``'s window-table reader states the same rule with the same
    ``<`` spelling."""
    values = torch.tensor([1.0, -2.5, 0.0, 65504.0, 6.103515625e-05], dtype=torch.float16)
    expected = struct.pack("<5e", *(float(v) for v in values))
    assert pack_fp16(values) == expected
    assert torch.equal(unpack_fp16(expected, len(values)), values)
    # A reader that took the host's order would decode the byte-swapped
    # stream, so the swap has to change the answer.
    swapped = struct.pack(">5e", *(float(v) for v in values))
    assert not torch.equal(unpack_fp16(swapped, len(values)), values)


def test_the_fusion_switch_is_read_on_every_call_not_once_per_process():
    """``TESSERA_FUSED_REPLAY`` was read *inside* an ``lru_cache(maxsize=1)``,
    so the first caller in a process decided for every later one: a serve or a
    test that set the variable afterwards silently got the earlier decision.
    Both existing togglers only passed because they called ``cache_clear()``
    by hand around the toggle, which is a workaround for this and not a
    property of the knob -- so this test deliberately does not clear anything.
    """
    from tessera import decode

    with mock.patch.dict(os.environ, {"TESSERA_FUSED_REPLAY": "1"}):
        first = decode._fused_replay()
    with mock.patch.dict(os.environ, {"TESSERA_FUSED_REPLAY": "0"}):
        assert decode._fused_replay() is None
        assert decode._fused_decode() is None
    with mock.patch.dict(os.environ, {"TESSERA_FUSED_REPLAY": "1"}):
        # And back: the compile is cached, the decision is not.
        assert decode._fused_replay() is first


def test_a_compiled_chain_that_falls_back_is_counted_and_says_so_once():
    """`except Exception: pass  # fall back, never fail closed` swallowed
    every exception from the compiled path.  Correct for the output -- the
    eager path is the same function -- but a permanently broken fusion and a
    working one were indistinguishable: no counter, no warning, and the
    fused-path speed claim silently stopped holding."""
    from tessera import decode

    def _always_raises(*_args):
        raise RuntimeError("inductor said no")

    decode._FUSION_FALLBACKS.pop("probe", None)
    decode._FUSION_LAST_ERROR.pop("probe", None)
    try:
        with pytest.warns(RuntimeWarning, match="fell back|answered instead"):
            assert decode._run_fused(_always_raises, (), "probe") is None
        # Only the first warns; every one counts.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert decode._run_fused(_always_raises, (), "probe") is None
        count, last = decode.fusion_fallbacks()["probe"]
        assert count == 2
        assert "inductor said no" in last
        # A chain that works is not counted.
        assert decode._run_fused(lambda: torch.zeros(1), (), "probe") is not None
        assert decode.fusion_fallbacks()["probe"][0] == 2
    finally:
        decode._FUSION_FALLBACKS.pop("probe", None)
        decode._FUSION_LAST_ERROR.pop("probe", None)


def test_the_fused_decode_guard_bounds_the_anchor_plane_not_only_the_body():
    """``picked.rate <= 8`` is the BODY word's bound, not the anchor plane's.

    The fused decode chain casts four things to ``uint8``: the body word
    (``rate`` bits at span 1, so ``2^rate`` values), the anchor plane
    ``subsets`` (a partition of ``range(2^(rate+1))``), the completion word
    (an index into ``reachable``'s ``2^level`` columns) and -- via
    ``_conv_state_stream`` running on a ``uint8`` select stream -- the
    convolutional register (``2^memory`` states).  The guard named only the
    first of those, and the anchor plane is the tighter one: at rate 8 the
    body still fits a byte and ``subsets`` runs to 511, so the cast wraps and
    the decode is silently wrong rather than refused.

    So the guard has to ask about the quantities, not about a rate that
    happens to bound one of them.
    """
    from tessera import decode

    anchors = alphabet_size(8, cap=8)
    assert anchors == 512, "rate 8 has 2^9 anchors; the old guard admitted it"
    subsets = torch.tensor(
        [list(range(anchors))[offset::SUBSET_COUNT] for offset in range(SUBSET_COUNT)]
    )
    assert not torch.equal(subsets.to(torch.uint8).long(), subsets), (
        "the hazard is that the anchor plane does not survive the cast"
    )
    assert decode._byte_chain_overflow(anchors=subsets.numel()) == "anchors=512"
    # The body word at that same rate does fit, which is why the old spelling
    # looked right: 8 bits of body, 9 bits of anchor index.
    assert decode._byte_chain_overflow(body_words=1 << 8) is None
    # And a code no reader builds -- memory 9 needs explicit generators -- is
    # refused rather than fused into a wrapped register.
    assert decode._byte_chain_overflow(states=1 << 9) == "states=512"


def test_every_grid_the_fused_decode_reaches_still_fits_its_bytes():
    """A rule pin, not a roster: the reachable set is derived.

    ``decode_unit`` fuses only under ``narrow`` (``grid.size <= 256``), and a
    256-code grid caps the rate at ``payload_bits - 1 = 7``, which caps the
    anchor plane at 256.  So the corrected guard admits exactly what master
    admitted and no artifact's decode moves.  Both halves are asserted over
    the grids the package declares serialisable and the memory orders the
    reader searches, so a new grid or a new code order is checked here without
    anyone editing a list.
    """
    from tessera import decode

    for grid in SERIALISABLE_GRIDS.values():
        for rate in range(1, grid.rate_cap + 1):
            level = completion_capacity(rate, grid.rate_cap)
            for memory in _ODS_GENERATORS:
                verdict = decode._byte_chain_overflow(
                    body_words=1 << rate,
                    anchors=alphabet_size(rate, cap=grid.rate_cap),
                    states=1 << memory,
                    completions=1 << level,
                )
                if grid.size <= 1 << 8:
                    assert verdict is None, (grid.name, rate, memory, verdict)
                    continue
                # A grid wider than a byte is outside the fused chain's reach
                # already; the predicate agrees with ``narrow`` about that
                # rather than contradicting it.
                assert (verdict is None) == (
                    alphabet_size(rate, cap=grid.rate_cap) <= 1 << 8
                    and 1 << rate <= 1 << 8
                    and 1 << level <= 1 << 8
                ), (grid.name, rate, memory, verdict)


# --------------------------------------------------- pack_body, whole-plane


def _body_by_column(body, rates, span):
    """``pack_body``'s definition: one ``_column_to_bits`` stream per column,
    column-major.  The packer became one expression over the plane on
    2026-09-11 so the encode thread stops spending ~1 s per batch here with
    the device idle; this is what it must still equal, bit for bit."""
    from tessera.wire import _column_to_bits

    array = body.numpy()
    chunks = [_column_to_bits(array[:, j], rates[j], span) for j in range(len(rates))]
    return np.packbits(
        np.concatenate(chunks) if chunks else np.zeros(0, np.uint8), bitorder="big"
    ).tobytes()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("span", [1, 2, 4])
@pytest.mark.parametrize("q256", [640, 832, 1088, 1600, 2304])
def test_the_body_packer_equals_its_per_column_definition(span, q256, device):
    """On the device the plane lives on: the census packs a CUDA plane, the
    definition is host numpy, and the bytes must not know which."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    torch.manual_seed(q256 * 7 + span)
    cols, rows = 96, 24
    rates = bresenham_rate_schedule(root_from_q256(q256), cols, cap=None)
    widths = [tuple(field_widths(r, span)) for r in rates]
    body = torch.stack([
        torch.stack(
            [torch.randint(0, 1 << w, (rows // span,)) for w in widths[j]], dim=1
        ).reshape(-1)
        for j in range(cols)
    ], dim=1)
    assert body.shape == (rows, cols)
    blob = pack_body(body.to(device), rates, span)
    assert blob == _body_by_column(body, rates, span)
    assert torch.equal(unpack_body(blob, rates, rows, span=span), body)


def test_the_body_packer_holds_wide_words_and_ragged_rates():
    """Field widths past a byte, rates that differ column to column with no
    schedule, and an all-zero-width plane -- the cube's dtype and mask, not
    only the common two-rate case."""
    torch.manual_seed(3)
    rates = (0, 3, 11, 1, 17, 0, 9, 9, 2)
    rows = 12
    body = torch.stack([torch.randint(0, 1 << r, (rows,)) for r in rates], dim=1)
    assert pack_body(body, rates) == _body_by_column(body, rates, 1)
    assert torch.equal(unpack_body(pack_body(body, rates), rates, rows), body)
    assert pack_body(torch.zeros(rows, 3, dtype=torch.long), (0, 0, 0)) == b""
    assert pack_body(torch.zeros(0, 3, dtype=torch.long), (4, 5, 4)) == b""
    assert pack_body(torch.zeros(4, 0, dtype=torch.long), ()) == b""


def test_the_body_packer_refuses_a_word_its_column_cannot_hold():
    body = torch.zeros(6, 4, dtype=torch.long)
    body[2, 1] = 8
    with pytest.raises(GrammarError, match="out of range.*column 1"):
        pack_body(body, (4, 3, 4, 4))
    body[2, 1] = -1
    with pytest.raises(GrammarError, match="out of range"):
        pack_body(body, (4, 3, 4, 4))
    with pytest.raises(GrammarError, match="zero-width|out of range"):
        pack_body(torch.ones(6, 1, dtype=torch.long), (0,))
    with pytest.raises(GrammarError, match="negative"):
        pack_body(body, (4, -1, 4, 4))


@pytest.mark.parametrize("rows,rates,span", [
    (7, (3, 2, 0), 1), (8, (4, 4), 1), (6, (2, 3, 1), 2), (5, (0, 0), 1),
])
def test_batch_body_pack_preserves_each_units_padding(monkeypatch, rows, rates, span):
    from tessera import wire

    gen = torch.Generator().manual_seed(3)
    widths = torch.tensor([wire.field_widths(r, span) for r in rates]).T.repeat(rows // span, 1)
    bodies = [(torch.randint(256, widths.shape, generator=gen) % (1 << widths)).T.contiguous().T
              for _ in range(8)]
    separate = [wire.pack_body(b, rates, span) for b in bodies]
    calls = []
    pack = wire.pack_body

    def tracked(values, schedule, span):
        calls.append(values.shape)
        return pack(values, schedule, span)

    monkeypatch.setattr(wire, "pack_body", tracked)
    assert wire.pack_bodies(bodies, rates, span) == separate
    assert calls == [(rows, 8 * len(rates))]


@pytest.mark.parametrize("span", [2, 4])
@pytest.mark.parametrize("rates", [(3, 0, 3), (0, 3), (3, 0)])
def test_a_zero_rate_column_is_refused_at_span_above_one(rates, span):
    """tessera#2663: ``field_widths(0, span)`` writes label bits the reader
    skips, so every later column decodes from the wrong offset.  Both ends
    refuse it, by name, from the one rule in ``grammar``."""
    rows = 8
    body = torch.zeros(rows, len(rates), dtype=torch.long)
    with pytest.raises(GrammarError, match=rf"zero-rate column.*span {span}"):
        pack_body(body, rates, span)
    with pytest.raises(GrammarError, match=rf"zero-rate column.*span {span}"):
        unpack_body(bytes(64), rates, rows, span=span)


@pytest.mark.parametrize("rates", [(2.0,), (np.float64(2.0),), (np.array(2.0),), torch.tensor([2.0]), (True,),
                                   (np.bool_(True),), (np.array(True),), torch.tensor([True])], ids=repr)
def test_a_rate_that_is_not_an_integer_is_refused_by_both_ends(rates):
    """tessera#2666: numpy cut a float rate to ``int64`` and both ends went on
    as if it were one.  A tensor or an array element has ``__index__`` on its
    type whatever its dtype, so only ``operator.index`` tells.  A numpy or
    integer is still a rate."""
    body = torch.tensor([[1], [3], [0], [2], [1], [0], [3], [2]])
    with pytest.raises(TypeError, match="BODY rate is an integer"):
        pack_body(body, rates)
    with pytest.raises(TypeError, match="BODY rate is an integer"):
        unpack_body(bytes(2), rates, 8)
    rates = (np.int64(2),)
    assert torch.equal(unpack_body(pack_body(body, rates), rates, 8), body)


def test_a_one_shot_rate_iterable_is_checked_whole():
    """The type refusal and the zero-rate refusal are one pass: a generator
    read once for types has nothing left for the zero-rate rule."""
    with pytest.raises(GrammarError, match="zero-rate column.*span 2"):
        unpack_body(bytes(64), (rate for rate in (3, 0, 3)), 8, span=2)


def test_zero_rate_columns_stay_legal_at_span_one_and_positive_rates_round_trip_at_span_two():
    body = torch.tensor([[0, 5, 0], [0, 2, 0], [0, 7, 0], [0, 1, 0]])
    assert torch.equal(unpack_body(pack_body(body, (0, 3, 0)), (0, 3, 0), 4), body)
    body = torch.randint(0, 4, (8, 3))
    rates = (3, 2, 3)
    widths = torch.tensor([field_widths(r, 2) for r in rates]).T.repeat(4, 1)
    body = body % (1 << widths)
    assert torch.equal(unpack_body(pack_body(body, rates, 2), rates, 8, span=2), body)
