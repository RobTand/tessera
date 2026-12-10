"""Wire geometry and cut checks shared by compact and materialising readers."""
from __future__ import annotations

from fractions import Fraction
from math import lcm

from .errors import GrammarError
from .manifest import ArrangementMode, BodyKind, RotationState, scale_block_columns
from .planes import PlaneKind


def unsliceable_reason(rotation, block, columns) -> "str | None":
    """Why no cut of this unit is expressible -- the ONE home of that question.

    Two structures refuse **every** cut, the identity slice included, and
    neither is a property of the cut being asked for, so neither belongs in a
    granularity:

    * **Rotation.**  An ``R_in``-only unit's codes are the rotated tensor's,
      and the rotation is a block structure across the input axis: a column cut
      lands inside a rotation block, and the pieces then decode to plausible
      wrong weights rather than to a window of the parent's decode.  A row cut
      is refused with it because a shard is a whole artifact -- a rank writes
      it back out and the wire carries no way to say "half a rotation" -- and
      because rotated slicing, if it is ever implemented, has to be implemented
      in the cutter and the predicate together with its reconstruction
      semantics proved.
    * **A straddling scale block.** The block
      planes are indexed ``(row * cols + col) // block``, so when the block does
      not divide the width no rectangle of the weight is a run of the plane.

    ``can_shard`` returns ``False`` when this returns a sentence and
    ``slice_unit`` raises exactly that sentence, so the capability API cannot
    promise a cut the cutter refuses.  That is the whole content of tessera#235
    -- and tessera#304, which found rotation still answered in only one of the
    two places: ``can_shard`` reported a rotated unit cuttable on both axes
    while ``slice_unit`` had always refused it.  The arguments are the three
    facts every view carries -- an ``EncodedUnit``, a ``ParsedUnit`` and a
    ``Manifest`` all yield a rotation state, a block width and a column count
    -- so one predicate serves all three.
    """
    state = RotationState(rotation)
    if state is not RotationState.NONE:
        from .diagonals import rotation_block_for   # imports torch: only to name the block

        return (
            f"refusing to slice a rotated unit: {state.name} rotation is a "
            f"{rotation_block_for(state, columns)}-column block structure a "
            "column cut would break, and the pieces would decode to plausible "
            "wrong weights"
        )
    if block is not None and columns % block:
        return (
            f"a {block}-weight block does not divide this unit's {columns} "
            "columns, so a block spans two output rows and no cut of it -- the "
            "identity slice included -- is a run of the plane. No encoder "
            "writes such a unit (tessera#57)"
        )
    return None


def manifest_block_columns(manifest):
    geometry = manifest.geometry
    return scale_block_columns(manifest.scale_plane.kind, geometry.group_weights, geometry.half_weights)


def manifest_granularity(manifest, memo: "dict | None" = None):
    """``shard_granularity`` for a manifest -- what a reader holding bytes has."""

    geometry = manifest.geometry
    block = manifest_block_columns(manifest)
    arity = geometry.rows * geometry.columns // (
        geometry.columns * _steps_of(manifest, memo))
    row = arity * (manifest.span if manifest.body is BodyKind.TCQ else 1)
    col = 1 if block is None else block
    canonical = manifest.arrangement is ArrangementMode.BRESENHAM
    return row, lcm(col, column_period(manifest.rates, geometry.superblock_columns,
                                       bool(manifest_releases(manifest)), canonical))


def column_period(rates, superblock: int, released: bool, canonical: bool) -> int:
    """The column period a cut of this rate schedule must land on.

    A RELEASE plane places within a superblock (``decode.release_order``), so a
    released unit cuts on superblocks.  A uniform schedule keeps its quota
    anywhere.  A mixed schedule keeps it on windows whose rate bits sum to
    ``root * width``:

    * the canonical Bresenham schedule repeats with the root's denominator
      ``q`` (``q`` divides 256, because the root is ``q256 / 256``), and a
      window on multiples of ``q`` is the canonical schedule of its own width.
      Its quota is exact, its complete superblocks keep theirs, and its shard
      is still ``BRESENHAM``.  So the period is ``q``, not the superblock;
    * an importance-placed schedule (``STORED``, tessera#2727) keeps the quota
      only per complete superblock, so the period is the superblock.

    ``slice_unit`` still checks the quota by arithmetic on every cut.
    """
    if released:
        return superblock
    if len(set(rates)) < 2:
        return 1
    return Fraction(sum(rates), len(rates)).denominator if canonical else superblock


def manifest_releases(manifest) -> int:
    index = manifest.plane_order.index(PlaneKind.RELEASE)
    return max(terminal.plane_elements[index] for terminal in manifest.terminals)


def _steps_of(manifest, memo: "dict | None" = None) -> int:
    """Trellis steps per column, from the BODY plane's declared element count.

    The arity is not on the wire, so it is recovered by trying the ones a
    readable artifact can carry: the arities held by
    ``alphabet.SERIALISABLE_GRIDS``, which this loop derives rather than
    restates.  A non-power-of-two tuple -- ``k = 3`` over E2M1 is legal to
    *build* (``alphabet.tuple_grid``) -- would not be found, and cannot arrive
    either: a grid outside ``SERIALISABLE_GRIDS`` is refused at
    ``build_unit_artifact`` and no reader can resolve its digest, so no
    manifest reaches here holding one.  The refusal below says which set it
    searched rather than claiming no arity works -- and it says so by
    *formatting the set it searched*, because the two were typed separately
    until 2026-09-03 and drifted the moment the loop narrowed: the docstring
    still promised 4 and 8, and the refusal still named them, three commits
    after the loop stopped trying them.
    """
    from .alphabet import SERIALISABLE_GRIDS as _GRIDS
    from .trellis import body_bits as _bits

    wire = manifest.plane_order
    elements = max(
        terminal.plane_elements[wire.index(PlaneKind.BODY)]
        for terminal in manifest.terminals
    )
    if memo is not None:
        table = memo.get("__steps_of")
        if table is not None:
            rates = manifest.rates
            key = (elements, manifest.geometry.rows, manifest.span,
                   len(rates), hash(rates))
            stored = table.get(key)
            if stored is not None and stored[1] == rates:
                return stored[0]
    # The arities a reader can meet are the tuple orders the registry commits
    # to: ``arity`` is the grid's tuple order, and a grid outside the registry
    # has no identity a reader can resolve.  A wider tuple is refused twice
    # over -- by that registry, and by the 256-code ceiling on the byte-wide
    # ALPHABET/DESCENDANT planes, which E2M1^3's 4096 codes already break.  The
    # 4 and 8 this loop used to try could only mis-attribute a body-bit count
    # the registry arities had already failed to explain; refusing is the
    # honest answer.
    searched = tuple(sorted({grid.arity for grid in _GRIDS.values()}))
    for arity in searched:
        if manifest.geometry.rows % arity:
            continue
        steps = manifest.geometry.rows // arity
        if steps % manifest.span:
            continue
        if sum(_bits(rate, steps, manifest.span) for rate in manifest.rates) == elements:
            if memo is not None:
                table = memo.setdefault("__steps_of", {})
                table[(elements, manifest.geometry.rows, manifest.span,
                       len(manifest.rates), hash(manifest.rates))] = (
                    steps, manifest.rates)
            return steps
    raise GrammarError(
        f"the BODY plane declares {elements} bits, which no arity in "
        f"{searched} over this rate schedule produces"
    )


def require_no_post_decode_transforms(*, release_positions: int, diagonals: bool,
                                      rotation) -> None:
    """Refuse the three operations no GEMV on this lane applies.

    A released position is overwritten from the RELEASE plane, diagonals are
    a rank-1 factor outside the dot product and a rotation is a basis change
    -- none of which any kernel here reads, on either body.  Accepting one
    serves the transformed quantisation space as if it were
    ``reconstruct_unit(unit) @ x``: a plausible, wrong answer with no error.

    One rule, one home: the window branch stated these first and the TCQ
    branch did not state them at all, which is how a span-2 unit with a
    rotation packed and served silently.  The facts are named rather than
    read off a unit so the compact preparer (``tessera.compact_prep``), which
    holds verified bytes and no expanded unit, refuses exactly these bytes
    with exactly these words.
    """
    if release_positions:
        raise GrammarError(
            "this unit has released positions, which overwrite decoded codes "
            "from the RELEASE plane; the kernel lane reads no such plane"
        )
    if diagonals:
        raise GrammarError(
            "this unit carries diagonals; undoing them is a rank-1 factor "
            "outside the GEMV, which the kernel lane does not apply"
        )
    if RotationState(rotation) is not RotationState.NONE:
        raise GrammarError(
            f"this unit is rotated ({RotationState(rotation).name}); undoing the "
            "rotation is a basis change the kernel lane does not apply"
        )


def require_compact_cut(wire, rows=None, cols=None,
                        memo: "dict | None" = None):
    """Check a compact reader's rank cut before packing any planes.

    Return the half-open row and column ranges in weight space.
    Share the rotation, block and granularity rules with ``slice_unit``.
    """
    metadata = wire.metadata
    n_rows, n_cols = metadata.rows, metadata.columns
    r0, r1 = (0, n_rows) if rows is None else (int(rows[0]), int(rows[1]))
    c0, c1 = (0, n_cols) if cols is None else (int(cols[0]), int(cols[1]))
    if not (0 <= r0 < r1 <= n_rows) or not (0 <= c0 < c1 <= n_cols):
        raise GrammarError(
            f"slice rows [{r0}, {r1}) x cols [{c0}, {c1}) is not inside a "
            f"{n_rows}x{n_cols} unit"
        )
    manifest = metadata.manifest
    reason = unsliceable_reason(metadata.rotation, manifest_block_columns(manifest), n_cols)
    if reason is not None:
        raise GrammarError(reason)
    row_gran, col_gran = manifest_granularity(manifest, memo)
    for offset, name, granularity in ((r0, "row", row_gran), (c0, "column", col_gran)):
        if offset % granularity:
            raise GrammarError(
                f"{name} offset {offset} is not a multiple of this unit's "
                f"{name} granularity {granularity}"
            )
    if r1 % row_gran and r1 != n_rows:
        raise GrammarError(
            f"row {r1} is not a multiple of the row granularity {row_gran}")
    if c1 % col_gran and c1 != n_cols:
        raise GrammarError(
            f"column {c1} is not a multiple of the column granularity {col_gran}")
    rates = tuple(metadata.rates[c0:c1])
    if len(set(metadata.rates)) > 1:
        # The rate quota is exact on the schedule's column period, so a slice on
        # that period keeps it -- but the check is the arithmetic,
        # never the boundary rule that is supposed to imply it.
        root = Fraction(sum(metadata.rates), len(metadata.rates))
        want = root * (c1 - c0)
        if want.denominator != 1 or sum(rates) != int(want):
            raise GrammarError(
                f"columns [{c0}, {c1}) carry {sum(rates)} rate bits; the root "
                f"{root} over {c1 - c0} columns requires {want}. This cut does "
                "not keep the rate quota exact"
            )
    arity = metadata.grid.arity
    span = metadata.span
    s0, s1 = r0 // arity, r1 // arity
    if r0 % arity or r1 % arity or s0 % span or (s1 - s0) % span:
        raise GrammarError(
            f"rows [{r0}, {r1}) is not a whole number of span-{span} "
            f"super-symbols at arity {arity}"
        )
    return (r0, r1), (c0, c1)
