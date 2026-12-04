"""Parsed and sliced units exchanged by the wire reader and the shard cutter."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .alphabet import AnchorForest, PayloadGrid
from ._encode_tables import EncodedUnit
from .manifest import BodyKind, Manifest
from .trellis import ConvCode


@dataclass
class ParsedUnit:
    """An artifact parsed to the encoder's own vocabulary, before any weight
    is reconstructed: the unit's planes as tensors, the alphabet the body
    indexes (the forests under TCQ, the bare grid under WINDOW), the
    convolutional code (``None`` under WINDOW) and the resolved grid.

    This is the seam a serving lane reads.  ``read_unit_artifact`` is
    ``reconstruct_unit`` over it; a kernel lane packs its planes instead
    (``tessera.lane_planes``), so the bytes a runtime decodes are the bytes
    this reader verified -- the digest, the profile id and every range check
    have already run by the time a ``ParsedUnit`` exists.
    """

    unit: EncodedUnit
    forests: "dict[int, AnchorForest] | PayloadGrid"
    code: "ConvCode | None"
    grid: PayloadGrid
    manifest: Manifest

    @property
    def body(self) -> BodyKind:
        return BodyKind(getattr(self.unit, "body", BodyKind.TCQ))


@dataclass
class SlicedUnit(EncodedUnit):
    """An ``EncodedUnit`` that is a window of another one.

    The extra fields are the shard record's (``manifest.ShardOrigin``) plus
    the start state itself.  It is a subclass rather than new fields on
    ``EncodedUnit`` because the encoder never produces one: a shard is made by
    cutting, at load, and every decoder path reads the state through
    ``getattr(unit, "initial_state", None)`` -- so a whole unit takes exactly
    the path it always did.

    ``release_counts`` is the per-superblock release count vector.  A whole
    unit does not carry one (its counts are ``grammar.release_quota`` of the
    total, which the reader regenerates); a shard must, because its counts are
    the *restriction* of its parent's and no quota reproduces them.
    """

    row_offset: int = 0
    col_offset: int = 0
    #: ``[cols]`` int64: the trellis state column ``j`` starts from.  ``None``
    #: when ``row_offset == 0`` -- the pinned zero start the decoder assumes.
    initial_state: "torch.Tensor | None" = None
    parent_rows: int = 0
    parent_columns: int = 0
    parent_digest: bytes = b""
    release_counts: "tuple[int, ...]" = ()
    #: The INITIAL_STATE plane's element width: the window width under a
    #: WINDOW body, the convolutional code's memory under TCQ.  Zero exactly
    #: when there is no state plane.
    state_bits: int = 0
