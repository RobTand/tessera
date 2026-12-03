"""Stamp the encoder identity on a serialized unit and expose the wire reader."""

from __future__ import annotations

from functools import partial

from .encoder_identity import _AUTO, _resolve_fixture_id
from .unit_codec import (
    AnchorForest, CompactWire, ContainerClass, ConvCode, EncodedUnit, ParsedMetadata, ParsedUnit,
    PlaneLayout, TERMINAL_SLOT_ID, _reach_attrs, _shard_release_counts, _window_table,
    _window_unit, encoder_profile_id, parse, parse_compact_wire, parse_unit_artifact,
    parse_unit_metadata, read_unit_artifact, reconstruct_unit, serialize_unit,
)

__all__ = ["build_unit_artifact", "read_unit_artifact", "encoder_profile_id",
           "TERMINAL_SLOT_ID"]


def build_unit_artifact(
    unit: EncodedUnit,
    unit_id: str,
    forests: "dict[int, AnchorForest]",
    q256: int,
    code: ConvCode = ConvCode(),
    superblock: int = 256,
    alignment_bytes: int = 1,
    container: ContainerClass = ContainerClass.GRIDBOOK,
    fixture_id: "bytes | None | object" = _AUTO,
    layout: PlaneLayout = PlaneLayout.LADDER,
):
    """Return the manifest, region and wire bytes for one encoded linear layer.

    TCQ requires a replayable code. WINDOW ignores the code.
    By default, the writer stamps the encoder's fixture digest. An explicit None omits it.
    Use LEGACY to reproduce minor 0 through 6. The exporter uses the default plane layout.
    """
    return serialize_unit(unit, unit_id, forests, q256, code, superblock, alignment_bytes,
                          container, layout, stamp=partial(_resolve_fixture_id, fixture_id))
