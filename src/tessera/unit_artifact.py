"""Encoder -> bytes -> decoder.  The seam where 1a/1b and the encoder meet.

Everything else round-trips tensors, which proves self-consistency and not much
else.  A wire format's bugs live in bit order, per-superblock counts, sub-byte
padding, and the question of whether the reader can rebuild the encoder's
context from the manifest alone.  None of those are reachable from a
tensor-level test; all of them are reachable from here.

``read_unit_artifact`` takes **bytes and nothing else**.  If it needed the
encoder's forests, or its scale tensor, or its ConvCode passed alongside, then
the artifact would not be self-describing and the format would not be a format.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

from .encoder_identity import _AUTO, _resolve_fixture_id
from .unit_codec import (
    AnchorForest, ContainerClass, ConvCode, EncodedUnit, ParsedMetadata, ParsedUnit, PlaneLayout,
    TERMINAL_SLOT_ID, _reach_attrs, _shard_release_counts, _window_table, _window_unit,
    encoder_profile_id, parse, parse_unit_artifact, parse_unit_metadata, read_unit_artifact,
    reconstruct_unit, serialize_unit,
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
    """Serialise one encoded Linear.  Returns ``(manifest, region, blob)``.

    ``code`` must be one a reader can name: under a TCQ body it is checked
    against ``trellis.require_replayable_code``, the same roster
    ``parse_unit_artifact``'s digest search walks, because the wire carries no
    generator field and a pair outside it would publish bytes no reader
    recovers (tessera#295).  A WINDOW body binds no code and the argument is
    inert there.

    ``fixture_id`` is the encoder identity to stamp (``encoder_identity``).
    The default asks that module, which answers with the digest of what this
    encoder does on a fixed fixture set -- and answers ``None`` while it is
    computing that set, which is what keeps the identity from being a function
    of itself.  Pass an explicit value only to reproduce another encoder's
    bytes; ``None`` writes no field and therefore the minor the artifact would
    have had before the field existed.

    ``layout`` is the wire (``planes.PlaneLayout``): the default is the
    current one, minor 7.  ``LEGACY`` reproduces a minor 0-6 artifact byte
    for byte -- the old plane order and the superblock-cut, per-position
    COMPLETION packing -- and is a parameter rather than a patched constant
    because ``encoder_identity`` memoises the first identity it resolves for
    the whole process, so a patched default would bind the fixtures too.
    It exists so a test can build the artifact a reader must still read; the
    exporter never passes it.
    """
    return serialize_unit(unit, unit_id, forests, q256, code, superblock, alignment_bytes,
                          container, layout, stamp=partial(_resolve_fixture_id, fixture_id))


@dataclass(frozen=True)
class CompactWire:
    """One verified wire: its metadata, its frame, and no expanded weights.

    ``name``/``rows`` are the fused container's member frame when the wire
    came through ``parse_compact_expert`` (``""``/the unit's own rows for a
    bare unit).  ``role_facts`` is the comparison input
    ``serving.scheme._parse_container`` uses, in that function's own field
    names.
    """

    name: str
    rows: int
    metadata: ParsedMetadata
    blob_len: int

    @property
    def role_facts(self) -> dict:
        return self.metadata.role_facts()


def parse_compact_wire(blob: bytes, device="cuda", *, name: str = "",
                      memo: "dict | None" = None) -> CompactWire:
    """One unit's bytes -> verified metadata (digests and every structural
    refusal included; nothing expanded).  ``memo`` is a caller-owned dict for
    the geometry-keyed derivations (profile pair, rate schedule, completion
    depth); see :func:`parse_unit_metadata`."""
    metadata = parse_unit_metadata(bytes(blob), device, memo=memo)
    return CompactWire(name=str(name), rows=metadata.rows, metadata=metadata,
                       blob_len=len(blob))
