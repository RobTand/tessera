"""Manifest, branch identity, and terminal records (doc S7, S9).

Terminal **classes** ({T-po2, T-C3, T-nvfp4-class}) are templates with free
epsilon parameters.  Every actual encoder or allocator candidate carries a
stable ``terminal_id`` whose manifest record holds the complete per-plane count
arrays, the clip-scalar code, the exact physical bytes, and the exact bpp
(Codex round-6 P0-1).  Two encodes with different count arrays are different
terminals, whatever their class.

Identity discipline (round-7 P1-3, round-8 P1-5):

* ``encoder_profile_id`` is **input-only**: it declares a finite ordered set of
  terminal *slots* and contains nothing an encode alone can produce.
* Pass-1 weights index only the stable input ``terminal_slot_id``.
* The post-encode **receipt** maps slot to realised terminal.
* The persisted assignment carries exactly **one** normative representation --
  this structured record -- with the digest computed over it as its hash
  domain.  There is no "or" alternative.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from enum import IntEnum
from fractions import Fraction

from .canonical import DIGEST_BYTES, Reader, Writer, digest, fits_sint, fits_uint
from .errors import GrammarError, ManifestError
from .exact import Fraction as _Fraction  # re-export guard
from .exact import bits_to_bytes
from .scale_codec import GROUP_WEIGHTS
from .grammar import (
    WINDOW_SOURCE_GAUSSIAN,
    RateSchedule,
    bresenham_rate_schedule,
    root_from_q256,
    superblock_quota_ok,
    validate_rate_schedule,
    validate_window_source,
)
from .planes import (
    CANONICAL_PLANE_ORDER,
    SHARD_PLANE_ORDER,
    CountGranularity,
    PlaneDescriptor,
    PlaneKind,
    PlaneLayout,
    Storage,
    plane_order,
)

__all__ = [
    "SCHEMA_ID",
    "RotationState",
    "rotation_block_for",
    "ContainerClass",
    "ArrangementMode",
    "BranchIdentity",
    "Geometry",
    "ScalePlaneKind",
    "SCALE_GROUP_KS",
    "MX_SCALE_GROUP_KS",
    "MX_FP8_TIER_KS",
    "MX_BLACKWELL_TIER_KS",
    "require_mx_scale_group_k",
    "resolve_mx_scale_group",
    "resolve_scale_settings",
    "scale_group_weights",
    "scale_plane_terminal_flags",
    "scale_block_columns",
    "ScalePlane",
    "BodyKind",
    "WINDOW_BITS_MAX",
    "E2M1X2_SUBCAP_WINDOW_BITS",
    "E2M1X2_SERVED_WINDOW_BITS",
    "ReachParams",
    "WINDOW_SOURCE_SCHEMA_MINOR",
    "ShardOrigin",
    "TerminalExtent",
    "TerminalRecord",
    "Manifest",
]

#: The stream schema, born at build item 1a.
SCHEMA_ID = "prismaquant.tessera.v1"

_DOMAIN_TERMINAL = "prismaquant.tessera.v1/terminal_id"
_DOMAIN_MANIFEST = "prismaquant.tessera.v1/manifest"
_DOMAIN_PROFILE = "prismaquant.tessera.v1/encoder_profile_id"


class RotationState(IntEnum):
    """Serving rotation states (doc S7, Codex round-5 P1-4).

    ``R_in``-only is the sole algebraically local state under the current
    output contract.  Two-sided rotation is a **weight-space measurement
    state**, not a serving branch: its output basis needs an ``R_out^T``
    inverse or proved propagation through every consumer, which is a
    model-level contract rather than a per-unit branch.
    """

    NONE = 0
    R_IN_ONLY = 1


def rotation_block_for(state: RotationState, columns: int) -> int:
    """The wire derives the rotation block from the state and column count.

    The lowest set bit gives the largest power of two that divides the width.
    The Hadamard block has a maximum width of 128 columns.
    """
    if state is RotationState.NONE:
        return 1
    return min(128, columns & -columns) if columns else 128


class ContainerClass(IntEnum):
    CT_LEGAL = 0  # compressed-tensors: unrotated, diagonal-free or folded
    GRIDBOOK = 1  # legacy Gridbook-lane name; Tessera's own serving plugin reads these bytes now
    REQUANT_DERIVED = 2  # T-nvfp4-RQ, a separate derived artifact


class ArrangementMode(IntEnum):
    BRESENHAM = 0  # canonical, regenerable from (root, n_columns)
    STORED = 1  # importance-placed; the rate vector is on the wire


@dataclass(frozen=True)
class BranchIdentity:
    """Immutable branch coordinates (doc S7).

    Rotation changes the source tensor, so base bytes are never shared across
    rotation states; container-target classes differ in diagonal legality.
    """

    unit_id: str
    root_q256: int
    rotation: RotationState
    container: ContainerClass

    @property
    def root(self) -> Fraction:
        return root_from_q256(self.root_q256)

    def encode(self, writer: Writer) -> None:
        (
            writer.text(self.unit_id)
            .uint(self.root_q256)
            .uint(int(self.rotation))
            .uint(int(self.container))
        )

    @classmethod
    def decode(cls, reader: Reader) -> "BranchIdentity":
        return cls(
            unit_id=reader.text(),
            root_q256=reader.uint(),
            rotation=reader.enum(RotationState),
            container=reader.enum(ContainerClass),
        )


@dataclass(frozen=True)
class Geometry:
    """Declared physical shape. Nothing here is a guessed constant.

    ``superblock_columns``, ``group_weights`` and ``half_weights`` are schema
    parameters carried on the wire, not inferred from the container name.
    """

    rows: int
    columns: int
    superblock_columns: int
    group_weights: int
    half_weights: int
    quantizable_params: int

    def __post_init__(self) -> None:
        for name in ("rows", "columns", "superblock_columns", "group_weights",
                     "half_weights", "quantizable_params"):
            if getattr(self, name) <= 0:
                raise ManifestError(f"geometry.{name} must be positive")
        if self.group_weights % self.half_weights:
            raise ManifestError(
                f"group_weights {self.group_weights} is not a multiple of "
                f"half_weights {self.half_weights}"
            )
        # The denominator of every bpp figure this artifact quotes.  Unbounded
        # above, a wire value of 1e12 validated cleanly and understated the
        # rate by orders of magnitude; the ceiling is the unit's own position
        # count, because a unit cannot hold more quantizable parameters than it
        # holds weights.  Below it is legitimate -- a profile-pinned or
        # otherwise excluded sub-tensor is exactly what the convention exists
        # for (CLAUDE.md principle 12).
        if self.quantizable_params > self.rows * self.columns:
            raise ManifestError(
                f"geometry.quantizable_params {self.quantizable_params} exceeds "
                f"the {self.rows * self.columns} weight positions this unit "
                "holds; every bpp figure divides by it"
            )

    @property
    def positions(self) -> int:
        return self.rows * self.columns

    def encode(self, writer: Writer) -> None:
        (
            writer.uint(self.rows)
            .uint(self.columns)
            .uint(self.superblock_columns)
            .uint(self.group_weights)
            .uint(self.half_weights)
            .uint(self.quantizable_params)
        )

    @classmethod
    def decode(cls, reader: Reader) -> "Geometry":
        return cls(
            rows=reader.uint(),
            columns=reader.uint(),
            superblock_columns=reader.uint(),
            group_weights=reader.uint(),
            half_weights=reader.uint(),
            quantizable_params=reader.uint(),
        )


class ScalePlaneKind(IntEnum):
    """How the segment-2b bytes turn into a per-half scale."""

    #: One E8M0 base byte per group (SCALE_BASE) plus a ``(d, m)`` nibble per
    #: half (SCALE_REFINE): ``2^(E-127+d) * (1 + m/8)``, ``scale_codec``'s S6b.
    S6B = 0
    #: No base plane.  The SCALE_REFINE nibble indexes a per-unit table of up
    #: to sixteen distinct E4M3FN bytes, times one fp32 global: the half's
    #: scale is ``e4m3(table[nibble]) * global``.  Same index granularity as
    #: S6b at half the bytes; the table is chosen per unit by the encoder.
    LUT = 1
    #: One scale per output channel (schema minor 3): the layout an FP8
    #: tensor core consumes.  No SCALE_BASE, no SCALE_REFINE and no DIAG_SU;
    #: the row scale is the DIAG_SV plane -- one fp16 per output row, the
    #: field segment 2a already declares -- times the unit's fp32 global.  A
    #: weight is ``grid_value(code) * global * sv[row]``.  The block planes
    #: carry column structure an E2M1 tile cannot express; an E4M3 tile has
    #: its own exponent and the FP8 MMA takes a per-channel scale, so on that
    #: grid this plane is both cheaper and the served layout
    #: (``scale_channel.py``).
    CHANNEL = 2
    #: E4M3 only (minor 8, tessera#443). Each group of consecutive columns
    #: in one row has one UE8M0 byte on SCALE_BASE. K32 is OCP MXFP8.
    MX = 3


def scale_plane_terminal_flags(kind: "ScalePlaneKind | int") -> "tuple[bool, bool, bool]":
    """``(with_scale_base, with_scale_refine, with_row_scale)`` for a plane kind.

    THE ONE HOME of which block planes a scale plane declares on a terminal.
    The writer (``unit_artifact.build_unit_artifact``) and the byte-matched
    control (``control.unit_wire_bits``) both spelled this triple out by hand,
    and a plane kind added to one and not the other would price a terminal the
    writer does not write.  A ``TerminalSpec`` reads these three fields and
    nothing else about the plane, so this is the whole of what a kind decides
    there.
    """
    kind = ScalePlaneKind(kind)
    if kind is ScalePlaneKind.S6B:
        return True, True, False
    if kind is ScalePlaneKind.LUT:
        return False, True, False
    if kind is ScalePlaneKind.CHANNEL:
        return False, False, True
    if kind is ScalePlaneKind.MX:
        return True, False, False
    raise ManifestError(f"scale plane {kind.name} declares no terminal flags")


def scale_block_columns(kind: "ScalePlaneKind | int", group: int, half: int) -> "int | None":
    """The column stride of a plane kind's block scale planes, or ``None``.

    THE ONE HOME of the stride a column cut must land on.  A block plane is
    indexed ``(row * cols + col) // block``: S6b carries a base word per
    ``group`` and a refinement per ``half``, so its stride is the group; a LUT
    plane carries the nibble alone, so its stride is the half; a CHANNEL plane
    has no column structure at all and answers ``None``.  ``slicing`` read
    this in three places (``_scale_columns_per_row``, ``_manifest_granularity``,
    ``_slicing_facts``), and the shape of tessera#235 is exactly two of those
    answering differently: ``can_shard`` says yes to a cut the cutter refuses.
    """
    kind = ScalePlaneKind(kind)
    if kind is ScalePlaneKind.CHANNEL:
        return None
    if kind is ScalePlaneKind.S6B:
        return int(group)
    if kind is ScalePlaneKind.LUT:
        return int(half)
    if kind is ScalePlaneKind.MX:
        return int(group)
    raise ManifestError(f"scale plane {kind.name} declares no block stride")


class BodyKind(IntEnum):
    """What the BODY plane's bits are, and how a code is recovered from them."""

    #: The shaped trellis: a rate-1/2 convolutional code over four subsets of
    #: the anchor alphabet, ``R`` bits per position (``R + 1`` at a stored
    #: label when ``span > 1``), anchors on the ALPHABET plane and the
    #: completion forest on DESCENDANT.  Every artifact before minor 2.
    TCQ = 0
    #: The window body (schema minor 2).  ``R`` bits per position, and the
    #: code at a position is a table lookup on the last ``window_bits`` bits
    #: of the column's stream: ``state_t = ((state_{t-1} << R) | bits_t) mod
    #: 2^window_bits``, ``state_{-1} = 0``, ``code_t = ALPHABET[state_t]``.
    #: The ALPHABET plane *is* the table (``2^window_bits`` grid codes);
    #: DESCENDANT and COMPLETION are empty; ``span`` is 1.  No convolutional
    #: code, no forest: the redundancy that shapes the reconstruction is the
    #: ``window_bits - R`` bits of history every position shares with its
    #: predecessors (Tseng et al.'s bitshift trellis, on the hardware tile).
    WINDOW = 1


def body_rate_cap(body: "BodyKind | int", grid) -> int:
    """The highest column rate ``body`` may spend per position on ``grid``.

    The window body's shaping is shared history, not a code bit, so a
    position may spend the grid's whole payload width (``payload_bits``).
    The coset trellis spends one bit of the payload on its code and caps one
    lower (``grid.rate_cap``).  The schedule the encoder builds, the cached
    unit's receipt, the artifact's geometry, the control plane's terminal
    rate and the plan-time lane gate all read this one dispatch.
    """
    return grid.payload_bits if BodyKind(body) is BodyKind.WINDOW else grid.rate_cap


#: The widest window a reader will allocate a table for: a 2^20-entry table
#: is 1 MiB per unit, and the ALPHABET plane is charged per unit, so nothing
#: above this is a rate anyone would ship.  A bound, not a tuning constant.
WINDOW_BITS_MAX = 20
#: E2M1x2 LUT-plane window table widths: 12-bit research sub-cap wire and
#: 14-bit served wire (16,384-byte tuple-code table).
E2M1X2_SUBCAP_WINDOW_BITS = 12
E2M1X2_SERVED_WINDOW_BITS = 14
SCALE_GRID_SCHEMA_MINOR = 10
#: Minor 11 names a non-Gaussian WINDOW table's source (``ReachParams.window_source``).
WINDOW_SOURCE_SCHEMA_MINOR = 11
SCALE_GROUP_KS: tuple[int, ...] = (16, 32, 64, 128, 256)
MX_SCALE_GROUP_KS: tuple[int, ...] = (32, 64, 128, 256)
MX_FP8_TIER_KS: tuple[int, ...] = (128, 256)
MX_BLACKWELL_TIER_KS: tuple[int, ...] = MX_SCALE_GROUP_KS
IDENTITY_V1 = bytes(range(256)) * (1 << (E2M1X2_SERVED_WINDOW_BITS - 8))
IDENTITY_V1_SHA256 = hashlib.sha256(IDENTITY_V1).digest()
PO2_LUT = bytes(range(8, 0x7f, 8))


def require_mx_scale_group_k(k: int) -> int:
    if type(k) is not int or k not in MX_SCALE_GROUP_KS:
        raise GrammarError(f"MX scale_group_k must be in {MX_SCALE_GROUP_KS}, got {k!r}")
    return k


def resolve_mx_scale_group(grid, scale_plane, scale_group_k, group, half):
    """Select MX only for an explicit plane or an E4M3 block width."""
    if scale_plane is not None and not isinstance(scale_plane, ScalePlaneKind):
        raise GrammarError(f"scale_plane must be a ScalePlaneKind, got {scale_plane!r}")
    if scale_plane is not ScalePlaneKind.MX and scale_group_k is None:
        return scale_plane, group, half
    if grid.name != "E4M3" or grid.arity != 1:
        raise GrammarError("scale_plane=MX and its scale_group_k require E4M3")
    if scale_plane not in (None, ScalePlaneKind.MX):
        raise GrammarError("E4M3 scale_group_k requires scale_plane=MX")
    k = require_mx_scale_group_k(group if scale_group_k is None else scale_group_k)
    if type(half) is not int or half <= 0 or k % half:
        raise GrammarError(f"half_weights {half!r} must divide MX scale_group_k {k}")
    return ScalePlaneKind.MX, k, half


def scale_group_weights(k: int) -> int:
    if type(k) is not int or k not in SCALE_GROUP_KS:
        raise GrammarError(f"scale_group_k must be in {SCALE_GROUP_KS}, got {k!r}")
    return max(GROUP_WEIGHTS, k)


def resolve_scale_grid(grid, scale_grid, scale_group_k, group, half):
    """Resolve the optional minor-10 scale pair for the encoder and its receipts."""
    if scale_group_k is None and scale_grid is None:
        return group, half, None
    if grid.name != "E2M1x2" or grid.arity != 2:
        field = "scale_grid" if scale_grid is not None else "scale_group_k"
        raise GrammarError(f"{field} requires E2M1x2")
    if scale_group_k is not None:
        group, half = scale_group_weights(scale_group_k), scale_group_k
    if scale_grid is None:
        scale_grid = "ue4m3"
    if type(scale_grid) is not str or scale_grid not in ("po2", "ue4m3"):
        raise GrammarError(f"unknown scale_grid {scale_grid!r}")
    if group != scale_group_weights(half):
        raise GrammarError("scale_group_k requires matching group_weights")
    return group, half, scale_grid


def resolve_scale_settings(grid, scale_plane, scale_grid, scale_group_k, group, half):
    """The encoder and cache must use the same plane, group, half and LUT grid."""
    mx_k = scale_group_k if grid.name == "E4M3" else None
    plane, group, half = resolve_mx_scale_group(grid, scale_plane, mx_k, group, half)
    if plane is ScalePlaneKind.MX:
        if scale_grid is not None:
            raise GrammarError("scale_grid requires E2M1x2 LUT scales")
        return plane, group, half, None
    group, half, spelling = resolve_scale_grid(grid, scale_grid, scale_group_k, group, half)
    if spelling is not None and plane not in (None, ScalePlaneKind.LUT):
        raise GrammarError("E2M1x2 scale settings require scale_plane=LUT")
    return plane, group, half, spelling


def lut_span(table: bytes, packed) -> int:
    """Exponent span of the indexed scales. Each E2M1 row pair has two whole nibbles per block."""
    indices = {i for byte in set(packed) for i in (byte >> 4, byte & 15)}
    if not indices or max(indices) >= len(table):
        raise ManifestError("SCALE_REFINE must contain valid LUT indices")
    return (table[max(indices)] >> 3) - (table[min(indices)] >> 3)


#: Identity of the encoder that wrote units before the fixture field existed (#101).
UNTAGGED_ENCODER_ID = bytes.fromhex(
    "b2cee3a2f5998f03747449ba1206c0cd7ad20cc6665e953c71042b5d81816177"
)


def wire_fixture_id(identity: bytes | None) -> bytes | None:
    """Omit the historical encoder tag so its wire bytes keep their original spelling."""
    return None if identity == UNTAGGED_ENCODER_ID else identity


def _require_wire_ratio(field: str, value: Fraction) -> None:
    """Writer.ratio uses a signed numerator and an unsigned denominator."""
    if not fits_sint(value.numerator):
        part, bits = "signed numerator", value.numerator.bit_length() + 1
    elif not fits_uint(value.denominator):
        part, bits = "unsigned denominator", value.denominator.bit_length()
    else:
        return
    raise ManifestError(
        f"the {field} {float(value)!r} is not writable to the wire: its "
        f"{part} needs {bits} bits. The limit is 64. A power of two outside "
        "[2**-63, 2**62] has an exponent the codec's varint cannot hold."
    )


@dataclass(frozen=True)
class ScalePlane:
    """The scale plane's kind and, for a LUT plane, its table and global.

    The table travels here rather than in a plane because it is a *unit-level*
    parameter with no positional index -- the same reason the group and half
    sizes live in ``Geometry`` -- and because a terminal must stay a prefix of
    the plane order.  It is charged: manifest bytes are side bytes, which the
    accountant reports in ``wire_bpp``.
    """

    kind: ScalePlaneKind
    table: bytes = b""
    global_scale: Fraction = Fraction(1)

    def __post_init__(self) -> None:
        if self.kind is ScalePlaneKind.S6B:
            if self.table or self.global_scale != 1:
                raise ManifestError("an S6b scale plane carries no table or global")
            return
        if self.kind is ScalePlaneKind.CHANNEL:
            if self.table:
                raise ManifestError("a CHANNEL scale plane carries no table; its rows are the DIAG_SV plane")
            if self.global_scale <= 0:
                raise ManifestError("the CHANNEL global scale must be positive")
            if Fraction(float(self.global_scale)) != self.global_scale:
                raise ManifestError("the CHANNEL global scale must be exactly representable as a float")
            _require_wire_ratio("CHANNEL global scale", self.global_scale)
            return
        if self.kind is ScalePlaneKind.MX:
            if self.table or self.global_scale != 1:
                raise ManifestError(
                    "an MX scale plane carries no table or global: the E8M0 "
                    "word on SCALE_BASE is the whole scale"
                )
            return
        if not 2 <= len(self.table) <= 16:
            raise ManifestError(
                f"a LUT scale plane holds 2..16 entries, got {len(self.table)}"
            )
        # Positive NORMAL E4M3FN: bytes 0x08..0x7E.  Subnormals (0x01..0x07)
        # are excluded because the kernel lane decodes the materialised byte
        # as 2^(e-7)(1+m/8) -- the S6b relabelling's contract -- which is
        # wrong at exponent field 0.  Bytes are monotone in value over the
        # range, so strictly ascending bytes are strictly ascending, distinct
        # scales -- the canonical order.
        if any(not 0x08 <= byte <= 0x7E for byte in self.table):
            raise ManifestError(
                "LUT entries must be positive normal E4M3FN bytes (0x08..0x7E)"
            )
        if any(a >= b for a, b in zip(self.table, self.table[1:])):
            raise ManifestError("LUT entries must be strictly ascending")
        if self.global_scale <= 0:
            raise ManifestError("the LUT global scale must be positive")
        if float(self.global_scale) == 0.0 or Fraction(float(self.global_scale)) != self.global_scale:
            raise ManifestError(
                "the LUT global scale must be exactly representable as a float"
            )
        _require_wire_ratio("LUT global scale", self.global_scale)

    @classmethod
    def s6b(cls) -> "ScalePlane":
        return cls(ScalePlaneKind.S6B)

    @classmethod
    def lut(cls, table: bytes, global_scale: float) -> "ScalePlane":
        return cls(ScalePlaneKind.LUT, bytes(table), Fraction(float(global_scale)))

    @classmethod
    def channel(cls, global_scale: float) -> "ScalePlane":
        return cls(ScalePlaneKind.CHANNEL, b"", Fraction(float(global_scale)))

    @classmethod
    def mx(cls) -> "ScalePlane":
        return cls(ScalePlaneKind.MX)

    def encode(self, writer: Writer) -> None:
        writer.uint(int(self.kind))
        if self.kind is ScalePlaneKind.LUT:
            writer.blob(self.table).ratio(self.global_scale)
        elif self.kind is ScalePlaneKind.CHANNEL:
            writer.ratio(self.global_scale)

    @classmethod
    def decode(cls, reader: Reader) -> "ScalePlane":
        kind = reader.enum(ScalePlaneKind)
        if kind is ScalePlaneKind.S6B or kind is ScalePlaneKind.MX:
            return cls(kind)
        if kind is ScalePlaneKind.CHANNEL:
            return cls(kind, b"", reader.ratio())
        table = reader.blob()
        return cls(kind, bytes(table), reader.ratio())


@dataclass(frozen=True)
class ReachParams:
    """The encoder's reach spellings: what the table and the row scales were
    modelled against (schema minor 5).

    ``window_seed``/``window_sigma`` parameterise the window table
    (``encode.window_table``): the seed permutes the quantiles, the spread
    selects them -- ``None`` the amax-bounded source a block plane delivers.
    ``channel_sigma`` is the modelled source spread the CHANNEL plane's rows
    start at (``scale_channel.initial_channel_scale``) -- ``None`` the grid's
    derived default (``scale_channel.default_channel_sigma``), the same
    convention the checkpoint config's ``wire.recipes`` already uses: the
    record spells what the encoder was told, and the encoder resolves ``None``
    per grid at encode time.

    Only spellings that move bytes are ever stored: ``window_seed`` and
    ``window_sigma`` under a WINDOW body, ``channel_sigma`` under a CHANNEL
    plane (``unit_codec._normalize_reach`` is the one place that rule
    lives).  A default spelling (seed 0, spread ``None``) binds nothing, so
    no record is written for it and the manifest keeps the minor it always
    had -- which is what keeps every default artifact byte-identical across
    this bump.  The profile id binds exactly the stored spellings, so two
    minor-5 artifacts with equal ids were cut under equal reach terms.

    Sigmas ride the wire as exact ratios (``canonical`` carries no floats --
    the same spelling ``ScalePlane`` globals use), so a stored spread that is
    not a positive finite float, or not exactly representable, or not
    writable to the wire, is refused here, where the field has a name.

    ``window_source`` (schema minor 11) is the concrete source the WINDOW
    table was modelled on, in its canonical spelling (``grammar.
    validate_window_source``), and only when it is not Gaussian: ``None`` is
    the Gaussian table every artifact before minor 11 carries.  It is never an
    auto policy -- the record names the source that won.  ``encode`` and
    ``decode`` below are the minor-5 record and do not carry it;
    ``Manifest.encode`` writes it in the minor-11 tail, so every minor 5-10
    record keeps its bytes.
    """

    window_seed: int = 0
    window_sigma: "float | None" = None
    channel_sigma: "float | None" = None
    window_source: "str | None" = None

    def __post_init__(self) -> None:
        if isinstance(self.window_seed, bool) or not isinstance(self.window_seed, int):
            raise ManifestError(
                f"the window seed must be an integer, got {self.window_seed!r}"
            )
        if self.window_seed < 0:
            raise ManifestError(
                f"the window seed must not be negative, got {self.window_seed}"
            )
        for name in ("window_sigma", "channel_sigma"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ManifestError(
                    f"the {name} must be a positive float or None, got {value!r}"
                )
            if not value > 0:
                raise ManifestError(
                    f"the {name} must be positive, got {value!r}"
                )
            if value in (float("inf"), float("-inf")):
                raise ManifestError(
                    f"the {name} must be finite, got {value!r}"
                )
            object.__setattr__(self, name, float(value))
            _require_wire_ratio(f"reach {name}", Fraction(float(value)))
        source = self.window_source
        if source is not None:
            try:
                canonical = validate_window_source(source) if type(source) is str else None
            except GrammarError as exc:
                raise ManifestError(f"the reach window_source: {exc}") from exc
            if canonical in (None, WINDOW_SOURCE_GAUSSIAN) or canonical != source:
                raise ManifestError(
                    f"the reach window_source must be a canonical non-Gaussian source, got {source!r}"
                    + ("" if canonical in (None, source) else f" (spelled {canonical!r})")
                    + "; a Gaussian table records none")

    def encode(self, writer: Writer) -> None:
        writer.uint(self.window_seed)
        for name in ("window_sigma", "channel_sigma"):
            value = getattr(self, name)
            writer.uint(0 if value is None else 1)
            if value is not None:
                writer.ratio(Fraction(float(value)))

    @classmethod
    def decode(cls, reader: Reader) -> "ReachParams":
        seed = reader.uint()
        sigmas = []
        for name in ("window_sigma", "channel_sigma"):
            flag = reader.uint()
            if flag not in (0, 1):
                raise ManifestError(
                    f"the reach record's {name} presence flag must be 0 or 1, "
                    f"got {flag}"
                )
            if not flag:
                sigmas.append(None)
                continue
            # Exactness is checked on the wire's own ratio, BEFORE rounding to
            # float: the constructor sees only the float, so a check placed
            # there can never see the ratio it was meant to judge.  The rule is
            # representability, not a tolerance (Fraction(float(r)) == r): the
            # producer was told a float and writes that float's exact ratio, so
            # any other ratio was written by no encoder this record can name --
            # and accepting it would collapse distinct on-wire spreads onto one
            # reconstructed value and change the record's bytes on a canonical
            # read/write cycle.
            exact = reader.ratio()
            value = float(exact)
            if Fraction(value) != exact:
                nearest = Fraction(value)
                raise ManifestError(
                    f"the reach record's {name} is the exact ratio "
                    f"{exact.numerator}/{exact.denominator}, which no float "
                    f"holds: the nearest float re-encodes as "
                    f"{nearest.numerator}/{nearest.denominator}, so accepting "
                    "it would change the record's bytes on a canonical "
                    "read/write cycle. The encoder writes its float sigma's "
                    "exact ratio; a spread must satisfy "
                    "Fraction(float(value)) == value"
                )
            sigmas.append(value)
        return cls(seed, *sigmas)


@dataclass(frozen=True)
class ShardOrigin:
    """Where a unit sits inside the unit it was cut from (schema minor 4).

    A Tessera artifact is **tensor-parallel by construction**: the exporter
    writes one whole unit and never learns the TP degree, and every rank cuts
    its own shard out of those bytes at load (``slicing.slice_unit``).  This
    record is what makes a shard a first-class unit rather than a fragment --
    it is a complete, self-describing artifact that decodes on its own, and
    this says which rows and columns of which parent it decodes *to*.

    ``state_bits`` is the width of one INITIAL_STATE element: the window width
    under a WINDOW body, the convolutional code's memory under TCQ.  It is
    zero exactly when ``row_offset`` is zero, because a column cut at row 0
    starts from the pinned zero state the decoder already assumes -- which is
    why a shard that only slices columns carries no state plane at all, and
    why the identity slice is byte-identical to its parent.

    ``parent_digest`` is the parent manifest's ``manifest_digest``.  It is
    provenance, not a decode input: two ranks holding two shards can prove
    they came from one artifact without either holding the other's bytes.

    The parent every field names is the **original** -- the whole unit the
    exporter wrote -- however many re-slices produced this shard: offsets
    into it, its extent, its digest.  ``slicing.slice_unit`` composes them
    so that a shard of a shard writes the record a direct cut would.
    """

    row_offset: int
    col_offset: int
    parent_rows: int
    parent_columns: int
    parent_digest: bytes
    state_bits: int = 0

    def __post_init__(self) -> None:
        for name in ("row_offset", "col_offset", "parent_rows", "parent_columns",
                     "state_bits"):
            if getattr(self, name) < 0:
                raise ManifestError(f"shard.{name} must not be negative")
        if self.parent_rows <= 0 or self.parent_columns <= 0:
            raise ManifestError("a shard names a parent with positive extent")
        if len(self.parent_digest) != DIGEST_BYTES:
            raise ManifestError("malformed parent digest")
        if bool(self.state_bits) != bool(self.row_offset):
            raise ManifestError(
                f"shard declares row_offset {self.row_offset} and state_bits "
                f"{self.state_bits}: a shard cut below row 0 carries its start "
                "state, and one cut at row 0 carries none"
            )

    @property
    def has_initial_state(self) -> bool:
        return self.row_offset > 0

    def encode(self, writer: Writer) -> None:
        (
            writer.uint(self.row_offset)
            .uint(self.col_offset)
            .uint(self.parent_rows)
            .uint(self.parent_columns)
            .digest32(self.parent_digest)
            .uint(self.state_bits)
        )

    @classmethod
    def decode(cls, reader: Reader) -> "ShardOrigin":
        return cls(
            row_offset=reader.uint(),
            col_offset=reader.uint(),
            parent_rows=reader.uint(),
            parent_columns=reader.uint(),
            parent_digest=reader.digest32(),
            state_bits=reader.uint(),
        )


@dataclass(frozen=True)
class TerminalExtent:
    """One exactly-priced terminal extent, without payload identity.

    `plane_elements` is the per-plane element count *in the unit's wire
    order* (``Manifest.plane_order``: by layout, and by whether the unit is a
    shard with a state plane) -- the "complete per-plane count arrays" of
    Codex round-6 P0-1.  A plane absent from this terminal carries zero.
    """

    slot_id: str
    clip_exponent_code: int
    plane_elements: tuple[int, ...]
    exact_bytes: int
    exact_bpp: Fraction

    def __post_init__(self) -> None:
        # Either wire order: nine entries for a whole unit, ten for a shard,
        # whose extra entry is the INITIAL_STATE plane.  Which of the two this
        # record means is not the record's to know -- ``Manifest`` owns that
        # and checks the length against its own order.
        if len(self.plane_elements) not in (
            len(CANONICAL_PLANE_ORDER), len(SHARD_PLANE_ORDER)
        ):
            raise ManifestError(
                f"terminal {self.slot_id!r}: plane_elements has "
                f"{len(self.plane_elements)} entries, expected "
                f"{len(CANONICAL_PLANE_ORDER)} or {len(SHARD_PLANE_ORDER)}"
            )
        if any(count < 0 for count in self.plane_elements):
            raise ManifestError(f"terminal {self.slot_id!r}: negative plane count")
        if self.exact_bytes < 0:
            raise ManifestError(f"terminal {self.slot_id!r}: negative byte count")
        if not 0 <= self.clip_exponent_code < 8:
            raise ManifestError(
                f"terminal {self.slot_id!r}: clip exponent code "
                f"{self.clip_exponent_code} outside the declared 3-bit domain"
            )


@dataclass(frozen=True)
class TerminalRecord(TerminalExtent):
    """A wire terminal: the shared extent plus the payload digest."""

    payload_digest: bytes

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.payload_digest) != DIGEST_BYTES:
            raise ManifestError(
                f"terminal {self.slot_id!r}: malformed payload digest"
            )

    def legacy_terminal_id(self, branch: BranchIdentity, profile_id: bytes) -> bytes:
        """Reproduce a v1 assignment ID. It does not bind the scale plane."""
        writer = Writer().text(SCHEMA_ID).digest32(profile_id)
        branch.encode(writer)
        self.encode(writer)
        return digest(_DOMAIN_TERMINAL, writer.bytes)

    def encode(self, writer: Writer) -> None:
        (
            writer.text(self.slot_id)
            .uint(self.clip_exponent_code)
            .uint_seq(self.plane_elements)
            .uint(self.exact_bytes)
            .ratio(self.exact_bpp)
            .digest32(self.payload_digest)
        )

    @classmethod
    def decode(cls, reader: Reader) -> "TerminalRecord":
        return cls(
            slot_id=reader.text(),
            clip_exponent_code=reader.uint(),
            plane_elements=reader.uint_seq(),
            exact_bytes=reader.uint(),
            exact_bpp=reader.ratio(),
            payload_digest=reader.digest32(),
        )


@dataclass(frozen=True)
class Manifest:
    """The closed manifest at the artifact boundary (doc S12)."""

    encoder_profile_id: bytes
    branch: BranchIdentity
    geometry: Geometry
    arrangement: ArrangementMode
    rates: tuple[int, ...]
    planes: tuple[PlaneDescriptor, ...]
    terminals: tuple[TerminalRecord, ...]
    payload_digest: bytes
    # Schema minor 1 (2026-09-01).  ``span`` is the trellis super-symbol
    # length; ``scale_plane`` says how segment 2b decodes.  A minor-0 artifact
    # carries neither and means ``(1, S6B)``, which is what these default to,
    # so every artifact written before the fields existed reads back unchanged
    # -- and ``encode`` writes a minor-0 manifest whenever that is all there is
    # to say, so re-serialising one is byte-identical too.
    span: int = 1
    scale_plane: ScalePlane = ScalePlane(ScalePlaneKind.S6B)
    # Schema minor 2 (2026-09-02).  ``body`` says what the BODY bits are and
    # ``window_bits`` is the window body's state width (0 under TCQ).  Same
    # discipline as minor 1: a TCQ manifest carries neither field and writes
    # at the minor it needed before they existed.
    body: BodyKind = BodyKind.TCQ
    window_bits: int = 0
    # Schema minor 4 (2026-09-02).  ``shard`` is present only on a unit cut
    # out of another with ``slicing.slice_unit``; a whole unit carries None and
    # writes at the minor it needed before the field existed, so every
    # artifact ever written is byte-identical across this bump.
    shard: "ShardOrigin | None" = None
    # Schema minor 5 (2026-09-03).  ``reach`` is the encoder's reach
    # spellings (``ReachParams``) -- present only when a spelling moves bytes
    # (a non-default window seed/spread under a WINDOW body, a non-default
    # row spread under a CHANNEL plane) and bound into the encoder profile
    # id.  A default build carries None and writes at the minor it always
    # did, byte for byte.
    reach: "ReachParams | None" = None
    # Schema minor 6 (2026-09-04).  ``encoder_fixture_id`` is which *encoder*
    # cut the bytes, derived from what it does rather than declared: an
    # encoder change moves bytes at unchanged arguments and an unchanged
    # ``encoder_profile_id``, and nothing else on the artifact can tell two
    # such builds apart (tessera#101).  It is a sibling of the profile id and
    # never an input to it -- the profile id stays input-only, which is the
    # one thing it is for -- so a reader recomputes the profile id exactly as
    # before and reads this alongside it.  ``None`` means
    # ``encoder_identity.UNTAGGED_ENCODER_ID``, the encoder as it stood when
    # the field was added, so every artifact already on disk keeps its bytes
    # and its minor.  This module does not import ``encoder_identity`` (that
    # module encodes, and encoding imports this one); the exporter supplies
    # the value and a test pins the two together.
    encoder_fixture_id: "bytes | None" = None
    # Schema minor 7 (2026-09-05).  ``layout`` is which wire order and which
    # COMPLETION cut the planes use (``planes.PlaneLayout``).  Not a wire
    # field: the header minor implies it -- ``decode`` sets LEGACY below
    # minor 7 and LADDER from it -- and the descriptors' own order and
    # COMPLETION granularity are checked against it, so a manifest cannot
    # claim one layout and carry the other.  Every artifact this tree writes
    # is LADDER; LEGACY is what a minor 0-6 artifact decodes to, and what a
    # test that builds one asks for.
    layout: PlaneLayout = PlaneLayout.LADDER
    # Schema minor 9 (2026-12-13, tessera#2934).  ``shared_alphabet_sha256`` is
    # the sha256 of a WINDOW body's ``2^L`` table when the table is NOT in this
    # artifact: the ALPHABET plane then declares zero elements, and the reader
    # takes the table from a store keyed by this digest (a checkpoint keeps
    # one copy per distinct table in ``shared_alphabet.SIDECAR_NAME``).  Every
    # other plane, and the payload digests, cover the bytes this artifact
    # holds.  ``None`` is the self-contained unit every writer emits by
    # default, at the minor it always had.
    shared_alphabet_sha256: "bytes | None" = None
    scale_grid: str | None = None
    max_span: int | None = None
    body_recipe: str | None = None

    @property
    def folded_e4m3(self) -> bool:
        """The exact E4M3 exponent shifts for E2M1 run from -5 through +6."""
        return self.scale_grid == "po2" and self.max_span <= 11

    @property
    def plane_order(self) -> "tuple[PlaneKind, ...]":
        """This manifest's wire order -- the order its counts are indexed by."""
        return plane_order(
            self.shard is not None and self.shard.has_initial_state, self.layout
        )

    @property
    def window_source(self) -> "str | None":
        """The non-Gaussian WINDOW table source the reach record names, or ``None``."""
        return None if self.reach is None else self.reach.window_source

    @property
    def schema_minor(self) -> int:
        """The lowest schema minor that expresses this manifest.

        Minor 3 (2026-09-02) adds no field: it is the ``CHANNEL`` value of
        the minor-1 scale-plane record, which a minor-1 or minor-2 reader
        cannot resolve, so a manifest carrying it declares the minor that
        can.  Minor 4 (2026-09-02) appends the shard record, and a shard cut
        below row 0 also changes the plane order, so an earlier reader must
        not try.  Minor 5 (2026-09-03) appends the reach record, which an
        earlier reader cannot recompute the profile id without, so a
        manifest carrying one declares the minor that can.  Minor 6
        (2026-09-04) appends the encoder identity, which an earlier reader
        cannot compare across parts or against its own encoder, so a manifest
        carrying one declares the minor that can.  Minor 7 (2026-09-05) adds
        no field either: it is the ``LADDER`` layout -- COMPLETION after the
        scale planes and cut by depth level -- which an earlier reader would
        index by the wrong order, so every manifest in that layout declares
        the minor that can read it.  Minor 8 (2026-09-09, tessera#443) adds
        no field: it is the ``MX`` value of the scale-plane record, which a
        minor-7 reader cannot resolve, so a manifest carrying it declares
        the minor that can; every other manifest keeps the minor it had.
        Minor 9 (2026-12-13, tessera#2934) appends the shared-alphabet
        digest, without which a reader would take the empty ALPHABET plane
        for the table, so a manifest carrying one declares the minor that can.
        Minor 10 declares the table location, scale grid, exponent span and body recipe.
        Minor 11 (2026-12-16) appends the WINDOW table's non-Gaussian source, which an
        earlier reader cannot recompute the profile id without; a Gaussian table keeps
        the minor it had.
        """
        if self.window_source is not None:
            return WINDOW_SOURCE_SCHEMA_MINOR
        if self.scale_grid is not None:
            return SCALE_GRID_SCHEMA_MINOR
        if self.shared_alphabet_sha256 is not None:
            return 9
        if self.scale_plane.kind is ScalePlaneKind.MX:
            return 8
        if self.layout is PlaneLayout.LADDER:
            return 7
        if self.encoder_fixture_id is not None:
            return 6
        if self.reach is not None:
            return 5
        if self.shard is not None:
            return 4
        if self.scale_plane.kind is ScalePlaneKind.CHANNEL:
            return 3
        if self.body is BodyKind.WINDOW:
            return 2
        legacy = self.span == 1 and self.scale_plane.kind is ScalePlaneKind.S6B
        return 0 if legacy else 1

    def __post_init__(self) -> None:
        if self.layout is PlaneLayout.LEGACY and self.scale_plane.kind is ScalePlaneKind.MX:
            raise ManifestError("MX requires LADDER layout. LEGACY ends at schema minor 6.")
        if len(self.encoder_profile_id) != DIGEST_BYTES:
            raise ManifestError("malformed encoder_profile_id")
        if self.encoder_fixture_id is not None and (
            len(self.encoder_fixture_id) != DIGEST_BYTES
        ):
            raise ManifestError("malformed encoder_fixture_id")
        if self.span < 1:
            raise ManifestError(f"span must be positive, got {self.span}")
        if self.body is BodyKind.WINDOW:
            if self.span != 1:
                raise ManifestError(
                    f"a window body has no super-symbols; span must be 1, got {self.span}"
                )
            if not 1 <= self.window_bits <= WINDOW_BITS_MAX:
                raise ManifestError(
                    f"window_bits {self.window_bits} outside 1..{WINDOW_BITS_MAX}"
                )
        elif self.window_bits:
            raise ManifestError("window_bits is only meaningful under a window body")
        if self.window_source is not None and not (
                self.body is BodyKind.WINDOW and self.layout is PlaneLayout.LADDER
                and (self.scale_plane.kind is ScalePlaneKind.CHANNEL or self.reach.window_sigma is not None)):
            raise ManifestError(
                f"reach window_source={self.window_source!r} names the source of a WINDOW table "
                "modelled with a sigma (a CHANNEL plane or window_sigma), in the LADDER layout; this "
                f"manifest is a {self.body.name} body in the {self.layout.name} layout over a "
                f"{self.scale_plane.kind.name} plane with window_sigma {self.reach.window_sigma!r}")
        if self.reach is not None and not (
            (self.body is BodyKind.WINDOW
             and (self.reach.window_seed or self.reach.window_sigma is not None
                  or self.reach.window_source is not None))
            or (self.scale_plane.kind is ScalePlaneKind.CHANNEL
                and self.reach.channel_sigma is not None)
        ):
            raise ManifestError(
                "a reach record binds a spelling that moves bytes -- a "
                "non-default window seed or spread under a WINDOW body, or a "
                "non-default row spread under a CHANNEL plane; this manifest "
                f"carries {self.reach!r} over a {self.body.name} body and a "
                f"{self.scale_plane.kind.name} plane, which binds nothing"
            )
        if len(self.payload_digest) != DIGEST_BYTES:
            raise ManifestError("malformed payload_digest")
        if not self.terminals:
            raise ManifestError("a manifest declares at least one terminal")
        if self.shared_alphabet_sha256 is not None:
            if len(self.shared_alphabet_sha256) != DIGEST_BYTES:
                raise ManifestError("malformed shared_alphabet_sha256")
            if self.body is not BodyKind.WINDOW or self.layout is not PlaneLayout.LADDER:
                raise ManifestError(
                    "only a WINDOW body's table, in the LADDER layout, is a shared ALPHABET; "
                    f"this manifest is a {self.body.name} body in the {self.layout.name} layout")
            alphabet = self.plane(PlaneKind.ALPHABET)
            if alphabet is None or alphabet.element_count:
                raise ManifestError(
                    "a unit whose ALPHABET table is shared keeps an empty ALPHABET plane; "
                    f"this one declares {'none' if alphabet is None else alphabet.element_count}")
        if self.scale_plane.kind is ScalePlaneKind.MX:
            try:
                k = require_mx_scale_group_k(self.geometry.group_weights)
            except GrammarError as exc:
                raise ManifestError(f"geometry.group_weights: {exc}") from exc
            if self.geometry.columns % k or (self.shard and self.shard.col_offset % k):
                raise ManifestError(f"MX columns and shard.col_offset must be multiples of {k}")

        kinds = [plane.kind for plane in self.planes]
        if len(set(kinds)) != len(kinds):
            raise ManifestError("duplicate plane kind in manifest")
        wire = self.plane_order
        order = {kind: index for index, kind in enumerate(wire)}
        if any(kind not in order for kind in kinds):
            stray = [kind.name for kind in kinds if kind not in order]
            raise ManifestError(
                f"plane {stray} has no place in this unit's wire order; an "
                "INITIAL_STATE plane belongs to a shard cut below row 0 and "
                "to nothing else"
            )
        if [order[kind] for kind in kinds] != sorted(order[kind] for kind in kinds):
            raise ManifestError(
                f"planes are not in the {self.layout.name} layout's wire order"
            )
        completion = self.plane(PlaneKind.COMPLETION)
        if completion is not None:
            # The cut and the order are one revision of the wire: a level-cut
            # plane in the legacy order, or a superblock-cut plane in the
            # ladder order, would let the prefix validator accept cuts the
            # bytes do not mean (``wire.pack_levels`` vs ``pack_body``).
            per_level = completion.count_granularity is CountGranularity.PER_LEVEL
            if per_level is not (self.layout is PlaneLayout.LADDER):
                raise ManifestError(
                    f"a COMPLETION plane in the {self.layout.name} layout is "
                    f"cut {'by depth level' if self.layout is PlaneLayout.LADDER else 'by superblock'}; "
                    f"this one declares {completion.count_granularity.name}"
                )
        self._validate_shard(wire)

        if len(self.rates) != self.geometry.columns:
            raise ManifestError(
                f"rate schedule covers {len(self.rates)} columns, geometry "
                f"declares {self.geometry.columns}"
            )
        # ``cap=None``: the rate ceiling belongs to the payload grid, which is
        # committed in ``encoder_profile_id`` and resolved only after this
        # manifest validates.  Asserting TESSERA-4's cap here would refuse
        # every legal rung of every other family; carrying the cap as a second
        # wire field would let it disagree with the grid.  The bound is applied
        # against the real grid at forest rebuild, before any decode.
        validate_rate_schedule(self.rates, self.branch.root, cap=None)
        if self.body is BodyKind.WINDOW and self.window_bits < max(self.rates):
            raise ManifestError(
                f"window_bits {self.window_bits} cannot hold a rate-"
                f"{max(self.rates)} position's bits"
            )
        if not superblock_quota_ok(
            self.rates, self.geometry.superblock_columns, self.branch.root
        ):
            raise ManifestError("a complete superblock violates the rate quota")
        if self.arrangement is ArrangementMode.BRESENHAM:
            canonical = bresenham_rate_schedule(
                self.branch.root, self.geometry.columns, cap=None
            )
            if self.rates != canonical:
                raise ManifestError(
                    "arrangement declares BRESENHAM but the rate vector is not "
                    "the canonical schedule"
                )

        slots = [terminal.slot_id for terminal in self.terminals]
        if len(set(slots)) != len(slots):
            raise ManifestError("duplicate terminal_slot_id")
        sizes = [terminal.exact_bytes for terminal in self.terminals]
        if len(set(sizes)) != len(sizes):
            raise ManifestError(
                "two terminals declare the same exact_bytes: a truncation length "
                "must identify exactly one terminal"
            )
        self._validate_terminal_prefixes()
        if any(v is not None for v in (self.scale_grid, self.max_span, self.body_recipe)):
            self._validate_scale_grid()

    def _validate_scale_grid(self) -> None:
        g, plane = self.geometry, self.scale_plane
        if (self.layout is not PlaneLayout.LADDER or self.body is not BodyKind.WINDOW
                or self.window_bits != E2M1X2_SERVED_WINDOW_BITS or plane.kind is not ScalePlaneKind.LUT):
            raise ManifestError("scale_grid requires LADDER, WINDOW L14 and a LUT scale plane")
        if self.scale_grid not in ("ue4m3", "po2") or self.body_recipe not in ("identity-v1", "shaped-l14"):
            raise ManifestError(f"invalid scale_grid {self.scale_grid!r} or body_recipe {self.body_recipe!r}")
        k = g.half_weights
        if (g.group_weights != scale_group_weights(k) or g.columns % k or g.rows % 2
                or (self.shard is not None and (self.shard.col_offset % k or self.shard.row_offset % 2))):
            raise ManifestError("scale_group_k requires whole K blocks and E2M1 row pairs")
        if type(self.max_span) is not int or not 0 <= self.max_span < len(PO2_LUT):
            raise ManifestError("max_span must be in 0..14")
        if self.scale_grid == "po2":
            ratio = plane.global_scale
            if (any(b not in PO2_LUT for b in plane.table)
                    or any(n & (n - 1) for n in (ratio.numerator, ratio.denominator))):
                raise ManifestError("po2 requires normal E4M3FN powers of two and a power-of-two global scale")
        alphabet = self.plane(PlaneKind.ALPHABET)
        shared = self.shared_alphabet_sha256
        if alphabet is None or alphabet.element_count != (0 if shared else len(IDENTITY_V1)):
            raise ManifestError("minor 10 requires one inline or shared L14 ALPHABET")
        identity_table = (shared or alphabet.content_digest) == IDENTITY_V1_SHA256
        if identity_table != (self.body_recipe == "identity-v1"):
            raise ManifestError("the identity-v1 table and body_recipe disagree")
        if self.body_recipe == "identity-v1":
            if (set(self.rates) != {8} or self.branch.root_q256 != 2048 or self.branch.rotation is not RotationState.NONE
                    or self.reach or k != 32 or self.scale_grid != "po2"
                    or any(p.element_count for p in self.planes if p.kind in
                           (PlaneKind.DIAG_SU, PlaneKind.DIAG_SV, PlaneKind.RELEASE))):
                raise ManifestError("identity-v1 requires the exact untransformed R1024 K32 po2 table")
        for terminal in self.terminals:
            counts = dict(zip(self.plane_order, terminal.plane_elements))
            check_scale_plane_shape(plane.kind, counts.__getitem__, g)

    def _validate_shard(self, wire: "tuple[PlaneKind, ...]") -> None:
        """A shard's geometry, its state plane and its parent must agree.

        The state plane's *width* is checked here against the shard record;
        that the width is the right one for the **body** is checked in
        ``parse_unit_artifact``, after the profile id has resolved the
        convolutional code -- the manifest cannot know the code's memory order,
        for the same reason it defers the rate cap to the payload grid.
        """
        state = self.plane(PlaneKind.INITIAL_STATE)
        if self.shard is None:
            if state is not None:
                raise ManifestError(
                    "an INITIAL_STATE plane without a shard record: nothing "
                    "says which rows of what this state starts"
                )
            return
        shard = self.shard
        if shard.row_offset + self.geometry.rows > shard.parent_rows:
            raise ManifestError(
                f"shard rows [{shard.row_offset}, "
                f"{shard.row_offset + self.geometry.rows}) run past a parent of "
                f"{shard.parent_rows} rows"
            )
        if shard.col_offset + self.geometry.columns > shard.parent_columns:
            raise ManifestError(
                f"shard columns [{shard.col_offset}, "
                f"{shard.col_offset + self.geometry.columns}) run past a parent "
                f"of {shard.parent_columns} columns"
            )
        if not shard.has_initial_state:
            return
        if state is None:
            raise ManifestError(
                f"shard starts at row {shard.row_offset} but declares no "
                "INITIAL_STATE plane; a body replayed from the pinned zero "
                "start would decode to plausible wrong weights"
            )
        if state.element_bits != shard.state_bits:
            raise ManifestError(
                f"the INITIAL_STATE plane is {state.element_bits} bits wide, "
                f"the shard record declares {shard.state_bits}"
            )
        if state.element_count != self.geometry.columns:
            raise ManifestError(
                f"the INITIAL_STATE plane holds {state.element_count} entries "
                f"for {self.geometry.columns} columns: one state per column"
            )
        if self.body is BodyKind.WINDOW and shard.state_bits != self.window_bits:
            raise ManifestError(
                f"a window body's start state is its {self.window_bits}-bit "
                f"window; the shard declares {shard.state_bits}"
            )

    def _validate_terminal_prefixes(self) -> None:
        """Every terminal must be a genuine **prefix** of the plane region.

        Review findings F2 and F8.  The canonical plane order is also the
        truncation order, and `container.parse` hands a matched byte length back
        as that terminal's whole plane region -- so a terminal's declared counts
        are only meaningful if the bytes they describe really are the leading
        bytes of the artifact.  That requires, in canonical order: full planes,
        then at most one partially-present plane, then nothing.

        A terminal shaped (full, empty, full) prices to a real byte count and
        would match a real truncation length, but the bytes at that length are
        not the bytes it describes.  The accountant catches an *over*-claim
        (`footprint.plane_region_bytes`); nothing caught the shape.
        """
        wire = self.plane_order
        extents = [0] * len(wire)
        widths = [0] * len(wire)
        aligns = [1] * len(wire)
        order = {kind: index for index, kind in enumerate(wire)}
        # The quota boundaries a granular plane may be cut at: its running
        # prefix sums, 0 and the full extent included.  ``planes.py`` states
        # the rule -- "the last non-empty plane [is] cut at a granule
        # boundary" -- and nothing enforced it, so a terminal could name
        # a count that falls in the middle of a granule and price it exactly.
        # A WHOLE_PLANE plane has no granule structure and is deliberately not
        # bound: a whole unit's RELEASE counts are respread by the reader.
        boundaries: "dict[int, set[int]]" = {}
        for descriptor in self.planes:
            extents[order[descriptor.kind]] = descriptor.element_count
            widths[order[descriptor.kind]] = descriptor.element_bits
            aligns[order[descriptor.kind]] = descriptor.alignment_bytes
            if descriptor.count_granularity in (
                CountGranularity.PER_SUPERBLOCK,
                CountGranularity.PER_BLOCK,
                CountGranularity.PER_LEVEL,
            ):
                allowed, running = {0}, 0
                for count in descriptor.counts:
                    running += count
                    allowed.add(running)
                boundaries[order[descriptor.kind]] = allowed

        for terminal in self.terminals:
            if len(terminal.plane_elements) != len(wire):
                raise ManifestError(
                    f"terminal {terminal.slot_id!r} counts "
                    f"{len(terminal.plane_elements)} planes, this unit's wire "
                    f"order has {len(wire)}"
                )
            truncated = False
            for index, kind in enumerate(wire):
                count = terminal.plane_elements[index]
                extent = extents[index]
                if count > extent:
                    raise ManifestError(
                        f"terminal {terminal.slot_id!r} claims {count} elements "
                        f"of {kind.name}, which declares only {extent}"
                    )
                if truncated and count:
                    raise ManifestError(
                        f"terminal {terminal.slot_id!r} is not a prefix: "
                        f"{kind.name} carries {count} elements after an earlier "
                        "plane was left incomplete"
                    )
                allowed = boundaries.get(index)
                if allowed is not None and count not in allowed:
                    raise ManifestError(
                        f"terminal {terminal.slot_id!r} cuts {kind.name} at "
                        f"{count} elements, which is not a granule boundary "
                        f"of {sorted(allowed)}"
                    )
                # A cut strictly inside a plane must also end on a byte,
                # whether the plane has granules or not.  A terminal's byte
                # prefix rounds its last plane's bits up to whole bytes
                # (``container.plane_ranges``), and D4 requires the slack bits
                # of that final byte to be zero -- but the bits sharing that
                # byte belong to the plane's *next* element, which is real
                # content.  Such a terminal would verify only while that
                # content happened to be zero (``verify_plane_region``), which
                # is not a legal length, it is a coincidence.  8 is the codec's
                # byte width, the one constant the wire is allowed to have.
                if 0 < count < extent and (count * widths[index]) % 8:
                    raise ManifestError(
                        f"terminal {terminal.slot_id!r} cuts {kind.name} at "
                        f"{count} elements = {count * widths[index]} bits, which "
                        "is not a whole number of bytes: the plane's next "
                        "element's leading bits would share the terminal's "
                        "final byte, where the zero-slack rule (schema D4) "
                        "must hold"
                    )
                # ... and on the descriptor's alignment boundary, for the same
                # reason one byte wider.  ``PlaneDescriptor.byte_length`` rounds
                # a partial extent up to ``alignment_bytes``, and the reader
                # requires those padding bytes to be zero
                # (``container.verify_plane_region``) -- but a cut plane's
                # remaining elements follow its content immediately in the full
                # region, so the bytes that rounding claims as padding are the
                # next element's real content.  Such a terminal reads only
                # while that content happens to be zero, which is not a legal
                # length, it is a coincidence -- and the writer validates only
                # its fullest terminal, so without this refusal it emits an
                # artifact whose own declared rung its parser rejects.
                content = bits_to_bytes(count * widths[index])
                if 0 < count < extent and content % aligns[index]:
                    raise ManifestError(
                        f"terminal {terminal.slot_id!r} cuts {kind.name} at "
                        f"{count} elements = {content} content bytes, which is "
                        f"not on the plane's {aligns[index]}-byte alignment "
                        "boundary: the alignment padding the cut's byte length "
                        "rounds up to would overlap the plane's next element's "
                        "real content, where the zero-padding rule (schema D4) "
                        "must hold"
                    )
                if count < extent:
                    truncated = True

    @property
    def schedule(self) -> RateSchedule:
        """This unit's rate schedule, at the cap the manifest is entitled to.

        ``cap=None`` -- the same deferral ``__post_init__`` applies when it
        calls ``validate_rate_schedule``.  The ceiling belongs to the payload
        grid, which is committed in ``encoder_profile_id`` and resolved only
        after this manifest validates; asserting E2M1's cap of 3 here made the
        property raise on every real E4M3 unit, whose rates run to 5.
        """
        return RateSchedule(rates=self.rates, root=self.branch.root, cap=None)

    def plane(self, kind: PlaneKind) -> PlaneDescriptor | None:
        for descriptor in self.planes:
            if descriptor.kind is kind:
                return descriptor
        return None

    def terminal_ids(self, *, version: int = 2) -> dict[str, bytes]:
        """Bind the selected slot to all canonical fields, including the implied layout."""
        if version == 1:
            return {t.slot_id: t.legacy_terminal_id(self.branch, self.encoder_profile_id)
                    for t in self.terminals}
        if version != 2:
            raise ManifestError(f"unknown terminal identity version {version}")
        manifest = self.manifest_digest()
        return {t.slot_id: digest(_DOMAIN_TERMINAL + "/v2", Writer().uint(self.schema_minor)
                                  .digest32(manifest).text(t.slot_id).bytes)
                for t in self.terminals}

    def encode(self, schema_minor: "int | None" = None) -> bytes:
        """Canonical bytes.  ``schema_minor`` defaults to the lowest that fits.

        Asking for minor 0 on a manifest that needs minor 1 is refused rather
        than silently dropping the fields: a reader given those bytes would
        decode a span-2 body as span 1 and produce plausible garbage.
        """
        minor = self.schema_minor if schema_minor is None else schema_minor
        if minor > WINDOW_SOURCE_SCHEMA_MINOR:
            raise ManifestError(f"unsupported schema minor {minor}")
        if minor >= 7 and self.layout is PlaneLayout.LEGACY:
            raise ManifestError(f"schema minor {minor} requires LADDER layout, got LEGACY")
        if minor < self.schema_minor:
            raise ManifestError(
                f"schema minor {minor} cannot express a {self.body.name} body at "
                f"span {self.span} with a {self.scale_plane.kind.name} scale "
                f"plane"
                + (" on a shard" if self.shard is not None else "")
                + f" in the {self.layout.name} plane layout"
                + f"; needs minor {self.schema_minor}"
            )
        writer = Writer()
        writer.text(SCHEMA_ID).digest32(self.encoder_profile_id)
        self.branch.encode(writer)
        self.geometry.encode(writer)
        writer.uint(int(self.arrangement))
        # A Bresenham arrangement is regenerable, so it is not stored twice.
        if self.arrangement is ArrangementMode.STORED:
            writer.uint_seq(self.rates)
        writer.uint(len(self.planes))
        for descriptor in self.planes:
            descriptor.encode(writer)
        writer.uint(len(self.terminals))
        for terminal in self.terminals:
            terminal.encode(writer)
        writer.digest32(self.payload_digest)
        if minor >= 1:
            writer.uint(self.span)
            self.scale_plane.encode(writer)
        if minor >= 2:
            writer.uint(int(self.body)).uint(self.window_bits)
        if minor >= 4:
            writer.bool(self.shard is not None)
            if self.shard is not None:
                self.shard.encode(writer)
        if minor >= 5:
            writer.bool(self.reach is not None)
            if self.reach is not None:
                self.reach.encode(writer)
        if minor >= 6:
            # Presence-flagged like the reach record, and for the same
            # forward reason: a later minor may write its own field while
            # this one is absent, and a reader at that minor still has to
            # know how many bytes to step over.
            writer.bool(self.encoder_fixture_id is not None)
            if self.encoder_fixture_id is not None:
                writer.digest32(self.encoder_fixture_id)
        if minor >= SCALE_GRID_SCHEMA_MINOR:
            # Minor 10 exists for its scale grid and minor 11 for its source; each
            # flags the fields it may write without.
            field = "scale_grid" if minor == SCALE_GRID_SCHEMA_MINOR else "window_source"
            if getattr(self, field) is None:
                raise ManifestError(f"schema minor {minor} requires {field}")
            writer.bool(self.shared_alphabet_sha256 is not None)
            if self.shared_alphabet_sha256 is not None:
                writer.digest32(self.shared_alphabet_sha256)
            if minor == WINDOW_SOURCE_SCHEMA_MINOR:
                writer.bool(self.scale_grid is not None)
            if self.scale_grid is not None:
                writer.text(self.scale_grid).uint(self.max_span).text(self.body_recipe)
            if minor == WINDOW_SOURCE_SCHEMA_MINOR:
                writer.text(self.window_source)
        elif minor == 9:
            # Unflagged: the digest is minor 9's only reason to exist, so a
            # minor-9 manifest without one cannot be written or read.
            if self.shared_alphabet_sha256 is None:
                raise ManifestError(
                    f"schema minor {minor} carries a shared_alphabet_sha256; this manifest has none")
            writer.digest32(self.shared_alphabet_sha256)
        return writer.bytes

    @classmethod
    def decode(cls, data: bytes, schema_minor: int = 0) -> "Manifest":
        """Parse canonical bytes written at ``schema_minor``.

        The minor is the container header's, not something the manifest can
        discover about itself: the minor-1 fields follow the payload digest
        and the minor-2 fields follow those, so a reader stopping early would
        leave trailing bytes, which ``finish`` refuses.  The default is 0
        because that is what every caller that predates the field means.
        """
        reader = Reader(data)
        schema = reader.text()
        if schema != SCHEMA_ID:
            raise ManifestError(f"foreign schema id {schema!r}")
        profile_id = reader.digest32()
        branch = BranchIdentity.decode(reader)
        geometry = Geometry.decode(reader)
        arrangement = reader.enum(ArrangementMode)
        if arrangement is ArrangementMode.STORED:
            rates = reader.uint_seq()
        else:
            # cap=None for the same reason as in __post_init__: the rate
            # ceiling lives on the payload grid, which this parser has not yet
            # resolved.  The schedule itself is cap-independent -- Bresenham
            # only ever mixes the two rates bracketing the root -- so deferring
            # the bound changes which artifacts are *accepted here*, never
            # which schedule is reconstructed.
            rates = bresenham_rate_schedule(
                branch.root, geometry.columns, cap=None
            )
        planes = tuple(
            PlaneDescriptor.decode(reader) for _ in range(reader.uint())
        )
        terminals = tuple(
            TerminalRecord.decode(reader) for _ in range(reader.uint())
        )
        payload_digest = reader.digest32()
        span, scale_plane = 1, ScalePlane(ScalePlaneKind.S6B)
        body, window_bits = BodyKind.TCQ, 0
        if schema_minor >= 1:
            span = reader.uint()
            scale_plane = ScalePlane.decode(reader)
            if scale_plane.kind is ScalePlaneKind.CHANNEL and schema_minor < 3:
                raise ManifestError(
                    f"a CHANNEL scale plane needs schema minor 3; the header says {schema_minor}"
                )
            if scale_plane.kind is ScalePlaneKind.MX and schema_minor < 8:
                raise ManifestError(
                    f"an MX scale plane needs schema minor 8; the header says {schema_minor}"
                )
        if schema_minor >= 2:
            body = reader.enum(BodyKind)
            window_bits = reader.uint()
        shard = None
        if schema_minor >= 4:
            if reader.bool():
                shard = ShardOrigin.decode(reader)
        reach = None
        if schema_minor >= 5:
            if reader.bool():
                reach = ReachParams.decode(reader)
        # Absent means the encoder as it stood when the field was added: every
        # artifact written before minor 6 was cut by it, by construction.
        encoder_fixture_id = None
        if schema_minor >= 6:
            if reader.bool():
                encoder_fixture_id = reader.digest32()
        # Minor 7 writes no field: the header minor *is* the layout, and the
        # descriptor order and COMPLETION granularity are held to it in
        # ``__post_init__``.
        layout = PlaneLayout.LADDER if schema_minor >= 7 else PlaneLayout.LEGACY
        scale_grid = max_span = body_recipe = None
        shared_alphabet_sha256 = reader.digest32() if schema_minor == 9 else None
        if schema_minor > WINDOW_SOURCE_SCHEMA_MINOR:
            raise ManifestError(f"unsupported schema minor {schema_minor}")
        if schema_minor >= SCALE_GRID_SCHEMA_MINOR:
            shared_alphabet_sha256 = reader.digest32() if reader.bool() else None
            if schema_minor == SCALE_GRID_SCHEMA_MINOR or reader.bool():
                scale_grid, max_span, body_recipe = reader.text(), reader.uint(), reader.text()
        if schema_minor == WINDOW_SOURCE_SCHEMA_MINOR:
            if reach is None:
                raise ManifestError("schema minor 11 names a window_source in the reach record; this one has none")
            # ``ReachParams`` refuses a Gaussian, non-canonical or auto source.
            reach = replace(reach, window_source=reader.text())
        reader.finish()
        return cls(
            encoder_profile_id=profile_id,
            branch=branch,
            geometry=geometry,
            arrangement=arrangement,
            rates=rates,
            planes=planes,
            terminals=terminals,
            payload_digest=payload_digest,
            span=span,
            scale_plane=scale_plane,
            body=body,
            window_bits=window_bits,
            shard=shard,
            reach=reach,
            encoder_fixture_id=encoder_fixture_id,
            layout=layout,
            shared_alphabet_sha256=shared_alphabet_sha256,
            scale_grid=scale_grid, max_span=max_span, body_recipe=body_recipe,
        )

    def manifest_digest(self) -> bytes:
        return digest(_DOMAIN_MANIFEST, self.encode())


def check_scale_plane_shape(plane_kind: ScalePlaneKind, elements, geometry) -> None:
    """The terminal's scale-plane shape rules, before any value is read.

    The reader (``unit_codec``) and the rank-span planner (``tp_byte_slices``)
    both call this, before either reads a plane byte.

    Refuses a plane whose declared counts disagree with its kind: a LUT or
    CHANNEL plane carries no SCALE_BASE, a CHANNEL plane carries no
    SCALE_REFINE and no DIAG_SU, and its DIAG_SV holds exactly one word per
    output row. An MX plane carries no SCALE_REFINE and no diagonals.
    """
    rows = geometry.rows
    n_base, n_refine = elements(PlaneKind.SCALE_BASE), elements(PlaneKind.SCALE_REFINE)
    if plane_kind is ScalePlaneKind.CHANNEL:
        if n_base or n_refine:
            raise GrammarError(
                "a CHANNEL scale plane carries no block-scale planes; the terminal "
                f"declares {n_base} base and {n_refine} refinement elements"
            )
        if elements(PlaneKind.DIAG_SU):
            raise GrammarError(
                "a CHANNEL scale plane's row field is DIAG_SV alone; the terminal "
                f"declares {elements(PlaneKind.DIAG_SU)} DIAG_SU elements"
            )
        if elements(PlaneKind.DIAG_SV) != rows:
            raise GrammarError(
                f"a CHANNEL scale plane holds one word per output row; the terminal "
                f"declares {elements(PlaneKind.DIAG_SV)} for {rows} rows"
            )
    elif plane_kind is ScalePlaneKind.MX:
        if n_refine:
            raise GrammarError(
                "an MX scale plane carries no SCALE_REFINE plane; the terminal "
                f"declares {n_refine} refinement elements"
            )
        if elements(PlaneKind.DIAG_SU) or elements(PlaneKind.DIAG_SV):
            raise GrammarError(
                "an MX scale plane carries no DIAG_SU/DIAG_SV planes; the terminal "
                f"declares {elements(PlaneKind.DIAG_SU)}/{elements(PlaneKind.DIAG_SV)}"
            )
        want = geometry.positions // geometry.group_weights
        if n_base != want:
            raise GrammarError(
                f"an MX scale plane holds one E8M0 word per {geometry.group_weights} "
                f"weights: the terminal declares {n_base} for {want} blocks"
            )
    elif plane_kind is ScalePlaneKind.LUT:
        if n_base:
            raise GrammarError(
                f"a LUT scale plane carries no SCALE_BASE plane; the terminal "
                f"declares {n_base} base elements"
            )
        halves = geometry.positions // geometry.half_weights
        if n_refine != halves:
            raise GrammarError(f"SCALE_REFINE declares {n_refine} LUT indices for {halves} scale groups")
