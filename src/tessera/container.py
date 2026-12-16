"""The Tessera container: header, manifest, plane region (doc S9).

Layout, little-endian:

===== ====== =========================================================
off   size   field
===== ====== =========================================================
0     8      magic ``\\x89TESSERA``
8     2      schema major
10    2      schema minor
12    4      header bytes (== 24)
16    4      manifest bytes
20    4      plane-region bytes
24    ...    canonical manifest
...   ...    plane region
===== ====== =========================================================

Schema 1a decision D7 -- the magic's leading ``0x89`` (the PNG trick) has the
high bit set, so a Tessera artifact is never valid ASCII or UTF-8 at byte 0.
The legacy ``TCQ_*`` name grammar is a pure-ASCII text language, so the two
languages are disjoint *by construction* rather than by a lookup table, and the
legacy two-tuple parser cannot silently accept a Tessera artifact.

Truncation is fail-closed: a byte length that does not match a declared
terminal's plane-region size is rejected.  Granule-boundary truncations within
a plane -- a superblock of BODY, a depth level of COMPLETION since minor 7 --
are legal and enumerate their own ``terminal_id``; arbitrary interleaved
byte-prefixes are not terminals.

The ladder that makes a *shorter* length legal is the writer's to declare, and
``unit_artifact.build_unit_artifact`` declares one terminal: an encoded unit
has exactly one legal length, and every truncation of one is refused here.
Since minor 7 the wire *can* carry a ladder on an encode -- the plane order
and the COMPLETION cut that refused one are the schema's §3c history
(tessera#144) -- and whether a writer declares one is the writer's decision,
not this module's.  Multi-terminal artifacts are laid out directly in the
tests.
"""

from __future__ import annotations

import hashlib
import struct
import threading
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from weakref import WeakKeyDictionary

from .errors import PlaneLayoutError, SchemaError, TruncationError
from .footprint import account_terminal, plane_region_bytes
from .exact import bits_to_bytes
from .manifest import Manifest, SCALE_GRID_SCHEMA_MINOR, TerminalRecord, WINDOW_SOURCE_SCHEMA_MINOR, lut_span
from .planes import BitOrder, PlaneDescriptor, PlaneKind

__all__ = [
    "MAGIC",
    "HEADER_BYTES",
    "SCHEMA_MAJOR",
    "SCHEMA_MINOR",
    "MX_SCHEMA_MINOR",
    "SHARED_ALPHABET_SCHEMA_MINOR",
    "SCALE_GRID_SCHEMA_MINOR",
    "WINDOW_SOURCE_SCHEMA_MINOR",
    "SHARED_ALPHABET_SCHEMA_MINORS",
    "SCHEMA_MINORS_READ",
    "serialize",
    "parse",
    "parse_head",
    "ParsedArtifact",
    "ObservedWire",
    "ParsedHead",
    "plane_ranges",
    "verify_plane_region",
]

MAGIC = b"\x89TESSERA"
HEADER_BYTES = 24
SCHEMA_MAJOR = 1
#: Minor 1 (2026-09-01) appends the trellis span and the scale-plane record to
#: the manifest.  ``serialize`` writes the lowest minor a manifest needs, so a
#: span-1 S6b unit is still a minor-0 artifact byte for byte; ``parse`` reads
#: both.  A minor bump, not a major one, because the plane region's grammar is
#: unchanged and every minor-0 artifact means exactly what it meant.
#: Minor 2 (2026-09-02) appends the body kind and the window width after the
#: minor-1 fields.  A TCQ manifest still writes at minor 0 or 1, so every
#: artifact written before either bump is byte-identical; the plane grammar is
#: unchanged (the window body's table travels on the ALPHABET plane).
#: Minor 3 (2026-09-02) adds no manifest field: it is the CHANNEL value of the
#: minor-1 scale-plane record (one scale per output row on the DIAG_SV plane),
#: which earlier readers cannot resolve, so a manifest carrying it declares
#: the minor that can.  Every S6b/LUT artifact keeps the minor it had.
#: Minor 4 (2026-09-02) appends the shard record -- where a unit sits inside
#: the unit it was cut from (``slicing.slice_unit``) -- and, for a shard cut
#: below row 0, adds the INITIAL_STATE plane to the wire order ahead of BODY.
#: A whole unit carries no shard record and writes at the minor it always did,
#: so every artifact written before this bump is byte-identical.
#: Minor 5 (2026-09-03) appends the reach record -- the encoder's window
#: seed/spread and row spread (``manifest.ReachParams``) -- after the shard
#: section, present only when a spelling moves bytes, and bound into the
#: encoder profile id.  A default build carries no record and writes at the
#: minor it always did, so every default artifact is byte-identical; a reader
#: takes the record off the manifest and recomputes the digest with it, so a
#: manifest whose reach disagrees with the profile fails closed at the digest
#: search like every earlier identity field.
#: Minor 6 (2026-09-04) appends the encoder identity -- which *encoder* cut the
#: bytes, derived from a fixture encode rather than declared by anyone
#: (``encoder_identity``, tessera#101) -- after the reach section, present only
#: when the encoder differs from the one the field was born against.  A build
#: by that encoder carries no identity and writes at the minor it always did,
#: so every artifact on disk is byte-identical; unlike the earlier fields this
#: one is *not* bound into ``encoder_profile_id``, which stays input-only by
#: decision, so a reader recomputes the profile id exactly as before.
#: Minor 7 (2026-09-05) adds no manifest field: it is the ``LADDER`` plane
#: layout (``planes.PlaneLayout``) -- COMPLETION moves behind the scale planes
#: to sit ahead of RELEASE only, and is cut by depth level rather than by
#: superblock -- so a shallower completion rung is a byte prefix of the plane
#: and every plane a decode needs precedes the cut (tessera#144).  An earlier
#: reader would index the count array by the wrong order, so a manifest in
#: that layout declares minor 7, which no earlier reader accepts.  Unlike
#: every minor before it this one moves the *writer* for every artifact: the
#: encoder is unchanged, but the descriptor order and the terminal's count
#: array are not, so every fresh artifact is minor 7 and the encoder identity
#: moves with them.  The plane *region* of a unit today's recipe table writes
#: is byte-identical (its COMPLETION plane is empty).  Minors 0-6 read exactly
#: as before through ``PlaneLayout.LEGACY``.
#: Minor 8 (2026-09-09, tessera#443) adds no manifest field: it is the ``MX``
#: value of the minor-1 scale-plane record -- one E8M0 word per 32 weights on
#: SCALE_BASE and no other scale plane, the OCP MXFP8 block layout -- which a
#: minor-7 reader cannot resolve, so a manifest carrying it declares the minor
#: that can. Standalone recipes use minor 7 unless they select MX.
#: Minor 9 (2026-12-13, tessera#2934) appends ``shared_alphabet_sha256``: a
#: WINDOW unit whose ``2^L`` table lives once per checkpoint
#: (``shared_alphabet``) and not in the unit, whose ALPHABET plane is then
#: empty. Serving exports share every WINDOW table. Standalone units
#: keep their own tables and need no checkpoint sidecar.
#: Minor 10 declares the E2M1x2 L14 scale grid, exponent span and body recipe.
#: Minor 11 (2026-12-16) appends the concrete non-Gaussian source a WINDOW table
#: was modelled on (``ReachParams.window_source``), bound into the profile id.
#: A Gaussian table writes none and keeps its minor, so every earlier artifact
#: is byte-identical. Minors 9-11 may name a shared table, so a checkpoint
#: that declares one of them may carry a sidecar.
SCHEMA_MINOR = 7
MX_SCHEMA_MINOR = 8
SHARED_ALPHABET_SCHEMA_MINOR = 9
SHARED_ALPHABET_SCHEMA_MINORS = (SHARED_ALPHABET_SCHEMA_MINOR, SCALE_GRID_SCHEMA_MINOR, WINDOW_SOURCE_SCHEMA_MINOR)
SCHEMA_MINORS_READ = tuple(range(WINDOW_SOURCE_SCHEMA_MINOR + 1))

_HEADER = struct.Struct("<8sHHIII")


def serialize(manifest: Manifest, plane_region: bytes, *, verify_digests: bool = False) -> bytes:
    """Emit a full (untruncated) Tessera artifact.

    The accounting, layout and canonicality checks always run.  The digests
    are compared only with ``verify_digests=True``: the builder took each one
    over these same bytes, and every reader (``parse``) hashes them again
    before it trusts them, so a default write hashes nothing (tessera#3160).
    """
    minor = manifest.schema_minor
    manifest_bytes = manifest.encode(minor)
    digest = hashlib.sha256(plane_region).digest() if verify_digests else None
    if verify_digests and digest != manifest.payload_digest:
        raise SchemaError(
            "payload_digest does not match the supplied plane region"
        )
    full = max(manifest.terminals, key=lambda terminal: terminal.exact_bytes)
    # ``side_bytes`` is the artifact's non-plane-region bytes -- header plus
    # manifest -- and it is the same quantity here as in ``parse``, which
    # passes exactly this.  It used to pass 0, so the one ``wire_bpp`` formula
    # in ``footprint`` reported two different numbers for one artifact
    # depending on which side computed it (23/4 at write, 543/64 at read, on
    # an 8x256 toy).  Both reports are discarded and no byte moved -- but a
    # bpp figure that means one thing to the writer and another to the reader
    # is exactly the kind of number that gets quoted.
    account_terminal(
        manifest,
        full,
        side_bytes=HEADER_BYTES + len(manifest_bytes),
        physical_bytes=len(plane_region),
    )
    # The digest just computed IS the one ``verify_plane_region`` would
    # compute over these same immutable bytes: reuse it, never re-hash.
    _verify_plane_region(manifest, full, plane_region, digest, digests=verify_digests)
    header = _HEADER.pack(
        MAGIC,
        SCHEMA_MAJOR,
        minor,
        HEADER_BYTES,
        len(manifest_bytes),
        len(plane_region),
    )
    return header + manifest_bytes + plane_region


def plane_ranges(
    manifest: Manifest, terminal: TerminalRecord
) -> "list[tuple[PlaneDescriptor, int, int, int]]":
    """`(descriptor, offset, content_bytes, total_bytes)` per plane, in order.

    The unit's wire order is the byte order, so a terminal's region is the
    concatenation of each plane's truncated extent.  `content_bytes` excludes
    alignment padding; `total_bytes` includes it.
    """
    order = {kind: index for index, kind in enumerate(manifest.plane_order)}
    ranges, offset = [], 0
    # No ``Storage.REFERENCE`` skip: the descriptor cannot hold that storage
    # (``planes.PlaneDescriptor.__post_init__``), so skipping it here would
    # claim the container supports a plane it can never be handed -- and the
    # skip silently produced the offsets for a *different* region if it ever
    # had been.
    for descriptor in manifest.planes:
        count = terminal.plane_elements[order[descriptor.kind]]
        total = descriptor.byte_length(count)
        content = bits_to_bytes(count * descriptor.element_bits)
        ranges.append((descriptor, offset, content, total))
        offset += total
    return ranges


#: Regions at least this large have their per-plane checks (including the
#: content digests) run on one short-lived worker thread while the whole-region
#: payload digest is computed on the calling thread.  The checks, their order
#: of precedence and every message are unchanged -- only their wall time
#: overlaps, and the payload digest is still compared before any per-plane
#: failure is raised.  ``hashlib`` releases the GIL for buffers this size, so
#: the two SHA-256 streams actually run at once.  A loader profile showed the
#: two passes as 4.4 s of a 15 s wire (loader-memory/FIRST-CAUSE-throughput.md).
_PARALLEL_DIGEST_MIN_BYTES = 1 << 20


def verify_plane_region(
    manifest: Manifest, terminal: TerminalRecord, plane_region: bytes
) -> bytes:
    """Check every integrity claim the manifest makes about these bytes.

    Three claims, none of which was checked before this review:

    * the terminal's own `payload_digest` over its whole byte prefix, which is
      the only integrity a *truncated* artifact has (F9);
    * each fully-present plane's `content_digest` (F1);
    * that alignment padding is zero, so the encoding is canonical and the
      slack is not a covert channel (F4).

    Returns the region's sha256, so a caller that also holds the manifest's
    whole-artifact digest compares against it without hashing the region a
    second time (tessera#503).
    """
    return _verify_plane_region(manifest, terminal, plane_region, None)


def _verify_plane_region(
    manifest: Manifest,
    terminal: TerminalRecord,
    plane_region: bytes,
    digest: "bytes | None",
    *,
    digests: bool = True,
) -> "bytes | None":
    """``verify_plane_region``'s body.  ``digest`` is the region's sha256 when
    the caller computed it over these same bytes in the same call
    (``serialize``); ``None`` hashes here, which is what every reader does.
    ``digests=False`` runs every other check, hashes nothing and returns
    ``None``: only ``serialize`` passes it."""
    region = memoryview(plane_region)
    order = {kind: index for index, kind in enumerate(manifest.plane_order)}
    failure: dict = {}

    def _verify_planes() -> None:
        # ``plane_ranges`` is evaluated inside here on purpose: a malformed
        # manifest/terminal must not raise before the payload digest has been
        # compared, and anything it raises is held until the caller has run
        # that comparison -- the original precedence, verbatim.
        try:
            ranges = list(plane_ranges(manifest, terminal))
            for descriptor, offset, content, total in ranges:
                chunk = region[offset:offset + total]
                if len(chunk) != total:
                    raise TruncationError(
                        f"{descriptor.kind.name}: region holds {len(chunk)} of {total} bytes"
                    )
                if any(chunk[content:]):
                    raise PlaneLayoutError(
                        f"{descriptor.kind.name}: non-zero alignment padding; the "
                        "encoding must be canonical"
                    )
                # Sub-byte slack too: a 1-bit plane whose count is not a multiple of 8
                # leaves pad bits inside the final content byte.  MSB-first packing puts
                # them in the low bits.  Unconstrained, they are the same canonicality
                # hole as the alignment bytes above, one byte earlier.
                #
                # The low-bit mask is only correct for MSB-first packing, and it is
                # unconditional.  ``PlaneDescriptor`` now refuses to hold any other bit
                # order (see ``planes.py``), so this cannot be reached -- it is kept as
                # the local statement of what the mask below assumes, because a future
                # bit order would have to change this line and would otherwise pass a
                # verifier that was silently checking the wrong end of the byte.
                if descriptor.bit_order is not BitOrder.MSB_FIRST:
                    raise PlaneLayoutError(
                        f"{descriptor.kind.name}: pad-bit canonicality is defined for "
                        f"MSB-first packing only, not {descriptor.bit_order.name}"
                    )
                bits = terminal.plane_elements[
                    order[descriptor.kind]
                ] * descriptor.element_bits
                slack = (-bits) % 8
                if slack and content:
                    if chunk[content - 1] & ((1 << slack) - 1):
                        raise PlaneLayoutError(
                            f"{descriptor.kind.name}: non-zero pad bits in the final "
                            "content byte; the encoding must be canonical"
                        )
                if manifest.scale_grid is not None and descriptor.kind is PlaneKind.SCALE_REFINE:
                    span = lut_span(manifest.scale_plane.table, chunk[:content])
                    if span != manifest.max_span:
                        raise SchemaError(f"max_span {manifest.max_span} disagrees with SCALE_REFINE span {span}")
                count = terminal.plane_elements[order[descriptor.kind]]
                if digests and count == descriptor.element_count:
                    if hashlib.sha256(chunk).digest() != descriptor.content_digest:
                        raise SchemaError(
                            f"{descriptor.kind.name}: bytes do not match the plane's "
                            "declared content digest"
                        )
        except BaseException as exc:  # noqa: BLE001 -- re-raised on the caller
            failure["error"] = exc

    worker = None
    payload_ok = not digests
    try:
        if digests and digest is None and len(plane_region) >= _PARALLEL_DIGEST_MIN_BYTES:
            worker = threading.Thread(target=_verify_planes, daemon=True)
            worker.start()
        if digests and digest is None:
            digest = hashlib.sha256(region).digest()
        payload_ok = payload_ok or digest == terminal.payload_digest
    finally:
        # Unconditional: a failure in the caller's own hash (MemoryError, an
        # interrupt) must not leave the worker running.  No check moves; the
        # payload comparison below still runs before any plane-level error is
        # re-raised.
        if worker is not None:
            worker.join()
    if not payload_ok:
        raise SchemaError(
            f"terminal {terminal.slot_id!r}: plane-region bytes do not match "
            "the declared payload digest"
        )
    if worker is None:
        _verify_planes()
    if "error" in failure:
        raise failure["error"]
    return digest


@dataclass(frozen=True)
class ParsedArtifact:
    manifest: Manifest
    terminal: TerminalRecord
    plane_region: bytes
    side_bytes: int

    @property
    def terminal_id(self) -> bytes:
        return self.manifest.terminal_ids()[self.terminal.slot_id]


@dataclass(frozen=True)
class ParsedHead:
    """The header and manifest of an artifact, read without its plane region.

    ``region_offset`` is the byte where the plane region starts and
    ``region_bytes`` is the size the header declares for it.  A reader that
    fetches byte ranges (``tessera.tp_byte_slices``) needs these facts before
    it reads any plane byte.
    """

    manifest: Manifest
    schema_minor: int
    region_offset: int
    region_bytes: int


def parse_head(data: bytes) -> ParsedHead:
    """Parse the header and the manifest from a prefix of an artifact, fail-closed.

    ``data`` holds at least the header and the manifest; plane bytes after
    them are ignored.  This checks no plane digest: ``parse`` does that over
    the whole region.
    """
    if len(data) < HEADER_BYTES:
        raise SchemaError(f"artifact shorter than a {HEADER_BYTES}-byte header")
    magic, major, minor, header_bytes, manifest_bytes, region_bytes = _HEADER.unpack(
        data[:HEADER_BYTES]
    )
    if magic != MAGIC:
        raise SchemaError(f"foreign magic {magic!r}: not a Tessera artifact")
    if header_bytes != HEADER_BYTES:
        raise SchemaError(f"declared header size {header_bytes} != {HEADER_BYTES}")
    if major != SCHEMA_MAJOR or minor not in SCHEMA_MINORS_READ:
        raise SchemaError(f"unsupported schema version {major}.{minor}")

    manifest_end = HEADER_BYTES + manifest_bytes
    if len(data) < manifest_end:
        raise SchemaError("truncated manifest: the manifest is never truncatable")
    manifest = Manifest.decode(data[HEADER_BYTES:manifest_end], schema_minor=minor)
    if manifest.schema_minor > minor:
        raise SchemaError(
            f"header declares schema minor {minor} but the manifest needs "
            f"{manifest.schema_minor}"
        )
    return ParsedHead(manifest, minor, manifest_end, region_bytes)


def parse(data: bytes) -> ParsedArtifact:
    """Parse an artifact from **bytes only**, fail-closed.

    The payload digests are always checked.  There used to be a
    `verify_payload_digest=False` that turned off every plane digest and the
    padding-canonicality check together; nothing ever passed it, and an off
    switch on a fail-closed parser is a way for one caller to read bytes no
    other reader would accept.  A legal truncation is still not a digest
    failure: it necessarily has a different payload digest, so the whole-
    artifact digest is compared only when the plane region is complete.
    """
    head = parse_head(data)
    manifest, region_bytes = head.manifest, head.region_bytes
    manifest_end = head.region_offset
    plane_region = data[manifest_end:]
    if len(plane_region) != region_bytes:
        # A legal truncation shortens the region; the header still declares the
        # full size, so this is expected and is resolved against the terminals.
        if len(plane_region) > region_bytes:
            raise SchemaError("plane region longer than the header declares")

    matches = [
        terminal
        for terminal in manifest.terminals
        if terminal.exact_bytes == len(plane_region)
    ]
    if not matches:
        legal = sorted(t.exact_bytes for t in manifest.terminals)
        raise TruncationError(
            f"{len(plane_region)} plane-region bytes match no declared terminal; "
            f"legal terminal sizes are {legal}. Arbitrary byte-prefixes are not "
            "terminals (doc S9)."
        )
    terminal = matches[0]

    side_bytes = manifest_end
    account_terminal(
        manifest, terminal, side_bytes=side_bytes, physical_bytes=len(plane_region)
    )

    # One sha256 over the region serves both comparisons: the region is the
    # bulk of every wire, and hashing it twice was a second full pass over
    # hundreds of megabytes on a routed load (tessera#503).
    digest = verify_plane_region(manifest, terminal, plane_region)
    if len(plane_region) == region_bytes:
        if digest != manifest.payload_digest:
            raise SchemaError("payload digest mismatch on a complete artifact")

    return ParsedArtifact(
        manifest=manifest,
        terminal=terminal,
        plane_region=plane_region,
        side_bytes=side_bytes,
    )


def _copy_checked_artifact(artifact: ParsedArtifact, *, region=None) -> ParsedArtifact:
    # Fraction reuses its instance in deepcopy. Copy its two wire fields so
    # public metadata cannot expose the ratios kept by the verifier.
    ratios = (artifact.manifest.scale_plane.global_scale, *(t.exact_bpp for t in artifact.manifest.terminals))
    memo = {id(value): Fraction(value.numerator, value.denominator) for value in ratios}
    memo[id(artifact.plane_region)] = artifact.plane_region[:] if region is None else region
    return deepcopy(artifact, memo)


def _observed_wire_reader():
    bindings = WeakKeyDictionary()

    class ObservedWire:
        """Compute SHA-256 at most once, on first use, for this exact immutable bytes object.

        The first artifact read verifies the container. Only the parser can
        supply its private metadata. The digest alone proves no decode result.
        """

        __slots__ = ("__weakref__",)

        def __init_subclass__(cls):
            raise TypeError("observed wire does not support subclasses")

        def __new__(cls, blob: bytes) -> ObservedWire:
            if type(blob) is not bytes:
                raise TypeError("observed wire requires an immutable bytes object")
            observation = super().__new__(cls)
            lock = threading.Lock()
            checked = digest = None

            def artifact():
                nonlocal checked
                with lock:
                    if checked is None:
                        parsed = parse(blob)
                        # Keep a read-only view to avoid retaining a second payload.
                        region = memoryview(blob)[parsed.side_bytes:]
                        checked = _copy_checked_artifact(parsed, region=region)
                        return parsed
                return _copy_checked_artifact(checked)

            def sha256():
                # Lazy: the encoder's own verify makes one per unit, and most
                # never read the digest (tessera#3160).
                nonlocal digest
                with lock:
                    if digest is None:
                        digest = hashlib.sha256(blob).hexdigest()
                    return digest

            bindings[observation] = (blob, sha256, artifact)
            return observation

        @property
        def sha256(self) -> str:
            return bindings[self][1]()

    def bound(blob, observation):
        binding = bindings.get(observation) if type(observation) is ObservedWire else None
        if binding is None or binding[0] is not blob:
            raise ValueError("observed wire does not bind this bytes object")
        return binding

    def observed_digest(blob: bytes, observation: ObservedWire) -> str:
        return bound(blob, observation)[1]()

    def observed_artifact(blob: bytes, observation: ObservedWire) -> ParsedArtifact:
        return bound(blob, observation)[2]()

    return ObservedWire, observed_digest, observed_artifact


ObservedWire, _observed_digest, _observed_artifact = _observed_wire_reader()
