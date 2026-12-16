"""MCW1 v1.4: the E8-ModCarry row-gather container (Council-Fable ``WIRE.md`` v1.4).

Standard library only. This module owns the byte formulas, the 256-byte header,
the fail-closed parser, the packer and the ``O(1)`` row slicer.
``tessera.mcw1`` owns the E8 codec. Integers are little-endian. Each plane
starts on a 256-byte boundary, and the bytes between planes are zero::

    header        256 B             magic, version 1.4, flags, N, D, k, kind, had = 0,
                                    ntile, row strides, 2-band block, plane offsets
    scales        2N                FP16, one per row
    labels        P + 16            4k-bit block labels; each row is 4*ceil(D*k/64) bytes
                                    (WIRE A6); rows [0, split_row) use k_hot, rows
                                    [split_row, N) use k_cold; a 16-byte zero guard
    tile_headers  4 (N*ntile + 1)   kind 1: u32 offsets of 4-byte words into the carry blob
    carry_blob    C + 16            kind 1: one segment per carried tile (mask words, codes,
                                    8-byte escape records, zero pad to 4 bytes); a zero guard

The tile headers count 4-byte words, not bytes as in ``WIRE.md`` 3.2. Each segment
is a multiple of 4 bytes, so a u32 offset addresses a carry blob of 16 GiB.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, fields

from .errors import SchemaError

MCW1_MAGIC = b"MCW1"
MCW1_VERSION_MAJOR = 1
MCW1_VERSION_MINOR = 4
MCW1_HEADER_BYTES = 256
MCW1_PLANE_ALIGN = 256
MCW1_GUARD_BYTES = 16
MCW1_TILE_BLOCKS = 256
MCW1_BLOCK_ELEMS = 8
MCW1_K_MIN = 1
MCW1_K_MAX = 8
MCW1_N_ABS_MAX = 8191
MCW1_ROOT_COUNT = 240
MCW1_ESCAPE_CODE = 255
MCW1_FLAG_OFFSET_U64 = 1 << 1  # reserved for u64 tile headers; v1.4 refuses it
MCW1_FLAG_TWO_BAND = 1 << 2  # bit 0 is reserved (WIRE A2)
MCW1_MAX_CARRY_WORDS = 0xFFFFFFFF

# magic .. row_stride_hot (0..32), the 2-band block (32..48), nine u64 (48..120), row_stride_cold.
_HEADER = struct.Struct("<4sHHIIIBBBBII" "IBBHQ" "9Q" "I")
_LEGAL_CODES = bytes(range(MCW1_ROOT_COUNT)) + bytes([MCW1_ESCAPE_CODE])


def mcw1_align256(n: int) -> int:
    return -(-n // MCW1_PLANE_ALIGN) * MCW1_PLANE_ALIGN


def mcw1_ntile(D: int) -> int:
    return -(-(D // MCW1_BLOCK_ELEMS) // MCW1_TILE_BLOCKS)


def mcw1_row_stride(D: int, k: int) -> int:
    return 4 * -(-(D * k) // 64)


@dataclass(frozen=True)
class Mcw1Header:
    flags: int
    N: int
    D: int
    k: int
    kind: int
    ntile: int
    row_stride_hot: int
    split_row: int
    k_hot: int
    k_cold: int
    cold_label_offset: int
    scales_offset: int
    scales_nbytes: int
    labels_offset: int
    labels_nbytes: int
    hdr_offset: int
    hdr_nbytes: int
    blob_offset: int
    blob_nbytes: int
    total_bytes: int
    row_stride_cold: int

    @property
    def is_two_band(self) -> bool:
        return bool(self.flags & MCW1_FLAG_TWO_BAND)

    @property
    def labels_payload_bytes(self) -> int:
        return self.labels_nbytes - MCW1_GUARD_BYTES

    @property
    def carry_payload_bytes(self) -> int:
        return self.blob_nbytes - MCW1_GUARD_BYTES if self.kind else 0

    def label_offset(self, row: int) -> int:
        """Byte offset of ``row`` in the labels plane (``row == N`` gives the payload end)."""
        return min(row, self.split_row) * self.row_stride_hot + max(row - self.split_row, 0) * self.row_stride_cold

    def to_bytes(self) -> bytes:
        return _HEADER.pack(
            MCW1_MAGIC, MCW1_VERSION_MAJOR, MCW1_VERSION_MINOR, self.flags, self.N, self.D, self.k, self.kind, 0, 0,
            self.ntile, self.row_stride_hot, self.split_row, self.k_hot, self.k_cold, 0, self.cold_label_offset,
            self.scales_offset, self.scales_nbytes, self.labels_offset, self.labels_nbytes, self.hdr_offset,
            self.hdr_nbytes, self.blob_offset, self.blob_nbytes, self.total_bytes, self.row_stride_cold,
        ).ljust(MCW1_HEADER_BYTES, b"\0")


def _bands(N, k, split_row, k_hot, k_cold):
    """(split_row, k_hot, k_cold) of a uniform (split_row 0) or a 2-band unit."""
    def rate(name, value):
        if not (isinstance(value, int) and MCW1_K_MIN <= value <= MCW1_K_MAX):
            raise SchemaError(f"MCW1 {name} is {value!r}; it must be an integer in {MCW1_K_MIN}..{MCW1_K_MAX}")
        return value

    if split_row == 0:
        k = rate("k", k)
        for name, value in (("k_hot", k_hot), ("k_cold", k_cold)):
            if value not in (None, k):
                raise SchemaError(f"MCW1 {name} is {value!r} in a uniform unit; it must equal k = {k}")
        return 0, k, k
    if k not in (None, 0):
        raise SchemaError(f"MCW1 k is {k!r} in a 2-band unit; it must be 0 (the bands carry k_hot and k_cold)")
    if not (isinstance(split_row, int) and 0 < split_row < N):
        raise SchemaError(f"MCW1 split_row is {split_row!r}; a 2-band unit needs 0 < split_row < N = {N}")
    k_hot, k_cold = rate("k_hot", k_hot), rate("k_cold", k_cold)
    if k_hot == k_cold:
        raise SchemaError(f"MCW1 k_hot and k_cold are both {k_hot}; a 2-band unit needs two rates")
    return split_row, k_hot, k_cold


def mcw1_header(N: int, D: int, kind: int, *, k: int | None = None, split_row: int = 0, k_hot: int | None = None,
                k_cold: int | None = None, carry_payload_bytes: int = 0) -> Mcw1Header:
    """The one header a unit with these fields has. Every offset and length is derived here."""
    if not (isinstance(N, int) and 0 < N <= 0xFFFFFFFF):
        raise SchemaError(f"MCW1 N is {N!r}; it must be in 1..2**32-1")
    if not (isinstance(D, int) and 0 < D <= 0xFFFFFFFF and D % MCW1_BLOCK_ELEMS == 0):
        raise SchemaError(f"MCW1 D is {D!r}; it must be a positive multiple of {MCW1_BLOCK_ELEMS} below 2**32")
    if kind not in (0, 1):
        raise SchemaError(f"MCW1 kind is {kind!r}; it must be 0 (no carries) or 1 (mask carries)")
    split_row, k_hot, k_cold = _bands(N, k, split_row, k_hot, k_cold)
    if kind == 0 and carry_payload_bytes:
        raise SchemaError(f"MCW1 kind 0 has no carry blob, but carry_payload_bytes is {carry_payload_bytes}")
    if not (isinstance(carry_payload_bytes, int) and 0 <= carry_payload_bytes <= 4 * MCW1_MAX_CARRY_WORDS
            and carry_payload_bytes % 4 == 0):
        raise SchemaError(f"MCW1 carry_payload_bytes is {carry_payload_bytes!r}; it must be a multiple of 4 "
                          f"in 0..{4 * MCW1_MAX_CARRY_WORDS} (u32 word offsets)")
    ntile, stride_hot, stride_cold = mcw1_ntile(D), mcw1_row_stride(D, k_hot), mcw1_row_stride(D, k_cold)
    labels_offset = MCW1_HEADER_BYTES + mcw1_align256(2 * N)
    labels_nbytes = split_row * stride_hot + (N - split_row) * stride_cold + MCW1_GUARD_BYTES
    end = labels_offset + mcw1_align256(labels_nbytes)
    hdr_offset = hdr_nbytes = blob_offset = blob_nbytes = 0
    if kind:
        hdr_offset, hdr_nbytes = end, 4 * (N * ntile + 1)
        blob_offset, blob_nbytes = hdr_offset + mcw1_align256(hdr_nbytes), carry_payload_bytes + MCW1_GUARD_BYTES
        end = blob_offset + mcw1_align256(blob_nbytes)
    return Mcw1Header(
        flags=MCW1_FLAG_TWO_BAND if split_row else 0, N=N, D=D, k=0 if split_row else k_hot, kind=kind, ntile=ntile,
        row_stride_hot=stride_hot, split_row=split_row, k_hot=k_hot, k_cold=k_cold,
        cold_label_offset=split_row * stride_hot, scales_offset=MCW1_HEADER_BYTES, scales_nbytes=2 * N,
        labels_offset=labels_offset, labels_nbytes=labels_nbytes, hdr_offset=hdr_offset, hdr_nbytes=hdr_nbytes,
        blob_offset=blob_offset, blob_nbytes=blob_nbytes, total_bytes=end, row_stride_cold=stride_cold)


def mcw1_labels_payload_bytes(N: int, D: int, *, k: int | None = None, split_row: int = 0, k_hot: int | None = None,
                              k_cold: int | None = None) -> int:
    return mcw1_header(N, D, 0, k=k, split_row=split_row, k_hot=k_hot, k_cold=k_cold).labels_payload_bytes


def mcw1_artifact_bytes(N: int, D: int, kind: int, *, k: int | None = None, split_row: int = 0,
                        k_hot: int | None = None, k_cold: int | None = None, carry_payload_bytes: int = 0) -> int:
    """All-in file bytes (``WIRE.md`` 6): header, planes, guards and 256-byte alignment."""
    return mcw1_header(N, D, kind, k=k, split_row=split_row, k_hot=k_hot, k_cold=k_cold,
                       carry_payload_bytes=carry_payload_bytes).total_bytes


def mcw1_resident_bytes(N: int, D: int, kind: int, *, k: int | None = None, split_row: int = 0,
                        k_hot: int | None = None, k_cold: int | None = None, carry_payload_bytes: int = 0) -> int:
    """Device bytes of the four planes with their guards and without file alignment. An empty rank holds 0."""
    if N == 0 and kind in (0, 1) and carry_payload_bytes == 0:
        return 0
    h = mcw1_header(N, D, kind, k=k, split_row=split_row, k_hot=k_hot, k_cold=k_cold,
                    carry_payload_bytes=carry_payload_bytes)
    return h.scales_nbytes + h.labels_nbytes + h.hdr_nbytes + h.blob_nbytes


def parse_mcw1_header(data) -> Mcw1Header:
    """Parse and check the 256-byte header. Each field must equal the field that ``mcw1_header`` derives."""
    buf = memoryview(data).cast("B")
    if len(buf) < MCW1_HEADER_BYTES:
        raise SchemaError(f"MCW1 data has {len(buf)} bytes; the header needs {MCW1_HEADER_BYTES}")
    (magic, major, minor, flags, N, D, k, kind, had, reserved_u8, ntile, stride_hot, split_row, k_hot, k_cold,
     reserved_band, cold_label_offset, *planes, stride_cold) = _HEADER.unpack_from(buf)
    if magic != MCW1_MAGIC:
        raise SchemaError(f"MCW1 magic is {magic!r}; expected {MCW1_MAGIC!r}")
    if (major, minor) != (MCW1_VERSION_MAJOR, MCW1_VERSION_MINOR):
        raise SchemaError(f"MCW1 version is {major}.{minor}; this reader accepts only "
                          f"{MCW1_VERSION_MAJOR}.{MCW1_VERSION_MINOR}")
    if flags & MCW1_FLAG_OFFSET_U64:
        raise SchemaError("MCW1 flag OFFSET_U64 is set; v1.4 reserves it and stores u32 tile headers")
    if flags & ~MCW1_FLAG_TWO_BAND:
        raise SchemaError(f"MCW1 flags {flags:#x} hold unknown bits; v1.4 knows only TWO_BAND")
    if had:
        raise SchemaError(f"MCW1 had is {had}; the canonical wire has no Hadamard rotation (WIRE A5)")
    if reserved_u8 or reserved_band or any(buf[_HEADER.size:MCW1_HEADER_BYTES]):
        raise SchemaError("MCW1 header has a nonzero reserved byte")
    two_band = bool(flags & MCW1_FLAG_TWO_BAND)
    if two_band and split_row == 0:
        raise SchemaError("MCW1 flag TWO_BAND is set with split_row 0; a 2-band unit needs 0 < split_row < N")
    blob_nbytes = planes[7]
    if kind == 1 and blob_nbytes < MCW1_GUARD_BYTES:
        raise SchemaError(f"MCW1 blob_nbytes is {blob_nbytes}; it holds at least the {MCW1_GUARD_BYTES}-byte guard")
    want = mcw1_header(N, D, kind, k=k, split_row=split_row if two_band else 0, k_hot=k_hot, k_cold=k_cold,
                       carry_payload_bytes=blob_nbytes - MCW1_GUARD_BYTES if kind == 1 else 0)
    got = Mcw1Header(flags, N, D, k, kind, ntile, stride_hot, split_row, k_hot, k_cold, cold_label_offset, *planes,
                     stride_cold)
    for field in fields(Mcw1Header):
        if getattr(got, field.name) != getattr(want, field.name):
            raise SchemaError(f"MCW1 header field {field.name} is {getattr(got, field.name)}; "
                              f"the layout needs {getattr(want, field.name)}")
    return want


@dataclass(frozen=True)
class Mcw1Planes:
    """Views of the four planes. Each view holds the whole plane, guard included."""

    header: Mcw1Header
    scales: memoryview
    labels: memoryview
    tile_headers: memoryview
    carry_blob: memoryview


def _planes(data) -> Mcw1Planes:
    """Header check, length check and plane views: O(1), no plane content is read."""
    if isinstance(data, Mcw1Planes):
        return data
    h = parse_mcw1_header(data)
    buf = memoryview(data).cast("B")
    if len(buf) != h.total_bytes:
        raise SchemaError(f"MCW1 data has {len(buf)} bytes; the header declares {h.total_bytes}")
    return Mcw1Planes(h, *(buf[offset:offset + nbytes] for offset, nbytes in (
        (h.scales_offset, h.scales_nbytes), (h.labels_offset, h.labels_nbytes), (h.hdr_offset, h.hdr_nbytes),
        (h.blob_offset, h.blob_nbytes))))


def _word(tile_headers, index: int) -> int:
    return int.from_bytes(tile_headers[4 * index:4 * index + 4], "little")


def _check_segment(seg, nbt: int, where: str) -> None:
    """One carried tile: mask words, codes, 8-byte escape records, zero pad (``WIRE.md`` 3.2, A1)."""
    words = -(-nbt // 32)
    mask = int.from_bytes(seg[:4 * words], "little")
    if len(seg) < 4 * words or mask >> nbt:
        raise SchemaError(f"MCW1 {where}: the carry mask is short or sets a bit above block {nbt - 1}")
    m = mask.bit_count()
    if m == 0:
        raise SchemaError(f"MCW1 {where}: a nonempty segment has no carry (an empty tile has 0 bytes)")
    codes = bytes(seg[4 * words:4 * words + m])
    if len(codes) < m or codes.translate(None, _LEGAL_CODES):
        raise SchemaError(f"MCW1 {where}: the codes are short or use 240..254 (only 0..239 and 255 are legal)")
    escapes = codes.count(MCW1_ESCAPE_CODE)
    end = 4 * words + m + 8 * escapes
    if len(seg) != 4 * -(-end // 4) or any(seg[end:]):
        raise SchemaError(f"MCW1 {where}: the segment has {len(seg)} bytes; {m} carries with {escapes} escapes "
                          f"need {4 * -(-end // 4)}, zero-padded")
    for r in range(escapes):
        c2 = struct.unpack_from("8b", seg, 4 * words + m + 8 * r)
        if len({v & 1 for v in c2}) != 1 or sum(c2) % 4 or sum(v * v for v in c2) <= 8:
            raise SchemaError(f"MCW1 {where}: escape {r} is {c2}; it must be 2C for an E8 point C "
                              f"that is neither zero nor a root")


def parse_mcw1(data, *, validate_carries: bool = True) -> Mcw1Planes:
    """Parse a whole unit and refuse each byte that the layout does not allow."""
    p = _planes(data)
    h, buf = p.header, memoryview(data).cast("B")
    spans = [(h.scales_offset, h.scales_nbytes), (h.labels_offset, h.labels_nbytes)]
    spans += [(h.hdr_offset, h.hdr_nbytes), (h.blob_offset, h.blob_nbytes)] if h.kind else []
    for (offset, nbytes), (following, _) in zip(spans, spans[1:] + [(h.total_bytes, 0)]):
        if any(buf[offset + nbytes:following]):
            raise SchemaError(f"MCW1 alignment padding after the plane at {offset} is not zero")
    for name, plane in (("labels", p.labels), ("carry_blob", p.carry_blob)):
        if len(plane) and any(plane[-MCW1_GUARD_BYTES:]):
            raise SchemaError(f"MCW1 {name} guard ({MCW1_GUARD_BYTES} bytes) is not zero")
    scale_bits = struct.unpack_from(f"<{h.N}H", p.scales)
    for row, bits in enumerate(scale_bits):
        if bits & 0x8000 or (bits & 0x7C00) == 0x7C00:
            raise SchemaError(f"MCW1 scale of row {row} has FP16 bits {bits:#06x}; a scale is finite with a clear "
                              f"sign bit, so a zero coordinate decodes to +0.0 (WIRE.md A4)")
    # +0.0 times a negative n is -0.0, so a +0.0 row must decode to n = 0: label 0 and no carry (WIRE.md A4).
    zero_rows = [row for row, bits in enumerate(scale_bits) if not bits]
    for row in zero_rows:
        if any(p.labels[h.label_offset(row):h.label_offset(row + 1)]):
            raise SchemaError(f"MCW1 row {row} has scale +0.0 and a nonzero label byte; a +0.0 scale is only for "
                              f"an all-zero row (WIRE.md A4)")
    if not h.kind:
        return p
    words = struct.unpack_from(f"<{h.N * h.ntile + 1}I", p.tile_headers)
    if words[0] != 0 or 4 * words[-1] != h.carry_payload_bytes:
        raise SchemaError(f"MCW1 tile headers run {words[0]}..{words[-1]} words; they must run 0.."
                          f"{h.carry_payload_bytes // 4} (the carry payload)")
    for row in zero_rows:
        if words[row * h.ntile] != words[(row + 1) * h.ntile]:
            raise SchemaError(f"MCW1 row {row} has scale +0.0 and a carry segment; a +0.0 scale is only for an "
                              f"all-zero row (WIRE.md A4)")
    nb = h.D // MCW1_BLOCK_ELEMS
    for i, (a, b) in enumerate(zip(words, words[1:])):
        if b < a:
            raise SchemaError(f"MCW1 tile header {i + 1} is {b} words, below {a}; tile headers must not decrease")
        if validate_carries and b > a:
            t = i % h.ntile
            _check_segment(p.carry_blob[4 * a:4 * b], min(MCW1_TILE_BLOCKS, nb - MCW1_TILE_BLOCKS * t),
                           f"row {i // h.ntile} tile {t}")
    return p


def pack_mcw1(*, N: int, D: int, kind: int, scales, labels_payload, k: int | None = None, split_row: int = 0,
              k_hot: int | None = None, k_cold: int | None = None, tile_headers=b"", carry_payload=b"") -> bytes:
    """Lay out a unit from raw plane payloads; ``parse_mcw1`` then checks every byte of the result."""
    h = mcw1_header(N, D, kind, k=k, split_row=split_row, k_hot=k_hot, k_cold=k_cold,
                    carry_payload_bytes=len(carry_payload))
    payloads = ((h.scales_offset, scales, h.scales_nbytes), (h.labels_offset, labels_payload, h.labels_payload_bytes),
                (h.hdr_offset, tile_headers, h.hdr_nbytes))
    out = bytearray(h.total_bytes)
    out[:MCW1_HEADER_BYTES] = h.to_bytes()
    for (offset, payload, nbytes), name in zip(payloads, ("scales", "labels_payload", "tile_headers")):
        if len(payload) != nbytes:
            raise SchemaError(f"MCW1 {name} has {len(payload)} bytes; this unit needs {nbytes}")
        out[offset:offset + nbytes] = payload
    out[h.blob_offset:h.blob_offset + len(carry_payload)] = carry_payload
    parse_mcw1(out)
    return bytes(out)


def mcw1_slice_bands(split_row: int, k_hot: int, k_cold: int, start: int, stop: int) -> dict:
    """The band fields of rows ``[start, stop)``: 2-band when the split falls inside, else one uniform ``k``."""
    if start < split_row < stop:
        return dict(split_row=split_row - start, k_hot=k_hot, k_cold=k_cold)
    return dict(k=k_hot if stop <= split_row else k_cold)


def _check_range(h: Mcw1Header, start: int, stop: int, *, empty: bool) -> None:
    if not (isinstance(start, int) and isinstance(stop, int) and 0 <= start <= stop <= h.N
            and (empty or start < stop)):
        raise SchemaError(f"MCW1 row range [{start}, {stop}) is not a {'' if empty else 'nonempty '}"
                          f"range of the {h.N} rows")


def _carry_words(p: Mcw1Planes, first: int, last: int) -> tuple[int, ...]:
    """Tile-header words ``first..last`` of a kind 1 unit, held to the unit's ends first.

    The slicer rebases a window on its first word, so a header that does not
    start at 0 or end at the carry payload would drop or invent carry bytes and
    still give a valid slice. The ends are two reads; the window is the slice's.
    """
    h = p.header
    end = h.carry_payload_bytes // 4
    if _word(p.tile_headers, 0) != 0 or _word(p.tile_headers, h.N * h.ntile) != end:
        raise SchemaError(f"MCW1 tile headers run {_word(p.tile_headers, 0)}.."
                          f"{_word(p.tile_headers, h.N * h.ntile)} words; they must run 0..{end} (the carry payload)")
    words = struct.unpack_from(f"<{last - first + 1}I", p.tile_headers, 4 * first)
    if any(b < a for a, b in zip(words, words[1:])) or words[-1] > end:
        raise SchemaError(f"MCW1 tile headers {first}..{last} decrease or pass the {end}-word carry payload")
    return words


def slice_mcw1_rows(data_or_planes, start: int, stop: int) -> bytes:
    """Rows ``[start, stop)`` as a standalone unit. The cost is O(1) plus the copy of the slice."""
    p = _planes(data_or_planes)
    h = p.header
    _check_range(h, start, stop, empty=False)
    tile_headers = carry_payload = b""
    if h.kind:
        words = _carry_words(p, start * h.ntile, stop * h.ntile)
        tile_headers = struct.pack(f"<{len(words)}I", *(w - words[0] for w in words))
        carry_payload = p.carry_blob[4 * words[0]:4 * words[-1]]
    return pack_mcw1(N=stop - start, D=h.D, kind=h.kind, scales=p.scales[2 * start:2 * stop],
                     labels_payload=p.labels[h.label_offset(start):h.label_offset(stop)], tile_headers=tile_headers,
                     carry_payload=carry_payload, **mcw1_slice_bands(h.split_row, h.k_hot, h.k_cold, start, stop))


def mcw1_carry_payload_bytes(data_or_planes, start: int, stop: int) -> int:
    """The carry payload bytes of rows ``[start, stop)``, read from two tile headers in O(1); 0 for kind 0."""
    p = _planes(data_or_planes)
    h = p.header
    _check_range(h, start, stop, empty=True)
    if not h.kind:
        return 0
    first, last = (_carry_words(p, row * h.ntile, row * h.ntile)[0] for row in (start, stop))
    if last < first:
        raise SchemaError(f"MCW1 tile headers of rows {start} and {stop} decrease ({first} > {last} words)")
    return 4 * (last - first)


def mcw1_slice_resident_bytes(data_or_planes, start: int, stop: int) -> int:
    """``mcw1_resident_bytes`` of rows ``[start, stop)``, read from two tile headers in O(1)."""
    p = _planes(data_or_planes)
    h = p.header
    carry = mcw1_carry_payload_bytes(p, start, stop)
    if start == stop:
        return 0
    return mcw1_resident_bytes(stop - start, h.D, h.kind, carry_payload_bytes=carry,
                               **mcw1_slice_bands(h.split_row, h.k_hot, h.k_cold, start, stop))
