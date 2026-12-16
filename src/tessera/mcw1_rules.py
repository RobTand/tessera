"""MCW1 v1.4 byte rules that the container (``mcw1_wire``) and the row gather (``mcw1_gather``) share.

Standard library only. It holds the block and tile constants, the row byte formulas, and the row rules:
the FP16 scales and the +0.0 rows (``WIRE.md`` A4), the tile headers and each carry segment (3.2, A1).
"""

from __future__ import annotations

import struct

from .errors import SchemaError

MCW1_GUARD_BYTES = 16
MCW1_TILE_BLOCKS = 256
MCW1_BLOCK_ELEMS = 8
MCW1_K_MIN = 1
MCW1_K_MAX = 8
MCW1_ROOT_COUNT = 240
MCW1_ESCAPE_CODE = 255

_LEGAL_CODES = bytes(range(MCW1_ROOT_COUNT)) + bytes([MCW1_ESCAPE_CODE])


def mcw1_ntile(D: int) -> int:
    return -(-(D // MCW1_BLOCK_ELEMS) // MCW1_TILE_BLOCKS)


def mcw1_row_stride(D: int, k: int) -> int:
    return 4 * -(-(D * k) // 64)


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


def check_rows(scales, labels, label_span, words, carry_blob, D: int, *, validate_carries: bool = True) -> None:
    """Refuse each row byte that the wire does not allow.

    ``scales`` holds the FP16 bits of the rows; ``label_span(row)`` gives the ``(start, stop)`` bytes of the
    row in ``labels``; ``words`` holds the ``N * ntile + 1`` u32 tile header words of a kind 1 unit and is
    empty for kind 0. With ``validate_carries``, each carry segment in ``carry_blob`` is checked.
    """
    scales, labels, carry_blob = (memoryview(plane).cast("B") for plane in (scales, labels, carry_blob))
    scale_bits = struct.unpack(f"<{len(scales) // 2}H", scales)
    for row, bits in enumerate(scale_bits):
        if bits & 0x8000 or (bits & 0x7C00) == 0x7C00:
            raise SchemaError(f"MCW1 scale of row {row} has FP16 bits {bits:#06x}; a scale is finite with a clear "
                              f"sign bit, so a zero coordinate decodes to +0.0 (WIRE.md A4)")
    ntile, nb = mcw1_ntile(D), D // MCW1_BLOCK_ELEMS
    # +0.0 times a negative n is -0.0, so a +0.0 row must decode to n = 0: label 0 and no carry (WIRE.md A4).
    for row in (row for row, bits in enumerate(scale_bits) if not bits):
        if any(labels[slice(*label_span(row))]):
            raise SchemaError(f"MCW1 row {row} has scale +0.0 and a nonzero label byte; a +0.0 scale is only for "
                              f"an all-zero row (WIRE.md A4)")
        if words and words[row * ntile] != words[(row + 1) * ntile]:
            raise SchemaError(f"MCW1 row {row} has scale +0.0 and a carry segment; a +0.0 scale is only for an "
                              f"all-zero row (WIRE.md A4)")
    for i, (a, b) in enumerate(zip(words, words[1:])):
        if b < a:
            raise SchemaError(f"MCW1 tile header {i + 1} is {b} words, below {a}; tile headers must not decrease")
        if validate_carries and b > a:
            t = i % ntile
            _check_segment(carry_blob[4 * a:4 * b], min(MCW1_TILE_BLOCKS, nb - MCW1_TILE_BLOCKS * t),
                           f"row {i // ntile} tile {t}")
