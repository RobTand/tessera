"""Bit-by-bit reference oracles for the BODY plane and the window replay, test-only.

Written from the wire grammar alone, one bit and one position at a time, and
imported by no production module.  They judge both the native engines and the
production Python paths, so either can change -- or the Python one be
deleted -- with an independent reference left behind.
"""


def widths(rate: int, span: int) -> "list[int]":
    """``field_widths(rate, span)``: ``rate``, then ``rate + 1`` per label position."""
    return [rate] + [rate + 1] * (span - 1)


def pack(body: "list[list[int]]", rates, span: int) -> bytes:
    """The BODY plane: column-major, each field most significant bit first, zero-padded.

    A zero-rate column stores nothing (the reader's rule; refused at span > 1, tessera#2663).
    """
    bits = []
    for c, rate in enumerate(rates):
        if rate == 0:
            continue
        for r, row in enumerate(body):
            width = widths(rate, span)[r % span]
            bits.extend((row[c] >> (width - 1 - i)) & 1 for i in range(width))
    bits.extend([0] * (-len(bits) % 8))
    return bytes(int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8))


def unpack(plane: bytes, rates, rows: int, span: int) -> "list[list[int]]":
    """The ``rows x cols`` fields of a BODY plane, read one bit at a time."""
    bit = lambda i: (plane[i >> 3] >> (7 - (i & 7))) & 1  # noqa: E731
    out = [[0] * len(rates) for _ in range(rows)]
    at = 0
    for c, rate in enumerate(rates):
        if rate == 0:
            continue
        for r in range(rows):
            value = 0
            for _ in range(widths(rate, span)[r % span]):
                value = (value << 1) | bit(at)
                at += 1
            out[r][c] = value
    return out


def window_codes(bits: "list[list[int]]", rates, window_bits: int, start, table) -> "list[list[int]]":
    """``table[state]`` per position, by the recursion ``state = ((state << R) | b) mod 2^L``."""
    mask = (1 << window_bits) - 1
    out = [[0] * len(rates) for _ in bits]
    for c, rate in enumerate(rates):
        state = (start[c] if start is not None else 0) & mask
        for r, row in enumerate(bits):
            state = ((state << rate) | row[c]) & mask
            out[r][c] = table[state]
    return out
