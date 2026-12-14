"""Independent wire oracles for tests. Keep the S6b census free of tensor imports."""

from contextlib import contextmanager
from unittest.mock import patch


def reference_scale_ordinals(clip, scale_codec):
    return bytes(scale_codec._ORDINALS[scale_codec.classify_group(base, refinement, clip)]
                 for base in range(256) for refinement in range(256))


def column_to_bits(column, rate, span):
    import numpy as np

    fields = column.astype(np.int64).reshape(-1, span)
    chunks = [(fields[:, i, None] >> np.arange(width - 1, -1, -1)) & 1
              for i, width in enumerate(widths(rate, span))]
    return np.concatenate(chunks, axis=1).astype(np.uint8).ravel()


def reference_pack_body(body, rates, span):
    import numpy as np

    values = body.detach().resolve_neg().cpu().numpy()
    chunks = [column_to_bits(values[:, j], rate, span) for j, rate in enumerate(rates)]
    return np.packbits(np.concatenate(chunks), bitorder="big").tobytes() if chunks else b""


def reference_unpack_body(packed, rates, first, span, rows):
    import numpy as np

    values = unpack(packed.tobytes(), rates.tolist(), rows, span)
    return np.asarray(values, dtype=np.uint8).reshape(rows, len(rates))


def reference_window_codes(body, rates, window_bits, start, table):
    import torch

    shift = torch.tensor(rates)
    state = torch.zeros_like(shift) if start is None else start.long()
    codes = torch.empty_like(body, dtype=table.dtype)
    for row, labels in enumerate(body):
        state = ((state << shift) | labels) & ((1 << window_bits) - 1)
        codes[row] = table[state]
    return codes


@contextmanager
def reference_engines():
    from tessera import native_wire

    with patch.multiple(native_wire, pack_body=reference_pack_body, unpack_body=reference_unpack_body,
                        window_codes=reference_window_codes):
        yield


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
