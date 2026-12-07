"""Narrow wire fields need one output word, not an int64 word for every bit."""
import tracemalloc

import numpy as np
import pytest
import torch

from tessera.errors import GrammarError
from tessera.wire import _from_bits, field_widths, unpack_body, unpack_uniform


@pytest.mark.parametrize('width', [1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 31, 32, 63, 64])
def test_bit_decoder_matches_integer_bit_order(width):
    bits = np.random.default_rng(311).integers(0, 2, size=(17, width), dtype=np.uint8)
    expected = []
    for row in bits:
        value = 0
        for bit in row:
            value = (value << 1) | int(bit)
        if value >= 1 << 63:
            value -= 1 << 64
        expected.append(value)
    decoded = _from_bits(bits.ravel(), width)
    assert decoded.dtype == np.int64
    np.testing.assert_array_equal(decoded, expected)


def test_narrow_decoder_does_not_allocate_an_int64_word_per_bit():
    count, width = 262144, 7
    bits = np.resize(np.array([1, 0, 1], dtype=np.uint8), count * width)
    output_bytes = count * np.dtype(np.int64).itemsize
    # Generous room for output, packed fields and fixed overhead; an expanded
    # rows-by-width int64 bit matrix alone exceeds this entire bound.
    allowance = 2 * output_bytes + bits.nbytes
    tracemalloc.start()
    try:
        decoded = _from_bits(bits, width)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert decoded.shape == (count,)
    assert peak <= allowance, f'narrow bit decode allocated {peak} bytes; budget {allowance}'


def test_noncontiguous_readonly_bits_keep_order():
    backing = np.zeros(42, dtype=np.uint8)
    backing[::2] = np.array([1, 0, 1, 1, 0, 0, 1] * 3, dtype=np.uint8)
    bits = backing[::2]
    bits.flags.writeable = False
    np.testing.assert_array_equal(_from_bits(bits, 7), [89, 89, 89])


def test_zero_width_and_empty_fields_stay_empty_int64():
    for width in (0, 1, 7, 8, 16):
        result = _from_bits(np.zeros(0, dtype=np.uint8), width)
        assert result.dtype == np.int64 and result.size == 0


def test_mixed_body_fields_keep_column_order_and_padding_refusals():
    result = unpack_body(b'\xff\x80', (1, 2), 3)
    assert result.dtype == torch.uint8
    assert torch.equal(result, torch.tensor([[1, 3]] * 3, dtype=torch.uint8))
    with pytest.raises(GrammarError, match='non-zero pad bits'):
        unpack_body(b'\xff\x81', (1, 2), 3)
    with pytest.raises(GrammarError, match='BODY needs 9 bits'):
        unpack_body(b'\xff', (1, 2), 3)
    with pytest.raises(GrammarError, match='non-zero pad bits'):
        unpack_uniform(b'\x81', 1, 1)


def _written(values, rates, span):
    """A BODY plane written one bit string at a time: each nonzero-rate column's
    super-symbols in order, each field ``field_widths`` bits MSB-first."""
    stream = "".join(
        format(int(values[step, column]), f"0{field_widths(rate, span)[step % span]}b")
        for column, rate in enumerate(rates) if rate for step in range(values.shape[0]))
    stream += "0" * (-len(stream) % 8)
    return bytes(int(stream[i:i + 8], 2) for i in range(0, len(stream), 8))


@pytest.mark.parametrize("span", [1, 2, 3, 8])
@pytest.mark.parametrize("supers", [0, 1, 7, 8, 9, 33])
@pytest.mark.parametrize("rates", [(4,) * 9, (0, 3, 0, 5, 2, 8, 1), (12, 3, 9, 1), (7, 6) * 5])
def test_body_fields_match_an_independent_bit_string_writer(span, supers, rates):
    if span > 1:
        rates = tuple(rate for rate in rates if rate)
    rng = np.random.default_rng(span * 1000 + supers)
    rows = span * supers
    values = np.zeros((rows, len(rates)), dtype=np.int64)
    for column, rate in enumerate(rates):
        if rate:
            widths = np.array(field_widths(rate, span))[np.arange(rows) % span]
            values[:, column] = rng.integers(0, 1 << widths)
    widest = max(max(field_widths(rate, span)) for rate in rates)
    result = unpack_body(_written(values, rates, span), rates, rows, span=span)
    assert result.dtype == (torch.uint8 if widest <= 8 else torch.int32)
    assert result.is_contiguous()
    assert torch.equal(result.long(), torch.from_numpy(values))


def test_cpu_body_reads_the_packed_plane_without_bit_expansion(monkeypatch):
    rates, rows = (4, 0, 3) * 4, 16
    values = np.random.default_rng(5).integers(0, 1 << np.array(rates), (rows, len(rates)))
    blob = _written(values, rates, 1)

    def forbidden(*args, **kwargs):
        raise AssertionError("CPU BODY expanded the packed plane to one byte per bit")

    monkeypatch.setattr(np, "unpackbits", forbidden)
    assert torch.equal(unpack_body(blob, rates, rows).long(), torch.from_numpy(values))


def test_cpu_body_refuses_a_bool_rate():
    with pytest.raises(TypeError):
        unpack_body(bytes(3), (True, 2), 8)
