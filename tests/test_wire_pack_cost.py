"""``pack_uniform`` and ``pack_body`` pay for their bytes, not for an expansion.

Both packers wrote the same bytes before this change; what moved is what they
allocate to get there.  ``pack_uniform`` expanded every 4- and 8-bit field to
an ``(n, width)`` int64 bit matrix; ``pack_body`` built a four-byte-per-bit
stream and a second four-byte product.  A parity test alone passes on that
code, so each test here also holds the cost: the general bit expander is not
called, and no operation's output is wider than one int64 per position.
"""
import tracemalloc

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from tessera import wire
from tessera.errors import GrammarError
from tessera.wire import _column_to_bits, pack_body, pack_uniform, unpack_body


def _reference_uniform(flat, width):
    return np.packbits(wire._to_bits(flat, width), bitorder="big").tobytes()


@pytest.mark.parametrize("width", [4, 8])
@pytest.mark.parametrize("count", [0, 1, 2, 3, 7, 65536])
def test_pack_uniform_is_the_bit_packer_bit_for_bit(width, count, monkeypatch):
    values = torch.from_numpy(
        np.random.default_rng(width * 1000 + count).integers(0, 1 << width, count)
    )
    expected = _reference_uniform(values.numpy(), width)
    monkeypatch.setattr(wire, "_to_bits", lambda *a: pytest.fail("bit expansion"))
    assert pack_uniform(values, width) == expected


@pytest.mark.parametrize("width", [4, 8])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64])
def test_pack_uniform_handles_signed_and_unsigned_dtypes(width, dtype, monkeypatch):
    cap = 1 << width
    if dtype is torch.int8 and width == 8:
        cap = 128
    raw = np.random.default_rng(width * 97 + cap).integers(0, cap, 33)
    values = torch.from_numpy(raw).to(dtype)
    expected = _reference_uniform(values.numpy(), width)
    monkeypatch.setattr(wire, "_to_bits", lambda *a: pytest.fail("bit expansion"))
    assert pack_uniform(values, width) == expected


@pytest.mark.parametrize("width", [4, 8])
def test_pack_uniform_allocates_no_bit_matrix(width):
    count = 65536
    values = torch.from_numpy(np.arange(count) % (1 << width))
    tracemalloc.start()
    try:
        pack_uniform(values, width)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # The expansion was ``count * width`` int64 words (>= 2 MiB); the packed
    # bytes are ``count * width / 8`` and the working copies are one byte each.
    assert peak <= 4 * count, peak


@pytest.mark.parametrize("width,bad", [(4, 16), (4, -1), (8, 256), (8, -1)])
def test_pack_uniform_still_refuses_out_of_range(width, bad):
    values = torch.tensor([0, 1, bad])
    with pytest.raises(GrammarError, match=f"value out of range for a {width}-bit field"):
        pack_uniform(values, width)


def _by_column(body, rates, span):
    """``pack_body``'s definition: one ``_column_to_bits`` stream per column."""
    array = body.numpy()
    chunks = [_column_to_bits(array[:, j], rates[j], span) for j in range(len(rates))]
    bits = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint8)
    return np.packbits(bits, bitorder="big").tobytes()


def _body(rows, rates, span, seed):
    from tessera.wire import field_widths

    rng = np.random.default_rng(seed)
    out = np.zeros((rows, len(rates)), dtype=np.int64)
    for j, rate in enumerate(rates):
        widths = field_widths(rate, span)
        for p in range(rows):
            out[p, j] = rng.integers(0, 1 << widths[p % span]) if widths[p % span] else 0
    return torch.from_numpy(out)


class _Widest(TorchDispatchMode):
    """The byte size of the largest new tensor any operation produced, and the
    largest operand list passed to ``aten.cat``."""

    def __init__(self):
        super().__init__()
        self.widest = 0
        self.max_cat_inputs = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.cat.default and args and isinstance(args[0], (list, tuple)):
            self.max_cat_inputs = max(self.max_cat_inputs, len(args[0]))
        out = func(*args, **(kwargs or {}))
        held = {
            t.untyped_storage().data_ptr()
            for t in tree_flatten((args, kwargs))[0] if isinstance(t, torch.Tensor)
        }
        for leaf in tree_flatten(out)[0]:
            # A view of an operand is no new memory, however wide it reads.
            if isinstance(leaf, torch.Tensor) and leaf.untyped_storage().data_ptr() not in held:
                self.widest = max(self.widest, leaf.numel() * leaf.element_size())
        return out


RATE_SCHEDULES = (
    [(r,) * 5 for r in range(1, 16)]
    + [(3, 4, 3, 4, 4, 3), (0, 5, 0, 7, 1), (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)]
)


@pytest.mark.parametrize("rates", RATE_SCHEDULES, ids=str)
@pytest.mark.parametrize("span,rows", [(1, 24), (1, 1), (2, 24), (3, 24)])
def test_pack_body_is_the_column_definition_bit_for_bit(rates, span, rows):
    if span > 1:                  # a zero-rate column has no span-L reader
        rates = tuple(max(rate, 1) for rate in rates)
    body = _body(rows, rates, span, seed=sum(rates) + rows + span)
    blob = pack_body(body, rates, span)
    assert blob == _by_column(body, rates, span)
    assert torch.equal(unpack_body(blob, rates, rows, span=span).long(), body)


@pytest.mark.parametrize("rates", [(4,) * 16, (3, 4) * 8, (8,) * 16], ids=str)
def test_pack_body_builds_no_stream_wider_than_one_word_per_position(rates):
    rows, cols = 64, len(rates)
    body = _body(rows, rates, 1, seed=7)
    with _Widest() as watch:
        blob = pack_body(body, rates)
    assert blob == _by_column(body, rates, 1)
    # An int64 per position is the widest thing the plane itself is; a
    # four-byte stream of ``cols * rows * rate`` bits is wider at any rate > 2.
    assert watch.widest <= 8 * rows * cols, watch.widest


def test_a_mixed_rate_plane_is_laid_out_without_a_width_table():
    rates = (3, 4) * 8
    rows = 64
    body = _body(rows, rates, 1, seed=11)
    with _Widest() as watch:
        blob = pack_body(body, rates)
    assert blob == _by_column(body, rates, 1)
    # One byte per bit of the widest rate is the most any step needs; the
    # ``(rows, cols)`` int64 width table was eight bytes per position.
    assert watch.widest <= 4 * rows * len(rates), watch.widest


def test_pack_body_2048_mixed_r3_r4_avoids_per_column_cat():
    """Production Qwen4 width (2,048 mixed R3/R4 columns): bit-exact and bounded
    without building a 2,048-tensor ``torch.cat``."""
    rates = (3, 4) * 1024
    rows = 64
    body = _body(rows, rates, 1, seed=19)
    with _Widest() as watch:
        blob = pack_body(body, rates)
    assert blob == _by_column(body, rates, 1)
    assert torch.equal(unpack_body(blob, rates, rows, span=1).long(), body)
    assert watch.max_cat_inputs <= 4, watch.max_cat_inputs
    assert watch.widest <= 4 * rows * len(rates), watch.widest


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_pack_body_2048_mixed_r3_r4_cuda_matches_cpu():
    rates = (3, 4) * 1024
    rows = 64
    body = _body(rows, rates, 1, seed=29)
    expected = _by_column(body, rates, 1)
    blob = pack_body(body.cuda(), rates)
    assert blob == expected
    assert torch.equal(unpack_body(blob, rates, rows, device="cuda", span=1).cpu().long(), body)


def test_pack_body_still_refuses_what_it_always_refused():
    body = torch.tensor([[0, 16], [1, 2]])
    with pytest.raises(GrammarError, match=r"value out of range for a 4-bit field in column 1: \[2, 16\]"):
        pack_body(body, (4, 4))
    with pytest.raises(GrammarError, match="negative field width"):
        pack_body(torch.zeros(2, 2, dtype=torch.long), (4, -1))
    assert pack_body(torch.zeros(0, 3, dtype=torch.long), (4, 5, 4)) == b""
    assert pack_body(torch.zeros(4, 0, dtype=torch.long), ()) == b""
    assert pack_body(torch.zeros(4, 3, dtype=torch.long), (0, 0, 0)) == b""
