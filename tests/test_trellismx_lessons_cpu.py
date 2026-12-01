import struct

import pytest
import torch

from experiments.trellismx_lessons import formats


def test_npk_all_state_bytes():
    # Independent half-rounding oracle, including the sign of rounded zero.
    def half(bits):
        return struct.unpack("<e", struct.pack("<H", bits))[0]

    values = []
    for state in range(65536):
        word = ((state * 0xCBAC1FED) & 0x8FFF8FFF) ^ 0x3B603B60
        total = half(word & 65535) + half(word >> 16)
        values.append(2 * struct.unpack("<e", struct.pack("<e", total))[0])
    expected = torch.tensor(values).to(torch.float8_e4m3fn).view(torch.uint8)
    expected[expected == 128] = 0
    actual = formats.npk_bytes()
    assert torch.equal(actual, expected)
    assert torch.isfinite(actual.view(torch.float8_e4m3fn).float()).all()


@pytest.mark.parametrize("block", [128, 512])
def test_signed_hadamard_is_orthogonal(block):
    signs = torch.tensor([1., -1.]).repeat(block)
    rotated = formats.rotate(torch.eye(2 * block), block, signs)
    torch.testing.assert_close(rotated.T @ rotated, torch.eye(2 * block), atol=2e-6, rtol=0)
    assert torch.count_nonzero(rotated[:block, block:]) == 0
    torch.testing.assert_close(rotated[:, 0], torch.cat([signs[:block], torch.zeros(block)]) / block**0.5)


@pytest.mark.parametrize(("plane", "size"), [("channel", 12), ("mx", 384)])
def test_scale_storage(plane, size):
    weights = torch.linspace(-4, 4, 3 * 4096).reshape(3, 4096)
    stored, effective = formats.weight_scale(weights, plane, sigma=1., reach=4.)
    assert stored.nbytes == size
    if plane == "mx":
        assert stored.dtype == torch.uint8
        torch.testing.assert_close(effective, torch.exp2(stored.float() - 127).repeat_interleave(32, -1))
    else:
        assert stored.dtype == torch.float32
        torch.testing.assert_close(effective, stored)


def test_two_term_activation_error():
    x = torch.randn(20, 512, generator=torch.Generator().manual_seed(123))
    one = formats.activation(x, "T-A8")
    two = formats.activation(x, "T-A8-2term")
    assert (one - x).abs().max() > 0.01
    # E4M3 unit roundoff is 1/16. Each scaled residual fits its own range.
    assert torch.all((two - x).abs().amax(1) <= (one - x).abs().amax(1) / 16 + 2e-7)
    assert torch.equal(formats.activation(torch.zeros_like(x), "T-A8-2term"), torch.zeros_like(x))
