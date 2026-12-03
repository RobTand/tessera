"""Check native ROCm row-term receipts and batch invariance."""
from functools import cache

import pytest

from _rdna_quant_sources import assert_rdna_quant_source_digests

torch = pytest.importorskip("torch", reason="the device quantizers require torch")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="requires an AMD ROCm wave32 device",
)

CONTRACT = "e4m3_per_row_unfloored_t2"


@pytest.fixture(scope="module")
def arch():
    from tessera.rdna_quant import SUPPORTED_RDNA_ARCHS
    from tessera.serving.backend import probed_platform_token

    token = probed_platform_token(torch.cuda.current_device(), torch)
    if token not in SUPPORTED_RDNA_ARCHS:
        pytest.skip(f"requires a supported RDNA architecture, got {token}")
    return token


@cache
def _vectors(width):
    from experiments import attest_activation_quantizer as generator

    return generator.row_term_vectors(CONTRACT, width)


def test_rdna_reproduces_packaged_row_terms(arch):
    from tessera.serving.contract import load_serving_contract

    assert_rdna_quant_source_digests()
    entries = load_serving_contract()["activation_quantizers"]["platforms"][arch]
    [published] = [e["contracts"][CONTRACT]["vectors"] for e in entries if CONTRACT in e["contracts"]]
    for live, expected in zip(_vectors(64), published, strict=True):
        assert live.keys() == expected.keys()
        for field in expected.keys() - {"kernel_build"}:
            assert live[field] == expected[field], (arch, expected["id"], field)


@pytest.mark.parametrize("width", [64, 1024, 1792, 2048, 4096])
def test_rdna_row_terms_batch_invariance(arch, width):
    singles = {v["id"]: v["terms"] for v in _vectors(width) if v["shape"] == [1, width]}
    narrow = {v["id"]: v["terms"] for v in _vectors(64) if v["shape"] == [1, 64]}
    assert singles.keys() == narrow.keys()
    for row, terms in singles.items():
        for actual, reference in zip(terms, narrow[row], strict=True):
            assert actual["row_scale_f32_bits"] == reference["row_scale_f32_bits"], (arch, row)
            assert actual["codes_hex"] == reference["codes_hex"].ljust(2 * width, "0"), (arch, row)
