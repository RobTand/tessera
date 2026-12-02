"""Exercise the measured activation ABI at native kernel dispatch boundaries."""
from functools import cache

import pytest

torch = pytest.importorskip("torch", reason="the device quantizers require torch")


@cache
def _reference(contract):
    from experiments import attest_activation_quantizer as generator

    return {v["id"]: v["terms"] for v in generator.row_term_vectors(contract) if v["shape"][0] == 1}


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires an NVIDIA CUDA device")
@pytest.mark.parametrize("contract", ["e2m1_group16_ue4m3_dynamic_t2", "e4m3_per_row_unfloored_t2"])
@pytest.mark.parametrize("width", [64, 1024, 1792, 2048, 4096])
def test_native_row_terms_batch_invariance(contract, width):
    from experiments import attest_activation_quantizer as generator

    if contract.startswith("e2m1") and torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        pytest.skip("NVFP4 requires SM120 or SM121")
    vectors = generator.row_term_vectors(contract, width)
    singles = {v["id"]: v["terms"] for v in vectors if v["shape"] == [1, width]}
    narrow = _reference(contract)
    assert singles.keys() == narrow.keys()
    for row, terms in singles.items():
        for actual, ref in zip(terms, narrow[row], strict=True):
            assert actual["row_scale_f32_bits"] == ref["row_scale_f32_bits"], row
            for field in ref.keys() - {"row_scale_f32_bits"}:
                assert actual[field] == ref[field].ljust(len(ref[field]) * (width // 64), "0"), (row, field)
