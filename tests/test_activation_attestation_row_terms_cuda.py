"""Exercise the measured activation ABI at native kernel dispatch boundaries."""
import hashlib
from functools import cache

import pytest

torch = pytest.importorskip("torch", reason="the device quantizers require torch")


@cache
def _width64(contract):
    from experiments.activation_row_terms import cuda_row_term_vectors

    return cuda_row_term_vectors(contract)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires an NVIDIA CUDA device")
@pytest.mark.parametrize("contract,sources", [
    ("e2m1_group16_ue4m3_dynamic_t2", {
        "multi_term_nvfp4.cu": "2626f9bf94aef7fbce05be0f3a7b0b86c16a163f82b0c7d80c3b28fed9f645a2",
        "nvfp4_quant.cuh": "f87d16f58d9eb07f18180357c8a98bbc37547e62e5b5f834d65c272c51a66fb7"}),
    ("e4m3_per_row_unfloored_t2", {
        "two_term_fp8_quant.cu": "abf20a1d8d80bb3e0c0df3dfca15b0210c051df00a40ea4c64eb5c2014375819",
        "two_term_fp8_quant.cuh": "f79684a8086b54a43724f41dc46f95f3813c8303c982d58105dd81ad760a6eb8"}),
])
def test_gb10_reproduces_packaged_row_terms(contract, sources):
    from tessera.serving.contract import contract_path, load_serving_contract

    if torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("requires the SM121 packaged row-term receipt")
    for source, digest in sources.items():
        assert hashlib.sha256(contract_path().parent.joinpath("csrc", source).read_bytes()).hexdigest() == digest
    entries = load_serving_contract()["activation_quantizers"]["platforms"]["sm_121"]
    [published] = [e["contracts"][contract]["vectors"] for e in entries if contract in e["contracts"]]
    for live, expected in zip(_width64(contract), published, strict=True):
        assert live.keys() == expected.keys()
        for field in expected.keys() - {"kernel_build"}:
            assert live[field] == expected[field], (contract, expected["id"], field)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires an NVIDIA CUDA device")
@pytest.mark.parametrize("contract", ["e2m1_group16_ue4m3_dynamic_t2", "e4m3_per_row_unfloored_t2"])
@pytest.mark.parametrize("width", [64, 1024, 1792, 2048, 4096])
def test_native_row_terms_batch_invariance(contract, width):
    from experiments.activation_row_terms import cuda_row_term_vectors

    if contract.startswith("e2m1") and torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        pytest.skip("NVFP4 requires SM120 or SM121")
    vectors = _width64(contract) if width == 64 else cuda_row_term_vectors(contract, width)
    singles = {v["id"]: v["terms"] for v in vectors if v["shape"] == [1, width]}
    narrow = {v["id"]: v["terms"] for v in _width64(contract) if v["shape"][0] == 1}
    assert singles.keys() == narrow.keys()
    for row, terms in singles.items():
        for actual, ref in zip(terms, narrow[row], strict=True):
            assert actual["row_scale_f32_bits"] == ref["row_scale_f32_bits"], row
            for field in ref.keys() - {"row_scale_f32_bits"}:
                assert actual[field] == ref[field].ljust(len(ref[field]) * (width // 64), "0"), (row, field)
