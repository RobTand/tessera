"""Check the RDNA FP8 two-term quantizer against its frozen probes and CPU reference."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from _rdna_quant_build import host_primitives


ROOT = Path(__file__).resolve().parents[1]


def _published_row_terms():
    from tessera.serving.activation_attestation import FP8_T2

    contract = json.loads((ROOT / "src/tessera/serving/runtime_contract.json").read_text())
    records = contract["activation_quantizers"]["platforms"]["sm_121"]
    [vectors] = [r["contracts"][FP8_T2]["vectors"] for r in records if FP8_T2 in r["contracts"]]
    return {v["id"]: v for v in vectors if v["shape"][0] == 1}


def frozen_two_term_rows(torch):
    from tessera.serving.activation_attestation import FP8_T2, row_term_probes

    probes = row_term_probes(FP8_T2)
    labels = tuple(probes)
    words = [list(probes[label]) for label in labels]
    return labels, torch.tensor(words, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)


def test_host_two_term_primitives_match_frozen_rows(host_primitives):
    torch = pytest.importorskip("torch")
    from tessera.two_term_fp8 import quantize_e4m3_two_term

    labels, frozen = frozen_two_term_rows(torch)
    inputs = "\n".join(
        " ".join(f"{word:04x}" for word in row)
        for row in frozen.view(torch.uint16).tolist()
    )
    run = subprocess.run([str(host_primitives), "--dump-two-term"], input=inputs, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    hi, sh, lo, sl = quantize_e4m3_two_term(frozen)
    published = _published_row_terms()
    rows = [list(map(int, line.split())) for line in run.stdout.splitlines()]
    assert len(rows) == 2 * len(labels)
    for index, name in enumerate(labels):
        for term, (codes, scales) in enumerate(((hi, sh), (lo, sl))):
            expected_row = [scales.view(torch.int32)[index].item() & 0xFFFFFFFF, *codes[index].view(torch.uint8).tolist()]
            assert rows[2 * index + term] == expected_row, (name, term)
            pub_term = published[name]["terms"][term]
            assert rows[2 * index + term] == [
                int(pub_term["row_scale_f32_bits"][0], 16), *bytes.fromhex(pub_term["codes_hex"]),
            ], (name, term)


def test_two_term_refuses_invalid_input_before_jit(monkeypatch, host_primitives):
    torch = pytest.importorskip("torch")
    from tessera import rdna_quant

    limit_run = subprocess.run([str(host_primitives), "--grid-limit"], capture_output=True, text=True, check=True)
    cpp_threads, cpp_max_grid_x = map(int, limit_run.stdout.split())
    assert (rdna_quant._QUANT_THREADS, rdna_quant._QUANT_MAX_GRID_X) == (cpp_threads, cpp_max_grid_x)

    monkeypatch.setattr(rdna_quant, "_load", lambda *args: pytest.fail("entered JIT before input validation"))
    for x, reason, pad in (
        (torch.empty(1), "2-D", False),
        (torch.empty(0, 1), "rows", False),
        (torch.empty(1, 0), "columns", False),
        (torch.empty(1, 1).expand(2**32 // 256 - 1, 1), "grid limit", True),
        (torch.empty(1, 1).expand(2**32 // 256, 1), "grid limit", False),
        (torch.empty(1, 1).expand(2**32 // 256 - 1, 1), "contiguous", False),
        (torch.empty(1, 1).expand(2**31 - 1, 1), "grid limit", True),
        (torch.empty(1, 1, dtype=torch.float64), "dtype", False),
        (torch.empty(1, 1).to_sparse(), "strided", False),
        (torch.empty(2, 3).T, "contiguous", False),
        (torch.empty(1, 1), "ROCm", False),
    ):
        with pytest.raises(ValueError, match=reason):
            rdna_quant.e4m3_per_row_unfloored_t2_packed(x, pad_zero_row=pad)

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.version, "hip", "7")
    monkeypatch.setattr(rdna_quant, "probed_platform_token", lambda *args: "gfx90a")
    with pytest.raises(ValueError, match="gfx90a"):
        rdna_quant.e4m3_per_row_unfloored_t2(torch.empty(1, 1))


@pytest.fixture
def rdna_device():
    torch = pytest.importorskip("torch")
    from tessera import rdna_quant

    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm wave32 device")
    if rdna_quant.probed_platform_token(torch.cuda.current_device(), torch) not in rdna_quant.SUPPORTED_RDNA_ARCHS:
        pytest.skip("requires gfx1151 or gfx1201")
    return torch


def check_two_term_bytes(torch, result, source, pad):
    from tessera.two_term_fp8 import quantize_e4m3_two_term

    expected = quantize_e4m3_two_term(source.cpu())
    for actual, want in zip(result, expected, strict=True):
        assert actual.device == source.device and actual.dtype == want.dtype and actual.is_contiguous()
        if want.ndim == 2 and pad:
            assert actual.shape == (want.shape[0] + 1, want.shape[1])
            assert actual[-1].view(torch.uint8).count_nonzero().item() == 0
            actual = actual[:-1]
        assert actual.shape == want.shape
        assert torch.equal(actual.cpu().view(torch.uint8), want.view(torch.uint8))


@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
def test_two_term_device_parity(rdna_device, dtype):
    torch = rdna_device
    from tessera.rdna_quant import e4m3_per_row_unfloored_t2

    _, frozen_bf16 = frozen_two_term_rows(torch)
    frozen = frozen_bf16.to(device="cuda", dtype=getattr(torch, dtype))
    for source in (frozen, frozen.flip(0), frozen[:3], frozen[3:]):
        for pad in (False, True):
            check_two_term_bytes(torch, e4m3_per_row_unfloored_t2(source, pad_zero_row=pad), source, pad)

    rng = torch.Generator().manual_seed(2195)
    for width in (1, 7, 64, 127, 4096, 12288, 12289):
        source = torch.randn(3, width, generator=rng).to(device="cuda", dtype=frozen.dtype)
        offset = source.new_empty(source.numel() + 1)[1:].view_as(source).copy_(source)
        assert offset.is_contiguous() and offset.data_ptr() % 16 != 0
        for view in (source, offset._neg_view()):
            check_two_term_bytes(torch, e4m3_per_row_unfloored_t2(view, pad_zero_row=True), view, True)


def test_two_term_graph_replays_without_allocations(rdna_device):
    torch = rdna_device
    from tessera.rdna_quant import e4m3_per_row_unfloored_t2

    x = torch.zeros(4, 127, device="cuda")
    e4m3_per_row_unfloored_t2(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = e4m3_per_row_unfloored_t2(x, pad_zero_row=True)
    for seed in (11, 23):
        x.normal_(generator=torch.Generator(device="cuda").manual_seed(seed))
        allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations
        check_two_term_bytes(torch, result, x, True)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_two_term_nonfinite_device_refusal(rdna_device, value):
    torch = rdna_device
    from tessera.rdna_quant import e4m3_per_row_unfloored_t2

    e4m3_per_row_unfloored_t2(torch.ones((1, 1), device="cuda"))
    script = """
import sys, torch
from tessera.rdna_quant import e4m3_per_row_unfloored_t2
e4m3_per_row_unfloored_t2(torch.tensor([[1., float(sys.argv[1])]], device="cuda"))
torch.cuda.synchronize()
"""
    env = dict(os.environ, ROCPROFILER_REGISTER_ENABLED="0")
    proc = subprocess.run([sys.executable, "-c", script, value], env=env, capture_output=True, text=True, timeout=120)
    logs = proc.stdout + proc.stderr
    assert proc.returncode != 0 and "expected finite FP32 activations and residuals" in logs, logs
