"""Check the RDNA host implementation against the wire codecs and recorded groups."""
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tessera.alphabet import E2M1_VALUES
from tessera.fp8 import E4M3FN_NAN_BYTES, e4m3fn_decode

ROOT = Path(__file__).resolve().parents[1]


def _static_vectors():
    contract = json.loads((ROOT / "src/tessera/serving/runtime_contract.json").read_text())
    records = contract["activation_quantizers"]["platforms"]["sm_121"]
    operator = "e2m1_group16_ue4m3_static"
    vectors = [v for r in records if operator in r["contracts"] for v in r["contracts"][operator]["vectors"]]
    assert vectors, "the host and RDNA checks need a measured static NVFP4 table"
    return vectors


@pytest.fixture(scope="module")
def host_primitives(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("rdna-primitives")
    driver = ROOT / "tests/csrc/test_rdna_primitives.hip"
    quant = ROOT / "src/tessera/serving/csrc/rdna_quant.cuh"
    wmma = ROOT / "src/tessera/serving/csrc/rdna_wmma.cuh"
    executable = tmp_path / "rdna"
    deps = tmp_path / "headers"
    build = subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-x", "c++",
                            "-MMD", "-MF", str(deps), "-I", str(quant.parent), str(driver),
                            "-o", str(executable)], capture_output=True, text=True)
    assert build.returncode == 0, build.stderr
    assert set(deps.read_text().replace("\\\n", "").split()[1:]) == {
        str(driver), str(quant), str(wmma)}
    return executable


def test_host_primitives_match_codebooks_and_published_groups(host_primitives):
    vectors = _static_vectors()
    inputs = "\n".join(" ".join([v["global_scale"], *v["input"]]) for v in vectors)
    run = subprocess.run([str(host_primitives), "--dump"], input=inputs, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    rows = [list(map(int, line.split())) for line in run.stdout.splitlines()]
    assert len(rows) == 256 + len(vectors)
    for b, (half, single, nibble_byte, nibble_half) in enumerate(rows[:256]):
        value = float("nan") if b in E4M3FN_NAN_BYTES else abs(float(e4m3fn_decode(b)))
        value = -value if b & 128 else value
        assert half == int.from_bytes(struct.pack(">e", value), "big")
        assert single == int.from_bytes(struct.pack(">f", value), "big")
        nibble = E2M1_VALUES[b & 15]
        assert nibble_half == int.from_bytes(struct.pack(">e", nibble), "big")
        assert e4m3fn_decode(nibble_byte) == nibble
        assert nibble_byte >> 7 == (b >> 3) & 1
    for vector, result in zip(vectors, rows[256:]):
        assert result == [vector["stored_scale"], *vector["codes"]], vector["id"]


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


def test_two_term_refuses_invalid_input_before_jit(monkeypatch):
    torch = pytest.importorskip("torch")
    from tessera import rdna_quant

    monkeypatch.setattr(rdna_quant, "_load", lambda *args: pytest.fail("entered JIT before input validation"))
    for x, reason, pad in (
        (torch.empty(1), "2-D", False),
        (torch.empty(0, 1), "rows", False),
        (torch.empty(1, 0), "columns", False),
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


def test_python_interface_refuses_cpu_inputs():
    torch = pytest.importorskip("torch")
    from tessera.rdna_quant import e2m1_group16_ue4m3_static, fp8_per_token_dynamic

    x = torch.zeros(2, 16, dtype=torch.bfloat16)
    for func, args in [(fp8_per_token_dynamic, ()), (e2m1_group16_ue4m3_static, (1.0,))]:
        with pytest.raises((RuntimeError, ValueError), match="ROCm"):
            func(x, *args)


@pytest.mark.parametrize("arch,retained,error,message", [
    ("gfx1200", False, ValueError, "gfx1200"),
    ("gfx90a", False, ValueError, "gfx90a"),
    ("gfx1201", True, RuntimeError, "tessera_rdna_quant: TESSERA_LOAD_BUILT"),
])
def test_loader_refuses_before_jit(monkeypatch, arch, retained, error, message):
    torch = pytest.importorskip("torch")
    from tessera import rdna_quant

    monkeypatch.setattr(torch.version, "hip", "7")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(gcnArchName=arch))
    monkeypatch.setattr(rdna_quant, "_load", lambda *args: pytest.fail(f"entered JIT for {arch}"))
    if retained:
        monkeypatch.setenv("TESSERA_LOAD_BUILT", "")
    with pytest.raises(error, match=message):
        rdna_quant.fp8_per_token_dynamic(SimpleNamespace(is_cuda=True, device=torch.device("cuda", 0)))


def test_loader_stages_sources_and_keeps_cache_intermediates(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from torch.utils import cpp_extension
    from tessera import rdna_quant

    calls = []

    def fake_load(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace()

    build_dir = tmp_path / f"build{rdna_quant.GUARDED_BUILD_SUFFIX}"
    build_dir.mkdir()
    monkeypatch.setattr(cpp_extension, "_get_build_directory", lambda *args, **kwargs: str(build_dir))
    monkeypatch.setattr(cpp_extension, "load", fake_load)
    monkeypatch.setattr(rdna_quant, "ensure_toolchain_on_path", lambda _torch: None)
    monkeypatch.setattr(rdna_quant, "pin_build_arch", lambda _arch, _torch: None)
    rdna_quant._load.cache_clear()
    try:
        rdna_quant._load("gfx1201")
    finally:
        rdna_quant._load.cache_clear()
    assert len(calls) == 1
    assert calls[0].get("keep_intermediates", True) is True
    workspace = Path(calls[0]["build_directory"])
    assert workspace.parent == build_dir.parent
    assert Path(calls[0]["sources"][0]).parent == workspace
    for name in ("rdna_quant.cu", "rdna_quant.cuh", "rdna_wmma.cuh"):
        assert (workspace / name).is_file()


def test_python_quantizers_on_rdna_device():
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm wave32 device")
    from tessera.rdna_quant import SUPPORTED_RDNA_ARCHS, e2m1_group16_ue4m3_static, fp8_per_token_dynamic

    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    if device.gcnArchName.split(":", 1)[0] not in SUPPORTED_RDNA_ARCHS:
        pytest.skip(f"RDNA quantizer test does not target {device.gcnArchName}")
    vectors = _static_vectors()
    with torch.cuda.stream(torch.cuda.Stream()):
        for dtype in (torch.bfloat16, torch.float16):
            physical = torch.linspace(-3, 5, 48, device="cuda", dtype=dtype).view(3, 16)
            for fn, args in ((fp8_per_token_dynamic, ()), (e2m1_group16_ue4m3_static, (1.,))):
                lazy = fn(physical._neg_view(), *args)
                materialized = fn(-physical, *args)
                for actual, expected in zip(lazy, materialized):
                    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
            for m, k in ((0, 32), (3, 0)):
                x = torch.empty((m, k), device="cuda", dtype=dtype)
                q, scale = fp8_per_token_dynamic(x)
                assert q.shape == x.shape and q.dtype == torch.float8_e4m3fn
                assert scale.shape == (m, 1) and scale.dtype == torch.float32
                assert scale.tolist() == [[struct.unpack("f", struct.pack("f", 1 / (448 * 512)))[0]]] * m
                packed, scales = e2m1_group16_ue4m3_static(x, 1.)
                assert packed.shape == (m, k // 2) and scales.shape == (m, k // 16)
                assert packed.dtype == scales.dtype == torch.uint8
            x = torch.tensor([[0., -0., 2**-10], [448., 1.0625, -1.1875]], dtype=dtype)
            scale = (x.double().abs().amax(1, keepdim=True) / 448).float().clamp_min(1 / (448 * 512))
            expected = (x.double() / scale.double()).float().clamp(-448, 448).to(torch.float8_e4m3fn)
            q, s = fp8_per_token_dynamic(x.cuda())
            assert torch.equal(scale, s.cpu()) and torch.equal(expected.view(torch.uint8), q.cpu().view(torch.uint8))
            x = torch.tensor([[1., float("nan")], [-2., float("inf")]], device="cuda", dtype=dtype)
            q, s = fp8_per_token_dynamic(x)
            assert s.isnan().tolist() == [[True], [False]]
            assert s.isposinf().tolist() == [[False], [True]]
            assert q.float().isnan().tolist() == [[True, True], [False, True]]
            assert q.view(torch.uint8)[1, 0].item() == 128
        for v in vectors:
            x = torch.tensor([int(s, 16) for s in v["input"]], dtype=torch.uint16).view(torch.bfloat16)
            g = struct.unpack(">f", bytes.fromhex(v["global_scale"][2:]))[0]
            q, s = e2m1_group16_ue4m3_static(x.reshape(1, 16).cuda(), g)
            assert s.tolist() == [[v["stored_scale"]]], v["id"]
            nibbles = v["codes"]
            assert q.tolist() == [[lo | hi << 4 for lo, hi in zip(nibbles[::2], nibbles[1::2])]], v["id"]
        x = torch.empty((2, 16), device="cuda", dtype=torch.float16)
        for invalid in (x.t(), x.flatten(), x.float()):
            with pytest.raises(RuntimeError, match="contiguous|dtype"):
                fp8_per_token_dynamic(invalid)
        for invalid_scale in (0., -1., float("nan"), float("inf")):
            with pytest.raises(RuntimeError, match="global_scale"):
                e2m1_group16_ue4m3_static(x, invalid_scale)
        with pytest.raises(RuntimeError, match="divisible by 16"):
            e2m1_group16_ue4m3_static(x.new_empty(0, 17), 1.)
        torch.cuda.synchronize()


def test_vector_quantizers_match_all_bf16_encodings_and_row_edges(record_property):
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm wave32 device")
    from tessera.rdna_quant import SUPPORTED_RDNA_ARCHS, e2m1_group16_ue4m3_static, fp8_per_token_dynamic

    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] not in SUPPORTED_RDNA_ARCHS:
        pytest.skip("requires gfx1151 or gfx1201")

    digest = sha256()

    def record(tensor):
        digest.update(tensor.view(torch.uint8).cpu().numpy().tobytes())

    def compare(cpu, x, scalar):
        q, s = fp8_per_token_dynamic(x)
        record(q)
        record(s)
        # The offset input takes the original scalar reduction order. Compare NaN payloads and signs, too.
        oq, oscale = fp8_per_token_dynamic(scalar)
        assert torch.equal(s.view(torch.int32), oscale.view(torch.int32))
        assert torch.equal(q.view(torch.uint8), oq.view(torch.uint8))
        a = cpu.float()
        scale = (a.double().abs().amax(dim=1, keepdim=True) / 448).float().clamp_min(1 / (448 * 512))
        torch.testing.assert_close(s.cpu(), scale, rtol=0, atol=0, equal_nan=True)
        norm = (a.double() / scale.double()).float()
        expected = norm.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
        actual = q.view(torch.uint8).cpu()
        assert torch.equal(actual[~norm.isnan()], expected[~norm.isnan()])
        assert torch.all((actual[norm.isnan()] & 127) == 127)
        if x.shape[1] % 16:
            return
        g = 1.75
        groups = a.reshape(*a.shape[:1], -1, 16)
        level = (groups.abs().amax(-1).double() / 6).float().mul(g).nan_to_num(nan=0.).clamp(0, 448)
        sb = level.to(torch.float8_e4m3fn)
        step = (sb.float().double() / g).float().unsqueeze(-1)
        magnitude = (groups.double() / step.double()).float().abs()
        midpoints = (.25, .75, 1.25, 1.75, 2.5, 3.5, 5.)
        n = sum((magnitude.ge(mid) if i % 2 else magnitude.gt(mid)).byte() for i, mid in enumerate(midpoints))
        n = torch.where(step == 0, 0, n) | (groups.signbit().byte() << 3)
        want = (n[..., ::2] | (n[..., 1::2] << 4)).reshape(a.shape[0], -1)
        for source in (x, scalar):
            packed, scales = e2m1_group16_ue4m3_static(source, g)
            record(packed)
            record(scales)
            assert torch.equal(sb.view(torch.uint8), scales.cpu())
            assert torch.equal(want, packed.cpu())

    def on_device(cpu):
        x = cpu.cuda()
        backing = x.new_empty(x.numel() + 2)
        offset = backing.view(1, -1)[:, 1:-1].view_as(x)
        assert offset.is_contiguous() and offset.data_ptr() % 16 == 2
        compare(cpu, x, offset.copy_(x))

    bits = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
    on_device(bits.view(-1, 16))
    gen = torch.Generator().manual_seed(1873)
    for k in (7, 29, 53, 1008, 2049, 4096, 8192, 16384):
        for dtype in (torch.bfloat16, torch.float16):
            on_device(torch.randn((5, k), generator=gen).to(dtype))
    # Place distinct NaNs in competing scalar lanes, waves, and vector loads.
    for k in (4096, 8192, 16384):
        competing = torch.zeros(3, k, dtype=torch.int16)
        for i, col in enumerate((9, 16, 32, 64, 128, 160, 256, 2048)):
            competing[:, col] = 0x7f81 + i
        on_device(competing.view(torch.bfloat16))
    gapped = torch.empty(3, 34, device="cuda", dtype=torch.bfloat16)[:, 1:-1]
    for fn, args in [(fp8_per_token_dynamic, ()), (e2m1_group16_ue4m3_static, (1.,))]:
        with pytest.raises(RuntimeError, match="contiguous"):
            fn(gapped, *args)
    record_property("rdna_quant_sha256", digest.hexdigest())
